//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_shader::{ResourceType, RootType, UsedResource};

use crate::askwhy::{Ask, Who};
use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::tablefill::Described;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address, and the size the engine's setter stored
    /// for it right before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

fn valid_index_view(view: IndexView) -> bool {
    let alignment = match view.format {
        57 => 2,
        42 => 4,
        _ => return false,
    };
    view.address != 0 && view.size != 0 && view.address % u64::from(alignment) == 0 && view.size % alignment == 0
}

#[test]
fn index_view_uses_legal_format_and_alignment() {
    assert!(valid_index_view(IndexView { address: 0x1002, size: 6, format: 57 }));
    assert!(valid_index_view(IndexView { address: 0x1004, size: 12, format: 42 }));
    assert!(!valid_index_view(IndexView::default()));
    assert!(!valid_index_view(IndexView { address: 0x1002, size: 12, format: 42 }));
    assert!(!valid_index_view(IndexView { address: 0x1004, size: 12, format: 28 }));
}

/// What a depth view does with its texture ([`depth_state`]): writes it
/// or only tests it, as the legacy state of each
/// (`crate::host::HostList::uses`).
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShadowSkipPolicy {
    KeepAll,
    SkipAll,
    KeepNear { cascades: u32, min_local: u32 },
}

impl ShadowSkipPolicy {
    fn from_env(var: &str) -> Self {
        let Some(raw) = std::env::var(var).ok() else {
            return Self::KeepAll;
        };
        let v = raw.trim().to_ascii_lowercase();
        match v.as_str() {
            "" | "0" | "off" | "false" | "none" => Self::KeepAll,
            "1" | "all" | "true" | "on" => Self::SkipAll,
            "far" | "near" | "smart" => Self::KeepNear { cascades: 2, min_local: 0 },
            _ => {
                let mut cascades: Option<u32> = None;
                let mut min_local: u32 = 0;
                for part in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if let Some(n) = part
                        .strip_prefix("keep=")
                        .or_else(|| part.strip_prefix("near="))
                        .and_then(|s| s.parse::<u32>().ok())
                    {
                        cascades = Some(n);
                    } else if let Some(n) = part
                        .strip_prefix("min_local=")
                        .or_else(|| part.strip_prefix("local_min="))
                        .and_then(|s| s.parse::<u32>().ok())
                    {
                        min_local = n;
                    }
                }
                match (cascades, min_local) {
                    (Some(0), 0) => Self::SkipAll,
                    (Some(c), m) => Self::KeepNear { cascades: c, min_local: m },
                    (None, m) if m > 0 => Self::KeepNear { cascades: 4, min_local: m },
                    _ => Self::KeepAll,
                }
            }
        }
    }
}

thread_local! {
    /// While a stage's tables are walked (`State::bind`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// The grid of pixels last read after a draw on this thread
    /// (`State::cells_after`): the host list, the target and the grid's
    /// first slot. The next draw there takes it as its "before".
    #[cfg(feature = "diagnostics")]
    static CELLS_READ: std::cell::Cell<(usize, usize, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// While a draw or dispatch is prepared (`State::bind`): the title
    /// textures its views move to unordered access, and those it reads
    /// through a view in another format that is a view of the texture
    /// itself (`crate::formatviews`).
    static CAST_USE: std::cell::RefCell<CastUse> = const {
        std::cell::RefCell::new(CastUse {
            written: Vec::new(),
            #[cfg(feature = "diagnostics")]
            read: Vec::new(),
            #[cfg(feature = "diagnostics")]
            both: false,
        })
    };
    static CAST_USE_DIRTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    // PS_BakeDecorations_*
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    // PS_DecorationBlend_* (one-time character decoration passes, #335)
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    // One-time env BRDF / area light / hair phase LUT integration (e4d137db, #335):
    // dropped once, these targets stay zeroed (black skin, crushed interiors).
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

// A buffer range a shader names through an unordered access view is given
// to shaders as written (snapshot before the submission, compare and write
// back after) only if that shader's code can store to buffers. The title
// binds buffers its shaders only read through such views, and every range
// declared costs a snapshot and a compare of its bytes: 3.97 GB a frame in
// 31 submissions, 0.49 s of snapshots and 0.28 s of comparing.

/// What the quad sample mask does to a draw ([`State::quad_class`]).
#[derive(Clone, Copy)]
enum Quad {
    /// Every pixel of the quad as the pipeline's own sample mask has it: drawn
    /// with the pipeline.
    Whole,
    /// Bit `(x & 1) | (y & 1) << 1` set: the pixel at window position (x, y)
    /// has a sample enabled; and whether a pixel has some of its samples but
    /// not all (drawn as if all were: the variant kills whole pixels).
    Pixels(u32, bool),
}

/// Diagnostics: the quad sample mask's counts ([`quad_report`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum QuadN {
    /// Per frame: masks set, of them not all enabled, of those put back by a
    /// pipeline set before a draw used them, and of those a draw used (of
    /// several set before one draw, the last).
    Set,
    SetOther,
    ResetUnused,
    UsedSets,
    /// Per frame: draws with a mask other than their pipeline's, by the
    /// pixels of the quad it enables (none: drawn for what their first stage
    /// stores), then 1 to 4.
    Pixels0,
    Pixels1,
    Pixels2,
    Pixels3,
    Pixels4,
    /// Per frame: of those, drawn with the variant, drawn whole, and with a
    /// pixel of only some of its samples; draws not recorded (no pixel).
    Variant,
    Whole,
    Partial,
    Skipped,
    /// Since the start: pixel programs' variants translated, of programs the
    /// console depth-tests before they run, of those storing through views;
    /// variant pipelines made, of them given a pixel stage.
    Translated,
    TranslatedFirst,
    TranslatedFirstStores,
    Made,
    MadeStage,
}

#[cfg(feature = "diagnostics")]
static QUAD: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

#[cfg(feature = "diagnostics")]
fn quad_count(n: impl Into<usize>, by: u64) {
    QUAD[n.into()].fetch_add(by, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
impl From<QuadN> for usize {
    fn from(n: QuadN) -> usize {
        n as usize
    }
}

/// Diagnostics: a pixel program's quad mask variant was translated; whether the
/// console depth-tests the program before it runs, and whether it stores.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_translated(first: bool, stores: bool) {
    quad_count(QuadN::Translated, 1);
    if first {
        quad_count(QuadN::TranslatedFirst, 1);
        if stores {
            quad_count(QuadN::TranslatedFirstStores, 1);
        }
    }
}

/// Diagnostics: a quad mask variant pipeline was made; whether it was given a
/// pixel stage.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_made(stage: bool) {
    quad_count(QuadN::Made, 1);
    if stage {
        quad_count(QuadN::MadeStage, 1);
    }
}

/// Diagnostics: each distinct quad sample mask value, the first time it is set
/// (at most 1,024 of them).
#[cfg(feature = "diagnostics")]
fn quad_value_seen(mask: u64) {
    static SEEN: std::sync::Mutex<Option<crate::host::FastSet<u64>>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    if seen.len() < 1024 && seen.insert(mask) {
        let fields = [0, 1, 2, 3].map(|i| format!("{:#06x}", (mask >> (16 * i)) & 0xffff));
        tracing::debug!(
            frame = crate::frame::current(),
            "quad sample mask: first set: {mask:#018x} (by pixel of the quad, x even y even, x odd y even, x even y \
             odd, x odd y odd: {})",
            fields.join(" ")
        );
    }
}

/// The quad sample mask lines (diagnostics), per frame and since the start.
#[cfg(feature = "diagnostics")]
fn quad_report(frames: f64) {
    use QuadN::*;
    let take = |n: QuadN| QUAD[n as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let [set, other, reset, used] = [Set, SetOther, ResetUnused, UsedSets].map(take);
    let [p0, p1, p2, p3, p4] = [Pixels0, Pixels1, Pixels2, Pixels3, Pixels4].map(take);
    let [variant, whole, partial, skipped] = [Variant, Whole, Partial, Skipped].map(take);
    let total = |n: QuadN| QUAD[n as usize].load(Ordering::Relaxed);
    tracing::debug!(
        "  quad sample mask, per frame: {set:.1} set ({other:.1} not all enabled, {used:.1} of those used by a draw, \
         {reset:.1} put back by a pipeline set before any draw used them); draws with a mask other than their \
         pipeline's: {:.1} by the pixels of the quad enabled: 1 {p1:.1}, 2 {p2:.1}, 3 {p3:.1}, 4 (fewer samples) \
         {p4:.1}, none {p0:.1} (drawn for their stores); {variant:.1} drawn with the variant, {whole:.1} drawn whole \
         (its variant not made yet, or none), {partial:.1} with a pixel of only some of its samples enabled (drawn as \
         all of them); {skipped:.1} draws not recorded (no pixel enabled); since the start: {} pixel programs' \
         variants translated ({} of programs the console depth-tests before they run, {} of those storing through \
         views, which the variant runs for pixels the depth test rejects), {} variant pipelines made ({} given a pixel \
         stage)",
        p0 + p1 + p2 + p3 + p4,
        total(Translated),
        total(TranslatedFirst),
        total(TranslatedFirstStores),
        total(Made),
        total(MadeStage),
    );
}

/// The indirect lines (diagnostics): root views inside list blocks, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(frames: f64) {
    split_report(frames);
    quad_report(frames);
    let views = UPLOAD_VIEWS[0].swap(0, Ordering::Relaxed);
    let bytes = UPLOAD_VIEWS[1].swap(0, Ordering::Relaxed);
    if views > 0 {
        tracing::debug!(
            "  root views inside a block their list handed out (the list's allocation method): {:.1} a frame, {:.3} MB \
             a frame of blocks shown from the list's upload memory, no copy of title memory",
            views as f64 / frames,
            bytes as f64 / 1e6 / frames,
        );
    }
}

/// Diagnostics: an unordered access view a command binds, as
/// [`State::note_views`] tells them apart: title memory `[start, end)`, or a
/// texture by the title's resource (a placed one by its memory's address).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewKey {
    Range(u64, u64),
    Texture(usize),
}

#[cfg(feature = "diagnostics")]
impl ViewKey {
    /// Whether the two name memory in common.
    fn meets(&self, other: &ViewKey) -> bool {
        match (self, other) {
            (ViewKey::Range(a, b), ViewKey::Range(c, d)) => a < d && c < b,
            (ViewKey::Texture(a), ViewKey::Texture(b)) => a == b,
            _ => false,
        }
    }
}

/// Diagnostics: a view bound in a host list: the title's barrier calls
/// ordering execute-indirect recorded into the list before its last bind,
/// and the barrier calls of any kind before its last bind by a command
/// that may store, if one did (`crate::barriers::epochs`).
#[cfg(feature = "diagnostics")]
struct Bound {
    key: ViewKey,
    ordering: u64,
    stored: Option<u64>,
}

/// Diagnostics: the unordered access views bound in one host list (its
/// number, [`HostList::id`]), whether an indirect execution of the title's
/// record was recorded into it, and the keys of the command in hand.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Views {
    list: u64,
    bound: Vec<Bound>,
    indirect: bool,
    keys: Vec<ViewKey>,
}

#[cfg(feature = "diagnostics")]
impl crate::host::Reuse for Views {
    fn reuse(&mut self) {
        self.list = 0;
        self.bound.reuse();
        self.indirect = false;
        self.keys.reuse();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires D3D12; two real shader-visible heaps, no title"]
fn every_rebound_stride_table_lives_until_the_list_is_released() {
    let list = crate::host::host().unwrap().new_list().unwrap();
    let heaps = [crate::descriptor::test_view_heap(), crate::descriptor::test_view_heap()];
    let mut state = Box::<State>::default();
    for heap in &heaps {
        state.set_heaps(&[std::ptr::from_ref(heap.as_ref()).cast()]);
        let host = heap.host().unwrap();
        assert_eq!(state.heap_buffers(&list), host.strides_gpu());
    }
    for heap in &heaps {
        assert!(list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    list.close();
    list.release();
    for heap in &heaps {
        assert!(!list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    let host_pointers: Vec<usize> = heaps
        .iter()
        .map(|heap| std::ptr::from_ref(heap.host().unwrap()) as usize)
        .collect();
    {
        let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.get_or_insert_with(Default::default);
        for &at in &host_pointers {
            picks.entry(at).or_insert_with(Picks::default);
        }
    }
    drop(heaps);
    let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
    for &at in &host_pointers {
        assert!(
            !guard.as_ref().is_some_and(|picks| picks.contains_key(&at)),
            "a destroyed heap's picks must go"
        );
    }
}

/// What the commands of one title list count, kept with its state and added
/// to the totals of all lists at its close or reset ([`DrawCounts::flush`]):
/// the title records on several threads at once, and a count added to a
/// total at every draw moves its cache line from core to core.
#[derive(Default)]
struct DrawCounts {
    /// [`DRAWN`], [`DISPATCHED`], and the fast mesh draws (`crate::benchmark`).
    drawn: u64,
    dispatched: u64,
    fast: u64,
    /// The `STAT_` totals of `crate::mesh_emu` of these names.
    direct_batch: u64,
    direct_imm: u64,
    indirect_batch: u64,
    indirect_imm: u64,
    shadow_skip: u64,
    direct_groups: u64,
    direct_verts: u64,
    fast_direct: u64,
    fast_indirect: u64,
    fast_compacted: u64,
    fast_arena: u64,
    fast_ind_no_pipe: u64,
    fast_ind_cap_skip: u64,
}

impl DrawCounts {
    /// Adds what is counted to the totals and starts again from none.
    fn flush(&mut self) {
        use crate::mesh_emu as m;
        let fast = std::mem::take(&mut self.fast);
        if fast != 0 {
            crate::benchmark::fast_draws(fast);
        }
        for (mine, total) in [
            (&mut self.drawn, &DRAWN),
            (&mut self.dispatched, &DISPATCHED),
            (&mut self.direct_batch, &m::STAT_DIRECT_BATCH),
            (&mut self.direct_imm, &m::STAT_DIRECT_IMM),
            (&mut self.indirect_batch, &m::STAT_INDIRECT_BATCH),
            (&mut self.indirect_imm, &m::STAT_INDIRECT_IMM),
            (&mut self.shadow_skip, &m::STAT_SHADOW_SKIP),
            (&mut self.direct_groups, &m::STAT_DIRECT_GROUPS),
            (&mut self.direct_verts, &m::STAT_DIRECT_VERTS),
            (&mut self.fast_direct, &m::STAT_FAST_DIRECT),
            (&mut self.fast_indirect, &m::STAT_FAST_INDIRECT),
            (&mut self.fast_compacted, &m::STAT_FAST_COMPACTED),
            (&mut self.fast_arena, &m::STAT_FAST_ARENA),
            (&mut self.fast_ind_no_pipe, &m::STAT_FAST_IND_NO_PIPE),
            (&mut self.fast_ind_cap_skip, &m::STAT_FAST_IND_CAP_SKIP),
        ] {
            let n = std::mem::take(mine);
            if n != 0 {
                total.fetch_add(n, Ordering::Relaxed);
            }
        }
    }
}

/// A state let go without a close or reset still counts.
impl Drop for DrawCounts {
    fn drop(&mut self) {
        self.flush();
    }
}

/// The parts a direct mesh dispatch of `total` groups is drawn in, at most
/// `cap` (not 0) groups each: the first group, the groups, and whether it is
/// the last part.
fn mesh_parts(total: u32, cap: u32) -> impl Iterator<Item = (u32, u32, bool)> {
    (0..total).step_by(cap.max(1) as usize).map(move |base| {
        let left = total - base;
        (base, left.min(cap), left <= cap)
    })
}

#[cfg(test)]
#[test]
fn mesh_parts_cover_the_groups_and_end_once() {
    let parts = |total, cap| mesh_parts(total, cap).collect::<Vec<_>>();
    assert_eq!(parts(0, 8), []);
    assert_eq!(parts(1, 8), [(0, 1, true)]);
    assert_eq!(parts(8, 8), [(0, 8, true)]);
    assert_eq!(parts(9, 8), [(0, 8, false), (8, 1, true)]);
    assert_eq!(parts(24, 8), [(0, 8, false), (8, 8, false), (16, 8, true)]);
    assert_eq!(parts(u32::MAX, u32::MAX), [(0, u32::MAX, true)]);
}

#[cfg(test)]
#[test]
fn a_lists_counts_reach_the_totals_once() {
    // (A total no other test adds to: they run at the same time.)
    let total = || crate::mesh_emu::STAT_FAST_IND_CAP_SKIP.load(Ordering::Relaxed);
    let before = total();
    let mut state = State::default();
    state.counts.fast_ind_cap_skip += 3;
    assert_eq!(total(), before, "kept with the list");
    state.flush_counts();
    assert_eq!(total(), before + 3);
    state.flush_counts();
    assert_eq!(total(), before + 3, "added once");
    state.counts.fast_ind_cap_skip += 2;
    drop(state);
    assert_eq!(total(), before + 5, "a state let go still counts");
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    /// What its commands count ([`DrawCounts`]).
    counts: DrawCounts,
    hud_radar_group: u8,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The bound targets as one number, for the zones of the card's time
    /// (`crate::cardzones::mark`): another set, another zone.
    targets_key: u64,
    /// What the bound depth view needs of its texture ([`depth_state`]):
    /// `DEPTH_WRITE` or `DEPTH_READ`.
    depth_state: u32,
    /// The host list's last uses of its textures (`HostList::uses_key`)
    /// and the depth view's use when the targets were last noted as used:
    /// while both are the same they are not noted again
    /// ([`State::targets_used`]). Dropped whenever the targets are set.
    targets_noted: Option<((u64, u64), u32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    host_topology: Option<u32>,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The views those handles named when the title set the targets: what
    /// the host list is given when the targets are set on it again
    /// ([`State::set_again`]), whatever the title wrote into the
    /// descriptors since.
    target_views: Vec<crate::descriptor::RtvRecord>,
    depth_view: Option<crate::descriptor::RtvRecord>,
    /// Cached `(tex_w, tex_h, first_array_slice)` of the current depth target
    /// when rendering depth-only, for O(1) cascade-selective shadow skipping.
    depth_shadow_meta: (u32, u32, u32),
    host_targets_valid: bool,
    host_target_ptrs: Vec<usize>,
    host_depth_ptr: usize,
    viewports: Vec<D3D12_VIEWPORT>,
    host_viewports_valid: bool,
    scissors: Vec<RECT>,
    host_scissors_valid: bool,
    /// Reused output for the HUD's projected scissors; avoids one Vec allocation per draw.
    hud_scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    host_blend_valid: bool,
    stencil: Option<u32>,
    host_stencil_valid: bool,
    depth_bounds: Option<[f32; 2]>,
    host_depth_bounds_valid: bool,
    seen_pipelines: crate::host::FastSet<usize>,
    /// The quad sample mask the title set since it last set a pipeline
    /// ([`State::set_quad_mask`]); none: the pipeline's own sample mask on all
    /// four pixels of the quad. A host list that continues this one after a
    /// cut needs nothing of it: every draw picks its pipeline and sets the
    /// mask's dword ([`State::quad_pipeline`]).
    quad_mask: Option<u64>,
    /// What the mask does to a draw with the host pipeline at this address
    /// ([`State::quad_class`]), until the title sets a mask or a pipeline.
    quad_classed: Option<(usize, Quad)>,
    /// The pixels of the quad the draw being bound enables, for its pixel
    /// stage's dword (`larp_shader::emit::USER_QUAD_MASK`).
    quad_bits: u32,
    /// Diagnostics: a quad sample mask not all enabled was set and no draw has
    /// used it yet.
    #[cfg(feature = "diagnostics")]
    quad_unused: bool,
    /// Diagnostics: the unordered access views bound in the host list
    /// ([`State::note_views`]).
    #[cfg(feature = "diagnostics")]
    views: Views,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// The root arguments the host list has under those root signatures.
    sent: Sent,
    host_heaps: [usize; 2],
    /// Last `(list.id(), list.mesh_emu_flush_gen())` seen by this state:
    /// when a deferred emulated mesh batch flushes, root signatures, PSOs,
    /// and topology changed on `list`.
    mesh_emu_flush_gen: (u64, u32),
    /// Last `(list.id(), cs_pso_raw, gfx_pso_raw)` whose emulated mesh PSO/roots
    /// were registered with `list.keep(...)` and `list.used_pipeline(...)`.
    mesh_emu_kept: (u64, usize, usize),
    /// Last `list.id()` for which the fed-heap `Shadow` has already been held via
    /// `heapfeed::copy_holding` + `refresh` (avoids ~40-43k redundant holds/frame).
    fed_heap_held_list: u64,
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    /// Cached `(list_id, heaps, gpu)` for `heap_buffers` ([0]) and `view_shifts` ([1]).
    heap_tables: [(u64, [usize; 2], u64); 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    held: Vec<HeldResource>,
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::Live`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    live: crate::descriptor::stage::Live,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    seen: Seen,
    /// Root UAVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none, 0) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_uav_slots: crate::host::FastMap<(usize, u64, u64), RootSlot>,
    /// Graphics, compute: by root parameter, the view table the title bound
    /// there last, what describes it, and the list of a transient one
    /// ([`SlotTable`]).
    table_slots: [Vec<SlotTable>; 2],
    /// The lists of the title's persistent tables, by the table's index in
    /// its array (`crate::tablefill`): a persistent table is bound again
    /// at whatever slot with no fill, and its list stands while nothing
    /// wrote into it.
    persistent: crate::host::FastMap<u32, Box<Built>>,
    /// Recycled [`Built`] allocations for [`State::persistent`], capped so
    /// idle lists do not retain per-table scratch buffers indefinitely.
    built_pool: Vec<Box<Built>>,
    /// What stands in a list's place while [`State::stand`] has it: a list
    /// is taken out and put back by its pointer, at every bind of a table.
    lent: Option<Box<Built>>,
    /// Single dynamic slots the list took and has not used yet, and the
    /// title heap they are of.
    singles: (usize, Vec<u32>),
    /// The raw view of each scratch chunk that holds lists, by the title
    /// heap and the chunk's buffer: its dynamic slot; under chunk 0, the
    /// slot that reads zeros for null constant views
    /// ([`State::null_constants`]).
    list_views: crate::host::FastMap<(usize, usize), u32>,
    /// Memoized per-list single dynamic slots created by [`State::view_entry`]
    /// keyed by `(heap_key, view_i, view_generation, kind)`: stores
    /// `(packed_word, needs_readable)` so repeated binds of the same view
    /// within one command list reuse the dynamic slot without calling
    /// `CreateShaderResourceView` again.
    byte_views: crate::host::FastMap<(usize, u32, u32, u8), (u32, bool)>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// The blocks the list handed out to the title (`list.rs`,
    /// `allocate_upload`) since its reset.
    upload_blocks: Vec<UploadBlock>,
    /// The host lists the recording was continued on (cuts at waits).
    part: u64,
    /// Vectors a bind fills and empties again ([`Scratch`]).
    scratch: Scratch,
    /// Host copies the list's draws found by address ([`Memo`]).
    memo: Memo,
    /// What the host list's vertex buffers and its index buffer were recorded
    /// from ([`InputKey`]); none: the next draw that reads them records them.
    input_vertex: Option<InputKey>,
    input_index: Option<InputKey>,
    /// The host copies those recordings named (whether the index buffer's,
    /// the copy, the address and bytes asked): a draw that records nothing
    /// again still notes its use of each ([`crate::shadow::Shadow::used_by`]).
    input_copies: Vec<(bool, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// Per-state carved slice of the current `HostList`'s scratch memory so
    /// small table-list writes (`State::place`) bump-allocate locally without
    /// acquiring `HostList::scratch` Mutex on every draw.
    local_scratch: LocalScratch,
    /// Cached planar mirror G-Buffer views captured during `PS_MIRROR_PBR_MATERIAL_*`
    /// and consumed once after `ps_mirror_volumetric_scattering_transmittance` on the
    /// same command list (non-RT mirror lighting, `LARP_AMBIENT_MIRROR`).
    mirror_views: Option<crate::ambient::MirrorViews>,
    /// True only right after [`State::clear_for_recycle`], so [`State::reset`]
    /// on an untouched spare state can skip a redundant [`State::clear`].
    recycled_clean: bool,
}

#[derive(Default)]
struct LocalScratch {
    list_id: u64,
    chunk: usize,
    offset: u64,
    ptr: usize,
    left: usize,
}

/// What a recording of the vertex buffers or the index buffer on a host list
/// rests on, beside the title's own set calls (which empty the note): the
/// list and its refreshes ([`HostList::refresh_key`]: another host list has
/// nothing set, and after the list's refreshes were emptied each copy is
/// asked again), the count of changes and the frame the host copies were
/// found at (as [`Memo`] keeps its answers), and the pipeline's vertex slots
/// (0 for the index buffer).
type InputKey = ((u64, u64), u64, u64, u32);

/// The host resource of a view made at a single slot of a list's own
/// ([`State::held`]).
struct HeldResource(#[allow(dead_code)] ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HeldResource {}

/// The repeat check found a skipped push of `what` (at `at`, under the
/// note `note`) missing: counted, the first 16 said.
#[cfg(feature = "diagnostics")]
fn repeat_differs(what: &str, at: u64, note: u64) {
    use crate::descriptor::host::drawstat;
    drawstat::add(drawstat::REPEAT_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            note,
            "bind path check: {what} was skipped as a repeat but its list does not have it (the first 16 are said)"
        );
    }
}

/// Who asks the bind path for a host copy by address, for the counts
/// (`drawstat::FINDS` + this, but for the last).
#[derive(Clone, Copy)]
enum Asker {
    Vertex,
    Index,
    RootCbv,
    ViewBias,
    Constants,
    Indirect,
    /// A buffer view of a table, resolved by `buffer_copy` (one or two
    /// finds).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    TableView,
    /// Counted apart (`drawstat::FIND_ROOT_SRV`).
    RootSrv,
}

impl Asker {
    #[cfg(feature = "diagnostics")]
    fn words(self) -> &'static str {
        match self {
            Asker::Vertex => "a vertex buffer",
            Asker::Index => "an index buffer",
            Asker::RootCbv => "a root constant view",
            Asker::RootSrv => "a root shader resource view",
            Asker::ViewBias => "a root view's bias",
            Asker::Constants => "a table's constant view",
            Asker::Indirect => "indirect arguments or count",
            Asker::TableView => "a table's buffer view",
        }
    }
}

/// Slots of a [`Memo`].
const MEMO_SLOTS: usize = 64;

/// The host copies `crate::shadow::find` gave a list's draws, by (address,
/// length), one per slot by a hash of the two (a later answer takes the
/// slot); bytes of the fed heap are answered ahead of it ([`Memo::find`]). An answer stands while no change was told
/// (`crate::descriptor::stage::seq`: every change of what `find` answers
/// for an address is told, `crate::shadow`), in the frame it was given in.
/// Emptied when the count moves or the frame changes (at the next ask), and
/// when the list's tables are done or its state cleared: it holds copies no
/// longer than the list's own refreshes do, and never keeps a window of
/// memory outside buffers from being let go once its list has run
/// (`crate::shadow::let_go_idle` lets one go only when nothing else holds
/// it).
#[derive(Default)]
struct Memo {
    slots: Vec<Option<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// Slots that hold an answer.
    filled: usize,
    /// The count of changes and the frame the answers were given at.
    seq: u64,
    frame: u64,
}

impl Memo {
    fn clear(&mut self) {
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
        }
    }

    /// The copy `crate::shadow::find(address, len)` gives now: kept, or
    /// found and kept.
    #[track_caller]
    fn find(&mut self, address: u64, len: u64, asker: Asker) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
        self.find_ref(address, len, asker).cloned()
    }

    /// [`Memo::find`], lent and not counted as held: the recording threads
    /// bind the same few copies at every draw, and each count of a holder
    /// moves the copy's cache line from core to core.
    #[track_caller]
    fn find_ref(&mut self, address: u64, len: u64, asker: Asker) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(not(feature = "diagnostics"))]
        let _ = asker;
        // Bytes of the fed heap: its one copy, which every title buffer in
        // the heap answers with and no change replaces
        // (`crate::descriptor::host::fed_bytes`): no lookup, nothing kept.
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_FED, 1);
                let stamp = crate::descriptor::stage::seq();
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the fed heap",
                    address,
                    len,
                    stamp,
                    None,
                    Some((fed, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            return Some(fed);
        }
        // Before the find: a change it does not see moves the count after.
        let seq = crate::descriptor::stage::seq();
        let frame = crate::frame::current();
        if seq != self.seq || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.frame = frame;
        }
        if self.slots.is_empty() {
            self.slots.resize_with(MEMO_SLOTS, || None);
        }
        let h = (address ^ address >> 17 ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let i = (h >> 58) as usize % MEMO_SLOTS;
        if let Some((a, l, shadow)) = &self.slots[i]
            && *a == address
            && *l == len
        {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_MEMO, 1);
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the draw state's memo",
                    address,
                    len,
                    self.seq,
                    None,
                    Some((shadow, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            shadow.used_again();
        } else {
            #[cfg(feature = "diagnostics")]
            drawstat::add(
                match asker {
                    Asker::RootSrv => drawstat::FIND_ROOT_SRV,
                    asker => drawstat::FINDS + asker as usize,
                },
                1,
            );
            let found = crate::shadow::find(address, len)?;
            if self.slots[i].is_none() {
                self.filled += 1;
            }
            self.slots[i] = Some((address, len, found));
        }
        self.slots[i].as_ref().map(|(_, _, shadow)| shadow)
    }
}

/// Diagnostics builds: every kept answer
/// used is compared with the one found now; differences counted, the first
/// few said.
#[cfg(feature = "diagnostics")]
mod resolved_check {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::descriptor::host::drawstat;
    use crate::shadow::Shadow;

    /// A kept answer (`kept`: copy, address, bytes) against the one found
    /// now (`fresh`), for `asker`, kept by `cache` with the count of
    /// changes at `stamp`: a memo's (`range` none: any change since empties
    /// it), or a staged view's, the count up to which no change told met
    /// its `range`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare(
        asker: &str,
        cache: &str,
        address: u64,
        len: u64,
        stamp: u64,
        range: Option<(u64, u64)>,
        kept: Option<(&Arc<Shadow>, u64, u64)>,
        fresh: Option<(&Arc<Shadow>, u64, u64)>,
    ) {
        drawstat::add(drawstat::CHECK_COMPARED, 1);
        let same = match (kept, fresh) {
            (Some(k), Some(f)) => Arc::ptr_eq(k.0, f.0) && k.1 == f.1 && k.2 == f.2,
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        // A change told since the stamp that could account for it: the
        // kept answer may be one a change on another thread replaced
        // meanwhile. None: a change of the answer was not told (the
        // premise of the kept answers).
        let now = crate::descriptor::stage::seq();
        let told = match range {
            Some(range) => crate::descriptor::stage::met_since(stamp, range),
            None => now != stamp,
        };
        drawstat::add(if told { drawstat::CHECK_DIFFERENT_TOLD } else { drawstat::CHECK_DIFFERENT }, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let copy = |c: Option<(&Arc<Shadow>, u64, u64)>| match c {
                Some((s, a, l)) => {
                    let (start, bytes) = s.span();
                    format!("copy {} of {start:#x}+{bytes:#x} ({}), read {a:#x}+{l:#x}", s.id(), s.placement())
                }
                None => "none".into(),
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                stamp,
                now,
                told,
                "bind path check: {cache} kept for {asker} another host copy than a find gives now: kept {}, found {} \
                 (the first 16 are said)",
                copy(kept),
                copy(fresh),
            );
        }
    }
}

/// The temporaries of a bind, kept with the list's state so that a bind
/// allocates none (a run's profile: heap allocation 6% of the recording
/// threads' samples). Each is emptied where it is filled; what one holds
/// between binds is never read.
#[derive(Default)]
struct Scratch {
    /// A stage's user-data dwords ([`State::bind`]).
    values: Vec<u32>,
    /// The tables' user-data dwords of a stage that reads its tables
    /// through lists, by root parameter ([`State::table_lists`]).
    made: Vec<(u8, u32)>,
    /// [`State::memory_ready`]: the root views' addresses and the root
    /// constants.
    addresses: Vec<u64>,
    constants: Vec<u32>,
    /// [`State::set_targets`]: the host's render target views.
    rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    /// [`State::table_lists`]: the words of the stage's own lists, where
    /// the stage reads each table's list, and the entries one table
    /// selects.
    words: Vec<u32>,
    starts: Vec<Placed>,
    selected: Vec<u32>,
    viewed: Vec<(u32, ResourceType)>,
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { values, made, addresses, constants, rtvs, words, starts, selected, viewed } = self;
        values.reuse();
        made.reuse();
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        words.reuse();
        starts.reuse();
        selected.reuse();
        viewed.reuse();
    }
}

/// Memory the list handed out for the CPU to write and the GPU to read at
/// the same address, the list's until its reset: ours, from our heap, not
/// title memory. A root view bound inside it shows the block's bytes as
/// they are when the list is submitted, in the host list's upload memory;
/// no copy of title memory is made for it.
struct UploadBlock {
    start: u64,
    len: u64,
    /// The block's bytes in the host list's upload memory: the buffer, the
    /// offset there and the host GPU address. Made at the first bind, and
    /// again after a cut (the part before keeps its own memory).
    copy: Option<(ID3D12Resource, u64, u64)>,
}

/// Root views bound inside a list's upload block, and their bytes, since
/// the last report.
#[cfg(feature = "diagnostics")]
static UPLOAD_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its lists and root views took, and what those slots
    /// show, are given back, not kept until the title resets the list.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        self.mark_used();
        self.memo.clear();
        self.input_vertex = None;
        self.input_index = None;
        self.input_copies.clear();
        // The staged slots its lists named may be given back.
        self.live.end();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("descriptor tables: a list ran again after they were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.held.clear();
        self.root_uav_slots.clear();
        // The lists name the slots given back: built again at their next
        // bind (the tables stay described).
        self.table_slots.iter_mut().flatten().for_each(|s| s.built.reuse());
        for (_, mut b) in self.persistent.drain() {
            b.reuse();
            if self.built_pool.len() < BUILT_POOL_MOST {
                self.built_pool.push(b);
            }
        }
        crate::host::Reuse::reuse(&mut self.persistent);
        self.singles.1.clear();
        self.list_views.clear();
        self.byte_views.clear();
        self.tables_gone = true;
    }
}

/// A table slot index. `tablefill::INDEX` is the complete index field in
/// an entry, so the byte-slot lists need no wider integer.
type TableSlot = u16;
const _: () = assert!(crate::tablefill::INDEX <= TableSlot::MAX as u32);

/// A view table's list of host view slots ([`State::table_lists`]): a word
/// per slot of the table, the slot its entry's record names
/// ([`State::list_entry`]) for an entry its layout names and the null slot
/// for one it does not (the title does not write such a slot: it holds the
/// page's earlier bytes). Built once at the first draw or dispatch
/// that reads the table, from its description (`crate::tablefill`): a
/// transient table is not written after its fill, so a later bind finds
/// the list where it lies and reads nothing of the table.
///
/// The list stands in the part of the title's list it was built in
/// ([`State::replay`]), in the host list it was built for (its words lie in
/// that list's scratch memory and name the slots it holds), while the state
/// is live as it was then ([`State::live`]: the staged slots it names stay
/// what they show), for the view heap it names slots
/// of, and for a persistent table while nothing wrote into the table
/// (`crate::tablefill::writes`); otherwise it is built again.
///
/// The list's words are the table's: every stage that reads the table reads
/// them (or its own copy of them with some entries replaced,
/// [`State::stage_lists`]). Making an entry's memory readable is the
/// reading stage's work, done for the entries that stage names or selects
/// and no others (a table holds views its stages do not all read, and a
/// view with no steady answer is made readable at every use); an entry
/// named by its bytes' place has the list's read of the fed heap noted at
/// the build, whoever reads it ([`bytes_word`]). So each entry keeps whether that work is
/// owed ([`OWED`]): not done yet, or done with no steady answer (`readable`:
/// unordered access through a copy whose writes do not stay, a view the
/// title placed, a depth texture, unordered access to a texture), and how
/// long the work done stands ([`Lasts`], at [`LASTS_SHIFT`]). A bind does
/// it for the owed entries its stage reads, through the entry's view with
/// nothing taken ([`State::read_entry`]), and reads nothing else; with no
/// entry owed (`owed`), it reads no entry at all. Which those are it finds
/// without a look at the table's other entries: the owed entries are bits
/// by slot (`owing`), and so are the entries a stage names
/// (`TablePlan::named_bits`).
///
/// What undoes that work is an event of the host list, told by the counts
/// the state keeps: the list's bits of buffer views or of texture views
/// emptied ([`Seen`]), after which the work of the entries that lasts
/// until then ([`Lasts::Counts`]) is owed again; a write lock on a buffer
/// object opened, after which the work of the entries of buffer objects'
/// copies is ([`Lasts::Opening`]); and a staged view's slot that may have
/// moved (`stage::moved`), after which the entries are taken again by the
/// function that built them. An entry whose copy's card buffer is the
/// layer's ([`Lasts::List`]) owes nothing more while the list stands: the
/// host list holds the copy, which is all it needs of it.
///
/// A transient table is filled anew for nearly every draw, and most of a
/// fill's records are those of the fill before at the same root slot (the
/// title's flush fills a table whole when one of its slots was bound). So
/// where the list of the fill before would stand but for the new fill, the
/// new list is built from it ([`State::stand`]): an entry whose record's
/// 32 bytes are the ones its word was found from keeps its word, its owed
/// work and how long that lasts, exactly as in a list that stands. The
/// others are found as a build finds them; so is a constant view whose
/// place holds bytes taken when it was made (a copy on the card, scratch
/// memory): only constants the card reads in place are carried, since a
/// fill is at another point of the list than the fill before. A single
/// slot of the list's own is taken again for the same record, as at a walk
/// again. A list no word of which changed keeps its place too.
#[derive(Default)]
struct Built {
    /// It holds a list.
    made: bool,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// The table's size in slots.
    count: u32,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// How many of `entries` are [`OWED`], and which, a bit by the entry's
    /// slot of the table.
    owed: u32,
    owing: Vec<u64>,
    /// By slot of the table, its entry's place in `entries` plus one (0: the
    /// layout names none there).
    at: Vec<u16>,
    /// The list: a word per slot, at least one.
    words: Vec<u32>,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<TableSlot>,
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
    /// A transient table's, for a build from the list of the fill before
    /// at this root slot ([`State::stand`]): whether a list stood here when
    /// the fill now bound was bound ([`State::set_table`]), the layout the
    /// list was built from, and by entry the 32 bytes of the record its
    /// word was found from (none past the heap's end).
    prior: bool,
    layout: u64,
    layout_header: u64,
    records: Vec<Option<[u64; 4]>>,
    /// The entries and the bytes' slots of the list before, while a build
    /// reads them (kept for their room).
    before: Vec<u32>,
    before_bytes: Vec<TableSlot>,
    /// During the bind that built the list from the list before: the
    /// entries the build found anew, a bit by the entry's slot of the table
    /// (their work was done by the build; the carried ones' is owed work).
    found: Vec<u64>,
}

/// The counts a list's entries were walked under ([`Built`]):
/// `stage::moved`, and [`Seen`]'s of the bits of buffer views, of texture
/// views and of buffer objects' views emptied.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    moved: u64,
    buffers: u64,
    textures: u64,
    objects: u64,
}

/// The entries of a table a stage reads: those it names (`TablePlan::named`,
/// by entry, and as bits) and those a bind selects beside them (by a root
/// constant, or moved halves through), in order.
#[derive(Clone, Copy)]
struct Reads<'a> {
    named: &'a [Option<ResourceType>],
    bits: &'a [u64],
    picks: &'a [u32],
}

impl Reads<'_> {
    fn names(&self, k: u32) -> bool {
        self.named.get(k as usize).is_some_and(Option::is_some)
    }

    fn has(&self, k: u32) -> bool {
        self.names(k) || self.picks.binary_search(&k).is_ok()
    }
}

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
#[derive(Default)]
struct SlotTable {
    table: u64,
    described: Described,
    built: Box<Built>,
}

/// Max capacity kept per vector inside a [`Built`] across list resets.
const BUILT_KEEP_BYTES: usize = 4 << 10;
/// Max recycled [`Built`] boxes kept per idle [`State`].
const BUILT_POOL_MOST: usize = 8;

fn reuse_built_vec<T>(v: &mut Vec<T>) {
    if v.capacity().saturating_mul(std::mem::size_of::<T>()) > BUILT_KEEP_BYTES {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

impl Built {
    /// Empties the built list and drops oversized per-vector capacities so
    /// idle command lists do not retain megabytes of descriptor-table scratch.
    fn reuse(&mut self) {
        self.made = false;
        self.prior = false;
        self.owed = 0;
        reuse_built_vec(&mut self.entries);
        reuse_built_vec(&mut self.owing);
        reuse_built_vec(&mut self.at);
        reuse_built_vec(&mut self.words);
        reuse_built_vec(&mut self.bytes);
        reuse_built_vec(&mut self.records);
        reuse_built_vec(&mut self.before);
        reuse_built_vec(&mut self.before_bytes);
        reuse_built_vec(&mut self.found);
    }
}

impl SlotTable {
    fn forget(&mut self) {
        self.table = 0;
        self.described = Described::None;
        self.built.reuse();
    }
}

/// What an entry's word in a list is, for a walk again of the list
/// ([`State::list_entry`]): a staged view's slot or the null slot, found
/// again at every walk; or the list's own, which stands: a single slot
/// with a view of the entry's record made in it, a single slot with the
/// null view made for a view staging refused, the place of a constant
/// view's constants or of a view's bytes ([`bytes_word`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Own {
    None = 0,
    View = 1,
    Refused = 2,
    Place = 3,
}

const OWN_SHIFT: u32 = 30;
/// In an entry of [`Built::entries`]: making its memory readable is owed at
/// its next read by a stage ([`Built`]).
const OWED: u32 = 1 << 29;
/// In an entry of [`Built::entries`]: where its [`Lasts`] is (two bits).
const LASTS_SHIFT: u32 = 27;

/// How long the work of making an entry's memory readable stands in its
/// list ([`Built`], [`Seen`]): until the list's bits of the view's kind are
/// emptied (a mirrored copy, a texture); until a write
/// lock on a buffer object opens (a buffer object's copy, whose read under
/// an open lock the list must note, `crate::bufobj::opened`); while the
/// list stands (a copy whose card buffer is the layer's, held by the list;
/// a constant view's place; the null slot).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Lasts {
    Counts = 0,
    Opening = 1,
    List = 2,
}

impl Lasts {
    fn of(entry: u32) -> Lasts {
        match entry >> LASTS_SHIFT & 3 {
            1 => Lasts::Opening,
            2 => Lasts::List,
            _ => Lasts::Counts,
        }
    }
}

impl Own {
    fn of(entry: u32) -> Own {
        match entry >> OWN_SHIFT {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            _ => Own::None,
        }
    }
}

/// An entry of a list ([`State::list_entry`]): its word, whether its
/// memory's work is owed again at its next use, how long the work done
/// stands, and what the word is.
struct Entry {
    word: u32,
    owed: bool,
    lasts: Lasts,
    own: Own,
}

/// Where a table's list is, for [`State::built_mut`]: in the root slot,
/// or the state's for a persistent table.
#[derive(Clone, Copy)]
enum At {
    Slot(u8),
    Persistent(u32),
}

/// Where a stage's bind reads a table's list ([`State::table_lists`]): the
/// root parameter, the list's words (the table's, or the stage's own: the
/// table's with unsigned twins in place, or longer than the table), and
/// where they lie.
struct Placed {
    slot: u8,
    source: Source,
    len: usize,
    chunk: usize,
    offset: u64,
}

#[derive(Clone, Copy)]
enum Source {
    Table(At),
    /// From this word of `Scratch::words` on.
    Own(usize),
}

/// Packed 2-bit raw-view shift (`shift >> 2` for shifts `4, 8, 12`) in bits
/// `28..29` of a non-`BYTES_IN_HEAP` `t252` (`SLOT_TABLES`) word. Bit 31
/// (`BYTES_IN_HEAP` / `CONSTANTS_IN_HEAP`) is unchanged; bit 30 is always 0.
const PACKED_SHIFT_MASK: u32 = 0x3000_0000;
/// Host descriptor slot mask for a non-`BYTES_IN_HEAP` `t252` word (bits `0..27`).
const PACKED_SLOT_MASK: u32 = 0x0FFF_FFFF;

#[inline]
fn pack_shift_into_word(word: u32, shift: u32) -> u32 {
    if word & larp_shader::emit::BYTES_IN_HEAP != 0 {
        return word;
    }
    let slot = word & PACKED_SLOT_MASK;
    if shift != 0 && shift <= 12 && (shift & 3) == 0 {
        slot | ((shift >> 2) << 28)
    } else {
        slot
    }
}

#[inline]
fn pack_table_word(word: u32, host: &crate::descriptor::host::HostHeap) -> u32 {
    if word & larp_shader::emit::BYTES_IN_HEAP != 0 {
        return word;
    }
    let slot = word & PACKED_SLOT_MASK;
    pack_shift_into_word(slot, host.shift_of(slot))
}

#[inline]
fn table_word_slot(word: u32) -> u32 {
    debug_assert_eq!(word & larp_shader::emit::BYTES_IN_HEAP, 0);
    word & PACKED_SLOT_MASK
}

#[inline]
fn has_packed_shift(words: &[u32]) -> bool {
    words.iter().any(|&w| (w & larp_shader::emit::BYTES_IN_HEAP) == 0 && (w & PACKED_SHIFT_MASK) != 0)
}

#[inline]
fn strip_table_word_shift(word: u32) -> u32 {
    if word & larp_shader::emit::BYTES_IN_HEAP == 0 {
        word & PACKED_SLOT_MASK
    } else {
        word
    }
}

#[inline]
fn strip_table_words_shifts(words: &mut [u32]) {
    for w in words {
        *w = strip_table_word_shift(*w);
    }
}

/// The staged slots (`crate::descriptor::stage::numbered`) a draw state's
/// tables named in its host list, a bit each: named (the state's lists
/// named the slot since it was made live, [`State::live`]), and made
/// readable with nothing left to do at a later use in the list
/// ([`Steady`]). A slot named is the same view, of the same copy, while the
/// state stays live, so the bits are emptied when it is made live again (a
/// new serial); the made-readable bits also at another host list (a
/// reset, a cut). Within the list: the bits of a copy whose card buffer is
/// the layer's (`owned_read`, `owned_write`) stand, as the list holds the
/// copy; those of a buffer object's copy (`object_read`) are emptied when
/// a write lock on an object has opened since (`crate::bufobj::opened`,
/// looked at before a bind's first entry); those of the other buffer
/// views when the list's refreshes are emptied (a title copy,
/// `HostList::refresh_key`); the textures' when a texture of the list goes
/// from another use to one that writes it (`HostList::texture_writes`).
#[derive(Default)]
struct Seen {
    /// The state's serial in the order of lists the bits stand under.
    live: u64,
    list: u64,
    refresh: u64,
    textures: u64,
    /// `crate::bufobj::opened` as last looked at.
    opened: u64,
    named: Bits,
    /// Buffer views ready for a read, for unordered access; texture views
    /// ready for a read.
    read: Bits,
    write: Bits,
    texture: Bits,
    /// Buffer views of a copy whose card buffer is the layer's, held by the
    /// list: ready for a read, for any use (the fed heap's, whose shader
    /// writes stay in it).
    owned_read: Bits,
    owned_write: Bits,
    /// Buffer views of a buffer object's copy ready for a read.
    object_read: Bits,
    /// How often the buffer views' bits (`read`, `write`), the texture
    /// views' (`texture`) and the buffer objects' (`object_read`) were
    /// emptied, each with `named` too: while one stands, every bit of its
    /// kind set since stays set ([`Counts`]).
    buffers_emptied: u64,
    textures_emptied: u64,
    objects_emptied: u64,
}

/// What a later use of a view made readable needs in the same list
/// (`readable`'s answer): nothing until the list's refreshes are emptied, for
/// a read ([`Steady::Read`]) or any use ([`Steady::Any`]: a view of
/// nothing); nothing while the
/// list stands, for a read or (`writes`: the fed heap's) any use
/// ([`Steady::Held`]: a copy whose card buffer is the layer's, which the
/// list holds); nothing until a write lock on a buffer object opens, for a
/// read ([`Steady::Object`]); nothing until a texture of the list is
/// written, for a read ([`Steady::Texture`]).
#[derive(Clone, Copy)]
enum Steady {
    Read,
    Any,
    Held { writes: bool },
    Object,
    Texture,
}

impl Steady {
    fn lasts(self) -> Lasts {
        match self {
            Steady::Read | Steady::Any | Steady::Texture => Lasts::Counts,
            Steady::Held { .. } => Lasts::List,
            Steady::Object => Lasts::Opening,
        }
    }
}

impl Seen {
    fn clear(&mut self) {
        (self.live, self.list, self.refresh, self.textures) = (0, 0, 0, 0);
        self.named.clear();
        self.empty_list_bits();
    }

    /// Every made-readable bit, at another host list or serial.
    fn empty_list_bits(&mut self) {
        self.read.clear();
        self.write.clear();
        self.texture.clear();
        self.owned_read.clear();
        self.owned_write.clear();
        self.object_read.clear();
        self.buffers_emptied += 1;
        self.textures_emptied += 1;
        self.objects_emptied += 1;
    }

    /// Before a bind of `list`'s tables, the state live with serial `live`.
    fn begin(&mut self, list: &HostList, live: u64) {
        if self.live != live {
            self.clear();
            self.live = live;
        }
        let id = list.id();
        if self.list != id {
            self.list = id;
            self.empty_list_bits();
            self.refresh = list.refresh_key().1;
            self.textures = list.texture_writes();
        }
    }

    /// Whether slot `n`'s view was made readable for a use of `kind` in
    /// `list`, with nothing left to do now, and how long that stands;
    /// `texture`: it views a texture.
    fn ready(&mut self, list: &HostList, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        if texture {
            (kind == ResourceType::Srv && {
                self.textures_now(list);
                self.texture.test(n)
            })
            .then_some(Lasts::Counts)
        } else if kind == ResourceType::Uav {
            if self.owned_write.test(n) {
                return Some(Lasts::List);
            }
            self.refreshes_now(list);
            self.write.test(n).then_some(Lasts::Counts)
        } else {
            if self.owned_read.test(n) {
                return Some(Lasts::List);
            }
            if self.object_read.test(n) {
                return Some(Lasts::Opening);
            }
            self.refreshes_now(list);
            self.read.test(n).then_some(Lasts::Counts)
        }
    }

    /// Slot `n`'s view was made readable in `list`, `steady` so.
    fn made_ready(&mut self, list: &HostList, n: usize, steady: Steady) {
        match steady {
            Steady::Held { writes } => {
                self.owned_read.set(n);
                if writes {
                    self.owned_write.set(n);
                }
            }
            Steady::Object => self.object_read.set(n),
            Steady::Read | Steady::Any => {
                self.refreshes_now(list);
                self.read.set(n);
                if matches!(steady, Steady::Any) {
                    // (A view of nothing is a texture view to `quick` too.)
                    self.textures_now(list);
                    self.write.set(n);
                    self.texture.set(n);
                }
            }
            Steady::Texture => {
                self.textures_now(list);
                self.texture.set(n);
            }
        }
    }

    fn refreshes_now(&mut self, list: &HostList) {
        let epoch = list.refresh_key().1;
        if epoch != self.refresh {
            self.refresh = epoch;
            self.read.clear();
            self.write.clear();
            self.buffers_emptied += 1;
        }
    }

    fn textures_now(&mut self, list: &HostList) {
        let writes = list.texture_writes();
        if writes != self.textures {
            self.textures = writes;
            self.texture.clear();
            self.textures_emptied += 1;
        }
    }

    /// Before a bind's first entry (and only then: an ask of a buffer
    /// object's copy at that bind saw every lock this count includes).
    fn objects_now(&mut self) {
        let opened = crate::bufobj::opened();
        if opened != self.opened {
            self.opened = opened;
            self.object_read.clear();
            self.objects_emptied += 1;
        }
    }
}

/// A staged entry of a list, for the report's counts (diagnostics builds):
/// its slot answered by the kept views' table, by the slot its record
/// carried, by the fallback (the binding thread's views of per-frame
/// memory, the views of placed memory kept by address), made now; the
/// list's first sight of the slot, a later one.
#[derive(Clone, Copy)]
enum Sight {
    Table,
    Carried,
    Fallback,
    Made,
    First,
    Repeat,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
fn count_view(sight: Sight) {
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SIGHTS + sight as usize, 1);
}

/// Bits by number, grown as set; emptied by the words set since.
#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    set: Vec<u32>,
}

impl Bits {
    fn test(&self, n: usize) -> bool {
        self.words.get(n / 64).is_some_and(|w| w & 1 << (n % 64) != 0)
    }

    fn set(&mut self, n: usize) {
        let at = n / 64;
        if at >= self.words.len() {
            self.words.resize(at + 1, 0);
        }
        if self.words[at] == 0 {
            self.set.push(at as u32);
        }
        self.words[at] |= 1 << (n % 64);
    }

    fn clear(&mut self) {
        for at in self.set.drain(..) {
            self.words[at as usize] = 0;
        }
    }
}

/// Single dynamic slots a list takes at a time (`State::single`).
const SINGLES_AT_ONCE: u32 = 16;

/// The most entries a table's list has: a selected entry past it (an index
/// from a root constant) is not written.
const LIST_MOST: u32 = 1 << 14;

/// How many of the entries of `table`, a handle that lies in `heap`
/// ([`crate::descriptor::Heap::index`]), lie in the heap: the first so
/// many. Entry k, at `table` + 32·k, is at or past the heap's start as
/// `table` is, so it lies in the heap exactly when it is below the heap's
/// end ([`crate::descriptor::Heap::end`]): when k < ceil((end − table) / 32).
/// Found once for a table, so that no entry's test divides; past these, an
/// entry has no record (`State::list_entry` names the null slot).
fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table).div_ceil(32)).unwrap_or(u32::MAX)
}

/// A table's constant view of `size` bytes at `address` inside a piece
/// (`crate::pieces`), not on 256 bytes of its buffer: where no program was
/// declared to write the piece, its bytes are its system copy's, read into
/// the list's scratch memory now, and the view reads them there. A piece's
/// system copy is final while the piece lives (a placed buffer's from its
/// place to its release; a vertex copy is not filled again after a bind).
/// None where a program was declared to write it (the card's bytes are not
/// the system copy's) or with no scratch memory: the copy on the card is
/// kept.
fn piece_constants(list: &HostList, address: u64, size: u32) -> Option<Constants> {
    let Some(from) = crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants) else {
        crate::host::CARD_CONSTANTS[10].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let Some((buffer, offset, _, to)) = list.scratch_view(u64::from(size)) else {
        crate::host::CARD_CONSTANTS[11].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    // SAFETY: `size` bytes of the list's scratch memory, which it holds
    // until its reset.
    let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
    if !crate::host::read_title(from as *const u8, into) {
        return None;
    }
    Some(Constants::At(buffer.to_owned(), offset))
}

/// Where a draw reads the constants of a table's constant view
/// ([`table_constants`]).
enum Constants {
    /// In the heap view (`HostHeap::heap_view`), at this offset in units of
    /// 16 bytes: the card reads the fed heap's bytes where they are.
    InHeap(u32),
    /// At this byte of a buffer of the host's, on 256 bytes with room for
    /// the view: a raw view is made of them at a slot of the list's own.
    At(ID3D12Resource, u64),
}

/// Where a table's constant view of `size` bytes at `address` reads its
/// constants for a draw of `list`: in the heap view of `host`, the title's
/// graphics heap fed in the card's memory; the copy on the card where
/// flights write them; the host copy of memory the GPU owns (inside a
/// piece, off 256 bytes: the list's scratch memory, filled now from the
/// piece's system copy); else the list's scratch memory, filled
/// when it is submitted (none without scratch memory).
fn table_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    address: u64,
    size: u32,
) -> Option<Constants> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    // Fed in the card's memory (`crate::heapfeed`): read where it is, at its
    // offset in the heap view. Its bytes are complete before the list is
    // closed (announced before, and the list's submission goes behind their
    // copies). The ask for its refresh moves no bytes: the submission reads
    // it as the list's read of that memory.
    if crate::heapfeed::holds(address, u64::from(size))
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && shadow.fed()
    {
        if let Some(units) = host.heap_view(address, size) {
            shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
            #[cfg(feature = "diagnostics")]
            crate::host::CONSTANTS_IN_PLACE.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OFF_256, u64::from(!address.is_multiple_of(256)));
            return Some(Constants::InHeap(units));
        }
        // No heap view: on 256 bytes with the view's room, bound in the card
        // buffer where it is, as a root view is; else filled from title
        // memory below.
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
            return Some(Constants::At(shadow.buffer.clone(), offset));
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_NOT_VIEWED, 1);
    }
    // Memory whose bytes are in a buffer on the card (what flights' shaders
    // write, or memory the GPU owns): read there. On 256 bytes with the
    // view's room they are read where they are, as the console reads them
    // and as a root view is (`root_view`): the title's barriers order the
    // read behind the write. Elsewhere the bytes are copied on the card
    // into the list's constants buffer, a copy between two transitions
    // behind a wait for every earlier store; or, inside a piece no program
    // writes, read on the CPU from its system copy.
    let on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, which: usize| {
        shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
        let gpu = shadow.gpu(address);
        let reason = if !gpu.is_multiple_of(256) {
            if address.is_multiple_of(256) {
                crate::host::CARD_CONSTANTS[7].fetch_add(1, Ordering::Relaxed);
            }
            // Inside a piece: its system copy's bytes, read on the CPU with
            // no copy on the card where no program writes the piece
            // ([`piece_constants`]).
            if shadow.pieces_buffer() {
                crate::host::CARD_CONSTANTS[8].fetch_add(1, Ordering::Relaxed);
                if let Some(at) = piece_constants(list, address, size) {
                    crate::host::CARD_CONSTANTS[9].fetch_add(1, Ordering::Relaxed);
                    return Some(at);
                }
            }
            crate::host::CARD_CONSTANTS[which + 1].fetch_add(1, Ordering::Relaxed);
            "not on 256 bytes of the host buffer"
        } else if shadow.room(address) < u64::from(size).next_multiple_of(256) {
            crate::host::CARD_CONSTANTS[which + 2].fetch_add(1, Ordering::Relaxed);
            "no room for the view in the host buffer"
        } else if let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256)) {
            crate::host::CARD_CONSTANTS[which].fetch_add(1, Ordering::Relaxed);
            return Some(Constants::At(shadow.buffer.clone(), offset));
        } else {
            "not on 256 bytes of the host buffer's own bytes"
        };
        // The first copies in each 64 KiB of title memory, named: what the
        // title keeps there says what would let the view be bound.
        static NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        let (start, len) = shadow.span();
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        if named.len() < 32 && !named.contains(&(address >> 16)) {
            named.push(address >> 16);
            tracing::debug!(
                "constant view: copied on the card ({reason}): title {address:#x}, {size} bytes, {:#x} bytes into \
                 the copy of {start:#x}+{len:#x}",
                address - start,
            );
        }
        drop(named);
        list.card_constants_at(shadow, address, u64::from(size)).map(|(buffer, at)| Constants::At(buffer, at))
    };
    if crate::host::late()
        && crate::host::flights_write(address as usize, address as usize + size as usize)
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && !shadow.writes_stay()
        && crate::host::flights_write_only(&shadow, address as usize, address as usize + size as usize)
        && let Some(at) = on_card(&shadow, 0)
    {
        return Some(at);
    }
    if (crate::regions::owned(address as usize, size as usize) || crate::pieces::holds(address, u64::from(size)))
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && shadow.owned()
        && let Some(at) = on_card(&shadow, 3)
    {
        return Some(at);
    }
    if crate::regions::touches_owned(address as usize, size as usize) {
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
    }
    let (buffer, offset, _, to) = list.scratch_view(u64::from(size))?;
    list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::CONSTANTS_FILLED, 1);
    Some(Constants::At(buffer.to_owned(), offset))
}

/// Diagnostics: the hash of the program of `pipeline` translated as `t`.
#[cfg(feature = "diagnostics")]
fn program_of(pipeline: usize, t: &crate::pipeline::Translated) -> String {
    crate::pipeline::host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map_or_else(|| "?".to_owned(), |s| s.shader.hash.to_string())
}

/// Draws recorded on the host GPU by the lists closed so far ([`DrawCounts`]).
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// Draws and dispatches dropped since the last [`take_dropped`].
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Draws that recorded their vertex buffers or index buffer on the host
/// list, and draws that found both as recorded ([`State::input_buffers`]).
#[cfg(feature = "diagnostics")]
static INPUT_SETS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The diagnostics report's line of [`INPUT_SETS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frames: f64) {
    let n = |k: usize| INPUT_SETS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!(
        "vertex and index buffers per frame: draws that recorded them on their host list {:.0}, draws that found them as \
         recorded {:.0}",
        n(0),
        n(1)
    );
}
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
const SWEEP_PASSES: usize = 16;

/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
struct Picked<T = crate::shadow::Shadow> {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    copy: Option<(std::sync::Arc<T>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    watch: (u64, u64),
    /// The view table's entry the slot's record names, if it names one.
    entry: Option<u32>,
}

impl<T> Picked<T> {
    fn same(&self, other: &Self) -> bool {
        self.entry == other.entry
            && self.watch == other.watch
            && match (&self.copy, &other.copy) {
                (None, None) => true,
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(&a.0, &b.0) && a.1 == b.1 && a.2 == b.2,
                _ => false,
            }
    }
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
struct Picks<T = crate::shadow::Shadow> {
    passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    seq: u64,
    ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    cursor: u32,
    slots: crate::host::FastMap<u32, Picked<T>>,
    /// (entry, slot) of the slots whose record names a table entry.
    by_entry: std::collections::BTreeSet<(u32, u32)>,
    /// The slots of each watched range, bucketed by span size and starting block.
    by_watch: WatchIndex,
    /// Per host copy that slots' views read (by the copy's address): what
    /// they read of it ([`Span`]). Kept as slots are taken and put: a pass
    /// refreshes each copy over the span its views cover, and working the
    /// spans out from every slot at every pass was most of the pass (some
    /// 80,000 slots for 6,400 copies, each hashed into a map made anew).
    spans: crate::host::FastMap<usize, Span<T>>,
    /// The slots whose view reads a copy.
    views: u32,
    /// Monotonic generation bumped whenever a span is added or widens, so
    /// subsequent submissions in the same epoch can attach only newly grown spans.
    generation: u64,
    /// Cached snapshot of `(shadow, min_from, max_to, generation)` for every entry in
    /// `spans`. Adding/removing a copy or moving an outer endpoint clears
    /// the cache immediately. A pass already using the old slice owns its own reference.
    published: Option<std::sync::Arc<[(std::sync::Arc<T>, u64, u64, u64)]>>,
}

impl<T> Default for Picks<T> {
    fn default() -> Self {
        Self {
            passes: 0,
            seq: 0,
            ended: 0,
            #[cfg(feature = "diagnostics")]
            cursor: 0,
            slots: Default::default(),
            by_entry: Default::default(),
            by_watch: Default::default(),
            spans: Default::default(),
            views: 0,
            generation: 0,
            published: None,
        }
    }
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
struct Span<T = crate::shadow::Shadow> {
    shadow: std::sync::Arc<T>,
    from: std::collections::BTreeMap<u64, u32>,
    to: std::collections::BTreeMap<u64, u32>,
    min_from: u64,
    max_to: u64,
    generation: u64,
}

/// Monotonic per-frame gate for [`State::heap_buffers`]: `0` means no pass has
/// been claimed yet and `frame + 1` stamps `frame`, so out-of-order recorder
/// arrivals (`11, 10, 11`) cannot regress the gate and re-admit a frame.
/// `saturating_add(1)` gives both `u64::MAX - 1` and `u64::MAX` the stamp
/// `u64::MAX`, which is admitted once.
///
/// The winning recorder claims `frame` atomically before acquiring
/// `WHOLE_PASS`, so same-frame sibling recording threads return immediately
/// instead of stalling on `WHOLE_PASS` while the pass sweeps descriptors and
/// queues refreshes on the winning list. `WHOLE_PASS` still serializes
/// overlapping passes from different frames, and `completed` lets a delayed
/// earlier frame skip if a newer frame already finished while it waited.
struct HeapPass<'a> {
    completed: &'a AtomicU64,
    stamp: u64,
    _lock: std::sync::MutexGuard<'a, ()>,
}

impl<'a> HeapPass<'a> {
    fn begin(
        claimed: &AtomicU64,
        completed: &'a AtomicU64,
        lock: &'a Mutex<()>,
        frame: u64,
    ) -> Option<Self> {
        let stamp = frame.saturating_add(1);
        if claimed.load(Ordering::Acquire) >= stamp {
            return None;
        }
        if claimed.fetch_max(stamp, Ordering::AcqRel) >= stamp {
            return None;
        }
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        // A strictly newer frame may have claimed and finished while we waited
        // for `lock`; skip the obsolete earlier frame rather than running it
        // after a newer pass.
        (completed.load(Ordering::Relaxed) < stamp).then_some(Self {
            completed,
            stamp,
            _lock: guard,
        })
    }

    fn finish(self) {
        self.completed.fetch_max(self.stamp, Ordering::Release);
    }
}

/// Returns true when a heap-pass slot was NOT written since the last pass,
/// its previously watched range `[watch.0, watch.1)` now overlaps a GPU-owned
/// (`taken`) buffer (e.g. a newly sized UAV buffer after a renderer reset,
/// #3064), and no registered buffer covers that range. Skipping `host.mirror`
/// and `buffer_copy_watched` for such untouched pre-reset slots avoids
/// creating/refreshing stale 4 MiB loose windows over GPU-owned memory; if the
/// title writes the slot again (`was_written == true`), it mirrors normally.
fn should_skip_stale_taken_slot(
    was_written: bool,
    watch: (u64, u64),
    touches_taken: impl FnOnce() -> bool,
    has_registered: impl FnOnce() -> bool,
) -> bool {
    if was_written || watch.1 <= watch.0 {
        return false;
    }
    touches_taken() && !has_registered()
}

#[cfg(test)]
mod stale_taken_slot_tests {
    use super::{Picked, Picks, should_skip_stale_taken_slot};
    use std::sync::Arc;

    #[test]
    fn skips_untouched_slot_overlapping_taken_without_registered_buffer() {
        assert!(should_skip_stale_taken_slot(false, (0x1000, 0x2000), || true, || false));
    }

    #[test]
    fn preserves_actively_written_slot_without_checking_taken() {
        let mut checked_taken = false;
        let mut checked_reg = false;
        let skip = should_skip_stale_taken_slot(
            true,
            (0x1000, 0x2000),
            || {
                checked_taken = true;
                true
            },
            || {
                checked_reg = true;
                false
            },
        );
        assert!(!skip);
        assert!(!checked_taken);
        assert!(!checked_reg);
    }

    #[test]
    fn preserves_slot_when_registered_buffer_covers_range() {
        assert!(!should_skip_stale_taken_slot(false, (0x1000, 0x2000), || true, || true));
    }

    #[test]
    fn preserves_slot_when_range_does_not_touch_taken_without_locking_buffers() {
        let mut checked_reg = false;
        let skip = should_skip_stale_taken_slot(
            false,
            (0x1000, 0x2000),
            || false,
            || {
                checked_reg = true;
                false
            },
        );
        assert!(!skip);
        assert!(!checked_reg);
    }

    #[test]
    fn skipped_slot_keeps_its_watch_without_retaining_a_copy_and_rechecks_on_rewrite_or_registration() {
        let mut picks = Picks::<u32>::default();
        let watch = (0x3000, 0x4000);
        picks.update(7, Some(Picked { copy: Some((Arc::new(1), watch.0, watch.1)), watch, entry: None }));
        assert_eq!(picks.published_spans().len(), 1);
        for _ in 0..2 {
            assert!(picks.defer_taken(7, false, |from, to| (from, to) == watch, |_, _| false, || unreachable!()));
            assert!(picks.published_spans().is_empty());
            assert_eq!(picks.views, 0);
            assert_eq!(picks.slots[&7].watch, watch);
        }
        assert!(!picks.defer_taken(7, true, |_, _| unreachable!(), |_, _| unreachable!(), || unreachable!()));
        assert!(!picks.defer_taken(7, false, |_, _| true, |_, _| true, || unreachable!()));
    }

    #[test]
    fn table_backed_placed_slot_defers_only_while_the_record_still_names_a_live_placed_buffer() {
        let watch = (0x3000, 0x4000);
        let mut picks = Picks::<u32>::default();
        picks.update(7, Some(Picked { copy: None, watch, entry: Some(4) }));
        assert!(picks.by_entry.contains(&(4, 7)));
        assert!(picks.defer_taken(7, false, |_, _| true, |_, _| false, || true));
        assert!(!picks.defer_taken(7, false, |_, _| true, |_, _| false, || false));
        picks.update(7, None);
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch.is_empty());
    }

    #[test]
    fn released_taken_range_names_the_deferred_slot_on_the_next_incremental_pass() {
        // The shadow table row can already be gone when the title releases the ownership range.
        let start = 0x5771_0000_2000usize;
        let watch = (start as u64 - 16, start as u64 + 32);
        let mut picks = Picks::<u32>::default();
        picks.update(7, Some(Picked { copy: Some((Arc::new(1), watch.0, watch.1)), watch, entry: None }));
        picks.update(8, Some(Picked { copy: None, watch: (watch.1, watch.1 + 32), entry: None }));
        assert!(crate::regions::take(start, 16));
        let taken = |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize);
        assert!(picks.defer_taken(
            7,
            false,
            taken,
            |from, to| crate::shadow::has_registered(from, to - from),
            || unreachable!(),
        ));
        assert!(picks.published_spans().is_empty());
        let seq = crate::descriptor::stage::seq();
        crate::wcheap::released(start, 0);
        let changes = crate::descriptor::stage::changes_in(seq, crate::descriptor::stage::seq()).unwrap();
        let mut slots = Vec::new();
        picks.name_changed(&mut slots, changes);
        assert_eq!(slots, [7]);
        for slot in slots {
            if !picks.defer_taken(slot, false, taken, |_, _| unreachable!(), || unreachable!()) {
                picks.update(slot, Some(Picked { copy: Some((Arc::new(2), watch.0, watch.1)), watch, entry: None }));
            }
        }
        let spans = picks.published_spans();
        assert_eq!(spans.len(), 1);
        assert_eq!((*spans[0].0, spans[0].1, spans[0].2), (2, watch.0, watch.1));
    }
}

/// Per host view heap: what each slot's buffer view reads, kept from pass to
/// pass ([`Picks`]). A heap's entry is dropped with the heap
/// ([`forget_heap`]). Without that, entries for destroyed heaps outlive them
/// for the run, and a recycled `HostHeap` address would reuse stale passes,
/// slots, spans and copies — the stale state is the worse half of the bug.
static HEAP_PICKS: std::sync::Mutex<Option<std::collections::HashMap<usize, Picks>>> =
    std::sync::Mutex::new(None);

/// Leaf-lock registry of live `(HostHeap ptr, descriptor::Heap ptr)` pairs seen
/// by `heap_buffers` for submit-time and helper pre-warm resolution (`A2+C1`).
///
/// Lock invariant: `HEAPS_PICKED` is strictly a leaf lock. `forget_heap_at`
/// removes `host_ptr` from `HEAPS_PICKED` *before* acquiring `HEAP_PICKS`,
/// while `resolve_heap_views` holds `HEAP_PICKS` *before* reading `HEAPS_PICKED`.
/// Therefore `Heap::drop` blocks on `HEAP_PICKS` until any in-flight resolve finishes.
static HEAPS_PICKED: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Snapshot produced by [`resolve_heap_views`] before the submission lock is taken.
pub(crate) struct HeapReady {
    pub(crate) host: usize,
    pub(crate) spans: std::sync::Arc<[(std::sync::Arc<crate::shadow::Shadow>, u64, u64, u64)]>,
    pub(crate) newest: u64,
}

/// Whether heap-indexed buffer view refreshes run via helper pre-warm + submit
/// delta attachment (`LARP_HEAP_VIEWS_SUBMIT`, default ON; `0` restores the
/// legacy recording-thread `HeapPass` path).
pub(crate) fn heap_views_submit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_HEAP_VIEWS_SUBMIT").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "FALSE" | "OFF")
        )
    })
}

fn register_picked_heap(host_ptr: usize, heap_ptr: usize) {
    let mut reg = HEAPS_PICKED.lock().unwrap_or_else(|e| e.into_inner());
    if !reg.iter().any(|&(h, _)| h == host_ptr) {
        reg.push((host_ptr, heap_ptr));
    }
}

/// Drops the per-heap buffer-view cache when a title descriptor heap's
/// `HostHeap` is destroyed (`crate::descriptor::Heap::drop`).
pub(crate) fn forget_heap(host: &crate::descriptor::host::HostHeap) {
    forget_heap_at(std::ptr::from_ref(host) as usize);
}

/// [`forget_heap`] by the address `heap_buffers` keys `Picks` by.
fn forget_heap_at(host_ptr: usize) {
    // 1. Unregister from leaf lock first so no new resolve starts on `host_ptr`.
    HEAPS_PICKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(h, _)| h != host_ptr);
    // 2. Acquire `HEAP_PICKS` (blocks until any in-flight resolve finishes), then
    //    take the entry out and drop it outside the lock.
    let gone = HEAP_PICKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|kept| kept.remove(&host_ptr));
    drop(gone);
    // 3. Clear any submit-side epoch gate for this address before reuse.
    crate::host::forget_heap_gate(host_ptr);
}

static HEAP_KICK_SEQ: AtomicU64 = AtomicU64::new(0);
static HEAP_HELPER: std::sync::OnceLock<std::thread::Thread> = std::sync::OnceLock::new();

/// Wakes the lazy `larp-heap-views` pre-warm thread at each present boundary
/// (`queue.rs`) so descriptor resolution overlaps the next frame's recording.
pub(crate) fn heap_views_kick() {
    if !heap_views_submit() {
        return;
    }
    let has_heaps = !HEAPS_PICKED.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
    if !has_heaps {
        return;
    }
    let thread = HEAP_HELPER.get_or_init(|| {
        std::thread::Builder::new()
            .name("larp-heap-views".into())
            .spawn(|| {
                crate::host::frame_thread();
                let mut seen = 0u64;
                loop {
                    let now = HEAP_KICK_SEQ.load(Ordering::Acquire);
                    if now == seen {
                        std::thread::park();
                        continue;
                    }
                    seen = now;
                    let hosts: Vec<usize> = HEAPS_PICKED
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .iter()
                        .map(|&(h, _)| h)
                        .collect();
                    for host_ptr in hosts {
                        let _ = resolve_heap_views(host_ptr);
                    }
                }
            })
            .expect("spawn larp-heap-views")
            .thread()
            .clone()
    });
    HEAP_KICK_SEQ.fetch_add(1, Ordering::Release);
    thread.unpark();
}

/// Resolves incremental buffer-view changes for all distinct heaps marked on
/// `runs`. Called in `Host::submit` *before* acquiring `submitted`.
pub(crate) fn heap_views_ready(runs: &[&HostList]) -> Vec<HeapReady> {
    let mut hosts: Vec<usize> = Vec::new();
    for run in runs {
        run.marked_heap_hosts(&mut hosts);
    }
    if hosts.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(hosts.len());
    for host_ptr in hosts {
        if let Some(ready) = resolve_heap_views(host_ptr) {
            out.push(ready);
        }
    }
    out
}

/// Runs the incremental `Picks` sweep for `host_ptr` under `HEAP_PICKS` and
/// returns the published span snapshot. Safe to call concurrently from the
/// `larp-heap-views` helper and `Host::submit` (`HEAP_PICKS` serializes them).
fn resolve_heap_views(host_ptr: usize) -> Option<HeapReady> {
    let started = std::time::Instant::now();
    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
    let mut kept = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
    let heap_ptr = HEAPS_PICKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find_map(|&(h, hp)| (h == host_ptr).then_some(hp))?;
    // SAFETY: `host_ptr` was present in `HEAPS_PICKED` while we hold `HEAP_PICKS`,
    // and `Heap::drop` -> `forget_heap_at` blocks on `HEAP_PICKS` before freeing
    // `Heap` or its `HostHeap`. Both pointers stay live until `kept` drops.
    let host = unsafe { &*(host_ptr as *const crate::descriptor::host::HostHeap) };
    let heap = unsafe { &*(heap_ptr as *const crate::descriptor::Heap) };
    let (spans, newest, views, slots_len) =
        sweep_heap_picks(kept.get_or_insert_with(Default::default).entry(host_ptr).or_default(), host, heap);
    drop(kept);
    HEAP_PASS_VIEWS[0].fetch_add(slots_len as u64, Ordering::Relaxed);
    HEAP_PASS_VIEWS[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
    HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
    HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::debug!(
            slots = slots_len,
            views,
            copies = spans.len(),
            mb = spans.iter().map(|s| s.2 - s.1).sum::<u64>() >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views picked by index: those of the heap made ready"
        );
    }
    Some(HeapReady { host: host_ptr, spans, newest })
}

/// Core incremental `Picks` sweep shared by `resolve_heap_views` (A2+C1) and
/// the legacy recording-thread `HeapPass` path (`LARP_HEAP_VIEWS_SUBMIT=0`).
fn sweep_heap_picks(
    picks: &mut Picks,
    host: &crate::descriptor::host::HostHeap,
    heap: &crate::descriptor::Heap,
) -> (std::sync::Arc<[(std::sync::Arc<crate::shadow::Shadow>, u64, u64, u64)]>, u64, u32, usize) {
    let seq = crate::descriptor::stage::seq();
    let ended = crate::descriptor::ended_count();
    let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
    let entries = crate::descriptor::ended_in(picks.ended, ended);
    let mut slots = host.buffer_changes();
    let mut written_slots = slots.clone();
    written_slots.sort_unstable();
    written_slots.dedup();
    let mut why = [0u64; 5];
    let all = match (picks.passes, changes, entries) {
        (1.., Some(changes), Some(entries)) => {
            let written = slots.len();
            for entry in entries {
                slots.extend(picks.by_entry.range((entry, 0)..=(entry, u32::MAX)).map(|&(_, slot)| slot));
            }
            let released = slots.len();
            picks.name_changed(&mut slots, changes);
            why[0] = written as u64;
            why[1] = (released - written) as u64;
            why[2] = (slots.len() - released) as u64;
            false
        }
        _ => {
            slots.extend(host.buffer_slots());
            slots.extend(picks.slots.keys().copied());
            true
        }
    };
    slots.sort_unstable();
    slots.dedup();
    if all {
        why[3] = slots.len() as u64;
    }
    picks.seq = seq;
    picks.ended = ended;
    picks.passes += 1;
    #[cfg(feature = "diagnostics")]
    let named = slots.len();
    #[cfg(feature = "diagnostics")]
    if !all {
        let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
        let swept = host.buffer_slots_from(picks.cursor, share);
        picks.cursor = match swept.last() {
            Some(&last) if swept.len() == share => last.saturating_add(1),
            _ => 0,
        };
        for slot in swept {
            if slots[..named].binary_search(&slot).is_err() {
                slots.push(slot);
            }
        }
        why[4] = (slots.len() - named) as u64;
    }
    for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
        count.fetch_add(n, Ordering::Relaxed);
    }
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    for (n, &index) in slots.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        let swept = (n >= named)
            .then(|| (host.buffer_changed(index), crate::descriptor::stage::seq(), crate::descriptor::ended_count()));
        let handle = heap.handle(index);
        let was_written = written_slots.binary_search(&index).is_ok();
        if picks.defer_taken(
            index,
            was_written,
            |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize),
            |from, to| crate::shadow::has_registered(from, to - from),
            || {
                matches!(
                    handle.and_then(crate::descriptor::view),
                    Some(crate::descriptor::View::Placed(_, resource, _)) if resource[0] == 1
                )
            },
        ) {
            continue;
        }
        let view = handle.and_then(|handle| host.mirror_for_heap_pass(index, handle));
        let now = match (&view, handle) {
            (Some(view), Some(handle)) => {
                if alive
                    && n % 64 == 63
                    && let Some(why) = crate::descriptor::host::device_removed()
                {
                    alive = false;
                    GONE.store(true, Ordering::Relaxed);
                    let last: Vec<String> = slots[n - 63..=n]
                        .iter()
                        .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                        .map(|s| s.chars().take(200).collect())
                        .collect();
                    tracing::error!(why, slot = index, "host device: removed while buffer views of the heap were made; one of: {last:#?}");
                    crate::host::log_removal_context();
                }
                crate::descriptor::host::buffer_copy_watched(view).map(|(found, watch)| {
                    let copy = found.map(|((shadow, address, len), _)| {
                        #[cfg(feature = "diagnostics")]
                        if host.shows(index, &shadow.buffer) == Some(false) {
                            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                        }
                        (shadow.shared(), address, address + len)
                    });
                    Picked { copy, watch, entry: crate::descriptor::entry_at(handle) }
                })
            }
            _ => None,
        };
        #[cfg(feature = "diagnostics")]
        if let Some((written, seq_then, ended_then)) = swept
            && let before = picks.slots.get(&index)
            && let Some(what) = Picks::unheard(before, view.is_some(), now.as_ref())
            && !written
        {
            let watches = [before.map(|p| p.watch), now.as_ref().map(|p| p.watch)];
            let changed = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                let told = joined(told);
                watches.iter().flatten().any(|watch| meets(&told, *watch))
            });
            let released = crate::descriptor::ended_in(ended, ended_then)
                .is_none_or(|gone| before.and_then(|p| p.entry).is_some_and(|entry| gone.contains(&entry)));
            if !changed && !released {
                HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                    const WHAT: [&str; 5] = [
                        "its view had ended",
                        "its memory has no copy any more",
                        "its memory has a copy where it had none",
                        "its memory has another copy",
                        "its view reads another range of the same copy",
                    ];
                    let text: String =
                        view.as_ref().map(|v| format!("{v:?}")).unwrap_or_default().chars().take(200).collect();
                    tracing::warn!(
                        slot = index,
                        found = WHAT[what],
                        watched = ?before.map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                        entry = ?before.and_then(|p| p.entry),
                        view = %text,
                        "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                         first 32 are said)"
                    );
                }
            }
        }
        picks.update(index, now);
    }
    let views = picks.views;
    let newest = picks.generation;
    let spans = picks.published_spans();
    (spans, newest, views, slots.len())
}

impl<T> Picks<T> {
    /// An untouched placed view over GPU-owned memory keeps its watch for the next
    /// change or release, but no copy for the heap pass to refresh.
    fn defer_taken(
        &mut self,
        slot: u32,
        written: bool,
        touches_taken: impl FnOnce(u64, u64) -> bool,
        has_registered: impl FnOnce(u64, u64) -> bool,
        live_table_placed: impl FnOnce() -> bool,
    ) -> bool {
        let Some(pick) = self.slots.get(&slot) else { return false };
        let (from, to) = pick.watch;
        if !should_skip_stale_taken_slot(written, pick.watch, || touches_taken(from, to), || has_registered(from, to)) {
            return false;
        }
        // Large placed addresses can require a table entry. An ended entry or a
        // resource-backed view must still go through the ordinary mirror path.
        if pick.entry.is_some() && !live_table_placed() {
            return false;
        }
        if pick.copy.is_some() {
            self.update(slot, Some(Picked { copy: None, watch: pick.watch, entry: pick.entry }));
        }
        true
    }

    fn name_changed(&self, slots: &mut Vec<u32>, changes: Vec<(u64, u64)>) {
        if changes.is_empty() {
            return;
        }
        let changes = joined(changes);
        self.by_watch.extend_matching(&changes, slots);
    }

    fn take(&mut self, slot: u32) -> Option<Picked<T>> {
        let was = self.slots.remove(&slot)?;
        if let Some(entry) = was.entry {
            self.by_entry.remove(&(entry, slot));
        }
        if let Some((shadow, from, to)) = &was.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = self.spans.get_mut(&key) {
                let mut from_removed = false;
                if let Some(n) = span.from.get_mut(from) {
                    *n -= 1;
                    if *n == 0 {
                        span.from.remove(from);
                        from_removed = true;
                    }
                }
                let mut to_removed = false;
                if let Some(n) = span.to.get_mut(to) {
                    *n -= 1;
                    if *n == 0 {
                        span.to.remove(to);
                        to_removed = true;
                    }
                }
                if span.from.is_empty() {
                    self.spans.remove(&key);
                    self.published = None;
                } else {
                    if from_removed && *from == span.min_from {
                        span.min_from = *span.from.keys().next().unwrap();
                        self.published = None;
                    }
                    if to_removed && *to == span.max_to {
                        span.max_to = *span.to.keys().next_back().unwrap();
                        self.published = None;
                    }
                }
                self.views -= 1;
            }
        }
        self.by_watch.remove(was.watch, slot);
        Some(was)
    }

    fn put(&mut self, slot: u32, picked: Picked<T>) {
        if let Some(entry) = picked.entry {
            self.by_entry.insert((entry, slot));
        }
        if let Some((shadow, from, to)) = &picked.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = self.spans.get_mut(&key) {
                *span.from.entry(*from).or_default() += 1;
                *span.to.entry(*to).or_default() += 1;
                let mut widened = false;
                if *from < span.min_from {
                    span.min_from = *from;
                    widened = true;
                }
                if *to > span.max_to {
                    span.max_to = *to;
                    widened = true;
                }
                if widened {
                    self.generation += 1;
                    span.generation = self.generation;
                    self.published = None;
                }
            } else {
                let mut from_map = std::collections::BTreeMap::new();
                from_map.insert(*from, 1);
                let mut to_map = std::collections::BTreeMap::new();
                to_map.insert(*to, 1);
                self.generation += 1;
                self.spans.insert(
                    key,
                    Span {
                        shadow: shadow.clone(),
                        from: from_map,
                        to: to_map,
                        min_from: *from,
                        max_to: *to,
                        generation: self.generation,
                    },
                );
                self.published = None;
            }
            self.views += 1;
        }
        self.by_watch.insert(picked.watch, slot);
        self.slots.insert(slot, picked);
    }

    /// Updates `slot` to `now`, skipping all index/span mutations when nothing
    /// changed.
    fn update(&mut self, slot: u32, now: Option<Picked<T>>) {
        match (self.slots.get(&slot), now.as_ref()) {
            (None, None) => return,
            (Some(was), Some(next)) if was.same(next) => return,
            _ => {}
        }
        self.take(slot);
        if let Some(now) = now {
            self.put(slot, now);
        }
    }

    /// Returns the cached snapshot of `(shadow, min_from, max_to, gen)` for every
    /// copy in `spans`, rebuilding only when a span was added, removed, or
    /// changed its outer endpoints.
    fn published_spans(&mut self) -> std::sync::Arc<[(std::sync::Arc<T>, u64, u64, u64)]> {
        let snapshot = self.published.get_or_insert_with(|| {
            let built: Vec<_> = self
                .spans
                .values()
                .map(|span| (span.shadow.clone(), span.min_from, span.max_to, span.generation))
                .collect();
            std::sync::Arc::from(built)
        });
        snapshot.clone()
    }

    /// What a look at a slot no event named found changed, as an index of
    /// [`HEAP_SWEEP_FOUND`]: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    fn unheard(before: Option<&Picked<T>>, alive: bool, now: Option<&Picked<T>>) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !std::sync::Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// `ranges` in order, those that meet joined.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut write = 0;
    for read in 0..ranges.len() {
        let (start, end) = ranges[read];
        if write > 0 && start <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(end);
        } else {
            ranges[write] = (start, end);
            write += 1;
        }
    }
    ranges.truncate(write);
    ranges
}

#[cfg(test)]
mod joined_in_place_tests {
    use super::joined;

    #[test]
    fn joins_overlapping_adjacent_and_nested_ranges_in_place() {
        let mut ranges = Vec::with_capacity(16);
        ranges.extend([
            (20, 30),
            (10, 20),
            (12, 15),
            (35, 40),
            (35, 38),
            (50, 60),
        ]);
        let capacity = ranges.capacity();

        let joined = joined(ranges);

        assert_eq!(joined, [(10, 30), (35, 40), (50, 60)]);
        assert_eq!(joined.capacity(), capacity);
    }

    #[test]
    fn joins_empty_ranges_without_allocating() {
        let ranges = Vec::new();
        let joined = joined(ranges);
        assert!(joined.is_empty());
    }
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}

const WATCH_SHIFTS: [u32; 9] = [12, 16, 20, 24, 28, 32, 36, 40, 48];

/// Bucketed interval index for watched buffer ranges (`[start, end)`),
/// grouping watches by size class `2^shift` and starting bucket `start >> shift`
/// so every interval lives in at most one entry (covering at most two aligned
/// buckets `[b0, b0 + 1]`) and lookups avoid scanning unrelated ranges.
#[derive(Default)]
struct WatchIndex {
    levels: [std::collections::BTreeMap<(u64, (u64, u64)), std::collections::BTreeSet<u32>>; WATCH_SHIFTS.len()],
    overflow: std::collections::BTreeMap<(u64, u64), std::collections::BTreeSet<u32>>,
}

impl WatchIndex {
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.levels.iter().all(|m| m.is_empty()) && self.overflow.is_empty()
    }

    fn level_and_bucket(watch: (u64, u64)) -> Option<(usize, u64)> {
        let len = watch.1.checked_sub(watch.0).filter(|&l| l > 0)?;
        for (level, &shift) in WATCH_SHIFTS.iter().enumerate() {
            if len <= (1u64 << shift) {
                return Some((level, watch.0 >> shift));
            }
        }
        None
    }

    fn insert(&mut self, watch: (u64, u64), slot: u32) {
        match Self::level_and_bucket(watch) {
            Some((level, bucket)) => {
                self.levels[level].entry((bucket, watch)).or_default().insert(slot);
            }
            None => {
                self.overflow.entry(watch).or_default().insert(slot);
            }
        }
    }

    fn remove(&mut self, watch: (u64, u64), slot: u32) {
        match Self::level_and_bucket(watch) {
            Some((level, bucket)) => {
                let key = (bucket, watch);
                if let Some(at) = self.levels[level].get_mut(&key) {
                    at.remove(&slot);
                    if at.is_empty() {
                        self.levels[level].remove(&key);
                    }
                }
            }
            None => {
                if let Some(at) = self.overflow.get_mut(&watch) {
                    at.remove(&slot);
                    if at.is_empty() {
                        self.overflow.remove(&watch);
                    }
                }
            }
        }
    }

    fn extend_matching(&self, changes: &[(u64, u64)], slots: &mut Vec<u32>) {
        if changes.is_empty() {
            return;
        }
        for (level, map) in self.levels.iter().enumerate() {
            if map.is_empty() {
                continue;
            }
            let shift = WATCH_SHIFTS[level];
            let mut query = |lo: u64, hi: u64| {
                for ((_, watch), at) in map.range((lo, (0, 0))..=(hi, (u64::MAX, u64::MAX))) {
                    if meets(changes, *watch) {
                        slots.extend(at.iter().copied());
                    }
                }
            };
            let mut pending: Option<(u64, u64)> = None;
            for &(start, end) in changes {
                let lo = (start >> shift).saturating_sub(1);
                let hi = end.saturating_sub(1).max(start) >> shift;
                match pending {
                    Some((p_lo, p_hi)) if lo <= p_hi => pending = Some((p_lo, p_hi.max(hi))),
                    Some((p_lo, p_hi)) => {
                        query(p_lo, p_hi);
                        pending = Some((lo, hi));
                    }
                    None => pending = Some((lo, hi)),
                }
            }
            if let Some((p_lo, p_hi)) = pending {
                query(p_lo, p_hi);
            }
        }
        for (watch, at) in &self.overflow {
            if meets(changes, *watch) {
                slots.extend(at.iter().copied());
            }
        }
    }
}
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
fn root_view(list: &HostList, memo: &mut Memo, address: u64, size: u64) -> Option<u64> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return crate::shadow::zeros();
    }
    let shadow = memo.find_ref(address, 1, Asker::RootCbv)?;
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    // Who asks: with the engine's size, it is what the reader may read.
    let ask = if size != 0 { Ask::sized(Who::RootCbv, size) } else { Ask::sizeless(Who::RootCbv) };
    if gpu % 256 == 0 {
        shadow.refresh(list, address, len, ask);
        return Some(gpu);
    }
    // Memory the GPU owns: from its host copy, on the card where the list
    // stands.
    if shadow.owned() {
        shadow.refresh(list, address, len, ask);
        if let Some(gpu) = list.card_constants(shadow, address, len) {
            crate::host::CARD_CONSTANTS[6].fetch_add(1, Ordering::Relaxed);
            return Some(gpu);
        }
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, len as usize);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize, crate::host::StepFrom::FillRoot);
    Some(gpu)
}

/// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of
/// `roots`: the bytes it begins past 16 in the host copy `find` gives for
/// its address (`State::root_uav`, `State::root_srv`), or in a block
/// of `blocks` the list handed out (on 16 bytes in title memory and in the
/// list's upload memory alike).
/// shortcut: found again here, not taken from the list's slot.
fn view_bias<S: std::borrow::Borrow<std::sync::Arc<crate::shadow::Shadow>>>(
    roots: &[Root],
    blocks: &[UploadBlock],
    slot: u8,
    find: impl FnOnce(u64) -> Option<S>,
) -> u32 {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return 0;
    };
    if blocks.iter().any(|b| b.start <= address && address - b.start < b.len) {
        return (address & 15) as u32;
    }
    find(address).map_or(0, |s| (s.borrow().offset(address) & 15) as u32)
}

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were. Counted either way (diagnostics).
fn refresh_root_srv(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, size: u64, len: u64) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        #[cfg(feature = "diagnostics")]
        {
            crate::rootsize::used(false, address, size, len, left);
            crate::finals::view_bound(address as usize, len as usize);
        }
        shadow.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::rootsize::used(false, address, size, len, left);
    shadow.refresh(list, address, len, Ask::sizeless(Who::RootSrv));
}

/// Binds host address `gpu` as the root SRV at `param`, or with none the
/// buffer of zeros (`crate::shadow::zeros`): what a null view reads. False
/// if there is nothing to bind.
fn root_srv_at(sent: &mut Sent, list: &HostList, gpu: Option<u64>, param: u32, compute: bool) -> bool {
    let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
        return false;
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, Arg::Srv, gpu) };
    true
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

/// One root parameter's argument as the host list has it.
#[derive(Default)]
struct Had {
    /// 0 while not known, else the [`Arg`].
    kind: u8,
    /// A view's address or a table's handle.
    value: u64,
    /// A block of constants.
    words: Vec<u32>,
}

/// The root arguments the host list has, by bind point (graphics, compute)
/// and root parameter, as the binds sent them under the root signature set
/// there ([`State::host_roots`]): a bind sends an argument only if it is
/// another than the list has. A list keeps its root arguments from draw to
/// draw while the root signature stays, and vkd3d-proton does not compare
/// them: every set marks its parameter dirty, and the next draw sends the
/// driver what is dirty (the constants, the tables' offsets, the root
/// descriptors), equal or not.
///
/// Known from the root signature's set on ([`Sent::begin`]). Whatever else
/// sets root arguments on the list, a pass of the layer's, sets its own
/// root signature for them, after which the next bind sets the pipeline's
/// again (`State::host_compute_lost`, `State::set_again`). A dword written
/// alone into a block of constants leaves the block not known
/// ([`Sent::forget`]).
#[derive(Default)]
struct Sent {
    had: [Vec<Had>; 2],
}

impl Sent {
    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    fn begin(&mut self, compute: bool) {
        self.had[usize::from(compute)].iter_mut().for_each(|h| h.kind = 0);
    }

    fn forget(&mut self, compute: bool, param: u32) {
        if let Some(h) = self.had[usize::from(compute)].get_mut(param as usize) {
            h.kind = 0;
        }
    }

    fn at(&mut self, compute: bool, param: u32) -> &mut Had {
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Had::default);
        }
        &mut had[param as usize]
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        use crate::tablefill::{N, add};
        let table = kind == Arg::Table;
        let had = self.at(compute, param);
        if (had.kind, had.value) == (kind as u8, value) {
            add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
            return;
        }
        (had.kind, had.value) = (kind as u8, value);
        add(if table { N::RootTables } else { N::RootViews }, 1);
        let l = &list.list;
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Constants, _) => unreachable!("constants use Sent::constants"),
            }
        }
    }

    /// Update the same per-list state used by begin and forget, returning
    /// the word range the caller must write at this bind point.
    fn update_constants(&mut self, compute: bool, param: u32, values: &[u32]) -> std::ops::Range<usize> {
        let had = self.at(compute, param);
        let previous = (had.kind == Arg::Constants as u8).then_some(had.words.as_slice());
        let range = constant_span(previous, values);
        if range.is_empty() {
            return range;
        }
        had.kind = Arg::Constants as u8;
        let changed = &values[range.clone()];
        if had.words.len() == values.len() {
            had.words[range.clone()].copy_from_slice(changed);
        } else {
            had.words.clear();
            had.words.extend_from_slice(values);
        }
        range
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        use crate::tablefill::{N, add};
        let range = self.update_constants(compute, param, values);
        if range.is_empty() {
            add(N::RootConstantsSame, 1);
            return;
        }
        let changed = &values[range.clone()];
        add(N::RootConstants, 1);
        let (l, count, offset) = (&list.list, changed.len() as u32, range.start as u32);
        // SAFETY: the caller covers the parameter. Words outside the span are
        // already set on this list for this signature and bind point.
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, count, changed.as_ptr().cast(), offset);
            } else {
                l.SetGraphicsRoot32BitConstants(param, count, changed.as_ptr().cast(), offset);
            }
        }
    }
}

// D3D12 preserves untouched root constants. Keep one call even when
// unchanged words separate the first and last changed word.
fn constant_span(old: Option<&[u32]>, new: &[u32]) -> std::ops::Range<usize> {
    let Some(old) = old.filter(|v| v.len() == new.len()) else {
        return 0..new.len();
    };
    if old == new {
        return 0..0;
    }
    let first = old.iter().zip(new).position(|(a, b)| a != b).unwrap();
    let tail = old[first + 1..]
        .iter()
        .rev()
        .zip(new.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    first..new.len() - tail
}
#[cfg(test)]
mod names_the_same_tests {
    use super::{OWED, names_the_same, sized_for};
    use crate::tablefill::{CBV, CLASS_SHIFT, SRV, UAV};

    fn entry(k: u32, class: u32) -> u32 {
        k | class << CLASS_SHIFT
    }

    #[test]
    fn the_same_entries_with_a_record_each_carry() {
        let now = [entry(0, SRV), entry(1, SRV), entry(4, UAV), entry(7, CBV)];
        // (The list before keeps its entries' other bits: they are not the shape.)
        let before =
            [entry(0, SRV) | OWED, entry(1, SRV), entry(4, UAV) | 1 << 30, entry(7, CBV)];
        assert!(names_the_same(&now, &before, 4));
        assert!(names_the_same(&[], &[], 0));
    }

    #[test]
    fn another_index_class_or_length_does_not_carry() {
        let now = [entry(0, SRV), entry(1, SRV)];
        assert!(!names_the_same(&now, &[entry(0, SRV), entry(2, SRV)], 2));
        assert!(!names_the_same(&now, &[entry(0, SRV), entry(1, UAV)], 2));
        assert!(!names_the_same(&now, &[entry(0, SRV)], 2));
    }

    /// Issue 3844: seven entries and seven before them, with six records,
    /// was built from the list before and wrote a seventh record.
    #[test]
    fn a_list_before_short_of_records_does_not_carry() {
        let now: Vec<u32> = (0..7).map(|k| entry(k, SRV)).collect();
        assert!(!names_the_same(&now, &now, 6));
        assert!(!names_the_same(&now, &now, 8));
        assert!(names_the_same(&now, &now, 7));
    }

    /// The words and the places are read and written by an entry's index
    /// in the same build: a list before whose sizes are not a whole build's
    /// for the table does not carry either.
    #[test]
    fn words_or_places_of_another_size_do_not_carry() {
        assert!(sized_for(7, 7, 7));
        assert!(sized_for(0, 1, 1));
        assert!(!sized_for(7, 6, 6));
        assert!(!sized_for(7, 8, 8));
        assert!(!sized_for(7, 7, 6));
        assert!(!sized_for(0, 0, 0));
    }
}

#[cfg(test)]
mod constant_span_tests {
    use super::{State, constant_span};

    #[test]
    fn root_changes_and_list_reset_invalidate_cached_words() {
        let mut state = State::default();
        let a = [1, 2, 3, 4];
        let b = [1, 9, 3, 4];
        // Stand in only for the D3D12 call. Use the real signature cache,
        // invalidation operations and range selection on both bind points.
        state.bind_root_if_changed(false, 1, || {});
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &a), 0..4);
        state.bind_root_if_changed(false, 1, || panic!("same signature rebound"));
        assert_eq!(state.sent.update_constants(false, 0, &b), 1..2);
        assert_eq!(state.sent.update_constants(false, 0, &b), 0..0);

        // An isolated word write invalidates just its parameter.
        state.sent.forget(false, 0);
        assert_eq!(state.sent.update_constants(false, 0, &b), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..0);

        // A graphics signature change leaves the compute arguments intact.
        state.bind_root_if_changed(false, 2, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &b), 1..2);
        state.host_compute_lost();
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..0);

        // Reset and reuse the same list, signatures and values.
        state.reset(std::ptr::null());
        state.bind_root_if_changed(false, 2, || {});
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
    }

    #[test]
    fn root_invalidation_and_constant_span() {
        let a = [1, 2, 3, 4, 5, 6];
        let b = [1, 7, 3, 8, 5, 6];
        assert_eq!(constant_span(None, &a), 0..6);
        assert_eq!(constant_span(Some(&a[..3]), &a), 0..6);
        assert_eq!(constant_span(Some(&a), &a), 0..0);
        assert_eq!(constant_span(Some(&a), &b), 1..4);
    }

    #[test]
    fn changing_constants_reconstruct_every_word() {
        let mut seed = 23u64;
        for len in 1..=64 {
            let mut old = vec![0; len];
            for i in 0..500 {
                let mut new = old.clone();
                for _ in 0..i % 9 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    new[(seed >> 32) as usize % len] = seed as u32;
                }
                let r = constant_span((i % 13 != 0).then_some(old.as_slice()), &new);
                if i % 13 == 0 {
                    assert_eq!(r, 0..len);
                }
                old[r.clone()].copy_from_slice(&new[r]);
                assert_eq!(old, new);
            }
        }
    }
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// The scratch (or vertex-range) size `rects * factor * stride`, refusing
/// overflow instead of wrapping: a wrapped size would hand the GPU a tiny
/// buffer for a huge draw.
fn rects_scratch_len(rects: u64, factor: u64, stride: u64) -> Option<u64> {
    rects.checked_mul(factor)?.checked_mul(stride)
}

/// Whether a list can be built from the list before it ([`State::stand`]):
/// the layout, read now, names the same entries in the same order (each
/// its index and class), and the list before holds a record for each. The
/// last is the list's own invariant, and a list that breaks it is built
/// whole: a build from it would read and write records it does not have.
fn names_the_same(entries: &[u32], before: &[u32], records: usize) -> bool {
    const SHAPE: u32 = crate::tablefill::INDEX | 3 << crate::tablefill::CLASS_SHIFT;
    entries.len() == before.len()
        && records == entries.len()
        && entries.iter().zip(before).all(|(e, old)| (e ^ old) & SHAPE == 0)
}

/// Whether the words of the list before, and the places of their entries,
/// are sized as a whole build sizes them for a table of `count` slots (a
/// word and a place for each slot, one of each for an empty table). A build
/// from the list before reads and writes both by an entry's index, so a
/// list whose sizes are others is built whole, as one short of records is.
fn sized_for(count: u32, words: usize, at: usize) -> bool {
    words == count.max(1) as usize && at == words
}

/// Whether the vertex range `[first, first + count)` fits a buffer of `size`
/// bytes at `stride` bytes per vertex. The sum is taken in u64: added in u32,
/// `first + count` wraps, and a wrapped range would hand the GPU a tiny
/// vertex span for a huge draw.
fn vertices_fit(first: u32, count: u32, stride: u64, size: u64) -> bool {
    let last = u64::from(first) + u64::from(count);
    match last.checked_mul(stride) {
        Some(len) => len <= size,
        None => false,
    }
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    fn bind_root_if_changed(&mut self, compute: bool, root: usize, set: impl FnOnce()) {
        if self.host_roots[usize::from(compute)] != root {
            set();
            self.host_roots[usize::from(compute)] = root;
            self.sent.begin(compute);
        }
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        if !std::mem::take(&mut self.recycled_clean) {
            self.clear();
        }
        self.pipeline = pipeline as usize;
    }

    /// Marks this draw state dirty so the next [`Self::reset`] runs a full
    /// [`Self::clear`] instead of skipping it.
    #[inline]
    pub(crate) fn mark_used(&mut self) {
        self.recycled_clean = false;
    }

    /// Clears this state for `SPARE_STATES` reuse and marks it clean so an
    /// untouched [`Self::reset`] avoids a duplicate [`Self::clear`].
    pub(crate) fn clear_for_recycle(&mut self) {
        self.clear();
        self.recycled_clean = true;
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    pub(crate) fn clear(&mut self) {
        use crate::host::Reuse;
        let State {
            hud_radar_group,
            pipeline,
            heaps,
            graphics,
            compute,
            vertex,
            index,
            targets,
            depth,
            targets_key,
            depth_state,
            targets_noted,
            counts,
            topology,
            topology_set,
            host_topology,
            target_handles,
            depth_handle,
            targets_set,
            target_views,
            depth_view,
            depth_shadow_meta,
            host_targets_valid,
            host_target_ptrs,
            host_depth_ptr,
            viewports,
            host_viewports_valid,
            scissors,
            host_scissors_valid,
            hud_scissors,
            blend,
            host_blend_valid,
            stencil,
            host_stencil_valid,
            depth_bounds,
            host_depth_bounds_valid,
            seen_pipelines,
            quad_mask,
            quad_classed,
            quad_bits,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            host_pipeline,
            host_roots,
            sent: _,
            host_heaps,
            mesh_emu_flush_gen,
            mesh_emu_kept,
            fed_heap_held_list,
            heap_tables,
            dynamic,
            held,
            live,
            seen,
            root_uav_slots,
            table_slots,
            persistent,
            built_pool,
            lent,
            singles,
            list_views,
            byte_views,
            tables_gone,
            upload_blocks,
            part,
            scratch,
            memo,
            input_vertex,
            input_index,
            input_copies,
            local_scratch,
            mirror_views,
            recycled_clean,
        } = self;
        for &(heap, first, n) in dynamic.iter() {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        counts.flush();
        *hud_radar_group = 0;
        *pipeline = 0;
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        *vertex = [VertexView::default(); 32];
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *targets_key = 0;
        *mirror_views = None;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        *host_topology = None;
        target_handles.reuse();
        *depth_handle = 0;
        *targets_set = false;
        target_views.reuse();
        *depth_view = None;
        *depth_shadow_meta = (0, 0, 0);
        *host_targets_valid = false;
        host_target_ptrs.reuse();
        *host_depth_ptr = 0;
        viewports.reuse();
        *host_viewports_valid = false;
        scissors.reuse();
        *host_scissors_valid = false;
        hud_scissors.reuse();
        *blend = None;
        *host_blend_valid = false;
        *stencil = None;
        *host_stencil_valid = false;
        *depth_bounds = None;
        *host_depth_bounds_valid = false;
        seen_pipelines.reuse();
        *quad_mask = None;
        *quad_classed = None;
        *quad_bits = 0;
        #[cfg(feature = "diagnostics")]
        {
            *quad_unused = false;
        }
        #[cfg(feature = "diagnostics")]
        views.reuse();
        *host_pipeline = 0;
        *host_roots = [0; 2];
        *host_heaps = [0; 2];
        *mesh_emu_flush_gen = (0, 0);
        *mesh_emu_kept = (0, 0, 0);
        *fed_heap_held_list = 0;
        *heap_tables = [(0, [0; 2], 0); 2];
        dynamic.reuse();
        held.reuse();
        live.end();
        seen.clear();
        root_uav_slots.reuse();
        // (Kept with bounded vectors' room: a list reset forgets them.)
        table_slots.iter_mut().flatten().for_each(SlotTable::forget);
        for (_, mut b) in persistent.drain() {
            b.reuse();
            if built_pool.len() < BUILT_POOL_MOST {
                built_pool.push(b);
            }
        }
        persistent.reuse();
        if let Some(b) = lent.as_mut() {
            b.reuse();
        }
        singles.0 = 0;
        singles.1.reuse();
        list_views.reuse();
        byte_views.reuse();
        *tables_gone = false;
        upload_blocks.reuse();
        *part = 0;
        scratch.clear();
        memo.clear();
        *input_vertex = None;
        *input_index = None;
        input_copies.reuse();
        *local_scratch = LocalScratch::default();
        *recycled_clean = false;
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
        }
    }

    /// Whether `address` lies in a block the list handed out.
    fn in_upload_block(&self, address: u64) -> bool {
        self.upload_blocks.iter().any(|b| b.start <= address && address - b.start < b.len)
    }

    /// For a root view at `address` inside a block the list handed out:
    /// the offset of `address` in the buffer of `list`'s upload memory that
    /// holds the block's bytes, and its host GPU address there. The bytes
    /// are filled when the list is submitted, once per block and host list.
    fn upload_view(&mut self, list: &HostList, address: u64) -> Option<(u64, u64)> {
        let block = self.upload_blocks.iter_mut().find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(to, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (_, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(block.len - into, Ordering::Relaxed);
        }
        Some((offset + into, gpu + into))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    fn cache_topology(&mut self, topology: u32) -> bool {
        if self.topology_set && self.topology == topology {
            return false;
        }
        self.topology = topology;
        self.topology_set = true;
        true
    }

    pub(crate) fn cache_topology_only(&mut self, topology: u32) {
        self.cache_topology(topology);
        self.host_topology = None;
    }

    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if crate::perf_flags::opt_state_dedup()
            && self.topology_set
            && self.host_topology == Some(topology)
        {
            return;
        }
        self.topology = topology;
        self.topology_set = true;
        self.host_topology = Some(topology);
        emit_topology(list, topology);
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        // A pipeline set puts its own sample mask back on the four pixels of
        // the quad.
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::ResetUnused, 1);
        }
        self.quad_mask = None;
        self.quad_classed = None;
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
        self.quad_classed = None;
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Set, 1);
            if mask != u64::MAX {
                quad_count(QuadN::SetOther, 1);
                self.quad_unused = true;
            }
            quad_value_seen(mask);
        }
    }

    /// What the quad sample mask does to a draw with `p`.
    fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 { 0xffff } else { (1u32 << p.samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }

    /// A draw with the bound pipeline whose quad sample mask enables no pixel
    /// and whose first stage stores nothing: it is not recorded (no pixel of
    /// it exists, and its vertices leave nothing behind).
    fn masked_out(&mut self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let out = matches!(self.quad_class(p), Quad::Pixels(0, _))
            && !p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images);
        #[cfg(feature = "diagnostics")]
        if out {
            quad_count(QuadN::Skipped, 1);
            self.quad_used();
        }
        out
    }

    /// The host pipeline a draw with `p`, the bound pipeline's, runs with:
    /// its quad mask variant (`crate::pipeline::quad_pipeline`) when the quad
    /// sample mask leaves out pixels of the quad, with their bits for its
    /// pixel stage; `p` itself otherwise, and while the variant is being made
    /// or when it cannot be (drawn whole, as without the mask).
    fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(p) else {
            return p;
        };
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Pixels0 as usize + pixels.count_ones() as usize, 1);
            if _partial {
                quad_count(QuadN::Partial, 1);
            }
        }
        match crate::pipeline::quad_pipeline(self.pipeline as This) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Variant, 1);
                self.quad_bits = pixels;
                v
            }
            _ => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                p
            }
        }
    }

    /// Diagnostics: a draw used the quad sample mask set last.
    #[cfg(feature = "diagnostics")]
    fn quad_used(&mut self) {
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::UsedSets, 1);
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut new_heaps = [0usize; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                new_heaps[usize::from(samplers)] = h as usize;
            }
        }
        if crate::perf_flags::opt_state_dedup() && new_heaps == self.heaps {
            return;
        }
        self.heaps = new_heaps;
        self.heap_tables = Default::default();
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let slots = &mut self.table_slots[usize::from(compute)];
        let s = slot as usize;
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        if let Some(layout) = crate::tablefill::noted(handle) {
            // (Whether the list of the fill before stands: a build from it.)
            at.built.prior = at.built.made;
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
        } else if at.table != handle || at.described == Described::None {
            (at.table, at.described, at.built.made) = (handle, crate::tablefill::unfilled(handle), false);
        }
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        set(self.roots(compute), slot, Root::View(address, size));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        if crate::perf_flags::opt_state_dedup() {
            let mut changed = false;
            for (i, v) in views.iter().enumerate() {
                if let Some(slot) = self.vertex.get_mut(start as usize + i)
                    && !vertex_view_eq(*slot, *v)
                {
                    *slot = *v;
                    changed = true;
                }
            }
            if changed {
                self.input_vertex = None;
            }
            return;
        }
        self.input_vertex = None;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let default = VertexView::default();
        if crate::perf_flags::opt_state_dedup() {
            let mut changed = false;
            for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
                if !vertex_view_eq(*slot, default) {
                    *slot = default;
                    changed = true;
                }
            }
            if changed {
                self.input_vertex = None;
            }
            return;
        }
        self.input_vertex = None;
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = default;
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if crate::perf_flags::opt_state_dedup() && index_view_eq(self.index, next) {
            return;
        }
        self.input_index = None;
        self.index = next;
    }

    fn targets_match(
        &self,
        handles: &[u64],
        new_depth: Option<&crate::descriptor::RtvRecord>,
    ) -> bool {
        if handles.len() != self.target_views.len() || handles.len() != self.host_target_ptrs.len() {
            return false;
        }
        for ((&h, prev_rec), &old_ptr) in handles
            .iter()
            .zip(&self.target_views)
            .zip(&self.host_target_ptrs)
        {
            let Some(cur) = crate::descriptor::rtv_record(h) else {
                return false;
            };
            if cur != *prev_rec {
                return false;
            }
            let ptr = crate::resource::host_resource(cur.resource)
                .map_or(0, |t| t.as_raw() as usize);
            if ptr != old_ptr {
                return false;
            }
        }
        let (depth_ptr, depth_st) = match new_depth {
            Some(record) => match crate::resource::host_resource(record.resource) {
                Some(tex) => (
                    tex.as_raw() as usize,
                    depth_state(tex, record.depth_desc().as_ref()),
                ),
                None => (0, DEPTH_WRITE),
            },
            None => (0, DEPTH_WRITE),
        };
        depth_ptr == self.host_depth_ptr && depth_st == self.depth_state
    }

    /// Caches render targets and depth view records at record time without
    /// emitting `OMSetRenderTargets` on a host list (used while a title list
    /// is recording in deferred light mode; replayed by [`Self::replay_state_only`]
    /// if the list later materializes).
    pub(crate) fn cache_targets_only(&mut self, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.target_views.clear();
        for &h in handles {
            match crate::descriptor::rtv_record(h) {
                Some(record) => self.target_views.push(record),
                None => once!(
                    handle = format_args!("{h:#x}"),
                    "render target: no recorded view"
                ),
            }
        }
        self.depth_view = crate::descriptor::dsv_record(depth);
        if self.depth_view.is_some_and(|record| crate::resource::depth_and_unordered(record.resource)) {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        let new_depth_view = crate::descriptor::dsv_record(depth);
        let unordered_depth = new_depth_view
            .is_some_and(|record| crate::resource::depth_and_unordered(record.resource));
        // Skip redundant OMSetRenderTargets calls with identical resolved views so
        // emulated mesh batches are not flushed unnecessarily mid-pass.
        if !cfg!(feature = "diagnostics")
            && !list.has_pass_state_left()
            && crate::perf_flags::opt_state_dedup()
            && self.targets_set
            && self.host_targets_valid
            && self.target_handles.as_slice() == handles
            && self.depth_handle == depth
            && self.depth_view == new_depth_view
            && self.targets_match(handles, new_depth_view.as_ref())
        {
            if unordered_depth {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        list.flush_mesh_emu();
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.target_views.clear();
        for &h in handles {
            match crate::descriptor::rtv_record(h) {
                Some(record) => self.target_views.push(record),
                None => once!(
                    handle = format_args!("{h:#x}"),
                    "render target: no recorded view"
                ),
            }
        }
        self.depth_view = new_depth_view;
        if unordered_depth {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        self.targets_viewed(list);
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    fn targets_viewed(&mut self, list: &HostList) {
        if list.compute {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        self.targets_noted = None;
        self.targets.clear();
        self.host_target_ptrs.clear();
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        const MAX_RTVS: usize = 8;
        for record in &self.target_views {
            if rtvs.len() >= MAX_RTVS {
                break;
            }
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                self.host_target_ptrs.push(0);
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(host.rtv(rtvs.len() as u32, None, Some(&desc)));
                }
                continue;
            };
            self.host_target_ptrs.push(texture.as_raw() as usize);
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            rtvs.push(host.rtv(rtvs.len() as u32, Some(texture), record.desc().as_ref()));
        }
        self.depth = 0;
        self.host_depth_ptr = 0;
        self.depth_state = DEPTH_WRITE;
        self.depth_shadow_meta = (0, 0, 0);
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.host_depth_ptr = texture.as_raw() as usize;
            let dsv_desc = record.depth_desc();
            self.depth_state = depth_state(texture, dsv_desc.as_ref());
            if self.targets.is_empty() {
                // SAFETY: live host texture.
                let td = unsafe { texture.GetDesc() };
                let first_slice = dsv_desc
                    .as_ref()
                    .filter(|d| {
                        d.ViewDimension
                            == windows::Win32::Graphics::Direct3D12::D3D12_DSV_DIMENSION_TEXTURE2DARRAY
                    })
                    .map_or(0, |d| unsafe { d.Anonymous.Texture2DArray.FirstArraySlice });
                self.depth_shadow_meta = (td.Width as u32, td.Height, first_slice);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, dsv_desc.as_ref()))
        });
        self.targets_key = self.targets.iter().fold(self.depth as u64, |key, &t| key.rotate_left(17) ^ t as u64) << 2 | 2;
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        self.host_targets_valid = true;
        self.scratch.rtvs = rtvs;
    }

    /// The bound targets for a zone's name (`crate::cardzones`): the size
    /// of the first one's texture (the depth texture's with none), and how
    /// many there are.
    fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let first = self.targets.first().copied().or((self.depth != 0).then_some(self.depth));
        let Some(texture) = first.and_then(|t| crate::resource::host_resource(t as crate::object::This)) else {
            return "draws, no target".into();
        };
        // SAFETY: a live host texture.
        let desc = unsafe { texture.GetDesc() };
        let depth = if self.depth != 0 { " and depth" } else { "" };
        match self.targets.len() {
            0 => format!("draws {}x{}, depth only", desc.Width, desc.Height).into(),
            1 => format!("draws {}x{}, 1 target{depth}", desc.Width, desc.Height).into(),
            n => format!("draws {}x{}, {n} targets{depth}", desc.Width, desc.Height).into(),
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    fn cache_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) -> bool {
        if !self.viewports.is_empty() && viewports_eq(&self.viewports, viewports) {
            return false;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        true
    }

    pub(crate) fn cache_viewports_only(&mut self, viewports: &[D3D12_VIEWPORT]) {
        self.cache_viewports(viewports);
        self.host_viewports_valid = false;
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if crate::perf_flags::opt_state_dedup()
            && self.host_viewports_valid
            && viewports_eq(&self.viewports, viewports)
        {
            return;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        self.host_viewports_valid = true;
        if !list.mesh_emu_is_holding()
            || !list.mesh_emu_defer_om(crate::mesh_emu::OmChange::Viewports(viewports.to_vec()))
        {
            crate::draw::viewports(list, viewports);
        }
    }

    fn cache_scissors(&mut self, rects: &[RECT]) -> bool {
        if !self.scissors.is_empty() && rects_eq(&self.scissors, rects) {
            return false;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        true
    }

    pub(crate) fn cache_scissors_only(&mut self, rects: &[RECT]) {
        self.cache_scissors(rects);
        self.host_scissors_valid = false;
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if crate::perf_flags::opt_state_dedup()
            && self.host_scissors_valid
            && rects_eq(&self.scissors, rects)
        {
            return;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        self.host_scissors_valid = true;
        if !list.mesh_emu_is_holding()
            || !list.mesh_emu_defer_om(crate::mesh_emu::OmChange::Scissors(rects.to_vec()))
        {
            crate::draw::scissors(list, rects);
        }
    }

    fn cache_blend_factor(&mut self, factor: Option<&[f32; 4]>) -> bool {
        if blend_eq(self.blend, factor.copied()) {
            return false;
        }
        self.blend = factor.copied();
        true
    }

    pub(crate) fn cache_blend_factor_only(&mut self, factor: Option<&[f32; 4]>) {
        self.cache_blend_factor(factor);
        self.host_blend_valid = false;
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        let next = factor.copied();
        if crate::perf_flags::opt_state_dedup()
            && self.host_blend_valid
            && blend_eq(self.blend, next)
        {
            return;
        }
        self.blend = next;
        self.host_blend_valid = true;
        if !list.mesh_emu_defer_om(crate::mesh_emu::OmChange::BlendFactor(next)) {
            crate::draw::blend_factor(list, factor);
        }
    }

    fn cache_stencil_ref(&mut self, reference: u32) -> bool {
        if self.stencil == Some(reference) {
            return false;
        }
        self.stencil = Some(reference);
        true
    }

    pub(crate) fn cache_stencil_ref_only(&mut self, reference: u32) {
        self.cache_stencil_ref(reference);
        self.host_stencil_valid = false;
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if crate::perf_flags::opt_state_dedup()
            && self.host_stencil_valid
            && self.stencil == Some(reference)
        {
            return;
        }
        self.stencil = Some(reference);
        self.host_stencil_valid = true;
        if !list.mesh_emu_defer_om(crate::mesh_emu::OmChange::StencilRef(reference)) {
            crate::draw::stencil_ref(list, reference);
        }
    }

    fn cache_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        let next = [min, max];
        if depth_bounds_eq(self.depth_bounds, Some(next)) {
            return false;
        }
        self.depth_bounds = Some(next);
        true
    }

    pub(crate) fn cache_depth_bounds_only(&mut self, min: f32, max: f32) {
        self.cache_depth_bounds(min, max);
        self.host_depth_bounds_valid = false;
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        let next = [min, max];
        if crate::perf_flags::opt_state_dedup()
            && self.host_depth_bounds_valid
            && depth_bounds_eq(self.depth_bounds, Some(next))
        {
            return;
        }
        self.depth_bounds = Some(next);
        self.host_depth_bounds_valid = true;
        if !list.mesh_emu_defer_om(crate::mesh_emu::OmChange::DepthBounds(min, max)) {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the lists that name
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list has run or is reset.
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.mark_used();
        crate::cardzones::own(list, crate::cardzones::START);
        self.part += 1;
        for block in &mut self.upload_blocks {
            block.copy = None;
        }
        self.set_again(list, true);
    }

    /// Replays cached draw state onto a newly materialized `HostList` after
    /// `cardzones::START` and any deferred light ops have already been
    /// recorded on `list`.
    pub(crate) fn replay_state_only(&mut self, list: &HostList, from_cut: bool) {
        self.mark_used();
        if from_cut {
            self.part += 1;
            for block in &mut self.upload_blocks {
                block.copy = None;
            }
        }
        self.set_again(list, from_cut);
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): marks host bindings lost and re-emits the
    /// title's fixed-function state once.
    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.set_again(list, true);
    }

    /// Marks all host-list state (pipeline, root signatures, descriptor heaps,
    /// vertex/index buffers) unknown after a foreign pass without re-emitting
    /// fixed-function state yet, so an immediate follow-up pass (such as
    /// [`crate::sharpen::record`]) can bind the title's heaps once and
    /// [`Self::restore_fixed_state`] runs once after the sequence finishes.
    pub(crate) fn foreign_host_lost(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.input_vertex = None;
        self.input_index = None;
        self.host_topology = None;
        self.host_viewports_valid = false;
        self.host_scissors_valid = false;
        self.host_blend_valid = false;
        self.host_stencil_valid = false;
        self.host_depth_bounds_valid = false;
        self.host_targets_valid = false;
        self.host_target_ptrs.clear();
        self.host_depth_ptr = 0;
        self.seen_pipelines.clear();
        list.set_bound_view_heap(0);
        let _ = list.pass_state_left();
    }

    /// Marks descriptor heaps, root signatures and pipeline unknown after a
    /// pass switched away to its own descriptor heap.
    pub(crate) fn foreign_heaps_and_roots_lost(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        list.set_bound_view_heap(0);
    }

    fn restore_graphics_targets_and_raster(&mut self, list: &HostList, clear_unset_targets: bool) {
        if list.compute {
            return;
        }
        if self.targets_set {
            self.targets_viewed(list);
        } else if clear_unset_targets {
            // The title set none: none of ours stays set (the depth target
            // of the pass that draws a twin into its depth plane).
            // SAFETY: an open list.
            unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
        }
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
            self.host_viewports_valid = true;
        }
        if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
            self.host_scissors_valid = true;
        }
    }

    /// Re-emits the title's fixed-function state onto `list` without wiping
    /// `host_heaps` (preserving title heaps bound by a follow-up pass such as
    /// [`crate::sharpen::record`]).
    pub(crate) fn restore_fixed_state(&mut self, list: &HostList) {
        self.restore_fixed_state_ex(list, true);
    }

    fn restore_fixed_state_ex(&mut self, list: &HostList, clear_unset_targets: bool) {
        if list.compute {
            return;
        }
        self.restore_graphics_targets_and_raster(list, clear_unset_targets);
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
            self.host_blend_valid = true;
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
            self.host_stencil_valid = true;
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
            self.host_depth_bounds_valid = true;
        }
    }

    /// Restores only the graphics state clobbered by [`HostList::twin_out`]
    /// when `record_plane_pass` kept the title's bound descriptor heaps.
    fn after_plane_pass_same_heap(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots[0] = 0;
        self.host_targets_valid = false;
        self.host_target_ptrs.clear();
        self.host_depth_ptr = 0;
        self.host_topology = None;
        self.host_viewports_valid = false;
        self.host_scissors_valid = false;
        self.restore_graphics_targets_and_raster(list, true);
    }

    fn set_again(&mut self, list: &HostList, clear_unset_targets: bool) {
        self.foreign_host_lost(list);
        self.restore_fixed_state_ex(list, clear_unset_targets);
    }

    /// Ensures the title's descriptor heaps (`self.heaps`) are bound on
    /// `list`, keeping `host_heaps` and `list.bound_view_heap` in sync.
    pub(crate) fn ensure_title_heaps(&mut self, list: &HostList) {
        if self.host_heaps != self.heaps {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n = 0usize;
            let mut bound_view = 0usize;
            for (i, &h) in self.heaps.iter().enumerate() {
                if h != 0
                    && let Some(host_heap) = crate::descriptor::heap(h as This).host()
                {
                    list.keep(&host_heap.heap);
                    if i == 0 {
                        bound_view = h;
                    }
                    if n < heaps.len() {
                        heaps[n] = Some(host_heap.heap.clone());
                        n += 1;
                    }
                }
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { list.list.SetDescriptorHeaps(&heaps[..n]) };
            list.set_bound_view_heap(bound_view);
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
    }

    /// Allocates `n` contiguous dynamic slots in the currently set title view
    /// heap (`self.heaps[0]`) and holds them until the list runs or resets.
    pub(crate) fn alloc_dynamic_views(
        &mut self,
        n: u32,
    ) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE, u32)> {
        let heap = self.heaps[0];
        let (first, cpu, gpu, step) = crate::descriptor::take_dynamic(heap, n)?;
        self.dynamic.push((heap, first, n));
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_SINGLES, u64::from(n));
        Some((cpu, gpu, step))
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`larp_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
            USER_ZERO,
        };
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // Added to the row of every other user-data read (`USER_ZERO`).
        if kind == USER_ZERO {
            return 0;
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias(self.roots_ref(compute), &self.upload_blocks, slot, |a| {
                crate::descriptor::host::find_in_list(a, 1)
            });
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS) < u32::from(larp_shader::emit::sites::RTAS_VIEWS) {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "host value: a shader reads one this build does not know, it reads 0");
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
            return false;
        }
        // A pipeline that emulates mesh shaders has none for the host to run
        // ([`Self::dispatch_mesh_emulated`]).
        if mesh && p.mesh_emu.is_some() {
            once!("draw: an emulated mesh pipeline asked for the host's own mesh dispatch is dropped");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("rectangle pipeline: drawn with another topology");
        }
        let p = self.quad_pipeline(p);
        if !self.bind(list, p, false) {
            return false;
        }
        if !self.input_buffers(list, p.slots, indexed) {
            return false;
        }
        self.targets_used(list);
        #[cfg(feature = "diagnostics")]
        {
            use std::hash::{Hash, Hasher};
            let mut key = std::collections::hash_map::DefaultHasher::new();
            (&self.target_handles, self.depth_handle).hash(&mut key);
            crate::barriers::drawn(list, key.finish());
        }
        true
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. False if the index buffer has no host copy (the draw is
    /// dropped).
    fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        if indexed && !valid_index_view(self.index) {
            return false;
        }
        let l = &list.list;
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::seq(), crate::frame::current());
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // What stands: its copies' use noted.
        for (index, shadow, address, len) in &self.input_copies {
            let (stands, who) = if *index { (indexed && index_stands, Who::Index) } else { (vertex_stands, Who::Vertex) };
            if stands {
                shadow.used_by(list, *address, *len, Ask::sized(who, *len));
            }
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            self.input_vertex = None;
            self.input_copies.retain(|c| c.0);
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Vertex) else {
                    whole = false;
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Vertex, u64::from(v.size)));
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
                self.input_copies.push((false, shadow, v.address, u64::from(v.size)));
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0 {
                    l.IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
            if whole {
                self.input_vertex = Some(vertex_key);
            }
        }
        if !index_stands {
            self.input_index = None;
            self.input_copies.retain(|c| !c.0);
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Index, u64::from(v.size)));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
            self.input_copies.push((true, shadow, v.address, u64::from(v.size)));
            self.input_index = Some(index_key);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    fn targets_used(&mut self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::TARGETS_NOTED, 1);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else { continue };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    /// Invalidates cached root/PSO/topology state if a deferred `mesh_emu`
    /// batch flushed commands into `list` since our last draw/dispatch.
    fn sync_mesh_emu_flush(&mut self, list: &HostList) {
        let now = (list.id(), list.mesh_emu_flush_gen());
        if self.mesh_emu_flush_gen != now {
            let same_list = self.mesh_emu_flush_gen.0 == now.0;
            self.mesh_emu_flush_gen = now;
            if same_list {
                self.host_pipeline = 0;
                self.host_roots = [0; 2];
                self.input_index = None;
                self.sent.begin(false);
                self.sent.begin(true);
                if self.topology_set && self.topology != 4 {
                    let t = self.topology;
                    self.topology_set = false;
                    self.set_topology(list, t);
                }
            }
        }
    }

    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.bind_inner(list, p, &p.pso, &p.root, &p.stages, compute, compute)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_inner(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        pso: &ID3D12PipelineState,
        root_sig: &ID3D12RootSignature,
        stages: &[crate::pipeline::host::Stage],
        compute_title: bool,
        compute_host: bool,
    ) -> bool {
        match crate::recordtimes::now() {
            None => self.bind_timed(list, p, pso, root_sig, stages, compute_title, compute_host, false),
            Some(started) => {
                let bound = self.bind_timed(list, p, pso, root_sig, stages, compute_title, compute_host, true);
                crate::recordtimes::add(crate::recordtimes::BIND, started);
                bound
            }
        }
    }

    /// [`Self::bind_inner`]; with `timing` (`LARP_RECORD_TIMES`), its
    /// parts timed apart (`crate::recordtimes`).
    #[allow(clippy::too_many_arguments)]
    fn bind_timed(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        pso: &ID3D12PipelineState,
        root_sig: &ID3D12RootSignature,
        stages: &[crate::pipeline::host::Stage],
        compute_title: bool,
        compute_host: bool,
        timing: bool,
    ) -> bool {
        use crate::recordtimes as times;
        let at = || timing.then(std::time::Instant::now);
        let head_at = at();
        let _zone = larp_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // Scope thread-local weak shadow lookups (`descriptor::host::find_in_list`)
        // to this list while binding this draw/dispatch (zero TLS traffic when off).
        let _memo = crate::descriptor::host::copy_memo()
            .then(|| crate::descriptor::host::memo_scope(std::ptr::from_ref(list) as usize));
        self.sync_mesh_emu_flush(list);
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        match list.pass_state_left() {
            crate::host::PassState::None => {}
            crate::host::PassState::Graphics => self.after_plane_pass_same_heap(list),
            crate::host::PassState::All => self.set_again(list, true),
        }
        if compute_host || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, pso.as_raw() as u64, || crate::cardzones::pipeline(p));
        } else {
            crate::cardzones::mark(list, self.targets_key | 2, || self.targets_name());
        }
        let l = &list.list;
        if CAST_USE_DIRTY.replace(false) {
            CAST_USE.with_borrow_mut(CastUse::clear);
        }
        #[cfg(feature = "diagnostics")]
        self.watch_picks(p, compute_title);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        self.ensure_title_heaps(list);
        let root = root_sig.as_raw() as usize;
        self.bind_root_if_changed(compute_host, root, || {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute_host {
                    l.SetComputeRootSignature(root_sig);
                } else {
                    l.SetGraphicsRootSignature(root_sig);
                }
            }
        });
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        let pso_raw = pso.as_raw() as usize;
        if self.host_pipeline != pso_raw {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(pso) };
            self.host_pipeline = pso_raw;
            if !crate::perf_flags::opt_state_dedup() || self.seen_pipelines.insert(pso_raw) {
                list.used_pipeline(&p.name);
                // The title may release the pipeline before it submits the list.
                list.keep_pair(pso, root_sig);
            }
        }
        times::took(times::BIND_HEAD, head_at);
        for stage in stages {
            let t = stage.translated();
            let plan = &stage.plan;
            // Diagnostics, with the fed heap's check: what the stage's roots
            // and tables ask of the fed heap is this program's.
            #[cfg(feature = "diagnostics")]
            let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if stage.walks_listed {
                crate::rt::walks_bound(&stage.shader.hash);
            }
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
                return false;
            }
            // A program that reads title memory by address and traces no host structure walks
            // the console's structures, which nothing builds.
            if plan.memory && !plan.structures {
                crate::rt::walks_unbuilt(&stage.shader.hash);
            }
            STORES.set(t.stores);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>`).
            let tables_at = at();
            let mut made = std::mem::take(&mut self.scratch.made);
            made.clear();
            let list_view = if plan.lists {
                match self.table_lists(list, t, plan, compute_title, &mut made) {
                    Some(view) => Some(view),
                    None => {
                        made.clear();
                        made.push((0, u32::MAX));
                        None
                    }
                }
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                }
                self.sampler_tables(list, &plan.table_used, compute_title);
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            STORES.set(true);
            times::took(times::BIND_TABLES, tables_at);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!(
                    "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or \
                     no free slot)"
                );
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = t.stores;
            let memory_at = at();
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && t.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute_title, writes) else {
                    once!("draw: dropped, its shader reads title memory by address and no view heap holds its views");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            times::took(times::BIND_MEMORY, memory_at);
            let user_at = at();
            if let Some((param, dwords)) = stage.user_data {
                let mut values = std::mem::take(&mut self.scratch.values);
                values.clear();
                values.resize(dwords as usize, 0);
                for u in &t.host.user_data {
                    if u.root == RootType::Other(larp_shader::emit::USER_VIEW_BIAS) {
                        let roots = if compute_title { &self.compute } else { &self.graphics };
                        values[u.index as usize] = view_bias(roots, &self.upload_blocks, u.slot, |a| {
                            self.memo.find_ref(a, 1, Asker::ViewBias)
                        });
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute_title, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let listed = if u.root == RootType::Table {
                        made.iter().find(|m| m.0 == u.slot)
                    } else {
                        None
                    };
                    values[u.index as usize] = match listed {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute_title, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe { self.sent.constants(list, compute_host, param, &values) };
                self.scratch.values = values;
            }
            times::took(times::BIND_USER, user_at);
            let roots_at = at();
            self.scratch.made = made;
            // The instance arrays of the top levels bound to the structure views (`crate::rt`).
            let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == larp_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe { self.sent.set(list, compute_host, param, Arg::Srv, m.directory) };
                        }
                        continue;
                    }
                    if srv && larp_shader::emit::sites::is_rtas_slot(slot) {
                        // Ours: the host top level of the structure view the shader's
                        // query traces (`crate::rt`).
                        let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
                        let title = plan.structure_user[k as usize]
                            .and_then(|(slot, dword)| self.structure_view_address(compute_title, slot, dword));
                        let structure_at = at();
                        let structure = crate::rt::structure(list, title, &stage.shader.hash, k);
                        times::took(times::ROOT_STRUCTURES, structure_at);
                        let Some((gpu, array)) = structure else {
                            return false;
                        };
                        // (its instance array, from the same look-up, for `u<SLOT_INSTANCES + k>`)
                        arrays[k as usize] = Some(array);
                        // SAFETY: an open list; the structure lives while the list holds it.
                        unsafe { self.sent.set(list, compute_host, param, Arg::Srv, gpu) };
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_TABLES {
                        // Ours: the stage's table lists, a one-view table of
                        // the scratch chunk that holds them.
                        if let Some(handle) = list_view {
                            // SAFETY: an open list; the slot is in the bound
                            // view heap and the list holds the chunk.
                            unsafe { self.sent.set(list, compute_host, param, Arg::Table, handle.ptr) };
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        let buffers_at = at();
                        let buffers = self.heap_buffers(list);
                        times::took(times::ROOT_HEAP_BUFFERS, buffers_at);
                        match buffers {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe { self.sent.set(list, compute_host, param, Arg::Srv, gpu) },
                            None if p.mesh_emu.is_some() => return false,
                            None => once!("view heap: a shader picks buffers from one that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_SHIFTS {
                        // Ours, not the title's: the bytes each raw buffer
                        // view of the bound view heap begins before the
                        // title's view, which the shader adds to its offsets.
                        let shifts_at = at();
                        let shifts = self.view_shifts(list);
                        times::took(times::ROOT_SHIFTS, shifts_at);
                        match shifts {
                            // SAFETY: an open list; the list holds the table.
                            Some(gpu) => unsafe { self.sent.set(list, compute_host, param, Arg::Srv, gpu) },
                            None if p.mesh_emu.is_some() => return false,
                            None => once!("view heap: a shader reads buffers through one that is not set"),
                        }
                        continue;
                    }
                    let Some(&Root::View(address, size)) = self.roots_ref(compute_title).get(usize::from(slot))
                    else {
                        once!(slot, "root view: a shader reads one the title did not set");
                        // A root view left unset is undefined: zeros.
                        if srv && !root_srv_at(&mut self.sent, list, None, param, compute_host) {
                            return false;
                        }
                        if !srv && p.mesh_emu.is_some() {
                            let Some(gpu) = crate::shadow::zeros() else { return false; };
                            unsafe { self.sent.set(list, compute_host, param, Arg::Cbv, gpu) };
                        }
                        continue;
                    };
                    if srv {
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::clear();
                        // The shader adds the bytes a raw view begins early by.
                        let gpu = self.root_srv(list, address, size, plan.biased(slot));
                        if !root_srv_at(&mut self.sent, list, gpu, param, compute_host) {
                            return false;
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                        continue;
                    }
                    // A constant buffer view inside a block the list handed
                    // out: the block's bytes (on 256 bytes of it only).
                    let block = self
                        .upload_view(list, address)
                        .map(|(_, gpu)| gpu)
                        .filter(|gpu| gpu % 256 == 0);
                    let gpu = block.or_else(|| root_view(list, &mut self.memo, address, size));
                    let gpu = if p.mesh_emu.is_some() { gpu.or_else(crate::shadow::zeros) } else { gpu };
                    let Some(gpu) = gpu else {
                        if p.mesh_emu.is_some() {
                            return false;
                        }
                        continue;
                    };
                    // SAFETY: an open list; the address is in live memory.
                    unsafe { self.sent.set(list, compute_host, param, Arg::Cbv, gpu) };
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if crate::rt::is_positions_slot(slot) {
                    // Ours: the positions' pool, or the instance array of the top level bound
                    // to structure view k (`crate::rt`; a replacement that declares positions).
                    let gpu = match crate::rt::instances_view(slot) {
                        Some(k) => arrays[k],
                        None => crate::rt::pool(),
                    };
                    let Some(gpu) = gpu else {
                        once!(slot, "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)");
                        return false;
                    };
                    // SAFETY: an open list; the pool lives as long as the process, the array
                    // while the list holds it.
                    unsafe { self.sent.set(list, compute_host, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::sites::SLOT_RT_COUNTS {
                    // Ours: comparison mode's counters (`crate::rt`).
                    let Some(gpu) = crate::rt::counters() else { return false };
                    // SAFETY: an open list; the buffer lives as long as the process.
                    unsafe { self.sent.set(list, compute_host, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe { self.sent.set(list, compute_host, param, Arg::Uav, m.faults) };
                    }
                    continue;
                }
                let address = match self.roots_ref(compute_title).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => {
                        once!(slot, "root view: a shader writes through one the title did not set");
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                crate::nullviews::clear();
                if !self.root_uav(list, address, param, compute_host, writes) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
            }
            times::took(times::BIND_ROOTS, roots_at);
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|c| c.both) {
            crate::formatviews::both_ways(&p.name);
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let find = |a: u64| {
            let s = crate::descriptor::host::find_in_list(a, 1)?;
            let flags = s.host_shape().1;
            if flags.0 & UNORDERED == 0 {
                once!("root UAV: of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            s.refresh(list, a, len, Ask::sizeless(Who::RootUav));
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0), 0);
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.single(key.0, host) else {
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS, 1);
                if let Some((a, s)) = &shadow {
                    let offset = s.offset(*a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`larp_shader::emit::USER_VIEW_BIAS`).
                    let bias = offset & 15;
                    let len = s.left(*a);
                    host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                    #[cfg(feature = "diagnostics")]
                    if let Some(a) = address {
                        use crate::descriptor::host::buffer_null as w;
                        crate::nullviews::path(crate::nullviews::PATH_ROOT);
                        crate::nullviews::made_null(if crate::shadow::find(a, 1).is_some() { w::NOT_WRITABLE } else { w::NO_COPY });
                    }
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`larp_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return None;
        }
        let (gpu, offset) = if self.in_upload_block(address) {
            let Some((offset, gpu)) = self.upload_view(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find_ref(address, 1, Asker::RootSrv) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            refresh_root_srv(list, s, address, size, s.left(address));
            (s.gpu(address), s.offset(address))
        };
        match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        }
    }

    /// `LARP_FAST_HEAP_TABLES=0` disables the early `(list.id(), heaps)` cache
    /// check in `heap_buffers` and `view_shifts` (default: on).
    #[inline]
    fn fast_heap_tables() -> bool {
        crate::perf_flags::fast_heap_tables()
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`larp_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[1].0 == id
            && self.heap_tables[1].1 == self.heaps
            && self.heap_tables[1].2 != 0
        {
            return Some(self.heap_tables[1].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.shifts_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[1] == asked {
            return Some(gpu);
        }
        self.heap_tables[1] = asked;
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let _zone = larp_tracy::zone_fine!("draw: heap buffer views pass");
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[0].0 == id
            && self.heap_tables[0].1 == self.heaps
            && self.heap_tables[0].2 != 0
        {
            return Some(self.heap_tables[0].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[0] == asked {
            return Some(gpu);
        }
        self.heap_tables[0] = asked;
        // The sweep is once per list, but every bound table must live until
        // execution, including a second heap bound after the first sweep.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        if heap_views_submit() {
            // A2+C1: Offload descriptor sweep & refresh attachment from subrender
            // workers to `larp-heap-views` pre-warm + `Host::submit` delta attach.
            let host_ptr = std::ptr::from_ref(host) as usize;
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            register_picked_heap(host_ptr, heap_ptr);
            static SUBMIT_CLAIMED: AtomicU64 = AtomicU64::new(0);
            let stamp = crate::queue::presented().saturating_add(1);
            let claimant = SUBMIT_CLAIMED.load(Ordering::Acquire) < stamp
                && SUBMIT_CLAIMED.fetch_max(stamp, Ordering::AcqRel) < stamp;
            list.mark_heap_views(host_ptr, claimant);
            return Some(gpu);
        }
        // Legacy fallback (`LARP_HEAP_VIEWS_SUBMIT=0`): the pass runs once per
        // frame on the winning recording thread.
        static CLAIMED: AtomicU64 = AtomicU64::new(0);
        static COMPLETED: AtomicU64 = AtomicU64::new(0);
        static WHOLE_PASS: Mutex<()> = Mutex::new(());
        let frame = crate::frame::current();
        if CLAIMED.load(Ordering::Acquire) >= frame.saturating_add(1) {
            return Some(gpu);
        }
        let pass_at = crate::recordtimes::now();
        let Some(pass) = HeapPass::begin(&CLAIMED, &COMPLETED, &WHOLE_PASS, frame) else {
            crate::recordtimes::took(crate::recordtimes::HEAP_PASS_LOST, pass_at);
            return Some(gpu);
        };
        let started = std::time::Instant::now();
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
        let mut kept = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = kept
            .get_or_insert_with(Default::default)
            .entry(std::ptr::from_ref(host) as usize)
            .or_default();
        let (spans, _newest, views, slots_len) = sweep_heap_picks(picks, host, heap);
        drop(kept);
        let refresh_at = pass_at.map(|_| std::time::Instant::now());
        for (shadow, from, to, _) in spans.iter() {
            if shadow.unwatched() && !shadow.whole_due(frame) {
                continue;
            }
            shadow.refresh(list, *from, to - from, Ask::sized(Who::HeapViews, to - from));
        }
        crate::recordtimes::took(crate::recordtimes::HEAP_PASS_REFRESH, refresh_at);
        pass.finish();
        crate::recordtimes::took(crate::recordtimes::HEAP_PASS, pass_at);
        HEAP_PASS_VIEWS[0].fetch_add(slots_len as u64, Ordering::Relaxed);
        HEAP_PASS_VIEWS[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::debug!(
                slots = slots_len,
                views,
                copies = spans.len(),
                mb = spans.iter().map(|s| s.2 - s.1).sum::<u64>() >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views picked by index: those of the heap made ready"
            );
        }
        Some(gpu)
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a, size) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        if *size != 0 {
                            let _ = write!(text, " of {size} bytes");
                        }
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Diagnostics: a draw, dispatch or indirect execution was recorded
    /// into `list` (`compute`: with the compute roots). Its unordered access
    /// views ([`State::view_keys`]) are compared with those bound earlier in
    /// the host list (`crate::barriers` counts):
    /// - `indirect`, an indirect execution of the title's record: `None`
    ///   when clamped, else the record's range. As
    ///   [`crate::barriers::Execution`] has it: the record in a view bound
    ///   earlier in the list, and
    ///   whether a title barrier ordering execute-indirect stands after the
    ///   last such bind; or bound nowhere earlier in it.
    /// - Whether a command that may store bound one of the views earlier in
    ///   the list with no barrier call since: on the host nothing orders the
    ///   two (texture transitions the layer records at binds are not
    ///   counted as barrier calls: an upper bound).
    #[cfg(feature = "diagnostics")]
    fn note_views(&mut self, list: &HostList, compute: bool, indirect: Option<Option<(u64, u64)>>) {
        let (calls, ordering) = crate::barriers::epochs(list);
        let id = list.id();
        let mut views = std::mem::take(&mut self.views);
        if views.list != id {
            views.bound.clear();
            views.indirect = false;
            views.list = id;
        }
        views.keys.clear();
        let stores = self.view_keys(compute, &mut views.keys);
        if let Some(record) = indirect {
            use crate::barriers::Execution;
            let first = !std::mem::replace(&mut views.indirect, true);
            let e = match record {
                None => Execution::Clamped,
                Some((at, len)) => {
                    let r = ViewKey::Range(at, at.saturating_add(len.max(1)));
                    match views.bound.iter().filter(|b| b.key.meets(&r)).map(|b| b.ordering).max() {
                        Some(last) => Execution::Bound(last < ordering),
                        None => Execution::Elsewhere,
                    }
                }
            };
            crate::barriers::execution(e, first);
        }
        if views.keys.iter().any(|k| views.bound.iter().any(|b| b.stored == Some(calls) && b.key.meets(k))) {
            crate::barriers::unordered(indirect.is_some());
        }
        let Views { bound, keys, .. } = &mut views;
        for k in keys.iter() {
            match bound.iter_mut().find(|b| b.key == *k) {
                Some(b) => {
                    b.ordering = ordering;
                    if stores {
                        b.stored = Some(calls);
                    }
                }
                None => bound.push(Bound { key: *k, ordering, stored: stores.then_some(calls) }),
            }
        }
        self.views = views;
    }

    /// Diagnostics: the unordered access views the bound pipeline's stages
    /// name, into `keys`: root views by the title's address and the size
    /// its setter stored (4 bytes when none), the first view of each table
    /// entry the program reads as unordered access (buffers by the range
    /// they view, textures by resource); the layer's own slots and the views
    /// a program picks from the heap by index are not seen. Whether a stage
    /// may store.
    #[cfg(feature = "diagnostics")]
    fn view_keys(&self, compute: bool, keys: &mut Vec<ViewKey>) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                if let Some(&Root::View(address, size)) = roots.get(usize::from(slot)) {
                    keys.push(ViewKey::Range(address, address.saturating_add(size.max(4))));
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    (Some((at, len)), _) => ViewKey::Range(at, at.saturating_add(len.max(1))),
                    (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                        Some((base, size)) if desc.is_none() => {
                            ViewKey::Range(base as u64, (base as u64).saturating_add(size.max(1)))
                        }
                        _ => ViewKey::Texture(*r),
                    },
                    (None, View::Placed(true, _, desc)) => {
                        ViewKey::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize)
                    }
                    _ => continue,
                };
                keys.push(key);
            }
        }
        stores
    }

    /// Runs a dispatch on the host. `threads`: x, y and z count threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), else
    /// thread groups.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::dropped_draw();
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The console's structure builder never runs (`crate::bvh`): reached only with its
        // calls not hooked.
        if crate::pipeline::is_builder(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::dropped_draw();
            once!("ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not run");
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why_of(
                self.pipeline as This,
                "a stage of the console's ray-tracing structure builder, which never runs".to_owned(),
            );
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "dispatch: dropped, no host pipeline"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::dropped_draw();
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("dispatch: dropped, with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::dropped_draw();
            return;
        }
        let asked = [x, y, z];
        let [x, y, z] = if threads { groups_of(p, asked) } else { asked };
        #[cfg(feature = "diagnostics")]
        if threads {
            let all = |n: [u32; 3]| n.iter().map(|n| u64::from(*n)).product();
            crate::list::note_dispatch_x(all(asked), all([x, y, z]));
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("dispatch"));
        let role = p.stages.first().and_then(|s| s.shader.ambient);
        let can_skip_miss = role == Some(crate::ambient::Role::Miss)
            && crate::ambient::replace_miss()
            && p.stages.first().is_some_and(|s| {
                s.translated().used.iter().filter(|u| u.kind == ResourceType::Uav).count() == 1
            });
        let zero_skip_resolve = role == Some(crate::ambient::Role::Resolve)
            && crate::ambient::zero_replace_resolve();
        if ((role == Some(crate::ambient::Role::Resolve) && crate::ambient::replace_resolve())
            || zero_skip_resolve
            || can_skip_miss)
            && ![x, y, z].contains(&0)
        {
            let ok = if zero_skip_resolve {
                if self.ambient_zero_aux(list, p) {
                    if self.ambient(list, p, crate::ambient::Role::Resolve) {
                        true
                    } else {
                        // Restore title compute pipeline/root before falling back to title dispatch.
                        self.host_roots[1] = 0;
                        self.host_pipeline = 0;
                        self.sent.begin(true);
                        if !self.bind(list, p, true) {
                            return;
                        }
                        false
                    }
                } else {
                    false
                }
            } else {
                self.ambient(list, p, role.unwrap())
            };
            if ok {
                if can_skip_miss {
                    static MISS_SAID: std::sync::Once = std::sync::Once::new();
                    MISS_SAID.call_once(|| tracing::info!("ambient: skipping redundant CS_RayMiss (replaced directly by bound_light)"));
                }
                #[cfg(feature = "diagnostics")]
                self.note_views(list, true, None);
                self.counts.dispatched += 1;
                self.host_roots[1] = 0;
                self.host_pipeline = 0;
                self.sent.begin(true);
                return;
            }
        }
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, true, || format!("dispatch {x}x{y}x{z}"));
        match group_base(p) {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut base = 0;
                    while base < x {
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                        list.list.Dispatch((x - base).min(crate::indirect::PART), y, z);
                        base += crate::indirect::PART;
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                }
                self.sent.forget(true, param);
            }
            // SAFETY: an open list with everything set.
            _ => unsafe { list.list.Dispatch(x, y, z) },
        }
        order_after_dispatch(list, p);
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, true, None);
        self.counts.dispatched += 1;
        if let Some(role) = role
            && crate::ambient::on(role)
            && ![x, y, z].contains(&0)
            && self.ambient(list, p, role)
        {
            self.host_roots[1] = 0;
            self.host_pipeline = 0;
            self.sent.begin(true);
        }
    }

    /// Zero-clears all auxiliary 2D UAVs of `CS_ScreenProbes_TemporalResolve` (everything except `LIGHT`)
    /// so `CS_ScreenProbes_TemporalResolve` can be skipped cleanly without leaving uninitialized VRAM.
    fn ambient_zero_aux(&self, list: &HostList, p: &HostPipeline) -> bool {
        use crate::ambient::LIGHT;
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(host_heap) = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten()
        else {
            return false;
        };
        let mut aux: Vec<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> = Vec::with_capacity(12);
        for u in &t.used {
            if u.kind != ResourceType::Uav || u.root != RootType::Table {
                continue;
            }
            if (u.slot, u.table_offset_dwords) == LIGHT {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                return false;
            };
            let title_handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(view) = crate::descriptor::view(title_handle) else {
                return false;
            };
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Unordered(r, ..) => r,
                _ => return false,
            };
            let Some(host) = crate::resource::host_resource(resource as This) else {
                return false;
            };
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            let slot_idx = (u.table_offset_dwords / 8) as usize;
            let described = self.table_slots[1]
                .get(usize::from(u.slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let Some(handle) = (match described {
                Described::Transient(_) => {
                    let built = self.built_ref(true, At::Slot(u.slot));
                    built.words.get(slot_idx).map(|&w| host_heap.gpu_handle(w))
                }
                Described::Persistent(i) => {
                    let built = self.built_ref(true, At::Persistent(i));
                    built.words.get(slot_idx).map(|&w| host_heap.gpu_handle(w))
                }
                Described::None => crate::descriptor::host_gpu_handle(title_handle),
            }) else {
                return false;
            };
            aux.push((desc, handle));
        }
        if aux.is_empty() {
            return true;
        }
        crate::ambient::clear_zero_uavs(list, &aux)
    }

    /// Scene-adaptive indirect-light stand-in (`crate::ambient`) run right after
    /// `CS_ScreenProbes_TemporalResolve`, `CS_CacheScreenSpaceRadiance`,
    /// `CS_AccumulateLocalLightInscatteringVolume`, or `CS_SpatialFilterAlpha`.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, ALPHA, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, RADIANCE, Role, Views};
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
        };
        if role == Role::Miss && !crate::ambient::specular_on() {
            return false;
        }
        if role == Role::LightMix {
            return self.ambient_lightmix(list, p);
        }
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(host_heap) = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten()
        else {
            return false;
        };
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let title_handle = table + u64::from(offset) * 4;
            let view = crate::descriptor::view(title_handle)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            let slot_idx = (offset / 8) as usize;
            let described = self.table_slots[1]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let handle = match described {
                Described::Transient(_) => {
                    let built = self.built_ref(true, At::Slot(slot));
                    host_heap.gpu_handle(*built.words.get(slot_idx)?)
                }
                Described::Persistent(i) => {
                    let built = self.built_ref(true, At::Persistent(i));
                    host_heap.gpu_handle(*built.words.get(slot_idx)?)
                }
                Described::None => crate::descriptor::host_gpu_handle(title_handle)?,
            };
            Some((desc, handle))
        };
        let stencil_view = |view: Option<View>| -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        };
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Alpha => ALPHA,
            Role::Miss => MISS_LIGHT,
            Role::LightMix => unreachable!(),
        };
        let Some((of, image)) = entry(ResourceType::Uav, at) else {
            return false;
        };
        if role == Role::Resolve {
            static RESOLVE_UAVS_LOGGED: std::sync::Once = std::sync::Once::new();
            RESOLVE_UAVS_LOGGED.call_once(|| {
                let mut uavs = Vec::new();
                for u in &t.used {
                    if u.kind == ResourceType::Uav && u.root == RootType::Table {
                        if let Some((d, _)) = entry(ResourceType::Uav, (u.slot, u.table_offset_dwords)) {
                            uavs.push(format!(
                                "s{}+{} dim={:?} fmt={:?} {}x{}x{}",
                                u.slot, u.table_offset_dwords, d.Dimension, d.Format, d.Width, d.Height, d.DepthOrArraySize
                            ));
                        }
                    }
                }
                tracing::info!("ambient resolve UAVs ({}): {}", uavs.len(), uavs.join("; "));
            });
        }
        if role == Role::Miss && crate::ambient::fill_asked() {
            return crate::ambient::without_depth(list, &Views {
                image,
                depth: image,
                size: [of.Width as u32, of.Height],
                slices: 1,
                depth_size: [of.Width as u32, of.Height],
                history_depth: false,
            });
        }
        let depth = match role {
            Role::Resolve => {
                let usual = (!stencil_at(DEPTH)).then(|| entry(ResourceType::Srv, DEPTH)).flatten();
                usual.or_else(|| {
                    t.used
                        .iter()
                        .filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table)
                        .filter(|u| !stencil_at((u.slot, u.table_offset_dwords)))
                        .filter_map(|u| entry(ResourceType::Srv, (u.slot, u.table_offset_dwords)))
                        .find(|(d, _)| depth_like(d) && (d.Width, d.Height) == (of.Width, of.Height))
                })
            }
            Role::Miss => {
                let usual = (!stencil_at(MISS_DEPTH)).then(|| entry(ResourceType::Srv, MISS_DEPTH)).flatten();
                let found = usual.or_else(|| {
                    t.used
                        .iter()
                        .filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table)
                        .filter(|u| !stencil_at((u.slot, u.table_offset_dwords)))
                        .filter_map(|u| entry(ResourceType::Srv, (u.slot, u.table_offset_dwords)))
                        .find(|(d, _)| depth_like(d) && (d.Width, d.Height) == (of.Width * 2, of.Height * 2))
                });
                if found.is_none() {
                    return crate::ambient::without_depth(list, &Views {
                        image,
                        depth: image,
                        size: [of.Width as u32, of.Height],
                        slices: 1,
                        depth_size: [of.Width as u32, of.Height],
                        history_depth: false,
                    });
                }
                found
            }
            Role::Radiance | Role::Air | Role::Alpha => Some((of, image)),
            Role::LightMix => unreachable!(),
        };
        let Some((seen, depth)) = depth else {
            return false;
        };
        let ok = crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
            depth_size: [seen.Width as u32, seen.Height],
            history_depth: role == Role::Resolve
                && (depth_like(&seen) || seen.Format == DXGI_FORMAT_R32_FLOAT)
                && (seen.Width, seen.Height) == (of.Width, of.Height)
                && seen.SampleDesc.Count == 1 && of.SampleDesc.Count == 1
                && seen.DepthOrArraySize == 1 && of.DepthOrArraySize == 1,
        });
        if ok
            && role == Role::Resolve
            && !crate::rt::on()
            && !crate::ambient::replace_resolve()
            && !crate::ambient::zero_replace_resolve()
            && crate::ambient::aux_cap_on()
        {
            use crate::ambient::{RESOLVE_AUX_F3, RESOLVE_AUX_U32};
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_UINT,
            };
            let matches_2d = |d: &D3D12_RESOURCE_DESC, fmt| {
                d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    && d.Format == fmt
                    && d.Width == of.Width
                    && d.Height == of.Height
                    && d.DepthOrArraySize == 1
                    && d.SampleDesc.Count == 1
            };
            let u0 = entry(ResourceType::Uav, RESOLVE_AUX_U32[0]);
            let u1 = entry(ResourceType::Uav, RESOLVE_AUX_U32[1]);
            let u2 = entry(ResourceType::Uav, RESOLVE_AUX_U32[2]);
            let u3 = entry(ResourceType::Uav, RESOLVE_AUX_U32[3]);
            let f3 = entry(ResourceType::Uav, RESOLVE_AUX_F3);
            if let (Some((d0, h0)), Some((d1, h1)), Some((d2, h2)), Some((d3, h3)), Some((df, hf))) =
                (u0, u1, u2, u3, f3)
                && matches_2d(&d0, DXGI_FORMAT_R32_UINT)
                && matches_2d(&d1, DXGI_FORMAT_R32_UINT)
                && matches_2d(&d2, DXGI_FORMAT_R32_UINT)
                && matches_2d(&d3, DXGI_FORMAT_R32_UINT)
                && matches_2d(&df, DXGI_FORMAT_R11G11B10_FLOAT)
            {
                crate::ambient::clamp_aux_uavs(list, [of.Width as u32, of.Height], image, [h0, h1, h2, h3], hf);
            }
        }
        ok
    }

    /// Exposure-adaptive auto-brightness floor after `LightMixOutputCS_Scene_*`
    /// when hardware ray tracing is off (fixes Issue #16: indoor phone screen
    /// fading to black as `CS_IrradianceCache` decays to zero).
    fn ambient_lightmix(&self, list: &HostList, p: &HostPipeline) -> bool {
        use crate::ambient::{
            LIGHTMIX_COUNTS, LIGHTMIX_EXPOSURE, LIGHTMIX_FLAG_IRRADIANCE_AUTO, LIGHTMIX_LIST_A_IN,
            LIGHTMIX_LIST_A_OUT, LIGHTMIX_LIST_B_IN, LIGHTMIX_LIST_B_OUT, LIGHTMIX_PARAMS,
            LightMixItem, LightMixParams,
        };
        if crate::rt::on() || crate::ambient::emitters_scale().is_none() {
            return false;
        }
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(host_heap) = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten()
        else {
            return false;
        };
        let title_view = |kind: ResourceType, (slot, offset): (u8, u32)| -> Option<(u64, View)> {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let &Root::Table(table) = self.roots_ref(true).get(usize::from(slot))? else {
                return None;
            };
            let title_handle = table + u64::from(offset) * 4;
            let view = crate::descriptor::view(title_handle)?;
            Some((title_handle, view))
        };
        let gpu_slot = |(slot, offset): (u8, u32), title_handle: u64| -> Option<(D3D12_GPU_DESCRIPTOR_HANDLE, u32)> {
            let &Root::Table(table) = self.roots_ref(true).get(usize::from(slot))? else {
                return None;
            };
            let slot_idx = (offset / 8) as usize;
            let described = self.table_slots[1]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let word = match described {
                Described::Transient(_) => *self.built_ref(true, At::Slot(slot)).words.get(slot_idx)?,
                Described::Persistent(i) => *self.built_ref(true, At::Persistent(i)).words.get(slot_idx)?,
                Described::None => {
                    let h = crate::descriptor::host_gpu_handle(title_handle)?;
                    return Some((h, 0));
                }
            };
            if word & larp_shader::emit::BYTES_IN_HEAP != 0 {
                return None;
            }
            let host_slot = table_word_slot(word);
            let shift = host_heap.shift_of(host_slot);
            Some((host_heap.gpu_handle(host_slot), shift))
        };

        // 1. Validate 1x1 exposure SRV (`Srv s0+784`).
        let Some((exp_handle_t, exp_view)) = title_view(ResourceType::Srv, LIGHTMIX_EXPOSURE) else {
            return false;
        };
        let exp_view = crate::descriptor::host::placed_texture(&exp_view).unwrap_or(exp_view);
        let View::Shader(exp_res, _) = exp_view else {
            return false;
        };
        let Some(exp_host) = crate::resource::host_resource(exp_res as This) else {
            return false;
        };
        // SAFETY: live D3D12 resource.
        let exp_desc = unsafe { exp_host.GetDesc() };
        if exp_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || exp_desc.Width != 1 || exp_desc.Height != 1 {
            return false;
        }
        let Some((exposure, _)) = gpu_slot(LIGHTMIX_EXPOSURE, exp_handle_t) else {
            return false;
        };

        // 2. Validate raw-rewritten structured output UAVs (`Uav s1+48` list A, `Uav s1+40` list B).
        let uav_info = |at: (u8, u32)| -> Option<(D3D12_GPU_DESCRIPTOR_HANDLE, u32, u32)> {
            let (th, view) = title_view(ResourceType::Uav, at)?;
            let (_, bytes) = crate::descriptor::host::buffer_range(&view)?;
            let max_elems = (bytes / 16) as u32;
            if max_elems == 0 {
                return None;
            }
            let (handle, shift) = gpu_slot(at, th)?;
            if shift > 12 || (shift & 3) != 0 {
                return None;
            }
            Some((handle, shift, max_elems))
        };
        let Some((out_a, shift_a, max_a)) = uav_info(LIGHTMIX_LIST_A_OUT) else {
            return false;
        };
        let Some((out_b, shift_b, max_b)) = uav_info(LIGHTMIX_LIST_B_OUT) else {
            return false;
        };

        // 3. Read curve constants `[s0, s1, s2, s3, s40]` from `Cbv s1+72` (32 bytes).
        let Some((_, View::Constant(cb_addr, cb_size))) = title_view(ResourceType::Cbv, LIGHTMIX_PARAMS) else {
            return false;
        };
        if cb_size < 20 {
            return false;
        }
        let mut cb_bytes = [0u8; 32];
        if !crate::host::read_into(cb_addr as *const u8, &mut cb_bytes[..20]) {
            return false;
        }
        let f32_at = |buf: &[u8], off: usize| -> f32 {
            f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let u32_at = |buf: &[u8], off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let params = LightMixParams {
            s0: f32_at(&cb_bytes, 0),
            s1: f32_at(&cb_bytes, 4),
            s2: f32_at(&cb_bytes, 8),
            s3: f32_at(&cb_bytes, 12),
            s40: f32_at(&cb_bytes, 16),
            shift_a,
            shift_b,
        };

        // 4. Read `[count_a, count_b]` from `Srv s1+24` (8 bytes).
        let Some((_, counts_view)) = title_view(ResourceType::Srv, LIGHTMIX_COUNTS) else {
            return false;
        };
        let Some((counts_addr, counts_len)) = crate::descriptor::host::buffer_range(&counts_view) else {
            return false;
        };
        if counts_len < 8 {
            return false;
        }
        let mut count_bytes = [0u8; 8];
        if !crate::host::read_into(counts_addr as *const u8, &mut count_bytes) {
            return false;
        }
        let count_a = u32_at(&count_bytes, 0).min(max_a);
        let count_b = u32_at(&count_bytes, 4).min(max_b);
        if count_a == 0 && count_b == 0 {
            return false;
        }

        // 5. Collect entries from `Srv s1+16` (list A) and `Srv s1+32` (list B)
        //    that have `LIGHTMIX_FLAG_IRRADIANCE_AUTO` (`0x100`) set at offset 64.
        let mut items: Vec<LightMixItem> = Vec::new();
        let mut scratch = Vec::new();
        let mut collect = |at: (u8, u32), count: u32, list_b: bool| {
            if count == 0 {
                return;
            }
            let Some((_, view)) = title_view(ResourceType::Srv, at) else {
                return;
            };
            let Some((addr, len)) = crate::descriptor::host::buffer_range(&view) else {
                return;
            };
            let n = count.min((len / 128) as u32) as usize;
            if n == 0 {
                return;
            }
            let byte_len = n * 128;
            scratch.resize(byte_len, 0u8);
            if !crate::host::read_into(addr as *const u8, &mut scratch) {
                return;
            }
            for i in 0..n {
                let base = i * 128;
                let flags = u32_at(&scratch, base + 64);
                if flags & LIGHTMIX_FLAG_IRRADIANCE_AUTO == 0 {
                    continue;
                }
                let base_intensity = f32_at(&scratch, base + 44);
                if base_intensity.is_finite() && base_intensity > 0.0 {
                    items.push(LightMixItem { index: i as u32, list_b, base_intensity });
                }
            }
        };
        collect(LIGHTMIX_LIST_A_IN, count_a, false);
        collect(LIGHTMIX_LIST_B_IN, count_b, true);
        if items.is_empty() {
            return false;
        }

        crate::ambient::lightmix_floor(list, &params, &items, exposure, out_a, out_b)
    }

    /// Tracks planar mirror G-Buffer views during `PS_MIRROR_PBR_MATERIAL_*`
    /// and runs [`crate::ambient::mirror_after`] once right after
    /// `ps_mirror_volumetric_scattering_transmittance` when hardware RT is off.
    fn after_mirror_draw(&mut self, list: &HostList) {
        use crate::ambient::{MIRROR_ALBEDO, MIRROR_DEPTH, MirrorRole, MirrorViews};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        let Some((ps_stage, role)) = p
            .stages
            .iter()
            .find_map(|s| s.shader.mirror.map(|r| (s, r)))
        else {
            return;
        };
        match role {
            MirrorRole::Pbr => {
                let Some(&rt0) = self.targets.first() else {
                    return;
                };
                if rt0 == 0 {
                    return;
                }
                if self
                    .mirror_views
                    .is_some_and(|v| v.target_rt0 == rt0 && v.heap_key == self.heaps[0])
                {
                    return;
                }
                let Some(rt_host) = crate::resource::host_resource(rt0 as This) else {
                    return;
                };
                // SAFETY: live render target resource.
                let rt_desc = unsafe { rt_host.GetDesc() };
                if rt_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    || rt_desc.Format != DXGI_FORMAT_R11G11B10_FLOAT
                    || rt_desc.SampleDesc.Count != 1
                    || rt_desc.Width == 0
                    || rt_desc.Height == 0
                {
                    return;
                }
                let Some(host_heap) = (self.heaps[0] != 0)
                    .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                    .flatten()
                else {
                    return;
                };
                let t = ps_stage.translated();
                let resolve_2d = |(slot, offset): (u8, u32)| -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
                    t.used.iter().find(|u| {
                        u.kind == ResourceType::Srv
                            && u.root == RootType::Table
                            && (u.slot, u.table_offset_dwords) == (slot, offset)
                    })?;
                    let &Root::Table(table) = self.roots_ref(false).get(usize::from(slot))? else {
                        return None;
                    };
                    let title_handle = table + u64::from(offset) * 4;
                    let view = crate::descriptor::view(title_handle)?;
                    let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                    let View::Shader(res, _) = view else {
                        return None;
                    };
                    let host = crate::resource::host_resource(res as This)?;
                    // SAFETY: live texture resource.
                    let desc = unsafe { host.GetDesc() };
                    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        || desc.Width != rt_desc.Width
                        || desc.Height != rt_desc.Height
                        || desc.SampleDesc.Count != 1
                    {
                        return None;
                    }
                    let slot_idx = (offset / 8) as usize;
                    let described = self.table_slots[0]
                        .get(usize::from(slot))
                        .filter(|s| s.table == table)
                        .map_or(Described::None, |s| s.described);
                    let word = match described {
                        Described::Transient(_) => *self.built_ref(false, At::Slot(slot)).words.get(slot_idx)?,
                        Described::Persistent(i) => *self.built_ref(false, At::Persistent(i)).words.get(slot_idx)?,
                        Described::None => return crate::descriptor::host_gpu_handle(title_handle),
                    };
                    if word & larp_shader::emit::BYTES_IN_HEAP != 0 {
                        return None;
                    }
                    Some(host_heap.gpu_handle(table_word_slot(word)))
                };
                let (Some(albedo), Some(depth)) = (resolve_2d(MIRROR_ALBEDO), resolve_2d(MIRROR_DEPTH)) else {
                    return;
                };
                self.mirror_views = Some(MirrorViews {
                    target_rt0: rt0,
                    heap_key: self.heaps[0],
                    albedo,
                    depth,
                    size: [rt_desc.Width as u32, rt_desc.Height],
                });
            }
            MirrorRole::Fog => {
                let Some(views) = self.mirror_views.take() else {
                    return;
                };
                if self.targets.len() != 1
                    || self.targets.first().copied() != Some(views.target_rt0)
                    || self.heaps[0] != views.heap_key
                {
                    return;
                }
                if crate::ambient::mirror_after(list, &views) {
                    self.host_roots[0] = 0;
                    self.host_pipeline = 0;
                    self.sent.begin(false);
                    if self.topology_set && self.topology != 4 {
                        let t = self.topology;
                        self.topology_set = false;
                        self.set_topology(list, t);
                    }
                }
            }
        }
    }

    /// With the pass recorder on (`crate::passrec`), before an execution of
    /// the bound pipeline (`what`: the command as recorded): what it reads
    /// is recorded, and what [`crate::passrec::after`] copies of what it
    /// writes.
    #[cfg(feature = "diagnostics")]
    fn record_before(&self, list: &HostList, compute: bool, what: impl FnOnce() -> String) -> Option<crate::passrec::Token> {
        if !crate::passrec::on() {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let (targets, depth): (&[usize], _) =
            if compute { (&[], None) } else { (&self.targets, Some((self.depth, self.depth_state != DEPTH_READ))) };
        crate::passrec::before(list, p, what, || self.record_views(p, compute), targets, depth)
    }

    /// The views the tables of `p`'s stages name, as the title's records
    /// have them now: each table's entries the stage names and those it
    /// picks by a root constant (a range of several views is named by its
    /// first; a view the program reaches by a heap index it computes is not
    /// here).
    #[cfg(feature = "diagnostics")]
    fn record_views(&self, p: &HostPipeline, compute: bool) -> Vec<crate::passrec::Named> {
        let roots = self.roots_ref(compute);
        let mut out = Vec::new();
        for stage in &p.stages {
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                let mut entries: Vec<u32> = table_plan
                    .named
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.is_some())
                    .map(|(k, _)| k as u32)
                    .collect();
                for index in &table_plan.indexed {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    entries.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                entries.sort_unstable();
                entries.dedup();
                for k in entries.into_iter().filter(|&k| k < LIST_MOST) {
                    if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                        out.push(crate::passrec::Named { stage: stage.shader.stage, slot: table_plan.slot, entry: k, view });
                    }
                }
            }
        }
        out
    }

    /// Before a draw in a frame whose targets are dumped: the grid of
    /// pixels of its first target (`capture::probe_cells`), read now or as
    /// the draw before it on this list left it. With the draw's line in the
    /// frame's operations, for [`State::cells_after`].
    #[cfg(feature = "diagnostics")]
    fn cells_before(&self, list: &HostList) -> Option<(u64, usize, u64)> {
        let target = *self.targets.first()?;
        let texture = crate::resource::host_made(target as This)?;
        let (on, of, slot) = CELLS_READ.with(std::cell::Cell::get);
        let before = if on == std::ptr::from_ref(list) as usize && of == target {
            slot
        } else {
            crate::capture::probe_cells(&list.list, texture)?
        };
        Some((crate::capture::last_op(), target, before))
    }

    /// After the draw [`State::cells_before`] was called for: reads the
    /// grid again and notes the two for the frame's `frame-<n>-cells.txt`.
    #[cfg(feature = "diagnostics")]
    fn cells_after(&self, list: &HostList, before: Option<(u64, usize, u64)>) {
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        let Some((op, target, before)) = before else { return };
        let Some(texture) = crate::resource::host_made(target as This) else { return };
        let Some(after) = crate::capture::probe_cells(&list.list, texture) else { return };
        crate::capture::cells_of_draw(op, target, before, after);
        CELLS_READ.with(|c| c.set((std::ptr::from_ref(list) as usize, target, after)));
    }

    /// With `LARP_DUMP_DRAW_BYTES`, in a frame whose targets are dumped,
    /// after the draw's line in the frame's operations and before the draw:
    /// for each stage whose hash the switch names, the views its program
    /// reads, with where the host holds each one's bytes, to
    /// `capture::draw_bytes` (`frame-<n>-bytes.txt`).
    ///
    /// `arguments`: an indirect execution's record, read with the first
    /// named stage. Of a dispatch only that is read.
    #[cfg(feature = "diagnostics")]
    fn draw_bytes(&self, list: &HostList, arguments: Option<crate::capture::ByteView>) {
        let Some(wanted) = crate::capture::bytes_wanted() else { return };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        let mut arguments = arguments;
        // (The draw's line: the dump's own wait adds one.)
        let op = crate::capture::last_op();
        for stage in &p.stages {
            let hash = stage.shader.hash.to_ascii_lowercase();
            let mut entries = wanted.iter().filter(|w| hash.starts_with(w.hash.as_str())).peekable();
            if entries.peek().is_none() {
                continue;
            }
            let follows: Vec<&crate::capture::Follow> = entries.flat_map(|w| &w.follows).collect();
            let (notes, mut views) = if p.compute {
                (vec!["a dispatch: only its arguments are read".to_owned()], Vec::new())
            } else {
                self.bytes_of(stage, &follows)
            };
            if let Some(arguments) = arguments.take() {
                views.insert(0, arguments);
            }
            crate::capture::draw_bytes(list, op, stage.shader.hash.clone(), notes, views);
        }
    }

    /// [`State::draw_bytes`] for one stage of a draw: lines for what is not
    /// read, and the views to read (each with its name in the op record,
    /// its title address, and the host buffer and offset holding its bytes
    /// as the bind found them, or why none is read). Then, per follow, the
    /// source's word and the target's bytes at the offset it gives, or the
    /// bytes of the view its heap pick names.
    #[cfg(feature = "diagnostics")]
    fn bytes_of(
        &self,
        stage: &crate::pipeline::host::Stage,
        follows: &[&crate::capture::Follow],
    ) -> (Vec<String>, Vec<crate::capture::ByteView>) {
        use crate::capture::ByteView;
        // The host buffer, the offset in it, what it is, and the bytes of
        // it from there that hold the view's memory; or why none is read.
        type Host = Result<(ID3D12Resource, u64, String, u64), String>;
        let t = stage.translated();
        let mut notes = Vec::new();
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
            notes.push("reads title memory by address too: those reads are not listed".to_owned());
        }
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
            notes.push("picks buffers from the view heap by index too: only those user data names are listed".to_owned());
        }
        // A host copy at a title address: its buffer and the address's
        // offset there.
        let copy_at = |s: &crate::shadow::Shadow, address: u64| -> (ID3D12Resource, u64, String, u64) {
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let what = format!("copy {} {}", s.id(), s.placement());
            (s.buffer.clone(), s.gpu(address) - base, what, s.left(address))
        };
        // A buffer view's host bytes: the copy the slot's making finds.
        let buffer_view = |view: &View| -> Option<(u64, u64, Host)> {
            let (address, len) = crate::descriptor::host::buffer_range(view)?;
            let host = match crate::descriptor::host::buffer_copy(view) {
                Some((s, a, _)) => Ok(copy_at(&s, a)),
                None if len == 0 => Err("an empty view".to_owned()),
                None => Err("no host copy".to_owned()),
            };
            Some((address, len, host))
        };
        // (name, title address, view bytes if known, host)
        let mut base: Vec<(String, u64, Option<u64>, Host)> = Vec::new();
        for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav")] {
            for &(slot, _) in views {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                let name = format!("root{slot} {what}");
                let Some(&Root::View(address, size)) = self.roots_ref(false).get(usize::from(slot)) else {
                    notes.push(format!("{name}: not set"));
                    continue;
                };
                if crate::shadow::in_null_page(address) {
                    notes.push(format!("{name} {address:#x}: a null address (a buffer of zeros)"));
                    continue;
                }
                let block = self
                    .upload_blocks
                    .iter()
                    .find(|b| b.start <= address && address - b.start < b.len);
                let host: Host = match block {
                    // A view inside a block the list handed out: the
                    // block's bytes in the list's upload memory.
                    Some(UploadBlock { start, len, copy: Some((buffer, offset, gpu)) })
                        if what != "uav" && (what == "srv" || (gpu + address - start) % 256 == 0) =>
                    {
                        let into = address - start;
                        Ok((buffer.clone(), offset + into, "list upload block".to_owned(), len - into))
                    }
                    Some(UploadBlock { copy: None, .. }) if what != "uav" => {
                        Err("in a list upload block not yet copied".to_owned())
                    }
                    _ => match crate::shadow::find(address, 1) {
                        None => Err("no host copy".to_owned()),
                        // A root constant view not on 256 bytes of a copy
                        // the GPU does not own: filled in scratch (`root_view`).
                        Some(s) if what == "cbv" && s.gpu(address) % 256 != 0 && !s.owned() => Err(
                            "constants not on 256 bytes of their copy: filled from title memory into list scratch at \
                             submission"
                                .to_owned(),
                        ),
                        Some(s) => Ok(copy_at(&s, address)),
                    },
                };
                base.push((name, address, (size != 0).then_some(size), host));
            }
        }
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let kind = format!("{:?}", u.kind).to_ascii_lowercase();
            let name = format!("s{}+{} {kind}", u.slot, u.table_offset_dwords);
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                notes.push(format!("{name}: table not set"));
                continue;
            };
            match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                None => notes.push(format!("{name}: no view in the title's slot")),
                Some(View::Constant(address, size)) => {
                    let len = u64::from(size);
                    let on_card = crate::shadow::find(address, len).filter(|s| {
                        let (a, end) = (address as usize, (address + len) as usize);
                        (crate::host::late()
                            && crate::host::flights_write(a, end)
                            && !s.writes_stay()
                            && crate::host::flights_write_only(s, a, end))
                            || ((crate::regions::owned(a, size as usize) || crate::pieces::holds(address, len))
                                && s.owned())
                    });
                    let host = match on_card {
                        // Copied on the card from its host copy, on the list.
                        Some(s) => Ok(copy_at(&s, address)),
                        None => Err("constants: filled from title memory into list scratch at submission".to_owned()),
                    };
                    base.push((name, address, Some(len), host));
                }
                Some(view) => {
                    if let Some((address, len, host)) = buffer_view(&view) {
                        base.push((name, address, Some(len), host));
                    }
                }
            }
        }
        // User data that names a slot of the view heap holding a buffer
        // view (as the op record reads them).
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        for u in &t.host.user_data {
            if let RootType::Other(_) = u.root {
                continue;
            }
            let v = self.user_value(false, u.slot, u.root, u.dword);
            let index = if u.root == RootType::Table { v / 32 } else { v };
            let Some(view) = heap.and_then(|h| h.handle(index)).and_then(crate::descriptor::view) else {
                continue;
            };
            if let Some((address, len, host)) = buffer_view(&view) {
                base.push((format!("u{} heap slot {index}", u.index), address, Some(len), host));
            }
        }
        // The host side of the bytes `by` past a view's first.
        let shift = |host: &Host, by: u64| -> Host {
            match host.clone()? {
                (_, _, what, left) if by >= left => Err(format!("{what}: {by:#x} is past the bytes it holds ({left:#x})")),
                (buffer, offset, what, left) => Ok((buffer, offset + by, what, left - by)),
            }
        };
        let mut views: Vec<ByteView> = base
            .iter()
            .map(|(name, address, len, host)| ByteView {
                label: name.clone(),
                address: *address,
                // A view of unknown length: its first 128 bytes.
                len: len.unwrap_or(128).min(crate::capture::BYTES_SLOT),
                note: len.map(|l| format!("view {l:#x}")).unwrap_or_default(),
                host: host.clone(),
            })
            .collect();
        let named = |n: &str| base.iter().find(|b| b.0.split(' ').next() == Some(n));
        // `len` bytes of a view from byte `by`, in pieces of what one read
        // holds.
        let pieces = |views: &mut Vec<ByteView>, label: &str, note: String, address: u64, host: &Host, by: u64, len: u64| {
            const PIECE: u64 = 128;
            for at in (0..len).step_by(PIECE as usize) {
                views.push(ByteView {
                    label: if at == 0 { label.to_owned() } else { format!("{label} +{at:#x}") },
                    address: address.wrapping_add(by + at),
                    len: (len - at).min(PIECE),
                    note: if at == 0 { note.clone() } else { String::new() },
                    host: shift(host, by + at),
                });
            }
        };
        for f in follows {
            if let Some(pick) = &f.pick {
                let spec = format!("heap@{}", f.source);
                let Some(u) = t
                    .host
                    .user_data
                    .iter()
                    .find(|u| u.index == pick.user && !matches!(u.root, RootType::Other(_)))
                else {
                    notes.push(format!("{spec}: the program has no such user data"));
                    continue;
                };
                let v = u64::from(self.user_value(false, u.slot, u.root, u.dword));
                let slot = v & pick.slot_mask;
                let picked = heap
                    .and_then(|h| h.handle(slot as u32))
                    .and_then(crate::descriptor::view)
                    .and_then(|view| buffer_view(&view));
                let Some((address, len, host)) = picked else {
                    notes.push(format!("{spec}: value {v:#x}, heap slot {slot} holds no buffer view"));
                    continue;
                };
                let by = ((v >> pick.shift) & pick.element_mask).wrapping_mul(f.scale);
                let note = format!(
                    "value {v:#x}: heap slot {slot}, view {address:#x} of {len:#x} bytes, from byte {by:#x}{}",
                    if by >= len { ", past its end" } else { "" }
                );
                pieces(&mut views, &spec, note, address, &host, by, f.len);
                continue;
            }
            let mut spec = format!("{}@{}.{}", f.target, f.source, f.word);
            if f.shift != 0 {
                spec.push_str(&format!(">>{}", f.shift));
            }
            if f.mask != u64::from(u32::MAX) {
                spec.push_str(&format!("&{}", f.mask));
            }
            spec.push_str(&format!("*{}", f.scale));
            if f.count != 1 {
                spec.push_str(&format!("^{}/{}", f.count, f.stride));
            }
            let Some(source) = named(&f.source) else {
                notes.push(format!("{spec}: the program reads no such view"));
                continue;
            };
            // `None`: the heap slot the value names (`slot@`).
            let target = if f.target == "slot" {
                None
            } else {
                let Some(target) = named(&f.target) else {
                    notes.push(format!("{spec}: the program reads no such view"));
                    continue;
                };
                Some(target)
            };
            // Per heap slot named, the elements that name it.
            let mut slots: std::collections::BTreeMap<u64, Vec<u64>> = std::collections::BTreeMap::new();
            let (mut spent, mut unreadable) = (0u64, 0u64);
            for e in 0..f.count {
                let at = e * f.stride + f.word * 4;
                let past = source.2.is_some_and(|l| at + 4 > l);
                if past && f.count > 1 {
                    notes.push(format!("{spec}: element {e} on is past the source view's end"));
                    break;
                }
                if f.count == 1 && target.is_some() {
                    views.push(ByteView {
                        label: format!("{} word {}", f.source, f.word),
                        address: source.1 + at,
                        len: 4,
                        note: if past { "past the view's end".to_owned() } else { String::new() },
                        host: shift(&source.3, at),
                    });
                }
                let mut word = [0u8; 4];
                if !crate::host::read_title((source.1 + at) as *const u8, &mut word) {
                    unreadable += 1;
                    continue;
                }
                let word = u64::from(u32::from_le_bytes(word));
                let by = ((word >> f.shift) & f.mask).wrapping_mul(f.scale);
                let Some(target) = target else {
                    slots.entry(by).or_default().push(e);
                    continue;
                };
                if spent + f.len > crate::capture::FOLLOW_MOST {
                    notes.push(format!("{spec}: elements from {e} on not read (more than the bytes one follow reads)"));
                    break;
                }
                spent += f.len;
                let note = format!(
                    "word {word:#x} -> {by:#x} into the view{}",
                    if target.2.is_some_and(|l| by >= l) { ", past its end" } else { "" }
                );
                let label = if f.count == 1 {
                    format!("{}@{}.{}", f.target, f.source, f.word)
                } else {
                    format!("{}@{}.{}[{e}]", f.target, f.source, f.word)
                };
                pieces(&mut views, &label, note, target.1, &target.3, by, f.len);
            }
            if unreadable > 0 {
                notes.push(format!("{spec}: the source's word is unreadable in {unreadable} element(s)"));
            }
            let view_heap = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .map(|&h| crate::descriptor::heap(h as This))
                .find(|h| !h.samplers());
            for (index, elements) in &slots {
                let mut named_by: Vec<String> = elements.iter().take(8).map(u64::to_string).collect();
                if elements.len() > 8 {
                    named_by.push(format!("and {} more", elements.len() - 8));
                }
                let what = match (u32::try_from(*index), view_heap) {
                    (Err(_), _) => "past any heap".to_owned(),
                    (_, None) => "no view heap set".to_owned(),
                    (Ok(index), Some(h)) => match h.host() {
                        Some(host) => host.describe_pick(index, h.handle(index)),
                        None => "the view heap has no host heap".to_owned(),
                    },
                };
                notes.push(format!(
                    "{spec}: heap slot {index} (named by {} element(s): {}): {what}",
                    elements.len(),
                    named_by.join(" ")
                ));
            }
        }
        (notes, views)
    }

    /// What a draw or dispatch runs, for the device-removed report of a
    /// build without diagnostics (`HostList::note_program`): its kind and
    /// the pipeline, whose name is its programs'.
    #[cfg(not(feature = "diagnostics"))]
    fn program_text(&self, kind: &str) -> String {
        match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) => format!("{kind} {}", p.name),
            None => kind.to_owned(),
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        let _ = write!(text, " {{mem {}}}", self.placements(&kind, compute).join(","));
        // The timing run's slowest programs: everything they bind, said in
        // the report (`crate::copystat::where_wanted`).
        if crate::host::timing_run()
            && let Some(key) = crate::copystat::where_wanted(&text)
        {
            crate::copystat::where_note(key, self.where_text(&kind, compute));
        }
        text
    }

    /// `LARP_WATCH_PICKS` (`crate::pickwatch`): for a stage of `p` that
    /// is the watched program, the slots it picks by the indices in its
    /// table, each with what the host heap holds there now, and the four
    /// floats of its constants.
    #[cfg(feature = "diagnostics")]
    fn watch_picks(&self, p: &HostPipeline, compute: bool) {
        use crate::pickwatch;
        let Some(w) = pickwatch::wanted() else { return };
        if self.heaps[0] == 0 {
            return;
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        let Some(host) = heap.host() else { return };
        // The view the listing names `s<slot>+<dword>`.
        let named = |(slot, dword): pickwatch::Named| match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        for stage in &p.stages {
            let program = stage.shader.hash.to_string();
            if !program.starts_with(&w.hash) {
                continue;
            }
            let t = stage.translated();
            let Some(u) = t.host.user_data.iter().find(|u| u.index == w.user) else { continue };
            let offset = match u.root {
                RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                _ => self.user_value(compute, u.slot, u.root, u.dword),
            };
            let Some(View::Placed(_, _, desc)) = named(w.heap_view) else { continue };
            let table = (u64::from(desc[10]) | u64::from(desc[11]) << 32) + u64::from(offset);
            for &at in &w.offsets {
                let Some(slot) = pickwatch::peek::<u32>(table + u64::from(at)) else { continue };
                let handle = heap.handle(slot);
                if pickwatch::pick_changed(table, at, slot, host.pick_key(slot, handle)) {
                    pickwatch::say_pick(&program, table, at, slot, &host.describe_pick(slot, handle));
                }
            }
            // The floats' view: constants, or a buffer view (the glass reads
            // them from the first record of a buffer view of its draw).
            let floats_at = w.constants.and_then(|(view, byte)| {
                let address = match named(view)? {
                    View::Constant(address, _) => address,
                    view => crate::descriptor::host::buffer_range(&view)?.0,
                };
                Some(address + u64::from(byte))
            });
            if let Some(at) = floats_at
                && let Some(values) = pickwatch::peek::<[f32; 4]>(at)
            {
                pickwatch::floats(&program, table, values);
            }
        }
    }

    /// The heap of the element stride table of the bound view heap
    /// ([`larp_shader::emit::SLOT_STRIDES`]; diagnostics).
    #[cfg(feature = "diagnostics")]
    fn strides_heap(&self) -> Option<String> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        Some(crate::host::heap_kind(heap.host()?.strides_buffer()?))
    }

    /// Everything a command binds, for the timing run's report on the
    /// slowest programs (diagnostics): the command (group counts of a
    /// dispatch; an indirect one's arguments are the card's, written
    /// before it runs, and are not read here), then per stage its root
    /// views and the views its tables name, each with the title range, the
    /// host copy's range and placement ([`crate::shadow::Shadow::placement`])
    /// and the heap its buffer was made in, whether the program may write
    /// it, textures with their size and heap; our directory of title memory
    /// by address with what it numbers, our fault notes and stride table;
    /// a draw's vertex and index buffers.
    #[cfg(feature = "diagnostics")]
    fn where_text(&self, kind: &str, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return format!("{kind}: no host pipeline");
        };
        let copy = |s: &crate::shadow::Shadow| {
            let (start, len) = s.span();
            format!(
                "copy {start:#x}+{len:#x} {} {}{}",
                s.placement(),
                crate::host::heap_kind(&s.buffer),
                if s.writes_pending() { " (shader writes pending)" } else { "" }
            )
        };
        let texture = |r: This| {
            crate::resource::host_made(r).map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!(
                    "texture dim {} {}x{}x{} mips {} f{} {}",
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::heap_kind(t)
                )
            })
        };
        let mut text = format!("{kind} {}", p.name);
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}: stores {} stores-by-address {}", stage.shader.hash, t.stores, t.stores_by_address);
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                let _ = write!(text, "; reads title memory by address: {}", crate::memory::where_text());
            }
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
                let _ = write!(
                    text,
                    "; picks buffers from the view heap by index (any buffer view of the heap; not listed), stride table {}",
                    self.strides_heap().unwrap_or_else(|| "none".into())
                );
            }
            for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav (written)")] {
                for &(slot, _) in views {
                    if slot >= larp_shader::emit::sites::SLOT_RTAS {
                        continue;
                    }
                    match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(&Root::View(address, size)) => {
                            let host = crate::shadow::find(address, 1).map(|s| copy(&s)).unwrap_or_else(|| "no copy".into());
                            let _ = write!(text, "; root {slot} {what} {address:#x} size {size:#x}: {host}");
                        }
                        _ => {
                            let _ = write!(text, "; root {slot} {what} not set");
                        }
                    }
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    let _ = write!(text, "; table {}+{} {:?} not set", u.slot, u.table_offset_dwords, u.kind);
                    continue;
                };
                let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
                let what = match &view {
                    None => "no view".to_owned(),
                    Some(View::Constant(address, size)) => format!("constants {address:#x} size {size:#x} (scratch: up)"),
                    Some(v) => match crate::descriptor::host::buffer_copy(v) {
                        Some((s, address, len)) => format!("buffer {address:#x} size {len:#x}: {}", copy(&s)),
                        None => match v {
                            View::Shader(r, _) | View::Unordered(r, ..) => {
                                texture(*r as This).unwrap_or_else(|| describe(Some(v)))
                            }
                            _ => describe(Some(v)),
                        },
                    },
                };
                let written = matches!(view, Some(View::Unordered(..)) | Some(View::Placed(true, ..)));
                let _ = write!(
                    text,
                    "; table {}+{} {:?}{}: {what}",
                    u.slot,
                    u.table_offset_dwords,
                    u.kind,
                    if written { " (written)" } else { "" }
                );
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0 && v.address != 0 {
                    let host = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                        .map(|s| copy(&s))
                        .unwrap_or_else(|| "no copy".into());
                    let _ = write!(text, "; vertex {slot} {:#x} size {:#x}: {host}", v.address, v.size);
                }
            }
            if kind.starts_with("indexed") {
                let host = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
                    .map(|s| copy(&s))
                    .unwrap_or_else(|| "no copy".into());
                let _ = write!(text, "; index {:#x} size {:#x}: {host}", self.index.address, self.index.size);
            }
            for &t in &self.targets {
                if let Some(d) = texture(t as This) {
                    let _ = write!(text, "; target {d}");
                }
            }
            if let Some(d) = texture(self.depth as This) {
                let _ = write!(text, "; depth {d}");
            }
        }
        text
    }

    /// Where the buffer memory a command reads lives (diagnostics, for the
    /// timing run's sums by placement, `crate::copystat`): for its root
    /// views, vertex and index buffers and the buffer views of its tables,
    /// each host copy's [`crate::shadow::Shadow::placement`], and "up" for
    /// constant buffer views of tables (filled in scratch memory, or on the
    /// card behind flights). Views picked by index from the heap are not
    /// looked at.
    #[cfg(feature = "diagnostics")]
    fn placements(&self, kind: &str, compute: bool) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        let mut add = |what: &'static str| {
            if !out.contains(&what) {
                out.push(what);
            }
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return Vec::new();
        };
        for stage in &p.stages {
            // Our own buffers of a program that reads title memory by
            // address or picks buffers from the heap by index.
            let host = &stage.translated().host;
            if host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                match crate::memory::directory_in_pc() {
                    Some(true) => add("dir-pc"),
                    Some(false) => add("dir-card"),
                    None => {}
                }
            }
            if host.root_uavs.contains(&larp_shader::emit::SLOT_FAULTS) {
                add("faults-pc");
            }
            if host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES)
                && self.strides_heap().is_some_and(|h| h.contains("PC memory"))
            {
                add("strides-pc");
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot))
                    && let Some(s) = crate::shadow::find(*address, 1)
                {
                    add(s.placement());
                }
            }
            for u in stage.translated().used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                    Some(View::Constant(..)) => add("up"),
                    Some(view) => {
                        if let Some((s, _, _)) = crate::descriptor::host::buffer_copy(&view) {
                            add(s.placement());
                        }
                    }
                    None => {}
                }
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0
                    && v.address != 0
                    && let Some(s) = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                {
                    add(s.placement());
                }
            }
            if kind.starts_with("indexed")
                && let Some(s) = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
            {
                add(s.placement());
            }
        }
        out
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        if self.masked_out() {
            return;
        }
        // More than 65,535 groups in a dimension is undefined on the host
        // (D3D12's limit); cut to that, said once.
        let x = if x > 65_535 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(groups = x, "a mesh dispatch over 65,535 groups is cut to 65,535"));
            65_535
        } else {
            x
        };
        // Asked for once: a pipeline still being made here may be there a
        // moment later, and one that emulates mesh shaders, found by
        // `prepare_for` only, was bound and run by the host's own
        // `DispatchMesh`. On a card without mesh shaders the list then does
        // not close (E_FAIL), and sent all the same it takes the device with
        // it (DXGI_ERROR_INVALID_CALL).
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            list.flush_mesh_emu();
            self.queried(list, false);
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::dropped_draw();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            return;
        };
        // Emulated mesh path (direct DispatchMesh / DispatchMeshX).
        if p.mesh_emu.is_some() {
            let p = self.quad_pipeline(p);
            if p.mesh_emu.is_some() {
                if self.is_shadow_mesh_pass() {
                    self.counts.shadow_skip += 1;
                    return;
                }
                let ran = self.dispatch_mesh_emulated(list, p, x);
                self.queried(list, ran);
                return;
            }
        }
        list.flush_mesh_emu();
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    #[cfg(not(feature = "diagnostics"))]
                    list.note_program(|| self.program_text("mesh"));
                    #[cfg(feature = "diagnostics")]
                    self.draw_bytes(list, None);
                    #[cfg(feature = "diagnostics")]
                    let cells = self.cells_before(list);
                    #[cfg(feature = "diagnostics")]
                    let recorded = self.record_before(list, false, || format!("mesh {x}"));
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                    #[cfg(feature = "diagnostics")]
                    crate::passrec::after(list, recorded);
                    #[cfg(feature = "diagnostics")]
                    self.cells_after(list, cells);
                    #[cfg(feature = "diagnostics")]
                    self.note_views(list, false, None);
                    self.counts.drawn += 1;
                    true
                }
                Err(_) => false,
            };
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::dropped_draw();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Optional performance knob (`LARP_SKIP_SHADOW_MESH`):
    /// - `0` / unset: keep all emulated shadow mesh draws.
    /// - `1` / `all`: skip all emulated mesh passes into square depth-only shadow targets.
    /// - `far` / `smart` (or `keep=N`): keep near cascades `0..N` (default `N=2`, i.e.
    ///   character/vehicle/nearby shadows) and skip distant cascades `>= N`.
    fn is_shadow_mesh_pass(&self) -> bool {
        static POLICY: std::sync::OnceLock<ShadowSkipPolicy> = std::sync::OnceLock::new();
        let policy = *POLICY.get_or_init(|| ShadowSkipPolicy::from_env("LARP_SKIP_SHADOW_MESH"));
        self.shadow_pass_matches(policy, true)
    }

    /// Optional performance knob (`LARP_SKIP_SHADOW_VS`): same cascade policy as
    /// `LARP_SKIP_SHADOW_MESH`, applied to traditional VS+PS depth-only shadow draws
    /// (e.g. distant octahedral imposter tree shadows `PS_OctaOrthoVSplit`).
    fn is_shadow_vs_pass(&self) -> bool {
        static POLICY: std::sync::OnceLock<ShadowSkipPolicy> = std::sync::OnceLock::new();
        let policy = *POLICY.get_or_init(|| ShadowSkipPolicy::from_env("LARP_SKIP_SHADOW_VS"));
        self.shadow_pass_matches(policy, false)
    }

    fn shadow_pass_matches(&self, policy: ShadowSkipPolicy, log_diag: bool) -> bool {
        if policy == ShadowSkipPolicy::KeepAll {
            return false;
        }
        if !self.target_handles.iter().all(|&t| t == 0) || self.depth_handle == 0 {
            return false;
        }
        let Some(vp) = self.viewports.first() else {
            return false;
        };
        if !(vp.Width > 0.0 && vp.Width == vp.Height) {
            return false;
        }
        let (tex_w, tex_h, first_slice) = self.depth_shadow_meta;
        // Only apply KeepNear cascade filtering to multi-cascade sun shadow strips
        // (e.g. 768x3072 or 1536x6144), never to local point/spot-light cubemap/array
        // slices (128x128[s1..s5], 256x256[s1..s2], 768x768[s1..s2]) so indoor/local
        // light shadows never flicker or lose faces.
        let is_sun_strip = tex_w >= 256
            && tex_h >= tex_w.saturating_mul(2)
            && (tex_h as f32 > vp.Height + 0.5);
        let cascade_idx = if is_sun_strip {
            let cols = ((tex_w as f32 / vp.Width).round() as u32).max(1);
            let col = (vp.TopLeftX / vp.Width).round().max(0.0) as u32;
            let row = (vp.TopLeftY / vp.Height).round().max(0.0) as u32;
            row.saturating_mul(cols).saturating_add(col)
        } else {
            0
        };
        let skip = match policy {
            ShadowSkipPolicy::KeepAll => false,
            ShadowSkipPolicy::SkipAll => true,
            ShadowSkipPolicy::KeepNear { cascades, min_local } => {
                if is_sun_strip {
                    cascade_idx >= cascades
                } else {
                    min_local > 0 && tex_w > 0 && tex_w < min_local && tex_h < min_local
                }
            }
        };
        if !log_diag {
            return skip;
        }
        // One-time diagnostic summary so we can verify exact cascade layout in logs.
        static DIAG_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !DIAG_DONE.load(Ordering::Relaxed) {
            static DIAG_LOCK: std::sync::Mutex<(u64, std::collections::BTreeMap<(u32, u32, u32, u32, u32, u32), (u64, u64)>)> =
                std::sync::Mutex::new((0, std::collections::BTreeMap::new()));
            if let Ok(mut g) = DIAG_LOCK.try_lock() {
                g.0 += 1;
                let key = (
                    tex_w,
                    tex_h,
                    first_slice,
                    vp.TopLeftX.round().max(0.0) as u32,
                    vp.TopLeftY.round().max(0.0) as u32,
                    vp.Width.round().max(0.0) as u32,
                );
                let entry = g.1.entry(key).or_insert((0, 0));
                entry.0 += 1;
                if skip {
                    entry.1 += 1;
                }
                if g.0 >= 40_000 && !DIAG_DONE.swap(true, Ordering::Relaxed) {
                    let mut parts = Vec::new();
                    for ((tw, th, sl, vx, vy, vw), (tot, sk)) in &g.1 {
                        parts.push(format!(
                            "tex={tw}x{th}[s{sl}] vp=({vx},{vy},{vw}x{vw}): {sk}/{tot} skipped"
                        ));
                    }
                    tracing::warn!("shadow_mesh_policy summary (first 40k draws): {}", parts.join("; "));
                    g.1.clear();
                }
            }
        }
        skip
    }

    /// Ensures shader-visible descriptor heaps are bound on `list` before
    /// queuing a batched emulated mesh draw. Flushes any open batch first if
    /// the title switched descriptor heaps.
    fn ensure_mesh_emu_heaps(&mut self, list: &HostList) {
        match list.pass_state_left() {
            crate::host::PassState::None => {}
            crate::host::PassState::Graphics => {
                list.flush_mesh_emu();
                self.after_plane_pass_same_heap(list);
            }
            crate::host::PassState::All => {
                list.flush_mesh_emu();
                self.set_again(list, true);
            }
        }
        if self.host_heaps != self.heaps {
            list.flush_mesh_emu();
            self.ensure_title_heaps(list);
        }
    }

    fn mesh_emu_batch_safe(stage: &crate::pipeline::host::Stage) -> bool {
        Self::mesh_emu_batch_safe_stage(stage, false)
    }

    fn mesh_emu_batch_safe_ps(stage: &crate::pipeline::host::Stage) -> bool {
        Self::mesh_emu_batch_safe_stage(stage, true)
    }

    fn mesh_emu_batch_safe_stage(stage: &crate::pipeline::host::Stage, allow_ps_uavs: bool) -> bool {
        let t = stage.translated();
        let rt_on = crate::rt::on();
        // Pixel stages inside a single mesh_emu batch have no D3D12 barrier
        // between them (host_list() flushes on every barrier/copy/clear/dispatch)
        // and execute in exact title order during Phase 3. Allowing texture UAV
        // writes (e.g. VT feedback) and table-only buffer UAV writes on PS stages
        // recovers batching for ~700+ direct mesh draws/5s with zero visual loss.
        let stores_ok = !t.stores || (allow_ps_uavs && !t.stores_by_address && stage.root_uavs.is_empty());
        let stores_images_ok = !t.stores_images || allow_ps_uavs;
        let ok = stores_ok
            && stores_images_ok
            && !t.stores_by_address
            && stage.root_uavs.is_empty()
            && !stage.plan.structures
            && !stage.heap_structures
            && (!rt_on || !stage.walks_listed);
        if !ok {
            static IMM_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !IMM_DONE.load(Ordering::Relaxed) {
                static IMM_LOCK: std::sync::Mutex<(u64, [u64; 7])> = std::sync::Mutex::new((0, [0; 7]));
                if let Ok(mut g) = IMM_LOCK.try_lock() {
                    g.0 += 1;
                    if !stores_ok { g.1[0] += 1; }
                    if !stores_images_ok { g.1[1] += 1; }
                    if t.stores_by_address { g.1[2] += 1; }
                    if !stage.root_uavs.is_empty() { g.1[3] += 1; }
                    if stage.plan.structures { g.1[4] += 1; }
                    if stage.heap_structures { g.1[5] += 1; }
                    if rt_on && stage.walks_listed { g.1[6] += 1; }
                    if g.0 >= 4_000 && !IMM_DONE.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            "mesh_emu_batch_safe refusal summary (4k checks): stores={} stores_images={} stores_by_addr={} root_uavs={} structures={} heap_structures={} walks={}",
                            g.1[0], g.1[1], g.1[2], g.1[3], g.1[4], g.1[5], g.1[6]
                        );
                    }
                }
            }
        }
        ok
    }

    /// Pre-resolves all descriptor tables, root constants, and root CBV/SRV/Table
    /// bindings for one read-only shader stage so it can be replayed inside a
    /// 3-phase batched emulated mesh flush.
    fn resolve_stage_for_batch(
        &mut self,
        list: &HostList,
        stage: &crate::pipeline::host::Stage,
    ) -> Option<crate::mesh_emu::ResolvedStage> {
        let t = stage.translated();
        let plan = &stage.plan;
        if stage.walks_listed {
            crate::rt::walks_bound(&stage.shader.hash);
        }
        if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
            return None;
        }
        if plan.memory && !plan.structures {
            crate::rt::walks_unbuilt(&stage.shader.hash);
        }
        STORES.set(t.stores);
        let mut made = std::mem::take(&mut self.scratch.made);
        made.clear();
        let list_view = if plan.lists {
            match self.table_lists(list, t, plan, false, &mut made) {
                Some(view) => Some(view),
                None => {
                    made.clear();
                    made.push((0, u32::MAX));
                    None
                }
            }
        } else {
            self.sampler_tables(list, &plan.table_used, false);
            None
        };
        STORES.set(true);
        if made.iter().any(|m| m.1 == u32::MAX) {
            self.scratch.made = made;
            return None;
        }
        let memory = if plan.memory {
            let Some(ready) = self.memory_ready(list, false, false) else {
                self.scratch.made = made;
                return None;
            };
            Some(ready)
        } else {
            None
        };
        let user_data = stage.user_data.map(|(param, dwords)| {
            let mut values = crate::mesh_emu::InlineList::<u32, 16>::with_zeros(dwords as usize);
            let slice = values.as_mut_slice();
            for u in &t.host.user_data {
                if u.root == RootType::Other(larp_shader::emit::USER_VIEW_BIAS) {
                    slice[u.index as usize] = view_bias(&self.graphics, &self.upload_blocks, u.slot, |a| {
                        self.memo.find_ref(a, 1, Asker::ViewBias)
                    });
                    continue;
                }
                if let RootType::Other(kind) = u.root {
                    slice[u.index as usize] =
                        self.host_word(false, kind, u.slot, u.dword, memory.as_ref());
                    continue;
                }
                let listed = if u.root == RootType::Table {
                    made.iter().find(|m| m.0 == u.slot)
                } else {
                    None
                };
                slice[u.index as usize] = match listed {
                    Some(&(_, offset)) => offset,
                    None => self.user_value(false, u.slot, u.root, u.dword),
                };
            }
            (param, values)
        });
        self.scratch.made = made;

        let mut views = crate::mesh_emu::InlineList::<(u32, u8, u64), 8>::new();
        for (stage_views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
            for &(slot, param) in stage_views {
                if srv && slot == larp_shader::emit::SLOT_MEMORY {
                    if let Some(m) = &memory {
                        views.push((param, 1, m.directory));
                    }
                    continue;
                }
                if srv && larp_shader::emit::sites::is_rtas_slot(slot) {
                    let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
                    let title = plan.structure_user[k as usize]
                        .and_then(|(s, d)| self.structure_view_address(false, s, d));
                    let Some((gpu, _)) = crate::rt::structure(list, title, &stage.shader.hash, k) else {
                        return None;
                    };
                    views.push((param, 1, gpu));
                    continue;
                }
                if srv && slot == larp_shader::emit::SLOT_TABLES {
                    if let Some(handle) = list_view {
                        views.push((param, 2, handle.ptr));
                    }
                    continue;
                }
                if srv && slot == larp_shader::emit::SLOT_STRIDES {
                    let gpu = self.heap_buffers(list)?;
                    views.push((param, 1, gpu));
                    continue;
                }
                if srv && slot == larp_shader::emit::SLOT_SHIFTS {
                    let gpu = self.view_shifts(list)?;
                    views.push((param, 1, gpu));
                    continue;
                }
                let Some(&Root::View(address, size)) = self.roots_ref(false).get(usize::from(slot)) else {
                    let gpu = crate::shadow::zeros()?;
                    views.push((param, u8::from(srv), gpu));
                    continue;
                };
                if srv {
                    let gpu = self
                        .root_srv(list, address, size, plan.biased(slot))
                        .or_else(crate::shadow::zeros)?;
                    views.push((param, 1, gpu));
                    continue;
                }
                let block = self
                    .upload_view(list, address)
                    .map(|(_, gpu)| gpu)
                    .filter(|gpu| gpu % 256 == 0);
                let gpu = block.or_else(|| root_view(list, &mut self.memo, address, size))
                    .or_else(crate::shadow::zeros)?;
                views.push((param, 0, gpu));
            }
        }
        Some(crate::mesh_emu::ResolvedStage { user_data, views })
    }

    /// Binds the graphics half of an emulated mesh pipeline (unpack VS +
    /// optional title PS), marks targets used, binds `slot.output` at
    /// `t0, space 3`, and sets triangle-list topology.
    fn bind_emulated_gfx(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        emu: &crate::pipeline::host::EmulatedMeshPipeline,
        output_va: u64,
    ) -> bool {
        if !self.bind_inner(list, p, &p.pso, &p.root, &p.stages, false, false) {
            return false;
        }
        self.targets_used(list);
        // SAFETY: an open list with `p.root` bound.
        unsafe {
            self.sent.set(list, false, emu.gfx_srv_param, Arg::Srv, output_va);
            list.list.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
        }
        true
    }

    /// Runs a direct `DispatchMesh(x, 1, 1)` through the 3-phase batched (or
    /// immediate fallback) compute + unpack-VS mesh emulation path.
    fn dispatch_mesh_emulated(&mut self, list: &HostList, p: &HostPipeline, total: u32) -> bool {
        let Some(emu) = p.mesh_emu.as_ref() else {
            return false;
        };
        let Some(bufs) = crate::mesh_emu::buffers() else {
            return false;
        };
        if total == 0 {
            return true;
        }
        self.sync_mesh_emu_flush(list);
        let cap = bufs.group_cap(emu.info.group_bytes());
        if cap == 0 {
            return false;
        }
        if let Some(fast) = emu.fast.as_ref() {
            let fast_cap = bufs.fast_group_cap_for(&emu.info, fast.indices_only);
            if fast_cap != 0 {
                let batch_ok = Self::mesh_emu_batch_safe(&emu.cs_stage)
                    && p.stages.iter().all(Self::mesh_emu_batch_safe_ps)
                    && fast.gfx_stages.first().is_none_or(Self::mesh_emu_batch_safe)
                    && fast.gfx_stages.get(1..).is_none_or(|s| s.iter().all(Self::mesh_emu_batch_safe_ps));
                if batch_ok
                    && crate::mesh_emu::fast_batch_enabled()
                    && crate::mesh_emu::batch_enabled()
                    && (!fast.compacted || bufs.has_fast_arena() || bufs.has_fast_pool())
                {
                    return self.push_mesh_fast(list, p, emu, fast, bufs, total, 0, 0, fast_cap, None);
                }
                if !fast.compacted {
                    return self.dispatch_mesh_fast(list, p, emu, fast, bufs, total, fast_cap);
                }
            }
        }
        let use_jumbo = bufs.use_jumbo_slot(emu.info.group_bytes(), false);
        let cap = if use_jumbo {
            bufs.jumbo_group_cap(emu.info.group_bytes())
        } else {
            cap
        };
        let batching = crate::mesh_emu::batch_enabled();
        let can_batch = crate::mesh_emu::queue_enabled_for(batching, crate::mesh_emu::compact_enabled())
            && Self::mesh_emu_batch_safe(&emu.cs_stage)
            && p.stages.iter().all(Self::mesh_emu_batch_safe_ps);

        if can_batch {
            self.ensure_mesh_emu_heaps(list);
            let Some(cs_binding) = self.resolve_stage_for_batch(list, &emu.cs_stage) else {
                return false;
            };
            let mut gfx_bindings = crate::mesh_emu::GfxBindings::Zero;
            for stage in &p.stages {
                let Some(resolved) = self.resolve_stage_for_batch(list, stage) else {
                    return false;
                };
                gfx_bindings.push(resolved);
            }
            self.targets_used(list);
            let kept_key = (
                list.id(),
                windows::core::Interface::as_raw(&emu.cs_pso) as usize,
                windows::core::Interface::as_raw(&p.pso) as usize,
            );
            if self.mesh_emu_kept != kept_key {
                self.mesh_emu_kept = kept_key;
                list.used_pipeline(&p.name);
                list.keep_pair(&emu.cs_pso, &emu.cs_root);
                list.keep_pair(&p.pso, &p.root);
            }
            if total <= cap {
                let slot = if use_jumbo {
                    list.mesh_emu_next_jumbo_slot(bufs)
                } else {
                    list.mesh_emu_next_slot(bufs)
                };
                list.mesh_emu_push(crate::mesh_emu::PendingMeshDraw {
                    slot_index: slot.index,
                    ind_index: slot.index.min(u8::MAX as usize) as u8,
                    jumbo_ord: u16::MAX,
                    arena_draw: None,
                    arena_direct_start: 0,
                    direct_groups: total,
                    direct_base: 0,
                    args_base: 0,
                    args_off: 0,
                    cap,
                    max_primitives: emu.info.max_primitives,
                    group_bytes: emu.info.group_bytes(),
                    // SAFETY: `list.keep` above holds all four COM objects until `list` retires.
                    cs_pso: unsafe { crate::mesh_emu::borrow_com(&emu.cs_pso) },
                    cs_root: unsafe { crate::mesh_emu::borrow_com(&emu.cs_root) },
                    cs_uav_param: emu.cs_uav_param,
                    cs_base_param: emu.cs_base_param,
                    cs_map_param: emu.cs_map_param,
                    cs_binding,
                    gfx_pso: unsafe { crate::mesh_emu::borrow_com(&p.pso) },
                    gfx_root: unsafe { crate::mesh_emu::borrow_com(&p.root) },
                    gfx_srv_param: emu.gfx_srv_param,
                    gfx_bindings,
                    pre_om: Vec::new(),
                    dred_label: crate::host::dred_on().then(|| p.name.clone()),
                    fast: None,
                    multi: None,
                    depth_only_commutative: p.depth_only_commutative,
                    phase3_class: p.phase3_class,
                });
            } else {
                let mut base = 0u32;
                while base < total {
                    let count = (total - base).min(cap);
                    let slot = if use_jumbo {
                        list.mesh_emu_next_jumbo_slot(bufs)
                    } else {
                        list.mesh_emu_next_slot(bufs)
                    };
                    list.mesh_emu_push(crate::mesh_emu::PendingMeshDraw {
                        slot_index: slot.index,
                        ind_index: slot.index.min(u8::MAX as usize) as u8,
                        jumbo_ord: u16::MAX,
                        arena_draw: None,
                        arena_direct_start: 0,
                        direct_groups: count,
                        direct_base: base,
                        args_base: 0,
                        args_off: 0,
                        cap,
                        max_primitives: emu.info.max_primitives,
                        group_bytes: emu.info.group_bytes(),
                        // SAFETY: `list.keep` above holds all four COM objects until `list` retires.
                        cs_pso: unsafe { crate::mesh_emu::borrow_com(&emu.cs_pso) },
                        cs_root: unsafe { crate::mesh_emu::borrow_com(&emu.cs_root) },
                        cs_uav_param: emu.cs_uav_param,
                        cs_base_param: emu.cs_base_param,
                        cs_map_param: emu.cs_map_param,
                        cs_binding: cs_binding.clone(),
                        gfx_pso: unsafe { crate::mesh_emu::borrow_com(&p.pso) },
                        gfx_root: unsafe { crate::mesh_emu::borrow_com(&p.root) },
                        gfx_srv_param: emu.gfx_srv_param,
                        gfx_bindings: gfx_bindings.clone(),
                        pre_om: Vec::new(),
                        dred_label: crate::host::dred_on().then(|| p.name.clone()),
                        fast: None,
                        multi: None,
                        depth_only_commutative: p.depth_only_commutative,
                        phase3_class: p.phase3_class,
                    });
                    base += count;
                }
            }
            if batching {
                self.counts.direct_batch += 1;
            } else {
                self.counts.direct_imm += 1;
            }
            self.counts.direct_groups += u64::from(total);
            self.counts.direct_verts += u64::from(total) * u64::from(emu.info.max_primitives) * 3;
            self.counts.drawn += 1;
            return true;
        }

        // Immediate fallback (e.g. UAV-writing mesh/pixel shaders or batching disabled).
        self.counts.direct_imm += 1;
        self.counts.direct_groups += u64::from(total);
        self.counts.direct_verts += u64::from(total) * u64::from(emu.info.max_primitives) * 3;
        list.flush_mesh_emu();
        self.sync_mesh_emu_flush(list);
        let l = &list.list;
        let mut base = 0u32;
        while base < total {
            let count = (total - base).min(cap);
            let slot = if use_jumbo {
                list.mesh_emu_next_jumbo_slot(bufs)
            } else {
                list.mesh_emu_next_slot(bufs)
            };
            if !self.bind_inner(
                list,
                p,
                &emu.cs_pso,
                &emu.cs_root,
                std::slice::from_ref(&emu.cs_stage),
                false,
                true,
            ) {
                return false;
            }
            let out_before = list.mesh_emu_take_output(slot.index);
            crate::mesh_emu::sync_transitions(
                list,
                &[(&slot.output, out_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)],
                false,
            );
            // SAFETY: an open list with `emu.cs_root` bound and live buffers.
            unsafe {
                l.SetComputeRootUnorderedAccessView(emu.cs_uav_param, slot.output_va);
                if let Some(base_param) = emu.cs_base_param {
                    l.SetComputeRoot32BitConstant(base_param, base, 0);
                }
                if let Some(map_param) = emu.cs_map_param {
                    l.SetComputeRootShaderResourceView(map_param, bufs.dummy_srv_va);
                }
                crate::mesh_emu::note_dred(list, || format!(
                    "mesh_emu cs immediate direct slot={} out={:#x} groups={} base={} {}",
                    slot.index, slot.output_va, count, base, p.name
                ));
                l.Dispatch(count, 1, 1);
            }
            crate::mesh_emu::sync_transitions(
                list,
                &[(
                    &slot.output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )],
                false,
            );
            if !self.bind_emulated_gfx(list, p, emu, slot.output_va) {
                return false;
            }
            // SAFETY: an open list with `p.pso` bound and valid vertex count.
            unsafe {
                crate::mesh_emu::note_dred(list, || format!(
                    "mesh_emu draw immediate direct slot={} out={:#x} groups={} vertices={} {}",
                    slot.index, slot.output_va, count, count * emu.info.max_primitives * 3, p.name
                ));
                if !crate::mesh_emu::skip_draw() {
                    l.DrawInstanced(count * emu.info.max_primitives * 3, 1, 0, 0);
                }
            }
            base += count;
        }
        if self.topology_set && self.topology != 4 {
            let t = self.topology;
            self.topology_set = false;
            self.set_topology(list, t);
        }
        self.counts.drawn += 1;
        true
    }

    fn dispatch_mesh_fast(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        emu: &crate::pipeline::host::EmulatedMeshPipeline,
        fast: &crate::pipeline::host::FastMeshPipeline,
        bufs: &crate::mesh_emu::Buffers,
        total: u32,
        cap: u32,
    ) -> bool {
        list.flush_mesh_emu();
        self.sync_mesh_emu_flush(list);
        let l = &list.list;
        let mut base = 0;
        while base < total {
            let count = (total - base).min(cap);
            let slot = list.mesh_emu_next_slot(bufs);
            if !self.bind_inner(list, p, &fast.cs_pso, &fast.cs_root, std::slice::from_ref(&emu.cs_stage), false, true) {
                return false;
            }
            let out_before = list.mesh_emu_take_output(slot.index);
            let ib_before = list.mesh_emu_take_compact(slot.index, true);
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.output, out_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.compact, ib_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ],
                false,
            );
            unsafe {
                if fast.indices_only {
                    l.SetComputeRootUnorderedAccessView(emu.cs_uav_param, slot.compact_va);
                    l.SetComputeRootUnorderedAccessView(fast.cs_ib_param, bufs.dummy_uav_va);
                } else {
                    l.SetComputeRootUnorderedAccessView(emu.cs_uav_param, slot.output_va);
                    l.SetComputeRootUnorderedAccessView(fast.cs_ib_param, slot.compact_va);
                }
                if let Some(param) = emu.cs_base_param {
                    l.SetComputeRoot32BitConstant(param, base, 0);
                }
                if let Some(param) = emu.cs_map_param {
                    l.SetComputeRootShaderResourceView(param, bufs.dummy_srv_va);
                }
                crate::cardzones::own(list, "mesh fast direct compute");
                l.Dispatch(count, 1, 1);
            }
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    (&slot.compact, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDEX_BUFFER),
                ],
                false,
            );
            if !self.bind_inner(list, p, &fast.gfx_pso, &fast.gfx_root, &fast.gfx_stages, false, false) {
                return false;
            }
            self.targets_used(list);
            let vertices = count * emu.info.max_primitives * 3;
            unsafe {
                self.sent.set(list, false, fast.gfx_srv_param, Arg::Srv, slot.output_va);
                l.SetGraphicsRoot32BitConstant(fast.gfx_base_param, base, 0);
                l.SetGraphicsRootShaderResourceView(fast.gfx_map_param, bufs.dummy_srv_va);
                l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                if !crate::mesh_emu::skip_draw() {
                    crate::cardzones::own(list, "mesh fast direct raster");
                    if fast.indexed {
                        l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                            BufferLocation: slot.compact_va,
                            SizeInBytes: vertices * 4,
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        }));
                        self.input_index = None;
                        l.DrawIndexedInstanced(vertices, 1, 0, 0, 0);
                    } else {
                        l.DrawInstanced(vertices, 1, 0, 0);
                    }
                }
            }
            base += count;
        }
        if self.topology_set && self.topology != 4 {
            let t = self.topology;
            self.topology_set = false;
            self.set_topology(list, t);
        }
        self.counts.direct_imm += 1;
        self.counts.fast_direct += 1;
        self.counts.fast += 1;
        self.counts.direct_groups += u64::from(total);
        self.counts.direct_verts += u64::from(total) * u64::from(emu.info.max_primitives) * 3;
        if !fast.used.swap(true, Ordering::Relaxed) {
            tracing::info!(pipeline = %p.name, indexed = fast.indexed, "mesh fast direct executed");
        }
        self.counts.drawn += 1;
        true
    }

    /// Queues fast mesh draws (`LARP_MESH_FAST`) in the mesh batch instead of flushing it for
    /// each one: `direct_groups` groups at once, or (0) a single-record indirect draw at
    /// `args_base + args_off`. Old Wolf v0.3.5 (victory-rx580 84b3f22) runs its mesh programs
    /// as vertex shaders through the same passes as its other emulated draws.
    #[allow(clippy::too_many_arguments)]
    fn push_mesh_fast(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        emu: &crate::pipeline::host::EmulatedMeshPipeline,
        fast: &crate::pipeline::host::FastMeshPipeline,
        bufs: &crate::mesh_emu::Buffers,
        direct_groups: u32,
        args_base: u64,
        args_off: u32,
        cap: u32,
        multi: Option<crate::mesh_emu::MultiIndirect>,
    ) -> bool {
        self.ensure_mesh_emu_heaps(list);
        let Some(cs_binding) = self.resolve_stage_for_batch(list, &emu.cs_stage) else {
            return false;
        };
        let mut gfx_bindings = crate::mesh_emu::GfxBindings::Zero;
        // A1: FastMesh VS and CS run the exact same mesh program with identical
        // root parameter layout (`fast.vs_matches_cs`): reuse `cs_binding` for
        // `gfx_stages[0]` instead of resolving the mesh program twice per draw.
        let gfx_stages_to_resolve = if fast.vs_matches_cs && !fast.gfx_stages.is_empty() {
            gfx_bindings.push(cs_binding.clone());
            &fast.gfx_stages[1..]
        } else {
            &fast.gfx_stages[..]
        };
        for stage in gfx_stages_to_resolve {
            let Some(resolved) = self.resolve_stage_for_batch(list, stage) else {
                return false;
            };
            gfx_bindings.push(resolved);
        }
        self.targets_used(list);
        let kept_key = (
            list.id(),
            windows::core::Interface::as_raw(&fast.cs_pso) as usize,
            windows::core::Interface::as_raw(&fast.gfx_pso) as usize,
        );
        if self.mesh_emu_kept != kept_key {
            self.mesh_emu_kept = kept_key;
            list.used_pipeline(&p.name);
            list.keep_pair(&fast.cs_pso, &fast.cs_root);
            list.keep_pair(&fast.gfx_pso, &fast.gfx_root);
        }
        let draw = crate::mesh_emu::FastDraw {
            cs_ib_param: fast.cs_ib_param,
            gfx_base_param: fast.gfx_base_param,
            gfx_map_param: fast.gfx_map_param,
            indexed: fast.indexed,
            indices_only: fast.indices_only,
            compacted: fast.compacted,
        };
        let item = |slot_index: usize, arena_draw: Option<u16>, groups: u32, base: u32, cs_binding: crate::mesh_emu::ResolvedStage, gfx_bindings: crate::mesh_emu::GfxBindings| {
            crate::mesh_emu::PendingMeshDraw {
                slot_index,
                ind_index: slot_index.min(u8::MAX as usize) as u8,
                jumbo_ord: u16::MAX,
                arena_draw,
                arena_direct_start: 0,
                direct_groups: groups,
                direct_base: base,
                args_base,
                args_off,
                cap,
                max_primitives: emu.info.max_primitives,
                group_bytes: emu.info.fast_group_bytes(),
                // SAFETY: `list.keep` above holds all four COM objects until `list` retires.
                cs_pso: unsafe { crate::mesh_emu::borrow_com(&fast.cs_pso) },
                cs_root: unsafe { crate::mesh_emu::borrow_com(&fast.cs_root) },
                cs_uav_param: emu.cs_uav_param,
                cs_base_param: emu.cs_base_param,
                cs_map_param: emu.cs_map_param,
                cs_binding,
                gfx_pso: unsafe { crate::mesh_emu::borrow_com(&fast.gfx_pso) },
                gfx_root: unsafe { crate::mesh_emu::borrow_com(&fast.gfx_root) },
                gfx_srv_param: fast.gfx_srv_param,
                gfx_bindings,
                pre_om: Vec::new(),
                dred_label: crate::host::dred_on().then(|| p.name.clone()),
                fast: Some(draw),
                multi,
                depth_only_commutative: p.depth_only_commutative,
                phase3_class: p.phase3_class,
            }
        };
        let use_arena = fast.indices_only && multi.is_none() && bufs.has_fast_arena();
        let small_cap = if fast.indices_only {
            bufs.fast_small_group_cap(emu.info.max_primitives)
        } else {
            0
        };
        let next_slot = |groups: u32| {
            if fast.indices_only {
                if groups != 0 && groups <= small_cap {
                    list.mesh_emu_next_fast_small_slot(bufs)
                } else {
                    list.mesh_emu_next_fast_slot(bufs)
                }
            } else {
                list.mesh_emu_next_slot(bufs)
            }
        };
        if direct_groups == 0 {
            if use_arena {
                list.mesh_emu_push(item(0, Some(0), 0, 0, cs_binding, gfx_bindings));
                self.counts.fast_arena += 1;
            } else {
                let slot = next_slot(0);
                list.mesh_emu_push(item(slot.index, None, 0, 0, cs_binding, gfx_bindings));
            }
            self.counts.indirect_batch += 1;
            self.counts.fast_indirect += 1;
            if fast.compacted {
                self.counts.fast_compacted += 1;
            }
        } else {
            // The last part, most often the only one, takes the bindings.
            let mut bindings = Some((cs_binding, gfx_bindings));
            for (base, count, last) in mesh_parts(direct_groups, cap) {
                let Some((cs, gfx)) = (if last { bindings.take() } else { bindings.clone() }) else {
                    break;
                };
                if use_arena {
                    list.mesh_emu_push(item(0, Some(0), count, base, cs, gfx));
                } else {
                    let slot = next_slot(count);
                    list.mesh_emu_push(item(slot.index, None, count, base, cs, gfx));
                }
            }
            if use_arena {
                self.counts.fast_arena += 1;
            }
            self.counts.direct_batch += 1;
            self.counts.fast_direct += 1;
            if fast.compacted {
                self.counts.fast_compacted += 1;
            }
            self.counts.direct_groups += u64::from(direct_groups);
            self.counts.direct_verts += u64::from(direct_groups) * u64::from(emu.info.max_primitives) * 3;
        }
        self.counts.fast += 1;
        if !fast.used.swap(true, Ordering::Relaxed) {
            tracing::info!(pipeline = %p.name, indexed = fast.indexed, direct = direct_groups != 0, "mesh fast batched executed");
        }
        self.counts.drawn += 1;
        true
    }

    fn execute_indirect_mesh_fast(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        emu: &crate::pipeline::host::EmulatedMeshPipeline,
        fast: &crate::pipeline::host::FastMeshPipeline,
        bufs: &crate::mesh_emu::Buffers,
        args_base: u64,
        args_off: u32,
        cap: u32,
        safe_max: u32,
        stride: u32,
        count_base: u64,
        count_off: u32,
        has_count: u32,
    ) -> bool {
        let single = safe_max == 1 && has_count == 0;
        list.flush_mesh_emu();
        self.sync_mesh_emu_flush(list);
        let slot = list.mesh_emu_next_slot(bufs);
        let l = &list.list;
        let ind_before = list.mesh_emu_take_indirect(slot.index);
        let out_before = list.mesh_emu_take_output(slot.index);
        let ib_before = list.mesh_emu_take_compact(slot.index, true);
        let (base, map) = if single {
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.indirect, ind_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.output, out_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.compact, ib_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ],
                true,
            );
            (0, bufs.dummy_srv_va)
        } else {
            let map_before = list.mesh_emu_take_slot_map(slot.index);
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.indirect, ind_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.output, out_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.compact, ib_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.slot_map, map_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ],
                true,
            );
            (larp_shader::emit::INDIRECT_SLOT_MAP_FLAG, slot.slot_map_va)
        };
        unsafe {
            if single {
                let prep = [cap, emu.info.max_primitives, args_off, 0];
                l.SetComputeRootSignature(&bufs.prep_fast_root);
                l.SetPipelineState(&bufs.prep_fast_pso);
                l.SetComputeRoot32BitConstants(0, 4, prep.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, args_base);
                l.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
            } else {
                let prep = [safe_max, stride, cap, emu.info.max_primitives, args_off, count_off, has_count, 0];
                l.SetComputeRootSignature(&bufs.prep_root);
                l.SetPipelineState(&bufs.prep_pso);
                l.SetComputeRoot32BitConstants(0, 8, prep.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, args_base);
                l.SetComputeRootShaderResourceView(2, count_base);
                l.SetComputeRootUnorderedAccessView(3, slot.indirect_va);
                l.SetComputeRootUnorderedAccessView(4, slot.slot_map_va);
            }
            crate::mesh_emu::note_dred(list, || format!("mesh fast indirect prep slot={} single={} {}", slot.index, single, p.name));
            crate::cardzones::own(list, "mesh fast indirect prepare");
            l.Dispatch(1, 1, 1);
        }
        self.host_roots[1] = 0;
        self.host_pipeline = 0;
        if single {
            crate::mesh_emu::sync_transitions(
                list,
                &[(&slot.indirect, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)],
                false,
            );
        } else {
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.slot_map, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    (&slot.indirect, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
                ],
                false,
            );
        }
        if !self.bind_inner(list, p, &fast.cs_pso, &fast.cs_root, std::slice::from_ref(&emu.cs_stage), false, true) {
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    (&slot.compact, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDEX_BUFFER),
                ],
                false,
            );
            return false;
        }
        unsafe {
            if fast.indices_only {
                l.SetComputeRootUnorderedAccessView(emu.cs_uav_param, slot.compact_va);
                l.SetComputeRootUnorderedAccessView(fast.cs_ib_param, bufs.dummy_uav_va);
            } else {
                l.SetComputeRootUnorderedAccessView(emu.cs_uav_param, slot.output_va);
                l.SetComputeRootUnorderedAccessView(fast.cs_ib_param, slot.compact_va);
            }
            if let Some(param) = emu.cs_base_param {
                l.SetComputeRoot32BitConstant(param, base, 0);
            }
            if let Some(param) = emu.cs_map_param {
                l.SetComputeRootShaderResourceView(param, map);
            }
            crate::mesh_emu::note_dred(list, || format!("mesh fast indirect compute slot={} {}", slot.index, p.name));
            crate::cardzones::own(list, "mesh fast indirect compute");
            l.ExecuteIndirect(&bufs.dispatch_sig, 1, &slot.indirect, 0, None, 0);
        }
        crate::mesh_emu::sync_transitions(
            list,
            &[
                (&slot.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                (&slot.compact, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDEX_BUFFER),
            ],
            false,
        );
        if !self.bind_inner(list, p, &fast.gfx_pso, &fast.gfx_root, &fast.gfx_stages, false, false) {
            return false;
        }
        self.targets_used(list);
        unsafe {
            self.sent.set(list, false, fast.gfx_srv_param, Arg::Srv, slot.output_va);
            l.SetGraphicsRoot32BitConstant(fast.gfx_base_param, base, 0);
            l.SetGraphicsRootShaderResourceView(fast.gfx_map_param, map);
            l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            if !crate::mesh_emu::skip_draw() {
                crate::mesh_emu::note_dred(list, || format!("mesh fast indirect raster slot={} {}", slot.index, p.name));
                crate::cardzones::own(list, "mesh fast indirect raster");
                if fast.indexed {
                    l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: slot.compact_va,
                        SizeInBytes: cap * emu.info.max_primitives * 12,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                    }));
                    self.input_index = None;
                    l.ExecuteIndirect(&bufs.draw_indexed_sig, 1, &slot.indirect, crate::mesh_emu::INDIRECT_DRAW_OFFSET, None, 0);
                } else {
                    l.ExecuteIndirect(&bufs.draw_sig, 1, &slot.indirect, crate::mesh_emu::INDIRECT_DRAW_OFFSET, None, 0);
                }
            }
        }
        if self.topology_set && self.topology != 4 {
            let t = self.topology;
            self.topology_set = false;
            self.set_topology(list, t);
        }
        self.counts.indirect_imm += 1;
        self.counts.fast_indirect += 1;
        self.counts.fast += 1;
        if !fast.used.swap(true, Ordering::Relaxed) {
            tracing::info!(pipeline = %p.name, indexed = fast.indexed, "mesh fast indirect executed");
        }
        self.counts.drawn += 1;
        true
    }

    /// Runs an indirect `DispatchMesh` through `PREP_FAST`/`PREP` CS ->
    /// indirect compute dispatch -> indirect `DrawInstanced`, using 3-phase
    /// 32-draw batching for `single_fast` read-only draws.
    #[allow(clippy::too_many_arguments)]
    fn execute_indirect_mesh_emulated(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        stride: u32,
        args_base: u64,
        args_off: u32,
        safe_max: u32,
        count_base: u64,
        count_off: u32,
        has_count: u32,
    ) -> bool {
        let Some(emu) = p.mesh_emu.as_ref() else {
            return false;
        };
        let Some(bufs) = crate::mesh_emu::buffers() else {
            return false;
        };
        if safe_max == 0 {
            return true;
        }
        let cap = bufs.group_cap(emu.info.group_bytes());
        if cap == 0 {
            return false;
        }
        self.sync_mesh_emu_flush(list);

        let single_fast = safe_max == 1 && has_count == 0;
        let multi = (!single_fast).then_some(crate::mesh_emu::MultiIndirect {
            safe_max,
            stride,
            count_base,
            count_off,
            has_count,
        });
        if let Some(fast) = emu.fast.as_ref() {
            if single_fast || (emu.cs_base_param.is_some() && emu.cs_map_param.is_some()) {
                if let Some(fast_cap) = crate::mesh_emu::indirect_fast_cap(cap, bufs.fast_group_cap_for(&emu.info, fast.indices_only)) {
                    let batch_ok = Self::mesh_emu_batch_safe(&emu.cs_stage)
                        && p.stages.iter().all(Self::mesh_emu_batch_safe_ps)
                        && fast.gfx_stages.first().is_none_or(Self::mesh_emu_batch_safe)
                        && fast.gfx_stages.get(1..).is_none_or(|s| s.iter().all(Self::mesh_emu_batch_safe_ps));
                    if batch_ok
                        && crate::mesh_emu::fast_batch_enabled()
                        && crate::mesh_emu::batch_enabled()
                        && (!fast.compacted
                            || (multi.is_none() && bufs.has_fast_arena())
                            || bufs.has_fast_pool())
                    {
                        return self.push_mesh_fast(list, p, emu, fast, bufs, 0, args_base, args_off, fast_cap, multi);
                    }
                    if !fast.compacted {
                        return self.execute_indirect_mesh_fast(list, p, emu, fast, bufs, args_base, args_off, fast_cap, safe_max, stride, count_base, count_off, has_count);
                    }
                }
                self.counts.fast_ind_cap_skip += 1;
            }
        } else {
            self.counts.fast_ind_no_pipe += 1;
        }
        let use_jumbo = bufs.use_jumbo_slot(emu.info.group_bytes(), !single_fast);
        let cap = if use_jumbo {
            bufs.jumbo_group_cap(emu.info.group_bytes())
        } else {
            cap
        };
        let batching = crate::mesh_emu::batch_enabled();
        let can_batch = (single_fast || (emu.cs_base_param.is_some() && emu.cs_map_param.is_some() && !crate::mesh_emu::compact_enabled()))
            && crate::mesh_emu::queue_enabled_for(batching, crate::mesh_emu::compact_enabled())
            && Self::mesh_emu_batch_safe(&emu.cs_stage)
            && p.stages.iter().all(Self::mesh_emu_batch_safe_ps);

        if can_batch {
            self.ensure_mesh_emu_heaps(list);
            let Some(cs_binding) = self.resolve_stage_for_batch(list, &emu.cs_stage) else {
                return false;
            };
            let mut gfx_bindings = crate::mesh_emu::GfxBindings::Zero;
            for stage in &p.stages {
                let Some(resolved) = self.resolve_stage_for_batch(list, stage) else {
                    return false;
                };
                gfx_bindings.push(resolved);
            }
            self.targets_used(list);
            let kept_key = (
                list.id(),
                windows::core::Interface::as_raw(&emu.cs_pso) as usize,
                windows::core::Interface::as_raw(&p.pso) as usize,
            );
            if self.mesh_emu_kept != kept_key {
                self.mesh_emu_kept = kept_key;
                list.used_pipeline(&p.name);
                list.keep_pair(&emu.cs_pso, &emu.cs_root);
                list.keep_pair(&p.pso, &p.root);
            }
            let slot = if use_jumbo {
                list.mesh_emu_next_jumbo_slot(bufs)
            } else {
                list.mesh_emu_next_slot(bufs)
            };
            list.mesh_emu_push(crate::mesh_emu::PendingMeshDraw {
                slot_index: slot.index,
                ind_index: slot.index.min(u8::MAX as usize) as u8,
                jumbo_ord: u16::MAX,
                arena_draw: None,
                arena_direct_start: 0,
                direct_groups: 0,
                direct_base: 0,
                args_base,
                args_off,
                cap,
                max_primitives: emu.info.max_primitives,
                group_bytes: emu.info.group_bytes(),
                // SAFETY: `list.keep` above holds all four COM objects until `list` retires.
                cs_pso: unsafe { crate::mesh_emu::borrow_com(&emu.cs_pso) },
                cs_root: unsafe { crate::mesh_emu::borrow_com(&emu.cs_root) },
                cs_uav_param: emu.cs_uav_param,
                cs_base_param: emu.cs_base_param,
                cs_map_param: emu.cs_map_param,
                cs_binding,
                gfx_pso: unsafe { crate::mesh_emu::borrow_com(&p.pso) },
                gfx_root: unsafe { crate::mesh_emu::borrow_com(&p.root) },
                gfx_srv_param: emu.gfx_srv_param,
                gfx_bindings,
                pre_om: Vec::new(),
                dred_label: crate::host::dred_on().then(|| p.name.clone()),
                fast: None,
                multi,
                depth_only_commutative: p.depth_only_commutative,
                phase3_class: p.phase3_class,
            });
            if batching {
                self.counts.indirect_batch += 1;
            } else {
                self.counts.indirect_imm += 1;
            }
            self.counts.drawn += 1;
            return true;
        }

        // Immediate fallback for multi-command / counted / UAV-writing indirect draws.
        self.counts.indirect_imm += 1;
        list.flush_mesh_emu();
        self.sync_mesh_emu_flush(list);


        let slot = if use_jumbo {
            list.mesh_emu_next_jumbo_slot(bufs)
        } else {
            list.mesh_emu_next_slot(bufs)
        };
        let l = &list.list;
        let ind_before = list.mesh_emu_take_indirect(slot.index);
        let out_before = list.mesh_emu_take_output(slot.index);
        if single_fast {
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.indirect, ind_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.output, out_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ],
                true,
            );
            let fast_consts: [u32; 4] = [cap, emu.info.max_primitives, args_off, 0];
            // SAFETY: an open list with live fast prep root signature, PSO and buffers.
            unsafe {
                l.SetComputeRootSignature(&bufs.prep_fast_root);
                l.SetPipelineState(&bufs.prep_fast_pso);
                l.SetComputeRoot32BitConstants(0, 4, fast_consts.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, args_base);
                l.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                crate::mesh_emu::note_dred(list, || format!(
                    "mesh_emu prep immediate slot={} args={:#x}+{} cap={} {}",
                    slot.index, args_base, args_off, cap, p.name
                ));
                l.Dispatch(1, 1, 1);
            }
            crate::mesh_emu::sync_transitions(
                list,
                &[(
                    &slot.indirect,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                )],
                false,
            );
        } else {
            let map_before = list.mesh_emu_take_slot_map(slot.index);
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.indirect, ind_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.slot_map, map_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.output, out_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ],
                true,
            );
            let prep_consts: [u32; 8] = [
                safe_max,
                stride,
                cap,
                emu.info.max_primitives,
                args_off,
                count_off,
                has_count,
                0,
            ];
            // SAFETY: an open list with live prep root signature, PSO and buffers.
            unsafe {
                l.SetComputeRootSignature(&bufs.prep_root);
                l.SetPipelineState(&bufs.prep_pso);
                l.SetComputeRoot32BitConstants(0, 8, prep_consts.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, args_base);
                l.SetComputeRootShaderResourceView(2, count_base);
                l.SetComputeRootUnorderedAccessView(3, slot.indirect_va);
                l.SetComputeRootUnorderedAccessView(4, slot.slot_map_va);
                crate::mesh_emu::note_dred(list, || format!(
                    "mesh_emu prep immediate slot={} args={:#x}+{} cap={} {}",
                    slot.index, args_base, args_off, cap, p.name
                ));
                l.Dispatch(1, 1, 1);
            }
            crate::mesh_emu::sync_transitions(
                list,
                &[
                    (&slot.indirect, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
                    (&slot.slot_map, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                ],
                false,
            );
        }
        self.host_roots[1] = 0;
        self.host_pipeline = 0;

        if !self.bind_inner(
            list,
            p,
            &emu.cs_pso,
            &emu.cs_root,
            std::slice::from_ref(&emu.cs_stage),
            false,
            true,
        ) {
            crate::mesh_emu::sync_transitions(
                list,
                &[(
                    &slot.output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )],
                false,
            );
            return false;
        }
        // SAFETY: an open list with `emu.cs_root` bound and live indirect buffers.
        unsafe {
            l.SetComputeRootUnorderedAccessView(emu.cs_uav_param, slot.output_va);
            if let Some(base_param) = emu.cs_base_param {
                let base_val = if single_fast {
                    0
                } else {
                    larp_shader::emit::INDIRECT_SLOT_MAP_FLAG
                };
                l.SetComputeRoot32BitConstant(base_param, base_val, 0);
            }
            if let Some(map_param) = emu.cs_map_param {
                let map_va = if single_fast {
                    bufs.dummy_srv_va
                } else {
                    slot.slot_map_va
                };
                l.SetComputeRootShaderResourceView(map_param, map_va);
            }
            crate::mesh_emu::note_dred(list, || format!(
                "mesh_emu cs immediate slot={} out={:#x} ind={:#x} cap={} {}",
                slot.index, slot.output_va, slot.indirect_va, cap, p.name
            ));
            l.ExecuteIndirect(
                &bufs.dispatch_sig,
                1,
                &slot.indirect,
                crate::mesh_emu::INDIRECT_DISPATCH_OFFSET,
                None,
                0,
            );
        }

        crate::mesh_emu::sync_transitions(
            list,
            &[(
                &slot.output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )],
            false,
        );

        if !self.bind_emulated_gfx(list, p, emu, slot.output_va) {
            return false;
        }
        // SAFETY: an open list with `p.pso` bound and live indirect draw args.
        unsafe {
            crate::mesh_emu::note_dred(list, || format!(
                "mesh_emu draw immediate indirect slot={} out={:#x} ind={:#x} cap={} max_prims={} stride={} {}",
                slot.index, slot.output_va, slot.indirect_va, cap, emu.info.max_primitives, emu.info.group_bytes(), p.name
            ));
            if !crate::mesh_emu::skip_draw() {
                l.ExecuteIndirect(
                    &bufs.draw_sig,
                    1,
                    &slot.indirect,
                    crate::mesh_emu::INDIRECT_DRAW_OFFSET,
                    None,
                    0,
                );
            }
        }

        if self.topology_set && self.topology != 4 {
            let t = self.topology;
            self.topology_set = false;
            self.set_topology(list, t);
        }
        self.counts.drawn += 1;
        true
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// The host slot of the title's slot that the table entry `u` names,
    /// made from the title's record, and the memory of its view made
    /// readable for the draw.
    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        if let Some(view) = host.mirror(index, handle, true) {
            // Why the slot reads nothing: as made now, or as made before.
            #[cfg(feature = "diagnostics")]
            {
                let now = crate::nullviews::last();
                let why = if now != 0 { now } else { host.null_why(index) };
                crate::nullviews::note(why, u.slot, u.table_offset_dwords, &view);
            }
            readable(list, u.kind, &view, None);
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::is_texture_view(&view) {
                crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
            }
        }
    }

    /// Whether the table entry `u` names lies at or past the host heap's
    /// count: the title's slot there has no host slot of its own.
    fn past_host(&self, u: &UsedResource, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let end = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(table) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
            return false;
        };
        index >= host.count()
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    fn sampler_tables(&self, list: &HostList, used: &[UsedResource], compute: bool) {
        #[cfg(feature = "diagnostics")]
        let _whole = {
            use crate::descriptor::host::drawstat;
            drawstat::span(drawstat::TABLES, drawstat::TABLES_T)
        };
        // (The plan's entries read through tables.)
        for u in used {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            if self.heap_of(table).is_some_and(|h| h.samplers()) && !self.past_host(u, compute) {
                self.table_entry(list, u, compute);
            }
        }
    }

    /// The view tables the stage of `t` reads, as lists of host view slots
    /// in the host list's scratch memory ([`Built`]). Returns the handle of
    /// the raw view of the scratch chunk that holds them (`t<SLOT_TABLES>`)
    /// and puts into `made`, by root parameter, each table's user-data
    /// dword: its list's byte offset in the chunk times 8. None if the stage
    /// cannot run (no view heap, a table nothing described, no scratch
    /// memory, no single slot); `made` is then as it was. `plan`: the
    /// stage's tables, as its host pipeline laid them out.
    fn table_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        made: &mut Vec<(u8, u32)>,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(feature = "diagnostics")]
        let _whole = (drawstat::span(drawstat::TABLES, drawstat::TABLES_T), drawstat::span(drawstat::LIST_BINDS, drawstat::LIST_T));
        let mut words = std::mem::take(&mut self.scratch.words);
        let mut starts = std::mem::take(&mut self.scratch.starts);
        let mut selected = std::mem::take(&mut self.scratch.selected);
        let mut viewed = std::mem::take(&mut self.scratch.viewed);
        words.clear();
        starts.clear();
        let lists = (&mut words, &mut starts, &mut selected, &mut viewed);
        let handle = self.stage_lists(list, t, plan, compute, made, lists);
        self.scratch.words = words;
        self.scratch.starts = starts;
        self.scratch.selected = selected;
        self.scratch.viewed = viewed;
        #[cfg(feature = "diagnostics")]
        if handle.is_none() {
            drawstat::add(drawstat::LIST_DROPPED, 1);
        }
        handle
    }

    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins and those entries' views in place and the null
    /// slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    fn stage_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        made: &mut Vec<(u8, u32)>,
        (words, starts, selected, viewed): (&mut Vec<u32>, &mut Vec<Placed>, &mut Vec<u32>, &mut Vec<(u32, ResourceType)>),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let Some(heap) = (match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        }) else {
            once!("draw: dropped, a stage reads its tables through lists without a bound view heap");
            return None;
        };
        let host = heap.host()?;
        let heap_key = std::ptr::from_ref(heap) as usize;
        let staged_here = crate::descriptor::stage::region_in(&host.heap);
        // Live from here, before any look at a staged view
        // (`crate::descriptor::stage::Live`): what the lists name and made
        // readable stands while the state stays live.
        let live = self.live.begin();
        self.seen.begin(list, live);
        // The counts the lists stand under, before any record's slot is
        // loaded: a count that moves after this is found moved at the next
        // bind.
        let now = {
            let moved = crate::descriptor::stage::moved();
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.objects_now();
            Counts {
                moved,
                buffers: self.seen.buffers_emptied,
                textures: self.seen.textures_emptied,
                objects: self.seen.objects_emptied,
            }
        };
        if !t.host.half_views.is_empty() {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                for u in &table_plan.used {
                    if !self.past_host(u, compute) {
                        self.table_entry(list, u, compute);
                    }
                }
                continue;
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_TABLES, 1);
            let described = self.table_slots[usize::from(compute)]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let at = match described {
                Described::None => {
                    once!(
                        slot,
                        table = format_args!("{table:#x}"),
                        "descriptor table: a draw or dispatch reads one nothing described (not the table of its \
                         thread's last fill, not a persistent table), it is dropped"
                    );
                    crate::tablefill::add(crate::tablefill::N::Dropped, 1);
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => At::Persistent(i),
            };
            // The entries the stage reads beside those it names: those it
            // selects by a root constant, those it moves halves through (a
            // range of several views names only its first).
            let picks: &[u32] = if table_plan.indexed.is_empty() && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST) {
                &table_plan.halves
            } else {
                selected.clear();
                selected.extend(table_plan.indexed.iter().map(|index| {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                }));
                selected.extend_from_slice(&table_plan.halves);
                selected.sort_unstable();
                selected.dedup();
                if selected.last().is_some_and(|&k| k >= LIST_MOST) {
                    once!(slot, "table entry: one selected past the most a list holds is not written");
                    selected.retain(|&k| k < LIST_MOST);
                }
                &selected[..]
            };
            let reads = Reads { named: &table_plan.named, bits: &table_plan.named_bits, picks };
            let lent = self.lent.take().unwrap_or_default();
            let mut built = std::mem::replace(self.built_mut(compute, at), lent);
            let stood = self.stand(list, host, heap, heap_key, staged_here, (table, first, described), now, reads, &mut built);
            self.lent = Some(std::mem::replace(self.built_mut(compute, at), built));
            stood?;
            let reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
            // The entries at which the shader is shown the unsigned twin of
            // a 16-bit float or signed view (`crate::halves`).
            let twins = if table_plan.half_dwords.is_empty() {
                Vec::new()
            } else {
                half_twins(heap, &self.live, table, &table_plan.half_dwords)
            };
            let built = self.built_ref(compute, at);
            let len = built.words.len();
            // The entries named by their bytes' place that the stage reads
            // and whose word its program takes as a slot alone
            // (`slot_views`): each with the class the layout names it as.
            viewed.clear();
            viewed.extend(
                built
                    .bytes
                    .iter()
                    .filter(|&&k| {
                        let slot = table_plan.slot_bits.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0);
                        (table_plan.every_slot || slot) && reads.has(u32::from(k))
                    })
                    .filter_map(|&k| Some((u32::from(k), entry_kind(*built.entries.get(usize::from(*built.at.get(k as usize)?).checked_sub(1)?)?)))),
            );
            let strip_shifts = t.replaced && has_packed_shift(&built.words);
            if !strip_shifts && twins.is_empty() && viewed.is_empty() && reach as usize <= len {
                starts.push(Placed { slot, source: Source::Table(at), len, chunk: built.chunk, offset: built.offset });
            } else {
                if reach > built.count {
                    once!(
                        slot,
                        reach,
                        count = built.count,
                        "table entry: a stage names or selects one at or past the table's size, it reads the null \
                         slot"
                    );
                }
                let start = words.len();
                words.extend_from_slice(&built.words);
                words.resize(start + len.max(reach as usize), host.title_null());
                // Each twin made readable as the kind the layout names its
                // entry as. A place the layout does not name has no twin:
                // the title wrote no record there, and it reads the null
                // slot as in the table's list.
                let kinds: Vec<Option<ResourceType>> = twins
                    .iter()
                    .map(|(k, ..)| built.entries.iter().find(|&&e| e & crate::tablefill::INDEX == *k).map(|&e| entry_kind(e)))
                    .collect();
                if !twins.is_empty() {
                    crate::halves::add(crate::halves::N::Fresh, 1);
                }
                for ((k, view, twin), kind) in twins.iter().zip(kinds) {
                    let Some(kind) = kind else {
                        continue;
                    };
                    let word = self.twin_entry(list, host, heap_key, view, twin, kind)?;
                    if let Some(w) = words.get_mut(start + *k as usize) {
                        *w = word;
                    }
                }
                if table_plan.every_slot {
                    crate::tablefill::add(crate::tablefill::N::ByteViewsEvery, viewed.len() as u64);
                }
                for &(k, kind) in viewed.iter() {
                    let word = self.view_entry(list, host, heap_key, table + u64::from(k) * 32, kind)?;
                    if let Some(w) = words.get_mut(start + k as usize) {
                        *w = word;
                    }
                }
                if t.replaced {
                    strip_table_words_shifts(&mut words[start..]);
                }
                starts.push(Placed { slot, source: Source::Own(start), len: words.len() - start, chunk: 0, offset: 0 });
            }
            // Diagnostics: the constant views in the heap view this stage
            // reads past their size (`crate::constcheck::read_past`).
            #[cfg(feature = "diagnostics")]
            if let Some(placed) = starts.last() {
                for &(dword, end, computed) in &table_plan.constant_reads {
                    let k = (dword / 8) as usize;
                    let word = match placed.source {
                        Source::Table(at) => self.built_ref(compute, at).words.get(k).copied(),
                        Source::Own(start) => words[start..start + placed.len].get(k).copied(),
                    };
                    if word.is_some_and(|w| w & larp_shader::emit::CONSTANTS_IN_HEAP != 0)
                        && let Some(View::Constant(address, size)) = crate::descriptor::view(table + k as u64 * 32)
                    {
                        let place = (std::ptr::from_ref(t) as usize, slot, dword);
                        crate::constcheck::read_past(place, address, size, end, computed, || program_of(self.pipeline, t));
                    }
                }
            }
        }
        // A stage that reads no view table here still reads its view.
        let lone = starts.is_empty();
        if lone {
            words.push(host.title_null());
            starts.push(Placed { slot: 0, source: Source::Own(0), len: 1, chunk: 0, offset: 0 });
        }
        // The stage's own lists, together.
        if !words.is_empty() {
            let (chunk, offset) = self.put(list, heap_key, host, words)?;
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    (p.chunk, p.offset) = (chunk, offset + start as u64 * 4);
                }
            }
        }
        // One chunk: that of the stage's own lists, written just now, else
        // that of the first table's list. Lists elsewhere are copied into
        // room taken for them together; if that room is in another chunk
        // (the list's scratch memory has gone on to its next), that chunk
        // is the bind's and the rest follow: three rounds at most, the
        // lists in the first chunk, then those in the second.
        let mut target = starts.iter().find(|p| matches!(p.source, Source::Own(_))).unwrap_or(&starts[0]).chunk;
        for _ in 0..3 {
            let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| p.len).sum();
            if away == 0 {
                break;
            }
            let (chunk, offset, to) = self.place(list, heap_key, host, away)?;
            let mut at = 0;
            for p in starts.iter_mut().filter(|p| p.chunk != target) {
                {
                    let from: &[u32] = match p.source {
                        Source::Table(table) => &self.built_ref(compute, table).words,
                        Source::Own(start) => &words[start..start + p.len],
                    };
                    // SAFETY: room for `away` words at `to`, of the list's
                    // scratch memory, which nothing else writes; `at` and
                    // the list's length are within it.
                    unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.add(at), p.len) };
                }
                (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                if let Source::Table(table) = p.source {
                    let built = self.built_mut(compute, table);
                    (built.chunk, built.offset) = (p.chunk, p.offset);
                    crate::tablefill::add(crate::tablefill::N::Copied, 1);
                }
                at += p.len;
            }
            target = chunk;
        }
        // Diagnostics: the lists' slots that show a destroyed object
        // (`crate::shows`).
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            for p in starts.iter() {
                let list_words: &[u32] = match p.source {
                    Source::Table(table) => &self.built_ref(compute, table).words,
                    Source::Own(start) => &words[start..start + p.len],
                };
                crate::shows::listed(list_words, |word| host.cpu(table_word_slot(word)).ptr, || program_of(self.pipeline, t));
            }
        }
        let view = match self.list_views.get(&(heap_key, target)) {
            Some(&view) if starts.iter().all(|p| p.chunk == target) => view,
            _ => {
                once!("draw: dropped, a stage's table lists could not be put in one scratch chunk");
                return None;
            }
        };
        if !lone {
            made.extend(starts.iter().map(|p| (p.slot, (p.offset * 8) as u32)));
        }
        Some(host.gpu_handle(view))
    }

    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, or there is no
    /// scratch memory.
    #[allow(clippy::too_many_arguments)]
    fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: bool,
        (table, first, described): (u64, u32, Described),
        now: Counts,
        reads: Reads<'_>,
        built: &mut Built,
    ) -> Option<()> {
        use crate::tablefill::{self, N};
        let writes = match described {
            Described::Persistent(i) => tablefill::writes(i),
            _ => 0,
        };
        let stands = built.made
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        // The entries with a record: those in the heap ([`entries_in`]).
        let in_heap = entries_in(heap, table);
        let title = |k: u32| (k < in_heap).then_some(first + k);
        let handle = |k: u32| table + u64::from(k) * 32;
        if !stands {
            // Built from the list of the fill before at this root slot
            // ([`Built`]), where that list would stand now but for the new
            // fill: it stood when this fill was bound, in the same part of
            // the title's list, host list, live serial and view heap, with
            // no staged slot moved since its words were taken, and the
            // layout is the same one and, read now, names the same entries.
            let layout = match described {
                Described::Transient(layout) => layout,
                _ => 0,
            };
            let layout_header = if layout != 0 {
                // SAFETY: transient layout header (+8..+16) is title data living
                // as long as the program using it (`tablefill::entries`).
                unsafe { ((layout + 8) as *const u64).read_unaligned() }
            } else {
                0
            };
            let from_before_meta = std::mem::take(&mut built.prior)
                && layout != 0
                && built.layout == layout
                && built.part == self.part
                && built.list == list.id()
                && built.live == self.live.serial()
                && built.heap == heap_key
                && built.counts.moved == now.moved;
            built.made = false;
            std::mem::swap(&mut built.bytes, &mut built.before_bytes);
            built.bytes.clear();
            let same_layout_in_place = from_before_meta
                && layout_header == built.layout_header
                && built.records.len() == built.entries.len()
                && sized_for(built.count, built.words.len(), built.at.len());
            let (count, from_before) = if same_layout_in_place {
                (built.count, true)
            } else {
                std::mem::swap(&mut built.entries, &mut built.before);
                built.entries.clear();
                let count = tablefill::entries(described, &mut built.entries)?;
                if from_before_meta
                    && built.entries.len() == built.before.len()
                    && (built.records.len() != built.entries.len()
                        || !sized_for(count, built.words.len(), built.at.len()))
                {
                    // (Issue 3844: such a build wrote a record past the end.)
                    once!(
                        entries = built.entries.len(),
                        records = built.records.len(),
                        words = built.words.len(),
                        at = built.at.len(),
                        count,
                        "descriptor tables: the list before is short of a record, a word or a place for some entry; built whole (said once)"
                    );
                }
                let ok = from_before_meta
                    && count == built.count
                    && names_the_same(&built.entries, &built.before, built.records.len())
                    && sized_for(count, built.words.len(), built.at.len());
                (count, ok)
            };
            if !from_before {
                built.words.clear();
                built.words.resize(count.max(1) as usize, host.title_null());
                built.at.clear();
                built.at.resize(built.words.len(), 0);
                built.records.clear();
                built.records.resize(built.entries.len(), None);
            }
            // What lasted until a count that moved is owed again by a
            // carried entry, as by a standing list's below.
            let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            // Whether a word is another than the list before had there (the
            // draws recorded before read that list where it lies).
            let mut changed = !from_before;
            let (mut carried, mut next_bytes) = (0u64, 0);
            built.found.clear();
            if from_before {
                built.found.resize(built.words.len().div_ceil(64), 0);
            }
            built.owing.clear();
            built.owing.resize(built.words.len().div_ceil(64), 0);
            built.owed = 0;
            let is_transient = matches!(described, Described::Transient(_));
            for i in 0..built.entries.len() {
                let e = built.entries[i];
                let k = e & tablefill::INDEX;
                let slot = k as TableSlot;
                let title_slot = title(k);
                let h = handle(k);
                let was_bytes = from_before && built.before_bytes.get(next_bytes) == Some(&slot);
                next_bytes += usize::from(was_bytes);
                let carries = |old: u32| match Own::of(old) {
                    Own::None => true,
                    Own::Place => was_bytes || built.words[k as usize] & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
                    Own::View | Own::Refused => false,
                };
                // Fast zero-seqlock path for thread-local transient tables (immutable
                // once filled on this thread) and `from_before` carry comparisons.
                let mut decoded_once: Option<Option<crate::descriptor::DecodedRecord>> = None;
                let record = if from_before || is_transient {
                    // SAFETY: an entry of the table in the view heap, 32 bytes.
                    title_slot.map(|_| unsafe { (h as *const [u64; 4]).read_unaligned() })
                } else {
                    title_slot.map(|_| {
                        let (raw, dec) = crate::descriptor::read_entry_record(h);
                        decoded_once = Some(dec);
                        raw
                    })
                };
                let before = (from_before && record.is_some() && built.records[i] == record)
                    .then(|| if same_layout_in_place { e } else { built.before[i] });
                let kept = match before {
                    Some(old) if carries(old) => {
                        #[cfg(feature = "diagnostics")]
                        self.carry_checked(list, title_slot, host, heap_key, staged_here, h, old, built.words[k as usize], was_bytes);
                        let carried_e = match Lasts::of(old) {
                            Lasts::Counts if emptied => old | OWED,
                            Lasts::Opening if opened => old | OWED,
                            _ => old,
                        };
                        built.entries[i] = carried_e;
                        if carried_e & OWED != 0 {
                            built.owing[k as usize / 64] |= 1 << (k % 64);
                            built.owed += 1;
                        }
                        if was_bytes {
                            built.bytes.push(slot);
                        }
                        carried += 1;
                        continue;
                    }
                    // A single slot of the list's own with a view of the
                    // record: taken again for the same record, as at a walk
                    // again. (A constant view's bytes are taken anew.)
                    Some(old) if Own::of(old) != Own::Place => {
                        Some((Own::of(old), table_word_slot(built.words[k as usize])))
                    }
                    _ => None,
                };
                if from_before {
                    built.found[k as usize / 64] |= 1 << (k % 64);
                }
                let (record, decoded) = match decoded_once {
                    Some(dec) => (record, dec),
                    None => match record {
                        Some(raw) if is_transient => (Some(raw), crate::descriptor::decode_entry_words(raw)),
                        _ => match title_slot {
                            Some(_) => {
                                let (raw, dec) = crate::descriptor::read_entry_record(h);
                                (Some(raw), dec)
                            }
                            None => (None, None),
                        },
                    },
                };
                let entry = match decoded {
                    Some(crate::descriptor::DecodedRecord::Staged(ref r))
                        if let Some(word) = bytes_word_of_cached(list, &mut self.fed_heap_held_list, host, r) =>
                    {
                        built.bytes.push(slot);
                        Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }
                    }
                    _ => self.list_entry_decoded(
                        list,
                        title_slot,
                        host,
                        heap_key,
                        staged_here,
                        decoded,
                        entry_kind(e),
                        reads.has(k),
                        kept,
                    )?,
                };
                changed |= entry.word != built.words[k as usize];
                built.words[k as usize] = entry.word;
                built.at[k as usize] = i as u16 + 1;
                built.records[i] = record;
                let new_e = walked(e, &entry);
                built.entries[i] = new_e;
                if new_e & OWED != 0 {
                    built.owing[k as usize / 64] |= 1 << (k % 64);
                    built.owed += 1;
                }
            }
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            (built.part, built.list, built.live, built.heap, built.writes) =
                (self.part, list.id(), self.live.serial(), heap_key, writes);
            (built.counts, built.count, built.layout, built.layout_header, built.made) =
                (now, count, layout, layout_header, true);
            tablefill::add(if matches!(described, Described::Persistent(_)) { N::BuiltPersistent } else { N::BuiltTransient }, 1);
            tablefill::add(N::Entries, built.entries.len() as u64);
            tablefill::add(N::Bytes, built.bytes.len() as u64);
            if !from_before {
                return Some(());
            }
            tablefill::add(N::Carries, 1);
            tablefill::add(N::Carried, carried);
            tablefill::add(N::CarriesInPlace, u64::from(!changed));
            // (The work owed by the carried entries this stage reads: below,
            // as a standing list's; not that of the entries found anew,
            // whose work this build did.)
        }
        if built.counts.moved != now.moved {
            // Taken again by the function that built it: a word that changed
            // (a staged view's slot moved) is written with the rest anew, as
            // the draws recorded before read the list where it lies.
            tablefill::add(N::Retaken, 1);
            let mut changed = false;
            for e in &mut built.entries {
                let k = *e & tablefill::INDEX;
                // (Bytes named by their place lie there for the run.)
                if built.bytes.contains(&(k as TableSlot)) {
                    continue;
                }
                let word = &mut built.words[k as usize];
                let kept = match Own::of(*e) {
                    Own::None => None,
                    Own::Place => Some((Own::Place, *word)),
                    own => Some((own, table_word_slot(*word))),
                };
                let entry =
                    self.list_entry(list, title(k), host, heap_key, staged_here, handle(k), entry_kind(*e), reads.has(k), kept);
                let Some(entry) = entry else {
                    built.made = false;
                    return None;
                };
                changed |= entry.word != *word;
                *word = entry.word;
                *e = walked(*e, &entry);
            }
            built.owe();
            if changed {
                let Some(place) = self.put(list, heap_key, host, &built.words) else {
                    built.made = false;
                    return None;
                };
                (built.chunk, built.offset) = place;
            }
            built.counts = now;
            return Some(());
        }
        if built.counts != now {
            // What lasted until a count that moved is owed again: bits
            // emptied, a write lock on a buffer object opened.
            let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            if emptied {
                tablefill::add(N::Emptied, 1);
            }
            if opened {
                tablefill::add(N::Opened, 1);
            }
            for e in &mut built.entries {
                match Lasts::of(*e) {
                    Lasts::Counts if emptied => *e |= OWED,
                    Lasts::Opening if opened => *e |= OWED,
                    _ => {}
                }
            }
            built.owe();
            built.counts = now;
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            built.found.clear();
            if stands {
                tablefill::add(N::Found, 1);
                tablefill::add(N::Skipped, 1);
            }
            return Some(());
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let is_transient_table = matches!(described, Described::Transient(_));
        let mut worked = 0;
        let mut work = |state: &mut Self, built: &mut Built, k: u32| {
            let i = usize::from(built.at[k as usize]) - 1;
            let e = built.entries[i];
            let cached_raw = if is_transient_table { built.records[i] } else { None };
            worked += 1;
            if let Some(lasts) = state.read_entry(list, title(k), built.words[k as usize], handle(k), cached_raw, entry_kind(e)) {
                built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                built.owed -= 1;
                built.owing[k as usize / 64] &= !(1 << (k % 64));
            }
        };
        for at in 0..built.owing.len().min(reads.bits.len()) {
            let mut both = built.owing[at] & reads.bits[at] & !built.found.get(at).copied().unwrap_or(0);
            while both != 0 {
                work(self, built, at as u32 * 64 + both.trailing_zeros());
                both &= both - 1;
            }
        }
        for &k in reads.picks {
            if !reads.names(k) && built.owes(k) && !built.found.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0) {
                work(self, built, k);
            }
        }
        built.found.clear();
        if !stands {
            // (A list just built: not a bind of a standing list.)
        } else if worked == 0 {
            tablefill::add(N::Found, 1);
        } else {
            tablefill::add(N::Worked, 1);
            tablefill::add(N::WorkedEntries, worked);
        }
        Some(())
    }

    /// Diagnostics builds: the word a build finds
    /// for the record at `handle`, against `word`, which the list carries
    /// for it from the list before as entry `old`. Found as a build finds it
    /// for a stage that does not read the entry (a view not staged yet is
    /// made, nothing is made readable). The first differences are said.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::too_many_arguments)]
    fn carry_checked(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        handle: u64,
        old: u32,
        word: u32,
        was_bytes: bool,
    ) {
        use crate::tablefill::{self, N};
        let found = if was_bytes {
            bytes_word(list, host, handle)
        } else {
            self.list_entry(list, title, host, heap_key, staged_here, handle, entry_kind(old), false, None)
                .filter(|e| e.own == Own::of(old))
                .map(|e| e.word)
        };
        tablefill::add(N::CarryCompared, 1);
        if found == Some(word) {
            return;
        }
        // A slot of a set of views of per-frame memory that ended (a new
        // frame began, or the set was full): a build makes the view again
        // in the thread's new set, and the list's word shows the same view
        // until the list ends (`stage::moved`), as a standing list's does.
        let record = crate::descriptor::staged_record(handle);
        if !was_bytes && Own::of(old) == Own::None && crate::descriptor::stage::of_ended_set(table_word_slot(word)) {
            tablefill::add(N::CarrySetEnded, 1);
            return;
        }
        tablefill::add(N::CarryDifferent, 1);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                word = format_args!("{word:#x}"),
                found = ?found.map(|w| format!("{w:#x}")),
                was_bytes,
                own = Own::of(old) as u32,
                record = ?record.map(|r| format!("i {:#x} generation {:#x} carried {:x?}", r.i, r.generation, r.carried)),
                quick = ?record.as_ref().and_then(crate::descriptor::stage::quick).map(|q| format!("{:#x} carried {}", q.index, q.carried)),
                "table lists: a list carries for a record another word than a build finds (the first 8 are said)"
            );
        }
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the record at `handle`, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view. `title`: as for [`State::list_entry`].
    fn read_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        word: u32,
        handle: u64,
        cached_raw: Option<[u64; 4]>,
        kind: ResourceType,
    ) -> Option<Lasts> {
        use crate::descriptor::stage;
        if title.is_none() {
            return Some(Lasts::List);
        }
        let slot = if word & larp_shader::emit::BYTES_IN_HEAP == 0 {
            Some(table_word_slot(word))
        } else {
            None
        };
        // A4: transient tables are immutable once filled on this thread, so
        // decode directly from `built.records[i]` without re-reading via seqlock.
        // Persistent tables pass `None` and keep the seqlock read.
        let decoded = match cached_raw {
            Some(raw) => crate::descriptor::decode_entry_words(raw),
            None => crate::descriptor::read_entry_record(handle).1,
        };
        if let Some(slot) = slot
            && let Some(crate::descriptor::DecodedRecord::Staged(ref r)) = decoded
            && let Some(n) = stage::numbered(slot)
        {
            let mut ready_lasts = None;
            let seen_named = self.seen.named.test(n);
            match stage::quick_or_find(r, &self.live, |q| {
                if q.index == slot && seen_named {
                    ready_lasts = self.seen.ready(list, n, kind, q.texture);
                    return ready_lasts.is_some();
                }
                false
            }) {
                Some(stage::QuickOrTaken::Quick(_q)) => {
                    #[cfg(feature = "diagnostics")]
                    self.repeat_checked(list, r, !_q.texture);
                    count_view(Sight::Repeat);
                    return ready_lasts;
                }
                Some(stage::QuickOrTaken::Taken(taken)) if taken.index() == slot => {
                    return match readable(list, kind, taken.view(), Some(&taken)) {
                        Some(steady) if seen_named => {
                            self.seen.made_ready(list, n, steady);
                            Some(steady.lasts())
                        }
                        _ => None,
                    };
                }
                _ => {
                    if let Some(taken) = stage::find(r, &self.live)
                        && taken.index() == slot
                    {
                        return match readable(list, kind, taken.view(), Some(&taken)) {
                            Some(steady) if seen_named => {
                                self.seen.made_ready(list, n, steady);
                                Some(steady.lasts())
                            }
                            _ => None,
                        };
                    }
                }
            }
        }
        match decoded {
            Some(crate::descriptor::DecodedRecord::Constant(..)) | None => Some(Lasts::List),
            Some(crate::descriptor::DecodedRecord::Staged(r)) => {
                match crate::descriptor::view_from_words(r.i, r.generation) {
                    Some(view) => readable(list, kind, &view, None).map(Steady::lasts),
                    None => Some(Lasts::List),
                }
            }
        }
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => &mut self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => {
                let pool = &mut self.built_pool;
                self.persistent.entry(i).or_insert_with(|| pool.pop().unwrap_or_default())
            }
        }
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => &self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => &self.persistent[&i],
        }
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there and
    /// their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    fn place(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        n: usize,
    ) -> Option<(usize, u64, *mut u32)> {
        const LOCAL_CARVE: usize = 1024;
        const LOCAL_MAX: usize = 256;
        let list_id = list.id();
        if n <= LOCAL_MAX {
            if self.local_scratch.list_id == list_id && self.local_scratch.left >= n {
                let chunk = self.local_scratch.chunk;
                let offset = self.local_scratch.offset;
                let to = self.local_scratch.ptr as *mut u32;
                let bytes = (n as u64) * 4;
                self.local_scratch.offset += bytes;
                self.local_scratch.ptr += bytes as usize;
                self.local_scratch.left -= n;
                if !self.list_views.contains_key(&(heap_key, chunk)) {
                    // Slow fallback when bound view heap changed on the same list.
                    if let Some((buffer, b_off, b_to)) = list.scratch_words(n) {
                        let b_chunk = buffer.as_raw() as usize;
                        if !self.list_views.contains_key(&(heap_key, b_chunk)) {
                            let view = self.single(heap_key, host)?;
                            let width = unsafe { buffer.GetDesc() }.Width;
                            host.raw_at(view, &buffer, 0, width);
                            self.list_views.insert((heap_key, b_chunk), view);
                        }
                        return Some((b_chunk, b_off, b_to));
                    }
                    once!("draw: dropped, no scratch memory for a stage's table lists");
                    return None;
                }
                return Some((chunk, offset, to));
            }
            if let Some((buffer, offset, to)) = list.scratch_words(LOCAL_CARVE) {
                let chunk = buffer.as_raw() as usize;
                if !self.list_views.contains_key(&(heap_key, chunk)) {
                    let view = self.single(heap_key, host)?;
                    // SAFETY: a live buffer.
                    let width = unsafe { buffer.GetDesc() }.Width;
                    host.raw_at(view, &buffer, 0, width);
                    self.list_views.insert((heap_key, chunk), view);
                }
                let bytes = (n as u64) * 4;
                self.local_scratch = LocalScratch {
                    list_id,
                    chunk,
                    offset: offset + bytes,
                    ptr: (to as usize) + bytes as usize,
                    left: LOCAL_CARVE - n,
                };
                return Some((chunk, offset, to));
            }
        }
        // (The chunk's buffer is lent for this call, not counted: the list
        // holds the chunk until its reset, `HostList::scratch_view`.)
        let Some((buffer, offset, to)) = list.scratch_words(n) else {
            once!("draw: dropped, no scratch memory for a stage's table lists");
            return None;
        };
        let chunk = buffer.as_raw() as usize;
        if !self.list_views.contains_key(&(heap_key, chunk)) {
            let view = self.single(heap_key, host)?;
            // SAFETY: a live buffer.
            let width = unsafe { buffer.GetDesc() }.Width;
            host.raw_at(view, &buffer, 0, width);
            self.list_views.insert((heap_key, chunk), view);
        }
        Some((chunk, offset, to))
    }

    /// `words` written into `list`'s scratch memory ([`State::place`]):
    /// their chunk and byte offset.
    fn put(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64)> {
        let (chunk, offset, to) = self.place(list, heap_key, host, words.len())?;
        // SAFETY: room for these words of the list's scratch memory, which
        // nothing else writes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), to, words.len()) };
        Some((chunk, offset))
    }

    /// The word a table's list holds for the record at `handle`, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. `title`: the index of the record's descriptor in its
    /// heap, none past the heap's end (the caller's [`entries_in`]).
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work: its record's slot is found with one load
    /// (`crate::descriptor::stage::quick`). Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable.
    #[allow(clippy::too_many_arguments)]
    fn list_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        handle: u64,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
    ) -> Option<Entry> {
        let decoded = title.and_then(|_| crate::descriptor::read_entry_record(handle).1);
        self.list_entry_decoded(list, title, host, heap_key, staged_here, decoded, kind, read, kept)
    }

    #[allow(clippy::too_many_arguments)]
    fn list_entry_decoded(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        decoded: Option<crate::descriptor::DecodedRecord>,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
    ) -> Option<Entry> {
        use crate::descriptor::stage::{self, Found, Got};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind) =
            (drawstat::LIST_STAGED, drawstat::LIST_CONSTANT, drawstat::LIST_SINGLE, drawstat::LIST_NULL, drawstat::LIST_ELSEWHERE);
        #[cfg(feature = "diagnostics")]
        let constant_made_kind = drawstat::CONSTANTS_MADE;
        #[cfg(not(feature = "diagnostics"))]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind, constant_made_kind) = (0, 0, 0, 0, 0, 0);
        // The word kept for the entry, if it was of this kind.
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        // Diagnostics: an entry the layout names as constants whose record
        // is another view's (the stage reads that view's slot as a raw view
        // of constants).
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        if title.is_none() {
            count(null_kind);
            return Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None });
        }
        let record = match decoded {
            Some(crate::descriptor::DecodedRecord::Staged(r)) => Some(r),
            _ => None,
        };
        // Named by the list already, with nothing left to make readable (or
        // nothing to make readable now: the stage does not read it); or
        // resolved directly to `Taken` without hashing/loading twice.
        let mut fast_taken: Option<stage::Taken> = None;
        if staged_here
            && let Some(r) = &record
        {
            let mut ready_out = None;
            let seen_ref = &mut self.seen;
            match stage::quick_or_find(r, &self.live, |q| {
                if let Some(n) = stage::numbered(q.index)
                    && seen_ref.named.test(n)
                {
                    let ready = seen_ref.ready(list, n, kind, q.texture);
                    if ready.is_some() || !read {
                        ready_out = ready;
                        return true;
                    }
                }
                false
            }) {
                Some(stage::QuickOrTaken::Quick(q)) => {
                    #[cfg(feature = "diagnostics")]
                    self.repeat_checked(list, r, read && !q.texture);
                    count_view(if q.carried { Sight::Carried } else { Sight::Table });
                    count_view(Sight::Repeat);
                    count(staged_kind);
                    as_constants();
                    let lasts = ready_out.unwrap_or(Lasts::Counts);
                    let word = if q.texture {
                        q.index & PACKED_SLOT_MASK
                    } else {
                        pack_table_word(q.index, host)
                    };
                    return Some(Entry { word, owed: ready_out.is_none(), lasts, own: Own::None });
                }
                Some(stage::QuickOrTaken::Taken(taken)) => {
                    fast_taken = Some(taken);
                }
                None => {}
            }
        }
        // What follows a view's slot: its memory made readable if the stage
        // reads the entry.
        let after = |view: &View, staged: Option<&stage::Taken>| {
            if read { readable(list, kind, view, staged) } else { None }
        };
        // A buffer view the stage reads left null: counted by why for the
        // stage's program (`crate::nullviews`).
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let null_read = |_view: &View| {
            #[cfg(feature = "diagnostics")]
            if read {
                crate::nullviews::note(crate::nullviews::buffer_why(crate::nullviews::last()), 0, 0, _view);
            }
        };
        let staged_got = match (fast_taken, record) {
            (Some(taken), _) => Some(Got::Staged(taken)),
            (None, Some(r)) if staged_here => Some(stage::take(&r, &self.live)),
            _ => None,
        };
        let view = match staged_got {
            Some(Got::Staged(taken)) => {
                // What its making noted (a structured view read raw).
                #[cfg(feature = "diagnostics")]
                let why = taken.why();
                #[cfg(not(feature = "diagnostics"))]
                let why = 0;
                #[cfg(feature = "diagnostics")]
                if read {
                    crate::nullviews::note(crate::nullviews::buffer_why(why), 0, 0, taken.view());
                }
                let index = taken.index();
                let n = stage::numbered(index);
                count_view(match (taken.made, taken.found) {
                    (true, _) => Sight::Made,
                    (false, Found::Table) => Sight::Table,
                    (false, Found::Carried) => Sight::Carried,
                    (false, Found::Fallback) => Sight::Fallback,
                });
                match n {
                    Some(n) if self.seen.named.test(n) => count_view(Sight::Repeat),
                    _ => {
                        count_view(Sight::First);
                        if let Some(n) = n {
                            self.seen.named.set(n);
                        }
                    }
                }
                let texture = crate::descriptor::host::is_texture_view(taken.view());
                // (A view whose making noted something is made
                // readable at every use: the note is counted so.)
                if !n.is_some_and(|n| self.seen.ready(list, n, kind, texture).is_some())
                    && let Some(steady) = after(taken.view(), Some(&taken))
                    && let Some(n) = n
                    && why == 0
                {
                    self.seen.made_ready(list, n, steady);
                }
                // Owed at its next read unless the list's bits say the
                // slot is ready for the kind.
                let ready = n.and_then(|n| self.seen.ready(list, n, kind, texture));
                count(staged_kind);
                as_constants();
                let lasts = ready.unwrap_or(Lasts::Counts);
                let word = if texture {
                    index & PACKED_SLOT_MASK
                } else {
                    pack_table_word(index, host)
                };
                return Some(Entry { word, owed: ready.is_none(), lasts, own: Own::None });
            }
            Some(Got::Direct(view) | Got::Other(view)) => Some(view),
            Some(Got::Refused(view)) => {
                null_read(&view);
                let index = match kept_as(Own::Refused) {
                    Some(index) => index,
                    None => {
                        let index = self.single(heap_key, host)?;
                        host.make_null_for(index, &view);
                        index
                    }
                };
                let steady = after(&view, None);
                count(single_kind);
                as_constants();
                return Some(Entry { word: pack_table_word(index, host), owed: steady.is_none(), lasts: lasts_of(steady), own: Own::Refused });
            }
            Some(Got::Gone) => None,
            None => match decoded {
                Some(crate::descriptor::DecodedRecord::Constant(address, size)) => Some(View::Constant(address, size)),
                Some(crate::descriptor::DecodedRecord::Staged(r)) => {
                    let view = crate::descriptor::view_from_words(r.i, r.generation);
                    if view.as_ref().is_some_and(|v| !matches!(v, View::Constant(..))) {
                        count(elsewhere_kind);
                    }
                    view
                }
                None => None,
            },
        };
        let constants = |word: u32| Some(Entry { word, owed: false, lasts: Lasts::List, own: Own::Place });
        // A constant view's place, kept: its bytes were asked for when it was
        // made.
        if matches!(view, Some(View::Constant(..)))
            && let Some(word) = kept_as(Own::Place)
        {
            count(constant_kind);
            return constants(word);
        }
        match view {
            // The null constant view (no address, or no bytes): the
            // console's view of no bytes reads zeros, so does the raw view
            // the shader reads it through. (A raw view of its scratch would
            // hold no fewer than four bytes, which no fill writes.)
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                #[cfg(feature = "diagnostics")]
                drawstat::add(drawstat::CONSTANTS_NULL, 1);
                constants(index)
            }
            // A constant view: where its constants lie, for the shader's
            // raw loads (`larp_shader::emit::SLOT_TABLES`).
            Some(View::Constant(address, size)) => match table_constants(list, host, &mut self.memo, address, size) {
                Some(Constants::InHeap(units)) => {
                    count(constant_kind);
                    // Diagnostics: the bytes kept for the compare once the
                    // list has run (`crate::constcheck`); and an entry the
                    // layout names as another kind of view, which reads the
                    // null slot for this dword.
                    #[cfg(feature = "diagnostics")]
                    {
                        list.heap_constants(address, size, self.pipeline);
                        drawstat::add(drawstat::CONSTANTS_OTHER_KIND, u64::from(kind != ResourceType::Cbv));
                    }
                    constants(larp_shader::emit::CONSTANTS_IN_HEAP | units)
                }
                Some(Constants::At(buffer, offset)) => {
                    let index = self.single(heap_key, host)?;
                    // (With the room a constant buffer view of them had:
                    // each source holds them on 256 bytes.)
                    host.raw_at(index, &buffer, offset, u64::from(size).next_multiple_of(256));
                    count(constant_kind);
                    count(constant_made_kind);
                    constants(index)
                }
                None => {
                    count(null_kind);
                    Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
                }
            },
            Some(view) => {
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => {
                        let index = self.single(heap_key, host)?;
                        if let Some(resource) = host.make_held(index, &view) {
                            self.held.push(HeldResource(resource));
                        }
                        index
                    }
                };
                null_read(&view);
                let steady = after(&view, None);
                count(single_kind);
                as_constants();
                Some(Entry { word: pack_table_word(index, host), owed: steady.is_none(), lasts: lasts_of(steady), own: Own::View })
            }
            None => {
                once!("table entry: one its layout names holds no view, it is given the null slot");
                count(null_kind);
                Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
            }
        }
    }

    /// A list's entry for the view whose record is at `handle`, made in a
    /// single slot of the stage's own list, for a stage whose program takes
    /// as a slot alone an entry named by its bytes' place ([`bytes_word`],
    /// `slot_views`); the view's
    /// memory made readable as `kind`, the layout's class of the entry. The
    /// null slot where the record names no view; None if no single slot is
    /// free.
    fn view_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        handle: u64,
        kind: ResourceType,
    ) -> Option<u32> {
        let kind_tag: u8 = match kind {
            ResourceType::Srv => 0,
            ResourceType::Uav => 1,
            ResourceType::Cbv => 2,
            _ => 3,
        };
        let cache_key = crate::descriptor::view_identity(handle).map(|(i, generation)| (heap_key, i, generation, kind_tag));
        if let Some(key) = cache_key
            && let Some(&(word, needs_readable)) = self.byte_views.get(&key)
        {
            if needs_readable && let Some(view) = crate::descriptor::view(handle) {
                readable(list, kind, &view, None);
            }
            return Some(word);
        }
        let Some(view) = crate::descriptor::view(handle) else {
            return Some(host.title_null());
        };
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, &view) {
            self.held.push(HeldResource(resource));
        }
        let steady = readable(list, kind, &view, None);
        crate::tablefill::add(crate::tablefill::N::ByteViews, 1);
        let word = pack_table_word(index, host);
        if let Some(key) = cache_key {
            let needs_readable = !matches!(steady, Some(Steady::Any | Steady::Read | Steady::Held { .. }));
            self.byte_views.insert(key, (word, needs_readable));
        }
        Some(word)
    }

    /// A list's entry for `view`, at a place the shader moves halves
    /// through, shown as `twin`, its unsigned twin (`crate::halves`): a
    /// single slot of the stage's own list; the view's memory made readable
    /// as `kind`, the layout's class of the entry. None if no single slot is
    /// free.
    fn twin_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        view: &View,
        twin: &View,
        kind: ResourceType,
    ) -> Option<u32> {
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, twin) {
            self.held.push(HeldResource(resource));
        }
        readable(list, kind, view, None);
        crate::halves::add(crate::halves::N::Twins, 1);
        Some(pack_table_word(index, host))
    }

    /// Diagnostics builds, at an entry of
    /// record `r` named with no more work as a staged slot: (`refreshed`: a
    /// buffer view made readable) the list has its refresh, or holds its
    /// copy whose card buffer is the layer's; of a buffer object's copy, if
    /// no write lock on an object opened since the bind's count ([`Seen`])
    /// and one on this object is open, the list noted its use under the open
    /// lock (the lock was open at the ask the slot's bit stands on).
    #[cfg(feature = "diagnostics")]
    fn repeat_checked(&self, list: &HostList, r: &crate::descriptor::Record, refreshed: bool) {
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::REPEAT_COMPARED, 1);
        let Some(taken) = crate::descriptor::stage::find(r, &self.live) else {
            return;
        };
        let Some(((shadow, address, len), _, _)) = taken.answer().filter(|_| refreshed) else {
            return;
        };
        if !shadow.refresh_asked(list, address, len) {
            repeat_differs("a staged buffer view's refresh or its copy's hold", address, list.refresh_key().1);
        }
        if let Some(object) = shadow.object()
            && object.in_class()
            && self.seen.opened == crate::bufobj::opened()
            && object.lock_open()
            && !list.noted_open_use(object)
        {
            repeat_differs("a buffer object's use under an open write lock", address, self.seen.opened);
        }
    }

    /// The slot of the list's own, in the view heap `heap_key`, that reads
    /// zeros as a raw view: what a table's null constant view is read
    /// through. Made at the list's first such entry, held with its other
    /// dynamic slots; kept in `list_views` under no chunk.
    fn null_constants(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if let Some(&index) = self.list_views.get(&(heap_key, 0)) {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        host.null_raw_at(index);
        self.list_views.insert((heap_key, 0), index);
        Some(index)
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list, taken [`SINGLES_AT_ONCE`] at a time and held with the
    /// list's other dynamic slots until its submission has run.
    fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if self.singles.0 != heap_key {
            self.singles = (heap_key, Vec::new());
        }
        if let Some(index) = self.singles.1.pop() {
            return Some(index);
        }
        let (first, n) = match host.dynamic(SINGLES_AT_ONCE) {
            Some(first) => (first, SINGLES_AT_ONCE),
            None => (host.dynamic(1)?, 1),
        };
        self.dynamic.push((heap_key, first, n));
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_SINGLES, u64::from(n));
        self.singles.1.extend((first + 1..first + n).rev());
        Some(first)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    /// With frame generation (`crate::hudless`), before a draw into one
    /// colour target without depth: if the target is one the title
    /// presents, the draw is told there, where the colour without the
    /// interface is copied in front of the title's interface composite.
    /// `triangle`: one triangle, one instance (the composite's shape).
    /// Only copies and barriers are recorded; the target is moved back to
    /// a render target by the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::hudless::before_target_draw(list, target as This, p, triangle, &self.scissors);
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        if self.is_shadow_vs_pass() {
            self.counts.shadow_skip += 1;
            return;
        }
        list.flush_mesh_emu();
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if crate::hudless::wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.input_vertex = None;
        }
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("draw"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded =
                self.record_before(list, false, || format!("draw {count}x{instances} from {from} instance {first_instance}"));
            let hud = self.hud_viewport();
            let frontend = hud.or_else(|| if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None });
            if let Some(viewport) = hud { self.set_hud_scissors(list, viewport); }
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if hud.is_some() { scissors(list, &self.scissors); }
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            if count == 3 && instances == 1 && crate::ambient::mirror_on() {
                self.after_mirror_draw(list);
            }
            self.counts.drawn += 1;
        }
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::dropped_draw();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }



    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`), with
    /// the host pipeline's depth, stencil and blend state and the targets
    /// it drew into (diagnostics).
    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if !list.queries().open() {
            return;
        }
        crate::query::drawn(list, ran, || match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) if ran => format!(
                "{}; {} colour targets, depth target {}",
                if p.state.is_empty() { "no state" } else { &p.state },
                self.targets.len(),
                self.depth != 0
            ),
            _ => "not drawn".to_owned(),
        });
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Draw the legacy frontend projection on its authored canvas (Darner / DexNom).
    fn set_hud_scissors(&mut self, list: &HostList, viewport: D3D12_VIEWPORT) {
        map_hud_scissors_into(&mut self.hud_scissors, &self.scissors, viewport);
        scissors(list, &self.hud_scissors);
    }

    fn hud_viewport(&mut self) -> Option<D3D12_VIEWPORT> {
        if !crate::hud_layout::active() {
            return None;
        }
        let &[target] = self.targets.as_slice() else { return None };
        let resource = crate::resource::host_copy_made(target as This)?;
        // SAFETY: the shared host copy remains live for this query.
        let desc = unsafe { resource.texture.GetDesc() };
        let [viewport] = self.viewports.as_slice() else { return None };
        if (desc.Width, desc.Height, desc.Format.0) != (3840, 2160, 28)
            || (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 3840.0, 2160.0)
        {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        // A stencil quad begins the radar background group. Identify its
        // geometry as well as its shader, since menus use the same shader.
        if pipeline.stages.iter().any(|s| s.shader.hash == "2372f66e8b65736f") {
            self.hud_radar_group = (|| {
                let Root::Table(table) = self.roots_ref(false).first()? else { return None };
                let View::Constant(address, 768) = crate::descriptor::view(*table)? else { return None };
                let mut bytes = [0u8; 16];
                if !crate::host::read_into(address as *const u8, &mut bytes) { return None; }
                let x = f32::from_le_bytes(bytes[..4].try_into().ok()?);
                let translation = f32::from_le_bytes(bytes[12..].try_into().ok()?);
                Some((x - 0.3229167).abs() < 0.0001 && (translation + 0.97083336).abs() < 0.0001)
            })().is_some_and(|matched| matched) as u8;
        }
        let minimap = (|| {
            if !pipeline.stages.iter().any(|s| s.shader.hash == "67e814f3c3be6dac")
                || !pipeline.stages.iter().any(|s| s.shader.hash == "46447d58f4954cd1")
            {
                return None;
            }
            let Root::Table(table) = self.roots_ref(false).first()? else { return None };
            let View::Shader(source, _) = crate::descriptor::view(*table)? else { return None };
            let source = crate::resource::host_copy_made(source as This)?;
            // SAFETY: the shared host copy remains live for this query.
            let source = unsafe { source.texture.GetDesc() };
            // The isolated radar surface observed in the retail Series X capture.
            Some((source.Width, source.Height, source.Format.0) == (994, 624, 87))
        })().unwrap_or(false);
        let radar_group = self.hud_radar_group != 0;
        if minimap {
            // The adjacent clock and mouse glyph are submitted after the
            // radar texture, until the next stencil group starts.
            self.hud_radar_group = 2;
        }
        crate::hud_layout::viewport(*viewport, minimap || radar_group)
    }

    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        let &(width, height) = larp_core::NATIVE_OUTPUT.get()?;
        if self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, width as f32, height as f32) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            // A product that overflows u64 is refused, not wrapped: a
            // wrapped size would hand the GPU a tiny buffer for a huge
            // draw.
            let (Some(vertex_len), Some(scratch_len)) = (
                rects_scratch_len(rects, 3, stride),
                rects_scratch_len(rects, 6, stride),
            ) else {
                once!(slot, "rectangles: scratch size overflows, not drawn");
                return false;
            };
            // The view's `SizeInBytes` is u32: a scratch that does not fit
            // in u32 would truncate there, so the view would not describe
            // the bytes the CPU filled. Refused before any allocation.
            if scratch_len > u64::from(u32::MAX) {
                once!(slot, "rectangles: scratch size exceeds u32, not drawn");
                return false;
            }
            if v.address == 0
                || stride == 0
                || !vertices_fit(first, count, stride, u64::from(v.size))
                || crate::shadow::find(from, vertex_len).is_none()
            {
                once!(slot, "rectangles: vertices outside their buffer, not drawn");
                return false;
            }
            // Vertices in memory the GPU owns: title memory there holds
            // nothing (said once, counted).
            if crate::regions::touches_owned(from as usize, vertex_len as usize) {
                crate::regions::refused(crate::regions::Refused::Rects, from as usize, vertex_len as usize);
                return false;
            }
            let Some((gpu, to)) = list.scratch(scratch_len) else {
                return false;
            };
            // A piece's address is not memory: its system copy is read
            // (`crate::pieces`).
            let address = from;
            let from = crate::pieces::readable(from, vertex_len, crate::pieces::Reader::Rects);
            // No live piece behind a piece's address: nothing to read.
            if crate::pieces::holds(from, 1) {
                once!(slot, "rectangles: vertices at a piece's address with no piece, not drawn");
                return false;
            }
            // A piece's system copy lies in the streaming allocator's arena,
            // whose blocks' pages are decommitted at their release
            // (`crate::pager`), which nothing orders with the submission
            // that reads them.
            let system_copy = from != address;
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from as *const u8, n * 3 * stride, move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the scratch memory is the list's.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride) };
                if system_copy {
                    // A piece's system copy may be gone by now: copied with
                    // a read that fails instead of faulting. Gone, the
                    // vertices are zeros: every vertex the same, triangles
                    // of no area, nothing drawn (but by a vertex shader
                    // that places vertices by `SV_VertexID`).
                    let mut src = vec![0u8; n * 3 * stride];
                    if crate::safecopy::copy_known(from as *const u8, src.as_mut_ptr(), src.len()) {
                        crate::primitive::expand_rects(&src, dst, stride, &elements);
                    } else {
                        dst.fill(0);
                        crate::pieces::rects_gone();
                    }
                    return;
                }
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded).
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: scratch_len as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        if self.is_shadow_vs_pass() {
            self.counts.shadow_skip += 1;
            return;
        }
        list.flush_mesh_emu();
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("rectangles: indexed ones not drawn");
        }
        if crate::hudless::wanted() {
            self.before_shown_target(list, false);
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indexed"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || {
                format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}")
            });
            let hud = self.hud_viewport();
            if let Some(viewport) = hud {
                self.set_hud_scissors(list, viewport);
                viewports(list, &[viewport]);
            }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            if hud.is_some() {
                scissors(list, &self.scissors);
                viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            self.counts.drawn += 1;
        }
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::dropped_draw();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }


}

impl State {
    /// The list closes: what its commands counted goes to the totals.
    pub(crate) fn flush_counts(&mut self) {
        self.counts.flush();
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn indirect_binding(&self) -> (usize, usize, [usize; 2]) {
        (self.pipeline, self.host_pipeline, self.host_roots)
    }

    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        if max == 0 {
            return true;
        }
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_skipped(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        // (done: nothing of it exists)
        if kind != DISPATCH && self.masked_out() {
            return true;
        }
        if (kind == DRAW || kind == INDEXED) && self.is_shadow_vs_pass() {
            self.counts.shadow_skip += 1;
            return true;
        }
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let pipeline_id = self.pipeline;
        #[cfg(not(feature = "diagnostics"))]
        let why = |what: &str| tracing::debug!(kind, stride, max, list = list.id(), pipeline = pipeline_id, reason = what, "indirect execution refused");
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("rectangles: indirect ones without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let record_bytes = match kind {
            DRAW => 16,
            INDEXED => 20,
            DISPATCH => 12,
            MESH if p.mesh_emu.is_some() => 4,
            MESH => 12,
            _ => return false,
        };
        if stride < record_bytes || stride % 4 != 0 || arguments % 4 != 0
            || count.is_some_and(|at| at % 4 != 0)
        {
            why("invalid stride or indirect buffer alignment");
            return false;
        }
        if kind == INDEXED && !valid_index_view(self.index) {
            why("invalid index buffer view");
            return false;
        }
        let records = if kind == MESH && p.mesh_emu.is_some() {
            if max == 0 {
                return true;
            }
            crate::mesh_emu::safe_indirect_count(u64::MAX, stride, max, 12)
        } else {
            max.max(1)
        };
        if records == 0 {
            return false;
        }
        let len = if kind == MESH && p.mesh_emu.is_some() {
            u64::from(stride) * u64::from(records - 1) + 4
        } else {
            u64::from(stride) * u64::from(records)
        };
        if kind == MESH {
            let p = self.quad_pipeline(p);
            if p.mesh_emu.is_some() {
                if self.is_shadow_mesh_pass() {
                    self.counts.shadow_skip += 1;
                    return true;
                }
                let (args_base, args_off, safe_max) = {
                    let Some(args) = self.memo.find_ref(arguments, len, Asker::Indirect) else {
                        why("arguments outside title buffers");
                        return false;
                    };
                    if args.offset_in(arguments).is_none() {
                        return false;
                    }
                    let (args_base, args_off) = if crate::mesh_emu::prep_group_enabled()
                        && let Some(rel) = args.offset_in(arguments)
                        && let Ok(off) = u32::try_from(rel)
                        && u64::from(off)
                            .saturating_add(u64::from(stride).saturating_mul(u64::from(max.min(4096))))
                            <= u64::from(u32::MAX) - 16
                    {
                        (args.gpu(args.span().0), off)
                    } else {
                        crate::mesh_emu::indirect_args_root(args.gpu(arguments))
                    };
                    let safe_max = crate::mesh_emu::safe_indirect_count(args.left(arguments), stride, max, args_off);
                    if safe_max == 0 {
                        return true;
                    }
                    let refresh_len = u64::from(stride) * u64::from(safe_max - 1) + 4;
                    args.refresh(list, arguments, refresh_len, Ask::sized(Who::Indirect, refresh_len));
                    (args_base, args_off, safe_max)
                };
                let (count_base, count_off, has_count) = match count {
                    Some(at) => {
                        let Some(c) = self.memo.find_ref(at, 4, Asker::Indirect) else {
                            why("count outside title buffers");
                            return false;
                        };
                        if c.offset_in(at).is_none() || c.left(at) < 4 {
                            return false;
                        }
                        c.refresh(list, at, 4, Ask::sized(Who::Indirect, 4));
                        let c_gpu = c.gpu(at);
                        let c_base = c_gpu & !15;
                        (c_base, (c_gpu - c_base) as u32, 1u32)
                    }
                    None => (args_base, 0u32, 0u32),
                };
                return self.execute_indirect_mesh_emulated(
                    list, p, stride, args_base, args_off, safe_max, count_base, count_off, has_count,
                );
            }
        }
        let Some(args) = self.memo.find(arguments, len, Asker::Indirect) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match self.memo.find(at, 4, Asker::Indirect) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        list.flush_mesh_emu();
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        let offset = args.offset(arguments);
        // A dispatch by a program that takes the number of its first group,
        // which may have more groups than the host runs in one dimension:
        // in parts if its program's record can pass that
        // (`crate::indirect::bounded` says no), else as the title made it.
        let based = if kind == DISPATCH && max == 1 && count.is_none() {
            group_base(p)
        } else {
            None
        };
        let exempt = based
            .and(p.stages.first())
            .and_then(|stage| crate::indirect::bounded(stage.shader.hash.as_str()));
        let parts = based
            .filter(|_| exempt.is_none())
            .zip(host_signature(DISPATCH, crate::indirect::PART_BYTES as u32));
        let (bounded, at) = {
            args.refresh(list, arguments, len, Ask::sized(Who::Indirect, len));
            if let Some((s, at)) = &counter {
                s.refresh(list, *at, 4, Ask::sized(Who::Indirect, 4));
            }
            // The title's own record is executed where it is, in its host
            // copy: an indirect execution as the title made it. By the
            // title's ordering a record holds what its writer put there when
            // it is executed (its barrier to execute-indirect after the
            // write, passed through, or its wait for the writer's value: a
            // barrier at the start of the host list after it, `crate::list`
            // `cut`), and the title bounds nothing itself;
            // a clamp pass per such
            // record changed the counts of none. The list's budget does not
            // apply to it. Records executed in parts are clamped: a clamp
            // binds a compute pipeline of its own and copies clamped active
            // records into a place of a scratch buffer.
            let unclamped = parts.is_none();
            let bounded = if parts.is_some() {
                crate::indirect::bound_split(list, (&args.buffer, offset))
            } else {
                Some((args.buffer.clone(), offset))
            };
            let Some((bounded, at)) = bounded else {
                why("not bounded (no clamp, or arguments not 4-byte aligned)");
                return false;
            };
            #[cfg(feature = "diagnostics")]
            note_based(exempt, parts.is_some().then_some(p));
            // Diagnostics: whether a record executed as made by its count's
            // bound asks more than the host runs.
            #[cfg(feature = "diagnostics")]
            let checked = exempt.is_some() && {
                let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
                crate::indirect::record_check(list, (&bounded, at), tag.unwrap_or(u32::MAX))
            };
            #[cfg(not(feature = "diagnostics"))]
            let checked = false;
            // (A clamp or a check bound its own compute pipeline and root.)
            if !unclamped || checked {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
            // Where the record is in what the execution reads: in the
            // scratch buffer, or in the host copy itself.
            (bounded, at)
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text(&format!("indirect kind {kind} max {max} stride {stride}")));
        #[cfg(feature = "diagnostics")]
        self.draw_bytes(
            list,
            Some(crate::capture::ByteView {
                label: "indirect arguments".to_owned(),
                address: arguments,
                len,
                note: format!("kind {kind}, {max} record(s) of {stride} bytes, as the execution reads them"),
                host: if parts.is_some() {
                    Err("clamped into the scratch buffer in parts: not read".to_owned())
                } else {
                    Ok((bounded.clone(), at, format!("copy {} {}", args.id(), args.placement()), len))
                },
            }),
        );
        let can_skip_indirect_miss = kind == DISPATCH
            && p.stages.first().and_then(|s| s.shader.ambient) == Some(crate::ambient::Role::Miss)
            && crate::ambient::replace_miss()
            && p.stages.first().is_some_and(|s| {
                s.translated().used.iter().filter(|u| u.kind == ResourceType::Uav).count() == 1
            });
        if can_skip_indirect_miss && self.ambient(list, p, crate::ambient::Role::Miss) {
            static MISS_IND_SAID: std::sync::Once = std::sync::Once::new();
            MISS_IND_SAID.call_once(|| {
                tracing::info!("ambient: skipping redundant indirect CS_RayMiss (replaced directly by bound_light)")
            });
            #[cfg(feature = "diagnostics")]
            self.note_views(list, true, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
            self.counts.dispatched += 1;
            self.host_roots[1] = 0;
            self.host_pipeline = 0;
            self.sent.begin(true);
            return true;
        }
        #[cfg(feature = "diagnostics")]
        let cells = if kind == DISPATCH { None } else { self.cells_before(list) };
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, kind == DISPATCH, || {
            format!("indirect kind {kind} max {max} stride {stride} at {arguments:#x}{}", if parts.is_some() { " in parts" } else { "" })
        });
        if at % 4 != 0 || (parts.is_none() && args.left(arguments) < len) {
            why("indirect arguments misaligned or exceed host buffer");
            return false;
        }
        if let Some((s, count_at)) = &counter {
            let off = s.offset(*count_at);
            if off % 4 != 0 || s.left(*count_at) < 4 {
                why("indirect count buffer misaligned or out of bounds");
                return false;
            }
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            if let Some(((param, dword), signature)) = &parts {
                for part in 0..crate::indirect::SPLIT {
                    list.list.SetComputeRoot32BitConstant(*param, part * crate::indirect::PART, *dword);
                    let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                    crate::mesh_emu::note_dred(list, || format!("indirect kind {kind} part {part} {}", p.name));
                    list.list.ExecuteIndirect(signature, 1, &bounded, at, None, 0);
                }
                list.list.SetComputeRoot32BitConstant(*param, 0, *dword);
                self.sent.forget(true, *param);
            } else {
                list.list.ExecuteIndirect(
                    &signature,
                    max,
                    &bounded,
                    at,
                    counter.as_ref().map(|(s, _)| &s.buffer),
                    counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                )
            }
        };
        if kind == DISPATCH {
            order_after_dispatch(list, p);
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.cells_after(list, cells);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, kind == DISPATCH, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
        if kind == DISPATCH {
            self.counts.dispatched += 1;
            if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
                && crate::ambient::on(role)
                && self.ambient(list, p, role)
            {
                self.host_roots[1] = 0;
                self.host_pipeline = 0;
                self.sent.begin(true);
            }
        } else {
            self.counts.drawn += 1;
        }
        true
    }
}

/// After a dispatch, direct or indirect, of `p`: the wait of ours its
/// program's writes need before later work reads them, if it needs one
/// (`crate::barriers::after_dispatch`).
fn order_after_dispatch(list: &HostList, p: &HostPipeline) {
    let Some(wait) = p.stages.first().and_then(|s| crate::barriers::after_dispatch(&s.shader.hash)) else {
        return;
    };
    crate::barriers::wait(list, wait);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!("distant windows: a global barrier after their culling dispatch, before the draws that read it");
    });
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let Some(stage) = p.stages.first() else { return threads };
    let Some(group) = stage.translated().threads.filter(|g| !g.contains(&0)) else {
        once!(
            pipeline = %p.name,
            "dispatch: counted in threads, of a program without a thread-group size; the counts are dispatched as \
             groups"
        );
        return threads;
    };
    std::array::from_fn(|d| threads[d].div_ceil(group[d]))
}

/// Diagnostics: indirect dispatches of programs with a group base executed
/// as made, by [`crate::indirect::Bound`], and those split, by program.
#[cfg(feature = "diagnostics")]
static BASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
static SPLIT_BY: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);

/// Diagnostics: an indirect dispatch of a program with a group base,
/// executed as made by its count's bound (`exempt`), or split (`split`,
/// its pipeline).
#[cfg(feature = "diagnostics")]
fn note_based(exempt: Option<crate::indirect::Bound>, split: Option<&crate::pipeline::host::HostPipeline>) {
    if let Some(b) = exempt {
        BASED[b as usize].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(p) = split {
        let hash = p.stages.first().map_or("?", |s| s.shader.hash.as_str());
        let mut by = SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner());
        let by = by.get_or_insert_with(Default::default);
        match by.get_mut(hash) {
            Some(n) => *n += 1,
            None => {
                by.insert(hash.to_owned(), 1);
            }
        }
    }
}

/// The split lines (diagnostics): indirect dispatches of programs with a
/// group base, executed as made or in parts, and the check of those
/// executed as made, per frame.
#[cfg(feature = "diagnostics")]
fn split_report(frames: f64) {
    let [cpu, writer, screen, unread] = [0, 1, 2, 3].map(|i| BASED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by: Vec<(String, u64)> =
        SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split = by.iter().map(|(_, n)| *n).sum::<u64>() as f64 / frames;
    let most: Vec<String> = by.iter().take(16).map(|(h, n)| format!("{h} {:.1}", *n as f64 / frames)).collect();
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {:.1} executed as the \
         title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, {screen:.1} by \
         the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); {split:.1} \
         executed in parts through our clamp pass ({} programs), by program, most first: {}",
        cpu + writer + screen + unread,
        by.len(),
        most.join(", "),
    );
    let asked = &crate::indirect::EXEMPT_ASKED;
    let [over, largest, tag] = [0, 1, 2].map(|i| asked[i].swap(0, Ordering::Relaxed));
    tracing::debug!(
        "  indirect records executed as made that asked more than 65,535 groups in a dimension (must be 0; a \
         program that does belongs in indirect.rs OVER): {:.1} per frame; the most groups in x one asked: \
         {largest}; a program one of them was of: {}",
        over as f64 / frames,
        if over == 0 { "none".to_owned() } else { format!("{tag:08x}") },
    );
}

/// Where a compute pipeline's program takes the number of its first thread
/// group (`larp_shader::emit::USER_GROUP_BASE`): the root parameter of
/// its user data and the dword in it.
fn group_base(p: &crate::pipeline::host::HostPipeline) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let base = RootType::Other(larp_shader::emit::USER_GROUP_BASE);
    let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
    Some((param, word.index))
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    type Made = Vec<((u32, u32), ID3D12CommandSignature)>;
    // Each thread keeps the ones it asked for: the lock is taken at a
    // thread's first ask of a kind only.
    thread_local! {
        static MINE: std::cell::RefCell<Made> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mine = MINE.with_borrow(|m| m.iter().find(|(k, _)| *k == (kind, stride)).map(|(_, s)| s.clone()));
    if mine.is_some() {
        return mine;
    }
    let signature = host_signature_made(kind, stride)?;
    MINE.with_borrow_mut(|m| m.push(((kind, stride), signature.clone())));
    Some(signature)
}

/// [`host_signature`], from the signatures every thread shares.
fn host_signature_made(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature: refused");
        return None;
    }
    let signature = signature?;
    #[cfg(feature = "diagnostics")]
    crate::passes::signature(&signature, kind);
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// For the table at `table`, the entries among the shader's half places
/// there (`halves`, their dwords, `HostShader::half_views`) whose view has
/// an unsigned twin (`crate::halves::twin`): (entry, view, twin). Each half
/// place's view is counted by its format (`crate::halves::looked`).
fn half_twins(
    heap: &crate::descriptor::Heap,
    live: &crate::descriptor::stage::Live,
    table: u64,
    halves: &[u32],
) -> Vec<(u32, View, View)> {
    let mut twins = Vec::new();
    for &dword in halves {
        let k = dword / 8;
        let handle = table + u64::from(k) * 32;
        // (An entry past the heap's end has no record: the list names the null slot.)
        let view = if heap.index(handle).is_none() {
            None
        } else if let Some(r) = crate::descriptor::staged_record(handle)
            && let Some(taken) = crate::descriptor::stage::find(&r, live)
        {
            Some(taken.view().clone())
        } else {
            crate::descriptor::view(handle)
        };
        if let Some(twin) = crate::halves::looked(view.as_ref())
            && let Some(view) = view
            && !twins.iter().any(|w: &(u32, View, View)| w.0 == k)
        {
            twins.push((k, view, twin));
        }
    }
    twins
}

/// The kind a list's entry is made readable as: its class in the table's
/// layout ([`Built::entries`]).
fn entry_kind(entry: u32) -> ResourceType {
    match entry >> crate::tablefill::CLASS_SHIFT & 3 {
        crate::tablefill::SRV => ResourceType::Srv,
        crate::tablefill::UAV => ResourceType::Uav,
        _ => ResourceType::Cbv,
    }
}

/// The word of the table entry at `handle` if its record carries bytes of
/// the fed heap (`crate::descriptor::stage::carried_bytes`): their place in
/// the heap view (`larp_shader::emit::BYTES_IN_HEAP`), and the list's
/// read of them noted, as for a table's constants ([`table_constants`]):
/// they are complete before the list is closed, and its submission goes
/// behind their copies. No view is made and nothing is held; the word
/// stands while the list does. None for any other record, and for bytes the
/// heap view does not show on 16 bytes (or with no heap view): that entry
/// is a view like any other.
#[inline]
fn bytes_word_of_cached(
    list: &HostList,
    fed_heap_held_list: &mut u64,
    host: &crate::descriptor::host::HostHeap,
    r: &crate::descriptor::Record,
) -> Option<u32> {
    let (at, len) = crate::descriptor::stage::carried_bytes(r)?;
    let units = host.heap_view(at, len)?;
    let list_id = list.id();
    #[cfg(feature = "diagnostics")]
    let need_hold = *fed_heap_held_list != list_id || crate::heapfeed::check_on();
    #[cfg(not(feature = "diagnostics"))]
    let need_hold = *fed_heap_held_list != list_id;
    if need_hold {
        let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
        copy.refresh(list, at, u64::from(len), Ask::sized(Who::TableSrv, u64::from(len)));
        *fed_heap_held_list = list_id;
    } else if !crate::heapfeed::holds(at, u64::from(len)) {
        return None;
    }
    Some(larp_shader::emit::BYTES_IN_HEAP | units)
}

#[cfg(feature = "diagnostics")]
#[inline]
fn bytes_word_of(list: &HostList, host: &crate::descriptor::host::HostHeap, r: &crate::descriptor::Record) -> Option<u32> {
    let (at, len) = crate::descriptor::stage::carried_bytes(r)?;
    let units = host.heap_view(at, len)?;
    let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
    copy.refresh(list, at, u64::from(len), Ask::sized(Who::TableSrv, u64::from(len)));
    Some(larp_shader::emit::BYTES_IN_HEAP | units)
}

#[cfg(feature = "diagnostics")]
fn bytes_word(list: &HostList, host: &crate::descriptor::host::HostHeap, handle: u64) -> Option<u32> {
    let r = crate::descriptor::staged_record(handle)?;
    bytes_word_of(list, host, &r)
}

/// A list's entry (its index and class) with what a walk found: what its
/// word is ([`Own`]), whether its work is owed again ([`OWED`]) and how long
/// the work done stands ([`Lasts`]).
fn walked(entry: u32, found: &Entry) -> u32 {
    entry & !(3 << OWN_SHIFT | OWED | 3 << LASTS_SHIFT)
        | (found.own as u32) << OWN_SHIFT
        | if found.owed { OWED } else { 0 }
        | (found.lasts as u32) << LASTS_SHIFT
}

impl Built {
    /// Sets `owed` and `owing` by the entries that are [`OWED`].
    fn owe(&mut self) {
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
        for &e in &self.entries {
            if e & OWED != 0 {
                let k = (e & crate::tablefill::INDEX) as usize;
                self.owing[k / 64] |= 1 << (k % 64);
                self.owed += 1;
            }
        }
    }

    /// Whether the entry at slot `k` of the table is owed.
    fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }
}

/// How long the work of `readable`'s answer stands; with none, it is owed
/// at every read.
fn lasts_of(steady: Option<Steady>) -> Lasts {
    steady.map_or(Lasts::Counts, Steady::lasts)
}

/// What a depth view does with its texture: `DEPTH_READ` if the view
/// writes no plane the format has (the title's read-only flags, with
/// which the host view is made), else `DEPTH_WRITE`
/// (`State::targets_used` notes each).
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// `staged`: the staged view the list took for `view`. What its making
/// resolved is used in place of resolving the view again: a buffer view's
/// copy (`crate::descriptor::stage`'s `Answer`), and what a use of a texture
/// view finds it to be (`crate::descriptor::host::TextureUse`: the view a
/// placed one stands for, the host copy, a cast, an alias). What is left
/// here is the list's and the command's: the note of the use, an alias's
/// copy, the cast's read or write, the twin's hold. Returns what a later use
/// of the view in the same list needs ([`Steady`]); none: all of this again.
///
/// A buffer view's copy whose card buffer is the layer's
/// (`Shadow::only_held`: the fed heap, pieces, memory the GPU owns, a
/// buffer object's copy) needs of the list only that it hold the copy
/// (`Shadow::owned_use`), so the answer stands while the list does; of a
/// buffer object's copy, until a write lock on an object opens (the use
/// under an open lock is noted, `crate::bufobj::opened`). Any other copy
/// gets its refresh step, which stands until the list's refreshes are
/// emptied. Shaders' writes through a copy whose writes do not stay are
/// declared at every use.
fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _timed = drawstat::span(drawstat::READABLE, drawstat::READABLE_T);
    #[cfg(feature = "diagnostics")]
    crate::texevents::picked(view);
    #[cfg(feature = "diagnostics")]
    if let View::Shader(resource, _) = view
        && crate::descriptor::host::is_texture_view(view)
    {
        crate::texevents::drawn_object(*resource as crate::object::This);
    }
    // Diagnostics: what the ask found.
    #[cfg(feature = "diagnostics")]
    let mut found = drawstat::OTHER;
    const UNORDERED_ACCESS: u32 = 0x8;
    // A view of nothing: nothing to make readable, now or later.
    if crate::descriptor::stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        drawstat::add(found, 1);
        return Some(Steady::Any);
    }
    let mut steady = None;
    // A texture view's resolution, kept by its staged view.
    let kept = staged.and_then(crate::descriptor::stage::Taken::texture);
    #[cfg(feature = "diagnostics")]
    if let Some(kept) = kept {
        use crate::descriptor::host::texture_check;
        drawstat::add(drawstat::TEXTURE_KEPT, 1);
        texture_check::compare(view, kept);
    }
    let fresh_placed;
    let placed = match kept {
        Some(kept) => kept.placed.as_ref(),
        None => {
            fresh_placed = crate::descriptor::host::placed_texture(view);
            fresh_placed.as_ref()
        }
    };
    let view = placed.unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let fresh;
    let copy = match staged.and_then(crate::descriptor::stage::Taken::answer) {
        Some((resolved, _stamp, _range)) => {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_STAGED, 1);
                let (shadow, address, len) = resolved;
                let now = crate::descriptor::host::buffer_copy(view);
                resolved_check::compare(
                    Asker::TableView.words(),
                    "the staged view",
                    address,
                    len,
                    _stamp,
                    Some(_range),
                    Some((shadow, address, len)),
                    now.as_ref().map(|(s, a, l)| (&**s, *a, *l)),
                );
            }
            resolved.0.used_again();
            Some(resolved)
        }
        // A view of a texture has no buffer copy.
        None if kept.is_some() => None,
        None => {
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::buffer_range(view).is_some_and(|r| r.1 > 0) {
                drawstat::add(drawstat::FINDS + Asker::TableView as usize, 1);
            }
            fresh = crate::descriptor::host::buffer_copy(view);
            fresh.as_ref().map(|(copy, address, len)| (&**copy, *address, *len))
        }
    };
    if let Some((shadow, address, len)) = copy {
        let who = match kind {
            ResourceType::Srv => Who::TableSrv,
            ResourceType::Uav => Who::TableUav,
            ResourceType::Cbv => Who::TableCbv,
            _ => Who::TableOther,
        };
        // Shaders' writes through it stay in the buffer, with nothing to
        // declare: the fed heap. Through any other copy they are declared at
        // every use.
        let declared = kind == ResourceType::Uav && !shadow.writes_stay();
        if shadow.only_held() {
            let _first = shadow.owned_use(list, address, len, Ask::sized(who, len));
            steady = match (shadow.uploaded(), declared) {
                (_, true) => None,
                (true, false) => Some(Steady::Object),
                (false, false) => Some(Steady::Held { writes: shadow.writes_stay() }),
            };
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_OWNED;
                drawstat::add(if _first { drawstat::OWNED_FIRST } else { drawstat::OWNED_AGAIN }, 1);
                drawstat::add(drawstat::OWNED_OBJECT, u64::from(matches!(steady, Some(Steady::Object))));
            }
        } else {
            shadow.refresh(list, address, len, Ask::sized(who, len));
            if !declared {
                steady = Some(Steady::Read);
            }
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_REFRESH;
                drawstat::add(drawstat::REFRESHES, 1);
            }
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::UNORDERED_DECLARED, u64::from(declared));
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    if found == drawstat::OTHER && view.is_buffer() {
        found = drawstat::BUFFER_NONE;
    }
    // A texture view's host side, asked by the uses below that read it
    // (`crate::descriptor::host::TextureSide`) unless it was kept.
    let mut asked = None;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE;
            }
            let this = *resource as This;
            // Its host side: whether it is a view the title placed in
            // another format that is a view of the texture the host writes
            // there (`crate::formatviews`), its host copy, and an alias.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_RESOLVED, u64::from(side.copy.is_some()));
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let alias = side.alias.map(|source| source as This);
            let aliased = alias.is_some_and(|source| crate::texture::alias(list, this, source));
            // Diagnostics: a use of a texture the title fills.
            #[cfg(feature = "diagnostics")]
            if !aliased
                && let Some(copy) = &side.copy
                && copy.title_written()
            {
                crate::texture::used(this);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = aliased;
            if let Some(copy) = &side.copy {
                // Read through a view in another format by a command that
                // also writes it (`CS_ScreenProbes_PrefilterRadianceMips`):
                // the command's use of it is the write, as the console
                // reads the memory as it is.
                let written_here = side.cast && CAST_USE.with_borrow_mut(|c| c.read(*resource));
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                // Read again in the list, the note stands until a texture
                // of the list is written: but a view placed by the title,
                // an alias's copy, and a depth texture (a draw between may
                // write it) are asked at every use.
                const DEPTH_STENCIL: u32 = 0x2;
                if placed.is_none() && alias.is_none() && copy.flags() & DEPTH_STENCIL == 0 {
                    steady = Some(Steady::Texture);
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::read(*resource as usize, &d);
                if d.Flags.0 & 7 == 0 {
                    tracing::trace!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "texture read: a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, uav), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE_UNORDERED;
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Its host side: its host copy and a depth texture's twin.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                drawstat::add(drawstat::TEXTURE_RESOLVED, 1);
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::written(*resource as usize, &d);
            }
            if let Some(copy) = &side.copy {
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match &side.twin {
                    // Unordered access to a depth texture is its colour
                    // twin's, which holds what the texture does from the
                    // title's barrier into that layout on
                    // (`HostList::twin_in`).
                    Some(twin) => {
                        list.holds_twin(twin);
                        list.twin_wrote(copy, crate::resource::twin_view_planes(twin, uav.as_ref()));
                    }
                    None => CAST_USE.with_borrow_mut(|c| c.wrote(*resource)),
                }
            }
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(found, 1);
    steady
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        // A ray-tracing structure (dimension 11): its location.
        Some(View::Shader(0, Some(d))) if d[1] == 11 => {
            format!("structure at {:#x}", u64::from(d[4]) | u64::from(d[5]) << 32)
        }
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // Read through the kernel, not in place.
            let mut bytes = [0u8; 16];
            crate::host::read_into(*address as *const u8, &mut bytes);
            let v: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default()));
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// What one draw or dispatch does with textures it may also read through
/// a view in another format ([`CAST_USE`]).
struct CastUse {
    written: Vec<usize>,
    /// Diagnostics: those read through such a view, and whether one is
    /// both (counted, `crate::formatviews::both_ways`).
    #[cfg(feature = "diagnostics")]
    read: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    both: bool,
}

impl CastUse {
    fn clear(&mut self) {
        self.written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.read.clear();
            self.both = false;
        }
    }

    /// The command reads `texture` through a view in another format:
    /// whether it moved it to unordered access already.
    fn read(&mut self, texture: usize) -> bool {
        let written = self.written.contains(&texture);
        #[cfg(feature = "diagnostics")]
        {
            self.read.push(texture);
            self.both |= written;
            CAST_USE_DIRTY.set(true);
        }
        written
    }

    /// The command moves `texture` to unordered access.
    fn wrote(&mut self, texture: usize) {
        CAST_USE_DIRTY.set(true);
        self.written.push(texture);
        #[cfg(feature = "diagnostics")]
        if !self.read.is_empty() && self.read.contains(&texture) {
            self.both = true;
        }
    }
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    if list.compute {
        return;
    }
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    if list.compute {
        return;
    }
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    if list.compute {
        return;
    }
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    if list.compute {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    if list.compute {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds()) {
        // SAFETY: an open list7 (inherits ID3D12GraphicsCommandList1) on a device that supports depth bounds.
        unsafe { list.list7.OMSetDepthBounds(min, max) };
    }
}

fn emit_topology(list: &HostList, topology: u32) {
    if list.compute {
        return;
    }
    let host = match topology {
        RECTANGLES => 4,
        TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
            once!(topology, "topology: a console topology is drawn as a triangle list");
            4
        }
        t => t,
    };
    // SAFETY: an open list.
    unsafe {
        list.list
            .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
    };
}

fn f32_array_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom)
}

#[cfg(test)]
mod fixed_state_tests {
    use super::*;

    #[test]
    fn f32_array_eq_is_bitwise_exact() {
        assert!(f32_array_eq(&[0.0, 1.0, -0.0, 2.5], &[0.0, 1.0, -0.0, 2.5]));
        assert!(!f32_array_eq(&[0.0, 1.0], &[-0.0, 1.0]));
        assert!(f32_array_eq(&[f32::NAN], &[f32::NAN]));
    }

    #[test]
    fn viewports_eq_checks_length_and_all_fields() {
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 3840.0,
            Height: 2160.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        assert!(viewports_eq(&[vp], &[vp]));
        assert!(!viewports_eq(&[vp], &[vp, vp]));
        let mut neg_zero = vp;
        neg_zero.TopLeftX = -0.0;
        assert!(!viewports_eq(&[vp], &[neg_zero]));
        let mut diff_depth = vp;
        diff_depth.MaxDepth = 0.5;
        assert!(!viewports_eq(&[vp], &[diff_depth]));
    }

    #[test]
    fn empty_viewport_and_scissor_updates_are_never_suppressed() {
        let mut state = State::default();
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let rect = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };

        // Empty cache + empty update must always emit (not suppressed).
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[]));

        // Non-empty update emits once, then deduplicates.
        assert!(state.cache_viewports(&[vp]));
        assert!(!state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(!state.cache_scissors(&[rect]));

        // Bitwise difference (-0.0 vs +0.0) must emit.
        let mut neg_vp = vp;
        neg_vp.TopLeftX = -0.0;
        assert!(state.cache_viewports(&[neg_vp]));
        assert!(!state.cache_viewports(&[neg_vp]));

        // Explicit empty update after non-empty must emit, clear cache, and let next non-empty emit.
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[vp]));

        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[rect]));
    }

    #[test]
    fn pipeline_switch_and_clear_preserve_and_reset_cached_fixed_state() {
        let mut state = State::default();
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let rect = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let blend = [1.0, 0.5, 0.25, 1.0];

        assert!(state.cache_topology(4));
        assert!(state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(state.cache_blend_factor(Some(&blend)));
        assert!(state.cache_stencil_ref(0x7F));
        assert!(state.cache_depth_bounds(0.1, 0.9));

        // Pipeline switch keeps fixed-function cache intact for subsequent deduplication.
        state.set_pipeline(0xDEAD_BEEF as crate::object::This);
        assert!(!state.cache_topology(4));
        assert!(!state.cache_viewports(&[vp]));
        assert!(!state.cache_scissors(&[rect]));
        assert!(!state.cache_blend_factor(Some(&blend)));
        assert!(!state.cache_stencil_ref(0x7F));
        assert!(!state.cache_depth_bounds(0.1, 0.9));

        // State::clear() (on list reset) invalidates every fixed-function cache entry.
        state.clear();
        assert!(state.cache_topology(4));
        assert!(state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(state.cache_blend_factor(Some(&blend)));
        assert!(state.cache_stencil_ref(0x7F));
        assert!(state.cache_depth_bounds(0.1, 0.9));
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_fixed_state_cache_and_qi() {
        use std::hint::black_box;
        use std::time::Instant;

        const CALLS: usize = 12_000;
        let mut state = State::default();
        let vp_a = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let vp_b = D3D12_VIEWPORT { Width: 1280.0, Height: 720.0, ..vp_a };
        let rect_a = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let rect_b = RECT { left: 0, top: 0, right: 1280, bottom: 720 };

        let t0 = Instant::now();
        let mut emitted = 0usize;
        for i in 0..CALLS {
            // ~22% unique changes (every ~9th call), ~78% duplicates matching observed frame traffic.
            let changed = i % 9 == 0;
            let vp = if changed && (i / 9) % 2 == 1 { vp_b } else { vp_a };
            let rect = if changed && (i / 9) % 2 == 1 { rect_b } else { rect_a };
            emitted += usize::from(state.cache_topology(if changed && (i / 9) % 2 == 1 { 3 } else { 4 }));
            emitted += usize::from(state.cache_viewports(black_box(&[vp])));
            emitted += usize::from(state.cache_scissors(black_box(&[rect])));
            emitted += usize::from(state.cache_stencil_ref(if changed && (i / 9) % 2 == 1 { 1 } else { 0 }));
            emitted += usize::from(state.cache_depth_bounds(0.0, if changed && (i / 9) % 2 == 1 { 0.5 } else { 1.0 }));
        }
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        println!(
            "fixed_state_cache ({} setter checks across 5 states = {} total): {us:.1} us ({:.2} ns/check), emitted={emitted}",
            CALLS,
            CALLS * 5,
            (us * 1000.0) / (CALLS * 5) as f64
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Valid draws keep the exact products the unchecked code computed:
    /// `rects * 3 * stride` (vertices) and `rects * 6 * stride` (scratch).
    #[test]
    fn rects_scratch_len_keeps_valid_products() {
        for &(rects, stride) in &[
            (0u64, 16u64),
            (1, 16),
            (1, u64::MAX / 6),
            (1_431_655_765, 16),
            (u64::from(u32::MAX) / 3, 2),
            (1_000_000, 1024),
        ] {
            let vertex = rects.checked_mul(3).unwrap().checked_mul(stride).unwrap();
            let scratch = rects.checked_mul(6).unwrap().checked_mul(stride).unwrap();
            assert_eq!(rects_scratch_len(rects, 3, stride), Some(vertex));
            assert_eq!(rects_scratch_len(rects, 6, stride), Some(scratch));
        }
    }

    /// The evidence's inputs: `rects = u32::MAX / 3`, `stride = u32::MAX`.
    /// Pre-fix, `rects * 6 * stride` wrapped to a wrong small u64; the
    /// helper must refuse instead.
    #[test]
    fn rects_scratch_len_refuses_overflow() {
        let rects = u64::from(u32::MAX) / 3;
        let stride = u64::from(u32::MAX);
        assert_eq!(
            rects.checked_mul(6).and_then(|v| v.checked_mul(stride)),
            None,
            "the pre-fix unchecked product must overflow"
        );
        // The pre-fix unchecked `rects * 6 * stride` wraps to this wrong
        // small value: a tiny scratch buffer for a huge draw.
        assert_eq!(rects.wrapping_mul(6).wrapping_mul(stride), 18446744056529682434);
        assert_eq!(rects_scratch_len(rects, 6, stride), None);
        // The vertex product `rects * 3 * stride` does not overflow here
        // (it wraps only past u64::MAX at the scratch factor 6); the
        // helper keeps it exact.
        assert_eq!(
            rects_scratch_len(rects, 3, stride),
            Some(rects.wrapping_mul(3).wrapping_mul(stride))
        );
    }

    /// A scratch product that fits u64 but not u32 (the reviewer's case:
    /// `rects = 699_050`, `stride = 2_048`) must be refused by the u32 cap
    /// before `list.scratch`: `SizeInBytes` is u32, so an unchecked
    /// `scratch_len as u32` would truncate the view.
    #[test]
    fn rects_scratch_len_refuses_u32_narrowing() {
        let rects = 699_050u64;
        let stride = 2_048u64;
        let vertex = rects_scratch_len(rects, 3, stride).unwrap();
        let scratch = rects_scratch_len(rects, 6, stride).unwrap();
        // The vertex span fits u32 (the source limit), so only the scratch
        // cap catches this shape.
        assert!(vertex <= u64::from(u32::MAX));
        assert_eq!(vertex, 4_294_963_200);
        // The scratch product fits u64 but not u32: the pre-cap code would
        // truncate `scratch as u32` in `SizeInBytes`.
        assert!(scratch > u64::from(u32::MAX));
        assert_eq!(scratch, 8_589_926_400);
        assert_ne!(u64::from(scratch as u32), scratch, "the truncation is lossy");
        // The guard's condition refuses this draw.
        assert!(scratch > u64::from(u32::MAX));
    }

    /// The range guard's `first + count` is added in u32: a near-max `first`
    /// plus a small `count` wraps to a small range, so the guard passes and
    /// the GPU is handed a tiny vertex span for a draw whose vertices are at
    /// the end of the buffer. The helper must add in u64 and refuse.
    #[test]
    fn rectangles_vertices_fit_refuses_wrapping_range() {
        // Pre-fix, `first + count` wraps to 0x10, `0x10 * 4 = 64 <= 4096`,
        // so the u32 sum passed the guard.
        let (first, count, stride, size) = (0xFFFF_FFF0u32, 0x20u32, 4u64, 4096u64);
        assert_eq!(
            u64::from(first.wrapping_add(count)) * stride,
            64,
            "the pre-fix wrapped product must fit the buffer"
        );
        assert!(
            !vertices_fit(first, count, stride, size),
            "a range that wraps in u32 must be refused, not drawn"
        );
        // A well-formed draw keeps passing: no behavior change in range.
        assert!(vertices_fit(100, 300, 16, 6400));
    }

    #[test]
    fn forgetting_a_heap_drops_only_that_heaps_picks() {
        let (gone, kept) = (usize::MAX - 1, usize::MAX - 2);
        {
            let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
            let picks = guard.get_or_insert_with(Default::default);
            picks.insert(gone, Picks::default());
            picks.insert(kept, Picks::default());
        }

        forget_heap_at(gone);

        let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.as_ref().expect("the cache is made");
        assert!(!picks.contains_key(&gone), "the destroyed heap's picks must go");
        assert!(picks.contains_key(&kept), "another heap's picks must stay");
        drop(guard);
        forget_heap_at(kept);
    }

    #[test]
    fn recycled_clean_skips_redundant_clear_only_when_untouched() {
        use super::State;

        let mut state = Box::<State>::default();
        state.set_pipeline(0x1234 as crate::object::This);
        state.upload_block(0x1000, 64);
        state.clear_for_recycle();
        assert!(state.recycled_clean);
        assert!(state.upload_blocks.is_empty());

        // Inject a test-only probe into `upload_blocks` without calling `mark_used`
        // to prove an untouched `reset()` genuinely skips the duplicate `clear()`.
        state.upload_block(0x2000, 128);
        state.reset(0x5678 as crate::object::This);
        assert!(!state.recycled_clean);
        assert_eq!(state.pipeline, 0x5678);
        assert_eq!(state.upload_blocks.len(), 1);

        // `mark_used()` must force a full `clear()` on the following `reset()`.
        state.clear_for_recycle();
        state.upload_block(0x3000, 64);
        state.mark_used();
        assert!(!state.recycled_clean);
        state.reset(std::ptr::null());
        assert!(!state.recycled_clean);
        assert!(state.upload_blocks.is_empty());

        // `tables_done()` must also clear `recycled_clean` so `tables_gone` is reset.
        state.clear_for_recycle();
        state.tables_done();
        assert!(!state.recycled_clean);
        assert!(state.tables_gone);
        state.reset(std::ptr::null());
        assert!(!state.tables_gone);
    }

    #[test]
    #[ignore = "microbenchmark: compares State::clear + reset vs clear_for_recycle + reset in release"]
    fn bench_recycled_clean_reset() {
        use std::hint::black_box;
        use std::time::Instant;
        use super::{Built, State};

        const ITERS: usize = 50_000;
        let pipe = 0x1234_usize as crate::object::This;

        let make_warm_state = || {
            let mut s = Box::<State>::default();
            for slot in 0..8u32 {
                s.set_table(true, slot, 0x1000 + u64::from(slot) * 0x100);
                s.set_constants(true, slot, &[slot, slot + 1, slot + 2, slot + 3], 0);
            }
            for _ in 0..4 {
                s.built_pool.push(Box::new(Built::default()));
            }
            s.clear();
            s
        };

        let mut s_base = make_warm_state();
        let t0 = Instant::now();
        for _ in 0..ITERS {
            s_base.clear();
            s_base.reset(pipe);
        }
        let base_dt = t0.elapsed();
        black_box(&s_base);

        let mut s_opt = make_warm_state();
        let t1 = Instant::now();
        for _ in 0..ITERS {
            s_opt.clear_for_recycle();
            s_opt.reset(pipe);
        }
        let opt_dt = t1.elapsed();
        black_box(&s_opt);

        eprintln!(
            "recycled_clean benchmark ({ITERS} cycles): baseline (2x clear)={:.2} us ({:.1} ns/cycle) | recycled_clean (1x clear)={:.2} us ({:.1} ns/cycle)",
            base_dt.as_secs_f64() * 1e6,
            base_dt.as_secs_f64() * 1e9 / ITERS as f64,
            opt_dt.as_secs_f64() * 1e6,
            opt_dt.as_secs_f64() * 1e9 / ITERS as f64,
        );
    }

    #[test]
    fn picks_by_watch_bucketed_lookup_matches_linear_scan() {
        use std::collections::BTreeSet;

        let mut index = WatchIndex::default();
        let mut linear: crate::host::FastMap<(u64, u64), BTreeSet<u32>> = Default::default();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        let fixed_watches = [
            (0x0FF0u64, 0x1020u64),
            (0x1000, 0x2000),
            (0x2000, 0x3000),
            (0xFFFF, 0x1_0040),
            (0x10_0000, 0x10_0100),
            (0x10_0000, 0x20_0000),
            (0x10_0000, 0x410_0000),
            (0x1_0000_0000, 0x1_0001_0000),
            (0x5000, 0x5000),
            (0x2000_0000_0000, 0x2000_0000_0000u64 + (1u64 << 49)),
        ];
        let mut pairs = Vec::new();
        for (i, &w) in fixed_watches.iter().enumerate() {
            index.insert(w, i as u32);
            linear.entry(w).or_default().insert(i as u32);
            pairs.push((w, i as u32));
        }

        // Randomized multi-scale intervals across all size classes.
        let span_masks = [
            64u64,
            4 << 10,
            64 << 10,
            1 << 20,
            16 << 20,
            256 << 20,
            4u64 << 30,
        ];
        for slot in 100u32..500 {
            let base = (next() & 0xFFFF_FFFF_FFF0) + 0x1_0000;
            let mask = span_masks[(next() as usize) % span_masks.len()];
            let len = (next() % mask).max(1);
            let watch = (base, base.saturating_add(len));
            index.insert(watch, slot);
            linear.entry(watch).or_default().insert(slot);
            pairs.push((watch, slot));
        }

        // Remove ~25% of entries to verify take() cleanup parity.
        for (i, &(w, s)) in pairs.iter().enumerate() {
            if i % 4 == 0 {
                index.remove(w, s);
                if let Some(at) = linear.get_mut(&w) {
                    at.remove(&s);
                    if at.is_empty() {
                        linear.remove(&w);
                    }
                }
            }
        }

        let assert_parity = |changes: Vec<(u64, u64)>| {
            let joined_changes = joined(changes);
            let mut got = Vec::new();
            index.extend_matching(&joined_changes, &mut got);
            got.sort_unstable();
            got.dedup();

            let mut expected = Vec::new();
            for (watch, at) in &linear {
                if meets(&joined_changes, *watch) {
                    expected.extend(at.iter().copied());
                }
            }
            expected.sort_unstable();
            expected.dedup();
            assert_eq!(got, expected, "mismatch for changes {joined_changes:x?}");
        };

        assert_parity(vec![]);
        assert_parity(vec![(0x1FFF, 0x2000)]);
        assert_parity(vec![(0x2000, 0x2001)]);
        assert_parity(vec![(0x1000, 0x1001), (0x10_0080, 0x10_0090), (0x2000_0000_0010, 0x2000_0000_0020)]);
        assert_parity(vec![(0x0FF8, 0x10_0050)]);
        for _ in 0..80 {
            let n = ((next() as usize) % 6) + 1;
            let mut changes = Vec::with_capacity(n);
            for _ in 0..n {
                let p = if next() % 3 == 0 {
                    pairs[(next() as usize) % pairs.len()].0.0.saturating_sub(0x20)
                } else {
                    (next() & 0xFFFF_FFFF_FFF0) + 0x1_0000
                };
                let len = ((next() % (16 << 20)).max(1)) as u64;
                changes.push((p, p.saturating_add(len)));
            }
            assert_parity(changes);
        }
    }

    #[test]
    fn foreign_and_plane_pass_state_tracking_preserves_heaps_and_avoids_duplicate_restore() {
        let (host_list, log) = crate::host::pix_test_support::mock_host_list();
        let mut state = State::default();
        state.heaps = [0x1111, 0x2222];
        state.host_heaps = [0x1111, 0x2222];
        state.host_roots = [0xAAAA, 0xBBBB];
        state.host_pipeline = 0xCCCC;
        host_list.set_bound_view_heap(0x1111);

        // Graphics-only plane pass preserves bound heaps and compute root while
        // invalidating graphics root and pipeline.
        state.after_plane_pass_same_heap(&host_list);
        assert_eq!(state.host_heaps, [0x1111, 0x2222]);
        assert_eq!(state.host_roots, [0, 0xBBBB]);
        assert_eq!(state.host_pipeline, 0);

        // Foreign pass followed by title-heap sharpen keeps restored heaps intact
        // when restore_fixed_state runs once after the sequence.
        state.foreign_host_lost(&host_list);
        assert_eq!(state.host_heaps, [0, 0]);
        assert_eq!(state.host_roots, [0, 0]);
        assert_eq!(state.host_pipeline, 0);

        // Simulate sharpen re-binding title heaps and clobbering only compute root/PSO.
        state.host_heaps = state.heaps;
        state.host_compute_lost();
        state.restore_fixed_state(&host_list);
        assert_eq!(state.host_heaps, [0x1111, 0x2222]);
        assert_eq!(state.host_roots, [0, 0]);
        assert_eq!(state.host_pipeline, 0);
        log.assert_no_failures();
    }
}

fn map_hud_scissors_into(
    output: &mut Vec<RECT>,
    source: &[RECT],
    viewport: D3D12_VIEWPORT,
) {
    output.clear();
    output.extend(source.iter().map(|r| RECT {
        left: (viewport.TopLeftX + r.left as f32 * viewport.Width / 3840.0).floor() as i32,
        right: (viewport.TopLeftX + r.right as f32 * viewport.Width / 3840.0).ceil() as i32,
        top: (viewport.TopLeftY + r.top as f32 * viewport.Height / 2160.0).floor() as i32,
        bottom: (viewport.TopLeftY + r.bottom as f32 * viewport.Height / 2160.0).ceil() as i32,
    }));
}

#[cfg(test)]
mod hud_scissors_reuse_tests {
    use super::{map_hud_scissors_into, RECT};
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    #[test]
    fn reuses_capacity_and_clears_previous_scissors() {
        let source = [RECT { left: 10, top: 20, right: 30, bottom: 40 }];
        let viewport = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let mut output = Vec::new();

        map_hud_scissors_into(&mut output, &source, viewport);
        let capacity = output.capacity();
        assert_eq!(output.len(), 1);
        assert_eq!(
            (output[0].left, output[0].top, output[0].right, output[0].bottom),
            (5, 10, 15, 20)
        );

        map_hud_scissors_into(&mut output, &source, viewport);
        assert_eq!(output.capacity(), capacity);
        map_hud_scissors_into(&mut output, &[], viewport);
        assert!(output.is_empty());
        assert_eq!(output.capacity(), capacity);
    }
}

#[inline]
fn blend_eq(a: Option<[f32; 4]>, b: Option<[f32; 4]>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => [0, 1, 2, 3].into_iter().all(|i| x[i].to_bits() == y[i].to_bits()),
        (None, None) => true,
        _ => false,
    }
}

#[inline]
fn depth_bounds_eq(a: Option<[f32; 2]>, b: Option<[f32; 2]>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x[0].to_bits() == y[0].to_bits() && x[1].to_bits() == y[1].to_bits(),
        (None, None) => true,
        _ => false,
    }
}

#[inline]
fn vertex_view_eq(a: VertexView, b: VertexView) -> bool {
    a.address == b.address && a.size == b.size && a.stride == b.stride
}

#[inline]
fn index_view_eq(a: IndexView, b: IndexView) -> bool {
    a.address == b.address && a.size == b.size && a.format == b.format
}

#[cfg(test)]
mod picks_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use std::sync::Mutex;
    use super::{HeapPass, Picked, Picks};

    fn snap_sorted(picks: &mut Picks<u32>) -> Vec<(u32, u64, u64)> {
        let mut out: Vec<(u32, u64, u64)> =
            picks.published_spans().iter().map(|(s, from, to, _)| (**s, *from, *to)).collect();
        out.sort_unstable();
        out
    }

    fn expected_from_slots(picks: &Picks<u32>) -> Vec<(u32, u64, u64)> {
        let mut by_id: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
        for picked in picks.slots.values() {
            if let Some((shadow, from, to)) = &picked.copy {
                by_id
                    .entry(**shadow)
                    .and_modify(|(min_f, max_t)| {
                        *min_f = (*min_f).min(*from);
                        *max_t = (*max_t).max(*to);
                    })
                    .or_insert((*from, *to));
            }
        }
        by_id.into_iter().map(|(id, (f, t))| (id, f, t)).collect()
    }

    #[test]
    fn picks_cached_spans_skip_rebuild_on_unchanged_and_interior_updates() {
        let mut picks = Picks::<u32>::default();
        let a = Arc::new(1u32);
        let b = Arc::new(2u32);

        picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 500)), watch: (100, 500), entry: Some(10) }));
        picks.update(1, Some(Picked { copy: Some((a.clone(), 200, 400)), watch: (200, 400), entry: Some(11) }));
        picks.update(2, Some(Picked { copy: Some((b.clone(), 0, 64)), watch: (0, 64), entry: None }));

        let first = picks.published_spans();
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500), (2, 0, 64)]);

        // Identical update is a complete no-op and keeps the exact same Arc.
        picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 500)), watch: (100, 500), entry: Some(10) }));
        picks.update(99, None);
        let second = picks.published_spans();
        assert!(Arc::ptr_eq(&first, &second));

        // Interior range change inside [100, 500) does not invalidate the cached snapshot.
        picks.update(1, Some(Picked { copy: Some((a.clone(), 250, 350)), watch: (250, 350), entry: Some(11) }));
        let third = picks.published_spans();
        assert!(Arc::ptr_eq(&first, &third));
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));

        // Expanding the outer bound invalidates and updates the snapshot.
        picks.update(1, Some(Picked { copy: Some((a.clone(), 50, 600)), watch: (50, 600), entry: Some(11) }));
        let fourth = picks.published_spans();
        assert!(!Arc::ptr_eq(&first, &fourth));
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 50, 600), (2, 0, 64)]);

        // Removing the outer-bound slot shrinks the span back to slot 0's [100, 500).
        picks.update(1, None);
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500), (2, 0, 64)]);

        // Removing the last slot of copy `b` removes `b` from the snapshot.
        picks.update(2, None);
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500)]);
        assert_eq!(picks.views, 1);

        // Removing the last remaining slot yields an empty snapshot.
        picks.update(0, None);
        assert_eq!(snap_sorted(&mut picks), Vec::<(u32, u64, u64)>::new());
        assert_eq!(picks.views, 0);
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch.is_empty());
    }

    #[test]
    fn picks_cached_spans_match_recomputation_across_churn() {
        let mut picks = Picks::<u32>::default();
        let copies: Vec<Arc<u32>> = (0..8u32).map(Arc::new).collect();
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state >> 32
        };

        for _ in 0..2_000 {
            let slot = (next() % 64) as u32;
            let op = next() % 5;
            let now = if op == 0 {
                None
            } else if op == 1 {
                Some(Picked { copy: None, watch: (0x1000, 0x2000), entry: Some(slot % 16) })
            } else {
                let c = &copies[(next() % copies.len() as u64) as usize];
                let from = (next() % 16) * 64;
                let len = ((next() % 16) + 1) * 64;
                Some(Picked {
                    copy: Some((c.clone(), from, from + len)),
                    watch: (from, from + len),
                    entry: (next() % 2 == 0).then_some(slot % 16),
                })
            };
            picks.update(slot, now);
            assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        }
    }

    #[test]
    fn invalidating_spans_releases_the_cache_reference_but_preserves_active_readers() {
        let mut picks = Picks::<u32>::default();
        let copy = Arc::new(1);
        let weak = Arc::downgrade(&copy);
        picks.update(0, Some(Picked { copy: Some((copy, 10, 20)), watch: (10, 20), entry: None }));

        let reader = picks.published_spans();
        picks.update(0, None);
        assert_eq!(*reader[0].0, 1);
        drop(reader);
        assert_eq!(weak.strong_count(), 0, "the invalidated cache still owns the removed copy");
    }

    fn run_heap_pass(claimed: &AtomicU64, completed: &AtomicU64, lock: &Mutex<()>, frame: u64) -> bool {
        let Some(pass) = HeapPass::begin(claimed, completed, lock, frame) else {
            return false;
        };
        pass.finish();
        true
    }

    #[test]
    fn heap_pass_eight_thread_burst_admits_exactly_one_without_blocking_siblings() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;

        const THREADS: usize = 8;
        let claimed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let lock = Arc::new(Mutex::new(()));
        let start = Arc::new(Barrier::new(THREADS));
        let siblings_done = Arc::new(Barrier::new(THREADS));
        let winners = Arc::new(AtomicUsize::new(0));
        let skipped = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let claimed = Arc::clone(&claimed);
            let completed = Arc::clone(&completed);
            let lock = Arc::clone(&lock);
            let start = Arc::clone(&start);
            let siblings_done = Arc::clone(&siblings_done);
            let winners = Arc::clone(&winners);
            let skipped = Arc::clone(&skipped);
            handles.push(std::thread::spawn(move || {
                start.wait();
                if let Some(pass) = HeapPass::begin(&claimed, &completed, &lock, 7) {
                    winners.fetch_add(1, Ordering::Relaxed);
                    // Wait for all 7 losing siblings to return while `WHOLE_PASS`
                    // is still held; would deadlock if siblings blocked on `lock`.
                    siblings_done.wait();
                    pass.finish();
                } else {
                    skipped.fetch_add(1, Ordering::Relaxed);
                    siblings_done.wait();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(winners.load(Ordering::Relaxed), 1);
        assert_eq!(skipped.load(Ordering::Relaxed), THREADS - 1);
        assert_eq!(claimed.load(Ordering::Acquire), 8);
        assert_eq!(completed.load(Ordering::Acquire), 8);
    }

    #[test]
    fn heap_pass_frame_gate_rejects_out_of_order_and_duplicate_frames() {
        let claimed = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let frames = [0u64, 0, 11, 10, 11, 12];
        let admitted: Vec<bool> =
            frames.iter().map(|&f| run_heap_pass(&claimed, &completed, &lock, f)).collect();
        assert_eq!(admitted, vec![true, false, true, false, false, true]);
        assert_eq!(claimed.load(Ordering::Relaxed), 13);
        assert_eq!(completed.load(Ordering::Relaxed), 13);

        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 2));
        assert_eq!(claimed.load(Ordering::Acquire), u64::MAX - 1);
        assert_eq!(completed.load(Ordering::Acquire), u64::MAX - 1);
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 1));
        assert_eq!(claimed.load(Ordering::Acquire), u64::MAX);
        assert_eq!(completed.load(Ordering::Acquire), u64::MAX);
        assert!(!run_heap_pass(&claimed, &completed, &lock, u64::MAX));
        assert!(!run_heap_pass(&claimed, &completed, &lock, 0));
    }

    #[test]
    fn heap_pass_fast_path_and_gate_agree_at_saturation() {
        let claimed = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let fast_path = |frame: u64| claimed.load(Ordering::Acquire) >= frame.saturating_add(1);

        assert!(!fast_path(u64::MAX - 2));
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 2));
        assert!(fast_path(u64::MAX - 2));

        // Both recorders miss the fast path. By the time the earlier frame
        // tries to claim, the later frame has already claimed and finished.
        assert!(!fast_path(u64::MAX - 1));
        assert!(!fast_path(u64::MAX));
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX));
        assert!(!run_heap_pass(&claimed, &completed, &lock, u64::MAX - 1));

        assert!(fast_path(u64::MAX - 2));
        assert!(fast_path(u64::MAX - 1));
        assert!(fast_path(u64::MAX));
    }

    #[test]
    fn picks_gen_bumps_only_on_new_or_widened_span() {
        let mut picks = Picks::<u32>::default();
        let a = Arc::new(1u32);
        let b = Arc::new(2u32);
        assert_eq!(picks.generation, 0);

        picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 200)), watch: (100, 200), entry: None }));
        let g1 = picks.generation;
        assert_eq!(g1, 1);
        assert_eq!(picks.published_spans()[0].3, 1);

        // Same range on another slot: generation must NOT bump.
        picks.update(1, Some(Picked { copy: Some((a.clone(), 120, 180)), watch: (120, 180), entry: None }));
        assert_eq!(picks.generation, g1);

        // Widening `a` bumps generation and stamps `a`.
        picks.update(2, Some(Picked { copy: Some((a.clone(), 100, 300)), watch: (100, 300), entry: None }));
        assert_eq!(picks.generation, 2);
        assert_eq!(picks.published_spans()[0].3, 2);

        // Adding `b` bumps generation to 3 while `a` stays at 2.
        picks.update(3, Some(Picked { copy: Some((b.clone(), 400, 500)), watch: (400, 500), entry: None }));
        assert_eq!(picks.generation, 3);
        let spans = picks.published_spans();
        let ga = spans.iter().find(|s| *s.0 == 1).unwrap().3;
        let gb = spans.iter().find(|s| *s.0 == 2).unwrap().3;
        assert_eq!((ga, gb), (2, 3));
    }

    #[test]
    fn forget_heap_waits_for_running_resolve() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;
        use super::{HEAP_PICKS, HEAPS_PICKED, forget_heap_at, register_picked_heap};

        const FAKE_HOST: usize = 0xDEAD_BEEF_0001;
        const FAKE_HEAP: usize = 0xDEAD_BEEF_0002;
        register_picked_heap(FAKE_HOST, FAKE_HEAP);

        let entered = Arc::new(Barrier::new(2));
        let forget_done = Arc::new(AtomicBool::new(false));
        let entered_w = Arc::clone(&entered);
        let done_w = Arc::clone(&forget_done);

        // Simulate an in-flight resolve holding `HEAP_PICKS` after verifying
        // `FAKE_HOST` is registered in `HEAPS_PICKED`.
        let resolve_guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        assert!(HEAPS_PICKED.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(h, _)| h == FAKE_HOST));

        let t = std::thread::spawn(move || {
            entered_w.wait();
            forget_heap_at(FAKE_HOST);
            done_w.store(true, Ordering::Release);
        });
        entered.wait();
        // Wait until `forget_heap_at` has removed `FAKE_HOST` from `HEAPS_PICKED`
        // and is blocked on `HEAP_PICKS`.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while HEAPS_PICKED.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(h, _)| h == FAKE_HOST) {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(
            !forget_done.load(Ordering::Acquire),
            "forget_heap_at must block on HEAP_PICKS while resolve holds it"
        );
        drop(resolve_guard);
        t.join().unwrap();
        assert!(forget_done.load(Ordering::Acquire));
    }

    #[test]
    fn picked_same_and_unheard_check_slot_fields() {
        let a1 = Arc::new(1u32);
        let a2 = Arc::new(1u32);
        let base = Picked { copy: Some((a1.clone(), 100, 200)), watch: (0x1000, 0x2000), entry: Some(7) };
        let identical = Picked { copy: Some((a1.clone(), 100, 200)), watch: (0x1000, 0x2000), entry: Some(7) };
        let diff_entry = Picked { copy: Some((a1.clone(), 100, 200)), watch: (0x1000, 0x2000), entry: Some(8) };
        let diff_watch = Picked { copy: Some((a1.clone(), 100, 200)), watch: (0x1000, 0x3000), entry: Some(7) };
        let diff_arc = Picked { copy: Some((a2, 100, 200)), watch: (0x1000, 0x2000), entry: Some(7) };
        let diff_range = Picked { copy: Some((a1.clone(), 100, 256)), watch: (0x1000, 0x2000), entry: Some(7) };
        let no_copy = Picked { copy: None, watch: (0x1000, 0x2000), entry: Some(7) };

        assert!(base.same(&identical));
        assert!(!base.same(&diff_entry));
        assert!(!base.same(&diff_watch));
        assert!(!base.same(&diff_arc));
        assert!(!base.same(&diff_range));
        assert!(!base.same(&no_copy));

        let mut picks = Picks::<u32>::default();
        picks.update(3, Some(base));

        #[cfg(feature = "diagnostics")]
        {
            assert_eq!(Picks::unheard(picks.slots.get(&3), true, Some(&identical)), None);
            assert_eq!(Picks::unheard(picks.slots.get(&3), true, Some(&diff_arc)), Some(3));
            assert_eq!(Picks::unheard(picks.slots.get(&3), true, Some(&diff_range)), Some(4));
            assert_eq!(Picks::unheard(picks.slots.get(&3), true, Some(&no_copy)), Some(1));
            assert_eq!(Picks::unheard(picks.slots.get(&3), false, None), Some(0));
            assert_eq!(Picks::unheard(None, true, Some(&identical)), Some(2));
        }

        let snap = picks.published_spans();
        picks.update(3, Some(identical));
        assert!(Arc::ptr_eq(&snap, &picks.published_spans()));
        picks.update(3, Some(diff_entry));
        assert!(!picks.by_entry.contains(&(7, 3)));
        assert!(picks.by_entry.contains(&(8, 3)));
        let snap = picks.published_spans();
        picks.update(3, Some(diff_range));
        assert!(!Arc::ptr_eq(&snap, &picks.published_spans()));
    }

    #[ignore = "microbenchmark"]
    #[test]
    fn bench_published_spans_vs_rebuild() {
        const SLOTS: u32 = 80_000;
        const COPIES: usize = 6_400;
        const PASSES: usize = 100;
        const UNCHANGED_UPDATES: usize = 1_000;

        let copies: Vec<Arc<u32>> = (0..COPIES as u32).map(Arc::new).collect();
        let mut picks = Picks::<u32>::default();
        for slot in 0..SLOTS {
            let copy_idx = (slot as usize) % COPIES;
            let slot_in_copy = u64::from(slot / COPIES as u32);
            let from = slot_in_copy * 256;
            let to = from + 1024;
            let watch_base = (copy_idx as u64) * 0x1_0000;
            picks.update(
                slot,
                Some(Picked {
                    copy: Some((copies[copy_idx].clone(), from, to)),
                    watch: (watch_base, watch_base + 0x1_0000),
                    entry: Some(slot),
                }),
            );
        }
        let _ = picks.published_spans();

        let start_naive = std::time::Instant::now();
        for _ in 0..PASSES {
            let rebuilt: Vec<(Arc<u32>, u64, u64)> = picks
                .spans
                .values()
                .filter_map(|span| Some((span.shadow.clone(), *span.from.keys().next()?, *span.to.keys().next_back()?)))
                .collect();
            std::hint::black_box(&rebuilt);
        }
        let naive_spans_us = start_naive.elapsed().as_secs_f64() * 1e6 / PASSES as f64;

        let start_cached = std::time::Instant::now();
        for _ in 0..PASSES {
            let cached = picks.published_spans();
            std::hint::black_box(&cached);
        }
        let cached_spans_us = start_cached.elapsed().as_secs_f64() * 1e6 / PASSES as f64;

        let start_take_put = std::time::Instant::now();
        for _ in 0..PASSES {
            for slot in 0..UNCHANGED_UPDATES as u32 {
                let copy_idx = (slot as usize) % COPIES;
                let slot_in_copy = u64::from(slot / COPIES as u32);
                let from = slot_in_copy * 256;
                let to = from + 1024;
                let watch_base = (copy_idx as u64) * 0x1_0000;
                let took = picks.take(slot);
                std::hint::black_box(&took);
                picks.put(
                    slot,
                    Picked {
                        copy: Some((copies[copy_idx].clone(), from, to)),
                        watch: (watch_base, watch_base + 0x1_0000),
                        entry: Some(slot),
                    },
                );
            }
        }
        let take_put_us = start_take_put.elapsed().as_secs_f64() * 1e6 / PASSES as f64;

        let before_snap = picks.published_spans();
        let start_update_noop = std::time::Instant::now();
        for _ in 0..PASSES {
            for slot in 0..UNCHANGED_UPDATES as u32 {
                let copy_idx = (slot as usize) % COPIES;
                let slot_in_copy = u64::from(slot / COPIES as u32);
                let from = slot_in_copy * 256;
                let to = from + 1024;
                let watch_base = (copy_idx as u64) * 0x1_0000;
                picks.update(
                    slot,
                    Some(Picked {
                        copy: Some((copies[copy_idx].clone(), from, to)),
                        watch: (watch_base, watch_base + 0x1_0000),
                        entry: Some(slot),
                    }),
                );
            }
        }
        let update_noop_us = start_update_noop.elapsed().as_secs_f64() * 1e6 / PASSES as f64;
        assert!(Arc::ptr_eq(&before_snap, &picks.published_spans()));

        println!(
            "bench_published_spans_vs_rebuild (80k slots, 6.4k copies, {PASSES} passes): naive_spans={naive_spans_us:.2} us/pass, cached_spans={cached_spans_us:.2} us/pass, take_put_1k={take_put_us:.2} us/pass, update_noop_1k={update_noop_us:.2} us/pass"
        );
    }
}

#[cfg(test)]
mod table_word_tests {
    use super::{
        PACKED_SHIFT_MASK, PACKED_SLOT_MASK, has_packed_shift, pack_shift_into_word, strip_table_word_shift,
        strip_table_words_shifts, table_word_slot,
    };

    #[test]
    fn pack_table_word_packs_raw_shifts_and_preserves_heap_words() {
        let slot = 0x000A_BCDE;

        // Raw buffer view shifts {0, 4, 8, 12} pack into bits 28..29.
        assert_eq!(pack_shift_into_word(slot, 0), slot);
        assert_eq!(pack_shift_into_word(slot, 4), slot | (1 << 28));
        assert_eq!(pack_shift_into_word(slot, 8), slot | (2 << 28));
        assert_eq!(pack_shift_into_word(slot, 12), slot | (3 << 28));

        for shift in [0u32, 4, 8, 12] {
            let packed = pack_shift_into_word(slot, shift);
            assert_eq!(packed & larp_shader::emit::BYTES_IN_HEAP, 0);
            assert_eq!(packed & (1 << 30), 0);
            assert_eq!(table_word_slot(packed), slot);
            assert_eq!(((packed & PACKED_SHIFT_MASK) >> 28) << 2, shift);
            // Idempotent when re-packed with the same shift.
            assert_eq!(pack_shift_into_word(packed, shift), packed);
        }

        // Never pack RTAS SHIFT_STRUCTURE (0x80), shifts > 12, or unaligned shifts.
        for shift in [1u32, 2, 3, 5, 6, 7, 9, 10, 11, 13, 16, 20, larp_shader::emit::SHIFT_STRUCTURE, 255, 260] {
            let packed = pack_shift_into_word(slot, shift);
            assert_eq!(packed, slot, "unexpected shift bits packed for shift {shift}");
            assert_eq!(packed & PACKED_SHIFT_MASK, 0);
            assert_eq!(table_word_slot(packed), slot);
        }

        // BYTES_IN_HEAP / CONSTANTS_IN_HEAP words must NEVER be altered, even when bits 28..29 are set in units.
        let heap_word = larp_shader::emit::BYTES_IN_HEAP | 0x3234_5678;
        assert_eq!(pack_shift_into_word(heap_word, 0), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 4), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 8), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 12), heap_word);
        assert_eq!(strip_table_word_shift(heap_word), heap_word);

        // Replacement-shader stripping clears bits 28..29 on slots only, leaving BYTES_IN_HEAP intact.
        let mut table = vec![
            pack_shift_into_word(123, 0),
            pack_shift_into_word(456, 4),
            pack_shift_into_word(789, 8),
            pack_shift_into_word(999_999, 12),
            heap_word,
        ];
        assert!(has_packed_shift(&table));
        strip_table_words_shifts(&mut table);
        assert!(!has_packed_shift(&table));
        assert_eq!(table, vec![123, 456, 789, 999_999, heap_word]);
        assert_eq!(table[3] & PACKED_SLOT_MASK, 999_999);

        // A table containing only shift-0 slots and BYTES_IN_HEAP words reports no packed shifts.
        assert!(!has_packed_shift(&[0, 123, 999_999, heap_word]));
    }
}

#[cfg(test)]
mod state_dedup_tests {
    use super::*;

    #[test]
    fn bit_exact_fixed_state_comparisons() {
        let vp1 = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let mut vp_neg_zero = vp1;
        vp_neg_zero.MinDepth = -0.0;
        assert!(viewports_eq(&[vp1], &[vp1]));
        assert!(!viewports_eq(&[vp1], &[vp_neg_zero]));

        let mut vp_nan = vp1;
        vp_nan.Width = f32::NAN;
        assert!(viewports_eq(&[vp_nan], &[vp_nan]));
        assert!(!viewports_eq(&[vp1], &[vp_nan]));

        assert!(blend_eq(Some([1.0, 0.5, 0.0, 1.0]), Some([1.0, 0.5, 0.0, 1.0])));
        assert!(!blend_eq(Some([1.0, 0.5, 0.0, 1.0]), Some([1.0, 0.5, -0.0, 1.0])));
        assert!(!blend_eq(Some([1.0; 4]), None));

        assert!(depth_bounds_eq(Some([0.0, 1.0]), Some([0.0, 1.0])));
        assert!(!depth_bounds_eq(Some([-0.0, 1.0]), Some([0.0, 1.0])));

        let v = VertexView { address: 0x1000, size: 64, stride: 16 };
        assert!(vertex_view_eq(v, v));
        assert!(!vertex_view_eq(v, VertexView { stride: 32, ..v }));

        let i = IndexView { address: 0x2000, size: 128, format: 57 };
        assert!(index_view_eq(i, i));
        assert!(!index_view_eq(i, IndexView { format: 42, ..i }));
    }
}
