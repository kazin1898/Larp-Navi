//! Runtime buffers and indirect-dispatch preparation for compute-emulated mesh
//! shaders (`larp_shader::emit::MeshEmu`).
//!
//! Each emulated mesh draw runs two passes on the same command list:
//! 1. The translated mesh compute shader (`cs_6_6`) writes packed primitive
//!    indices, vertex attributes, and primitive attributes into `slot.output`.
//! 2. A generated unpack vertex shader (`vs_6_6`) paired with the title's pixel
//!    shader (`ps_6_6`) reads `slot.output` as a raw SRV and rasterizes the
//!    triangles via `DrawInstanced` (or `ExecuteIndirect` for indirect mesh
//!    dispatches).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Lightweight per-interval counters for `LARP_LOG=info` profiling.
pub(crate) static STAT_DIRECT_BATCH: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_DIRECT_IMM: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_INDIRECT_BATCH: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_INDIRECT_IMM: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_SHADOW_SKIP: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FLUSHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FLUSH_ITEMS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FLUSH_COLLISION: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FLUSH_COLLISION_ARENA: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FLUSH_COLLISION_JUMBO: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FLUSH_COLLISION_REG: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_DIRECT_GROUPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_DIRECT_VERTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_DIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_INDIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_COMPACTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_ARENA: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_IND_NO_PIPE: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_IND_CAP_SKIP: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_P3_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_P3_PSO_SWITCH: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_P3_ROOT_SWITCH: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_P3_CLASS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static LAST_CLIP_RB_EPOCH: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static LAST_CLIP_SEEN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
static CLIP_WARNED: AtomicBool = AtomicBool::new(false);

/// Logs per-frame mesh emulation breakdown alongside `host.rs`'s 5s FPS summary.
pub(crate) fn report(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let db = STAT_DIRECT_BATCH.swap(0, Ordering::Relaxed);
    let di = STAT_DIRECT_IMM.swap(0, Ordering::Relaxed);
    let ib = STAT_INDIRECT_BATCH.swap(0, Ordering::Relaxed);
    let ii = STAT_INDIRECT_IMM.swap(0, Ordering::Relaxed);
    let sk = STAT_SHADOW_SKIP.swap(0, Ordering::Relaxed);
    let fl = STAT_FLUSHES.swap(0, Ordering::Relaxed);
    let fi = STAT_FLUSH_ITEMS.swap(0, Ordering::Relaxed);
    let fc = STAT_FLUSH_COLLISION.swap(0, Ordering::Relaxed);
    let fc_arena = STAT_FLUSH_COLLISION_ARENA.swap(0, Ordering::Relaxed);
    let fc_jumbo = STAT_FLUSH_COLLISION_JUMBO.swap(0, Ordering::Relaxed);
    let fc_reg = STAT_FLUSH_COLLISION_REG.swap(0, Ordering::Relaxed);
    let dg = STAT_DIRECT_GROUPS.swap(0, Ordering::Relaxed);
    let dv = STAT_DIRECT_VERTS.swap(0, Ordering::Relaxed);
    let fd = STAT_FAST_DIRECT.swap(0, Ordering::Relaxed);
    let fi_fast = STAT_FAST_INDIRECT.swap(0, Ordering::Relaxed);
    let fcomp = STAT_FAST_COMPACTED.swap(0, Ordering::Relaxed);
    let farena = STAT_FAST_ARENA.swap(0, Ordering::Relaxed);
    let fi_nopipe = STAT_FAST_IND_NO_PIPE.swap(0, Ordering::Relaxed);
    let fi_capskip = STAT_FAST_IND_CAP_SKIP.swap(0, Ordering::Relaxed);
    if db + di + ib + ii + sk + fl == 0 {
        return;
    }
    let avg_batch = if fl > 0 { fi as f64 / fl as f64 } else { 0.0 };
    tracing::info!(
        "mesh_emu/frame: direct={:.0} (batch {:.0}, imm {:.0}), indirect={:.0} (batch {:.0}, imm {:.0}), flushes={:.0} (avg_batch={:.1}, ring_full={:.0} [arena {:.0}, jumbo {:.0}, reg {:.0}]), shadow_skip={:.0}, direct_groups={:.0}, direct_Mverts={:.2}, fast_direct={:.0}, fast_indirect={:.0} (compacted {:.0}, arena {:.0}, nopipe {:.0}, capskip {:.0})",
        (db + di) as f64 / frames,
        db as f64 / frames,
        di as f64 / frames,
        (ib + ii) as f64 / frames,
        ib as f64 / frames,
        ii as f64 / frames,
        fl as f64 / frames,
        avg_batch,
        fc as f64 / frames,
        fc_arena as f64 / frames,
        fc_jumbo as f64 / frames,
        fc_reg as f64 / frames,
        sk as f64 / frames,
        dg as f64 / frames,
        (dv as f64 / frames) / 1_000_000.0,
        fd as f64 / frames,
        fi_fast as f64 / frames,
        fcomp as f64 / frames,
        farena as f64 / frames,
        fi_nopipe as f64 / frames,
        fi_capskip as f64 / frames,
    );
    let p3_draws = STAT_P3_DRAWS.swap(0, Ordering::Relaxed);
    let p3_pso = STAT_P3_PSO_SWITCH.swap(0, Ordering::Relaxed);
    let p3_root = STAT_P3_ROOT_SWITCH.swap(0, Ordering::Relaxed);
    let p3_c0 = STAT_P3_CLASS[0].swap(0, Ordering::Relaxed);
    let p3_c1 = STAT_P3_CLASS[1].swap(0, Ordering::Relaxed);
    let p3_c2 = STAT_P3_CLASS[2].swap(0, Ordering::Relaxed);
    let p3_c3 = STAT_P3_CLASS[3].swap(0, Ordering::Relaxed);
    let p3_c4 = STAT_P3_CLASS[4].swap(0, Ordering::Relaxed);
    if p3_draws > 0 {
        tracing::info!(
            "mesh_emu phase3/frame: draws={:.0} (pso_sw={:.0}, root_sw={:.0}) classes=[other {:.0}, depth_only {:.0}, opaque_eq {:.0}, opaque_dw {:.0}, opaque_other {:.0}]",
            p3_draws as f64 / frames,
            p3_pso as f64 / frames,
            p3_root as f64 / frames,
            p3_c0 as f64 / frames,
            p3_c1 as f64 / frames,
            p3_c2 as f64 / frames,
            p3_c3 as f64 / frames,
            p3_c4 as f64 / frames,
        );
    }
    // C2: Lagged non-stalling readback of arena overflow & group_cap counters.
    if let Some(bufs) = buffers()
        && let Some(rb) = bufs.arena_clip_rb.as_ref()
    {
        let mut lost_groups = 0u64;
        let mut hit_draws = 0u64;
        let mut cap_lost = 0u64;
        for bank in 0..2 {
            // SAFETY: `rb` is a persistently mapped 64-byte readback buffer (8 u32s).
            let (g, d, c) = unsafe {
                let base = rb.ptr.add(bank * 4);
                (
                    std::ptr::read_volatile(base.add(1)),
                    std::ptr::read_volatile(base.add(2)),
                    std::ptr::read_volatile(base.add(3)),
                )
            };
            let idx = bank * 3;
            let pg = LAST_CLIP_SEEN[idx].swap(g, Ordering::Relaxed);
            let pd = LAST_CLIP_SEEN[idx + 1].swap(d, Ordering::Relaxed);
            let pc = LAST_CLIP_SEEN[idx + 2].swap(c, Ordering::Relaxed);
            lost_groups += u64::from(g.wrapping_sub(pg));
            hit_draws += u64::from(d.wrapping_sub(pd));
            cap_lost += u64::from(c.wrapping_sub(pc));
        }
        if lost_groups + hit_draws + cap_lost > 0 {
            if !CLIP_WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    arena_lost_groups = lost_groups,
                    arena_hit_draws = hit_draws,
                    cap_lost_groups = cap_lost,
                    "mesh_emu clip: FIRST arena/cap overflow detected (consider LARP_MESH_ARENA_BATCH_LIMIT=256)"
                );
            } else {
                tracing::info!(
                    "mesh_emu clip: arena lost {} groups in {} draws, cap lost {} groups",
                    lost_groups,
                    hit_draws,
                    cap_lost,
                );
            }
        }
    }
}

/// Persistently mapped 64-byte readback buffer for non-stalling lagged C2 arena
/// overflow counters (`[bank0: cursor, lost_groups, hit_draws, cap_lost; bank1: ...]`).
pub(crate) struct MappedReadback {
    pub(crate) buf: ID3D12Resource,
    pub(crate) ptr: *const u32,
}

// SAFETY: GPU writes via `CopyBufferRegion`, CPU performs volatile reads of aligned `u32` words.
unsafe impl Send for MappedReadback {}
unsafe impl Sync for MappedReadback {}

/// Copies `fast_hdr[bank]` tail counters (`ARENA_CURSOR_OFFSET..+16`) to the
/// lagged readback buffer at most once per present epoch per bank, preserving
/// `INDIRECT_ARGUMENT` state so subsequent release barriers stay exact.
pub(crate) fn record_arena_clip_readback(
    list: &crate::host::HostList,
    bufs: &Buffers,
    arena_hdr_mask: u8,
) {
    let (Some(hdrs), Some(rb)) = (bufs.fast_hdr.as_ref(), bufs.arena_clip_rb.as_ref()) else {
        return;
    };
    let epoch = crate::queue::presented();
    let mut banks = [false; 2];
    let mut any = false;
    for bank in 0..2 {
        if (arena_hdr_mask & (1u8 << bank)) != 0
            && LAST_CLIP_RB_EPOCH[bank].load(Ordering::Relaxed) != epoch
            && LAST_CLIP_RB_EPOCH[bank].swap(epoch, Ordering::Relaxed) != epoch
        {
            banks[bank] = true;
            any = true;
        }
    }
    if !any {
        return;
    }
    let l = &list.list;
    // SAFETY: `hdrs[bank]` is in `INDIRECT_ARGUMENT` on entry to `mesh_emu_common`
    // and is transitioned cleanly back to `INDIRECT_ARGUMENT` before returning.
    unsafe {
        for bank in 0..2 {
            if !banks[bank] {
                continue;
            }
            transition(
                l,
                &hdrs[bank],
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            l.CopyBufferRegion(&rb.buf, (bank as u64) * 16, &hdrs[bank], ARENA_CURSOR_OFFSET, 16);
            transition(
                l,
                &hdrs[bank],
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            );
        }
    }
}

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{Host, host};

/// Maximum number of output buffer slots in the ring (backed by `u128` bitmasks).
pub(crate) const RING: usize = 128;

/// Maximum compacted `indices_only` fast mesh draws queued in a single arena batch
/// (10-bit draw index `0..1023`: low 9 bits in `packed[8:0]`, bit 9 in `args_offset[0]`).
pub(crate) const ARENA_MAX_DRAWS: usize = 1024;

/// Maximum total items (arena + legacy slots) in a single `flush_batch` call.
pub(crate) const MAX_BATCH_ITEMS: usize = ARENA_MAX_DRAWS + RING;

/// Stack capacity for batched D3D12 buffer barriers in `flush_batch` and list close.
pub(crate) const BARRIER_CAP: usize = RING * 4 + 16;

/// Byte stride of each draw's `D3D12_DRAW_INDEXED_ARGUMENTS` header in `fast_hdr`.
pub(crate) const ARENA_HDR_STRIDE: u64 = 32;

/// Byte offset of the 32-bit atomic linear index allocator cursor inside `fast_hdr`.
pub(crate) const ARENA_CURSOR_OFFSET: u64 = (ARENA_MAX_DRAWS as u64) * ARENA_HDR_STRIDE;

/// Total byte size of each `fast_hdr` bank (`512 * 32 + 64` bytes).
pub(crate) const ARENA_HDR_BYTES: u64 = ARENA_CURSOR_OFFSET + 64;

/// Byte stride of each draw's `D3D12_DISPATCH_ARGUMENTS` in `arena_dispatch`.
pub(crate) const ARENA_DISPATCH_STRIDE: u64 = 16;

/// Total byte size of each `arena_dispatch` bank (`512 * 16` bytes).
pub(crate) const ARENA_DISPATCH_BYTES: u64 = (ARENA_MAX_DRAWS as u64) * ARENA_DISPATCH_STRIDE;

/// Fallback large static `fast_ib_pool` slots retained alongside the double-buffered
/// arena for rare multi-indirect `indices_only` fast draws (both compacted and
/// order-preserving single-indirect/direct `indices_only` draws run in `fast_arena`).
const ARENA_FALLBACK_SMALL_SLOTS: usize = 0;
const ARENA_FALLBACK_LARGE_SLOTS: usize = 1;
const ARENA_MIN_BANK_BYTES: u64 = 16 << 20;
// 36 MiB per bank (9.44M indices) + `ARENA_MIN_REGULAR_SLOTS = 2` keeps ALL
// 19 jumbo slots (zero jumbo ring_full!) on 8 GB 4/4/40 while expanding arena
// headroom (+12.5% bank + 75% direct cap) at zero extra VRAM.
const ARENA_TARGET_BANK_BYTES: u64 = 36 << 20;
const ARENA_AUTO_MAX_BANK_BYTES: u64 = 64 << 20;
const ARENA_MAX_BANK_BYTES: u64 = 128 << 20;
const ARENA_MIN_REGULAR_SLOTS: usize = 2;
const ARENA_MAX_REGULAR_SLOTS: usize = 40;
const ARENA_MAX_JUMBO_SLOTS: usize = 32;

/// Dedicated small fast-only slot tier inside `fast_ib_pool` for direct draws
/// (avg ~7.7 groups = 12 KiB; 256 KiB holds up to 170 groups of 128 prims while
/// costing only 6 MiB total, leaving maximum 4 MiB slots for indirect draws).
const FAST_SMALL_SLOTS: usize = 24;
const FAST_SMALL_BYTES: u64 = 256 << 10;

/// Fallback per-slot sizes for the intermediate vertex/primitive output buffer.
const OUTPUT_FALLBACK_SIZES: &[u64] = &[8 << 20, 4 << 20, 2 << 20];

/// Maximum number of mesh groups tracked in `slot_map` per indirect batch.
pub(crate) const MAX_GROUP_CAP: u32 = 4096;

/// Byte offset of `D3D12_DISPATCH_ARGUMENTS` inside `Slot::indirect`.
pub(crate) const INDIRECT_DISPATCH_OFFSET: u64 = 0;

/// Byte offset of `D3D12_DRAW_ARGUMENTS` inside `Slot::indirect`.
pub(crate) const INDIRECT_DRAW_OFFSET: u64 = 16;

/// Byte offset of `D3D12_DISPATCH_ARGUMENTS` for `COMPACT` inside `Slot::indirect`.
pub(crate) const INDIRECT_COMPACT_DISPATCH_OFFSET: u64 = 32;

/// Byte offset of compacted `u32` vertex IDs inside `Slot::compact` (bytes `0..20`
/// hold `D3D12_DRAW_INDEXED_ARGUMENTS`, byte `20` holds `total_prims`).
pub(crate) const COMPACT_IB_OFFSET: u64 = 32;

/// Combined read-only state for `Slot::compact` during Phase 3 (`IASetIndexBuffer` + `ExecuteIndirect`).
pub(crate) const COMPACT_READ_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_INDEX_BUFFER.0 | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0,
);

/// Fallback per-slot sizes for the compacted index buffer (`Slot::compact`).
const COMPACT_FALLBACK_SIZES: &[u64] = &[2 << 20, 1 << 20, 512 << 10];

/// Per-slot index buffer size when `LARP_MESH_FAST=1` is enabled: `6 MiB + 64 KiB`
/// holds `4096 * 128 * 12` bytes plus the 32-byte `D3D12_DRAW_INDEXED_ARGUMENTS`
/// compaction header, matching `MAX_GROUP_CAP` for all `<= 128`-primitive meshlets.
const FAST_COMPACT_BYTES: u64 = (6 << 20) + (64 << 10);

/// Number of dedicated large-output slots appended to the ring for heavy
/// slow-path mesh shaders (e.g. terrain tessellation `795eb95b` at 25,088 B/group).
const JUMBO_SLOTS: usize = 4;

/// Default output buffer size for each jumbo slow-path slot (`12 MiB` holds
/// 501 groups of `795eb95b`, eliminating terrain holes without raising the
/// regular ring's `output_bytes` or kicking `mesh_fast` draws into `capskip`).
const DEFAULT_JUMBO_OUTPUT_BYTES: u64 = 12 << 20;

/// Minimum regular-slot group capacity before a slow-path mesh draw is routed
/// to a dedicated jumbo slot (`256` on a 4 MiB regular slot targets only ultra-wide
/// `> 16 KiB/group` shaders like `795eb95b` at 25,088 B/group, keeping ordinary
/// slow draws on the regular ring so `avg_batch` stays full).
const JUMBO_MIN_GROUPS: u32 = 256;

/// Minimum regular ring slots preserved when trading slots for VRAM-neutral jumbo slots
/// (`28 + JUMBO_SLOTS == 32`, keeping `slot_count() >= 32`).
const MIN_REGULAR_WITH_JUMBO: usize = 28;

/// Minimum full-output regular slots preserved when splitting the regular pool
/// into full-output slots (slow-path + non-`indices_only` fast draws) and
/// compact-only fast slots (`indices_only` fast draws, 0 B `output`).
const MIN_FULL_SLOTS_SPLIT: usize = 8;

fn split_pool_enabled_for(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub(crate) fn split_pool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| split_pool_enabled_for(std::env::var("LARP_MESH_SPLIT_POOL").ok().as_deref()))
}

fn fast_compact_enabled_for(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether opaque `indices_only` fast mesh pipelines compact live non-degenerate
/// triangles directly inside the mesh compute shader via wave atomics
/// (`LARP_MESH_FAST_COMPACT`, default on; `"0"` disables).
pub(crate) fn fast_compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| fast_compact_enabled_for(std::env::var("LARP_MESH_FAST_COMPACT").ok().as_deref()))
}

fn arena_enabled_for(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether compacted `indices_only` fast mesh draws use a double-buffered GPU-allocated
/// linear index arena (`LARP_MESH_ARENA`, default on when `fast_compact` + `split_pool`
/// are active; `"0"` falls back to the static per-slot `fast_ib_pool`).
pub(crate) fn arena_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| arena_enabled_for(std::env::var("LARP_MESH_ARENA").ok().as_deref()))
}

pub(crate) fn arena_batch_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("LARP_MESH_ARENA_BATCH_LIMIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| (1..=ARENA_MAX_DRAWS).contains(&v))
            .unwrap_or(ARENA_MAX_DRAWS)
    })
}

fn arena_bank_size_for(value: Option<&str>) -> Option<u64> {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (16..=128).contains(&mb))
        .map(|mb| (mb << 20) & !((4 << 20) - 1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArenaPoolPlan {
    regular_slots: usize,
    jumbo_slots: usize,
    arena_bank_bytes: u64,
    fb_large_slots: usize,
    fb_small_slots: usize,
}

/// Rebalances the VRAM-neutral pool when `LARP_MESH_ARENA` is active:
/// `fast_arena` only needs `2 × 32 MiB` (8.39M indices = 2.80M compacted triangles
/// per 512-draw batch) instead of hoarding `2 × 96 MiB`, and regular slow-path slots
/// only need `64 KiB` for `compact` when `!compact_on`. The freed ~128+ MiB goes
/// straight into expanding `jumbo_slots` (4 -> 12..24) and `regular_slots` (8 -> 12..40),
/// cutting slow-path ring wrap flushes by 3–4× at zero extra VRAM.
#[allow(clippy::too_many_arguments)]
fn arena_pool_plan(
    total_budget: u64,
    output_bytes: u64,
    regular_compact_size: u64,
    compact_size: u64,
    jumbo_bytes: u64,
    jumbo_compact_size: u64,
    has_jumbo: bool,
    custom_bank_bytes: Option<u64>,
    enabled: bool,
) -> Option<ArenaPoolPlan> {
    if !enabled || output_bytes == 0 || compact_size == 0 {
        return None;
    }
    let fb_small = if compact_size >= (2 << 20) { ARENA_FALLBACK_SMALL_SLOTS } else { 0 };
    let fb_large = ARENA_FALLBACK_LARGE_SLOTS;
    let fb_slots = fb_small + fb_large;
    let fb_bytes = FAST_SMALL_BYTES
        .saturating_mul(fb_small as u64)
        .saturating_add(compact_size.saturating_mul(fb_large as u64));
    let per_regular = mesh_pool_bytes(output_bytes, regular_compact_size, 1);
    let per_jumbo = if has_jumbo {
        mesh_pool_bytes(jumbo_bytes, jumbo_compact_size, 1)
    } else {
        0
    };
    if per_regular == 0 {
        return None;
    }
    let min_regular = ARENA_MIN_REGULAR_SLOTS;
    let min_jumbo = if has_jumbo { JUMBO_SLOTS } else { 0 };
    let min_slots_bytes = per_regular
        .saturating_mul(min_regular as u64)
        .saturating_add(per_jumbo.saturating_mul(min_jumbo as u64));
    let min_needed = fb_bytes
        .saturating_add(ARENA_MIN_BANK_BYTES * 2)
        .saturating_add(min_slots_bytes);
    if total_budget < min_needed || min_regular + min_jumbo + fb_slots > RING {
        return None;
    }
    let target_bank = custom_bank_bytes
        .unwrap_or(ARENA_TARGET_BANK_BYTES)
        .clamp(ARENA_MIN_BANK_BYTES, ARENA_MAX_BANK_BYTES);
    let max_bank_fit = ((total_budget - fb_bytes - min_slots_bytes) / 2) & !((4 << 20) - 1);
    let mut bank_bytes = target_bank.min(max_bank_fit);
    if bank_bytes < ARENA_MIN_BANK_BYTES {
        return None;
    }
    let mut rem = total_budget - fb_bytes - bank_bytes * 2;
    let mut regular_slots = min_regular;
    rem = rem.saturating_sub(per_regular.saturating_mul(regular_slots as u64));
    let mut jumbo_slots = if has_jumbo && per_jumbo > 0 {
        let cap = ARENA_MAX_JUMBO_SLOTS.min(RING.saturating_sub(regular_slots + fb_slots));
        let fit = (rem / per_jumbo) as usize;
        let j = fit.min(cap).max(min_jumbo);
        rem = rem.saturating_sub(per_jumbo.saturating_mul(j as u64));
        j
    } else {
        0
    };
    let max_extra_reg = ARENA_MAX_REGULAR_SLOTS
        .saturating_sub(regular_slots)
        .min(RING.saturating_sub(regular_slots + jumbo_slots + fb_slots));
    let extra_reg = ((rem / per_regular) as usize).min(max_extra_reg);
    regular_slots += extra_reg;
    rem = rem.saturating_sub(per_regular.saturating_mul(extra_reg as u64));
    if custom_bank_bytes.is_none() && bank_bytes < ARENA_AUTO_MAX_BANK_BYTES && rem >= (8 << 20) {
        let extra_bank = ((rem / 2) & !((4 << 20) - 1)).min(ARENA_AUTO_MAX_BANK_BYTES - bank_bytes);
        bank_bytes += extra_bank;
    }
    // Keep invariant consistent even if `jumbo_slots` was capped.
    if !has_jumbo {
        jumbo_slots = 0;
    }
    Some(ArenaPoolPlan {
        regular_slots,
        jumbo_slots,
        arena_bank_bytes: bank_bytes,
        fb_large_slots: fb_large,
        fb_small_slots: fb_small,
    })
}

/// Plans the double-buffered linear arena bank size (in bytes) and fallback static
/// `fast_ib_pool` slot counts within the exact `fast_budget` VRAM budget of the
/// static split pool (`0` bank bytes when disabled or budget is too small).
fn arena_plan(
    fast_budget: u64,
    compact_size: u64,
    max_fast_slots: usize,
    enabled: bool,
) -> (u64, usize, usize) {
    if !enabled || fast_budget < ARENA_MIN_BANK_BYTES * 2 || compact_size == 0 {
        return (0, 0, 0);
    }
    let want_small = if compact_size >= (2 << 20) {
        ARENA_FALLBACK_SMALL_SLOTS.min(max_fast_slots)
    } else {
        0
    };
    let want_large = ARENA_FALLBACK_LARGE_SLOTS.min(max_fast_slots.saturating_sub(want_small));
    let fallback_bytes = FAST_SMALL_BYTES
        .saturating_mul(want_small as u64)
        .saturating_add(compact_size.saturating_mul(want_large as u64));
    let (fb_small, fb_large, rem) = if fast_budget >= fallback_bytes + ARENA_MIN_BANK_BYTES * 2 {
        (want_small, want_large, fast_budget - fallback_bytes)
    } else {
        (0, 0, fast_budget)
    };
    let bank_bytes = ((rem / 2) & !((4 << 20) - 1)).min(ARENA_MAX_BANK_BYTES);
    if bank_bytes < ARENA_MIN_BANK_BYTES {
        return (0, 0, 0);
    }
    (bank_bytes, fb_large, fb_small)
}

/// Trades unused `output` buffers on `indices_only` fast draws for a 2-tier
/// fast-only pool (`fast_small` 512 KiB slots for direct draws + `fast_large`
/// full-size slots for indirect draws) within the exact same VRAM budget
/// (`<= RING` total slots, each tier `<= 64` for single-mask header init).
/// Returns `(full_regular_slots, fast_large_slots, fast_small_slots)`.
fn split_pool_counts(
    baseline_regular: usize,
    jumbo_slots: usize,
    output_bytes: u64,
    compact_size: u64,
    enabled: bool,
) -> (usize, usize, usize) {
    if !enabled
        || baseline_regular <= MIN_FULL_SLOTS_SPLIT
        || output_bytes == 0
        || compact_size == 0
    {
        return (baseline_regular, 0, 0);
    }
    let full = MIN_FULL_SLOTS_SPLIT;
    let max_fast_total = RING.saturating_sub(full.saturating_add(jumbo_slots));
    let baseline_bytes = mesh_pool_bytes(output_bytes, compact_size, baseline_regular);
    let full_bytes = mesh_pool_bytes(output_bytes, compact_size, full);
    let per_large = mesh_pool_bytes(0, compact_size, 1);
    if per_large == 0 || baseline_bytes <= full_bytes {
        return (baseline_regular, 0, 0);
    }
    let budget = baseline_bytes - full_bytes;
    let small = if compact_size >= (2 << 20) && max_fast_total > 32 {
        let small_target = FAST_SMALL_SLOTS.min(max_fast_total.saturating_sub(32));
        let max_small_by_budget = (budget / FAST_SMALL_BYTES) as usize;
        small_target.min(max_small_by_budget)
    } else {
        0
    };
    let rem_budget = budget.saturating_sub(FAST_SMALL_BYTES.saturating_mul(small as u64));
    let max_large = max_fast_total.saturating_sub(small).min(64);
    let large = ((rem_budget / per_large) as usize).min(max_large);
    if large + small > baseline_regular && large >= 16 {
        (full, large, small)
    } else {
        (baseline_regular, 0, 0)
    }
}

fn regular_slots_for_jumbo(
    preferred_ring: usize,
    output_bytes: u64,
    compact_size: u64,
    jumbo_bytes: u64,
    jumbo_compact_size: u64,
) -> usize {
    if jumbo_bytes <= output_bytes {
        return preferred_ring.min(RING);
    }
    let max_regular = RING.saturating_sub(JUMBO_SLOTS);
    let per_regular = mesh_pool_bytes(output_bytes, compact_size, 1);
    let jumbo_cost = mesh_pool_bytes(jumbo_bytes, jumbo_compact_size, JUMBO_SLOTS);
    let trade = if per_regular == 0 { 0 } else { jumbo_cost.div_ceil(per_regular) as usize };
    preferred_ring
        .saturating_sub(trade)
        .max(MIN_REGULAR_WITH_JUMBO.min(preferred_ring))
        .min(max_regular)
}

fn mesh_jumbo_size_for(value: Option<&str>) -> Option<u64> {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => Some(DEFAULT_JUMBO_OUTPUT_BYTES),
        Some(v) if v.is_empty() => Some(DEFAULT_JUMBO_OUTPUT_BYTES),
        Some(v) if v == "0" || v == "off" || v == "false" => None,
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|&mb| (8..=64).contains(&mb))
            .map(|mb| mb << 20)
            .or(Some(DEFAULT_JUMBO_OUTPUT_BYTES)),
    }
}

fn mesh_compact_size_for(value: Option<&str>) -> Option<u64> {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..=16).contains(&mb))
        .map(|mb| mb << 20)
}

fn preferred_compact_size(output_size: u64, compact: bool, fast: bool) -> u64 {
    if !compact && !fast {
        64 << 10
    } else if fast && output_size >= (4 << 20) {
        FAST_COMPACT_BYTES
    } else if output_size >= (8 << 20) {
        COMPACT_FALLBACK_SIZES[0]
    } else if output_size >= (4 << 20) {
        COMPACT_FALLBACK_SIZES[1]
    } else {
        COMPACT_FALLBACK_SIZES[2]
    }
}

fn preferred_compact_size_for(
    output_size: u64,
    compact: bool,
    fast: bool,
    memory: u64,
    custom: Option<u64>,
) -> u64 {
    if let Some(bytes) = custom {
        return bytes;
    }
    if fast && memory != 0 && memory <= (8 << 30) && output_size <= (4 << 20) {
        return 4 << 20;
    }
    preferred_compact_size(output_size, compact, fast)
}

/// One set of intermediate GPU buffers used by an emulated mesh draw.
pub(crate) struct Slot {
    pub(crate) index: usize,
    pub(crate) output: ID3D12Resource,
    pub(crate) output_va: u64,
    pub(crate) indirect: ID3D12Resource,
    pub(crate) indirect_va: u64,
    pub(crate) slot_map: ID3D12Resource,
    pub(crate) slot_map_va: u64,
    pub(crate) compact: ID3D12Resource,
    pub(crate) compact_va: u64,
    pub(crate) compact_offset: u64,
    pub(crate) compact_bytes: u64,
    pub(crate) in_fast_pool: bool,
}

/// Shared host-side resources for emulated mesh shader execution.
pub(crate) struct Buffers {
    pub(crate) slots: Vec<Slot>,
    pub(crate) regular_slots: usize,
    pub(crate) jumbo_slots: usize,
    pub(crate) fast_only_slots: usize,
    pub(crate) fast_small_slots: usize,
    pub(crate) fast_ib_pool: Option<ID3D12Resource>,
    pub(crate) fast_ib_pool_va: u64,
    pub(crate) fast_large_pool_offset: u64,
    /// Double-buffered GPU-allocated linear index arena (`LARP_MESH_ARENA`):
    /// two independent banks let Batch K's Phase 1/2 `PREP_ARENA_BATCH` + mesh CS
    /// overlap Batch K-1's Phase 3 rasterization while packing up to `ARENA_MAX_DRAWS`
    /// compacted fast draws per batch instead of stalling after 49 fixed 4 MiB slots.
    pub(crate) fast_arena: Option<[ID3D12Resource; 2]>,
    pub(crate) fast_arena_va: [u64; 2],
    pub(crate) fast_arena_bytes: u64,
    pub(crate) fast_hdr: Option<[ID3D12Resource; 2]>,
    pub(crate) fast_hdr_va: [u64; 2],
    pub(crate) arena_clip_rb: Option<MappedReadback>,
    pub(crate) arena_dispatch: Option<[ID3D12Resource; 2]>,
    pub(crate) arena_dispatch_va: [u64; 2],
    pub(crate) next: AtomicUsize,
    pub(crate) next_jumbo: AtomicUsize,
    pub(crate) next_fast: AtomicUsize,
    pub(crate) next_fast_small: AtomicUsize,
    pub(crate) output_bytes: u64,
    pub(crate) jumbo_output_bytes: u64,
    pub(crate) compact_bytes: u64,
    pub(crate) regular_compact_bytes: u64,
    pub(crate) prep_root: ID3D12RootSignature,
    pub(crate) prep_pso: ID3D12PipelineState,
    pub(crate) prep_fast_root: ID3D12RootSignature,
    pub(crate) prep_fast_pso: ID3D12PipelineState,
    pub(crate) prep_fast_batch_root: ID3D12RootSignature,
    pub(crate) prep_fast_batch_pso: ID3D12PipelineState,
    pub(crate) init_fast_compact_root: ID3D12RootSignature,
    pub(crate) init_fast_compact_pso: ID3D12PipelineState,
    pub(crate) init_arena_root: ID3D12RootSignature,
    pub(crate) init_arena_pso: ID3D12PipelineState,
    pub(crate) prep_arena_root: ID3D12RootSignature,
    pub(crate) prep_arena_pso: ID3D12PipelineState,
    /// Double-buffered 4 KiB (`RING * 64`) indirect-argument buffers for batched
    /// `single_fast` draws: ping-ponging across consecutive flushes lets Batch K's
    /// `PREP_FAST_BATCH` overlap Batch K-1's Phase 3 `ExecuteIndirect`.
    pub(crate) indirect_batch: [ID3D12Resource; 2],
    pub(crate) indirect_batch_va: [u64; 2],
    pub(crate) prep_compact_root: ID3D12RootSignature,
    pub(crate) prep_compact_pso: ID3D12PipelineState,
    pub(crate) compact_root: ID3D12RootSignature,
    pub(crate) compact_pso: ID3D12PipelineState,
    /// Permanent zeroed upload-heap (`GENERIC_READ`) buffer bound as the unused
    /// `slot_map` SRV (and unused `output` SRV for `indices_only` fast draws).
    #[allow(dead_code)]
    dummy_srv: ID3D12Resource,
    pub(crate) dummy_srv_va: u64,
    /// Permanent 256-byte UAV buffer bound as the unused `output` UAV for
    /// `indices_only` fast draws so `slot.output` is never touched or barriered.
    #[allow(dead_code)]
    dummy_uav: ID3D12Resource,
    pub(crate) dummy_uav_va: u64,
    pub(crate) dispatch_sig: ID3D12CommandSignature,
    pub(crate) draw_sig: ID3D12CommandSignature,
    pub(crate) draw_indexed_sig: ID3D12CommandSignature,
}

// SAFETY: D3D12 resources, root signatures, PSOs and command signatures are
// free-threaded; `next` is atomic.
unsafe impl Send for Buffers {}
unsafe impl Sync for Buffers {}

impl Buffers {
    /// Selects the next regular ring slot globally (fallback when no per-list cursor is available).
    #[allow(dead_code)]
    pub(crate) fn next_slot(&self) -> &Slot {
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.regular_slots;
        &self.slots[i]
    }

    /// Reserves a starting ring offset for a `HostList` so concurrent recording threads
    /// walk sequential regular slots without self-colliding on `mesh_emu_batch_mask` after ~14 draws.
    pub(crate) fn reserve_list_start(&self) -> usize {
        let len = self.regular_slots;
        let stride = (len / 3).max(1);
        self.next.fetch_add(stride, Ordering::Relaxed) % len
    }

    /// Reserves a starting offset within the dedicated jumbo slot pool.
    pub(crate) fn reserve_jumbo_start(&self) -> usize {
        let n = self.jumbo_slot_count();
        if n == 0 {
            return 0;
        }
        self.next_jumbo.fetch_add(1, Ordering::Relaxed) % n
    }

    /// Reserves a starting offset within the dedicated compact-only fast slot pool.
    pub(crate) fn reserve_fast_start(&self) -> usize {
        let n = self.fast_only_slot_count();
        if n == 0 {
            return 0;
        }
        let stride = (n / 3).max(1);
        self.next_fast.fetch_add(stride, Ordering::Relaxed) % n
    }

    /// Reserves a starting offset within the dedicated small fast slot pool.
    pub(crate) fn reserve_fast_small_start(&self) -> usize {
        let n = self.fast_small_slot_count();
        if n == 0 {
            return 0;
        }
        let stride = (n / 3).max(1);
        self.next_fast_small.fetch_add(stride, Ordering::Relaxed) % n
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn regular_slot_count(&self) -> usize {
        self.regular_slots
    }

    pub(crate) fn jumbo_slot_count(&self) -> usize {
        self.jumbo_slots
    }

    pub(crate) fn fast_only_slot_count(&self) -> usize {
        self.fast_only_slots
    }

    pub(crate) fn fast_small_slot_count(&self) -> usize {
        self.fast_small_slots
    }

    pub(crate) fn fast_small_slot_base(&self) -> usize {
        self.regular_slots + self.jumbo_slots
    }

    pub(crate) fn fast_only_slot_base(&self) -> usize {
        self.regular_slots + self.jumbo_slots + self.fast_small_slots
    }

    pub(crate) fn has_fast_pool(&self) -> bool {
        self.fast_ib_pool.is_some() && (self.fast_only_slots > 0 || self.fast_small_slots > 0)
    }

    pub(crate) fn has_fast_arena(&self) -> bool {
        self.fast_arena.is_some()
            && self.fast_hdr.is_some()
            && self.arena_dispatch.is_some()
            && self.fast_arena_bytes >= ARENA_MIN_BANK_BYTES
    }

    pub(crate) fn fast_arena_max_indices(&self) -> u32 {
        (self.fast_arena_bytes / 4).min(u64::from(u32::MAX)) as u32
    }

    pub(crate) fn fast_small_group_cap(&self, max_primitives: u32) -> u32 {
        if self.fast_small_slots == 0 {
            return 0;
        }
        fast_index_capacity(FAST_SMALL_BYTES, max_primitives, MAX_GROUP_CAP)
    }

    pub(crate) fn slot(&self, i: usize) -> &Slot {
        &self.slots[i]
    }

    fn group_cap_limit() -> u32 {
        *GROUP_CAP.get_or_init(|| {
            std::env::var("LARP_MESH_EMU_GROUP_CAP").ok()
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(MAX_GROUP_CAP)
                .min(MAX_GROUP_CAP)
        })
    }

    /// Maximum number of mesh threadgroups that fit into a regular `slot.output` for a
    /// shader whose per-group slice is `group_bytes` bytes.
    pub(crate) fn group_cap(&self, group_bytes: u32) -> u32 {
        bounded_group_cap(self.output_bytes, group_bytes, Self::group_cap_limit())
    }

    /// Maximum number of mesh threadgroups that fit into a dedicated jumbo `slot.output`.
    pub(crate) fn jumbo_group_cap(&self, group_bytes: u32) -> u32 {
        bounded_group_cap(self.jumbo_output_bytes, group_bytes, Self::group_cap_limit())
    }

    /// Whether a slow-path mesh draw with per-group stride `group_bytes` should be
    /// routed to a dedicated jumbo slot instead of a regular ring slot.
    pub(crate) fn needs_jumbo_slot(&self, group_bytes: u32) -> bool {
        if self.jumbo_slot_count() == 0 {
            return false;
        }
        let regular_cap = self.group_cap(group_bytes);
        regular_cap < JUMBO_MIN_GROUPS && self.jumbo_group_cap(group_bytes) > regular_cap
    }

    /// On AMD, routes every non-`multi` slow-path draw to jumbo slots when jumbo
    /// slots exist and have `>=` regular capacity, reusing the half-ring jumbo
    /// refill so `reg` ring-full flushes drop to 0 with zero extra VRAM.
    pub(crate) fn use_jumbo_slot(&self, group_bytes: u32, is_multi: bool) -> bool {
        if self.needs_jumbo_slot(group_bytes) {
            return true;
        }
        !is_multi
            && crate::host::host().is_some_and(|h| h.is_amd())
            && self.jumbo_slot_count() > 0
            && self.jumbo_group_cap(group_bytes) >= self.group_cap(group_bytes)
    }

    pub(crate) fn fast_group_cap_for(&self, info: &larp_shader::emit::MeshEmu, indices_only: bool) -> u32 {
        let bytes = if indices_only {
            self.compact_bytes
        } else {
            self.regular_compact_bytes
        };
        fast_index_capacity(bytes, info.max_primitives, self.group_cap(info.fast_group_bytes()))
    }

}

fn bounded_group_cap(output_bytes: u64, group_bytes: u32, limit: u32) -> u32 {
    if group_bytes == 0 {
        return 0;
    }
    (output_bytes / u64::from(group_bytes)).min(u64::from(limit.min(MAX_GROUP_CAP))) as u32
}

static BUFFERS: OnceLock<Option<Buffers>> = OnceLock::new();
static GROUP_CAP: OnceLock<u32> = OnceLock::new();

/// Returns the shared mesh-emulation buffers, creating them on first use.
pub(crate) fn buffers() -> Option<&'static Buffers> {
    BUFFERS.get_or_init(|| create_buffers(host()?)).as_ref()
}

/// Stack-backed inline list with heap spill only when `len > N`.
/// Eliminates ~70,000 per-frame `Vec` heap allocations in `PendingMeshDraw`.
#[derive(Clone)]
pub(crate) enum InlineList<T: Copy + Default, const N: usize> {
    Inline { buf: [T; N], len: u8 },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> InlineList<T, N> {
    pub(crate) fn new() -> Self {
        Self::Inline { buf: [T::default(); N], len: 0 }
    }

    pub(crate) fn with_zeros(len: usize) -> Self {
        if len <= N {
            Self::Inline { buf: [T::default(); N], len: len as u8 }
        } else {
            Self::Heap(vec![T::default(); len])
        }
    }

    pub(crate) fn push(&mut self, value: T) {
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n < N {
                    buf[n] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(N * 2);
                    v.extend_from_slice(&buf[..n]);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
        }
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { buf, len } => &mut buf[..usize::from(*len)],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

/// Pre-resolved root arguments for one shader stage inside a deferred
/// emulated mesh draw batch (`PendingMeshDraw`). All title CPU memory reads
/// (descriptor tables, dynamic constant buffers, view addresses) happen at
/// draw-recording time so deferring GPU command emission is 100% exact.
#[derive(Clone)]
pub(crate) struct ResolvedStage {
    pub(crate) user_data: Option<(u32, InlineList<u32, 16>)>,
    /// `(root_param_index, kind: 0=CBV 1=SRV 2=Table, gpu_va_or_handle)`
    pub(crate) views: InlineList<(u32, u8, u64), 8>,
}

fn same_user_data(a: &ResolvedStage, b: &ResolvedStage) -> bool {
    match (&a.user_data, &b.user_data) {
        (Some((ap, av)), Some((bp, bv))) => ap == bp && av.as_slice() == bv.as_slice(),
        (None, None) => true,
        _ => false,
    }
}

fn update_mesh_root<T: Copy + Eq>(previous: &mut Option<T>, current: T, reuse: bool) -> bool {
    let old = previous.replace(current);
    !reuse || old != Some(current)
}

fn changed_view(previous: Option<&[(u32, u8, u64)]>, index: usize, current: &(u32, u8, u64)) -> bool {
    previous.and_then(|v| v.get(index)) != Some(current)
}

fn same_stage_bindings(a: &ResolvedStage, b: &ResolvedStage) -> bool {
    same_user_data(a, b) && a.views.as_slice() == b.views.as_slice()
}

fn same_gfx_bindings(a: &GfxBindings, b: &GfxBindings) -> bool {
    let a = a.as_slice();
    let b = b.as_slice();
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_stage_bindings(a, b))
}

/// Inline container for the 0..2 graphics stages (VS, or VS + PS) of a batched mesh draw.
/// Keeping 2 stages inline avoids a heap `Vec` allocation on every FastMesh draw with a PS.
#[derive(Clone)]
pub(crate) enum GfxBindings {
    Zero,
    One(ResolvedStage),
    Two([ResolvedStage; 2]),
    Many(Vec<ResolvedStage>),
}

impl GfxBindings {
    #[inline]
    pub(crate) fn push(&mut self, stage: ResolvedStage) {
        match std::mem::replace(self, Self::Zero) {
            Self::Zero => *self = Self::One(stage),
            Self::One(first) => *self = Self::Two([first, stage]),
            Self::Two([a, b]) => *self = Self::Many(vec![a, b, stage]),
            Self::Many(mut v) => {
                v.push(stage);
                *self = Self::Many(v);
            }
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[ResolvedStage] {
        match self {
            Self::Zero => &[],
            Self::One(s) => std::slice::from_ref(s),
            Self::Two(pair) => pair.as_slice(),
            Self::Many(v) => v.as_slice(),
        }
    }
}

/// One deferred emulated mesh draw (direct `DispatchMesh` or `single_fast`
/// indirect `ExecuteIndirect`) queued on a `HostList` for 3-phase batched
/// execution (`N脳 PREP_FAST` -> 1 barrier -> `N脳 mesh CS` -> 1 barrier ->
/// `N脳 unpack VS + PS`).
/// Deferred rasterizer / output-merger state change recorded while an emulated
/// mesh batch is open so viewport, scissor, stencil, blend, and depth-bounds
/// updates never force a Compute<->Graphics pipeline flush.
pub(crate) enum OmChange {
    Viewports(Vec<D3D12_VIEWPORT>),
    Scissors(Vec<windows::Win32::Foundation::RECT>),
    BlendFactor(Option<[f32; 4]>),
    StencilRef(u32),
    DepthBounds(f32, f32),
}

fn apply_om(list: &crate::host::HostList, changes: &[OmChange]) {
    for change in changes {
        match change {
            OmChange::Viewports(v) => crate::draw::viewports(list, v),
            OmChange::Scissors(r) => crate::draw::scissors(list, r),
            OmChange::BlendFactor(f) => crate::draw::blend_factor(list, f.as_ref()),
            OmChange::StencilRef(r) => crate::draw::stencil_ref(list, *r),
            OmChange::DepthBounds(min, max) => crate::draw::depth_bounds(list, *min, *max),
        }
    }
}

/// Primary binding-locality tie-breaker for sorting commutative draws/dispatches
/// inside the same `(root, pso)` group: grouping identical descriptor table / CBV
/// addresses back-to-back maximizes root-delta skips and GPU L1/L2 cache locality.
#[inline]
fn stage_locality_key(stage: &ResolvedStage) -> u64 {
    stage.views.as_slice().first().map_or(0, |v| v.2)
}

#[inline]
fn gfx_locality_key(bindings: &GfxBindings) -> (u64, u64) {
    let s = bindings.as_slice();
    (
        s.first().map_or(0, stage_locality_key),
        s.get(1).map_or(0, stage_locality_key),
    )
}

/// Local window size when sorting `class 3` (`opaque_dw` G-buffer) draws:
/// coalesces interleaved PSOs / Root Signatures / IB binds across typical
/// 120–190 draw G-buffer batches while preserving macro front-to-back Early-Z
/// draw order so pixel overdraw does not grow.
const OPAQUE_SORT_WINDOW: usize = 64;

/// Stably sorts contiguous Phase-3 sub-runs where every draw belongs to the
/// SAME commutative sortable class (`Some(1)` depth-only, `Some(2)` Z-prepass
/// `opaque_eq`, or `Some(3)` `opaque_dw` G-buffer with zero depth bias and
/// read-only/constant-tag stencil) and has no intervening OM state change
/// (`pre_om.is_empty()`) or jumbo-refill slot.
///
/// Classes `1` and `2` sort the full contiguous run (no Early-Z PS overdraw
/// trade-off); class `3` sorts in [`OPAQUE_SORT_WINDOW`]-draw windows so
/// front-to-back Early-Z locality is preserved while cutting PSO/root switches.
fn sort_commutative_runs<K: Ord>(
    order: &mut [usize],
    group: impl Fn(usize) -> Option<u8>,
    key: impl Fn(usize) -> K,
) {
    let mut i = 0;
    while i < order.len() {
        let Some(g) = group(order[i]) else {
            i += 1;
            continue;
        };
        let start = i;
        i += 1;
        while i < order.len() && group(order[i]) == Some(g) {
            i += 1;
        }
        if i - start >= 2 {
            if g == 3 {
                for chunk in order[start..i].chunks_mut(OPAQUE_SORT_WINDOW) {
                    if chunk.len() >= 2 {
                        chunk.sort_by_key(|&idx| key(idx));
                    }
                }
            } else {
                order[start..i].sort_by_key(|&idx| key(idx));
            }
        }
    }
}

#[cfg(test)]
#[test]
fn sort_commutative_runs_only_sorts_same_class_contiguous_segments() {
    // (group, key)
    let items = [
        (Some(1u8), (2usize, 10usize)), // 0: depth-only
        (Some(1), (1, 20)),             // 1: depth-only
        (Some(1), (2, 5)),              // 2: depth-only
        (None, (0, 0)),                 // 3: barrier (e.g. blend or pre_om)
        (Some(2), (3, 9)),              // 4: opaque_eq
        (Some(2), (1, 1)),              // 5: opaque_eq
        (Some(3), (4, 2)),              // 6: opaque_dw
        (Some(3), (2, 1)),              // 7: opaque_dw
        (Some(1), (0, 0)),              // 8: class change acts as barrier
    ];
    let mut order: Vec<usize> = (0..items.len()).collect();
    sort_commutative_runs(&mut order, |i| items[i].0, |i| items[i].1);
    assert_eq!(order, [1, 2, 0, 3, 5, 4, 7, 6, 8]);

    // Class 3 (opaque_dw) must sort within OPAQUE_SORT_WINDOW chunks without
    // pulling far draws from window 1 ahead of near draws in window 0.
    let n = OPAQUE_SORT_WINDOW + 4;
    let mut w_order: Vec<usize> = (0..n).collect();
    sort_commutative_runs(&mut w_order, |_| Some(3u8), |i| n - i);
    assert!(w_order[..OPAQUE_SORT_WINDOW].iter().all(|&x| x < OPAQUE_SORT_WINDOW));
    assert!(w_order[OPAQUE_SORT_WINDOW..].iter().all(|&x| x >= OPAQUE_SORT_WINDOW));
}

/// Creates a non-owning COM handle for `PendingMeshDraw` without `AddRef` or
/// `Release` on drop.
///
/// # Safety
/// The caller must guarantee `obj` is registered in the owning `HostList`'s
/// `keep` list so it outlives the `PendingMeshDraw` until the command list is
/// flushed and retired.
#[inline]
pub(crate) unsafe fn borrow_com<T: windows::core::Interface>(obj: &T) -> std::mem::ManuallyDrop<T> {
    std::mem::ManuallyDrop::new(unsafe { std::ptr::read(obj) })
}

pub(crate) struct PendingMeshDraw {
    pub(crate) slot_index: usize,
    /// Index into `bufs.indirect_batch` (`0..RING`): equals `slot_index` for
    /// non-refill draws and allocates from `slot_count()..RING` for half-ring
    /// jumbo refills (`jumbo_ord >= jumbo_slots`) so up to 121+ jumbos share
    /// the 19 physical jumbo slots without flushing.
    pub(crate) ind_index: u8,
    /// Zero-based ordinal among refillable jumbo draws in this batch
    /// (`u16::MAX` for non-jumbo or non-refillable draws).
    pub(crate) jumbo_ord: u16,
    /// When `Some(draw_idx)` (`0..ARENA_MAX_DRAWS`), this compacted `indices_only`
    /// fast draw uses the double-buffered GPU-allocated linear index arena instead
    /// of a fixed 4 MiB slot in `fast_ib_pool`.
    pub(crate) arena_draw: Option<u16>,
    /// Deterministic starting index in `fast_arena` for direct arena draws
    /// (`direct_groups > 0`); indirect arena draws allocate dynamically in GPU `PREP_ARENA_BATCH`.
    pub(crate) arena_direct_start: u32,
    /// Non-zero for direct `DispatchMesh` (skips `PREP_FAST` and `slot.indirect`);
    /// 0 for `single_fast` indirect mesh dispatches.
    pub(crate) direct_groups: u32,
    pub(crate) direct_base: u32,
    pub(crate) args_base: u64,
    pub(crate) args_off: u32,
    pub(crate) cap: u32,
    pub(crate) max_primitives: u32,
    pub(crate) group_bytes: u32,
    pub(crate) cs_pso: std::mem::ManuallyDrop<ID3D12PipelineState>,
    pub(crate) cs_root: std::mem::ManuallyDrop<ID3D12RootSignature>,
    pub(crate) cs_uav_param: u32,
    pub(crate) cs_base_param: Option<u32>,
    pub(crate) cs_map_param: Option<u32>,
    pub(crate) cs_binding: ResolvedStage,
    pub(crate) gfx_pso: std::mem::ManuallyDrop<ID3D12PipelineState>,
    pub(crate) gfx_root: std::mem::ManuallyDrop<ID3D12RootSignature>,
    pub(crate) gfx_srv_param: u32,
    pub(crate) gfx_bindings: GfxBindings,
    pub(crate) pre_om: Vec<OmChange>,
    /// Pipeline name recorded only when `LARP_D3D12_DRED=1` (`None` during normal play).
    pub(crate) dred_label: Option<String>,
    /// A fast mesh draw (`LARP_MESH_FAST`): `cs_*` and `gfx_*` are the fast pipeline's, the
    /// compute pass also writes the index buffer at `slot.compact`, and the vertex shader runs
    /// the mesh program.
    pub(crate) fast: Option<FastDraw>,
    /// Multi-record or counted indirect mesh dispatch (`safe_max > 1` or `has_count != 0`)
    /// prepared via `prep_root`/`prep_pso` and indexed through `slot.slot_map`.
    pub(crate) multi: Option<MultiIndirect>,
    /// True when the graphics pipeline writes no RTV, has stencil off/read-only,
    /// has no shader stores/UAVs, and uses a commutative depth test.
    #[allow(dead_code)]
    pub(crate) depth_only_commutative: bool,
    /// Phase-3 draw class (`HostPipeline::phase3_class`).
    pub(crate) phase3_class: u8,
}

#[derive(Clone, Copy)]
pub(crate) struct FastDraw {
    pub(crate) cs_ib_param: u32,
    pub(crate) gfx_base_param: u32,
    pub(crate) gfx_map_param: u32,
    pub(crate) indexed: bool,
    pub(crate) indices_only: bool,
    pub(crate) compacted: bool,
}

impl PendingMeshDraw {
    #[inline]
    fn indices_only(&self) -> bool {
        self.fast.is_some_and(|f| f.indices_only)
    }

    #[inline]
    fn compacted(&self) -> bool {
        self.fast.is_some_and(|f| f.compacted)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MultiIndirect {
    pub(crate) safe_max: u32,
    pub(crate) stride: u32,
    pub(crate) count_base: u64,
    pub(crate) count_off: u32,
    pub(crate) has_count: u32,
}

#[inline]
pub(crate) fn note_dred(list: &crate::host::HostList, what: impl FnOnce() -> String) {
    if !crate::host::dred_on() {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    list.note_program(what);
    #[cfg(feature = "diagnostics")]
    list.note_op(what);
}

/// Returns whether 3-phase emulated mesh batching is enabled (default: on).
pub(crate) fn batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| batch_enabled_for(std::env::var("LARP_MESH_EMU_BATCH").ok().as_deref()))
}

/// Returns whether GPU primitive stream compaction (`COMPACT` -> `DrawIndexedInstanced`)
/// is enabled (default: off on Volta because its 2 extra barriers add WFI drain latency;
/// set `LARP_MESH_EMU_COMPACT=1` to enable).
pub(crate) fn compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| compact_enabled_for(std::env::var("LARP_MESH_EMU_COMPACT").ok().as_deref()))
}

fn root_delta_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| root_delta_enabled_for(std::env::var("LARP_MESH_ROOT_DELTA").ok().as_deref()))
}

fn root_delta_enabled_for(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(crate) fn batch_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| batch_limit_for(std::env::var("LARP_MESH_EMU_BATCH_LIMIT").ok().as_deref()))
}

fn batch_enabled_for(value: Option<&str>) -> bool {
    value != Some("0")
}

fn compact_enabled_for(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(crate) fn queue_enabled_for(batch: bool, compact: bool) -> bool {
    batch || compact
}

fn batch_limit_for(value: Option<&str>) -> usize {
    value.and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| (1..=RING).contains(&v))
        .unwrap_or(RING)
}

fn fast_enabled_for(value: Option<&str>, amd: bool, wine: bool, clear: bool, guard: bool) -> bool {
    value == Some("1") && !amd && !wine && !clear && !guard
}

pub(crate) fn fast_enabled(h: &Host) -> bool {
    let amd = fast_amd_enabled();
    fast_enabled_for(
        std::env::var("LARP_MESH_FAST").ok().as_deref(),
        h.is_amd() && !amd,
        crate::host::on_wine(),
        std::env::var_os("LARP_MESH_EMU_CLEAR").is_some_and(|v| v == "1"),
        larp_shader::emit::mesh_position_guard_enabled() && !amd,
    )
}

/// `LARP_MESH_FAST_AMD=1`: lets `LARP_MESH_FAST=1` run on AMD and with the position guard
/// on, the mesh vertex shader replacing a non-finite position by the culled one
/// (Old Wolf v0.3.5 runs mesh programs as vertex shaders on Polaris).
pub(crate) fn fast_amd_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MESH_FAST_AMD").is_some_and(|v| v == "1"))
}

/// `LARP_MESH_FAST_BATCH=0`: fast mesh draws run one by one, each flushing the batch
/// (the earlier behaviour); by default they join the batch like the baseline draws.
pub(crate) fn fast_batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MESH_FAST_BATCH").is_none_or(|v| v != "0"))
}

fn mesh_output_size_for(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.parse::<u64>().ok())
        .filter(|&mb| (2..=1024).contains(&mb))
        .map(|mb| mb << 20)
}

pub(crate) fn safe_indirect_count(available: u64, stride: u32, max: u32, offset: u32) -> u32 {
    if stride < 4 || stride % 4 != 0 || available < 4 || offset % 4 != 0 {
        return 0;
    }
    let stride = u64::from(stride);
    let last = u64::from(u32::MAX) - 3;
    let offset = u64::from(offset);
    if offset > last {
        return 0;
    }
    u64::from(max.min(4096))
        .min(1 + (available - 4) / stride)
        .min(1 + (last - offset) / stride) as u32
}

/// Where PREP reads an indirect mesh draw's arguments (`args_gpu`): the root
/// SRV address 16 bytes aligned below them and the byte offset from it.
pub(crate) fn indirect_args_root(args_gpu: u64) -> (u64, u32) {
    let base = args_gpu & !15;
    (base, (args_gpu - base) as u32)
}

/// `LARP_MESH_PREP_GROUP=1`: indirect mesh draws address their arguments from the
/// arguments buffer's base and `PREP_FAST_BATCH` / `PREP_ARENA_BATCH` sorts them by it
/// (up to 26 draws per dispatch). Defaults to ON on AMD RDNA hosts (`LARP_MESH_PREP_GROUP=0`
/// disables; the v16.2 root-constant indexing bug was fixed in `42d0fca2`).
pub(crate) fn prep_group_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_MESH_PREP_GROUP") {
        Ok(v) => {
            let s = v.trim();
            s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("off")
        }
        Err(_) => crate::host::host().is_some_and(|h| h.is_amd()),
    })
}

pub(crate) fn indirect_fast_cap(baseline: u32, fast: u32) -> Option<u32> {
    (baseline != 0 && fast >= baseline).then_some(fast)
}

pub(crate) fn fast_index_capacity(bytes: u64, max_primitives: u32, cap: u32) -> u32 {
    let stride = u64::from(max_primitives) * 12;
    if stride == 0 {
        return 0;
    }
    let usable = bytes.saturating_sub(COMPACT_IB_OFFSET);
    cap.min((usable / stride).min(u64::from(u32::MAX) / stride) as u32)
}

fn compact_fits(bytes: u64, groups: u32, max_primitives: u32) -> bool {
    let indices = u64::from(groups) * u64::from(max_primitives);
    indices <= bytes.saturating_sub(COMPACT_IB_OFFSET) / 12
        && indices.div_ceil(128) <= 65535
}

pub(crate) fn skip_draw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MESH_EMU_SKIP_DRAW").is_some_and(|v| v == "1"))
}

/// Flushes a batch of up to `RING` deferred emulated mesh draws in batched GPU phases:
/// 1. All `N` `PREP` dispatches (1 root/PSO bind + 1 batched UAV transition)
/// 2. All `N` mesh compute dispatches (1 batched `UAV -> INDIRECT_ARGUMENT` / `output -> UAV` barrier)
/// 2.5. (When `compact_enabled()`) All `N` `COMPACT` dispatches scanning `output` and writing only
///      non-culled triangles into `slot.compact` (`IndexBuffer` + `D3D12_DRAW_INDEXED_ARGUMENTS`)
/// 3. All `N` unpack-VS + PS graphics draws back-to-back, replaying any deferred OM/RS state
///    changes in exact title order (including `tail_om` after the final draw).
pub(crate) fn flush_batch(
    list: &crate::host::HostList,
    items: &[PendingMeshDraw],
    tail_om: &[OmChange],
) {
    if items.is_empty() {
        apply_om(list, tail_om);
        return;
    }
    STAT_FLUSHES.fetch_add(1, Ordering::Relaxed);
    STAT_FLUSH_ITEMS.fetch_add(items.len() as u64, Ordering::Relaxed);
    let Some(bufs) = buffers() else {
        return;
    };
    let l = &list.list;
    let delta = root_delta_enabled();
    let has_indirect = items.iter().any(|item| item.direct_groups == 0);
    let has_fast = items.iter().any(|item| item.fast.is_some());
    let has_multi = items.iter().any(|item| item.multi.is_some());
    let has_arena = bufs.has_fast_arena() && items.iter().any(|item| item.arena_draw.is_some());
    let has_arena_indirect = has_arena && items.iter().any(|item| item.arena_draw.is_some() && item.direct_groups == 0);
    let mut arena_direct_total_indices = 0u32;
    if has_arena {
        for item in items {
            if item.arena_draw.is_some() && item.direct_groups != 0 {
                let end = item
                    .arena_direct_start
                    .saturating_add(item.direct_groups.saturating_mul(item.max_primitives).saturating_mul(3));
                arena_direct_total_indices = arena_direct_total_indices.max(end);
            }
        }
    }
    let arena_bank = if has_arena { list.mesh_emu_next_arena_bank() } else { 0 };
    let use_compact = compact_enabled() && !has_fast && !has_multi && items.iter().all(|item| {
        let groups = if item.direct_groups == 0 { item.cap } else { item.direct_groups };
        compact_fits(bufs.compact_bytes, groups, item.max_primitives)
    });
    let has_fast_pool_items = bufs.fast_ib_pool.is_some()
        && items.iter().any(|item| item.arena_draw.is_none() && bufs.slot(item.slot_index).in_fast_pool);
    let mut fast_small_init_mask = 0u64;
    let mut fast_large_init_mask = 0u64;
    let small_base = bufs.fast_small_slot_base();
    let large_base = bufs.fast_only_slot_base();
    if bufs.fast_ib_pool.is_some() {
        for item in items {
            if item.arena_draw.is_none() && item.compacted() && bufs.slot(item.slot_index).in_fast_pool {
                if item.slot_index >= large_base {
                    let bit = item.slot_index - large_base;
                    if bit < 64 {
                        fast_large_init_mask |= 1u64 << bit;
                    }
                } else if item.slot_index >= small_base {
                    let bit = item.slot_index - small_base;
                    if bit < 64 {
                        fast_small_init_mask |= 1u64 << bit;
                    }
                }
            }
        }
    }
    let has_fast_compacted = (fast_small_init_mask | fast_large_init_mask) != 0;

    // Phase 0 + 1: Transition `indirect` (and `slot_map` / `compact` / `fast_ib_pool` / arena headers)
    // to UAV so Phase 1 overlaps with the previous batch's graphics draws draining from `output` / the other arena bank.
    let mut pre_cs_buf: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; BARRIER_CAP] =
        [None; BARRIER_CAP];
    let mut n_pre_cs = 0usize;
    crate::cardzones::own(list, "mesh emulation prepare");

    let mut batch_ind_bank = 0usize;
    if use_compact {
        let mut to_prep_uav: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; RING * 2] =
            [None; RING * 2];
        let mut n_prep_uav = 0usize;
        for item in items {
            let slot = bufs.slot(item.slot_index);
            let ind_before = list.mesh_emu_take_indirect(item.slot_index);
            if ind_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_prep_uav < RING * 2 {
                to_prep_uav[n_prep_uav] = Some((
                    &slot.indirect,
                    ind_before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                n_prep_uav += 1;
            }
            let comp_before = list.mesh_emu_take_compact(item.slot_index, false);
            if comp_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_prep_uav < RING * 2 {
                to_prep_uav[n_prep_uav] = Some((
                    &slot.compact,
                    comp_before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                n_prep_uav += 1;
            }
        }
        let wait_title = if has_indirect && list.mesh_emu_take_title_args_dirty() {
            Wait::TitleArgs
        } else {
            Wait::None
        };
        sync_point(list, &to_prep_uav[..n_prep_uav], wait_title, false);

        // Phase 1: Initialize `compact` header (and `indirect` for indirect draws) in ONE PSO bind.
        unsafe {
            l.SetComputeRootSignature(&bufs.prep_compact_root);
            l.SetPipelineState(&bufs.prep_compact_pso);
            for item in items {
                let slot = bufs.slot(item.slot_index);
                let consts: [u32; 4] = [
                    item.cap,
                    item.max_primitives,
                    item.args_off,
                    item.direct_groups,
                ];
                l.SetComputeRoot32BitConstants(0, 4, consts.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(
                    1,
                    if item.direct_groups == 0 { item.args_base } else { bufs.dummy_srv_va },
                );
                l.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                l.SetComputeRootUnorderedAccessView(3, slot.compact_va);
                note_dred(list, || format!(
                    "mesh_emu prep compact slot={} ind={:#x} comp={:#x} {}",
                    slot.index, slot.indirect_va, slot.compact_va,
                    item.dred_label.as_deref().unwrap_or("")
                ));
                l.Dispatch(1, 1, 1);
            }
        }

        for item in items {
            let slot = bufs.slot(item.slot_index);
            if n_pre_cs < RING * 3 {
                pre_cs_buf[n_pre_cs] = Some((
                    &slot.indirect,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                ));
                n_pre_cs += 1;
            }
        }
    } else if has_indirect || has_fast_compacted || has_arena {
        let mut to_ind_uav: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; BARRIER_CAP] =
            [None; BARRIER_CAP];
        let mut n_ind_uav = 0usize;
        let mut has_batch_single = false;
        let mut has_fallback_single = false;
        let can_batch_single = |item: &PendingMeshDraw| -> bool {
            item.arena_draw.is_none()
                && item.direct_groups == 0
                && item.multi.is_none()
                && item.cap <= 0xFFFF
                && item.max_primitives <= 0x1FF
                && usize::from(item.ind_index) < RING
        };
        if has_arena {
            if let Some(hdrs) = bufs.fast_hdr.as_ref() {
                let hdr_before = list.mesh_emu_take_arena_hdr(arena_bank);
                if hdr_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_ind_uav < to_ind_uav.len() {
                    to_ind_uav[n_ind_uav] = Some((
                        &hdrs[arena_bank],
                        hdr_before,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                    n_ind_uav += 1;
                }
            }
            if has_arena_indirect && let Some(disps) = bufs.arena_dispatch.as_ref() {
                let disp_before = list.mesh_emu_take_arena_dispatch(arena_bank);
                if disp_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_ind_uav < to_ind_uav.len() {
                    to_ind_uav[n_ind_uav] = Some((
                        &disps[arena_bank],
                        disp_before,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                    n_ind_uav += 1;
                }
            }
        }
        if has_fast_compacted && let Some(pool) = bufs.fast_ib_pool.as_ref() {
            let pool_before = list.mesh_emu_take_fast_pool(true);
            if pool_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_ind_uav < to_ind_uav.len() {
                to_ind_uav[n_ind_uav] = Some((
                    pool,
                    pool_before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                n_ind_uav += 1;
            }
        }
        for item in items {
            if item.arena_draw.is_some() || item.direct_groups != 0 {
                continue;
            }
            if can_batch_single(item) {
                has_batch_single = true;
                continue;
            }
            if item.multi.is_none() {
                has_fallback_single = true;
            }
            let slot = bufs.slot(item.slot_index);
            let ind_before = list.mesh_emu_take_indirect(item.slot_index);
            if ind_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_ind_uav < to_ind_uav.len() {
                to_ind_uav[n_ind_uav] = Some((
                    &slot.indirect,
                    ind_before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                n_ind_uav += 1;
            }
            if item.multi.is_some() {
                let map_before = list.mesh_emu_take_slot_map(item.slot_index);
                if map_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_ind_uav < to_ind_uav.len() {
                    to_ind_uav[n_ind_uav] = Some((
                        &slot.slot_map,
                        map_before,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                    n_ind_uav += 1;
                }
            }
        }
        if has_batch_single {
            batch_ind_bank = list.mesh_emu_next_batch_ind_bank();
            let batch_before = list.mesh_emu_take_batch_ind(batch_ind_bank);
            if batch_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_ind_uav < to_ind_uav.len() {
                to_ind_uav[n_ind_uav] = Some((
                    &bufs.indirect_batch[batch_ind_bank],
                    batch_before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                n_ind_uav += 1;
            }
        }
        // Flush any prior title compute/copy UAV writes into indirect args before
        // PREP reads `item.args_base` via root SRV, skipping the global UAV flush
        // on back-to-back ring-full mesh flushes where no title compute/copy ran.
        let wait_title = if has_indirect && list.mesh_emu_take_title_args_dirty() {
            Wait::TitleArgs
        } else {
            Wait::None
        };
        sync_point(list, &to_ind_uav[..n_ind_uav], wait_title, !use_compact);

        unsafe {
            if has_arena {
                const MAX_ARENA_CHUNK: usize = 26;
                let mut prep_order = [0usize; ARENA_MAX_DRAWS];
                let mut n_prep_items = 0usize;
                let mut has_arena_direct = false;
                for (i, item) in items.iter().enumerate() {
                    if item.arena_draw.is_some() {
                        if item.direct_groups != 0 {
                            has_arena_direct = true;
                        } else if n_prep_items < ARENA_MAX_DRAWS {
                            prep_order[n_prep_items] = i;
                            n_prep_items += 1;
                        }
                    }
                }
                if has_arena_indirect && prep_group_enabled() {
                    prep_order[..n_prep_items].sort_by_key(|&i| items[i].args_base);
                }
                // Count how many `PREP_ARENA_BATCH` dispatches we will emit.
                // When there are zero direct arena draws AND all indirect draws fit in a
                // single `PREP_ARENA_BATCH` dispatch (`prep_dispatches == 1`), we can skip
                // BOTH `INIT_ARENA` AND the `fast_hdr` UAV->UAV barrier and allocate directly
                // from base 0 (`header.w = 1`) with zero global atomics!
                let mut prep_dispatches = 0usize;
                if has_arena_indirect && n_prep_items > 0 {
                    let mut run_base = items[prep_order[0]].args_base;
                    let mut run_n = 0usize;
                    for &idx in &prep_order[..n_prep_items] {
                        let b = items[idx].args_base;
                        if run_n > 0 && (b != run_base || run_n == MAX_ARENA_CHUNK) {
                            prep_dispatches += 1;
                            run_n = 0;
                        }
                        run_base = b;
                        run_n += 1;
                    }
                    if run_n > 0 {
                        prep_dispatches += 1;
                    }
                }
                let solo_indirect_prep = !has_arena_direct && has_arena_indirect && prep_dispatches == 1;

                if !solo_indirect_prep {
                    l.SetComputeRootSignature(&bufs.init_arena_root);
                    l.SetPipelineState(&bufs.init_arena_pso);
                    l.SetComputeRootUnorderedAccessView(1, bufs.fast_hdr_va[arena_bank]);
                    let mut init_consts = [0u32; 4 + MAX_ARENA_CHUNK * 2];
                    let mut direct_in_chunk = 0usize;
                    let mut wrote_cursor = false;
                    let flush_init = |l: &ID3D12GraphicsCommandList,
                                      n: usize,
                                      write_cursor: bool,
                                      c: &mut [u32; 4 + MAX_ARENA_CHUNK * 2]| {
                        c[0] = n as u32;
                        c[1] = u32::from(write_cursor);
                        c[2] = arena_direct_total_indices;
                        c[3] = ARENA_CURSOR_OFFSET as u32;
                        l.SetComputeRoot32BitConstants(0, (4 + n * 2) as u32, c.as_ptr().cast(), 0);
                        l.Dispatch(1, 1, 1);
                    };
                    for item in items {
                        let Some(draw_idx) = item.arena_draw else {
                            continue;
                        };
                        if item.direct_groups == 0 {
                            continue;
                        }
                        if direct_in_chunk == MAX_ARENA_CHUNK {
                            let wc = has_arena_indirect && !wrote_cursor;
                            flush_init(l, direct_in_chunk, wc, &mut init_consts);
                            if wc {
                                wrote_cursor = true;
                            }
                            direct_in_chunk = 0;
                        }
                        let init_tris = if item.compacted() {
                            0u32
                        } else {
                            item.direct_groups.saturating_mul(item.max_primitives)
                        };
                        init_consts[4 + direct_in_chunk * 2] =
                            (u32::from(draw_idx) & 0x3FF) | ((init_tris & 0x3F_FFFF) << 10);
                        init_consts[4 + direct_in_chunk * 2 + 1] = item.arena_direct_start;
                        direct_in_chunk += 1;
                    }
                    if direct_in_chunk > 0 || (has_arena_indirect && !wrote_cursor) {
                        let wc = has_arena_indirect && !wrote_cursor;
                        flush_init(l, direct_in_chunk, wc, &mut init_consts);
                    }
                }

                if has_arena_indirect {
                    // Order `INIT_ARENA`'s cursor store before `PREP_ARENA_BATCH` atomics on `fast_hdr[arena_bank]`.
                    if !solo_indirect_prep && let Some(hdrs) = bufs.fast_hdr.as_ref() {
                        sync_point(
                            list,
                            &[Some((
                                &hdrs[arena_bank],
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            ))],
                            Wait::None,
                            true,
                        );
                    }
                    l.SetComputeRootSignature(&bufs.prep_arena_root);
                    l.SetPipelineState(&bufs.prep_arena_pso);
                    l.SetComputeRootUnorderedAccessView(2, bufs.arena_dispatch_va[arena_bank]);
                    l.SetComputeRootUnorderedAccessView(3, bufs.fast_hdr_va[arena_bank]);
                    let mut prep_consts = [0u32; 4 + MAX_ARENA_CHUNK * 2];
                    let max_arena_indices = bufs.fast_arena_max_indices();
                    let mut cur_base = 0u64;
                    let mut count = 0usize;
                    let flush_prep_arena = |l: &ID3D12GraphicsCommandList,
                                            base: u64,
                                            n: usize,
                                            solo: bool,
                                            c: &mut [u32; 4 + MAX_ARENA_CHUNK * 2]| {
                        if n == 0 {
                            return;
                        }
                        c[0] = n as u32;
                        c[1] = max_arena_indices;
                        c[2] = ARENA_CURSOR_OFFSET as u32;
                        c[3] = u32::from(solo);
                        l.SetComputeRoot32BitConstants(0, (4 + n * 2) as u32, c.as_ptr().cast(), 0);
                        l.SetComputeRootShaderResourceView(1, base);
                        l.Dispatch(1, 1, 1);
                    };
                    for &idx in &prep_order[..n_prep_items] {
                        let item = &items[idx];
                        let draw_idx = item.arena_draw.unwrap_or(0);
                        if count > 0 && (item.args_base != cur_base || count == MAX_ARENA_CHUNK) {
                            flush_prep_arena(l, cur_base, count, solo_indirect_prep, &mut prep_consts);
                            count = 0;
                        }
                        cur_base = item.args_base;
                        let order_preserving = u32::from(!item.compacted()) << 31;
                        let packed = (u32::from(draw_idx) & 0x1FF)
                            | ((item.max_primitives & 0x1FF) << 9)
                            | ((item.cap.min(0x1FFF) & 0x1FFF) << 18)
                            | order_preserving;
                        prep_consts[4 + count * 2] = packed;
                        // `args_off` is always 4-byte aligned; stash bit 9 of 10-bit `draw_idx` in LSB 0.
                        prep_consts[4 + count * 2 + 1] = item.args_off | ((u32::from(draw_idx) >> 9) & 1);
                        count += 1;
                    }
                    flush_prep_arena(l, cur_base, count, solo_indirect_prep, &mut prep_consts);
                }
            }
            if has_fast_compacted {
                l.SetComputeRootSignature(&bufs.init_fast_compact_root);
                l.SetPipelineState(&bufs.init_fast_compact_pso);
                l.SetComputeRootUnorderedAccessView(1, bufs.fast_ib_pool_va);
                if fast_small_init_mask != 0 {
                    let c: [u32; 4] = [
                        fast_small_init_mask as u32,
                        (fast_small_init_mask >> 32) as u32,
                        0,
                        FAST_SMALL_BYTES as u32,
                    ];
                    l.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                    l.Dispatch(1, 1, 1);
                }
                if fast_large_init_mask != 0 {
                    let c: [u32; 4] = [
                        fast_large_init_mask as u32,
                        (fast_large_init_mask >> 32) as u32,
                        bufs.fast_large_pool_offset as u32,
                        bufs.compact_bytes as u32,
                    ];
                    l.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                    l.Dispatch(1, 1, 1);
                }
            }
            if has_batch_single {
                l.SetComputeRootSignature(&bufs.prep_fast_batch_root);
                l.SetPipelineState(&bufs.prep_fast_batch_pso);
                l.SetComputeRootUnorderedAccessView(2, bufs.indirect_batch_va[batch_ind_bank]);
                const MAX_BATCH: usize = 26;
                let mut consts = [0u32; 4 + MAX_BATCH * 2];
                let mut prep_order = [0usize; RING];
                let mut n_prep_items = 0usize;
                for (i, item) in items.iter().enumerate() {
                    if can_batch_single(item) && n_prep_items < RING {
                        prep_order[n_prep_items] = i;
                        n_prep_items += 1;
                    }
                }
                if prep_group_enabled() {
                    prep_order[..n_prep_items].sort_by_key(|&i| items[i].args_base);
                }
                let mut cur_base = 0u64;
                let mut count = 0usize;
                let flush_prep = |l: &ID3D12GraphicsCommandList, base: u64, n: usize, c: &mut [u32; 4 + MAX_BATCH * 2]| {
                    if n == 0 {
                        return;
                    }
                    c[0] = n as u32;
                    l.SetComputeRoot32BitConstants(0, (4 + n * 2) as u32, c.as_ptr().cast(), 0);
                    l.SetComputeRootShaderResourceView(1, base);
                    l.Dispatch(1, 1, 1);
                };
                for &idx in &prep_order[..n_prep_items] {
                    let item = &items[idx];
                    if count > 0 && (item.args_base != cur_base || count == MAX_BATCH) {
                        flush_prep(l, cur_base, count, &mut consts);
                        count = 0;
                    }
                    cur_base = item.args_base;
                    let packed = (u32::from(item.ind_index) & 0x7F)
                        | ((item.max_primitives & 0x1FF) << 7)
                        | ((item.cap & 0xFFFF) << 16);
                    consts[4 + count * 2] = packed;
                    consts[4 + count * 2 + 1] = item.args_off;
                    count += 1;
                }
                flush_prep(l, cur_base, count, &mut consts);
            }
            if has_fallback_single {
                l.SetComputeRootSignature(&bufs.prep_fast_root);
                l.SetPipelineState(&bufs.prep_fast_pso);
                for item in items {
                    if item.arena_draw.is_some()
                        || item.direct_groups != 0
                        || item.multi.is_some()
                        || can_batch_single(item)
                    {
                        continue;
                    }
                    let slot = bufs.slot(item.slot_index);
                    note_dred(list, || {
                        format!(
                            "mesh_emu prep_fast slot={} args={:#x}+{} {}",
                            item.slot_index,
                            item.args_base,
                            item.args_off,
                            item.dred_label.as_deref().unwrap_or("")
                        )
                    });
                    let fast_consts: [u32; 4] = [item.cap, item.max_primitives, item.args_off, 0];
                    l.SetComputeRoot32BitConstants(0, 4, fast_consts.as_ptr().cast(), 0);
                    l.SetComputeRootShaderResourceView(1, item.args_base);
                    l.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                    l.Dispatch(1, 1, 1);
                }
            }
            if has_multi {
                l.SetComputeRootSignature(&bufs.prep_root);
                l.SetPipelineState(&bufs.prep_pso);
                for item in items {
                    let Some(m) = item.multi else {
                        continue;
                    };
                    let slot = bufs.slot(item.slot_index);
                    note_dred(list, || {
                        format!(
                            "mesh_emu prep_multi slot={} args={:#x}+{} max={} {}",
                            item.slot_index,
                            item.args_base,
                            item.args_off,
                            m.safe_max,
                            item.dred_label.as_deref().unwrap_or("")
                        )
                    });
                    let prep_consts: [u32; 8] = [
                        m.safe_max,
                        m.stride,
                        item.cap,
                        item.max_primitives,
                        item.args_off,
                        m.count_off,
                        m.has_count,
                        0,
                    ];
                    l.SetComputeRoot32BitConstants(0, 8, prep_consts.as_ptr().cast(), 0);
                    l.SetComputeRootShaderResourceView(1, item.args_base);
                    l.SetComputeRootShaderResourceView(2, m.count_base);
                    l.SetComputeRootUnorderedAccessView(3, slot.indirect_va);
                    l.SetComputeRootUnorderedAccessView(4, slot.slot_map_va);
                    l.Dispatch(1, 1, 1);
                }
            }
        }

        if has_arena {
            if let Some(hdrs) = bufs.fast_hdr.as_ref() && n_pre_cs < pre_cs_buf.len() {
                // Order Phase 1 `INIT_ARENA`/`PREP_ARENA_BATCH` header writes before Phase 2 mesh CS atomics.
                pre_cs_buf[n_pre_cs] = Some((
                    &hdrs[arena_bank],
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                n_pre_cs += 1;
            }
            if has_arena_indirect && let Some(disps) = bufs.arena_dispatch.as_ref() && n_pre_cs < pre_cs_buf.len() {
                pre_cs_buf[n_pre_cs] = Some((
                    &disps[arena_bank],
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                ));
                n_pre_cs += 1;
            }
            if let Some(arenas) = bufs.fast_arena.as_ref() {
                let arena_before = list.mesh_emu_take_arena(arena_bank);
                if arena_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_pre_cs < pre_cs_buf.len() {
                    pre_cs_buf[n_pre_cs] = Some((
                        &arenas[arena_bank],
                        arena_before,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                    n_pre_cs += 1;
                }
            }
        }
        if has_fast_compacted && let Some(pool) = bufs.fast_ib_pool.as_ref() && n_pre_cs < pre_cs_buf.len() {
            // Order Phase 1 `INIT_FAST_COMPACT` header writes before Phase 2 mesh CS atomics.
            pre_cs_buf[n_pre_cs] = Some((
                pool,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            n_pre_cs += 1;
        }
        if has_batch_single && n_pre_cs < pre_cs_buf.len() {
            pre_cs_buf[n_pre_cs] = Some((
                &bufs.indirect_batch[batch_ind_bank],
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
            n_pre_cs += 1;
        }
        for item in items {
            if item.arena_draw.is_some() || item.direct_groups != 0 || can_batch_single(item) {
                continue;
            }
            let slot = bufs.slot(item.slot_index);
            if n_pre_cs < pre_cs_buf.len() {
                pre_cs_buf[n_pre_cs] = Some((
                    &slot.indirect,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                ));
                n_pre_cs += 1;
            }
            if item.multi.is_some() && n_pre_cs < pre_cs_buf.len() {
                pre_cs_buf[n_pre_cs] = Some((
                    &slot.slot_map,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ));
                n_pre_cs += 1;
            }
        }
    }

    let jumbo_slots = bufs.jumbo_slot_count();
    let mut jumbo_items: Vec<usize> = Vec::new();
    for (i, item) in items.iter().enumerate() {
        if item.jumbo_ord != u16::MAX {
            jumbo_items.push(i);
        }
    }
    let has_jumbo_refill = jumbo_slots >= 4 && jumbo_items.len() > jumbo_slots;

    // Queue all batch slots' `output` (-> UAV) and emit ONE combined barrier before Phase 2.
    // `indices_only` fast draws never touch `slot.output` in CS or VS, so skip its barrier!
    // Contiguous `fast_ib_pool` slots share ONE barrier instead of up to 116 per-slot barriers.
    // For half-ring jumbo refill, skip `jumbo_ord >= jumbo_slots` since jumbos `0..jumbo_slots`
    // already transition all physical jumbo slots once.
    if has_fast_pool_items && !has_fast_compacted && let Some(pool) = bufs.fast_ib_pool.as_ref() {
        let pool_before = list.mesh_emu_take_fast_pool(false);
        if pool_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_pre_cs < pre_cs_buf.len() {
            pre_cs_buf[n_pre_cs] = Some((pool, pool_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            n_pre_cs += 1;
        }
    }
    for item in items {
        if item.arena_draw.is_some() {
            continue;
        }
        if has_jumbo_refill && item.jumbo_ord != u16::MAX && usize::from(item.jumbo_ord) >= jumbo_slots {
            continue;
        }
        let slot = bufs.slot(item.slot_index);
        if !item.indices_only() {
            let out_before = list.mesh_emu_take_output(item.slot_index);
            if out_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_pre_cs < pre_cs_buf.len() {
                pre_cs_buf[n_pre_cs] = Some((
                    &slot.output,
                    out_before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                n_pre_cs += 1;
            }
        }
        if item.fast.is_some() && !slot.in_fast_pool {
            let ib_before = list.mesh_emu_take_compact(item.slot_index, true);
            if ib_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_pre_cs < pre_cs_buf.len() {
                pre_cs_buf[n_pre_cs] = Some((&slot.compact, ib_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
                n_pre_cs += 1;
            }
        }
    }
    // `slot.slot_map` is read by Phase 2 mesh CS (compute shader) when `has_multi`,
    // so never narrow `NON_PIXEL_SHADER_RESOURCE` to `VERTEX_SHADING` only when
    // multi-indirect slot maps are present in `pre_cs_buf`.
    sync_point(list, &pre_cs_buf[..n_pre_cs], Wait::None, !use_compact && !has_multi);

    // Phase 2 helper: dispatches a segment of mesh compute items sorted by `(cs_root, cs_pso)`.
    let dispatch_cs_segment = |cs_indices: &[usize]| {
        let mut cur_cs_root = 0usize;
        let mut cur_cs_pso = 0usize;
        let mut prev_cs: Option<&PendingMeshDraw> = None;
        let mut prev_cs_output = None;
        let mut prev_cs_address = None;
        let mut prev_cs_ib = None;
        unsafe {
            for &idx in cs_indices {
                let item = &items[idx];
                let root_raw = windows::core::Interface::as_raw(&*item.cs_root) as usize;
                let pso_raw = windows::core::Interface::as_raw(&*item.cs_pso) as usize;
                let same_root = cur_cs_root == root_raw;
                if !same_root {
                    l.SetComputeRootSignature(&*item.cs_root);
                    cur_cs_root = root_raw;
                    prev_cs = None;
                    prev_cs_output = None;
                    prev_cs_address = None;
                    prev_cs_ib = None;
                }
                if cur_cs_pso != pso_raw {
                    l.SetPipelineState(&*item.cs_pso);
                    cur_cs_pso = pso_raw;
                }
                let same = same_root && prev_cs.is_some_and(|p| same_stage_bindings(&p.cs_binding, &item.cs_binding));
                let previous = prev_cs.filter(|_| same_root && (delta || same)).map(|p| &p.cs_binding);
                if !same && let Some((param, vals)) = &item.cs_binding.user_data
                    && !previous.is_some_and(|p| same_user_data(p, &item.cs_binding))
                {
                    let s = vals.as_slice();
                    l.SetComputeRoot32BitConstants(*param, s.len() as u32, s.as_ptr().cast(), 0);
                }
                let previous_views = previous.map(|p| p.views.as_slice());
                for (i, view @ &(param, kind, va)) in item.cs_binding.views.as_slice().iter().enumerate().filter(|_| !same) {
                    if !changed_view(previous_views, i, view) {
                        continue;
                    }
                    match kind {
                        0 => l.SetComputeRootConstantBufferView(param, va),
                        2 => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: va }),
                        _ => l.SetComputeRootShaderResourceView(param, va),
                    }
                }
                if let Some(draw_idx) = item.arena_draw {
                    let out_uav_va = bufs.fast_arena_va[arena_bank];
                    let output = (item.cs_uav_param, out_uav_va);
                    if update_mesh_root(&mut prev_cs_output, output, delta && same_root) {
                        l.SetComputeRootUnorderedAccessView(item.cs_uav_param, out_uav_va);
                    }
                    if let Some(fast) = item.fast {
                        let hdr_va = bufs.fast_hdr_va[arena_bank] + u64::from(draw_idx) * ARENA_HDR_STRIDE;
                        let ib = (fast.cs_ib_param, hdr_va);
                        if update_mesh_root(&mut prev_cs_ib, ib, delta && same_root) {
                            l.SetComputeRootUnorderedAccessView(fast.cs_ib_param, hdr_va);
                        }
                    }
                    let address = (item.cs_base_param, item.direct_base, item.cs_map_param, bufs.dummy_srv_va);
                    if update_mesh_root(&mut prev_cs_address, address, delta && same_root) {
                        if let Some(base_param) = item.cs_base_param {
                            l.SetComputeRoot32BitConstant(base_param, item.direct_base, 0);
                        }
                        if let Some(map_param) = item.cs_map_param {
                            l.SetComputeRootShaderResourceView(map_param, bufs.dummy_srv_va);
                        }
                    }
                    prev_cs = Some(item);
                    if item.direct_groups != 0 {
                        note_dred(list, || {
                            format!(
                                "mesh_emu cs arena direct draw={} bank={} g={} {}",
                                draw_idx,
                                arena_bank,
                                item.direct_groups,
                                item.dred_label.as_deref().unwrap_or("")
                            )
                        });
                        l.Dispatch(item.direct_groups, 1, 1);
                    } else if let Some(disps) = bufs.arena_dispatch.as_ref() {
                        note_dred(list, || {
                            format!(
                                "mesh_emu cs arena indirect draw={} bank={} {}",
                                draw_idx,
                                arena_bank,
                                item.dred_label.as_deref().unwrap_or("")
                            )
                        });
                        l.ExecuteIndirect(
                            &bufs.dispatch_sig,
                            1,
                            &disps[arena_bank],
                            u64::from(draw_idx) * ARENA_DISPATCH_STRIDE,
                            None,
                            0,
                        );
                    }
                    continue;
                }
                let slot = bufs.slot(item.slot_index);
                let out_uav_va = if item.compacted() {
                    slot.compact_va + COMPACT_IB_OFFSET
                } else if item.indices_only() {
                    slot.compact_va
                } else {
                    slot.output_va
                };
                let output = (item.cs_uav_param, out_uav_va);
                if update_mesh_root(&mut prev_cs_output, output, delta && same_root) {
                    l.SetComputeRootUnorderedAccessView(item.cs_uav_param, out_uav_va);
                }
                if let Some(fast) = item.fast {
                    let ib_uav_va = if item.indices_only() && !item.compacted() {
                        bufs.dummy_uav_va
                    } else {
                        slot.compact_va
                    };
                    let ib = (fast.cs_ib_param, ib_uav_va);
                    if update_mesh_root(&mut prev_cs_ib, ib, delta && same_root) {
                        l.SetComputeRootUnorderedAccessView(fast.cs_ib_param, ib_uav_va);
                    }
                }
                let (cs_base, cs_map) = if item.multi.is_some() {
                    (larp_shader::emit::INDIRECT_SLOT_MAP_FLAG, slot.slot_map_va)
                } else {
                    (item.direct_base, bufs.dummy_srv_va)
                };
                let address = (item.cs_base_param, cs_base, item.cs_map_param, cs_map);
                if update_mesh_root(&mut prev_cs_address, address, delta && same_root) {
                    if let Some(base_param) = item.cs_base_param {
                        l.SetComputeRoot32BitConstant(base_param, cs_base, 0);
                    }
                    if let Some(map_param) = item.cs_map_param {
                        l.SetComputeRootShaderResourceView(map_param, cs_map);
                    }
                }
                prev_cs = Some(item);
                if item.direct_groups != 0 {
                    note_dred(list, || {
                        format!(
                            "mesh_emu cs direct slot={} out={:#x} g={} {}",
                            item.slot_index,
                            out_uav_va,
                            item.direct_groups,
                            item.dred_label.as_deref().unwrap_or("")
                        )
                    });
                    l.Dispatch(item.direct_groups, 1, 1);
                } else {
                    note_dred(list, || {
                        format!(
                            "mesh_emu cs indirect slot={} out={:#x} ind={:#x} {}",
                            item.slot_index,
                            out_uav_va,
                            slot.indirect_va,
                            item.dred_label.as_deref().unwrap_or("")
                        )
                    });
                    let use_batch_ind = !use_compact
                        && item.multi.is_none()
                        && item.cap <= 0xFFFF
                        && item.max_primitives <= 0x1FF
                        && usize::from(item.ind_index) < RING;
                    let (ind_res, ind_off) = if use_batch_ind {
                        (&bufs.indirect_batch[batch_ind_bank], u64::from(item.ind_index) * 64 + INDIRECT_DISPATCH_OFFSET)
                    } else {
                        (&slot.indirect, INDIRECT_DISPATCH_OFFSET)
                    };
                    l.ExecuteIndirect(
                        &bufs.dispatch_sig,
                        1,
                        ind_res,
                        ind_off,
                        None,
                        0,
                    );
                }
            }
        }
    };

    // Phase 2: All emulated mesh compute dispatches back-to-back, grouped by
    // `(cs_root, cs_pso)` to slash Compute PSO switches and root rebinds (all
    // dispatches in the batch are read-only on title memory and write disjoint
    // scratch slots; Phase 3 raster remains in exact title draw order).
    // When half-ring jumbo refill is active, only jumbos `0..jumbo_slots` run
    // here; jumbos `jumbo_slots..` are refilled in overlapping half-ring chunks
    // during Phase 3 rasterization.
    crate::cardzones::own(list, "mesh emulation compute");
    let mut cs_order = [0usize; MAX_BATCH_ITEMS];
    let mut n_cs_items = 0usize;
    for (i, item) in items.iter().enumerate().take(MAX_BATCH_ITEMS) {
        if has_jumbo_refill && item.jumbo_ord != u16::MAX && usize::from(item.jumbo_ord) >= jumbo_slots {
            continue;
        }
        cs_order[n_cs_items] = i;
        n_cs_items += 1;
    }
    cs_order[..n_cs_items].sort_by_key(|&i| {
        (
            windows::core::Interface::as_raw(&*items[i].cs_root) as usize,
            windows::core::Interface::as_raw(&*items[i].cs_pso) as usize,
            stage_locality_key(&items[i].cs_binding),
        )
    });
    dispatch_cs_segment(&cs_order[..n_cs_items]);

    // Transition touched `output` slots from UAV -> NON_PIXEL_SHADER_RESOURCE,
    // double-buffered arena from UAV -> INDEX_BUFFER + header UAV -> INDIRECT_ARGUMENT,
    // and fast `compact` slots / `fast_ib_pool` to read state in ONE call.
    let mut to_srv_buf: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; BARRIER_CAP] =
        [None; BARRIER_CAP];
    let mut n_srv = 0usize;
    if has_arena {
        if let Some(arenas) = bufs.fast_arena.as_ref() && n_srv < to_srv_buf.len() {
            to_srv_buf[n_srv] = Some((
                &arenas[arena_bank],
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDEX_BUFFER,
            ));
            n_srv += 1;
        }
        if let Some(hdrs) = bufs.fast_hdr.as_ref() && n_srv < to_srv_buf.len() {
            to_srv_buf[n_srv] = Some((
                &hdrs[arena_bank],
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
            n_srv += 1;
        }
    }
    if has_fast_pool_items && let Some(pool) = bufs.fast_ib_pool.as_ref() {
        let read_state = if has_fast_compacted {
            COMPACT_READ_STATE
        } else {
            D3D12_RESOURCE_STATE_INDEX_BUFFER
        };
        to_srv_buf[n_srv] = Some((pool, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, read_state));
        n_srv += 1;
    }
    for item in items {
        if item.arena_draw.is_some() {
            continue;
        }
        if has_jumbo_refill && item.jumbo_ord != u16::MAX && usize::from(item.jumbo_ord) >= jumbo_slots {
            continue;
        }
        let slot = bufs.slot(item.slot_index);
        if !item.indices_only() && n_srv < to_srv_buf.len() {
            to_srv_buf[n_srv] = Some((
                &slot.output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            n_srv += 1;
        }
        if item.fast.is_some() && !slot.in_fast_pool && n_srv < to_srv_buf.len() {
            to_srv_buf[n_srv] = Some((
                &slot.compact,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDEX_BUFFER,
            ));
            n_srv += 1;
        }
    }
    sync_point(list, &to_srv_buf[..n_srv], Wait::None, !use_compact);

    // Phase 2.5: Compact non-culled primitive indices into `slot.compact` (`IndexBuffer`
    // + `D3D12_DRAW_INDEXED_ARGUMENTS`) so 60-80% culled triangles never enter IA/VS.
    if use_compact {
        crate::cardzones::own(list, "mesh emulation compact");
        sync_point(list, &[], Wait::Compute, false);
        let max_compact_indices = ((bufs.compact_bytes - COMPACT_IB_OFFSET) / 4) as u32;
        unsafe {
            l.SetComputeRootSignature(&bufs.compact_root);
            l.SetPipelineState(&bufs.compact_pso);
            for item in items {
                let slot = bufs.slot(item.slot_index);
                let consts: [u32; 4] = [
                    item.max_primitives,
                    item.group_bytes,
                    max_compact_indices,
                    0,
                ];
                l.SetComputeRoot32BitConstants(0, 4, consts.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, slot.output_va);
                l.SetComputeRootUnorderedAccessView(2, slot.compact_va);
                note_dred(list, || format!(
                    "mesh_emu compact slot={} out={:#x} comp={:#x} {}",
                    slot.index, slot.output_va, slot.compact_va,
                    item.dred_label.as_deref().unwrap_or("")
                ));
                if item.direct_groups != 0 {
                    let total_prims = item.direct_groups.saturating_mul(item.max_primitives);
                    let groups = total_prims.div_ceil(128);
                    if groups > 0 {
                        l.Dispatch(groups, 1, 1);
                    }
                } else {
                    l.ExecuteIndirect(
                        &bufs.dispatch_sig,
                        1,
                        &slot.indirect,
                        INDIRECT_COMPACT_DISPATCH_OFFSET,
                        None,
                        0,
                    );
                }
            }
        }

        let mut to_comp_read: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; RING] =
            [None; RING];
        let mut n_comp = 0usize;
        for item in items {
            let slot = bufs.slot(item.slot_index);
            if n_comp < RING {
                to_comp_read[n_comp] = Some((
                    &slot.compact,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    COMPACT_READ_STATE,
                ));
                n_comp += 1;
            }
        }
        sync_point(list, &to_comp_read[..n_comp], Wait::None, false);
    }

    // Phase 3: All unpack-VS + PS graphics draws back-to-back.
    crate::cardzones::own(list, "mesh emulation raster");
    // Stably sort contiguous same-class commutative runs (class 1 depth-only,
    // class 2 Z-prepass opaque_eq, class 3 windowed opaque_dw G-buffer) with no
    // intervening OM change or jumbo refill by `(gfx_root, gfx_pso, arena_draw.is_none())`.
    let mut phase3_order = [0usize; MAX_BATCH_ITEMS];
    let phase3_len = items.len().min(MAX_BATCH_ITEMS);
    for (slot, idx) in phase3_order[..phase3_len].iter_mut().enumerate() {
        *idx = slot;
    }
    if phase3_len >= 2 && items.len() <= MAX_BATCH_ITEMS {
        sort_commutative_runs(
            &mut phase3_order[..phase3_len],
            |i| {
                let it = &items[i];
                if !it.pre_om.is_empty() || (has_jumbo_refill && it.jumbo_ord != u16::MAX) {
                    return None;
                }
                match it.phase3_class {
                    1..=3 => Some(it.phase3_class),
                    _ => None,
                }
            },
            |i| {
                (
                    windows::core::Interface::as_raw(&*items[i].gfx_root) as usize,
                    windows::core::Interface::as_raw(&*items[i].gfx_pso) as usize,
                    items[i].arena_draw.is_none(),
                    gfx_locality_key(&items[i].gfx_bindings),
                )
            },
        );
    }
    let mut cur_gfx_root = 0usize;
    let mut cur_gfx_pso = 0usize;
    let mut prev_gfx: Option<&PendingMeshDraw> = None;
    let mut prev_gfx_output = None;
    let mut prev_gfx_address = None;
    let mut arena_ib_bound = false;
    let ib_bytes = (bufs.compact_bytes - COMPACT_IB_OFFSET) as u32;
    let half_jumbo = jumbo_slots / 2;
    let mut jumbo_in_srv = jumbo_slots;
    let mut jumbo_dispatched = jumbo_slots;
    let mut jumbo_drawn = 0usize;
    let mut p3_pso_sw = 0u64;
    let mut p3_root_sw = 0u64;
    let mut p3_cls = [0u64; 5];
    unsafe {
        l.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        for item_pos in 0..items.len() {
            let item = &items[if items.len() <= MAX_BATCH_ITEMS { phase3_order[item_pos] } else { item_pos }];
            p3_cls[usize::from(item.phase3_class).min(4)] += 1;
            if has_jumbo_refill && item.jumbo_ord != u16::MAX {
                let ord = usize::from(item.jumbo_ord);
                let next_chunk = (jumbo_items.len() - jumbo_dispatched).min(half_jumbo);
                let can_dispatch_next = next_chunk > 0
                    && jumbo_drawn + jumbo_slots >= jumbo_dispatched + next_chunk;
                let must_make_srv = ord >= jumbo_in_srv;
                if can_dispatch_next || must_make_srv {
                    let mut refill_barriers: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; RING] =
                        [None; RING];
                    let mut n_refill = 0usize;
                    if jumbo_in_srv < jumbo_dispatched {
                        for &ji in &jumbo_items[jumbo_in_srv..jumbo_dispatched] {
                            let s = bufs.slot(items[ji].slot_index);
                            if n_refill < refill_barriers.len() {
                                refill_barriers[n_refill] = Some((
                                    &s.output,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                                n_refill += 1;
                            }
                        }
                        jumbo_in_srv = jumbo_dispatched;
                    }
                    if can_dispatch_next {
                        for &ji in &jumbo_items[jumbo_dispatched..jumbo_dispatched + next_chunk] {
                            let s = bufs.slot(items[ji].slot_index);
                            if n_refill < refill_barriers.len() {
                                refill_barriers[n_refill] = Some((
                                    &s.output,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                ));
                                n_refill += 1;
                            }
                        }
                    }
                    if n_refill > 0 {
                        sync_point(list, &refill_barriers[..n_refill], Wait::None, !use_compact);
                    }
                    if can_dispatch_next {
                        let mut seg = [0usize; RING];
                        let seg_slice = &mut seg[..next_chunk];
                        seg_slice.copy_from_slice(&jumbo_items[jumbo_dispatched..jumbo_dispatched + next_chunk]);
                        seg_slice.sort_by_key(|&i| {
                            (
                                windows::core::Interface::as_raw(&*items[i].cs_root) as usize,
                                windows::core::Interface::as_raw(&*items[i].cs_pso) as usize,
                                stage_locality_key(&items[i].cs_binding),
                            )
                        });
                        dispatch_cs_segment(seg_slice);
                        jumbo_dispatched += next_chunk;
                        cur_gfx_pso = 0;
                        prev_gfx = None;
                        prev_gfx_output = None;
                        prev_gfx_address = None;
                    }
                }
            }
            if !item.pre_om.is_empty() {
                apply_om(list, &item.pre_om);
            }
            let root_raw = windows::core::Interface::as_raw(&*item.gfx_root) as usize;
            let pso_raw = windows::core::Interface::as_raw(&*item.gfx_pso) as usize;
            let same_root = cur_gfx_root == root_raw;
            if !same_root {
                l.SetGraphicsRootSignature(&*item.gfx_root);
                cur_gfx_root = root_raw;
                p3_root_sw += 1;
                prev_gfx = None;
                prev_gfx_output = None;
                prev_gfx_address = None;
            }
            if cur_gfx_pso != pso_raw {
                l.SetPipelineState(&*item.gfx_pso);
                cur_gfx_pso = pso_raw;
                p3_pso_sw += 1;
            }
            let stages = item.gfx_bindings.as_slice();
            let same = same_root && prev_gfx.is_some_and(|p| same_gfx_bindings(&p.gfx_bindings, &item.gfx_bindings));
            let previous = prev_gfx.filter(|p| same_root && (delta || same) && p.gfx_bindings.as_slice().len() == stages.len())
                .map(|p| p.gfx_bindings.as_slice());
            for (index, stage) in stages.iter().enumerate().filter(|_| !same) {
                let prior = previous.and_then(|p| p.get(index));
                if let Some((param, vals)) = &stage.user_data
                    && !prior.is_some_and(|p| same_user_data(p, stage))
                {
                    let s = vals.as_slice();
                    l.SetGraphicsRoot32BitConstants(*param, s.len() as u32, s.as_ptr().cast(), 0);
                }
                let previous_views = prior.map(|p| p.views.as_slice());
                for (i, view @ &(param, kind, va)) in stage.views.as_slice().iter().enumerate() {
                    if !changed_view(previous_views, i, view) {
                        continue;
                    }
                    match kind {
                        0 => l.SetGraphicsRootConstantBufferView(param, va),
                        2 => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: va }),
                        _ => l.SetGraphicsRootShaderResourceView(param, va),
                    }
                }
            }
            if let Some(draw_idx) = item.arena_draw {
                let output = (item.gfx_srv_param, bufs.dummy_srv_va);
                if update_mesh_root(&mut prev_gfx_output, output, delta && same_root) {
                    l.SetGraphicsRootShaderResourceView(item.gfx_srv_param, bufs.dummy_srv_va);
                }
                if let Some(fast) = item.fast {
                    let address = (fast.gfx_base_param, item.direct_base, fast.gfx_map_param, bufs.dummy_srv_va);
                    if update_mesh_root(&mut prev_gfx_address, address, delta && same_root) {
                        l.SetGraphicsRoot32BitConstant(fast.gfx_base_param, item.direct_base, 0);
                        l.SetGraphicsRootShaderResourceView(fast.gfx_map_param, bufs.dummy_srv_va);
                    }
                }
                prev_gfx = Some(item);
                if skip_draw() {
                    continue;
                }
                if !arena_ib_bound {
                    l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: bufs.fast_arena_va[arena_bank],
                        SizeInBytes: bufs.fast_arena_bytes as u32,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                    }));
                    arena_ib_bound = true;
                }
                if let Some(hdrs) = bufs.fast_hdr.as_ref() {
                    note_dred(list, || format!(
                        "mesh fast arena draw={} bank={} {}",
                        draw_idx, arena_bank,
                        item.dred_label.as_deref().unwrap_or("")
                    ));
                    l.ExecuteIndirect(
                        &bufs.draw_indexed_sig,
                        1,
                        &hdrs[arena_bank],
                        u64::from(draw_idx) * ARENA_HDR_STRIDE,
                        None,
                        0,
                    );
                }
                continue;
            }
            let slot = bufs.slot(item.slot_index);
            let out_srv_va = if item.indices_only() { bufs.dummy_srv_va } else { slot.output_va };
            let output = (item.gfx_srv_param, out_srv_va);
            if update_mesh_root(&mut prev_gfx_output, output, delta && same_root) {
                l.SetGraphicsRootShaderResourceView(item.gfx_srv_param, out_srv_va);
            }
            if let Some(fast) = item.fast {
                let (gfx_base, gfx_map) = if item.multi.is_some() {
                    (larp_shader::emit::INDIRECT_SLOT_MAP_FLAG, slot.slot_map_va)
                } else {
                    (item.direct_base, bufs.dummy_srv_va)
                };
                let address = (fast.gfx_base_param, gfx_base, fast.gfx_map_param, gfx_map);
                if update_mesh_root(&mut prev_gfx_address, address, delta && same_root) {
                    l.SetGraphicsRoot32BitConstant(fast.gfx_base_param, gfx_base, 0);
                    l.SetGraphicsRootShaderResourceView(fast.gfx_map_param, gfx_map);
                }
            } else {
                prev_gfx_address = None;
            }
            prev_gfx = Some(item);
            if has_jumbo_refill && item.jumbo_ord != u16::MAX {
                jumbo_drawn += 1;
            }
            if skip_draw() {
                continue;
            }
            if let Some(fast) = item.fast {
                if fast.compacted {
                    arena_ib_bound = false;
                    l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: slot.compact_va + COMPACT_IB_OFFSET,
                        SizeInBytes: slot.compact_bytes.saturating_sub(COMPACT_IB_OFFSET) as u32,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                    }));
                    note_dred(list, || format!(
                        "mesh fast compacted draw slot={} ib={:#x} off={} {}",
                        item.slot_index, slot.compact_va, slot.compact_offset,
                        item.dred_label.as_deref().unwrap_or("")
                    ));
                    l.ExecuteIndirect(
                        &bufs.draw_indexed_sig,
                        1,
                        &slot.compact,
                        slot.compact_offset,
                        None,
                        0,
                    );
                } else {
                    let groups = if item.direct_groups != 0 { item.direct_groups } else { item.cap };
                    if fast.indexed {
                        arena_ib_bound = false;
                        l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                            BufferLocation: slot.compact_va,
                            SizeInBytes: groups * item.max_primitives * 12,
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        }));
                    }
                    note_dred(list, || format!(
                        "mesh fast draw batched slot={} out={:#x} ib={:#x} groups={} indexed={} {}",
                        item.slot_index, slot.output_va, slot.compact_va, item.direct_groups, fast.indexed,
                        item.dred_label.as_deref().unwrap_or("")
                    ));
                    let use_batch_ind = !use_compact
                        && item.direct_groups == 0
                        && item.multi.is_none()
                        && item.cap <= 0xFFFF
                        && item.max_primitives <= 0x1FF
                        && usize::from(item.ind_index) < RING;
                    let (ind_res, ind_draw_off) = if use_batch_ind {
                        (&bufs.indirect_batch[batch_ind_bank], u64::from(item.ind_index) * 64 + INDIRECT_DRAW_OFFSET)
                    } else {
                        (&slot.indirect, INDIRECT_DRAW_OFFSET)
                    };
                    match (item.direct_groups != 0, fast.indexed) {
                        (true, true) => l.DrawIndexedInstanced(item.direct_groups * item.max_primitives * 3, 1, 0, 0, 0),
                        (true, false) => l.DrawInstanced(item.direct_groups * item.max_primitives * 3, 1, 0, 0),
                        (false, true) => l.ExecuteIndirect(&bufs.draw_indexed_sig, 1, ind_res, ind_draw_off, None, 0),
                        (false, false) => l.ExecuteIndirect(&bufs.draw_sig, 1, ind_res, ind_draw_off, None, 0),
                    }
                }
            } else if use_compact {
                arena_ib_bound = false;
                note_dred(list, || {
                    format!(
                        "mesh_emu draw compact slot={} out={:#x} comp={:#x} {}",
                        item.slot_index,
                        slot.output_va,
                        slot.compact_va,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                let ibv = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: slot.compact_va + COMPACT_IB_OFFSET,
                    SizeInBytes: ib_bytes,
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                };
                l.IASetIndexBuffer(Some(&ibv));
                l.ExecuteIndirect(
                    &bufs.draw_indexed_sig,
                    1,
                    &slot.compact,
                    0,
                    None,
                    0,
                );
            } else if item.direct_groups != 0 {
                note_dred(list, || {
                    format!(
                        "mesh_emu draw direct slot={} out={:#x} groups={} vertices={} {}",
                        item.slot_index,
                        slot.output_va,
                        item.direct_groups,
                        item.direct_groups * item.max_primitives * 3,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                l.DrawInstanced(item.direct_groups * item.max_primitives * 3, 1, 0, 0);
            } else {
                note_dred(list, || {
                    format!(
                        "mesh_emu draw indirect slot={} out={:#x} ind={:#x} cap={} max_prims={} stride={} {}",
                        item.slot_index,
                        slot.output_va,
                        slot.indirect_va,
                        item.cap,
                        item.max_primitives,
                        item.group_bytes,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                let use_batch_ind = !use_compact
                    && item.multi.is_none()
                    && item.cap <= 0xFFFF
                    && item.max_primitives <= 0x1FF
                    && usize::from(item.ind_index) < RING;
                let (ind_res, ind_draw_off) = if use_batch_ind {
                    (&bufs.indirect_batch[batch_ind_bank], u64::from(item.ind_index) * 64 + INDIRECT_DRAW_OFFSET)
                } else {
                    (&slot.indirect, INDIRECT_DRAW_OFFSET)
                };
                l.ExecuteIndirect(
                    &bufs.draw_sig,
                    1,
                    ind_res,
                    ind_draw_off,
                    None,
                    0,
                );
            }
        }
    }
    STAT_P3_DRAWS.fetch_add(items.len() as u64, Ordering::Relaxed);
    STAT_P3_PSO_SWITCH.fetch_add(p3_pso_sw, Ordering::Relaxed);
    STAT_P3_ROOT_SWITCH.fetch_add(p3_root_sw, Ordering::Relaxed);
    for (slot, &cnt) in STAT_P3_CLASS.iter().zip(&p3_cls) {
        if cnt > 0 {
            slot.fetch_add(cnt, Ordering::Relaxed);
        }
    }
    if !tail_om.is_empty() {
        apply_om(list, tail_om);
    }
}

/// Whether `flush_batch`'s barriers name the stages they order (`LARP_MESH_EMU_SYNC=precise`;
/// `legacy` or unset: the legacy `ResourceBarrier` transitions and null UAV barriers as before).
/// A legacy barrier names no stage, so the driver waits for all the work before it, the raster of
/// earlier batches too: some three drains a flush, about 2,000 flushes a frame on an RX 5500 XT.
/// Precise, each flush's transitions become one enhanced `Barrier` of buffer barriers whose
/// stages come from the states (our compute passes write the slots, our vertex shader reads
/// `output`, indirect draws read `indirect`), and the null UAV barriers become global barriers
/// from compute (and copies, for the title's arguments) to compute. Ported from LumeGX-RDNA1
/// `LARP_MESH_RECORDS_SYNC` (`crate::meshrecords::precise_on` there: the street from 12.0 to
/// 13.5 fps on an RX 5700 XT). The slots' legacy state tracking is kept as it is, so the list's
/// close still returns them to `COMMON` with legacy transitions.
pub(crate) fn precise_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = precise_sync_for(std::env::var("LARP_MESH_EMU_SYNC").ok().as_deref());
        tracing::info!(on, "mesh_emu: barriers that name the stages they order (LARP_MESH_EMU_SYNC=precise)");
        on
    })
}

fn precise_sync_for(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("precise")
    })
}

/// What a sync point in `flush_batch` waits for besides its transitions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Wait {
    None,
    /// The title's indirect arguments (written by its compute passes or copies) before a
    /// compute pass of ours reads them as a shader resource.
    TitleArgs,
    /// Our compute passes' unordered access writes before later compute passes.
    Compute,
}

type SlotTransition<'a> = Option<(&'a ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>;

/// The transitions `items` and the wait `wait`, legacy or precise ([`precise_sync`]).
/// When `vs_only` is true (`!use_compact`), `NON_PIXEL_SHADER_RESOURCE` maps to
/// `D3D12_BARRIER_SYNC_VERTEX_SHADING` instead of `SYNC_NON_PIXEL_SHADING` so vertex
/// reads never serialize unrelated compute work on RDNA 1.
fn sync_point(list: &crate::host::HostList, items: &[SlotTransition], wait: Wait, vs_only: bool) {
    if precise_sync() && precise_barriers(list, items, wait, vs_only) {
        return;
    }
    transitions_opt(&list.list, items);
    if wait != Wait::None {
        uav_barrier_all(&list.list);
    }
}

/// Immediate-path wrapper around [`sync_point`] so non-batched mesh draws also use
/// stage-scoped enhanced barriers under `LARP_MESH_EMU_SYNC=precise` instead of
/// full-pipeline legacy WFI drains.
pub(crate) fn sync_transitions(
    list: &crate::host::HostList,
    items: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
    wait_title_args: bool,
) {
    let mut buf: [SlotTransition<'_>; 4] = [None; 4];
    let n = items.len().min(buf.len());
    for i in 0..n {
        buf[i] = Some(items[i]);
    }
    sync_point(
        list,
        &buf[..n],
        if wait_title_args { Wait::TitleArgs } else { Wait::None },
        true,
    );
}

/// Stage-scoped release barrier at command list close under `LARP_MESH_EMU_SYNC=precise`:
/// orders prior VS/IA/Indirect reads of `mesh_emu` slots before the next list's Compute
/// writes without stalling Pixel Shaders or ROPs (and with zero heap allocation).
pub(crate) fn sync_release_to_compute(
    list: &crate::host::HostList,
    items: &[Option<(&ID3D12Resource, D3D12_RESOURCE_STATES)>],
) -> bool {
    if !precise_sync() {
        return false;
    }
    if items.is_empty() {
        return true;
    }
    let mut buffers: [std::mem::MaybeUninit<D3D12_BUFFER_BARRIER>; BARRIER_CAP] =
        [const { std::mem::MaybeUninit::uninit() }; BARRIER_CAP];
    let mut n = 0usize;
    for &(res, before) in items.iter().flatten() {
        let Some((sync_before, access_before)) = enhanced_state_mode(before, true, true) else {
            return false;
        };
        if n >= buffers.len() {
            return false;
        }
        buffers[n].write(D3D12_BUFFER_BARRIER {
            SyncBefore: sync_before,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: access_before,
            AccessAfter: D3D12_BARRIER_ACCESS_NO_ACCESS,
            // SAFETY: borrowed pointer to `&'static Buffers` slot resource.
            pResource: unsafe { std::mem::transmute_copy(res) },
            Offset: 0,
            Size: u64::MAX,
        });
        n += 1;
    }
    if n > 0 {
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: n as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buffers.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
            },
        };
        // SAFETY: open list7; `buffers[..n]` and `group` outlive the call.
        unsafe { list.list7.Barrier(&[group]) };
    }
    true
}

/// The enhanced form of a legacy state of a mesh_emu slot buffer.
fn enhanced_state(state: D3D12_RESOURCE_STATES, before: bool) -> Option<(D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS)> {
    enhanced_state_mode(state, before, false)
}

fn enhanced_state_mode(
    state: D3D12_RESOURCE_STATES,
    before: bool,
    vs_only: bool,
) -> Option<(D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS)> {
    if state == D3D12_RESOURCE_STATE_COMMON {
        return before.then_some((D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS));
    }
    let sr_sync = if vs_only {
        D3D12_BARRIER_SYNC_VERTEX_SHADING
    } else {
        D3D12_BARRIER_SYNC_NON_PIXEL_SHADING
    };
    let forms = [
        (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
        (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, sr_sync, D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
        (D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
        (D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_ACCESS_INDEX_BUFFER),
        (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE),
        (D3D12_RESOURCE_STATE_COPY_DEST, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST),
    ];
    let mut left = state.0;
    let mut sync = 0;
    let mut access = 0;
    for (s, y, a) in forms {
        if left & s.0 != 0 {
            left &= !s.0;
            sync |= y.0;
            access |= a.0;
        }
    }
    (left == 0).then_some((D3D12_BARRIER_SYNC(sync), D3D12_BARRIER_ACCESS(access)))
}

/// [`sync_point`] as one enhanced `Barrier` (zero heap allocation); false if a state has no
/// enhanced form here, for the legacy path to record instead.
fn precise_barriers(list: &crate::host::HostList, items: &[SlotTransition], wait: Wait, vs_only: bool) -> bool {
    let mut buffers: [std::mem::MaybeUninit<D3D12_BUFFER_BARRIER>; BARRIER_CAP] =
        [const { std::mem::MaybeUninit::uninit() }; BARRIER_CAP];
    let mut n_buf = 0usize;
    for &(res, before, after) in items.iter().flatten() {
        if before == after && before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            continue;
        }
        let (Some((sync_before, access_before)), Some((sync_after, access_after))) =
            (enhanced_state_mode(before, true, vs_only), enhanced_state_mode(after, false, vs_only))
        else {
            return false;
        };
        if n_buf >= buffers.len() {
            return false;
        }
        buffers[n_buf].write(D3D12_BUFFER_BARRIER {
            SyncBefore: sync_before,
            SyncAfter: sync_after,
            AccessBefore: access_before,
            AccessAfter: access_after,
            // SAFETY: a borrowed pointer the barrier never releases; the slot buffers live in
            // `&'static Buffers`.
            pResource: unsafe { std::mem::transmute_copy(res) },
            Offset: 0,
            Size: u64::MAX,
        });
        n_buf += 1;
    }
    let global = match wait {
        Wait::None => None,
        Wait::TitleArgs => Some(D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0),
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0),
            AccessAfter: D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0),
        }),
        Wait::Compute => Some(D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0),
        }),
    };
    let mut groups: [std::mem::MaybeUninit<D3D12_BARRIER_GROUP>; 2] = [const { std::mem::MaybeUninit::uninit() }; 2];
    let mut count = 0usize;
    if let Some(g) = global.as_ref() {
        groups[count].write(D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: g },
        });
        count += 1;
    }
    if n_buf > 0 {
        groups[count].write(D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: n_buf as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buffers.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
            },
        });
        count += 1;
    }
    if count > 0 {
        // SAFETY: an open list; `groups[..count]` are initialized and point at `global` and
        // `buffers[..n_buf]`, which outlive the call.
        unsafe {
            let slice = std::slice::from_raw_parts(groups.as_ptr().cast::<D3D12_BARRIER_GROUP>(), count);
            list.list7.Barrier(slice);
        }
    }
    true
}

/// Stack-backed batch transition helper used by `flush_batch` (zero heap allocs).
fn transitions_opt(
    list: &ID3D12GraphicsCommandList,
    items: &[Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>],
) {
    if items.is_empty() {
        return;
    }
    let mut stack: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; BARRIER_CAP] =
        [const { std::mem::MaybeUninit::uninit() }; BARRIER_CAP];
    let mut count = 0usize;
    let flush = |stack: &[std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>], count: &mut usize| {
        if *count == 0 {
            return;
        }
        // SAFETY: `stack[..*count]` are initialized `D3D12_RESOURCE_BARRIER`s borrowing live resources.
        unsafe {
            let slice = std::slice::from_raw_parts(stack.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), *count);
            list.ResourceBarrier(slice);
        }
        *count = 0;
    };
    for entry in items {
        let Some((res, before, after)) = *entry else {
            continue;
        };
        if before == after {
            if before == D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                if count == RING * 4 {
                    flush(&stack, &mut count);
                }
                stack[count].write(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(res) }),
                        }),
                    },
                });
                count += 1;
            }
            continue;
        }
        if count == RING * 4 {
            flush(&stack, &mut count);
        }
        stack[count].write(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: `res` is borrowed for the full duration of `ResourceBarrier`
                    // (and lives in `&'static Buffers`); `ManuallyDrop` ensures we neither
                    // AddRef nor Release on the hot path.
                    pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(res) }),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        });
        count += 1;
    }
    flush(&stack, &mut count);
}

/// Emits a global UAV barrier (`pResource = null`) to flush all prior UAV
/// writes on the command list. Valid regardless of individual buffer heap types.
pub(crate) fn uav_barrier_all(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: valid global UAV barrier on an open command list.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Emits a UAV barrier on `resource` ONLY if it was created with
/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`. Calling `ResourceBarrier(UAV)`
/// on an upload-heap buffer makes `ID3D12GraphicsCommandList::Close()` fail
/// with `E_FAIL (0x80004005)`.
#[allow(dead_code)]
pub(crate) fn uav_barrier_if_uav(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource) {
    // SAFETY: live D3D12 resource.
    let flags = unsafe { resource.GetDesc() }.Flags;
    if (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0 {
        return;
    }
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    };
    // SAFETY: `resource` is alive for the duration of this call; `ManuallyDrop`
    // avoids double-releasing the borrowed reference.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Emits up to 3 resource state transitions in a single `ResourceBarrier` call.
pub(crate) fn transitions(
    list: &ID3D12GraphicsCommandList,
    items: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
) {
    let mut barriers = Vec::with_capacity(items.len());
    for &(resource, before, after) in items {
        if before == after {
            continue;
        }
        barriers.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(resource) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        });
    }
    if !barriers.is_empty() {
        // SAFETY: all resources are alive for the duration of this call.
        unsafe { list.ResourceBarrier(&barriers) };
    }
}

/// Emits a resource state transition on `resource` if `before != after`.
pub(crate) fn transition(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    if before == after {
        return;
    }
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    // SAFETY: `resource` is alive for the duration of this call; `ManuallyDrop`
    // avoids double-releasing the borrowed reference.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Compute shader that turns an indirect `DispatchMesh` argument buffer (and
/// optional count buffer) into a single `Dispatch(emitted, 1, 1)` +
/// `DrawInstanced(emitted * max_primitives * 3, 1, 0, 0)` pair, while filling
/// `slot_map[slot]` with each group's original `SV_GroupID.x`.
const PREP_SOURCE: &str = r#"
cbuffer PrepArgs : register(b0) {
    uint max_cmds;
    uint stride_bytes;
    uint group_cap;
    uint max_primitives;
    uint args_offset;
    uint count_offset;
    uint has_count_buf;
    uint dispatch_arg_offset;
};

ByteAddressBuffer args_buf  : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer out_ind : register(u0);
RWByteAddressBuffer slot_map: register(u1);

[numthreads(1, 1, 1)]
void main() {
    // Fast path for single-record indirect mesh dispatches without a count
    // buffer (nearly 100% of GTA VI's indirect mesh draws): no loop and no
    // slot_map writes 鈥?the mesh CS uses local_group directly (base_group = 0).
    if (max_cmds == 1u && has_count_buf == 0u) {
        uint gx = args_buf.Load(args_offset + dispatch_arg_offset);
        uint emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
        out_ind.Store3(0, uint3(emitted, 1, 1));
        out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
        out_ind.Store(32, 0u);
        return;
    }
    uint num_cmds = min(max_cmds, 4096u);
    if (has_count_buf != 0) {
        uint c = count_buf.Load(count_offset);
        if (c < num_cmds) num_cmds = c;
    }
    uint emitted = 0;
    for (uint i = 0; i < num_cmds && emitted < group_cap; ++i) {
        uint base = args_offset + i * stride_bytes + dispatch_arg_offset;
        // The console supplies only X for indirect mesh dispatches; unfilled
        // slots can hold X > 65535 (see indirect.rs).
        uint gx = args_buf.Load(base);
        if (gx == 0 || gx > 65535u) continue;
        for (uint g = 0; g < gx && emitted < group_cap; ++g) {
            slot_map.Store(emitted * 4, g);
            emitted++;
        }
    }
    out_ind.Store3(0, uint3(emitted, 1, 1));
    out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
    out_ind.Store(32, 0u);
}
"#;

/// Minimal compute shader for single-record indirect mesh dispatches without a
/// count buffer (`safe_max == 1 && counter.is_none()`). Does NOT bind
/// `count_buf` or `slot_map`, avoiding any implicit state promotion of
/// `slot.slot_map` and cutting root-binding overhead.
const PREP_FAST_SOURCE: &str = r#"
cbuffer PrepFastArgs : register(b0) {
    uint group_cap;
    uint max_primitives;
    uint args_offset;
    uint _pad;
};

ByteAddressBuffer args_buf  : register(t0);
RWByteAddressBuffer out_ind : register(u0);

[numthreads(1, 1, 1)]
void main() {
    uint gx = args_buf.Load(args_offset);
    uint emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
    out_ind.Store3(0, uint3(emitted, 1, 1));
    out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
    out_ind.Store(32, 0u);
}
"#;

/// Single-wave batched `PREP_FAST`: prepares up to 26 `single_fast` indirect draws
/// sharing one `args_buf` in a single `[numthreads(32,1,1)] Dispatch(1,1,1)` launch
/// into the contiguous `indirect_batch` ring (`64 B` stride per slot).
/// Each lane picks its item with constant `items[k]` indices: the RX 5500 XT driver
/// (32.0.21045) treats a per-lane dynamic index into the root constants as uniform,
/// so every slot after the first two was left unwritten.
const PREP_FAST_BATCH_SOURCE: &str = r#"
cbuffer PrepFastBatchArgs : register(b0) {
    uint4 header;
    uint4 items[13];
};

ByteAddressBuffer args_buf  : register(t0);
RWByteAddressBuffer out_ind : register(u0);

[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    if (i >= header.x) return;
    uint pair = i >> 1u;
    uint4 v = items[0];
    [unroll] for (uint k = 1u; k < 13u; ++k) {
        v = (pair == k) ? items[k] : v;
    }
    uint packed = ((i & 1u) == 0u) ? v.x : v.z;
    uint args_offset = ((i & 1u) == 0u) ? v.y : v.w;
    uint slot_index = packed & 127u;
    uint max_primitives = (packed >> 7u) & 511u;
    uint group_cap = (packed >> 16u) & 65535u;
    uint gx = args_buf.Load(args_offset);
    uint emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
    uint base = slot_index * 64u;
    out_ind.Store3(base, uint3(emitted, 1u, 1u));
    out_ind.Store4(base + 16u, uint4(emitted * max_primitives * 3u, 1u, 0u, 0u));
    out_ind.Store(base + 32u, 0u);
}
"#;

/// Single-dispatch Phase-1 initializer for up to 64 compacted `fast_ib_pool`
/// slots: writes `D3D12_DRAW_INDEXED_ARGUMENTS {0, 1, 0, 0, 0}` at byte 0 of
/// every slot whose bit is set in `(mask_lo, mask_hi)`. Uses only scalar bit
/// shifts (zero dynamic root-constant array indexing) for RX 5500 XT safety.
const INIT_FAST_COMPACT_SOURCE: &str = r#"
cbuffer InitFastCompactArgs : register(b0) {
    uint mask_lo;
    uint mask_hi;
    uint base_offset;
    uint stride_bytes;
};

RWByteAddressBuffer pool : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    uint word = (i < 32u) ? mask_lo : mask_hi;
    if (((word >> (i & 31u)) & 1u) == 0u) return;
    uint off = base_offset + i * stride_bytes;
    pool.Store4(off, uint4(0u, 1u, 0u, 0u));
    pool.Store(off + 16u, 0u);
}
"#;

/// Phase-1 initializer for the double-buffered linear arena (`fast_hdr[bank]`):
/// optionally resets the 32-bit linear allocator cursor at `header.w` to `header.z`
/// (`direct_total_indices`) and writes up to 26 direct compacted draw headers
/// `D3D12_DRAW_INDEXED_ARGUMENTS {0, 1, start_idx, 0, 0}` at `draw_idx * 32`.
/// Uses unrolled constant `items[k]` selection for RX 5500 XT driver safety.
const INIT_ARENA_SOURCE: &str = r#"
cbuffer InitArenaArgs : register(b0) {
    uint4 header;
    uint4 items[13];
};

RWByteAddressBuffer out_hdr : register(u0);

[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    if (i == 0u && header.y != 0u) {
        out_hdr.Store(header.w, header.z);
    }
    if (i >= header.x) return;
    uint pair = i >> 1u;
    uint4 v = items[0];
    [unroll] for (uint k = 1u; k < 13u; ++k) {
        v = (pair == k) ? items[k] : v;
    }
    uint packed_d  = ((i & 1u) == 0u) ? v.x : v.z;
    uint start_idx = ((i & 1u) == 0u) ? v.y : v.w;
    uint draw_idx  = packed_d & 1023u;
    uint init_idx  = (packed_d >> 10u) * 3u;
    uint off = draw_idx * 32u;
    out_hdr.Store4(off, uint4(init_idx, 1u, start_idx, 0u));
    out_hdr.Store(off + 16u, 0u);
}
"#;

/// Phase-1 GPU linear index allocator for up to 26 indirect compacted FastMesh draws
/// sharing one `args_buf`: reads each draw's real `gx`, reserves its exact worst-case
/// index slice `[start_idx, start_idx + emitted * max_primitives * 3)` from the
/// shared linear arena cursor at `out_hdr[cursor_off]` via one atomic per dispatch
/// (5-step `groupshared` prefix sum for `count > 1`, direct thread-0 fast path for
/// `count == 1`), clamps `emitted` safely if the arena fills, and writes both
/// `out_dispatch[draw_idx * 16]` (`DispatchArguments`) and `out_hdr[draw_idx * 32]`
/// (`DrawIndexedArguments`).
const PREP_ARENA_BATCH_SOURCE: &str = r#"
cbuffer PrepArenaBatchArgs : register(b0) {
    uint4 header;
    uint4 items[13];
};

ByteAddressBuffer   args_buf     : register(t0);
RWByteAddressBuffer out_dispatch : register(u0);
RWByteAddressBuffer out_hdr      : register(u1);

groupshared uint gs_need[32];
groupshared uint gs_base;

[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    uint count = header.x;
    uint max_indices = header.y;
    uint cursor_off = header.z;
    uint solo = header.w;

    if (count == 1u) {
        if (i == 0u) {
            uint packed = items[0].x;
            uint raw_off = items[0].y;
            uint draw_idx = (packed & 511u) | ((raw_off & 1u) << 9u);
            uint args_offset = raw_off & ~3u;
            uint max_primitives = (packed >> 9u) & 511u;
            uint group_cap = (packed >> 18u) & 8191u;
            uint order_preserving = packed >> 31u;
            uint gx = args_buf.Load(args_offset);
            uint emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
            uint want = emitted;
            uint stride = max_primitives * 3u;
            uint need = emitted * stride;
            uint start_idx = 0u;
            if (need > 0u) {
                if (solo != 0u) {
                    if (need > max_indices) {
                        emitted = (stride > 0u) ? (max_indices / stride) : 0u;
                    }
                } else if (out_hdr.Load(cursor_off) < max_indices) {
                    uint old_val = 0u;
                    out_hdr.InterlockedAdd(cursor_off, need, old_val);
                    start_idx = old_val;
                    if (start_idx >= max_indices) {
                        emitted = 0u;
                        start_idx = 0u;
                    } else if (need > max_indices - start_idx) {
                        emitted = (stride > 0u) ? ((max_indices - start_idx) / stride) : 0u;
                        if (emitted == 0u) start_idx = 0u;
                    }
                } else {
                    emitted = 0u;
                }
            }
            if (want != emitted) {
                uint o = 0u;
                out_hdr.InterlockedAdd(cursor_off + 4u, want - emitted, o);
                out_hdr.InterlockedAdd(cursor_off + 8u, 1u, o);
            }
            if (gx > group_cap && gx <= 65535u) {
                uint o = 0u;
                out_hdr.InterlockedAdd(cursor_off + 12u, gx - group_cap, o);
            }
            uint init_count = (order_preserving != 0u) ? (emitted * stride) : 0u;
            out_dispatch.Store3(draw_idx * 16u, uint3(emitted, 1u, 1u));
            uint hoff = draw_idx * 32u;
            out_hdr.Store4(hoff, uint4(init_count, 1u, start_idx, 0u));
            out_hdr.Store(hoff + 16u, 0u);
        }
    } else {
        uint draw_idx = 0u;
        uint gx = 0u;
        uint group_cap = 0u;
        uint emitted = 0u;
        uint stride = 0u;
        uint need = 0u;
        uint order_preserving = 0u;
        if (i < count) {
            uint pair = i >> 1u;
            uint4 v = items[0];
            [unroll] for (uint k = 1u; k < 13u; ++k) {
                v = (pair == k) ? items[k] : v;
            }
            uint packed = ((i & 1u) == 0u) ? v.x : v.z;
            uint raw_off = ((i & 1u) == 0u) ? v.y : v.w;
            draw_idx = (packed & 511u) | ((raw_off & 1u) << 9u);
            uint args_offset = raw_off & ~3u;
            uint max_primitives = (packed >> 9u) & 511u;
            group_cap = (packed >> 18u) & 8191u;
            order_preserving = packed >> 31u;
            gx = args_buf.Load(args_offset);
            emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
            stride = max_primitives * 3u;
            need = emitted * stride;
        }
        gs_need[i] = need;
        GroupMemoryBarrierWithGroupSync();

        // 2-barrier lane-0 exclusive prefix sum (count <= 26) instead of 10-barrier Hillis-Steele.
        if (i == 0u) {
            uint running = 0u;
            for (uint k = 0u; k < count; ++k) {
                uint n = gs_need[k];
                gs_need[k] = running;
                running += n;
            }
            uint old_val = 0u;
            if (solo == 0u) {
                old_val = max_indices;
                if (running > 0u && out_hdr.Load(cursor_off) < max_indices) {
                    out_hdr.InterlockedAdd(cursor_off, running, old_val);
                }
            }
            gs_base = old_val;
        }
        GroupMemoryBarrierWithGroupSync();

        if (i < count) {
            uint want = emitted;
            uint rel = gs_need[i];
            uint start_idx = 0u;
            if (need > 0u) {
                if (gs_base >= max_indices || rel >= max_indices - gs_base) {
                    emitted = 0u;
                } else {
                    start_idx = gs_base + rel;
                    if (need > max_indices - start_idx) {
                        emitted = (stride > 0u) ? ((max_indices - start_idx) / stride) : 0u;
                        if (emitted == 0u) start_idx = 0u;
                    }
                }
            }
            if (want != emitted) {
                uint o = 0u;
                out_hdr.InterlockedAdd(cursor_off + 4u, want - emitted, o);
                out_hdr.InterlockedAdd(cursor_off + 8u, 1u, o);
            }
            if (gx > group_cap && gx <= 65535u) {
                uint o = 0u;
                out_hdr.InterlockedAdd(cursor_off + 12u, gx - group_cap, o);
            }
            uint init_count = (order_preserving != 0u) ? (emitted * stride) : 0u;
            out_dispatch.Store3(draw_idx * 16u, uint3(emitted, 1u, 1u));
            uint hoff = draw_idx * 32u;
            out_hdr.Store4(hoff, uint4(init_count, 1u, start_idx, 0u));
            out_hdr.Store(hoff + 16u, 0u);
        }
    }
}
"#;

/// Phase-1 setup shader for compacted batched mesh draws (handles both indirect
/// and direct draws in a single PSO bind).
const PREP_COMPACT_SOURCE: &str = r#"
cbuffer PrepCompactArgs : register(b0) {
    uint group_cap;
    uint max_primitives;
    uint args_offset;
    uint direct_groups;
};

ByteAddressBuffer args_buf   : register(t0);
RWByteAddressBuffer out_ind  : register(u0);
RWByteAddressBuffer out_comp : register(u1);

[numthreads(1, 1, 1)]
void main() {
    uint emitted = direct_groups;
    if (emitted == 0u) {
        uint gx = args_buf.Load(args_offset);
        emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
        uint total_prims = emitted * max_primitives;
        uint compact_groups = (total_prims + 127u) >> 7;
        out_ind.Store3(0, uint3(emitted, 1, 1));
        out_ind.Store4(16, uint4(total_prims * 3u, 1, 0, 0));
        out_ind.Store3(32, uint3(compact_groups, 1, 1));
        out_comp.Store4(0, uint4(0, 1, 0, 0));
        out_comp.Store3(16, uint3(0, total_prims, 0));
    } else {
        uint total_prims = emitted * max_primitives;
        out_comp.Store4(0, uint4(0, 1, 0, 0));
        out_comp.Store3(16, uint3(0, total_prims, 0));
    }
}
"#;

/// Phase-2.5 GPU stream compaction shader: scans `mesh_out` packed primitive
/// index words (bit 31 = culled), performs a 128-thread groupshared prefix sum
/// (1 atomic per 128 primitives), and emits only active triangles' `SV_VertexID`
/// triples into `out_comp[32..]` while updating `D3D12_DRAW_INDEXED_ARGUMENTS`
/// at `out_comp[0..20]`.
const COMPACT_SOURCE: &str = r#"
cbuffer CompactArgs : register(b0) {
    uint max_primitives;
    uint group_bytes;
    uint max_compact_indices;
    uint _pad;
};

ByteAddressBuffer mesh_out   : register(t0);
RWByteAddressBuffer out_comp : register(u0);

groupshared uint sh_bits[4];
groupshared uint sh_base;

[numthreads(128, 1, 1)]
void main(uint3 gtid : SV_DispatchThreadID, uint tid : SV_GroupIndex) {
    uint total_prims = out_comp.Load(20);
    uint limit = (max_compact_indices / 3u) * 3u;
    uint tri = gtid.x;
    uint active = 0u;
    if (tri < total_prims) {
        uint g = tri / max_primitives;
        uint p = tri - g * max_primitives;
        int packed = asint(mesh_out.Load(g * group_bytes + p * 4u));
        active = (packed >= 0) ? 1u : 0u;
    }
    if (tid < 4u) sh_bits[tid] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint word = tid >> 5u;
    uint bit = 1u << (tid & 31u);
    if (active != 0u) {
        uint ignored;
        InterlockedOr(sh_bits[word], bit, ignored);
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        uint total = countbits(sh_bits[0]) + countbits(sh_bits[1])
                   + countbits(sh_bits[2]) + countbits(sh_bits[3]);
        sh_base = 0u;
        if (total > 0u) {
            out_comp.InterlockedAdd(0, total * 3u, sh_base);
            if (sh_base + total * 3u > limit) {
                uint ignored;
                out_comp.InterlockedMin(0, limit, ignored);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (active != 0u) {
        uint local_off = countbits(sh_bits[word] & (bit - 1u));
        [unroll]
        for (uint i = 0u; i < 3u; ++i) {
            if (i < word) local_off += countbits(sh_bits[i]);
        }
        uint dst = sh_base + local_off * 3u;
        if (dst + 3u <= limit) {
            uint v0 = tri * 3u;
            out_comp.Store3(32u + dst * 4u, uint3(v0, v0 + 1u, v0 + 2u));
        }
    }
}
"#;

fn mesh_memory_limit(dedicated: u64, budget: u64) -> u64 {
    match (dedicated, budget) {
        (0, b) => b,
        (d, 0) => d,
        (d, b) => d.min(b),
    }
}

fn mesh_ring_size(memory: u64) -> usize {
    if let Some(custom) = std::env::var("LARP_MESH_EMU_RING")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| (1..=RING).contains(&n))
    {
        return custom;
    }
    if memory != 0 && memory <= 8 << 30 { 32 } else { 64 }
}

fn mesh_pool_bytes(size: u64, compact_size: u64, slots: usize) -> u64 {
    (size.next_multiple_of(64 << 10) + compact_size.next_multiple_of(64 << 10) + (128 << 10))
        .saturating_mul(slots as u64)
}

#[cfg(test)]
fn mesh_pool_allowed(size: u64, compact_size: u64, slots: usize, memory: u64) -> bool {
    let allowance = if memory == 0 { 2 << 30 } else { memory / 4 };
    mesh_pool_bytes(size, compact_size, slots) <= allowance
}

fn create_buffers(h: &Host) -> Option<Buffers> {
    let custom_bytes = mesh_output_size_for(std::env::var("LARP_MESH_EMU_MB").ok().as_deref());
    let custom_compact = mesh_compact_size_for(std::env::var("LARP_MESH_COMPACT_MB").ok().as_deref());
    let wanted_jumbo = mesh_jumbo_size_for(std::env::var("LARP_MESH_EMU_JUMBO_MB").ok().as_deref());
    let custom_arena_bank = arena_bank_size_for(std::env::var("LARP_MESH_ARENA_MB").ok().as_deref());

    let memory = mesh_memory_limit(h.adapter_memory(), h.video_memory_groups().map_or(0, |groups| groups[0][0]));
    let preferred_ring = mesh_ring_size(memory);
    let mut chosen = None;
    let mut candidates = Vec::new();
    for size in custom_bytes.into_iter().chain(OUTPUT_FALLBACK_SIZES.iter().copied()) {
        if !candidates.contains(&size) {
            candidates.push(size);
        }
    }

    let fast = fast_enabled(h);
    let compact_on = compact_enabled();
    let split_on = fast && !compact_on && split_pool_enabled();
    let want_arena = fast && !compact_on && fast_compact_enabled() && arena_enabled();
    let dummy_uav = h.uav_buffer_now(256)?;
    // SAFETY: live D3D12 buffer.
    let dummy_uav_va = unsafe { dummy_uav.GetGPUVirtualAddress() };
    let mut compact_size = preferred_compact_size_for(OUTPUT_FALLBACK_SIZES[0], compact_on, fast, memory, custom_compact);
    let mut regular_compact_size = compact_size;
    let mut planned_jumbo_slots = 0usize;
    let mut planned_fast_only = 0usize;
    let mut planned_fast_small = 0usize;
    let mut planned_arena_plan: Option<ArenaPoolPlan> = None;
    'sizes: for size in candidates {
        let preferred_compact = preferred_compact_size_for(size, compact_on, fast, memory, custom_compact);
        let compact_candidates: [u64; 2] = if fast && preferred_compact > COMPACT_FALLBACK_SIZES[0] {
            [preferred_compact, COMPACT_FALLBACK_SIZES[0]]
        } else {
            [preferred_compact, preferred_compact]
        };
        let compact_n = if compact_candidates[0] != compact_candidates[1] { 2 } else { 1 };
        let jumbo_compact_size = if compact_on { preferred_compact } else { 64 << 10 };
        for &csize in &compact_candidates[..compact_n] {
            compact_size = csize;
            let has_jumbo_plan = wanted_jumbo.is_some_and(|j| j > size);
            let jumbo_bytes_plan = wanted_jumbo.unwrap_or(size);
            let regular_target = match wanted_jumbo {
                Some(j) if j > size => regular_slots_for_jumbo(
                    preferred_ring,
                    size,
                    compact_size,
                    j,
                    if compact_on { compact_size } else { jumbo_compact_size },
                ),
                _ => preferred_ring.min(RING),
            };
            let fallback_count = MIN_REGULAR_WITH_JUMBO.min(regular_target);
            for baseline_count in [regular_target, fallback_count]
                .into_iter()
                .take(if regular_target == fallback_count { 1 } else { 2 })
            {
                let baseline_total_bytes = mesh_pool_bytes(size, compact_size, baseline_count)
                    .saturating_add(if has_jumbo_plan {
                        mesh_pool_bytes(jumbo_bytes_plan, jumbo_compact_size, JUMBO_SLOTS)
                    } else {
                        0
                    });
                let arena_rebalance = if split_on && want_arena {
                    arena_pool_plan(
                        baseline_total_bytes,
                        size,
                        64 << 10,
                        compact_size,
                        jumbo_bytes_plan,
                        jumbo_compact_size,
                        has_jumbo_plan,
                        custom_arena_bank,
                        true,
                    )
                } else {
                    None
                };
                let (count, jumbo_target, reg_csize, fast_count, small_count, planned_bytes) =
                    if let Some(plan) = arena_rebalance {
                        let bytes = mesh_pool_bytes(size, 64 << 10, plan.regular_slots)
                            .saturating_add(mesh_pool_bytes(
                                jumbo_bytes_plan,
                                jumbo_compact_size,
                                plan.jumbo_slots,
                            ))
                            .saturating_add(plan.arena_bank_bytes.saturating_mul(2))
                            .saturating_add(mesh_pool_bytes(0, compact_size, plan.fb_large_slots))
                            .saturating_add(FAST_SMALL_BYTES.saturating_mul(plan.fb_small_slots as u64));
                        (
                            plan.regular_slots,
                            plan.jumbo_slots,
                            64 << 10,
                            plan.fb_large_slots,
                            plan.fb_small_slots,
                            bytes,
                        )
                    } else {
                        let (count, fast_count, small_count) = split_pool_counts(
                            baseline_count,
                            if has_jumbo_plan { JUMBO_SLOTS } else { 0 },
                            size,
                            compact_size,
                            split_on,
                        );
                        let bytes = mesh_pool_bytes(size, compact_size, count)
                            .saturating_add(mesh_pool_bytes(0, compact_size, fast_count))
                            .saturating_add(FAST_SMALL_BYTES.saturating_mul(small_count as u64));
                        (
                            count,
                            if has_jumbo_plan { JUMBO_SLOTS } else { 0 },
                            compact_size,
                            fast_count,
                            small_count,
                            bytes,
                        )
                    };
                let allowance = if memory == 0 { 2 << 30 } else { memory / 4 };
                if planned_bytes > allowance {
                    tracing::warn!(output_mb = size >> 20, compact_mb = compact_size >> 20, ring = count, jumbo = jumbo_target, fast_only = fast_count, fast_small = small_count, "mesh emulation scratch exceeds memory allowance; trying a smaller pool");
                    continue;
                }
                let mut made = Vec::with_capacity(count);
                let mut ok = true;
                for idx in 0..count {
                    let Some(output) = h.uav_buffer_now(size) else {
                        ok = false;
                        break;
                    };
                    let Some(indirect) = h.uav_buffer_now(64) else {
                        ok = false;
                        break;
                    };
                    let Some(slot_map) = h.uav_buffer_now(u64::from(MAX_GROUP_CAP) * 4) else {
                        ok = false;
                        break;
                    };
                    let Some(compact) = h.uav_buffer_now(reg_csize) else {
                        ok = false;
                        break;
                    };
                    // SAFETY: valid GPU buffers.
                    let (output_va, indirect_va, slot_map_va, compact_va) = unsafe {
                        (
                            output.GetGPUVirtualAddress(),
                            indirect.GetGPUVirtualAddress(),
                            slot_map.GetGPUVirtualAddress(),
                            compact.GetGPUVirtualAddress(),
                        )
                    };
                    made.push(Slot {
                        index: idx,
                        output,
                        output_va,
                        indirect,
                        indirect_va,
                        slot_map,
                        slot_map_va,
                        compact,
                        compact_va,
                        compact_offset: 0,
                        compact_bytes: reg_csize,
                        in_fast_pool: false,
                    });
                }
                if ok && made.len() == count {
                    regular_compact_size = reg_csize;
                    planned_jumbo_slots = jumbo_target;
                    planned_fast_only = fast_count;
                    planned_fast_small = small_count;
                    planned_arena_plan = arena_rebalance;
                    chosen = Some((size, made));
                    break 'sizes;
                }
                if regular_target == fallback_count {
                    break;
                }
            }
        }
    }

    let (output_bytes, mut slots) = chosen?;
    let regular_slots = slots.len();
    let mut jumbo_output_bytes = output_bytes;
    let jumbo_compact_size = if compact_on { compact_size } else { 64 << 10 };
    if let Some(jbytes) = wanted_jumbo
        && jbytes > output_bytes
        && planned_jumbo_slots > 0
        && regular_slots + planned_jumbo_slots <= RING
    {
        let allowance = if memory == 0 { 2 << 30 } else { memory / 4 };
        let total_with_jumbo = mesh_pool_bytes(output_bytes, regular_compact_size, regular_slots)
            .saturating_add(mesh_pool_bytes(0, compact_size, planned_fast_only))
            .saturating_add(FAST_SMALL_BYTES.saturating_mul(planned_fast_small as u64))
            .saturating_add(planned_arena_plan.map_or(0, |p| p.arena_bank_bytes.saturating_mul(2)))
            .saturating_add(mesh_pool_bytes(jbytes, jumbo_compact_size, planned_jumbo_slots));
        if total_with_jumbo <= allowance {
            let mut jumbo = Vec::with_capacity(planned_jumbo_slots);
            for offset in 0..planned_jumbo_slots {
                let idx = regular_slots + offset;
                let (Some(output), Some(indirect), Some(slot_map), Some(compact)) = (
                    h.uav_buffer_now(jbytes),
                    h.uav_buffer_now(64),
                    h.uav_buffer_now(u64::from(MAX_GROUP_CAP) * 4),
                    h.uav_buffer_now(jumbo_compact_size),
                ) else {
                    break;
                };
                // SAFETY: valid GPU buffers.
                let (output_va, indirect_va, slot_map_va, compact_va) = unsafe {
                    (
                        output.GetGPUVirtualAddress(),
                        indirect.GetGPUVirtualAddress(),
                        slot_map.GetGPUVirtualAddress(),
                        compact.GetGPUVirtualAddress(),
                    )
                };
                jumbo.push(Slot {
                    index: idx,
                    output,
                    output_va,
                    indirect,
                    indirect_va,
                    slot_map,
                    slot_map_va,
                    compact,
                    compact_va,
                    compact_offset: 0,
                    compact_bytes: jumbo_compact_size,
                    in_fast_pool: false,
                });
            }
            if !jumbo.is_empty() {
                slots.extend(jumbo);
                jumbo_output_bytes = jbytes;
            }
        }
    }
    let jumbo_slots = slots.len() - regular_slots;
    let avail_fast = RING.saturating_sub(slots.len());
    let mut fast_small_target = planned_fast_small.min(avail_fast).min(64);
    let mut fast_only_target = planned_fast_only
        .min(avail_fast.saturating_sub(fast_small_target))
        .min(64);
    let (planned_arena_bank, arena_fb_large, arena_fb_small) = if let Some(plan) = planned_arena_plan {
        (plan.arena_bank_bytes, plan.fb_large_slots.min(avail_fast), plan.fb_small_slots.min(avail_fast))
    } else {
        let fast_budget = FAST_SMALL_BYTES
            .saturating_mul(fast_small_target as u64)
            .saturating_add(compact_size.saturating_mul(fast_only_target as u64));
        arena_plan(fast_budget, compact_size, avail_fast, want_arena)
    };
    let mut fast_arena: Option<[ID3D12Resource; 2]> = None;
    let mut fast_arena_va = [0u64; 2];
    let mut fast_arena_bytes = 0u64;
    let mut fast_hdr: Option<[ID3D12Resource; 2]> = None;
    let mut fast_hdr_va = [0u64; 2];
    let mut arena_clip_rb: Option<MappedReadback> = None;
    let mut arena_dispatch: Option<[ID3D12Resource; 2]> = None;
    let mut arena_dispatch_va = [0u64; 2];
    if planned_arena_bank >= ARENA_MIN_BANK_BYTES {
        if let (Some(a0), Some(a1), Some(h0), Some(h1), Some(d0), Some(d1)) = (
            h.uav_buffer_now(planned_arena_bank),
            h.uav_buffer_now(planned_arena_bank),
            h.uav_buffer_now(ARENA_HDR_BYTES),
            h.uav_buffer_now(ARENA_HDR_BYTES),
            h.uav_buffer_now(ARENA_DISPATCH_BYTES),
            h.uav_buffer_now(ARENA_DISPATCH_BYTES),
        ) {
            // SAFETY: live D3D12 buffers.
            unsafe {
                fast_arena_va = [a0.GetGPUVirtualAddress(), a1.GetGPUVirtualAddress()];
                fast_hdr_va = [h0.GetGPUVirtualAddress(), h1.GetGPUVirtualAddress()];
                arena_dispatch_va = [d0.GetGPUVirtualAddress(), d1.GetGPUVirtualAddress()];
            }
            if let Some(rb) = h.readback_buffer_now(64) {
                let mut mapped = std::ptr::null_mut();
                // SAFETY: persistently mapped 64-byte readback buffer (read-only on CPU).
                if unsafe { rb.Map(0, None, Some(&mut mapped)) }.is_ok() && !mapped.is_null() {
                    arena_clip_rb = Some(MappedReadback { buf: rb, ptr: mapped.cast::<u32>() });
                }
            }
            fast_arena = Some([a0, a1]);
            fast_hdr = Some([h0, h1]);
            arena_dispatch = Some([d0, d1]);
            fast_arena_bytes = planned_arena_bank;
            fast_small_target = arena_fb_small;
            fast_only_target = arena_fb_large;
        }
    }
    let mut fast_small_slots = 0usize;
    let mut fast_only_slots = 0usize;
    let mut fast_ib_pool: Option<ID3D12Resource> = None;
    let mut fast_ib_pool_va = 0u64;
    let mut fast_large_pool_offset = 0u64;
    if fast_small_target + fast_only_target > 0 {
        let small_bytes = FAST_SMALL_BYTES.saturating_mul(fast_small_target as u64);
        let large_bytes = compact_size.saturating_mul(fast_only_target as u64);
        let pool_bytes = small_bytes.saturating_add(large_bytes);
        if let Some(pool) = h.uav_buffer_now(pool_bytes) {
            // SAFETY: live D3D12 buffer.
            let pool_va = unsafe { pool.GetGPUVirtualAddress() };
            let base_idx = slots.len();
            let mut small_pool = Vec::with_capacity(fast_small_target);
            for offset in 0..fast_small_target {
                let idx = base_idx + offset;
                let byte_off = FAST_SMALL_BYTES.saturating_mul(offset as u64);
                small_pool.push(Slot {
                    index: idx,
                    output: dummy_uav.clone(),
                    output_va: dummy_uav_va,
                    indirect: dummy_uav.clone(),
                    indirect_va: dummy_uav_va,
                    slot_map: dummy_uav.clone(),
                    slot_map_va: dummy_uav_va,
                    compact: pool.clone(),
                    compact_va: pool_va + byte_off,
                    compact_offset: byte_off,
                    compact_bytes: FAST_SMALL_BYTES,
                    in_fast_pool: true,
                });
            }
            fast_small_slots = small_pool.len();
            slots.extend(small_pool);

            let large_base_idx = slots.len();
            let mut large_pool = Vec::with_capacity(fast_only_target);
            for offset in 0..fast_only_target {
                let idx = large_base_idx + offset;
                let (Some(indirect), Some(slot_map)) = (
                    h.uav_buffer_now(64),
                    h.uav_buffer_now(u64::from(MAX_GROUP_CAP) * 4),
                ) else {
                    break;
                };
                // SAFETY: valid GPU buffers.
                let (indirect_va, slot_map_va) = unsafe {
                    (indirect.GetGPUVirtualAddress(), slot_map.GetGPUVirtualAddress())
                };
                let byte_off = small_bytes + compact_size.saturating_mul(offset as u64);
                large_pool.push(Slot {
                    index: idx,
                    output: dummy_uav.clone(),
                    output_va: dummy_uav_va,
                    indirect,
                    indirect_va,
                    slot_map,
                    slot_map_va,
                    compact: pool.clone(),
                    compact_va: pool_va + byte_off,
                    compact_offset: byte_off,
                    compact_bytes: compact_size,
                    in_fast_pool: true,
                });
            }
            fast_only_slots = large_pool.len();
            slots.extend(large_pool);
            fast_ib_pool = Some(pool);
            fast_ib_pool_va = pool_va;
            fast_large_pool_offset = small_bytes;
        }
    }
    if output_bytes < custom_bytes.unwrap_or(8 << 20) && jumbo_slots == 0 {
        tracing::warn!(output_mb = output_bytes >> 20, "mesh emulation scratch capacity reduced; large draws may be clipped");
    }

    let (prep_root, prep_pso) = create_prep_pipeline(&h.device)?;
    let (prep_fast_root, prep_fast_pso) = create_prep_fast_pipeline(&h.device)?;
    let (prep_fast_batch_root, prep_fast_batch_pso) = create_prep_fast_batch_pipeline(&h.device)?;
    let (init_fast_compact_root, init_fast_compact_pso) = create_init_fast_compact_pipeline(&h.device)?;
    let (init_arena_root, init_arena_pso) = create_init_arena_pipeline(&h.device)?;
    let (prep_arena_root, prep_arena_pso) = create_prep_arena_batch_pipeline(&h.device)?;
    let indirect_batch_0 = h.uav_buffer_now((RING as u64) * 64)?;
    let indirect_batch_1 = h.uav_buffer_now((RING as u64) * 64)?;
    // SAFETY: live D3D12 buffers.
    let indirect_batch_va = [
        unsafe { indirect_batch_0.GetGPUVirtualAddress() },
        unsafe { indirect_batch_1.GetGPUVirtualAddress() },
    ];
    let indirect_batch = [indirect_batch_0, indirect_batch_1];
    let (prep_compact_root, prep_compact_pso) = create_prep_compact_pipeline(&h.device)?;
    let (compact_root, compact_pso) = create_compact_pipeline(&h.device)?;
    let (dummy_srv, dummy_srv_va) = create_dummy_srv(&h.device)?;
    let dispatch_sig = create_command_signature(&h.device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12)?;
    let draw_sig = create_command_signature(&h.device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16)?;
    let draw_indexed_sig = create_command_signature(&h.device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 20)?;

    let full_and_jumbo = regular_slots + jumbo_slots;
    let out_va_min = slots[..full_and_jumbo].iter().map(|s| s.output_va).min().unwrap_or(0);
    let out_va_max = slots[..full_and_jumbo]
        .iter()
        .enumerate()
        .map(|(i, s)| s.output_va.saturating_add(if i < regular_slots { output_bytes } else { jumbo_output_bytes }))
        .max()
        .unwrap_or(0);
    let total_pool_bytes = mesh_pool_bytes(output_bytes, regular_compact_size, regular_slots)
        .saturating_add(mesh_pool_bytes(jumbo_output_bytes, jumbo_compact_size, jumbo_slots))
        .saturating_add(mesh_pool_bytes(0, compact_size, fast_only_slots))
        .saturating_add(FAST_SMALL_BYTES.saturating_mul(fast_small_slots as u64))
        .saturating_add(fast_arena_bytes.saturating_mul(2));
    tracing::info!(
        output_mb = output_bytes >> 20,
        jumbo_mb = if jumbo_slots > 0 { jumbo_output_bytes >> 20 } else { 0 },
        jumbo_slots,
        fast_only_slots,
        fast_small_slots,
        arena_bank_mb = fast_arena_bytes >> 20,
        arena_max_draws = if fast_arena_bytes > 0 { ARENA_MAX_DRAWS } else { 0 },
        compact_kb = compact_size >> 10,
        ring = regular_slots,
        total_slots = slots.len(),
        pool_mb = total_pool_bytes >> 20,
        max_group_cap = MAX_GROUP_CAP,
        batch = batch_enabled(),
        batch_limit = batch_limit(),
        compact = compact_enabled(),
        fast_compact = fast_compact_enabled(),
        root_delta = root_delta_enabled(),
        fast,
        out_va_range = format_args!("{out_va_min:#x}..{out_va_max:#x}"),
        "mesh emulation runtime buffers ready"
    );

    Some(Buffers {
        slots,
        regular_slots,
        jumbo_slots,
        fast_only_slots,
        fast_small_slots,
        fast_ib_pool,
        fast_ib_pool_va,
        fast_large_pool_offset,
        fast_arena,
        fast_arena_va,
        fast_arena_bytes,
        fast_hdr,
        fast_hdr_va,
        arena_clip_rb,
        arena_dispatch,
        arena_dispatch_va,
        next: AtomicUsize::new(0),
        next_jumbo: AtomicUsize::new(0),
        next_fast: AtomicUsize::new(0),
        next_fast_small: AtomicUsize::new(0),
        output_bytes,
        jumbo_output_bytes,
        compact_bytes: compact_size,
        regular_compact_bytes: regular_compact_size,
        prep_root,
        prep_pso,
        prep_fast_root,
        prep_fast_pso,
        prep_fast_batch_root,
        prep_fast_batch_pso,
        init_fast_compact_root,
        init_fast_compact_pso,
        init_arena_root,
        init_arena_pso,
        prep_arena_root,
        prep_arena_pso,
        indirect_batch,
        indirect_batch_va,
        prep_compact_root,
        prep_compact_pso,
        compact_root,
        compact_pso,
        dummy_srv,
        dummy_srv_va,
        dummy_uav,
        dummy_uav_va,
        dispatch_sig,
        draw_sig,
        draw_indexed_sig,
    })
}

fn create_dummy_srv(device: &ID3D12Device) -> Option<(ID3D12Resource, u64)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid committed upload buffer descriptor.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut res,
            )
            .ok()?;
    }
    let res = res?;
    unsafe {
        let mut ptr = std::ptr::null_mut();
        if res.Map(0, None, Some(&mut ptr)).is_ok() {
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, 256);
            res.Unmap(0, None);
        }
    }
    let va = unsafe { res.GetGPUVirtualAddress() };
    Some((res, va))
}

fn create_prep_fast_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            PREP_FAST_SOURCE.as_ptr().cast(),
            PREP_FAST_SOURCE.len(),
            s!("mesh_emu_prep_fast"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_prep_fast_batch_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 56,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            PREP_FAST_BATCH_SOURCE.as_ptr().cast(),
            PREP_FAST_BATCH_SOURCE.len(),
            s!("mesh_emu_prep_fast_batch"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_prep_compact_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            PREP_COMPACT_SOURCE.as_ptr().cast(),
            PREP_COMPACT_SOURCE.len(),
            s!("mesh_emu_prep_compact"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_compact_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            COMPACT_SOURCE.as_ptr().cast(),
            COMPACT_SOURCE.len(),
            s!("mesh_emu_compact"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_prep_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 8,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];

    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    // SAFETY: valid root signature descriptor.
    let ser = unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
    };
    if let Err(e) = ser {
        tracing::warn!(error = %e, "mesh_emu prep root signature serialization failed");
        return None;
    }
    let sig_blob = sig_blob?;
    // SAFETY: `sig_blob` is a valid serialized root signature.
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;

    let mut code = None;
    let mut compile_err = None;
    // SAFETY: `PREP_SOURCE` is valid UTF-8 HLSL.
    let hr = unsafe {
        D3DCompile(
            PREP_SOURCE.as_ptr().cast(),
            PREP_SOURCE.len(),
            s!("mesh_emu_prep"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
    };
    if let Err(e) = hr {
        let msg = compile_err.map(|b| unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(
                b.GetBufferPointer().cast::<u8>(),
                b.GetBufferSize(),
            ))
            .unwrap_or("")
            .to_string()
        });
        tracing::warn!(error = %e, ?msg, "mesh_emu prep CS compilation failed");
        return None;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_init_fast_compact_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            INIT_FAST_COMPACT_SOURCE.as_ptr().cast(),
            INIT_FAST_COMPACT_SOURCE.len(),
            s!("mesh_emu_init_fast_compact"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_init_arena_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 56,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            INIT_ARENA_SOURCE.as_ptr().cast(),
            INIT_ARENA_SOURCE.len(),
            s!("mesh_emu_init_arena"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_prep_arena_batch_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 56,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            PREP_ARENA_BATCH_SOURCE.as_ptr().cast(),
            PREP_ARENA_BATCH_SOURCE.len(),
            s!("mesh_emu_prep_arena_batch"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_command_signature(
    device: &ID3D12Device,
    arg_type: D3D12_INDIRECT_ARGUMENT_TYPE,
    stride: u32,
) -> Option<ID3D12CommandSignature> {
    let arg = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: arg_type,
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &arg,
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    // SAFETY: `desc` has 1 non-root-constant indirect argument, so root signature is null.
    unsafe { device.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig) }.ok()?;
    sig
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::host;

    #[test]
    fn mesh_root_binding_comparison_requires_exact_match() {
        let mut a = ResolvedStage { user_data: Some((0, InlineList::with_zeros(2))), views: InlineList::new() };
        a.views.push((1, 0, 256));
        let mut b = a.clone();
        assert!(same_stage_bindings(&a, &b));
        b.views.as_mut_slice()[0].1 = 1;
        assert!(!same_stage_bindings(&a, &b));
        b = a.clone();
        b.user_data.as_mut().unwrap().1.as_mut_slice()[0] = 1;
        assert!(!same_stage_bindings(&a, &b));
        b = a.clone();
        b.user_data.as_mut().unwrap().0 = 2;
        assert!(!same_stage_bindings(&a, &b));
        assert!(same_gfx_bindings(&GfxBindings::One(a.clone()), &GfxBindings::One(a)));
        assert!(!same_gfx_bindings(&GfxBindings::Zero, &GfxBindings::One(b)));
    }

    #[test]
    fn mesh_root_delta_requires_matching_parameters_values_and_pipeline() {
        let mut prior = None;
        let a = (Some(2u32), 0u32, Some(3u32), 0x1_0000_0040u64);
        assert!(update_mesh_root(&mut prior, a, true));
        assert!(!update_mesh_root(&mut prior, a, true));
        assert!(update_mesh_root(&mut prior, a, false));
        for changed in [
            (None, a.1, a.2, a.3),
            (a.0, 1, a.2, a.3),
            (a.0, a.1, Some(4), a.3),
            (a.0, a.1, a.2, 0x40),
        ] {
            assert!(update_mesh_root(&mut prior, changed, true));
            assert!(!update_mesh_root(&mut prior, changed, true));
            assert!(update_mesh_root(&mut prior, a, true));
        }
    }

    #[test]
    fn delta_view_bindings_match_exact_replay() {
        let mut state = [(0u8, 0u64); 8];
        let mut full = state;
        let mut previous: Option<Vec<(u32, u8, u64)>> = None;
        let mut calls = [0usize; 2];
        for draw in 0..128 {
            let views: Vec<_> = (0..8).map(|i| (i, (i % 3) as u8, if i == 1 { draw * 256 } else { i as u64 * 256 })).collect();
            if draw % 32 == 0 {
                previous = None;
                state.fill((0, 0));
                full.fill((0, 0));
            }
            if previous.as_deref() != Some(views.as_slice()) {
                for &(p, kind, va) in &views {
                    full[p as usize] = (kind, va);
                    calls[0] += 1;
                }
            }
            for (i, v @ &(p, kind, va)) in views.iter().enumerate() {
                if changed_view(previous.as_deref(), i, v) {
                    state[p as usize] = (kind, va);
                    calls[1] += 1;
                }
            }
            assert_eq!(state, full);
            previous = Some(views);
        }
        assert_eq!(calls, [1024, 156]);
        assert!(changed_view(Some(&[(1, 0, 256)]), 0, &(1, 1, 256)));
        assert!(changed_view(Some(&[(1, 0, 256)]), 0, &(2, 0, 256)));
        assert!(changed_view(Some(&[]), 0, &(1, 0, 256)));
    }

    #[test]
    fn mesh_indirect_count_and_compact_capacity_are_bounded() {
        assert_eq!(safe_indirect_count(3, 4, 1, 0), 0);
        assert_eq!(safe_indirect_count(4, 16, 1, 12), 1);
        assert_eq!(safe_indirect_count(19, 16, 2, 0), 1);
        assert_eq!(safe_indirect_count(20, 16, 2, 0), 2);
        assert_eq!(safe_indirect_count(u64::MAX, 4, u32::MAX, 0), 4096);
        assert_eq!(safe_indirect_count(u64::MAX, 0xffff_fffc, 9, 12), 1);
        assert_eq!(safe_indirect_count(u64::MAX, 0xffff_fffc, 9, 0), 2);
        assert_eq!(safe_indirect_count(64, 0, 1, 0), 0);
        assert_eq!(safe_indirect_count(64, 6, 1, 0), 0);
        assert!(!compact_fits(43, 1, 1));
        assert!(compact_fits(44, 1, 1));
        assert!(!compact_fits(2 << 20, 4096, 256));
        assert!(compact_fits(2 << 20, 256, 256));
    }

    #[test]
    fn indirect_args_root_is_the_aligned_address_below_the_arguments() {
        for gpu in [0x1_0000_0000u64, 0x1_0000_0004, 0x1_0000_000c, 0x9_5ce1_120c, 0x9_5ce7_11fc] {
            let (base, off) = indirect_args_root(gpu);
            assert_eq!(base % 16, 0);
            assert!(off < 16);
            assert_eq!(base + u64::from(off), gpu);
            assert_eq!(safe_indirect_count(64, 16, 1, off), 1);
        }
        assert_ne!(indirect_args_root(0x1_0000_0010).0, indirect_args_root(0x1_0000_0020).0);
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn prep_fast_batch_reads_each_item_at_its_own_args_offset() {
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device");
        let (root, pso) = create_prep_fast_batch_pipeline(&device).expect("PREP_FAST_BATCH pipeline");
        const ARGS_BYTES: u64 = 8 << 20;
        const OUT_BYTES: u64 = 64 * 64;
        const ITEMS: usize = 26;
        const MAX_PRIMS: u32 = 64;
        const CAP: u32 = 500;
        let buffer = |kind: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
            let mut buf: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .expect("CreateCommittedResource failed");
            }
            buf.unwrap()
        };
        let args = buffer(D3D12_HEAP_TYPE_UPLOAD, ARGS_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let out = buffer(D3D12_HEAP_TYPE_DEFAULT, OUT_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, OUT_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let args_va = unsafe { args.GetGPUVirtualAddress() };
        let offset = |k: usize| ((k as u64 * 0x4_0a04 + 4 * (k as u64 % 4)) % (ARGS_BYTES - 16)) & !3;
        let groups = |k: usize| if k % 5 == 4 { 70_000 } else { k as u32 * 37 + 1 };
        unsafe {
            let mut data = std::ptr::null_mut();
            args.Map(0, None, Some(&mut data)).expect("Map failed");
            let data = data.cast::<u8>();
            std::ptr::write_bytes(data, 0xEE, ARGS_BYTES as usize);
            for k in 0..ITEMS {
                std::ptr::write_unaligned(data.add(offset(k) as usize).cast::<u32>(), groups(k));
            }
            args.Unmap(0, None);
        }
        let alloc: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap() };
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap() };
        let packed = |k: usize| (k as u32 & 0x7F) | ((MAX_PRIMS & 0x1FF) << 7) | ((CAP & 0xFFFF) << 16);
        unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
            for k in 0..ITEMS {
                let (base, off) = indirect_args_root(args_va + offset(k));
                let c = [1u32, 0, 0, 0, packed(k), off];
                list.SetComputeRoot32BitConstants(0, c.len() as u32, c.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, base);
                list.Dispatch(1, 1, 1);
            }
        }
        transition(&list, &out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        unsafe { list.CopyBufferRegion(&readback, 0, &out, 0, OUT_BYTES) };
        unsafe { list.Close().unwrap() };
        let queue: ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap()
        };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
        unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while fence.GetCompletedValue() < 1 {
                device.GetDeviceRemovedReason().expect("PREP_FAST_BATCH device removed");
                assert!(std::time::Instant::now() < deadline, "PREP_FAST_BATCH GPU timeout");
                std::thread::yield_now();
            }
        }
        let mut data = std::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut data)).unwrap() };
        let words = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), (OUT_BYTES / 4) as usize) };
        for k in 0..ITEMS {
            let g = groups(k);
            let emitted = if g > 0 && g <= 65535 { g.min(CAP) } else { 0 };
            let s = k * 16;
            assert_eq!(&words[s..s + 3], &[emitted, 1, 1], "draw {k} at offset {:#x}", offset(k));
            assert_eq!(&words[s + 4..s + 9], &[emitted * MAX_PRIMS * 3, 1, 0, 0, 0], "draw {k}");
        }
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn prep_fast_batch_writes_every_item_of_a_full_dispatch() {
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device");
        let (root, pso) = create_prep_fast_batch_pipeline(&device).expect("PREP_FAST_BATCH pipeline");
        const MAX_BATCH: usize = 26;
        const ARGS_BYTES: u64 = 8 << 20;
        const OUT_BYTES: u64 = 64 * 64;
        const SENTINEL: u32 = 0xCDCD_CDCD;
        const MAX_PRIMS: u32 = 64;
        const CAP: u32 = 500;
        let buffer = |kind: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
            let mut buf: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .expect("CreateCommittedResource failed");
            }
            buf.unwrap()
        };
        // Case 0: 32 draws spread over one arguments buffer, read from its base
        // (the v16 grouping): one full 26-item dispatch and one of 6.
        // Case 1: 26 draws whose arguments share one 16-byte record, so the v15/v16.2
        // `args_gpu & !15` base groups them into a single full dispatch.
        struct Case {
            slots: Vec<u32>,
            offsets: Vec<u32>,
            base: u64,
        }
        let groups_at = |off: u32| -> u32 {
            let k = off / 4;
            if k % 5 == 4 { 70_000 } else { k.wrapping_mul(37) % 1200 + 1 }
        };
        let args = buffer(D3D12_HEAP_TYPE_UPLOAD, ARGS_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let args_va = unsafe { args.GetGPUVirtualAddress() };
        let record = 0x31_4150u64;
        let cases = [
            Case {
                slots: (0..32u32).map(|k| (k * 13 + 5) % 64).collect(),
                offsets: (0..32u64).map(|k| (((k * 0x3_3a04 + 4 * (k % 4)) % (ARGS_BYTES - 16)) & !3) as u32).collect(),
                base: args_va,
            },
            Case {
                slots: (0..MAX_BATCH as u32).map(|k| (k * 29 + 7) % 64).collect(),
                offsets: (0..MAX_BATCH as u32).map(|k| (k % 4) * 4).collect(),
                base: args_va + record,
            },
        ];
        unsafe {
            let mut data = std::ptr::null_mut();
            args.Map(0, None, Some(&mut data)).expect("Map failed");
            let data = data.cast::<u8>();
            std::ptr::write_bytes(data, 0xEE, ARGS_BYTES as usize);
            for case in &cases {
                for &off in &case.offsets {
                    let at = (case.base - args_va) as usize + off as usize;
                    std::ptr::write_unaligned(data.add(at).cast::<u32>(), groups_at(at as u32));
                }
            }
            args.Unmap(0, None);
        }
        let fill = buffer(D3D12_HEAP_TYPE_UPLOAD, OUT_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        unsafe {
            let mut data = std::ptr::null_mut();
            fill.Map(0, None, Some(&mut data)).expect("Map failed");
            std::slice::from_raw_parts_mut(data.cast::<u32>(), (OUT_BYTES / 4) as usize).fill(SENTINEL);
            fill.Unmap(0, None);
        }
        let outs: Vec<ID3D12Resource> = cases
            .iter()
            .map(|_| buffer(D3D12_HEAP_TYPE_DEFAULT, OUT_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST))
            .collect();
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, cases.len() as u64 * OUT_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let alloc: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap() };
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap() };
        for out in &outs {
            unsafe { list.CopyBufferRegion(out, 0, &fill, 0, OUT_BYTES) };
            transition(&list, out, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        let mut dispatches = Vec::new();
        unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            for (case, out) in cases.iter().zip(&outs) {
                list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                list.SetComputeRootShaderResourceView(1, case.base);
                for chunk in (0..case.slots.len()).collect::<Vec<_>>().chunks(MAX_BATCH) {
                    let mut c = [0u32; 4 + MAX_BATCH * 2];
                    c[0] = chunk.len() as u32;
                    for (n, &k) in chunk.iter().enumerate() {
                        c[4 + n * 2] = (case.slots[k] & 0x7F) | ((MAX_PRIMS & 0x1FF) << 7) | ((CAP & 0xFFFF) << 16);
                        c[4 + n * 2 + 1] = case.offsets[k];
                    }
                    list.SetComputeRoot32BitConstants(0, (4 + chunk.len() * 2) as u32, c.as_ptr().cast(), 0);
                    list.Dispatch(1, 1, 1);
                    dispatches.push(chunk.len());
                }
            }
        }
        assert_eq!(dispatches, [MAX_BATCH, 6, MAX_BATCH]);
        for (i, out) in outs.iter().enumerate() {
            transition(&list, out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            unsafe { list.CopyBufferRegion(&readback, i as u64 * OUT_BYTES, out, 0, OUT_BYTES) };
        }
        unsafe { list.Close().unwrap() };
        let queue: ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap()
        };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
        unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while fence.GetCompletedValue() < 1 {
                device.GetDeviceRemovedReason().expect("PREP_FAST_BATCH device removed");
                assert!(std::time::Instant::now() < deadline, "PREP_FAST_BATCH GPU timeout");
                std::thread::yield_now();
            }
        }
        let mut data = std::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut data)).unwrap() };
        let words = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), (cases.len() as u64 * OUT_BYTES / 4) as usize) };
        let mut wrong = Vec::new();
        for (i, case) in cases.iter().enumerate() {
            for slot in 0..64u32 {
                let s = (i * OUT_BYTES as usize + slot as usize * 64) / 4;
                let got = &words[s..s + 9];
                let want = match case.slots.iter().position(|&x| x == slot) {
                    Some(k) => {
                        let g = groups_at((case.base - args_va) as u32 + case.offsets[k]);
                        let emitted = if g > 0 && g <= 65535 { g.min(CAP) } else { 0 };
                        [emitted, 1, 1, SENTINEL, emitted * MAX_PRIMS * 3, 1, 0, 0, 0]
                    }
                    None => [SENTINEL; 9],
                };
                if got != want {
                    wrong.push(format!("case {i} slot {slot}: got {got:?}, want {want:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{} PREP_FAST_BATCH slots wrong:\n{}", wrong.len(), wrong.join("\n"));
    }

    #[test]
    fn mesh_pool_scales_slots_not_geometry_capacity() {
        assert_eq!(mesh_ring_size(mesh_memory_limit(8 << 30, 6810 << 20)), 32);
        assert_eq!(mesh_ring_size(mesh_memory_limit(16 << 30, 14 << 30)), 64);
        assert_eq!(mesh_ring_size(0), 64);
        assert_eq!(mesh_memory_limit(0, 6 << 30), 6 << 30);
        assert_eq!(mesh_memory_limit(8 << 30, 0), 8 << 30);
        assert!(mesh_pool_allowed(8 << 20, 64 << 10, 32, 6 << 30));
        assert!(!mesh_pool_allowed(128 << 20, 2 << 20, 32, 8 << 30));
        assert_eq!(mesh_pool_bytes(8 << 20, 64 << 10, 32), 262 << 20);
        assert_eq!(mesh_pool_bytes(8 << 20, 64 << 10, 64), 524 << 20);
        assert!(!mesh_pool_allowed(128 << 20, 64 << 10, 32, 0));
    }

    #[test]
    fn mesh_switch_matrix() {
        for batch in [false, true] {
            for compact in [false, true] {
                assert_eq!(queue_enabled_for(batch, compact), batch || compact);
            }
        }
        for value in [None, Some("0"), Some("1"), Some("invalid")] {
            assert_eq!(batch_enabled_for(value), value != Some("0"));
            assert_eq!(compact_enabled_for(value), value == Some("1"));
            assert_eq!(root_delta_enabled_for(value), value == Some("1"));
            for amd in [false, true] {
                for wine in [false, true] {
                    for clear in [false, true] {
                        for guard in [false, true] {
                            assert_eq!(fast_enabled_for(value, amd, wine, clear, guard), value == Some("1") && !amd && !wine && !clear && !guard);
                        }
                    }
                }
            }
        }
        for (value, expected) in [(None, RING), (Some("0"), RING), (Some("1"), 1), (Some("16"), 16), (Some("64"), 64), (Some("128"), 128), (Some("129"), RING)] {
            assert_eq!(batch_limit_for(value), expected);
        }
        for (value, expected) in [(None, None), (Some("1"), None), (Some("2"), Some(2 << 20)), (Some("4"), Some(4 << 20)), (Some("8"), Some(8 << 20)), (Some("1024"), Some(1024 << 20)), (Some("1025"), None)] {
            assert_eq!(mesh_output_size_for(value), expected);
        }
    }

    #[test]
    fn precise_sync_switch_and_state_forms() {
        for (value, on) in [(None, false), (Some("0"), false), (Some("legacy"), false), (Some("1"), true), (Some(" precise "), true), (Some("PRECISE"), true)] {
            assert_eq!(precise_sync_for(value), on, "{value:?}");
        }
        assert_eq!(
            enhanced_state(D3D12_RESOURCE_STATE_COMMON, true),
            Some((D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS))
        );
        assert_eq!(enhanced_state(D3D12_RESOURCE_STATE_COMMON, false), None);
        assert_eq!(
            enhanced_state(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false),
            Some((D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS))
        );
        assert_eq!(
            enhanced_state(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, true),
            Some((D3D12_BARRIER_SYNC_NON_PIXEL_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE))
        );
        assert_eq!(
            enhanced_state(COMPACT_READ_STATE, true),
            Some((
                D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 | D3D12_BARRIER_SYNC_INDEX_INPUT.0),
                D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0),
            ))
        );
        assert_eq!(enhanced_state(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, true), None);
        assert_eq!(enhanced_state(D3D12_RESOURCE_STATE_GENERIC_READ, true), None);
    }

    #[test]
    fn fast_indirect_never_reduces_original_group_capacity() {
        assert_eq!(fast_index_capacity(65536, 0, 4096), 0);
        assert_eq!(fast_index_capacity(65536, 64, 128), 85);
        assert_eq!(fast_index_capacity(2 << 20, 64, 128), 128);
        assert_eq!(fast_index_capacity(COMPACT_IB_OFFSET + 128 * 12, 1, 128), 128);
        assert_eq!(fast_index_capacity(COMPACT_IB_OFFSET + 128 * 12 - 1, 1, 128), 127);
    }

    #[test]
    fn indirect_fast_cap_preserves_coverage() {
        assert_eq!(indirect_fast_cap(128, 127), None);
        assert_eq!(indirect_fast_cap(128, 128), Some(128));
        assert_eq!(indirect_fast_cap(128, 512), Some(512));
        assert_eq!(indirect_fast_cap(0, 512), None);
        assert_eq!(indirect_fast_cap(128, 0), None);
        let fast_compact = preferred_compact_size(8 << 20, false, true);
        assert_eq!(fast_index_capacity(fast_compact, 128, MAX_GROUP_CAP), MAX_GROUP_CAP);
        assert_eq!(indirect_fast_cap(MAX_GROUP_CAP, fast_index_capacity(fast_compact, 128, MAX_GROUP_CAP)), Some(MAX_GROUP_CAP));
        assert_eq!(preferred_compact_size_for(4 << 20, false, true, 8 << 30, None), 4 << 20);
        assert_eq!(preferred_compact_size_for(4 << 20, false, true, 12 << 30, None), FAST_COMPACT_BYTES);
        assert_eq!(preferred_compact_size_for(4 << 20, false, true, 8 << 30, Some(3 << 20)), 3 << 20);
    }

    #[test]
    fn mesh_group_cap_never_exceeds_allocation() {
        assert_eq!(bounded_group_cap(4096, 0, 4096), 0);
        assert_eq!(bounded_group_cap(4096, 4097, 4096), 0);
        assert_eq!(bounded_group_cap(4096, 1024, 4096), 4);
        assert_eq!(bounded_group_cap(4096, 1, 2), 2);
        assert_eq!(bounded_group_cap(u64::MAX, 1, u32::MAX), MAX_GROUP_CAP);
    }

    #[test]
    fn jumbo_slots_raise_heavy_terrain_cap_without_affecting_fast_cap() {
        assert_eq!(mesh_jumbo_size_for(None), Some(12 << 20));
        assert_eq!(mesh_jumbo_size_for(Some("")), Some(12 << 20));
        assert_eq!(mesh_jumbo_size_for(Some("0")), None);
        assert_eq!(mesh_jumbo_size_for(Some("off")), None);
        assert_eq!(mesh_jumbo_size_for(Some("24")), Some(24 << 20));
        assert_eq!(mesh_jumbo_size_for(Some("4")), Some(12 << 20));

        // 795eb95b2e490311 (MST_DS_TerrainTransform_81e6aabb) = 25,088 B/group:
        // 4 MiB regular slot clips at 167 groups, 12 MiB jumbo slot holds 501 groups.
        let regular_cap = bounded_group_cap(4 << 20, 25_088, MAX_GROUP_CAP);
        let jumbo_cap = bounded_group_cap(12 << 20, 25_088, MAX_GROUP_CAP);
        assert_eq!(regular_cap, 167);
        assert_eq!(jumbo_cap, 501);
        assert!(regular_cap < JUMBO_MIN_GROUPS && jumbo_cap > regular_cap);

        // Ordinary slow draws (<= 16 KiB/group, cap >= 256 on 4 MiB) stay on the regular ring.
        let ordinary_slow_cap = bounded_group_cap(4 << 20, 12_288, MAX_GROUP_CAP);
        assert!(ordinary_slow_cap >= JUMBO_MIN_GROUPS);

        // VRAM-neutral slot trade on 4/4/40: 34 regular + 4x12 MiB jumbo = 325 MiB (0 MiB extra).
        let reg = regular_slots_for_jumbo(40, 4 << 20, 4 << 20, 12 << 20, 64 << 10);
        assert_eq!(reg, 34);
        assert_eq!(
            mesh_pool_bytes(4 << 20, 4 << 20, reg) + mesh_pool_bytes(12 << 20, 64 << 10, JUMBO_SLOTS),
            mesh_pool_bytes(4 << 20, 4 << 20, 40)
        );

        // Fast-path indirect cap stays compared against regular 4 MiB output, not jumbo 12 MiB,
        // so 4 MiB compact IB (2,730 groups @ 128 prims) keeps `capskip == 0`.
        let small_stride_regular = bounded_group_cap(4 << 20, 4096, MAX_GROUP_CAP);
        let fast_cap = fast_index_capacity(4 << 20, 128, bounded_group_cap(4 << 20, 512, MAX_GROUP_CAP));
        assert_eq!(indirect_fast_cap(small_stride_regular, fast_cap), Some(2730));
    }

    #[test]
    fn split_pool_expands_fast_slots_within_vram_budget() {
        assert!(split_pool_enabled_for(None));
        assert!(split_pool_enabled_for(Some("1")));
        assert!(!split_pool_enabled_for(Some("0")));
        assert!(!split_pool_enabled_for(Some("off")));
        assert!(!split_pool_enabled_for(Some("FALSE")));
        assert!(fast_compact_enabled_for(None));
        assert!(fast_compact_enabled_for(Some("1")));
        assert!(!fast_compact_enabled_for(Some("0")));
        assert!(!fast_compact_enabled_for(Some("off")));

        // 4/4/40 + 4x12 MiB jumbo on 8 GB RDNA 1:
        // unsplit = 34 regular + 4 jumbo = 38 slots (325 MiB)
        // split   = 8 full + 4 jumbo + 24 small fast (256 KiB) + 49 large fast (4 MiB) = 85 slots (<= 128, <= 325 MiB)
        let baseline_40 = regular_slots_for_jumbo(40, 4 << 20, 4 << 20, 12 << 20, 64 << 10);
        let (full, large, small) = split_pool_counts(baseline_40, JUMBO_SLOTS, 4 << 20, 4 << 20, true);
        assert_eq!((full, large, small), (8, 49, 24));
        assert!(full + JUMBO_SLOTS + large + small <= RING);
        let unsplit_bytes = mesh_pool_bytes(4 << 20, 4 << 20, baseline_40)
            + mesh_pool_bytes(12 << 20, 64 << 10, JUMBO_SLOTS);
        let split_bytes = mesh_pool_bytes(4 << 20, 4 << 20, full)
            + mesh_pool_bytes(12 << 20, 64 << 10, JUMBO_SLOTS)
            + mesh_pool_bytes(0, 4 << 20, large)
            + FAST_SMALL_BYTES * small as u64;
        assert!(split_bytes <= unsplit_bytes, "split {split_bytes} > unsplit {unsplit_bytes}");

        // 4/4/32 + 4x12 MiB jumbo default 8 GB config: 8 full + 4 jumbo + 24 small + 37 large = 73 slots.
        let baseline_32 = regular_slots_for_jumbo(32, 4 << 20, 4 << 20, 12 << 20, 64 << 10);
        let (full32, large32, small32) = split_pool_counts(baseline_32, JUMBO_SLOTS, 4 << 20, 4 << 20, true);
        assert_eq!((full32, large32, small32), (8, 37, 24));
        assert!(full32 + JUMBO_SLOTS + large32 + small32 <= RING);
        assert!(
            mesh_pool_bytes(4 << 20, 4 << 20, full32)
                + mesh_pool_bytes(0, 4 << 20, large32)
                + FAST_SMALL_BYTES * small32 as u64
                <= mesh_pool_bytes(4 << 20, 4 << 20, baseline_32)
        );

        // Disabled split pool leaves baseline untouched.
        assert_eq!(split_pool_counts(baseline_40, JUMBO_SLOTS, 4 << 20, 4 << 20, false), (baseline_40, 0, 0));

        // Verify INIT_FAST_COMPACT_SOURCE compiles cleanly with FXC cs_5_1.
        let mut code = None;
        let mut err = None;
        let hr = unsafe {
            D3DCompile(
                INIT_FAST_COMPACT_SOURCE.as_ptr().cast(),
                INIT_FAST_COMPACT_SOURCE.len(),
                s!("mesh_emu_init_fast_compact"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut err),
            )
        };
        assert!(hr.is_ok() && code.is_some(), "INIT_FAST_COMPACT HLSL failed to compile: {hr:?}");
    }

    /// End-to-end V100 GPU test with `LARP_D3D12_DEBUG=1`:
    /// 1. Allocates 32-slot mesh_emu ring + PREP_FAST / PREP / dummy_srv / command signatures.
    /// 2. Compiles `unpack_vertex_shader` + creates D3D12 Graphics PSO with `t0, space 3`.
    /// 3. Runs 128 mixed `single_fast` + `!single_fast` + 3-phase batched draws on ONE
    ///    command list (wrapping `RING = 32` 4x over), closes cleanly, executes on V100,
    ///    and verifies 0 D3D12 debug errors.
    #[test]
    fn prep_fast_batch_hlsl_compiles() {
        let mut code = None;
        let mut compile_err = None;
        let res = unsafe {
            D3DCompile(
                PREP_FAST_BATCH_SOURCE.as_ptr().cast(),
                PREP_FAST_BATCH_SOURCE.len(),
                s!("mesh_emu_prep_fast_batch"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut compile_err),
            )
        };
        assert!(res.is_ok(), "PREP_FAST_BATCH_SOURCE failed to compile: {res:?}");
        assert!(code.is_some());
    }

    #[test]
    fn v100_mesh_emu_full_e2e_test() {
        let Some(h) = host() else {
            eprintln!("no host GPU; skipping");
            return;
        };
        let bufs = buffers().expect("mesh_emu buffers");
        assert!((32..=RING).contains(&bufs.slot_count()));

        let emu = larp_shader::emit::MeshEmu {
            threads: 128,
            max_vertices: 64,
            max_primitives: 64,
            vertex_dwords: 4,
            prim_dwords: 0,
            reads_group_id: false,
            vertex_outputs: vec![larp_shader::emit::MeshOutput {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                dword_offset: 0,
            }],
            prim_outputs: vec![],
        };
        let unpack_vs = larp_shader::emit::unpack_vertex_shader(&emu, None).expect("unpack_vs");
        let gfx_param = [D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: larp_shader::emit::MESH_EMU_SPACE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
        }];
        let mut sig_blob = None;
        unsafe {
            D3D12SerializeRootSignature(
                &D3D12_ROOT_SIGNATURE_DESC {
                    NumParameters: 1,
                    pParameters: gfx_param.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
                    ..Default::default()
                },
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut sig_blob,
                None,
            )
            .unwrap();
        }
        let sig_blob = sig_blob.unwrap();
        let gfx_root: ID3D12RootSignature = unsafe {
            h.device
                .CreateRootSignature(
                    0,
                    std::slice::from_raw_parts(
                        sig_blob.GetBufferPointer().cast::<u8>(),
                        sig_blob.GetBufferSize(),
                    ),
                )
                .unwrap()
        };
        let pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(gfx_root.clone())),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: unpack_vs.as_ptr().cast(),
                BytecodeLength: unpack_vs.len(),
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            DSVFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let gfx_pso: ID3D12PipelineState =
            unsafe { h.device.CreateGraphicsPipelineState(&pso_desc) }.unwrap();
        let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);

        let mut dsv_tex: Option<ID3D12Resource> = None;
        unsafe {
            h.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 640,
                        Height: 360,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    None,
                    &mut dsv_tex,
                )
                .unwrap();
        }
        let dsv_tex = dsv_tex.unwrap();
        let dsv_heap: ID3D12DescriptorHeap = unsafe {
            h.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap()
        };
        let dsv_cpu = unsafe { dsv_heap.GetCPUDescriptorHandleForHeapStart() };
        unsafe { h.device.CreateDepthStencilView(&dsv_tex, None, dsv_cpu) };

        use crate::hostmem::Pool;
        let (args, args_data) = h.upload_buffer(Pool::Upload, 8).expect("args");
        let args_va = unsafe { args.GetGPUVirtualAddress() };
        unsafe {
            std::ptr::copy_nonoverlapping([2u32, 3].as_ptr().cast::<u8>(), args_data, 8);
        }
        let group_bytes = emu.group_bytes();
        let mut words = vec![0u32; (5 * group_bytes / 4) as usize];
        for group in words.chunks_exact_mut((group_bytes / 4) as usize) {
            group[..64].fill(0x8000_0000);
            group[0] = 1 << 10 | 2 << 20;
            group[63] = group[0];
            for (i, pos) in [[-0.5f32, -0.5, 0.5, 1.0], [0.5, -0.5, 0.5, 1.0], [0.0, 0.5, 0.5, 1.0]].iter().enumerate() {
                for (j, value) in pos.iter().enumerate() {
                    group[64 + i * 4 + j] = value.to_bits();
                }
            }
        }
        let output_bytes = words.len() as u64 * 4;
        let (output, output_data) = h.upload_buffer(Pool::Upload, output_bytes).expect("output");
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), output_data, output_bytes as usize);
        }
        let compact = compact_enabled();
        let read_stride = if compact { COMPACT_IB_OFFSET + 5 * 2 * 3 * 4 } else { 56 };
        let readback = h.read_back_buffer(Pool::ReadBack, 128 * read_stride).expect("readback");

        let alloc: ID3D12CommandAllocator = unsafe {
            h.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap()
        };
        let list: ID3D12GraphicsCommandList = unsafe {
            h.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap()
        };
        let vp = D3D12_VIEWPORT {
            Width: 640.0,
            Height: 360.0,
            MaxDepth: 1.0,
            ..Default::default()
        };
        let sc = windows::Win32::Foundation::RECT {
            right: 640,
            bottom: 360,
            ..Default::default()
        };
        unsafe {
            list.RSSetViewports(&[vp]);
            list.RSSetScissorRects(&[sc]);
            list.OMSetRenderTargets(0, None, false, Some(&dsv_cpu));
        }

        let full_output_slots = bufs.regular_slot_count() + bufs.jumbo_slot_count();
        for i in 0..128u32 {
            let slot = bufs.slot(i as usize % full_output_slots);
            let direct = i % 4 == 0;
            let groups = if direct { 5 } else { 2 };
            transition(&list, &slot.output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            unsafe { list.CopyBufferRegion(&slot.output, 0, &output, 0, output_bytes) };
            transition(&list, &slot.output, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if compact {
                assert!(compact_fits(bufs.compact_bytes, groups, emu.max_primitives));
                transitions(&list, &[
                    (&slot.indirect, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&slot.compact, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ]);
                let prep = [5u32, emu.max_primitives, 0, if direct { groups } else { 0 }];
                unsafe {
                    list.SetComputeRootSignature(&bufs.prep_compact_root);
                    list.SetPipelineState(&bufs.prep_compact_pso);
                    list.SetComputeRoot32BitConstants(0, 4, prep.as_ptr().cast(), 0);
                    list.SetComputeRootShaderResourceView(1, args_va);
                    list.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                    list.SetComputeRootUnorderedAccessView(3, slot.compact_va);
                    list.Dispatch(1, 1, 1);
                }
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
                uav_barrier_all(&list);
                let c = [emu.max_primitives, group_bytes, ((bufs.compact_bytes - COMPACT_IB_OFFSET) / 4) as u32, 0];
                unsafe {
                    list.SetComputeRootSignature(&bufs.compact_root);
                    list.SetPipelineState(&bufs.compact_pso);
                    list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                    list.SetComputeRootShaderResourceView(1, slot.output_va);
                    list.SetComputeRootUnorderedAccessView(2, slot.compact_va);
                    if direct {
                        list.Dispatch((groups * emu.max_primitives).div_ceil(128), 1, 1);
                    } else {
                        list.ExecuteIndirect(&bufs.dispatch_sig, 1, &slot.indirect, INDIRECT_COMPACT_DISPATCH_OFFSET, None, 0);
                    }
                }
                transition(&list, &slot.compact, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, COMPACT_READ_STATE);
            } else {
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                unsafe {
                    if direct {
                        transition(&list, &slot.slot_map, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        let c = [2u32, 4, 5, emu.max_primitives, 0, 0, u32::from(i % 8 == 0), 0];
                        list.SetComputeRootSignature(&bufs.prep_root);
                        list.SetPipelineState(&bufs.prep_pso);
                        list.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, args_va);
                        list.SetComputeRootShaderResourceView(2, args_va);
                        list.SetComputeRootUnorderedAccessView(3, slot.indirect_va);
                        list.SetComputeRootUnorderedAccessView(4, slot.slot_map_va);
                        list.Dispatch(1, 1, 1);
                        transition(&list, &slot.slot_map, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
                    } else {
                        let c = [5u32, emu.max_primitives, 0, 0];
                        list.SetComputeRootSignature(&bufs.prep_fast_root);
                        list.SetPipelineState(&bufs.prep_fast_pso);
                        list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, args_va);
                        list.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                        list.Dispatch(1, 1, 1);
                    }
                }
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            }
            unsafe {
                list.SetGraphicsRootSignature(&gfx_root);
                list.SetPipelineState(&gfx_pso);
                list.SetGraphicsRootShaderResourceView(0, slot.output_va);
                list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                if compact {
                    let ibv = D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: slot.compact_va + COMPACT_IB_OFFSET,
                        SizeInBytes: (bufs.compact_bytes - COMPACT_IB_OFFSET) as u32,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                    };
                    list.IASetIndexBuffer(Some(&ibv));
                    list.ExecuteIndirect(&bufs.draw_indexed_sig, 1, &slot.compact, 0, None, 0);
                } else {
                    list.ExecuteIndirect(&bufs.draw_sig, 1, &slot.indirect, INDIRECT_DRAW_OFFSET, None, 0);
                }
            }
            if compact {
                transition(&list, &slot.compact, COMPACT_READ_STATE, D3D12_RESOURCE_STATE_COPY_SOURCE);
                unsafe { list.CopyBufferRegion(&readback, i as u64 * read_stride, &slot.compact, 0, read_stride) };
                transition(&list, &slot.compact, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
            } else {
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
                unsafe { list.CopyBufferRegion(&readback, i as u64 * read_stride, &slot.indirect, 0, 36) };
                if direct {
                    transition(&list, &slot.slot_map, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    unsafe { list.CopyBufferRegion(&readback, i as u64 * read_stride + 36, &slot.slot_map, 0, 20) };
                    transition(&list, &slot.slot_map, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                }
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            }
            transition(&list, &slot.output, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
        }
        unsafe { list.Close().expect("v100 list.Close failed") };

        let queue: ID3D12CommandQueue = unsafe {
            h.device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap()
        };
        let fence: ID3D12Fence =
            unsafe { h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
        unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while fence.GetCompletedValue() < 1 {
                h.device.GetDeviceRemovedReason().expect("mesh E2E device removed");
                assert!(std::time::Instant::now() < deadline, "mesh E2E GPU timeout");
                std::thread::yield_now();
            }
            h.device.GetDeviceRemovedReason().expect("mesh E2E device removed");
        }
        assert!(h.log_messages().is_none(), "mesh E2E D3D12 debug error");
        let mut data = std::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut data)).expect("readback map") };
        let results = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), (128 * read_stride / 4) as usize) };
        for (i, result) in results.chunks_exact((read_stride / 4) as usize).enumerate() {
            let groups = if i % 4 == 0 { 5u32 } else { 2 };
            if compact {
                assert_eq!(&result[..6], &[groups * 6, 1, 0, 0, 0, groups * emu.max_primitives]);
                let mut actual = result[8..8 + (groups * 6) as usize].to_vec();
                actual.sort_unstable();
                let expected: Vec<u32> = (0..groups).flat_map(|g| {
                    [g * 64, g * 64 + 63].into_iter().flat_map(|p| [p * 3, p * 3 + 1, p * 3 + 2])
                }).collect();
                assert_eq!(actual, expected, "compact indices for draw {i}");
            } else {
                assert_eq!(&result[..3], &[groups, 1, 1]);
                assert_eq!(&result[4..8], &[groups * emu.max_primitives * 3, 1, 0, 0]);
                assert_eq!(result[8], 0, "indexed StartInstanceLocation for draw {i}");
                if i % 4 == 0 {
                    assert_eq!(&result[9..14], &[0, 1, 0, 1, 2], "group map for draw {i}");
                }
            }
        }
        unsafe { readback.Unmap(0, None) };
        eprintln!("mesh E2E: 128 nonempty draws, indirect argument/readback assertions, compact={compact}: PASSED!");

    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn init_fast_compact_initializes_masked_slots_only_on_hardware() {
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device");
        let (root, pso) = create_init_fast_compact_pipeline(&device).expect("INIT_FAST_COMPACT pipeline");
        const SLOTS: usize = 64;
        const STRIDE: u64 = 64;
        const POOL_BYTES: u64 = SLOTS as u64 * STRIDE;
        const SENTINEL: u32 = 0xDEAD_BEEF;
        let buffer = |kind: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
            let mut buf: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .expect("CreateCommittedResource failed");
            }
            buf.unwrap()
        };
        let fill = buffer(D3D12_HEAP_TYPE_UPLOAD, POOL_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        unsafe {
            let mut p = std::ptr::null_mut();
            fill.Map(0, None, Some(&mut p)).unwrap();
            std::slice::from_raw_parts_mut(p.cast::<u32>(), (POOL_BYTES / 4) as usize).fill(SENTINEL);
            fill.Unmap(0, None);
        }
        let pool = buffer(D3D12_HEAP_TYPE_DEFAULT, POOL_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, POOL_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let alloc: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap() };
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap() };
        let mask: u64 = (1u64 << 0) | (1u64 << 17) | (1u64 << 31) | (1u64 << 32) | (1u64 << 47) | (1u64 << 63);
        unsafe {
            list.CopyBufferRegion(&pool, 0, &fill, 0, POOL_BYTES);
            transition(&list, &pool, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(1, pool.GetGPUVirtualAddress());
            let c: [u32; 4] = [mask as u32, (mask >> 32) as u32, 0, STRIDE as u32];
            list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            transition(&list, &pool, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&readback, 0, &pool, 0, POOL_BYTES);
            list.Close().unwrap();
        }
        let queue: ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap()
        };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
        unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while fence.GetCompletedValue() < 1 {
                device.GetDeviceRemovedReason().expect("INIT_FAST_COMPACT device removed");
                assert!(std::time::Instant::now() < deadline, "INIT_FAST_COMPACT GPU timeout");
                std::thread::yield_now();
            }
        }
        let mut p = std::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut p)).unwrap() };
        let words = unsafe { std::slice::from_raw_parts(p.cast::<u32>(), (POOL_BYTES / 4) as usize) };
        for i in 0..SLOTS {
            let base = i * (STRIDE as usize / 4);
            if (mask & (1u64 << i)) != 0 {
                assert_eq!(&words[base..base + 5], &[0, 1, 0, 0, 0], "masked slot {i} header mismatch");
                assert_eq!(words[base + 5], SENTINEL, "masked slot {i} overwrote past header");
            } else {
                assert_eq!(&words[base..base + 5], &[SENTINEL; 5], "unmasked slot {i} was modified");
            }
        }
        unsafe { readback.Unmap(0, None) };
    }

    #[test]
    fn arena_plan_matches_vram_budget_and_disables_cleanly() {
        // RX 5500 XT 8 GB baseline fast budget: 24 * 256 KiB + 49 * 4 MiB = 202 MiB.
        let rx5500_budget = 24 * (256 << 10) + 49 * (4 << 20);
        let (bank, fb_large, fb_small) = arena_plan(rx5500_budget, 4 << 20, 116, true);
        assert_eq!(bank, 96 << 20, "expected 2x96 MiB double-buffered arena on 8 GB card");
        assert_eq!(fb_large, ARENA_FALLBACK_LARGE_SLOTS);
        assert_eq!(fb_small, ARENA_FALLBACK_SMALL_SLOTS);
        let used = bank * 2 + fb_large as u64 * (4 << 20) + fb_small as u64 * FAST_SMALL_BYTES;
        assert!(used <= rx5500_budget, "arena + fallback must not exceed baseline VRAM budget");

        // Disabled switch or tiny budget returns 0.
        assert_eq!(arena_plan(rx5500_budget, 4 << 20, 116, false), (0, 0, 0));
        assert_eq!(arena_plan(24 << 20, 4 << 20, 116, true), (0, 0, 0));
        assert!(arena_enabled_for(None));
        assert!(arena_enabled_for(Some("1")));
        assert!(!arena_enabled_for(Some("0")));
        assert!(!arena_enabled_for(Some("off")));
    }

    #[test]
    fn arena_pool_plan_expands_jumbo_and_regular_within_vram_budget() {
        // RX 5500 XT 8 GB (4/4/40 + 12 MiB jumbo): baseline budget is 34 regular (8 MiB) + 4 jumbo (12 MiB) = ~321 MiB.
        let baseline_40 = regular_slots_for_jumbo(40, 4 << 20, 4 << 20, 12 << 20, 64 << 10);
        let budget_40 = mesh_pool_bytes(4 << 20, 4 << 20, baseline_40)
            + mesh_pool_bytes(12 << 20, 64 << 10, JUMBO_SLOTS);
        let plan = arena_pool_plan(
            budget_40,
            4 << 20,
            64 << 10,
            4 << 20,
            12 << 20,
            64 << 10,
            true,
            None,
            true,
        )
        .expect("expected arena pool rebalance on 8 GB 4/4/40");
        assert_eq!(plan.arena_bank_bytes, ARENA_TARGET_BANK_BYTES);
        assert!(plan.regular_slots >= ARENA_MIN_REGULAR_SLOTS);
        assert_eq!(plan.jumbo_slots, 19, "expected all 19 jumbo slots preserved with 36 MiB arena within 321 MiB budget");
        assert_eq!(plan.fb_large_slots, ARENA_FALLBACK_LARGE_SLOTS);
        assert!(plan.regular_slots + plan.jumbo_slots + plan.fb_large_slots + plan.fb_small_slots <= RING);
        let used_40 = mesh_pool_bytes(4 << 20, 64 << 10, plan.regular_slots)
            + mesh_pool_bytes(12 << 20, 64 << 10, plan.jumbo_slots)
            + plan.arena_bank_bytes * 2
            + mesh_pool_bytes(0, 4 << 20, plan.fb_large_slots);
        assert!(used_40 <= budget_40, "rebalanced pool {used_40} exceeds baseline budget {budget_40}");

        // Default 8 GB (4/4/32 + 12 MiB jumbo): expands jumbo from 4 -> >=12 within budget.
        let baseline_32 = regular_slots_for_jumbo(32, 4 << 20, 4 << 20, 12 << 20, 64 << 10);
        let budget_32 = mesh_pool_bytes(4 << 20, 4 << 20, baseline_32)
            + mesh_pool_bytes(12 << 20, 64 << 10, JUMBO_SLOTS);
        let plan_32 = arena_pool_plan(
            budget_32,
            4 << 20,
            64 << 10,
            4 << 20,
            12 << 20,
            64 << 10,
            true,
            None,
            true,
        )
        .expect("expected arena pool rebalance on 8 GB 4/4/32");
        assert!(plan_32.jumbo_slots >= 12);
        assert!(plan_32.regular_slots >= ARENA_MIN_REGULAR_SLOTS);

        // No-jumbo mode expands regular_slots cleanly.
        let plan_no_jumbo = arena_pool_plan(
            budget_40,
            4 << 20,
            64 << 10,
            4 << 20,
            4 << 20,
            64 << 10,
            false,
            None,
            true,
        )
        .expect("expected arena pool rebalance without jumbo");
        assert_eq!(plan_no_jumbo.jumbo_slots, 0);
        assert_eq!(plan_no_jumbo.regular_slots, ARENA_MAX_REGULAR_SLOTS);

        // Disabled returns None; custom arena bank size parses cleanly.
        assert!(arena_pool_plan(budget_40, 4 << 20, 64 << 10, 4 << 20, 12 << 20, 64 << 10, true, None, false).is_none());
        assert_eq!(arena_bank_size_for(Some("48")), Some(48 << 20));
        assert_eq!(arena_bank_size_for(Some("8")), None);
        assert_eq!(arena_bank_size_for(Some("256")), None);
    }

    #[test]
    fn init_and_prep_arena_hlsl_compile() {
        for (name, src) in [
            ("mesh_emu_init_arena", INIT_ARENA_SOURCE),
            ("mesh_emu_prep_arena_batch", PREP_ARENA_BATCH_SOURCE),
        ] {
            let mut code = None;
            let mut err = None;
            let cname = std::ffi::CString::new(name).unwrap();
            let hr = unsafe {
                D3DCompile(
                    src.as_ptr().cast(),
                    src.len(),
                    windows::core::PCSTR(cname.as_ptr().cast()),
                    None,
                    None,
                    s!("main"),
                    s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    Some(&mut err),
                )
            };
            if hr.is_err() {
                let msg = err.map(|b| unsafe {
                    std::str::from_utf8(std::slice::from_raw_parts(
                        b.GetBufferPointer().cast::<u8>(),
                        b.GetBufferSize(),
                    ))
                    .unwrap_or("")
                    .to_string()
                });
                panic!("{name} FXC compile failed: {hr:?} {msg:?}");
            }
            assert!(code.is_some());
        }
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn init_and_prep_arena_batch_runs_on_hardware() {
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device");
        let (init_root, init_pso) = create_init_arena_pipeline(&device).expect("INIT_ARENA pipeline");
        let (prep_root, prep_pso) = create_prep_arena_batch_pipeline(&device).expect("PREP_ARENA_BATCH pipeline");

        let buffer = |kind: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
            let mut buf: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .expect("CreateCommittedResource failed");
            }
            buf.unwrap()
        };

        // Upload args buffer holding `gx` values for:
        // - 1 single-item fast-path indirect draw (draw_idx=4, gx=7, prims=64, cap=100 -> 1344 indices)
        // - 26 multi-item prefix-sum indirect draws (draw_idx=10..35, varying gx & prims)
        // - 2 overflow-clamping draws (draw_idx=510 partial clamp, draw_idx=511 full clamp -> 0)
        const ARGS_BYTES: u64 = 1024;
        let args_buf = buffer(D3D12_HEAP_TYPE_UPLOAD, ARGS_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut expected_emitted = vec![0u32; ARENA_MAX_DRAWS];
        let mut expected_start = vec![0u32; ARENA_MAX_DRAWS];
        let mut expected_init_count = vec![0u32; ARENA_MAX_DRAWS];
        // Direct draws: 0,1 compacted (init_tris=0); 2,3 order-preserving blended (init_tris=128, 256).
        let direct_draws: [(u32, u32, u32); 4] = [
            (0, 0, 0),
            (1, 384, 0),
            (2, 1152, 128),
            (3, 1536, 256),
        ];
        let direct_total_indices = 2304u32;
        for &(d, st, tris) in &direct_draws {
            expected_start[d as usize] = st;
            expected_init_count[d as usize] = tris * 3;
        }
        let mut cursor = direct_total_indices;

        // Fill args buffer:
        // word 0 = 7 (single-item order-preserving draw 4, gx=7, prims=64 -> init_count=1344)
        // words 1..27 = multi-item 26 draws (draw 10..35, alternating compacted/order-preserving)
        // word 27 = 20 (partial clamp order-preserving draw 510 -> 5 groups, init_count=1920)
        // word 28 = 10 (full clamp order-preserving draw 511 -> 0 groups, init_count=0)
        let mut gx_words = [0u32; 64];
        gx_words[0] = 7;
        let mut multi_specs: Vec<(u32, u32, u32, u32, bool)> = Vec::new();
        for k in 0..26u32 {
            let draw_idx = 10 + k;
            let gx = if k == 5 { 0 } else if k == 13 { 99999 } else { (k % 9) + 1 };
            let cap = if k == 7 { 3 } else { 4096 };
            let prims = if k % 2 == 0 { 128 } else { 64 };
            let order_preserving = k % 3 == 0;
            gx_words[1 + k as usize] = gx;
            multi_specs.push((draw_idx, prims, cap, (1 + k) * 4, order_preserving));
        }
        gx_words[27] = 20;
        gx_words[28] = 10;

        let em4 = 7u32;
        let need4 = em4 * 64 * 3;
        expected_emitted[4] = em4;
        expected_start[4] = cursor;
        expected_init_count[4] = need4;
        cursor += need4;
        for &(draw_idx, prims, cap, off, order_preserving) in &multi_specs {
            let gx = gx_words[(off / 4) as usize];
            let em = if gx > 0 && gx <= 65535 { gx.min(cap) } else { 0 };
            let need = em * prims * 3;
            expected_emitted[draw_idx as usize] = em;
            expected_start[draw_idx as usize] = if need > 0 { cursor } else { 0 };
            expected_init_count[draw_idx as usize] = if order_preserving { need } else { 0 };
            cursor += need;
        }
        let max_indices = cursor + 5 * 128 * 3 + 100;
        expected_emitted[510] = 5;
        expected_start[510] = cursor;
        expected_init_count[510] = 5 * 128 * 3;
        expected_emitted[511] = 0;
        expected_start[511] = 0;
        expected_init_count[511] = 0;

        unsafe {
            let mut p = std::ptr::null_mut();
            args_buf.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(gx_words.as_ptr(), p.cast::<u32>(), gx_words.len());
            args_buf.Unmap(0, None);
        }

        let hdr_buf = buffer(D3D12_HEAP_TYPE_DEFAULT, ARENA_HDR_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let disp_buf = buffer(D3D12_HEAP_TYPE_DEFAULT, ARENA_DISPATCH_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let rb_hdr = buffer(D3D12_HEAP_TYPE_READBACK, ARENA_HDR_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let rb_disp = buffer(D3D12_HEAP_TYPE_READBACK, ARENA_DISPATCH_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap() };
        let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap() };
        let pack = |draw_idx: u32, prims: u32, cap: u32, order_preserving: bool| -> u32 {
            (draw_idx & 0x1FF)
                | ((prims & 0x1FF) << 9)
                | ((cap.min(0x1FFF) & 0x1FFF) << 18)
                | (u32::from(order_preserving) << 31)
        };
        unsafe {
            let args_va = args_buf.GetGPUVirtualAddress();
            let hdr_va = hdr_buf.GetGPUVirtualAddress();
            let disp_va = disp_buf.GetGPUVirtualAddress();

            // 1. INIT_ARENA: direct draws 0..4 (mixed compacted + order-preserving) + cursor.
            list.SetComputeRootSignature(&init_root);
            list.SetPipelineState(&init_pso);
            list.SetComputeRootUnorderedAccessView(1, hdr_va);
            let mut ic = [0u32; 56];
            ic[0] = direct_draws.len() as u32;
            ic[1] = 1;
            ic[2] = direct_total_indices;
            ic[3] = ARENA_CURSOR_OFFSET as u32;
            for (k, &(d, st, tris)) in direct_draws.iter().enumerate() {
                ic[4 + k * 2] = (d & 0x3FF) | ((tris & 0x3F_FFFF) << 10);
                ic[4 + k * 2 + 1] = st;
            }
            list.SetComputeRoot32BitConstants(0, (4 + direct_draws.len() * 2) as u32, ic.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            uav_barrier_if_uav(&list, &hdr_buf);

            // 2. PREP_ARENA_BATCH: single-item fast path (order-preserving draw 4).
            list.SetComputeRootSignature(&prep_root);
            list.SetPipelineState(&prep_pso);
            list.SetComputeRootShaderResourceView(1, args_va);
            list.SetComputeRootUnorderedAccessView(2, disp_va);
            list.SetComputeRootUnorderedAccessView(3, hdr_va);
            let mut pc = [0u32; 56];
            pc[0] = 1;
            pc[1] = max_indices;
            pc[2] = ARENA_CURSOR_OFFSET as u32;
            pc[3] = 0;
            pc[4] = pack(4, 64, 100, true);
            pc[5] = 0;
            list.SetComputeRoot32BitConstants(0, 6, pc.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            uav_barrier_if_uav(&list, &hdr_buf);

            // 3. PREP_ARENA_BATCH: full 26-item multi-item prefix sum (draws 10..35).
            pc[0] = 26;
            for (k, &(d, prims, cap, off, op)) in multi_specs.iter().enumerate() {
                pc[4 + k * 2] = pack(d, prims, cap, op);
                pc[4 + k * 2 + 1] = off;
            }
            list.SetComputeRoot32BitConstants(0, 56, pc.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            uav_barrier_if_uav(&list, &hdr_buf);

            // 4. PREP_ARENA_BATCH: overflow clamping (order-preserving draws 510 & 511).
            pc[0] = 2;
            pc[4] = pack(510, 128, 4096, true);
            pc[5] = 27 * 4;
            pc[6] = pack(511, 128, 4096, true);
            pc[7] = 28 * 4;
            list.SetComputeRoot32BitConstants(0, 8, pc.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);

            transition(&list, &hdr_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            transition(&list, &disp_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&rb_hdr, 0, &hdr_buf, 0, ARENA_HDR_BYTES);
            list.CopyBufferRegion(&rb_disp, 0, &disp_buf, 0, ARENA_DISPATCH_BYTES);
            list.Close().unwrap();
        }

        let queue: ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap()
        };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
        unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while fence.GetCompletedValue() < 1 {
                device.GetDeviceRemovedReason().expect("PREP_ARENA device removed");
                assert!(std::time::Instant::now() < deadline, "PREP_ARENA GPU timeout");
                std::thread::yield_now();
            }
        }

        let mut ph = std::ptr::null_mut();
        let mut pd = std::ptr::null_mut();
        unsafe {
            rb_hdr.Map(0, None, Some(&mut ph)).unwrap();
            rb_disp.Map(0, None, Some(&mut pd)).unwrap();
        }
        let hdrs = unsafe { std::slice::from_raw_parts(ph.cast::<u32>(), (ARENA_HDR_BYTES / 4) as usize) };
        let disps = unsafe { std::slice::from_raw_parts(pd.cast::<u32>(), (ARENA_DISPATCH_BYTES / 4) as usize) };

        for &(d, st, tris) in &direct_draws {
            let hb = (d as usize) * 8;
            assert_eq!(&hdrs[hb..hb + 5], &[tris * 3, 1, st, 0, 0], "direct arena draw {d} header mismatch");
        }
        let check_indirect = |d: usize| {
            let hb = d * 8;
            let db = d * 4;
            assert_eq!(&disps[db..db + 3], &[expected_emitted[d], 1, 1], "indirect draw {d} dispatch mismatch");
            assert_eq!(&hdrs[hb..hb + 5], &[expected_init_count[d], 1, expected_start[d], 0, 0], "indirect draw {d} header mismatch");
        };
        check_indirect(4);
        for &(d, ..) in &multi_specs {
            check_indirect(d as usize);
        }
        check_indirect(510);
        check_indirect(511);

        // C2 overflow counters in `fast_hdr` tail (`ARENA_CURSOR_OFFSET + 4/8/12`):
        // - draw 510: want=20, emitted=5 -> +15 arena lost, +1 draw hit
        // - draw 511: want=10, emitted=0 -> +10 arena lost, +1 draw hit
        // - multi k=7: gx=8, cap=3 -> +5 cap lost
        let cw = (ARENA_CURSOR_OFFSET / 4) as usize;
        assert_eq!(hdrs[cw + 1], 25, "C2 arena lost groups counter mismatch");
        assert_eq!(hdrs[cw + 2], 2, "C2 arena hit draws counter mismatch");
        assert_eq!(hdrs[cw + 3], 5, "C2 group_cap lost groups counter mismatch");

        unsafe {
            rb_hdr.Unmap(0, None);
            rb_disp.Unmap(0, None);
        }
    }
}
