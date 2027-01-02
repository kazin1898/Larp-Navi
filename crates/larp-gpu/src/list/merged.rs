//! Deferred lightweight command recording and submission-time coalescing.
//!
//! Many graphics title command lists record only barriers, clears,
//! texture-to-texture copies, resolves, bottom-of-pipe value writes, or state
//! updates — zero draws and zero dispatches. Recording each one onto its own
//! `ID3D12GraphicsCommandList` adds PM4 list-start overhead, inter-list GPU
//! gaps, and extra `cardzones` timestamp pairs.
//!
//! When [`crate::perf_flags::opt_merge_lists`] is enabled (default ON; disable
//! with `LARP_MERGE_LISTS=0`), graphics title lists start in light mode after
//! `Reset` (and after lazy `cut` / `end_at_write`), capturing lightweight ops
//! into [`LightBuf`]. Any draw, dispatch, query, or buffer copy immediately
//! materializes a real [`crate::host::HostList`] on the recording thread so
//! heavy parallel draw recording stays multi-threaded. Lists that stay light
//! through `Close` are coalesced at submission time (after
//! `coalesce_ready_runs`) into shared host command lists while preserving
//! every `ends_at_write` fence boundary and `Repeat::syncs` cross-queue sync.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::barriers::SavedGroups;
use crate::descriptor::RtvRecord;
use crate::object::This;
use crate::queue::Written;

use super::{Barrier, CopyLocation, Detached, Rect};

/// One lightweight graphics command deferred in [`LightBuf`].
#[derive(Clone)]
pub(crate) enum LightOp {
    BarrierGroups(SavedGroups),
    LegacyBarrier(Vec<Barrier>),
    SyncWait {
        flags: u32,
        control: u32,
    },
    ClearRtv {
        record: RtvRecord,
        color: [f32; 4],
        rects: Vec<Rect>,
    },
    ClearDsv {
        record: RtvRecord,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: Vec<Rect>,
    },
    CopyResourceTex {
        dst: This,
        src: This,
    },
    CopyTextureRegionTex {
        dst: CopyLocation,
        x: u32,
        y: u32,
        z: u32,
        src: CopyLocation,
        source_box: Option<[u32; 6]>,
    },
    Resolve {
        dst: This,
        dst_sub: u32,
        src: This,
        src_sub: u32,
        format: u32,
    },
    WriteValue {
        address: u64,
        what: Written,
        bytes: usize,
    },
}

/// Deferred lightweight command buffer for a graphics list (or list part) that
/// has recorded no draws, dispatches, queries, or CPU/buffer copies.
#[derive(Clone, Default)]
pub(crate) struct LightBuf {
    pub(crate) ops: Vec<LightOp>,
    /// True if this part ends at a waited bottom-of-pipe value write and must
    /// signal the host queue's fence immediately behind its work.
    pub(crate) ends_at_write: bool,
    /// True if the title recorded `sync_wait` (pipeline sync 0x420) on this
    /// list, so `Host::submit` must order graphics behind compute (`WHY_SETUP`).
    pub(crate) repeat_syncs: bool,
}

// SAFETY: `LightOp` stores title object handles (`This`, `CopyLocation`,
// `Barrier`, `RtvRecord`) that are plain addresses to live title objects whose
// lifetimes extend past submission completion, identical to `RtvRecord` and
// `HostList`. A `LightBuf` is only mutated on its single recording thread and
// then transferred exclusively to the submission/queue thread.
unsafe impl Send for LightBuf {}

impl LightBuf {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.ops.is_empty() && !self.ends_at_write && !self.repeat_syncs
    }

    #[inline]
    pub(crate) fn is_writes_only(&self) -> bool {
        !self.ops.is_empty()
            && !self.repeat_syncs
            && self
                .ops
                .iter()
                .all(|op| matches!(op, LightOp::WriteValue { .. }))
    }

    #[inline]
    pub(crate) fn push(&mut self, op: LightOp) {
        self.ops.push(op);
    }
}

/// One detached list part held by a queue before submission-time coalescing.
pub(crate) enum Queued {
    Host(Detached),
    Light(LightBuf),
}

// Per-report-interval counters (graphics queue unless noted).
static TITLE_LISTS: AtomicU64 = AtomicU64::new(0);
static LIGHT_LISTS: AtomicU64 = AtomicU64::new(0);
static LIGHT_EMPTY_DROPPED: AtomicU64 = AtomicU64::new(0);
static LIGHT_WRITES_FOLDED: AtomicU64 = AtomicU64::new(0);
static LIGHT_ABSORBED: AtomicU64 = AtomicU64::new(0);
static LIGHT_MERGED_OUT: AtomicU64 = AtomicU64::new(0);
static HEAVY_LISTS: AtomicU64 = AtomicU64::new(0);
static CONSEC_HEAVY_PAIRS: AtomicU64 = AtomicU64::new(0);
static LAZY_CUT_SAVED: AtomicU64 = AtomicU64::new(0);
static LIGHT_MATERIALIZED: AtomicU64 = AtomicU64::new(0);
static BEHIND_INLINED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_lazy_cut_saved() {
    LAZY_CUT_SAVED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_materialized() {
    LIGHT_MATERIALIZED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_behind_inlined() {
    BEHIND_INLINED.fetch_add(1, Ordering::Relaxed);
}

/// Logs the per-frame list-merge summary alongside `mesh_emu::report(frames)`.
pub(crate) fn report(frames: f64) {
    if !crate::perf_flags::opt_merge_lists() || frames <= 0.0 {
        return;
    }
    let title = TITLE_LISTS.swap(0, Ordering::Relaxed) as f64 / frames;
    let light = LIGHT_LISTS.swap(0, Ordering::Relaxed) as f64 / frames;
    let empty_dropped = LIGHT_EMPTY_DROPPED.swap(0, Ordering::Relaxed) as f64 / frames;
    let writes_folded = LIGHT_WRITES_FOLDED.swap(0, Ordering::Relaxed) as f64 / frames;
    let absorbed = LIGHT_ABSORBED.swap(0, Ordering::Relaxed) as f64 / frames;
    let merged_out = LIGHT_MERGED_OUT.swap(0, Ordering::Relaxed) as f64 / frames;
    let heavy = HEAVY_LISTS.swap(0, Ordering::Relaxed) as f64 / frames;
    let consec_heavy = CONSEC_HEAVY_PAIRS.swap(0, Ordering::Relaxed) as f64 / frames;
    let lazy_cut_saved = LAZY_CUT_SAVED.swap(0, Ordering::Relaxed) as f64 / frames;
    let materialized = LIGHT_MATERIALIZED.swap(0, Ordering::Relaxed) as f64 / frames;
    let behind_inlined = BEHIND_INLINED.swap(0, Ordering::Relaxed) as f64 / frames;
    let host_out = heavy + merged_out;
    let saved = (title - host_out).max(0.0);
    tracing::info!(
        "list_merge/frame: title={title:.1} -> host={host_out:.1} (saved={saved:.1}: light={light:.1} -> \
         merged={merged_out:.1}, absorbed={absorbed:.1}, empty_dropped={empty_dropped:.1}, \
         writes_folded={writes_folded:.1}, lazy_cut_saved={lazy_cut_saved:.1}, \
         behind_inlined={behind_inlined:.1}; heavy={heavy:.1}, \
         consec_heavy_pairs={consec_heavy:.1}, materialized={materialized:.1})"
    );
}

/// Local summary returned by [`coalesce_generic`] for both stats and tests.
#[derive(Default, Debug, PartialEq, Eq)]
struct CoalesceCounts {
    title: u64,
    light: u64,
    empty_dropped: u64,
    writes_folded: u64,
    light_absorbed: u64,
    merged_out: u64,
    heavy: u64,
    consec_heavy_pairs: u64,
}

/// Generic submission item so [`coalesce_generic`] can be exhaustively unit
/// tested without a D3D12 device.
enum Item<H, L> {
    Host(H),
    Light(L),
}

trait LightLike {
    fn is_empty_light(&self) -> bool;
    fn is_writes_only_light(&self) -> bool;
    fn ends_at_write_light(&self) -> bool;
}

impl LightLike for LightBuf {
    #[inline]
    fn is_empty_light(&self) -> bool {
        self.is_empty()
    }

    #[inline]
    fn is_writes_only_light(&self) -> bool {
        self.is_writes_only()
    }

    #[inline]
    fn ends_at_write_light(&self) -> bool {
        self.ends_at_write
    }
}

/// Coalesces a submission `(items, order)` into `(out_hosts, out_order)`:
/// - Drops empty light items without allocating a host list.
/// - Absorbs trailing light items directly into an immediately preceding
///   single-use, still-open deferred-close host item (`host_is_appendable`),
///   closing it as soon as an `ends_at_write` light item or the next host item
///   arrives.
/// - Folds write-only light items directly onto an immediately preceding
///   single-use, non-released closed host item (preserving `ends_at_write`).
/// - Merges every remaining contiguous run of light items into a single host
///   list, splitting immediately after any light item with `ends_at_write`.
/// - Guarantees `finish_host` is called on every emitted host item before
///   returning, except at most the final single-use open host item in
///   `out_order` when `keep_last_open` is `true` (so `Host::submit` can inline
///   `copyback::behind` onto it before closing, including when it ends at a
///   bottom-of-pipe write without absorbing any subsequent title light lists).
/// - Preserves exact execution order including duplicate `order` indices.
#[allow(clippy::too_many_arguments)]
fn coalesce_generic<H, L: LightLike>(
    items: Vec<Item<H, L>>,
    order: Vec<usize>,
    keep_last_open: bool,
    host_is_foldable: impl Fn(&H) -> bool,
    host_is_open: impl Fn(&H) -> bool,
    host_ends_at_write: impl Fn(&H) -> bool,
    fold_writes: impl FnMut(&H, &L),
    append_light: impl FnMut(&H, &L),
    finish_host: impl FnMut(&H),
    merge_lights: impl FnMut(&[&L], bool) -> Option<H>,
) -> (Vec<H>, Vec<usize>, CoalesceCounts) {
    let (out_hosts, out_order, counts, _) = coalesce_generic_ex(
        items,
        order,
        keep_last_open,
        host_is_foldable,
        host_is_open,
        host_ends_at_write,
        fold_writes,
        append_light,
        finish_host,
        merge_lights,
    );
    (out_hosts, out_order, counts)
}

#[allow(clippy::too_many_arguments)]
fn coalesce_generic_ex<H, L: LightLike>(
    items: Vec<Item<H, L>>,
    order: Vec<usize>,
    keep_last_open: bool,
    host_is_foldable: impl Fn(&H) -> bool,
    host_is_open: impl Fn(&H) -> bool,
    host_ends_at_write: impl Fn(&H) -> bool,
    fold_writes: impl FnMut(&H, &L),
    append_light: impl FnMut(&H, &L),
    finish_host: impl FnMut(&H),
    merge_lights: impl FnMut(&[&L], bool) -> Option<H>,
) -> (Vec<H>, Vec<usize>, CoalesceCounts, Option<usize>) {
    let mut fold_writes = fold_writes;
    let mut append_light = append_light;
    let mut finish_host = finish_host;
    let mut merge_lights = merge_lights;
    let mut counts = CoalesceCounts::default();

    let mut use_counts = vec![0usize; items.len()];
    for &idx in &order {
        if idx < use_counts.len() {
            use_counts[idx] += 1;
        }
    }

    let mut slots: Vec<Option<Item<H, L>>> = items.into_iter().map(Some).collect();
    let mut host_remap: Vec<Option<usize>> = vec![None; slots.len()];
    let mut out_hosts: Vec<H> = Vec::with_capacity(order.len());
    let mut out_order: Vec<usize> = Vec::with_capacity(order.len());

    // Pending light indices (into `slots`) to be merged into a single host list.
    let mut pending_light: Vec<usize> = Vec::new();
    // If the immediately preceding emitted entry in `out_order` was a foldable
    // single-use host list, its `(orig_idx, out_idx)`.
    let mut prev_foldable_host: Option<(usize, usize)> = None;
    // If the immediately preceding emitted entry in `out_order` is a single-use
    // still-open non-`ends_at_write` host list that can absorb full trailing `LightBuf`s.
    let mut prev_open_host: Option<(usize, usize)> = None;
    // If `keep_last_open` is enabled, tracks the `out_idx` of the immediately
    // preceding single-use open host (including one that `ends_at_write` or a
    // freshly merged light list) so it can stay open solely for `copyback::behind`
    // if nothing else follows it in the submission.
    let mut last_open_for_behind: Option<usize> = None;

    // Whether the immediately preceding non-empty emitted entry was a host list
    // that did NOT end at a waited write (for `consec_heavy_pairs` telemetry).
    let mut last_heavy_open = false;

    let close_open_hosts = |prev_open_host: &mut Option<(usize, usize)>,
                            last_open_for_behind: &mut Option<usize>,
                            out_hosts: &[H],
                            finish_host: &mut dyn FnMut(&H)| {
        let prev_idx = prev_open_host.take().map(|(_, idx)| idx);
        let behind_idx = last_open_for_behind.take();
        if let Some(idx) = prev_idx {
            finish_host(&out_hosts[idx]);
        }
        if let Some(idx) = behind_idx
            && Some(idx) != prev_idx
        {
            finish_host(&out_hosts[idx]);
        }
    };

    let flush_pending = |pending: &mut Vec<usize>,
                         slots: &[Option<Item<H, L>>],
                         out_hosts: &mut Vec<H>,
                         out_order: &mut Vec<usize>,
                         counts: &mut CoalesceCounts,
                         merge_lights: &mut dyn FnMut(&[&L], bool) -> Option<H>,
                         prev_foldable_host: &mut Option<(usize, usize)>,
                         prev_open_host: &mut Option<(usize, usize)>,
                         last_heavy_open: &mut bool,
                         leave_open: bool| -> Option<usize> {
        if pending.is_empty() {
            return None;
        }
        let batch: Vec<&L> = pending
            .iter()
            .filter_map(|&idx| match slots[idx].as_ref() {
                Some(Item::Light(buf)) => Some(buf),
                _ => None,
            })
            .collect();
        pending.clear();
        if batch.is_empty() {
            return None;
        }
        if let Some(merged) = merge_lights(&batch, leave_open) {
            let out_idx = out_hosts.len();
            out_hosts.push(merged);
            out_order.push(out_idx);
            counts.merged_out += 1;
            *prev_foldable_host = None;
            *prev_open_host = None;
            *last_heavy_open = false;
            return leave_open.then_some(out_idx);
        }
        None
    };

    for orig_idx in order {
        if orig_idx >= slots.len() {
            continue;
        }
        counts.title += 1;
        let is_light = matches!(slots[orig_idx].as_ref(), Some(Item::Light(_)));
        if is_light {
            counts.light += 1;
            let (empty, writes_only, ends_at_write) = match slots[orig_idx].as_ref() {
                Some(Item::Light(buf)) => (
                    buf.is_empty_light(),
                    buf.is_writes_only_light(),
                    buf.ends_at_write_light(),
                ),
                _ => unreachable!(),
            };
            if empty {
                counts.empty_dropped += 1;
                continue;
            }
            if pending_light.is_empty()
                && let Some((prev_orig, prev_out)) = prev_open_host
                && use_counts[prev_orig] == 1
                && host_is_open(&out_hosts[prev_out])
                && !host_ends_at_write(&out_hosts[prev_out])
            {
                if let Some(Item::Light(buf)) = slots[orig_idx].as_ref() {
                    append_light(&out_hosts[prev_out], buf);
                }
                if writes_only {
                    counts.writes_folded += 1;
                } else {
                    counts.light_absorbed += 1;
                }
                if ends_at_write {
                    prev_open_host = None;
                    prev_foldable_host = None;
                    last_heavy_open = false;
                    if keep_last_open {
                        last_open_for_behind = Some(prev_out);
                    } else {
                        last_open_for_behind = None;
                        finish_host(&out_hosts[prev_out]);
                    }
                }
                continue;
            }
            if pending_light.is_empty()
                && writes_only
                && let Some((prev_orig, prev_out)) = prev_foldable_host
                && use_counts[prev_orig] == 1
                && host_is_foldable(&out_hosts[prev_out])
            {
                if let Some(Item::Light(buf)) = slots[orig_idx].as_ref() {
                    fold_writes(&out_hosts[prev_out], buf);
                }
                counts.writes_folded += 1;
                if ends_at_write {
                    last_heavy_open = false;
                }
                continue;
            }
            close_open_hosts(
                &mut prev_open_host,
                &mut last_open_for_behind,
                &out_hosts,
                &mut finish_host,
            );
            pending_light.push(orig_idx);
            if ends_at_write {
                last_open_for_behind = flush_pending(
                    &mut pending_light,
                    &slots,
                    &mut out_hosts,
                    &mut out_order,
                    &mut counts,
                    &mut merge_lights,
                    &mut prev_foldable_host,
                    &mut prev_open_host,
                    &mut last_heavy_open,
                    keep_last_open,
                );
            }
            continue;
        }

        // Host item: close any preceding open host and flush any pending light run first.
        close_open_hosts(
            &mut prev_open_host,
            &mut last_open_for_behind,
            &out_hosts,
            &mut finish_host,
        );
        flush_pending(
            &mut pending_light,
            &slots,
            &mut out_hosts,
            &mut out_order,
            &mut counts,
            &mut merge_lights,
            &mut prev_foldable_host,
            &mut prev_open_host,
            &mut last_heavy_open,
            false,
        );

        let out_idx = if let Some(existing) = host_remap[orig_idx] {
            existing
        } else if let Some(Item::Host(h)) = slots[orig_idx].take() {
            let idx = out_hosts.len();
            out_hosts.push(h);
            host_remap[orig_idx] = Some(idx);
            idx
        } else {
            continue;
        };

        if last_heavy_open {
            counts.consec_heavy_pairs += 1;
        }
        counts.heavy += 1;
        out_order.push(out_idx);
        let single_use = use_counts[orig_idx] == 1;
        let foldable = single_use && host_is_foldable(&out_hosts[out_idx]);
        let open = single_use && host_is_open(&out_hosts[out_idx]);
        let appendable = open && !host_ends_at_write(&out_hosts[out_idx]);
        prev_foldable_host = foldable.then_some((orig_idx, out_idx));
        prev_open_host = appendable.then_some((orig_idx, out_idx));
        if appendable {
            last_open_for_behind = keep_last_open.then_some(out_idx);
        } else if keep_last_open && open {
            last_open_for_behind = Some(out_idx);
        } else {
            finish_host(&out_hosts[out_idx]);
        }
        last_heavy_open = !host_ends_at_write(&out_hosts[out_idx]);
    }

    let kept_open_idx = if !pending_light.is_empty() {
        close_open_hosts(
            &mut prev_open_host,
            &mut last_open_for_behind,
            &out_hosts,
            &mut finish_host,
        );
        flush_pending(
            &mut pending_light,
            &slots,
            &mut out_hosts,
            &mut out_order,
            &mut counts,
            &mut merge_lights,
            &mut prev_foldable_host,
            &mut prev_open_host,
            &mut last_heavy_open,
            keep_last_open,
        )
    } else if keep_last_open
        && let Some(prev_out) = prev_open_host
            .take()
            .map(|(_, idx)| idx)
            .or_else(|| last_open_for_behind.take())
        && out_order.last() == Some(&prev_out)
        && host_is_open(&out_hosts[prev_out])
    {
        Some(prev_out)
    } else {
        close_open_hosts(
            &mut prev_open_host,
            &mut last_open_for_behind,
            &out_hosts,
            &mut finish_host,
        );
        None
    };

    for (idx, host) in out_hosts.iter().enumerate() {
        if Some(idx) != kept_open_idx {
            finish_host(host);
        }
    }

    (out_hosts, out_order, counts, kept_open_idx)
}

/// Replays a contiguous batch of [`LightBuf`]s onto an open `HostList`,
/// deduplicating back-to-back `SyncWait` global barriers and coalescing
/// back-to-back disjoint `BarrierGroups` into single `Barrier()` calls.
fn replay_light_batch(host: &crate::host::HostList, batch: &[&LightBuf]) {
    let mut flat: Vec<&LightOp> = Vec::new();
    for buf in batch {
        flat.extend(buf.ops.iter());
    }
    let mut i = 0;
    while i < flat.len() {
        match flat[i] {
            LightOp::BarrierGroups(first) => {
                let mut merged = vec![first];
                while i + 1 < flat.len() {
                    if let LightOp::BarrierGroups(next) = flat[i + 1]
                        && merged.iter().all(|prev| crate::barriers::can_merge_groups(prev, next))
                    {
                        merged.push(next);
                        i += 1;
                    } else {
                        break;
                    }
                }
                let _orders = crate::barriers::replay_title_groups_merged(host, &merged);
                #[cfg(feature = "diagnostics")]
                if _orders {
                    crate::barriers::title_ordered_indirect(host);
                }
            }
            LightOp::SyncWait { flags, control } => {
                // Collapse consecutive redundant global SyncWaits with nothing between them.
                while i + 1 < flat.len() && matches!(flat[i + 1], LightOp::SyncWait { .. }) {
                    i += 1;
                }
                #[cfg(feature = "diagnostics")]
                crate::barriers::sync_seen(
                    host,
                    false,
                    *flags,
                    *control,
                    "a global barrier ALL>ALL access COMMON>COMMON",
                );
                let _ = (flags, control);
                crate::barriers::sync_wait(host);
                #[cfg(feature = "diagnostics")]
                crate::barriers::title_ordered_indirect(host);
            }
            other => replay_single_light_op(host, other),
        }
        i += 1;
    }
}

/// Replays all [`LightOp`]s of `buf` onto an open `HostList` `host`.
pub(super) fn replay_light_buf(host: &crate::host::HostList, buf: &LightBuf) {
    replay_light_batch(host, &[buf]);
}

fn replay_single_light_op(host: &crate::host::HostList, op: &LightOp) {
    match op {
        LightOp::BarrierGroups(saved) => {
            let _orders = crate::barriers::replay_title_groups(host, saved);
            #[cfg(feature = "diagnostics")]
            if _orders {
                crate::barriers::title_ordered_indirect(host);
            }
        }
        LightOp::LegacyBarrier(barriers) => {
            super::record_legacy_barriers(host, barriers);
        }
        LightOp::SyncWait { flags, control } => {
            #[cfg(feature = "diagnostics")]
            crate::barriers::sync_seen(
                host,
                false,
                *flags,
                *control,
                "a global barrier ALL>ALL access COMMON>COMMON",
            );
            let _ = (flags, control);
            crate::barriers::sync_wait(host);
            #[cfg(feature = "diagnostics")]
            crate::barriers::title_ordered_indirect(host);
        }
        LightOp::ClearRtv {
            record,
            color,
            rects,
        } => {
            super::record_clear_rtv(host, *record, color, rects);
        }
        LightOp::ClearDsv {
            record,
            flags,
            depth,
            stencil,
            rects,
        } => {
            super::record_clear_dsv(host, *record, *flags, *depth, *stencil, rects);
        }
        LightOp::CopyResourceTex { dst, src } => {
            super::record_copy_resource_tex(host, *dst, *src);
        }
        LightOp::CopyTextureRegionTex {
            dst,
            x,
            y,
            z,
            src,
            source_box,
        } => {
            super::record_copy_texture_region_tex(
                host,
                *dst,
                *x,
                *y,
                *z,
                *src,
                source_box.as_ref(),
            );
        }
        LightOp::Resolve {
            dst,
            dst_sub,
            src,
            src_sub,
            format,
        } => {
            super::record_resolve(host, *dst, *dst_sub, *src, *src_sub, *format);
        }
        LightOp::WriteValue {
            address,
            what,
            bytes,
        } => {
            super::defer_write_on(host, *address, *what, *bytes);
        }
    }
}

/// Coalesces a submission of [`Queued`] items into host-ready [`Detached`]
/// command lists right before `Host::execute_late` (or synchronous `execute`).
pub(crate) fn coalesce_queued(
    lists: Vec<Queued>,
    order: Vec<usize>,
    host_queue: usize,
) -> (Vec<Detached>, Vec<usize>) {
    let items: Vec<Item<Detached, LightBuf>> = lists
        .into_iter()
        .map(|q| match q {
            Queued::Host(d) => Item::Host(d),
            Queued::Light(b) => Item::Light(b),
        })
        .collect();

    let compute = host_queue == crate::queues::COMPUTE;
    let keep_last_open =
        !compute && crate::perf_flags::opt_merge_lists() && crate::host::host().is_some();
    let (out_lists, out_order, counts) = coalesce_generic(
        items,
        order,
        keep_last_open,
        |d| !d.host().released(),
        |d| !d.host().is_closed() && !d.host().released(),
        |d| d.host().ends_at_write(),
        |d, light| {
            let host = d.host();
            for op in &light.ops {
                if let LightOp::WriteValue {
                    address,
                    what,
                    bytes,
                } = op
                {
                    super::defer_write_on(host, *address, *what, *bytes);
                }
            }
            if light.ends_at_write {
                host.end_at_write();
            }
        },
        |d, light| {
            let host = d.host();
            if !light.is_writes_only() {
                crate::cardzones::own(host, "layer: merged light");
            }
            replay_light_buf(host, light);
            if light.repeat_syncs {
                host.mark_syncs();
            }
            if light.ends_at_write {
                host.end_at_write();
            }
        },
        |d| {
            if !d.host().is_closed() {
                d.host().close();
            }
        },
        |batch, leave_open| {
            let host = super::fresh_list(compute)?;
            crate::cardzones::own(&host, crate::cardzones::START);
            replay_light_batch(&host, batch);
            let mut any_syncs = false;
            let mut ends_at_write = false;
            for buf in batch {
                any_syncs |= buf.repeat_syncs;
                ends_at_write |= buf.ends_at_write;
            }
            if any_syncs {
                host.mark(crate::host::Repeat {
                    syncs: true,
                    again: false,
                    worked: false,
                });
            }
            if ends_at_write {
                host.end_at_write();
            }
            if !leave_open {
                host.close();
            }
            Some(Detached::from_host(host))
        },
    );

    if host_queue == crate::queues::GRAPHICS {
        TITLE_LISTS.fetch_add(counts.title, Ordering::Relaxed);
        LIGHT_LISTS.fetch_add(counts.light, Ordering::Relaxed);
        LIGHT_EMPTY_DROPPED.fetch_add(counts.empty_dropped, Ordering::Relaxed);
        LIGHT_WRITES_FOLDED.fetch_add(counts.writes_folded, Ordering::Relaxed);
        LIGHT_ABSORBED.fetch_add(counts.light_absorbed, Ordering::Relaxed);
        LIGHT_MERGED_OUT.fetch_add(counts.merged_out, Ordering::Relaxed);
        HEAVY_LISTS.fetch_add(counts.heavy, Ordering::Relaxed);
        CONSEC_HEAVY_PAIRS.fetch_add(counts.consec_heavy_pairs, Ordering::Relaxed);
    }

    (out_lists, out_order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MockHost {
        ops: RefCell<Vec<String>>,
        ends_at_write: RefCell<bool>,
        closed: RefCell<bool>,
        released: bool,
    }

    impl MockHost {
        fn new(tag: &str, ends_at_write: bool) -> Self {
            Self {
                ops: RefCell::new(vec![tag.to_owned()]),
                ends_at_write: RefCell::new(ends_at_write),
                closed: RefCell::new(true),
                released: false,
            }
        }

        fn open(tag: &str) -> Self {
            Self {
                ops: RefCell::new(vec![tag.to_owned()]),
                ends_at_write: RefCell::new(false),
                closed: RefCell::new(false),
                released: false,
            }
        }

        fn open_eaw(tag: &str) -> Self {
            Self {
                ops: RefCell::new(vec![tag.to_owned()]),
                ends_at_write: RefCell::new(true),
                closed: RefCell::new(false),
                released: false,
            }
        }

        fn released(tag: &str) -> Self {
            Self {
                ops: RefCell::new(vec![tag.to_owned()]),
                ends_at_write: RefCell::new(false),
                closed: RefCell::new(true),
                released: true,
            }
        }
    }

    #[derive(Clone, Debug)]
    struct MockLight {
        ops: Vec<String>,
        writes_only: bool,
        ends_at_write: bool,
    }

    impl MockLight {
        fn empty() -> Self {
            Self {
                ops: Vec::new(),
                writes_only: false,
                ends_at_write: false,
            }
        }

        fn ops(ops: &[&str], ends_at_write: bool) -> Self {
            Self {
                ops: ops.iter().map(|s| (*s).to_owned()).collect(),
                writes_only: false,
                ends_at_write,
            }
        }

        fn write(tag: &str, ends_at_write: bool) -> Self {
            Self {
                ops: vec![tag.to_owned()],
                writes_only: true,
                ends_at_write,
            }
        }
    }

    impl LightLike for MockLight {
        fn is_empty_light(&self) -> bool {
            self.ops.is_empty() && !self.ends_at_write
        }
        fn is_writes_only_light(&self) -> bool {
            !self.ops.is_empty() && self.writes_only
        }
        fn ends_at_write_light(&self) -> bool {
            self.ends_at_write
        }
    }

    fn run_coalesce_opt(
        items: Vec<Item<MockHost, MockLight>>,
        order: Vec<usize>,
        keep_last_open: bool,
    ) -> (Vec<MockHost>, Vec<usize>, CoalesceCounts) {
        coalesce_generic(
            items,
            order,
            keep_last_open,
            |h| !h.released,
            |h| !*h.closed.borrow() && !h.released,
            |h| *h.ends_at_write.borrow(),
            |h, l| {
                h.ops.borrow_mut().extend(l.ops.iter().cloned());
                if l.ends_at_write {
                    *h.ends_at_write.borrow_mut() = true;
                }
            },
            |h, l| {
                assert!(!*h.closed.borrow(), "cannot append light ops to a closed host list");
                h.ops.borrow_mut().extend(l.ops.iter().cloned());
                if l.ends_at_write {
                    *h.ends_at_write.borrow_mut() = true;
                }
            },
            |h| {
                *h.closed.borrow_mut() = true;
            },
            |batch, leave_open| {
                let mut ops = Vec::new();
                let mut eaw = false;
                for b in batch {
                    ops.extend(b.ops.iter().cloned());
                    eaw |= b.ends_at_write;
                }
                Some(MockHost {
                    ops: RefCell::new(ops),
                    ends_at_write: RefCell::new(eaw),
                    closed: RefCell::new(!leave_open),
                    released: false,
                })
            },
        )
    }

    fn run_coalesce(
        items: Vec<Item<MockHost, MockLight>>,
        order: Vec<usize>,
    ) -> (Vec<MockHost>, Vec<usize>, CoalesceCounts) {
        run_coalesce_opt(items, order, false)
    }

    #[test]
    fn keep_last_open_leaves_only_final_single_use_open_host_for_behind() {
        // Case 1: ends with open heavy + trailing light (no ends_at_write).
        let items = vec![
            Item::Host(MockHost::open("heavy1")),
            Item::Host(MockHost::open("heavy2")),
            Item::Light(MockLight::ops(&["b1"], false)),
        ];
        let (hosts, order, _) = run_coalesce_opt(items, vec![0, 1, 2], true);
        assert_eq!(order, vec![0, 1]);
        assert!(*hosts[0].closed.borrow(), "earlier heavy must be closed");
        assert!(!*hosts[1].closed.borrow(), "final open heavy stays open for copyback::behind");

        // Case 2: ends with ends_at_write light -> final host stays open solely
        // for `copyback::behind`, and closes if another light follows instead of absorbing it.
        let items = vec![
            Item::Host(MockHost::open("heavy1")),
            Item::Light(MockLight::ops(&["w1"], true)),
        ];
        let (hosts, order, _) = run_coalesce_opt(items, vec![0, 1], true);
        assert_eq!(order, vec![0]);
        assert!(!*hosts[0].closed.borrow(), "final ends_at_write host stays open for copyback::behind");
        assert!(*hosts[0].ends_at_write.borrow());

        let items = vec![
            Item::Host(MockHost::open("heavy1")),
            Item::Light(MockLight::ops(&["w1"], true)),
            Item::Light(MockLight::ops(&["after"], false)),
        ];
        let (hosts, order, _) = run_coalesce_opt(items, vec![0, 1, 2], true);
        assert_eq!(order, vec![0, 1]);
        assert!(*hosts[0].closed.borrow(), "non-final ends_at_write host must be closed");
        assert_eq!(*hosts[0].ops.borrow(), vec!["heavy1", "w1"]);
        assert!(!*hosts[1].closed.borrow(), "final merged light stays open for copyback::behind");
        assert_eq!(*hosts[1].ops.borrow(), vec!["after"]);

        // Case 3: open heavy that already ends_at_write stays open when final,
        // never absorbs a trailing title light list, and closes if anything follows.
        let items = vec![Item::Host(MockHost::open_eaw("heavy_eaw"))];
        let (hosts, order, _) = run_coalesce_opt(items, vec![0], true);
        assert_eq!(order, vec![0]);
        assert!(!*hosts[0].closed.borrow(), "final single-use open ends_at_write host stays open for behind");

        let items = vec![
            Item::Host(MockHost::open_eaw("heavy_eaw")),
            Item::Light(MockLight::ops(&["after"], false)),
        ];
        let (hosts, order, _) = run_coalesce_opt(items, vec![0, 1], true);
        assert_eq!(order, vec![0, 1]);
        assert!(*hosts[0].closed.borrow(), "ends_at_write host must close when followed by light");
        assert_eq!(*hosts[0].ops.borrow(), vec!["heavy_eaw"]);
        assert!(!*hosts[1].closed.borrow(), "trailing merged light stays open for behind");
        assert_eq!(*hosts[1].ops.borrow(), vec!["after"]);

        // Case 4: duplicate final host -> MUST be closed.
        let items = vec![Item::Host(MockHost::open("dup"))];
        let (hosts, _, _) = run_coalesce_opt(items, vec![0, 0], true);
        assert!(*hosts[0].closed.borrow(), "duplicate host must be closed");

        // Case 5: ends with merged light (both non-eaw and ends_at_write) -> only final stays open.
        let items = vec![
            Item::Host(MockHost::new("closed_h", false)),
            Item::Light(MockLight::ops(&["b1"], true)),
            Item::Light(MockLight::ops(&["b2"], true)),
        ];
        let (hosts, order, _) = run_coalesce_opt(items, vec![0, 1, 2], true);
        assert_eq!(order, vec![0, 1, 2]);
        assert!(*hosts[0].closed.borrow());
        assert!(*hosts[1].closed.borrow(), "earlier ends_at_write merged light must be closed");
        assert!(!*hosts[2].closed.borrow(), "final ends_at_write merged light stays open for behind");
    }

    #[test]
    fn absorbs_trailing_lights_into_open_heavy_and_splits_at_ends_at_write() {
        let items = vec![
            Item::Light(MockLight::ops(&["lead_barrier"], false)),
            Item::Host(MockHost::open("heavy1")),
            Item::Light(MockLight::ops(&["b1"], false)),
            Item::Light(MockLight::ops(&["clear1"], false)),
            Item::Host(MockHost::open("heavy2")),
            Item::Light(MockLight::ops(&["b2", "w2"], true)),
            Item::Light(MockLight::ops(&["after_fence_copy"], false)),
        ];
        let (hosts, order, counts) = run_coalesce(items, vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(order, vec![0, 1, 2, 3]);
        assert_eq!(hosts.len(), 4);
        assert!(hosts.iter().all(|h| *h.closed.borrow()), "every emitted host must be closed");
        assert_eq!(*hosts[0].ops.borrow(), vec!["lead_barrier"]);
        assert_eq!(*hosts[1].ops.borrow(), vec!["heavy1", "b1", "clear1"]);
        assert!(!*hosts[1].ends_at_write.borrow());
        assert_eq!(*hosts[2].ops.borrow(), vec!["heavy2", "b2", "w2"]);
        assert!(*hosts[2].ends_at_write.borrow());
        assert_eq!(*hosts[3].ops.borrow(), vec!["after_fence_copy"]);
        assert_eq!(counts.light_absorbed, 3);
        assert_eq!(counts.merged_out, 2);
        assert_eq!(counts.heavy, 2);
    }

    #[test]
    fn does_not_absorb_lights_into_duplicate_open_heavy_and_closes_it() {
        let items = vec![
            Item::Host(MockHost::open("dup_heavy")),
            Item::Light(MockLight::ops(&["b1"], false)),
        ];
        let (hosts, order, counts) = run_coalesce(items, vec![0, 1, 0]);
        assert_eq!(order, vec![0, 1, 0]);
        assert!(hosts.iter().all(|h| *h.closed.borrow()), "duplicate open host must still be closed");
        assert_eq!(*hosts[0].ops.borrow(), vec!["dup_heavy"]);
        assert_eq!(*hosts[1].ops.borrow(), vec!["b1"]);
        assert_eq!(counts.light_absorbed, 0);
        assert_eq!(counts.merged_out, 1);
    }

    #[test]
    fn merges_contiguous_light_lists_and_splits_at_waited_writes() {
        let items = vec![
            Item::Light(MockLight::ops(&["barrier1"], false)),
            Item::Light(MockLight::ops(&["clear1"], false)),
            Item::Light(MockLight::ops(&["barrier2", "w1"], true)),
            Item::Light(MockLight::ops(&["copy1"], false)),
            Item::Light(MockLight::ops(&["barrier3"], false)),
        ];
        let (hosts, order, counts) = run_coalesce(items, vec![0, 1, 2, 3, 4]);
        assert_eq!(order, vec![0, 1]);
        assert_eq!(hosts.len(), 2);
        assert_eq!(
            *hosts[0].ops.borrow(),
            vec!["barrier1", "clear1", "barrier2", "w1"]
        );
        assert!(*hosts[0].ends_at_write.borrow());
        assert_eq!(*hosts[1].ops.borrow(), vec!["copy1", "barrier3"]);
        assert!(!*hosts[1].ends_at_write.borrow());
        assert_eq!(counts.title, 5);
        assert_eq!(counts.light, 5);
        assert_eq!(counts.merged_out, 2);
    }

    #[test]
    fn folds_write_only_light_list_onto_preceding_host_and_drops_empty() {
        let items = vec![
            Item::Host(MockHost::new("draw1", false)),
            Item::Light(MockLight::write("waited_write", true)),
            Item::Light(MockLight::empty()),
            Item::Host(MockHost::new("draw2", false)),
            Item::Host(MockHost::new("draw3", false)),
        ];
        let (hosts, order, counts) = run_coalesce(items, vec![0, 1, 2, 3, 4]);
        assert_eq!(order, vec![0, 1, 2]);
        assert_eq!(hosts.len(), 3);
        assert_eq!(*hosts[0].ops.borrow(), vec!["draw1", "waited_write"]);
        assert!(*hosts[0].ends_at_write.borrow());
        assert_eq!(*hosts[1].ops.borrow(), vec!["draw2"]);
        assert_eq!(*hosts[2].ops.borrow(), vec!["draw3"]);
        assert_eq!(counts.empty_dropped, 1);
        assert_eq!(counts.writes_folded, 1);
        assert_eq!(counts.merged_out, 0);
        // draw1 ended at waited_write, so draw1->draw2 is NOT an open consecutive pair;
        // draw2->draw3 IS an open consecutive pair.
        assert_eq!(counts.consec_heavy_pairs, 1);
    }

    #[test]
    fn does_not_fold_writes_onto_repeated_or_released_host_list() {
        let items = vec![
            Item::Host(MockHost::new("dup_draw", false)),
            Item::Light(MockLight::write("w1", true)),
            Item::Host(MockHost::released("setup_released")),
            Item::Light(MockLight::write("w2", false)),
        ];
        // Index 0 appears twice in order, so w1 must NOT fold onto index 0;
        // index 2 is released, so w2 must NOT fold onto index 2.
        let (hosts, order, counts) = run_coalesce(items, vec![0, 1, 0, 2, 3]);
        assert_eq!(counts.writes_folded, 0);
        assert_eq!(counts.merged_out, 2);
        assert_eq!(order, vec![0, 1, 0, 2, 3]);
        assert_eq!(*hosts[0].ops.borrow(), vec!["dup_draw"]);
        assert!(!*hosts[0].ends_at_write.borrow());
        assert_eq!(*hosts[1].ops.borrow(), vec!["w1"]);
        assert!(*hosts[1].ends_at_write.borrow());
        assert_eq!(*hosts[3].ops.borrow(), vec!["w2"]);
    }

    #[test]
    fn duplicate_light_indices_in_order_replay_both_occurrences() {
        let items = vec![
            Item::Light(MockLight::ops(&["b"], false)),
            Item::Host(MockHost::new("d", false)),
        ];
        let (hosts, order, counts) = run_coalesce(items, vec![0, 0, 1, 0]);
        assert_eq!(order, vec![0, 1, 2]);
        assert_eq!(*hosts[0].ops.borrow(), vec!["b", "b"]);
        assert_eq!(*hosts[1].ops.borrow(), vec!["d"]);
        assert_eq!(*hosts[2].ops.borrow(), vec!["b"]);
        assert_eq!(counts.merged_out, 2);
        assert_eq!(counts.heavy, 1);
    }
}
