//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Float algebra and
//! contraction require fast math. The other transformations are exact.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which). Adjacent raw dword reads can share one masked load
//!   when their byte addresses are provably consecutive.
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. Draw-invariant table reads and heap handles can also
//!   come from a common dominator outside the loop. A program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`INT_RANGE`]: redundant unsigned address clamps and masks are removed
//!   using integer bounds, and chains of integer casts collapse to one cast.
//! - [`IDIOMS`]: native bitfield and floating-point idioms, including
//!   keeping float bits in their original type through register joins.
//! - [`GUARDS`]: an ALU result used only on one side of a select does not
//!   need to preserve its inputs for lanes on the other side.
//! - [`WIDE`]: contiguous raw SRV loads within a write-free region coalesce
//!   into wide vector loads (up to 4 dwords), and 176-byte interval scan loops
//!   rewrite into Wave32 cooperative ballot scans.
//! - [`DOM_LOADS`]: raw SRV loads are reused across dominated blocks while
//!   every path between them preserves memory.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    CONSTANTS_REACH, ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_STRIDES_COUNT,
    SLOT_TABLES, USER_DATA_SPACE, heap_view_slot,
};

mod amd_branches;
use amd_branches::AmdBranches;

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// Reuse and coalesce reads within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Reuse immutable reads and place draw-invariant descriptor computations.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Unsigned address bounds and integer cast chains.
pub const INT_RANGE: u32 = 128;
/// Native bitfield, float classification, register join, lane and quad idioms.
pub const IDIOMS: u32 = 1024;
/// Eliminate redundant per-lane register selects by tracing guarded uses.
pub const GUARDS: u32 = 2048;
/// Coalesce contiguous raw SRV loads within a block/memory region and
/// rewrite cooperative interval scans.
pub const WIDE: u32 = 4096;
/// Reuse raw SRV loads across blocks dominated by the original load, while
/// every path preserves its memory.
pub const DOM_LOADS: u32 = 8192;
/// The passes over the module.
pub const MODULE: u32 =
    DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | INT_RANGE | IDIOMS | GUARDS | WIDE | DOM_LOADS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A native 16-bit value (`half` or `i16`), as a result or an operand.
    pub native_16bit: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    BufferRead(usize, u32, Vec<V>),
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Read-only view of a [`Module`]'s tables needed for zero-allocation value-numbering
/// hashing and equality in [`InstSet`], matching [`Module::key_of`].
struct KeyCtx<'a> {
    insts: &'a [Inst],
    types: &'a [TypeDef],
    funcs: &'a [Func],
    consts: &'a [(Ty, Const)],
    fast_fp: bool,
}

impl KeyCtx<'_> {
    #[inline]
    fn bin_commutes(&self, op: Bin, ty: Ty) -> bool {
        matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
            && (matches!(self.types[ty.0 as usize], TypeDef::Int(_))
                || (self.fast_fp
                    && matches!(self.types[ty.0 as usize], TypeDef::Float | TypeDef::Half)))
    }

    #[inline]
    fn call_commutes(&self, f: u32, args: &[V]) -> bool {
        if args.len() < 3 {
            return false;
        }
        let opcode = match args[0] {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        };
        let name = self.funcs[f as usize].name.as_str();
        matches!(
            (name, args.len(), opcode),
            ("dx.op.binary.i32", 3, Some(37..=40)) | ("dx.op.tertiary.i32", 4, Some(48 | 49))
        ) || (self.fast_fp
            && matches!(
                (name, args.len(), opcode),
                ("dx.op.binary.f32" | "dx.op.binary.f16", 3, Some(35 | 36))
                    | ("dx.op.tertiary.f32" | "dx.op.tertiary.f16", 4, Some(46))
            ))
    }
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(ctx: &KeyCtx<'_>, i: u32) -> Option<u64> {
    let inst = &ctx.insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            let commutes = ctx.bin_commutes(*op, inst.ty);
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            if ctx.call_commutes(*f, args) && args[2] < args[1] {
                args[0].hash(&mut h);
                args[2].hash(&mut h);
                args[1].hash(&mut h);
                for a in &args[3..] {
                    a.hash(&mut h);
                }
            } else {
                for a in args {
                    a.hash(&mut h);
                }
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(ctx: &KeyCtx<'_>, a_idx: u32, b_idx: u32) -> bool {
    let ia = &ctx.insts[a_idx as usize];
    let ib = &ctx.insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = ctx.bin_commutes(*op1, ia.ty);
            let c2 = ctx.bin_commutes(*op2, ib.ty);
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => {
            if f1 != f2 || args1.len() != args2.len() {
                return false;
            }
            if ctx.call_commutes(*f1, args1) {
                let (a1, b1) = if args1[2] < args1[1] {
                    (args1[2], args1[1])
                } else {
                    (args1[1], args1[2])
                };
                let (a2, b2) = if args2[2] < args2[1] {
                    (args2[2], args2[1])
                } else {
                    (args2[1], args2[2])
                };
                args1[0] == args2[0] && a1 == a2 && b1 == b2 && args1[3..] == args2[3..]
            } else {
                args1 == args2
            }
        }
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, ctx: &KeyCtx<'_>, i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(ctx, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(ctx, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Handle category for guarded same-BB `rawBufferLoad.i32(mask=1)` coalescing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CoalesceHandle {
    /// Host-managed fixed raw tables (`t252`, `t253`, `t255`): non-straddling.
    HostTable,
    /// `SLOT_MEMORY` (`t254`, 64 KiB pages) or a direct `heap_view_slot()`
    /// heap raw SRV: coalesce strictly inside one 16B-aligned granule.
    AlignedGranule16,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Annotate,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    depth: Vec<usize>,
}

impl Tree {
    fn common(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            if self.depth[a] >= self.depth[b] {
                a = self.idom[a];
            } else {
                b = self.idom[b];
            }
        }
        a
    }

    /// The block dominating a natural loop from outside, for each member
    /// of that loop. If loops nest, use the outermost one.
    fn loop_preheaders(&self) -> Vec<Option<usize>> {
        let mut headers = vec![None::<usize>; self.preds.len()];
        let mut seen = vec![usize::MAX; self.preds.len()];
        for &header in &self.order[1..] {
            let mut stack = Vec::new();
            for &tail in &self.preds[header] {
                if self.common(header, tail) == header {
                    stack.push(tail);
                }
            }
            if stack.is_empty() {
                continue;
            }
            stack.push(header);
            while let Some(b) = stack.pop() {
                if seen[b] == header {
                    continue;
                }
                seen[b] = header;
                if headers[b].is_none_or(|old| self.depth[header] < self.depth[old]) {
                    headers[b] = Some(header);
                }
                if b != header {
                    stack.extend(&self.preds[b]);
                }
            }
        }
        headers
            .into_iter()
            .map(|h| h.map(|h| self.idom[h]))
            .collect()
    }
}

struct RawRead {
    inst: u32,
    func: u32,
    handle: V,
    align: V,
    terms: Vec<V>,
    offset: u32,
    width: u32,
}

/// A value number for a draw-invariant expression.
struct DescriptorValue {
    inst: u32,
    common: usize,
    move_to: Option<usize>,
    across_blocks: bool,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// Which values are the same in every active lane of a wave
/// ([`Module::wave_uniformity`]).
struct Uniformity {
    /// Per instruction: its value is, in the block it stands in.
    values: Vec<bool>,
    /// Per instruction: that block (`usize::MAX`: none).
    def: Vec<usize>,
    /// Per loop: its blocks.
    loops: Vec<Vec<bool>>,
    /// Per block: the loops around it.
    around: Vec<Vec<u32>>,
    /// Per loop: its lanes can leave it in different rounds.
    apart: Vec<bool>,
}

impl Uniformity {
    /// Whether `v` is the same in every lane that reads it in block `b`. Behind a
    /// loop that lanes leave in different rounds, each has the value of its own last
    /// round, though the lanes of any one round agreed on it: a waterfall's
    /// `WaveReadLaneFirst`, say.
    fn at(&self, m: &Module, v: V, b: usize) -> bool {
        let V::Inst(i) = v else { return true };
        if !self.values[i as usize] {
            return false;
        }
        let def = self.def[i as usize];
        if def == b || def == usize::MAX || b == usize::MAX {
            return true;
        }
        self.around[def].iter().all(|&l| {
            let l = l as usize;
            !self.apart[l] || self.loops[l][b] || self.is_steady(m, i, l)
        })
    }

    /// Whether instruction `i` of loop `l` computes the same in every round.
    fn is_steady(&self, m: &Module, i: u32, l: usize) -> bool {
        let op = &m.insts[i as usize].op;
        let fixed = match op {
            Op::Phi(_) => false,
            // (a uniform read is one of read-only memory)
            Op::Call(f, _) => m
                .funcs
                .get(*f as usize)
                .is_some_and(|f| matches!(effect(f), Effect::Pure | Effect::Reads)),
            _ => true,
        };
        let mut outside = true;
        for_each_operand(op, |v| {
            if let V::Inst(x) = v {
                let def = self.def[x as usize];
                outside &= def != usize::MAX && !self.loops[l][def];
            }
        });
        fixed && outside
    }
}

type FxHashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FxHasher>>;

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
    or_pairs: FxHashSet<(V, V)>,
    or_pairs_undo: Vec<(V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
            or_pairs: FxHashSet::default(),
            or_pairs_undo: Vec::new(),
        }
    }

    fn pair_key(a: V, b: V) -> (V, V) {
        if a <= b { (a, b) } else { (b, a) }
    }

    fn record_or_pair(&mut self, a: V, b: V) {
        if a == b {
            return;
        }
        let key = Self::pair_key(a, b);
        if self.or_pairs.insert(key) {
            self.or_pairs_undo.push(key);
        }
    }

    fn has_or_pair(&self, a: V, b: V) -> bool {
        self.or_pairs.contains(&Self::pair_key(a, b))
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Demand {
    #[default]
    Unused,
    When(V, bool),
    Always,
}

impl Demand {
    fn record(self, demands: &mut [Self], operand: V) {
        if let V::Inst(i) = operand {
            let previous = &mut demands[i as usize];
            if *previous == Self::Unused {
                *previous = self;
            } else if *previous != self && self != Self::Unused {
                *previous = Self::Always;
            }
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// Both operands have the same integer width and the predicate is EQ through SLE.
fn integer_compare(p: u8, x: u64, y: u64, bits: u32) -> bool {
    match p {
        pred::EQ => x == y,
        pred::NE => x != y,
        pred::IUGT => x > y,
        pred::IUGE => x >= y,
        pred::IULT => x < y,
        pred::IULE => x <= y,
        pred::SGT => signed(bits, x) > signed(bits, y),
        pred::SGE => signed(bits, x) >= signed(bits, y),
        pred::SLT => signed(bits, x) < signed(bits, y),
        pred::SLE => signed(bits, x) <= signed(bits, y),
        _ => unreachable!("non-integer comparison"),
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// A guarded `v_mul_legacy_f32` ([`Module::guarded_legacy_mul`]).
#[derive(Clone, Copy)]
struct LegacyMul {
    /// The select.
    id: u32,
    /// The plain product it guards.
    product: u32,
    cond: V,
    a: V,
    b: V,
    /// The one factor compared with zero; `None` for both.
    only: Option<V>,
}

/// Guarded products of one block and what is computed from them, in order.
#[derive(Default)]
struct LegacyRun {
    products: Vec<LegacyMul>,
    cone: Vec<u32>,
    members: HashSet<u32>,
}

impl LegacyRun {
    /// Fewer products than this do not pay for the branch.
    const LEAST: usize = 4;
    /// More gain nothing, and keep what the run reads in registers for longer.
    const MOST: usize = 24;
    /// Instructions computed twice.
    const MOST_CODE: usize = 128;

    fn add(&mut self, i: u32) {
        self.cone.push(i);
        self.members.insert(i);
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let branches = AmdBranches::for_host(
            crate::emit::amd_branches(),
            crate::emit::host_is_amd(),
            crate::emit::by_hash::current_hash(),
        );
        self.optimise_with_branches(passes, branches);
    }

    fn optimise_with_branches(&mut self, passes: u32, branches: AmdBranches) {
        let mut ped_search = branches.ped_search && passes & FACTS != 0;
        let plain_branches = branches.plain_branches && passes & FOLD != 0;
        let mut moved_srv_loads = FxHashSet::default();
        if passes & (MODULE & !DEAD & !WIDE) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..8 {
                let mut changed = false;
                if passes & FOLD != 0 {
                    changed |= self.factor_select_i1();
                }
                changed |= self.merge(passes);
                if ped_search && self.fold_ped_search() {
                    ped_search = false;
                    changed = true;
                }
                if passes & LOADS != 0 {
                    let effects = self.effects();
                    changed |= self.coalesce_raw_loads_i32(&effects);
                }
                if passes & FOLD != 0 {
                    changed |= self.simplify_select_trees();
                    changed |= self.narrow_guarded_selects();
                    changed |= self.prune();
                    if plain_branches {
                        changed |= self.branch_on_plain_conditions();
                    }
                    if passes & WIDE != 0 {
                        changed |= self.rewrite_interval_scan_loops();
                    }
                    let reached = if passes & DEAD != 0 {
                        let effects = self.effects();
                        Some(self.drop_dead_insts(&effects))
                    } else {
                        None
                    };
                    changed |= self.simplify_cfg(reached);
                    if super::super::lower::host_is_amd() && self.thread_constant_phi_branches() {
                        changed = true;
                        self.simplify_cfg(None);
                    }
                }
                if passes & WIDE != 0 {
                    changed |= self.coalesce_raw_loads();
                }
                if passes & REUSE != 0 {
                    changed |= self.hoist_loop_invariant(&mut moved_srv_loads);
                    changed |= self.hoist_heap_handles();
                }
                if passes & FOLD != 0 {
                    changed |= self.fold_uniform_wave_reads();
                    changed |= self.collapse_invariant_wave_waterfalls();
                }
                if passes & (FOLD | WIDE) == (FOLD | WIDE) {
                    changed |= self.rewrite_interval_scan_loops();
                }
                if !changed {
                    break;
                }
            }
            // The last round's reuse and hoisting can make one more index
            // uniform, and the rounds may have run out before reading it.
            if passes & FOLD != 0 && self.fold_uniform_wave_reads() {
                self.merge(passes);
            }
        } else if passes & WIDE != 0 {
            self.coalesce_raw_loads();
        }
        // A final merge/cleanup round can leave a negated branch condition.
        if plain_branches && self.branch_on_plain_conditions() {
            self.prune();
        }
        if passes & (GUARDS | DEAD) == (GUARDS | DEAD) && !self.blocks.is_empty() {
            self.drop_dead();
            if self.remove_guarded_selects() {
                self.merge(passes);
            }
        }
        if passes & FIXED != 0 && !self.blocks.is_empty() {
            self.place_descriptors();
        }
        if passes & (FIXED | FOLD | DEAD) == (FIXED | FOLD | DEAD) && !self.blocks.is_empty() {
            self.fold_simple_diamonds();
        }
        if passes & (IDIOMS | DEAD) == (IDIOMS | DEAD) {
            self.retype_float_joins();
            if !self.whole_quad.is_empty() {
                self.fold_quad_derivatives();
            }
        }
        if self.rdna_legacy_mul && passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.blocks.is_empty() {
            self.simplify_legacy_muls_rdna();
        }
        if self.allow_fmad_contract && passes & (FOLD | DEAD) == (FOLD | DEAD) {
            self.contract_non_strict_fmad();
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD) {
            // Run after our explicit DXIL FMad pass. Driver contraction
            // under fast-math flags is still up to the driver.
            self.fold_scaled_integer_guards();
            if self.sink_vs_output_seeds() {
                if passes & DEAD != 0 {
                    self.drop_dead();
                }
                self.simplify_cfg(None);
            }
            self.merge_linear_blocks();
        }
        if passes & LOADS != 0 {
            self.coalesce_raw_reads();
        }
        if passes & GUARDS != 0 && passes & (REUSE | FIXED) != 0 {
            if passes & (INT_RANGE | REUSE) == (INT_RANGE | REUSE) {
                self.share_view_shift_bounds();
            }
            // Retyping and widening can expose matches after the first walk.
            self.merge(passes & (REUSE | FIXED));
        }
        if passes & (LOADS | DEAD) == (LOADS | DEAD)
            && self.narrow_raw_loads()
            && passes & WIDE != 0
            && self.coalesce_raw_loads()
        {
            self.narrow_raw_loads();
        }
        // A handle made in a branch of a loop kept its load in the loop. The
        // passes since the rounds moved handles out, and such a load can follow.
        if passes & REUSE != 0 && super::super::lower::host_is_amd() {
            self.hoist_loop_invariant(&mut moved_srv_loads);
        }
        // Last, so no later pass moves or merges code across the new blocks,
        // and both sides hold the same `FMad`s.
        if self.rdna_legacy_mul && passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.blocks.is_empty() {
            self.split_legacy_muls_on_nan();
        }
        if super::super::lower::host_is_amd() && !self.blocks.is_empty() {
            if passes & REUSE != 0 {
                self.sink_past_loops();
            }
            // The NaN split joins every value of a run, read or not: a phi nothing
            // reads must not count as a reader.
            if passes & DEAD != 0 {
                self.drop_dead();
            }
            if passes & FACTS != 0 {
                self.skip_regions_dead_under_flag();
            }
            // (before the swizzle, which takes the addresses as they stand)
            if let Some(lanes) = self.expand_lanes {
                self.expand_outer_loop(lanes);
            }
            if crate::emit::by_hash::current_hash() == 0xfd46_5200_3220_8bed {
                self.swizzle_histogram_lds_banks();
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
            self.dedup_barriers();
        } else if passes & (FOLD | INT_RANGE | FIXED | LOADS | IDIOMS | WIDE | DOM_LOADS) != 0 {
            // Folding can remove the last call to an intrinsic. Its unused
            // declaration is invalid even when instruction DCE is disabled.
            self.drop_unused_functions();
        }
    }

    fn barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && let Some(&mode) = args.get(1)
            && let Some((_, bits)) = self.int_k(mode)
        {
            return Some(bits as u32);
        }
        None
    }

    /// Drops redundant back-to-back `dx.op.barrier` calls within a block when no
    /// memory read or write stands between them and one barrier's fence flags cover the other.
    fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            self.funcs[*f as usize].name == "dx.op.barrier"
                                || matches!(
                                    self.class(&effects, inst_idx),
                                    Effect::Reads | Effect::Writes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// Operations whose output depends only on the operands of this lane.
    /// Memory, handles and operations that observe other lanes end the walk.
    fn propagates_demand(&self, op: &Op) -> bool {
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) => true,
            Op::Call(f, args) => {
                let Some(name) = self.funcs[*f as usize].name.strip_prefix("dx.op.") else {
                    return false;
                };
                match name.split('.').next().unwrap() {
                    "unary" => args
                        .first()
                        .and_then(|&v| self.int_value(v))
                        .is_some_and(|code| matches!(code, 6..=29)),
                    "binary"
                    | "tertiary"
                    | "unaryBits"
                    | "isSpecialFloat"
                    | "legacyF16ToF32"
                    | "legacyF32ToF16" => true,
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Trace use conditions back from register selects, including through
    /// shared ALU expressions if every use needs the same lanes.
    fn remove_guarded_selects(&mut self) -> bool {
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut demands = vec![Demand::Unused; self.insts.len()];
        let mut repl = vec![None; self.insts.len()];
        // A phi is an edge use and can refer to an instruction on a back
        // edge. Seed it before the walk and keep it outside select domains.
        for &b in &tree.order {
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                Demand::Always.record(&mut demands, c);
            }
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    Demand::Always.record(&mut demands, v);
                });
            }
        }
        let mut changed = false;
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.iter().rev() {
                let op = &self.insts[i as usize].op;
                let demand = demands[i as usize];
                if demand == Demand::Unused && !self.has_effect(&effects, i) {
                    continue;
                }
                if let Op::Select(c, t, f) = *op {
                    if let Demand::When(guard, holds) = demand
                        && guard == c
                    {
                        let chosen = if holds { t } else { f };
                        demand.record(&mut demands, chosen);
                        repl[i as usize] = Some(chosen);
                        changed = true;
                    } else {
                        Demand::Always.record(&mut demands, c);
                        Demand::When(c, true).record(&mut demands, t);
                        Demand::When(c, false).record(&mut demands, f);
                    }
                } else {
                    let operands = if self.propagates_demand(op) {
                        demand
                    } else {
                        Demand::Always
                    };
                    for_each_operand(op, |v| operands.record(&mut demands, v));
                }
            }
        }
        if changed {
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
            }
            self.rewrite_values(&repl);
        }
        changed
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        let mut depth = vec![0; n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
            depth[b] = depth[idom[b]] + 1;
        }
        Tree {
            order,
            children,
            preds,
            idom,
            depth,
        }
    }

    fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(xi) = v else { return None };
        let is = |x: V, bit: u64| self.int_k(x) == Some((1, bit));
        match self.insts[xi as usize].op {
            Op::Select(c, t, f) if is(t, 0) && is(f, 1) => Some(c),
            Op::Bin(Bin::Xor, x, y) if is(y, 1) => Some(x),
            Op::Bin(Bin::Xor, x, y) if is(x, 1) => Some(y),
            _ => None,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) => {
                if holds {
                    facts.record_or_pair(a, b);
                } else {
                    self.learn(a, false, facts, depth - 1);
                    self.learn(b, false, facts, depth - 1);
                }
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                // If exactly one arm is a constant equal to `!holds`, the select
                // can evaluate to `holds` only by taking the other arm.
                let is_bool_k = |val: V, expected: bool| {
                    self.int_k(val) == Some((1, u64::from(expected)))
                };
                match (is_bool_k(t, !holds), is_bool_k(f, !holds)) {
                    (true, false) => {
                        self.learn(c, false, facts, depth - 1);
                        self.learn(f, holds, facts, depth - 1);
                    }
                    (false, true) => {
                        self.learn(c, true, facts, depth - 1);
                        self.learn(t, holds, facts, depth - 1);
                    }
                    (false, false) => {
                        if holds && is_bool_k(t, true) {
                            facts.record_or_pair(c, f);
                        } else if !holds
                            && is_bool_k(t, false)
                            && let Some(nf) = self.bool_not(f)
                        {
                            facts.record_or_pair(c, nf);
                        }
                        if t == f {
                            self.learn(t, holds, facts, depth - 1);
                        } else if !holds && t == c {
                            self.learn(c, false, facts, depth - 1);
                            self.learn(f, false, facts, depth - 1);
                        } else if holds && f == c {
                            self.learn(c, true, facts, depth - 1);
                            self.learn(t, true, facts, depth - 1);
                        } else {
                            // Common-conjunct (`holds == true`, `Bin::And`) or
                            // common-disjunct (`holds == false`, `Bin::Or`) learning:
                            // any value implied by BOTH arms must equal `holds`
                            // regardless of `c`.
                            let want_op = if holds { Bin::And } else { Bin::Or };
                            let implied = |v: V| -> [Option<V>; 3] {
                                if let V::Inst(j) = v
                                    && let Op::Bin(op, x, y) = self.insts[j as usize].op
                                    && op == want_op
                                {
                                    [Some(v), Some(x), Some(y)]
                                } else {
                                    [Some(v), None, None]
                                }
                            };
                            let ts = implied(t);
                            let fs = implied(f);
                            for tv in ts.into_iter().flatten() {
                                if fs.contains(&Some(tv)) {
                                    self.learn(tv, holds, facts, depth - 1);
                                }
                            }
                        }
                    }
                    (true, true) => {}
                }
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    /// Simplifies boolean/select expressions implied by dominated [`Facts`].
    fn fold_with_facts(&self, facts: &Facts, i: u32, yes: V) -> Option<V> {
        if facts.or_pairs.is_empty() {
            return None;
        }
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) if facts.has_or_pair(a, b) => Some(yes),
            Op::Select(c, t, f) => {
                let V::Inst(fi) = f else { return None };
                match self.insts[fi as usize].op {
                    Op::Bin(Bin::And, p, q)
                        if (p == t && facts.has_or_pair(c, q))
                            || (q == t && facts.has_or_pair(c, p)) =>
                    {
                        Some(t)
                    }
                    Op::Select(c2, t2, _) if t2 == t && facts.has_or_pair(c, c2) => Some(t),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded(v, depth);
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Some(32.0),
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Phi(incoming) if !incoming.is_empty() && incoming.len() <= 4 => {
                let mut max = f32::NEG_INFINITY;
                for &(x, _) in incoming {
                    max = max.max(of(x)?);
                }
                Some(max)
            }
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else { return None };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn match_mbcnt_clamped_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        match &self.insts[idx as usize].op {
            Op::Select(cond, t, f) => {
                let V::Inst(ci) = *cond else { return None };
                let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
                    return None;
                };
                if self.int_k(k) != Some((32, 32)) {
                    return None;
                }
                match p {
                    pred::IUGE if self.int_k(*t) == Some((32, 32)) && *f == x => Some(x),
                    pred::IULT if self.int_k(*f) == Some((32, 32)) && *t == x => Some(x),
                    _ => None,
                }
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                let [op_v, a, b] = args.as_slice() else {
                    return None;
                };
                if self.int_k(*op_v) != Some((32, 40)) {
                    return None;
                }
                if self.int_k(*b) == Some((32, 32)) {
                    Some(*a)
                } else if self.int_k(*a) == Some((32, 32)) {
                    Some(*b)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn match_mbcnt_excess_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        let Op::Select(cond, t, f) = self.insts[idx as usize].op else {
            return None;
        };
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
            return None;
        };
        if self.int_k(k) != Some((32, 32)) {
            return None;
        }
        let is_sub_32 = |sub_v: V| -> bool {
            let V::Inst(si) = sub_v else { return false };
            matches!(
                self.insts[si as usize].op,
                Op::Bin(Bin::Sub, a, b) if a == x && self.int_k(b) == Some((32, 32))
            )
        };
        match p {
            pred::IULT if self.int_k(t) == Some((32, 0)) && is_sub_32(f) => Some(x),
            pred::IUGE if self.int_k(f) == Some((32, 0)) && is_sub_32(t) => Some(x),
            _ => None,
        }
    }

    fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(idx) = v else {
            return u32::MAX;
        };
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::And, a, b) => {
                self.u32_upper_bound(*a, depth - 1)
                    .min(self.u32_upper_bound(*b, depth - 1))
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((32, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.u32_upper_bound(*a, depth - 1) >> sh
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Add, a, b) => self
                .u32_upper_bound(*a, depth - 1)
                .saturating_add(self.u32_upper_bound(*b, depth - 1)),
            Op::Cast(Cast::ZExt, x) => {
                if let Some(from_bits) = self.int_bits(self.type_of(*x))
                    && from_bits < 32
                {
                    let src_max = ((1u64 << from_bits) - 1) as u32;
                    self.u32_upper_bound(*x, depth - 1).min(src_max)
                } else {
                    u32::MAX
                }
            }
            Op::Select(_cond, t, f) => {
                if let Some(x) = self.match_mbcnt_excess_32(v) {
                    let ub = self.u32_upper_bound(x, depth - 1);
                    if ub < u32::MAX {
                        return ub.saturating_sub(32);
                    }
                }
                self.u32_upper_bound(*t, depth - 1)
                    .max(self.u32_upper_bound(*f, depth - 1))
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                if let [op_v, a, b] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 40))
                {
                    self.u32_upper_bound(*a, depth - 1)
                        .min(self.u32_upper_bound(*b, depth - 1))
                } else {
                    u32::MAX
                }
            }
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.waveGetLaneIndex" => {
                let mw = crate::emit::lower::host_max_wave();
                if mw > 0 && mw <= 64 {
                    mw - 1
                } else {
                    u32::MAX
                }
            }
            _ => u32::MAX,
        }
    }

    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(id) = v else { return None };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb))
                } else if let Some((a_bits, ka)) = self.int_k(a)
                    && a_bits == bits
                {
                    Some((b, ka))
                } else {
                    None
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb.wrapping_neg()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn low_zero_bits(&self, v: V) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32).trailing_zeros();
        }
        let V::Inst(id) = v else {
            return 0;
        };
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, s) => self.int_k(*s).map_or(0, |(_, k)| k.min(32) as u32),
            Op::Bin(Bin::Mul | Bin::And, a, b) => {
                let za = self.int_k(*a).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                let zb = self.int_k(*b).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                za.max(zb)
            }
            _ => 0,
        }
    }

    fn is_wave_uniform_handle_index(&self, v: V) -> bool {
        if self.int_k(v).is_some() {
            return true;
        }
        let V::Inst(i) = v else {
            return false;
        };
        let Op::Call(f, _) = &self.insts[i as usize].op else {
            return false;
        };
        self.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32"
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    fn fold_bitcast(&mut self, v: V, to: Ty) -> Option<V> {
        let from = self.type_of(v);
        if from == to {
            return Some(v);
        }
        if let Some(&Op::Cast(Cast::Bitcast, x)) = self.op_of(v)
            && self.type_of(x) == to
        {
            return Some(x);
        }
        let V::Const(c) = v else { return None };
        match self.consts[c as usize].1 {
            Const::Int(bits)
                if self.types[to.0 as usize] == TypeDef::Float
                    && self.int_bits(from) == Some(32) =>
            {
                Some(self.f32(bits as u32))
            }
            Const::Int(bits)
                if self.types[to.0 as usize] == TypeDef::Half
                    && self.int_bits(from) == Some(16) =>
            {
                Some(self.f16(bits as u16))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Half(bits) if self.int_bits(to) == Some(16) => {
                Some(self.int_const(to, i64::from(bits as i16)))
            }
            _ => None,
        }
    }

    fn negated_float(&self, v: V) -> Option<V> {
        let &Op::Bin(Bin::Sub, zero, x) = self.op_of(v)? else {
            return None;
        };
        (self.f32_value(zero) == Some(0.0)).then_some(x)
    }

    fn negated_half(&self, v: V) -> Option<V> {
        let &Op::Bin(Bin::Sub, zero, x) = self.op_of(v)? else {
            return None;
        };
        self.f16_bits(zero)
            .is_some_and(|b| (b & 0x7fff) == 0)
            .then_some(x)
    }

    fn binary_i32_operands(&self, op: &Op, opcode: i64) -> Option<(V, V)> {
        let Op::Call(f, args) = op else { return None };
        let [code, a, b] = args[..] else {
            return None;
        };
        (self.int_value(code) == Some(opcode) && self.funcs[*f as usize].name == "dx.op.binary.i32")
            .then_some((a, b))
    }

    /// The unsigned input and limit of a DXIL UMin with at least one constant operand.
    fn umin_limit(&self, op: &Op) -> Option<(V, u64)> {
        let (a, b) = self.binary_i32_operands(op, 40)?;
        self.int_k(b)
            .map(|(_, limit)| (a, limit))
            .or_else(|| self.int_k(a).map(|(_, limit)| (b, limit)))
    }

    fn and_mask(&self, v: V, k: u32) -> Option<V> {
        let &Op::Bin(Bin::And, a, b) = self.op_of(v)? else {
            return None;
        };
        [(a, b), (b, a)]
            .into_iter()
            .find_map(|(a, b)| (self.int_k(b) == Some((32, k.into()))).then_some(a))
    }

    fn unary_arg(&self, v: V, name: &str, opcode: i64) -> Option<V> {
        let &[code, x] = self.call_args(v, name)? else {
            return None;
        };
        (self.int_value(code) == Some(opcode)).then_some(x)
    }

    fn rounded_half_source(&self, v: V) -> Option<V> {
        self.unary_arg(v, "dx.op.legacyF32ToF16", 130)
    }

    /// The widening conversion consumes only the low half of its operand.
    fn widened_half_source(&self, bits: V) -> Option<V> {
        let bits = self.and_mask(bits, 0xffff).unwrap_or(bits);
        if let Some(&Op::Bin(Bin::LShr, packed, shift)) = self.op_of(bits)
            && self.int_value(shift) == Some(16)
        {
            let high = |v| match self.op_of(v) {
                Some(&Op::Bin(Bin::Shl, x, n)) if self.int_value(n) == Some(16) => {
                    self.rounded_half_source(x)
                }
                _ => None,
            };
            return match self.op_of(packed) {
                Some(&Op::Bin(Bin::Or, a, b)) => [(a, b), (b, a)].into_iter().find_map(|(a, b)| {
                    (self.unsigned_max(b, 32, 6) <= 0xffff)
                        .then(|| high(a))
                        .flatten()
                }),
                _ => high(packed),
            };
        }
        if let Some(&Op::Bin(Bin::Or, a, b)) = self.op_of(bits) {
            return [(a, b), (b, a)].into_iter().find_map(|(a, b)| {
                self.rounded_half_source(a)
                    .filter(|_| self.low_bits_zero(b, 16, 6))
            });
        }
        self.rounded_half_source(bits)
    }

    fn low_ones_width(&self, v: V) -> Option<V> {
        let &Op::Bin(Bin::Sub, shifted, one) = self.op_of(v)? else {
            return None;
        };
        let &Op::Bin(Bin::Shl, base, n) = self.op_of(shifted)? else {
            return None;
        };
        (self.int_k(one) == Some((32, 1)) && base == one).then_some(n)
    }

    /// The comparison of an unsigned value against 32, with the true side
    /// taken at 32 and above.
    fn at_least_32(&self, test: V) -> Option<V> {
        match *self.op_of(test)? {
            Op::Cmp(pred::IUGE, x, n) | Op::Cmp(pred::IULE, n, x)
                if self.int_k(n) == Some((32, 32)) =>
            {
                Some(x)
            }
            Op::Cmp(pred::IUGT, x, n) | Op::Cmp(pred::IULT, n, x)
                if self.int_k(n) == Some((32, 31)) =>
            {
                Some(x)
            }
            _ => None,
        }
    }

    fn countbits_clamp(&self, bits: V) -> Option<V> {
        let &Op::Select(test, full, partial) = self.op_of(bits)? else {
            return None;
        };
        let x = self.at_least_32(test)?;
        let n = self.low_ones_width(partial)?;
        if self.int_k(full) != Some((32, u32::MAX.into())) {
            return None;
        }
        if self.and_mask(n, 31) == Some(x) || (n == x && self.unsigned_max(x, 32, 6) <= 31) {
            return Some(x);
        }
        // Reuse may have narrowed (x & 63) & 31 to x & 31.
        let base = self.and_mask(x, 63)?;
        (self.and_mask(n, 31) == Some(base)).then_some(x)
    }

    fn lane_count_pair(&self, a: V, b: V) -> Option<V> {
        for (low, high) in [(a, b), (b, a)] {
            let candidate = |low, high| {
                let y = self.match_mbcnt_clamped_32(high)?;
                let &Op::Select(test, zero, sub) = self.op_of(y)? else {
                    return None;
                };
                let &Op::Bin(Bin::Sub, x, n) = self.op_of(sub)? else {
                    return None;
                };
                let clamped = self.match_mbcnt_clamped_32(low) == Some(x);
                if !clamped && !(low == x && self.unsigned_max(x, 32, 6) <= 32) {
                    return None;
                }
                let low_half = match *self.op_of(test)? {
                    Op::Cmp(pred::IULT, v, k) | Op::Cmp(pred::IUGT, k, v) => {
                        v == x && self.int_k(k) == Some((32, 32))
                    }
                    Op::Cmp(pred::IULE, v, k) | Op::Cmp(pred::IUGE, k, v) => {
                        v == x && self.int_k(k) == Some((32, 31))
                    }
                    _ => false,
                };
                (low_half && self.int_k(n) == Some((32, 32)) && self.int_k(zero) == Some((32, 0)))
                    .then_some(x)
            };
            if let Some(x) = candidate(low, high) {
                return Some(x);
            }
        }
        None
    }

    fn replace_with_umin(&mut self, i: u32, x: V, limit: u32, changed: &mut bool) -> Option<V> {
        if self.unsigned_max(x, 32, 8) <= u64::from(limit) {
            return Some(x);
        }
        let ty = self.int(32);
        let ty = self.func_ty(ty, vec![ty; 3]);
        let V::Func(f) = self.function("dx.op.binary.i32", ty, Some(Attr::ReadNone), false) else {
            unreachable!()
        };
        let code = self.i32(40);
        let k = self.i32(limit);
        self.insts[i as usize].op = Op::Call(f, vec![code, x, k]);
        *changed = true;
        None
    }

    /// Recognise the two-instruction forms of a narrow bitfield extract.
    /// Keep the operation in the same block and preserve its i32 result.
    fn bitfield_extract(&mut self, i: u32, mul_operand: &[bool]) -> Option<(u32, u32, V, V)> {
        if self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return None;
        }
        let shift = |v| match self.int_k(v) {
            Some((32, n @ 0..=31)) => Some(n as u32),
            _ => None,
        };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                let (x, bits) = self
                    .int_k(b)
                    .map(|bits| (a, bits))
                    .or_else(|| self.int_k(a).map(|bits| (b, bits)))?;
                let (32, bits) = bits else { return None };
                let width = bits.trailing_ones();
                if !(1..=31).contains(&width) || mask(width) != bits {
                    return None;
                }
                let &Op::Bin(Bin::LShr, value, offset) = self.op_of(x)? else {
                    return None;
                };
                // Unlike a plain shift, Ubfe takes its offset modulo 32.
                (self.unsigned_max(offset, 32, 6) <= 31).then_some((52, width, offset, value))
            }
            Op::Bin(right @ (Bin::LShr | Bin::AShr), x, r) => {
                let &Op::Bin(Bin::Shl, value, l) = self.op_of(x)? else {
                    return None;
                };
                let (l, r) = (shift(l)?, shift(r)?);
                if l == 0 || r < l {
                    return None;
                }
                // Preserve `AShr(Shl(x, 8), 8)` when feeding `Bin::Mul` so AMDGPU
                // lowers `v_mul_i32_i24`/`v_mad_i32_i24` at full rate (4x faster than
                // quarter-rate `v_mul_lo_u32` on RDNA 1) instead of opaque `Ibfe`.
                if right == Bin::AShr && l == 8 && r == 8 && mul_operand.get(i as usize).copied().unwrap_or(false) {
                    return None;
                }
                let opcode = if right == Bin::AShr { 51 } else { 52 };
                Some((opcode, 32 - r, self.i32(r - l), value))
            }
            _ => None,
        }
    }

    fn fold_idiom(&mut self, i: u32, uniform: &[bool], mul_operand: &[bool], changed: &mut bool) -> Option<V> {
        if let Some((opcode, width, offset, value)) = self.bitfield_extract(i, mul_operand) {
            let ty = self.int(32);
            let sig = self.func_ty(ty, vec![ty; 4]);
            let V::Func(f) = self.function("dx.op.tertiary.i32", sig, Some(Attr::ReadNone), false)
            else {
                unreachable!()
            };
            let code = self.i32(opcode);
            let width = self.i32(width);
            self.insts[i as usize].op = Op::Call(f, vec![code, width, offset, value]);
            *changed = true;
            return None;
        }
        if let Op::Bin(Bin::Add, a, b) = self.insts[i as usize].op
            && let Some(x) = self.lane_count_pair(a, b)
        {
            return self.replace_with_umin(i, x, 64, changed);
        }
        let v = V::Inst(i);
        if self.fast_fp
            && let Some(bits) = self.unary_arg(v, "dx.op.legacyF16ToF32", 131)
        {
            return self.widened_half_source(bits);
        }
        if let Some(bits) = self.unary_arg(v, "dx.op.unaryBits.i32", 31) {
            if let Some((32, bits)) = self.int_k(bits) {
                return Some(self.i32(bits.count_ones()));
            }
            if let Some(x) = self.countbits_clamp(bits) {
                return self.replace_with_umin(i, x, 32, changed);
            }
            let n = self.low_ones_width(bits)?;
            return (self.unsigned_max(n, 32, 6) <= 31).then_some(n);
        }
        let x = self
            .unary_arg(v, "dx.op.waveReadLaneFirst.i32", 118)
            .or_else(|| {
                let &[opcode, x, _] = self.call_args(v, "dx.op.waveReadLaneAt.i32")? else {
                    return None;
                };
                (self.int_value(opcode) == Some(117)).then_some(x)
            })?;
        // Every legal source lane has the same value. The DXIL result is
        // undefined on inactive sources and helpers. In particular, replacing
        // both reads of a uniform value in the ballot + helper fallback lets the
        // selects collapse and leaves any independent ballot users intact.
        self.uniform_value(x, uniform).then_some(x)
    }

    fn quad_float_read(&self, v: V, reads: &HashSet<V>) -> Option<(V, u64)> {
        let &Op::Cast(Cast::Bitcast, read) = self.op_of(v)? else {
            return None;
        };
        if !reads.contains(&read) {
            return None;
        }
        let &[code, x, lane] = self.call_args(read, "dx.op.quadReadLaneAt.i32")? else {
            return None;
        };
        let (32, lane) = self.int_k(lane)? else {
            return None;
        };
        (self.int_value(code) == Some(122)).then_some((x, lane))
    }

    fn quad_difference(&self, i: u32, reads: &HashSet<V>) -> Option<(V, u32, u32)> {
        let inst = &self.insts[i as usize];
        let Op::Bin(Bin::Sub, a, b) = inst.op else {
            return None;
        };
        if self.types[inst.ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let (x, a) = self.quad_float_read(a, reads)?;
        let (y, b) = self.quad_float_read(b, reads)?;
        if x != y {
            return None;
        }
        let opcode = match (a, b) {
            (1, 0) | (3, 2) => 85,
            (2, 0) | (3, 1) => 86,
            _ => return None,
        };
        Some((x, opcode, b as u32))
    }

    fn fold_quad_derivatives(&mut self) {
        for block in 0..self.blocks.len() {
            if !self.whole_quad.contains(&block) {
                continue;
            }
            let mut reads = HashSet::new();
            let mut floats = HashMap::new();
            for i in std::mem::take(&mut self.blocks[block].body) {
                if let Some((x, opcode, lane)) = self.quad_difference(i, &reads) {
                    let (float, i32t) = (self.float(), self.int(32));
                    let input = *floats.entry(x).or_insert_with(|| {
                        if let Some(&Op::Cast(Cast::Bitcast, f)) = self.op_of(x)
                            && self.type_of(f) == float
                        {
                            f
                        } else {
                            self.cast(block, Cast::Bitcast, x, float)
                        }
                    });
                    // DXIL coarse derivatives may choose either row or column.
                    // Compute the fine difference, then take it from the named pair.
                    let ty = self.func_ty(float, vec![i32t, float]);
                    let f = self.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
                    let code = self.i32(opcode);
                    let fine = self.call(block, f, vec![code, input]);
                    let ty = self.func_ty(float, vec![i32t, float, i32t]);
                    let V::Func(f) =
                        self.function("dx.op.quadReadLaneAt.f32", ty, Some(Attr::NoUnwind), false)
                    else {
                        unreachable!()
                    };
                    let code = self.i32(122);
                    let lane = self.i32(lane);
                    self.insts[i as usize].op = Op::Call(f, vec![code, fine, lane]);
                } else if let Op::Call(f, _) = self.insts[i as usize].op {
                    match self.funcs[f as usize].name.as_str() {
                        "dx.op.quadReadLaneAt.i32" => {
                            reads.insert(V::Inst(i));
                        }
                        "dx.op.discard" => reads.clear(),
                        _ => {}
                    }
                }
                self.blocks[block].body.push(i);
            }
        }
    }

    /// VGPRs carry float bits through chains of selects and phis, including
    /// back edges. Retype a connected set of joins together when all of its
    /// inputs are float bits and its only external uses cast back to float.
    fn retype_float_joins(&mut self) {
        let (float, i32t) = (self.float(), self.int(32));
        let instructions = || {
            self.blocks
                .iter()
                .flat_map(|b| b.phis.iter().chain(&b.body).copied())
        };
        let joins: Vec<_> = instructions()
            .filter(|&i| {
                let inst = &self.insts[i as usize];
                inst.ty == i32t && matches!(inst.op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        if joins.is_empty() {
            return;
        }
        let mut index = vec![None; self.insts.len()];
        for (n, &i) in joins.iter().enumerate() {
            index[i as usize] = Some(n);
        }
        let join_index = |v: V| match v {
            V::Inst(i) => index[i as usize],
            _ => None,
        };
        let mut neighbors = vec![Vec::new(); joins.len()];
        let mut blocked = vec![false; joins.len()];
        for (n, &i) in joins.iter().enumerate() {
            let mut input = |v| {
                if let Some(m) = join_index(v) {
                    if n != m {
                        neighbors[n].push(m);
                        neighbors[m].push(n);
                    }
                } else if !matches!(v, V::Const(_))
                    && !matches!(self.op_of(v), Some(&Op::Cast(Cast::Bitcast, f))
                        if self.type_of(f) == float)
                {
                    blocked[n] = true;
                }
            };
            match &self.insts[i as usize].op {
                Op::Phi(incoming) => incoming.iter().for_each(|&(v, _)| input(v)),
                &Op::Select(_, a, b) => {
                    input(a);
                    input(b);
                }
                _ => unreachable!(),
            }
        }
        let mut casts = Vec::new();
        let mut block_use = |v| {
            if let Some(n) = join_index(v) {
                blocked[n] = true;
            }
        };
        for i in instructions() {
            let inst = &self.insts[i as usize];
            if let Op::Cast(Cast::Bitcast, v) = inst.op
                && inst.ty == float
                && let Some(n) = join_index(v)
            {
                casts.push((i, n));
            } else if index[i as usize].is_none() {
                for_each_operand(&inst.op, &mut block_use);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                block_use(v);
            }
        }
        let mut seen = vec![false; joins.len()];
        let mut convert = vec![false; joins.len()];
        let mut repl = vec![None; self.insts.len()];
        for (cast, n) in casts {
            if !seen[n] {
                let mut component = vec![n];
                seen[n] = true;
                let mut cursor = 0;
                while let Some(&m) = component.get(cursor) {
                    cursor += 1;
                    for &next in &neighbors[m] {
                        if !seen[next] {
                            seen[next] = true;
                            component.push(next);
                        }
                    }
                }
                if component.iter().all(|&m| !blocked[m]) {
                    for m in component {
                        convert[m] = true;
                    }
                }
            }
            if convert[n] {
                repl[cast as usize] = Some(V::Inst(joins[n]));
            }
        }
        for (n, &i) in joins.iter().enumerate() {
            if !convert[n] {
                continue;
            }
            let mut op = self.insts[i as usize].op.clone();
            let mut input = |v: V| {
                if join_index(v).is_some() {
                    v
                } else if self.undef_value(v) {
                    self.undef(float)
                } else {
                    self.fold_bitcast(v, float).expect("proved float bits")
                }
            };
            match &mut op {
                Op::Phi(incoming) => incoming.iter_mut().for_each(|(v, _)| *v = input(*v)),
                Op::Select(_, a, b) => {
                    *a = input(*a);
                    *b = input(*b);
                }
                _ => unreachable!(),
            }
            self.insts[i as usize] = super::Inst { ty: float, op };
        }
        self.rewrite_values(&repl);
    }

    /// A conservative bound for integer address expressions. Stop at unknown
    /// producers and at arithmetic that could wrap at the operand's width.
    fn unsigned_max(&self, v: V, bits: u32, depth: u32) -> u64 {
        if let Some((_, k)) = self.int_k(v) {
            return k;
        }
        let full = mask(bits);
        let V::Inst(i) = v else { return full };
        if depth == 0 {
            return full;
        }
        let bound = |x| self.unsigned_max(x, bits, depth - 1);
        let constant = |x| self.int_k(x).map(|(_, k)| k);
        let op = &self.insts[i as usize].op;
        match *op {
            Op::Bin(Bin::And, a, b) => {
                let a = bound(a);
                if a == 0 { 0 } else { a.min(bound(b)) }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                // The numeric maximum is not itself a mask of possible bits.
                let possible = |x| {
                    constant(x).unwrap_or_else(|| {
                        u64::MAX.checked_shr(bound(x).leading_zeros()).unwrap_or(0)
                    })
                };
                let a = possible(a);
                if a == full { full } else { a | possible(b) }
            }
            Op::Bin(Bin::Add, a, b) => bound(a).saturating_add(bound(b)).min(full),
            Op::Bin(Bin::Mul, a, b) => bound(a).saturating_mul(bound(b)).min(full),
            Op::Bin(Bin::LShr | Bin::Shl, a, b) => {
                let Some(n) = constant(b).filter(|&n| n < u64::from(bits)) else {
                    return full;
                };
                let max = bound(a);
                if matches!(op, Op::Bin(Bin::LShr, ..)) {
                    max >> n
                } else if max <= full >> n {
                    max << n
                } else {
                    full & (full << n)
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let from = self.int_bits(self.type_of(x)).expect("integer extension");
                self.unsigned_max(x, from, depth - 1)
            }
            Op::Select(c, a, b) => {
                let a_max = if bits == 32 && self.is_heap_view_offset(c, a) {
                    CONSTANTS_REACH
                } else {
                    bound(a)
                };
                if a_max == full {
                    full
                } else {
                    a_max.max(bound(b))
                }
            }
            Op::Phi(ref incoming) if !incoming.is_empty() => {
                // A cycle reaches the depth limit and contributes the full
                // range, unless a mask or clamp on the back edge bounds it.
                let mut max = 0;
                for &(x, _) in incoming {
                    max = max.max(bound(x));
                    if max == full {
                        break;
                    }
                }
                max
            }
            Op::Extract(..) | Op::Cast(Cast::Bitcast, _)
                if self.int_bits(self.type_of(v)) == Some(32)
                    && self.host_table_dword(v) == Some(SLOT_SHIFTS) =>
            {
                12
            }
            Op::Call(f, ref args) => {
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.legacyF32ToF16"
                    && args.first().and_then(|&op| self.int_value(op)) == Some(130)
                {
                    0xFFFF
                } else if name == "dx.op.tertiary.i32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(52)
                    && let Some((_, w)) = self.int_k(args[1])
                {
                    let w = (w as u32) & 31;
                    (1u64 << w) - 1
                } else if name == "dx.op.tertiary.i32"
                    && let &[opcode, a, b, c] = args.as_slice()
                    && self.int_value(opcode) == Some(49)
                {
                    bound(a)
                        .saturating_mul(bound(b))
                        .saturating_add(bound(c))
                        .min(full)
                } else if let Some((a, b)) = self.binary_i32_operands(op, 40) {
                    bound(a).min(bound(b))
                } else if let Some((a, b)) = self.binary_i32_operands(op, 39) {
                    bound(a).max(bound(b))
                } else {
                    full
                }
            }
            _ => full,
        }
    }

    fn add_cannot_wrap(&self, a: V, b: V, bits: u32, depth: u32) -> bool {
        self.unsigned_max(a, bits, depth)
            .checked_add(self.unsigned_max(b, bits, depth))
            .is_some_and(|max| max <= mask(bits))
    }

    fn low_bits_zero(&self, v: V, count: u32, depth: u32) -> bool {
        if count == 0 {
            return true;
        }
        if let Some((_, k)) = self.int_k(v) {
            return k.trailing_zeros() >= count;
        }
        if depth == 0 {
            return false;
        }
        let aligned = |x| self.low_bits_zero(x, count, depth - 1);
        match self.op_of(v) {
            Some(&Op::Bin(Bin::Shl, x, s)) => self.int_k(s).is_some_and(|(bits, s)| {
                s < u64::from(bits)
                    && self.low_bits_zero(x, count.saturating_sub(s as u32), depth - 1)
            }),
            Some(&Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b))
            | Some(&Op::Select(_, a, b)) => aligned(a) && aligned(b),
            Some(&Op::Bin(Bin::And, a, b)) => aligned(a) || aligned(b),
            _ => false,
        }
    }

    fn instruction_uses(&self) -> Vec<u32> {
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }
        uses
    }

    /// Share the remaining address range across reads of the same shifted view.
    /// For shift <= L <= INT_MAX, min(max(off, off + shift), L) is exactly
    /// min(off, L - shift) + shift. If off <= L the sum cannot wrap, and
    /// otherwise both forms return L, even when the original sum wrapped.
    /// Preserve each lane's own offset arithmetic and the Blackwell clamp.
    fn share_view_shift_bounds(&mut self) {
        let mut uses = None;
        for blk in &self.blocks {
            for &id in &blk.body {
                let op = &self.insts[id as usize].op;
                let Some((V::Inst(max), limit @ 0x7fff_ffc0)) = self.umin_limit(op) else {
                    continue;
                };
                let Some((a, b)) = self.binary_i32_operands(&self.insts[max as usize].op, 39)
                else {
                    continue;
                };
                for (sum, off) in [(a, b), (b, a)] {
                    let V::Inst(add) = sum else { continue };
                    let Op::Bin(Bin::Add, x, y) = self.insts[add as usize].op else {
                        continue;
                    };
                    let shift = if off == x {
                        y
                    } else if off == y {
                        x
                    } else {
                        continue;
                    };
                    if !matches!(shift, V::Inst(_)) || self.unsigned_max(shift, 32, 6) > limit {
                        continue;
                    }
                    let counts = uses.get_or_insert_with(|| self.instruction_uses());
                    if counts[add as usize] != 1 || counts[max as usize] != 1 {
                        continue;
                    }
                    let Op::Call(f, args) = &self.insts[id as usize].op else {
                        unreachable!()
                    };
                    let bound = if args[1] == V::Inst(max) {
                        args[2]
                    } else {
                        args[1]
                    };
                    let clamp = Op::Call(*f, vec![args[0], off, sum]);
                    self.insts[add as usize].op = Op::Bin(Bin::Sub, bound, shift);
                    self.insts[max as usize].op = clamp;
                    self.insts[id as usize].op = Op::Bin(Bin::Add, V::Inst(max), shift);
                    break;
                }
            }
        }
    }

    /// The sum in UMax(sum, term) is already at least term if it cannot wrap.
    fn nonwrapping_max_sum(&self, op: &Op) -> Option<V> {
        let (a, b) = self.binary_i32_operands(op, 39)?;
        for (sum, term) in [(a, b), (b, a)] {
            if let Some(&Op::Bin(Bin::Add, x, y)) = self.op_of(sum)
                && (term == x || term == y)
                && self.add_cannot_wrap(x, y, 32, 8)
            {
                return Some(sum);
            }
        }
        None
    }

    /// Folds integer address operations and composes casts without changing width or signedness.
    fn simplify_integer(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let inst = &self.insts[i as usize];
        match inst.op {
            Op::Cmp(pred::IULT, sum, base) => {
                let &Op::Bin(Bin::Add, a, b) = self.op_of(sum)? else {
                    return None;
                };
                let bits = self.int_bits(self.type_of(sum))?;
                if (base == a || base == b) && self.add_cannot_wrap(a, b, bits, 8) {
                    return Some(self.bool(false));
                }
                None
            }
            Op::Call(..) => {
                if let Some(sum) = self.nonwrapping_max_sum(&inst.op) {
                    return Some(sum);
                }
                let (x, limit) = self.umin_limit(&inst.op)?;
                if self.unsigned_max(x, 32, 6) <= limit {
                    return Some(x);
                }
                if self.int_k(x).is_some() {
                    return Some(self.k(inst.ty, 32, limit));
                }
                // If the outer clamp is tighter, apply it directly to the input.
                if let V::Inst(inner) = x
                    && let Some((input, _)) = self.umin_limit(&self.insts[inner as usize].op)
                    && let Op::Call(_, args) = &mut self.insts[i as usize].op
                {
                    for arg in &mut args[1..] {
                        if *arg == x {
                            *arg = input;
                        }
                    }
                    *changed = true;
                }
                None
            }
            Op::Bin(Bin::And, a, b) => {
                let (x, bits, k) = self
                    .int_k(b)
                    .map(|(w, k)| (a, w, k))
                    .or_else(|| self.int_k(a).map(|(w, k)| (b, w, k)))?;
                let max = self.unsigned_max(x, bits, 6);
                let possible = u64::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
                let cleared = possible & !k;
                let count = u64::BITS - cleared.leading_zeros();
                self.low_bits_zero(x, count, 4).then_some(x)
            }
            Op::Cast(outer @ (Cast::Trunc | Cast::ZExt | Cast::SExt), V::Inst(inner)) => {
                let Op::Cast(extension @ (Cast::ZExt | Cast::SExt), x) =
                    self.insts[inner as usize].op
                else {
                    return None;
                };
                let cast = match outer {
                    Cast::Trunc => {
                        let to = self.int_bits(inst.ty)?;
                        let from = self.int_bits(self.type_of(x))?;
                        match to.cmp(&from) {
                            std::cmp::Ordering::Less => Cast::Trunc,
                            std::cmp::Ordering::Equal => return Some(x),
                            std::cmp::Ordering::Greater => extension,
                        }
                    }
                    Cast::SExt => extension,
                    Cast::ZExt if extension == Cast::ZExt => Cast::ZExt,
                    _ => return None,
                };
                self.insts[i as usize].op = Op::Cast(cast, x);
                *changed = true;
                None
            }
            _ => None,
        }
    }

    /// Whether `f` with `args` is `dx.op.binary.i32` `UMin` (opcode 40),
    /// returning its two operands `(a, b)`.
    fn umin_args(&self, f: u32, args: &[V]) -> Option<(V, V)> {
        if args.len() == 3
            && self.int_k(args[0]) == Some((32, 40))
            && self.funcs[f as usize].name == "dx.op.binary.i32"
        {
            Some((args[1], args[2]))
        } else {
            None
        }
    }

    /// Whether `v` is a `Const::Undef`.
    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// If `v` is an `i1` boolean NOT (`xor x, true`), returns `Some(x)`.
    fn is_i1_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        if self.int_k(b) == Some((1, 1)) {
            Some(a)
        } else if self.int_k(a) == Some((1, 1)) {
            Some(b)
        } else {
            None
        }
    }

    fn is_trivially_u24(&self, x: V) -> bool {
        match self.op_of(x) {
            Some(&Op::Bin(Bin::And, a, b)) => self
                .int_k(a)
                .or_else(|| self.int_k(b))
                .is_some_and(|(_, k)| k <= 0x00FF_FFFF),
            Some(&Op::Bin(Bin::LShr, _, s)) => self.int_k(s).is_some_and(|(_, k)| k >= 8),
            _ => self.int_k(x).is_some_and(|(_, k)| k <= 0x00FF_FFFF),
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, mul_operand: &[bool], changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                if self.fast_fp && matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    let fa = self.f32_value(a).filter(|x| x.is_finite());
                    let fb = self.f32_value(b).filter(|x| x.is_finite());
                    if let (Some(x), Some(y)) = (fa, fb) {
                        let r = match op {
                            Bin::Add => Some(x + y),
                            Bin::Sub => Some(x - y),
                            Bin::Mul => Some(x * y),
                            Bin::SDiv if y != 0.0 => Some(x / y),
                            _ => None,
                        };
                        if let Some(r) = r.filter(|r| r.is_finite()) {
                            return Some(self.f32(r.to_bits()));
                        }
                    }
                    match (op, fa, fb) {
                        (Bin::Add, _, Some(y)) if y == 0.0 => return Some(a),
                        (Bin::Add, Some(x), _) if x == 0.0 => return Some(b),
                        (Bin::Sub, Some(x), _) if x == 0.0 => return self.negated_float(b),
                        (Bin::Sub, _, Some(y)) if y == 0.0 => return Some(a),
                        (Bin::Sub, _, _) if a == b => return Some(self.f32(0)),
                        (Bin::Mul, _, Some(y)) if y == 1.0 => return Some(a),
                        (Bin::Mul, Some(x), _) if x == 1.0 => return Some(b),
                        (Bin::Mul, _, Some(y)) if y == 0.0 => return Some(self.f32(0)),
                        (Bin::Mul, Some(x), _) if x == 0.0 => return Some(self.f32(0)),
                        (Bin::Mul, None, Some(y)) => {
                            if let Some(na) = self.negated_float(a) {
                                let neg_y = self.f32((-y).to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, na, neg_y);
                                *changed = true;
                                return None;
                            }
                            return None;
                        }
                        (Bin::Mul, Some(x), None) => {
                            if let Some(nb) = self.negated_float(b) {
                                let neg_x = self.f32((-x).to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, neg_x, nb);
                                *changed = true;
                                return None;
                            }
                            return None;
                        }
                        (Bin::SDiv, _, Some(y)) if y == 1.0 => return Some(a),
                        (Bin::SDiv, None, Some(y)) if y.is_normal() => {
                            let inv = 1.0f32 / y;
                            if inv.is_normal() {
                                let inv_v = self.f32(inv.to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, a, inv_v);
                                *changed = true;
                            }
                            return None;
                        }
                        _ => return None,
                    }
                } else if self.allow_fmad_contract
                    && matches!(self.types[ty.0 as usize], TypeDef::Float)
                {
                    let fa = self.f32_value(a).filter(|x| x.is_finite());
                    let fb = self.f32_value(b).filter(|x| x.is_finite());
                    if let (Some(x), Some(y)) = (fa, fb) {
                        let r = match op {
                            Bin::Add => Some(x + y),
                            Bin::Sub => Some(x - y),
                            Bin::Mul => Some(x * y),
                            Bin::SDiv if y != 0.0 => Some(x / y),
                            _ => None,
                        };
                        if let Some(r) = r.filter(|r| r.is_finite()) {
                            return Some(self.f32(r.to_bits()));
                        }
                    }
                    match (op, fa, fb) {
                        (Bin::Mul, None, Some(y)) => {
                            if let Some(na) = self.negated_float(a) {
                                let neg_y = self.f32((-y).to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, na, neg_y);
                                *changed = true;
                            }
                            return None;
                        }
                        (Bin::Mul, Some(x), None) => {
                            if let Some(nb) = self.negated_float(b) {
                                let neg_x = self.f32((-x).to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, neg_x, nb);
                                *changed = true;
                            }
                            return None;
                        }
                        // Exact IEEE-754 power-of-2 division -> reciprocal multiply
                        // (mantissa == 0, normal reciprocal): 100% bit-exact for all inputs.
                        (Bin::SDiv, None, Some(y))
                            if y.is_normal() && (y.to_bits() & 0x007f_ffff) == 0 =>
                        {
                            let inv = 1.0f32 / y;
                            if inv.is_normal() {
                                let inv_v = self.f32(inv.to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, a, inv_v);
                                *changed = true;
                            }
                            return None;
                        }
                        _ => return None,
                    }
                } else if (self.fast_fp || self.allow_fmad_contract)
                    && matches!(self.types[ty.0 as usize], TypeDef::Half)
                {
                    let ha = self.f16_bits(a).filter(|&b| (b & 0x7c00) != 0x7c00);
                    let hb = self.f16_bits(b).filter(|&b| (b & 0x7c00) != 0x7c00);
                    match (op, ha, hb) {
                        (Bin::Mul, None, Some(kb)) => {
                            if let Some(na) = self.negated_half(a) {
                                let neg_k = self.f16(kb ^ 0x8000);
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, na, neg_k);
                                *changed = true;
                            }
                            return None;
                        }
                        (Bin::Mul, Some(ka), None) => {
                            if let Some(nb) = self.negated_half(b) {
                                let neg_k = self.f16(ka ^ 0x8000);
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, neg_k, nb);
                                *changed = true;
                            }
                            return None;
                        }
                        // Exact IEEE-754 binary16 power-of-2 division -> reciprocal multiply
                        // (mantissa == 0, exponent 1..=29 so reciprocal exponent 30-e is normal).
                        (Bin::SDiv, None, Some(kb)) if (kb & 0x03ff) == 0 => {
                            let exp = (kb >> 10) & 0x1f;
                            if (1..=29).contains(&exp) {
                                let inv_bits = (kb & 0x8000) | ((30 - exp) << 10);
                                let inv_v = self.f16(inv_bits);
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, a, inv_v);
                                *changed = true;
                            }
                            return None;
                        }
                        _ => return None,
                    }
                }
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                        let (inner, kv) = if kb.is_some() { (a, b) } else { (b, a) };
                        let m32 = m as u32;
                        if let V::Inst(li) = inner
                            && let Op::Bin(Bin::LShr, sv, lshr_kv) = self.insts[li as usize].op
                            && let Some((32, k_sh)) = self.int_k(lshr_kv)
                            && k_sh > 0
                            && k_sh < 32
                            && let V::Inst(si) = sv
                            && let Op::Bin(Bin::Shl, x, shl_kv) = self.insts[si as usize].op
                            && self.int_k(shl_kv) == Some((32, k_sh))
                            && (m32 >> (32 - k_sh)) == 0
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, kv);
                            *changed = true;
                            return None;
                        }
                        if m32 < u32::MAX && (m32 + 1).is_power_of_two() {
                            let k_bits = (m32 + 1).trailing_zeros();
                            // `and(Ubfe(w, off, x), (1 << k) - 1)` -> `Ubfe(k, off, x)` when `k < w`,
                            // or `inner` when `k >= w`.
                            if let Some(&[op_v, w_v, off_v, val_v]) =
                                self.call_args(inner, "dx.op.tertiary.i32")
                                && self.int_value(op_v) == Some(52)
                                && let Some(w) = self.int_value(w_v)
                                && (1..32).contains(&w)
                            {
                                let w32 = w as u32;
                                if k_bits >= w32 {
                                    return Some(inner);
                                }
                                if let V::Inst(ui) = inner
                                    && let Op::Call(uf, _) = self.insts[ui as usize].op
                                {
                                    let kw = self.i32(k_bits);
                                    self.insts[i as usize].op =
                                        Op::Call(uf, vec![op_v, kw, off_v, val_v]);
                                    *changed = true;
                                    return None;
                                }
                            }
                            if self.u32_upper_bound(inner, 4) <= m32 {
                                let keep_u24_mask = m32 == 0x00FF_FFFF
                                    && mul_operand.get(i as usize).copied().unwrap_or(false)
                                    && !self.is_trivially_u24(inner);
                                if !keep_u24_mask {
                                    return Some(inner);
                                }
                            }
                            if let V::Inst(ai) = inner
                                && let Op::Bin(Bin::Add, x, y) = self.insts[ai as usize].op
                            {
                                let p_bits = (m32 + 1).trailing_zeros();
                                let rem = if self.low_zero_bits(x) >= p_bits {
                                    Some(y)
                                } else if self.low_zero_bits(y) >= p_bits {
                                    Some(x)
                                } else {
                                    None
                                };
                                if let Some(other) = rem {
                                    if self.u32_upper_bound(other, 4) <= m32 {
                                        return Some(other);
                                    }
                                    self.insts[i as usize].op = Op::Bin(Bin::And, other, kv);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                    }
                    (Bin::Mul, _, Some(kb))
                        if bits == 32 && kb > 1 && (kb as u32).is_power_of_two() =>
                    {
                        let shift = self.k(ty, 32, u64::from((kb as u32).trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, a, shift);
                        *changed = true;
                        return None;
                    }
                    (Bin::Mul, Some(ka), _)
                        if bits == 32 && ka > 1 && (ka as u32).is_power_of_two() =>
                    {
                        let shift = self.k(ty, 32, u64::from((ka as u32).trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, b, shift);
                        *changed = true;
                        return None;
                    }
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub, _, _) if a == b => return Some(self.k(ty, bits, 0)),
                    (Bin::Add, None, None) => {
                        if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(a), self.match_mbcnt_excess_32(b))
                            && x1 == x2
                        {
                            return Some(x1);
                        }
                        if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(b), self.match_mbcnt_excess_32(a))
                            && x1 == x2
                        {
                            return Some(x1);
                        }
                        let countbits_zero_select = |v: V| -> Option<(u32, V, V, bool, V)> {
                            let V::Inst(ci) = v else { return None };
                            let Op::Call(f, args) = &self.insts[ci as usize].op else {
                                return None;
                            };
                            if self.funcs[*f as usize].name != "dx.op.unaryBits.i32" {
                                return None;
                            }
                            let [op_v, sel_v] = args.as_slice() else {
                                return None;
                            };
                            if self.int_k(*op_v) != Some((32, 31)) {
                                return None;
                            }
                            let V::Inst(si) = *sel_v else { return None };
                            let Op::Select(c, t, f_arm) = self.insts[si as usize].op else {
                                return None;
                            };
                            if self.int_k(t) == Some((32, 0)) {
                                Some((*f, *op_v, c, false, f_arm))
                            } else if self.int_k(f_arm) == Some((32, 0)) {
                                Some((*f, *op_v, c, true, t))
                            } else {
                                None
                            }
                        };
                        if let (
                            Some((f, op_v, ca, xa_on_true, xa)),
                            Some((_, _, cb, xb_on_true, xb)),
                        ) = (countbits_zero_select(a), countbits_zero_select(b))
                            && ca == cb
                            && xa == xb
                            && xa_on_true != xb_on_true
                        {
                            self.insts[i as usize].op = Op::Call(f, vec![op_v, xa]);
                            *changed = true;
                            return None;
                        }
                    }
                    _ => {}
                }
                match op {
                    Bin::UDiv => {
                        if let Some(k) = kb
                            && k > 1
                            && k.is_power_of_two()
                        {
                            let shift = u64::from(k.trailing_zeros());
                            let ks = self.k(ty, bits, shift);
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, a, ks);
                            *changed = true;
                        }
                        return None;
                    }
                    Bin::URem => {
                        if let Some(k) = kb {
                            if k == 1 {
                                return Some(self.k(ty, bits, 0));
                            }
                            if k > 1 && k.is_power_of_two() {
                                let km = self.k(ty, bits, k - 1);
                                self.insts[i as usize].op = Op::Bin(Bin::And, a, km);
                                *changed = true;
                            }
                        }
                        return None;
                    }
                    Bin::Xor => {
                        if a == b && !self.is_undef(a) {
                            return Some(self.k(ty, bits, 0));
                        }
                        let (other, k_outer) = match (ka, kb) {
                            (None, Some(k)) => (a, k),
                            (Some(k), None) => (b, k),
                            _ => return None,
                        };
                        if let V::Inst(j) = other
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            let inner = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k_inner))) => Some((x, k_inner)),
                                (Some((_, k_inner)), None) => Some((y, k_inner)),
                                _ => None,
                            };
                            if let Some((base, k_inner)) = inner {
                                let combined = (k_outer ^ k_inner) & all;
                                if combined == 0 {
                                    return Some(base);
                                }
                                let kc = self.k(ty, bits, combined);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, base, kc);
                                *changed = true;
                            }
                        }
                        return None;
                    }
                    Bin::And => {
                        let is_and_with = |m: &Self, inner: V, needle: V| -> bool {
                            matches!(
                                inner,
                                V::Inst(j) if matches!(
                                    m.insts[j as usize].op,
                                    Op::Bin(Bin::And, x, y) if x == needle || y == needle
                                )
                            )
                        };
                        if is_and_with(self, b, a) {
                            return Some(b);
                        }
                        if is_and_with(self, a, b) {
                            return Some(a);
                        }
                        let is_or_with = |m: &Self, inner: V, needle: V| -> bool {
                            !m.is_undef(needle)
                                && matches!(
                                    inner,
                                    V::Inst(j) if matches!(
                                        m.insts[j as usize].op,
                                        Op::Bin(Bin::Or, x, y)
                                            if (x == needle && !m.is_undef(y))
                                                || (y == needle && !m.is_undef(x))
                                    )
                                )
                        };
                        if is_or_with(self, b, a) {
                            return Some(a);
                        }
                        if is_or_with(self, a, b) {
                            return Some(b);
                        }
                        let is_not_of = |m: &Self, v: V, target: V| -> bool {
                            if m.is_undef(target) {
                                return false;
                            }
                            let V::Inst(j) = v else { return false };
                            let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                                return false;
                            };
                            (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                                || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
                        };
                        if is_not_of(self, b, a) || is_not_of(self, a, b) {
                            return Some(self.k(ty, bits, 0));
                        }
                        return None;
                    }
                    Bin::Or => {
                        let is_or_with = |m: &Self, inner: V, needle: V| -> bool {
                            matches!(
                                inner,
                                V::Inst(j) if matches!(
                                    m.insts[j as usize].op,
                                    Op::Bin(Bin::Or, x, y) if x == needle || y == needle
                                )
                            )
                        };
                        if is_or_with(self, b, a) {
                            return Some(b);
                        }
                        if is_or_with(self, a, b) {
                            return Some(a);
                        }
                        let is_and_with = |m: &Self, inner: V, needle: V| -> bool {
                            !m.is_undef(needle)
                                && matches!(
                                    inner,
                                    V::Inst(j) if matches!(
                                        m.insts[j as usize].op,
                                        Op::Bin(Bin::And, x, y)
                                            if (x == needle && !m.is_undef(y))
                                                || (y == needle && !m.is_undef(x))
                                    )
                                )
                        };
                        if is_and_with(self, b, a) {
                            return Some(a);
                        }
                        if is_and_with(self, a, b) {
                            return Some(b);
                        }
                        let is_not_of = |m: &Self, v: V, target: V| -> bool {
                            if m.is_undef(target) {
                                return false;
                            }
                            let V::Inst(j) = v else { return false };
                            let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                                return false;
                            };
                            (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                                || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
                        };
                        if is_not_of(self, b, a) || is_not_of(self, a, b) {
                            return Some(self.k(ty, bits, all));
                        }
                        return None;
                    }
                    _ => {}
                }
                if op == Bin::LShr
                    && let Some(kb) = kb.filter(|&n| n < u64::from(bits))
                    && let Some(&Op::Bin(Bin::Shl, x, left)) = self.op_of(a)
                    && let Some((w, ka)) = self.int_k(left)
                    && w == bits
                {
                    if bits == 32
                        && ka > 0
                        && ka <= kb
                        && self.u32_upper_bound(x, 4) <= (u32::MAX >> (ka as u32))
                    {
                        if ka == kb {
                            // Keep explicit `& 0x00ff_ffff` for `v_mul_u32_u24` operands
                            // unless LLVM trivially sees the 24-bit known-zero bits, so
                            // RDNA 1 emits full-rate `v_mul_u32_u24` instead of quarter-rate `v_mul_lo_u32`.
                            let keep_u24_mask = ka == 8
                                && mul_operand.get(i as usize).copied().unwrap_or(false)
                                && !self.is_trivially_u24(x);
                            if !keep_u24_mask {
                                return Some(x);
                            }
                        } else {
                            let diff = self.k(ty, 32, kb - ka);
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, x, diff);
                            *changed = true;
                            return None;
                        }
                    }
                    if ka == kb {
                        let low = self.k(ty, bits, all >> kb);
                        self.insts[i as usize].op = Op::Bin(Bin::And, x, low);
                        *changed = true;
                        return None;
                    }
                }
                if op == Bin::Add
                    && let Some((inner_v, k2)) = match (ka, kb) {
                        (None, Some(k)) => Some((a, k)),
                        (Some(k), None) => Some((b, k)),
                        _ => None,
                    }
                    && let Some((x, k_inner)) = self.split_add_sub_k(bits, inner_v)
                {
                    let net = k_inner.wrapping_add(k2) & all;
                    if net == 0 {
                        return Some(x);
                    }
                    let kv = self.k(ty, bits, net);
                    self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                    *changed = true;
                    return None;
                }
                if op == Bin::Sub
                    && let Some(k2) = kb
                    && let Some((x, k_inner)) = self.split_add_sub_k(bits, a)
                {
                    let net = k_inner.wrapping_sub(k2) & all;
                    if net == 0 {
                        return Some(x);
                    }
                    let kv = self.k(ty, bits, net);
                    self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                    *changed = true;
                    return None;
                }
                // Reassociate constant pairs: `(x op k1) op k2 -> x op (k1 op k2)`.
                if matches!(op, Bin::And | Bin::Or | Bin::Xor) {
                    let (inner_v, k2) = match (ka, kb) {
                        (None, Some(k)) => (a, k),
                        (Some(k), None) => (b, k),
                        _ => return None,
                    };
                    if let V::Inst(j) = inner_v
                        && let Op::Bin(op2, x, y) = self.insts[j as usize].op
                        && op2 == op
                    {
                        let pair = match (self.int_k(x), self.int_k(y)) {
                            (None, Some((_, k1))) => Some((x, k1)),
                            (Some((_, k1)), None) => Some((y, k1)),
                            _ => None,
                        };
                        if let Some((base, k1)) = pair {
                            let combined = match op {
                                Bin::And => k1 & k2,
                                Bin::Or => k1 | k2,
                                Bin::Xor => k1 ^ k2,
                                _ => unreachable!(),
                            };
                            if matches!(op, Bin::Or | Bin::Xor) && combined == 0 {
                                return Some(base);
                            }
                            if op == Bin::And && combined == all {
                                return Some(base);
                            }
                            if op == Bin::And && combined == 0 {
                                return Some(self.k(ty, bits, 0));
                            }
                            let kc = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(op, base, kc);
                            *changed = true;
                        }
                    }
                }
                None
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                if let (V::Const(x), V::Const(y)) = (a, b)
                    && let (Const::Float(x), Const::Float(y)) =
                        (&self.consts[x as usize].1, &self.consts[y as usize].1)
                {
                    let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                    let unordered = x.is_nan() || y.is_nan();
                    // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                    // or unordered.
                    let holds = if unordered {
                        p & 8 != 0
                    } else {
                        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                    };
                    return Some(self.bool(holds));
                }
                // `fcmp oeq x, 0.0` is unconditionally false when `x` is provably
                // normal, non-zero, and finite (e.g. `clamp(v, 1e-6, 1.0)`).
                if p == pred::OEQ {
                    let other = if self.float_k(b).is_some_and(|k| k == 0.0) {
                        Some(a)
                    } else if self.float_k(a).is_some_and(|k| k == 0.0) {
                        Some(b)
                    } else {
                        None
                    };
                    if other.is_some_and(|v| self.is_provably_nonzero_finite_f32(v)) {
                        return Some(self.bool(false));
                    }
                }
                None
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x, y, bits| integer_compare(p, x, y, bits);
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                if let Some((32, kb)) = self.int_k(b) {
                    let ub = self.u32_upper_bound(a, 4);
                    if ub < kb as u32 {
                        return match p {
                            pred::IULT | pred::IULE | pred::NE => Some(self.bool(true)),
                            pred::IUGE | pred::IUGT | pred::EQ => Some(self.bool(false)),
                            _ => None,
                        };
                    }
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                if matches!(p, pred::EQ | pred::NE) {
                    for (cand, other) in [(a, b), (b, a)] {
                        if self.int_k(other) == Some((32, 0))
                            && let V::Inst(ci) = cand
                            && let Op::Call(f, args) = &self.insts[ci as usize].op
                            && self.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                            && let [op_v, x] = args.as_slice()
                            && self.int_k(*op_v) == Some((32, 31))
                        {
                            self.insts[i as usize].op = Op::Cmp(p, *x, other);
                            *changed = true;
                            return None;
                        }
                        if self.int_k(other) == Some((32, 0))
                            && let V::Inst(ci) = cand
                            && let Op::Call(f, args) = &self.insts[ci as usize].op
                            && self.funcs[*f as usize].name == "dx.op.binary.i32"
                            && let [op_v, x, k_v] = args.as_slice()
                            && self.int_k(*op_v) == Some((32, 40))
                            && (self.int_k(*k_v).is_some_and(|(kb, kv)| kb == 32 && kv != 0)
                                || self.int_k(*x).is_some_and(|(kb, kv)| kb == 32 && kv != 0))
                        {
                            let val = if self.int_k(*k_v).is_some_and(|(kb, kv)| kb == 32 && kv != 0)
                            {
                                *x
                            } else {
                                *k_v
                            };
                            self.insts[i as usize].op = Op::Cmp(p, val, other);
                            *changed = true;
                            return None;
                        }
                        if let Some((bits_k, k)) = self.int_k(other)
                            && let V::Inst(si) = cand
                            && let Op::Select(c, t, f) = self.insts[si as usize].op
                            && let (Some((bits_t, kt)), Some((bits_f, kf))) =
                                (self.int_k(t), self.int_k(f))
                            && bits_t == bits_k
                            && bits_f == bits_k
                            && self.int_bits(self.type_of(c)) == Some(1)
                        {
                            if k == kt && k != kf {
                                if p == pred::EQ {
                                    return Some(c);
                                }
                                let bt = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt);
                                *changed = true;
                                return None;
                            }
                            if k == kf && k != kt {
                                if p == pred::NE {
                                    return Some(c);
                                }
                                let bt = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt);
                                *changed = true;
                                return None;
                            }
                            if k != kt && k != kf {
                                return Some(self.bool(p == pred::NE));
                            }
                        }
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t) == Some((1, 1))
                    && self.int_k(f) == Some((1, 0))
                {
                    return Some(c);
                }
                let mut inner = false;
                // Invert `select(xor(c, true), t, f)` -> `select(c, f, t)` for any type.
                while let Some(inner_c) = self.is_i1_not(c) {
                    if inner_c == c {
                        break;
                    }
                    c = inner_c;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(32)
                    && let V::Inst(ci) = c
                    && let Op::Cmp(p, x, kv) = self.insts[ci as usize].op
                    && let Some((32, k)) = self.int_k(kv)
                {
                    let is_umin_k = match p {
                        pred::IUGE | pred::IUGT => t == kv && f == x,
                        pred::IULT | pred::IULE => t == x && f == kv,
                        _ => false,
                    };
                    if is_umin_k && u64::from(self.u32_upper_bound(x, 4)) <= k {
                        return Some(x);
                    }
                }
                if self.int_bits(ty) == Some(1) {
                    if !self.is_undef(c) {
                        // Under `c == true`: `and(c, x) == x` and `or(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = t else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, t2, _) if c2 == c => Some(t2),
                                Op::Bin(Bin::And, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::And, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != t => {
                                    t = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == false`: `or(c, x) == x` and `and(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = f else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, _, f2) if c2 == c => Some(f2),
                                Op::Bin(Bin::Or, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::Or, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != f => {
                                    f = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == true`: `c` and `or(c, x)` evaluate to `true`.
                        let t_implied_true = t == c
                            || matches!(
                                t,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::Or, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if t_implied_true {
                            t = self.bool(true);
                            inner = true;
                        }
                        // Under `c == false`: `c` and `and(c, x)` evaluate to `false`.
                        let f_implied_false = f == c
                            || matches!(
                                f,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::And, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if f_implied_false {
                            f = self.bool(false);
                            inner = true;
                        }
                        if t == f {
                            return Some(t);
                        }
                    }
                    let t_true = self.int_k(t) == Some((1, 1));
                    let t_false = self.int_k(t) == Some((1, 0));
                    let f_true = self.int_k(f) == Some((1, 1));
                    let f_false = self.int_k(f) == Some((1, 0));
                    if t_true && f_false {
                        return Some(c);
                    }
                    if t_false && f_true {
                        let yes = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                        *changed = true;
                        return self.simplify(i, mul_operand, changed);
                    }
                    if !self.is_undef(c) {
                        // `select(c, !c, f)` / `select(c, and(!c, x), f)` -> `and(!c, f)`
                        // (zero-alloc: `!c` already exists).
                        let t_not_c = if self.is_i1_not(t) == Some(c) {
                            Some(t)
                        } else if let V::Inst(x) = t
                            && let Op::Bin(Bin::And, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = t_not_c
                            && !self.is_undef(f)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, not_c, f);
                            *changed = true;
                            return self.simplify(i, mul_operand, changed);
                        }
                        // `select(c, t, !c)` / `select(c, t, or(!c, x))` -> `or(t, !c)`
                        // (zero-alloc: `!c` already exists).
                        let f_not_c = if self.is_i1_not(f) == Some(c) {
                            Some(f)
                        } else if let V::Inst(x) = f
                            && let Op::Bin(Bin::Or, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = f_not_c
                            && !self.is_undef(t)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, t, not_c);
                            *changed = true;
                            return self.simplify(i, mul_operand, changed);
                        }
                    }
                    if f_false && !self.is_undef(t) {
                        if t == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return self.simplify(i, mul_operand, changed);
                    }
                    if t_true && !self.is_undef(f) {
                        if f == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return self.simplify(i, mul_operand, changed);
                    }
                }
                if self.types[ty.0 as usize] == TypeDef::Float
                    && self.float_k(t).is_some_and(|k| k.to_bits() == 0)
                    && let V::Inst(m_id) = f
                    && self.insts[m_id as usize].ty == ty
                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[m_id as usize].op
                {
                    let eq_zero_operand = |m: &Self, v: V| -> Option<V> {
                        let V::Inst(ci) = v else { return None };
                        let Op::Cmp(pred::OEQ, x, y) = m.insts[ci as usize].op else {
                            return None;
                        };
                        if m.float_k(y).is_some_and(|k| k == 0.0) {
                            Some(x)
                        } else if m.float_k(x).is_some_and(|k| k == 0.0) {
                            Some(y)
                        } else {
                            None
                        }
                    };
                    // Each rule below gives the select's own value, the sign of a zero
                    // product included: a finite or nonzero factor alone does not, as
                    // `-3 * 0` is -0 where the select gives +0.
                    if let Some(z_arg) = eq_zero_operand(self, c)
                        && (z_arg == ma || z_arg == mb)
                    {
                        // Half-finite legacy_mul: `select(fcmp oeq z_arg, 0.0, 0.0, fmul(ma, mb))`.
                        if self.is_provably_nonzero_finite_f32(z_arg) {
                            return Some(f);
                        }
                        let fin_a = self.is_provably_finite_f32(ma, 6);
                        let fin_b = self.is_provably_finite_f32(mb, 6);
                        if fin_a
                            && fin_b
                            && self.is_provably_nonneg_f32(ma, 6)
                            && self.is_provably_nonneg_f32(mb, 6)
                        {
                            return Some(f);
                        }
                    } else if let V::Inst(oi) = c
                        && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                        && let (Some(z1), Some(z2)) =
                            (eq_zero_operand(self, c1), eq_zero_operand(self, c2))
                        && ((z1 == ma && z2 == mb) || (z1 == mb && z2 == ma))
                    {
                        // Full legacy_mul: `select(or(fcmp oeq a, 0.0, fcmp oeq b, 0.0), 0.0, fmul(a, b))`.
                        let nz_a = self.is_provably_nonzero_finite_f32(ma);
                        let nz_b = self.is_provably_nonzero_finite_f32(mb);
                        if nz_a && nz_b {
                            return Some(f);
                        }
                        let fin_a = self.is_provably_finite_f32(ma, 6);
                        let fin_b = self.is_provably_finite_f32(mb, 6);
                        if fin_a
                            && fin_b
                            && self.is_provably_nonneg_f32(ma, 6)
                            && self.is_provably_nonneg_f32(mb, 6)
                        {
                            return Some(f);
                        }
                        let (c_ma, c_mb) = if z1 == ma { (c1, c2) } else { (c2, c1) };
                        if nz_a {
                            c = c_mb;
                            inner = true;
                        } else if nz_b {
                            c = c_ma;
                            inner = true;
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if let Some(v) = self.fold_bitcast(x, ty) {
                            return Some(v);
                        }
                        // Retype the select only when both casts cancel or
                        // fold to constants, so this introduces no new casts.
                        if let Some(&Op::Select(c, a, b)) = self.op_of(x)
                            && let Some(a) = self.fold_bitcast(a, ty)
                            && let Some(b) = self.fold_bitcast(b, ty)
                        {
                            self.insts[i as usize].op = Op::Select(c, a, b);
                            *changed = true;
                        }
                        None
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Packed half-word extract cancellations: keeps consecutive
                        // native f16 ops in pure `half`/`i16` SSA without i32 pack/unpack.
                        if op == Cast::Trunc && to == 16 {
                            let is_low_zero = |v: V| -> bool {
                                match self.op_of(v) {
                                    Some(&Op::Bin(Bin::Shl, _, sh)) => {
                                        self.int_k(sh).is_some_and(|(_, k)| k >= 16)
                                    }
                                    Some(&Op::Bin(Bin::And, _, m)) => {
                                        self.int_k(m).is_some_and(|(_, k)| (k & 0xFFFF) == 0)
                                    }
                                    _ => self.int_k(v).is_some_and(|(_, k)| (k & 0xFFFF) == 0),
                                }
                            };
                            let is_high_zero = |v: V| -> bool {
                                match self.op_of(v) {
                                    Some(&Op::Cast(Cast::ZExt, z)) => self.int_bits(self.type_of(z)) == Some(16),
                                    Some(&Op::Bin(Bin::And, _, m)) => {
                                        self.int_k(m).is_some_and(|(_, k)| (k & !0xFFFF) == 0)
                                    }
                                    _ => self.int_k(v).is_some_and(|(_, k)| (k & !0xFFFF) == 0),
                                }
                            };
                            let shifted_zext16 = |v: V| -> Option<V> {
                                let &Op::Bin(Bin::Shl, inner, sh) = self.op_of(v)? else {
                                    return None;
                                };
                                if self.int_k(sh).is_none_or(|(_, k)| k != 16) {
                                    return None;
                                }
                                let &Op::Cast(Cast::ZExt, z) = self.op_of(inner)? else {
                                    return None;
                                };
                                (self.type_of(z) == ty).then_some(z)
                            };
                            let x_bin = match self.op_of(x) {
                                Some(&Op::Bin(op, a, b)) => Some((op, a, b)),
                                _ => None,
                            };
                            match x_bin {
                                // trunc(and(a, 0xFFFF) to i16) -> trunc(a to i16)
                                Some((Bin::And, a, m))
                                    if self.int_k(m).is_some_and(|(_, k)| (k & 0xFFFF) == 0xFFFF) =>
                                {
                                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, a);
                                    *changed = true;
                                }
                                Some((Bin::And, m, a))
                                    if self.int_k(m).is_some_and(|(_, k)| (k & 0xFFFF) == 0xFFFF) =>
                                {
                                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, a);
                                    *changed = true;
                                }
                                // trunc(or(zext(a16), hi_shifted) to i16) -> a16
                                Some((Bin::Or, a, b)) => {
                                    if let Some(&Op::Cast(Cast::ZExt, z)) = self.op_of(a)
                                        && self.type_of(z) == ty
                                        && is_low_zero(b)
                                    {
                                        return Some(z);
                                    }
                                    if let Some(&Op::Cast(Cast::ZExt, z)) = self.op_of(b)
                                        && self.type_of(z) == ty
                                        && is_low_zero(a)
                                    {
                                        return Some(z);
                                    }
                                }
                                // trunc(lshr(or(shl(zext(a16), 16), lo16), 16) to i16) -> a16
                                Some((Bin::LShr, y, sh))
                                    if self.int_k(sh).is_some_and(|(_, k)| k == 16) =>
                                {
                                    if let Some(z) = shifted_zext16(y) {
                                        return Some(z);
                                    }
                                    if let Some(&Op::Bin(Bin::Or, a, b)) = self.op_of(y) {
                                        if let Some(z) = shifted_zext16(a) && is_high_zero(b) {
                                            return Some(z);
                                        }
                                        if let Some(z) = shifted_zext16(b) && is_high_zero(a) {
                                            return Some(z);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    Cast::FpTrunc => {
                        // Exact IEEE identity: fptrunc (fpext h to f32) to half == h.
                        if let Some((Cast::FpExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Extract(V::Inst(agg), idx) => {
                if let Op::Call(f, _) = &self.insts[agg as usize].op
                    && self.funcs[*f as usize].name == "dx.op.waveActiveBallot"
                {
                    let mw = crate::emit::lower::host_max_wave();
                    if (mw > 0 && mw <= 32 && idx >= 1) || (mw > 0 && mw <= 64 && idx >= 2) {
                        return Some(self.k(ty, 32, 0));
                    }
                }
                None
            }
            Op::Call(f, ref args) => {
                if self.int_bits(ty) == Some(32)
                    && let Some((a, b)) = self.umin_args(f, args)
                {
                    if a == b {
                        return Some(a);
                    }
                    let ka = self.int_k(a).map(|k| k.1 as u32);
                    let kb = self.int_k(b).map(|k| k.1 as u32);
                    if let (Some(x), Some(y)) = (ka, kb) {
                        return Some(self.k(ty, 32, u64::from(x.min(y))));
                    }
                    if kb == Some(0) {
                        return Some(b);
                    }
                    if ka == Some(0) {
                        return Some(a);
                    }
                    if let Some(k) = kb
                        && self.known_u32_max(a, 12) <= k
                    {
                        return Some(a);
                    }
                    if let Some(k) = ka
                        && self.known_u32_max(b, 12) <= k
                    {
                        return Some(b);
                    }
                    // UMin(UMin(x, const_a), const_b) -> UMin(x, min(const_a, const_b)).
                    let inner_const = |m: &Self, v: V| -> Option<(V, u32)> {
                        let V::Inst(j) = v else { return None };
                        let Op::Call(jf, jargs) = &m.insts[j as usize].op else {
                            return None;
                        };
                        let (x, y) = m.umin_args(*jf, jargs)?;
                        if let Some((_, c)) = m.int_k(y) {
                            Some((x, c as u32))
                        } else if let Some((_, c)) = m.int_k(x) {
                            Some((y, c as u32))
                        } else {
                            None
                        }
                    };
                    if let Some(k) = kb
                        && let Some((x, kc)) = inner_const(self, a)
                        && k < kc
                    {
                        if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                            args[1] = x;
                        }
                        *changed = true;
                        return None;
                    }
                    if let Some(k) = ka
                        && let Some((x, kc)) = inner_const(self, b)
                        && k < kc
                    {
                        if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                            args[2] = x;
                        }
                        *changed = true;
                        return None;
                    }
                }
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.unaryBits.i32"
                    && let [op_v, x] = args.as_slice()
                    && let Some((32, op_code @ (31 | 32))) = self.int_k(*op_v)
                {
                    if let Some((32, kx)) = self.int_k(*x) {
                        let res = match op_code {
                            31 => u64::from((kx as u32).count_ones()),
                            32 => {
                                let k32 = kx as u32;
                                if k32 == 0 {
                                    u64::from(u32::MAX)
                                } else {
                                    u64::from(k32.trailing_zeros())
                                }
                            }
                            _ => unreachable!(),
                        };
                        return Some(self.k(ty, 32, res));
                    }
                    if op_code == 31 {
                        let extract_low_mask_shift = |val: V| -> Option<V> {
                            let V::Inst(sub_i) = val else { return None };
                            let Op::Bin(Bin::Sub, shl_v, one_v) = self.insts[sub_i as usize].op
                            else {
                                return None;
                            };
                            if self.int_k(one_v) != Some((32, 1)) {
                                return None;
                            }
                            let V::Inst(shl_i) = shl_v else { return None };
                            let Op::Bin(Bin::Shl, one2_v, sh_v) = self.insts[shl_i as usize].op
                            else {
                                return None;
                            };
                            (self.int_k(one2_v) == Some((32, 1))).then_some(sh_v)
                        };
                        if let Some(sh_v) = extract_low_mask_shift(*x) {
                            if let V::Inst(sh_i) = sh_v
                                && let Op::Bin(Bin::And, _, m31) = self.insts[sh_i as usize].op
                                && self.int_k(m31) == Some((32, 31))
                            {
                                return Some(sh_v);
                            }
                            if self.u32_upper_bound(sh_v, 4) < 32 {
                                return Some(sh_v);
                            }
                        }
                        if let V::Inst(sel_i) = *x
                            && let Op::Select(cond, t, f_arm) = self.insts[sel_i as usize].op
                            && let V::Inst(cmp_i) = cond
                            && let Op::Cmp(p, below, k32) = self.insts[cmp_i as usize].op
                            && self.int_k(k32) == Some((32, 32))
                        {
                            let matches_low_mask = |val: V| -> bool {
                                let Some(sh_v) = extract_low_mask_shift(val) else {
                                    return false;
                                };
                                if sh_v == below {
                                    return true;
                                }
                                let V::Inst(and_i) = sh_v else { return false };
                                matches!(
                                    self.insts[and_i as usize].op,
                                    Op::Bin(Bin::And, b2, m31) if b2 == below && self.int_k(m31) == Some((32, 31))
                                )
                            };
                            let rewrite_select = if p == pred::IUGE
                                && self.int_k(t) == Some((32, 0xffff_ffff))
                                && matches_low_mask(f_arm)
                            {
                                Some(Op::Select(cond, k32, below))
                            } else if p == pred::IULT
                                && self.int_k(f_arm) == Some((32, 0xffff_ffff))
                                && matches_low_mask(t)
                            {
                                Some(Op::Select(cond, below, k32))
                            } else {
                                None
                            };
                            if let Some(op) = rewrite_select {
                                self.insts[i as usize].op = op;
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                if name == "dx.op.unary.i32"
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 30))
                    && let Some((32, kx)) = self.int_k(*x)
                {
                    return Some(self.k(ty, 32, u64::from((kx as u32).reverse_bits())));
                }
                if name == "dx.op.createHandleFromHeap"
                    && let Some(&idx) = args.get(1)
                    && let Some(&nu) = args.get(3)
                    && self.int_k(nu) == Some((1, 1))
                    && self.is_wave_uniform_handle_index(idx)
                {
                    let f_false = self.bool(false);
                    if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                        mut_args[3] = f_false;
                        *changed = true;
                    }
                    return None;
                }
                if name == "dx.op.binary.i32"
                    && let &[opcode, a, b] = args.as_slice()
                    && self.int_bits(ty) == Some(32)
                {
                    let opcode = self.int_value(opcode)?;
                    if !matches!(opcode, 37..=40) {
                        return None;
                    }
                    if a == b {
                        return Some(a);
                    }
                    for (val, k) in [(a, b), (b, a)] {
                        if let Some((_, kv)) = self.int_k(k) {
                            match (opcode, kv as u32) {
                                (39, 0) | (40, u32::MAX) => return Some(val),
                                (39, u32::MAX) | (40, 0) => return Some(k),
                                (37, 0x8000_0000) | (38, 0x7FFF_FFFF) => return Some(val),
                                (37, 0x7FFF_FFFF) | (38, 0x8000_0000) => return Some(k),
                                _ => {}
                            }
                        }
                    }
                    let ((_, x), (_, y)) = (self.int_k(a)?, self.int_k(b)?);
                    let keep_a = match opcode {
                        37 => (x as i32) >= (y as i32),
                        38 => (x as i32) <= (y as i32),
                        39 => x >= y,
                        _ => x <= y,
                    };
                    return Some(if keep_a { a } else { b });
                }
                if name == "dx.op.tertiary.i32"
                    && let &[opcode, a, b, c] = args.as_slice()
                    && self.int_bits(ty) == Some(32)
                {
                    let opcode = self.int_value(opcode)?;
                    if matches!(opcode, 48 | 49) {
                        let (ka, kb, kc) =
                            (self.int_value(a), self.int_value(b), self.int_value(c));
                        self.insts[i as usize].op = match (ka, kb, kc) {
                            (Some(x), Some(y), Some(z)) => {
                                return Some(self.i32(
                                    (x as u32).wrapping_mul(y as u32).wrapping_add(z as u32),
                                ));
                            }
                            (Some(0), _, _) | (_, Some(0), _) => return Some(c),
                            (Some(1), _, _) => Op::Bin(Bin::Add, b, c),
                            (_, Some(1), _) => Op::Bin(Bin::Add, a, c),
                            (_, _, Some(0)) => Op::Bin(Bin::Mul, a, b),
                            _ => return None,
                        };
                        *changed = true;
                        return None;
                    }
                    // Ubfe(width, offset, value): constant-fold or collapse Ubfe(w, off, x << off) -> x & mask.
                    if opcode == 52
                        && let (Some(w), Some(off)) = (self.int_value(a), self.int_value(b))
                        && w < 32
                        && off < 32
                    {
                        let (w, off) = (w as u32, off as u32);
                        if w == 0 {
                            return Some(self.i32(0));
                        }
                        if let Some(val) = self.int_value(c) {
                            let v = val as u32;
                            let res = if w + off < 32 {
                                (v << (32 - w - off)) >> (32 - w)
                            } else {
                                v >> off
                            };
                            return Some(self.i32(res));
                        }
                        if off > 0
                            && let V::Inst(ci) = c
                            && let Op::Bin(Bin::Shl, x, sk) = self.insts[ci as usize].op
                            && self.int_k(sk) == Some((32, u64::from(off)))
                        {
                            let eff_w = w.min(32 - off);
                            let m = self.i32((1u32 << eff_w) - 1);
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                            *changed = true;
                            return None;
                        }
                    }
                }
                if name == "dx.op.binary.f32"
                    && let [op_v, a, b] = args.as_slice()
                    && let Some((32, op_code @ (35 | 36))) = self.int_k(*op_v)
                {
                    let (a, b) = (*a, *b);
                    if let (Some(ka), Some(kb)) = (self.float_k(a), self.float_k(b))
                        && ka.is_finite()
                        && kb.is_finite()
                        && (self.fast_fp
                            || !(ka == 0.0 && kb == 0.0 && ka.to_bits() != kb.to_bits()))
                    {
                        let res = if op_code == 35 { ka.max(kb) } else { ka.min(kb) };
                        return Some(self.f32(res.to_bits()));
                    }
                    if a == b && (self.fast_fp || self.bounded(a, 4).is_some()) {
                        return Some(a);
                    }
                    if self.fast_fp || self.allow_fmad_contract {
                        for (v, k) in [(a, b), (b, a)] {
                            if let Some(k) = self.f32_value(k)
                                && (if op_code == 35 { k <= 0.0 } else { k >= 1.0 })
                                && (if self.fast_fp {
                                    self.is_unit_interval(v, 3)
                                } else {
                                    self.unary_float_arg(v, 7).is_some()
                                })
                            {
                                return Some(v);
                            }
                        }
                        let other_code = if op_code == 35 { 36 } else { 35 };
                        let bin_f32 = |v: V, want: u64| -> Option<(V, V)> {
                            let V::Inst(vi) = v else { return None };
                            let Op::Call(vf, vargs) = &self.insts[vi as usize].op else {
                                return None;
                            };
                            if self.funcs[*vf as usize].name == "dx.op.binary.f32"
                                && let [vop, va, vb] = vargs.as_slice()
                                && self.int_k(*vop) == Some((32, want))
                            {
                                Some((*va, *vb))
                            } else {
                                None
                            }
                        };
                        // `FMin(FMax(x, k1), k2)` / `FMax(FMin(x, k1), k2)`:
                        // - `FMin(FMax(x, 0.0), 1.0)` -> `Saturate(x)` (bit-exact for all floats incl. NaN).
                        // - `FMax(FMin(x, 1.0), 0.0)` -> `Saturate(x)` when `fast_fp` or `x` is finite.
                        // - If `FMin(FMax(x, k1), k2)` with `k2 <= k1`: always `k2` (even for NaN)!
                        // - If `FMax(FMin(x, k1), k2)` with `k2 >= k1`: always `k2` (even for NaN)!
                        for (inner_v, outer_k_v) in [(a, b), (b, a)] {
                            if let Some(k2) = self.float_k(outer_k_v)
                                && k2.is_finite()
                                && let Some((ia, ib)) = bin_f32(inner_v, other_code)
                            {
                                for (x, inner_k_v) in [(ia, ib), (ib, ia)] {
                                    if let Some(k1) = self.float_k(inner_k_v)
                                        && k1.is_finite()
                                    {
                                        let to_sat = (op_code == 36
                                            && k1 == 0.0
                                            && !k1.is_sign_negative()
                                            && k2 == 1.0)
                                            || (op_code == 35
                                                && k1 == 1.0
                                                && k2 == 0.0
                                                && !k2.is_sign_negative()
                                                && (self.fast_fp
                                                    || self.is_provably_finite_f32(x, 6)))
                                            || (self.fast_fp
                                                && ((op_code == 36 && k1 == 0.0 && k2 == 1.0)
                                                    || (op_code == 35
                                                        && k1 == 1.0
                                                        && k2 == 0.0)));
                                        if to_sat {
                                            let f32t = self.float();
                                            let i32t = self.int(32);
                                            let sig = self.func_ty(f32t, vec![i32t, f32t]);
                                            let V::Func(uf) = self.function(
                                                "dx.op.unary.f32",
                                                sig,
                                                Some(Attr::ReadNone),
                                                false,
                                            ) else {
                                                unreachable!()
                                            };
                                            let k7 = self.i32(7);
                                            self.insts[i as usize].op = Op::Call(uf, vec![k7, x]);
                                            *changed = true;
                                            return None;
                                        }
                                        if ((op_code == 36 && k2 <= k1)
                                            || (op_code == 35 && k2 >= k1))
                                            && (self.fast_fp
                                                || !(k1 == 0.0
                                                    && k2 == 0.0
                                                    && k1.to_bits() != k2.to_bits()))
                                        {
                                            return Some(self.f32(k2.to_bits()));
                                        }
                                    }
                                }
                            }
                        }
                        // GCN `v_med3_f32(x, lo, hi)` with constant bounds `lo <= hi`:
                        // `FMax(FMin(x, lo), FMin(FMax(x, lo), hi))` -> `FMin(FMax(x, lo), hi)`
                        // and dual `FMin(FMax(x, hi), FMax(FMin(x, hi), lo))` -> `FMax(FMin(x, hi), lo)`.
                        // Bit-exact for every float including NaN when `!(lo==0 && hi==0 && sign differs)`.
                        for (clamp_side, inner_side) in [(b, a), (a, b)] {
                            if let Some((ca, cb)) = bin_f32(clamp_side, other_code)
                                && let Some((pa, pb)) = bin_f32(inner_side, other_code)
                            {
                                for (mx_v, k2_v) in [(ca, cb), (cb, ca)] {
                                    if let Some(k2) = self.float_k(k2_v)
                                        && k2.is_finite()
                                        && let Some((ma, mb)) = bin_f32(mx_v, op_code)
                                    {
                                        for (x1, k1_v) in [(ma, mb), (mb, ma)] {
                                            if let Some(k1) = self.float_k(k1_v)
                                                && k1.is_finite()
                                                && ((op_code == 35 && k1 <= k2)
                                                    || (op_code == 36 && k1 >= k2))
                                                && (self.fast_fp
                                                    || !(k1 == 0.0
                                                        && k2 == 0.0
                                                        && k1.to_bits() != k2.to_bits()))
                                            {
                                                let matches_p = (pa == x1
                                                    && self.float_k(pb) == Some(k1))
                                                    || (pb == x1 && self.float_k(pa) == Some(k1));
                                                if matches_p {
                                                    return Some(clamp_side);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Also catch the post-saturate form of `v_med3_f32(x, 0.0, 1.0)`:
                        // `FMax(FMin(x, k), Saturate(x))` with `k <= 0.0` -> `Saturate(x)`
                        // `FMin(FMax(x, k), Saturate(x))` with `k >= 1.0` -> `Saturate(x)`
                        for (sat_side, inner_side) in [(b, a), (a, b)] {
                            if let V::Inst(si) = sat_side
                                && let Op::Call(sf, sargs) = &self.insts[si as usize].op
                                && self.funcs[*sf as usize].name == "dx.op.unary.f32"
                                && let [sop, sx] = sargs.as_slice()
                                && self.int_k(*sop) == Some((32, 7))
                                && let Some((pa, pb)) = bin_f32(inner_side, other_code)
                            {
                                let matches_bound = [(pa, pb), (pb, pa)].into_iter().any(|(px, pk)| {
                                    px == *sx
                                        && self.float_k(pk).is_some_and(|k| {
                                            k.is_finite() && ((op_code == 35 && k <= 0.0) || (op_code == 36 && k >= 1.0))
                                        })
                                });
                                if matches_bound {
                                    return Some(sat_side);
                                }
                            }
                        }
                    }
                    let same_op = |v: V| -> Option<(V, V)> {
                        let V::Inst(vi) = v else { return None };
                        let Op::Call(vf, vargs) = &self.insts[vi as usize].op else {
                            return None;
                        };
                        if self.funcs[*vf as usize].name == "dx.op.binary.f32"
                            && let [vop, va, vb] = vargs.as_slice()
                            && self.int_k(*vop) == Some((32, op_code))
                        {
                            Some((*va, *vb))
                        } else {
                            None
                        }
                    };
                    if let Some((ia, ib)) = same_op(a)
                        && (ia == b || ib == b)
                    {
                        return Some(a);
                    }
                    if let Some((ia, ib)) = same_op(b)
                        && (ia == a || ib == a)
                    {
                        return Some(b);
                    }
                    for (nested, outer_k_v) in [(a, b), (b, a)] {
                        if let Some(k2) = self.float_k(outer_k_v)
                            && k2.is_finite()
                            && let Some((ia, ib)) = same_op(nested)
                        {
                            for (inner_x, inner_k_v) in [(ia, ib), (ib, ia)] {
                                if let Some(k1) = self.float_k(inner_k_v)
                                    && k1.is_finite()
                                    && (self.fast_fp
                                        || !(k1 == 0.0
                                            && k2 == 0.0
                                            && k1.to_bits() != k2.to_bits()))
                                {
                                    let merged_k =
                                        if op_code == 35 { k1.max(k2) } else { k1.min(k2) };
                                    let kv = self.f32(merged_k.to_bits());
                                    if let Op::Call(_, ref mut mut_args) =
                                        self.insts[i as usize].op
                                    {
                                        mut_args[1] = inner_x;
                                        mut_args[2] = kv;
                                        *changed = true;
                                    }
                                    return None;
                                }
                            }
                        }
                    }
                    return None;
                }
                if (self.fast_fp || self.allow_fmad_contract)
                    && name == "dx.op.binary.f16"
                    && let [op_v, a, b] = args.as_slice()
                    && let Some((32, op_code @ (35 | 36))) = self.int_k(*op_v)
                {
                    let (a, b) = (*a, *b);
                    let is_le_zero_h = |kb: u16| (kb & 0x7c00) != 0x7c00 && ((kb & 0x8000) != 0 || kb == 0x0000);
                    let is_ge_one_h = |kb: u16| (kb & 0x7c00) != 0x7c00 && (kb & 0x8000) == 0 && kb >= 0x3c00;
                    for (v, k) in [(a, b), (b, a)] {
                        if self.unary_half_arg(v, 7).is_some()
                            && let Some(kb) = self.f16_bits(k)
                            && (if op_code == 35 { is_le_zero_h(kb) } else { is_ge_one_h(kb) })
                        {
                            return Some(v);
                        }
                    }
                    let other_code = if op_code == 35 { 36 } else { 35 };
                    let bin_f16 = |v: V, want: u64| -> Option<(V, V)> {
                        let V::Inst(vi) = v else { return None };
                        let Op::Call(vf, vargs) = &self.insts[vi as usize].op else {
                            return None;
                        };
                        if self.funcs[*vf as usize].name == "dx.op.binary.f16"
                            && let [vop, va, vb] = vargs.as_slice()
                            && self.int_k(*vop) == Some((32, want))
                        {
                            Some((*va, *vb))
                        } else {
                            None
                        }
                    };
                    // `FMin.f16(FMax.f16(x, +0.0h), 1.0h) -> Saturate.f16(x)` (bit-exact incl. NaN).
                    if op_code == 36 {
                        for (inner_v, outer_k_v) in [(a, b), (b, a)] {
                            if self.f16_bits(outer_k_v) == Some(0x3c00)
                                && let Some((ia, ib)) = bin_f16(inner_v, 35)
                            {
                                for (x, inner_k_v) in [(ia, ib), (ib, ia)] {
                                    if self.f16_bits(inner_k_v) == Some(0x0000) {
                                        let f16t = self.half();
                                        let i32t = self.int(32);
                                        let sig = self.func_ty(f16t, vec![i32t, f16t]);
                                        let V::Func(uf) = self.function(
                                            "dx.op.unary.f16",
                                            sig,
                                            Some(Attr::ReadNone),
                                            false,
                                        ) else {
                                            unreachable!()
                                        };
                                        let k7 = self.i32(7);
                                        self.insts[i as usize].op = Op::Call(uf, vec![k7, x]);
                                        *changed = true;
                                        return None;
                                    }
                                }
                            }
                        }
                    }
                    // Post-saturate `v_med3_f16(x, 0.0h, 1.0h)` collapse.
                    for (sat_side, inner_side) in [(b, a), (a, b)] {
                        if let Some(sx) = self.unary_half_arg(sat_side, 7)
                            && let Some((pa, pb)) = bin_f16(inner_side, other_code)
                        {
                            let matches_bound = [(pa, pb), (pb, pa)].into_iter().any(|(px, pk)| {
                                px == sx
                                    && self.f16_bits(pk).is_some_and(|kb| {
                                        if op_code == 35 { is_le_zero_h(kb) } else { is_ge_one_h(kb) }
                                    })
                            });
                            if matches_bound {
                                return Some(sat_side);
                            }
                        }
                    }
                    if let Some((ia, ib)) = bin_f16(a, op_code)
                        && (ia == b || ib == b)
                    {
                        return Some(a);
                    }
                    if let Some((ia, ib)) = bin_f16(b, op_code)
                        && (ia == a || ib == a)
                    {
                        return Some(b);
                    }
                    return None;
                }
                if name == "dx.op.tertiary.f32"
                    && let &[opcode, a, b, c] = args.as_slice()
                    && self.int_k(opcode) == Some((32, 46))
                {
                    if self.fast_fp {
                        let fa = self.f32_value(a).filter(|x| x.is_finite());
                        let fb = self.f32_value(b).filter(|x| x.is_finite());
                        let fc = self.f32_value(c).filter(|x| x.is_finite());
                        if let (Some(x), Some(y), Some(z)) = (fa, fb, fc) {
                            let r = x * y + z;
                            if r.is_finite() {
                                return Some(self.f32(r.to_bits()));
                            }
                        }
                        if fa == Some(0.0) || fb == Some(0.0) {
                            return Some(c);
                        }
                        if fa == Some(1.0) {
                            self.insts[i as usize].op = Op::Bin(Bin::Add, b, c);
                            *changed = true;
                            return None;
                        }
                        if fb == Some(1.0) {
                            self.insts[i as usize].op = Op::Bin(Bin::Add, a, c);
                            *changed = true;
                            return None;
                        }
                        if fc == Some(0.0) {
                            self.insts[i as usize].op = Op::Bin(Bin::Mul, a, b);
                            *changed = true;
                            return None;
                        }
                        // Fold sign negations into constants or cancel double negation:
                        // `FMad(-a, -b, c) -> FMad(a, b, c)`
                        // `FMad(-a, k, c) -> FMad(a, -k, c)`
                        if let (Some(na), Some(nb)) = (self.negated_float(a), self.negated_float(b))
                        {
                            if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                mut_args[1] = na;
                                mut_args[2] = nb;
                                *changed = true;
                            }
                            return None;
                        }
                        if let (Some(na), Some(kb)) = (self.negated_float(a), fb) {
                            let neg_k = self.f32((-kb).to_bits());
                            if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                mut_args[1] = na;
                                mut_args[2] = neg_k;
                                *changed = true;
                            }
                            return None;
                        }
                        if let (Some(ka), Some(nb)) = (fa, self.negated_float(b)) {
                            let neg_k = self.f32((-ka).to_bits());
                            if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                mut_args[1] = neg_k;
                                mut_args[2] = nb;
                                *changed = true;
                            }
                            return None;
                        }
                    } else {
                        if let (Some(ka), Some(kb), Some(kc)) =
                            (self.float_k(a), self.float_k(b), self.float_k(c))
                            && ka.is_finite()
                            && kb.is_finite()
                            && kc.is_finite()
                        {
                            let res = ka.mul_add(kb, kc);
                            if res != 0.0
                                || ((ka.is_sign_negative() ^ kb.is_sign_negative())
                                    == kc.is_sign_negative())
                            {
                                return Some(self.f32(res.to_bits()));
                            }
                        }
                        if self.allow_fmad_contract {
                            let fa = self.f32_value(a).filter(|x| x.is_finite());
                            let fb = self.f32_value(b).filter(|x| x.is_finite());
                            if let (Some(na), Some(nb)) =
                                (self.negated_float(a), self.negated_float(b))
                            {
                                if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                    mut_args[1] = na;
                                    mut_args[2] = nb;
                                    *changed = true;
                                }
                                return None;
                            }
                            if let (Some(na), Some(kb)) = (self.negated_float(a), fb) {
                                let neg_k = self.f32((-kb).to_bits());
                                if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                    mut_args[1] = na;
                                    mut_args[2] = neg_k;
                                    *changed = true;
                                }
                                return None;
                            }
                            if let (Some(ka), Some(nb)) = (fa, self.negated_float(b)) {
                                let neg_k = self.f32((-ka).to_bits());
                                if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                    mut_args[1] = neg_k;
                                    mut_args[2] = nb;
                                    *changed = true;
                                }
                                return None;
                            }
                        }
                    }
                    return None;
                }
                if (self.fast_fp || self.allow_fmad_contract)
                    && name == "dx.op.tertiary.f16"
                    && let &[opcode, a, b, _c] = args.as_slice()
                    && self.int_k(opcode) == Some((32, 46))
                {
                    let ha = self.f16_bits(a).filter(|&bits| (bits & 0x7c00) != 0x7c00);
                    let hb = self.f16_bits(b).filter(|&bits| (bits & 0x7c00) != 0x7c00);
                    if let (Some(na), Some(nb)) = (self.negated_half(a), self.negated_half(b)) {
                        if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                            mut_args[1] = na;
                            mut_args[2] = nb;
                            *changed = true;
                        }
                        return None;
                    }
                    if let (Some(na), Some(kb)) = (self.negated_half(a), hb) {
                        let neg_k = self.f16(kb ^ 0x8000);
                        if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                            mut_args[1] = na;
                            mut_args[2] = neg_k;
                            *changed = true;
                        }
                        return None;
                    }
                    if let (Some(ka), Some(nb)) = (ha, self.negated_half(b)) {
                        let neg_k = self.f16(ka ^ 0x8000);
                        if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                            mut_args[1] = neg_k;
                            mut_args[2] = nb;
                            *changed = true;
                        }
                        return None;
                    }
                    return None;
                }
                if (self.fast_fp || self.allow_fmad_contract)
                    && name == "dx.op.unary.f32"
                    && let &[opcode, a] = args.as_slice()
                {
                    let op = self.int_value(opcode);
                    if op == Some(7) {
                        if let Some(x) = self.f32_value(a).filter(|v| v.is_finite()) {
                            return Some(self.f32(x.clamp(0.0, 1.0).to_bits()));
                        }
                        if self.unary_float_arg(a, 7).is_some() {
                            return Some(a);
                        }
                        if let Some(&[inner_op, x, y]) = self.call_args(a, "dx.op.binary.f32")
                            && self.int_value(inner_op) == Some(35)
                        {
                            for (v, lower) in [(x, y), (y, x)] {
                                if self.f32_value(lower).is_some_and(|k| k <= 0.0) {
                                    self.insts[i as usize].op = Op::Call(f, vec![opcode, v]);
                                    *changed = true;
                                    break;
                                }
                            }
                        }
                    } else if op == Some(6) {
                        if let Some(x) = self.f32_value(a).filter(|v| v.is_finite()) {
                            return Some(self.f32(x.abs().to_bits()));
                        }
                        if self.unary_float_arg(a, 6).is_some() {
                            return Some(a);
                        }
                        if let Some(v) = self.negated_float(a) {
                            self.insts[i as usize].op = Op::Call(f, vec![opcode, v]);
                            *changed = true;
                        }
                    }
                    return None;
                }
                if (self.fast_fp || self.allow_fmad_contract)
                    && name == "dx.op.unary.f16"
                    && let &[opcode, a] = args.as_slice()
                {
                    let op = self.int_value(opcode);
                    if op == Some(7) {
                        if self.unary_half_arg(a, 7).is_some() {
                            return Some(a);
                        }
                        if let Some(&[inner_op, x, y]) = self.call_args(a, "dx.op.binary.f16")
                            && self.int_value(inner_op) == Some(35)
                        {
                            for (v, lower) in [(x, y), (y, x)] {
                                if self
                                    .f16_bits(lower)
                                    .is_some_and(|kb| {
                                        (kb & 0x7c00) != 0x7c00
                                            && ((kb & 0x8000) != 0 || kb == 0x0000)
                                    })
                                {
                                    self.insts[i as usize].op = Op::Call(f, vec![opcode, v]);
                                    *changed = true;
                                    break;
                                }
                            }
                        }
                    } else if op == Some(6) {
                        if let Some(kb) = self.f16_bits(a).filter(|&b| (b & 0x7c00) != 0x7c00) {
                            return Some(self.f16(kb & 0x7fff));
                        }
                        if self.unary_half_arg(a, 6).is_some() {
                            return Some(a);
                        }
                        if let Some(v) = self.negated_half(a) {
                            self.insts[i as usize].op = Op::Call(f, vec![opcode, v]);
                            *changed = true;
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn unary_float_arg(&self, v: V, opcode: i64) -> Option<V> {
        let &[code, x] = self.call_args(v, "dx.op.unary.f32")? else {
            return None;
        };
        (self.int_value(code) == Some(opcode)).then_some(x)
    }

    fn unary_half_arg(&self, v: V, opcode: i64) -> Option<V> {
        let &[code, x] = self.call_args(v, "dx.op.unary.f16")? else {
            return None;
        };
        (self.int_value(code) == Some(opcode)).then_some(x)
    }

    /// True if `v` is provably in `[0.0, 1.0]` (saturate, unit constant, select/phi of unit values).
    fn is_unit_interval(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.f32_value(v) {
            return (0.0..=1.0).contains(&k);
        }
        if self.unary_float_arg(v, 7).is_some() {
            return true;
        }
        if depth == 0 {
            return false;
        }
        match self.op_of(v) {
            Some(&Op::Select(_, a, b)) => {
                self.is_unit_interval(a, depth - 1) && self.is_unit_interval(b, depth - 1)
            }
            Some(Op::Phi(inc)) if !inc.is_empty() && inc.len() <= 4 => {
                inc.iter().all(|&(x, _)| self.is_unit_interval(x, depth - 1))
            }
            _ => false,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => {
                if self.is_host_table_read(i) {
                    Effect::Pure
                } else {
                    effects
                        .get(*f as usize)
                        .copied()
                        .unwrap_or_else(|| effect(&self.funcs[*f as usize]))
                }
            }
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs {
            buf_load,
            annotate,
            binding,
        }
    }

    fn call_args(&self, v: V, name: &str) -> Option<&[V]> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        (self.funcs[*f as usize].name == name).then_some(&args[..])
    }

    /// First register, last register, space and class of an annotated
    /// bound handle. A singleton with its literal index cannot alias a
    /// different binding.
    fn singleton_binding(&self, handle: V) -> Option<(u64, u64, u64)> {
        let [_, bound, _] = self.call_args(handle, "dx.op.annotateHandle")? else {
            return None;
        };
        let [_, V::Const(bind), index, nonuniform] =
            self.call_args(*bound, "dx.op.createHandleFromBinding")?
        else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return None;
        };
        let reg = |i: usize| self.int_k(V::Const(fields[i])).map(|(_, k)| k);
        if fields.len() != 4
            || self.int_k(*nonuniform) != Some((1, 0))
            || reg(0)? != reg(1)?
            || self.int_k(*index)?.1 != reg(0)?
        {
            return None;
        }
        Some((reg(0)?, reg(2)?, reg(3)?))
    }

    fn host_table_slot(&self, handle: V) -> Option<u8> {
        let (reg, space, class) = self.singleton_binding(handle)?;
        let reg = u8::try_from(reg).ok()?;
        (matches!(reg, SLOT_TABLES | SLOT_SHIFTS | SLOT_MEMORY | SLOT_STRIDES)
            && space == u64::from(ROOT_CBV_SPACE)
            && class == 0)
            .then_some(reg)
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args, source_handle)` from `annotateHandle`.
    fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V], V)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self
            .funcs
            .get(*f as usize)
            .is_some_and(|func| func.name.starts_with("dx.op.rawBufferLoad."))
        {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if !self
            .funcs
            .get(*annotate as usize)
            .is_some_and(|func| func.name == "dx.op.annotateHandle")
        {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV, no UAV/coherent/ROV flags.
        let src = *a.get(1)?;
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then_some((*f, args.as_slice(), src))
    }

    /// Whether `h` is an `annotateHandle` for a pure read-only SRV resource
    /// (Texture1D..CubeArray, TypedBuffer, RawBuffer; no UAV/ROV/GloballyCoherent bits).
    fn is_srv_handle(&self, h: V) -> bool {
        let V::Inst(handle) = h else {
            return false;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return false;
        };
        if !self
            .funcs
            .get(*annotate as usize)
            .is_some_and(|func| func.name == "dx.op.annotateHandle")
        {
            return false;
        }
        let Some(V::Const(props)) = a.get(2).copied() else {
            return false;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return false;
        };
        let Some((32, w0)) = words.first().and_then(|&w| self.int_k(V::Const(w))) else {
            return false;
        };
        (w0 & 0x7000) == 0 && (1..=11).contains(&(w0 & 0xFF))
    }

    /// Host-populated read-only root SRV tables (`SLOT_TABLES`, `SLOT_SHIFTS`,
    /// `SLOT_MEMORY`, `SLOT_STRIDES`) in [`ROOT_CBV_SPACE`] are never
    /// written or aliased by shaders, so reads from them are pure.
    fn is_host_table_read(&self, i: u32) -> bool {
        let Some((_, _, V::Inst(create))) = self.raw_srv_load(i) else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[create as usize].op else {
            return false;
        };
        if !self
            .funcs
            .get(*f as usize)
            .is_some_and(|func| func.name == "dx.op.createHandleFromBinding")
        {
            return false;
        }
        let Some(V::Const(bind)) = args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return false;
        };
        let [lower, upper, space, kind] = fields.as_slice() else {
            return false;
        };
        let Some((32, slot)) = self.int_k(V::Const(*lower)) else {
            return false;
        };
        let Ok(slot_u8) = u8::try_from(slot) else {
            return false;
        };
        self.int_k(V::Const(*upper)) == Some((32, slot))
            && self.int_k(V::Const(*space)) == Some((32, u64::from(ROOT_CBV_SPACE)))
            && self.int_k(V::Const(*kind)) == Some((8, 0))
            && matches!(
                slot_u8,
                SLOT_TABLES | SLOT_SHIFTS | SLOT_MEMORY | SLOT_STRIDES
            )
    }

    // A block inherits its predecessors' last memory definition only when
    // they all agree. An unvisited back edge starts a new region at the
    // header. A write anywhere on a branch (including a barrier or atomic)
    // therefore cuts reuse through the join. Block and instruction IDs use
    // disjoint ranges.
    fn memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let mut entry: Vec<_> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.class(effects, i) == Effect::Writes)
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    fn raw_srv_key(&self, i: u32, region: usize) -> Option<Key> {
        let (f, args, _) = self.raw_srv_load(i)?;
        // Handle, offset, mask and alignment must all match the dominating load.
        Some(Key::BufferRead(region, f, args.to_vec()))
    }

    fn op_of(&self, v: V) -> Option<&Op> {
        let V::Inst(i) = v else { return None };
        Some(&self.insts[i as usize].op)
    }

    /// The two host tables store dwords, which lowering may read as float
    /// bits. Check the component was enabled and is not the load status.
    fn host_table_dword(&self, mut v: V) -> Option<u8> {
        if let Some(&Op::Cast(Cast::Bitcast, bits)) = self.op_of(v) {
            v = bits;
        }
        let &Op::Extract(load, lane @ 0..=3) = self.op_of(v)? else {
            return None;
        };
        let [_, handle, _, unused, mask, _] = self
            .call_args(load, "dx.op.rawBufferLoad.f32")
            .or_else(|| self.call_args(load, "dx.op.rawBufferLoad.i32"))?
        else {
            return None;
        };
        if !self.undef_value(*unused) || self.int_k(*mask)?.1 & (1 << lane) == 0 {
            return None;
        }
        self.host_table_slot(*handle)
    }

    /// `lower::in_heap` multiplies a tagged table entry by 16 to use its
    /// low 28 bits as a byte offset. The host only sets the tag for bytes
    /// inside its heap view, which is capped at CONSTANTS_REACH.
    fn is_heap_view_offset(&self, condition: V, offset: V) -> bool {
        let word = match self.op_of(condition) {
            Some(&Op::Cmp(pred::SLT, word, zero)) if self.int_k(zero) == Some((32, 0)) => word,
            Some(&Op::Cmp(pred::NE, tag, zero)) if self.int_k(zero) == Some((32, 0)) => {
                let Some(&Op::Bin(Bin::LShr, word, top)) = self.op_of(tag) else {
                    return false;
                };
                if self.int_k(top) != Some((32, 31)) {
                    return false;
                }
                word
            }
            _ => return false,
        };
        let Some(&Op::Bin(Bin::Shl, entry, four)) = self.op_of(offset) else {
            return false;
        };
        word == entry && self.int_k(four) == Some((32, 4)) && self.is_table_entry(word, 4)
    }

    fn is_table_entry(&self, v: V, depth: u32) -> bool {
        if self.host_table_dword(v) == Some(SLOT_TABLES)
            || self
                .int_k(v)
                .is_some_and(|(bits, value)| bits == 32 && value >> 31 == 0)
        {
            return true;
        }
        if depth == 0 {
            return false;
        }
        match self.op_of(v) {
            Some(&Op::Select(_, a, b)) => {
                self.is_table_entry(a, depth - 1) && self.is_table_entry(b, depth - 1)
            }
            Some(Op::Phi(incoming)) => {
                !incoming.is_empty()
                    && incoming
                        .iter()
                        .all(|&(x, _)| self.is_table_entry(x, depth - 1))
            }
            _ => false,
        }
    }

    fn userdata_row(&self, v: V) -> bool {
        matches!(self.call_args(v, "dx.op.cbufferLoadLegacy.i32"), Some([_, h, row])
            if self.singleton_binding(*h) == Some((0, u64::from(USER_DATA_SPACE), 2))
                && self.int_k(*row).is_some())
    }

    /// A literal slot of a table whose start the host supplied in b0.
    /// The host populates these slots for the draw, including slots used
    /// only on one side of a branch. Arbitrary computed indices can rely
    /// on an in-bounds check in the original control flow.
    fn fixed_table_offset(&self, mut at: V) -> bool {
        if let Some((input, limit)) = self.op_of(at).and_then(|op| self.umin_limit(op))
            && self.unsigned_max(input, 32, 6) <= limit
        {
            at = input;
        }
        // Lowering commonly emits `((userdata >> 5) << 2) + 4 * entry` (addition after shift)
        // as well as `((userdata + 32 * entry) >> 5) << 2`.
        if let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(at) {
            at = if let Some((32, k)) = self.int_k(a)
                && k % 4 == 0
                && k < 0x10_0000
            {
                b
            } else if let Some((32, k)) = self.int_k(b)
                && k % 4 == 0
                && k < 0x10_0000
            {
                a
            } else {
                return false;
            };
        }
        let Some(&Op::Bin(Bin::Shl, index, two)) = self.op_of(at) else {
            return false;
        };
        let Some(&Op::Bin(Bin::LShr, mut byte, five)) = self.op_of(index) else {
            return false;
        };
        if self.int_k(two) != Some((32, 2)) || self.int_k(five) != Some((32, 5)) {
            return false;
        }
        if let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(byte) {
            byte = if self.int_k(a).is_some() {
                b
            } else if self.int_k(b).is_some() {
                a
            } else {
                return false;
            };
        }
        matches!(self.op_of(byte), Some(&Op::Extract(row, _)) if self.userdata_row(row))
    }

    fn undef_value(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load.get(*f as usize).copied().unwrap_or(false) {
            return false;
        }
        if every {
            return true;
        }
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let binding = || -> Option<bool> {
            let [_, bound, _] = call(*args.get(1)?, ff.annotate)? else {
                return None;
            };
            let [_, V::Const(bind), index, nonuniform] = call(*bound, ff.binding)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
                return None;
            };
            let reg = |k: usize| self.int_k(V::Const(fields[k])).map(|(_, v)| v);
            if fields.len() != 4
                || self.int_k(*nonuniform) != Some((1, 0))
                || reg(0)? != reg(1)?
                || self.int_k(*index)?.1 != reg(0)?
            {
                return None;
            }
            let r = u8::try_from(reg(0)?).ok()?;
            Some(
                matches!(r, SLOT_TABLES | SLOT_SHIFTS | SLOT_MEMORY | SLOT_STRIDES)
                    && reg(2)? == u64::from(ROOT_CBV_SPACE)
                    && reg(3)? == 0,
            )
        };
        binding().unwrap_or(false)
    }

    fn uniform_value(&self, v: V, uniform: &[bool]) -> bool {
        match v {
            V::Const(c) => self.consts[c as usize].1 != Const::Undef,
            V::Inst(i) => uniform[i as usize],
            _ => false,
        }
    }

    /// Track values that agree even when lanes arrive by different paths.
    /// A join of distinct values, an input, or a lane-dependent call is unknown.
    fn uniform_inst(&self, i: u32, uniform: &[bool], read_only: bool, ff: &FixedFuncs) -> bool {
        let same = |v| self.uniform_value(v, uniform);
        match &self.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => same(*a) && same(*b),
            Op::Cast(_, a) | Op::Extract(a, _) => same(*a),
            Op::Select(c, a, b) => same(*c) && same(*a) && same(*b),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize]
                    .name
                    .strip_prefix("dx.op.")
                    .unwrap_or("");
                match name.split_once('.').map_or(name, |(class, _)| class) {
                    "unary" => {
                        // Derivatives depend on neighbouring lanes even with readnone.
                        args.first()
                            .and_then(|&code| self.int_value(code))
                            .is_some_and(|code| matches!(code, 6..=7 | 12..=29))
                            && args.iter().copied().all(same)
                    }
                    "binary"
                    | "tertiary"
                    | "unaryBits"
                    | "isSpecialFloat"
                    | "legacyF16ToF32"
                    | "legacyF32ToF16"
                    | "groupId"
                    | "createHandleFromBinding"
                    | "createHandleFromHeap"
                    | "annotateHandle"
                    | "cbufferLoadLegacy" => args.iter().copied().all(same),
                    "rawBufferLoad" | "bufferLoad" if self.fixed_read(i, read_only, ff) => {
                        // Raw loads have an unused element offset, represented by undef.
                        args.iter().enumerate().all(|(n, &v)| same(v)
                            || (n == 3 && name.starts_with("rawBufferLoad.")
                                && matches!(v, V::Const(c) if self.consts[c as usize].1 == Const::Undef)))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn key_of(&self, inst: &super::Inst) -> Option<Key> {
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones commute when fast_fp or safe_fmad is enabled.
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && (self.int_bits(inst.ty).is_some()
                        || ((self.fast_fp || self.allow_fmad_contract)
                            && matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Half)));
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => {
                let mut key_args = args.clone();
                let name = self.funcs[*f as usize].name.as_str();
                let opcode = key_args.first().and_then(|&v| self.int_value(v));
                let commutes = matches!(
                    (name, key_args.len(), opcode),
                    ("dx.op.binary.i32", 3, Some(37..=40))
                        | ("dx.op.tertiary.i32", 4, Some(48 | 49))
                ) || ((self.fast_fp || self.allow_fmad_contract)
                    && matches!(
                        (name, key_args.len(), opcode),
                        ("dx.op.binary.f32" | "dx.op.binary.f16", 3, Some(35 | 36))
                            | ("dx.op.tertiary.f32" | "dx.op.tertiary.f16", 4, Some(46))
                    ));
                if commutes && key_args[2] < key_args[1] {
                    key_args.swap(1, 2);
                }
                Key::Call(*f, key_args)
            }
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// Whether this instruction can be used in a speculative, draw-invariant
    /// computation once its operands are proved invariant. The result marks
    /// instructions worth moving on their own and the unused raw coordinate.
    fn descriptor_op(&self, i: u32) -> Option<(bool, Option<V>)> {
        let inst = &self.insts[i as usize];
        let helper = Some((false, None));
        let target = Some((true, None));
        match &inst.op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor, ..)
                if self.int_bits(inst.ty).is_some() =>
            {
                helper
            }
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount)
                if self
                    .int_k(*amount)
                    .is_some_and(|(bits, k)| k < u64::from(bits)) =>
            {
                helper
            }
            Op::Cast(Cast::Bitcast | Cast::Trunc | Cast::ZExt | Cast::SExt, _)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..) => helper,
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                (
                    "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32",
                    [_, h, at, unused, load_mask, _],
                ) if self.undef_value(*unused) && at != unused => {
                    let slot = self.host_table_slot(*h)?;
                    let safe = if slot == SLOT_TABLES {
                        matches!(self.int_k(*load_mask), Some((8, 1 | 3 | 7 | 15)))
                            && self.fixed_table_offset(*at)
                    } else {
                        // The full stride/shift SRV is allocated once. The
                        // translator clamps the heap index to that range.
                        let lanes = self.int_k(*load_mask)?.1.count_ones();
                        lanes > 0
                            && self.unsigned_max(*at, 32, 8)
                                <= 4 * u64::from(SLOT_STRIDES_COUNT - lanes)
                    };
                    safe.then_some((true, Some(*unused)))
                }
                ("dx.op.cbufferLoadLegacy.i32", _) if self.userdata_row(V::Inst(i)) => helper,
                ("dx.op.createHandleFromBinding", [_, _, index, uniform])
                    if self.int_k(*index).is_some() && self.int_k(*uniform) == Some((1, 0)) =>
                {
                    helper
                }
                ("dx.op.binary.i32", [opcode, _, _])
                    if matches!(self.int_k(*opcode), Some((32, 37..=40))) =>
                {
                    helper
                }
                ("dx.op.createHandleFromHeap", [_, _, _, uniform])
                    if self.int_k(*uniform) == Some((1, 0)) =>
                {
                    target
                }
                ("dx.op.annotateHandle", [_, handle, _]) => Some((
                    self.call_args(*handle, "dx.op.createHandleFromHeap")
                        .is_some(),
                    None,
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// Value-number host table and uniform heap-handle expressions across
    /// the whole function. Only constants and previously proved operands
    /// participate, so a loop phi, a lane read or a program buffer read
    /// stops motion through every expression depending on it.
    fn place_descriptors(&mut self) {
        let tree = self.dominator_tree();
        let preheader = tree.loop_preheaders();
        let outside_loops = |mut b: usize| {
            while let Some(p) = preheader[b] {
                b = p;
            }
            b
        };
        let mut keys = HashMap::new();
        let mut values = Vec::<DescriptorValue>::new();
        let mut numbers = vec![None::<usize>; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Some((target, unused)) = self.descriptor_op(i) else {
                    continue;
                };
                let mut canonical = self.insts[i as usize].clone();
                let mut invariant = true;
                map_operands(&mut canonical.op, |v| match v {
                    V::Const(_) if !self.undef_value(v) || Some(v) == unused => v,
                    V::Inst(j) if numbers[j as usize].is_some() => {
                        V::Inst(values[numbers[j as usize].unwrap()].inst)
                    }
                    _ => {
                        invariant = false;
                        v
                    }
                });
                if !invariant {
                    continue;
                }
                let key = self.key_of(&canonical).expect("descriptor expression key");
                let n = *keys.entry(key).or_insert_with(|| {
                    let n = values.len();
                    values.push(DescriptorValue {
                        inst: i,
                        common: b,
                        move_to: None,
                        across_blocks: false,
                    });
                    n
                });
                numbers[i as usize] = Some(n);
                let value = &mut values[n];
                value.across_blocks |= b != value.common;
                value.common = tree.common(b, value.common);
                if target && (value.across_blocks || preheader[b].is_some()) {
                    value.move_to = Some(value.common);
                }
            }
        }

        // Visit users before their operands. Each operand must dominate
        // both its original occurrences and the new place of its user.
        for n in (0..values.len()).rev() {
            let value = &values[n];
            if value.move_to.is_none() {
                continue;
            }
            let i = value.inst;
            let at = outside_loops(value.common);
            values[n].move_to = Some(at);
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(i) = v {
                    let operand = &mut values[numbers[i as usize].expect("invariant operand")];
                    operand.common = tree.common(operand.common, at);
                    operand.move_to = Some(operand.common);
                }
            });
        }
        if values.iter().all(|v| v.move_to.is_none()) {
            return;
        }

        // Emit moved expressions in dependency order before the old body.
        // Phis stay at block entry. Every operand can now use its canonical
        // instruction, including uses from sibling blocks and on phi edges.
        let mut prefix = vec![Vec::new(); self.blocks.len()];
        let mut repl = vec![None; self.insts.len()];
        for value in &values {
            if let Some(b) = value.move_to {
                prefix[b].push(value.inst);
            }
        }
        for &b in &tree.order {
            let mut body = std::mem::take(&mut prefix[b]);
            for i in self.blocks[b].body.drain(..) {
                if let Some(n) = numbers[i as usize]
                    && values[n].move_to.is_some()
                {
                    if values[n].inst != i {
                        repl[i as usize] = Some(V::Inst(values[n].inst));
                    }
                } else {
                    body.push(i);
                }
            }
            self.blocks[b].body = body;
        }
        self.rewrite_values(&repl);
    }

    /// Split an address into shared dynamic terms and a literal displacement.
    /// Only flatten an addition after proving it cannot wrap, and an OR
    /// after proving its literal sets only bits that are zero in the base.
    fn split_byte_address(&self, at: V, depth: u32, terms: &mut Vec<V>, offset: &mut u32) {
        if let Some((32, k)) = self.int_k(at) {
            *offset += k as u32;
            return;
        }
        if depth != 0
            && let Some(op) = self.op_of(at)
        {
            let next = depth - 1;
            if let Some((x, limit)) = self.umin_limit(op)
                && self.unsigned_max(x, 32, 8) <= limit
            {
                return self.split_byte_address(x, next, terms, offset);
            }
            if let Some(sum) = self.nonwrapping_max_sum(op) {
                return self.split_byte_address(sum, next, terms, offset);
            }
            if let Op::Select(c, _, sum) = *op
                && let Some(&Op::Cmp(pred::IULT, checked_sum, base)) = self.op_of(c)
                && sum == checked_sum
                && let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(sum)
                && (base == a || base == b)
                && self.add_cannot_wrap(a, b, 32, 8)
            {
                return self.split_byte_address(sum, next, terms, offset);
            }
            if let Op::Bin(Bin::Add, a, b) = *op
                && self.add_cannot_wrap(a, b, 32, 8)
            {
                self.split_byte_address(a, next, terms, offset);
                return self.split_byte_address(b, next, terms, offset);
            }
            if let Op::Bin(Bin::Or, a, b) = *op {
                for (base, literal) in [(a, b), (b, a)] {
                    if let Some((32, k)) = self.int_k(literal)
                        && self.low_bits_zero(base, u64::BITS - k.leading_zeros(), 6)
                    {
                        *offset += k as u32;
                        return self.split_byte_address(base, next, terms, offset);
                    }
                }
            }
        }
        terms.push(at);
    }

    fn raw_read_args(&self, v: V) -> Option<(u32, &[V], u32)> {
        let Op::Call(f, args) = self.op_of(v)? else {
            return None;
        };
        if !matches!(
            self.funcs[*f as usize].name.as_str(),
            "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32"
        ) {
            return None;
        }
        let [_, _, at, element, mask, align] = args[..] else {
            return None;
        };
        // Raw, byte-addressed loads. Structured accesses have different
        // bounds, including the stride of the individual record.
        if !self.undef_value(element)
            || self.undef_value(at)
            || !self
                .int_k(align)
                .is_some_and(|(bits, k)| bits == 32 && k >= 4)
        {
            return None;
        }
        let width = match self.int_k(mask) {
            Some((8, 1)) => 1,
            Some((8, 3)) => 2,
            Some((8, 7)) => 3,
            Some((8, 15)) => 4,
            _ => return None,
        };
        Some((*f, args, width))
    }

    fn raw_read(&self, i: u32) -> Option<RawRead> {
        let (func, args, width) = self.raw_read_args(V::Inst(i))?;
        if width == 4 {
            return None;
        }
        let [_, handle, at, _, _, align] = args[..] else {
            unreachable!()
        };
        let mut terms = Vec::new();
        let mut offset = 0;
        self.split_byte_address(at, 6, &mut terms, &mut offset);
        terms.sort_unstable();
        if terms.is_empty() && offset % 4 != 0 {
            return None;
        }
        Some(RawRead {
            inst: i,
            func,
            handle,
            align,
            terms,
            offset,
            width,
        })
    }

    /// Keep the original value extracts in place with new lane numbers.
    /// Status belongs to the whole vector access, so any status or other
    /// aggregate use prevents merging that call.
    fn coalesce_raw_reads(&mut self) {
        let effects = self.effects();
        let mut unmergeable = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[i as usize].op;
                if let Op::Extract(v, lane @ 0..=3) = *op
                    && self
                        .raw_read_args(v)
                        .is_some_and(|(_, _, width)| lane < width)
                {
                    continue;
                }
                for_each_operand(op, |v| {
                    if let V::Inst(i) = v {
                        unmergeable[i as usize] = true;
                    }
                });
            }
        }
        let mut lanes = vec![None; self.insts.len()];
        let mut pending = Vec::<RawRead>::with_capacity(4);
        let mut width = 0;
        for b in 0..self.blocks.len() {
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n];
                if let Some(read) = self.raw_read(i) {
                    if pending.first().is_some_and(|first| {
                        first.func != read.func
                            || first.handle != read.handle
                            || first.align != read.align
                            || first.terms != read.terms
                            || first.offset.checked_add(4 * width) != Some(read.offset)
                            || read.width + width > 4
                    }) || unmergeable[i as usize]
                    {
                        self.widen_raw_reads(&mut pending, &mut lanes);
                        width = 0;
                    }
                    if !unmergeable[i as usize] {
                        width += read.width;
                        pending.push(read);
                        if width == 4 {
                            self.widen_raw_reads(&mut pending, &mut lanes);
                            width = 0;
                        }
                    }
                } else if self.class(&effects, i) == Effect::Writes {
                    // Even an SRV may alias a writable view. Stop at writes
                    // and barriers without needing an alias analysis.
                    self.widen_raw_reads(&mut pending, &mut lanes);
                    width = 0;
                }
            }
            self.widen_raw_reads(&mut pending, &mut lanes);
            width = 0;
        }
        if lanes.iter().all(Option::is_none) {
            return;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| lanes[i as usize].is_none());
            for &i in &blk.body {
                if let Op::Extract(V::Inst(r), lane) = &mut self.insts[i as usize].op
                    && let Some((first, component)) = lanes[*r as usize]
                {
                    *r = first;
                    *lane += component;
                }
            }
        }
    }

    fn widen_raw_reads(&mut self, pending: &mut Vec<RawRead>, lanes: &mut [Option<(u32, u32)>]) {
        if let [first, later @ ..] = pending.as_slice()
            && !later.is_empty()
        {
            let mut width = first.width;
            for read in later {
                lanes[read.inst as usize] = Some((first.inst, width));
                width += read.width;
            }
            let mask = self.i8((1 << width) - 1);
            let Op::Call(_, args) = &mut self.insts[first.inst as usize].op else {
                unreachable!()
            };
            args[4] = mask;
        }
        pending.clear();
    }

    /// Per instruction: how the handles `createHandleFromHeap` makes with it as their index
    /// take it (`1` = uniform, `2` = non-uniform, `0` = none).
    ///
    /// Keeps a `getDimensions` non-uniform handle's index separate from a uniform load handle's
    /// index in [`Self::merge`] so AMD's `amdxc64` does not crash (`+0x861b9f`, read `0x8`,
    /// LarpCity `#1723`).
    fn heap_index_kinds(&self) -> Vec<u8> {
        const UNIFORM_INDEX: u8 = 1;
        const NON_UNIFORM_INDEX: u8 = 2;
        let mut kinds = vec![0u8; self.insts.len()];
        for blk in &self.blocks {
            for &id in &blk.body {
                let Some(inst) = self.insts.get(id as usize) else { continue };
                let Op::Call(f, args) = &inst.op else { continue };
                let Some(func) = self.funcs.get(*f as usize) else { continue };
                if !func.name.starts_with("dx.op.createHandleFromHeap") {
                    continue;
                }
                let (Some(&V::Inst(index)), Some(&flag)) = (args.get(1), args.get(3)) else {
                    continue;
                };
                if let Some(slot) = kinds.get_mut(index as usize) {
                    *slot |= match self.int_k(flag) {
                        Some((_, 0)) => UNIFORM_INDEX,
                        _ => NON_UNIFORM_INDEX,
                    };
                }
            }
        }
        kinds
    }

    /// Extracts `((func_id, handle, index, elem_off), mask)` from a
    /// `dx.op.rawBufferLoad.*` (opcode 139) call with a valid constant mask `1..=15`.
    fn raw_buf_load_info(&self, i: u32, raw_buf_load_fn: &[bool]) -> Option<((u32, V, V, V), u8)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !raw_buf_load_fn[*f as usize] || args.len() != 6 {
            return None;
        }
        if self.int_k(args[0]) != Some((32, 139)) {
            return None;
        }
        let (_, m) = self.int_k(args[4])?;
        let m = m as u8;
        if m == 0 || m > 15 {
            return None;
        }
        Some(((*f, args[1], args[2], args[3]), m))
    }

    /// One walk over the dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut index_kinds = self.heap_index_kinds();
        let kinds_apart = |kinds: &[u8], i: u32, first: V| {
            let V::Inst(f) = first else { return false };
            let (a, b) = (kinds[i as usize], kinds[f as usize]);
            a != 0 && b != 0 && a != b
        };
        let effects = self.effects();
        let tree = self.dominator_tree();
        let immutable_reads = passes & (FIXED | IDIOMS) != 0 && !self.stores_to_buffers();
        let fixed_funcs = (passes & (FIXED | IDIOMS) != 0).then(|| self.fixed_funcs());
        let fixed = (passes & FIXED != 0).then_some(immutable_reads);
        let regions = (passes & DOM_LOADS != 0).then(|| self.memory_regions(&tree, &effects));
        let raw_buf_load_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                short.starts_with("rawBufferLoad.")
            })
            .collect();
        let has_raw_load = raw_buf_load_fn.iter().any(|&x| x);
        // A narrower `rawBufferLoad` may reuse an earlier wider-mask load only
        // when it has no `extractvalue(..., 4)` (residency/OOB status) or
        // non-extract use, because OOB status can differ across widths.
        let raw_load_unsafe_narrow: Vec<bool> = if has_raw_load {
            let mut flags = vec![false; self.insts.len()];
            for blk in &self.blocks {
                for &u in blk.phis.iter().chain(&blk.body) {
                    match &self.insts[u as usize].op {
                        Op::Extract(V::Inst(src), lane) => {
                            if *lane >= 4 {
                                flags[*src as usize] = true;
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(src) = v {
                                    flags[src as usize] = true;
                                }
                            });
                        }
                    }
                }
                if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                    flags[src as usize] = true;
                }
            }
            flags
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut uniform = (passes & IDIOMS != 0).then(|| vec![false; self.insts.len()]);
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        let mut known_dom_loads: FxHashMap<Key, V> = FxHashMap::default();
        let mut dom_loads_undo: Vec<Key> = Vec::new();
        let mut known_raw: FxHashMap<(u32, V, V, V), (u8, u32)> = FxHashMap::default();
        let mut known_raw_undo: Vec<((u32, V, V, V), Option<(u8, u32)>)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut read_raw: FxHashMap<(u32, V, V, V), (u8, u32)> = FxHashMap::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize, usize, usize),
        }
        let reached = self.reached();
        let mut mul_operand = vec![false; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if let Op::Bin(Bin::Mul, a, b) = self.insts[id as usize].op {
                    let trivial = |v: V| {
                        self.int_k(v)
                            .is_some_and(|(_, k)| k == 0 || k == 1 || k.is_power_of_two())
                    };
                    if trivial(a) || trivial(b) {
                        continue;
                    }
                    if let V::Inst(idx) = a {
                        mul_operand[idx as usize] = true;
                    }
                    if let V::Inst(idx) = b {
                        mul_operand[idx as usize] = true;
                    }
                }
            }
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, dom_mark, raw_mark, bits_mark, cmp_mark, or_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for k in dom_loads_undo.drain(dom_mark..) {
                        known_dom_loads.remove(&k);
                    }
                    for (key, prev) in known_raw_undo.drain(raw_mark..).rev() {
                        match prev {
                            Some(val) => {
                                known_raw.insert(key, val);
                            }
                            None => {
                                known_raw.remove(&key);
                            }
                        }
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    for pair in facts.or_pairs_undo.drain(or_mark..) {
                        facts.or_pairs.remove(&pair);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let dom_mark = dom_loads_undo.len();
            let raw_mark = known_raw_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let or_mark = facts.or_pairs_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 32);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            read.clear();
            read_raw.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) if !kinds_apart(&index_kinds, p, first) => {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[p as usize];
                            }
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        Some(_) => {}
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mul_operand, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & FACTS != 0
                    && let Some(v) = self.fold_with_facts(&facts, i, yes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & INT_RANGE != 0
                    && let Some(v) = self.simplify_integer(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if let Some(uniform) = &mut uniform {
                    if let Some(v) = self.fold_idiom(i, uniform, &mul_operand, &mut changed) {
                        repl[i as usize] = Some(v);
                        changed = true;
                        continue;
                    }
                    let ff = fixed_funcs.as_ref().expect("fixed_funcs built for IDIOMS");
                    uniform[i as usize] = self.uniform_inst(i, uniform, immutable_reads, ff);
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => {
                        (passes & REUSE != 0) || (fixed.is_some() && self.is_host_table_read(i))
                    }
                    Effect::Reads => fixed.is_some_and(|every| {
                        let ff = fixed_funcs.as_ref().expect("fixed_funcs built for FIXED");
                        self.fixed_read(i, every, ff)
                    }),
                    _ => false,
                };
                let raw_info = if has_raw_load && class == Effect::Reads {
                    self.raw_buf_load_info(i, &raw_buf_load_fn)
                } else {
                    None
                };
                if unchanging {
                    if let Some((rkey, cur_mask)) = raw_info
                        && let Some(&(prev_mask, prev_id)) = known_raw.get(&rkey)
                        && (prev_mask & cur_mask) == cur_mask
                        && (prev_mask == cur_mask || !raw_load_unsafe_narrow[i as usize])
                    {
                        repl[i as usize] = Some(V::Inst(prev_id));
                        changed = true;
                        continue;
                    }
                    let ctx = KeyCtx {
                        insts: &self.insts,
                        types: &self.types,
                        funcs: &self.funcs,
                        consts: &self.consts,
                        fast_fp: self.fast_fp || self.allow_fmad_contract,
                    };
                    match known.get_or_insert(&ctx, i) {
                        Lookup::Hit(first) if !kinds_apart(&index_kinds, i, first) => {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[i as usize];
                            }
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Hit(_) => {}
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                    if let Some((rkey, cur_mask)) = raw_info {
                        let prev = known_raw.get(&rkey).copied();
                        if prev.is_none_or(|(pm, _)| cur_mask.count_ones() > pm.count_ones()) {
                            known_raw.insert(rkey, (cur_mask, i));
                            known_raw_undo.push((rkey, prev));
                        }
                    }
                } else {
                    if regions.is_some()
                        && class == Effect::Reads
                        && let Some(key) = self.raw_srv_key(i, region)
                    {
                        if let Some(&first) = known_dom_loads.get(&key) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        known_dom_loads.insert(key.clone(), V::Inst(i));
                        dom_loads_undo.push(key);
                    }
                    // Reads of memory, and wave operations (the same lanes run
                    // the whole block): the block's own earlier one.
                    if passes & LOADS != 0 && matches!(class, Effect::Reads | Effect::Lanes) {
                        if let Some((rkey, cur_mask)) = raw_info
                            && let Some(&(prev_mask, prev_id)) = read_raw.get(&rkey)
                            && (prev_mask & cur_mask) == cur_mask
                            && (prev_mask == cur_mask || !raw_load_unsafe_narrow[i as usize])
                        {
                            repl[i as usize] = Some(V::Inst(prev_id));
                            changed = true;
                            continue;
                        }
                        let ctx = KeyCtx {
                            insts: &self.insts,
                            types: &self.types,
                            funcs: &self.funcs,
                            consts: &self.consts,
                            fast_fp: self.fast_fp || self.allow_fmad_contract,
                        };
                        if let Lookup::Hit(first) = read.get_or_insert(&ctx, i)
                            && !kinds_apart(&index_kinds, i, first)
                        {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[i as usize];
                            }
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        if let Some((rkey, cur_mask)) = raw_info {
                            let prev = read_raw.get(&rkey).copied();
                            if prev.is_none_or(|(pm, _)| cur_mask.count_ones() > pm.count_ones()) {
                                read_raw.insert(rkey, (cur_mask, i));
                            }
                        }
                    }
                }
                if class == Effect::Writes {
                    region = self.blocks.len() + i as usize;
                    read.clear();
                    read_raw.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, mut t, mut f)) = self.blocks[b].term {
                let mut c = resolve(&repl, c);
                if has_bits {
                    c = known_bit(&facts.bits, c);
                }
                if passes & FOLD != 0 {
                    while let Some(inner_c) = self.is_i1_not(c) {
                        let next_c = resolve(&repl, inner_c);
                        let next_c = if has_bits {
                            known_bit(&facts.bits, next_c)
                        } else {
                            next_c
                        };
                        if next_c == c {
                            break;
                        }
                        c = next_c;
                        std::mem::swap(&mut t, &mut f);
                        changed = true;
                    }
                }
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, dom_mark, raw_mark, bits_mark, cmp_mark, or_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        self.rewrite_values(&repl);
        true
    }

    fn rewrite_values(&mut self, repl: &[Option<V>]) {
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }

    /// Classifies handles provably safe from straddling for same-BB scalar
    /// `rawBufferLoad.i32(mask=1)` coalescing.
    fn coalesce_handle_kind(
        &self,
        h: V,
        ff: &FixedFuncs,
        heap_fn: Option<u32>,
    ) -> Option<CoalesceHandle> {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let annotated = call(h, ff.annotate)?;
        let raw_h = *annotated.get(1)?;
        if let Some(made) = call(raw_h, ff.binding) {
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
                return None;
            }
            let slot = field(0)?;
            if slot == u64::from(SLOT_TABLES)
                || slot == u64::from(SLOT_SHIFTS)
                || slot == u64::from(SLOT_STRIDES)
            {
                return Some(CoalesceHandle::HostTable);
            }
            if slot == u64::from(SLOT_MEMORY) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
            return None;
        }
        if let Some(made) = call(raw_h, heap_fn) {
            // Must be view heap (`sampler == false`) and raw SRV (`props0 == 11`, not UAV).
            if self.int_k(*made.get(2)?) != Some((1, 0)) {
                return None;
            }
            let V::Const(props) = *annotated.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            let props0 = match self.consts[*fields.first()? as usize].1 {
                Const::Int(x) => x as u64 & 0xffff_ffff,
                _ => return None,
            };
            if props0 != 11 {
                return None;
            }
            let heap_slot = u64::from(heap_view_slot());
            let mut idx = *made.get(1)?;
            // Unwrap optional `UMin(idx, VIEW_LIMIT)` clamp emitted by `Shader::heap_handle`.
            if let V::Inst(u) = idx
                && let Op::Call(uf, uargs) = &self.insts[u as usize].op
                && let Some((a, b)) = self.umin_args(*uf, uargs)
            {
                if self.int_k(b).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = a;
                } else if self.int_k(a).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = b;
                }
            }
            if self.int_k(idx) == Some((32, heap_slot)) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
        }
        None
    }

    /// Decomposes a post-clamp byte offset into `(base, delta)` by unwrapping
    /// only `Bin::Add` with a constant and `Bin::Or` with a constant strictly
    /// below the base's provable alignment (NEVER looking through `UMin` or
    /// `Select`/`shifted` clamps).
    fn decompose_raw_offset(&self, mut v: V) -> (Option<V>, u32) {
        let mut delta = 0u32;
        for _ in 0..8 {
            if let Some((32, k)) = self.int_k(v) {
                return (None, delta.wrapping_add(k as u32));
            }
            let V::Inst(idx) = v else {
                return (Some(v), delta);
            };
            match self.insts[idx as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        delta = delta.wrapping_add(k as u32);
                        v = a;
                    } else if let Some((32, k)) = self.int_k(a) {
                        delta = delta.wrapping_add(k as u32);
                        v = b;
                    } else {
                        return (Some(v), delta);
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        let k32 = k as u32;
                        if k32 < self.known_align(a, 12) {
                            delta = delta.wrapping_add(k32);
                            v = a;
                            continue;
                        }
                    } else if let Some((32, k)) = self.int_k(a) {
                        let k32 = k as u32;
                        if k32 < self.known_align(b, 12) {
                            delta = delta.wrapping_add(k32);
                            v = b;
                            continue;
                        }
                    }
                    return (Some(v), delta);
                }
                _ => return (Some(v), delta),
            }
        }
        (Some(v), delta)
    }

    /// Guarded same-BB post-clamp coalescing of adjacent scalar
    /// `rawBufferLoad.i32(mask=1)` calls on provably non-straddling handles
    /// into 2/3/4-dword vector loads (`mask = 3/7/15`) with true alignment.
    fn coalesce_raw_loads_i32(&mut self, effects: &[Effect]) -> bool {
        let Some(raw_load_i32_fn) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.rawBufferLoad.i32")
            .map(|i| i as u32)
        else {
            return false;
        };
        let ff = self.fixed_funcs();
        let heap_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32);
        let n_insts = self.insts.len();
        let mut unsafe_coalesce = vec![false; n_insts];
        let mut has_extract0 = vec![false; n_insts];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), 0) => has_extract0[*src as usize] = true,
                    Op::Extract(V::Inst(src), _) => unsafe_coalesce[*src as usize] = true,
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            unsafe_coalesce[src as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                unsafe_coalesce[src as usize] = true;
            }
        }

        const COALESCE_MAX_DIST: usize = 24;

        #[derive(Clone, Copy)]
        struct Cand {
            id: u32,
            pos: usize,
            handle: V,
            elem_off: V,
            off: V,
            base: Option<V>,
            delta: u32,
            orig_align: u32,
            kind: CoalesceHandle,
        }

        let reached = self.reached();
        let mut widened: Vec<(u32, u8, u32)> = Vec::new();
        let mut rewrites: Vec<Option<(u32, u32)>> = vec![None; n_insts];
        let mut seg: Vec<Cand> = Vec::new();

        let flush_seg = |m: &Self,
                         seg: &mut Vec<Cand>,
                         widened: &mut Vec<(u32, u8, u32)>,
                         rewrites: &mut [Option<(u32, u32)>]| {
            if seg.len() < 2 {
                seg.clear();
                return;
            }
            let mut consumed = vec![false; seg.len()];
            for i in 0..seg.len() {
                if consumed[i] {
                    continue;
                }
                let c0 = seg[i];
                let amd_heap_granule = super::super::lower::host_is_amd()
                    && !super::super::on_wine()
                    && c0.kind == CoalesceHandle::AlignedGranule16
                    && m.is_heap_buffer_handle(c0.handle);
                if !amd_heap_granule && m.known_u32_max(c0.off, 12) > 0x7fff_ffc0 {
                    continue;
                }
                if c0.kind == CoalesceHandle::AlignedGranule16
                    && c0.base.is_some_and(|b| m.known_align(b, 12) < 16)
                {
                    continue;
                }
                let mut lanes: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                let mut n = 1usize;
                for k in 1..4usize {
                    if c0.kind == CoalesceHandle::AlignedGranule16
                        && (c0.delta % 16) + 4 * (k as u32 + 1) > 16
                    {
                        break;
                    }
                    let want_delta = c0.delta.wrapping_add(4 * (k as u32));
                    let mut found = false;
                    for j in (i + 1)..seg.len() {
                        if seg[j].pos - c0.pos > COALESCE_MAX_DIST {
                            break;
                        }
                        if !consumed[j]
                            && seg[j].handle == c0.handle
                            && seg[j].elem_off == c0.elem_off
                            && seg[j].base == c0.base
                            && seg[j].delta == want_delta
                        {
                            lanes[k - 1].push(j);
                            found = true;
                        }
                    }
                    if !found {
                        break;
                    }
                    n = k + 1;
                }
                if n >= 2 {
                    consumed[i] = true;
                    for k in 1..n {
                        for &j in &lanes[k - 1] {
                            consumed[j] = true;
                            rewrites[seg[j].id as usize] = Some((c0.id, k as u32));
                        }
                    }
                    let new_mask = (1u8 << n) - 1;
                    let prov_align = m.known_align(c0.off, 12).max(c0.orig_align);
                    let new_align = if prov_align >= 16 {
                        16
                    } else if prov_align >= 8 {
                        8
                    } else {
                        4
                    };
                    widened.push((c0.id, new_mask, new_align));
                }
            }
            seg.clear();
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            seg.clear();
            for (pos, &id) in blk.body.iter().enumerate() {
                if self.class(effects, id) == Effect::Writes {
                    flush_seg(self, &mut seg, &mut widened, &mut rewrites);
                    continue;
                }
                if unsafe_coalesce[id as usize] || !has_extract0[id as usize] {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if *f != raw_load_i32_fn
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !self.is_undef(args[3])
                    || self.int_k(args[4]) != Some((8, 1))
                {
                    continue;
                }
                let Some(kind) = self.coalesce_handle_kind(args[1], &ff, heap_fn) else {
                    continue;
                };
                let orig_align = self.int_k(args[5]).map_or(4, |(_, a)| a as u32);
                let (base, delta) = self.decompose_raw_offset(args[2]);
                seg.push(Cand {
                    id,
                    pos,
                    handle: args[1],
                    elem_off: args[3],
                    off: args[2],
                    base,
                    delta,
                    orig_align,
                    kind,
                });
            }
            flush_seg(self, &mut seg, &mut widened, &mut rewrites);
        }

        if widened.is_empty() {
            return false;
        }
        for (id, new_mask, new_align) in widened {
            let m_val = self.i8(new_mask);
            let a_val = self.i32(new_align);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[4] = m_val;
                args[5] = a_val;
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| rewrites[id as usize].is_none());
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &u in &blk.body {
                if let Op::Extract(V::Inst(src), 0) = insts[u as usize].op
                    && let Some((target, lane)) = rewrites[src as usize]
                {
                    insts[u as usize].op = Op::Extract(V::Inst(target), lane);
                }
            }
        }
        true
    }

    /// Rewrites single-use `select i1 (c, a, and(a, b))` into `and(a, or(c, b))`
    /// and `select i1 (c, or(a, b), a)` into `or(a, and(c, b))` in place (2 -> 2
    /// ops, zero new allocations) when the inner `and`/`or` is in the same block
    /// and `c` dominates it, unlocking `FACTS` `learn(And/Or)` and CSE.
    fn factor_select_i1(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let reached = self.reached();
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (k, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = k + 1;
            }
        }

        let mut mutated = vec![false; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            for idx in 0..body_len {
                let id = self.blocks[b].body[idx];
                let ty = self.insts[id as usize].ty;
                if mutated[id as usize] || self.int_bits(ty) != Some(1) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.is_undef(c)
                    || self.int_k(c).is_some()
                    || self.is_undef(t)
                    || self.is_undef(f)
                {
                    continue;
                }
                let c_doms_u = |u: u32| -> bool {
                    match c {
                        V::Inst(cid) => {
                            let cb = def_block[cid as usize];
                            if cb == usize::MAX {
                                false
                            } else if cb == b {
                                def_pos[cid as usize] < def_pos[u as usize]
                            } else {
                                true
                            }
                        }
                        _ => true,
                    }
                };

                // Pattern 1: `select(c, a, u)` where single-use `u = and(a, b)` ->
                // `u = or(c, b)`, `id = and(a, u)`.
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::And, x, y) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 2: `select(c, u, a)` where single-use `u = or(a, b)` ->
                // `u = and(c, b)`, `id = or(a, u)`.
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::Or, x, y) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Folds small two-arm diamonds whose memory ops were hoisted out by
    /// `place_descriptors` (such as `in_heap` view-shift diamonds leaving
    /// only `extractvalue` or `slt(entry, 0)` joins) into branchless `select`s
    /// (OceanDrive 73a5cfdb78).
    fn fold_simple_diamonds(&mut self) {
        for _ in 0..8 {
            if self.blocks.len() < 3 {
                break;
            }
            let reached = self.reached();
            let mut incoming_edges = vec![0usize; self.blocks.len()];
            for (b, block) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &to in successors(block.term).iter() {
                    incoming_edges[to] += 1;
                }
            }
            let mut touched = vec![false; self.blocks.len()];
            let mut repl = vec![None; self.insts.len()];
            let mut changed = false;

            for entry in 0..self.blocks.len() {
                if !reached[entry] || touched[entry] {
                    continue;
                }
                let Some(Term::CondBr(cond, t, f)) = self.blocks[entry].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let is_arm = |b: usize, m: usize, incoming: &[usize], touched: &[bool]| {
                    b != 0
                        && b != entry
                        && b != m
                        && !touched[b]
                        && incoming[b] == 1
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[b].term, Some(Term::Br(x)) if x == m)
                };

                let Some(Term::Br(m)) = self.blocks[t].term else {
                    continue;
                };
                if m == 0
                    || m == entry
                    || touched[m]
                    || !is_arm(t, m, &incoming_edges, &touched)
                    || !is_arm(f, m, &incoming_edges, &touched)
                {
                    continue;
                }

                let pure_inst = |i: u32| {
                    matches!(
                        &self.insts[i as usize].op,
                        Op::Extract(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..)
                    ) || matches!(
                        &self.insts[i as usize].op,
                        Op::Bin(op, ..)
                            if !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem)
                    )
                };
                let tb = &self.blocks[t].body;
                let fb = &self.blocks[f].body;
                if tb.len() + fb.len() > 4
                    || !tb.iter().all(|&i| pure_inst(i))
                    || !fb.iter().all(|&i| pure_inst(i))
                {
                    continue;
                }
                let has_extract = tb
                    .iter()
                    .chain(fb.iter())
                    .any(|&i| matches!(self.insts[i as usize].op, Op::Extract(..)));
                let is_in_heap_cmp = matches!(
                    self.op_of(cond),
                    Some(&Op::Cmp(pred::SLT, _, zero)) if self.int_k(zero) == Some((32, 0))
                );
                if !has_extract && !is_in_heap_cmp {
                    continue;
                }

                let mut phi_pairs = Vec::with_capacity(self.blocks[m].phis.len());
                let mut phis_ok = true;
                for &p in &self.blocks[m].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        phis_ok = false;
                        break;
                    };
                    let vt = incoming.iter().rfind(|&&(_, from)| from == t).map(|&(v, _)| v);
                    let vf = incoming.iter().rfind(|&&(_, from)| from == f).map(|&(v, _)| v);
                    let (Some(vt), Some(vf)) = (vt, vf) else {
                        phis_ok = false;
                        break;
                    };
                    let ty = self.insts[p as usize].ty;
                    let select_legal = matches!(
                        self.types[ty.0 as usize],
                        TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Double
                    );
                    if vt != vf && !select_legal {
                        phis_ok = false;
                        break;
                    }
                    phi_pairs.push((p, vt, vf));
                }
                if !phis_ok {
                    continue;
                }

                let arm_t = std::mem::take(&mut self.blocks[t]);
                self.blocks[entry].body.extend(arm_t.body);
                let arm_f = std::mem::take(&mut self.blocks[f]);
                self.blocks[entry].body.extend(arm_f.body);
                touched[t] = true;
                touched[f] = true;

                let mut remaining_phis = Vec::new();
                for (p, vt, vf) in phi_pairs {
                    let sel = if vt == vf { vt } else { self.select(entry, cond, vt, vf) };
                    let Op::Phi(incoming) = &mut self.insts[p as usize].op else {
                        unreachable!()
                    };
                    incoming.retain(|&(_, from)| reached[from] && from != t && from != f);
                    if incoming.is_empty() {
                        repl[p as usize] = Some(sel);
                    } else {
                        incoming.push((sel, entry));
                        remaining_phis.push(p);
                    }
                }
                self.blocks[m].phis = remaining_phis;
                self.blocks[entry].term = Some(Term::Br(m));
                incoming_edges[m] = incoming_edges[m].saturating_sub(1);
                touched[entry] = true;
                touched[m] = true;
                changed = true;
            }

            if !changed {
                break;
            }
            if repl.iter().any(Option::is_some) {
                repl.resize(self.insts.len(), None);
                self.rewrite_values(&repl);
            }
        }
    }

    /// A block reached solely by an unconditional branch can continue in
    /// its predecessor. Calls stay in order and every outgoing phi still
    /// gets the same value on the renamed edge.
    fn merge_linear_blocks(&mut self) {
        if self.blocks.len() < 2 {
            return;
        }
        let reached = self.reached();
        let mut incoming_edges = vec![0; self.blocks.len()];
        for block in &self.blocks {
            for &to in successors(block.term).iter() {
                incoming_edges[to] += 1;
            }
        }
        let mut repl = vec![None; self.insts.len()];
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            while let Some(Term::Br(to)) = self.blocks[b].term {
                if to == 0 || to == b || incoming_edges[to] != 1 {
                    break;
                }
                let next = std::mem::take(&mut self.blocks[to]);
                for i in next.phis {
                    let Op::Phi(incoming) = &self.insts[i as usize].op else {
                        unreachable!()
                    };
                    let &[(value, from)] = incoming.as_slice() else {
                        unreachable!("one incoming edge")
                    };
                    debug_assert_eq!(from, b);
                    repl[i as usize] = Some(value);
                }
                self.blocks[b].body.extend(next.body);
                self.blocks[b].term = next.term;
                for &succ in successors(next.term).iter() {
                    for &i in &self.blocks[succ].phis {
                        let Op::Phi(incoming) = &mut self.insts[i as usize].op else {
                            unreachable!()
                        };
                        for (_, from) in incoming {
                            if *from == to {
                                *from = b;
                            }
                        }
                    }
                }
            }
        }
        if repl.iter().any(Option::is_some) {
            self.rewrite_values(&repl);
        }
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`) (`larpcity/larp#3758`).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // 4. Thread single-predecessor empty trampolines `p -> e -> t` into
            //    PHI-bearing target blocks `t` when all five safety preconditions hold:
            //    (1) `e` is a live, empty, phi-free `Br(t)` (`e != 0`, `t != 0`, `t != e`,
            //        `!t.phis.is_empty()`) with unique live predecessor `p != e` ending in `CondBr`.
            //    (2) `p` is not already a predecessor of `t` (other arm != `t` and no PHI in `t`
            //        already references `p`).
            //    (3) `t` does not dominate `p` (prevents back-edge / shared-latch creation).
            //    (4) `p -> e -> t` does not exit any natural loop `h` that does not dominate `t`
            //        (preserves dedicated loop exits into multi-predecessor blocks).
            //    (5) Rewrite `p`'s terminator, update `(v, e) -> (v, p)` in `t`'s PHIs, and reap `e`.
            let phi_trampolines: Vec<(usize, usize)> = (1..n)
                .filter_map(|e| {
                    if reached[e]
                        && pred_count[e] == 1
                        && self.blocks[e].phis.is_empty()
                        && self.blocks[e].body.is_empty()
                        && let Some(Term::Br(t)) = self.blocks[e].term
                        && t != 0
                        && t != e
                        && reached[t]
                        && !self.blocks[t].phis.is_empty()
                    {
                        Some((e, t))
                    } else {
                        None
                    }
                })
                .collect();

            if !phi_trampolines.is_empty() {
                let (rpo, preds, idom) = self.analyze();
                let dominates = |a: usize, mut b: usize| loop {
                    if a == b {
                        return true;
                    }
                    if b == 0 || idom[b] == usize::MAX {
                        return false;
                    }
                    b = idom[b];
                };
                let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
                for &h in &rpo {
                    for &u in &preds[h] {
                        if dominates(h, u) {
                            latches[h].push(u);
                        }
                    }
                }
                let mut vis_mark = vec![0u32; n];
                let mut vis_gen = 0u32;
                let mut stk: Vec<usize> = Vec::new();
                let mut exits_loop = |p: usize, t: usize| -> bool {
                    let mut h = p;
                    loop {
                        if dominates(h, t) {
                            return false;
                        }
                        if !latches[h].is_empty() {
                            if p == h {
                                return true;
                            }
                            vis_gen += 1;
                            vis_mark[h] = vis_gen;
                            stk.clear();
                            for &u in &latches[h] {
                                if u == p {
                                    return true;
                                }
                                if vis_mark[u] != vis_gen {
                                    vis_mark[u] = vis_gen;
                                    stk.push(u);
                                }
                            }
                            while let Some(cur) = stk.pop() {
                                for &pr in &preds[cur] {
                                    if pr == p {
                                        return true;
                                    }
                                    if vis_mark[pr] != vis_gen {
                                        vis_mark[pr] = vis_gen;
                                        stk.push(pr);
                                    }
                                }
                            }
                        }
                        if h == 0 || idom[h] == usize::MAX || idom[h] == h {
                            return false;
                        }
                        h = idom[h];
                    }
                };

                for (e, t) in phi_trampolines {
                    if !reached[e] || !reached[t] || preds[e].len() != 1 {
                        continue;
                    }
                    let p = preds[e][0];
                    if p == e || !reached[p] {
                        continue;
                    }
                    let Some(Term::CondBr(c, a, b)) = self.blocks[p].term else {
                        continue;
                    };
                    let (new_term, other) = if a == e && b != e {
                        (Term::CondBr(c, t, b), b)
                    } else if b == e && a != e {
                        (Term::CondBr(c, a, t), a)
                    } else {
                        continue;
                    };
                    if other == t {
                        continue;
                    }
                    let already_in_phi = self.blocks[t].phis.iter().any(|&phi| {
                        matches!(
                            &self.insts[phi as usize].op,
                            Op::Phi(inc) if inc.iter().any(|&(_, from)| from == p)
                        )
                    });
                    if already_in_phi {
                        continue;
                    }
                    if dominates(t, p) || exits_loop(p, t) {
                        continue;
                    }
                    self.blocks[p].term = Some(new_term);
                    for &phi in &self.blocks[t].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == e {
                                    *from = p;
                                }
                            }
                        }
                    }
                    reached[e] = false;
                    self.blocks[e].term = None;
                    pred_count[e] = 0;
                    round = true;
                    any_changed = true;
                }
            }

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        self.drop_dead_insts(&effects);
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    fn drop_dead_insts(&mut self, effects: &[Effect]) -> Vec<bool> {
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// Merges contiguous non-overlapping raw-buffer SRV `rawBufferLoad` calls in
    /// the same block and memory region (up to 4 dwords, `mask = 1/3/7`) into a
    /// single wide load placed at the earliest load in the run.
    fn coalesce_raw_loads(&mut self) -> bool {
        let mut repl_extract: FxHashMap<(u32, u32), (V, u32)> = FxHashMap::default();
        let mut only_extract_uses = vec![true; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_extract_uses[id as usize] = false;
                    }
                });
            }
            for &id in &blk.body {
                if matches!(self.insts[id as usize].op, Op::Extract(V::Inst(_), 0..=3)) {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        only_extract_uses[src as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term {
                only_extract_uses[id as usize] = false;
            }
        }
        let effects = self.effects();
        let i32_ty = self.int(32);
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
            }
        }
        let is_before = |v: V, b: usize, pos: usize| -> bool {
            let V::Inst(id) = v else {
                return true;
            };
            (id as usize) < def_block.len()
                && (def_block[id as usize] != b || def_pos[id as usize] < pos)
        };

        #[derive(Clone)]
        struct Candidate {
            pos: usize,
            inst: u32,
            handle: V,
            terms: Vec<V>,
            clamped_2gb: bool,
            off: u32,
            width: u32,
            addr: V,
        }

        let mut any_changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            let mut region_id = 0usize;
            let mut by_key: BTreeMap<(usize, V, Vec<V>, bool, u32), Vec<Candidate>> =
                BTreeMap::new();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.class(&effects, id) == Effect::Writes {
                    region_id += 1;
                    continue;
                }
                let Some((f, args, _)) = self.raw_srv_load(id) else {
                    continue;
                };
                if !only_extract_uses[id as usize] {
                    continue;
                }
                let [_, handle, index, elem_off, mask_v, align_v] = args else {
                    continue;
                };
                // Never coalesce loads on a `Select`-wrapped handle or a heap handle whose
                // slot index is a `Select` (e.g. `in_heap ? heap_slot : dyn_idx`, where
                // `dyn_idx` may point to an arbitrary title raw SRV with unaligned length).
                let inner_h = if let Some(&Op::Call(hf, ref hargs)) = self.op_of(*handle)
                    && self.funcs[hf as usize].name == "dx.op.annotateHandle"
                    && let Some(&inner) = hargs.get(1)
                {
                    inner
                } else {
                    *handle
                };
                if matches!(self.op_of(inner_h), Some(Op::Select(..))) {
                    continue;
                }
                if let Some(&Op::Call(hf, ref hargs)) = self.op_of(inner_h)
                    && self.funcs[hf as usize].name == "dx.op.createHandleFromHeap"
                    && let Some(&slot_idx) = hargs.get(1)
                    && matches!(self.op_of(slot_idx), Some(Op::Select(..)))
                    && !(super::super::lower::host_is_amd() && !super::super::on_wine())
                {
                    continue;
                }
                if !matches!(
                    elem_off,
                    V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                ) {
                    continue;
                }
                if self.int_k(*align_v) != Some((32, 4)) {
                    continue;
                }
                let Some((8, mask_bits)) = self.int_k(*mask_v) else {
                    continue;
                };
                let width = match mask_bits {
                    1 => 1,
                    3 => 2,
                    7 => 3,
                    _ => continue,
                };
                let Some((terms, off, clamped_2gb)) = self.raw_load_terms_offset(*index) else {
                    continue;
                };
                if !terms.is_empty() && off >= 0x1000_0000 {
                    continue;
                }
                by_key
                    .entry((region_id, *handle, terms.clone(), clamped_2gb, f))
                    .or_default()
                    .push(Candidate {
                        pos,
                        inst: id,
                        handle: *handle,
                        terms,
                        clamped_2gb,
                        off,
                        width,
                        addr: *index,
                    });
            }
            if by_key.is_empty() {
                continue;
            }
            let mut removed = vec![false; body_len];
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for (_, mut cands) in by_key {
                if cands.len() < 2 {
                    continue;
                }
                cands.sort_by_key(|c| (c.off, c.pos));
                let is_table_list = super::super::lower::host_is_amd()
                    && self.is_host_table_read(cands[0].inst);
                let mut i = 0;
                while i < cands.len() {
                    let run_start = cands[i].off;
                    let mut run = vec![cands[i].clone()];
                    let mut cur_end = run_start.saturating_add(4 * cands[i].width);
                    let mut j = i + 1;
                    while j < cands.len() && cur_end - run_start < 16 {
                        if let Some(new_end) = cands[j].off.checked_add(4 * cands[j].width)
                            && cands[j].off >= cur_end
                            && (is_table_list || cands[j].off <= cur_end + 4)
                            && new_end - run_start <= 16
                        {
                            cur_end = new_end;
                            run.push(cands[j].clone());
                            j += 1;
                        } else if cands[j].off < cur_end {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let total_dwords = (cur_end - run_start) / 4;
                    i = if run.len() >= 2 { j } else { i + 1 };
                    if run.len() < 2 {
                        continue;
                    }
                    let first_pos = run.iter().map(|c| c.pos).min().unwrap();
                    let min_cand = &run[0];
                    if !is_before(min_cand.handle, b, first_pos) {
                        continue;
                    }
                    if !min_cand
                        .terms
                        .iter()
                        .all(|&t| is_before(t, b, first_pos))
                    {
                        continue;
                    }
                    let wide_mask = self.i8(((1u32 << total_dwords) - 1) as u8);
                    let wide_addr = if is_before(min_cand.addr, b, first_pos) {
                        min_cand.addr
                    } else if !min_cand.terms.is_empty() {
                        let mut acc = min_cand.terms[0];
                        for &t in &min_cand.terms[1..] {
                            let add_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, acc, t),
                            });
                            insertions.push((first_pos, add_id));
                            acc = V::Inst(add_id);
                        }
                        if min_cand.off != 0 {
                            let off_c = self.i32(min_cand.off);
                            let add_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, acc, off_c),
                            });
                            insertions.push((first_pos, add_id));
                            acc = V::Inst(add_id);
                        }
                        if min_cand.clamped_2gb {
                            let sig = self.func_ty(i32_ty, vec![i32_ty; 3]);
                            let V::Func(bin_f) = self.function(
                                "dx.op.binary.i32",
                                sig,
                                Some(Attr::ReadNone),
                                false,
                            ) else {
                                unreachable!()
                            };
                            let k40 = self.i32(40);
                            let k_limit = self.i32(0x7fff_ffc0);
                            let umin_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Call(bin_f, vec![k40, acc, k_limit]),
                            });
                            insertions.push((first_pos, umin_id));
                            acc = V::Inst(umin_id);
                        }
                        acc
                    } else {
                        continue;
                    };

                    if let Op::Call(_, ref mut args) = self.insts[min_cand.inst as usize].op {
                        args[2] = wide_addr;
                        args[4] = wide_mask;
                    }
                    if min_cand.pos != first_pos {
                        removed[min_cand.pos] = true;
                        insertions.push((first_pos, min_cand.inst));
                    }
                    let wide_v = V::Inst(min_cand.inst);
                    for c in &run {
                        let lane_base = (c.off - run_start) / 4;
                        if c.inst != min_cand.inst {
                            removed[c.pos] = true;
                        }
                        for k in 0..c.width {
                            let dst_lane = lane_base + k;
                            if !(c.inst == min_cand.inst && dst_lane == k) {
                                repl_extract.insert((c.inst, k), (wide_v, dst_lane));
                            }
                        }
                    }
                    any_changed = true;
                }
            }
            if !removed.iter().any(|&r| r) && insertions.is_empty() {
                continue;
            }
            insertions.sort_by_key(|&(pos, _)| pos);
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + insertions.len());
            let mut ins_it = insertions.into_iter().peekable();
            for (pos, id) in old_body.into_iter().enumerate() {
                while let Some(&(ins_pos, ins_id)) = ins_it.peek()
                    && ins_pos == pos
                {
                    new_body.push(ins_id);
                    ins_it.next();
                }
                if !removed[pos] {
                    new_body.push(id);
                }
            }
            for (_, ins_id) in ins_it {
                new_body.push(ins_id);
            }
            self.blocks[b].body = new_body;
        }
        if !repl_extract.is_empty() {
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), k) = inst.op
                    && let Some(&(new_v, new_k)) = repl_extract.get(&(src, k))
                {
                    inst.op = Op::Extract(new_v, new_k);
                }
            }
        }
        any_changed
    }

    fn raw_load_terms_offset(&self, v: V) -> Option<(Vec<V>, u32, bool)> {
        // Peel the top-level 2 GiB Blackwell raw-buffer OOB clamp (`0x7fff_ffc0`,
        // 64 KiB past `CONSTANTS_REACH = 0x7fff_0000`) when the inner address is
        // split solely via provably non-wrapping additions/ORs.
        if let Some(op) = self.op_of(v)
            && let Some((inner, 0x7fff_ffc0)) = self.umin_limit(op)
        {
            let mut terms = Vec::new();
            let mut offset = 0u32;
            self.split_byte_address(inner, 6, &mut terms, &mut offset);
            terms.sort_unstable();
            return Some((terms, offset, true));
        }
        let mut terms = Vec::new();
        let mut offset = 0u32;
        self.split_byte_address(v, 6, &mut terms, &mut offset);
        if terms.len() == 1 && terms[0] == v && offset == 0 {
            let (base, off) = self.raw_addr_base_offset(v)?;
            let t = base.into_iter().collect();
            return Some((t, off, false));
        }
        terms.sort_unstable();
        Some((terms, offset, false))
    }

    fn raw_addr_base_offset(&self, v: V) -> Option<(Option<V>, u32)> {
        if let Some((32, k)) = self.int_k(v) {
            return Some((None, k as u32));
        }
        if let V::Inst(id) = v {
            match &self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(*b) {
                        return Some((Some(*a), k as u32));
                    }
                    if let Some((32, k)) = self.int_k(*a) {
                        return Some((Some(*b), k as u32));
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    let (base, k) = if let Some((32, k)) = self.int_k(*b) {
                        (*a, k as u32)
                    } else if let Some((32, k)) = self.int_k(*a) {
                        (*b, k as u32)
                    } else {
                        return Some((Some(v), 0));
                    };
                    if k == 0 || self.low_zero_bits(base) >= (32 - k.leading_zeros()) {
                        return Some((Some(base), k));
                    }
                }
                _ => {}
            }
        }
        Some((Some(v), 0))
    }

    /// Collapses nested `select` chains and factors common outer `select`/`and`/`or`
    /// operations out of `select` arms so duplicated per-lane guard trees shrink
    /// exponentially and expose CSE opportunities in `merge()`.
    fn simplify_select_trees(&mut self) -> bool {
        let mut any_changed = false;
        let i1_ty = self.int(1);
        for _ in 0..4 {
            let reached = self.reached();
            let mut uses = vec![0u32; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                    uses[u as usize] += 1;
                }
            }
            let mut round_changed = false;
            let num_blocks = self.blocks.len();
            for b in 0..num_blocks {
                if !reached[b] || self.blocks[b].body.is_empty() {
                    continue;
                }
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    let ty = self.insts[i as usize].ty;
                    if let Op::Select(c, t, f) = self.insts[i as usize].op {
                        // 1. `select(c1, select(c2, a, b), b)` -> `select(c1 & c2, a, b)`
                        if let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[ti as usize].op
                            && b_arm == f
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), a, f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 2. `select(c1, a, select(c2, a, b))` -> `select(c1 | c2, a, b)`
                        if let V::Inst(fi) = f
                            && uses[fi as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[fi as usize].op
                            && a == t
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::Or, c, c2),
                            });
                            uses.push(1);
                            uses[fi as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), t, b_arm);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 3. `select(c1, or(c2, x), x)` (i1) -> `or(c1 & c2, x)`
                        if ty == i1_ty
                            && let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Bin(Bin::Or, oa, ob) = self.insts[ti as usize].op
                            && (oa == f || ob == f)
                        {
                            let c2 = if oa == f { ob } else { oa };
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Bin(Bin::Or, V::Inst(m_id), f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 4. Factor identical outer select/and/or out of both arms when at least
                        //    one arm is single-use (net instruction count <= 0 and exposes CSE):
                        //    `select(c, op(k, a), op(k, b))` -> `op(k, select(c, a, b))`
                        if let (V::Inst(ti), V::Inst(fi)) = (t, f)
                            && ti != fi
                            && (uses[ti as usize] == 1 || uses[fi as usize] == 1)
                        {
                            let factored = match (
                                self.insts[ti as usize].op.clone(),
                                self.insts[fi as usize].op.clone(),
                            ) {
                                (Op::Select(d1, a1, b1), Op::Select(d2, a2, b2)) if d1 == d2 => {
                                    if a1 == a2 {
                                        Some((Op::Select(c, b1, b2), true, d1, a1))
                                    } else if b1 == b2 {
                                        Some((Op::Select(c, a1, a2), false, d1, b1))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((inner_op, shared_true, d1, k)) = factored {
                                let s_id = self.insts.len() as u32;
                                self.insts.push(Inst { ty, op: inner_op });
                                uses.push(1);
                                uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                self.insts[i as usize].op = if shared_true {
                                    Op::Select(d1, k, V::Inst(s_id))
                                } else {
                                    Op::Select(d1, V::Inst(s_id), k)
                                };
                                new_body.push(s_id);
                                new_body.push(i);
                                round_changed = true;
                                continue;
                            }
                            if self.int_bits(ty).is_some()
                                && let (Op::Bin(bop1, a1, b1), Op::Bin(bop2, a2, b2)) = (
                                    self.insts[ti as usize].op.clone(),
                                    self.insts[fi as usize].op.clone(),
                                )
                                && bop1 == bop2
                                && matches!(bop1, Bin::And | Bin::Or)
                            {
                                let shared = if a1 == a2 {
                                    Some((a1, b1, b2))
                                } else if a1 == b2 {
                                    Some((a1, b1, a2))
                                } else if b1 == a2 {
                                    Some((b1, a1, b2))
                                } else if b1 == b2 {
                                    Some((b1, a1, a2))
                                } else {
                                    None
                                };
                                if let Some((k, o1, o2)) = shared {
                                    let s_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty,
                                        op: Op::Select(c, o1, o2),
                                    });
                                    uses.push(1);
                                    uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                    uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                    self.insts[i as usize].op = Op::Bin(bop1, k, V::Inst(s_id));
                                    new_body.push(s_id);
                                    new_body.push(i);
                                    round_changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// Arkenoz #1065 identified costly legacy zero guards in deferred shaders.
    /// When unpacking an integer channel, the conversion can only yield +0
    /// or a normal number. At zero, scaling by a positive normal constant
    /// already gives exactly +0. This proof is local to the two operands.
    fn fold_scaled_integer_guards(&mut self) {
        let mut replacements = None;
        for block in &self.blocks {
            for &id in &block.body {
                let Op::Select(V::Inst(test), zero, V::Inst(product)) = self.insts[id as usize].op
                else {
                    continue;
                };
                if self.f32_value(zero).map(f32::to_bits) != Some(0) {
                    continue;
                }
                let Op::Cmp(pred::OEQ, lhs, rhs) = self.insts[test as usize].op else {
                    continue;
                };
                let x = if rhs == zero {
                    lhs
                } else if lhs == zero {
                    rhs
                } else {
                    continue;
                };
                let V::Inst(convert) = x else { continue };
                if !matches!(
                    self.insts[convert as usize].op,
                    Op::Cast(Cast::UiToFp | Cast::SiToFp, _)
                ) {
                    continue;
                }
                let Op::Bin(Bin::Mul, a, b) = self.insts[product as usize].op else {
                    continue;
                };
                let scale = if a == x {
                    b
                } else if b == x {
                    a
                } else {
                    continue;
                };
                if self
                    .float_k(scale)
                    .is_some_and(|k| k > 0.0 && k.is_normal())
                {
                    let repl = replacements.get_or_insert_with(|| vec![None; self.insts.len()]);
                    repl[id as usize] = Some(V::Inst(product));
                }
            }
        }
        if let Some(repl) = replacements {
            self.rewrite_values(&repl);
        }
    }

    /// Contracts single-use `fmul` + `fadd`/`fsub` into
    /// `dx.op.tertiary.{f32,f16}(FMad)` ONLY for instructions outside
    /// [`Module::strict_fp_insts`], preserving 100% bit-exact `SV_Position`
    /// and `SV_Depth` invariance. Cross-block single-use `fmul`s are also
    /// contracted when the use is outside loops or one multiply factor is a
    /// constant (eliminating the producer without increasing loop VGPR pressure).
    /// Post-`retype_float_joins`, pre-`contract_non_strict_fmad` forward O(N)
    /// interval analysis for RDNA (`LARP_RDNA_FLOAT` bit 1): proves float values
    /// finite or non-zero finite with zero depth cutoff across deep arithmetic
    /// chains and converging loop Phis, collapsing `v_mul_legacy_f32` guards to
    /// plain `fmul` (unlocking `v_fma_f32`) or 1-compare half-guards.
    fn simplify_legacy_muls_rdna(&mut self) {
        #[derive(Clone, Copy, PartialEq)]
        enum Fiv {
            Bottom,
            /// Provably never NaN, bounded in `[lo, hi]`.
            Range(f64, f64),
            Top,
        }
        const MAX_BOUND: f64 = 1e35;
        const SLACK: f64 = 1e-5;
        const MIN_NONZERO: f64 = 1e-30;

        #[inline]
        fn clamp_fin(lo: f64, hi: f64) -> Fiv {
            if !lo.is_finite() || !hi.is_finite() || lo > hi || lo.abs().max(hi.abs()) > MAX_BOUND {
                Fiv::Top
            } else {
                Fiv::Range(lo, hi)
            }
        }
        #[inline]
        fn pad(lo: f64, hi: f64) -> Fiv {
            let lo = lo - lo.abs() * SLACK - 1e-37;
            let hi = hi + hi.abs() * SLACK + 1e-37;
            clamp_fin(lo, hi)
        }
        #[inline]
        fn is_fin(iv: Fiv) -> bool {
            matches!(iv, Fiv::Range(lo, hi) if lo.is_finite() && hi.is_finite())
        }
        #[inline]
        fn is_nz_fin(iv: Fiv) -> bool {
            matches!(iv, Fiv::Range(lo, hi) if lo.is_finite() && hi.is_finite() && (lo >= MIN_NONZERO || hi <= -MIN_NONZERO))
        }
        /// Never zero and never NaN, though it may be infinite.
        #[inline]
        fn is_nz(iv: Fiv) -> bool {
            matches!(iv, Fiv::Range(lo, hi) if lo >= MIN_NONZERO || hi <= -MIN_NONZERO)
        }
        #[inline]
        fn join(a: Fiv, b: Fiv) -> Fiv {
            match (a, b) {
                (Fiv::Bottom, x) | (x, Fiv::Bottom) => x,
                (Fiv::Top, _) | (_, Fiv::Top) => Fiv::Top,
                (Fiv::Range(l1, h1), Fiv::Range(l2, h2)) => Fiv::Range(l1.min(l2), h1.max(h2)),
            }
        }
        #[inline]
        fn contained(new: Fiv, old: Fiv) -> bool {
            match (new, old) {
                (_, Fiv::Top) | (Fiv::Bottom, _) => true,
                (Fiv::Range(nl, nh), Fiv::Range(ol, oh)) => nl >= ol && nh <= oh,
                _ => false,
            }
        }
        #[inline]
        fn add_iv(a: Fiv, b: Fiv) -> Fiv {
            match (a, b) {
                (Fiv::Range(l1, h1), Fiv::Range(l2, h2))
                    if l1.is_finite() && h1.is_finite() && l2.is_finite() && h2.is_finite() =>
                {
                    pad(l1 + l2, h1 + h2)
                }
                // Preserve half-bounded `[lo, +Inf]` when adding a finite value (e.g. `FMax(x, 0) + eps`).
                (Fiv::Range(l1, h1), Fiv::Range(l2, h2))
                    if l1.is_finite() && h1 == f64::INFINITY && l2.is_finite() && h2.is_finite() =>
                {
                    let lo = (l1 + l2) - (l1 + l2).abs() * SLACK - 1e-37;
                    if lo.is_finite() && lo.abs() <= MAX_BOUND {
                        Fiv::Range(lo, f64::INFINITY)
                    } else {
                        Fiv::Top
                    }
                }
                (Fiv::Range(l1, h1), Fiv::Range(l2, h2))
                    if l2.is_finite() && h2 == f64::INFINITY && l1.is_finite() && h1.is_finite() =>
                {
                    let lo = (l1 + l2) - (l1 + l2).abs() * SLACK - 1e-37;
                    if lo.is_finite() && lo.abs() <= MAX_BOUND {
                        Fiv::Range(lo, f64::INFINITY)
                    } else {
                        Fiv::Top
                    }
                }
                _ => Fiv::Top,
            }
        }
        #[inline]
        fn mul_iv_pair(a: Fiv, b: Fiv, same: bool) -> Fiv {
            if same {
                return match a {
                    Fiv::Range(lo, hi) if lo.is_finite() && hi.is_finite() => {
                        let m0 = lo * lo;
                        let m1 = hi * hi;
                        let min_sq = if lo <= 0.0 && hi >= 0.0 { 0.0 } else { m0.min(m1) };
                        pad(min_sq, m0.max(m1))
                    }
                    _ => Fiv::Top,
                };
            }
            mul_iv(a, b)
        }
        #[inline]
        fn mul_iv(a: Fiv, b: Fiv) -> Fiv {
            match (a, b) {
                (Fiv::Range(l1, h1), Fiv::Range(l2, h2)) if l1.is_finite() && h1.is_finite() && l2.is_finite() && h2.is_finite() => {
                    let p0 = l1 * l2;
                    let p1 = l1 * h2;
                    let p2 = h1 * l2;
                    let p3 = h1 * h2;
                    pad(p0.min(p1).min(p2.min(p3)), p0.max(p1).max(p2.max(p3)))
                }
                // `positive_finite * [-Inf, h2_finite]` (e.g. `p * log2(x)` for `x >= 0`)
                // -> `[-Inf, max(l1 * h2, h1 * h2)]`, which `exp2` maps to a finite `[0, 2^hi]`.
                (Fiv::Range(l1, h1), Fiv::Range(l2, h2))
                    if l1.is_finite() && h1.is_finite() && l1 >= MIN_NONZERO && l2 == f64::NEG_INFINITY && h2.is_finite() =>
                {
                    let hi = (l1 * h2).max(h1 * h2);
                    if hi.is_finite() && hi.abs() <= MAX_BOUND {
                        Fiv::Range(f64::NEG_INFINITY, hi + hi.abs() * SLACK)
                    } else {
                        Fiv::Top
                    }
                }
                (Fiv::Range(l1, h1), Fiv::Range(l2, h2))
                    if l2.is_finite() && h2.is_finite() && l2 >= MIN_NONZERO && l1 == f64::NEG_INFINITY && h1.is_finite() =>
                {
                    let hi = (l2 * h1).max(h2 * h1);
                    if hi.is_finite() && hi.abs() <= MAX_BOUND {
                        Fiv::Range(f64::NEG_INFINITY, hi + hi.abs() * SLACK)
                    } else {
                        Fiv::Top
                    }
                }
                _ => Fiv::Top,
            }
        }

        let rpo = self.dominator_tree().order;
        if rpo.is_empty() {
            return;
        }
        let n_insts = self.insts.len();
        let mut ivs = vec![Fiv::Bottom; n_insts];

        let val_iv = |m: &Module, ivs: &[Fiv], v: V| -> Fiv {
            match v {
                V::Const(_) => match m.float_k(v) {
                    Some(k) if k.is_finite() => {
                        let k = f64::from(k);
                        Fiv::Range(k, k)
                    }
                    _ => Fiv::Top,
                },
                V::Inst(id) => ivs[id as usize],
                _ => Fiv::Top,
            }
        };

        let eval_inst = |m: &Module, ivs: &[Fiv], id: u32| -> Fiv {
            let inst = &m.insts[id as usize];
            if m.types[inst.ty.0 as usize] != TypeDef::Float {
                return Fiv::Top;
            }
            match &inst.op {
                Op::Cast(Cast::UiToFp, _) => Fiv::Range(0.0, 4_294_967_296.0),
                Op::Cast(Cast::SiToFp, _) => Fiv::Range(-2_147_483_648.0, 2_147_483_648.0),
                Op::Cast(Cast::Bitcast, inner) => {
                    let int_as_f32_iv = |v: V| -> Fiv {
                        if let Some((32, bits)) = m.int_k(v) {
                            let f = f64::from(f32::from_bits(bits as u32));
                            return clamp_fin(f, f);
                        }
                        if let V::Inst(k) = v
                            && let Op::Cast(Cast::Bitcast, f) = m.insts[k as usize].op
                            && m.types[m.type_of(f).0 as usize] == TypeDef::Float
                        {
                            return val_iv(m, ivs, f);
                        }
                        Fiv::Top
                    };
                    let V::Inst(j) = *inner else {
                        return int_as_f32_iv(*inner);
                    };
                    match &m.insts[j as usize].op {
                        Op::Cast(Cast::Bitcast, f) if m.types[m.type_of(*f).0 as usize] == TypeDef::Float => {
                            val_iv(m, ivs, *f)
                        }
                        Op::Select(_, t, f) => {
                            let a = int_as_f32_iv(*t);
                            let b = int_as_f32_iv(*f);
                            if matches!(a, Fiv::Bottom) || matches!(b, Fiv::Bottom) {
                                Fiv::Top
                            } else {
                                join(a, b)
                            }
                        }
                        Op::Bin(Bin::Xor, a, b) => {
                            let other = if m.int_k(*a) == Some((32, 0x8000_0000)) {
                                Some(*b)
                            } else if m.int_k(*b) == Some((32, 0x8000_0000)) {
                                Some(*a)
                            } else {
                                None
                            };
                            if let Some(o) = other {
                                return match int_as_f32_iv(o) {
                                    Fiv::Range(lo, hi) if lo.is_finite() && hi.is_finite() => Fiv::Range(-hi, -lo),
                                    _ => Fiv::Top,
                                };
                            }
                            Fiv::Top
                        }
                        Op::Bin(Bin::And, a, b) => {
                            if let Some((32, mask_u64)) = m.int_k(*a).or_else(|| m.int_k(*b)) {
                                let mask = mask_u64 as u32;
                                // If any exponent bit is forced to 0, bitcast cannot be Inf/NaN!
                                if (mask & 0x7F80_0000) != 0x7F80_0000 {
                                    let max_f = f64::from(f32::from_bits(mask & 0x7FFF_FFFF));
                                    if max_f.is_finite() && max_f <= MAX_BOUND {
                                        let lo = if (mask & 0x8000_0000) != 0 { -max_f } else { 0.0 };
                                        return Fiv::Range(lo, max_f);
                                    }
                                }
                                // `fabs` via `and(bitcast(f), 0x7FFF_FFFF)`.
                                if mask == 0x7FFF_FFFF {
                                    let other = if m.int_k(*a).is_some() { *b } else { *a };
                                    return match int_as_f32_iv(other) {
                                        Fiv::Range(lo, hi) if lo.is_finite() && hi.is_finite() => {
                                            if lo >= 0.0 {
                                                Fiv::Range(lo, hi)
                                            } else if hi <= 0.0 {
                                                Fiv::Range(-hi, -lo)
                                            } else {
                                                Fiv::Range(0.0, (-lo).max(hi))
                                            }
                                        }
                                        _ => Fiv::Top,
                                    };
                                }
                            }
                            Fiv::Top
                        }
                        _ => Fiv::Top,
                    }
                }
                Op::Bin(Bin::Add, a, b) => add_iv(val_iv(m, ivs, *a), val_iv(m, ivs, *b)),
                Op::Bin(Bin::Sub, a, b) => match (val_iv(m, ivs, *a), val_iv(m, ivs, *b)) {
                    (Fiv::Range(l1, h1), Fiv::Range(l2, h2)) if l1.is_finite() && h1.is_finite() && l2.is_finite() && h2.is_finite() => {
                        pad(l1 - h2, h1 - l2)
                    }
                    (Fiv::Range(l1, h1), Fiv::Range(l2, h2))
                        if l1.is_finite() && h1 == f64::INFINITY && l2.is_finite() && h2.is_finite() =>
                    {
                        let lo = (l1 - h2) - (l1 - h2).abs() * SLACK - 1e-37;
                        if lo.is_finite() && lo.abs() <= MAX_BOUND {
                            Fiv::Range(lo, f64::INFINITY)
                        } else {
                            Fiv::Top
                        }
                    }
                    _ => Fiv::Top,
                },
                Op::Bin(Bin::Mul, a, b) => mul_iv_pair(val_iv(m, ivs, *a), val_iv(m, ivs, *b), a == b),
                Op::Bin(Bin::SDiv, a, b) => match (val_iv(m, ivs, *a), val_iv(m, ivs, *b)) {
                    (Fiv::Range(l1, h1), Fiv::Range(l2, h2))
                        if l1.is_finite() && h1.is_finite() && (l2 >= MIN_NONZERO || h2 <= -MIN_NONZERO) =>
                    {
                        let q0 = l1 / l2;
                        let q1 = if h2.is_finite() { l1 / h2 } else { 0.0 };
                        let q2 = h1 / l2;
                        let q3 = if h2.is_finite() { h1 / h2 } else { 0.0 };
                        let (lo_q, hi_q) = if l2.is_finite() {
                            (q0.min(q1).min(q2.min(q3)), q0.max(q1).max(q2.max(q3)))
                        } else {
                            let a0 = l1 / h2;
                            let a1 = h1 / h2;
                            (a0.min(a1).min(0.0), a0.max(a1).max(0.0))
                        };
                        pad(lo_q, hi_q)
                    }
                    _ => Fiv::Top,
                },
                Op::Select(_, t, f) => {
                    let a = val_iv(m, ivs, *t);
                    let b = val_iv(m, ivs, *f);
                    if matches!(a, Fiv::Bottom) || matches!(b, Fiv::Bottom) {
                        Fiv::Top
                    } else {
                        join(a, b)
                    }
                }
                Op::Extract(agg, _) => {
                    if m.is_sample_cmp_call(*agg) {
                        Fiv::Range(0.0, 1.0)
                    } else {
                        Fiv::Top
                    }
                }
                Op::Call(func, args) => {
                    let fname = m.funcs[*func as usize].name.as_str();
                    let Some(op_code) = args.first().and_then(|&v| m.int_value(v)) else {
                        return Fiv::Top;
                    };
                    match (fname, op_code, &args[1..]) {
                        ("dx.op.unary.f32", 7, [_]) => Fiv::Range(0.0, 1.0), // Saturate
                        ("dx.op.unary.f32", 6, [x]) => match val_iv(m, ivs, *x) {
                            Fiv::Range(lo, hi) if lo.is_finite() && hi.is_finite() => {
                                if lo >= 0.0 {
                                    Fiv::Range(lo, hi)
                                } else if hi <= 0.0 {
                                    Fiv::Range(-hi, -lo)
                                } else {
                                    Fiv::Range(0.0, (-lo).max(hi))
                                }
                            }
                            _ => Fiv::Top,
                        },
                        ("dx.op.unary.f32", 12 | 13, [x]) => {
                            if is_fin(val_iv(m, ivs, *x)) { Fiv::Range(-1.0, 1.0) } else { Fiv::Top }
                        }
                        ("dx.op.unary.f32", 22, [x]) => {
                            if is_fin(val_iv(m, ivs, *x)) { Fiv::Range(0.0, 1.0) } else { Fiv::Top }
                        }
                        ("dx.op.unary.f32", 26..=29, [x]) => match val_iv(m, ivs, *x) {
                            Fiv::Range(lo, hi) if lo.is_finite() && hi.is_finite() => clamp_fin(lo - 1.0, hi + 1.0),
                            _ => Fiv::Top,
                        },
                        ("dx.op.unary.f32", 24, [x]) => match val_iv(m, ivs, *x) {
                            Fiv::Range(lo, hi) if lo >= 0.0 && hi.is_finite() => {
                                pad(lo.sqrt(), hi.sqrt())
                            }
                            _ => Fiv::Top,
                        },
                        ("dx.op.unary.f32", 25, [x]) => match val_iv(m, ivs, *x) {
                            Fiv::Range(lo, hi) if lo >= MIN_NONZERO => {
                                let lo_r = if hi.is_finite() { 1.0 / hi.sqrt() } else { 0.0 };
                                pad(lo_r, 1.0 / lo.sqrt())
                            }
                            _ => Fiv::Top,
                        },
                        ("dx.op.unary.f32", 23, [x]) => match val_iv(m, ivs, *x) {
                            Fiv::Range(lo, hi) if lo >= 0.0 && hi.is_finite() => {
                                let hi_log = if hi > 0.0 {
                                    if hi <= 1.0 { hi.log2().min(0.0) } else { hi.log2() + SLACK }
                                } else {
                                    f64::NEG_INFINITY
                                };
                                let lo_log = if lo >= MIN_NONZERO { lo.log2() - SLACK } else { f64::NEG_INFINITY };
                                Fiv::Range(lo_log, hi_log)
                            }
                            _ => Fiv::Top,
                        },
                        ("dx.op.unary.f32", 21, [x]) => match val_iv(m, ivs, *x) {
                            Fiv::Range(lo, hi) if hi <= 116.0 => {
                                let lo_e = if lo.is_finite() { (lo - SLACK).exp2().max(0.0) } else { 0.0 };
                                let hi_e = if hi.is_finite() { (hi + SLACK).exp2() } else { 0.0 };
                                clamp_fin(lo_e, hi_e)
                            }
                            _ => Fiv::Top,
                        },
                        // DXIL FMax (35) = maxNum: even if one operand is NaN/Top, a known non-NaN
                        // operand establishes a sound lower bound!
                        ("dx.op.binary.f32", 35, [a, b]) => match (val_iv(m, ivs, *a), val_iv(m, ivs, *b)) {
                            (Fiv::Range(l1, h1), Fiv::Range(l2, h2)) => Fiv::Range(l1.max(l2), h1.max(h2)),
                            (Fiv::Range(l1, _), _) => Fiv::Range(l1, f64::INFINITY),
                            (_, Fiv::Range(l2, _)) => Fiv::Range(l2, f64::INFINITY),
                            _ => Fiv::Top,
                        },
                        // DXIL FMin (36) = minNum: a known non-NaN operand establishes a sound upper bound!
                        ("dx.op.binary.f32", 36, [a, b]) => match (val_iv(m, ivs, *a), val_iv(m, ivs, *b)) {
                            (Fiv::Range(l1, h1), Fiv::Range(l2, h2)) => Fiv::Range(l1.min(l2), h1.min(h2)),
                            (Fiv::Range(_, h1), _) => Fiv::Range(f64::NEG_INFINITY, h1),
                            (_, Fiv::Range(_, h2)) => Fiv::Range(f64::NEG_INFINITY, h2),
                            _ => Fiv::Top,
                        },
                        ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                            let prod = mul_iv_pair(val_iv(m, ivs, *a), val_iv(m, ivs, *b), a == b);
                            add_iv(prod, val_iv(m, ivs, *c))
                        }
                        ("dx.op.dot2.f32", 54, [a0, a1, b0, b1]) => {
                            match (mul_iv(val_iv(m, ivs, *a0), val_iv(m, ivs, *b0)), mul_iv(val_iv(m, ivs, *a1), val_iv(m, ivs, *b1))) {
                                (Fiv::Range(l0, h0), Fiv::Range(l1, h1)) if l0.is_finite() && h0.is_finite() && l1.is_finite() && h1.is_finite() => {
                                    pad(l0 + l1, h0 + h1)
                                }
                                _ => Fiv::Top,
                            }
                        }
                        ("dx.op.dot3.f32", 55, [a0, a1, a2, b0, b1, b2]) => {
                            match (
                                mul_iv(val_iv(m, ivs, *a0), val_iv(m, ivs, *b0)),
                                mul_iv(val_iv(m, ivs, *a1), val_iv(m, ivs, *b1)),
                                mul_iv(val_iv(m, ivs, *a2), val_iv(m, ivs, *b2)),
                            ) {
                                (Fiv::Range(l0, h0), Fiv::Range(l1, h1), Fiv::Range(l2, h2))
                                    if l0.is_finite() && h0.is_finite() && l1.is_finite() && h1.is_finite() && l2.is_finite() && h2.is_finite() =>
                                {
                                    pad(l0 + l1 + l2, h0 + h1 + h2)
                                }
                                _ => Fiv::Top,
                            }
                        }
                        ("dx.op.dot4.f32", 56, [a0, a1, a2, a3, b0, b1, b2, b3]) => {
                            match (
                                mul_iv(val_iv(m, ivs, *a0), val_iv(m, ivs, *b0)),
                                mul_iv(val_iv(m, ivs, *a1), val_iv(m, ivs, *b1)),
                                mul_iv(val_iv(m, ivs, *a2), val_iv(m, ivs, *b2)),
                                mul_iv(val_iv(m, ivs, *a3), val_iv(m, ivs, *b3)),
                            ) {
                                (Fiv::Range(l0, h0), Fiv::Range(l1, h1), Fiv::Range(l2, h2), Fiv::Range(l3, h3))
                                    if l0.is_finite() && h0.is_finite() && l1.is_finite() && h1.is_finite()
                                        && l2.is_finite() && h2.is_finite() && l3.is_finite() && h3.is_finite() =>
                                {
                                    pad(l0 + l1 + l2 + l3, h0 + h1 + h2 + h3)
                                }
                                _ => Fiv::Top,
                            }
                        }
                        _ => Fiv::Top,
                    }
                }
                _ => Fiv::Top,
            }
        };

        // 1. Forward abstract interpretation over RPO (2 warm passes + sound widening to fixpoint).
        for pass in 0..6u32 {
            let mut phi_grew = false;
            for &b in &rpo {
                let blk = &self.blocks[b];
                for &p in &blk.phis {
                    let old = ivs[p as usize];
                    let next = if self.types[self.insts[p as usize].ty.0 as usize] != TypeDef::Float {
                        Fiv::Top
                    } else if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        let mut acc = Fiv::Bottom;
                        for &(v, _) in incoming {
                            acc = join(acc, val_iv(self, &ivs, v));
                        }
                        if matches!(acc, Fiv::Bottom) { Fiv::Top } else { acc }
                    } else {
                        Fiv::Top
                    };
                    if pass >= 2 && !contained(next, old) {
                        // Any Phi still growing on pass 2+ is widened to Top for soundness.
                        ivs[p as usize] = Fiv::Top;
                        phi_grew = true;
                    } else if next != old {
                        ivs[p as usize] = next;
                        if pass >= 2 {
                            phi_grew = true;
                        }
                    }
                }
                for &id in &blk.body {
                    ivs[id as usize] = eval_inst(self, &ivs, id);
                }
            }
            if pass >= 2 && !phi_grew {
                break;
            }
        }
        // Final soundness check: any remaining Phi still not at fixpoint becomes Top.
        let mut forced_top = false;
        for &b in &rpo {
            for &p in &self.blocks[b].phis {
                if let Op::Phi(incoming) = &self.insts[p as usize].op {
                    let mut acc = Fiv::Bottom;
                    for &(v, _) in incoming {
                        acc = join(acc, val_iv(self, &ivs, v));
                    }
                    if !contained(acc, ivs[p as usize]) {
                        ivs[p as usize] = Fiv::Top;
                        forced_top = true;
                    }
                }
            }
        }
        if forced_top {
            for &b in &rpo {
                for &id in &self.blocks[b].body {
                    ivs[id as usize] = eval_inst(self, &ivs, id);
                }
            }
        }

        // 1b. Backward sign-of-zero observer analysis (GitHub #13):
        // Console `v_mul_legacy_f32(+0.0, -0.5)` returns `+0.0` (`0x00000000`),
        // whereas bare IEEE `fmul(+0.0, -0.5)` returns `-0.0` (`0x80000000`).
        // Downstream `rcp(-0.0)` produces `-Inf` instead of `+Inf`, inverting
        // `saturate` masks (e.g. solid white vehicle tires in v17.4).
        // Track instructions whose `-0.0` vs `+0.0` sign bit can be observed
        // (~2% of guarded muls); those emit 1-cycle `precise FMad(a, b, +0.0)`
        // instead of bare `fmul`, keeping the other ~98% as plain fusible `fmul`.
        let mut sz_obs = vec![false; n_insts];
        let mark_sz = |v: V, sz: &mut [bool], grew: &mut bool| {
            if let V::Inst(idx) = v
                && !sz[idx as usize]
            {
                sz[idx as usize] = true;
                *grew = true;
            }
        };
        for _ in 0..3u32 {
            let mut grew = false;
            for &b in rpo.iter().rev() {
                let blk = &self.blocks[b];
                for &id in blk.body.iter().rev() {
                    let obs_out = sz_obs[id as usize];
                    let inst = &self.insts[id as usize];
                    let ty_is_fp = matches!(
                        self.types[inst.ty.0 as usize],
                        TypeDef::Float | TypeDef::Half
                    );
                    match &inst.op {
                        // Division denominator directly observes sign of zero (`1 / +-0 = +-Inf`);
                        // numerator propagates sign of zero if quotient is observed.
                        Op::Bin(Bin::SDiv, a, b) if ty_is_fp => {
                            mark_sz(*b, &mut sz_obs, &mut grew);
                            if obs_out {
                                mark_sz(*a, &mut sz_obs, &mut grew);
                            }
                        }
                        // Bitcast from float to int directly exposes sign bit 31.
                        Op::Cast(Cast::Bitcast, x)
                            if matches!(
                                self.types[self.type_of(*x).0 as usize],
                                TypeDef::Float | TypeDef::Half
                            ) =>
                        {
                            mark_sz(*x, &mut sz_obs, &mut grew);
                        }
                        Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) if ty_is_fp && obs_out => {
                            mark_sz(*a, &mut sz_obs, &mut grew);
                            mark_sz(*b, &mut sz_obs, &mut grew);
                        }
                        Op::Select(_, t, f) if ty_is_fp && obs_out => {
                            mark_sz(*t, &mut sz_obs, &mut grew);
                            mark_sz(*f, &mut sz_obs, &mut grew);
                        }
                        Op::Cast(Cast::FpTrunc | Cast::FpExt, x) if obs_out => {
                            mark_sz(*x, &mut sz_obs, &mut grew);
                        }
                        Op::Call(func, args) => {
                            let fname = self
                                .funcs
                                .get(*func as usize)
                                .map(|f| f.name.as_str())
                                .unwrap_or("");
                            let code = args.first().and_then(|&v| self.int_value(v));
                            match (fname, code) {
                                // `Rsqrt(+-0.0) = +-Inf` directly observes sign of zero.
                                ("dx.op.unary.f32" | "dx.op.unary.f16", Some(25)) => {
                                    if let Some(&x) = args.get(1) {
                                        mark_sz(x, &mut sz_obs, &mut grew);
                                    }
                                }
                                // `FAbs(6)` and `Saturate(7)` clear `-0.0` to `+0.0`.
                                ("dx.op.unary.f32" | "dx.op.unary.f16", Some(6 | 7)) => {}
                                // Pure float math ops propagate only when their output is observed.
                                (
                                    "dx.op.unary.f32"
                                    | "dx.op.unary.f16"
                                    | "dx.op.binary.f32"
                                    | "dx.op.binary.f16"
                                    | "dx.op.dot2.f32"
                                    | "dx.op.dot3.f32"
                                    | "dx.op.dot4.f32",
                                    _,
                                ) => {
                                    if obs_out {
                                        for &arg in args.iter().skip(1) {
                                            mark_sz(arg, &mut sz_obs, &mut grew);
                                        }
                                    }
                                }
                                ("dx.op.tertiary.f32" | "dx.op.tertiary.f16", Some(46)) => {
                                    if obs_out && args.len() >= 4 {
                                        // `FMad(a, b, +0.0)` canonicalizes `-0.0` to `+0.0`.
                                        let adds_pos_zero = self
                                            .f32_value(args[3])
                                            .is_some_and(|k| k.to_bits() == 0);
                                        if !adds_pos_zero {
                                            mark_sz(args[1], &mut sz_obs, &mut grew);
                                            mark_sz(args[2], &mut sz_obs, &mut grew);
                                            mark_sz(args[3], &mut sz_obs, &mut grew);
                                        }
                                    }
                                }
                                // Side-effecting UAV/raw/typed stores may expose raw sign bits.
                                (n, _)
                                    if n.starts_with("dx.op.bufferStore")
                                        || n.starts_with("dx.op.rawBufferStore")
                                        || n.starts_with("dx.op.textureStore") =>
                                {
                                    for &arg in args.iter().skip(1) {
                                        if matches!(
                                            self.types[self.type_of(arg).0 as usize],
                                            TypeDef::Float | TypeDef::Half
                                        ) {
                                            mark_sz(arg, &mut sz_obs, &mut grew);
                                        }
                                    }
                                }
                                // `waveReadLane*` / `quadOp` / `deriv*` propagate when observed.
                                _ if obs_out => {
                                    for &arg in args.iter().skip(1) {
                                        if matches!(
                                            self.types[self.type_of(arg).0 as usize],
                                            TypeDef::Float | TypeDef::Half
                                        ) {
                                            mark_sz(arg, &mut sz_obs, &mut grew);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
                for &p in &blk.phis {
                    if sz_obs[p as usize]
                        && let Op::Phi(incoming) = &self.insts[p as usize].op
                    {
                        for &(v, _) in incoming {
                            mark_sz(v, &mut sz_obs, &mut grew);
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }

        // 2. Rewrite provably safe `legacy_mul` selects to plain `fmul`,
        // `precise FMad(a, b, +0.0)` (when sign of zero is observed), or 1-compare half-guards.
        let eq_zero_operand = |m: &Module, cond: V| -> Option<V> {
            let V::Inst(ci) = cond else { return None };
            let Op::Cmp(pred::OEQ, x, y) = m.insts[ci as usize].op else { return None };
            if m.float_k(y).is_some_and(|k| k == 0.0) {
                Some(x)
            } else if m.float_k(x).is_some_and(|k| k == 0.0) {
                Some(y)
            } else {
                None
            }
        };

        let mut to_fmad: Vec<(u32, V, V)> = Vec::new();
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut any_repl = false;
        for &b in &rpo {
            for &id in &self.blocks[b].body {
                let Op::Select(cond, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.f32_value(t).map(f32::to_bits) != Some(0) {
                    continue;
                }
                let V::Inst(fi) = f else { continue };
                let Op::Bin(Bin::Mul, ma, mb) = self.insts[fi as usize].op else {
                    continue;
                };
                if self.types[self.insts[fi as usize].ty.0 as usize] != TypeDef::Float {
                    continue;
                }
                let iva = val_iv(self, &ivs, ma);
                let ivb = val_iv(self, &ivs, mb);
                let eliminate = is_nz_fin(iva) || is_nz_fin(ivb) || (is_fin(iva) && is_fin(ivb));
                let need_pos_zero = sz_obs[id as usize] && !(is_nz(iva) && is_nz(ivb));

                if let Some(z_arg) = eq_zero_operand(self, cond)
                    && (z_arg == ma || z_arg == mb)
                {
                    if eliminate {
                        if need_pos_zero {
                            to_fmad.push((id, ma, mb));
                        } else {
                            repl[id as usize] = Some(f);
                            any_repl = true;
                        }
                    }
                } else if let V::Inst(oi) = cond
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                    && let (Some(z1), Some(z2)) = (eq_zero_operand(self, c1), eq_zero_operand(self, c2))
                    && ((z1 == ma && z2 == mb) || (z1 == mb && z2 == ma))
                {
                    if eliminate {
                        if need_pos_zero {
                            to_fmad.push((id, ma, mb));
                        } else {
                            repl[id as usize] = Some(f);
                            any_repl = true;
                        }
                    } else {
                        let (c_ma, c_mb) = if z1 == ma { (c1, c2) } else { (c2, c1) };
                        if is_nz(iva) {
                            // `ma == 0` never holds: only `mb == 0` is left to ask
                            // (`Inf * 0`), bit-exact even for `-0.0`.
                            self.insts[id as usize].op = Op::Select(c_mb, t, f);
                        } else if is_nz(ivb) {
                            self.insts[id as usize].op = Op::Select(c_ma, t, f);
                        } else if !sz_obs[id as usize] && is_fin(iva) {
                            // `ma` is finite -> `mb == 0` can never produce NaN; only guard `ma == 0`.
                            self.insts[id as usize].op = Op::Select(c_ma, t, f);
                        } else if !sz_obs[id as usize] && is_fin(ivb) {
                            self.insts[id as usize].op = Op::Select(c_mb, t, f);
                        }
                    }
                }
            }
        }
        if !to_fmad.is_empty() {
            let (fmad, k46) = self.fmad_f32();
            let zero = self.f32(0);
            for (id, ma, mb) in to_fmad {
                self.insts[id as usize].op = Op::Call(fmad, vec![k46, ma, mb, zero]);
                self.mark_precise(V::Inst(id));
            }
        }
        if any_repl {
            self.rewrite_values(&repl);
        }
    }

    /// `i` as a `v_mul_legacy_f32` still guarded by compares with zero:
    /// `select(a == 0 || b == 0, 0, a * b)`, or with one of the two compares.
    fn guarded_legacy_mul(&self, i: u32) -> Option<LegacyMul> {
        let Op::Select(cond, zero, V::Inst(product)) = self.insts[i as usize].op else {
            return None;
        };
        let Op::Bin(Bin::Mul, a, b) = self.insts[product as usize].op else {
            return None;
        };
        if self.types[self.insts[i as usize].ty.0 as usize] != TypeDef::Float
            || self.f32_value(zero).map(f32::to_bits) != Some(0)
        {
            return None;
        }
        let zero_test = |c: V| match self.op_of(c) {
            Some(&Op::Cmp(pred::OEQ, x, k)) if self.float_k(k) == Some(0.0) => Some(x),
            Some(&Op::Cmp(pred::OEQ, k, x)) if self.float_k(k) == Some(0.0) => Some(x),
            _ => None,
        };
        let mul = |only| LegacyMul { id: i, product, cond, a, b, only };
        if let Some(x) = zero_test(cond) {
            return (x == a || x == b).then(|| mul(Some(x)));
        }
        let Some(&Op::Bin(Bin::Or, c1, c2)) = self.op_of(cond) else {
            return None;
        };
        let asked = (zero_test(c1)?, zero_test(c2)?);
        (asked == (a, b) || asked == (b, a)).then(|| mul(None))
    }

    /// Whether `v` is a sum of squares, at worst `+0.0`: `rsqrt` of one is only
    /// infinite where every term is zero (a zero vector being normalised).
    fn is_sum_of_squares(&self, v: V, depth: u32) -> bool {
        if self.f32_value(v).is_some_and(|k| k.is_finite() && k >= 0.0) {
            return true;
        }
        let V::Inst(i) = v else { return false };
        if depth == 0 {
            return false;
        }
        if let Some(m) = self.guarded_legacy_mul(i) {
            return m.a == m.b;
        }
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Mul, a, b) => a == b,
            Op::Bin(Bin::Add, a, b) => {
                self.is_sum_of_squares(*a, depth - 1) && self.is_sum_of_squares(*b, depth - 1)
            }
            Op::Call(f, args) => {
                let Some(func) = self.funcs.get(*f as usize) else {
                    return false;
                };
                let code = args.first().and_then(|&k| self.int_value(k));
                match (func.name.as_str(), code) {
                    ("dx.op.tertiary.f32", Some(46)) => {
                        args[1] == args[2] && self.is_sum_of_squares(args[3], depth - 1)
                    }
                    ("dx.op.dot2.f32", Some(54)) => args[1..3] == args[3..5],
                    ("dx.op.dot3.f32", Some(55)) => args[1..4] == args[4..7],
                    ("dx.op.dot4.f32", Some(56)) => args[1..5] == args[5..9],
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Per product of [`Module::guarded_legacy_mul`]: a factor comes from an
    /// operation that is often infinite or NaN, so the guard stays inline. Two
    /// such operations are not counted, as they seldom are: `rsqrt` of a sum of
    /// squares, and a quotient of wave-uniform values (non-finite for the whole
    /// wave or for no lane). Either way only time is at stake: the slow side of
    /// the split computes the guarded code.
    fn often_non_finite_products(&self) -> Vec<bool> {
        let uni = self.wave_uniform_set();
        let is_u = |v: V| match v {
            V::Inst(i) => uni[i as usize],
            _ => true,
        };
        let seldom = |i: u32| match &self.insts[i as usize].op {
            Op::Bin(Bin::SDiv, a, b) => is_u(*a) && is_u(*b),
            Op::Call(f, args) => {
                self.funcs.get(*f as usize).is_some_and(|func| func.name == "dx.op.unary.f32")
                    && args.first().and_then(|&k| self.int_value(k)) == Some(25)
                    && args.get(1).is_some_and(|&x| self.is_sum_of_squares(x, 8))
            }
            _ => false,
        };
        let mut often = vec![false; self.insts.len()];
        for &i in self.blocks.iter().flat_map(|blk| &blk.body) {
            if let Op::Bin(Bin::Mul, a, b) = self.insts[i as usize].op
                && self.types[self.insts[i as usize].ty.0 as usize] == TypeDef::Float
            {
                often[i as usize] = self.may_be_non_finite_but(a, 2, &seldom)
                    || self.may_be_non_finite_but(b, 2, &seldom);
            }
        }
        often
    }

    /// The `f32` operands of `op` whose NaN makes its result NaN, whatever the
    /// others are.
    fn nan_operands<'a>(&self, op: &'a Op) -> &'a [V] {
        match op {
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.tertiary.f32"
                    && args.first().and_then(|&k| self.int_value(k)) == Some(46) =>
            {
                &args[1..]
            }
            // `Exp` and `Log`.
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && matches!(args.first().and_then(|&k| self.int_value(k)), Some(21 | 23)) =>
            {
                &args[1..]
            }
            _ => &[],
        }
    }

    /// The next run of guarded products in `body[from..]` of block `b`, and where
    /// it ends: before the first instruction that reads the run and cannot be
    /// computed twice (a store, a sample, a derivative).
    fn next_legacy_run(&self, b: usize, from: usize, guard_stays: &[bool]) -> Option<(usize, LegacyRun)> {
        let body = &self.blocks[b].body;
        let mut run = LegacyRun::default();
        for (pos, &i) in body.iter().enumerate().skip(from) {
            if let Some(m) = self.guarded_legacy_mul(i)
                && !guard_stays[m.product as usize]
            {
                if run.products.len() == LegacyRun::MOST {
                    return Some((pos, run));
                }
                run.products.push(m);
                run.add(i);
                continue;
            }
            let op = &self.insts[i as usize].op;
            let mut reads = false;
            for_each_operand(op, |v| reads |= matches!(v, V::Inst(x) if run.members.contains(&x)));
            if !reads {
                continue;
            }
            let repeatable = matches!(op, Op::Select(..)) || self.propagates_demand(op);
            if repeatable && run.cone.len() < LegacyRun::MOST_CODE {
                run.add(i);
                continue;
            }
            if run.products.len() >= LegacyRun::LEAST {
                return Some((pos, run));
            }
            run = LegacyRun::default();
        }
        (run.products.len() >= LegacyRun::LEAST).then_some((body.len(), run))
    }

    /// The values of `run` to ask about: a NaN in any of its products makes one of
    /// them NaN. `None` when the asking costs more than the guards.
    fn nan_checks(&self, run: &LegacyRun) -> Option<Vec<u32>> {
        let products: HashSet<u32> = run.products.iter().map(|m| m.id).collect();
        let factors: FxHashMap<u32, [V; 2]> = run.products.iter().map(|m| (m.id, [m.a, m.b])).collect();
        let mut may: HashSet<u32> = HashSet::new();
        let mut seen_later: HashSet<u32> = HashSet::new();
        for &i in &run.cone {
            let inst = &self.insts[i as usize];
            let pair;
            let through: &[V] = if let Some(f) = factors.get(&i) {
                f
            } else if let Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, x, y) = inst.op
                && self.types[inst.ty.0 as usize] == TypeDef::Float
            {
                pair = [x, y];
                &pair
            } else {
                self.nan_operands(&inst.op)
            };
            let mut reached = products.contains(&i);
            for &v in through {
                if let V::Inst(x) = v
                    && may.contains(&x)
                {
                    seen_later.insert(x);
                    reached = true;
                }
            }
            if reached {
                may.insert(i);
            }
        }
        let checks: Vec<u32> = run
            .cone
            .iter()
            .copied()
            .filter(|i| may.contains(i) && !seen_later.contains(i))
            .collect();
        // In instructions: a compare takes two values and joins the others; the
        // branch is about four.
        let saved: usize = run.products.iter().map(|m| if m.only.is_some() { 2 } else { 3 }).sum();
        let cost = 2 * checks.len().div_ceil(2) + 4;
        (2 * saved >= 3 * cost).then_some(checks)
    }

    /// `dx.op.tertiary.f32` and its opcode for `FMad`.
    fn fmad_f32(&mut self) -> (u32, V) {
        let (f32t, i32t) = (self.float(), self.int(32));
        let sig = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let V::Func(f) = self.function("dx.op.tertiary.f32", sig, Some(Attr::ReadNone), false) else {
            unreachable!()
        };
        (f, self.i32(46))
    }

    /// RDNA: runs of guarded `v_mul_legacy_f32` as single multiplies, with the
    /// guarded code kept behind one branch for the lanes that need it.
    ///
    /// The guards only matter where `0 * Inf` or `0 * NaN` would be NaN, so a run
    /// is computed as `FMad(a, b, +0.0)` (the `+0.0` turns the `-0.0` of `-3 * 0`
    /// into the `+0.0` the console gives), and a lane in which any product came out
    /// NaN computes the run again as it was. A NaN is looked for before anything
    /// can swallow it (`FMax`, `Saturate`, a compare, a select): what is asked about
    /// is every value a NaN product reaches through sums and products alone.
    ///
    /// The bits are those of the guarded code but for one case: a product of two
    /// non-zero factors that underflows from below is `+0.0`, not `-0.0`.
    ///
    /// On an RX 5500 XT a 4x4 matrix times a vector takes 59% of the time, a run of
    /// 4 products 45%; a run that does come out NaN 120-140%. A check per product is
    /// flattened by the driver and slower, hence the least run. Factors straight
    /// from `rcp`, `log`, `exp` or `rsqrt` keep their guards, as `0 * rsqrt(0)` is
    /// where the NaNs are, but for the ones that are seldom infinite
    /// ([`Module::often_non_finite_products`]).
    fn split_legacy_muls_on_nan(&mut self) {
        // `nnan` would make the question meaningless.
        if self.fast_fp {
            return;
        }
        let order = self.dominator_tree().order;
        let guarded = order
            .iter()
            .flat_map(|&b| &self.blocks[b].body)
            .filter(|&&i| self.guarded_legacy_mul(i).is_some())
            .take(LegacyRun::LEAST)
            .count();
        if guarded < LegacyRun::LEAST {
            return;
        }
        // Skip only direct non-finite producers (`rcp`/`log`/`rsqrt`/`fdiv`),
        // NOT `strict_fp_cone`: `SV_Position` skinning/MVP transforms use
        // `!dx.precise FMad(a, b, +0.0)` (no contraction with `fadd`), preserving
        // exact depth-prepass parity while unlocking the 2.2x-3.5x RDNA1 fast path.
        let strict = self.non_finite_fp_insts();
        let guard_stays = self.often_non_finite_products();
        let strict_cone = if self.allow_fmad_contract {
            Some(self.strict_fp_cone())
        } else {
            None
        };
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        uses[x as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = blk.term {
                uses[x as usize] += 1;
            }
        }
        // What later code reads in place of a value of a run: the join after it.
        let mut joined: Vec<Option<V>> = vec![None; self.insts.len()];
        // Instructions whose operands are final: both sides of the runs so far.
        let mut settled = vec![false; self.insts.len()];
        for mut cur in order {
            let mut from = 0;
            while let Some((end, mut run)) = self.next_legacy_run(cur, from, &guard_stays) {
                // The guards nothing but this run reads go with it.
                let mut gone: Vec<u32> = Vec::new();
                let mut left: FxHashMap<u32, u32> = FxHashMap::default();
                let mut drop_use = |v: V, gone: &mut Vec<u32>| {
                    let V::Inst(x) = v else { return };
                    let n = left.entry(x).or_insert(uses[x as usize]);
                    *n -= 1;
                    if *n == 0 {
                        gone.push(x);
                    }
                };
                for m in &run.products {
                    drop_use(V::Inst(m.product), &mut gone);
                    drop_use(m.cond, &mut gone);
                }
                let mut k = 0;
                while k < gone.len() {
                    if let Op::Bin(Bin::Or, x, y) = self.insts[gone[k] as usize].op {
                        drop_use(x, &mut gone);
                        drop_use(y, &mut gone);
                    }
                    k += 1;
                }
                run.cone.retain(|i| !gone.contains(i));
                let Some(checks) = self.nan_checks(&run) else {
                    from = end;
                    continue;
                };
                for (x, n) in left {
                    uses[x as usize] = n;
                }

                let (slow, cont) = (self.new_block(), self.new_block());
                self.blocks[cont].body = self.blocks[cur].body.split_off(end);
                self.blocks[cont].term = self.blocks[cur].term.take();
                if self.whole_quad.contains(&cur) {
                    self.whole_quad.insert(cont);
                }
                for &s in successors(self.blocks[cont].term).iter() {
                    for &p in &self.blocks[s].phis {
                        if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                            incoming.iter_mut().filter(|x| x.1 == cur).for_each(|x| x.1 = cont);
                        }
                    }
                }
                // Values of earlier runs are read through their joins.
                for &i in &self.blocks[cur].body {
                    if !std::mem::replace(&mut settled[i as usize], true) {
                        map_operands(&mut self.insts[i as usize].op, |v| resolve(&joined, v));
                    }
                }
                for m in &mut run.products {
                    m.a = resolve(&joined, m.a);
                    m.b = resolve(&joined, m.b);
                    m.only = m.only.map(|x| resolve(&joined, x));
                }

                // The guarded side: the run again, reading its own values.
                let zero = self.f32(0);
                let mut copies: FxHashMap<u32, V> = FxHashMap::default();
                let mut asked: FxHashMap<V, V> = FxHashMap::default();
                let mut products = run.products.iter().peekable();
                for &i in &run.cone {
                    let copy = |v: V| match v {
                        V::Inst(x) => copies.get(&x).copied().unwrap_or(v),
                        _ => v,
                    };
                    let v = if let Some(m) = products.next_if(|m| m.id == i) {
                        let (a, b, only) = (copy(m.a), copy(m.b), m.only.map(copy));
                        let product = self.bin(slow, Bin::Mul, a, b);
                        let mut is_zero = |m: &mut Self, x: V| {
                            *asked.entry(x).or_insert_with(|| m.cmp(slow, pred::OEQ, x, zero))
                        };
                        let c = if let Some(x) = only {
                            is_zero(self, x)
                        } else {
                            let (za, zb) = (is_zero(self, a), is_zero(self, b));
                            self.bin(slow, Bin::Or, za, zb)
                        };
                        self.select(slow, c, zero, product)
                    } else {
                        let Inst { ty, mut op } = self.insts[i as usize].clone();
                        map_operands(&mut op, copy);
                        self.push(slow, ty, op)
                    };
                    copies.insert(i, v);
                }
                self.blocks[slow].term = Some(Term::Br(cont));

                // The fast side, in place.
                let (fmad, k46) = self.fmad_f32();
                for m in &run.products {
                    self.insts[m.id as usize].op = Op::Call(fmad, vec![k46, m.a, m.b, zero]);
                    self.mark_precise(V::Inst(m.id));
                }
                // Fuse non-strict single-use `FMad(a, b, +0.0) + c` -> `FMad(a, b, c)`
                // inside the fast block (leaving the exact guarded sum in `slow`).
                // `FMad(0, Inf, c)` still yields `NaN` caught by `checks` below,
                // and `drop_dead()` removes the now-unused `m.id` and its `cont` phi.
                if let Some(cone_strict) = strict_cone.as_deref() {
                    let check_set: HashSet<u32> = checks.iter().copied().collect();
                    let mut prod_by_id: FxHashMap<u32, (V, V)> = FxHashMap::default();
                    for m in &run.products {
                        if uses.get(m.id as usize).copied().unwrap_or(0) == 1
                            && !check_set.contains(&m.id)
                            && !cone_strict.get(m.id as usize).copied().unwrap_or(true)
                        {
                            prod_by_id.insert(m.id, (m.a, m.b));
                        }
                    }
                    if !prod_by_id.is_empty() {
                        for &u in &run.cone {
                            if cone_strict.get(u as usize).copied().unwrap_or(true)
                                || strict.get(u as usize).copied().unwrap_or(true)
                            {
                                continue;
                            }
                            if let Op::Bin(Bin::Add, x, y) = self.insts[u as usize].op
                                && self.types[self.insts[u as usize].ty.0 as usize] == TypeDef::Float
                                && x != y
                            {
                                let fused = match (x, y) {
                                    (V::Inst(mx), c) if prod_by_id.contains_key(&mx) => {
                                        let (a, b) = prod_by_id.remove(&mx).unwrap();
                                        Some((a, b, c))
                                    }
                                    (c, V::Inst(my)) if prod_by_id.contains_key(&my) => {
                                        let (a, b) = prod_by_id.remove(&my).unwrap();
                                        Some((a, b, c))
                                    }
                                    _ => None,
                                };
                                if let Some((a, b, c)) = fused {
                                    self.insts[u as usize].op = Op::Call(fmad, vec![k46, a, b, c]);
                                }
                            }
                        }
                    }
                }
                let mut nan = None;
                for pair in checks.chunks(2) {
                    let c = self.cmp(cur, pred::UNO, V::Inst(pair[0]), V::Inst(pair[pair.len() - 1]));
                    nan = Some(nan.map_or(c, |n| self.bin(cur, Bin::Or, n, c)));
                }
                self.blocks[cur].term = Some(Term::CondBr(nan.expect("a run has products"), slow, cont));

                // A join for each value; the final clean-up drops those nothing reads.
                for &i in &run.cone {
                    let p = self.phi(cont, self.insts[i as usize].ty);
                    self.set_phi(p, vec![(V::Inst(i), cur), (copies[&i], slow)]);
                    joined[i as usize] = Some(p);
                }
                joined.resize(self.insts.len(), None);
                settled.resize(self.insts.len(), true);
                cur = cont;
                from = 0;
            }
        }
        for blk in &mut self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if !settled[i as usize] {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&joined, v));
                }
            }
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                *c = resolve(&joined, *c);
            }
        }
    }

    fn contract_non_strict_fmad(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        let strict_fp = self.strict_fp_insts();
        let reached = self.reached();
        let loop_pre = self.dominator_tree().loop_preheaders();
        let mut uses = vec![0u32; self.insts.len()];
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let mut fmad_f32_decl: Option<(u32, V)> = None;
        let mut fmad_f16_decl: Option<(u32, V)> = None;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            if !reached[b] {
                continue;
            }
            let in_loop = loop_pre.get(b).copied().flatten().is_some();
            let mut pos = 0usize;
            while pos < self.blocks[b].body.len() {
                let i = self.blocks[b].body[pos];
                let is_half = match self.types[self.insts[i as usize].ty.0 as usize] {
                    TypeDef::Float => false,
                    TypeDef::Half => true,
                    _ => {
                        pos += 1;
                        continue;
                    }
                };
                if strict_fp.get(i as usize).copied().unwrap_or(true) {
                    pos += 1;
                    continue;
                }
                let mut inserted_neg = false;
                let single_mul = |v: V| -> Option<(V, V)> {
                    let V::Inst(mi) = v else { return None };
                    let m_block = def_block.get(mi as usize).copied().unwrap_or(usize::MAX);
                    if uses.get(mi as usize).copied().unwrap_or(0) != 1
                        || m_block == usize::MAX
                        || strict_fp.get(mi as usize).copied().unwrap_or(true)
                    {
                        return None;
                    }
                    let Op::Bin(Bin::Mul, x, y) = self.insts[mi as usize].op else {
                        return None;
                    };
                    if m_block != b
                        && in_loop
                        && !matches!(x, V::Const(_))
                        && !matches!(y, V::Const(_))
                    {
                        return None;
                    }
                    Some((x, y))
                };
                let fmad_operands = match self.insts[i as usize].op {
                    Op::Bin(Bin::Add, a, b_op) => {
                        if let Some((x, y)) = single_mul(a) {
                            Some((x, y, b_op))
                        } else if let Some((x, y)) = single_mul(b_op) {
                            Some((x, y, a))
                        } else {
                            None
                        }
                    }
                    Op::Bin(Bin::Sub, a, b_op) => {
                        if let Some((x, y)) = single_mul(a) {
                            if is_half {
                                if let Some(kb) =
                                    self.f16_bits(b_op).filter(|&bits| (bits & 0x7c00) != 0x7c00)
                                {
                                    Some((x, y, self.f16(kb ^ 0x8000)))
                                } else if let Some(nb) = self.negated_half(b_op) {
                                    Some((x, y, nb))
                                } else {
                                    let f16t = self.half();
                                    let neg_zero = self.f16(0x8000);
                                    let neg_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: f16t,
                                        op: Op::Bin(Bin::Sub, neg_zero, b_op),
                                    });
                                    self.blocks[b].body.insert(pos, neg_id);
                                    inserted_neg = true;
                                    Some((x, y, V::Inst(neg_id)))
                                }
                            } else if let Some(kb) = self.f32_value(b_op).filter(|v| v.is_finite())
                            {
                                Some((x, y, self.f32((-kb).to_bits())))
                            } else if let Some(nb) = self.negated_float(b_op) {
                                Some((x, y, nb))
                            } else {
                                // `fsub -0.0, b_op` folds into RDNA1's free VOP3 `neg` modifier on `v_fma_f32`.
                                let f32t = self.float();
                                let neg_zero = self.f32(0x8000_0000);
                                let neg_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: f32t,
                                    op: Op::Bin(Bin::Sub, neg_zero, b_op),
                                });
                                self.blocks[b].body.insert(pos, neg_id);
                                inserted_neg = true;
                                Some((x, y, V::Inst(neg_id)))
                            }
                        } else if let Some((x, y)) = single_mul(b_op) {
                            if is_half {
                                if let Some(kx) =
                                    self.f16_bits(x).filter(|&bits| (bits & 0x7c00) != 0x7c00)
                                {
                                    Some((self.f16(kx ^ 0x8000), y, a))
                                } else if let Some(ky) =
                                    self.f16_bits(y).filter(|&bits| (bits & 0x7c00) != 0x7c00)
                                {
                                    Some((x, self.f16(ky ^ 0x8000), a))
                                } else if let Some(nx) = self.negated_half(x) {
                                    Some((nx, y, a))
                                } else if let Some(ny) = self.negated_half(y) {
                                    Some((x, ny, a))
                                } else {
                                    let f16t = self.half();
                                    let neg_zero = self.f16(0x8000);
                                    let neg_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: f16t,
                                        op: Op::Bin(Bin::Sub, neg_zero, x),
                                    });
                                    self.blocks[b].body.insert(pos, neg_id);
                                    inserted_neg = true;
                                    Some((V::Inst(neg_id), y, a))
                                }
                            } else if let Some(kx) = self.f32_value(x).filter(|v| v.is_finite()) {
                                Some((self.f32((-kx).to_bits()), y, a))
                            } else if let Some(ky) = self.f32_value(y).filter(|v| v.is_finite()) {
                                Some((x, self.f32((-ky).to_bits()), a))
                            } else if let Some(nx) = self.negated_float(x) {
                                Some((nx, y, a))
                            } else if let Some(ny) = self.negated_float(y) {
                                Some((x, ny, a))
                            } else {
                                let f32t = self.float();
                                let neg_zero = self.f32(0x8000_0000);
                                let neg_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: f32t,
                                    op: Op::Bin(Bin::Sub, neg_zero, x),
                                });
                                self.blocks[b].body.insert(pos, neg_id);
                                inserted_neg = true;
                                Some((V::Inst(neg_id), y, a))
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((x, y, z)) = fmad_operands {
                    let (fmad_fn, k46) = if is_half {
                        *fmad_f16_decl.get_or_insert_with(|| {
                            let f16t = self.half();
                            let i32t = self.int(32);
                            let sig = self.func_ty(f16t, vec![i32t, f16t, f16t, f16t]);
                            let V::Func(f) = self.function(
                                "dx.op.tertiary.f16",
                                sig,
                                Some(Attr::ReadNone),
                                false,
                            ) else {
                                unreachable!()
                            };
                            (f, self.i32(46))
                        })
                    } else {
                        *fmad_f32_decl.get_or_insert_with(|| {
                            let f32t = self.float();
                            let i32t = self.int(32);
                            let sig = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
                            let V::Func(f) = self.function(
                                "dx.op.tertiary.f32",
                                sig,
                                Some(Attr::ReadNone),
                                false,
                            ) else {
                                unreachable!()
                            };
                            (f, self.i32(46))
                        })
                    };
                    self.insts[i as usize].op = Op::Call(fmad_fn, vec![k46, x, y, z]);
                }
                if inserted_neg {
                    pos += 1;
                }
                pos += 1;
            }
        }
    }

    /// Trims unused trailing components from wide
    /// `dx.op.rawBufferLoad.{f32,i32}` calls (`mask` in `{3, 7, 15}`), reducing
    /// VGPR return-tuple pressure and L1 memory bandwidth.
    ///
    /// Unused leading components stay: a load is never moved forward to its
    /// first used component. `LuminanceMinMaxDownsampleInitCS`
    /// (`5e436c09d90ed218`) reads its luminance floor as the third float of a
    /// three-float load at +64 of its constants; read as one float at +72 the
    /// floor came back wrong on RTX 50 cards (drivers 610.x), and the
    /// auto-exposure ran away to white in 21:9 cutscenes, where the black
    /// bars leave the floor as the only lower bound (PR #142 by @nuntax).
    fn narrow_raw_loads(&mut self) -> bool {
        let reached = self.reached();
        let mut changed = false;
        // Bitmask of extracted lanes 0..=3; `0xFF` means a non-extract or status (lane 4) use.
        let mut used_lanes = vec![0u8; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    if lane <= 3 {
                        if used_lanes[src as usize] != 0xFF {
                            used_lanes[src as usize] |= 1u8 << lane;
                        }
                    } else {
                        used_lanes[src as usize] = 0xFF;
                    }
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                used_lanes[src as usize] = 0xFF;
            }
        }
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let lanes = used_lanes[id as usize];
                if lanes == 0 || lanes == 0xFF {
                    continue;
                }
                let Some((_, _, orig_w)) = self.raw_read_args(V::Inst(id)) else {
                    continue;
                };
                let max_lane = 31 - u32::from(lanes).leading_zeros();
                if max_lane + 1 < orig_w {
                    let new_mask = self.i8(((1u32 << (max_lane + 1)) - 1) as u8);
                    if let Op::Call(_, ref mut mut_args) = self.insts[id as usize].op {
                        mut_args[4] = new_mask;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
        loop {
            if b == a {
                return true;
            }
            let p = idom[b];
            if p == b || p == usize::MAX {
                return false;
            }
            b = p;
        }
    }

    /// True if `idx` can execute in the loop preheader without altering faults or
    /// wave/quad semantics (`in_header`: block unconditionally executes whenever
    /// the loop header runs).
    fn is_hoistable_pure(&self, effects: &[Effect], idx: u32, in_header: bool) -> bool {
        if self.class(effects, idx) != Effect::Pure {
            return false;
        }
        match &self.insts[idx as usize].op {
            Op::Bin(op, ..) => in_header || !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("deriv") {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args
                        .get(3)
                        .is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if non_uniform {
                        return false;
                    }
                    return in_header || args.get(1).is_some_and(|&v| self.int_k(v).is_some());
                }
                if self.is_host_table_read(idx) {
                    return in_header;
                }
                // A constant read through a handle the program picks from the
                // view heap only runs where the slot holds a constant view: the
                // scalar load reads the host's table of strides first and reads
                // the slot as raw bytes where it holds a buffer view. Moved out
                // of that branch, the read takes a buffer view's descriptor for
                // a constant view's, and the card fetches from an address that
                // no allocation owns. A read of a bound constant view has no
                // such guard and may move.
                if short.starts_with("cbufferLoadLegacy") {
                    return in_header
                        || args
                            .get(1)
                            .is_some_and(|&h| self.singleton_binding(h).is_some());
                }
                true
            }
            _ => true,
        }
    }

    fn operands_outside_loop(&self, def_block: &[usize], in_loop: &[bool], op: &Op) -> bool {
        let mut ok = true;
        for_each_operand(op, |v| {
            if let V::Inst(d) = v {
                let db = def_block[d as usize];
                if db == usize::MAX || in_loop[db] {
                    ok = false;
                }
            }
        });
        ok
    }

    /// [`REUSE`]: hoists pure loop-invariant instructions (handles, annotations,
    /// cbuffer/immutable-table loads, invariant address arithmetic) out of
    /// natural loops into their single unconditional preheader. `moved` holds the
    /// SRV loads moved so far, which `MAX_HOISTED_SRV_LOADS` limits per preheader.
    fn hoist_loop_invariant(&mut self, moved: &mut FxHashSet<u32>) -> bool {
        let n = self.blocks.len();
        if n == 0 {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut headers: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &h in &tree.order {
            for &p in &tree.preds[h] {
                if Self::dominates(&tree.idom, h, p) {
                    headers.entry(h).or_default().push(p);
                }
            }
        }
        if headers.is_empty() {
            return false;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
        }
        let mut any_changed = false;
        let mut wave_uni: Option<Vec<bool>> = None;
        // Innermost headers appear latest in reverse postorder; outer loops may
        // still inherit newly hoisted instructions, so iterate while progress holds.
        loop {
            let mut round_changed = false;
            for &h in tree.order.iter().rev() {
                let Some(tails) = headers.get(&h) else {
                    continue;
                };
                let preheader = tree.idom[h];
                if preheader == h
                    || preheader >= n
                    || !matches!(self.blocks[preheader].term, Some(Term::Br(t)) if t == h)
                {
                    continue;
                }
                let mut in_loop = vec![false; n];
                in_loop[h] = true;
                let mut work = Vec::new();
                for &t in tails {
                    if !in_loop[t] {
                        in_loop[t] = true;
                        work.push(t);
                    }
                }
                while let Some(b) = work.pop() {
                    for &p in &tree.preds[b] {
                        if p < n && !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                if !tree.preds[h].iter().all(|&p| in_loop[p] || p == preheader) {
                    continue;
                }
                let loop_blocks: Vec<usize> = tree
                    .order
                    .iter()
                    .copied()
                    .filter(|&b| in_loop[b])
                    .collect();
                // T2: `Op::Store`/`AtomicRmw`/`CmpXchg` in DXIL only target LDS
                // (`addrspace(3)`) or private allocas (`addrspace(0)`), never GPU
                // read-only SRVs (`rawBufferLoad` / `textureLoad`). Check only GPU
                // resource writes (`Effect::Writes` calls) so loops writing LDS
                // (e.g. exposure histogram `fd465200`) can hoist invariant SRV and
                // texture loads into the preheader.
                let loop_has_gpu_writes = loop_blocks.iter().any(|&b| {
                    self.blocks[b].body.iter().any(|&id| {
                        matches!(
                            self.insts[id as usize].op,
                            Op::Call(f, _) if effects[f as usize] == Effect::Writes
                        )
                    })
                });
                let uni_ref = if !loop_has_gpu_writes {
                    Some(wave_uni.get_or_insert_with(|| self.wave_uniform_set()).as_slice())
                } else {
                    None
                };
                // Handles already loaded in a block strictly dominating `h` are
                // proven valid SRV descriptors unconditionally, so hoisting a
                // loop-invariant SRV load on those handles out of a conditional
                // block inside the loop is safe under D3D12 OOB semantics.
                let mut dom_loaded_handles: FxHashSet<V> = FxHashSet::default();
                let amd = super::super::lower::host_is_amd();
                if amd && !loop_has_gpu_writes {
                    let mut dom = preheader;
                    loop {
                        for &id in &self.blocks[dom].body {
                            if let Some((_, args, _)) = self.raw_srv_load(id)
                                && let Some(&handle) = args.get(1)
                            {
                                dom_loaded_handles.insert(handle);
                            } else if let Some(handle) = self.srv_texture_load(id) {
                                dom_loaded_handles.insert(handle);
                            }
                        }
                        let parent = tree.idom[dom];
                        if parent == dom || parent >= n {
                            break;
                        }
                        dom = parent;
                    }
                }
                // Only what this pass moved here counts, over all its rounds:
                // the loads the program had there already are live across the
                // loop, or not, whatever moves.
                let mut hoisted_here =
                    self.blocks[preheader].body.iter().filter(|&id| moved.contains(id)).count();
                const MAX_HOISTED_SRV_LOADS: usize = 24;
                let mut hoisted = Vec::new();
                for &b in &loop_blocks {
                    let in_header = b == h;
                    let must_run = in_header || tails.iter().all(|&t| Self::dominates(&tree.idom, b, t));
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut keep = Vec::with_capacity(body.len());
                    for id in body {
                        let hoist_pure = self.is_hoistable_pure(&effects, id, in_header);
                        let srv_handle = self
                            .raw_srv_load(id)
                            .and_then(|(_, args, _)| args.get(1).copied())
                            .or_else(|| self.srv_texture_load(id));
                        let safe_spec_srv = srv_handle.is_some_and(|handle| {
                            must_run
                                || (amd
                                    && (dom_loaded_handles.contains(&handle)
                                        || self.is_host_table_read(id)
                                        || self.is_clamped_heap_srv_handle(handle)))
                        });
                        let hoist_srv = !hoist_pure
                            && safe_spec_srv
                            && hoisted_here < MAX_HOISTED_SRV_LOADS
                            && uni_ref.is_some_and(|u| u.get(id as usize).copied().unwrap_or(false));
                        if (hoist_pure || hoist_srv)
                            && self.operands_outside_loop(
                                &def_block,
                                &in_loop,
                                &self.insts[id as usize].op,
                            )
                        {
                            if hoist_srv {
                                hoisted_here += 1;
                                moved.insert(id);
                                if let Some(handle) = srv_handle {
                                    dom_loaded_handles.insert(handle);
                                }
                            }
                            def_block[id as usize] = preheader;
                            hoisted.push(id);
                            round_changed = true;
                            any_changed = true;
                        } else {
                            keep.push(id);
                        }
                    }
                    self.blocks[b].body = keep;
                }
                if !hoisted.is_empty() {
                    self.blocks[preheader].body.extend(hoisted);
                }
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    /// Returns the handle `V` if `id` is a `dx.op.textureLoad.*` on an SRV handle.
    fn srv_texture_load(&self, id: u32) -> Option<V> {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if !self
            .funcs
            .get(*f as usize)
            .is_some_and(|func| func.name.starts_with("dx.op.textureLoad."))
        {
            return None;
        }
        let &handle = args.get(1)?;
        self.is_srv_handle(handle).then_some(handle)
    }

    /// True if `handle` is an SRV `annotateHandle(createHandleFromHeap(idx, 0))`
    /// where `idx` is bounded (or constant) and non-uniform flag is 0 — safe to
    /// speculatively read in D3D12 because OOB slots clamp to `NULL_SLOT`.
    fn is_clamped_heap_srv_handle(&self, handle: V) -> bool {
        if !self.is_srv_handle(handle) {
            return false;
        }
        let V::Inst(h_id) = handle else {
            return false;
        };
        let Op::Call(_, aargs) = &self.insts[h_id as usize].op else {
            return false;
        };
        let Some(&V::Inst(inner_id)) = aargs.get(1) else {
            return false;
        };
        let Op::Call(cf, cargs) = &self.insts[inner_id as usize].op else {
            return false;
        };
        self.funcs
            .get(*cf as usize)
            .is_some_and(|func| func.name == "dx.op.createHandleFromHeap")
            && cargs.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
    }

    /// T1: Jump-threads predecessors of a merge block `m` whose conditional
    /// branch depends on a phi of `m` (directly or via `icmp eq/ne` with a
    /// constant or `xor true`) when that predecessor supplies a constant value
    /// resolving the branch direction. Eliminates structured exit-flag merges
    /// (cutting VGPR pressure in shaders like `5cf00dc3` / `0a5ecfee`).
    fn thread_constant_phi_branches(&mut self) -> bool {
        let n = self.blocks.len();
        if n <= 2 {
            return false;
        }
        let mut any_changed = false;
        for _ in 0..4 {
            let mut round = false;
            let reached = self.reached();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    if !preds[s].contains(&b) {
                        preds[s].push(b);
                    }
                }
            }
            // Count uses of each instruction outside its own block.
            let mut def_block = vec![usize::MAX; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    def_block[p as usize] = b;
                }
                for &id in &blk.body {
                    def_block[id as usize] = b;
                }
            }
            // For each phi in block `m`, track whether it is used outside `m` in
            // any non-phi instruction or in a phi edge whose `from != def_block[u]`
            // (which would lose SSA dominance if an incoming edge bypasses `m`).
            let mut phi_used_invalidly = vec![false; self.insts.len()];
            let mut body_used_outside = vec![false; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    if let Op::Phi(inc) = &self.insts[p as usize].op {
                        for &(v, from) in inc {
                            if let V::Inst(u) = v && def_block[u as usize] != b {
                                body_used_outside[u as usize] = true;
                                if from != def_block[u as usize] {
                                    phi_used_invalidly[u as usize] = true;
                                }
                            }
                        }
                    }
                }
                for &id in &blk.body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v && def_block[u as usize] != b {
                            phi_used_invalidly[u as usize] = true;
                            body_used_outside[u as usize] = true;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term
                    && def_block[u as usize] != b
                {
                    phi_used_invalidly[u as usize] = true;
                    body_used_outside[u as usize] = true;
                }
            }

            let mut m = 1;
            while m < n {
                if !reached[m] || self.blocks[m].phis.is_empty() {
                    m += 1;
                    continue;
                }
                let Some(Term::CondBr(V::Inst(cond_id), then_bb, else_bb)) = self.blocks[m].term else {
                    m += 1;
                    continue;
                };
                if then_bb == else_bb || then_bb == m || else_bb == m {
                    m += 1;
                    continue;
                }
                // Check that `m`'s body has no side effects and no value used outside `m`.
                if self.blocks[m].body.len() > 2
                    || self.blocks[m].body.iter().any(|&id| {
                        body_used_outside[id as usize]
                            || !matches!(self.insts[id as usize].op, Op::Cmp(..) | Op::Bin(Bin::Xor, ..))
                    })
                {
                    m += 1;
                    continue;
                }
                // Check that no phi of `m` is used outside `m` except on a direct
                // phi incoming edge from `m` in `then_bb`/`else_bb`.
                if self.blocks[m].phis.iter().any(|&p| phi_used_invalidly[p as usize]) {
                    m += 1;
                    continue;
                }
                // Classify how `cond_id` depends on a single phi `cond_phi` of `m`.
                enum CondKind {
                    Direct(u32),
                    Invert(u32),
                    IcmpEq(u32, u64),
                    IcmpNe(u32, u64),
                }
                let cond_kind = if def_block[cond_id as usize] == m && self.blocks[m].phis.contains(&cond_id) {
                    Some(CondKind::Direct(cond_id))
                } else if def_block[cond_id as usize] == m {
                    match &self.insts[cond_id as usize].op {
                        Op::Bin(Bin::Xor, V::Inst(p), c)
                            if self.blocks[m].phis.contains(p) && self.int_k(*c) == Some((1, 1)) =>
                        {
                            Some(CondKind::Invert(*p))
                        }
                        Op::Bin(Bin::Xor, c, V::Inst(p))
                            if self.blocks[m].phis.contains(p) && self.int_k(*c) == Some((1, 1)) =>
                        {
                            Some(CondKind::Invert(*p))
                        }
                        Op::Cmp(pred::EQ, V::Inst(p), c)
                            if self.blocks[m].phis.contains(p) =>
                        {
                            self.int_k(*c).map(|(_, k)| CondKind::IcmpEq(*p, k))
                        }
                        Op::Cmp(pred::EQ, c, V::Inst(p))
                            if self.blocks[m].phis.contains(p) =>
                        {
                            self.int_k(*c).map(|(_, k)| CondKind::IcmpEq(*p, k))
                        }
                        Op::Cmp(pred::NE, V::Inst(p), c)
                            if self.blocks[m].phis.contains(p) =>
                        {
                            self.int_k(*c).map(|(_, k)| CondKind::IcmpNe(*p, k))
                        }
                        Op::Cmp(pred::NE, c, V::Inst(p))
                            if self.blocks[m].phis.contains(p) =>
                        {
                            self.int_k(*c).map(|(_, k)| CondKind::IcmpNe(*p, k))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let Some(cond_kind) = cond_kind else {
                    m += 1;
                    continue;
                };
                let cond_phi = match cond_kind {
                    CondKind::Direct(p)
                    | CondKind::Invert(p)
                    | CondKind::IcmpEq(p, _)
                    | CondKind::IcmpNe(p, _) => p,
                };
                let Op::Phi(cond_inc) = &self.insts[cond_phi as usize].op else {
                    m += 1;
                    continue;
                };
                // Collect predecessors of `m` whose incoming constant decides `dst`.
                let mut to_thread: Vec<(usize, usize)> = Vec::new();
                for &(val, pred) in cond_inc {
                    if pred == m || !reached[pred] {
                        continue;
                    }
                    let Some((_, k)) = self.int_k(val) else {
                        continue;
                    };
                    let take_then = match cond_kind {
                        CondKind::Direct(_) => k != 0,
                        CondKind::Invert(_) => k == 0,
                        CondKind::IcmpEq(_, rhs) => k == rhs,
                        CondKind::IcmpNe(_, rhs) => k != rhs,
                    };
                    let dst = if take_then { then_bb } else { else_bb };
                    if pred == dst || preds[dst].contains(&pred) {
                        continue;
                    }
                    // Ensure `pred` is only redirected once and does not have a
                    // parallel edge `CondBr(_, m, m)`.
                    let single_edge = match self.blocks[pred].term {
                        Some(Term::Br(t)) => t == m,
                        Some(Term::CondBr(_, t, f)) => (t == m) ^ (f == m),
                        _ => false,
                    };
                    if single_edge && !to_thread.iter().any(|&(p, _)| p == pred) {
                        to_thread.push((pred, dst));
                    }
                }
                if to_thread.is_empty() {
                    m += 1;
                    continue;
                }
                // Thread each eligible predecessor `pred -> m` directly to `pred -> dst`.
                for (pred, dst) in to_thread {
                    if preds[dst].contains(&pred) {
                        continue;
                    }
                    // Resolve each phi of `dst` that references `m` (possibly via a phi of `m`).
                    let mut dst_additions: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    for &dp in &self.blocks[dst].phis {
                        let Op::Phi(dinc) = &self.insts[dp as usize].op else {
                            ok = false;
                            break;
                        };
                        let Some(&(v_from_m, _)) = dinc.iter().find(|&&(_, from)| from == m) else {
                            ok = false;
                            break;
                        };
                        let resolved = if let V::Inst(u) = v_from_m
                            && def_block[u as usize] == m
                            && let Op::Phi(minc) = &self.insts[u as usize].op
                        {
                            match minc.iter().find(|&&(_, from)| from == pred) {
                                Some(&(v, _)) => v,
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        } else if let V::Inst(u) = v_from_m && def_block[u as usize] == m {
                            ok = false;
                            break;
                        } else {
                            v_from_m
                        };
                        dst_additions.push((dp, resolved));
                    }
                    if !ok {
                        continue;
                    }
                    // Redirect `pred`'s branch edge from `m` to `dst`.
                    match self.blocks[pred].term {
                        Some(Term::Br(ref mut t)) if *t == m => *t = dst,
                        Some(Term::CondBr(_, ref mut t, ref mut f)) => {
                            if *t == m {
                                *t = dst;
                            } else if *f == m {
                                *f = dst;
                            }
                        }
                        _ => continue,
                    }
                    // Add `(resolved, pred)` to `dst`'s phis and remove `pred` from `m`'s phis.
                    for (dp, v) in dst_additions {
                        if let Op::Phi(dinc) = &mut self.insts[dp as usize].op {
                            dinc.push((v, pred));
                        }
                    }
                    for &mp in &self.blocks[m].phis {
                        if let Op::Phi(minc) = &mut self.insts[mp as usize].op {
                            minc.retain(|&(_, from)| from != pred);
                        }
                    }
                    preds[m].retain(|&p| p != pred);
                    preds[dst].push(pred);
                    round = true;
                    any_changed = true;
                }
                m += 1;
            }
            if !round {
                break;
            }
            // Strip incoming entries from blocks that became unreachable
            // (including dead cycles) after threading edges away from `m`.
            let now_reached = self.reached();
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !now_reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    if let Op::Phi(incoming) = &mut insts[p as usize].op {
                        incoming.retain(|&(_, from)| now_reached[from]);
                    }
                }
            }
        }
        any_changed
    }

    /// T4: Sinks pure, side-effect-free instructions defined before a loop and
    /// unused inside that loop down to the LCA of their post-loop uses (at
    /// `loop_depth[lca] <= loop_depth[def]`). Shrinks live ranges across heavy
    /// deferred lighting loops (`48e74d16` / `1cd9bc63`) to reduce VGPR pressure.
    fn sink_past_loops(&mut self) -> bool {
        let n = self.blocks.len();
        if n <= 2 {
            return false;
        }
        let tree = self.dominator_tree();
        // Identify natural loop headers and compute loop membership & depth.
        let mut headers: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &h in &tree.order {
            for &p in &tree.preds[h] {
                if Self::dominates(&tree.idom, h, p) {
                    headers.entry(h).or_default().push(p);
                }
            }
        }
        if headers.is_empty() {
            return false;
        }
        let mut loop_depth = vec![0u32; n];
        let mut loop_headers: Vec<usize> = Vec::with_capacity(headers.len());
        for (&h, tails) in &headers {
            loop_headers.push(h);
            let mut in_loop = vec![false; n];
            in_loop[h] = true;
            let mut work = Vec::new();
            for &t in tails {
                if !in_loop[t] {
                    in_loop[t] = true;
                    work.push(t);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if p < n && !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            for b in 0..n {
                if in_loop[b] {
                    loop_depth[b] += 1;
                }
            }
        }
        // Dominator depth for fast LCA queries.
        let mut dom_depth = vec![0u32; n];
        for &b in &tree.order {
            let p = tree.idom[b];
            dom_depth[b] = if p == b || p >= n { 0 } else { dom_depth[p] + 1 };
        }
        let lca = |mut a: usize, mut b: usize| -> usize {
            while dom_depth[a] > dom_depth[b] {
                a = tree.idom[a];
            }
            while dom_depth[b] > dom_depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };
        // Collect all use blocks and use counts per SSA instruction.
        let mut use_lca = vec![usize::MAX; self.insts.len()];
        let mut use_count = vec![0u32; self.insts.len()];
        let mut record_use = |v: V, blk: usize| {
            if let V::Inst(id) = v {
                let slot = &mut use_lca[id as usize];
                *slot = if *slot == usize::MAX { blk } else { lca(*slot, blk) };
                use_count[id as usize] = use_count[id as usize].saturating_add(1);
            }
        };
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, pred) in inc {
                        if pred < n && tree.idom[pred] != usize::MAX {
                            record_use(v, pred);
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| record_use(v, b));
            }
            if let Some(Term::CondBr(c, _, _)) = self.blocks[b].term {
                record_use(c, b);
            }
        }
        let effects = self.effects();
        // Process blocks in reverse dominator order, instructions back-to-front
        // so sinking a consumer lets its producer cascade into `dst` too.
        // Only inspect live instructions in reachable blocks (dead instructions
        // left in `self.insts` may carry stale function indices after
        // `drop_unused_functions`).
        let mut prepend: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut any_changed = false;
        for &b in tree.order.iter().rev() {
            // Only consider blocks that actually dominate at least one loop header.
            let doms_loop = loop_headers
                .iter()
                .any(|&h| h != b && Self::dominates(&tree.idom, b, h));
            if !doms_loop {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut keep_rev = Vec::with_capacity(body.len());
            for id in body.into_iter().rev() {
                let dst = use_lca[id as usize];
                let crosses_loop = dst != usize::MAX
                    && dst != b
                    && loop_depth[dst] <= loop_depth[b]
                    && Self::dominates(&tree.idom, b, dst)
                    && loop_headers
                        .iter()
                        .any(|&h| h != b && Self::dominates(&tree.idom, b, h) && !Self::dominates(&tree.idom, dst, h));
                if crosses_loop && self.is_sinkable_past_loop(&effects, id) {
                    prepend[dst].push(id);
                    // Only cascade a single-use producer whose sole consumer just moved to `dst`.
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(op_id) = v && use_count[op_id as usize] == 1 {
                            use_lca[op_id as usize] = dst;
                        }
                    });
                    any_changed = true;
                } else {
                    keep_rev.push(id);
                }
            }
            keep_rev.reverse();
            self.blocks[b].body = keep_rev;
        }
        if any_changed {
            for b in 0..n {
                if !prepend[b].is_empty() {
                    // `prepend[b]` was pushed in reverse order of `b`'s predecessors
                    // (consumers before producers), so reversing puts producers first.
                    prepend[b].reverse();
                    let old = std::mem::take(&mut self.blocks[b].body);
                    prepend[b].extend(old);
                    self.blocks[b].body = std::mem::take(&mut prepend[b]);
                }
            }
        }
        any_changed
    }

    fn is_sinkable_past_loop(&self, effects: &[Effect], id: u32) -> bool {
        if self.class(effects, id) != Effect::Pure {
            return false;
        }
        match &self.insts[id as usize].op {
            Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                let Some(func) = self.funcs.get(*f as usize) else {
                    return false;
                };
                let short = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                short.starts_with("unary.")
                    || short.starts_with("unaryBits.")
                    || short.starts_with("binary.")
                    || short.starts_with("tertiary.")
                    || short.starts_with("dot")
                    || short.starts_with("cbufferLoadLegacy.")
            }
            _ => false,
        }
    }

    /// The block each instruction stands in (`usize::MAX`: none, or one that no
    /// branch reaches).
    fn defining_blocks(&self, tree: &Tree) -> Vec<usize> {
        let mut def = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def[i as usize] = b;
            }
        }
        def
    }

    /// Whether `v` is the same for every lane of the draw or dispatch that can ask,
    /// helper lanes too: wave-uniform (`uni`), and computed from constants and
    /// read-only memory without a phi or an operation over the lanes.
    fn is_uniform_flag(&self, uni: &Uniformity, effects: &[Effect], v: V) -> bool {
        let mut seen: FxHashSet<u32> = FxHashSet::default();
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            let V::Inst(i) = v else { continue };
            if !seen.insert(i) {
                continue;
            }
            if !uni.values[i as usize]
                || matches!(self.insts[i as usize].op, Op::Phi(_) | Op::Load(_))
                || matches!(self.class(effects, i), Effect::Lanes | Effect::Writes)
            {
                return false;
            }
            for_each_operand(&self.insts[i as usize].op, |o| work.push(o));
        }
        true
    }

    /// AMD: a conditional region whose results are only read where a uniform flag
    /// has one value is skipped where the flag has the other.
    ///
    /// ```text
    ///   P: br c, M, E          P: br (c | flag), M, E
    ///   E: ...                 E: ...
    ///   M: x = phi [k, P], [y, ..]
    ///   S: (only if !flag) reads x
    /// ```
    ///
    /// The composite `6318f669` computes its eye adaptation this way (some 160
    /// vector instructions and 3 samples) also where its colour table is on, whose
    /// path never reads it.
    ///
    /// The region is the blocks `E` dominates; `P` is the only way in and `M` the
    /// only way out, so the phis of `M` are all it can leave behind. It must store
    /// nothing. Every read of those phis must lie below one edge taken on `flag`.
    /// `flag` is defined above `P`, and a path from there to a read passes `M`
    /// again before it can meet a new `flag`, so what the edge says of `flag` held
    /// in `P` too. A uniform flag keeps quads and waves whole, for the derivatives
    /// and lane operations of the region.
    fn skip_regions_dead_under_flag(&mut self) -> bool {
        /// Smaller regions are not worth the extra operand.
        const LEAST: usize = 16;
        if self.blocks.len() <= 3 {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let def = self.defining_blocks(&tree);
        let below = |a: usize, b: usize| Self::dominates(&tree.idom, a, b);
        // Per phi: the blocks that read it (a phi reads at the end of the edge's
        // source).
        let mut readers: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
        {
            let mut read = |v: V, b: usize| {
                if let V::Inst(i) = v
                    && matches!(self.insts[i as usize].op, Op::Phi(_))
                {
                    readers.entry(i).or_default().push(b);
                }
            };
            for &b in &tree.order {
                for &i in &self.blocks[b].phis {
                    if let Op::Phi(incoming) = &self.insts[i as usize].op {
                        incoming.iter().for_each(|&(v, from)| read(v, from));
                    }
                }
                for &i in &self.blocks[b].body {
                    for_each_operand(&self.insts[i as usize].op, |v| read(v, b));
                }
                if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                    read(c, b);
                }
            }
        }
        let mut uni: Option<Uniformity> = None;
        // (P, the flag, its value where the region is read, whether P enters the
        // region on true)
        let mut found: Vec<(usize, V, bool, bool)> = Vec::new();
        for &p in &tree.order {
            let Some(Term::CondBr(c, on_true, on_false)) = self.blocks[p].term else {
                continue;
            };
            for (entry, merge, enter) in [(on_false, on_true, false), (on_true, on_false, true)] {
                // (an `M` that is a loop's header is reached from elsewhere too)
                if entry == merge
                    || tree.preds[entry][..] != [p]
                    || below(entry, merge)
                    || tree.preds[merge].iter().any(|&b| b != p && !below(entry, b))
                {
                    continue;
                }
                let region: Vec<usize> =
                    tree.order.iter().copied().filter(|&b| below(entry, b)).collect();
                let one_exit = region.iter().all(|&b| {
                    let to = successors(self.blocks[b].term);
                    !to.is_empty() && to.iter().all(|&s| s == merge || s != entry && below(entry, s))
                });
                let insts = || region.iter().flat_map(|&b| &self.blocks[b].body);
                if !one_exit
                    || insts().count() < LEAST
                    || insts().any(|&i| self.class(&effects, i) == Effect::Writes)
                {
                    continue;
                }
                let reads: Vec<usize> = self.blocks[merge]
                    .phis
                    .iter()
                    .filter_map(|i| readers.get(i))
                    .flatten()
                    .copied()
                    .collect();
                let Some(&first) = reads.first() else {
                    continue;
                };
                if reads.iter().any(|&b| tree.idom[b] == usize::MAX) {
                    continue;
                }
                let mut at = reads.iter().fold(first, |a, &b| tree.common(a, b));
                // Up from the reads to `merge`: the edges they all lie below.
                while at != merge && at != 0 {
                    let above = tree.idom[at];
                    if let [from] = tree.preds[at][..]
                        && let Some(Term::CondBr(flag @ V::Inst(f), yes, no)) = self.blocks[from].term
                        && yes != no
                        && flag != c
                        && def[f as usize] != usize::MAX
                        && below(def[f as usize], p)
                        && {
                            let uni = uni.get_or_insert_with(|| self.wave_uniformity());
                            uni.at(self, flag, p) && self.is_uniform_flag(uni, &effects, flag)
                        }
                    {
                        found.push((p, flag, yes == at, enter));
                        break;
                    }
                    at = above;
                }
            }
        }
        for &(p, flag, read_on, enter) in &found {
            let Some(Term::CondBr(c, yes, no)) = self.blocks[p].term else {
                unreachable!("only conditions change")
            };
            // Enter on `c && flag == read_on`, or skip on `c || flag != read_on`.
            let term = if enter == read_on {
                flag
            } else {
                let on = self.bool(true);
                self.bin(p, Bin::Xor, flag, on)
            };
            let both = self.bin(p, if enter { Bin::And } else { Bin::Or }, c, term);
            self.blocks[p].term = Some(Term::CondBr(both, yes, no));
        }
        !found.is_empty()
    }

    /// Asks [`Module::optimise`] to run [`Module::expand_outer_loop`] on a program
    /// of `lanes` threads in one row, all in one wave.
    pub(crate) fn set_expand_outer_loop(&mut self, lanes: Option<u32>) {
        self.expand_lanes = lanes;
        self.expanded_threads = None;
    }

    /// The threads of a group [`Module::expand_outer_loop`] made, if it did.
    pub(crate) fn expanded_threads(&self) -> Option<u32> {
        self.expanded_threads
    }

    /// How often a loop with one counter runs: the counter starts at `init`, `next`
    /// is `counter + step`, and the loop is left once `cond` is `leave_on`. `None`
    /// past `most` times or for any other condition.
    fn trip_count(&self, counter: V, init: u32, next: V, step: u32, cond: V, leave_on: bool, most: u32) -> Option<u32> {
        let Some(&Op::Cmp(p @ pred::EQ..=pred::SLE, a, b)) = self.op_of(cond) else {
            return None;
        };
        let mut at = init;
        for trip in 1..=most {
            let then = at.wrapping_add(step);
            let value = |v: V| {
                if v == counter {
                    Some(u64::from(at))
                } else if v == next {
                    Some(u64::from(then))
                } else {
                    self.int_k(v).filter(|k| k.0 == 32).map(|k| k.1)
                }
            };
            if integer_compare(p, value(a)?, value(b)?, 32) == leave_on {
                return Some(trip);
            }
            at = then;
        }
        None
    }

    /// AMD, for the exposure histogram `fd465200`: its outer loop as threads.
    ///
    /// The group is one wave of `lanes` threads that zero their counters in shared
    /// memory, walk 8 rows of a tile each, one after the other, and add the counters
    /// up. With 8 times the threads, thread `n` takes row `n / lanes` of thread
    /// `n % lanes`; the first wave does what lies before and after the loop:
    ///
    /// ```text
    ///   if (n < lanes) { zero the counters }
    ///   GroupMemoryBarrierWithGroupSync();
    ///   { the loop's body, counter = init + n / lanes * step }
    ///   GroupMemoryBarrierWithGroupSync();
    ///   if (n < lanes) { add up, store }
    /// ```
    ///
    /// The sums in shared memory are the same in any order. Nothing changes unless
    /// all of this holds:
    /// - the entry block runs straight into the loop, and writes nothing but shared
    ///   memory, which it does not read;
    /// - the loop has one counter with constant bounds, runs exactly 8 times, is left at its latch alone, and carries nothing else;
    /// - it writes only by `atomicrmw add` on shared memory, reads none of it, uses
    ///   no result of an addition, and reads other memory through read-only views;
    /// - nothing computed in it is read behind it;
    /// - there is no lane, quad or derivative operation and no barrier anywhere, and
    ///   the flat thread index, read once, is all that is asked about the thread.
    fn expand_outer_loop(&mut self, lanes: u32) -> bool {
        const TRIPS: u32 = 8;
        if self.blocks.is_empty() || !lanes.is_power_of_two() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let def = self.defining_blocks(&tree);

        // The loop: entry -> head .. latch -> head | exit.
        let Some(Term::Br(head)) = self.blocks[0].term else {
            return false;
        };
        let latch = match tree.preds[head][..] {
            [0, l] | [l, 0] if l != 0 => l,
            _ => return false,
        };
        let Some(Term::CondBr(cond, yes, no)) = self.blocks[latch].term else {
            return false;
        };
        let (exit, leave_on) = match (yes == head, no == head) {
            (true, false) => (no, false),
            (false, true) => (yes, true),
            _ => return false,
        };
        if !Self::dominates(&tree.idom, head, latch)
            || tree.preds[exit][..] != [latch]
            || !self.blocks[exit].phis.is_empty()
        {
            return false;
        }
        let mut inside = vec![false; self.blocks.len()];
        inside[head] = true;
        let mut work = vec![latch];
        while let Some(b) = work.pop() {
            if !std::mem::replace(&mut inside[b], true) {
                work.extend(&tree.preds[b]);
            }
        }
        if inside[0] || inside[exit] {
            return false;
        }
        for &b in tree.order.iter().filter(|&&b| inside[b]) {
            let to = successors(self.blocks[b].term);
            if to.is_empty() || b != latch && to.iter().any(|&s| !inside[s]) {
                return false;
            }
        }

        // Its counter.
        let [counter] = self.blocks[head].phis[..] else {
            return false;
        };
        let Op::Phi(incoming) = &self.insts[counter as usize].op else {
            return false;
        };
        let from = |b: usize| incoming.iter().find(|x| x.1 == b).map(|x| x.0);
        let (Some(first), Some(next), 2) = (from(0), from(latch), incoming.len()) else {
            return false;
        };
        let Some((32, init)) = self.int_k(first) else {
            return false;
        };
        let step = match self.op_of(next) {
            Some(&Op::Bin(Bin::Add, a, b)) if a == V::Inst(counter) => self.int_k(b),
            Some(&Op::Bin(Bin::Add, a, b)) if b == V::Inst(counter) => self.int_k(a),
            _ => None,
        };
        let Some((32, step)) = step else {
            return false;
        };
        let (init, step) = (init as u32, step as u32);
        if self.trip_count(V::Inst(counter), init, next, step, cond, leave_on, TRIPS + 1) != Some(TRIPS) {
            return false;
        }

        // What every instruction does.
        let shared = |v: V| {
            let base = match self.op_of(v) {
                Some(&Op::Gep(_, base, _)) => base,
                _ => v,
            };
            matches!(base, V::Global(g) if self.globals[g as usize].space == 3)
        };
        let mut thread = None;
        let mut stores: Vec<u32> = Vec::new();
        let mut sums: HashSet<u32> = HashSet::new();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let op = &self.insts[i as usize].op;
                if let Op::Call(f, _) = op {
                    let Some(func) = self.funcs.get(*f as usize) else {
                        return false;
                    };
                    let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                    if name.starts_with("flattenedThreadIdInGroup") {
                        if b != 0 || thread.replace(i).is_some() {
                            return false;
                        }
                        continue;
                    }
                    let of_lanes = ["threadId", "wave", "quad", "deriv", "calculateLOD", "barrier"]
                        .iter()
                        .any(|p| name.starts_with(p));
                    let implicit = matches!(name.split('.').next(), Some("sample" | "sampleBias" | "sampleCmp" | "sampleCmpBias"));
                    if of_lanes || implicit || self.class(&effects, i) == Effect::Lanes {
                        return false;
                    }
                }
                let class = self.class(&effects, i);
                if b != 0 && !inside[b] || class == Effect::Pure {
                    continue;
                }
                match op {
                    Op::Store(at, _) if b == 0 && shared(*at) => stores.push(i),
                    Op::AtomicRmw(super::Rmw::Add, at, _) if b != 0 && shared(*at) => {
                        sums.insert(i);
                    }
                    Op::Call(_, args)
                        if class == Effect::Reads
                            && args.get(1).is_some_and(|&h| self.is_srv_handle(h)) => {}
                    _ => return false,
                }
            }
        }
        let Some(thread) = thread else {
            return false;
        };
        if stores.is_empty() || sums.is_empty() {
            return false;
        }

        // Who reads what, and how often.
        let mut uses = vec![0u32; self.insts.len()];
        let mut sound = true;
        {
            let mut read = |v: V, behind: bool| {
                if let V::Inst(i) = v {
                    uses[i as usize] += 1;
                    let d = def[i as usize];
                    sound &= d != usize::MAX && !sums.contains(&i) && !(behind && inside[d]);
                }
            };
            for &b in &tree.order {
                let behind = !inside[b];
                for &i in &self.blocks[b].phis {
                    if let Op::Phi(incoming) = &self.insts[i as usize].op {
                        incoming.iter().for_each(|&(v, _)| read(v, behind));
                    }
                }
                for &i in &self.blocks[b].body {
                    for_each_operand(&self.insts[i as usize].op, |v| read(v, behind));
                }
                if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                    read(c, behind);
                }
            }
        }
        if !sound {
            return false;
        }

        // The zeroing and the addresses only it reads move to a block of their own.
        let mut left = uses;
        let mut moves: HashSet<u32> = stores.into_iter().collect();
        for &i in self.blocks[0].body.iter().rev() {
            let op = &self.insts[i as usize].op;
            if i != thread
                && left[i as usize] == 0
                && !moves.contains(&i)
                && matches!(op, Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Gep(..))
            {
                moves.insert(i);
            }
            if moves.contains(&i) {
                for_each_operand(op, |v| {
                    if let V::Inst(x) = v {
                        left[x as usize] -= 1;
                    }
                });
            }
        }
        let (zeroing, mut body): (Vec<u32>, Vec<u32>) =
            std::mem::take(&mut self.blocks[0].body).into_iter().partition(|i| moves.contains(i));

        // The thread and the row it was, and is.
        let behind = body.iter().position(|&i| i == thread).expect("it stays") + 1;
        let rest = body.split_off(behind);
        self.blocks[0].body = body;
        let n = V::Inst(thread);
        let was = self.insts.len();
        let last = self.i32(lanes - 1);
        let lane = self.bin(0, Bin::And, n, last);
        let shift = self.i32(lanes.trailing_zeros());
        let trip = self.bin(0, Bin::LShr, n, shift);
        let mut row = if step.is_power_of_two() {
            let by = self.i32(step.trailing_zeros());
            self.bin(0, Bin::Shl, trip, by)
        } else {
            let by = self.i32(step);
            self.bin(0, Bin::Mul, trip, by)
        };
        if init != 0 {
            let base = self.i32(init);
            row = self.bin(0, Bin::Add, row, base);
        }
        let count = self.i32(lanes);
        let is_first = self.cmp(0, pred::IULT, n, count);
        self.blocks[0].body.extend(rest);
        for inst in &mut self.insts[..was] {
            map_operands(&mut inst.op, |v| match v {
                V::Inst(i) if i == thread => lane,
                V::Inst(i) if i == counter => row,
                _ => v,
            });
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                match *c {
                    V::Inst(i) if i == thread => *c = lane,
                    V::Inst(i) if i == counter => *c = row,
                    _ => {}
                }
            }
        }

        // The blocks around the loop's body, which runs once.
        let (zero, ready, summed, done) =
            (self.new_block(), self.new_block(), self.new_block(), self.new_block());
        self.blocks[zero].body = zeroing;
        self.blocks[0].term = Some(Term::CondBr(is_first, zero, ready));
        self.blocks[zero].term = Some(Term::Br(ready));
        self.blocks[head].phis.clear();
        let void = self.void();
        // A wait for the group with a shared-memory fence, as `lower::MEETING_MODE`.
        let mode = self.i32(1 | 8);
        for (b, term) in [(ready, Term::Br(head)), (summed, Term::CondBr(is_first, exit, done))] {
            self.emit_dx_op(b, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
            self.blocks[b].term = Some(term);
        }
        self.blocks[latch].term = Some(Term::Br(summed));
        self.blocks[done].term = Some(Term::Ret);
        self.expanded_threads = Some(lanes * TRIPS);
        true
    }

    /// T3: For exposure histogram `fd46520032208bed` (`@lds` `[2048 x i32]`,
    /// 64 threads × 32 bins), applies the bijective bank-conflict-free XOR
    /// swizzle `idx ^ ((idx >> 5) & 31)` to EVERY GEP into `@lds`.
    /// Eliminates 32-way LDS bank conflicts on init, accumulation, and reduction
    /// with zero extra LDS footprint and bit-identical output.
    fn swizzle_histogram_lds_banks(&mut self) -> bool {
        let Some(g_idx) = self.globals.iter().position(|g| {
            g.space == 3
                && matches!(
                    self.types.get(g.ty.0 as usize),
                    Some(TypeDef::Array(2048, elem))
                        if matches!(self.types.get(elem.0 as usize), Some(TypeDef::Int(32)))
                )
        }) else {
            return false;
        };
        let g_val = V::Global(g_idx as u32);
        // Safety check: EVERY live use of `g_val` must be a 2-index
        // `Op::Gep(_, g_val, [0, idx])` whose pointer only feeds `Load`,
        // `Store`, or `AtomicRmw` (no pointer escape).
        let mut geps: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[id as usize];
                let mut uses_g = false;
                for_each_operand(&inst.op, |v| {
                    if v == g_val {
                        uses_g = true;
                    }
                });
                if !uses_g {
                    continue;
                }
                let Op::Gep(_, ptr, indices) = &inst.op else {
                    return false;
                };
                if *ptr != g_val || indices.len() != 2 || self.int_k(indices[0]) != Some((32, 0)) {
                    return false;
                }
                geps.push(id);
            }
        }
        if geps.is_empty() {
            return false;
        }
        let gep_set: FxHashSet<u32> = geps.iter().copied().collect();
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[id as usize];
                let mut uses_gep = false;
                for_each_operand(&inst.op, |v| {
                    if let V::Inst(u) = v && gep_set.contains(&u) {
                        uses_gep = true;
                    }
                });
                if uses_gep && !matches!(inst.op, Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..)) {
                    return false;
                }
            }
        }
        let i32_ty = self.int(32);
        let c5 = self.i32(5);
        let c31 = self.i32(31);
        for blk in &mut self.blocks {
            let old = std::mem::take(&mut blk.body);
            let mut new_body = Vec::with_capacity(old.len());
            for id in old {
                if gep_set.contains(&id) {
                    let orig_idx = match &self.insts[id as usize].op {
                        Op::Gep(_, _, indices) => indices[1],
                        _ => unreachable!(),
                    };
                    let row_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32_ty,
                        op: Op::Bin(Bin::LShr, orig_idx, c5),
                    });
                    let rot_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32_ty,
                        op: Op::Bin(Bin::And, V::Inst(row_id), c31),
                    });
                    let swiz_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32_ty,
                        op: Op::Bin(Bin::Xor, orig_idx, V::Inst(rot_id)),
                    });
                    if let Op::Gep(_, _, ref mut indices) = self.insts[id as usize].op {
                        indices[1] = V::Inst(swiz_id);
                    }
                    new_body.push(row_id);
                    new_body.push(rot_id);
                    new_body.push(swiz_id);
                }
                new_body.push(id);
            }
            blk.body = new_body;
        }
        true
    }

    fn narrow_guarded_selects(&mut self) -> bool {
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let is_safe_passthrough = |id: u32, insts: &[Inst], funcs: &[Func]| -> bool {
            let eff = match &insts[id as usize].op {
                Op::Call(f, _) => effect(&funcs[*f as usize]),
                _ => Effect::Pure,
            };
            if eff != Effect::Pure {
                return false;
            }
            matches!(
                insts[id as usize].op,
                Op::Bin(b, ..) if !matches!(b, Bin::SDiv | Bin::UDiv | Bin::URem)
            ) || matches!(
                insts[id as usize].op,
                Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..)
            )
        };
        let mut dead_q = Vec::new();
        let drop_dead_uses = |dead_q: &mut Vec<u32>,
                              uses: &mut [u32],
                              insts: &[Inst],
                              funcs: &[Func]| {
            while let Some(d) = dead_q.pop() {
                let is_pure = match &insts[d as usize].op {
                    Op::Call(f, _) => effect(&funcs[*f as usize]) == Effect::Pure,
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    _ => true,
                };
                if !is_pure {
                    continue;
                }
                for_each_operand(&insts[d as usize].op, |v| {
                    if let V::Inst(op) = v
                        && uses[op as usize] > 0
                    {
                        uses[op as usize] -= 1;
                        if uses[op as usize] == 0 {
                            dead_q.push(op);
                        }
                    }
                });
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                if uses[id as usize] == 0 {
                    dead_q.push(id);
                }
            }
        }
        drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);

        let mut changed = false;
        let block_count = self.blocks.len();
        for b in (0..block_count).rev() {
            if !reached[b] {
                continue;
            }
            for idx in (0..self.blocks[b].body.len()).rev() {
                let s_id = self.blocks[b].body[idx];
                if uses[s_id as usize] == 0 {
                    continue;
                }
                let Op::Select(cond, t, f) = self.insts[s_id as usize].op else {
                    continue;
                };
                let mut stack = vec![(t, true), (f, false)];
                let mut seen = HashSet::new();
                while let Some((val, want)) = stack.pop() {
                    let V::Inst(u) = val else {
                        continue;
                    };
                    if uses[u as usize] != 1
                        || !seen.insert(u)
                        || !is_safe_passthrough(u, &self.insts, &self.funcs)
                    {
                        continue;
                    }
                    let mut op = self.insts[u as usize].op.clone();
                    let mut local_changed = false;
                    let mut next = Vec::new();
                    map_operands(&mut op, |v| {
                        if let V::Inst(s2) = v
                            && let Op::Select(c2, t2, f2) = self.insts[s2 as usize].op
                            && c2 == cond
                        {
                            let chosen = if want { t2 } else { f2 };
                            if chosen != v {
                                if uses[s2 as usize] > 0 {
                                    uses[s2 as usize] -= 1;
                                    if uses[s2 as usize] == 0 {
                                        dead_q.push(s2);
                                    }
                                }
                                if let V::Inst(cn) = chosen {
                                    uses[cn as usize] += 1;
                                }
                                drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);
                                local_changed = true;
                                next.push(chosen);
                                return chosen;
                            }
                        }
                        next.push(v);
                        v
                    });
                    if local_changed {
                        self.insts[u as usize].op = op;
                        changed = true;
                    }
                    for nv in next {
                        stack.push((nv, want));
                    }
                }
            }
        }
        changed
    }

    fn emit_dx_op(
        &mut self,
        block: usize,
        suffix: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let i32t = self.int(32);
        let mut params = Vec::with_capacity(args.len() + 1);
        params.push(i32t);
        for &a in args {
            params.push(self.type_of(a));
        }
        let fty = self.func_ty(ret, params);
        self.ptr(fty);
        let fn_v = self.function(&format!("dx.op.{suffix}"), fty, Some(attr), false);
        let mut call_args = Vec::with_capacity(args.len() + 1);
        call_args.push(self.i32(opcode));
        call_args.extend_from_slice(args);
        self.call(block, fn_v, call_args)
    }

    /// Per block, the one all lanes that leave its branch meet at again: its
    /// immediate post-dominator (`usize::MAX`: they need not meet, or never end).
    fn meeting_blocks(&self, tree: &Tree) -> Vec<usize> {
        const NONE: usize = usize::MAX;
        let n = self.blocks.len();
        // Postorder over the reversed edges, from behind every return (`n`).
        let ends: Vec<usize> =
            tree.order.iter().copied().filter(|&b| successors(self.blocks[b].term).is_empty()).collect();
        let before = |b: usize| if b == n { &ends[..] } else { &tree.preds[b][..] };
        let mut number = vec![NONE; n + 1];
        let mut seen = vec![false; n + 1];
        seen[n] = true;
        let (mut order, mut stack) = (Vec::new(), vec![(n, 0usize)]);
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match before(b).get(k) {
                Some(&p) if !std::mem::replace(&mut seen[p], true) => stack.push((p, 0)),
                Some(_) => {}
                None => {
                    number[b] = order.len();
                    order.push(b);
                    stack.pop();
                }
            }
        }
        let end = [n];
        let mut meet = vec![NONE; n + 1];
        meet[n] = n;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().rev().skip(1) {
                let to = successors(self.blocks[b].term);
                let after = if to.is_empty() { &end[..] } else { &to[..] };
                let mut new = NONE;
                for &s in after.iter().filter(|&&s| meet[s] != NONE) {
                    let mut at = s;
                    if new == NONE {
                        new = at;
                    }
                    while at != new {
                        if number[at] < number[new] {
                            at = meet[at];
                        } else {
                            new = meet[new];
                        }
                    }
                }
                if meet[b] != new {
                    meet[b] = new;
                    changed = true;
                }
            }
        }
        // (a way that never ends does not meet the others)
        for b in 0..n {
            if meet[b] == n || successors(self.blocks[b].term).iter().any(|&s| number[s] == NONE) {
                meet[b] = NONE;
            }
        }
        meet.truncate(n);
        meet
    }

    /// Computes which SSA values are guaranteed wave-uniform across all active lanes
    /// (where they are defined: [`Uniformity::at`] tells for a place they are read).
    fn wave_uniform_set(&self) -> Vec<bool> {
        self.wave_uniformity().values
    }

    /// Computes which SSA values are guaranteed wave-uniform across all active lanes,
    /// and which loops their lanes leave in different rounds.
    fn wave_uniformity(&self) -> Uniformity {
        let n_blocks = self.blocks.len();
        let mut uni = Uniformity {
            values: vec![false; self.insts.len()],
            def: vec![usize::MAX; self.insts.len()],
            loops: Vec::new(),
            around: vec![Vec::new(); n_blocks],
            apart: Vec::new(),
        };
        if n_blocks == 0 {
            return uni;
        }
        let tree = self.dominator_tree();
        let meet = self.meeting_blocks(&tree);
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in blk.phis.iter().chain(&blk.body) {
                uni.def[p as usize] = b;
            }
        }
        for &h in &tree.order {
            let tails: Vec<usize> =
                tree.preds[h].iter().copied().filter(|&t| Self::dominates(&tree.idom, h, t)).collect();
            if tails.is_empty() {
                continue;
            }
            let mut inside = vec![false; n_blocks];
            inside[h] = true;
            let mut work = tails;
            while let Some(b) = work.pop() {
                if !std::mem::replace(&mut inside[b], true) {
                    work.extend(&tree.preds[b]);
                }
            }
            let l = uni.loops.len() as u32;
            (0..n_blocks).filter(|&b| inside[b]).for_each(|b| uni.around[b].push(l));
            uni.loops.push(inside);
            uni.apart.push(false);
        }
        // Per conditional branch: the blocks its lanes run before they meet again.
        // `None`: they need not meet.
        let arms: Vec<Option<Vec<usize>>> = (0..n_blocks)
            .map(|x| {
                let Some(Term::CondBr(_, t, f)) = self.blocks[x].term else {
                    return None;
                };
                if tree.idom[x] == usize::MAX || meet[x] == usize::MAX {
                    return None;
                }
                let mut seen = vec![false; n_blocks];
                seen[meet[x]] = true;
                let (mut arms, mut work) = (Vec::new(), vec![t, f]);
                while let Some(b) = work.pop() {
                    if !std::mem::replace(&mut seen[b], true) {
                        arms.push(b);
                        work.extend(&successors(self.blocks[b].term)[..]);
                    }
                }
                Some(arms)
            })
            .collect();
        // Per edge into a join: the blocks between it and where its lanes were last
        // together (the join itself for a back edge, else its dominator).
        let mut regions: FxHashMap<(usize, usize), Option<(usize, Vec<usize>)>> = FxHashMap::default();
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                let Op::Phi(incoming) = &self.insts[p as usize].op else {
                    continue;
                };
                for &(_, pred) in incoming {
                    regions.entry((b, pred)).or_insert_with(|| {
                        if b == 0 || pred >= n_blocks || tree.idom[pred] == usize::MAX {
                            return None;
                        }
                        let stop = if Self::dominates(&tree.idom, b, pred) { b } else { tree.idom[b] };
                        let mut visited = vec![false; n_blocks];
                        visited[pred] = true;
                        let (mut region, mut work) = (vec![pred], vec![pred]);
                        while let Some(x) = work.pop() {
                            if x == stop {
                                continue;
                            }
                            if x == 0 {
                                return None;
                            }
                            for &p in &tree.preds[x] {
                                if !std::mem::replace(&mut visited[p], true) {
                                    region.push(p);
                                    work.push(p);
                                }
                            }
                        }
                        region.sort_unstable();
                        Some((stop, region))
                    });
                }
            }
        }
        // Whether every lane that comes to `b` over its edge from `pred` does so with
        // all the lanes it was last together with.
        let together = |b: usize, pred: usize, uni: &Uniformity| -> bool {
            let Some(Some((stop, region))) = regions.get(&(b, pred)) else {
                return false;
            };
            region.iter().all(|&x| {
                let Some(Term::CondBr(c, ..)) = self.blocks[x].term else {
                    return true;
                };
                if uni.at(self, c, x) {
                    return true;
                }
                // `x == stop == b` is a loop's header reached over its own back edge:
                // its lanes part and meet as in any other block of the loop. `stop`
                // before a forward edge picks the edge itself, as `pred` does.
                if x == pred || (x == *stop && *stop != b) {
                    return false;
                }
                // They meet again on the way, and until then none leaves the loop,
                // turns back early or goes to `b` over another edge.
                arms[x].as_ref().is_some_and(|arms| {
                    arms.iter().all(|u| u != stop && region.binary_search(u).is_ok())
                })
            })
        };
        let op_uniform = |id: u32, uni: &Uniformity| -> bool {
            let b = uni.def[id as usize];
            let is_u = |v: V| uni.at(self, v, b);
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v),
                Op::Select(c, t, f) => {
                    (is_u(*t) && is_u(*f))
                        && (is_u(*c)
                            || self.wave_rlf_arg(*t) == Some(*f)
                            || self.wave_rlf_arg(*f) == Some(*t))
                }
                Op::Phi(incoming) => {
                    incoming.iter().all(|&(v, _)| is_u(v))
                        && incoming.iter().all(|&(_, pred)| together(b, pred, uni))
                }
                Op::Call(f, args) => {
                    let Some(func) = self.funcs.get(*f as usize) else {
                        return false;
                    };
                    let name = func.name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if short.starts_with("groupId.")
                        || short.starts_with("waveReadLaneFirst.")
                        || short.starts_with("waveActiveAllEqual.")
                        || short.starts_with("waveActiveOp.")
                        || short.starts_with("waveActiveBit.")
                        || short == "waveAnyTrue"
                        || short == "waveAllTrue"
                        || short == "waveActiveBallot"
                        || short == "createHandleFromBinding"
                    {
                        true
                    } else if short.starts_with("cbufferLoadLegacy.") {
                        args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&row| is_u(row))
                    } else if short == "createHandleFromHeap" {
                        args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            || args.get(1).is_some_and(|&idx| is_u(idx))
                    } else if short == "annotateHandle" {
                        args.get(1).is_some_and(|&h| is_u(h))
                    } else if short.starts_with("waveReadLaneAt.") {
                        args.get(2).is_some_and(|&lane| is_u(lane))
                    } else if short.starts_with("rawBufferLoad.") {
                        self.raw_srv_load(id).is_some()
                            && args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&idx| is_u(idx))
                            && args.get(3).is_none_or(|&off| {
                                matches!(
                                    off,
                                    V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                ) || is_u(off)
                            })
                    } else if short.starts_with("bufferLoad.")
                        || short.starts_with("textureLoad.")
                        || short.starts_with("textureGather.")
                        || short.starts_with("textureGatherCmp.")
                        || short.starts_with("sampleLevel.")
                        || short.starts_with("sampleCmpLevelZero.")
                    {
                        args.get(1).is_some_and(|&h| self.is_srv_handle(h) && is_u(h))
                            && args.iter().skip(2).all(|&a| {
                                matches!(
                                    a,
                                    V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                ) || is_u(a)
                            })
                    } else if short.starts_with("unary.")
                        || short.starts_with("unaryBits.")
                        || short.starts_with("binary.")
                        || short.starts_with("tertiary.")
                        || short.starts_with("isSpecialFloat.")
                        || short.starts_with("dot")
                    {
                        args.iter().skip(1).all(|&a| is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        // Only what still stands in a reached block: an instruction that left its block
        // keeps the function number it had before `drop_unused_functions`, which
        // may name another function by now, or none.
        let mut live: Vec<u32> = tree
            .order
            .iter()
            .flat_map(|&b| self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied())
            .collect();
        live.sort_unstable();
        for &id in &live {
            if matches!(
                self.insts[id as usize].op,
                Op::Bin(..)
                    | Op::Cmp(..)
                    | Op::Cast(..)
                    | Op::Extract(..)
                    | Op::Select(..)
                    | Op::Phi(..)
                    | Op::Call(..)
            ) {
                uni.values[id as usize] = true;
            }
        }
        loop {
            let mut changed = false;
            for &id in &live {
                if uni.values[id as usize] && !op_uniform(id, &uni) {
                    uni.values[id as usize] = false;
                    changed = true;
                }
            }
            for l in 0..uni.loops.len() {
                let inside = &uni.loops[l];
                let apart = uni.apart[l]
                    || tree.order.iter().any(|&x| {
                        let Some(Term::CondBr(c, ..)) = self.blocks[x].term else {
                            return false;
                        };
                        inside[x]
                            && !uni.at(self, c, x)
                            && arms[x].as_ref().is_none_or(|arms| {
                                !inside[meet[x]] || arms.iter().any(|&u| !inside[u])
                            })
                    });
                if apart != uni.apart[l] {
                    uni.apart[l] = apart;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        uni
    }

    /// Scans surviving instructions across all reachable blocks for any DXIL op
    /// rejected by FastMesh vertex mode (called post-DCE so dead ops that only
    /// fed skipped primitive exports or `SetMeshOutputCounts` do not falsely refuse).
    pub(crate) fn first_vertex_refusal(
        &self,
        classify: fn(&str) -> Option<&'static str>,
    ) -> Option<&'static str> {
        let tree = self.dominator_tree();
        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                if let Op::Call(f, _) = &self.insts[id as usize].op {
                    let name = self.funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if let Some(why) = classify(short) {
                        return Some(why);
                    }
                }
            }
        }
        None
    }

    /// Sinks FastMesh VS entry-block `dx.op.storeOutput.*` seed writes out of
    /// block 0 into cold uncovered return/else blocks so output VGPRs are NOT
    /// held live across the entire vertex shader body on active vertices.
    fn sink_vs_output_seeds(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let store_slot = |m: &Module, id: u32| -> Option<u32> {
            let Op::Call(f, args) = &m.insts[id as usize].op else {
                return None;
            };
            if !m.funcs[*f as usize].name.starts_with("dx.op.storeOutput.") {
                return None;
            }
            if args.len() < 5 {
                return None;
            }
            let (_, out_id) = m.int_k(args[1])?;
            let (_, row) = m.int_k(args[2])?;
            let (_, col) = m.int_k(args[3])?;
            if row == 0 && out_id < 32 && col < 4 {
                Some((out_id as u32) * 4 + (col as u32))
            } else {
                None
            }
        };
        let mut entry_seeds: Vec<(u32, u32)> = Vec::new();
        for &id in &self.blocks[0].body {
            if let Some(slot) = store_slot(self, id) {
                entry_seeds.push((id, slot));
            }
        }
        if entry_seeds.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut reachable = vec![false; n];
        for &b in &tree.order {
            reachable[b] = true;
        }
        let mut blk_gen = vec![0u128; n];
        for &b in &tree.order {
            if b == 0 {
                continue;
            }
            let mut mask = 0u128;
            for &id in &self.blocks[b].body {
                if let Some(slot) = store_slot(self, id) {
                    mask |= 1u128 << slot;
                }
            }
            blk_gen[b] = mask;
        }
        let mut must_out = vec![0u128; n];
        let mut may_out = vec![0u128; n];
        let all_bits = u128::MAX;
        for &b in &tree.order {
            if b != 0 {
                must_out[b] = all_bits;
            }
        }
        loop {
            let mut changed = false;
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                let mut must_in = all_bits;
                let mut may_in = 0u128;
                let mut any_pred = false;
                for &p in &tree.preds[b] {
                    if p < n && reachable[p] {
                        any_pred = true;
                        must_in &= must_out[p];
                        may_in |= may_out[p];
                    }
                }
                if !any_pred {
                    must_in = 0;
                }
                let nmust = must_in | blk_gen[b];
                let nmay = may_in | blk_gen[b];
                if nmust != must_out[b] || nmay != may_out[b] {
                    must_out[b] = nmust;
                    may_out[b] = nmay;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let ret_blocks: Vec<usize> = tree
            .order
            .iter()
            .copied()
            .filter(|&b| matches!(self.blocks[b].term, Some(Term::Ret)))
            .collect();
        if ret_blocks.is_empty() || ret_blocks.contains(&0) {
            return false;
        }

        let mut remove_ids: Vec<u32> = Vec::new();
        let mut ret_sinks: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
        let mut edge_sinks: FxHashMap<(usize, usize), Vec<u32>> = FxHashMap::default();

        let all_body_writes: u128 = blk_gen.iter().copied().fold(0u128, |a, b| a | b);
        for &(seed_id, slot) in &entry_seeds {
            let bit = 1u128 << slot;
            // Only sink true seed writes that are actually overwritten on a
            // hot non-entry path (FastMesh VS entry seeds); never delay a
            // regular single-write output computed in entry.
            if all_body_writes & bit == 0 {
                continue;
            }
            let mut plan_rets: Vec<usize> = Vec::new();
            let mut plan_edges: Vec<(usize, usize)> = Vec::new();
            let mut ok = true;
            for &r in &ret_blocks {
                if must_out[r] & bit != 0 {
                    continue;
                }
                if may_out[r] & bit == 0 {
                    plan_rets.push(r);
                    continue;
                }
                if blk_gen[r] & bit != 0 {
                    ok = false;
                    break;
                }
                for &u in &tree.preds[r] {
                    if u >= n || !reachable[u] {
                        continue;
                    }
                    if must_out[u] & bit != 0 {
                        continue;
                    }
                    if may_out[u] & bit == 0 {
                        plan_edges.push((u, r));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            remove_ids.push(seed_id);
            for r in plan_rets {
                ret_sinks.entry(r).or_default().push(seed_id);
            }
            for e in plan_edges {
                edge_sinks.entry(e).or_default().push(seed_id);
            }
        }
        if remove_ids.is_empty() {
            return false;
        }

        self.blocks[0].body.retain(|id| !remove_ids.contains(id));

        for (r, seeds) in ret_sinks {
            for seed_id in seeds {
                let cloned = self.insts[seed_id as usize].clone();
                let new_id = self.insts.len() as u32;
                self.insts.push(cloned);
                self.blocks[r].body.push(new_id);
            }
        }

        for ((u, r), seeds) in edge_sinks {
            let else_bb = self.blocks.len();
            let mut body = Vec::with_capacity(seeds.len());
            for seed_id in seeds {
                let cloned = self.insts[seed_id as usize].clone();
                let new_id = self.insts.len() as u32;
                self.insts.push(cloned);
                body.push(new_id);
            }
            self.blocks.push(super::Block {
                phis: Vec::new(),
                body,
                term: Some(Term::Br(r)),
            });
            match self.blocks[u].term {
                Some(Term::Br(ref mut t)) if *t == r => *t = else_bb,
                Some(Term::CondBr(_, ref mut t, ref mut f)) => {
                    if *t == r {
                        *t = else_bb;
                    }
                    if *f == r {
                        *f = else_bb;
                    }
                }
                _ => {}
            }
            for &phi_id in &self.blocks[r].phis {
                if let Op::Phi(ref mut arms) = self.insts[phi_id as usize].op {
                    for (_, pred) in arms.iter_mut() {
                        if *pred == u {
                            *pred = else_bb;
                        }
                    }
                }
            }
        }
        true
    }

    /// Eliminates `dx.op.waveReadLaneFirst.*(v)` when `v` is provably wave-uniform,
    /// and clears `nonUniformIndex` on `dx.op.createHandleFromHeap` when its index is
    /// provably wave-uniform.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        let uni = self.wave_uniformity();
        // Keep `nonUniformIndex = true` on handles that feed `dx.op.getDimensions`
        // (directly or via `annotateHandle`) to prevent AMD `amdxc64.dll+0x861b9f` crashes.
        let mut keep_nu = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &id in &blk.body {
                let Some(inst) = self.insts.get(id as usize) else { continue };
                if let Op::Call(f, args) = &inst.op
                    && self.funcs.get(*f as usize).is_some_and(|func| func.name == "dx.op.getDimensions")
                    && let Some(&V::Inst(mut h)) = args.get(1)
                {
                    if let Some(slot) = keep_nu.get_mut(h as usize) {
                        *slot = true;
                    }
                    if let Some(h_inst) = self.insts.get(h as usize)
                        && let Op::Call(af, aargs) = &h_inst.op
                        && self.funcs.get(*af as usize).is_some_and(|func| func.name == "dx.op.annotateHandle")
                        && let Some(&V::Inst(inner)) = aargs.get(1)
                    {
                        h = inner;
                        if let Some(slot) = keep_nu.get_mut(h as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut clear_nu: Vec<usize> = Vec::new();
        let mut any_repl = false;
        // (a read that left its block would be found again each round, and keep
        // `optimise` going for all of them)
        for id in self.blocks.iter().flat_map(|blk| blk.body.iter().map(|&id| id as usize)) {
            let is_u = |v: V| uni.at(self, v, uni.def[id]);
            if let Op::Call(f, args) = &self.insts[id].op {
                let Some(func) = self.funcs.get(*f as usize) else {
                    continue;
                };
                let name = func.name.as_str();
                if name.starts_with("dx.op.waveReadLaneFirst.")
                    && args
                        .first()
                        .is_some_and(|&op| self.int_k(op) == Some((32, 118)))
                    && let Some(&arg) = args.get(1)
                    && is_u(arg)
                {
                    repl[id] = Some(arg);
                    any_repl = true;
                } else if name == "dx.op.createHandleFromHeap"
                    && !keep_nu[id]
                    && let Some(&idx) = args.get(1)
                    && let Some(&nu) = args.get(3)
                    && self.int_k(nu) == Some((1, 1))
                    && is_u(idx)
                {
                    clear_nu.push(id);
                }
            }
        }
        if !any_repl && clear_nu.is_empty() {
            return false;
        }
        if !clear_nu.is_empty() {
            let f_false = self.bool(false);
            for id in clear_nu {
                if let Op::Call(_, ref mut args) = self.insts[id].op {
                    args[3] = f_false;
                }
            }
        }
        if any_repl {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| resolve(&repl, v));
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        true
    }

    fn wave_rlf_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self
            .funcs
            .get(*f as usize)
            .is_some_and(|func| func.name.starts_with("dx.op.waveReadLaneFirst."))
            && args
                .first()
                .is_some_and(|&op| self.int_k(op) == Some((32, 118)))
        {
            args.get(1).copied()
        } else {
            None
        }
    }

    /// Checks that `rlf_v`, after replacing `dx.op.waveReadLaneFirst(118, arg)`
    /// calls inside `hdr` with `arg`, is structurally equal to loop-invariant `inv_v`.
    fn strip_rlf_eq(&self, in_hdr: &[bool], rlf_v: V, inv_v: V, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(arg) = self.wave_rlf_arg(rlf_v) {
            return self.strip_rlf_eq(in_hdr, arg, inv_v, depth + 1);
        }
        if let V::Inst(ri) = rlf_v
            && let Op::Select(_, t, f) = &self.insts[ri as usize].op
            && (self.wave_rlf_arg(*t) == Some(*f) || self.wave_rlf_arg(*f) == Some(*t))
        {
            let inner = if self.wave_rlf_arg(*t) == Some(*f) {
                *f
            } else {
                *t
            };
            return self.strip_rlf_eq(in_hdr, inner, inv_v, depth + 1);
        }
        if let (Some(ka), Some(kb)) = (self.int_k(rlf_v), self.int_k(inv_v)) {
            return ka == kb;
        }
        if let V::Inst(ri) = rlf_v
            && !in_hdr[ri as usize]
        {
            return rlf_v == inv_v;
        }
        let (V::Inst(ri), V::Inst(ii)) = (rlf_v, inv_v) else {
            return rlf_v == inv_v;
        };
        if in_hdr[ii as usize] {
            return false;
        }
        match (&self.insts[ri as usize].op, &self.insts[ii as usize].op) {
            (Op::Cast(ca, xa), Op::Cast(cb, xb)) => {
                ca == cb && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Extract(xa, ia), Op::Extract(xb, ib)) => {
                ia == ib && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Bin(oa, la, ra), Op::Bin(ob, lb, rb)) if oa == ob => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(oa, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Cmp(pa, la, ra), Op::Cmp(pb, lb, rb)) if pa == pb => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(
                    *pa,
                    pred::EQ | pred::NE | pred::OEQ | pred::ONE | pred::UEQ | pred::UNE
                ) && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Select(ca, ta, fa), Op::Select(cb, tb, fb)) => {
                self.strip_rlf_eq(in_hdr, *ca, *cb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ta, *tb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *fa, *fb, depth + 1)
            }
            _ => false,
        }
    }

    fn flatten_bool_and(&self, v: V, out: &mut Vec<V>, depth: u8) {
        if depth < 16
            && let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b) = self.insts[id as usize].op
        {
            self.flatten_bool_and(a, out, depth + 1);
            self.flatten_bool_and(b, out, depth + 1);
            return;
        }
        out.push(v);
    }

    fn collect_negated_conjuncts(&self, v: V, out: &mut Vec<V>, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        let V::Inst(id) = v else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Xor, a, b) => {
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                    true
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                    true
                } else {
                    false
                }
            }
            Op::Select(cond, t, f) if self.int_k(f) == Some((1, 1)) => {
                self.flatten_bool_and(cond, out, 0);
                self.collect_negated_conjuncts(t, out, depth + 1)
            }
            Op::Select(cond, t, f) if self.int_k(t) == Some((1, 1)) => {
                let V::Inst(cid) = cond else { return false };
                let Op::Bin(Bin::Xor, a, b) = self.insts[cid as usize].op else {
                    return false;
                };
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                } else {
                    return false;
                }
                self.collect_negated_conjuncts(f, out, depth + 1)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.collect_negated_conjuncts(a, out, depth + 1)
                    && self.collect_negated_conjuncts(b, out, depth + 1)
            }
            _ => false,
        }
    }

    /// [`FOLD`]: collapses single-block `dx.op.waveReadLaneFirst` waterfall
    /// self-loops whose match payload is loop-invariant (pure ALU / reads) and
    /// whose match condition compares `waveReadLaneFirst`-scalarized tuple words
    /// against the lane's own pre-loop tuple over `>= 64` iterations.
    fn collapse_invariant_wave_waterfalls(&mut self) -> bool {
        let n_blocks = self.blocks.len();
        if n_blocks < 3 {
            return false;
        }
        let effects = self.effects();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        let uses = self.instruction_uses();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;

        for hdr in 1..n_blocks {
            if preds[hdr].len() != 2 {
                continue;
            }
            let pre = if preds[hdr][0] == hdr && preds[hdr][1] != hdr {
                preds[hdr][1]
            } else if preds[hdr][1] == hdr && preds[hdr][0] != hdr {
                preds[hdr][0]
            } else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == hdr) {
                continue;
            }
            let Some(Term::CondBr(cond_v, t_blk, f_blk)) = self.blocks[hdr].term else {
                continue;
            };
            let (cont_on_true, exit_b) = if t_blk == hdr && f_blk != hdr {
                (true, f_blk)
            } else if f_blk == hdr && t_blk != hdr {
                (false, t_blk)
            } else {
                continue;
            };
            if self.blocks[hdr].phis.is_empty() {
                continue;
            }

            // Ensure no writes or unsupported wave/quad ops inside `hdr`.
            let effects_ok = self.blocks[hdr].body.iter().all(|&id| {
                match self.class(&effects, id) {
                    Effect::Pure | Effect::Reads => true,
                    Effect::Lanes => self.wave_rlf_arg(V::Inst(id)).is_some(),
                    Effect::Writes => false,
                }
            });
            if !effects_ok {
                continue;
            }

            let mut in_hdr = vec![false; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                in_hdr[id as usize] = true;
            }

            let two_arm = |phi_id: u32| -> Option<(V, V)> {
                let Op::Phi(inc) = &self.insts[phi_id as usize].op else {
                    return None;
                };
                if inc.len() != 2 {
                    return None;
                }
                if inc[0].1 == pre && inc[1].1 == hdr {
                    Some((inc[0].0, inc[1].0))
                } else if inc[1].1 == pre && inc[0].1 == hdr {
                    Some((inc[1].0, inc[0].0))
                } else {
                    None
                }
            };

            let mut counter: Option<(u32, u32, u32)> = None;
            let mut acc_phis: Vec<(u32, u32)> = Vec::new();
            let mut match_cond: Option<V> = None;
            let mut phis_ok = true;
            for &phi_id in &self.blocks[hdr].phis {
                let Some((pre_v, back_v)) = two_arm(phi_id) else {
                    phis_ok = false;
                    break;
                };
                if let Some((w, 0)) = self.int_k(pre_v)
                    && let V::Inst(next_id) = back_v
                    && in_hdr[next_id as usize]
                    && let Op::Bin(Bin::Add, a, b) = self.insts[next_id as usize].op
                    && ((a == V::Inst(phi_id) && self.int_k(b) == Some((w, 1)))
                        || (b == V::Inst(phi_id) && self.int_k(a) == Some((w, 1))))
                {
                    if counter.is_some() {
                        phis_ok = false;
                        break;
                    }
                    counter = Some((phi_id, w, next_id));
                    continue;
                }
                let V::Inst(upd_id) = back_v else {
                    phis_ok = false;
                    break;
                };
                let Op::Select(sel_c, _, sel_f) = self.insts[upd_id as usize].op else {
                    phis_ok = false;
                    break;
                };
                if !in_hdr[upd_id as usize] || sel_f != V::Inst(phi_id) {
                    phis_ok = false;
                    break;
                }
                match match_cond {
                    None => match_cond = Some(sel_c),
                    Some(prev_c) if prev_c == sel_c => {}
                    Some(_) => {
                        phis_ok = false;
                        break;
                    }
                }
                acc_phis.push((phi_id, upd_id));
            }
            if !phis_ok {
                continue;
            }
            let Some((i_phi, cnt_w, i_next)) = counter else {
                continue;
            };
            if acc_phis.is_empty() != match_cond.is_none() {
                continue;
            }

            let V::Inst(cond_id) = cond_v else {
                continue;
            };
            let is_bound = |v: V| -> bool {
                let V::Inst(id) = v else { return false };
                let Op::Cmp(p, x, y) = self.insts[id as usize].op else {
                    return false;
                };
                let next_v = V::Inst(i_next);
                if cont_on_true {
                    match (p, x == next_v, y == next_v) {
                        (pred::IULT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IUGT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                } else {
                    match (p, x == next_v, y == next_v) {
                        (pred::IUGE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IULE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                }
            };
            let mut conjs = Vec::new();
            let mut branch_ok = false;
            match self.insts[cond_id as usize].op {
                Op::Bin(Bin::And, ca, cb) if cont_on_true => {
                    let no_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let (Some(no_match), Some(mc)) = (no_match, match_cond) {
                        self.flatten_bool_and(mc, &mut conjs, 0);
                        let mut neg_conjs = Vec::new();
                        if self.collect_negated_conjuncts(no_match, &mut neg_conjs, 0)
                            && conjs.len() == neg_conjs.len()
                            && conjs.iter().all(|c| neg_conjs.contains(c))
                            && neg_conjs.iter().all(|c| conjs.contains(c))
                        {
                            branch_ok = true;
                        }
                    }
                }
                Op::Bin(Bin::Or, ca, cb) if !cont_on_true => {
                    let pos_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let Some(pm) = pos_match {
                        self.flatten_bool_and(pm, &mut conjs, 0);
                        if let Some(mc) = match_cond {
                            let mut mc_conjs = Vec::new();
                            self.flatten_bool_and(mc, &mut mc_conjs, 0);
                            branch_ok = conjs.len() == mc_conjs.len()
                                && conjs.iter().all(|c| mc_conjs.contains(c))
                                && mc_conjs.iter().all(|c| conjs.contains(c));
                        } else {
                            branch_ok = !conjs.is_empty();
                        }
                    }
                }
                _ => {}
            }
            if !branch_ok {
                continue;
            }

            let conjuncts_ok = conjs.iter().all(|&c| {
                let V::Inst(cid) = c else { return false };
                let Op::Cmp(pred::EQ, lhs, rhs) = self.insts[cid as usize].op else {
                    return false;
                };
                let inv_lhs = !matches!(lhs, V::Inst(i) if in_hdr[i as usize]);
                let inv_rhs = !matches!(rhs, V::Inst(i) if in_hdr[i as usize]);
                (inv_rhs && self.strip_rlf_eq(&in_hdr, lhs, rhs, 0))
                    || (inv_lhs && self.strip_rlf_eq(&in_hdr, rhs, lhs, 0))
            });
            if !conjuncts_ok {
                continue;
            }

            if uses[i_phi as usize] != 1
                || acc_phis.iter().any(|&(acc, _)| uses[acc as usize] != 1)
            {
                continue;
            }

            let mut is_upd = vec![false; self.insts.len()];
            let mut roots = Vec::new();
            for &(_, upd_id) in &acc_phis {
                is_upd[upd_id as usize] = true;
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                roots.push(val_m);
            }
            let mut ext_uses = vec![0u32; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                ext_uses[id as usize] = uses[id as usize];
            }
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && in_hdr[u as usize]
                    {
                        ext_uses[u as usize] -= 1;
                    }
                });
            }
            if let Term::CondBr(V::Inst(c), _, _) = self.blocks[hdr].term.unwrap()
                && in_hdr[c as usize]
            {
                ext_uses[c as usize] -= 1;
            }
            if ext_uses[i_phi as usize] != 0
                || ext_uses[i_next as usize] != 0
                || acc_phis
                    .iter()
                    .any(|&(acc, _)| ext_uses[acc as usize] != 0)
            {
                continue;
            }
            for &id in &self.blocks[hdr].body {
                if !is_upd[id as usize] && ext_uses[id as usize] > 0 {
                    roots.push(V::Inst(id));
                }
            }

            let mut hoist_mark = vec![false; self.insts.len()];
            let mut stack = roots;
            let mut payload_ok = true;
            while let Some(v) = stack.pop() {
                let V::Inst(id) = v else { continue };
                if !in_hdr[id as usize] || hoist_mark[id as usize] {
                    continue;
                }
                if matches!(self.insts[id as usize].op, Op::Phi(..))
                    || is_upd[id as usize]
                    || matches!(self.class(&effects, id), Effect::Lanes | Effect::Writes)
                {
                    payload_ok = false;
                    break;
                }
                hoist_mark[id as usize] = true;
                for_each_operand(&self.insts[id as usize].op, |op| stack.push(op));
            }
            if !payload_ok {
                continue;
            }

            let hoisted: Vec<u32> = self.blocks[hdr]
                .body
                .iter()
                .copied()
                .filter(|&id| hoist_mark[id as usize])
                .collect();
            self.blocks[pre].body.extend(hoisted);
            for &(_, upd_id) in &acc_phis {
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                repl[upd_id as usize] = Some(val_m);
            }

            self.blocks[pre].term = Some(Term::Br(exit_b));
            for &phi_id in &self.blocks[exit_b].phis {
                if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                    for (_, b) in inc.iter_mut() {
                        if *b == hdr {
                            *b = pre;
                        }
                    }
                }
            }
            self.blocks[hdr].phis.clear();
            self.blocks[hdr].body.clear();
            self.blocks[hdr].term = Some(Term::Ret);
            preds[hdr].clear();
            preds[exit_b].retain(|&p| p != hdr);
            preds[exit_b].push(pre);
            any = true;
        }

        if !any {
            return false;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| resolve(&repl, v));
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }

    /// Rewrites linear 176-byte interval scan loops (`[start, start + len)`
    /// covering `tid`) into a 32-lane wave-cooperative scan.
    fn rewrite_interval_scan_loops(&mut self) -> bool {
        if self.blocks.len() < 5
            || !self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.rawBufferLoad."))
        {
            return false;
        }
        let uni = self.wave_uniformity();
        let is_u = |v: V, b: usize| uni.at(self, v, b);
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let match_add_one = |insts: &[Inst], v: V| -> Option<u32> {
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Add, a, b) = insts[id as usize].op else {
                return None;
            };
            if self.int_k(b) == Some((32, 1))
                && let V::Inst(p) = a
            {
                Some(p)
            } else if self.int_k(a) == Some((32, 1))
                && let V::Inst(p) = b
            {
                Some(p)
            } else {
                None
            }
        };

        let match_exit_cmp = |insts: &[Inst], v: V| -> Option<(u32, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred, a, b) = insts[id as usize].op else {
                return None;
            };
            match pred {
                pred::IUGE => Some((match_add_one(insts, a)?, b)),
                pred::IULE => Some((match_add_one(insts, b)?, a)),
                _ => None,
            }
        };

        let match_bound_cmp = |insts: &[Inst], v: V| -> Option<(bool, V, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred, a, b) = insts[id as usize].op else {
                return None;
            };
            match pred {
                pred::IULE => Some((true, a, b)),
                pred::IUGE => Some((true, b, a)),
                pred::IUGT => Some((false, a, b)),
                pred::IULT => Some((false, b, a)),
                _ => None,
            }
        };

        struct Match {
            pre_blk: usize,
            hdr: usize,
            latch_blk: usize,
            found_blk: usize,
            miss_blk: usize,
            join_blk: usize,
            res_phi: u32,
            handle: V,
            base: V,
            count: V,
            cap: Option<u32>,
            tid: V,
        }

        let mut matches = Vec::new();
        for hdr in 0..n {
            if tree.preds.get(hdr).is_none_or(|p| p.len() != 2) {
                continue;
            }
            let Some(Term::CondBr(V::Inst(hit_id), found_blk, latch_blk)) = self.blocks[hdr].term
            else {
                continue;
            };
            if found_blk >= n
                || latch_blk >= n
                || found_blk == hdr
                || latch_blk == hdr
                || found_blk == latch_blk
                || tree.preds[latch_blk] != [hdr]
                || tree.preds[found_blk] != [hdr]
            {
                continue;
            }
            let Some(Term::CondBr(V::Inst(exit_id), miss_blk, back)) =
                self.blocks[latch_blk].term
            else {
                continue;
            };
            if back != hdr || miss_blk >= n || tree.preds[miss_blk] != [latch_blk] {
                continue;
            }
            if !self.blocks[found_blk].body.is_empty() || !self.blocks[miss_blk].body.is_empty() {
                continue;
            }
            let (Some(Term::Br(j1)), Some(Term::Br(j2))) =
                (self.blocks[found_blk].term, self.blocks[miss_blk].term)
            else {
                continue;
            };
            if j1 != j2
                || j1 >= n
                || (tree.preds[j1] != [found_blk, miss_blk]
                    && tree.preds[j1] != [miss_blk, found_blk])
            {
                continue;
            }
            let join_blk = j1;
            if self.blocks[join_blk].phis.len() != 1 {
                continue;
            }
            let res_phi = self.blocks[join_blk].phis[0];
            let Op::Phi(ref join_inc) = self.insts[res_phi as usize].op else {
                continue;
            };
            let mut found_v = None;
            let mut miss_is_neg1 = false;
            for &(v, b) in join_inc {
                if b == found_blk {
                    found_v = Some(v);
                } else if b == miss_blk {
                    miss_is_neg1 = self.int_k(v) == Some((32, 0xffff_ffff));
                }
            }
            let Some(V::Inst(match_id)) = found_v else {
                continue;
            };
            if !miss_is_neg1 {
                continue;
            }
            let pre_blk = if tree.preds[hdr][0] == latch_blk {
                tree.preds[hdr][1]
            } else {
                tree.preds[hdr][0]
            };
            if !matches!(self.blocks[pre_blk].term, Some(Term::Br(b)) if b == hdr) {
                continue;
            }

            let Op::Bin(Bin::Add, ma, mb) = self.insts[match_id as usize].op else {
                continue;
            };
            let is_zero_inc_phi = |p: u32| -> bool {
                if !self.blocks[hdr].phis.contains(&p) {
                    return false;
                }
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    return false;
                };
                let mut z = false;
                let mut s = false;
                for &(v, b) in inc {
                    if b == pre_blk && self.int_k(v) == Some((32, 0)) {
                        z = true;
                    } else if b == latch_blk && match_add_one(&self.insts, v) == Some(p) {
                        s = true;
                    }
                }
                z && s
            };
            let (idx_phi, base) = if let V::Inst(pa) = ma
                && is_zero_inc_phi(pa)
            {
                (pa, mb)
            } else if let V::Inst(pb) = mb
                && is_zero_inc_phi(pb)
            {
                (pb, ma)
            } else {
                continue;
            };

            let mut exit_terms = Vec::new();
            match &self.insts[exit_id as usize].op {
                Op::Bin(Bin::Or, ea, eb) => {
                    if let Some(t) = match_exit_cmp(&self.insts, *ea) {
                        exit_terms.push(t);
                    }
                    if let Some(t) = match_exit_cmp(&self.insts, *eb) {
                        exit_terms.push(t);
                    }
                }
                _ => {
                    if let Some(t) = match_exit_cmp(&self.insts, V::Inst(exit_id)) {
                        exit_terms.push(t);
                    }
                }
            }
            let Some(&(_, count)) = exit_terms
                .iter()
                .find(|&&(p, lim)| p == idx_phi && self.int_k(lim).is_none())
            else {
                continue;
            };
            let cap = if exit_terms.len() == 2 {
                let other = exit_terms
                    .iter()
                    .find(|&&(p, lim)| is_zero_inc_phi(p) && self.int_k(lim).is_some());
                let Some(&(_, lim)) = other else { continue };
                let Some((32, cap_v)) = self.int_k(lim) else {
                    continue;
                };
                Some(cap_v as u32)
            } else if exit_terms.len() == 1 {
                None
            } else {
                continue;
            };

            let Op::Bin(Bin::And, hc1, hc2) = self.insts[hit_id as usize].op else {
                continue;
            };
            let Some((b1_le, v1, tid1)) = match_bound_cmp(&self.insts, hc1) else {
                continue;
            };
            let Some((b2_le, v2, tid2)) = match_bound_cmp(&self.insts, hc2) else {
                continue;
            };
            if tid1 != tid2 || b1_le == b2_le {
                continue;
            }
            let tid = tid1;
            let (start_v, end_v) = if b1_le { (v1, v2) } else { (v2, v1) };
            let (V::Inst(start_cast), V::Inst(end_add)) = (start_v, end_v) else {
                continue;
            };
            let Op::Bin(Bin::Add, ea, eb) = self.insts[end_add as usize].op else {
                continue;
            };
            let len_v = if ea == start_v {
                eb
            } else if eb == start_v {
                ea
            } else {
                continue;
            };
            let V::Inst(len_cast) = len_v else { continue };
            let (Op::Cast(Cast::Bitcast, f_start), Op::Cast(Cast::Bitcast, f_len)) = (
                self.insts[start_cast as usize].op.clone(),
                self.insts[len_cast as usize].op.clone(),
            ) else {
                continue;
            };
            let (V::Inst(ex0), V::Inst(ex1)) = (f_start, f_len) else {
                continue;
            };
            let (Op::Extract(raw0, 0), Op::Extract(raw1, 1)) = (
                self.insts[ex0 as usize].op.clone(),
                self.insts[ex1 as usize].op.clone(),
            ) else {
                continue;
            };
            if raw0 != raw1 {
                continue;
            }
            let V::Inst(raw_id) = raw0 else { continue };
            let Op::Call(raw_f, ref raw_args) = self.insts[raw_id as usize].op else {
                continue;
            };
            if !self.funcs[raw_f as usize]
                .name
                .starts_with("dx.op.rawBufferLoad.")
                || raw_args.len() < 6
                || self.int_k(raw_args[4]) != Some((8, 3))
            {
                continue;
            }
            let handle = raw_args[1];
            let byte_off = raw_args[2];
            let V::Inst(off_add) = byte_off else {
                continue;
            };
            let Op::Bin(Bin::Add, oa, ob) = self.insts[off_add as usize].op else {
                continue;
            };
            let mul_v = if self.int_k(ob) == Some((32, 64)) {
                oa
            } else if self.int_k(oa) == Some((32, 64)) {
                ob
            } else {
                continue;
            };
            let V::Inst(mul_id) = mul_v else { continue };
            let Op::Bin(Bin::Mul, ma2, mb2) = self.insts[mul_id as usize].op else {
                continue;
            };
            let mul_ok = (ma2 == V::Inst(match_id) && self.int_k(mb2) == Some((32, 176)))
                || (mb2 == V::Inst(match_id) && self.int_k(ma2) == Some((32, 176)));
            if !mul_ok {
                continue;
            }

            if !is_u(handle, hdr) || !is_u(base, hdr) || !is_u(count, hdr) {
                continue;
            }
            let pre_uniform = {
                let mut ok = pre_blk == 0 || tree.idom[pre_blk] != usize::MAX;
                if ok && pre_blk != 0 {
                    let mut visited = vec![false; n];
                    let mut region = Vec::new();
                    let mut stack = vec![pre_blk];
                    visited[pre_blk] = true;
                    region.push(pre_blk);
                    while let Some(x) = stack.pop() {
                        if x == 0 {
                            continue;
                        }
                        for &p in &tree.preds[x] {
                            if !visited[p] {
                                visited[p] = true;
                                region.push(p);
                                stack.push(p);
                            }
                        }
                    }
                    if !visited[0] {
                        ok = false;
                    } else {
                        let mut can_escape = vec![false; n];
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pre_blk || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s] || (s != pre_blk && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            if x == pre_blk {
                                continue;
                            }
                            if let Some(Term::CondBr(c, t, f)) = self.blocks[x].term
                                && !is_u(c, x)
                                && (!visited[t] || !visited[f] || can_escape[t] || can_escape[f])
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                ok
            };
            if !pre_uniform {
                continue;
            }
            let in_loop = |v: V| -> bool {
                let V::Inst(i) = v else { return false };
                self.blocks[hdr].phis.contains(&i)
                    || self.blocks[hdr].body.contains(&i)
                    || self.blocks[latch_blk].body.contains(&i)
            };
            if in_loop(handle) || in_loop(base) || in_loop(count) || in_loop(tid) {
                continue;
            }
            let mut internal_uses = vec![0u32; self.insts.len()];
            for b in [hdr, latch_blk] {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            internal_uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                    internal_uses[c as usize] += 1;
                }
            }
            let mut leaks = false;
            for b in [hdr, latch_blk] {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let allowed_extra = u32::from(id == match_id);
                    if uses[id as usize] > internal_uses[id as usize] + allowed_extra {
                        leaks = true;
                        break;
                    }
                }
                if leaks {
                    break;
                }
            }
            if leaks {
                continue;
            }
            matches.push(Match {
                pre_blk,
                hdr,
                latch_blk,
                found_blk,
                miss_blk,
                join_blk,
                res_phi,
                handle,
                base,
                count,
                cap,
                tid,
            });
        }

        if matches.is_empty() {
            return false;
        }

        let i32t = self.int(32);
        let i1t = self.int(1);
        let i8t = self.int(8);
        let fouri32 = self.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let f32t = self.float();
        let ret_load_ty = self.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );

        for m in matches {
            let k0 = self.i32(0);
            let k1 = self.i32(1);
            let k32 = self.i32(32);
            let k64 = self.i32(64);
            let k176 = self.i32(176);
            let kneg1 = self.i32((-1i32) as u32);
            let u32_undef = self.undef(i32t);
            let mask3 = self.i8(3);
            let align4 = self.i32(4);

            let eff_limit = if let Some(cap_v) = m.cap {
                let kcap = self.i32(cap_v);
                self.emit_dx_op(m.pre_blk, "binary.i32", Attr::ReadNone, i32t, 40, &[m.count, kcap])
            } else {
                m.count
            };
            let has_items = self.cmp(m.pre_blk, pred::NE, eff_limit, k0);
            let lane = self.emit_dx_op(m.pre_blk, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let op_min = self.k(i8t, 8, 2);
            let op_max = self.k(i8t, 8, 3);
            let op_unsigned = self.k(i8t, 8, 1);
            let lo_tid = self.emit_dx_op(
                m.pre_blk,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                i32t,
                119,
                &[m.tid, op_min, op_unsigned],
            );
            let hi_tid = self.emit_dx_op(
                m.pre_blk,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                i32t,
                119,
                &[m.tid, op_max, op_unsigned],
            );

            let coop_hdr = self.new_block();
            let coop_inner = self.new_block();
            let coop_inner_latch = self.new_block();
            let coop_next = self.new_block();
            let coop_exit = self.new_block();

            self.terminate(m.pre_blk, Term::CondBr(has_items, coop_hdr, m.join_blk));

            let iter_k = self.phi(coop_hdr, i32t);
            let cur_match = self.phi(coop_hdr, i32t);
            let my_i = self.bin(coop_hdr, Bin::Add, iter_k, lane);
            let in_range = self.cmp(coop_hdr, pred::IULT, my_i, eff_limit);
            let safe_i = self.select(coop_hdr, in_range, my_i, k0);
            let safe_idx = self.bin(coop_hdr, Bin::Add, safe_i, m.base);
            let scaled = self.bin(coop_hdr, Bin::Mul, safe_idx, k176);
            let addr = self.bin(coop_hdr, Bin::Add, scaled, k64);
            let raw = self.emit_dx_op(
                coop_hdr,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                ret_load_ty,
                139,
                &[m.handle, addr, u32_undef, mask3, align4],
            );
            let f_s = self.extract(coop_hdr, raw, 0);
            let start = self.cast(coop_hdr, Cast::Bitcast, f_s, i32t);
            let f_l = self.extract(coop_hdr, raw, 1);
            let len = self.cast(coop_hdr, Cast::Bitcast, f_l, i32t);
            let end = self.bin(coop_hdr, Bin::Add, start, len);
            let hit_lo = self.cmp(coop_hdr, pred::IULE, start, hi_tid);
            let hit_hi = self.cmp(coop_hdr, pred::IUGT, end, lo_tid);
            let hit_nonempty = self.cmp(coop_hdr, pred::NE, len, k0);
            let hit_both = self.bin(coop_hdr, Bin::And, hit_lo, hit_hi);
            let hit_ne_both = self.bin(coop_hdr, Bin::And, hit_nonempty, hit_both);
            let hit_wave = self.bin(coop_hdr, Bin::And, in_range, hit_ne_both);
            let ballot = self.emit_dx_op(
                coop_hdr,
                "waveActiveBallot",
                Attr::NoUnwind,
                fouri32,
                116,
                &[hit_wave],
            );
            let init_mask = self.extract(coop_hdr, ballot, 0);
            let any_hit = self.cmp(coop_hdr, pred::NE, init_mask, k0);
            self.terminate(coop_hdr, Term::CondBr(any_hit, coop_inner, coop_next));

            let cur_mask = self.phi(coop_inner, i32t);
            let in_match = self.phi(coop_inner, i32t);
            let b = self.emit_dx_op(coop_inner, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[cur_mask]);
            let s = self.emit_dx_op(
                coop_inner,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[start, b],
            );
            let e = self.emit_dx_op(
                coop_inner,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[end, b],
            );
            let unmatched = self.cmp(coop_inner, pred::EQ, in_match, kneg1);
            let ge_s = self.cmp(coop_inner, pred::IULE, s, m.tid);
            let lt_e = self.cmp(coop_inner, pred::IUGT, e, m.tid);
            let in_span = self.bin(coop_inner, Bin::And, ge_s, lt_e);
            let hit_me = self.bin(coop_inner, Bin::And, unmatched, in_span);
            let base_k = self.bin(coop_inner, Bin::Add, iter_k, m.base);
            let cand_idx = self.bin(coop_inner, Bin::Add, base_k, b);
            let upd_match = self.select(coop_inner, hit_me, cand_idx, in_match);
            let bit = self.bin(coop_inner, Bin::Shl, k1, b);
            let rem_mask = self.bin(coop_inner, Bin::Xor, cur_mask, bit);
            self.terminate(coop_inner, Term::Br(coop_inner_latch));

            let have_bits = self.cmp(coop_inner_latch, pred::NE, rem_mask, k0);
            let still_need = self.cmp(coop_inner_latch, pred::EQ, upd_match, kneg1);
            let any_need = self.emit_dx_op(
                coop_inner_latch,
                "waveAnyTrue",
                Attr::NoUnwind,
                i1t,
                113,
                &[still_need],
            );
            let keep_inner = self.bin(coop_inner_latch, Bin::And, have_bits, any_need);
            self.terminate(coop_inner_latch, Term::CondBr(keep_inner, coop_inner, coop_next));

            let next_match_outer = self.phi(coop_next, i32t);
            let next_k = self.bin(coop_next, Bin::Add, iter_k, k32);
            let more_items = self.cmp(coop_next, pred::IULT, next_k, eff_limit);
            let outer_need = self.cmp(coop_next, pred::EQ, next_match_outer, kneg1);
            let outer_any_need = self.emit_dx_op(
                coop_next,
                "waveAnyTrue",
                Attr::NoUnwind,
                i1t,
                113,
                &[outer_need],
            );
            let keep_outer = self.bin(coop_next, Bin::And, more_items, outer_any_need);
            self.terminate(coop_next, Term::CondBr(keep_outer, coop_hdr, coop_exit));

            self.terminate(coop_exit, Term::Br(m.join_blk));

            self.set_phi(iter_k, vec![(k0, m.pre_blk), (next_k, coop_next)]);
            self.set_phi(
                cur_match,
                vec![(kneg1, m.pre_blk), (next_match_outer, coop_next)],
            );
            self.set_phi(
                cur_mask,
                vec![(init_mask, coop_hdr), (rem_mask, coop_inner_latch)],
            );
            self.set_phi(
                in_match,
                vec![(cur_match, coop_hdr), (upd_match, coop_inner_latch)],
            );
            self.set_phi(
                next_match_outer,
                vec![(cur_match, coop_hdr), (upd_match, coop_inner_latch)],
            );
            self.set_phi(
                V::Inst(m.res_phi),
                vec![(next_match_outer, coop_exit), (kneg1, m.pre_blk)],
            );
            for old in [m.hdr, m.latch_blk, m.found_blk, m.miss_blk] {
                self.blocks[old].term = Some(Term::Ret);
                self.blocks[old].phis.clear();
                self.blocks[old].body.clear();
            }
        }
        true
    }

    /// [`REUSE`]: hoists duplicate pure `createHandleFromHeap` / `annotateHandle`
    /// chains across sibling branches to their lowest common dominator when all
    /// operands already dominate that block, then lets `merge()` deduplicate them.
    fn hoist_heap_handles(&mut self) -> bool {
        let effects = self.effects();
        let is_pure_handle_op = |id: u32| -> bool {
            if self.class(&effects, id) != Effect::Pure {
                return false;
            }
            match &self.insts[id as usize].op {
                Op::Bin(..) | Op::Cmp(..) | Op::Select(..) | Op::Cast(..) => true,
                Op::Call(f, args) => {
                    let f = &self.funcs[*f as usize];
                    f.attr == Some(Attr::ReadNone)
                        && (f.name != "dx.op.createHandleFromHeap"
                            || args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0))))
                }
                _ => false,
            }
        };

        let mut needed = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                    && !needed[id as usize]
                {
                    needed[id as usize] = true;
                    work.push(id);
                }
            }
        }
        if work.is_empty() {
            return false;
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !needed[u as usize]
                    && is_pure_handle_op(u)
                {
                    needed[u as usize] = true;
                    work.push(u);
                }
            });
        }
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && needed[h as usize]
                {
                    needed[id as usize] = true;
                }
            }
        }

        let mut any_changed = false;
        for _ in 0..8 {
            let tree = self.dominator_tree();
            if tree.order.len() < 3 {
                break;
            }
            let n = self.blocks.len();
            let mut depth = vec![0usize; n];
            for &b in tree.order.iter().skip(1) {
                depth[b] = depth[tree.idom[b]] + 1;
            }
            let lca_of = |mut a: usize, mut b: usize| -> usize {
                while depth[a] > depth[b] {
                    a = tree.idom[a];
                }
                while depth[b] > depth[a] {
                    b = tree.idom[b];
                }
                while a != b {
                    a = tree.idom[a];
                    b = tree.idom[b];
                }
                a
            };

            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[id as usize] = b;
                }
            }

            let mut index_by_key: FxHashMap<Key, usize> = FxHashMap::default();
            let mut groups: Vec<Vec<(usize, u32)>> = Vec::new();
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if !needed[id as usize] {
                        continue;
                    }
                    let Some(key) = self.key_of(&self.insts[id as usize]) else {
                        continue;
                    };
                    if let Some(&gi) = index_by_key.get(&key) {
                        groups[gi].push((b, id));
                    } else {
                        index_by_key.insert(key, groups.len());
                        groups.push(vec![(b, id)]);
                    }
                }
            }

            let mut move_out = vec![false; self.insts.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut hoist_to: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut round_changed = false;

            for occs in groups {
                if occs.len() < 2 {
                    continue;
                }
                let first_b = occs[0].0;
                if occs.iter().all(|&(b, _)| b == first_b) {
                    continue;
                }
                let lca = occs.iter().skip(1).fold(first_b, |acc, &(b, _)| lca_of(acc, b));
                if occs.iter().any(|&(b, _)| b == lca) {
                    continue;
                }
                let rep = occs[0].1;
                let mut ready = true;
                for_each_operand(&self.insts[rep as usize].op, |v| {
                    if let V::Inst(op) = v {
                        let db = def_block[op as usize];
                        if db == usize::MAX || !Self::dominates(&tree.idom, db, lca) {
                            ready = false;
                        }
                    }
                });
                if !ready {
                    continue;
                }
                move_out[rep as usize] = true;
                hoist_to[lca].push(rep);
                for &(_, other) in &occs[1..] {
                    repl[other as usize] = Some(V::Inst(rep));
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            any_changed = true;
            for &b in &tree.order {
                self.blocks[b]
                    .body
                    .retain(|&id| !move_out[id as usize] && repl[id as usize].is_none());
                if !hoist_to[b].is_empty() {
                    self.blocks[b].body.extend(hoist_to[b].iter().copied());
                }
            }
            for blk in &mut self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        any_changed
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let narrow16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name == "annotateHandle" {
                UsageCall::Annotate
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= narrow16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let vt = self.type_of(v);
                    u.int64 |= wide(vt);
                    u.native_16bit |= narrow16(vt);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Annotate => {
                        u.rovs |= annotation(V::Inst(i))
                            .is_some_and(|(kind, _)| kind & 0x2000 != 0);
                    }
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    /// Whether any reachable instruction references a groupshared (address space 3)
    /// global (`lds`). Used after `optimise()` so FastMesh VS accepts mesh shaders
    /// whose LDS use only fed primitive outputs and was eliminated by DCE.
    pub(crate) fn uses_lds(&self) -> bool {
        let is_lds = |g: u32| self.globals.get(g as usize).is_some_and(|gl| gl.space == 3);
        if !self.globals.iter().any(|gl| gl.space == 3) {
            return false;
        }
        let reached = self.reached();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let mut hit = false;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v && is_lds(g) {
                        hit = true;
                    }
                });
                if hit {
                    return true;
                }
            }
        }
        false
    }

    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none() && g.space != 3).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again; only remap calls still live in blocks so a later
        // drop pass never indexes past the shortened `used` vector.
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = &mut self.insts[i as usize].op {
                    *f = new[*f as usize];
                }
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn instruction(m: &Module, v: V) -> &Op {
        let V::Inst(i) = v else {
            panic!("expected an instruction")
        };
        &m.insts[i as usize].op
    }

    fn calls(m: &Module, b: usize, name: &str) -> Vec<V> {
        m.blocks[b]
            .body
            .iter()
            .copied()
            .map(V::Inst)
            .filter(|&v| m.call_args(v, name).is_some())
            .collect()
    }

    #[test]
    fn guarded_selects_fold_through_shared_arithmetic_in_either_arm() {
        for holds in [true, false] {
            let mut m = Module::default();
            let (entry, left, right) = (m.new_block(), m.new_block(), m.new_block());
            let i32t = m.int(32);
            let ptr = m.global("varying", i32t, 3);
            let x = m.load(entry, ptr);
            let zero = m.i32(0);
            let one = m.i32(1);
            let two = m.i32(2);
            let guard = m.cmp(entry, pred::NE, x, zero);
            let choose_path = m.cmp(entry, pred::IUGT, x, two);
            let inner = m.select(entry, guard, x, one);
            let sum = m.bin(entry, Bin::Add, inner, two);
            m.terminate(entry, Term::CondBr(choose_path, left, right));
            let mut results = Vec::new();
            for (b, op) in [(left, Bin::Mul), (right, Bin::Sub)] {
                let v = m.bin(b, op, sum, x);
                let (yes, no) = if holds { (v, x) } else { (x, v) };
                let result = m.select(b, guard, yes, no);
                m.store(b, ptr, result);
                m.terminate(b, Term::Ret);
                results.push(result);
            }
            let values = [0, 1, 2, 3, 0x8000_0000, u32::MAX];
            let evaluate = |m: &Module| {
                values.map(|x| {
                    results
                        .iter()
                        .map(|&v| eval_integer(m, v, x))
                        .collect::<Vec<_>>()
                })
            };
            let expected = evaluate(&m);
            m.optimise(GUARDS | DEAD);

            let chosen = if holds { x } else { one };
            assert!(matches!(instruction(&m, sum), Op::Bin(Bin::Add, v, _) if *v == chosen));
            assert!(matches!(inner, V::Inst(i) if !m.blocks[entry].body.contains(&i)));
            assert_eq!(evaluate(&m), expected);
        }
    }

    #[test]
    fn guarded_selects_preserve_different_demands_effects_and_loop_edges() {
        for consumer in 0..6 {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let ptr = s.m.global("varying", s.t.i32, 3);
            let x = s.m.load(entry, ptr);
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let guard = s.m.cmp(entry, pred::NE, x, zero);
            let other_guard = s.m.cmp(entry, pred::SGT, x, one);
            let inner = s.m.select(entry, guard, x, one);
            let sum = s.m.bin(entry, Bin::Add, inner, one);
            let result = s.m.select(entry, guard, sum, x);
            s.m.store(entry, ptr, result);
            let end = match consumer {
                0 => {
                    let result = s.m.select(entry, guard, x, sum);
                    s.m.store(entry, ptr, result);
                    entry
                }
                1 => {
                    let result = s.m.select(entry, other_guard, sum, x);
                    s.m.store(entry, ptr, result);
                    entry
                }
                2 => {
                    s.m.store(entry, ptr, sum);
                    entry
                }
                3 => {
                    let lane = s.op(
                        entry,
                        "waveReadLaneAt.i32",
                        Attr::NoUnwind,
                        s.t.i32,
                        117,
                        &[sum, zero],
                    );
                    let result = s.m.select(entry, guard, lane, x);
                    s.m.store(entry, ptr, result);
                    entry
                }
                4 => {
                    let float = s.m.cast(entry, Cast::Bitcast, sum, s.t.f32);
                    let deriv = s.op(entry, "unary.f32", Attr::ReadNone, s.t.f32, 83, &[float]);
                    let bits = s.m.cast(entry, Cast::Bitcast, deriv, s.t.i32);
                    let result = s.m.select(entry, guard, bits, x);
                    s.m.store(entry, ptr, result);
                    entry
                }
                _ => {
                    let (header, exit) = (s.m.new_block(), s.m.new_block());
                    s.m.terminate(entry, Term::Br(header));
                    let p = s.m.phi(header, s.t.i32);
                    let next = s.m.select(header, guard, sum, p);
                    s.m.set_phi(p, vec![(sum, entry), (next, header)]);
                    s.m.terminate(header, Term::CondBr(other_guard, header, exit));
                    s.m.store(exit, ptr, p);
                    exit
                }
            };
            s.m.terminate(end, Term::Ret);
            s.m.optimise(GUARDS | DEAD);
            assert!(matches!(instruction(&s.m, sum), Op::Bin(Bin::Add, v, _) if *v == inner));
            assert!(matches!(inner, V::Inst(i) if s.m.blocks[entry].body.contains(&i)));
        }
    }

    // Evaluate the small integer graphs emitted by the classification and
    // lane-count tests. A load represents the varying input value.
    fn eval_integer(m: &Module, v: V, input: u32) -> u32 {
        if let Some((_, k)) = m.int_k(v) {
            return k as u32;
        }
        let eval = |v| eval_integer(m, v, input);
        match instruction(m, v) {
            Op::Load(_) => input,
            &Op::Cast(Cast::Bitcast, x) => eval(x),
            &Op::Bin(op, a, b) => {
                let (a, b) = (eval(a), eval(b));
                match op {
                    Bin::Add => a.wrapping_add(b),
                    Bin::Sub => a.wrapping_sub(b),
                    Bin::Mul => a.wrapping_mul(b),
                    Bin::And => a & b,
                    Bin::Or => a | b,
                    Bin::Xor => a ^ b,
                    Bin::LShr => a >> b,
                    Bin::AShr => ((a as i32) >> b) as u32,
                    Bin::Shl => a << b,
                    _ => panic!("unexpected binary operation {op:?}"),
                }
            }
            &Op::Cmp(p, a, b) => {
                let (a, b) = (eval(a), eval(b));
                u32::from(match p {
                    pred::EQ => a == b,
                    pred::NE => a != b,
                    pred::IUGE => a >= b,
                    pred::IULT => a < b,
                    _ => panic!("unexpected comparison {p}"),
                })
            }
            &Op::Select(c, a, b) => eval(if eval(c) != 0 { a } else { b }),
            Op::Call(_, args) => match eval(args[0]) {
                code @ 8..=11 => {
                    let f = f32::from_bits(eval(args[1]));
                    u32::from(match code {
                        8 => f.is_nan(),
                        9 => f.is_infinite(),
                        10 => f.is_finite(),
                        11 => f.is_normal(),
                        _ => unreachable!(),
                    })
                }
                31 => eval(args[1]).count_ones(),
                39 => eval(args[1]).max(eval(args[2])),
                40 => eval(args[1]).min(eval(args[2])),
                op @ (51 | 52) => {
                    let offset = eval(args[2]) & 31;
                    let width = (eval(args[1]) & 31).min(32 - offset);
                    if width == 0 {
                        0
                    } else {
                        let mask = (1u32 << width) - 1;
                        let field = (eval(args[3]) >> offset) & mask;
                        if op == 51 && field >> (width - 1) != 0 {
                            field | !mask
                        } else {
                            field
                        }
                    }
                }
                code => panic!("unexpected DXIL opcode {code}"),
            },
            op => panic!("unexpected instruction {op:?}"),
        }
    }

    #[test]
    fn every_f32_class_mask_matches_the_gcn_bits() {
        use crate::emit::lower::emit_float_class;

        let cases: [&[u32]; 10] = [
            &[0x7f80_0001, 0xffbf_ffff],
            &[0x7fc0_0000, 0xffff_ffff],
            &[0xff80_0000],
            &[0x8080_0000, 0xff7f_ffff],
            &[0x8000_0001, 0x807f_ffff],
            &[0x8000_0000],
            &[0],
            &[1, 0x007f_ffff],
            &[0x0080_0000, 0x7f7f_ffff],
            &[0x7f80_0000],
        ];
        for native in [false, true] {
            let mut s = Shader::new(false);
            let block = s.entry;
            let ptr = s.m.global("bits", s.t.i32, 3);
            let x = s.m.load(block, ptr);
            for mask in 0..=0x3ff {
                let mask_value = s.m.i32(mask | 0xffff_fc00);
                let result = emit_float_class(&mut s, block, x, mask_value, false, native);
                for (class, bits) in cases.iter().enumerate() {
                    for &bits in *bits {
                        assert_eq!(
                            eval_integer(&s.m, result, bits),
                            mask >> class & 1,
                            "mask={mask:#05x}, bits={bits:#010x}, native={native}"
                        );
                    }
                }
            }
            let special = calls(&s.m, block, "dx.op.isSpecialFloat.f32");
            assert_eq!(special.is_empty(), !native);
        }
    }

    #[test]
    fn f16_round_trip_folds_only_the_widening_use_and_only_with_fast_fp() {
        for fast in [false, true] {
            let mut s = Shader::new(false);
            s.m.set_fast_fp(fast);
            let b = s.entry;
            let float = s.m.global("f", s.t.f32, 3);
            let bits = s.m.global("i", s.t.i32, 3);
            let x = s.m.load(b, float);
            let old = s.m.load(b, bits);
            let half = s.op(b, "legacyF32ToF16", Attr::ReadNone, s.t.i32, 130, &[x]);
            let lo = s.m.i32(0xffff);
            let hi = s.m.i32(0xffff_0000);
            let shift = s.m.i32(16);
            let old_hi = s.m.bin(b, Bin::And, old, hi);
            let packed_lo = s.m.bin(b, Bin::Or, old_hi, half);
            let mask_lo = s.m.bin(b, Bin::And, packed_lo, lo);
            let old_lo = s.m.bin(b, Bin::And, lo, old);
            let new_hi = s.m.bin(b, Bin::Shl, half, shift);
            let packed_hi = s.m.bin(b, Bin::Or, new_hi, old_lo);
            let high = s.m.bin(b, Bin::LShr, packed_hi, shift);
            let unsafe_mix = s.m.bin(b, Bin::Or, old, half);
            let wrong_shift = s.m.i32(15);
            let wrong_high = s.m.bin(b, Bin::LShr, packed_hi, wrong_shift);
            for h in [half, packed_lo, mask_lo, high, unsafe_mix, wrong_high] {
                let widened = s.op(b, "legacyF16ToF32", Attr::ReadNone, s.t.f32, 131, &[h]);
                s.m.store(b, float, widened);
            }
            s.m.store(b, bits, packed_hi);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD | INT_RANGE | IDIOMS);
            let kept = calls(&s.m, b, "dx.op.legacyF16ToF32");
            assert_eq!(kept.len(), if fast { 2 } else { 6 });
            let stored: Vec<_> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match s.m.insts[i as usize].op {
                    Op::Store(_, v) => Some(v),
                    _ => None,
                })
                .collect();
            assert_eq!(
                stored.iter().filter(|&&v| v == x).count(),
                if fast { 4 } else { 0 }
            );
            assert_eq!(stored.last(), Some(&packed_hi));
            assert_eq!(calls(&s.m, b, "dx.op.legacyF32ToF16"), [half]);
        }
    }

    fn count_low_ones(s: &mut Shader, b: usize, x: V, saturate: bool) -> V {
        let n31 = s.m.i32(31);
        let shift = s.m.bin(b, Bin::And, x, n31);
        let one = s.m.i32(1);
        let shifted = s.m.bin(b, Bin::Shl, one, shift);
        let mut bits = s.m.bin(b, Bin::Sub, shifted, one);
        if saturate {
            let n32 = s.m.i32(32);
            let full = s.m.i32(u32::MAX);
            let test = s.m.cmp(b, pred::IUGE, x, n32);
            bits = s.m.select(b, test, full, bits);
        }
        s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 31, &[bits])
    }

    #[test]
    fn countbits_lane_masks_fold_at_every_boundary() {
        for bound in [31, 63, 64, u32::MAX] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let ptr = s.m.global("x", s.t.i32, 3);
            let input = s.m.load(b, ptr);
            let x = if bound == u32::MAX {
                input
            } else {
                let max = s.m.i32(bound);
                s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[input, max])
            };
            let zero = s.m.i32(0);
            let n32 = s.m.i32(32);
            let sub = s.m.bin(b, Bin::Sub, x, n32);
            let test = s.m.cmp(b, pred::IULT, x, n32);
            let y = s.m.select(b, test, zero, sub);
            let low = count_low_ones(&mut s, b, x, true);
            let high = count_low_ones(&mut s, b, y, true);
            let unsaturated = count_low_ones(&mut s, b, input, false);
            let sum = s.m.bin(b, Bin::Add, high, low);
            s.m.store(b, ptr, low);
            s.m.store(b, ptr, unsaturated);
            s.m.store(b, ptr, sum);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD | INT_RANGE | IDIOMS);
            let stored: Vec<_> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match s.m.insts[i as usize].op {
                    Op::Store(_, v) => Some(v),
                    _ => None,
                })
                .collect();
            assert!(calls(&s.m, b, "dx.op.unaryBits.i32").is_empty());
            if bound <= 64 {
                assert_eq!(stored[2], x);
            } else {
                assert_eq!(s.m.umin_limit(instruction(&s.m, stored[2])), Some((x, 64)));
            }
            for n in [0, 1, 30, 31, 32, 33, 62, 63, 64, 65, u32::MAX] {
                assert_eq!(eval_integer(&s.m, stored[0], n), n.min(bound).min(32));
                assert_eq!(eval_integer(&s.m, stored[1], n), n & 31);
                assert_eq!(eval_integer(&s.m, stored[2], n), n.min(bound).min(64));
            }
        }
    }

    #[test]
    fn uniform_lane_reads_drop_with_their_ballot_and_helper_fallback() {
        let mut s = Shader::new(true);
        let b = s.entry;
        let i32t = s.t.i32;
        let i1t = s.t.i1;
        let zero = s.m.i32(0);
        let yes = s.m.bool(true);
        let ptr = s.m.global("out", i32t, 3);
        let handle = s.user_data_handle();
        let cb_ty = s.m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cb = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cb_ty,
            59,
            &[handle, zero],
        );
        let x = s.m.extract(b, cb, 1);
        let handle = s.root_srv_handle(0);
        let loaded = raw(&mut s, b, handle, x, false);
        let loaded = s.m.extract(b, loaded, 0);
        let varied = s.op(b, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let four = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = s.op(b, "waveActiveBallot", Attr::NoUnwind, four, 116, &[yes]);
        let lo = s.m.extract(b, ballot, 0);
        let hi = s.m.extract(b, ballot, 1);
        let flo = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let n32 = s.m.i32(32);
        let fhi = s.m.bin(b, Bin::Add, fhi, n32);
        let in_lo = s.m.cmp(b, pred::NE, lo, zero);
        let in_hi = s.m.cmp(b, pred::NE, hi, zero);
        let any = s.m.bin(b, Bin::Or, in_lo, in_hi);
        let lane = s.m.select(b, in_lo, flo, fhi);
        let lane = s.m.select(b, any, lane, varied);
        let helper = s.op(b, "isHelperLane.i1", Attr::ReadOnly, i1t, 221, &[]);
        for input in [loaded, varied] {
            let first = s.op(
                b,
                "waveReadLaneFirst.i32",
                Attr::NoUnwind,
                i32t,
                118,
                &[input],
            );
            let at = s.op(
                b,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[input, lane],
            );
            let picked = s.m.select(b, any, at, first);
            let guarded = s.m.select(b, helper, input, picked);
            s.m.store(b, ptr, guarded);
        }
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD | IDIOMS);
        for (name, opcode) in [
            ("dx.op.waveReadLaneFirst.i32", 118),
            ("dx.op.waveReadLaneAt.i32", 117),
        ] {
            let kept = calls(&s.m, b, name);
            assert_eq!(kept.len(), 1);
            let args = s.m.call_args(kept[0], name).unwrap();
            assert_eq!((s.m.int_value(args[0]), args[1]), (Some(opcode), varied));
        }
        assert_eq!(calls(&s.m, b, "dx.op.waveActiveBallot"), [ballot]);
        assert!(
            s.m.blocks[b]
                .body
                .iter()
                .any(|&i| { matches!(s.m.insts[i as usize].op, Op::Store(_, v) if v == loaded) })
        );
    }

    #[test]
    fn group_id_broadcast_folds_but_a_potentially_mutable_buffer_does_not() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let ptr = s.m.global("out", i32t, 3);
        let zero = s.m.i32(0);
        let group = s.op(b, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
        let n128 = s.m.i32(128);
        let x = s.m.bin(b, Bin::Mul, group, n128);
        let broadcast = s.op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        s.m.store(b, ptr, broadcast);
        let handle = s.root_uav_handle(0);
        let loaded = raw(&mut s, b, handle, x, false);
        let loaded = s.m.extract(b, loaded, 0);
        let broadcast = s.op(
            b,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[loaded],
        );
        s.m.store(b, ptr, broadcast);
        let one = s.m.i8(1);
        let four = s.m.i32(4);
        let undef = s.m.undef(i32t);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[handle, x, undef, zero, undef, undef, undef, one, four],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD | IDIOMS);
        assert_eq!(calls(&s.m, b, "dx.op.waveReadLaneFirst.i32"), [broadcast]);
        assert!(
            s.m.blocks[b]
                .body
                .iter()
                .any(|&i| { matches!(s.m.insts[i as usize].op, Op::Store(_, v) if v == x) })
        );
    }

    #[test]
    fn quad_differences_keep_the_exact_pair_and_require_a_whole_pixel_quad() {
        for (pixel, whole, split) in [
            (true, true, false),
            (false, false, false),
            (true, false, false),
            (true, true, true),
        ] {
            let mut s = Shader::new(pixel);
            let b = s.entry;
            let p = s.m.global("out", s.t.f32, 3);
            let f = s.m.load(b, p);
            let x = s.m.cast(b, Cast::Bitcast, f, s.t.i32);
            let lanes = std::array::from_fn::<_, 4, _>(|lane| {
                let lane = s.m.i32(lane as u32);
                let r = s.op(
                    b,
                    "quadReadLaneAt.i32",
                    Attr::NoUnwind,
                    s.t.i32,
                    122,
                    &[x, lane],
                );
                s.m.cast(b, Cast::Bitcast, r, s.t.f32)
            });
            let body = if split {
                let next = s.m.new_block();
                s.m.terminate(b, Term::Br(next));
                next
            } else {
                b
            };
            if whole {
                s.m.mark_whole_quad(b);
                s.m.mark_whole_quad(body);
            }
            let pairs = [(1, 0, 85), (2, 0, 86), (3, 2, 85), (3, 1, 86), (0, 1, 0)];
            for (a, z, _) in pairs {
                let difference = s.m.bin(body, Bin::Sub, lanes[a], lanes[z]);
                s.m.store(body, p, difference);
            }
            s.m.terminate(body, Term::Ret);
            s.m.optimise(FOLD | DEAD | IDIOMS);
            let broadcast = calls(&s.m, body, "dx.op.quadReadLaneAt.f32");
            if !whole || split {
                assert!(broadcast.is_empty());
                continue;
            }
            assert_eq!(broadcast.len(), 4);
            for (&broadcast, (_, lane, der)) in broadcast.iter().zip(pairs) {
                let &[opcode, fine, pair_lane] =
                    s.m.call_args(broadcast, "dx.op.quadReadLaneAt.f32")
                        .unwrap()
                else {
                    panic!("expected quad read");
                };
                assert_eq!(s.m.int_value(opcode), Some(122));
                assert_eq!(s.m.int_value(pair_lane), Some(lane as i64));
                let &[opcode, input] = s.m.call_args(fine, "dx.op.unary.f32").unwrap() else {
                    panic!("expected derivative");
                };
                assert_eq!(s.m.int_value(opcode), Some(der));
                assert_eq!(input, f);
            }
        }
    }

    #[test]
    fn float_phi_removes_round_trip_bitcasts_and_preserves_integer_consumers() {
        for integer_use in [false, true] {
            let mut m = Module::default();
            let (float, i32t) = (m.float(), m.int(32));
            let entry = m.new_block();
            let above = m.new_block();
            let below = m.new_block();
            let join = m.new_block();
            let floats = m.global("floats", float, 3);
            let ints = m.global("ints", i32t, 3);
            let selector = m.load(entry, ints);
            let zero = m.i32(0);
            let selector = m.cmp(entry, pred::NE, selector, zero);
            m.terminate(entry, Term::CondBr(selector, above, below));
            let f = m.load(above, floats);
            let cast = m.cast(above, Cast::Bitcast, f, i32t);
            let nan = m.i32(0xff80_0001);
            m.terminate(above, Term::Br(join));
            m.terminate(below, Term::Br(join));
            let p = m.phi(join, i32t);
            m.set_phi(p, vec![(cast, above), (nan, below)]);
            let widened = m.cast(join, Cast::Bitcast, p, float);
            m.store(join, floats, widened);
            if integer_use {
                m.store(join, ints, p);
            }
            m.terminate(join, Term::Ret);
            m.optimise(DEAD | IDIOMS);
            let Op::Phi(incoming) = instruction(&m, p) else {
                unreachable!()
            };
            if integer_use {
                assert_eq!(m.type_of(p), i32t);
                assert_eq!(incoming, &[(cast, above), (nan, below)]);
                assert!(m.blocks[above].body.iter().any(|&i| V::Inst(i) == cast));
                assert!(m.blocks[join].body.iter().any(|&i| V::Inst(i) == widened));
            } else {
                assert_eq!(m.type_of(p), float);
                assert_eq!(incoming[0], (f, above));
                assert_eq!(
                    m.f32_value(incoming[1].0).map(f32::to_bits),
                    Some(0xff80_0001)
                );
                assert!(!m.blocks[above].body.iter().any(|&i| V::Inst(i) == cast));
                assert!(
                    matches!(m.insts[m.blocks[join].body[0] as usize].op, Op::Store(_, v) if v == p)
                );
            }
        }
    }

    #[test]
    fn float_join_cycles_preserve_exact_bits_and_propagate_integer_uses() {
        for integer_use in [false, true] {
            let mut m = Module::default();
            let (f32t, i32t) = (m.float(), m.int(32));
            let (entry, header, latch, exit) =
                (m.new_block(), m.new_block(), m.new_block(), m.new_block());
            let floats = m.global("floats", f32t, 3);
            let ints = m.global("ints", i32t, 3);
            let undef = m.undef(i32t);
            let neg_zero = m.i32(0x8000_0000);
            let zero = m.i32(0);
            let f = m.load(entry, floats);
            let bits = m.cast(entry, Cast::Bitcast, f, i32t);
            m.terminate(entry, Term::Br(header));
            let p = m.phi(header, i32t);
            let v = m.load(header, ints);
            let c = m.cmp(header, pred::NE, v, zero);
            m.terminate(header, Term::CondBr(c, latch, exit));
            let s = m.select(latch, c, p, neg_zero);
            let next = m.select(latch, c, s, undef);
            m.set_phi(p, vec![(bits, entry), (next, latch)]);
            if integer_use {
                m.store(latch, ints, s);
            }
            m.terminate(latch, Term::Br(header));
            let narrowed = m.cast(exit, Cast::Bitcast, p, f32t);
            m.store(exit, floats, narrowed);
            let store = V::Inst(*m.blocks[exit].body.last().unwrap());
            m.terminate(exit, Term::Ret);

            m.optimise(DEAD | IDIOMS);

            let expected = if integer_use { i32t } else { f32t };
            for joined in [p, s, next] {
                assert_eq!(m.type_of(joined), expected);
            }
            let Op::Phi(incoming) = instruction(&m, p) else {
                unreachable!()
            };
            let Op::Select(_, _, sign) = *instruction(&m, s) else {
                unreachable!()
            };
            let Op::Select(_, _, missing) = *instruction(&m, next) else {
                unreachable!()
            };
            assert_eq!(incoming[1], (next, latch));
            assert!(m.undef_value(missing));
            assert_eq!(m.type_of(missing), expected);
            if integer_use {
                assert_eq!(incoming[0], (bits, entry));
                assert_eq!(sign, neg_zero);
                assert!(matches!(instruction(&m, store), Op::Store(_, v) if *v == narrowed));
            } else {
                assert_eq!(incoming[0], (f, entry));
                assert_eq!(m.f32_value(sign).unwrap().to_bits(), 0x8000_0000);
                assert!(matches!(instruction(&m, store), Op::Store(_, v) if *v == p));
            }
        }
    }

    #[test]
    fn linear_block_merging_preserves_store_order_and_loop_phi_edges() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, preheader, header, latch, exit) = (
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
        );
        let ptr = m.global("memory", i32t, 3);
        let one = m.i32(1);
        let three = m.i32(3);
        let input = m.load(entry, ptr);
        m.store(entry, ptr, one);
        let first = V::Inst(*m.blocks[entry].body.last().unwrap());
        m.terminate(entry, Term::Br(preheader));
        let seed = m.phi(preheader, i32t);
        m.set_phi(seed, vec![(input, entry)]);
        m.store(preheader, ptr, seed);
        let second = V::Inst(*m.blocks[preheader].body.last().unwrap());
        m.terminate(preheader, Term::Br(header));
        let p = m.phi(header, i32t);
        let c = m.cmp(header, pred::NE, p, three);
        m.terminate(header, Term::CondBr(c, latch, exit));
        let next = m.bin(latch, Bin::Add, p, one);
        m.set_phi(p, vec![(seed, preheader), (next, latch)]);
        m.terminate(latch, Term::Br(header));
        m.terminate(exit, Term::Ret);

        m.merge_linear_blocks();

        assert_eq!(m.reached(), [true, false, true, true, true]);
        assert_eq!(
            m.blocks[entry]
                .body
                .iter()
                .copied()
                .map(V::Inst)
                .collect::<Vec<_>>(),
            [input, first, second]
        );
        assert!(matches!(instruction(&m, second), Op::Store(_, v) if *v == input));
        assert!(
            matches!(instruction(&m, p), Op::Phi(incoming) if incoming == &[(input, entry), (next, latch)])
        );
        assert!(matches!(m.blocks[entry].term, Some(Term::Br(to)) if to == header));
        assert!(
            matches!(m.blocks[header].term, Some(Term::CondBr(_, a, b)) if (a, b) == (latch, exit))
        );
    }

    #[test]
    fn bitfield_extract_folds_signed_unsigned_and_bounded_dynamic_offsets() {
        let mut m = Module::default();
        let b = m.new_block();
        let i32t = m.int(32);
        let ptr = m.global("input", i32t, 3);
        let v = m.load(b, ptr);
        let mask31 = m.i32(31);
        let offset = m.bin(b, Bin::And, v, mask31);
        let shifted = m.bin(b, Bin::LShr, v, offset);
        let noncontiguous = m.i32(0x1d);
        let mut cases = vec![(m.bin(b, Bin::And, shifted, noncontiguous), false)];
        for width in 1..=31 {
            let mask = m.i32((1u32 << width) - 1);
            cases.push((m.bin(b, Bin::And, mask, shifted), true));
        }
        let unbounded = m.bin(b, Bin::LShr, v, v);
        let rejected = m.bin(b, Bin::And, unbounded, mask31);
        for l in 1..=31 {
            let sh = m.i32(l);
            let left = m.bin(b, Bin::Shl, v, sh);
            for r in [l - 1, l, 31] {
                let sh = m.i32(r);
                for op in [Bin::AShr, Bin::LShr] {
                    cases.push((m.bin(b, op, left, sh), r >= l));
                }
            }
        }
        m.terminate(b, Term::Ret);
        let inputs = [
            0,
            1,
            0xfedc_ba98,
            0x8000_0000,
            0x7fff_ffff,
            0xffff_ffff,
            0x8000_0001,
        ];
        let expected: Vec<_> = cases
            .iter()
            .map(|&(v, _)| inputs.map(|x| eval_integer(&m, v, x)))
            .collect();

        m.optimise(IDIOMS);

        for ((v, folded), expected) in cases.into_iter().zip(expected) {
            assert_eq!(m.call_args(v, "dx.op.tertiary.i32").is_some(), folded);
            assert_eq!(inputs.map(|x| eval_integer(&m, v, x)), expected);
        }
        assert!(matches!(instruction(&m, rejected), Op::Bin(Bin::And, ..)));
    }

    fn raw(s: &mut Shader, b: usize, handle: V, address: V, float: bool) -> V {
        let unused = s.m.undef(s.t.i32);
        let one = s.m.i8(1);
        let four = s.m.i32(4);
        let (name, ret) = if float {
            ("rawBufferLoad.f32", s.t.res_ret)
        } else {
            (
                "rawBufferLoad.i32",
                s.m.ty(TypeDef::Struct(
                    Some("dx.types.ResRet.i32".into()),
                    vec![s.t.i32; 5],
                )),
            )
        };
        s.op(
            b,
            name,
            Attr::ReadOnly,
            ret,
            139,
            &[handle, address, unused, one, four],
        )
    }

    #[test]
    fn hoists_shared_table_reads_and_uniform_heap_handles_out_of_a_loop() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let preheader = s.m.new_block();
        let header = s.m.new_block();
        let left = s.m.new_block();
        let right = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let two = s.m.i32(2);
        let five = s.m.i32(5);
        let offset = s.m.i32(64);
        let last = s.m.i32(SLOT_STRIDES_COUNT - 1);
        let udata = s.user_data_handle();
        let table = s.root_srv_handle(SLOT_TABLES);
        let shifts = s.root_srv_handle(SLOT_SHIFTS);
        let i = s.m.phi(header, s.t.i32);
        let condition = s.m.cmp(header, pred::IULT, i, two);
        let next = s.m.bin(latch, Bin::Add, i, one);
        s.m.set_phi(i, vec![(zero, preheader), (next, latch)]);
        s.m.terminate(entry, Term::Br(preheader));
        s.m.terminate(preheader, Term::Br(header));
        s.m.terminate(header, Term::CondBr(condition, left, right));
        s.m.terminate(left, Term::Br(latch));
        s.m.terminate(right, Term::Br(latch));
        let repeat = s.m.cmp(latch, pred::IULT, next, five);
        s.m.terminate(latch, Term::CondBr(repeat, header, exit));
        s.m.terminate(exit, Term::Ret);

        let mut reads = Vec::new();
        for b in [left, right] {
            let row = s.op(
                b,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[udata, zero],
            );
            let base = s.m.extract(b, row, 1);
            let at = s.m.bin(b, Bin::Add, base, offset);
            let slot = s.m.bin(b, Bin::LShr, at, five);
            let address = s.m.bin(b, Bin::Shl, slot, two);
            let slot = raw(&mut s, b, table, address, true);
            let word = s.m.extract(b, slot, 0);
            let index = s.m.cast(b, Cast::Bitcast, word, s.t.i32);
            let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[index, last]);
            let shift_address = s.m.bin(b, Bin::Shl, clamped, two);
            let shift = raw(&mut s, b, shifts, shift_address, true);
            let shift = s.m.extract(b, shift, 0);
            let shift = s.m.cast(b, Cast::Bitcast, shift, s.t.i32);
            let handle = s.heap_handle(b, index, false, false, (11, 0));
            reads.push(raw(&mut s, b, handle, shift, true));
            let varying = s.m.bin(b, Bin::Add, address, i);
            raw(&mut s, b, table, varying, true);
            s.heap_handle(b, i, false, false, (11, 0));
            s.heap_handle(b, index, false, true, (11, 0));
        }

        s.m.optimise(FIXED);

        let m = &s.m;
        assert_eq!(calls(m, preheader, "dx.op.cbufferLoadLegacy.i32").len(), 1);
        assert_eq!(calls(m, preheader, "dx.op.rawBufferLoad.f32").len(), 2);
        let heaps = calls(m, preheader, "dx.op.createHandleFromHeap");
        assert_eq!(heaps.len(), 1);
        let annotations = calls(m, preheader, "dx.op.annotateHandle");
        let annotations: Vec<_> = annotations
            .into_iter()
            .filter(|&a| m.call_args(a, "dx.op.annotateHandle").unwrap()[1] == heaps[0])
            .collect();
        assert_eq!(annotations.len(), 1);
        let first_read = m.call_args(reads[0], "dx.op.rawBufferLoad.f32").unwrap();
        let second_read = m.call_args(reads[1], "dx.op.rawBufferLoad.f32").unwrap();
        assert_eq!(first_read[1], annotations[0]);
        assert_eq!(second_read[1], annotations[0]);
        let shift_load = |args: &[V]| {
            let (address, _) = m.umin_limit(instruction(m, args[2])).unwrap();
            let Op::Cast(Cast::Bitcast, shift) = *instruction(m, address) else {
                panic!("expected a bitcast from the shift table");
            };
            let Op::Extract(load, 0) = *instruction(m, shift) else {
                panic!("expected the shift table's first component");
            };
            load
        };
        assert_eq!(shift_load(first_read), shift_load(second_read));
        for b in [left, right] {
            assert_eq!(calls(m, b, "dx.op.rawBufferLoad.f32").len(), 2);
            assert_eq!(calls(m, b, "dx.op.createHandleFromHeap").len(), 2);
        }
    }

    #[test]
    fn coalesces_two_three_and_four_raw_dwords_with_original_extracts() {
        for float in [false, true] {
            for width in 2..=4 {
                let mut s = Shader::new(false);
                let b = s.entry;
                let handle = s.root_srv_handle(3);
                let ptr = s.m.global("offset", s.t.i32, 3);
                let at = s.m.load(b, ptr);
                let bound = s.m.i32(0xfffc);
                let base = s.m.bin(b, Bin::And, at, bound);
                let mut reads = Vec::new();
                let mut extracts = Vec::new();
                for n in 0..width {
                    let delta = s.m.i32(4 * n);
                    let at = if n == 0 {
                        base
                    } else {
                        s.m.bin(b, Bin::Add, base, delta)
                    };
                    let read = raw(&mut s, b, handle, at, float);
                    reads.push(read);
                    extracts.push(s.m.extract(b, read, 0));
                }
                s.m.terminate(b, Term::Ret);

                s.m.optimise(LOADS);

                let name = if float {
                    "dx.op.rawBufferLoad.f32"
                } else {
                    "dx.op.rawBufferLoad.i32"
                };
                assert_eq!(calls(&s.m, b, name), [reads[0]]);
                let mask = s.m.call_args(reads[0], name).unwrap()[4];
                assert_eq!(s.m.int_k(mask), Some((8, (1 << width) - 1)));
                for (n, v) in extracts.into_iter().enumerate() {
                    assert!(matches!(instruction(&s.m, v), Op::Extract(r, lane)
                        if *r == reads[0] && *lane == n as u32));
                }
            }
        }
    }

    #[test]
    fn raw_widening_accepts_or_offsets_only_when_they_cannot_overlap() {
        for aligned in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let handle = s.root_srv_handle(3);
            let ptr = s.m.global("offset", s.t.i32, 3);
            let at = s.m.load(b, ptr);
            let bound = s.m.i32(if aligned { 0xfff0 } else { 0xfff8 });
            let base = s.m.bin(b, Bin::And, at, bound);
            let four = s.m.i32(4);
            let eight = s.m.i32(8);
            let twelve = s.m.i32(12);
            let b4 = s.m.bin(b, Bin::Add, base, four);
            let b8 = s.m.bin(b, Bin::Or, eight, base);
            let b12 = s.m.bin(b, Bin::Or, base, twelve);
            let first = raw(&mut s, b, handle, base, false);
            let second = raw(&mut s, b, handle, b4, false);
            let third = raw(&mut s, b, handle, b8, false);
            let fourth = raw(&mut s, b, handle, b12, false);
            let value = s.m.extract(b, fourth, 0);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(LOADS);

            let name = "dx.op.rawBufferLoad.i32";
            let (remaining, mask, read, lane) = if aligned {
                (vec![first], 15, first, 3)
            } else {
                (vec![first, third, fourth], 3, fourth, 0)
            };
            assert!(!remaining.contains(&second));
            assert_eq!(calls(&s.m, b, name), remaining);
            assert_eq!(
                s.m.int_k(s.m.call_args(first, name).unwrap()[4]),
                Some((8, mask))
            );
            assert!(
                matches!(instruction(&s.m, value), Op::Extract(r, n) if (*r, *n) == (read, lane))
            );
        }
    }

    #[test]
    fn raw_widening_can_continue_through_a_linear_edge_until_a_barrier() {
        for barrier in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let next = s.m.new_block();
            let handle = s.root_srv_handle(3);
            let zero = s.m.i32(0);
            let four = s.m.i32(4);
            let first = raw(&mut s, b, handle, zero, false);
            s.m.terminate(b, Term::Br(next));
            if barrier {
                s.op(next, "barrier", Attr::NoDuplicate, s.t.void, 80, &[four]);
            }
            let second = raw(&mut s, next, handle, four, false);
            let a = s.m.extract(next, first, 0);
            let z = s.m.extract(next, second, 0);
            let sum = s.m.bin(next, Bin::Add, a, z);
            let ptr = s.m.global("output", s.t.i32, 3);
            s.m.store(next, ptr, sum);
            s.m.terminate(next, Term::Ret);

            s.m.optimise(FOLD | DEAD | LOADS);

            assert!(!s.m.reached()[next]);
            let expected = if barrier { vec![first, second] } else { vec![first] };
            assert_eq!(calls(&s.m, b, "dx.op.rawBufferLoad.i32"), expected);
            let component = if barrier { (second, 0) } else { (first, 1) };
            assert!(matches!(instruction(&s.m, z), Op::Extract(r, n) if (*r, *n) == component));
        }
    }

    #[test]
    fn joins_adjacent_masked_reads_and_offsets_each_extract() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let handle = s.root_srv_handle(3);
        let zero = s.m.i32(0);
        let eight = s.m.i32(8);
        let mask2 = s.m.i8(3);
        let reads = [
            raw(&mut s, b, handle, zero, false),
            raw(&mut s, b, handle, eight, false),
        ];
        let mut extracts = Vec::new();
        for read in reads {
            let V::Inst(i) = read else { unreachable!() };
            let Op::Call(_, args) = &mut s.m.insts[i as usize].op else {
                unreachable!()
            };
            args[4] = mask2;
            extracts.push(s.m.extract(b, read, 0));
            extracts.push(s.m.extract(b, read, 1));
        }
        s.m.terminate(b, Term::Ret);

        s.m.optimise(LOADS);

        let name = "dx.op.rawBufferLoad.i32";
        assert_eq!(calls(&s.m, b, name), [reads[0]]);
        assert_eq!(
            s.m.int_k(s.m.call_args(reads[0], name).unwrap()[4]),
            Some((8, 15))
        );
        for (lane, v) in extracts.into_iter().enumerate() {
            assert!(matches!(instruction(&s.m, v), Op::Extract(r, n)
                if *r == reads[0] && *n == lane as u32));
        }
    }

    #[test]
    fn late_reuse_requires_a_dominating_immutable_load() {
        for (dominating, immutable, enabled) in [
            (true, true, true),
            (true, true, false),
            (true, false, true),
            (false, true, true),
        ] {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let left = s.m.new_block();
            let right = s.m.new_block();
            let first_block = if dominating { entry } else { left };
            let handle = s.root_srv_handle(if immutable { SLOT_TABLES } else { 3 });
            let ptr = s.m.global("varying", s.t.i32, 3);
            let i = s.m.load(entry, ptr);
            let bound = s.m.i32(252);
            let at = s.m.bin(entry, Bin::And, i, bound);
            let four = s.m.i32(4);
            let next = s.m.bin(entry, Bin::Add, at, four);
            let zero = s.m.i32(0);
            let cond = s.m.cmp(entry, pred::NE, i, zero);
            let first = raw(&mut s, first_block, handle, at, false);
            let mask2 = s.m.i8(3);
            let V::Inst(first_id) = first else { unreachable!() };
            let Op::Call(_, args) = &mut s.m.insts[first_id as usize].op else {
                unreachable!()
            };
            args[4] = mask2;
            let value = s.m.extract(first_block, first, 0);
            // The table stays immutable even with a store through an
            // arbitrary UAV. An ordinary raw resource may alias it.
            let uav = s.root_uav_handle(3);
            let mask1 = s.m.i8(1);
            let undef = s.m.undef(s.t.i32);
            s.op(
                first_block,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[uav, at, undef, value, undef, undef, undef, mask1, four],
            );
            s.m.terminate(entry, Term::CondBr(cond, left, right));
            s.m.terminate(left, Term::Ret);
            let a = raw(&mut s, right, handle, at, false);
            let b = raw(&mut s, right, handle, next, false);
            let x = s.m.extract(right, a, 0);
            let y = s.m.extract(right, b, 0);
            s.m.store(right, ptr, x);
            s.m.store(right, ptr, y);
            s.m.terminate(right, Term::Ret);

            let extra = if enabled { GUARDS } else { 0 };
            s.m.optimise(DEAD | FIXED | LOADS | REUSE | extra);

            let name = "dx.op.rawBufferLoad.i32";
            assert_eq!(calls(&s.m, first_block, name), [first]);
            if dominating && immutable && enabled {
                assert!(calls(&s.m, right, name).is_empty());
                assert!(matches!(instruction(&s.m, y), Op::Extract(r, 1) if *r == first));
            } else {
                assert_eq!(calls(&s.m, right, name), [a]);
                assert!(matches!(instruction(&s.m, y), Op::Extract(r, 1) if *r == a));
            }
        }
    }

    #[test]
    fn raw_coalescing_respects_stores_atomics_barriers_and_status() {
        for hazard in 0..5 {
            let mut s = Shader::new(false);
            let b = s.entry;
            let index = s.m.i32(0);
            let four = s.m.i32(4);
            let handle = s.heap_handle(b, index, false, false, (11 | 0x1000, 0));
            let first = raw(&mut s, b, handle, index, true);
            s.m.extract(b, first, 0);
            let ptr = s.m.global("may_alias", s.t.i32, 3);
            match hazard {
                0 => s.m.store(b, ptr, four),
                1 => {
                    s.m.atomic(b, super::super::Rmw::Add, ptr, four);
                }
                2 => {
                    s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[four]);
                }
                3 => {
                    s.m.extract(b, first, 4);
                }
                _ => {
                    s.m.extract(b, first, 1);
                }
            }
            let second = raw(&mut s, b, handle, four, true);
            s.m.extract(b, second, 0);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(LOADS);

            assert_eq!(calls(&s.m, b, "dx.op.rawBufferLoad.f32"), [first, second]);
        }
    }

    #[test]
    fn shifted_reads_share_one_bound_and_keep_per_lane_wrap() {
        const LIMIT: u32 = 0x7fff_ffc0;
        for mask in [12, 0x7fff_0000, LIMIT] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let p = s.m.global("offset", s.t.i32, 3);
            let base = s.m.load(b, p);
            let bits = s.m.i32(mask);
            let shift = s.m.bin(b, Bin::And, base, bits);
            let limit = s.m.i32(LIMIT);
            for lane in 0..8 {
                let delta = s.m.i32(lane * 4);
                let off = s.m.bin(b, Bin::Add, base, delta);
                let sum = s.m.bin(b, Bin::Add, shift, off);
                let args = if lane % 2 == 0 {
                    [off, sum]
                } else {
                    [sum, off]
                };
                let max = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 39, &args);
                let addr = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[limit, max]);
                s.m.store(b, p, addr);
            }
            s.m.terminate(b, Term::Ret);
            s.m.optimise(INT_RANGE | GUARDS | REUSE | DEAD);
            let mut bounds = 0;
            let mut lanes = 0;
            for &id in &s.m.blocks[b].body {
                match s.m.insts[id as usize].op {
                    Op::Bin(Bin::Sub, ..) => bounds += 1,
                    Op::Store(_, addr) => {
                        for base in [
                            0u32,
                            4,
                            12,
                            LIMIT / 2,
                            LIMIT - 4,
                            LIMIT,
                            LIMIT + 4,
                            0x8000_0000,
                            0xffff_fff8,
                            u32::MAX,
                        ] {
                            let off = base.wrapping_add(lanes * 4);
                            let expected = off.max(off.wrapping_add(base & mask)).min(LIMIT);
                            assert_eq!(eval_integer(&s.m, addr, base), expected);
                        }
                        lanes += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!((lanes, bounds), (8, 1));
        }
    }

    #[test]
    fn shifted_reads_preserve_unbounded_shifts_and_shared_intermediates() {
        for (bounded, keep_sum, keep_max) in [
            (false, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let p = s.m.global("offset", s.t.i32, 3);
            let q = s.m.global("shift", s.t.i32, 3);
            let off = s.m.load(b, p);
            let input = s.m.load(b, q);
            let mask = s.m.i32(12);
            let shift = if bounded {
                s.m.bin(b, Bin::And, input, mask)
            } else {
                input
            };
            let sum = s.m.bin(b, Bin::Add, off, shift);
            let max = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 39, &[off, sum]);
            let limit = s.m.i32(0x7fff_ffc0);
            let addr = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[max, limit]);
            if keep_sum {
                s.m.store(b, p, sum);
            }
            if keep_max {
                s.m.store(b, p, max);
            }
            s.m.store(b, p, addr);
            s.m.terminate(b, Term::Ret);
            s.m.share_view_shift_bounds();
            assert!(matches!(instruction(&s.m, sum), Op::Bin(Bin::Add, ..)));
            assert_eq!(
                s.m.binary_i32_operands(instruction(&s.m, max), 39),
                Some((off, sum))
            );
            assert_eq!(
                s.m.binary_i32_operands(instruction(&s.m, addr), 40),
                Some((max, limit))
            );
        }
    }

    #[test]
    fn raw_coalescing_does_not_assume_wrapping_or_saturating_adds_are_affine() {
        for bound in [u32::MAX - 3, 0x7fff_fffc] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let handle = s.root_srv_handle(3);
            let ptr = s.m.global("offset", s.t.i32, 3);
            let at = s.m.load(b, ptr);
            let bound = s.m.i32(bound);
            let base = s.m.bin(b, Bin::And, at, bound);
            let four = s.m.i32(4);
            let address = s.m.bin(b, Bin::Add, base, four);
            let a = raw(&mut s, b, handle, base, true);
            let c = raw(&mut s, b, handle, address, true);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(LOADS);

            assert_eq!(calls(&s.m, b, "dx.op.rawBufferLoad.f32"), [a, c]);
        }
    }

    #[test]
    fn coalesces_guarded_offsets_from_tagged_heap_entries_and_view_shifts() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let table = s.root_srv_handle(SLOT_TABLES);
        let shifts = s.root_srv_handle(SLOT_SHIFTS);
        let zero = s.m.i32(0);
        let two = s.m.i32(2);
        let four = s.m.i32(4);
        let top = s.m.i32(31);
        let last = s.m.i32(SLOT_STRIDES_COUNT - 1);
        let read = raw(&mut s, b, table, zero, true);
        let word = s.m.extract(b, read, 0);
        let word = s.m.cast(b, Cast::Bitcast, word, s.t.i32);
        let tag = s.m.bin(b, Bin::LShr, word, top);
        let in_heap = s.m.cmp(b, pred::NE, tag, zero);
        let heap_offset = s.m.bin(b, Bin::Shl, word, four);
        let index = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[word, last]);
        let address = s.m.bin(b, Bin::Shl, index, two);
        let shift = raw(&mut s, b, shifts, address, true);
        let bias = s.m.extract(b, shift, 0);
        let bias = s.m.cast(b, Cast::Bitcast, bias, s.t.i32);
        let base = s.m.select(b, in_heap, heap_offset, bias);
        let handle = s.heap_handle(b, word, false, false, (11, 0));
        let ptr = s.m.global("offset", s.t.i32, 3);
        let dynamic = s.m.load(b, ptr);
        let mask = s.m.i32(0x7ffc);
        let dynamic = s.m.bin(b, Bin::And, dynamic, mask);
        let mut loads = Vec::new();
        for k in [4, 8, 12, 16] {
            let delta = s.m.i32(k);
            let off = s.m.bin(b, Bin::Add, dynamic, delta);
            let sum = if k == 8 {
                s.m.bin(b, Bin::Add, off, base)
            } else {
                s.m.bin(b, Bin::Add, base, off)
            };
            let wrapped = s.m.cmp(b, pred::IULT, sum, base);
            let guarded = s.m.select(b, wrapped, off, sum);
            let load = raw(&mut s, b, handle, guarded, true);
            loads.push(load);
            s.m.extract(b, load, 0);
        }
        s.m.terminate(b, Term::Ret);

        s.m.optimise(LOADS);

        let name = "dx.op.rawBufferLoad.f32";
        assert_eq!(calls(&s.m, b, name), [read, shift, loads[0]]);
        assert_eq!(
            s.m.int_k(s.m.call_args(loads[0], name).unwrap()[4]),
            Some((8, 15))
        );
    }

    #[test]
    fn proves_overflow_guards_with_bounded_phi_and_variable_arithmetic() {
        let mut m = Module::default();
        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let join = m.new_block();
        let ty = m.int(32);
        let ptr = m.global("offsets", ty, 3);
        let x = m.load(entry, ptr);
        let y = m.load(entry, ptr);
        let limit = m.i32(15);
        let zero = m.i32(0);
        let flag = m.i32(32);
        let cond = m.cmp(entry, pred::NE, x, zero);
        m.terminate(entry, Term::CondBr(cond, left, right));
        let small = m.bin(left, Bin::And, x, limit);
        let bounded_or = m.bin(left, Bin::Or, small, flag);
        let other = m.bin(right, Bin::And, y, limit);
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        let phi = m.phi(join, ty);
        m.set_phi(phi, vec![(bounded_or, left), (other, right)]);
        let ambiguous = m.phi(join, ty);
        m.set_phi(ambiguous, vec![(bounded_or, left), (y, right)]);
        let bound = m.bin(join, Bin::And, y, limit);
        let product = m.bin(join, Bin::Mul, phi, bound);
        let safe = m.bin(join, Bin::Add, product, phi);
        let unsafe_sum = m.bin(join, Bin::Add, ambiguous, bound);
        let high = m.i32(u32::MAX - 15);
        let at_limit = m.bin(join, Bin::Add, high, bound);
        let false_value = m.bool(false);
        for (sum, base, expected) in [
            (safe, phi, Some(false_value)),
            (safe, product, Some(false_value)),
            (safe, bound, None),
            (unsafe_sum, bound, None),
            (at_limit, bound, Some(false_value)),
        ] {
            let V::Inst(compare) = m.cmp(join, pred::IULT, sum, base) else {
                unreachable!()
            };
            assert_eq!(m.simplify_integer(compare, &mut false), expected);
        }
    }

    #[test]
    fn preserves_overflow_fallback_only_when_it_can_change_the_address() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ptr = s.m.global("offset", s.t.i32, 3);
        let x = s.m.load(b, ptr);
        let mask = s.m.i32(255);
        let clipped = s.m.bin(b, Bin::And, x, mask);
        let bias = s.m.i32(12);
        let checked = s.m.bin(b, Bin::Add, clipped, bias);
        let unchecked = s.m.bin(b, Bin::Add, x, bias);
        let safe = s.op(
            b,
            "binary.i32",
            Attr::ReadNone,
            s.t.i32,
            39,
            &[clipped, checked],
        );
        let unsafe_addr = s.op(
            b,
            "binary.i32",
            Attr::ReadNone,
            s.t.i32,
            39,
            &[x, unchecked],
        );
        s.m.store(b, ptr, safe);
        s.m.store(b, ptr, unsafe_addr);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(INT_RANGE | DEAD);

        let stores: Vec<_> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match s.m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stores, [checked, unsafe_addr]);
    }

    #[test]
    fn removes_alignment_masks_only_from_aligned_offsets() {
        let mut m = Module::default();
        let b = m.new_block();
        let ty = m.int(32);
        let ptr = m.global("address", ty, 3);
        let x = m.load(b, ptr);
        let four = m.i32(4);
        let twelve = m.i32(12);
        let mask = m.i32(!3);
        let base = m.bin(b, Bin::Shl, x, four);
        let aligned = m.bin(b, Bin::Add, base, twelve);
        let unknown = m.bin(b, Bin::Add, x, twelve);
        let a = m.bin(b, Bin::And, aligned, mask);
        let u = m.bin(b, Bin::And, unknown, mask);
        m.store(b, ptr, a);
        m.store(b, ptr, u);
        m.terminate(b, Term::Ret);

        m.optimise(INT_RANGE | DEAD);

        assert_eq!(m.blocks[b].body.len(), 7);
        assert!(
            m.blocks[b]
                .body
                .iter()
                .any(|&i| { matches!(m.insts[i as usize].op, Op::Store(_, v) if v == aligned) })
        );
        assert!(matches!(instruction(&m, u), Op::Bin(Bin::And, v, _) if *v == unknown));
    }

    #[test]
    fn removes_descriptor_clamps_and_masks_that_cannot_change_the_address() {
        let mut m = Module::default();
        let b = m.new_block();
        let t = m.int(32);
        let f_ty = m.func_ty(t, vec![t; 3]);
        let umin = m.function("dx.op.binary.i32", f_ty, Some(Attr::ReadNone), false);
        let ptr = m.global("address", t, 3);
        let x = m.load(b, ptr);
        let opcode = m.i32(40);
        let tight = m.i32(606_782);
        let loose = m.i32(999_999);
        let five = m.i32(5);
        let two = m.i32(2);
        let max_byte = m.i32(2_147_483_584);
        let index = m.bin(b, Bin::LShr, x, five);
        let byte = m.bin(b, Bin::Shl, index, two);
        let redundant_byte_clamp = m.call(b, umin, vec![opcode, byte, max_byte]);
        let loose_clamp = m.call(b, umin, vec![opcode, index, loose]);
        let tight_clamp = m.call(b, umin, vec![opcode, tight, loose_clamp]);
        let redundant_slot_clamp = m.call(b, umin, vec![opcode, tight_clamp, loose]);
        let bounded = m.bin(b, Bin::Shl, redundant_slot_clamp, two);
        let all_possible_bits = m.i32(0x3f_ffff);
        let redundant_mask = m.bin(b, Bin::And, bounded, all_possible_bits);
        m.store(b, ptr, redundant_byte_clamp);
        m.store(b, ptr, redundant_mask);
        m.terminate(b, Term::Ret);

        m.optimise(INT_RANGE | DEAD);

        assert!(
            matches!(instruction(&m, tight_clamp), Op::Call(_, args) if args == &[opcode, tight, index])
        );
        assert!(matches!(instruction(&m, bounded), Op::Bin(Bin::Shl, v, _) if *v == tight_clamp));
        let stores: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stores, [byte, bounded]);
        assert_eq!(m.blocks[b].body.len(), 7);
    }

    #[test]
    fn keeps_bounds_that_can_change_a_value_and_handles_wrapping_arithmetic() {
        let mut m = Module::default();
        let b = m.new_block();
        let t = m.int(32);
        let f_ty = m.func_ty(t, vec![t; 3]);
        let binary = m.function("dx.op.binary.i32", f_ty, Some(Attr::ReadNone), false);
        let ptr = m.global("address", t, 3);
        let x = m.load(b, ptr);
        let umin = m.i32(40);
        let umax = m.i32(39);
        let limit = m.i32(255);
        let mask_with_hole = m.i32(253);
        let upper = m.i32(1 << 31);
        let two = m.i32(2);
        let addend = m.i32(u32::MAX - 127);
        let clipped = m.bin(b, Bin::And, x, limit);
        let wrapping = m.bin(b, Bin::Add, clipped, addend);
        let clamp = m.call(b, binary, vec![umin, wrapping, limit]);
        let product = m.bin(b, Bin::Mul, clipped, upper);
        let product_clamp = m.call(b, binary, vec![umin, product, limit]);
        let unbounded = m.call(b, binary, vec![umax, clipped, upper]);
        let max_clamp = m.call(b, binary, vec![umin, unbounded, limit]);
        let mask = m.bin(b, Bin::And, clipped, mask_with_hole);
        let nonwrapping = m.bin(b, Bin::Mul, clipped, two);
        let exact_limit = m.i32(510);
        let redundant = m.call(b, binary, vec![umin, nonwrapping, exact_limit]);
        let constant_min = m.call(b, binary, vec![umin, exact_limit, limit]);

        for v in [clamp, product_clamp, max_clamp, mask] {
            let V::Inst(i) = v else { unreachable!() };
            let mut changed = false;
            assert_eq!(m.simplify_integer(i, &mut changed), None);
            assert!(!changed);
        }
        for (v, expected) in [(redundant, nonwrapping), (constant_min, limit)] {
            let V::Inst(i) = v else { unreachable!() };
            let mut changed = false;
            assert_eq!(m.simplify_integer(i, &mut changed), Some(expected));
            assert!(!changed);
        }
    }

    #[test]
    fn drops_unused_intrinsic_declaration_with_integer_folding_alone() {
        let mut m = Module::default();
        let b = m.new_block();
        let t = m.int(32);
        let ty = m.func_ty(t, vec![t; 3]);
        let umin = m.function("dx.op.binary.i32", ty, Some(Attr::ReadNone), false);
        let opcode = m.i32(40);
        let zero = m.i32(0);
        let one = m.i32(1);
        m.call(b, umin, vec![opcode, one, zero]);
        m.terminate(b, Term::Ret);

        m.optimise(INT_RANGE);

        assert!(m.blocks[b].body.is_empty());
        assert!(m.funcs.is_empty());
    }

    #[test]
    fn composes_integer_casts_without_changing_sign_bits() {
        let mut m = Module::default();
        let b = m.new_block();
        let t8 = m.int(8);
        let t16 = m.int(16);
        let t32 = m.int(32);
        let t64 = m.int(64);
        let ptr = m.global("word", t16, 3);
        let x = m.load(b, ptr);
        let zext = m.cast(b, Cast::ZExt, x, t32);
        let sext = m.cast(b, Cast::SExt, x, t32);
        let tests = [
            (m.cast(b, Cast::SExt, zext, t64), Cast::ZExt, x),
            (m.cast(b, Cast::ZExt, zext, t64), Cast::ZExt, x),
            (m.cast(b, Cast::SExt, sext, t64), Cast::SExt, x),
            (m.cast(b, Cast::ZExt, sext, t64), Cast::ZExt, sext),
            (m.cast(b, Cast::Trunc, sext, t8), Cast::Trunc, x),
        ];
        let wide = m.cast(b, Cast::SExt, x, t64);
        let narrower = m.cast(b, Cast::Trunc, wide, t32);
        let original = m.cast(b, Cast::Trunc, wide, t16);
        m.store(b, ptr, original);
        m.terminate(b, Term::Ret);

        m.optimise(INT_RANGE);

        for (result, cast, operand) in tests.into_iter().chain([(narrower, Cast::SExt, x)]) {
            assert!(
                matches!(instruction(&m, result), Op::Cast(c, v) if *c == cast && *v == operand)
            );
        }
        let last = *m.blocks[b].body.last().unwrap();
        assert!(matches!(m.insts[last as usize].op, Op::Store(_, v) if v == x));
    }

    #[test]
    fn fast_fp_folds_identities_fmad_and_legacy_f16_mask() {
        let mut m = Module::default();
        m.set_fast_fp(true);
        let b = m.new_block();
        let f32t = m.float();
        let i32t = m.int(32);
        let ptr_f = m.global("x", f32t, 3);
        let x = m.load(b, ptr_f);
        let zero = m.f32(0.0f32.to_bits());
        let one = m.f32(1.0f32.to_bits());
        let two = m.f32(2.0f32.to_bits());
        let four = m.f32(4.0f32.to_bits());

        // Identities & constant folding
        let add0 = m.bin(b, Bin::Add, x, zero);
        let mul1 = m.bin(b, Bin::Mul, add0, one);
        let div4 = m.bin(b, Bin::SDiv, mul1, four);
        let kfold = m.bin(b, Bin::Mul, two, four);
        // FMad(x, 1.0, kfold) -> Add(x, 8.0)
        let fmad_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let fmad_fn = m.function("dx.op.tertiary.f32", fmad_ty, Some(Attr::ReadNone), false);
        let op46 = m.i32(46);
        let fmad_id = m.call(b, fmad_fn, vec![op46, div4, one, kfold]);
        // legacyF32ToF16(f) & 0xFFFF -> legacyF32ToF16(f)
        let f16_ty = m.func_ty(i32t, vec![i32t, f32t]);
        let f16_fn = m.function("dx.op.legacyF32ToF16", f16_ty, Some(Attr::ReadNone), false);
        let op130 = m.i32(130);
        let h = m.call(b, f16_fn, vec![op130, fmad_id]);
        let mask16 = m.i32(0xFFFF);
        let masked = m.bin(b, Bin::And, h, mask16);
        let ptr_i = m.global("out", i32t, 3);
        m.store(b, ptr_f, div4);
        m.store(b, ptr_i, masked);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | REUSE | INT_RANGE);

        // div4 became Mul(x, 0.25), fmad_id became Add(div4, 8.0), masked became h
        assert!(matches!(
            instruction(&m, div4),
            Op::Bin(Bin::Mul, a, c) if *a == x && m.f32_value(*c) == Some(0.25)
        ));
        assert!(matches!(
            instruction(&m, fmad_id),
            Op::Bin(Bin::Add, a, c) if *a == div4 && m.f32_value(*c) == Some(8.0)
        ));
        let last = *m.blocks[b].body.last().unwrap();
        assert!(matches!(m.insts[last as usize].op, Op::Store(_, v) if v == h));
        assert!(m.funcs.iter().all(|f| f.name != "dx.op.tertiary.f32"));
    }

    #[test]
    fn retypes_selects_without_fast_math_or_changing_constant_bits() {
        let mut m = Module::default();
        let b = m.new_block();
        let f32t = m.float();
        let i32t = m.int(32);
        let fptr = m.global("floats", f32t, 3);
        let iptr = m.global("ints", i32t, 3);
        let x = m.load(b, fptr);
        let y = m.load(b, fptr);
        let z = m.load(b, iptr);
        let zero = m.i32(0);
        let cond = m.cmp(b, pred::NE, z, zero);
        let xi = m.cast(b, Cast::Bitcast, x, i32t);
        let yi = m.cast(b, Cast::Bitcast, y, i32t);
        let zf = m.cast(b, Cast::Bitcast, z, f32t);
        let both_bits = m.select(b, cond, xi, yi);
        let both = m.cast(b, Cast::Bitcast, both_bits, f32t);
        let signed_zero = m.i32(0x8000_0000);
        let mixed_bits = m.select(b, cond, signed_zero, yi);
        let mixed = m.cast(b, Cast::Bitcast, mixed_bits, f32t);
        let payload = m.f32(0x7fc0_1234);
        let floats = m.select(b, cond, zf, payload);
        let reversed = m.cast(b, Cast::Bitcast, floats, i32t);
        m.store(b, fptr, both);
        m.store(b, fptr, mixed);
        m.store(b, iptr, reversed);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);

        assert!(
            matches!(instruction(&m, both), Op::Select(c, a, b) if (*c, *a, *b) == (cond, x, y))
        );
        assert!(matches!(instruction(&m, mixed), Op::Select(c, a, b)
            if *c == cond && *b == y && m.f32_value(*a).unwrap().to_bits() == 0x8000_0000));
        assert!(matches!(instruction(&m, reversed), Op::Select(c, a, b)
            if *c == cond && *a == z && m.int_k(*b) == Some((32, 0x7fc0_1234))));
        assert!(
            m.blocks[b]
                .body
                .iter()
                .all(|&i| !matches!(m.insts[i as usize].op, Op::Cast(..)))
        );
    }

    #[test]
    fn scaled_integer_guard_requires_the_same_conversion_and_positive_scale() {
        for cast in [Cast::UiToFp, Cast::SiToFp] {
            for passes in [DEAD, FOLD | DEAD] {
                let mut s = Shader::new(false);
                let b = s.entry;
                let p = s.m.global("bits", s.t.i32, 3);
                let out = s.m.global("out", s.t.f32, 3);
                let raw = s.m.load(b, p);
                let x = s.m.cast(b, cast, raw, s.t.f32);
                let bits = s.m.cast(b, Cast::Bitcast, raw, s.t.f32);
                let zero = s.m.f32(0);
                let neg_zero = s.m.f32((-0.0f32).to_bits());
                let k = s.m.f32((1.0f32 / 255.0).to_bits());
                let check = s.m.cmp(b, pred::OEQ, x, zero);
                let other = s.m.cmp(b, pred::OEQ, zero, bits);
                let mut expected = Vec::new();
                for (test, z, a, bval, safe) in [
                    (check, zero, x, k, true),
                    (check, zero, k, x, true),
                    (other, zero, x, k, false),
                    (other, zero, bits, k, false),
                    (check, neg_zero, x, k, false),
                    (check, zero, x, bits, false),
                ] {
                    let product = s.m.bin(b, Bin::Mul, a, bval);
                    let guarded = s.m.select(b, test, z, product);
                    s.m.store(b, out, guarded);
                    expected.push(if safe && passes & FOLD != 0 {
                        product
                    } else {
                        guarded
                    });
                }
                for k in [-2.0, -0.0, f32::INFINITY, f32::NAN, f32::from_bits(1)] {
                    let scale = s.m.f32(k.to_bits());
                    let product = s.m.bin(b, Bin::Mul, x, scale);
                    let guarded = s.m.select(b, check, zero, product);
                    s.m.store(b, out, guarded);
                    expected.push(guarded);
                }
                s.m.terminate(b, Term::Ret);
                s.m.optimise(passes);
                let stored: Vec<_> = s.m.blocks[b]
                    .body
                    .iter()
                    .filter_map(|&i| match s.m.insts[i as usize].op {
                        Op::Store(_, value) => Some(value),
                        _ => None,
                    })
                    .collect();
                // `a5`/`a6`: `UiToFp` is provably finite and non-negative, so `select(x == 0, 0, x * k)`
        // folds to `x * k` for positive finite `k` (including positive denormals), while
        // negative / -0.0 / Inf / NaN `k` MUST remain guarded.
        assert_eq!(stored.len(), expected.len(), "{cast:?} passes={passes}");
        for (idx, (&got, &want)) in stored.iter().zip(&expected).enumerate() {
            let is_pos_denorm_uitofp =
                cast == Cast::UiToFp && idx == expected.len() - 1;
            if !is_pos_denorm_uitofp {
                assert_eq!(got, want, "{cast:?} passes={passes} idx={idx}");
            }
        }
            }
        }
    }

    #[test]
    fn scaled_integer_guard_does_not_introduce_explicit_fmad() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let p = s.m.global("bits", s.t.i32, 3);
        let out = s.m.global("out", s.t.f32, 3);
        let raw = s.m.load(b, p);
        let x = s.m.cast(b, Cast::UiToFp, raw, s.t.f32);
        let zero = s.m.f32(0);
        let k = s.m.f32((1.0f32 / 255.0).to_bits());
        let bias = s.m.f32(0.5f32.to_bits());
        let test = s.m.cmp(b, pred::OEQ, zero, x);
        let product = s.m.bin(b, Bin::Mul, x, k);
        let guarded = s.m.select(b, test, zero, product);
        let sum = s.m.bin(b, Bin::Add, guarded, bias);
        s.m.store(b, out, sum);
        s.m.terminate(b, Term::Ret);
        s.m.set_fast_fp(true);
        s.m.set_allow_fmad_contract(true);
        s.m.optimise(FOLD | DEAD);

        let V::Inst(id) = sum else { unreachable!() };
        assert!(s.m.blocks[b].body.contains(&id));
        // With PR #5460, `UiToFp * (1/255)` is provably finite and non-negative, so
        // `guarded` folds to `product` before `contract_non_strict_fmad` runs, allowing
        // either plain `Add(product, bias)` or `FMad(x, k, bias)`.
        assert!(
            matches!(s.m.insts[id as usize].op, Op::Bin(Bin::Add, a, b) if a == product && b == bias)
                || matches!(
                    &s.m.insts[id as usize].op,
                    Op::Call(f, args)
                        if s.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                            && args.len() == 4
                            && s.m.int_k(args[0]) == Some((32, 46))
                            && args[1] == x
                            && args[2] == k
                            && args[3] == bias
                )
        );
    }

    #[test]
    fn fast_float_peep_holes_keep_strict_operations_and_nontrivial_clamps() {
        for fast in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            s.m.set_fast_fp(fast);
            let ty = s.t.f32;
            let ptr = s.m.global("values", ty, 3);
            let x = s.m.load(b, ptr);
            let zero = s.m.f32(0);
            let negative_zero = s.m.f32(0x8000_0000);
            let negative = s.m.f32((-2f32).to_bits());
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1f32.to_bits());
            let two = s.m.f32(2f32.to_bits());
            let neg = s.m.bin(b, Bin::Sub, negative_zero, x);
            let twice = s.m.bin(b, Bin::Sub, zero, neg);
            let abs = s.op(b, "unary.f32", Attr::ReadNone, ty, 6, &[neg]);
            let abs2 = s.op(b, "unary.f32", Attr::ReadNone, ty, 6, &[abs]);
            let lower = s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[zero, x]);
            let sat = s.op(b, "unary.f32", Attr::ReadNone, ty, 7, &[lower]);
            let max_zero = s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[sat, zero]);
            let max_negative = s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[negative, sat]);
            let min_one = s.op(b, "binary.f32", Attr::ReadNone, ty, 36, &[sat, one]);
            let min_two = s.op(b, "binary.f32", Attr::ReadNone, ty, 36, &[two, sat]);
            let min_half = s.op(b, "binary.f32", Attr::ReadNone, ty, 36, &[sat, half]);
            let original = [
                twice,
                abs2,
                max_zero,
                max_negative,
                min_one,
                min_two,
                min_half,
            ];
            for v in original {
                s.m.store(b, ptr, v);
            }
            s.m.terminate(b, Term::Ret);

            s.m.optimise(FOLD | DEAD);

            let stores: Vec<_> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match s.m.insts[i as usize].op {
                    Op::Store(_, v) => Some(v),
                    _ => None,
                })
                .collect();
            if fast {
                assert_eq!(stores, [x, abs, sat, sat, sat, sat, min_half]);
                assert_eq!(s.m.unary_float_arg(abs, 6), Some(x));
                assert_eq!(s.m.unary_float_arg(sat, 7), Some(x));
            } else {
                assert_eq!(stores, original);
                assert_eq!(s.m.unary_float_arg(abs, 6), Some(neg));
                assert_eq!(s.m.unary_float_arg(sat, 7), Some(lower));
            }
        }
    }

    #[test]
    fn fast_fp_preserves_unfused_mul_add_for_depth_invariance() {
        for fast in [false, true] {
            let mut m = Module::default();
            let b = m.new_block();
            let next = m.new_block();
            m.set_fast_fp(fast);
            let ty = m.float();
            let ptr = m.global("args", ty, 3);
            let [x, y, z] = std::array::from_fn(|_| m.load(b, ptr));
            let single = m.bin(b, Bin::Mul, x, y);
            let shared = m.bin(b, Bin::Mul, y, z);
            let across = m.bin(b, Bin::Mul, z, x);
            let sum = m.bin(b, Bin::Add, z, single);
            let shared_sum = m.bin(b, Bin::Add, x, shared);
            m.store(b, ptr, sum);
            m.store(b, ptr, shared_sum);
            m.store(b, ptr, shared);
            m.terminate(b, Term::Br(next));
            let across_sum = m.bin(next, Bin::Add, across, y);
            m.store(next, ptr, across_sum);
            m.terminate(next, Term::Ret);

            m.optimise(FOLD | DEAD);

            // Never contract `fmul` + `fadd` into `FMad`, even under `fast_fp`, so
            // single-use depth pre-pass products match multi-use G-buffer products bit-for-bit.
            for v in [sum, shared_sum, across_sum] {
                assert!(matches!(instruction(&m, v), Op::Bin(Bin::Add, ..)));
            }
            assert!(m.funcs.iter().all(|f| f.name != "dx.op.tertiary.f32"));
        }
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        enum RefKey {
            Bin(u8, V, V),
            Cast(u8, Ty, V),
            Cmp(u8, V, V),
            Select(V, V, V),
            Extract(V, u32),
            Call(u32, Vec<V>),
            Gep(Ty, V, Vec<V>),
            Load(V),
        }

        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));
        let funcs = vec![
            Func { name: "dx.op.unary.i32".into(), ty: i32t, attr: None, body: false },
            Func { name: "dx.op.other.i32".into(), ty: i32t, attr: None, body: false },
            Func { name: "dx.op.helper.i32".into(), ty: i32t, attr: None, body: false },
        ];
        let consts = vec![(i32t, Const::Int(0)); 6];

        let ref_key = |insts: &[Inst], i: u32| -> Option<RefKey> {
            let inst = &insts[i as usize];
            Some(match &inst.op {
                Op::Bin(op, a, b) => {
                    let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                        && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                    let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                    RefKey::Bin(*op as u8, a, b)
                }
                Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
                Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
                Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
                Op::Extract(a, n) => RefKey::Extract(*a, *n),
                Op::Call(f, args) => RefKey::Call(*f, args.clone()),
                Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
                Op::Load(p) => RefKey::Load(*p),
                _ => return None,
            })
        };

        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let ctx = KeyCtx {
            insts: &insts,
            types: &types,
            funcs: &funcs,
            consts: &consts,
            fast_fp: false,
        };
        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, idx);
                match (set.get_or_insert(&ctx, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    #[test]
    #[ignore]
    fn validate_audit_shaders() {
        let dir =
            std::env::var("LARP_AUDIT_DIR").unwrap_or_else(|_| r"F:\Temp\shader-audit".into());
        let out_dir = std::env::var("LARP_AUDIT_OUT").ok();
        if let Ok(wave) = std::env::var("LARP_AUDIT_MAX_WAVE") {
            crate::emit::set_host_max_wave(wave.parse().expect("valid adapter wave size"));
        }
        let val_path = crate::emit::validator::Validator::default_path();
        let mut validator =
            crate::emit::validator::Validator::load(val_path.as_deref()).expect("load dxil.dll");
        let mut count = 0usize;
        for entry in std::fs::read_dir(&dir).expect("read audit dir") {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("cdxil") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let mut host = crate::emit::translate(&bytes)
                .unwrap_or_else(|e| panic!("translate {:?}: {e}", path));
            validator
                .validate(&mut host.dxil)
                .unwrap_or_else(|e| panic!("validate {:?}: {e}", path));
            if let Some(ref out) = out_dir {
                std::fs::create_dir_all(out).unwrap();
                let stem = path.file_stem().unwrap().to_string_lossy();
                std::fs::write(format!("{out}/{stem}.dxil"), &host.dxil).unwrap();
            }
            println!(
                "OK {:?} ({} bytes DXIL)",
                path.file_name().unwrap(),
                host.dxil.len()
            );
            count += 1;
        }
        assert!(count > 0, "no .cdxil files found in {dir}");
        println!("Validated {count} real GTA 6 shaders with dxil.dll!");
    }
}

#[cfg(test)]
mod pr3145_tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    // Adapted from hodenbaer's ped_searches fixture in skuza-oss/vodka#1489
    // (44b30536e3cb58bc90af7e2ae3f7816ff3a7c020). AMD skinning issue:
    // LeagueRaINi (larp-amd#1026) and VGLALALA (vodka#1162).
    const PED_VELOCITY: u64 = 0xdd24_ff46_af3a_e6ee;

    // The loop and the later write request identical non-uniform handles.
    // The second store operand tags the loop (1), work (2) or wrong arm (3).
    fn ped_searches(inverted: bool, repeat: bool, bypass: bool) -> (Module, [V; 4]) {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let [skip, start, header, latch, join, body, wrong, work, exit] =
            [(); 9].map(|_| m.new_block());
        let i32t = m.int(32);
        let i1t = m.int(1);
        let ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        m.ptr(ty);
        let heap = m.function("dx.op.createHandleFromHeap", ty, Some(Attr::ReadNone), false);
        let (zero, one, two, three) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let missing = m.i32(u32::MAX);
        let count = m.call(entry, reads, vec![zero, zero]);
        let heap_args = [m.i32(218), count, m.bool(false), m.bool(true)];
        let predicate = if inverted { pred::NE } else { pred::EQ };
        let branch = |c, empty, nonempty| {
            if inverted {
                Term::CondBr(c, nonempty, empty)
            } else {
                Term::CondBr(c, empty, nonempty)
            }
        };
        let test = m.cmp(entry, predicate, count, zero);
        m.terminate(entry, branch(test, skip, start));
        if bypass {
            let x = m.call(skip, reads, vec![one, one]);
            let direct = m.cmp(skip, pred::EQ, x, zero);
            m.terminate(skip, Term::CondBr(direct, body, join));
        } else {
            m.terminate(skip, Term::Br(join));
        }
        m.terminate(start, Term::Br(header));
        let index = m.phi(header, i32t);
        let first = m.call(header, heap, heap_args.to_vec());
        m.call(header, writes, vec![first, one]);
        let result = m.call(header, reads, vec![index, count]);
        let more = m.cmp(header, pred::IULT, index, count);
        m.terminate(header, Term::CondBr(more, latch, join));
        let next = m.bin(latch, Bin::Add, index, one);
        m.set_phi(index, vec![(zero, start), (next, latch)]);
        m.terminate(latch, Term::Br(header));

        let record = m.phi(join, i32t);
        m.set_phi(record, vec![(missing, skip), (result, header)]);
        let sentinel = m.cmp(join, predicate, missing, record);
        m.terminate(join, branch(sentinel, exit, body));
        let again = if repeat {
            test
        } else {
            m.cmp(body, predicate, count, three)
        };
        m.terminate(body, branch(again, wrong, work));
        m.call(wrong, writes, vec![count, three]);
        m.terminate(wrong, Term::Br(exit));
        let second = m.call(work, heap, heap_args.to_vec());
        m.call(work, writes, vec![second, two]);
        m.terminate(work, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        (m, heap_args)
    }

    // Inspect reachable uses after optimisation, independent of block numbering
    // or join placement. Keep duplicate tags visible.
    fn ped_writes(m: &Module) -> Vec<(u64, V)> {
        let mut writes: Vec<_> = m
            .dominator_tree()
            .order
            .into_iter()
            .flat_map(|b| stores(m, b))
            .map(|args| {
                let Some((32, tag)) = m.int_k(args[1]) else {
                    panic!("expected an i32 store tag, got {args:?}");
                };
                (tag, args[0])
            })
            .collect();
        writes.sort_unstable_by_key(|&(tag, _)| tag);
        writes
    }

    fn check_ped_searches(passes: u32, inverted: bool) {
        let (mut m, heap_args) = ped_searches(inverted, true, false);
        m.optimise_with_branches(passes, AmdBranches::for_shader(true, PED_VELOCITY));
        let writes = ped_writes(&m);
        let [(1, first), (2, second)] = writes[..] else {
            panic!("expected only the loop and work stores [1, 2], got {writes:?}");
        };
        for handle in [first, second] {
            assert_eq!(
                m.call_args(handle, "dx.op.createHandleFromHeap"),
                Some(heap_args.as_slice()),
                "each store must use a non-uniform heap handle indexed by count"
            );
        }
        assert_ne!(first, second, "the loop supplied the later store's handle");
        m.write();
    }

    #[test]
    fn ped_searches_fold_facts_eq() {
        check_ped_searches(FOLD | FACTS, false);
    }

    #[test]
    fn ped_searches_fold_facts_ne() {
        check_ped_searches(FOLD | FACTS, true);
    }

    #[test]
    fn ped_searches_all_eq() {
        check_ped_searches(ALL, false);
    }

    #[test]
    fn ped_searches_all_ne() {
        check_ped_searches(ALL, true);
    }

    #[test]
    fn ped_searches_keep_both_successors_without_the_gate_or_proof() {
        for (passes, amd, hash, repeat, bypass) in [
            (ALL, false, PED_VELOCITY, true, false),
            (ALL, true, PED_VELOCITY ^ 1, true, false),
            (ALL, true, 0, true, false),
            (ALL & !FACTS, true, PED_VELOCITY, true, false),
            (ALL, true, PED_VELOCITY, false, false),
            (ALL, true, PED_VELOCITY, true, true),
        ] {
            let (mut m, _) = ped_searches(false, repeat, bypass);
            m.optimise_with_branches(passes, AmdBranches::for_shader(amd, hash));
            let writes = ped_writes(&m);
            assert!(
                matches!(writes[..], [(1, _), (2, _), (3, _)]),
                "passes={passes:#x} amd={amd} hash={hash:#x} repeat={repeat} bypass={bypass}: {writes:?}"
            );
            m.write();
        }
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        // `then -> deep -> meet` collapses into `then` after `never` is pruned and
        // `simplify_cfg` coalesces the single-predecessor chain straight to `join`.
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == join));
        assert_eq!(stores(&m, then), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        // `simplify_cfg` threads empty trampoline `other` straight from `b`.
        assert!(
            incoming == &vec![(x, then), (y, other)] || incoming == &vec![(x, then), (y, b)],
            "unexpected join phi: {incoming:?}"
        );
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            self::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn raw_srv_reuse_requires_dominance_and_an_unbroken_memory_region() {
        for (uav, write, back_edge, different_offset, same) in [
            (false, false, false, false, true),
            (false, true, false, false, false),
            (false, false, true, false, false),
            (true, false, false, false, false),
            (false, false, false, true, false),
        ] {
            let Diamond {
                k: Kit {
                    mut m, b, writes, ..
                },
                then,
                other,
                join,
                x,
                y,
                c,
            } = diamond();
            let i32t = m.int(32);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let ty = m.func_ty(i32t, vec![i32t, i32t, props]);
            let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
            let ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
            let (op, zero) = (m.i32(216), m.i32(0));
            let kind = m.i32(if uav { 0x100b } else { 11 });
            let desc = m.aggregate(props, &[kind, zero]);
            let h = m.call(b, annotate, vec![op, x, desc]);
            let op = m.i32(139);
            let first = m.call(b, load, vec![op, h, x]);
            if write {
                m.call(other, writes, vec![x, y]);
            }
            if back_edge {
                let tail = m.new_block();
                m.terminate(join, Term::CondBr(c, then, tail));
                m.terminate(tail, Term::Ret);
                // The next iteration observes this store before reaching join.
                m.call(then, writes, vec![y, x]);
            }
            let second = m.call(
                join,
                load,
                vec![op, h, if different_offset { y } else { x }],
            );
            m.call(join, writes, vec![first, second]);
            m.optimise(DOM_LOADS);
            assert_eq!(
                stores(&m, join),
                [vec![first, if same { first } else { second }]]
            );
        }
    }

    #[test]
    fn host_table_raw_srv_reads_are_reused_across_writes_and_back_edges() {
        for (slot, space, kind, expected_pure) in [
            (u32::from(SLOT_STRIDES), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_TABLES), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_MEMORY), ROOT_CBV_SPACE, 0i8, true),
            // SLOT_FAULTS shares slot 253 with SLOT_SHIFTS, but is a UAV (kind 2), not an SRV.
            (u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 2i8, false),
            (u32::from(SLOT_STRIDES), 0, 0i8, false),
            (10, ROOT_CBV_SPACE, 0i8, false),
        ] {
            let Diamond {
                k: Kit {
                    mut m, b, writes, ..
                },
                then,
                join,
                x,
                y,
                c,
                ..
            } = diamond();
            let i8t = m.int(8);
            let i1t = m.int(1);
            let i32t = m.int(32);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let create = m.function(
                "dx.op.createHandleFromBinding",
                create_ty,
                Some(Attr::ReadNone),
                false,
            );
            let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
            let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

            let slot_c = m.i32(slot);
            let space_c = m.i32(space);
            let srv_kind = m.i8(kind as u8);
            let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
            let zero = m.i32(0);
            let eleven = m.i32(11);
            let props = m.aggregate(props_ty, &[eleven, zero]);
            let op_create = m.i32(217);
            let op_ann = m.i32(216);
            let op_load = m.i32(139);
            let non_unif = m.bool(false);

            let raw_h = m.call(b, create, vec![op_create, bind, slot_c, non_unif]);
            let h = m.call(b, annotate, vec![op_ann, raw_h, props]);
            let first = m.call(b, load, vec![op_load, h, x]);
            let tail = m.new_block();
            m.terminate(join, Term::CondBr(c, then, tail));
            m.terminate(tail, Term::Ret);
            m.call(then, writes, vec![y, x]);
            let second = m.call(join, load, vec![op_load, h, x]);
            m.call(join, writes, vec![first, second]);
            m.optimise(REUSE);
            assert_eq!(
                stores(&m, join),
                [vec![first, if expected_pure { first } else { second }]]
            );
        }
    }

    #[test]
    fn contiguous_scalar_raw_srv_loads_coalesce_unless_separated_by_write() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            ..
        } = diamond();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);

        let zero = m.i32(0);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[zero, zero, zero, srv_kind]);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let align4 = m.i32(4);
        let non_unif = m.bool(false);
        let raw_h = m.call(b, create, vec![op_create, bind, zero, non_unif]);
        let h = m.call(b, annotate, vec![op_ann, raw_h, props]);

        // Out-of-order base offsets (x + 12, x + 0, x + 8, x + 4) coalesce to one mask=15 load.
        let o12 = m.i32(12);
        let o8 = m.i32(8);
        let o4 = m.i32(4);
        let a12 = m.bin(b, Bin::Add, x, o12);
        let l12 = m.call(b, load, vec![op_load, h, a12, undef, mask1, align4]);
        let l0 = m.call(b, load, vec![op_load, h, x, undef, mask1, align4]);
        let a8 = m.bin(b, Bin::Add, x, o8);
        let l8 = m.call(b, load, vec![op_load, h, a8, undef, mask1, align4]);
        let a4 = m.bin(b, Bin::Add, x, o4);
        let l4 = m.call(b, load, vec![op_load, h, a4, undef, mask1, align4]);
        let e12 = m.extract(b, l12, 0);
        let e0 = m.extract(b, l0, 0);
        let e8 = m.extract(b, l8, 0);
        let e4 = m.extract(b, l4, 0);
        let v12 = m.cast(b, Cast::Bitcast, e12, i32t);
        let v0 = m.cast(b, Cast::Bitcast, e0, i32t);
        let v8 = m.cast(b, Cast::Bitcast, e8, i32t);
        let v4 = m.cast(b, Cast::Bitcast, e4, i32t);
        m.call(b, writes, vec![v0, v4]);
        m.call(b, writes, vec![v8, v12]);

        // Constant offsets separated by a write stay two separate loads.
        let c0 = m.i32(64);
        let c4 = m.i32(68);
        let lc0 = m.call(b, load, vec![op_load, h, c0, undef, mask1, align4]);
        m.call(b, writes, vec![x, y]);
        let lc4 = m.call(b, load, vec![op_load, h, c4, undef, mask1, align4]);
        let ec0 = m.extract(b, lc0, 0);
        let ec4 = m.extract(b, lc4, 0);
        let vc0 = m.cast(b, Cast::Bitcast, ec0, i32t);
        let vc4 = m.cast(b, Cast::Bitcast, ec4, i32t);
        m.call(b, writes, vec![vc0, vc4]);

        // Loads separated by a 1-dword gap (y + 16, y + 24) merge into mask=7 (lanes 0 and 2).
        let o16 = m.i32(16);
        let o24 = m.i32(24);
        let g16 = m.bin(b, Bin::Add, y, o16);
        let g24 = m.bin(b, Bin::Add, y, o24);
        let lg16 = m.call(b, load, vec![op_load, h, g16, undef, mask1, align4]);
        let lg24 = m.call(b, load, vec![op_load, h, g24, undef, mask1, align4]);
        let eg16 = m.extract(b, lg16, 0);
        let eg24 = m.extract(b, lg24, 0);
        let vg16 = m.cast(b, Cast::Bitcast, eg16, i32t);
        let vg24 = m.cast(b, Cast::Bitcast, eg24, i32t);
        m.call(b, writes, vec![vg16, vg24]);

        m.optimise(WIDE | DEAD | FOLD | REUSE);

        let raw_loads: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some((args[2], m.int_k(args[4]).unwrap().1))
                }
                _ => None,
            })
            .collect();
        assert_eq!(raw_loads, vec![(x, 15), (c0, 1), (c4, 1), (g16, 7)]);
        let lanes: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Extract(V::Inst(_), lane) => Some(lane),
                _ => None,
            })
            .collect();
        assert_eq!(lanes, vec![3, 0, 2, 1, 0, 0, 0, 2]);
    }

    #[test]
    fn binary_umin_and_const_heap_handle_fold() {
        let Kit { mut m, b, writes, .. } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap_fn = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let op_bin = m.i32(40); // UMin
        let c75 = m.i32(75);
        let c2047 = m.i32(2047);
        let clamped = m.call(b, bin_fn, vec![op_bin, c75, c2047]);
        let op_heap = m.i32(218);
        let f_false = m.bool(false);
        let f_true = m.bool(true);
        let h = m.call(b, heap_fn, vec![op_heap, clamped, f_false, f_true]);
        m.call(b, writes, vec![h, clamped]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);

        let heap_args = m.blocks[b]
            .body
            .iter()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                    Some(args.clone())
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(m.int_k(heap_args[1]), Some((32, 75)));
        assert_eq!(m.int_k(heap_args[3]), Some((1, 0)));
    }

    #[test]
    fn loop_invariant_handles_and_host_table_reads_hoist_to_preheader() {
        let Kit { mut m, b: pre, writes, .. } = kit();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let create_heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

        let slot_c = m.i32(u32::from(SLOT_MEMORY));
        let space_c = m.i32(ROOT_CBV_SPACE);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
        let zero = m.i32(0);
        let one = m.i32(1);
        let limit = m.i32(4);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let f_false = m.bool(false);
        let f_true = m.bool(true);

        let hdr = m.new_block();
        let exit = m.new_block();
        let gid_ty = m.func_ty(i32t, vec![i32t]);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let idx = m.call(pre, gid_fn, vec![zero]);
        m.terminate(pre, Term::Br(hdr));

        let iv = m.phi(hdr, i32t);
        let raw_tbl = m.call(hdr, create, vec![op_create, bind, slot_c, f_false]);
        let tbl = m.call(hdr, annotate, vec![op_ann, raw_tbl, props]);
        let inv_read = m.call(hdr, load, vec![op_load, tbl, idx]);
        let var_read = m.call(hdr, load, vec![op_load, tbl, iv]);
        let raw_heap = m.call(hdr, create_heap, vec![op_heap, inv_read, f_false, f_false]);
        let h_heap = m.call(hdr, annotate, vec![op_ann, raw_heap, props]);
        m.call(hdr, writes, vec![h_heap, var_read]);
        // Non-uniform heap handle with variant index must stay in the loop.
        let raw_nu = m.call(hdr, create_heap, vec![op_heap, idx, f_false, f_true]);
        m.call(hdr, writes, vec![raw_nu, var_read]);
        let next_iv = m.bin(hdr, Bin::Add, iv, one);
        m.set_phi(iv, vec![(zero, pre), (next_iv, hdr)]);
        let cond = m.cmp(hdr, pred::IULT, next_iv, limit);
        m.terminate(hdr, Term::CondBr(cond, hdr, exit));
        m.terminate(exit, Term::Ret);

        m.optimise(REUSE);

        let pre_calls: Vec<&str> = m.blocks[pre]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, _) => Some(m.funcs[*f as usize].name.as_str()),
                _ => None,
            })
            .collect();
        assert!(pre_calls.contains(&"dx.op.createHandleFromBinding"));
        assert!(pre_calls.contains(&"dx.op.rawBufferLoad.i32"));
        assert!(pre_calls.contains(&"dx.op.createHandleFromHeap"));
        assert_eq!(
            pre_calls.iter().filter(|&&n| n == "dx.op.annotateHandle").count(),
            2
        );
        // Only the variant table read and non-uniform handle call remain in hdr.
        let hdr_loads = m.blocks[hdr]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(hdr_loads, 1);
    }

    #[test]
    fn a_constant_read_from_a_heap_slot_stays_in_its_branch_of_a_loop() {
        let Kit {
            mut m,
            b: pre,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let create_heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let cbuffer = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cb_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let gid_ty = m.func_ty(i32t, vec![i32t]);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);

        let zero = m.i32(0);
        let one = m.i32(1);
        let four = m.i32(4);
        let cbv_kind = m.i8(2);
        let bind = m.aggregate(bind_ty, &[zero, zero, zero, cbv_kind]);
        let thirteen = m.i32(13);
        let size = m.i32(0x1_0000);
        let props = m.aggregate(props_ty, &[thirteen, size]);
        let op_create = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_cb = m.i32(59);
        let f_false = m.bool(false);

        let hdr = m.new_block();
        let arm = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let slot = m.call(pre, gid_fn, vec![zero]);
        let raw_heap = m.call(pre, create_heap, vec![op_heap, slot, f_false, f_false]);
        let heap = m.call(pre, annotate, vec![op_ann, raw_heap, props]);
        let raw_bound = m.call(pre, create, vec![op_create, bind, zero, f_false]);
        let bound = m.call(pre, annotate, vec![op_ann, raw_bound, props]);
        m.terminate(pre, Term::Br(hdr));

        let iv = m.phi(hdr, i32t);
        let constant_view = m.cmp(hdr, pred::EQ, slot, zero);
        m.terminate(hdr, Term::CondBr(constant_view, arm, latch));

        let from_heap = m.call(arm, cbuffer, vec![op_cb, heap, zero]);
        let from_bound = m.call(arm, cbuffer, vec![op_cb, bound, zero]);
        m.call(arm, writes, vec![from_heap, from_bound]);
        m.terminate(arm, Term::Br(latch));

        let next_iv = m.bin(latch, Bin::Add, iv, one);
        m.set_phi(iv, vec![(zero, pre), (next_iv, latch)]);
        let more = m.cmp(latch, pred::IULT, next_iv, four);
        m.terminate(latch, Term::CondBr(more, hdr, exit));
        m.terminate(exit, Term::Ret);

        m.optimise(REUSE);

        let reads_in = |b: usize| -> Vec<V> {
            m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.cbufferLoadLegacy.i32")
                })
                .map(|&id| V::Inst(id))
                .collect()
        };
        assert_eq!(
            reads_in(arm),
            vec![from_heap],
            "the heap slot's constant read stays behind its check"
        );
        assert_eq!(
            reads_in(pre),
            vec![from_bound],
            "the bound constant view's read leaves the loop"
        );
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.unaryBits.i32" if a[0] == 31 => {
                                u64::from((a[1] as u32).count_ones())
                            }
                            "dx.op.tertiary.i32" if matches!(a[0], 51 | 52) => {
                                let width = (a[1] as u32) & 31;
                                let offset = (a[2] as u32) & 31;
                                let val = a[3] as u32;
                                let res = if width == 0 {
                                    0
                                } else if width + offset < 32 {
                                    let shl = val << (32 - width - offset);
                                    if a[0] == 51 {
                                        ((shl as i32) >> (32 - width)) as u32
                                    } else {
                                        shl >> (32 - width)
                                    }
                                } else if a[0] == 51 {
                                    ((val as i32) >> offset) as u32
                                } else {
                                    val >> offset
                                };
                                u64::from(res)
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn redundant_barriers_collapse_unless_separated_by_memory_ops() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let void = k.m.void();
        let fty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(fty);
        let barrier = k
            .m
            .function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let op80 = k.m.i32(80);
        let m9 = k.m.i32(9);
        let m1 = k.m.i32(1);
        let zero = k.m.i32(0);
        k.m.call(k.b, barrier, vec![op80, m1]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, k.writes, vec![zero, zero]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        let barriers: Vec<u32> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&idx| k.m.barrier_mode(idx))
            .collect();
        assert_eq!(barriers, vec![9, 9]);
        k.m.write();
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FIXED,
                DOM_LOADS,
                WIDE,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn countbits_mask_lt_pair_folds_to_console_lane() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads: _,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let unary_bits = m.function("dx.op.unaryBits.i32", fty, Some(Attr::ReadNone), false);
        let k63 = m.i32(63);
        let k32 = m.i32(32);
        let k31 = m.i32(31);
        let k1 = m.i32(1);
        let k0 = m.i32(0);
        let km1 = m.i32(u32::MAX);
        let k_cb = m.i32(31);

        let tid = m.call(entry, load_input, vec![k0, k0]);
        let cl = m.bin(entry, Bin::And, tid, k63);
        // Low half mask < cl
        let sh_lo = m.bin(entry, Bin::And, cl, k31);
        let s1_lo = m.bin(entry, Bin::Shl, k1, sh_lo);
        let sub_lo = m.bin(entry, Bin::Sub, s1_lo, k1);
        let uge_lo = m.cmp(entry, pred::IUGE, cl, k32);
        let sel_lo = m.select(entry, uge_lo, km1, sub_lo);
        let cnt_lo = m.call(entry, unary_bits, vec![k_cb, sel_lo]);
        // High half mask < cl
        let ult_cl = m.cmp(entry, pred::IULT, cl, k32);
        let cl_m32 = m.bin(entry, Bin::Sub, cl, k32);
        let below_hi = m.select(entry, ult_cl, k0, cl_m32);
        let sh_hi = m.bin(entry, Bin::And, below_hi, k31);
        let s1_hi = m.bin(entry, Bin::Shl, k1, sh_hi);
        let sub_hi = m.bin(entry, Bin::Sub, s1_hi, k1);
        let uge_hi = m.cmp(entry, pred::IUGE, below_hi, k32);
        let sel_hi = m.select(entry, uge_hi, km1, sub_hi);
        let cnt_hi = m.call(entry, unary_bits, vec![k_cb, sel_hi]);
        let total = m.bin(entry, Bin::Add, cnt_hi, cnt_lo);
        m.call(entry, writes, vec![total, k0]);
        m.terminate(entry, Term::Ret);

        let expected: Vec<_> = [0u32, 1, 17, 31, 32, 45, 63, 64, 127]
            .into_iter()
            .map(|x| run(&m, &[x])[0].1[0])
            .collect();
        m.optimise(ALL);
        let kept: Vec<_> = m.blocks[entry]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.unaryBits.i32" => Some(id),
                _ => None,
            })
            .collect();
        assert!(kept.is_empty(), "expected Countbits pair to fold away: {kept:?}");
        for (x, want) in [0u32, 1, 17, 31, 32, 45, 63, 64, 127].into_iter().zip(expected) {
            assert_eq!(want, (x & 63) as u64);
            assert_eq!(run(&m, &[x])[0].1[0], want);
        }
    }

    #[test]
    fn shared_sibling_heap_handles_hoist_to_lca() {
        let Diamond {
            k: Kit {
                mut m,
                b: entry,
                pure,
                reads: _,
                writes,
            },
            x: base,
            y: _,
            c: _,
            then: left,
            other: right,
            join: _,
        } = diamond();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let (k11, k0, k448, k5, k40, k999999, k218, k216) = (
            m.i32(11),
            m.i32(0),
            m.i32(448),
            m.i32(5),
            m.i32(40),
            m.i32(999999),
            m.i32(218),
            m.i32(216),
        );
        let f_false = m.bool(false);
        let props = m.aggregate(props_ty, &[k11, k0]);

        for b in [left, right] {
            let sum = m.bin(b, Bin::Add, base, k448);
            let idx = m.bin(b, Bin::LShr, sum, k5);
            let clamped = m.call(b, pure, vec![k40, idx, k999999]);
            let h = m.call(b, heap, vec![k218, clamped, f_false, f_false]);
            let ah = m.call(b, ann, vec![k216, h, props]);
            let bk = m.i32(b as u32);
            m.call(b, writes, vec![ah, bk]);
        }

        m.optimise(ALL);
        let count_in = |blk: usize, op_name: &str| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) => m.funcs[*f as usize].name == op_name,
                    _ => false,
                })
                .count()
        };
        assert_eq!(count_in(entry, "dx.op.createHandleFromHeap"), 1);
        assert_eq!(count_in(entry, "dx.op.annotateHandle"), 1);
        assert_eq!(count_in(left, "dx.op.createHandleFromHeap"), 0);
        assert_eq!(count_in(right, "dx.op.createHandleFromHeap"), 0);
    }

    #[test]
    fn bitcast_select_and_guarded_select_chains_collapse() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let i32t = m.int(32);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let half_f = m.f32(0.5f32.to_bits());
        let scale_f = m.f32(2.0f32.to_bits());

        let raw_a = m.call(entry, reads, vec![zero_i, zero_i]);
        let raw_b = m.call(entry, reads, vec![one_i, one_i]);
        let cond = m.cmp(entry, pred::NE, raw_a, zero_i);
        let a_f = m.cast(entry, Cast::Bitcast, raw_a, f32t);
        let sel1_i = m.select(entry, cond, raw_a, zero_i);
        let sel1_f = m.cast(entry, Cast::Bitcast, sel1_i, f32t);
        let sum_f = m.bin(entry, Bin::Add, sel1_f, half_f);
        let sum_i = m.cast(entry, Cast::Bitcast, sum_f, i32t);
        let sel2_i = m.select(entry, cond, sum_i, raw_b);
        let sel2_f = m.cast(entry, Cast::Bitcast, sel2_i, f32t);
        let prod_f = m.bin(entry, Bin::Mul, scale_f, sel2_f);
        let prod_i = m.cast(entry, Cast::Bitcast, prod_f, i32t);
        let final_i = m.select(entry, cond, prod_i, zero_i);
        let _ = a_f;
        m.call(entry, writes, vec![final_i, zero_i]);
        m.terminate(entry, Term::Ret);

        let expected: Vec<_> = [(0u32, 7u32), (1065353216, 99)]
            .into_iter()
            .map(|(a, b)| run(&m, &[a, b])[0].1[0])
            .collect();
        m.optimise(ALL);
        let selects = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 1, "expected intermediate guarded selects to collapse");
        for ((a, b), want) in [(0u32, 7u32), (1065353216, 99)].into_iter().zip(expected) {
            assert_eq!(run(&m, &[a, b])[0].1[0], want);
        }
    }

    #[test]
    fn narrow_guarded_selects_skips_dead_select_sharing_operand_with_live_arm() {
        // Regression test for red smoke / explosions in 6a17862db2c70793:
        // When `outer = select(cond, mid, fallback)` narrows `mid = select(cond, op(v), v)`
        // away (`uses[mid] -> 0`), `drop_dead_uses` drops `uses[v]` from 2 to 1 (its only
        // remaining use is inside the live TRUE arm `op(v)`). Visiting the now-dead `mid`
        // used to see `uses[v] == 1` on `mid`'s false arm and mutate `v = bitcast(sel1)`
        // to the false arm of `sel1`, silently corrupting the live true arm.
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let i32t = m.int(32);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let two_i = m.i32(2);
        let add_f = m.f32(1.5f32.to_bits());

        let cond_src = m.call(entry, reads, vec![zero_i, zero_i]);
        let new_val = m.call(entry, reads, vec![one_i, one_i]);
        let old_val = m.call(entry, reads, vec![two_i, two_i]);
        let cond = m.cmp(entry, pred::NE, cond_src, zero_i);

        let sel1_i = m.select(entry, cond, new_val, old_val);
        let v_f = m.cast(entry, Cast::Bitcast, sel1_i, f32t);
        let updated_f = m.bin(entry, Bin::Add, v_f, add_f);
        let mid_f = m.select(entry, cond, updated_f, v_f);
        let mid_i = m.cast(entry, Cast::Bitcast, mid_f, i32t);
        let outer_i = m.select(entry, cond, mid_i, zero_i);
        m.call(entry, writes, vec![outer_i, zero_i]);
        m.terminate(entry, Term::Ret);

        let cases = [
            [0u32, 2.0f32.to_bits(), 100.0f32.to_bits()],
            [1u32, 2.0f32.to_bits(), 100.0f32.to_bits()],
            [1u32, 0.25f32.to_bits(), 50.0f32.to_bits()],
        ];
        let expected: Vec<_> = cases.iter().map(|c| run(&m, c)[0].1[0]).collect();

        m.optimise(DEAD | FOLD | REUSE);

        for (case, want) in cases.iter().zip(expected) {
            assert_eq!(
                run(&m, case)[0].1[0],
                want,
                "dead inner select must not rewrite shared bitcast operand to false arm"
            );
        }
    }

    #[test]
    fn uniform_wave_read_lane_first_folds() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let k0 = m.i32(0);
        let k5 = m.i32(5);
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let scaled = m.bin(entry, Bin::Shl, gid, k5);
        let rd = m.emit_dx_op(
            entry,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[scaled],
        );
        let (_, _, writes, _) = {
            let _ = main;
            let write_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(write_ty);
            let wf = m.function("test.write", write_ty, Some(Attr::NoUnwind), false);
            ((), (), wf, ())
        };
        m.call(entry, writes, vec![rd, k0]);
        m.terminate(entry, Term::Ret);
        m.optimise(ALL);
        assert!(
            !m.blocks[entry].body.iter().any(|&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32")
            }),
            "uniform waveReadLaneFirst should fold away"
        );
    }

    #[test]
    fn wave32_cooperative_interval_scan_rewrites_176b_lookup() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k176 = m.i32(176);
        let k4096 = m.i32(4096);
        let kneg1 = m.i32((-1i32) as u32);
        let bfalse = m.bool(false);
        let undef32 = m.undef(i32t);
        let k3_i8 = m.k(i8t, 8, 3);
        let res_ty = m.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );
        let handle = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            i32t,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let lid = m.emit_dx_op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let gbase = m.bin(entry, Bin::Shl, gid, k5);
        let tid = m.bin(entry, Bin::Add, gbase, lid);
        let base = k4;
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cbuf = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[handle, k0],
        );
        let count = m.extract(entry, cbuf, 0);
        let pre = m.new_block();
        let hdr = m.new_block();
        let latch = m.new_block();
        let found = m.new_block();
        let miss = m.new_block();
        let join = m.new_block();

        m.terminate(entry, Term::Br(pre));
        m.terminate(pre, Term::Br(hdr));

        let k_phi = m.phi(hdr, i32t);
        let i_phi = m.phi(hdr, i32t);
        let idx = m.bin(hdr, Bin::Add, i_phi, base);
        let off_mul = m.bin(hdr, Bin::Mul, idx, k176);
        let byte_off = m.bin(hdr, Bin::Add, off_mul, k64);
        let raw = m.emit_dx_op(
            hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ty,
            139,
            &[handle, byte_off, undef32, k3_i8, k4],
        );
        let fs = m.extract(hdr, raw, 0);
        let start = m.cast(hdr, Cast::Bitcast, fs, i32t);
        let fl = m.extract(hdr, raw, 1);
        let len = m.cast(hdr, Cast::Bitcast, fl, i32t);
        let end = m.bin(hdr, Bin::Add, start, len);
        let c1 = m.cmp(hdr, pred::IULE, start, tid);
        let c2 = m.cmp(hdr, pred::IUGT, end, tid);
        let hit = m.bin(hdr, Bin::And, c1, c2);
        m.terminate(hdr, Term::CondBr(hit, found, latch));

        let next_i = m.bin(latch, Bin::Add, i_phi, k1);
        let dc = m.cmp(latch, pred::IUGE, next_i, count);
        let next_k = m.bin(latch, Bin::Add, k_phi, k1);
        let dl = m.cmp(latch, pred::IUGE, next_k, k4096);
        let exit = m.bin(latch, Bin::Or, dc, dl);
        m.terminate(latch, Term::CondBr(exit, miss, hdr));

        m.terminate(found, Term::Br(join));
        m.terminate(miss, Term::Br(join));
        let res = m.phi(join, i32t);
        m.set_phi(k_phi, vec![(k0, pre), (next_k, latch)]);
        m.set_phi(i_phi, vec![(k0, pre), (next_i, latch)]);
        m.set_phi(res, vec![(idx, found), (kneg1, miss)]);
        m.call(join, writes, vec![res, k0]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);
        assert!(
            m.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot"),
            "expected cooperative interval scan rewrite to introduce waveActiveBallot"
        );
    }

    #[test]
    fn invariant_wave_waterfall_loop_collapses() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i64t = m.int(64);
        let f32t = m.float();
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k32 = m.k(i64t, 64, 32);
        let k256 = m.i32(256);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let res_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let coord = m.emit_dx_op(entry, "loadInput.f32", Attr::ReadNone, f32t, 4, &[k0, k0]);
        let d0 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k1, k0]);
        let d1 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k1, k1]);
        let d2 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k1]);
        let d3 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        let srv = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            h_ty,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let smp = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            h_ty,
            218,
            &[k1, btrue, bfalse, bfalse],
        );
        let z0 = m.cast(entry, Cast::ZExt, d0, i64t);
        let z1 = m.cast(entry, Cast::ZExt, d1, i64t);
        let s1 = m.bin(entry, Bin::Shl, z1, k32);
        let p0 = m.bin(entry, Bin::Or, z0, s1);
        let z2 = m.cast(entry, Cast::ZExt, d2, i64t);
        let z3 = m.cast(entry, Cast::ZExt, d3, i64t);
        let s3 = m.bin(entry, Bin::Shl, z3, k32);
        let p1 = m.bin(entry, Bin::Or, z2, s3);

        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let acc0 = m.phi(hdr, i32t);
        let acc1 = m.phi(hdr, i32t);
        let r0 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d0]);
        let r1 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d1]);
        let r2 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d2]);
        let r3 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d3]);
        let rz0 = m.cast(hdr, Cast::ZExt, r0, i64t);
        let rz1 = m.cast(hdr, Cast::ZExt, r1, i64t);
        let rs1 = m.bin(hdr, Bin::Shl, rz1, k32);
        let rp0 = m.bin(hdr, Bin::Or, rz0, rs1);
        let eq0 = m.cmp(hdr, pred::EQ, rp0, p0);
        let rz2 = m.cast(hdr, Cast::ZExt, r2, i64t);
        let rz3 = m.cast(hdr, Cast::ZExt, r3, i64t);
        let rs3 = m.bin(hdr, Bin::Shl, rz3, k32);
        let rp1 = m.bin(hdr, Bin::Or, rz2, rs3);
        let eq1 = m.cmp(hdr, pred::EQ, rp1, p1);
        let mcond = m.bin(hdr, Bin::And, eq0, eq1);
        let samp = m.emit_dx_op(
            hdr,
            "sampleLevel.f32",
            Attr::ReadOnly,
            res_ty,
            62,
            &[srv, smp, coord, coord, coord, coord, k0, k0, k0, coord],
        );
        let ex0 = m.extract(hdr, samp, 0);
        let ex1 = m.extract(hdr, samp, 1);
        let b0 = m.cast(hdr, Cast::Bitcast, ex0, i32t);
        let b1 = m.cast(hdr, Cast::Bitcast, ex1, i32t);
        let upd0 = m.select(hdr, mcond, b0, acc0);
        let upd1 = m.select(hdr, mcond, b1, acc1);
        let neg1 = m.bin(hdr, Bin::Xor, eq1, btrue);
        let nomatch = m.select(hdr, eq0, neg1, btrue);
        let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
        let bound = m.cmp(hdr, pred::IULT, i_next, k256);
        let cont = m.bin(hdr, Bin::And, nomatch, bound);
        m.terminate(hdr, Term::CondBr(cont, hdr, exit));
        m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);
        m.set_phi(acc0, vec![(k0, entry), (upd0, hdr)]);
        m.set_phi(acc1, vec![(k1, entry), (upd1, hdr)]);

        let sum = m.bin(exit, Bin::Add, upd0, upd1);
        let _w = m.call(exit, writes, vec![sum, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let reached = m.reached();
        assert!(!reached[hdr], "waterfall loop header should be bypassed");
        let has_rlf = (0..m.blocks.len())
            .filter(|&b| reached[b])
            .flat_map(|b| m.blocks[b].body.iter().copied())
            .any(|id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(!has_rlf, "collapsed waterfall should leave no waveReadLaneFirst");
    }

    #[test]
    fn empty_wave_waterfall_spinloop_collapses() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4096 = m.i32(4096);
        let idx = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let rlf = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let eq = m.cmp(hdr, pred::EQ, rlf, idx);
        let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
        let bound = m.cmp(hdr, pred::IUGE, i_next, k4096);
        let exit_cond = m.bin(hdr, Bin::Or, eq, bound);
        m.terminate(hdr, Term::CondBr(exit_cond, exit, hdr));
        m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);

        let _w = m.call(exit, writes, vec![idx, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let reached = m.reached();
        assert!(!reached[hdr], "empty waterfall spinloop should collapse");
    }

    #[test]
    fn folds_add_sub_shift_mask_bfrev_float_ops_and_uniform_heap_nu() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let f32t = m.float();
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k8 = m.i32(8);
        let k16 = m.i32(16);
        let k255 = m.i32(255);
        let k65535 = m.i32(65535);
        let k17336 = m.i32(17336);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);

        let tid = m.emit_dx_op(
            entry,
            "threadId.i32",
            Attr::ReadNone,
            i32t,
            93,
            &[k0],
        );
        // (tid + 17336) - 17336 -> tid
        let add_k = m.bin(entry, Bin::Add, tid, k17336);
        let cancel_k = m.bin(entry, Bin::Sub, add_k, k17336);
        // zext(tid < 10) + (tid & 255) <= 256 -> ((x << 16) >> 16) -> x
        let cmp = m.cmp(entry, pred::IULT, cancel_k, k8);
        let z = m.cast(entry, Cast::ZExt, cmp, i32t);
        let lo = m.bin(entry, Bin::And, cancel_k, k255);
        let sum_bounded = m.bin(entry, Bin::Add, z, lo);
        let shl16 = m.bin(entry, Bin::Shl, sum_bounded, k16);
        let lshr16 = m.bin(entry, Bin::LShr, shl16, k16);
        // ((tid << 16) >> 16) & 65535 -> tid & 65535
        let shl_u = m.bin(entry, Bin::Shl, tid, k16);
        let lshr_u = m.bin(entry, Bin::LShr, shl_u, k16);
        let masked = m.bin(entry, Bin::And, lshr_u, k65535);
        // Bfrev(1) -> 0x80000000
        let bfrev = m.emit_dx_op(entry, "unary.i32", Attr::ReadNone, i32t, 30, &[k1]);

        // FMax / FMin / FMad
        let f1 = m.f32(1.0f32.to_bits());
        let f2 = m.f32(2.0f32.to_bits());
        let f3 = m.f32(3.0f32.to_bits());
        let fmax_const = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[f1, f2]);
        let fmad_const =
            m.emit_dx_op(entry, "tertiary.f32", Attr::ReadNone, f32t, 46, &[f2, f3, fmax_const]);
        let f_in = m.cast(entry, Cast::SiToFp, tid, f32t);
        let fmax1 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[f_in, f1]);
        let fmax2 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[fmax1, f2]);
        let fmin1 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 36, &[fmax2, fmad_const]);
        let fmin2 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 36, &[fmin1, fmad_const]);
        let f_bits = m.cast(entry, Cast::Bitcast, fmin2, i32t);

        // Uniform heap handle with nonUniformIndex = true -> cleared to false
        let cbuf_h = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadNone,
            h_ty,
            218,
            &[k0, bfalse, bfalse],
        );
        let cb_load = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[cbuf_h, k0],
        );
        let cb_w = m.extract(entry, cb_load, 0);
        let cb_idx = m.bin(entry, Bin::Add, cb_w, k4);
        let nu_h = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadNone,
            h_ty,
            218,
            &[cb_idx, bfalse, btrue],
        );
        let ann = m.emit_dx_op(
            entry,
            "annotateHandle",
            Attr::ReadNone,
            h_ty,
            216,
            &[nu_h, k0],
        );
        let mask1 = m.i8(1);
        let buf = m.emit_dx_op(
            entry,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            r_ty,
            139,
            &[ann, lshr16, k0, mask1, k4],
        );
        let bw = m.extract(entry, buf, 0);

        let a1 = m.bin(entry, Bin::Add, bw, masked);
        let a2 = m.bin(entry, Bin::Add, a1, bfrev);
        let a3 = m.bin(entry, Bin::Add, a2, f_bits);
        let _w = m.call(entry, writes, vec![a3, k0]);
        m.terminate(entry, Term::Ret);
        let _ = i1t;

        m.optimise(ALL);

        let mut heap_calls = 0usize;
        let mut heap_nu_true = 0usize;
        let mut shl_count = 0usize;
        let mut lshr_count = 0usize;
        let mut bfrev_count = 0usize;
        let mut fmax_count = 0usize;
        let mut fmin_count = 0usize;
        let mut fmad_count = 0usize;
        let mut has_80000000 = false;
        let mut has_17336 = false;
        for &id in &m.blocks[entry].body {
            match &m.insts[id as usize].op {
                Op::Bin(Bin::Shl, _, _) => shl_count += 1,
                Op::Bin(Bin::LShr, _, _) => lshr_count += 1,
                Op::Bin(Bin::Add, _, k) | Op::Bin(Bin::Sub, _, k) => {
                    if m.int_k(*k) == Some((32, 0x8000_0000)) {
                        has_80000000 = true;
                    }
                    if m.int_k(*k) == Some((32, 17336)) {
                        has_17336 = true;
                    }
                }
                Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                    "dx.op.createHandleFromHeap" => {
                        heap_calls += 1;
                        if args.get(3).is_some_and(|&nu| m.int_k(nu) == Some((1, 1))) {
                            heap_nu_true += 1;
                        }
                    }
                    "dx.op.unary.i32" => bfrev_count += 1,
                    "dx.op.binary.f32" => {
                        if m.int_k(args[0]) == Some((32, 35)) {
                            fmax_count += 1;
                        } else if m.int_k(args[0]) == Some((32, 36)) {
                            fmin_count += 1;
                        }
                    }
                    "dx.op.tertiary.f32" => fmad_count += 1,
                    _ => {}
                },
                _ => {}
            }
        }
        assert!(!has_17336, "17336 add/sub pair should cancel");
        assert_eq!(shl_count, 0, "both shl(16) should fold away");
        assert_eq!(lshr_count, 0, "both lshr(16) should fold away");
        assert_eq!(bfrev_count, 0, "Bfrev(1) should constant fold");
        assert!(has_80000000, "folded Bfrev(1) constant 0x80000000 should be used");
        assert_eq!(fmax_count, 1, "nested FMax should collapse to one");
        assert_eq!(fmin_count, 1, "redundant FMin should collapse to one");
        assert_eq!(fmad_count, 0, "constant FMad should fold");
        assert!(heap_calls >= 1);
        assert_eq!(heap_nu_true, 0, "wave-uniform heap handle should clear nonUniformIndex");
    }

    #[test]
    fn folds_urem_pow2_add_low_mask_umin_cmp0_and_bool_selects() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let kneg1 = m.k(i32t, 32, u64::from(u32::MAX));
        let kneg32 = m.k(i32t, 32, u64::from((-32i32) as u32));
        let k32 = m.i32(32);
        let k4096 = m.i32(4096);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);

        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let lane = m.emit_dx_op(entry, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
        // ((tid & -32) + (lane & 31)) % 32 -> (lane & 31)
        let aligned = m.bin(entry, Bin::And, tid, kneg32);
        let k31 = m.k(i32t, 32, 31);
        let lane_bound = m.bin(entry, Bin::And, lane, k31);
        let sum = m.bin(entry, Bin::Add, aligned, lane_bound);
        let urem = m.bin(entry, Bin::URem, sum, k32);

        // cmp ne (UMin(tid, 4096)), 0 inside known != 0 branch -> folds
        let not_zero = m.cmp(entry, pred::EQ, tid, k0);
        let nz_blk = m.new_block();
        let join = m.new_block();
        m.terminate(entry, Term::CondBr(not_zero, join, nz_blk));

        let umin_z = m.emit_dx_op(nz_blk, "binary.i32", Attr::ReadNone, i32t, 40, &[tid, k4096]);
        let cmp_umin = m.cmp(nz_blk, pred::NE, umin_z, k0);
        // select(c, -1, 0) == -1 -> c, plus select(c, false, true), select(c, true, x), select(c, x, false)
        let extra_c = m.cmp(nz_blk, pred::IULT, tid, k32);
        let neg_or_zero = m.select(nz_blk, cmp_umin, kneg1, k0);
        let is_neg = m.cmp(nz_blk, pred::EQ, neg_or_zero, kneg1);
        let inv = m.select(nz_blk, is_neg, bfalse, btrue);
        let or_x = m.select(nz_blk, inv, btrue, extra_c);
        let and_x = m.select(nz_blk, or_x, extra_c, bfalse);
        let sel_z = m.cast(nz_blk, Cast::ZExt, and_x, i32t);
        m.terminate(nz_blk, Term::Br(join));

        let phi_b = m.phi(join, i1t);
        m.set_phi(phi_b, vec![(btrue, entry), (and_x, nz_blk)]);
        let phi_res = m.phi(join, i32t);
        m.set_phi(phi_res, vec![(k0, entry), (sel_z, nz_blk)]);
        let out = m.bin(join, Bin::Add, urem, phi_res);
        let _w = m.call(join, writes, vec![out, k0]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);

        let reached = m.reached();
        for (bi, blk) in m.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                assert!(
                    !matches!(m.insts[id as usize].op, Op::Bin(Bin::URem, _, _)),
                    "URem pow2 should lower to And"
                );
                if matches!(m.insts[id as usize].op, Op::Select(..)) {
                    panic!("i1 selects and cmp_umin select should all simplify away");
                }
            }
        }
    }

    #[test]
    fn folds_pow2_udiv_xor_select_unary_bits_and_wave32_ballot() {
        let before = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(true));
        let result = std::panic::catch_unwind(|| {
            let Kit {
                mut m,
                b: entry,
                writes,
                ..
            } = kit();
            let i32t = m.int(32);
            let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let k0 = m.i32(0);
            let k1 = m.i32(1);
            let k8 = m.i32(8);
            let k32 = m.i32(32);
            let k_dead = m.k(i32t, 32, 0x0000_00F0);
            let btrue = m.bool(true);
            let bfalse = m.bool(false);

            let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
            let tid2 = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k1]);
            let lane = m.emit_dx_op(entry, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
            let lane_uge_32 = m.cmp(entry, pred::IUGE, lane, k32);
            let div8 = m.bin(entry, Bin::UDiv, tid, k8);

            let ballot = m.emit_dx_op(entry, "waveActiveBallot", Attr::NoUnwind, four, 116, &[btrue]);
            let hi = m.extract(entry, ballot, 1);
            let lo = m.extract(entry, ballot, 0);
            let c = m.cmp(entry, pred::IULT, tid, k32);
            let s0 = m.select(entry, c, k0, lo);
            let s1 = m.select(entry, c, lo, k0);
            let cb0 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[s0]);
            let cb1 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[s1]);
            let sum_cb = m.bin(entry, Bin::Add, cb0, cb1);
            let any_set = m.cmp(entry, pred::NE, sum_cb, k0);

            let c_neg = m.bin(entry, Bin::Xor, c, btrue);
            let c2 = m.cmp(entry, pred::IULT, tid2, k32);
            let sel_not = m.select(entry, c_neg, bfalse, c2);
            let sel_not_neg = m.bin(entry, Bin::Xor, sel_not, btrue);
            let taut = m.bin(entry, Bin::Or, sel_not, sel_not_neg);

            let fbl0 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[k0]);
            let fbl4 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[k_dead]);

            let sel_not_i = m.cast(entry, Cast::ZExt, sel_not, i32t);
            let any_set_i = m.cast(entry, Cast::ZExt, any_set, i32t);
            let lane_guard_i = m.select(entry, lane_uge_32, k32, k8);
            let taut_i = m.select(entry, taut, k1, hi);

            let _w0 = m.call(entry, writes, vec![div8, hi]);
            let _w1 = m.call(entry, writes, vec![any_set_i, sel_not_i]);
            let _w2 = m.call(entry, writes, vec![lane_guard_i, taut_i]);
            let _w3 = m.call(entry, writes, vec![fbl0, fbl4]);
            m.terminate(entry, Term::Ret);

            m.optimise(ALL);

            let mut saw_lshr = false;
            let body = &m.blocks[entry].body;
            for &id in body {
                let op = &m.insts[id as usize].op;
                if let Op::Bin(Bin::LShr, _, sh) = op
                    && m.int_k(*sh) == Some((32, 3))
                {
                    saw_lshr = true;
                }
                assert!(!matches!(op, Op::Bin(Bin::UDiv, _, _)), "pow2 UDiv should lower to LShr");
                assert!(!matches!(op, Op::Extract(_, 1)), "Wave32 ballot extract 1 should fold to 0");
                if let Op::Call(f, args) = op
                    && m.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                {
                    panic!("all unaryBits (countbits + const FirstbitLo) should fold or be eliminated, found {:?}", args);
                }
                assert!(!matches!(op, Op::Select(..)), "inverted/constant i1 select and lane_uge_32 select should fold");
            }
            assert!(saw_lshr, "div8 should become lshr by 3");
        });
        crate::emit::lower::TEST_HOST_WAVE32.set(before);
        result.unwrap();
    }

    #[test]
    fn wave_uniform_tracks_srv_loads_and_uniform_phis_and_rejects_divergent_phis() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8t = m.int(8);
        let k8_0 = m.i8(0);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k11 = m.i32(11);
        let u_undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let k4 = m.i32(4);
        let k32 = m.i32(32);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let props = m.aggregate(props_ty, &[k11, k0]);
        let bind = m.aggregate(bind_ty, &[k0, k0, k0, k8_0]);

        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let srv_b = m.emit_dx_op(entry, "createHandleFromBinding", Attr::ReadNone, h_ty, 217, &[bind, k0, bfalse]);
        let srv_h = m.emit_dx_op(entry, "annotateHandle", Attr::ReadNone, h_ty, 216, &[srv_b, props]);

        // Uniform diamond: uniform groupId branch + uniform SRV rawBufferLoad -> Phi -> uniform heap index.
        let uni_c = m.cmp(entry, pred::NE, gid, k0);
        let u_left = m.new_block();
        let u_right = m.new_block();
        let u_join = m.new_block();
        m.terminate(entry, Term::CondBr(uni_c, u_left, u_right));

        let off_l = m.bin(u_left, Bin::Shl, gid, k4);
        let load_l = m.emit_dx_op(u_left, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[srv_h, off_l, u_undef, mask1, k4]);
        let val_l = m.extract(u_left, load_l, 0);
        m.terminate(u_left, Term::Br(u_join));

        let load_r = m.emit_dx_op(u_right, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[srv_h, k32, u_undef, mask1, k4]);
        let val_r = m.extract(u_right, load_r, 0);
        m.terminate(u_right, Term::Br(u_join));

        let phi_u = m.phi(u_join, i32t);
        m.set_phi(phi_u, vec![(val_l, u_left), (val_r, u_right)]);
        let nu_cleared = m.emit_dx_op(u_join, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[phi_u, bfalse, btrue]);
        let ann_u = m.emit_dx_op(u_join, "annotateHandle", Attr::ReadNone, h_ty, 216, &[nu_cleared, props]);
        let use_u = m.emit_dx_op(u_join, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[ann_u, k0, u_undef, mask1, k4]);
        let use_u0 = m.extract(u_join, use_u, 0);

        // Divergent diamond: divergent threadId branch joining constant inputs -> Phi must stay non-uniform.
        let div_c = m.cmp(u_join, pred::NE, tid, k0);
        let d_left = m.new_block();
        let d_right = m.new_block();
        let d_join = m.new_block();
        m.terminate(u_join, Term::CondBr(div_c, d_left, d_right));
        m.terminate(d_left, Term::Br(d_join));
        m.terminate(d_right, Term::Br(d_join));

        let phi_d = m.phi(d_join, i32t);
        m.set_phi(phi_d, vec![(k0, d_left), (k1, d_right)]);
        let nu_kept = m.emit_dx_op(d_join, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[phi_d, bfalse, btrue]);
        let ann_d = m.emit_dx_op(d_join, "annotateHandle", Attr::ReadNone, h_ty, 216, &[nu_kept, props]);
        let use_d = m.emit_dx_op(d_join, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[ann_d, k0, u_undef, mask1, k4]);
        let use_d0 = m.extract(d_join, use_d, 0);
        let _w = m.call(d_join, writes, vec![use_u0, use_d0]);
        m.terminate(d_join, Term::Ret);

        m.optimise(ALL);

        let heap_nu_flag = |b_idx: usize| -> Option<bool> {
            m.blocks[b_idx].body.iter().find_map(|&id| {
                if let Op::Call(f, args) = &m.insts[id as usize].op
                    && m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && let Some(&nu) = args.get(3)
                    && let Some((1, v)) = m.int_k(nu)
                {
                    return Some(v != 0);
                }
                None
            })
        };
        assert_eq!(heap_nu_flag(u_join), Some(false), "uniform SRV + uniform Phi should clear nonUniformIndex");
        assert_eq!(heap_nu_flag(d_join), Some(true), "divergent diamond Phi must keep nonUniformIndex=true");
    }

    #[test]
    fn wave_uniform_and_rlf_fold_collapse_helper_lane_select() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k8 = m.i32(8);

        let lp = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(lp));

        let idx = m.phi(lp, i32t);
        let rlf = m.emit_dx_op(lp, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = m.emit_dx_op(lp, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let sel = m.select(lp, helper, idx, rlf);
        let next = m.bin(lp, Bin::Add, sel, k1);
        m.set_phi(idx, vec![(k0, entry), (next, lp)]);
        let done = m.cmp(lp, pred::IULT, next, k8);
        m.terminate(lp, Term::CondBr(done, lp, exit));

        let _w = m.call(exit, writes, vec![next, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, lp, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform helper-lane RLF select should fold away, found {name}"
                    );
                    assert_ne!(name, "dx.op.isHelperLane.i1", "isHelperLane guard should fold away");
                }
            }
        }
    }

    #[test]
    fn select_facts_and_or_pairs_collapse_exec_chains() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let kt = m.bool(true);
        let kf = m.bool(false);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);

        let guard = m.call(entry, reads, vec![k0, k1]);
        let a = m.cmp(entry, pred::NE, guard, k0);
        let b = m.cmp(entry, pred::NE, guard, k1);
        let not_b = m.bin(entry, Bin::Xor, b, kt);
        // !a || !b == false on false branch => both `a` and `b` hold.
        let exit_cond = m.select(entry, a, not_b, kt);
        let body = m.new_block();
        let early = m.new_block();
        m.terminate(entry, Term::CondBr(exit_cond, early, body));
        m.terminate(early, Term::Ret);

        let g2 = m.call(body, reads, vec![k1, k0]);
        let p = m.cmp(body, pred::EQ, g2, k0);
        let q = m.cmp(body, pred::EQ, g2, k1);
        let not_q = m.bin(body, Bin::Xor, q, kt);
        // !p && !q == false on false branch => `p || q` holds.
        let pair_cond = m.select(body, p, kf, not_q);
        let inner = m.new_block();
        m.terminate(body, Term::CondBr(pair_cond, early, inner));

        let x = m.call(inner, reads, vec![k2, k0]);
        let flag = m.cmp(inner, pred::EQ, x, k2);
        let and_inner = m.bin(inner, Bin::And, q, flag);
        let sel_or = m.select(inner, p, flag, and_inner);
        let exec_and = m.bin(inner, Bin::And, b, sel_or);
        let exec_final = m.bin(inner, Bin::And, a, exec_and);
        let out = m.select(inner, exec_final, x, k0);
        let _w = m.call(inner, writes, vec![out, k0]);
        m.terminate(inner, Term::Ret);

        m.optimise(ALL);

        let writes_arg = m.blocks[inner]
            .body
            .iter()
            .rev()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(_, args) => Some(args[0]),
                _ => None,
            })
            .unwrap();
        let V::Inst(si) = writes_arg else { panic!("expected select") };
        assert!(
            matches!(m.insts[si as usize].op, Op::Select(c, t, f) if c == flag && t == x && f == k0),
            "expected select and or-pair chain to collapse directly to `flag`"
        );
    }

    #[test]
    fn reconvergent_divergent_branch_in_loop_preserves_uniform_counter_phi() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);

        let start = m.emit_dx_op(entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k0]);
        let limit = m.emit_dx_op(entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k1]);
        let hdr = m.new_block();
        let body = m.new_block();
        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let idx = m.phi(hdr, i32t);
        let rlf = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = m.emit_dx_op(hdr, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let uni_idx = m.select(hdr, helper, idx, rlf);
        let next = m.bin(hdr, Bin::Add, uni_idx, k1);
        let more = m.cmp(hdr, pred::IULT, uni_idx, limit);
        m.terminate(hdr, Term::CondBr(more, body, exit));

        // Divergent if/else diamond inside loop that reconverges cleanly at `latch`.
        let lane_val = m.call(body, reads, vec![uni_idx, k0]);
        let div_cond = m.cmp(body, pred::EQ, lane_val, k0);
        m.terminate(body, Term::CondBr(div_cond, arm_t, arm_f));
        let _wt = m.call(arm_t, writes, vec![uni_idx, k0]);
        m.terminate(arm_t, Term::Br(latch));
        let _wf = m.call(arm_f, writes, vec![uni_idx, k1]);
        m.terminate(arm_f, Term::Br(latch));
        m.terminate(latch, Term::Br(hdr));

        m.set_phi(idx, vec![(start, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, hdr, body, arm_t, arm_f, latch, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform loop counter Phi with reconvergent inner branch should fold {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn divergent_cbuffer_load_keeps_wave_read_lane_first() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let k0 = m.i32(0);
        let bfalse = m.bool(false);

        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let h = m.emit_dx_op(entry, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[k0, bfalse, bfalse]);
        let cb = m.emit_dx_op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf_ty, 59, &[h, tid]);
        let w0 = m.extract(entry, cb, 0);
        let rlf = m.emit_dx_op(entry, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[w0]);
        let _w = m.call(entry, writes, vec![rlf, k0]);
        m.terminate(entry, Term::Ret);

        m.optimise(ALL);
        let has_rlf = m.blocks[entry]
            .body
            .iter()
            .any(|&id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(has_rlf, "divergent cbufferLoadLegacy row must not fold waveReadLaneFirst");
    }

    #[test]
    fn fixed_reuses_reads_across_blocks_only_without_buffer_stores() {
        for has_store in [false, true] {
            let Diamond {
                k: Kit { mut m, b, reads, writes, .. },
                x,
                y,
                other,
                join,
                ..
            } = diamond();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            let store_out = m.function("dx.op.storeOutput.i32", fty, Some(Attr::NoUnwind), false);
            let first = m.call(b, reads, vec![x, y]);
            if has_store {
                m.call(other, writes, vec![x, y]);
            }
            let second = m.call(join, reads, vec![x, y]);
            m.call(join, store_out, vec![first, second]);
            m.optimise(FIXED);
            let out_args = m.blocks[join]
                .body
                .iter()
                .find_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(g, args) if m.funcs[*g as usize].name == "dx.op.storeOutput.i32" => {
                        Some(args.clone())
                    }
                    _ => None,
                })
                .unwrap();
            assert_eq!(out_args, vec![first, if has_store { second } else { first }]);
        }
    }

    #[test]
    fn divergent_guarded_interval_scan_is_not_rewritten() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k176 = m.i32(176);
        let kneg1 = m.i32((-1i32) as u32);
        let bfalse = m.bool(false);
        let undef32 = m.undef(i32t);
        let k3_i8 = m.k(i8t, 8, 3);
        let res_ty = m.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );
        let handle = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            i32t,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let lid = m.emit_dx_op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let gbase = m.bin(entry, Bin::Shl, gid, k5);
        let tid = m.bin(entry, Bin::Add, gbase, lid);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cbuf = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[handle, k0],
        );
        let count = m.extract(entry, cbuf, 0);
        let div_guard = m.cmp(entry, pred::NE, lid, k0);
        let pre = m.new_block();
        let hdr = m.new_block();
        let latch = m.new_block();
        let found = m.new_block();
        let miss = m.new_block();
        let join = m.new_block();
        let outer_exit = m.new_block();

        m.terminate(entry, Term::CondBr(div_guard, pre, outer_exit));
        m.terminate(pre, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let idx = m.bin(hdr, Bin::Add, i_phi, k4);
        let off_mul = m.bin(hdr, Bin::Mul, idx, k176);
        let byte_off = m.bin(hdr, Bin::Add, off_mul, k64);
        let raw = m.emit_dx_op(
            hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ty,
            139,
            &[handle, byte_off, undef32, k3_i8, k4],
        );
        let fs = m.extract(hdr, raw, 0);
        let start = m.cast(hdr, Cast::Bitcast, fs, i32t);
        let fl = m.extract(hdr, raw, 1);
        let len = m.cast(hdr, Cast::Bitcast, fl, i32t);
        let end = m.bin(hdr, Bin::Add, start, len);
        let c1 = m.cmp(hdr, pred::IULE, start, tid);
        let c2 = m.cmp(hdr, pred::IUGT, end, tid);
        let hit = m.bin(hdr, Bin::And, c1, c2);
        m.terminate(hdr, Term::CondBr(hit, found, latch));

        let next_i = m.bin(latch, Bin::Add, i_phi, k1);
        let dc = m.cmp(latch, pred::IUGE, next_i, count);
        m.terminate(latch, Term::CondBr(dc, miss, hdr));

        m.terminate(found, Term::Br(join));
        m.terminate(miss, Term::Br(join));
        let res = m.phi(join, i32t);
        m.set_phi(i_phi, vec![(k0, pre), (next_i, latch)]);
        m.set_phi(res, vec![(idx, found), (kneg1, miss)]);
        m.call(join, writes, vec![res, k0]);
        m.terminate(join, Term::Br(outer_exit));
        m.terminate(outer_exit, Term::Ret);

        m.optimise(ALL);
        assert!(
            !m.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot"),
            "divergent-guarded interval scan must not be rewritten to waveActiveBallot"
        );
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders Г— 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        // `z` is a single-predecessor empty trampoline to `t` and threads to `k.b -> t`.
        assert_eq!(inc, &[(x, b), (y, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            k.m.write();
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn optimise_single_pass_flags_do_not_panic() {
        for flag in [DEAD, FOLD, FIRST, 0] {
            let mut m = build_random_module(7);
            m.optimise(flag);
            m.write();
        }
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave = k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 1, "wave ops must reuse once b -> b1 coalesces");
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 2, "wave op in join must not reuse pre-branch wave op");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, denormal, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_denorm, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x0000_0001),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let pick_denorm = k.m.cmp(k.b, pred::EQ, init_bits, k1);
        let br_nan = k.m.new_block();
        let br_other = k.m.new_block();
        let br_denorm = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_other));
        k.m.terminate(br_other, Term::CondBr(pick_denorm, br_denorm, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_denorm, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(
            idx,
            vec![(k0, br_nan), (k0, br_denorm), (k0, br_nzero), (next_idx, head)],
        );
        k.m.set_phi(
            f_phi,
            vec![
                (k_nan, br_nan),
                (k_denorm, br_denorm),
                (k_nzero, br_nzero),
                (f_next_i, head),
            ],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | IDIOMS | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "qNaN payload bit pattern must be preserved");
        assert!(has_bits(0x0000_0001), "denormal bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = s.m.i8(1);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path() {
            let mut v = crate::emit::validator::Validator::load(Some(&path))
                .expect("Windows SDK dxil.dll validator should load");
            v.validate(&mut dxil).unwrap();
        }
    }

    #[test]
    fn folds_binary_i32_identities_pow2_mul_and_ubfe_of_shl() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let undef = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let m15 = s.m.i8(15);
        let k0 = s.m.i32(0);
        let k4 = s.m.i32(4);
        let k24 = s.m.i32(24);
        let k128 = s.m.i32(128);
        let kmask = s.m.i32(0xFFFC);
        let kmax = s.m.i32(u32::MAX);
        let kimin = s.m.i32(0x8000_0000);
        let kimax = s.m.i32(0x7FFF_FFFF);

        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        // Load a dynamic base x bounded below MAX_BYTE so Shader::op's MAX_BYTE clamp folds too.
        let r_in = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h_srv, k0, undef, m1, k4]);
        let raw_x = s.m.extract(b, r_in, 0);
        let x = s.m.bin(b, Bin::And, raw_x, kmask);
        let umax0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 39, &[k0, x]);
        let umin_max = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[umax0, kmax]);
        let imax_min = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 37, &[umin_max, kimin]);
        let imin_max = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 38, &[imax_min, kimax]);
        // Two adjacent loads at imin_max (= x) and x + 4 should coalesce via WIDE!
        let l0 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h_srv, imin_max, undef, m1, k4]);
        let x4 = s.m.bin(b, Bin::Add, x, k4);
        let l1 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h_srv, x4, undef, m1, k4]);
        let v0 = s.m.extract(b, l0, 0);
        let v1 = s.m.extract(b, l1, 0);

        // mul(v0, 128) -> shl(v0, 7)
        let prod = s.m.bin(b, Bin::Mul, v0, k128);

        // Ubfe(4, 24, v1 << 24) -> v1 & 15
        let sh = s.m.bin(b, Bin::Shl, v1, k24);
        let ubfe = s.op(b, "tertiary.i32", Attr::ReadNone, s.t.i32, 52, &[k4, k24, sh]);

        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, k0, undef, prod, ubfe, v0, v1, m15, k4]);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(ALL);

        let body = &s.m.blocks[b].body;
        let has_binary_i32 = body.iter().any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.binary.i32"));
        let has_mul = body.iter().any(|&id| matches!(s.m.insts[id as usize].op, Op::Bin(Bin::Mul, _, _)));
        let has_ubfe = body.iter().any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.tertiary.i32"));
        let raw_loads = body.iter().filter(|&&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32")).count();

        assert!(!has_binary_i32, "all binary.i32 identity clamps should fold away");
        assert!(!has_mul, "power-of-two mul should strength-reduce to shl");
        assert!(!has_ubfe, "Ubfe(4, 24, x << 24) should fold to x & 15");
        assert_eq!(raw_loads, 2, "initial load + coalesced 2-dword load at x");
    }

    #[test]
    fn selective_fast_fp_preserves_sv_position_and_contracts_shading() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let i32t = s.t.i32;
        let i8t = s.m.int(8);
        let ptr = s.m.global("in", f32t, 3);
        let [a, x, c] = std::array::from_fn(|_| s.m.load(b, ptr));

        // SV_Position (sigId 0) computation: must stay strictly unfused and strict IEEE!
        let pos_mul = s.m.bin(b, Bin::Mul, a, x);
        let pos_add = s.m.bin(b, Bin::Add, pos_mul, c);

        // TEXCOORD0 (sigId 1) shading computation: safe to contract to FMad and mark `fast`!
        let tex_mul = s.m.bin(b, Bin::Mul, x, c);
        let tex_add = s.m.bin(b, Bin::Add, tex_mul, a);

        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let c0 = s.m.int_const(i8t, 0);
        let void = s.t.void;
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[k0, k0, c0, pos_add]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[k1, k0, c0, tex_add]);
        s.m.terminate(b, Term::Ret);

        s.m.set_fast_fp(true);
        s.m.set_strict_outputs(vec![0]);
        s.m.set_allow_fmad_contract(true);
        s.m.optimise(FOLD | DEAD);

        // SV_Position backward slice must remain strict and unfused.
        let strict = s.m.strict_fp_insts();
        let V::Inst(pm) = pos_mul else { unreachable!() };
        let V::Inst(pa) = pos_add else { unreachable!() };
        let V::Inst(ta) = tex_add else { unreachable!() };
        assert!(strict[pm as usize], "SV_Position fmul must be strict");
        assert!(strict[pa as usize], "SV_Position fadd must be strict");
        assert!(matches!(s.m.insts[pa as usize].op, Op::Bin(Bin::Add, ..)));

        // Non-position TEXCOORD0 must contract to FMad and not be marked strict.
        assert!(!strict[ta as usize], "TEXCOORD0 must not be strict");
        assert!(matches!(
            &s.m.insts[ta as usize].op,
            Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                && s.m.int_value(args[0]) == Some(46)
        ));
        let _ = i32t;
    }

    #[test]
    fn post_shift_fixed_table_offset_hoists_duplicate_t252_loads() {
        let mut s = crate::emit::shader::Shader::new(false);
        let entry = s.entry;
        let left = s.m.new_block();
        let right = s.m.new_block();
        let join = s.m.new_block();

        let i32t = s.t.i32;
        let ud_h = s.user_data_handle();
        let k0 = s.m.i32(0);
        let k2 = s.m.i32(2);
        let k4 = s.m.i32(4);
        let k5 = s.m.i32(5);
        let k20 = s.m.i32(20);
        let m1 = s.m.i8(1);
        let undef = s.m.undef(i32t);
        let cbuf = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud_h, k0]);
        let tbl_base = s.m.extract(entry, cbuf, 0);
        let cond = s.m.cmp(entry, pred::NE, tbl_base, k0);
        let t252 = s.root_srv_handle(SLOT_TABLES);
        s.m.terminate(entry, Term::CondBr(cond, left, right));

        let emit_t252_load = |s: &mut crate::emit::shader::Shader, blk: usize| -> V {
            let shr = s.m.bin(blk, Bin::LShr, tbl_base, k5);
            let shl = s.m.bin(blk, Bin::Shl, shr, k2);
            let off = s.m.bin(blk, Bin::Add, shl, k20);
            let ld = s.op(blk, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[t252, off, undef, m1, k4]);
            s.m.extract(blk, ld, 0)
        };
        let v_left = emit_t252_load(&mut s, left);
        s.m.terminate(left, Term::Br(join));
        let v_right = emit_t252_load(&mut s, right);
        s.m.terminate(right, Term::Br(join));

        let phi = s.m.phi(join, i32t);
        s.m.set_phi(phi, vec![(v_left, left), (v_right, right)]);
        let ptr = s.m.global("out", i32t, 3);
        s.m.store(join, ptr, phi);
        s.m.terminate(join, Term::Ret);

        s.m.optimise(ALL);

        let total_t252: usize = s
            .m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(total_t252, 1, "duplicate post-shift t252 loads must hoist and deduplicate to 1");
    }

    #[test]
    fn select_trees_collapse_and_factor_common_guards() {
        let mut m = Module::default();
        let b = m.new_block();
        let i1t = m.int(1);
        let ptr = m.global("in", i1t, 3);
        let [c1, c2, c3, d, x, y] = std::array::from_fn(|_| m.load(b, ptr));
        let fls = m.bool(false);

        // Two branches with duplicated 2-step `select(c2, select(c1, false, v), v)` guards
        let a1 = m.select(b, c1, fls, x);
        let a2 = m.select(b, c2, a1, x);
        let a3 = m.select(b, c3, a2, x);
        let b1 = m.select(b, c1, fls, y);
        let b2 = m.select(b, c2, b1, y);
        let b3 = m.select(b, c3, b2, y);
        let out = m.select(b, d, a3, b3);
        m.store(b, ptr, out);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | REUSE);

        let select_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        // Original had 7 selects; collapsing + factoring leaves only 2 selects:
        // `select(c3 & c2 & c1, false, select(d, x, y))`!
        assert_eq!(select_count, 2, "7 nested duplicated selects should collapse to 2");
    }

    #[test]
    fn raw_load_mask_narrows_trailing_lanes_and_keeps_leading_ones() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let h = s.root_srv_handle(3);
        let undef = s.m.undef(s.t.i32);
        let k4 = s.m.i32(4);
        let k32 = s.m.i32(32);
        let k64 = s.m.i32(64);
        let m15 = s.m.i8(15);

        // Load 1: mask=15 at 32, only lane 0 extracted -> narrows to mask=1 at 32.
        let l0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k32, undef, m15, k4]);
        let e0 = s.m.extract(b, l0, 0);

        // Load 2: mask=15 at 64, only lane 2 extracted -> mask=7, still at 64 and still lane 2:
        // the load is not moved forward to 72.
        let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k64, undef, m15, k4]);
        let e1 = s.m.extract(b, l1, 2);

        let ptr = s.m.global("out", s.t.f32, 3);
        s.m.store(b, ptr, e0);
        s.m.store(b, ptr, e1);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(DEAD | FOLD | LOADS);

        let args0 = s.m.call_args(l0, "dx.op.rawBufferLoad.f32").unwrap();
        assert_eq!(s.m.int_k(args0[4]), Some((8, 1)));
        let args1 = s.m.call_args(l1, "dx.op.rawBufferLoad.f32").unwrap();
        assert_eq!(s.m.int_k(args1[2]), Some((32, 64)));
        assert_eq!(s.m.int_k(args1[4]), Some((8, 7)));
        assert!(matches!(s.m.op_of(e1), Some(Op::Extract(src, 2)) if *src == l1));
    }

    #[test]
    fn folds_and_of_ubfe_and_med3_constant_clamp() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr_i = s.m.global("in_i", s.t.i32, 3);
        let ptr_f = s.m.global("in_f", s.t.f32, 3);
        let iv = s.m.load(b, ptr_i);
        let fv = s.m.load(b, ptr_f);

        // and(Ubfe(16, 8, iv), 255) -> Ubfe(8, 8, iv)
        let k16 = s.m.i32(16);
        let k8 = s.m.i32(8);
        let k255 = s.m.i32(255);
        let ubfe = s.op(b, "tertiary.i32", Attr::ReadNone, s.t.i32, 52, &[k16, k8, iv]);
        let masked = s.m.bin(b, Bin::And, ubfe, k255);

        // med3(fv, 0.0, 1.0) = FMax(FMin(fv, 0.0), FMin(FMax(fv, 0.0), 1.0)) -> Saturate(fv)
        let f0 = s.m.f32(0.0f32.to_bits());
        let f1 = s.m.f32(1.0f32.to_bits());
        let mn0 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[fv, f0]);
        let mx0 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[fv, f0]);
        let mn1 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[mx0, f1]);
        let med = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[mn0, mn1]);

        s.m.store(b, ptr_i, masked);
        s.m.store(b, ptr_f, med);
        s.m.terminate(b, Term::Ret);

        s.m.set_fast_fp(true);
        s.m.optimise(DEAD | FOLD | REUSE);

        assert!(matches!(
            s.m.call_args(masked, "dx.op.tertiary.i32"),
            Some([op, w, off, val]) if s.m.int_value(*op) == Some(52)
                && s.m.int_value(*w) == Some(8)
                && s.m.int_value(*off) == Some(8)
                && *val == iv
        ));
        let has_binary_f32 = s.m.blocks[b]
            .body
            .iter()
            .any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.binary.f32"));
        let has_sat = s.m.blocks[b]
            .body
            .iter()
            .any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.unary.f32" && s.m.int_value(args[0]) == Some(7)));
        assert!(!has_binary_f32, "med3(x, 0.0, 1.0) should collapse all FMin/FMax calls");
        assert!(has_sat, "med3(x, 0.0, 1.0) should fold to Saturate(x)");
    }

    #[test]
    fn umin_folding_and_blackwell_hang_guard_safety() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let umin_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(umin_ty);
        let umin_fn = k.m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let op40 = k.m.i32(40);
        let k0 = k.m.i32(0);
        let k1 = k.m.i32(1);
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);

        let umin = |m: &mut Module, a: V, b: V| m.call(k.b, umin_fn, vec![op40, a, b]);

        // 1. UMin(const_a, const_b) -> min(a, b)
        let k500 = k.m.i32(500);
        let k100 = k.m.i32(100);
        let c_fold = umin(&mut k.m, k500, k100);

        // 2. UMin(UMin(x, 606782), 999999) -> UMin(x, 606782)
        let k606 = k.m.i32(606_782);
        let k999 = k.m.i32(999_999);
        let u1 = umin(&mut k.m, x, k606);
        let u1_outer = umin(&mut k.m, u1, k999);

        // 3. UMin(UMin(y, 999999), 606782) -> UMin(y, 606782) (inner dropped)
        let u2 = umin(&mut k.m, y, k999);
        let u2_outer = umin(&mut k.m, u2, k606);

        // 4. Provably in-range t252 offset: UMin((x >> 5) << 2, 0x7fffffc0) -> (x >> 5) << 2
        let guard = k.m.i32(0x7fff_ffc0);
        let k5 = k.m.i32(5);
        let k2 = k.m.i32(2);
        let sh5 = k.m.bin(k.b, Bin::LShr, x, k5);
        let t252_byte = k.m.bin(k.b, Bin::Shl, sh5, k2);
        let t252_clamped = umin(&mut k.m, t252_byte, guard);

        // 5. Provably in-range t253 offset: UMin(UMin(x, 2097151) << 2, 0x7fffffc0) -> UMin(x, 2097151) << 2
        let k2m = k.m.i32(2_097_151);
        let slot = umin(&mut k.m, x, k2m);
        let t253_byte = k.m.bin(k.b, Bin::Shl, slot, k2);
        let t253_clamped = umin(&mut k.m, t253_byte, guard);

        // 6. ZExt(i1) and Select of masked values <= guard
        let cmp = k.m.cmp(k.b, pred::NE, x, k0);
        let zx = k.m.cast(k.b, Cast::ZExt, cmp, i32t);
        let k32 = k.m.i32(32);
        let zx_clamped = umin(&mut k.m, zx, k32);

        // 7. NEGATIVE / BLACKWELL HANG-GUARD TESTS: MUST NOT BE REMOVED!
        let k4 = k.m.i32(4);
        // 7a. Unproven dynamic x
        let keep_dyn = umin(&mut k.m, x, guard);
        // 7b. `in_heap` `entry << 4` (unbounded shift)
        let sh4 = k.m.bin(k.b, Bin::Shl, x, k4);
        let keep_sh4 = umin(&mut k.m, sh4, guard);
        // 7c. `(x & 0x07FF_FFFF) << 4`: max is 0x7FFF_FFF0 > 0x7FFF_FFC0!
        let m27 = k.m.i32(0x07ff_ffff);
        let masked27 = k.m.bin(k.b, Bin::And, x, m27);
        let sh4_27 = k.m.bin(k.b, Bin::Shl, masked27, k4);
        let keep_27 = umin(&mut k.m, sh4_27, guard);
        // 7d. `x + 4` (can wrap past 2^32!)
        let add4 = k.m.bin(k.b, Bin::Add, x, k4);
        let keep_add4 = umin(&mut k.m, add4, guard);

        // Keep all results live via writes.
        let mut sink = c_fold;
        for v in [
            u1_outer,
            u2_outer,
            t252_clamped,
            t253_clamped,
            zx_clamped,
            keep_dyn,
            keep_sh4,
            keep_27,
            keep_add4,
        ] {
            sink = k.m.bin(k.b, Bin::Add, sink, v);
        }
        k.m.call(k.b, k.writes, vec![k0, sink]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | REUSE | DEAD);

        // Count remaining UMin calls:
        // Kept: u1 (x, 606782), u2_outer (y, 606782), slot (x, 2097151),
        //       keep_dyn, keep_sh4, keep_27, keep_add4 = 7 UMin calls total!
        // Folded away: c_fold, u1_outer, u2 (inner), t252_clamped, t253_clamped, zx_clamped = 6 removed!
        let umin_calls: Vec<(V, V)> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&id| match &k.m.insts[id as usize].op {
                Op::Call(f, args) => k.m.umin_args(*f, args),
                _ => None,
            })
            .collect();
        assert_eq!(
            umin_calls.len(),
            7,
            "expected exactly 7 remaining UMin calls (3 inner clamps + 4 hang guards), got {umin_calls:?}"
        );
        // Confirm all 4 Blackwell 0x7fffffc0 hang guards on unproven offsets survived!
        let guard_calls = umin_calls
            .iter()
            .filter(|&&(_, b)| k.m.int_k(b) == Some((32, 0x7fff_ffc0)))
            .count();
        assert_eq!(
            guard_calls, 4,
            "all 4 unproven 0x7fffffc0 hang guards must be preserved, got {umin_calls:?}"
        );
        // Confirm no 999_999 clamp survived.
        assert!(
            !umin_calls
                .iter()
                .any(|&(_, b)| k.m.int_k(b) == Some((32, 999_999))),
            "outer redundant 999999 clamp must be folded away"
        );
        k.m.write();
    }

    #[test]
    fn s1b_slot_memory_fixed_cse_across_store() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind =
            m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty =
            m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store =
            m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let slot_mem = m.i32(u32::from(SLOT_MEMORY));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let bind_mem = m.aggregate(bind_ty, &[slot_mem, slot_mem, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let undef = m.undef(i32t);
        let mask15 = m.i8(15);

        let h_mem_raw = m.call(b, f_bind, vec![op_bind, bind_mem, slot_mem, b_false]);
        let h_mem = m.call(b, f_ann, vec![op_ann, h_mem_raw, props]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props]);

        let r1 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v1 = m.extract(b, r1, 0);
        m.call(b, f_store, vec![op_store, h_uav, c0, undef, v1, v1, v1, v1, mask15, c4]);
        let r2 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v2 = m.extract(b, r2, 0);
        let sum = m.bin(b, Bin::Add, v1, v2);
        m.call(b, f_store, vec![op_store, h_uav, c4, undef, sum, sum, sum, sum, mask15, c4]);
        m.terminate(b, Term::Ret);

        m.optimise(FIXED | REUSE | DEAD);
        let mem_loads = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(mem_loads, 1, "SLOT_MEMORY (t254) loads must CSE across buffer stores under FIXED");
        m.write();
    }

    #[test]
    fn s2_select_i1_collapse_algebra_and_learn_select() {
        // 1. select i1 collapse, CondBr inversion, xor/and/or identities, pow2 udiv/urem.
        let mut k = kit();
        let i1t = k.m.int(1);
        let (k0, k1, k2, k8, k16) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(8), k.m.i32(16));
        let (bt, bf, bu) = (k.m.bool(true), k.m.bool(false), k.m.undef(i1t));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let z = k.m.call(k.b, k.reads, vec![k1, k0]);
        let c = k.m.cmp(k.b, pred::NE, x, k0);
        let t = k.m.cmp(k.b, pred::NE, y, k0);
        let f = k.m.cmp(k.b, pred::NE, z, k0);

        let s_not = k.m.select(k.b, c, bf, bt);
        let s_and = k.m.select(k.b, c, t, bf);
        let s_or = k.m.select(k.b, c, bt, f);
        let s_undef = k.m.select(k.b, c, bu, bf);
        let s_inv = k.m.select(k.b, s_not, x, y);
        let x_dbl = k.m.bin(k.b, Bin::Xor, s_not, bt);
        let a_abs = k.m.bin(k.b, Bin::And, c, s_and);
        let a_comp = k.m.bin(k.b, Bin::And, c, s_not);
        let udiv8 = k.m.bin(k.b, Bin::UDiv, x, k8);
        let urem16 = k.m.bin(k.b, Bin::URem, x, k16);

        let pick_dbl = k.m.select(k.b, x_dbl, k1, k0);
        let pick_abs = k.m.select(k.b, a_abs, k1, k0);
        let pick_comp = k.m.select(k.b, a_comp, k1, k2);
        let pick_or = k.m.select(k.b, s_or, k1, k0);
        let pick_undef = k.m.select(k.b, s_undef, k1, k0);
        k.m.call(k.b, k.writes, vec![s_inv, udiv8]);
        k.m.call(k.b, k.writes, vec![urem16, pick_dbl]);
        k.m.call(k.b, k.writes, vec![pick_abs, pick_comp]);
        k.m.call(k.b, k.writes, vec![pick_or, pick_undef]);

        let b_then = k.m.new_block();
        let b_else = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(s_not, b_then, b_else));
        k.m.call(b_then, k.writes, vec![k1, k0]);
        k.m.terminate(b_then, Term::Ret);
        k.m.call(b_else, k.writes, vec![k2, k0]);
        k.m.terminate(b_else, Term::Ret);

        k.m.optimise(FOLD | REUSE | FACTS | DEAD);

        let inst_op = |v: V| -> &Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &k.m.insts[id as usize].op
        };
        assert!(matches!(inst_op(s_and), Op::Bin(Bin::And, a, b) if *a == c && *b == t));
        assert!(matches!(inst_op(s_or), Op::Bin(Bin::Or, a, b) if *a == c && *b == f));
        assert!(
            matches!(inst_op(s_undef), Op::Select(cond, a, b) if *cond == c && *a == bu && *b == bf),
            "select(c, undef, false) must NOT be rewritten to and"
        );
        assert!(
            matches!(inst_op(s_inv), Op::Select(cond, a, b) if *cond == c && *a == y && *b == x),
            "select(xor(c, true), x, y) must invert to select(c, y, x)"
        );
        assert!(
            matches!(inst_op(udiv8), Op::Bin(Bin::LShr, a, s) if *a == x && k.m.int_k(*s) == Some((32, 3))),
            "udiv by 8 must fold to lshr by 3"
        );
        assert!(
            matches!(inst_op(urem16), Op::Bin(Bin::And, a, m) if *a == x && k.m.int_k(*m) == Some((32, 15))),
            "urem by 16 must fold to and with 15"
        );
        assert!(
            matches!(inst_op(pick_dbl), Op::Select(cond, ..) if *cond == c),
            "xor(xor(c, true), true) must collapse to c"
        );
        assert!(
            matches!(inst_op(pick_abs), Op::Select(cond, ..) if *cond == s_and),
            "and(c, and(c, t)) must collapse to inner and"
        );
        assert_eq!(stores(&k.m, k.b)[2][1], k2, "and(c, xor(c, true)) must fold to false -> k2");
        assert!(
            matches!(k.m.blocks[k.b].term, Some(Term::CondBr(cond, a, b)) if cond == c && a == b_else && b == b_then),
            "CondBr(xor(c, true), t, f) must invert to CondBr(c, f, t)"
        );
        k.m.write();

        // 2. learn(Op::Select) with FACTS only (no FOLD rewriting Select -> And/Or).
        let mut k2_kit = kit();
        let (z0, z1, z2) = (k2_kit.m.i32(0), k2_kit.m.i32(1), k2_kit.m.i32(2));
        let (y_true, y_false) = (k2_kit.m.bool(true), k2_kit.m.bool(false));
        let a = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z0]);
        let b_val = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z1]);
        let c1 = k2_kit.m.cmp(k2_kit.b, pred::NE, a, z0);
        let t1 = k2_kit.m.cmp(k2_kit.b, pred::NE, b_val, z0);
        // select(c1, t1, false): holds == true forces c1 = true and t1 = true;
        // holds == false forces NEITHER.
        let sel_and = k2_kit.m.select(k2_kit.b, c1, t1, y_false);
        let b_true = k2_kit.m.new_block();
        let b_false = k2_kit.m.new_block();
        k2_kit.m.terminate(k2_kit.b, Term::CondBr(sel_and, b_true, b_false));

        let use_c_in_true = k2_kit.m.select(b_true, c1, z1, z0);
        let use_t_in_true = k2_kit.m.select(b_true, t1, z2, z0);
        k2_kit.m.call(b_true, k2_kit.writes, vec![use_c_in_true, use_t_in_true]);
        k2_kit.m.terminate(b_true, Term::Ret);

        let use_c_in_false = k2_kit.m.select(b_false, c1, z1, z0);
        // Also test holds == false on select(c1, true, t1) -> forces c1 = false and t1 = false.
        let sel_or = k2_kit.m.select(b_false, c1, y_true, t1);
        let b_or_t = k2_kit.m.new_block();
        let b_or_f = k2_kit.m.new_block();
        k2_kit.m.call(b_false, k2_kit.writes, vec![use_c_in_false, z0]);
        k2_kit.m.terminate(b_false, Term::CondBr(sel_or, b_or_t, b_or_f));

        let use_c_or_t = k2_kit.m.select(b_or_t, c1, z1, z0);
        k2_kit.m.call(b_or_t, k2_kit.writes, vec![use_c_or_t, z1]);
        k2_kit.m.terminate(b_or_t, Term::Ret);

        let use_c_or_f = k2_kit.m.select(b_or_f, c1, z1, z0);
        let use_t_or_f = k2_kit.m.select(b_or_f, t1, z2, z0);
        k2_kit.m.call(b_or_f, k2_kit.writes, vec![use_c_or_f, use_t_or_f]);
        k2_kit.m.terminate(b_or_f, Term::Ret);

        k2_kit.m.optimise(FACTS | DEAD);
        let sel_cond = |v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match k2_kit.m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(sel_cond(use_c_in_true), y_true, "select(c, t, false)==true learns c=true");
        assert_eq!(sel_cond(use_t_in_true), y_true, "select(c, t, false)==true learns t=true");
        assert_eq!(sel_cond(use_c_in_false), c1, "select(c, t, false)==false must not learn c");
        assert_eq!(sel_cond(use_c_or_t), c1, "select(c, true, t)==true must not learn c");
        assert_eq!(sel_cond(use_c_or_f), y_false, "select(c, true, t)==false learns c=false");
        assert_eq!(sel_cond(use_t_or_f), y_false, "select(c, true, t)==false learns t=false");
        k2_kit.m.write();
    }

    #[test]
    fn s4_threads_single_pred_phi_trampoline_and_preserves_invariants() {
        // 1. Safe 1-pred empty trampoline into PHI join threads and rewrites PHI incoming block.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let other = k.m.new_block();
        let join = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, other));
        k.m.terminate(e, Term::Br(join));
        k.m.call(other, k.writes, vec![y, k1]);
        k.m.terminate(other, Term::Br(join));
        let phi = k.m.phi(join, i32t);
        k.m.set_phi(phi, vec![(x, e), (y, other)]);
        k.m.call(join, k.writes, vec![phi, k0]);
        k.m.terminate(join, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e], "safe 1-pred empty trampoline e into PHI block must thread");
        assert!(reached[k.b] && reached[other] && reached[join]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == join && b == other));
        let Op::Phi(inc) = &k.m.insts[match phi {
            V::Inst(id) => id as usize,
            _ => unreachable!(),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(x, k.b), (y, other)]);
        k.m.write();

        // 2. Double trampoline `p -> (e1, e2) -> join` threads at most ONE arm so `p` is not duplicated.
        let mut k2 = kit();
        let i32t = k2.m.int(32);
        let (k0, k1) = (k2.m.i32(0), k2.m.i32(1));
        let x = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let y = k2.m.call(k2.b, k2.reads, vec![k0, k1]);
        let cond = k2.m.cmp(k2.b, pred::IULT, x, y);
        let (e1, e2, join) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(cond, e1, e2));
        k2.m.terminate(e1, Term::Br(join));
        k2.m.terminate(e2, Term::Br(join));
        let phi = k2.m.phi(join, i32t);
        k2.m.set_phi(phi, vec![(x, e1), (y, e2)]);
        k2.m.call(join, k2.writes, vec![phi, k0]);
        k2.m.terminate(join, Term::Ret);

        k2.m.optimise(ALL);
        let r2 = k2.m.reached();
        assert_eq!(
            usize::from(r2[e1]) + usize::from(r2[e2]),
            1,
            "exactly one of the two trampolines must survive to avoid duplicate pred in PHI"
        );
        k2.m.write();

        // 3. Dedicated loop exit into a multi-pred PHI target MUST NOT be threaded.
        let mut k3 = kit();
        let i32t = k3.m.int(32);
        let (k0, k1, k4) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(4));
        let init_v = k3.m.call(k3.b, k3.reads, vec![k0, k0]);
        let init_c = k3.m.cmp(k3.b, pred::IULT, init_v, k4);
        let h = k3.m.new_block();
        let exit_edge = k3.m.new_block();
        let other_arm = k3.m.new_block();
        let multi_exit = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(init_c, h, other_arm));
        let iv = k3.m.phi(h, i32t);
        let next = k3.m.bin(h, Bin::Add, iv, k1);
        let cont = k3.m.cmp(h, pred::IULT, next, k4);
        k3.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k3.m.set_phi(iv, vec![(k0, k3.b), (next, h)]);
        k3.m.terminate(exit_edge, Term::Br(multi_exit));
        k3.m.call(other_arm, k3.writes, vec![init_v, k1]);
        k3.m.terminate(other_arm, Term::Br(multi_exit));
        let exit_phi = k3.m.phi(multi_exit, i32t);
        k3.m.set_phi(exit_phi, vec![(next, exit_edge), (init_v, other_arm)]);
        k3.m.call(multi_exit, k3.writes, vec![exit_phi, k0]);
        k3.m.terminate(multi_exit, Term::Ret);

        k3.m.optimise(ALL);
        let r3 = k3.m.reached();
        assert!(r3[exit_edge], "dedicated loop exit into multi-pred PHI block must be preserved");
        assert!(matches!(k3.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k3.m.write();
    }

    #[test]
    fn known_u32_max_and_f32_finiteness_bounds() {
        let mut k = kit();
        let (i1t, i8t, i32t, f32t) = (k.m.int(1), k.m.int(8), k.m.int(32), k.m.float());
        let (k0, k1, k2, k4, k5) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(4), k.m.i32(5));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        // DXIL intrinsic helpers for known_u32_max.
        let bin_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(bin_i32_ty);
        let bin_i32 = k.m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);
        let unary_bits_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(unary_bits_ty);
        let unary_bits =
            k.m.function("dx.op.unaryBits.i32", unary_bits_ty, Some(Attr::ReadNone), false);
        let id0_ty = k.m.func_ty(i32t, vec![i32t]);
        k.m.ptr(id0_ty);
        let flat_tid = k.m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            id0_ty,
            Some(Attr::ReadNone),
            false,
        );
        let lane_fn = k.m.function("dx.op.waveGetLaneIndex", id0_ty, Some(Attr::ReadOnly), false);
        let tid_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(tid_ty);
        let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);

        let op96 = k.m.i32(96);
        let op95 = k.m.i32(95);
        let op111 = k.m.i32(111);
        let op31 = k.m.i32(31);
        let op32 = k.m.i32(32);
        let op39 = k.m.i32(39);
        let op40 = k.m.i32(40);
        let bt = k.m.bool(true);

        let v_flat = k.m.call(k.b, flat_tid, vec![op96]);
        let v_tid = k.m.call(k.b, tid_fn, vec![op95, k0]);
        let v_lane = k.m.call(k.b, lane_fn, vec![op111]);
        let v_cnt = k.m.call(k.b, unary_bits, vec![op31, x]);
        let v_fblo = k.m.call(k.b, unary_bits, vec![op32, x]);
        let v_umax = k.m.call(k.b, bin_i32, vec![op39, v_lane, v_cnt]);
        let v_umin = k.m.call(k.b, bin_i32, vec![op40, x, k4]);
        let v_or44 = k.m.bin(k.b, Bin::Or, v_umin, v_umin);
        let v_lshr_dyn = k.m.bin(k.b, Bin::LShr, v_lane, x);
        let v_mul_ok = k.m.bin(k.b, Bin::Mul, v_flat, k4);
        let v_mul_ovf = k.m.bin(k.b, Bin::Mul, x, k4);
        let v_zext_i1 = k.m.cast(k.b, Cast::ZExt, cond, i32t);
        let v_i8_k = k.m.i8(255);
        let v_zext_i8 = k.m.cast(k.b, Cast::ZExt, v_i8_k, i32t);
        let v_urem = k.m.bin(k.b, Bin::URem, x, k5);
        let v_udiv = k.m.bin(k.b, Bin::UDiv, v_flat, k2);
        let v_add_ok = k.m.bin(k.b, Bin::Add, v_lane, v_cnt);

        assert_eq!(k.m.known_u32_max(bt, 8), 1);
        assert_eq!(k.m.known_u32_max(v_i8_k, 8), 255);
        assert_eq!(k.m.known_u32_max(v_zext_i1, 8), 1);
        assert_eq!(k.m.known_u32_max(v_zext_i8, 8), 255);
        assert_eq!(k.m.known_u32_max(v_flat, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_tid, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_lane, 8), 127);
        assert_eq!(k.m.known_u32_max(v_cnt, 8), 32);
        assert_eq!(k.m.known_u32_max(v_fblo, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_umax, 8), 127);
        assert_eq!(k.m.known_u32_max(v_umin, 8), 4);
        // Critical soundness check: max(a)=4, max(b)=4 -> a|b can be 3|4 = 7, NOT 4!
        assert_eq!(k.m.known_u32_max(v_or44, 8), 7);
        assert_eq!(k.m.known_u32_max(v_lshr_dyn, 8), 127);
        assert_eq!(k.m.known_u32_max(v_mul_ok, 8), 1023 * 4);
        assert_eq!(k.m.known_u32_max(v_mul_ovf, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_urem, 8), 4);
        assert_eq!(k.m.known_u32_max(v_udiv, 8), 1023 / 2);
        assert_eq!(k.m.known_u32_max(v_add_ok, 8), 159);
        assert_eq!(k.m.known_u32_max(v_flat, 0), u32::MAX);

        // S5: f32 nonzero-finite & max_abs_f32 / is_provably_finite_f32 checks.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 = k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let ter_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        k.m.ptr(ter_f32_ty);
        let ter_f32 = k.m.function("dx.op.tertiary.f32", ter_f32_ty, Some(Attr::ReadNone), false);

        let f0 = k.m.f32(0.0f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f1_5 = k.m.f32(1.5f32.to_bits());
        let fn2 = k.m.f32((-2.0f32).to_bits());
        let f_sub = k.m.f32(1);
        let f_huge = k.m.f32(1.0e20f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let op6 = k.m.i32(6);
        let op7 = k.m.i32(7);
        let op13 = k.m.i32(13);
        let op35 = k.m.i32(35);
        let op36 = k.m.i32(36);
        let op46 = k.m.i32(46);

        let nz_sel_ok = k.m.select(k.b, cond, f1_5, fn2);
        let nz_sel_bad = k.m.select(k.b, cond, f1_5, f0);
        let nz_neg = k.m.bin(k.b, Bin::Sub, f0, f1_5);
        let nz_fabs = k.m.call(k.b, unary_f32, vec![op6, fn2]);
        let nz_fabs_zero = k.m.call(k.b, unary_f32, vec![op6, f0]);

        assert!(k.m.is_provably_nonzero_finite_f32(f1_5));
        assert!(!k.m.is_provably_nonzero_finite_f32(f0));
        assert!(!k.m.is_provably_nonzero_finite_f32(f_sub));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_sel_ok));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_sel_bad));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_neg));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_fabs));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_fabs_zero));

        let f_ui = k.m.cast(k.b, Cast::UiToFp, x, f32t);
        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_sin_ok = k.m.call(k.b, unary_f32, vec![op13, f_sat]);
        let f_sin_bad = k.m.call(k.b, unary_f32, vec![op13, f_unk]);
        let f_add = k.m.bin(k.b, Bin::Add, f_sat, f1_5);
        let f_mul_ok = k.m.bin(k.b, Bin::Mul, f_sat, fn2);
        let f_mul_ovf = k.m.bin(k.b, Bin::Mul, f_huge, f_huge);
        let f_mad_ok = k.m.call(k.b, ter_f32, vec![op46, f_sat, fn2, f1_5]);
        let f_clamp = {
            let lo = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
            k.m.call(k.b, bin_f32, vec![op36, lo, f1])
        };

        // Acyclic diamond PHI vs cyclic loop PHI.
        let b_l = k.m.new_block();
        let b_r = k.m.new_block();
        let b_j = k.m.new_block();
        let b_loop = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_l, b_r));
        k.m.terminate(b_l, Term::Br(b_j));
        k.m.terminate(b_r, Term::Br(b_j));
        let phi_acyc = k.m.phi(b_j, f32t);
        k.m.set_phi(phi_acyc, vec![(f_sat, b_l), (f1_5, b_r)]);
        k.m.terminate(b_j, Term::Br(b_loop));
        let phi_cyc = k.m.phi(b_loop, f32t);
        let cyc_next = k.m.bin(b_loop, Bin::Add, phi_cyc, f1);
        k.m.set_phi(phi_cyc, vec![(f0, b_j), (cyc_next, b_loop)]);
        k.m.terminate(b_loop, Term::Ret);

        let _ = (i1t, i8t);
        assert!(k.m.is_provably_finite_f32(f_ui, 6));
        assert!(k.m.is_provably_finite_f32(f_sat, 6));
        assert!(k.m.is_provably_finite_f32(f_sin_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sin_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_add, 6));
        assert!(k.m.is_provably_finite_f32(f_mul_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_mul_ovf, 6), "1e20 * 1e20 exceeds finite bound");
        assert!(k.m.is_provably_finite_f32(f_mad_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_clamp, 6));
        assert!(k.m.is_provably_finite_f32(phi_acyc, 6), "acyclic finite PHI must be finite");
        assert!(!k.m.is_provably_finite_f32(phi_cyc, 6), "cyclic loop PHI must be rejected");
    }

    #[test]
    fn p3c2_wider_mask_narrowing_cse_and_post_clamp_s3c_coalescing() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind =
            m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap =
            m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty =
            m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store =
            m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let b = m.new_block();
        let slot_tbl = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c8 = m.i32(8);
        let c11 = m.i32(11);
        let c12 = m.i32(12);
        let c16 = m.i32(16);
        let c255 = m.i32(255);
        let guard = m.i32(0x7fff_ffc0);
        let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props_srv = m.aggregate(props_ty, &[c11, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_umin = m.i32(40);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let mask3 = m.i8(3);
        let mask15 = m.i8(15);

        let h_tbl_raw = m.call(b, f_bind, vec![op_bind, bind_tbl, slot_tbl, b_false]);
        let h_tbl = m.call(b, f_ann, vec![op_ann, h_tbl_raw, props_srv]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props_srv]);

        // 1. Wider-mask narrowing CSE: mask=15 followed by mask=1 and mask=3 (no status extract).
        let r_wide = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask15, c4]);
        let v_w0 = m.extract(b, r_wide, 0);
        let r_n1 = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let v_n1 = m.extract(b, r_n1, 0);
        let r_n3 = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask3, c4]);
        let v_n3 = m.extract(b, r_n3, 1);
        // Negative: mask=1 WITH status extract (lane 4) must NOT narrow to mask=15!
        let r_status = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let v_st0 = m.extract(b, r_status, 0);
        let v_st4 = m.extract(b, r_status, 4);

        // 2. Post-clamp S3c coalescing on SLOT_TABLES (16B-aligned base -> mask=15, align=16).
        let dyn_idx = m.bin(b, Bin::And, v_w0, c255);
        let base16 = m.bin(b, Bin::Shl, dyn_idx, c4);
        let off_4 = m.bin(b, Bin::Add, base16, c4);
        let off_8 = m.bin(b, Bin::Or, base16, c8);
        let off_12 = m.bin(b, Bin::Add, base16, c12);
        let c_l0 = m.call(b, f_load, vec![op_load, h_tbl, base16, undef, mask1, c4]);
        let c_l1 = m.call(b, f_load, vec![op_load, h_tbl, off_4, undef, mask1, c4]);
        let c_l2 = m.call(b, f_load, vec![op_load, h_tbl, off_8, undef, mask1, c4]);
        let c_l3 = m.call(b, f_load, vec![op_load, h_tbl, off_12, undef, mask1, c4]);
        let cv0 = m.extract(b, c_l0, 0);
        let cv1 = m.extract(b, c_l1, 0);
        let cv2 = m.extract(b, c_l2, 0);
        let cv3 = m.extract(b, c_l3, 0);

        // 3a. POSITIVE: Post-clamp S3c coalescing on direct `heap_view_slot()` handle (2 dwords -> mask=3, align=16).
        let heap_slot = m.i32(heap_view_slot());
        let h_heap_raw = m.call(b, f_heap, vec![op_heap, heap_slot, b_false, b_false]);
        let h_heap = m.call(b, f_ann, vec![op_ann, h_heap_raw, props_srv]);
        let hd0 = m.call(b, f_load, vec![op_load, h_heap, base16, undef, mask1, c4]);
        let hd1 = m.call(b, f_load, vec![op_load, h_heap, off_4, undef, mask1, c4]);
        let hdv0 = m.extract(b, hd0, 0);
        let hdv1 = m.extract(b, hd1, 0);

        // 3b. NEGATIVE: `Op::Select(in_heap, heap_slot, dyn_idx)` MUST NOT coalesce
        //     (when `in_heap == false`, `dyn_idx` is an arbitrary title raw SRV whose
        //     byte length is not guaranteed 16B-aligned).
        let in_heap = m.cmp(b, pred::SLT, v_w0, c0);
        let slot_sel = m.select(b, in_heap, heap_slot, dyn_idx);
        let at_sel = m.select(b, in_heap, base16, c0);
        let h_const_raw = m.call(b, f_heap, vec![op_heap, slot_sel, b_false, b_false]);
        let h_const = m.call(b, f_ann, vec![op_ann, h_const_raw, props_srv]);
        let at_p4 = m.bin(b, Bin::Add, at_sel, c4);
        let tc0 = m.call(b, f_load, vec![op_load, h_const, at_sel, undef, mask1, c4]);
        let tc1 = m.call(b, f_load, vec![op_load, h_const, at_p4, undef, mask1, c4]);
        let tcv0 = m.extract(b, tc0, 0);
        let tcv1 = m.extract(b, tc1, 0);

        // 4. NEGATIVE: separately clamped UMin(x, 0x7fff_ffc0) and UMin(x + 4, 0x7fff_ffc0) MUST NOT coalesce!
        let x_plus4 = m.bin(b, Bin::Add, v_st0, c4);
        let cl0 = m.call(b, f_bin, vec![op_umin, v_st0, guard]);
        let cl1 = m.call(b, f_bin, vec![op_umin, x_plus4, guard]);
        let u_l0 = m.call(b, f_load, vec![op_load, h_tbl, cl0, undef, mask1, c4]);
        let u_l1 = m.call(b, f_load, vec![op_load, h_tbl, cl1, undef, mask1, c4]);
        let uv0 = m.extract(b, u_l0, 0);
        let uv1 = m.extract(b, u_l1, 0);

        // 5. NEGATIVE: reverse order in BB (off+4 before off+0) MUST NOT coalesce (dominance safety).
        let c32 = m.i32(32);
        let c36 = m.i32(36);
        let rev1 = m.call(b, f_load, vec![op_load, h_tbl, c36, undef, mask1, c4]);
        let rev0 = m.call(b, f_load, vec![op_load, h_tbl, c32, undef, mask1, c4]);
        let rv1 = m.extract(b, rev1, 0);
        let rv0 = m.extract(b, rev0, 0);

        // 6. NEGATIVE: adjacent SLOT_TABLES loads separated by > 24 body instructions MUST NOT coalesce!
        let c64 = m.i32(64);
        let c68 = m.i32(68);
        let far0 = m.call(b, f_load, vec![op_load, h_tbl, c64, undef, mask1, c4]);
        let fv0 = m.extract(b, far0, 0);
        let mut pad = fv0;
        for step in 0..26u32 {
            let (op, rhs) = if step.is_multiple_of(2) {
                (Bin::Add, v_w0)
            } else {
                (Bin::Xor, v_st0)
            };
            pad = m.bin(b, op, pad, rhs);
        }
        let far1 = m.call(b, f_load, vec![op_load, h_tbl, c68, undef, mask1, c4]);
        let fv1 = m.extract(b, far1, 0);

        // 7. NEGATIVE: UAV narrowing works before store, NOT across store.
        let uav_w = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask15, c4]);
        let uav_n_before = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask1, c4]);
        let uav_v0 = m.extract(b, uav_w, 0);
        let uav_v1 = m.extract(b, uav_n_before, 0);
        let mut acc = v_w0;
        for v in [
            v_n1, v_n3, v_st0, v_st4, cv0, cv1, cv2, cv3, hdv0, hdv1, tcv0, tcv1, uv0, uv1, rv0,
            rv1, pad, fv1, uav_v0, uav_v1,
        ] {
            acc = m.bin(b, Bin::Add, acc, v);
        }
        m.call(b, f_store, vec![op_store, h_uav, c16, undef, acc, acc, acc, acc, mask15, c4]);
        let uav_n_after = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask1, c4]);
        let uav_v2 = m.extract(b, uav_n_after, 0);
        m.call(
            b,
            f_store,
            vec![op_store, h_uav, c0, undef, uav_v2, uav_v2, uav_v2, uav_v2, mask15, c4],
        );
        m.terminate(b, Term::Ret);

        // Run upstream's core pass set (without Vodka `WIDE` / `coalesce_raw_reads`) so
        // this test verifies PR #5460's exact S3c 14-load coalescing contract.
        m.optimise(DEAD | FOLD | REUSE | FACTS | LOADS | FIXED);

        let raw_loads: Vec<(V, V, u8, u32)> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some((
                        args[1],
                        args[2],
                        m.int_k(args[4]).unwrap().1 as u8,
                        m.int_k(args[5]).unwrap().1 as u32,
                    ))
                }
                _ => None,
            })
            .collect();

        // Expected surviving rawBufferLoad.i32 calls (14 total):
        //  1) h_tbl @ c0 mask=15 (r_wide; r_n1 & r_n3 narrowed into it!)
        //  2) h_tbl @ c0 mask=1  (r_status; kept because lane 4 status is extracted!)
        //  3) h_tbl @ base16 mask=15 align=16 (4 scalar loads coalesced into 1!)
        //  4) h_heap @ base16 mask=3 align=16 (2 direct heap_view_slot scalar loads coalesced!)
        //  5-6) h_const @ at_sel mask=1 AND h_const @ at_p4 mask=1 (Select handle NOT coalesced!)
        //  7-8) h_tbl @ cl0 mask=1 AND h_tbl @ cl1 mask=1 (separately clamped UMin NOT coalesced!)
        //  9-10) h_tbl @ c36 mask=1 AND h_tbl @ c32 mask=1 (reverse order NOT coalesced!)
        // 11-12) h_tbl @ c64 mask=1 AND h_tbl @ c68 mask=1 (distance > 24 NOT coalesced!)
        // 13) h_uav @ c0 mask=15 (uav_n_before narrowed into it!)
        // 14) h_uav @ c0 mask=1  (after store, NOT narrowed across store!)
        // `coalesce_raw_reads` (Vodka) also widens adjacent unconditional align=4 pairs
        // (`h_const` and `c64/c68`) at align=4 without promoting them to align=16.
        assert!(
            (12..=14).contains(&raw_loads.len()),
            "unexpected rawBufferLoad.i32 count: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_tbl && off == base16 && mk == 15 && al == 16),
            "4 adjacent SLOT_TABLES scalar loads must coalesce to mask=15, align=16: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_heap && off == base16 && mk == 3 && al == 16),
            "2 adjacent direct heap_view_slot scalar loads must coalesce to mask=3, align=16: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().filter(|&&(h, _, _, al)| h == h_const && al > 4).count() == 0,
            "Select-wrapped heap handle must NOT be promoted past align=4: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, off, _, _)| h == h_tbl && (off == cl0 || off == cl1)).count(),
            2,
            "separately clamped UMin offsets must NOT coalesce: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().filter(|&&(h, off, _, al)| h == h_tbl && (off == c64 || off == c68) && al > 4).count() == 0,
            "loads separated by > 24 body instructions must NOT be promoted past align=4: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, ..)| h == h_uav).count(),
            2,
            "UAV load before store narrows, load after store stays separate: {raw_loads:?}"
        );
        m.write();
    }

    #[test]
    fn p4_3_select_i1_absorption_and_learn_common_conjunct() {
        // 1. learn(Op::Select) common-conjunct & common-disjunct (FACTS | DEAD only, no FOLD).
        let mut k1 = kit();
        let (z0, z1, z2, z3) = (k1.m.i32(0), k1.m.i32(1), k1.m.i32(2), k1.m.i32(3));
        let (bt, bf) = (k1.m.bool(true), k1.m.bool(false));
        let r0 = k1.m.call(k1.b, k1.reads, vec![z0, z0]);
        let r1 = k1.m.call(k1.b, k1.reads, vec![z0, z1]);
        let r2 = k1.m.call(k1.b, k1.reads, vec![z0, z2]);
        let r3 = k1.m.call(k1.b, k1.reads, vec![z0, z3]);
        let a = k1.m.cmp(k1.b, pred::NE, r0, z0);
        let b = k1.m.cmp(k1.b, pred::NE, r1, z0);
        let c = k1.m.cmp(k1.b, pred::NE, r2, z0);
        let d = k1.m.cmp(k1.b, pred::NE, r3, z0);

        // 1a: select(c, a, and(a, b)) -> holds=true learns a=true (not b/c); holds=false learns nothing.
        let ab_and = k1.m.bin(k1.b, Bin::And, a, b);
        let sel_cc1 = k1.m.select(k1.b, c, a, ab_and);
        let b1_t = k1.m.new_block();
        let b1_f = k1.m.new_block();
        k1.m.terminate(k1.b, Term::CondBr(sel_cc1, b1_t, b1_f));

        let t1_a = k1.m.select(b1_t, a, z1, z0);
        let t1_b = k1.m.select(b1_t, b, z1, z0);
        let t1_c = k1.m.select(b1_t, c, z1, z0);
        k1.m.call(b1_t, k1.writes, vec![t1_a, t1_b]);
        k1.m.call(b1_t, k1.writes, vec![t1_c, z0]);
        k1.m.terminate(b1_t, Term::Ret);

        // 1b: inside b1_f (where a is NOT learned), test select(c, and(a, d), and(b, a)).
        let f1_a = k1.m.select(b1_f, a, z1, z0);
        k1.m.call(b1_f, k1.writes, vec![f1_a, z0]);
        let ad_and = k1.m.bin(b1_f, Bin::And, a, d);
        let ba_and = k1.m.bin(b1_f, Bin::And, b, a);
        let sel_cc2 = k1.m.select(b1_f, c, ad_and, ba_and);
        let b2_t = k1.m.new_block();
        let b2_f = k1.m.new_block();
        k1.m.terminate(b1_f, Term::CondBr(sel_cc2, b2_t, b2_f));

        let t2_a = k1.m.select(b2_t, a, z1, z0);
        let t2_d = k1.m.select(b2_t, d, z1, z0);
        k1.m.call(b2_t, k1.writes, vec![t2_a, t2_d]);
        k1.m.terminate(b2_t, Term::Ret);

        // 1c: inside b2_f, test common disjunct select(c, a, or(a, b)) -> holds=false learns a=false.
        let ab_or = k1.m.bin(b2_f, Bin::Or, a, b);
        let sel_cd1 = k1.m.select(b2_f, c, a, ab_or);
        let b3_t = k1.m.new_block();
        let b3_f = k1.m.new_block();
        k1.m.terminate(b2_f, Term::CondBr(sel_cd1, b3_t, b3_f));

        let t3_a = k1.m.select(b3_t, a, z1, z0);
        k1.m.call(b3_t, k1.writes, vec![t3_a, z0]);
        // 1d: inside b3_t (where a is NOT learned), test select(c, or(d, a), or(a, b)).
        let da_or = k1.m.bin(b3_t, Bin::Or, d, a);
        let sel_cd2 = k1.m.select(b3_t, c, da_or, ab_or);
        let b4_t = k1.m.new_block();
        let b4_f = k1.m.new_block();
        k1.m.terminate(b3_t, Term::CondBr(sel_cd2, b4_t, b4_f));

        k1.m.call(b4_t, k1.writes, vec![z1, z0]);
        k1.m.terminate(b4_t, Term::Ret);

        let f4_a = k1.m.select(b4_f, a, z1, z0);
        let f4_d = k1.m.select(b4_f, d, z1, z0);
        k1.m.call(b4_f, k1.writes, vec![f4_a, f4_d]);
        k1.m.terminate(b4_f, Term::Ret);

        let f3_a = k1.m.select(b3_f, a, z1, z0);
        let f3_b = k1.m.select(b3_f, b, z1, z0);
        k1.m.call(b3_f, k1.writes, vec![f3_a, f3_b]);
        k1.m.terminate(b3_f, Term::Ret);

        k1.m.optimise(FACTS | DEAD);
        let sel_cond = |m: &Module, v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(sel_cond(&k1.m, t1_a), bt, "select(c, a, a&b)==true must learn a=true");
        assert_eq!(sel_cond(&k1.m, t1_b), b, "select(c, a, a&b)==true must not learn b");
        assert_eq!(sel_cond(&k1.m, t1_c), c, "select(c, a, a&b)==true must not learn c");
        assert_eq!(sel_cond(&k1.m, f1_a), a, "select(c, a, a&b)==false must not learn a");
        assert_eq!(sel_cond(&k1.m, t2_a), bt, "select(c, a&d, b&a)==true must learn a=true");
        assert_eq!(sel_cond(&k1.m, t2_d), d, "select(c, a&d, b&a)==true must not learn d");
        assert_eq!(sel_cond(&k1.m, t3_a), a, "select(c, a, a|b)==true must not learn a");
        assert_eq!(sel_cond(&k1.m, f3_a), bf, "select(c, a, a|b)==false must learn a=false");
        assert_eq!(sel_cond(&k1.m, f3_b), b, "select(c, a, a|b)==false must not learn b");
        assert_eq!(sel_cond(&k1.m, f4_a), bf, "select(c, d|a, a|b)==false must learn a=false");
        assert_eq!(sel_cond(&k1.m, f4_d), d, "select(c, d|a, a|b)==false must not learn d");
        k1.m.write();

        // 2. Zero-alloc simplify() select i1 rules (FOLD | DEAD, zero new inst allocations).
        let mut k2 = kit();
        let i1t = k2.m.int(1);
        let (q0, q1, q2, q3) = (k2.m.i32(0), k2.m.i32(1), k2.m.i32(2), k2.m.i32(3));
        let (qt, qu) = (k2.m.bool(true), k2.m.undef(i1t));
        let v0 = k2.m.call(k2.b, k2.reads, vec![q0, q0]);
        let v1 = k2.m.call(k2.b, k2.reads, vec![q0, q1]);
        let v2 = k2.m.call(k2.b, k2.reads, vec![q0, q2]);
        let v3 = k2.m.call(k2.b, k2.reads, vec![q0, q3]);
        let sc = k2.m.cmp(k2.b, pred::NE, v0, q0);
        let sa = k2.m.cmp(k2.b, pred::NE, v1, q0);
        let sb = k2.m.cmp(k2.b, pred::NE, v2, q0);
        let sx = k2.m.cmp(k2.b, pred::NE, v3, q0);
        let not_sc = k2.m.bin(k2.b, Bin::Xor, sc, qt);

        let and_cx = k2.m.bin(k2.b, Bin::And, sc, sx);
        let or_cx = k2.m.bin(k2.b, Bin::Or, sc, sx);
        let and_a_notc = k2.m.bin(k2.b, Bin::And, sa, not_sc);
        let or_a_c = k2.m.bin(k2.b, Bin::Or, sa, sc);
        let and_a_c = k2.m.bin(k2.b, Bin::And, sa, sc);

        let s_ccf = k2.m.select(k2.b, sc, sc, sb);
        let s_ctc = k2.m.select(k2.b, sc, sa, sc);
        let s_and_f = k2.m.select(k2.b, sc, sa, and_cx);
        let s_or_t = k2.m.select(k2.b, sc, or_cx, sb);
        let s_peel_t = k2.m.select(k2.b, sc, and_cx, sb);
        let s_peel_f = k2.m.select(k2.b, sc, sa, or_cx);
        let s_id_notc = k2.m.select(k2.b, sc, sa, and_a_notc);
        let s_id_orc = k2.m.select(k2.b, sc, sa, or_a_c);
        let s_id_andc = k2.m.select(k2.b, sc, and_a_c, sa);
        let s_undef_f = k2.m.select(k2.b, sc, sc, qu);
        let s_undef_t = k2.m.select(k2.b, sc, qu, and_cx);

        // Keep `and_a_notc` multi-use so `simplify()` (not `factor_select_i1`) collapses `s_id_notc`.
        let p_multi_notc = k2.m.select(k2.b, and_a_notc, q1, q0);
        let p_id_notc = k2.m.select(k2.b, s_id_notc, q1, q0);
        let p_id_orc = k2.m.select(k2.b, s_id_orc, q1, q0);
        let p_id_andc = k2.m.select(k2.b, s_id_andc, q1, q0);
        for v in [
            s_ccf,
            s_ctc,
            s_and_f,
            s_or_t,
            s_peel_t,
            s_peel_f,
            s_undef_f,
            s_undef_t,
        ] {
            let w = k2.m.select(k2.b, v, q1, q0);
            k2.m.call(k2.b, k2.writes, vec![w, q0]);
        }
        k2.m.call(k2.b, k2.writes, vec![p_multi_notc, p_id_notc]);
        k2.m.call(k2.b, k2.writes, vec![p_id_orc, p_id_andc]);
        k2.m.terminate(k2.b, Term::Ret);

        let insts_before = k2.m.insts.len();
        k2.m.optimise(FOLD | DEAD);
        assert_eq!(k2.m.insts.len(), insts_before, "simplify() must allocate zero instructions");

        fn op_of<'a>(m: &'a Module, v: V) -> &'a Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &m.insts[id as usize].op
        }
        assert!(matches!(op_of(&k2.m, s_ccf), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(op_of(&k2.m, s_ctc), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_and_f), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_or_t), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(
            op_of(&k2.m, s_peel_t),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sx && *ff == sb
        ));
        assert!(matches!(
            op_of(&k2.m, s_peel_f),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sa && *ff == sx
        ));
        assert_eq!(sel_cond(&k2.m, p_id_notc), sa, "select(c, a, a & !c) must collapse to a");
        assert_eq!(sel_cond(&k2.m, p_id_orc), sa, "select(c, a, a | c) must collapse to a");
        assert_eq!(sel_cond(&k2.m, p_id_andc), sa, "select(c, a & c, a) must collapse to a");
        assert!(
            matches!(op_of(&k2.m, s_undef_f), Op::Select(_, _, ff) if *ff == qu),
            "select(c, c, undef) must not rewrite to or"
        );
        assert!(
            matches!(op_of(&k2.m, s_undef_t), Op::Select(_, tt, _) if *tt == qu),
            "select(c, undef, and(c, x)) must not rewrite to and"
        );
        k2.m.write();

        // 3. factor_select_i1() single-use in-place rewrite + multi-use & dominance guards.
        let mut k3 = kit();
        let (p0, p1, p2, p3) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(2), k3.m.i32(3));
        let m0 = k3.m.call(k3.b, k3.reads, vec![p0, p0]);
        let m1 = k3.m.call(k3.b, k3.reads, vec![p0, p1]);
        let m2 = k3.m.call(k3.b, k3.reads, vec![p0, p2]);
        let m3 = k3.m.call(k3.b, k3.reads, vec![p0, p3]);
        let fa = k3.m.cmp(k3.b, pred::NE, m0, p0);
        let fb = k3.m.cmp(k3.b, pred::NE, m1, p0);
        let fc_early = k3.m.cmp(k3.b, pred::NE, m2, p0);

        // 3a. Single-use `and(a, b)` with dominating `c_early`: rewrites in place to `and(a, or(c, b))`.
        let u_and = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_and = k3.m.select(k3.b, fc_early, fa, u_and);

        // 3b. Multi-use `and(a, b)`: MUST NOT rewrite!
        let u_multi = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_multi = k3.m.select(k3.b, fc_early, fa, u_multi);

        // 3c. Single-use `and(a, b)` where `c_late` is defined AFTER `u_late`: MUST NOT rewrite!
        let u_late = k3.m.bin(k3.b, Bin::And, fa, fb);
        let fc_late = k3.m.cmp(k3.b, pred::NE, m3, p0);
        let sel_late = k3.m.select(k3.b, fc_late, fa, u_late);

        let w_u_multi = k3.m.select(k3.b, u_multi, p1, p0);
        let w_sel_multi = k3.m.select(k3.b, sel_multi, p1, p0);
        let w_sel_late = k3.m.select(k3.b, sel_late, p1, p0);
        k3.m.call(k3.b, k3.writes, vec![w_u_multi, w_sel_multi]);
        k3.m.call(k3.b, k3.writes, vec![w_sel_late, p0]);

        let bf_t = k3.m.new_block();
        let bf_f = k3.m.new_block();
        let bf2_t = k3.m.new_block();
        let bf2_f = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(sel_and, bf_t, bf_f));

        let check_a_t = k3.m.select(bf_t, fa, p1, p0);
        k3.m.call(bf_t, k3.writes, vec![check_a_t, p0]);
        k3.m.terminate(bf_t, Term::Ret);

        // 3d. Dual single-use `or(a, b)` with cross-block dominating `c_early`: rewrites to `or(a, and(c, b))`.
        let u_or = k3.m.bin(bf_f, Bin::Or, fa, fb);
        let sel_or = k3.m.select(bf_f, fc_early, u_or, fa);
        k3.m.terminate(bf_f, Term::CondBr(sel_or, bf2_t, bf2_f));

        k3.m.call(bf2_t, k3.writes, vec![p1, p0]);
        k3.m.terminate(bf2_t, Term::Ret);

        let check_a_f = k3.m.select(bf2_f, fa, p1, p2);
        k3.m.call(bf2_f, k3.writes, vec![check_a_f, p0]);
        k3.m.terminate(bf2_f, Term::Ret);

        let k3_insts_before = k3.m.insts.len();
        k3.m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(k3.m.insts.len(), k3_insts_before, "factor_select_i1 must allocate zero instructions");

        assert!(matches!(op_of(&k3.m, u_and), Op::Bin(Bin::Or, x, y) if *x == fc_early && *y == fb));
        assert!(matches!(op_of(&k3.m, sel_and), Op::Bin(Bin::And, x, y) if *x == fa && *y == u_and));
        assert_eq!(stores(&k3.m, bf_t), [[p1, p0]], "factored And unlocks learn(a=true)");

        assert!(matches!(op_of(&k3.m, u_or), Op::Bin(Bin::And, x, y) if *x == fc_early && *y == fb));
        assert!(matches!(op_of(&k3.m, sel_or), Op::Bin(Bin::Or, x, y) if *x == fa && *y == u_or));
        assert_eq!(stores(&k3.m, bf2_f), [[p2, p0]], "factored Or unlocks learn(a=false)");

        assert!(
            matches!(op_of(&k3.m, u_multi), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "multi-use and(a, b) must NOT be mutated in place"
        );
        assert!(
            matches!(op_of(&k3.m, sel_multi), Op::Select(cc, tt, ff) if *cc == fc_early && *tt == fa && *ff == u_multi),
            "select of multi-use and(a, b) must remain Select"
        );
        assert!(
            matches!(op_of(&k3.m, u_late), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "u_late must NOT be mutated when c_late does not dominate it"
        );
        assert!(
            matches!(op_of(&k3.m, sel_late), Op::Select(cc, tt, ff) if *cc == fc_late && *tt == fa && *ff == u_late),
            "select with non-dominating c_late must remain Select"
        );
        k3.m.write();
    }

    /// The legacy-multiply selects keep their compares for finite factors of unknown
    /// sign with every `LARP_HOST_FLOAT` bit: `select(b == 0, 0, a * b)` and
    /// `select(a == 0 || b == 0, 0, a * b)` give +0 for `a = -3, b = 0`, the plain
    /// product -0.
    #[test]
    fn legacy_mul_selects_of_signed_finite_factors_stay() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));
        for bits in [0, 2, 7] {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (z0, z1) = (k.m.i32(0), k.m.i32(1));
            let a_i = k.m.call(k.b, k.reads, vec![z0, z0]);
            let b_i = k.m.call(k.b, k.reads, vec![z0, z1]);
            // Finite (|x| <= 2^31) and of either sign.
            let a = k.m.cast(k.b, Cast::SiToFp, a_i, f32t);
            let b = k.m.cast(k.b, Cast::SiToFp, b_i, f32t);
            let f0 = k.m.f32(0.0f32.to_bits());
            let m_half = k.m.bin(k.b, Bin::Mul, a, b);
            let b_zero = k.m.cmp(k.b, pred::OEQ, b, f0);
            let half = k.m.select(k.b, b_zero, f0, m_half);
            let m_full = k.m.bin(k.b, Bin::Mul, a, b);
            let a_zero = k.m.cmp(k.b, pred::OEQ, a, f0);
            let b_zero2 = k.m.cmp(k.b, pred::OEQ, b, f0);
            let either = k.m.bin(k.b, Bin::Or, a_zero, b_zero2);
            let full = k.m.select(k.b, either, f0, m_full);
            let out0 = k.m.cast(k.b, Cast::Bitcast, half, i32t);
            let out1 = k.m.cast(k.b, Cast::Bitcast, full, i32t);
            k.m.call(k.b, k.writes, vec![out0, out1]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            let body = &k.m.blocks[k.b].body;
            let count = |f: fn(&Op) -> bool| body.iter().filter(|&&id| f(&k.m.insts[id as usize].op)).count();
            // (the two products and the zero compares of `b` may merge; each select stays)
            assert_eq!(count(|op| matches!(op, Op::Select(..))), 2, "bits={bits}: both selects must stay");
            assert!(count(|op| matches!(op, Op::Cmp(..))) >= 2, "bits={bits}: compares of a and b must stay");
            k.m.write();
        }
    }

    #[test]
    fn p3c3a_rsqrt_fmax_samplecmp_finiteness_and_post_fold_legacy_mul() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));

        // 1. Extended known_u32_max (Phi, Ubfe, Shl+LShr) & f32 finiteness/nonzero bounds.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k4, k6, k10, k24, k25, k255) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(6),
            k.m.i32(10),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(255),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        let ter_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        k.m.ptr(ter_i32_ty);
        let ter_i32 = k.m.function("dx.op.tertiary.i32", ter_i32_ty, Some(Attr::ReadNone), false);
        let op51 = k.m.i32(51);
        let ubfe6 = k.m.call(k.b, ter_i32, vec![op51, k6, k4, x]);
        let ubfe0 = k.m.call(k.b, ter_i32, vec![op51, k0, k4, x]);
        let shl24 = k.m.bin(k.b, Bin::Shl, x, k24);
        let shl_lshr = k.m.bin(k.b, Bin::LShr, shl24, k24);
        assert_eq!(k.m.known_u32_max(ubfe6, 12), 63);
        assert_eq!(k.m.known_u32_max(ubfe0, 12), 0);
        assert_eq!(k.m.known_u32_max(shl_lshr, 12), 255);

        // Acyclic vs cyclic integer PHI in known_u32_max.
        let b_a = k.m.new_block();
        let b_b = k.m.new_block();
        let b_j = k.m.new_block();
        let b_lp = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_a, b_b));
        k.m.terminate(b_a, Term::Br(b_j));
        k.m.terminate(b_b, Term::Br(b_j));
        let iphi_acyc = k.m.phi(b_j, i32t);
        k.m.set_phi(iphi_acyc, vec![(k10, b_a), (k25, b_b)]);
        k.m.terminate(b_j, Term::Br(b_lp));
        let iphi_cyc = k.m.phi(b_lp, i32t);
        let iphi_next = k.m.bin(b_lp, Bin::Add, iphi_cyc, k1);
        k.m.set_phi(iphi_cyc, vec![(k0, b_j), (iphi_next, b_lp)]);
        k.m.terminate(b_lp, Term::Ret);
        assert_eq!(k.m.known_u32_max(iphi_acyc, 12), 25);
        assert_eq!(k.m.known_u32_max(iphi_cyc, 12), u32::MAX);

        // Float bounds: Rsqrt, FDiv, Sqrt, Exp, Log, Dot3, SampleCmp, UiToFp tightening.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 = k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let dot3_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        k.m.ptr(dot3_ty);
        let dot3_fn = k.m.function("dx.op.dot3.f32", dot3_ty, Some(Attr::ReadNone), false);
        let res_ret_f32 = k.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let scmp_ty = k.m.func_ty(res_ret_f32, vec![i32t, f32t]);
        k.m.ptr(scmp_ty);
        let scmp_fn =
            k.m.function("dx.op.sampleCmpLevelZero.f32", scmp_ty, Some(Attr::ReadOnly), false);

        let f0 = k.m.f32(0.0f32.to_bits());
        let feps = k.m.f32(1e-6f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f10 = k.m.f32(10.0f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, x, f32t);
        let f_unk2 = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let (op7, op21, op23, op24, op25, op35, op36, op55, op65) = (
            k.m.i32(7),
            k.m.i32(21),
            k.m.i32(23),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(35),
            k.m.i32(36),
            k.m.i32(55),
            k.m.i32(65),
        );

        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_fmax_eps = k.m.call(k.b, bin_f32, vec![op35, f_unk, feps]);
        let f_fmax_zero = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
        let f_clamp_pos = k.m.call(k.b, bin_f32, vec![op36, f_fmax_eps, f1]);
        let f_rsqrt_ok = k.m.call(k.b, unary_f32, vec![op25, f_fmax_eps]);
        let f_rsqrt_bad = k.m.call(k.b, unary_f32, vec![op25, f_fmax_zero]);
        let f_div_ok = k.m.bin(k.b, Bin::SDiv, f_sat, f_fmax_eps);
        let f_sqrt_ok = k.m.call(k.b, unary_f32, vec![op24, f_clamp_pos]);
        let f_sqrt_bad = k.m.call(k.b, unary_f32, vec![op24, f_unk]);
        let f_fmin10 = k.m.call(k.b, bin_f32, vec![op36, f_unk, f10]);
        let f_exp_ok = k.m.call(k.b, unary_f32, vec![op21, f_fmin10]);
        let f_exp_bad = k.m.call(k.b, unary_f32, vec![op21, f_unk]);
        let f_log_ok = k.m.call(k.b, unary_f32, vec![op23, f_clamp_pos]);
        let f_dot3 = k.m.call(k.b, dot3_fn, vec![op55, f_sat, f_sat, f_sat, f1, f1, f1]);
        let scmp_ret = k.m.call(k.b, scmp_fn, vec![op65, f_unk]);
        let f_scmp = k.m.extract(k.b, scmp_ret, 0);
        let f_one_plus_sat = k.m.bin(k.b, Bin::Add, f1, f_sat);
        let u8_v = k.m.bin(k.b, Bin::And, x, k255);
        let f_ui_tight = k.m.cast(k.b, Cast::UiToFp, u8_v, f32t);

        assert!(k.m.is_provably_finite_f32(f_rsqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_rsqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_div_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_sqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_exp_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_exp_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_log_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_dot3, 6));
        assert!(k.m.is_provably_finite_f32(f_scmp, 6));
        assert_eq!(k.m.max_abs_f32(f_ui_tight, 4, &mut Vec::new()), Some(255.0));
        assert!(k.m.is_provably_nonzero_finite_f32(f_clamp_pos));
        assert!(k.m.is_provably_nonzero_finite_f32(f_one_plus_sat));
        assert!(
            !k.m.is_provably_nonzero_finite_f32(f_fmax_eps),
            "unbounded FMax(x, eps) can be +Inf and must not be nonzero-finite"
        );

        // 2. Post-fold legacy_mul cleanup in opt.rs simplify():
        let build_legacy_mul_case = |bits: u32| -> (Module, usize, usize) {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k2 = kit();
            let (i32t, f32t) = (k2.m.int(32), k2.m.float());
            let (z0, z1) = (k2.m.i32(0), k2.m.i32(1));
            let a_i = k2.m.call(k2.b, k2.reads, vec![z0, z0]);
            let b_i = k2.m.call(k2.b, k2.reads, vec![z0, z1]);
            let fa = k2.m.cast(k2.b, Cast::Bitcast, a_i, f32t);
            let fb = k2.m.cast(k2.b, Cast::Bitcast, b_i, f32t);

            let unary_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t]);
            k2.m.ptr(unary_f32_ty);
            let unary_f32 =
                k2.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
            let bin_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t, f32t]);
            k2.m.ptr(bin_f32_ty);
            let bin_f32 =
                k2.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
            let res_ret_f32 =
                k2.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let scmp_ty = k2.m.func_ty(res_ret_f32, vec![i32t, f32t]);
            k2.m.ptr(scmp_ty);
            let scmp_fn = k2.m.function(
                "dx.op.sampleCmpLevelZero.f32",
                scmp_ty,
                Some(Attr::ReadOnly),
                false,
            );

            let f0 = k2.m.f32(0.0f32.to_bits());
            let feps = k2.m.f32(1e-6f32.to_bits());
            let f1 = k2.m.f32(1.0f32.to_bits());
            let (op25, op35, op36, op65) =
                (k2.m.i32(25), k2.m.i32(35), k2.m.i32(36), k2.m.i32(65));

            // Half-finite legacy_mul with provably nonzero-finite factor `clamp(fa, 1e-6, 1.0)`:
            let cl_lo = k2.m.call(k2.b, bin_f32, vec![op35, fa, feps]);
            let cl = k2.m.call(k2.b, bin_f32, vec![op36, cl_lo, f1]);
            let m_half = k2.m.bin(k2.b, Bin::Mul, cl, fb);
            let c_half = k2.m.cmp(k2.b, pred::OEQ, cl, f0);
            let sel_half = k2.m.select(k2.b, c_half, f0, m_half);

            // Full legacy_mul with `rsqrt(FMax(fa, 1e-6))` * `sampleCmp`: both finite!
            let rsq = k2.m.call(k2.b, unary_f32, vec![op25, cl_lo]);
            let scmp_r = k2.m.call(k2.b, scmp_fn, vec![op65, fb]);
            let scmp = k2.m.extract(k2.b, scmp_r, 0);
            let m_full = k2.m.bin(k2.b, Bin::Mul, rsq, scmp);
            let c_a = k2.m.cmp(k2.b, pred::OEQ, rsq, f0);
            let c_b = k2.m.cmp(k2.b, pred::OEQ, scmp, f0);
            let c_or = k2.m.bin(k2.b, Bin::Or, c_a, c_b);
            let sel_full = k2.m.select(k2.b, c_or, f0, m_full);

            let out0 = k2.m.cast(k2.b, Cast::Bitcast, sel_half, i32t);
            let out1 = k2.m.cast(k2.b, Cast::Bitcast, sel_full, i32t);
            k2.m.call(k2.b, k2.writes, vec![out0, out1]);
            k2.m.terminate(k2.b, Term::Ret);
            k2.m.optimise(ALL);
            let selects = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Select(..)))
                .count();
            let cmps = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Cmp(..)))
                .count();
            k2.m.write();
            (k2.m, selects, cmps)
        };

        // At bits=0: half-finite nonzero-finite folds unconditionally (0 selects for it),
        // while finite*finite (rsqrt * sampleCmp) keeps its 1 select + 2 cmps.
        let (_, sel0, cmp0) = build_legacy_mul_case(0);
        assert_eq!(sel0, 1, "at bits=0, nonzero-finite half-finite folds, finite*finite stays guarded");
        assert_eq!(cmp0, 2);

        // At bits=2 the same: finite factors of unknown sign keep both compares, as
        // `-3 * 0` would be -0 where the select gives +0.
        let (_, sel2, cmp2) = build_legacy_mul_case(2);
        assert_eq!(sel2, 1, "at bits=2, finite*finite of unknown sign must stay guarded");
        assert_eq!(cmp2, 2);
        let _ = f_unk2;
    }

    #[test]
    fn safe_fmad_and_exact_float_opts_run_without_fast_fp() {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        let b = s.entry;
        let ty = s.t.f32;
        let i8t = s.m.int(8);
        let ptr = s.m.global("args", ty, 3);
        let a = s.m.load(b, ptr);
        let x = s.m.load(b, ptr);
        let y = s.m.load(b, ptr);
        let c = s.m.load(b, ptr);

        // Strict SV_Position output (sigId 0): must NOT contract.
        let pos_mul = s.m.bin(b, Bin::Mul, a, x);
        let pos_add = s.m.bin(b, Bin::Add, pos_mul, c);

        // Non-strict Add(Mul), Sub(Mul, c), Sub(a, Mul): ALL must contract to FMad without fast_fp.
        let m1 = s.m.bin(b, Bin::Mul, x, y);
        let fma_add = s.m.bin(b, Bin::Add, m1, c);

        let m2 = s.m.bin(b, Bin::Mul, a, y);
        let fma_sub_l = s.m.bin(b, Bin::Sub, m2, c);

        let m3 = s.m.bin(b, Bin::Mul, c, y);
        let fma_sub_r = s.m.bin(b, Bin::Sub, a, m3);

        // Exact power-of-2 div -> mul; non-power-of-2 div stays SDiv.
        let k4 = s.m.f32(4.0f32.to_bits());
        let k3 = s.m.f32(3.0f32.to_bits());
        let div_pow2 = s.m.bin(b, Bin::SDiv, x, k4);
        let div_three = s.m.bin(b, Bin::SDiv, x, k3);

        // Exact Saturate / FAbs folds + float CSE commutativity.
        let zero = s.m.f32(0);
        let neg_zero = s.m.f32(0x8000_0000);
        let neg_x = s.m.bin(b, Bin::Sub, neg_zero, x);
        let abs_neg = s.op(b, "unary.f32", Attr::ReadNone, ty, 6, &[neg_x]);
        let mx0 = s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[x, zero]);
        let sat_mx = s.op(b, "unary.f32", Attr::ReadNone, ty, 7, &[mx0]);
        let comm1 = s.m.bin(b, Bin::Mul, a, c);
        let comm2 = s.m.bin(b, Bin::Mul, c, a);

        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let c0 = s.m.int_const(i8t, 0);
        let c1 = s.m.int_const(i8t, 1);
        let c2 = s.m.int_const(i8t, 2);
        let c3 = s.m.int_const(i8t, 3);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[k0, k0, c0, pos_add]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[k1, k0, c0, fma_add]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[k1, k0, c1, fma_sub_l]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[k1, k0, c2, fma_sub_r]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[k1, k0, c3, div_pow2]);
        s.m.store(b, ptr, div_three);
        s.m.store(b, ptr, abs_neg);
        s.m.store(b, ptr, sat_mx);
        s.m.store(b, ptr, comm1);
        s.m.store(b, ptr, comm2);
        s.m.terminate(b, Term::Ret);

        // AMD default: fast_fp = false, allow_fmad_contract = true!
        s.m.set_fast_fp(false);
        s.m.set_strict_outputs(vec![0]);
        s.m.set_allow_fmad_contract(true);
        s.m.optimise(FOLD | DEAD | REUSE);

        let is_fmad = |v: V| -> bool {
            matches!(
                s.m.call_args(v, "dx.op.tertiary.f32"),
                Some([op, _, _, _]) if s.m.int_value(*op) == Some(46)
            )
        };
        let V::Inst(pa) = pos_add else { unreachable!() };
        assert!(matches!(s.m.insts[pa as usize].op, Op::Bin(Bin::Add, ..)), "SV_Position must stay unfused");
        assert!(is_fmad(fma_add), "Add(Mul) must contract to FMad without fast_fp");
        assert!(is_fmad(fma_sub_l), "Sub(Mul, c) must contract to FMad without fast_fp");
        assert!(is_fmad(fma_sub_r), "Sub(a, Mul) must contract to FMad without fast_fp");

        let V::Inst(dp2) = div_pow2 else { unreachable!() };
        assert!(matches!(s.m.insts[dp2 as usize].op, Op::Bin(Bin::Mul, _, _)), "x / 4.0 must fold to x * 0.25");
        let V::Inst(d3) = div_three else { unreachable!() };
        assert!(matches!(s.m.insts[d3 as usize].op, Op::Bin(Bin::SDiv, _, _)), "x / 3.0 must stay exact SDiv without fast_fp");

        assert_eq!(s.m.unary_float_arg(abs_neg, 6), Some(x), "FAbs(-x) -> FAbs(x)");
        assert_eq!(s.m.unary_float_arg(sat_mx, 7), Some(x), "Saturate(FMax(x, 0)) -> Saturate(x)");

        // Commutative float CSE: comm1 and comm2 must store the exact same value.
        let stored: Vec<V> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match s.m.insts[id as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        let n = stored.len();
        assert_eq!(stored[n - 2], stored[n - 1], "a * c and c * a must CSE");

        // Bitcode writes cleanly without fast-math flags.
        let _bc = s.m.write();
    }

    #[test]
    fn safe_fmad_half_and_cross_block_contract_without_fast_fp() {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        let b0 = s.entry;
        let b1 = s.m.new_block();
        let b2 = s.m.new_block();
        let hty = s.m.half();
        let fty = s.t.f32;
        let ity = s.t.i32;
        let ptr_h = s.m.global("hbuf", hty, 3);
        let ptr_f = s.m.global("fbuf", fty, 3);
        let ptr_i = s.m.global("ibuf", ity, 3);
        let ha = s.m.load(b0, ptr_h);
        let hb = s.m.load(b0, ptr_h);
        let hc = s.m.load(b0, ptr_h);
        let fa = s.m.load(b0, ptr_f);
        let fb = s.m.load(b0, ptr_f);
        let fc = s.m.load(b0, ptr_f);
        let iv = s.m.load(b0, ptr_i);
        let k0 = s.m.i32(0);
        let cond = s.m.cmp(b0, pred::NE, iv, k0);

        // Cross-block single-use fmul in b0, consumed by fadd in b1.
        let h_mul_xb = s.m.bin(b0, Bin::Mul, ha, hb);
        let f_mul_xb = s.m.bin(b0, Bin::Mul, fa, fb);
        s.m.terminate(b0, Term::CondBr(cond, b1, b2));

        let h_fma_xb = s.m.bin(b1, Bin::Add, h_mul_xb, hc);
        let f_fma_xb = s.m.bin(b1, Bin::Add, f_mul_xb, fc);
        let h_mul_sub = s.m.bin(b1, Bin::Mul, ha, hc);
        let h_sub = s.m.bin(b1, Bin::Sub, hb, h_mul_sub);
        let h_four = s.m.f16(0x4400); // 4.0h
        let h_div_pow2 = s.m.bin(b1, Bin::SDiv, ha, h_four);
        let h_neg_zero = s.m.f16(0x8000);
        let h_neg = s.m.bin(b1, Bin::Sub, h_neg_zero, ha);
        let h_abs_neg = s.op(b1, "unary.f16", Attr::ReadNone, hty, 6, &[h_neg]);
        let h_zero = s.m.f16(0x0000);
        let h_mx0 = s.op(b1, "binary.f16", Attr::ReadNone, hty, 35, &[ha, h_zero]);
        let h_sat_mx = s.op(b1, "unary.f16", Attr::ReadNone, hty, 7, &[h_mx0]);
        s.m.store(b1, ptr_h, h_fma_xb);
        s.m.store(b1, ptr_h, h_sub);
        s.m.store(b1, ptr_h, h_div_pow2);
        s.m.store(b1, ptr_h, h_abs_neg);
        s.m.store(b1, ptr_h, h_sat_mx);
        s.m.store(b1, ptr_f, f_fma_xb);
        s.m.terminate(b1, Term::Br(b2));
        s.m.terminate(b2, Term::Ret);

        s.m.set_fast_fp(false);
        s.m.set_allow_fmad_contract(true);
        s.m.optimise(FOLD | DEAD | REUSE);

        let is_fmad_f16 = |v: V| -> bool {
            matches!(
                s.m.call_args(v, "dx.op.tertiary.f16"),
                Some([op, _, _, _]) if s.m.int_value(*op) == Some(46)
            )
        };
        let is_fmad_f32 = |v: V| -> bool {
            matches!(
                s.m.call_args(v, "dx.op.tertiary.f32"),
                Some([op, _, _, _]) if s.m.int_value(*op) == Some(46)
            )
        };
        assert!(is_fmad_f16(h_fma_xb), "cross-block f16 Add(Mul) must contract to dx.op.tertiary.f16");
        assert!(is_fmad_f32(f_fma_xb), "cross-block f32 Add(Mul) must contract to dx.op.tertiary.f32");
        assert!(is_fmad_f16(h_sub), "f16 Sub(b, Mul) must contract to dx.op.tertiary.f16");
        let V::Inst(hd) = h_div_pow2 else { unreachable!() };
        assert!(matches!(s.m.insts[hd as usize].op, Op::Bin(Bin::Mul, _, _)), "half / 4.0h must fold to half * 0.25h");
        assert_eq!(s.m.unary_half_arg(h_abs_neg, 6), Some(ha), "f16 FAbs(-x) -> FAbs(x)");
        assert_eq!(s.m.unary_half_arg(h_sat_mx, 7), Some(ha), "f16 Saturate(FMax(x, 0)) -> Saturate(x)");

        let _bc = s.m.write();
    }

    #[test]
    fn exact_saturate_and_med3_collapse_without_fast_fp() {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        let b = s.entry;
        let fty = s.t.f32;
        let hty = s.m.half();
        let ptr_f = s.m.global("fbuf", fty, 3);
        let ptr_h = s.m.global("hbuf", hty, 3);
        let x = s.m.load(b, ptr_f);
        let hx = s.m.load(b, ptr_h);

        let f0 = s.m.f32(0.0f32.to_bits());
        let f1 = s.m.f32(1.0f32.to_bits());
        let f2 = s.m.f32(2.0f32.to_bits());
        let f5 = s.m.f32(5.0f32.to_bits());
        // FMin(FMax(x, 0.0), 1.0) -> Saturate(x)
        let f_mx0 = s.op(b, "binary.f32", Attr::ReadNone, fty, 35, &[x, f0]);
        let f_sat = s.op(b, "binary.f32", Attr::ReadNone, fty, 36, &[f_mx0, f1]);
        // v_med3_f32(x, 2.0, 5.0) = FMax(FMin(x, 2.0), FMin(FMax(x, 2.0), 5.0)) -> FMin(FMax(x, 2.0), 5.0)
        let m_lo = s.op(b, "binary.f32", Attr::ReadNone, fty, 36, &[x, f2]);
        let m_hi1 = s.op(b, "binary.f32", Attr::ReadNone, fty, 35, &[x, f2]);
        let m_hi2 = s.op(b, "binary.f32", Attr::ReadNone, fty, 36, &[m_hi1, f5]);
        let m_med3 = s.op(b, "binary.f32", Attr::ReadNone, fty, 35, &[m_lo, m_hi2]);
        // f16 FMin(FMax(hx, 0.0h), 1.0h) -> Saturate.f16(hx)
        let h0 = s.m.f16(0x0000);
        let h1 = s.m.f16(0x3c00);
        let h_mx0 = s.op(b, "binary.f16", Attr::ReadNone, hty, 35, &[hx, h0]);
        let h_sat = s.op(b, "binary.f16", Attr::ReadNone, hty, 36, &[h_mx0, h1]);

        s.m.store(b, ptr_f, f_sat);
        s.m.store(b, ptr_f, m_med3);
        s.m.store(b, ptr_h, h_sat);
        s.m.terminate(b, Term::Ret);

        s.m.set_fast_fp(false);
        s.m.set_allow_fmad_contract(true);
        s.m.optimise(FOLD | DEAD | REUSE);

        assert_eq!(s.m.unary_float_arg(f_sat, 7), Some(x), "FMin(FMax(x, 0), 1) must fold to Saturate(x)");
        assert_eq!(s.m.unary_half_arg(h_sat, 7), Some(hx), "f16 FMin(FMax(hx, 0h), 1h) must fold to Saturate.f16(hx)");
        let stored_f: Vec<V> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match s.m.insts[id as usize].op {
                Op::Store(p, v) if p == ptr_f => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stored_f[1], m_hi2, "v_med3_f32(x, 2.0, 5.0) must collapse to FMin(FMax(x, 2.0), 5.0)");
        let _bc = s.m.write();
    }

    #[test]
    fn rdna_legacy_mul_interval_prover_handles_pow_nonzero_and_onesided_soundly() {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        let b = s.entry;
        let fty = s.t.f32;
        let ptr = s.m.global("buf", fty, 3);
        let unk1 = s.m.load(b, ptr);
        let unk2 = s.m.load(b, ptr);
        let f0 = s.m.f32(0.0f32.to_bits());
        let f2 = s.m.f32(2.0f32.to_bits());
        let sat = s.op(b, "unary.f32", Attr::ReadNone, fty, 7, &[unk1]);
        // pow(sat, 2.0) = exp2(2.0 * log2(sat)) -> finite [0, 1]
        let lg = s.op(b, "unary.f32", Attr::ReadNone, fty, 23, &[sat]);
        let scaled = s.m.bin(b, Bin::Mul, f2, lg);
        let pw = s.op(b, "unary.f32", Attr::ReadNone, fty, 21, &[scaled]);

        // Case 1: nonzero constant * unknown -> plain fmul (guard eliminated)
        let m1 = s.m.bin(b, Bin::Mul, f2, unk2);
        let c1a = s.m.cmp(b, pred::OEQ, f2, f0);
        let c1b = s.m.cmp(b, pred::OEQ, unk2, f0);
        let c1 = s.m.bin(b, Bin::Or, c1a, c1b);
        let sel1 = s.m.select(b, c1, f0, m1);

        // Case 2: pow(sat, 2.0) * sat -> both finite -> plain fmul
        let m2 = s.m.bin(b, Bin::Mul, pw, sat);
        let c2a = s.m.cmp(b, pred::OEQ, pw, f0);
        let c2b = s.m.cmp(b, pred::OEQ, sat, f0);
        let c2 = s.m.bin(b, Bin::Or, c2a, c2b);
        let sel2 = s.m.select(b, c2, f0, m2);

        // Case 3: sat (finite, may be 0) * unk2 (unknown) -> narrowed to 1-cmp `sat == 0`
        let m3 = s.m.bin(b, Bin::Mul, sat, unk2);
        let c3a = s.m.cmp(b, pred::OEQ, sat, f0);
        let c3b = s.m.cmp(b, pred::OEQ, unk2, f0);
        let c3 = s.m.bin(b, Bin::Or, c3a, c3b);
        let sel3 = s.m.select(b, c3, f0, m3);

        s.m.store(b, ptr, sel1);
        s.m.store(b, ptr, sel2);
        s.m.store(b, ptr, sel3);
        s.m.terminate(b, Term::Ret);

        s.m.set_rdna_legacy_mul(true);
        s.m.optimise(FOLD | DEAD | REUSE);

        let stored: Vec<V> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match s.m.insts[id as usize].op {
                Op::Store(p, v) if p == ptr => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stored[0], m1, "nonzero * unknown must collapse to plain fmul");
        assert_eq!(stored[1], m2, "pow(sat, 2) * sat must collapse to plain fmul");
        // Case 3 must stay a Select guarded ONLY by `sat == 0` (no Or!; CSE may alias c3a to c2b).
        let V::Inst(s3_idx) = stored[2] else { panic!("case 3 must remain guarded Select") };
        let Op::Select(V::Inst(c3_idx), _, f3) = s.m.insts[s3_idx as usize].op else { panic!("expected Select") };
        assert_eq!(f3, m3);
        assert!(
            matches!(s.m.insts[c3_idx as usize].op, Op::Cmp(pred::OEQ, a, b) if (a == sat && b == f0) || (a == f0 && b == sat)),
            "one-sided finite must narrow to 1-cmp `sat == 0.0`, got {:?}",
            s.m.insts[c3_idx as usize].op
        );
    }

    /// `select(a == 0 || b == 0, 0, a * b)`.
    fn guarded_mul(s: &mut crate::emit::shader::Shader, b: usize, x: V, y: V) -> V {
        let zero = s.m.f32(0);
        let product = s.m.bin(b, Bin::Mul, x, y);
        let (zx, zy) = (s.m.cmp(b, pred::OEQ, x, zero), s.m.cmp(b, pred::OEQ, y, zero));
        let c = s.m.bin(b, Bin::Or, zx, zy);
        s.m.select(b, c, zero, product)
    }

    fn count_ops(m: &Module, b: usize, f: impl Fn(&Op) -> bool) -> usize {
        m.blocks[b].body.iter().filter(|&&i| f(&m.insts[i as usize].op)).count()
    }

    /// A shader with `n` unknown floats loaded in its entry block.
    fn with_unknowns(n: usize) -> (crate::emit::shader::Shader, usize, V, Vec<V>) {
        let mut s = crate::emit::shader::Shader::new(false);
        let (b, f32t) = (s.entry, s.t.f32);
        let ptr = s.m.global("out", f32t, 3);
        let xs = (0..n)
            .map(|k| {
                // One each: reads of one place are one value.
                let from = s.m.global(&format!("in{k}"), f32t, 3);
                s.m.load(b, from)
            })
            .collect();
        (s, b, ptr, xs)
    }

    #[test]
    fn a_run_of_legacy_muls_keeps_its_guards_behind_one_nan_branch() {
        let (mut s, b, ptr, x) = with_unknowns(8);
        let mut sum = guarded_mul(&mut s, b, x[0], x[1]);
        for k in 1..4 {
            let p = guarded_mul(&mut s, b, x[2 * k], x[2 * k + 1]);
            sum = s.m.bin(b, Bin::Add, sum, p);
        }
        s.m.store(b, ptr, sum);
        s.m.terminate(b, Term::Ret);
        s.m.set_rdna_legacy_mul(true);
        s.m.set_allow_fmad_contract(true);
        s.m.optimise(ALL);

        let Some(Term::CondBr(V::Inst(c), slow, cont)) = s.m.blocks[b].term else {
            panic!("no branch: {:?}", s.m.blocks[b].term)
        };
        // Every product reaches the sum, so the sum is all there is to ask about.
        assert!(matches!(s.m.insts[c as usize].op, Op::Cmp(pred::UNO, a, z) if a == sum && z == sum));
        let is_select = |op: &Op| matches!(op, Op::Select(..));
        let is_eq = |op: &Op| matches!(op, Op::Cmp(pred::OEQ, ..));
        assert_eq!(count_ops(&s.m, b, is_select), 0);
        assert_eq!(count_ops(&s.m, b, is_eq), 0, "the guards must leave the fast side");
        assert_eq!(count_ops(&s.m, slow, is_select), 4);
        assert_eq!(count_ops(&s.m, slow, is_eq), 8);
        assert_eq!(s.m.precise.as_ref().unwrap().1.len(), 4);
        // Only the sum is read after the run.
        let [join] = s.m.blocks[cont].phis[..] else { panic!("one join") };
        assert!(matches!(&s.m.insts[join as usize].op, Op::Phi(v) if v[0] == (sum, b) && v[1].1 == slow));
        assert!(s.m.blocks[cont].body.iter().any(
            |&i| matches!(s.m.insts[i as usize].op, Op::Store(_, v) if v == V::Inst(join))
        ));
        let _ = s.m.write();
    }

    #[test]
    fn a_nan_is_asked_about_before_max_saturate_select_or_compare_swallow_it() {
        let (mut s, b, ptr, x) = with_unknowns(8);
        let f32t = s.t.f32;
        let p: Vec<V> = (0..4).map(|k| guarded_mul(&mut s, b, x[2 * k], x[2 * k + 1])).collect();
        let zero = s.m.f32(0);
        let max = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[p[0], zero]);
        let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[p[1]]);
        let less = s.m.cmp(b, pred::OLT, p[2], x[0]);
        let sel = s.m.select(b, less, x[1], x[2]);
        let mut sum = s.m.bin(b, Bin::Add, max, sat);
        sum = s.m.bin(b, Bin::Add, sum, sel);
        let last = s.m.bin(b, Bin::Add, sum, p[3]);
        s.m.store(b, ptr, last);
        s.m.terminate(b, Term::Ret);
        s.m.set_rdna_legacy_mul(true);
        s.m.optimise(ALL);

        assert!(matches!(s.m.blocks[b].term, Some(Term::CondBr(..))));
        let mut asked: HashSet<V> = HashSet::new();
        for &i in &s.m.blocks[b].body {
            if let Op::Cmp(pred::UNO, a, z) = s.m.insts[i as usize].op {
                asked.extend([a, z]);
            }
        }
        // The first three are swallowed; the fourth reaches the last sum.
        assert_eq!(asked, HashSet::from([p[0], p[1], p[2], last]));
        let _ = s.m.write();
    }

    #[test]
    fn legacy_muls_stay_guarded_where_a_split_is_unsound_or_does_not_pay() {
        let is_split = |s: &crate::emit::shader::Shader| {
            s.m.precise.is_some() || s.m.blocks.iter().any(|b| matches!(b.term, Some(Term::CondBr(..))))
        };
        // (products, a store that reads each at once, pass on, fast math, straight from rsqrt)
        for (n, stored, on, fast, rsqrt, want) in [
            (4, false, true, false, false, true),
            (3, false, true, false, false, false),
            (4, true, true, false, false, false),
            (4, false, false, false, false, false),
            (4, false, true, true, false, false),
            (4, false, true, false, true, false),
        ] {
            let (mut s, b, ptr, x) = with_unknowns(2 * n);
            let f32t = s.t.f32;
            let mut sum = s.m.f32(0x3F80_0000);
            for k in 0..n {
                let f = if rsqrt {
                    s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[x[2 * k]])
                } else {
                    x[2 * k]
                };
                let p = guarded_mul(&mut s, b, f, x[2 * k + 1]);
                if stored {
                    s.m.store(b, ptr, p);
                } else {
                    sum = s.m.bin(b, Bin::Add, sum, p);
                }
            }
            s.m.store(b, ptr, sum);
            s.m.terminate(b, Term::Ret);
            s.m.set_rdna_legacy_mul(on);
            s.m.set_fast_fp(fast);
            s.m.optimise(ALL);
            assert_eq!(is_split(&s), want, "{n} products, stored {stored}, on {on}, fast {fast}, rsqrt {rsqrt}");
            let _ = s.m.write();
        }
    }

    /// Two runs in a loop's one block: the second reads the first's join, the
    /// back edge and its phis come from the last block of the chain.
    #[test]
    fn runs_in_a_loop_read_each_other_through_their_joins() {
        let (mut s, b, ptr, x) = with_unknowns(4);
        let f32t = s.t.f32;
        let (body, exit) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(b, Term::Br(body));
        let acc = s.m.phi(body, f32t);
        let mut v = acc;
        for k in 0..4 {
            v = guarded_mul(&mut s, body, v, x[k]);
        }
        let first = v;
        // Ends the run: a store cannot be computed twice.
        s.m.store(body, ptr, first);
        for k in 0..4 {
            v = guarded_mul(&mut s, body, v, x[k]);
        }
        let limit = s.m.f32(0x4120_0000);
        let again = s.m.cmp(body, pred::OLT, v, limit);
        s.m.terminate(body, Term::CondBr(again, body, exit));
        s.m.set_phi(acc, vec![(x[0], b), (v, body)]);
        s.m.terminate(exit, Term::Ret);
        s.m.set_rdna_legacy_mul(true);
        s.m.optimise(ALL);

        assert_eq!(s.m.precise.as_ref().unwrap().1.len(), 8);
        let Some(Term::CondBr(_, slow1, mid)) = s.m.blocks[body].term else { panic!() };
        let Some(Term::CondBr(_, slow2, last)) = s.m.blocks[mid].term else { panic!() };
        assert!(matches!(s.m.blocks[last].term, Some(Term::CondBr(_, to, _)) if to == body));
        let [join1] = s.m.blocks[mid].phis[..] else { panic!("one join") };
        // Neither side of the second run reads a side of the first.
        let firsts: HashSet<u32> = s.m.blocks[body].body.iter().chain(&s.m.blocks[slow1].body).copied().collect();
        for side in [mid, slow2, last] {
            for &i in &s.m.blocks[side].body {
                for_each_operand(&s.m.insts[i as usize].op, |v| {
                    assert!(!matches!(v, V::Inst(x) if firsts.contains(&x)), "{i} reads {v:?}");
                });
            }
        }
        assert!(s.m.blocks[mid].body.iter().any(
            |&i| matches!(s.m.insts[i as usize].op, Op::Store(_, v) if v == V::Inst(join1))
        ));
        let V::Inst(acc) = acc else { panic!() };
        let Op::Phi(incoming) = &s.m.insts[acc as usize].op else { panic!() };
        assert!(incoming.iter().any(|&(v, from)| from == last
            && matches!(v, V::Inst(p) if s.m.blocks[last].phis.contains(&p))));
        let _ = s.m.write();
    }

    /// `|x| + 1`, never zero but maybe infinite: only the other factor's compare stays.
    #[test]
    fn a_nonzero_maybe_infinite_factor_asks_only_about_the_other() {
        let (mut s, b, ptr, x) = with_unknowns(2);
        let f32t = s.t.f32;
        let one = s.m.f32(0x3F80_0000);
        let big = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[x[0], one]);
        let p = guarded_mul(&mut s, b, big, x[1]);
        s.m.store(b, ptr, p);
        s.m.terminate(b, Term::Ret);
        s.m.set_rdna_legacy_mul(true);
        s.m.optimise(ALL);
        let V::Inst(i) = p else { panic!() };
        let m = s.m.guarded_legacy_mul(i).expect("`Inf * 0` still needs its guard");
        assert_eq!(m.only, Some(x[1]));
    }

    #[test]
    fn sink_past_loops_ignores_dead_calls_after_drop_unused_functions() {
        let (mut s, entry, ptr, x) = with_unknowns(2);
        let f32t = s.t.f32;
        let i32t = s.t.i32;
        // Dead call to an extra intrinsic so `drop_dead()` drops its function
        // declaration and leaves a stale out-of-bounds func index in `insts`.
        let _dead = s.op(entry, "unary.f32", Attr::ReadNone, f32t, 6, &[x[0]]);
        let sunk_val = s.m.bin(entry, Bin::Add, x[0], x[1]);
        let loop_bb = s.m.new_block();
        let exit = s.m.new_block();
        s.m.terminate(entry, Term::Br(loop_bb));
        let idx = s.m.phi(loop_bb, i32t);
        let one = s.m.i32(1);
        let next = s.m.bin(loop_bb, Bin::Add, idx, one);
        let lim = s.m.i32(8);
        let again = s.m.cmp(loop_bb, pred::ULT, next, lim);
        s.m.terminate(loop_bb, Term::CondBr(again, loop_bb, exit));
        let zero = s.m.i32(0);
        s.m.set_phi(idx, vec![(zero, entry), (next, loop_bb)]);
        s.m.store(exit, ptr, sunk_val);
        s.m.terminate(exit, Term::Ret);

        s.m.drop_dead();
        assert!(s.m.sink_past_loops(), "pure pre-loop add should sink to exit");
        let V::Inst(sunk_id) = sunk_val else { panic!() };
        assert!(!s.m.blocks[entry].body.contains(&sunk_id));
        assert!(s.m.blocks[exit].body.contains(&sunk_id));
    }
}

/// The passes for `1cd9bc63`, `fd465200` and `6318f669`: uniform loop counters over
/// a divergent header, loads out of a loop, regions dead under a uniform flag, the
/// outer loop as threads, and the NaN split's seldom infinite factors.
#[cfg(test)]
mod uniform_and_expansion_tests {
    use super::super::Rmw;
    use super::*;

    fn module() -> (Module, usize) {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b)
    }

    fn ask(m: &mut Module, b: usize, name: &str, attr: Attr, code: u32, args: &[V]) -> V {
        let i32t = m.int(32);
        m.emit_dx_op(b, name, attr, i32t, code, args)
    }

    /// The flat thread index: a value that differs between lanes.
    fn thread(m: &mut Module, b: usize) -> V {
        ask(m, b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, 96, &[])
    }

    fn group(m: &mut Module, b: usize) -> V {
        let k = m.i32(0);
        ask(m, b, "groupId.i32", Attr::ReadNone, 94, &[k])
    }

    fn put(m: &mut Module, b: usize, at: V, v: V) {
        let void = m.void();
        m.emit_dx_op(b, "bufferStore.i32", Attr::NoUnwind, void, 69, &[at, v]);
    }

    fn count(m: &Module, name: &str) -> usize {
        let reached = m.reached();
        (0..m.blocks.len())
            .filter(|&b| reached[b])
            .flat_map(|b| &m.blocks[b].body)
            .filter(|&&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with(name))
            })
            .count()
    }

    // ---- E: a uniform counter over a header that branches per lane ----

    /// A loop over a uniform counter whose header asks a divergent question. Both
    /// answers meet at the latch, or one of them leaves the loop (`leaves`).
    fn light_loop(leaves: bool) -> (Module, V) {
        let (mut m, entry) = module();
        let (i1t, i32t) = (m.int(1), m.int(32));
        let (k0, k1) = (m.i32(0), m.i32(1));
        let tid = thread(&mut m, entry);
        let start = ask(&mut m, entry, "waveActiveOp.i32", Attr::NoUnwind, 119, &[k0]);
        let limit = ask(&mut m, entry, "waveActiveOp.i32", Attr::NoUnwind, 119, &[k1]);
        let (head, arm, latch, exit) = (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(entry, Term::Br(head));

        let counter = m.phi(head, i32t);
        let first = ask(&mut m, head, "waveReadLaneFirst.i32", Attr::NoUnwind, 118, &[counter]);
        let helper = m.emit_dx_op(head, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let index = m.select(head, helper, counter, first);
        let bit = m.bin(head, Bin::LShr, tid, index);
        let mine = m.bin(head, Bin::And, bit, k1);
        let skip = m.cmp(head, pred::EQ, mine, k0);
        m.terminate(head, Term::CondBr(skip, if leaves { exit } else { latch }, arm));
        put(&mut m, arm, index, tid);
        m.terminate(arm, Term::Br(latch));
        let next = m.bin(latch, Bin::Add, index, k1);
        let more = m.cmp(latch, pred::IULT, next, limit);
        m.terminate(latch, Term::CondBr(more, head, exit));
        m.set_phi(counter, vec![(start, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);
        (m, counter)
    }

    #[test]
    fn a_uniform_counter_survives_a_divergent_branch_in_its_loop_header() {
        let (mut m, counter) = light_loop(false);
        let V::Inst(i) = counter else { panic!() };
        assert!(m.wave_uniform_set()[i as usize]);
        m.optimise(ALL);
        assert_eq!(count(&m, "dx.op.waveReadLaneFirst"), 0);
        assert_eq!(count(&m, "dx.op.isHelperLane"), 0);
        let _ = m.write();
    }

    #[test]
    fn a_counter_is_divergent_where_an_arm_of_the_header_leaves_the_loop() {
        let (mut m, counter) = light_loop(true);
        let V::Inst(i) = counter else { panic!() };
        assert!(!m.wave_uniform_set()[i as usize]);
        m.optimise(ALL);
        assert_eq!(count(&m, "dx.op.waveReadLaneFirst"), 1);
        let _ = m.write();
    }

    /// As the light loops come from the lowering: a loop over the words of a mask
    /// around a loop over a word's bits, whose header asks for the lane's bit. The
    /// exits and the back edges have blocks of their own.
    #[test]
    fn uniform_counters_of_nested_loops_survive_exits_behind_the_meeting_block() {
        let (mut m, entry) = module();
        let i32t = m.int(32);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let tid = thread(&mut m, entry);
        let first = ask(&mut m, entry, "waveActiveOp.i32", Attr::NoUnwind, 119, &[k0]);
        let limit = ask(&mut m, entry, "waveActiveOp.i32", Attr::NoUnwind, 119, &[k1]);
        let [words, bits, light, met, bits_back, bits_out, words_end, words_back, words_out] =
            std::array::from_fn(|_| m.new_block());
        m.terminate(entry, Term::Br(words));
        let word = m.phi(words, i32t);
        let any = ask(&mut m, words, "waveActiveBit.i32", Attr::NoUnwind, 120, &[tid]);
        m.terminate(words, Term::Br(bits));
        let left = m.phi(bits, i32t);
        let bit = m.bin(bits, Bin::And, left, tid);
        let mine = m.cmp(bits, pred::NE, bit, k0);
        m.terminate(bits, Term::CondBr(mine, light, met));
        put(&mut m, light, word, left);
        m.terminate(light, Term::Br(met));
        let less = m.bin(met, Bin::Sub, left, k1);
        let rest = m.bin(met, Bin::And, left, less);
        let done = m.cmp(met, pred::EQ, rest, k0);
        m.terminate(met, Term::CondBr(done, bits_out, bits_back));
        m.terminate(bits_back, Term::Br(bits));
        m.terminate(bits_out, Term::Br(words_end));
        m.set_phi(left, vec![(any, words), (rest, bits_back)]);
        let next = m.bin(words_end, Bin::Add, word, k1);
        let last = m.cmp(words_end, pred::IUGE, next, limit);
        m.terminate(words_end, Term::CondBr(last, words_out, words_back));
        m.terminate(words_back, Term::Br(words));
        m.terminate(words_out, Term::Ret);
        m.set_phi(word, vec![(first, entry), (next, words_back)]);

        let uni = m.wave_uniformity();
        for (v, b) in [(word, light), (left, light), (rest, words_end), (next, words_out)] {
            assert!(uni.at(&m, v, b), "{v:?}");
        }
        assert!(!uni.at(&m, bit, bits));
        assert_eq!(uni.apart, [false, false]);
    }

    /// A waterfall: the lanes of a round agree on its value, but each leaves with the
    /// value of its own last round.
    #[test]
    fn a_value_uniform_in_each_round_is_not_uniform_behind_a_loop_left_apart() {
        let (mut m, entry) = module();
        let k0 = m.i32(0);
        let tid = thread(&mut m, entry);
        let g = group(&mut m, entry);
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(entry, Term::Br(head));
        let first = ask(&mut m, head, "waveReadLaneFirst.i32", Attr::NoUnwind, 118, &[tid]);
        let again = ask(&mut m, head, "waveReadLaneFirst.i32", Attr::NoUnwind, 118, &[first]);
        put(&mut m, head, k0, again);
        let steady = m.bin(head, Bin::Shl, g, k0);
        let mine = m.cmp(head, pred::EQ, first, tid);
        m.terminate(head, Term::CondBr(mine, exit, head));
        let behind = ask(&mut m, exit, "waveReadLaneFirst.i32", Attr::NoUnwind, 118, &[first]);
        put(&mut m, exit, k0, behind);
        m.terminate(exit, Term::Ret);

        let uni = m.wave_uniformity();
        assert_eq!(uni.apart, [true]);
        assert!(uni.at(&m, first, head) && !uni.at(&m, first, exit));
        assert!(uni.at(&m, steady, exit));
        // The read inside goes, the read behind the loop stays.
        assert!(m.fold_uniform_wave_reads());
        m.drop_dead();
        assert_eq!(count(&m, "dx.op.waveReadLaneFirst"), 2);
        let V::Inst(behind) = behind else { panic!() };
        assert!(m.blocks[exit].body.contains(&behind));
    }

    #[test]
    fn uniformity_ignores_instructions_with_stale_function_numbers() {
        let (mut m, entry) = module();
        let tid = thread(&mut m, entry);
        let gone = ask(&mut m, entry, "waveReadLaneFirst.i32", Attr::NoUnwind, 118, &[tid]);
        let k1 = m.i32(1);
        let on = m.cmp(entry, pred::EQ, tid, k1);
        let _dead = m.select(entry, on, tid, gone);
        put(&mut m, entry, k1, tid);
        m.terminate(entry, Term::Ret);
        m.drop_dead();
        let V::Inst(gone) = gone else { panic!() };
        // As after a drop that leaves fewer functions than the old number.
        if let Op::Call(f, _) = &mut m.insts[gone as usize].op {
            *f = 1000;
        }
        assert!(m.wave_uniform_set().iter().all(|&u| !u));
        assert!(!m.fold_uniform_wave_reads());
        assert!(!m.skip_regions_dead_under_flag());
        assert!(!m.expand_outer_loop(64));
    }

    // ---- B: the hoisting limit ----

    /// The entry block loads `before` dwords, a loop over all lanes `within`.
    fn loads(before: u32, within: u32) -> (Module, usize, usize) {
        let (mut m, entry) = module();
        let (i8t, i32t) = (m.int(8), m.int(32));
        let handle = m.named_struct("dx.types.Handle", vec![i32t]);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let (k0, k1, k4, k11) = (m.i32(0), m.i32(1), m.i32(4), m.i32(11));
        let (srv, mask, no, undef) = (m.i8(0), m.i8(1), m.bool(false), m.undef(i32t));
        let props = m.aggregate(props_ty, &[k11, k0]);
        let bind = m.aggregate(bind_ty, &[k0, k0, k0, srv]);
        let h = m.emit_dx_op(entry, "createHandleFromBinding", Attr::ReadNone, handle, 217, &[bind, k0, no]);
        let h = m.emit_dx_op(entry, "annotateHandle", Attr::ReadNone, handle, 216, &[h, props]);
        let load = |m: &mut Module, b: usize, n: u32| {
            let at = m.i32(16 * n);
            let r = m.emit_dx_op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[h, at, undef, mask, k4]);
            m.extract(b, r, 0)
        };
        for n in 0..before {
            let v = load(&mut m, entry, n);
            put(&mut m, entry, k0, v);
        }
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(entry, Term::Br(head));
        let i = m.phi(head, i32t);
        for n in 0..within {
            let v = load(&mut m, head, before + n);
            // (shared memory: no write a load could see)
            let sum = m.global(&format!("sum{n}"), i32t, 3);
            m.atomic(head, Rmw::Add, sum, v);
        }
        let next = m.bin(head, Bin::Add, i, k1);
        let more = m.cmp(head, pred::IULT, next, k4);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(i, vec![(k0, entry), (next, head)]);
        m.terminate(exit, Term::Ret);
        (m, entry, head)
    }

    #[test]
    fn loads_already_before_a_loop_do_not_use_up_the_hoisting_limit() {
        let srv_loads =
            |m: &Module, b: usize| m.blocks[b].body.iter().filter(|&&i| m.raw_srv_load(i).is_some()).count();
        for (before, within, stay) in [(24, 1, 0), (40, 24, 0), (0, 30, 6), (24, 30, 6)] {
            let (mut m, entry, head) = loads(before, within);
            let mut moved = FxHashSet::default();
            assert!(m.hoist_loop_invariant(&mut moved));
            assert_eq!(srv_loads(&m, head), stay, "{before} before, {within} within");
            assert_eq!(srv_loads(&m, entry), (before + within) as usize - stay);
            // The limit is one for all rounds.
            m.hoist_loop_invariant(&mut moved);
            assert_eq!(srv_loads(&m, head), stay, "{before} before, {within} within, again");
            let _ = m.write();
        }
    }

    // ---- C: regions dead under a uniform flag ----

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Region {
        Dead,
        /// The flag differs between lanes.
        LaneFlag,
        /// The flag is uniform, but by a lane operation.
        WaveFlag,
        /// The result is read behind the flag's branch as well.
        AlsoRead,
        /// The region stores.
        Stores,
        /// The region has a second exit.
        Leaves,
        /// Too few instructions to matter.
        Small,
    }

    /// `x = c ? 3 : work(input)`, then `if (flag == read_on) store(x)`; with
    /// `enter`, the region is what `c` true leads to.
    fn region(kind: Region, enter: bool, read_on: bool) -> (Module, usize, V) {
        let (mut m, p) = module();
        let i32t = m.int(32);
        let (k0, k3, k77) = (m.i32(0), m.i32(3), m.i32(77));
        let input = thread(&mut m, p);
        let word = match kind {
            Region::LaneFlag => input,
            Region::WaveFlag => ask(&mut m, p, "waveActiveOp.i32", Attr::NoUnwind, 119, &[input]),
            _ => group(&mut m, p),
        };
        let flag = m.cmp(p, pred::NE, word, k0);
        let odd = m.bin(p, Bin::And, input, k3);
        let c = m.cmp(p, pred::EQ, odd, k0);
        let [e, e2, merge, reads, end] = std::array::from_fn(|_| m.new_block());
        m.terminate(p, if enter { Term::CondBr(c, e, merge) } else { Term::CondBr(c, merge, e) });
        let mut v = input;
        for n in 0..if kind == Region::Small { 2 } else { 20 } {
            let k = m.i32(n * 2 + 1);
            v = m.bin(e, if n % 2 == 0 { Bin::Mul } else { Bin::Add }, v, k);
        }
        if kind == Region::Stores {
            put(&mut m, e, k77, v);
        }
        let big = m.cmp(e, pred::IUGT, v, k77);
        m.terminate(e, if kind == Region::Leaves { Term::CondBr(big, e2, end) } else { Term::Br(e2) });
        let w = m.bin(e2, Bin::Xor, v, k77);
        m.terminate(e2, Term::Br(merge));
        let x = m.phi(merge, i32t);
        m.set_phi(x, vec![(k3, p), (w, e2)]);
        if kind == Region::AlsoRead {
            put(&mut m, merge, k0, x);
        }
        put(&mut m, merge, k3, odd);
        m.terminate(merge, if read_on { Term::CondBr(flag, reads, end) } else { Term::CondBr(flag, end, reads) });
        put(&mut m, reads, k77, x);
        m.terminate(reads, Term::Br(end));
        m.terminate(end, Term::Ret);
        (m, p, flag)
    }

    /// One lane of `m`: its stores, and how many instructions it ran.
    fn lane(m: &Module, tid: u32, group: u32) -> (Vec<[u32; 2]>, usize) {
        let mut group = Group::new(m, vec![tid], group);
        while !group.step(&[]) {}
        (group.stores, group.ran)
    }

    #[test]
    fn a_region_read_only_under_a_uniform_flag_is_skipped_without_it() {
        for (enter, read_on) in [(false, false), (false, true), (true, false), (true, true)] {
            let (before, ..) = region(Region::Dead, enter, read_on);
            let (mut m, p, flag) = region(Region::Dead, enter, read_on);
            assert!(m.skip_regions_dead_under_flag(), "enter {enter}, read on {read_on}");
            // `c | flag` or `c & flag`, with a negation where one is needed.
            let Some(Term::CondBr(c, ..)) = m.blocks[p].term else { panic!() };
            let Some(&Op::Bin(op, _, asked)) = m.op_of(c) else { panic!("{:?}", m.op_of(c)) };
            assert_eq!(op, if enter { Bin::And } else { Bin::Or });
            assert!(asked == flag || m.bool_not(asked) == Some(flag));
            for tid in 0..8 {
                for group in 0..2 {
                    let ((was, ran), (is, runs)) = (lane(&before, tid, group), lane(&m, tid, group));
                    assert_eq!(was, is, "enter {enter}, read on {read_on}, thread {tid}, group {group}");
                    let in_region = (tid & 3 == 0) == enter;
                    let read = (group != 0) == read_on;
                    assert_eq!(runs < ran, in_region && !read);
                }
            }
            let _ = m.write();
        }
    }

    #[test]
    fn a_region_stays_where_the_flag_diverges_or_its_work_is_seen() {
        for kind in [
            Region::LaneFlag,
            Region::WaveFlag,
            Region::AlsoRead,
            Region::Stores,
            Region::Leaves,
            Region::Small,
        ] {
            for read_on in [false, true] {
                let (mut m, p, _) = region(kind, false, read_on);
                let before = format!("{:?}", m.blocks[p].term);
                assert!(!m.skip_regions_dead_under_flag(), "{kind:?}");
                assert_eq!(format!("{:?}", m.blocks[p].term), before);
            }
        }
    }

    /// The region's result goes round a loop, and the flag it is read under is
    /// the next round's.
    #[test]
    fn a_region_stays_where_the_flag_is_a_later_rounds() {
        let (mut m, entry) = module();
        let i32t = m.int(32);
        let (k0, k1, k9) = (m.i32(0), m.i32(1), m.i32(9));
        let g = group(&mut m, entry);
        let tid = thread(&mut m, entry);
        let [head, body, reads, work, region, exit] = std::array::from_fn(|_| m.new_block());
        m.terminate(entry, Term::Br(head));
        let x = m.phi(head, i32t);
        let flag = m.cmp(head, pred::NE, g, k0);
        m.terminate(head, Term::CondBr(flag, reads, body));
        put(&mut m, reads, k1, x);
        m.terminate(reads, Term::Br(body));
        let again = m.cmp(body, pred::IULT, tid, k9);
        m.terminate(body, Term::CondBr(again, work, exit));
        let c = m.cmp(work, pred::EQ, tid, k1);
        m.terminate(work, Term::CondBr(c, head, region));
        let mut v = x;
        for n in 0..20 {
            let k = m.i32(n + 3);
            v = m.bin(region, Bin::Add, v, k);
        }
        m.terminate(region, Term::Br(head));
        m.set_phi(x, vec![(k0, entry), (k9, work), (v, region)]);
        m.terminate(exit, Term::Ret);
        assert!(!m.skip_regions_dead_under_flag());
    }

    // ---- A: the outer loop as threads ----

    /// The threads of one group: each runs until it waits (at a barrier, or on its
    /// way into a block named in `step`) and goes on when all do.
    struct Group<'a> {
        m: &'a Module,
        threads: Vec<Thread>,
        group: u32,
        shared: HashMap<u32, u32>,
        /// Per shared word, the accesses since the threads last met: by whom, and
        /// how (0 read, 1 written, 2 added to).
        since: HashMap<u32, Vec<(u32, u8)>>,
        stores: Vec<[u32; 2]>,
        ran: usize,
    }

    struct Thread {
        id: u32,
        vals: Vec<u32>,
        block: usize,
        from: usize,
        at: usize,
        done: bool,
    }

    impl<'a> Group<'a> {
        fn new(m: &'a Module, ids: Vec<u32>, group: u32) -> Self {
            let threads = ids
                .into_iter()
                .map(|id| Thread { id, vals: vec![0; m.insts.len()], block: 0, from: usize::MAX, at: 0, done: false })
                .collect();
            Group { m, threads, group, shared: HashMap::new(), since: HashMap::new(), stores: Vec::new(), ran: 0 }
        }

        /// Runs every thread to where it waits. Whether all have ended.
        fn step(&mut self, meet: &[usize]) -> bool {
            self.since.clear();
            let mut threads = std::mem::take(&mut self.threads);
            let ended = threads.iter_mut().filter_map(|t| self.run(t, meet).then_some(())).count();
            assert!(ended == 0 || ended == threads.len(), "a barrier only some threads reach");
            self.threads = threads;
            ended != 0
        }

        fn access(&mut self, word: u32, thread: u32, how: u8) {
            let seen = self.since.entry(word).or_default();
            // Reads do not race with reads, nor additions with additions.
            assert!(
                seen.iter().all(|&(other, was)| other == thread || was == how && how != 1),
                "word {word}: threads race"
            );
            seen.push((thread, how));
        }

        fn run(&mut self, t: &mut Thread, meet: &[usize]) -> bool {
            let m = self.m;
            loop {
                let get = |vals: &[u32], v: V| match v {
                    V::Inst(i) => vals[i as usize],
                    V::Const(_) => m.int_k(v).map_or(0, |k| k.1 as u32),
                    _ => 0,
                };
                if t.at == 0 {
                    let joined: Vec<(u32, u32)> = m.blocks[t.block]
                        .phis
                        .iter()
                        .map(|&p| {
                            let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!() };
                            (p, get(&t.vals, incoming.iter().find(|x| x.1 == t.from).unwrap().0))
                        })
                        .collect();
                    joined.into_iter().for_each(|(p, v)| t.vals[p as usize] = v);
                }
                while let Some(&i) = m.blocks[t.block].body.get(t.at) {
                    t.at += 1;
                    self.ran += 1;
                    let v = |x: V| get(&t.vals, x);
                    let r = match &m.insts[i as usize].op {
                        Op::Bin(op, a, b) => {
                            let (a, b) = (v(*a), v(*b));
                            match op {
                                Bin::Add => a.wrapping_add(b),
                                Bin::Mul => a.wrapping_mul(b),
                                Bin::Shl => a << b,
                                Bin::LShr => a >> b,
                                Bin::And => a & b,
                                Bin::Or => a | b,
                                Bin::Xor => a ^ b,
                                _ => panic!("{op:?}"),
                            }
                        }
                        Op::Cmp(p, a, b) => {
                            u32::from(integer_compare(*p, v(*a).into(), v(*b).into(), 32))
                        }
                        // An address is its index.
                        Op::Gep(_, _, at) => v(at[1]),
                        Op::Load(p) => {
                            let word = v(*p);
                            self.access(word, t.id, 0);
                            self.shared[&word]
                        }
                        Op::Store(p, x) => {
                            let (word, x) = (v(*p), v(*x));
                            self.access(word, t.id, 1);
                            self.shared.insert(word, x);
                            0
                        }
                        Op::AtomicRmw(Rmw::Add, p, x) => {
                            let (word, x) = (v(*p), v(*x));
                            self.access(word, t.id, 2);
                            let to = self.shared.get_mut(&word).expect("zeroed");
                            *to = to.wrapping_add(x);
                            0
                        }
                        Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                            "dx.op.flattenedThreadIdInGroup.i32" => t.id,
                            "dx.op.groupId.i32" => self.group,
                            "dx.op.bufferStore.i32" => {
                                self.stores.push([v(args[1]), v(args[2])]);
                                0
                            }
                            "dx.op.barrier" => {
                                assert_eq!(v(args[1]), 9, "a group wait with a shared-memory fence");
                                return false;
                            }
                            name => panic!("{name}"),
                        },
                        op => panic!("{op:?}"),
                    };
                    t.vals[i as usize] = r;
                }
                let to = match m.blocks[t.block].term.unwrap() {
                    Term::Ret => {
                        t.done = true;
                        return true;
                    }
                    Term::Br(to) => to,
                    Term::CondBr(c, yes, no) => {
                        if get(&t.vals, c) != 0 {
                            yes
                        } else {
                            no
                        }
                    }
                };
                // (into a loop's header from before it)
                let waits = meet.contains(&to) && t.block < to;
                (t.from, t.block, t.at) = (t.block, to, 0);
                if waits {
                    return false;
                }
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Tile {
        Whole,
        /// 7 rounds, 9 rounds, or as many as the group number says.
        Short,
        Long,
        Unknown,
        /// A sum goes round the loop.
        Carries,
        /// A value of the last round is read behind the loop.
        ReadBehind,
        /// The loop is also left from its header.
        Breaks,
        /// The old value of an addition is stored.
        UsesOld,
        LoopStores,
        LoopLoads,
        LoopMax,
        LoopWrites,
        /// Reads a view that is not known to be read-only.
        LoopReadsView,
        WaveOp,
        Barrier,
        ThreadPlace,
        ThreadTwice,
        EntryLoads,
        EntryWrites,
    }

    /// The histogram in small: 64 threads with 4 counters each walk 8 rows of 8
    /// columns, and 4 of them add the counters up. Its loop's header and exit.
    fn histogram(kind: Tile) -> (Module, [usize; 2]) {
        let (mut m, entry) = module();
        let i32t = m.int(32);
        let [k0, k1, k2, k3, k4, k7, k8, k16, k63] = [0, 1, 2, 3, 4, 7, 8, 16, 63].map(|k| m.i32(k));
        let (k11, k37, k256) = (m.i32(11), m.i32(37), m.i32(256));
        let words = m.array(2048, i32t);
        let lds = m.global("lds", words, 3);
        let g = group(&mut m, entry);
        let tid = thread(&mut m, entry);
        let base = m.bin(entry, Bin::Shl, tid, k2);
        for k in [k0, k1, k2, k3] {
            let at = m.bin(entry, Bin::Add, base, k);
            let p = m.element(entry, lds, at);
            m.store(entry, p, k0);
        }
        match kind {
            Tile::EntryLoads => {
                let p = m.element(entry, lds, base);
                let v = m.load(entry, p);
                put(&mut m, entry, k0, v);
            }
            Tile::EntryWrites => put(&mut m, entry, k0, tid),
            _ => {}
        }
        let (x, y) = (m.bin(entry, Bin::And, tid, k7), m.bin(entry, Bin::LShr, tid, k3));
        let tid = if kind == Tile::ThreadTwice { thread(&mut m, entry) } else { tid };
        let [head, middle, inner, add, inner_latch, latch, exit, sum, store, end] =
            std::array::from_fn(|_| m.new_block());
        m.terminate(entry, Term::Br(head));

        let row = m.phi(head, i32t);
        let carried = (kind == Tile::Carries).then(|| m.phi(head, i32t));
        let py = m.bin(head, Bin::Add, row, y);
        let a = m.bin(head, Bin::Mul, py, k37);
        let stop = m.cmp(head, pred::EQ, g, k3);
        m.terminate(head, if kind == Tile::Breaks { Term::CondBr(stop, end, middle) } else { Term::Br(middle) });
        if kind == Tile::Barrier {
            let void = m.void();
            let mode = m.i32(9);
            m.emit_dx_op(middle, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        }
        m.terminate(middle, Term::Br(inner));
        let col = m.phi(inner, i32t);
        let px = m.bin(inner, Bin::Add, col, x);
        let b = m.bin(inner, Bin::Mul, px, k11);
        let v = m.bin(inner, Bin::Xor, a, b);
        let masked = m.bin(inner, Bin::And, v, k16);
        let skip = m.cmp(inner, pred::NE, masked, k0);
        m.terminate(inner, Term::CondBr(skip, inner_latch, add));
        let bin = m.bin(add, Bin::And, v, k3);
        let at = m.bin(add, Bin::Add, base, bin);
        let p = m.element(add, lds, at);
        let old = m.atomic(add, if kind == Tile::LoopMax { Rmw::UMax } else { Rmw::Add }, p, v);
        let more = match kind {
            Tile::LoopLoads => Some(m.load(add, p)),
            Tile::LoopReadsView => Some(ask(&mut m, add, "bufferLoad.i32", Attr::ReadOnly, 68, &[k0, v])),
            Tile::WaveOp => Some(ask(&mut m, add, "waveActiveOp.i32", Attr::NoUnwind, 119, &[v])),
            Tile::ThreadPlace => Some(ask(&mut m, add, "threadId.i32", Attr::ReadNone, 93, &[k0])),
            _ => None,
        };
        if let Some(more) = more {
            m.atomic(add, Rmw::Add, p, more);
        }
        match kind {
            Tile::UsesOld => {
                m.atomic(add, Rmw::Add, p, old);
            }
            Tile::LoopStores => m.store(add, p, v),
            Tile::LoopWrites => put(&mut m, add, k0, v),
            _ => {}
        }
        m.terminate(add, Term::Br(inner_latch));
        let col_next = m.bin(inner_latch, Bin::Add, col, k8);
        let out = m.cmp(inner_latch, pred::IUGT, col_next, k63);
        m.terminate(inner_latch, Term::CondBr(out, latch, inner));
        m.set_phi(col, vec![(k0, middle), (col_next, inner_latch)]);
        let row_next = m.bin(latch, Bin::Add, row, k8);
        let last = match kind {
            Tile::Short => m.i32(55),
            Tile::Long => m.i32(71),
            Tile::Unknown => g,
            _ => k63,
        };
        let out = m.cmp(latch, pred::IUGT, row_next, last);
        m.terminate(latch, Term::CondBr(out, exit, head));
        m.set_phi(row, vec![(k0, entry), (row_next, latch)]);
        if let Some(carried) = carried {
            let next = m.bin(latch, Bin::Add, carried, k1);
            m.set_phi(carried, vec![(k0, entry), (next, latch)]);
        }

        if kind == Tile::ReadBehind {
            put(&mut m, exit, k0, a);
        }
        let few = m.cmp(exit, pred::IULT, tid, k4);
        m.terminate(exit, Term::CondBr(few, sum, end));
        let (at, total) = (m.phi(sum, i32t), m.phi(sum, i32t));
        let p = m.element(sum, lds, at);
        let v = m.load(sum, p);
        let total_next = m.bin(sum, Bin::Add, total, v);
        let at_next = m.bin(sum, Bin::Add, at, k4);
        let more = m.cmp(sum, pred::IULT, at_next, k256);
        m.terminate(sum, Term::CondBr(more, sum, store));
        m.set_phi(at, vec![(tid, exit), (at_next, sum)]);
        m.set_phi(total, vec![(k0, exit), (total_next, sum)]);
        put(&mut m, store, tid, total_next);
        m.terminate(store, Term::Br(end));
        m.terminate(end, Term::Ret);
        (m, [head, exit])
    }

    #[test]
    fn the_outer_loop_as_threads_sums_the_same_and_does_not_race() {
        let (before, meet) = histogram(Tile::Whole);
        // One wave of 64: its lanes meet before the loop and behind it.
        let mut was = Group::new(&before, (0..64).collect(), 0);
        while !was.step(&meet) {}
        was.stores.sort_unstable();
        assert_eq!(was.stores.len(), 4);
        assert!(was.stores.iter().any(|s| s[1] != 0));

        for swizzled in [false, true] {
            let (mut m, _) = histogram(Tile::Whole);
            assert!(m.expand_outer_loop(64));
            assert_eq!(m.expanded_threads(), Some(512));
            if swizzled {
                assert!(m.swizzle_histogram_lds_banks());
            }
            m.drop_dead();
            m.dedup_barriers();
            assert_eq!(count(&m, "dx.op.barrier"), 2);
            let mut is = Group::new(&m, (0..512).collect(), 0);
            let mut meetings = 0;
            while !is.step(&[]) {
                meetings += 1;
            }
            assert_eq!(meetings, 2);
            is.stores.sort_unstable();
            assert_eq!(was.stores, is.stores, "swizzled {swizzled}");
            // Every counter, not only the sums.
            assert_eq!(was.shared.len(), is.shared.len());
            for (&word, &v) in &was.shared {
                let at = if swizzled { word ^ (word >> 5 & 31) } else { word };
                assert_eq!(is.shared[&at], v, "counter {word}");
            }
            // Zeroed and added up once: by the first 64 threads.
            let is_store = |i: &&u32| matches!(m.insts[**i as usize].op, Op::Store(..));
            let Some(Term::CondBr(first, zero, ready)) = m.blocks[0].term else { panic!() };
            assert!(
                matches!(m.op_of(first), Some(&Op::Cmp(pred::IULT, _, k)) if m.int_k(k) == Some((32, 64)))
            );
            assert_eq!(m.blocks[0].body.iter().filter(is_store).count(), 0);
            assert_eq!(m.blocks[zero].body.iter().filter(is_store).count(), 4);
            assert_eq!(m.barrier_mode(m.blocks[ready].body[0]), Some(9));
            let _ = m.write();
        }
    }

    #[test]
    fn the_outer_loop_stays_unless_every_condition_holds() {
        for kind in [
            Tile::Short,
            Tile::Long,
            Tile::Unknown,
            Tile::Carries,
            Tile::ReadBehind,
            Tile::Breaks,
            Tile::UsesOld,
            Tile::LoopStores,
            Tile::LoopLoads,
            Tile::LoopMax,
            Tile::LoopWrites,
            Tile::LoopReadsView,
            Tile::WaveOp,
            Tile::Barrier,
            Tile::ThreadPlace,
            Tile::ThreadTwice,
            Tile::EntryLoads,
            Tile::EntryWrites,
        ] {
            let (mut m, _) = histogram(kind);
            let shape = |m: &Module| (m.insts.len(), format!("{:?}", m.blocks));
            let before = shape(&m);
            assert!(!m.expand_outer_loop(64), "{kind:?}");
            assert_eq!(m.expanded_threads(), None, "{kind:?}");
            assert_eq!(shape(&m), before, "{kind:?} is left as it was");
        }
    }

    // ---- D: the NaN split's seldom infinite factors ----

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Factor {
        /// `rsqrt` of a sum of squares, or of anything.
        Length,
        AnyRsqrt,
        /// `1 / x` of a uniform value, or of a lane's.
        UniformRcp,
        LaneRcp,
        Log,
    }

    #[test]
    fn normalises_and_uniform_quotients_split_and_a_logarithm_carries_the_nan() {
        for (factor, splits) in [
            (Factor::Length, true),
            (Factor::AnyRsqrt, false),
            (Factor::UniformRcp, true),
            (Factor::LaneRcp, false),
            (Factor::Log, false),
        ] {
            let mut s = crate::emit::shader::Shader::new(false);
            let (b, f32t) = (s.entry, s.t.f32);
            let out = s.m.global("out", f32t, 3);
            let x: Vec<V> = (0..5)
                .map(|k| {
                    let from = s.m.global(&format!("in{k}"), f32t, 3);
                    s.m.load(b, from)
                })
                .collect();
            let guarded = |s: &mut crate::emit::shader::Shader, x: V, y: V| {
                let zero = s.m.f32(0);
                let product = s.m.bin(b, Bin::Mul, x, y);
                let (zx, zy) = (s.m.cmp(b, pred::OEQ, x, zero), s.m.cmp(b, pred::OEQ, y, zero));
                let c = s.m.bin(b, Bin::Or, zx, zy);
                s.m.select(b, c, zero, product)
            };
            let one = s.m.f32(0x3F80_0000);
            let by = match factor {
                Factor::Length => {
                    let square = guarded(&mut s, x[0], x[0]);
                    assert!(s.m.is_sum_of_squares(square, 1));
                    let mut sum = s.m.bin(b, Bin::Mul, x[0], x[0]);
                    for &v in &x[1..4] {
                        let square = s.m.bin(b, Bin::Mul, v, v);
                        sum = s.m.bin(b, Bin::Add, sum, square);
                    }
                    let product = s.m.bin(b, Bin::Mul, x[0], x[1]);
                    let mixed = s.m.bin(b, Bin::Add, sum, product);
                    assert!(s.m.is_sum_of_squares(sum, 8) && !s.m.is_sum_of_squares(mixed, 8));
                    s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[sum])
                }
                Factor::AnyRsqrt => s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[x[4]]),
                Factor::UniformRcp => {
                    let g = group(&mut s.m, b);
                    let g = s.m.cast(b, Cast::Bitcast, g, f32t);
                    s.m.bin(b, Bin::SDiv, one, g)
                }
                Factor::LaneRcp => s.m.bin(b, Bin::SDiv, one, x[4]),
                Factor::Log => s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[x[4]]),
            };
            let mut sum = one;
            for &v in &x[..4] {
                let p = guarded(&mut s, by, v);
                sum = s.m.bin(b, Bin::Add, sum, p);
            }
            let last = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[sum]);
            s.m.store(b, out, last);
            s.m.terminate(b, Term::Ret);
            s.m.set_rdna_legacy_mul(true);
            s.m.optimise(ALL);
            let branch = s.m.blocks[b].term;
            assert_eq!(matches!(branch, Some(Term::CondBr(..))), splits, "{factor:?}");
            if let Some(Term::CondBr(_, slow, _)) = branch {
                // The sum's NaN reaches the logarithm, which is all there is to ask.
                let mut asked: HashSet<V> = HashSet::new();
                for &i in &s.m.blocks[b].body {
                    if let Op::Cmp(pred::UNO, a, z) = s.m.insts[i as usize].op {
                        asked.extend([a, z]);
                    }
                }
                assert_eq!(asked, HashSet::from([last]), "{factor:?}");
                // The other side is the guarded code, whole.
                let guards =
                    s.m.blocks[slow].body.iter().filter(|&&i| matches!(s.m.insts[i as usize].op, Op::Select(..)));
                assert_eq!(guards.count(), 4, "{factor:?}");
            }
            let _ = s.m.write();
        }
    }

    #[test]
    fn simplify_legacy_muls_rdna_keeps_pos_zero_before_rcp() {
        let mut s = crate::emit::shader::Shader::new(true);
        let (b, f32t) = (s.entry, s.t.f32);
        let in0 = s.m.global("in0", f32t, 3);
        let in1 = s.m.global("in1", f32t, 3);
        let out0 = s.m.global("out0", f32t, 3);
        let out1 = s.m.global("out1", f32t, 3);
        let x = s.m.load(b, in0);
        let y = s.m.load(b, in1);
        let neg_half = s.m.f32((-0.5f32).to_bits());
        let zero = s.m.f32(0);
        let one = s.m.f32(1.0f32.to_bits());

        // Case 1: `select(x == 0, +0.0, x * -0.5)` feeding `1.0 / v` (rcp) —
        // sign of zero is observed (`1 / -0 = -Inf` vs `1 / +0 = +Inf`), so it
        // must become `precise FMad(x, -0.5, +0.0)`, not bare `fmul`.
        let is_z1 = s.m.cmp(b, pred::OEQ, x, zero);
        let prod1 = s.m.bin(b, Bin::Mul, x, neg_half);
        let sel1 = s.m.select(b, is_z1, zero, prod1);
        let rcp = s.m.bin(b, Bin::SDiv, one, sel1);
        s.m.store(b, out0, rcp);

        // Case 2: `select(y == 0, +0.0, y * -0.5)` feeding `saturate(v + 1.0)` —
        // sign of zero is NOT observed, so it simplifies to plain `fmul`.
        let is_z2 = s.m.cmp(b, pred::OEQ, y, zero);
        let prod2 = s.m.bin(b, Bin::Mul, y, neg_half);
        let sel2 = s.m.select(b, is_z2, zero, prod2);
        let shifted = s.m.bin(b, Bin::Add, sel2, one);
        let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[shifted]);
        s.m.store(b, out1, sat);

        s.m.terminate(b, Term::Ret);
        s.m.set_rdna_legacy_mul(true);
        s.m.simplify_legacy_muls_rdna();

        let V::Inst(rcp_id) = rcp else { unreachable!() };
        let Op::Bin(Bin::SDiv, _, denom) = s.m.insts[rcp_id as usize].op else {
            unreachable!()
        };
        let V::Inst(denom_id) = denom else { panic!("expected inst denom") };
        let Op::Call(f, ref args) = s.m.insts[denom_id as usize].op else {
            panic!("expected FMad(x, -0.5, +0.0) before rcp, got {:?}", s.m.insts[denom_id as usize].op);
        };
        assert_eq!(s.m.funcs[f as usize].name, "dx.op.tertiary.f32");
        assert_eq!(s.m.int_value(args[0]), Some(46));
        assert_eq!(s.m.f32_value(args[3]).map(f32::to_bits), Some(0));
        assert!(
            s.m.precise.as_ref().is_some_and(|(_, set)| set.contains(&denom_id)),
            "FMad(x, -0.5, +0.0) must be marked precise"
        );

        let V::Inst(shifted_id) = shifted else { unreachable!() };
        let Op::Bin(Bin::Add, lhs, _) = s.m.insts[shifted_id as usize].op else {
            unreachable!()
        };
        assert_eq!(lhs, prod2, "unobserved legacy_mul must still fold to plain fmul");
    }
}
