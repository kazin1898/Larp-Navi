//! Driver workarounds for Radeon programs. Adapted from iceboerg00/larp-amd
//! 5414ec2, LeagueRaINi's larp-amd #1026, VGLALALA/vodka-rdna 6b35050 and
//! 1d86ea3, and LumeGX-RDNA1 021fb4c / 12c21de.
//!
//! - `branch_on_plain_conditions`: rewrites `br i1 (not c), t, f` (for both
//!   `xor c, true` and `select c, false, true`, including nested negations) to
//!   `br i1 c, f, t` on AMD hosts (`LARP_AMD_BRANCHES`, on by default on AMD).
//!   The CFG edges and phi predecessors stay identical.
//! - `fold_ped_search`: strictly scoped to skinning shader `dd24ff46af3ae6ee`
//!   on AMD so other programs keep their usual control flow and handle lifetimes.

use super::{Module, Op, Term, V, pred};

pub(super) const PED_SKINNING_HASH: u64 = 0xdd24ff46af3ae6ee;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct AmdBranches {
    pub plain_branches: bool,
    pub ped_search: bool,
}

impl AmdBranches {
    #[cfg(test)]
    pub(super) fn for_shader(amd: bool, hash: u64) -> Self {
        Self::for_host(amd, amd, hash)
    }

    pub(super) fn for_host(plain_branches: bool, amd: bool, hash: u64) -> Self {
        Self {
            plain_branches,
            ped_search: amd && hash == PED_SKINNING_HASH,
        }
    }
}

impl Module {
    /// AMD's Windows driver compiler (`amdxc64`) can take the wrong side of a
    /// branch that consumes a negation (`xor i1 c, true` or `select i1 c,
    /// false, true`). Keep the edges and phi predecessors identical by
    /// exchanging the destinations once per negation. Unreachable cyclic
    /// negations are left untouched rather than looping forever.
    pub(super) fn branch_on_plain_conditions(&mut self) -> bool {
        let mut changed = false;
        let mut seen = Vec::new();
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c0, t0, f0)) = self.blocks[b].term else {
                continue;
            };
            if t0 == f0 {
                continue;
            }
            let (mut c, mut t, mut f) = (c0, t0, f0);
            let mut flipped = false;
            seen.clear();
            while let Some(inner) = self.bool_not(c) {
                if inner == c || seen.contains(&inner) {
                    // Unreachable dead cycle (e.g. x = xor x, true): leave as-is.
                    c = c0;
                    t = t0;
                    f = f0;
                    flipped = false;
                    break;
                }
                seen.push(c);
                c = inner;
                std::mem::swap(&mut t, &mut f);
                flipped = true;
            }
            if flipped {
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
                changed = true;
            }
        }
        changed
    }

    // Adapted from hodenbaer's #1489 (44b30536). Keep the existing AMD and shader gates.
    /// RDNA 3 can take the wrong side of a repeated count test after a
    /// record search (LeagueRaINi, larp-amd#1026, VGLALALA, vodka#1162).
    /// A record other than -1 proves the first search ran. Fold only the
    /// repeated branch. Keeping the skip edge into the join is important:
    /// otherwise REUSE can share a handle from inside the divergent search
    /// loop with code after it, losing lanes on some compilers.
    pub(super) fn fold_ped_search(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let compare = |test: V, k: u32| {
            let V::Inst(i) = test else { return None };
            let Op::Cmp(op, a, b) = self.insts[i as usize].op else {
                return None;
            };
            if !matches!(op, pred::EQ | pred::NE) {
                return None;
            }
            let constant = Some((32, u64::from(k)));
            if self.int_k(a) == constant {
                Some((b, op == pred::EQ))
            } else if self.int_k(b) == constant {
                Some((a, op == pred::EQ))
            } else {
                None
            }
        };
        for &join in &tree.order {
            let Some(Term::CondBr(test, yes, no)) = self.blocks[join].term else {
                continue;
            };
            let Some((V::Inst(phi), equal)) = compare(test, u32::MAX) else {
                continue;
            };
            let found = if equal { no } else { yes };
            if yes == no
                || found == 0
                || tree.preds[found][..] != [join]
                || !self.blocks[join].phis.contains(&phi)
            {
                continue;
            }
            let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                continue;
            };
            let missing = |v| self.int_k(v) == Some((32, u64::from(u32::MAX)));
            if !incoming.iter().any(|&(v, _)| missing(v))
                || incoming.len() != tree.preds[join].len()
                || incoming
                    .iter()
                    .any(|&(_, from)| !tree.preds[join].contains(&from))
                || tree.preds[join]
                    .iter()
                    .any(|p| !incoming.iter().any(|(_, from)| from == p))
            {
                continue;
            }
            // Every incoming edge that could give a record must be on the
            // non-empty side of the same count test. Search its dominators.
            let Some(mut arm) = incoming
                .iter()
                .filter_map(|&(v, from)| (!missing(v)).then_some(from))
                .reduce(|a, b| tree.common(a, b))
            else {
                continue;
            };
            while arm != 0 {
                if let [first] = tree.preds[arm][..]
                    && Self::dominates(&tree.idom, first, join)
                    && !Self::dominates(&tree.idom, arm, join)
                    && let Some(Term::CondBr(c, t, f)) = self.blocks[first].term
                    && t != f
                    && let Some((V::Inst(_), empty)) = compare(c, 0)
                    && arm == (if empty { f } else { t })
                    && let Some((again, t, f)) =
                        tree.order.iter().find_map(|&b| match self.blocks[b].term {
                            Some(Term::CondBr(test, t, f))
                                if test == c && t != f && Self::dominates(&tree.idom, found, b) =>
                            {
                                Some((b, t, f))
                            }
                            _ => None,
                        })
                {
                    let known = self.bool(!empty);
                    self.blocks[again].term = Some(Term::CondBr(known, t, f));
                    return true;
                }
                arm = tree.idom[arm];
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::super::{FACTS, FOLD};
    use super::*;
    use crate::emit::bitcode::{Attr, Bin};

    /// The shape of dd24ff46af3ae6ee's two record searches, cut down: `count == 0` skips
    /// the first search with "not found" (-1), the join of that with what it found is asked
    /// whether it is -1, and the "found" side tests `count == 0` again (or, without
    /// `second_on_same_test`, another value). Returns the module and the blocks (skip, body,
    /// work, exit).
    fn searches(second_on_same_test: bool) -> (Module, [usize; 4]) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let void_ty = m.void();
        let barrier_ty = m.func_ty(void_ty, vec![i32t, i32t]);
        let barrier_fn = m.function("dx.op.barrier", barrier_ty, Some(Attr::NoUnwind), false);
        let [entry, skip, search, join, body, skip2, work, exit] = [(); 8].map(|_| m.new_block());
        let (op_tid, op_bar, zero, one, seven, none) = (
            m.i32(93),
            m.i32(80),
            m.i32(0),
            m.i32(1),
            m.i32(7),
            m.i32(u32::MAX),
        );
        let count = m.call(entry, tid_fn, vec![op_tid, zero]);
        let empty = m.cmp(entry, pred::EQ, count, zero);
        m.terminate(entry, Term::CondBr(empty, skip, search));
        m.terminate(skip, Term::Br(join));
        let found = m.bin(search, Bin::Add, count, one);
        m.terminate(search, Term::Br(join));
        let record = m.phi(join, i32t);
        m.set_phi(record, vec![(none, skip), (found, search)]);
        let some = m.cmp(join, pred::NE, none, record);
        m.terminate(join, Term::CondBr(some, body, exit));
        let again = if second_on_same_test {
            empty
        } else {
            m.cmp(body, pred::EQ, count, seven)
        };
        m.bin(body, Bin::Add, record, one);
        m.terminate(body, Term::CondBr(again, skip2, work));
        m.terminate(skip2, Term::Br(exit));
        m.call(work, barrier_fn, vec![op_bar, one]);
        m.terminate(work, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        (m, [skip, body, work, exit])
    }

    /// `searches(second_on_same_test)` optimised as on an AMD host or another.
    fn optimised(second_on_same_test: bool, amd: bool) -> (Module, [usize; 4]) {
        let (mut m, blocks) = searches(second_on_same_test);
        m.optimise_with_branches(
            FOLD | FACTS,
            AmdBranches::for_shader(amd, 0xdd24ff46af3ae6ee),
        );
        (m, blocks)
    }

    #[test]
    fn a_test_made_again_behind_a_not_found_join_is_folded_on_amd() {
        let (m, [skip, body, _, exit]) = optimised(true, true);
        let (orig, _) = searches(true);
        let Some(Term::Br(join)) = orig.blocks[skip].term else {
            unreachable!()
        };
        // `simplify_cfg` may thread empty trampoline `skip -> join` out of `entry`;
        // verify either `skip` still jumps to `join` or `entry` reaches `join` directly.
        let reached = m.reached();
        assert!(
            matches!(m.blocks[skip].term, Some(Term::Br(to)) if to == join)
                || (!reached[skip]
                    && matches!(m.blocks[0].term, Some(Term::CondBr(_, t, _)) if t == join)),
            "the skip path must reach join"
        );
        // simplify_cfg merges single-predecessor work into the body. Check
        // that only the found path executes the barrier and then exits.
        let barriers: Vec<_> = m
            .blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| reached[*b])
            .flat_map(|(b, block)| block.body.iter().map(move |&i| (b, i)))
            .filter_map(|(b, i)| match m.insts[i as usize].op {
                Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.barrier" => Some(b),
                _ => None,
            })
            .collect();
        assert_eq!(barriers, [body]);
        assert!(matches!(m.blocks[body].term, Some(Term::Br(to)) if to == exit));
    }

    #[test]
    fn other_hosts_keep_the_test_made_again() {
        let (m, [_, body, ..]) = optimised(true, false);
        assert!(matches!(m.blocks[body].term, Some(Term::CondBr(..))));
    }

    #[test]
    fn a_not_found_join_without_a_test_made_again_is_left_alone() {
        let (m, [skip, body, ..]) = optimised(false, true);
        let (unchanged, _) = searches(false);
        let Some(Term::Br(join)) = unchanged.blocks[skip].term else {
            unreachable!()
        };
        let reached = m.reached();
        assert!(
            matches!(m.blocks[skip].term, Some(Term::Br(to)) if to == join)
                || (!reached[skip]
                    && matches!(m.blocks[0].term, Some(Term::CondBr(_, t, _)) if t == join))
        );
        assert!(matches!(m.blocks[body].term, Some(Term::CondBr(..))));
    }

    #[test]
    fn workarounds_are_scoped_to_the_vendor_and_program() {
        let off = AmdBranches { plain_branches: false, ped_search: false };
        let plain = AmdBranches { plain_branches: true, ped_search: false };
        let skin = AmdBranches { plain_branches: true, ped_search: true };
        for (hash, expected) in [
            (0x9991e29feaa26e3e, plain),
            (0xdd24ff46af3ae6ee, skin),
            (0x67353810417f6c19, plain),
            (0x4447be69134e2c8f, plain),
            (0, plain),
        ] {
            assert_eq!(AmdBranches::for_shader(true, hash), expected);
            assert_eq!(AmdBranches::for_shader(false, hash), off);
        }
        // `LARP_AMD_BRANCHES=0` disables plain_branches while keeping ped_search scoped to skinning.
        assert_eq!(
            AmdBranches::for_host(false, true, 0xdd24ff46af3ae6ee),
            AmdBranches { plain_branches: false, ped_search: true }
        );
        assert_eq!(AmdBranches::for_host(false, true, 0x9991e29feaa26e3e), off);
    }

    #[test]
    fn plain_branches_rewrite_xor_and_inverted_select_on_amd() {
        for use_select in [false, true] {
            let mut m = Module::default();
            let [entry, emit, skip] = [(); 3].map(|_| m.new_block());
            let i32t = m.int(32);
            let zero = m.i32(0);
            let count = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
            let has_items = m.cmp(entry, pred::NE, zero, count);
            let yes = m.bool(true);
            let no = m.bool(false);
            let empty = if use_select {
                m.select(entry, has_items, no, yes)
            } else {
                m.bin(entry, Bin::Xor, has_items, yes)
            };
            m.terminate(entry, Term::CondBr(empty, skip, emit));
            let void = m.void();
            let one = m.i32(1);
            m.emit_dx_op(emit, "barrier", Attr::NoUnwind, void, 80, &[one]);
            m.terminate(emit, Term::Br(skip));
            m.terminate(skip, Term::Ret);
            m.optimise_with_branches(FOLD, AmdBranches::for_shader(true, 0x795eb95b2e490311));
            assert!(
                matches!(m.term(entry), Some(Term::CondBr(c, t, f)) if (c, t, f) == (has_items, emit, skip)),
                "use_select={use_select}"
            );
        }
    }

    #[test]
    fn cyclic_negation_in_unreachable_block_terminates() {
        let mut m = Module::default();
        let [entry, yes, no, lost, lost2] = [(); 5].map(|_| m.new_block());
        let i32t = m.int(32);
        let zero = m.i32(0);
        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
        let cond = m.cmp(entry, pred::NE, tid, zero);
        let yes_k = m.bool(true);
        let no_k = m.bool(false);
        let neg = m.select(entry, cond, no_k, yes_k);
        m.terminate(entry, Term::CondBr(neg, yes, no));
        m.terminate(yes, Term::Ret);
        m.terminate(no, Term::Ret);

        // Self-cycle in dead block: x = xor x, true.
        let x = m.bin(lost, Bin::Xor, yes_k, yes_k);
        let V::Inst(xi) = x else { unreachable!() };
        m.insts[xi as usize].op = Op::Bin(Bin::Xor, x, yes_k);
        m.terminate(lost, Term::CondBr(x, yes, no));

        // 2-cycle in dead block: y = select z, false, true; z = xor y, true.
        let y = m.select(lost2, yes_k, no_k, yes_k);
        let z = m.bin(lost2, Bin::Xor, y, yes_k);
        let V::Inst(yi) = y else { unreachable!() };
        m.insts[yi as usize].op = Op::Select(z, no_k, yes_k);
        m.terminate(lost2, Term::CondBr(y, yes, no));

        assert!(m.branch_on_plain_conditions());
        assert!(matches!(m.term(entry), Some(Term::CondBr(c, t, f)) if (c, t, f) == (cond, no, yes)));
        assert!(matches!(m.term(lost), Some(Term::CondBr(c, t, f)) if (c, t, f) == (x, yes, no)));
        assert!(matches!(m.term(lost2), Some(Term::CondBr(c, t, f)) if (c, t, f) == (y, yes, no)));
        assert!(!m.branch_on_plain_conditions());
    }

    #[test]
    fn classifier_exchanges_targets_and_preserves_the_loop_phi() {
        let mut m = Module::default();
        let [entry, head, end] = [(); 3].map(|_| m.new_block());
        let i1 = m.int(1);
        let cond = m.phi(head, i1);
        let yes = m.bool(true);
        m.terminate(entry, Term::Br(head));
        let not = m.bin(head, Bin::Xor, yes, cond);
        m.set_phi(cond, vec![(yes, entry), (not, head)]);
        m.terminate(head, Term::CondBr(not, head, end));
        m.terminate(end, Term::Ret);
        assert!(m.branch_on_plain_conditions());
        assert!(
            matches!(m.term(head), Some(Term::CondBr(c, t, f)) if (c, t, f) == (cond, end, head))
        );
        assert!(!m.branch_on_plain_conditions());
        let V::Inst(p) = cond else { unreachable!() };
        assert!(
            matches!(&m.insts[p as usize].op, Op::Phi(inc) if inc.as_slice() == [(yes, entry), (not, head)])
        );
    }

    #[test]
    fn an_empty_search_that_can_still_supply_a_record_keeps_the_count_test() {
        let (mut m, [skip, body, ..]) = searches(true);
        let Some(Term::Br(join)) = m.term(skip) else {
            unreachable!()
        };
        let extra = m.new_block();
        let zero = m.i32(0);
        let one = m.i32(1);
        let Op::Phi(ref mut incoming) = m.insts[m.blocks[join].phis[0] as usize].op else {
            unreachable!()
        };
        incoming.push((one, extra));
        let gate = m.cmp(skip, pred::EQ, zero, one);
        m.blocks[skip].term = Some(Term::CondBr(gate, join, extra));
        m.terminate(extra, Term::Br(join));

        let Some(Term::CondBr(before, ..)) = m.term(body) else {
            unreachable!()
        };
        assert!(!m.fold_ped_search());
        assert!(matches!(m.term(body), Some(Term::CondBr(after, ..)) if after == before));
    }

    #[test]
    fn the_fold_preserves_exit_phis_and_join_values_used_after_the_search() {
        let (mut m, [skip, _, _, exit]) = searches(true);
        let Some(Term::Br(join)) = m.term(skip) else {
            unreachable!()
        };
        let i32t = m.int(32);
        let z = m.i32(0);
        let p = m.phi(exit, i32t);
        let tree = m.dominator_tree();
        let expected: Vec<_> = tree.preds[exit].iter().map(|&from| (z, from)).collect();
        m.set_phi(p, expected.clone());
        let record = V::Inst(m.blocks[join].phis[0]);
        let one = m.i32(1);
        let sum = m.bin(exit, Bin::Add, record, one);
        assert!(m.fold_ped_search());
        assert!(matches!(m.term(skip), Some(Term::Br(b)) if b == join));
        let V::Inst(phi) = p else { unreachable!() };
        let Op::Phi(incoming) = &m.insts[phi as usize].op else {
            unreachable!()
        };
        assert_eq!(incoming, &expected);
        let V::Inst(add) = sum else { unreachable!() };
        assert!(matches!(m.insts[add as usize].op, Op::Bin(Bin::Add, v, _) if v == record));
    }
}
