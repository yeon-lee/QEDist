//! Protocol `S1a`: Eager Coset-Saturation Blocking + Chained Parity-Unit Fixpoint.
//!
//! Strictly implements `docs/proposals/search_protocols.md §4` (`S1.1`, `S1.2`, `S1.3`),
//! `verify/soundness_audit.md` (`Cond S1a-1`, `Cond S1a-2`), and Wave 3E `#61` §3.5:
//! - Uses zero-memset reusable `state.s1_sat_q` / `state.s1_unit_q` (saves 512 B/node).
//! - Guards `block_trail[parent_blk_mark..]` with `if *wt > 1` (avoids scanning `0..=v` at root!)
//!   and drops the duplicate `last_v` loop when `*wt > 1`.

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason, SearchProtocol};
use crate::state::{SearchState, Witness};

/// Compute `(avail_deg, first_avail_site)` for check `row`.
#[inline(always)]
fn check_deg_and_first(code: &CsrCode, state: &SearchState, row: usize) -> (usize, usize) {
    if code.single_word_checks {
        let m = state.avail_word(code, row);
        let deg = m.count_ones() as usize;
        let first = if deg == 1 {
            let start = unsafe { *code.hr_off.get_unchecked(row) } as usize;
            let pos = m.trailing_zeros() as usize;
            if code.has_u16_hr {
                unsafe { *code.hr_cols_u16.get_unchecked(start + pos) as usize }
            } else {
                unsafe { *code.hr_cols.get_unchecked(start + pos) as usize }
            }
        } else {
            0
        };
        (deg, first)
    } else {
        let range = code.avail_range(row);
        let mut deg = 0usize;
        let mut first_pos = 0usize;
        for (wi, aw) in range.enumerate() {
            let m = unsafe { *state.available.get_unchecked(aw) };
            if m != 0 {
                if deg == 0 {
                    first_pos = (wi << 6) + (m.trailing_zeros() as usize);
                }
                deg += m.count_ones() as usize;
                if deg > 1 {
                    return (deg, 0);
                }
            }
        }
        let first = if deg == 1 {
            let start = unsafe { *code.hr_off.get_unchecked(row) } as usize;
            unsafe { *code.hr_cols.get_unchecked(start + first_pos) as usize }
        } else {
            0
        };
        (deg, first)
    }
}

/// Block `site` and push any incident check whose available degree drops to `<= 1` into `state.s1_unit_q`.
/// Returns `false` immediately if an unsatisfied check hits `deg == 0`.
#[inline(always)]
fn block_and_queue(code: &CsrCode, state: &mut SearchState, site: usize) -> bool {
    if code.single_word_checks {
        return state.block_site_and_queue_unit(code, site);
    }
    if state.is_forbidden(site) {
        return true;
    }
    state.block_site(code, site);
    for &row_u32 in code.vc(site) {
        let row = row_u32 as usize;
        let (deg, _) = check_deg_and_first(code, state, row);
        if deg == 0 {
            if state.unsatisfied(row) {
                return false;
            }
        } else if deg == 1 {
            state.s1_unit_q.push(row_u32);
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
pub struct S1aProtocol {
    pub use_coset: bool,
}

impl S1aProtocol {
    pub fn new(use_coset: bool) -> Self {
        Self { use_coset }
    }
}

impl SearchProtocol for S1aProtocol {
    const USES_FORCED_SELECT: bool = true;
    const HOOK_PRE_BOUND: bool = true;
    const HOOK_ON_PUSH_SITE: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        "S1a"
    }

    #[inline(always)]
    fn on_push_site(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        v: usize,
        _wt: usize,
        _budget: usize,
    ) -> bool {
        if self.use_coset && _wt >= code.min_stab_slack {
            for &g_u32 in code.vg(v) {
                let g = g_u32 as usize;
                let sl = state.slack_i32(code, g);
                if sl < 0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    super::w33_bounds_dagnogood::record_coset_stab_hit(state, g);
                    return false;
                }
                if sl == 0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    super::w33_bounds_dagnogood::record_coset_stab_hit(state, g);
                    for &u_u32 in code.gr(g) {
                        let u = u_u32 as usize;
                        if !state.is_forbidden(u) && !state.block_site_check_dead(code, u) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    #[inline(always)]
    fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        // #61 §3.5: reusable zero-memset queues on SearchState!
        state.s1_sat_q.clear();
        state.s1_unit_q.clear();

        // 1. Seed saturated stabilizers from the most recently selected site (or all stabs at root).
        // Wave 6 (`Cond W6-HW-3`): skip saturation check while `*wt < code.min_stab_slack`!
        if self.use_coset && *wt >= code.min_stab_slack {
            if *wt <= 1 {
                for g in 0..code.g {
                    let sl = state.slack_i32(code, g);
                    if sl < 0 {
                        return PruneDecision::Prune(PruneReason::Coset);
                    }
                    if sl == 0 {
                        state.s1_sat_q.push(g as u32);
                    }
                }
            } else if let Some(&last_v) = state.selected_list.last() {
                for &g_u32 in code.vg(last_v as usize) {
                    let sl = state.slack_i32(code, g_u32 as usize);
                    if sl < 0 {
                        return PruneDecision::Prune(PruneReason::Coset);
                    }
                    if sl == 0 {
                        state.s1_sat_q.push(g_u32);
                    }
                }
            }
        }

        // 2. Seed dead/unit checks (#121 Pillar 4 + Cond W5-HW-4):
        // Only run the full `0..m_words` syndrome scan on root (`*wt <= 1`) or stolen tasks
        // (`state.s1_need_full_scan`); on all other nodes (99.99%), scan ONLY `block_trail[parent_blk_mark..]`!
        let do_full_scan = *wt <= 1 || state.s1_need_full_scan;
        state.s1_need_full_scan = false;

        if do_full_scan {
            for wi in 0..code.m_words {
                let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                let base = wi << 6;
                while bits != 0 {
                    let row = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if code.single_word_checks {
                        let m = state.avail_word(code, row);
                        if m == 0 {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if (m & (m - 1)) == 0 {
                            state.s1_unit_q.push(row as u32);
                        }
                    } else {
                        let (deg, _) = check_deg_and_first(code, state, row);
                        if deg == 0 {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if deg == 1 {
                            state.s1_unit_q.push(row as u32);
                        }
                    }
                }
            }
        }

        // 3. Seed incremental checks from `block_trail[parent_blk_mark..]` (both odd dead/unit & sat deg-1!).
        if *wt > 1 {
            let trail_len = state.block_trail.len();
            let trail_start = state.parent_blk_mark.min(trail_len);
            for idx in trail_start..trail_len {
                let site = unsafe { *state.block_trail.get_unchecked(idx) } as usize;
                if code.single_word_checks {
                    for &packed in code.vc_packed(site) {
                        let row = (packed >> 6) as usize;
                        let m = state.avail_word(code, row);
                        if m == 0 {
                            if !do_full_scan && state.unsatisfied(row) {
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                        } else if (m & (m - 1)) == 0 {
                            if !do_full_scan || !state.unsatisfied(row) {
                                state.s1_unit_q.push(row as u32);
                            }
                        }
                    }
                } else {
                    for &row_u32 in code.vc(site) {
                        let row = row_u32 as usize;
                        let unsat = state.unsatisfied(row);
                        if !do_full_scan || !unsat {
                            let (deg, _) = check_deg_and_first(code, state, row);
                            if deg == 0 && unsat {
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                            if deg == 1 {
                                state.s1_unit_q.push(row_u32);
                            }
                        }
                    }
                }
            }
        } else if let Some(&last_v) = state.selected_list.last() {
            let site = last_v as usize;
            if code.single_word_checks {
                for &packed in code.vc_packed(site) {
                    let row = (packed >> 6) as usize;
                    let m = state.avail_word(code, row);
                    if m != 0 && (m & (m - 1)) == 0 && !state.unsatisfied(row) {
                        state.s1_unit_q.push(row as u32);
                    }
                }
            } else {
                for &row_u32 in code.vc(site) {
                    let row = row_u32 as usize;
                    if !state.unsatisfied(row) {
                        let (deg, _) = check_deg_and_first(code, state, row);
                        if deg == 1 {
                            state.s1_unit_q.push(row_u32);
                        }
                    }
                }
            }
        }

        // 4. Fixpoint loop (Rules S1.1, S1.2, S1.3).
        loop {
            while let Some(g_u32) = state.s1_sat_q.pop() {
                let g = g_u32 as usize;
                let sl = state.slack_i32(code, g);
                if sl < 0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    super::w33_bounds_dagnogood::record_coset_stab_hit(state, g);
                    return PruneDecision::Prune(PruneReason::Coset);
                }
                if sl == 0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    super::w33_bounds_dagnogood::record_coset_stab_hit(state, g);
                    for &u_u32 in code.gr(g) {
                        let u = u_u32 as usize;
                        if !state.is_forbidden(u) && !block_and_queue(code, state, u) {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                    }
                }
            }

            let Some(row_u32) = state.s1_unit_q.pop() else {
                break;
            };
            let row = row_u32 as usize;
            let (deg, u) = check_deg_and_first(code, state, row);
            let odd = state.unsatisfied(row);
            if deg == 0 {
                if odd {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                continue;
            }
            if deg > 1 {
                continue;
            }

            if !odd {
                // Rule S1.3: Satisfied deg-1 check forces x_u = 0.
                if !block_and_queue(code, state, u) {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
            } else {
                // Rule S1.2: Unsatisfied deg-1 check forces x_u = 1.
                if *budget == 0 {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                // Cond S1a-1: execute BOTH block_site(u) and flip_add(u) BEFORE inspecting vc(u).
                state.block_site(code, u);
                state.flip_add(code, u, self.use_coset);
                *wt += 1;
                *budget -= 1;

                if state.bad > 0 {
                    return PruneDecision::Prune(PruneReason::Coset);
                }
                // Cond S1a-2: check sw == 0 BEFORE budget == 0!
                if state.sw == 0 {
                    if code.stab_basis.is_nontrivial_words(state.selected.words()) {
                        let sup = state.selected.support();
                        return PruneDecision::Witness(Witness {
                            weight: sup.len(),
                            support: sup,
                        });
                    } else {
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                }

                if self.use_coset {
                    for &g_u32 in code.vg(u) {
                        let sl = state.slack_i32(code, g_u32 as usize);
                        if sl < 0 {
                            return PruneDecision::Prune(PruneReason::Coset);
                        }
                        if sl == 0 {
                            state.s1_sat_q.push(g_u32);
                        }
                    }
                }
                if code.single_word_checks {
                    for &packed in code.vc_packed(u) {
                        let c = (packed >> 6) as usize;
                        let m = state.avail_word(code, c);
                        if m == 0 {
                            if state.unsatisfied(c) {
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                        } else if (m & (m - 1)) == 0 {
                            state.s1_unit_q.push(c as u32);
                        }
                    }
                } else {
                    for &c_u32 in code.vc(u) {
                        let c = c_u32 as usize;
                        let (d, _) = check_deg_and_first(code, state, c);
                        if d == 0 {
                            if state.unsatisfied(c) {
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                        } else if d == 1 {
                            state.s1_unit_q.push(c_u32);
                        }
                    }
                }
            }
        }

        PruneDecision::Continue
    }
}
