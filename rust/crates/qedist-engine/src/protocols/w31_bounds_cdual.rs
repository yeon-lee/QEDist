//! Wave 31b `W31b-CosetDual` (`--w31-coset-dual` / `+w31cdual`):
//! Signed Stabilizer-Clique `D4` Dual Lifting (`+C_1 + ... + C_k - g`).
//!
//! Mathematical proof (`Theorem W31b-2`, 100% sound on ALL families — especially 1-orbit BB & 2-orbit LP):
//! - Assume `use_coset_pruning && code.g > 0`, and let `(ell_q, T)` be a valid `D4` dual on active
//!   alive domain `A ⊆ free_mask` (`sum_{q in x} ell_q >= T`, `ell_q in 0..=4`).
//! - Let `g` be an active stabilizer (`code.gr(g)`) with `s = state.slack_i32(code, g) in 1..=2`,
//!   so every valid canonical completion `x ⊆ A` satisfies `sum_{q in g cap A} x_q <= s`.
//! - Let `C_1, ..., C_k` (`k > s`, `k <= 4`) be distinct unsatisfied checks (`sum_{q in C_i cap A} x_q >= 1`).
//! - Define signed site delta `d_q = sum_{i=1}^k 1_{q in C_i} - 1_{q in g}` on `A`.
//!   - If `d_q <= 0` for ALL `q in A`, then `k <= sum_i |x cap C_i| <= |x cap g| <= s < k` -> **Prune(Coset)**!
//!   - Else let `delta = min(4, min_{q in A, d_q > 0} floor((4 - ell_q) / d_q))`.
//!   - If `delta >= 1`, update `ell'_q = max(0, ell_q + delta * d_q) in 0..=4` and
//!     `T' = T + delta * (k - s)`!
//!   - Proof: `ell'_q <= 4` by definition of `delta`, and `ell'_q >= ell_q + delta * d_q`, so
//!     `sum_{q in x} ell'_q >= sum_{q in x} ell_q + delta * sum_i |x cap C_i| - delta * |x cap g| >= T + delta*(k - s) = T'`.
//! - Mandatory guards on ANY committed lift (`delta * (k - s) > 0`):
//!   - `state.d4_pure_row_h = false` (prevents pure-`H_X` export of coset-dependent `D4`),
//!   - `state.prefix_dep_events += 1` (keeps `W31-B4` nogoods 100% sound!).
//! - 100% pure portable Rust, zero heap allocs in hot loop, `nodes(T) == nodes(1)` & `gisa` exact.

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::w31_bounds_d4inh::top_k_sum_d4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_LIFTS_PER_NODE: usize = 4;
const MAX_K_CUTS: usize = 4;

#[derive(Default)]
struct CosetDualScratch {
    stab_mark: Vec<u32>,
    stab_epoch: u32,
    check_mark: Vec<u32>,
    check_epoch: u32,
    site_mark: Vec<u32>,
    site_epoch: u32,
    site_d: Vec<i8>,
    touched_sites: Vec<u32>,
    g_sites: Vec<u32>,
    cand_checks: Vec<(u8, u8, u8, u8, usize)>, // (no_b2_hit, b2_in_g, in_g_cnt, neg_min_hr, c)
    chosen_checks: Vec<usize>,
}

impl CosetDualScratch {
    #[inline]
    fn ensure_nmg(&mut self, n: usize, m: usize, g: usize) {
        if self.site_mark.len() < n {
            self.site_mark.resize(n, 0);
            self.site_d.resize(n, 0);
        }
        if self.check_mark.len() < m {
            self.check_mark.resize(m, 0);
        }
        if self.stab_mark.len() < g {
            self.stab_mark.resize(g, 0);
        }
    }

    #[inline(always)]
    fn next_stab_epoch(&mut self, _g: usize) -> u32 {
        self.stab_epoch = self.stab_epoch.wrapping_add(1);
        if self.stab_epoch == 0 {
            self.stab_mark.fill(0);
            self.stab_epoch = 1;
        }
        self.stab_epoch
    }

    #[inline(always)]
    fn next_check_epoch(&mut self, _m: usize) -> u32 {
        self.check_epoch = self.check_epoch.wrapping_add(1);
        if self.check_epoch == 0 {
            self.check_mark.fill(0);
            self.check_epoch = 1;
        }
        self.check_epoch
    }

    #[inline(always)]
    fn next_site_epoch(&mut self, _n: usize) -> u32 {
        self.site_epoch = self.site_epoch.wrapping_add(1);
        if self.site_epoch == 0 {
            self.site_mark.fill(0);
            self.site_epoch = 1;
        }
        self.site_epoch
    }
}

thread_local! {
    static COSET_DUAL_SCRATCH: RefCell<CosetDualScratch> =
        RefCell::new(CosetDualScratch::default());
}

#[inline(always)]
fn is_alive(state: &SearchState, use_u_alive: bool, q: usize) -> bool {
    let w = q >> 6;
    let bit = 1u64 << (q & 63);
    let fm = unsafe { *state.free_mask.get_unchecked(w) };
    let aw = if use_u_alive {
        fm & unsafe { *state.u_alive.get_unchecked(w) }
    } else {
        fm
    };
    (aw & bit) != 0
}

#[inline(always)]
fn get_load4(state: &SearchState, q: usize) -> i32 {
    let w = q >> 6;
    let bit = q & 63;
    let l = (((unsafe { *state.d4_scratch.b2.get_unchecked(w) } >> bit) & 1) << 2)
        | (((unsafe { *state.d4_scratch.b1.get_unchecked(w) } >> bit) & 1) << 1)
        | ((unsafe { *state.d4_scratch.b0.get_unchecked(w) } >> bit) & 1);
    l as i32
}

#[inline(always)]
fn set_load4(state: &mut SearchState, q: usize, val: i32) {
    debug_assert!((0..=4).contains(&val));
    let w = q >> 6;
    let bit = 1u64 << (q & 63);
    let nb = !bit;
    unsafe {
        let b0 = state.d4_scratch.b0.get_unchecked_mut(w);
        let b1 = state.d4_scratch.b1.get_unchecked_mut(w);
        let b2 = state.d4_scratch.b2.get_unchecked_mut(w);
        *b0 = (*b0 & nb) | if (val & 1) != 0 { bit } else { 0 };
        *b1 = (*b1 & nb) | if (val & 2) != 0 { bit } else { 0 };
        *b2 = (*b2 & nb) | if (val & 4) != 0 { bit } else { 0 };
    }
}

/// Evaluate `W31b-CosetDual` signed stabilizer-clique `D4` lifting in-place on `state.d4_scratch`.
/// Hooked in `w6.rs::post_dual_w6` after `S18-Cut` when `state.d4_valid && config.use_coset_pruning`.
pub fn run_coset_dual_lift(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    trace_tag: &'static str,
) -> PruneDecision {
    let nw = code.n_words;
    if code.g == 0
        || code.n == 0
        || code.m == 0
        || state.sw < 2
        || !state.d4_valid
        || state.d4_scratch.total < 0
        || state.d4_scratch.b0.len() < nw
        || state.d4_scratch.b1.len() < nw
        || state.d4_scratch.b2.len() < nw
    {
        return PruneDecision::Continue;
    }

    let mismatch = code.parity.even && ((wt ^ budget) & 1) != 0;
    if mismatch && (budget == 0 || state.s12_exact_wt) {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Even);
    }
    let b_eff = budget - usize::from(mismatch);
    let g4_init = 4 * (b_eff as i64) - state.d4_scratch.total;
    if g4_init < 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    if g4_init < 1 || g4_init > 16 {
        return PruneDecision::Continue;
    }
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;

    enum LiftExit {
        Continue(bool),
        Prune(PruneReason),
    }

    let exit = COSET_DUAL_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.ensure_nmg(code.n, code.m, code.g);
        let st_ep = sc.next_stab_epoch(code.g);
        let mut lifts_done = 0usize;
        let mut any_committed = false;

        // Walk active stabilizers incident to `selected_list` (`slack in 1..=2`).
        let sel_len = state.selected_list.len();
        for s_idx in 0..sel_len {
            if lifts_done >= MAX_LIFTS_PER_NODE {
                break;
            }
            let sel_q = state.selected_list[s_idx] as usize;
            for &g_u32 in code.vg(sel_q) {
                if lifts_done >= MAX_LIFTS_PER_NODE {
                    break;
                }
                let g = g_u32 as usize;
                if sc.stab_mark[g] == st_ep {
                    continue;
                }
                sc.stab_mark[g] = st_ep;

                let slack = state.slack_i32(code, g);
                if slack != 1 && slack != 2 {
                    continue;
                }

                // Collect alive sites `G_A = gr(g) cap A`.
                let g_ep = sc.next_site_epoch(code.n);
                sc.g_sites.clear();
                for &q_u32 in code.gr(g) {
                    let q = q_u32 as usize;
                    if is_alive(state, use_u_alive, q) {
                        sc.site_mark[q] = g_ep;
                        sc.g_sites.push(q_u32);
                    }
                }
                if sc.g_sites.len() <= (slack as usize) {
                    continue;
                }

                // Collect distinct unsatisfied checks intersecting `G_A` with headroom `>= 1` outside `G_A`.
                let c_ep = sc.next_check_epoch(code.m);
                sc.cand_checks.clear();
                for i in 0..sc.g_sites.len() {
                    let q = sc.g_sites[i] as usize;
                    for &c_u32 in code.vc(q) {
                        let c = c_u32 as usize;
                        if !state.unsatisfied(c) || sc.check_mark[c] == c_ep {
                            continue;
                        }
                        sc.check_mark[c] = c_ep;
                        let mut b2_in_g = 0u8;
                        let mut in_g_cnt = 0u8;
                        let mut min_hr_out = 4u8;
                        let mut alive_cnt = 0usize;
                        for &u_u32 in code.hr(c) {
                            let u = u_u32 as usize;
                            if !is_alive(state, use_u_alive, u) {
                                continue;
                            }
                            alive_cnt += 1;
                            let hr = (4 - get_load4(state, u)) as u8;
                            if sc.site_mark[u] == g_ep {
                                in_g_cnt = in_g_cnt.saturating_add(1);
                                if hr == 0 {
                                    b2_in_g = b2_in_g.saturating_add(1);
                                }
                            } else if hr < min_hr_out {
                                min_hr_out = hr;
                            }
                        }
                        if alive_cnt == 0 {
                            return LiftExit::Prune(PruneReason::Fractional);
                        }
                        if min_hr_out >= 1 {
                            // Prefer narrow `b2_in_g == 1` cuts FIRST so `k > slack` cuts can
                            // pack without colliding on `B_2` sites inside `g`!
                            sc.cand_checks.push((
                                u8::from(b2_in_g == 0),
                                b2_in_g,
                                in_g_cnt,
                                255u8 - min_hr_out,
                                c,
                            ));
                        }
                    }
                }
                if sc.cand_checks.len() <= (slack as usize) {
                    continue;
                }
                sc.cand_checks.sort_unstable();

                // Greedily pick up to `MAX_K_CUTS` checks maximizing `delta * (k - slack)`.
                let d_ep = sc.next_site_epoch(code.n);
                sc.touched_sites.clear();
                for i in 0..sc.g_sites.len() {
                    let q = sc.g_sites[i] as usize;
                    sc.site_mark[q] = d_ep;
                    sc.site_d[q] = -1;
                    sc.touched_sites.push(q as u32);
                }
                sc.chosen_checks.clear();

                let mut best_k = 0usize;
                let mut best_delta = 0i32;
                let mut best_gain = 0i32;
                let max_try = sc.cand_checks.len().min(MAX_K_CUTS);

                for idx in 0..max_try {
                    let c = sc.cand_checks[idx].4;
                    // Tentatively add check `c` (`+1` on all alive `u in hr(c)`).
                    let old_touched = sc.touched_sites.len();
                    for &u_u32 in code.hr(c) {
                        let u = u_u32 as usize;
                        if !is_alive(state, use_u_alive, u) {
                            continue;
                        }
                        if sc.site_mark[u] != d_ep {
                            sc.site_mark[u] = d_ep;
                            sc.site_d[u] = 1;
                            sc.touched_sites.push(u_u32);
                        } else {
                            sc.site_d[u] += 1;
                        }
                    }
                    // Compute exact feasible `delta` across all touched sites with `d_q > 0`.
                    let mut delta = 4i32;
                    let mut any_pos = false;
                    for ti in 0..sc.touched_sites.len() {
                        let u = sc.touched_sites[ti] as usize;
                        let du = i32::from(sc.site_d[u]);
                        if du > 0 {
                            any_pos = true;
                            let hr = 4 - get_load4(state, u);
                            let cap = hr / du;
                            if cap < delta {
                                delta = cap;
                                if delta == 0 {
                                    break;
                                }
                            }
                        }
                    }

                    if !any_pos && sc.chosen_checks.len() + 1 > (slack as usize) {
                        // `k > slack` cuts with `d_q <= 0` everywhere => `k <= |x cap g| <= slack` -> IMPOSSIBLE!
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                        return LiftExit::Prune(PruneReason::Coset);
                    }

                    if delta == 0 {
                        // Undo check `c` so we can still test remaining candidates.
                        for &u_u32 in code.hr(c) {
                            let u = u_u32 as usize;
                            if !is_alive(state, use_u_alive, u) {
                                continue;
                            }
                            sc.site_d[u] -= 1;
                        }
                        for ti in old_touched..sc.touched_sites.len() {
                            let u = sc.touched_sites[ti] as usize;
                            sc.site_mark[u] = 0;
                            sc.site_d[u] = 0;
                        }
                        sc.touched_sites.truncate(old_touched);
                        continue;
                    }

                    sc.chosen_checks.push(c);
                    let k = sc.chosen_checks.len();
                    if k > (slack as usize) {
                        let gain = delta * ((k as i32) - slack);
                        if gain > best_gain {
                            best_gain = gain;
                            best_delta = delta;
                            best_k = k;
                        }
                    }
                }

                if best_gain <= 0 {
                    continue;
                }

                // Recompute exact `site_d` for the winning prefix `chosen_checks[..best_k]` and commit!
                let c_site_ep = sc.next_site_epoch(code.n);
                sc.touched_sites.clear();
                for i in 0..sc.g_sites.len() {
                    let q = sc.g_sites[i] as usize;
                    sc.site_mark[q] = c_site_ep;
                    sc.site_d[q] = -1;
                    sc.touched_sites.push(q as u32);
                }
                for ci in 0..best_k {
                    let c = sc.chosen_checks[ci];
                    for &u_u32 in code.hr(c) {
                        let u = u_u32 as usize;
                        if !is_alive(state, use_u_alive, u) {
                            continue;
                        }
                        if sc.site_mark[u] != c_site_ep {
                            sc.site_mark[u] = c_site_ep;
                            sc.site_d[u] = 1;
                            sc.touched_sites.push(u_u32);
                        } else {
                            sc.site_d[u] += 1;
                        }
                    }
                }
                for ti in 0..sc.touched_sites.len() {
                    let u = sc.touched_sites[ti] as usize;
                    let du = i32::from(sc.site_d[u]);
                    if du != 0 {
                        let cur = get_load4(state, u);
                        let next = (cur + best_delta * du).max(0);
                        debug_assert!(next <= 4);
                        set_load4(state, u, next);
                    }
                }
                state.d4_scratch.total += i64::from(best_gain);
                state.d4_pure_row_h = false;
                state.d4_prefix_dep = true;
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                any_committed = true;
                lifts_done += 1;

                if 4 * (b_eff as i64) < state.d4_scratch.total {
                    return LiftExit::Prune(PruneReason::Fractional);
                }
            }
        }
        LiftExit::Continue(any_committed)
    });

    match exit {
        LiftExit::Prune(reason) => {
            state.set_trace_tag(trace_tag);
            PruneDecision::Prune(reason)
        }
        LiftExit::Continue(any_committed) => {
            if any_committed {
                // Re-check exact `Top-b` on lifted `D4` loads masked by `A`!
                let mut n4 = 0usize;
                let mut n3 = 0usize;
                let mut n2 = 0usize;
                let mut n1 = 0usize;
                for w in 0..nw {
                    let fm = if use_u_alive {
                        state.free_mask[w] & state.u_alive[w]
                    } else {
                        state.free_mask[w]
                    };
                    if fm == 0 {
                        continue;
                    }
                    let b2 = state.d4_scratch.b2[w] & fm;
                    let open = fm & !b2;
                    let b1 = state.d4_scratch.b1[w] & open;
                    let b0 = state.d4_scratch.b0[w] & open;
                    n4 += b2.count_ones() as usize;
                    n3 += (b1 & b0).count_ones() as usize;
                    n2 += (b1 & !b0).count_ones() as usize;
                    n1 += (!b1 & b0).count_ones() as usize;
                }
                if top_k_sum_d4(b_eff, n4, n3, n2, n1) < state.d4_scratch.total {
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            }
            PruneDecision::Continue
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_code(n: usize, rows: &[&[usize]], stabs: &[&[usize]]) -> CsrCode {
        let prob = SectorProblem {
            label: "w31_cdual_test".to_string(),
            sector: Sector::Z,
            n,
            checks: rows.iter().map(|r| BitVec::from_support(n, r).unwrap()).collect(),
            stabilizers: stabs
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn coset_dual_breaks_b2_saturated_bottleneck_and_prunes() {
        // Genuine CSS-orthogonal instance: stabilizer g0 = [0, 1, 2, 3] (tau = 2).
        // Checks c0 = [0, 1, 4], c1 = [0, 2, 5], c2 = [0, 1, 2, 3] (all have EVEN overlap with g0!).
        // Select site 0 -> `slack(g0) == 1` naturally, and c0, c1, c2 are ALL unsatisfied (`sw = 3`).
        // Valid pure-row incoming D4 dual `2*c0 + 2*c1 + 2*c2`:
        // - load4[1] = 4 (B_2!), load4[2] = 4 (B_2!), load4[3] = 2, load4[4] = 2, load4[5] = 2, total = 6!
        // Raw D4/S18 CANNOT add c0 or c1 alone (sites 1 and 2 are B_2-saturated!).
        // Signed lift `+c0 + c1 - g0`:
        // - d[1] = 0, d[2] = 0, d[3] = -1, d[4] = +1 (hr=2), d[5] = +1 (hr=2) -> delta = 2, gain = +2!
        // - Lifted total = 6 + 2 = 8; ell'[3] = 0, ell'[4] = 4, ell'[5] = 4.
        // With budget = 2 and sites 4, 5 blocked (`c0=[0,1]`, `c1=[0,2]` inside g0 with slack 1):
        // `!any_pos && k > slack` -> PRUNES IMMEDIATELY (PruneReason::Coset)!
        let code = mk_code(6, &[&[0, 1, 4], &[0, 2, 5], &[0, 1, 2, 3]], &[&[0, 1, 2, 3]]);
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, true);
        st.block_site(&code, 4);
        st.block_site(&code, 5);
        assert_eq!(st.slack_i32(&code, 0), 1);
        assert_eq!(st.sw, 3);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b0[0] = 0;
        st.d4_scratch.b1[0] = 1 << 3;
        st.d4_scratch.b2[0] = (1 << 1) | (1 << 2);
        st.d4_scratch.total = 6; // budget = 2 -> g4 = 2

        let dec = run_coset_dual_lift(&code, &mut st, 1, 2, "test_cdual");
        assert!(
            matches!(dec, PruneDecision::Prune(PruneReason::Coset | PruneReason::Fractional)),
            "signed +c0+c1-g0 lift must break B_2 saturation and prune, got {dec:?}"
        );
        assert!(st.prefix_dep_events >= 1, "must bump prefix_dep_events on lift");
    }

    #[test]
    fn coset_dual_clamping_and_end_to_end_exact_parity_vs_p0() {
        // Same genuine CSS-orthogonal instance with sites 4, 5 FREE and valid incoming dual
        // `2*c0 + 2*c1 + 2*c2` (`total = 6`, `budget = 2` -> `g4 = 2`):
        // Valid canonical completion x = {1, 5} (weight 2, hits g0 once <= slack 1, clears c0/c1/c2).
        // Signed lift `+c0 + c1 - g0` (`delta = 2`): total 6 -> 8, load4[3]: 2 -> 0 (clamped!),
        // load4[4]: 2 -> 4, load4[5]: 2 -> 4; sum on {1, 5} = 4 + 4 = 8 >= 8 -> preserved!
        let code = mk_code(6, &[&[0, 1, 4], &[0, 2, 5], &[0, 1, 2, 3]], &[&[0, 1, 2, 3]]);
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, true);
        assert_eq!(st.slack_i32(&code, 0), 1);
        assert_eq!(st.sw, 3);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b1[0] = (1 << 3) | (1 << 4) | (1 << 5);
        st.d4_scratch.b2[0] = (1 << 1) | (1 << 2);
        st.d4_scratch.total = 6; // budget = 2 -> g4 = 2

        let dec = run_coset_dual_lift(&code, &mut st, 1, 2, "test_cdual_keep");
        assert!(matches!(dec, PruneDecision::Continue));
        assert_eq!(st.d4_scratch.total, 8);
        assert!(!st.d4_pure_row_h);
        assert!(st.d4_prefix_dep);
        assert_eq!(get_load4(&st, 3), 0, "negative load must clamp cleanly to 0");
        assert_eq!(get_load4(&st, 4), 4);
        assert_eq!(get_load4(&st, 5), 4);

        // End-to-end exact parity vs P0 on CSS code.
        let prob = SectorProblem {
            label: "w31_cdual_e2e".to_string(),
            sector: Sector::Z,
            n: 12,
            checks: vec![
                BitVec::from_support(12, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(12, &[2, 3, 4, 5]).unwrap(),
                BitVec::from_support(12, &[4, 5, 6, 7]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9]).unwrap(),
                BitVec::from_support(12, &[8, 9, 10, 11]).unwrap(),
                BitVec::from_support(12, &[0, 1, 4, 5, 8, 9]).unwrap(),
            ],
            stabilizers: vec![
                BitVec::from_support(12, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let mut cfg = crate::state::SolverConfig::default();
        cfg.cutoff = 6;
        cfg.threads = 1;
        let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
        let r_cd =
            crate::protocols::run_sector_problem_by_name("w28-base+w31cdual", &prob, &cfg)
                .unwrap();
        assert_eq!(r_p0.status, r_cd.status);
        assert_eq!(
            r_p0.witness.as_ref().map(|w| w.weight),
            r_cd.witness.as_ref().map(|w| w.weight)
        );
    }
}
