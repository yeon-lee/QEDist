//! Addendum 18o (`+g6rc` & `+g6sc`, Fable 5.2 Proposals #1 & #3):
//! Forced-partner additive reduced-cost fixpoint lock & certified `S76` child bound.
//!
//! Mathematical proof (100% sound on ALL codes, girth-6 and 4-cycle alike):
//! - Let `A ⊆ free_mask` be the current alive site set, `y` a valid dual with `load(q) <= 1` on `A`,
//!   `rc4[q] = 4 - load4(q) ∈ {0..=4}`, and `g4 = 4 * eff_b - total_q4`.
//!   Every feasible completion `x ⊆ A` satisfies `sum_{q in x} rc4[q] <= g4`.
//! - For each `q ∈ A`, `code.g6rc_disjoint_checks(q)` is a precomputed subset of incident checks
//!   such that any two distinct `c1, c2` satisfy `(c1 \ {q}) ∩ (c2 \ {q}) == ∅`.
//!   If `q ∈ x`, every satisfied `c ∈ g6rc_disjoint_checks(q)` (`!state.unsatisfied(c)`) must
//!   contain at least one distinct partner `p_c ∈ (c ∩ A) \ {q}`, hence:
//!     `rc_plus[q] = rc4[q] + sum_{c ∈ disj(q), sat(c)} min_{u ∈ (c ∩ A) \ {q}} rc4[u] <= g4`.
//! - If `rc_plus[q] > g4` (including `∞` when some satisfied `c ∈ disj(q)` has `(c ∩ A) \ {q} == ∅`),
//!   `q` cannot appear in any feasible completion and is locked out of `A`. Iterating to fixpoint
//!   prunes immediately if any unsatisfied check (`state.syndrome`) loses all alive sites.
//! - Scalar, deterministic, 100% bit-exact across all 5 ISA tiers (`nodes(T) == nodes(1)`).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const DEAD_RC: u8 = u8::MAX;
const INF_PLUS: u16 = u16::MAX;

#[derive(Default)]
struct G6RcScratch {
    rc4: Vec<u8>,
    min1: Vec<u8>,
    min2: Vec<u8>,
    arg1: Vec<u32>,
    rc_plus: Vec<u16>,
    locked: Vec<u32>,
    dirty_c: Vec<u32>,
    dirty_q: Vec<u32>,
    mark_c: Vec<u32>,
    mark_q: Vec<u32>,
    epoch: u32,
}

impl G6RcScratch {
    #[inline]
    fn prepare(&mut self, n: usize, m: usize) {
        if self.rc4.len() < n {
            self.rc4.resize(n, DEAD_RC);
            self.rc_plus.resize(n, INF_PLUS);
            self.mark_q.resize(n, 0);
        }
        if self.min1.len() < m {
            self.min1.resize(m, DEAD_RC);
            self.min2.resize(m, DEAD_RC);
            self.arg1.resize(m, u32::MAX);
            self.mark_c.resize(m, 0);
        }
        self.locked.clear();
        self.dirty_c.clear();
        self.dirty_q.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark_c.fill(0);
            self.mark_q.fill(0);
            self.epoch = 1;
        }
    }

    #[inline(always)]
    fn push_dirty_c(&mut self, c: usize) {
        if self.mark_c[c] != self.epoch {
            self.mark_c[c] = self.epoch;
            self.dirty_c.push(c as u32);
        }
    }

    #[inline(always)]
    fn push_dirty_q(&mut self, q: usize) {
        if self.mark_q[q] != self.epoch {
            self.mark_q[q] = self.epoch;
            self.dirty_q.push(q as u32);
        }
    }
}

thread_local! {
    static G6RC_SCRATCH: RefCell<G6RcScratch> = RefCell::new(G6RcScratch::default());
}

/// Active valid dual quarter-gap `g4 = 4 * eff_b - total_q4` and whether it comes from `D4` (`true`) or `D2` (`false`).
#[inline]
pub fn active_dual_g4(
    code: &CsrCode,
    state: &SearchState,
    wt: usize,
    budget: usize,
) -> Option<(i64, bool)> {
    let nw = code.n_words;
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    if state.d4_valid
        && state.d4_scratch.b0.len() >= nw
        && state.d4_scratch.b1.len() >= nw
        && state.d4_scratch.b2.len() >= nw
    {
        let g4 = 4 * (eff_b as i64) - state.d4_scratch.total;
        Some((g4, true))
    } else if state.used_bitboard_d2
        && state.completion_denom == 2
        && state.load_ge1.len() >= nw
        && state.load_ge2.len() >= nw
    {
        let g4 = 4 * (eff_b as i64) - 2 * state.completion_total;
        Some((g4, false))
    } else {
        None
    }
}

#[inline(always)]
fn compute_check_mins(code: &CsrCode, rc4: &[u8], c: usize) -> (u8, u32, u8) {
    let mut m1 = DEAD_RC;
    let mut a1 = u32::MAX;
    let mut m2 = DEAD_RC;
    for &q_u32 in code.hr(c) {
        let q = q_u32 as usize;
        let r = rc4[q];
        if r == DEAD_RC {
            continue;
        }
        if r < m1 {
            m2 = m1;
            m1 = r;
            a1 = q_u32;
        } else if r < m2 {
            m2 = r;
        }
    }
    (m1, a1, m2)
}

#[inline(always)]
fn check_has_alive(code: &CsrCode, rc4: &[u8], c: usize) -> bool {
    for &q_u32 in code.hr(c) {
        if rc4[q_u32 as usize] != DEAD_RC {
            return true;
        }
    }
    false
}

#[inline(always)]
fn compute_rc_plus(
    code: &CsrCode,
    state: &SearchState,
    rc4: &[u8],
    min1: &[u8],
    arg1: &[u32],
    min2: &[u8],
    q: usize,
) -> u16 {
    let base = rc4[q];
    if base == DEAD_RC {
        return INF_PLUS;
    }
    let mut acc = u16::from(base);
    let q_u32 = q as u32;
    for &c_u32 in code.g6rc_disjoint_checks(q) {
        let c = c_u32 as usize;
        if state.unsatisfied(c) {
            continue;
        }
        let partner = if arg1[c] == q_u32 { min2[c] } else { min1[c] };
        if partner == DEAD_RC {
            return INF_PLUS;
        }
        acc = acc.saturating_add(u16::from(partner));
    }
    acc
}

/// Core `+g6rc` / `+g6sc` fixpoint lock & certified `rc_plus` evaluator.
/// Returns `(PruneDecision, Option<g4>)`.
pub fn run_g6rc(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_lock: bool,
    save_scores: bool,
    trace_tag: &'static str,
) -> (PruneDecision, Option<i64>) {
    let Some((g4, is_d4)) = active_dual_g4(code, state, wt, budget) else {
        return (PruneDecision::Continue, None);
    };
    if g4 < 0 {
        state.set_trace_tag(trace_tag);
        return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
    }
    let max_g4 = if save_scores { 48 } else { 12 };
    if g4 < 1 || g4 > max_g4 || code.n == 0 || code.m == 0 {
        return (PruneDecision::Continue, Some(g4));
    }
    let g4_u16 = g4 as u16;
    let lock_gate = g4 <= 12;

    let (pruned, locked_sites) = G6RC_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.prepare(code.n, code.m);

        let nw = code.n_words;
        let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;
        for w in 0..nw {
            let free_w = state.free_mask[w];
            let alive_w = if use_u_alive {
                free_w & state.u_alive[w]
            } else {
                free_w
            };
            let base = w << 6;
            let lim = (code.n - base).min(64);
            if is_d4 {
                let b0 = state.d4_scratch.b0[w];
                let b1 = state.d4_scratch.b1[w];
                let b2 = state.d4_scratch.b2[w];
                for bit in 0..lim {
                    let q = base + bit;
                    if ((alive_w >> bit) & 1) == 0 {
                        sc.rc4[q] = DEAD_RC;
                    } else {
                        let l4 = (((b2 >> bit) & 1) << 2)
                            | (((b1 >> bit) & 1) << 1)
                            | ((b0 >> bit) & 1);
                        sc.rc4[q] = 4u8.saturating_sub(l4 as u8);
                    }
                }
            } else {
                // D2 bitboards (`load_ge1`, `load_ge2`) are thermometer-coded: load2 = l1 + l2 ∈ {0, 1, 2}.
                let g1 = state.load_ge1[w];
                let g2 = state.load_ge2[w];
                for bit in 0..lim {
                    let q = base + bit;
                    if ((alive_w >> bit) & 1) == 0 {
                        sc.rc4[q] = DEAD_RC;
                    } else {
                        let l2 = ((g1 >> bit) & 1) + ((g2 >> bit) & 1);
                        sc.rc4[q] = 4u8.saturating_sub((l2 * 2) as u8);
                    }
                }
            }
        }

        // Initial check scan using ground-truth `state.syndrome` (NEVER `state.ids`).
        for c in 0..code.m {
            if state.unsatisfied(c) {
                if !check_has_alive(code, &sc.rc4, c) {
                    return (true, Vec::new());
                }
            } else {
                let (m1, a1, m2) = compute_check_mins(code, &sc.rc4, c);
                sc.min1[c] = m1;
                sc.arg1[c] = a1;
                sc.min2[c] = m2;
            }
        }

        // Initial `rc_plus` pass over all alive sites.
        for q in 0..code.n {
            if sc.rc4[q] == DEAD_RC {
                sc.rc_plus[q] = INF_PLUS;
                continue;
            }
            let rp = compute_rc_plus(code, state, &sc.rc4, &sc.min1, &sc.arg1, &sc.min2, q);
            sc.rc_plus[q] = rp;
            if lock_gate && rp > g4_u16 {
                sc.rc4[q] = DEAD_RC;
                sc.rc_plus[q] = INF_PLUS;
                sc.locked.push(q as u32);
                for &c_u32 in code.vc(q) {
                    sc.push_dirty_c(c_u32 as usize);
                }
            }
        }

        // Fixpoint cascade via worklist.
        while !sc.dirty_c.is_empty() {
            // Bump epoch for next dirty_q/dirty_c round? Easier: pop from dirty_c clearing its mark!
            let mut c_idx = 0usize;
            while c_idx < sc.dirty_c.len() {
                let c = sc.dirty_c[c_idx] as usize;
                sc.mark_c[c] = 0;
                c_idx += 1;
                if state.unsatisfied(c) {
                    if !check_has_alive(code, &sc.rc4, c) {
                        return (true, Vec::new());
                    }
                } else {
                    let (m1, a1, m2) = compute_check_mins(code, &sc.rc4, c);
                    if m1 != sc.min1[c] || a1 != sc.arg1[c] || m2 != sc.min2[c] {
                        sc.min1[c] = m1;
                        sc.arg1[c] = a1;
                        sc.min2[c] = m2;
                        for &u_u32 in code.hr(c) {
                            let u = u_u32 as usize;
                            if sc.rc4[u] != DEAD_RC {
                                sc.push_dirty_q(u);
                            }
                        }
                    }
                }
            }
            sc.dirty_c.clear();

            let mut q_idx = 0usize;
            while q_idx < sc.dirty_q.len() {
                let q = sc.dirty_q[q_idx] as usize;
                sc.mark_q[q] = 0;
                q_idx += 1;
                if sc.rc4[q] == DEAD_RC {
                    continue;
                }
                let rp = compute_rc_plus(code, state, &sc.rc4, &sc.min1, &sc.arg1, &sc.min2, q);
                sc.rc_plus[q] = rp;
                if rp > g4_u16 {
                    sc.rc4[q] = DEAD_RC;
                    sc.rc_plus[q] = INF_PLUS;
                    sc.locked.push(q as u32);
                    for &c_u32 in code.vc(q) {
                        sc.push_dirty_c(c_u32 as usize);
                    }
                }
            }
            sc.dirty_q.clear();
        }

        if save_scores {
            if state.g6rc_plus.len() < code.n {
                state.g6rc_plus.resize(code.n, INF_PLUS);
            }
            state.g6rc_plus[..code.n].copy_from_slice(&sc.rc_plus[..code.n]);
            state.g6rc_g4 = g4;
            state.g6rc_valid = true;
        }

        if sc.locked.is_empty() {
            (false, Vec::new())
        } else {
            sc.locked.sort_unstable();
            (false, sc.locked.clone())
        }
    });

    if pruned {
        state.set_trace_tag(trace_tag);
        return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
    }

    if !locked_sites.is_empty() {
        if allow_lock {
            state.s1_unit_q.clear();
            state.s1_sat_q.clear();
            let mut blocked = 0usize;
            let mut zero_avail = false;
            for q_u32 in locked_sites {
                let q = q_u32 as usize;
                let w = q >> 6;
                let bit = 1u64 << (q & 63);
                if (state.free_mask[w] & bit) == 0 {
                    continue;
                }
                if !state.block_site_and_queue_unit(code, q) {
                    zero_avail = true;
                    break;
                }
                if state.u_alive_valid && w < state.u_alive.len() && (state.u_alive[w] & bit) != 0 {
                    state.u_alive[w] &= !bit;
                    state.u_alive_count -= 1;
                }
                if state.d4_valid && w < state.d4_scratch.b0.len() {
                    state.d4_scratch.b0[w] &= !bit;
                    state.d4_scratch.b1[w] &= !bit;
                    state.d4_scratch.b2[w] &= !bit;
                }
                if state.used_bitboard_d2 && w < state.load_ge1.len() {
                    state.load_ge1[w] &= !bit;
                    state.load_ge2[w] &= !bit;
                }
                blocked += 1;
            }
            let created_unit = !state.s1_unit_q.is_empty();
            state.s1_unit_q.clear();
            state.s1_sat_q.clear();
            if zero_avail || (state.u_alive_valid && state.u_alive_count == 0) {
                state.set_trace_tag(trace_tag);
                return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
            }
            if blocked > 0 && (created_unit || blocked >= 4) && state.g6rc_restarts < 2 {
                state.s1_need_full_scan = true;
                state.g6rc_restarts += 1;
                state.s18_rearm = true;
                state.prep_restart = true;
            }
        } else if state.u_alive_valid {
            for q_u32 in locked_sites {
                let q = q_u32 as usize;
                let w = q >> 6;
                let bit = 1u64 << (q & 63);
                if w < state.u_alive.len() && (state.u_alive[w] & bit) != 0 {
                    state.u_alive[w] &= !bit;
                    state.u_alive_count -= 1;
                }
                if state.d4_valid && w < state.d4_scratch.b0.len() {
                    state.d4_scratch.b0[w] &= !bit;
                    state.d4_scratch.b1[w] &= !bit;
                    state.d4_scratch.b2[w] &= !bit;
                }
                if state.used_bitboard_d2 && w < state.load_ge1.len() {
                    state.load_ge1[w] &= !bit;
                    state.load_ge2[w] &= !bit;
                }
            }
            if state.u_alive_count == 0 {
                state.set_trace_tag(trace_tag);
                return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
            }
        }
    }

    (PruneDecision::Continue, Some(g4))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_code(n: usize, rows: &[&[usize]]) -> CsrCode {
        let checks: Vec<BitVec> = rows
            .iter()
            .map(|r| BitVec::from_support(n, r).expect("bv"))
            .collect();
        let prob = SectorProblem {
            label: "g6rc_test".to_string(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn g6rc_disjoint_precompute_girth6_vs_4cycle() {
        // Girth-6: checks [0,1,2], [0,3,4], [0,5,6] share ONLY site 0 -> all 3 kept for site 0!
        let g6 = mk_code(7, &[&[0, 1, 2], &[0, 3, 4], &[0, 5, 6]]);
        assert_eq!(g6.g6rc_disjoint_checks(0), &[0, 1, 2]);

        // 4-cycle: checks [0,1,2] and [0,1,3] share {0,1}; check [0,4,5] is disjoint -> keeps [0, 2] for site 0!
        let c4 = mk_code(6, &[&[0, 1, 2], &[0, 1, 3], &[0, 4, 5]]);
        let disj = c4.g6rc_disjoint_checks(0);
        assert_eq!(disj, &[0, 2]);
        // Verify pairwise disjointness outside q=0!
        for i in 0..disj.len() {
            for j in (i + 1)..disj.len() {
                for &u in c4.hr(disj[i] as usize) {
                    if u != 0 {
                        assert!(!c4.hr(disj[j] as usize).contains(&u));
                    }
                }
            }
        }
    }

    #[test]
    fn g6rc_fixpoint_cascade_and_unsat_prune() {
        // Site 0 is in satisfied check c0=[0,1] (disj) and satisfied check c1=[0,2] (disj).
        // Site 0 is also in unsatisfied check c2=[0].
        // D4 loads: load4(0)=2 (rc4=2), load4(1)=2 (rc4=2), load4(2)=2 (rc4=2); total=11, budget=3 -> g4=1.
        // Plain RC lock cannot lock site 0 if g4=3, but with g4=3: rc_plus(0) = 2 + 2 + 2 = 6 > 3 -> locks site 0 -> c2 becomes empty -> Prune!
        let code = mk_code(4, &[&[0, 1], &[0, 2], &[0]]);
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b100; // check 2 unsat, checks 0 & 1 sat
        st.sw = 1;
        st.d4_valid = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b0[0] = 0;
        st.d4_scratch.b1[0] = 0b0111; // sites 0,1,2 have load4 = 2 -> rc4 = 2
        st.d4_scratch.b2[0] = 0;
        st.d4_scratch.total = 9; // budget=3 -> 4*3 - 9 = 3 (g4 = 3 > rc4[0] = 2!)
        let (dec, g4) = run_g6rc(&code, &mut st, 1, 3, true, true, "test");
        assert_eq!(g4, Some(3));
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Fractional)));
    }

    #[test]
    fn g6rc_never_locks_valid_witness_and_records_g6sc() {
        // Valid completion x = {0, 1, 3}:
        // c0=[0,1] (sat: 2 hits), c1=[0,3] (sat: 2 hits), c2=[1,2] (unsat: 1 hit), c3=[2,4] (sat), c4=[2,5] (sat).
        // D4 loads: load4 = 4 (tight) on {0,1,3}, load4 = 0 (rc4=4) on {2,4,5}.
        // Valid dual: y_c2 = 0? Set total = 10, budget = 3 -> g4 = 2 (sum_{x} rc4 = 0 <= 2!).
        // For site 2: rc4[2] = 4 > 2 -> locked! Sites {0,1,3} have rc_plus = 0 + 0 + 0 = 0 <= 2 -> preserved!
        let code = mk_code(6, &[&[0, 1], &[0, 3], &[1, 2], &[2, 4], &[2, 5]]);
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b00100; // check 2 unsat
        st.sw = 1;
        st.d4_valid = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b0[0] = 0;
        st.d4_scratch.b1[0] = 0;
        st.d4_scratch.b2[0] = 0b001011; // sites 0,1,3 tight (load4=4, rc4=0); 2,4,5 have rc4=4
        st.d4_scratch.total = 10; // budget=3 -> g4 = 12 - 10 = 2
        let (dec, g4) = run_g6rc(&code, &mut st, 1, 3, true, true, "test");
        assert_eq!(g4, Some(2));
        assert!(matches!(dec, PruneDecision::Continue));
        assert!(st.g6rc_valid);
        assert_eq!(st.g6rc_g4, 2);
        // Witness sites {0,1,3} MUST NOT be blocked!
        for &q in &[0usize, 1, 3] {
            assert!(!st.is_forbidden(q), "witness site {q} falsely locked");
            assert_eq!(st.g6rc_plus[q], 0);
        }
        // Site 2 (rc4=4 > g4=2) MUST be locked!
        assert!(st.is_forbidden(2));
    }

    #[test]
    fn g6rc_ignores_4cycle_overcounting_on_valid_witness() {
        // 4-cycle: c0=[0,1,2] and c1=[0,1,3] BOTH satisfied, sharing {0,1}!
        // Completion x = {0, 1} satisfies BOTH c0 and c1 using ONLY site 1 as partner!
        // Loads: rc4[0]=0, rc4[1]=2, rc4[2]=4, rc4[3]=4; g4=2 (exact for x={0,1}: 0+2 = 2 <= 2!).
        // Without 4-cycle disjointness filtering, naive sum would double-count rc4[1] twice (2+2=4 > 2) and falsely lock 0!
        // With g6rc_disjoint_checks(0) = [0], rc_plus[0] = 0 + 2 = 2 <= 2 -> site 0 is PRESERVED!
        let code = mk_code(5, &[&[0, 1, 2], &[0, 1, 3], &[0, 4]]);
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b100; // c2=[0,4] unsat; c0, c1 sat
        st.sw = 1;
        st.d4_valid = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b0[0] = 0;
        st.d4_scratch.b1[0] = 0b00010; // site 1: load4=2 (rc4=2)
        st.d4_scratch.b2[0] = 0b00001; // site 0: load4=4 (rc4=0)
        st.d4_scratch.total = 6; // budget=2 -> g4 = 8 - 6 = 2
        let (dec, _) = run_g6rc(&code, &mut st, 1, 2, true, true, "test");
        assert!(matches!(dec, PruneDecision::Continue));
        assert!(!st.is_forbidden(0), "4-cycle witness site 0 falsely locked!");
        assert!(!st.is_forbidden(1), "4-cycle witness site 1 falsely locked!");
        assert_eq!(st.g6rc_plus[0], 2);
    }
}
