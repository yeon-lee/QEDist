//! Wave 32 `W32-B4a` (`--w32-eq-flow` / `+w32eqflow`):
//! Monotone Pure-`H_X` Satisfied-Pair `EqFlow` `D4` Augmentation + Astra-LP Zero-Double-Count
//! Parity-Component Unused-Capacity Prune (`T_4 + sum_C E_C > 4 * B_eff`).
//!
//! Mathematical proof (100% pure `H_X`, zero double-counting):
//! 1. Builds a parity union-find (`x_u = y_{root(u)} ^ par(u)`) over all checks with `<= 2` alive
//!    sites in `A` (`0` sites + odd -> `Prune`; `1` site -> forced `0/1`; `2` sites -> `x_p ^ x_q = b`).
//! 2. **Phase 1 (Monotone Pure-`H_X` `EqFlow`):** When `d4_valid && (d4_pure_row_h || u_alive_valid)`
//!    and `(!s12_exact_wt || code.parity.even)`, collapses unsatisfied checks modulo `(root, par)`:
//!    - Empty odd collapsed check -> instant `Prune(Fractional)`.
//!    - Surviving odd collapsed check `XOR_{r in R} y_r = 1`: picks minimum-load `par == 0` twin
//!      `b_r in E_{r, 0}` for each `r in R`, adding `delta = min_{r in R} (4 - load4[b_r]) >= 1`
//!      to each `load4[b_r]` and `total += delta` (monotonically non-decreasing, preserves `d4_pure_row_h`!).
//! 3. **Phase 2 (Zero-Double-Count Unused-Capacity Identity):** Using the FINAL consistent `(T_4, load4)`:
//!    - Every valid completion `x ⊆ A` satisfies `4|x| = sum_{q in x} ell_q + sum_{q in x} (4 - ell_q)`.
//!    - All forced-`1` sites contribute `e_fixed = sum_{u forced 1} (4 - ell_u)` (single group!).
//!    - Each disjoint unfixed component `r` contributes at least
//!      `E_r = min(sum_{u in r, par=1} rc4[u], sum_{u in r, par=0} rc4[u])`.
//!    - If `T_4 + e_fixed + sum_r E_r > 4 * B_eff` -> **PRUNE IMMEDIATELY!**
//! - 100% pure portable Rust, deterministic (`gmt`, `gisa`, `gshd` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::w31_bounds_d4inh::top_k_sum_d4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_EQFLOW_N: usize = 4096;

#[derive(Default)]
struct EqFlowScratch {
    parent: Vec<u16>,
    par: Vec<u8>,
    fixed: Vec<i8>, // -1 = unfixed, 0 or 1 = fixed value of `y_root`
    alive_sites: Vec<u32>,
    // Per-root min-load `par == 0` representative for Phase 1 `EqFlow`.
    best_p0_site: Vec<u32>,
    best_p0_load: Vec<u8>,
    // Per-root unused-capacity sums for Phase 2.
    cost0: Vec<i64>,
    cost1: Vec<i64>,
    // Epoch scratch for collapsing unsatisfied checks mod 2.
    r_seen: Vec<u32>,
    r_par_cnt: Vec<u8>,
    r_epoch: u32,
    live_rs: Vec<usize>,
    unsat_c: Vec<u32>,
}

impl EqFlowScratch {
    #[inline]
    fn prepare(&mut self, n: usize) {
        if self.parent.len() < n {
            self.parent.resize(n, 0);
            self.par.resize(n, 0);
            self.fixed.resize(n, -1);
            self.best_p0_site.resize(n, u32::MAX);
            self.best_p0_load.resize(n, 5);
            self.cost0.resize(n, 0);
            self.cost1.resize(n, 0);
            self.r_seen.resize(n, 0);
            self.r_par_cnt.resize(n, 0);
        }
        self.alive_sites.clear();
        self.unsat_c.clear();
        self.live_rs.clear();
    }

    #[inline(always)]
    fn next_r_epoch(&mut self) -> u32 {
        self.r_epoch = self.r_epoch.wrapping_add(1);
        if self.r_epoch == 0 {
            self.r_seen.fill(0);
            self.r_epoch = 1;
        }
        self.r_epoch
    }

    #[inline]
    fn find(&mut self, mut x: usize) -> (usize, u8) {
        let mut p = 0u8;
        let mut cur = x;
        while self.parent[cur] as usize != cur {
            p ^= self.par[cur];
            cur = self.parent[cur] as usize;
        }
        let root = cur;
        let mut acc = p;
        while self.parent[x] as usize != root {
            let next = self.parent[x] as usize;
            let old_p = self.par[x];
            self.parent[x] = root as u16;
            self.par[x] = acc;
            acc ^= old_p;
            x = next;
        }
        (root, p)
    }

    /// Impose `x_p ^ x_q = rhs`. Returns `false` on contradiction.
    #[inline]
    fn unite_eq(&mut self, p: usize, q: usize, rhs: u8) -> bool {
        let (rp, pp) = self.find(p);
        let (rq, pq) = self.find(q);
        let rel = rhs ^ pp ^ pq;
        if rp == rq {
            return rel == 0;
        }
        let fp = self.fixed[rp];
        let fq = self.fixed[rq];
        if fp >= 0 && fq >= 0 {
            return ((fp as u8) ^ (fq as u8)) == rel;
        }
        if fp >= 0 {
            self.fixed[rq] = ((fp as u8) ^ rel) as i8;
            return true;
        }
        if fq >= 0 {
            self.fixed[rp] = ((fq as u8) ^ rel) as i8;
            return true;
        }
        // Keep smaller root index as parent for 100% deterministic tree shape.
        if rp < rq {
            self.parent[rq] = rp as u16;
            self.par[rq] = rel;
        } else {
            self.parent[rp] = rq as u16;
            self.par[rp] = rel;
        }
        true
    }

    /// Impose `x_p = val`. Returns `false` on contradiction.
    #[inline]
    fn fix_site(&mut self, p: usize, val: u8) -> bool {
        let (rp, pp) = self.find(p);
        let want = (val ^ pp) as i8;
        if self.fixed[rp] >= 0 {
            return self.fixed[rp] == want;
        }
        self.fixed[rp] = want;
        true
    }
}

thread_local! {
    static EQFLOW_SCRATCH: RefCell<EqFlowScratch> = RefCell::new(EqFlowScratch::default());
}

#[inline(always)]
fn is_alive(state: &SearchState, use_u_alive: bool, q: usize) -> bool {
    let w = q >> 6;
    let bit = 1u64 << (q & 63);
    let mut m = state.free_mask[w];
    if use_u_alive {
        m &= state.u_alive[w];
    }
    (m & bit) != 0
}

#[inline(always)]
fn get_d4_load(state: &SearchState, q: usize) -> u8 {
    let w = q >> 6;
    let bit = q & 63;
    let l = (((state.d4_scratch.b2[w] >> bit) & 1) << 2)
        | (((state.d4_scratch.b1[w] >> bit) & 1) << 1)
        | ((state.d4_scratch.b0[w] >> bit) & 1);
    l as u8
}

#[inline(always)]
fn set_d4_load(state: &mut SearchState, q: usize, val: u8) {
    let w = q >> 6;
    let bit = 1u64 << (q & 63);
    if (val & 1) != 0 {
        state.d4_scratch.b0[w] |= bit;
    } else {
        state.d4_scratch.b0[w] &= !bit;
    }
    if (val & 2) != 0 {
        state.d4_scratch.b1[w] |= bit;
    } else {
        state.d4_scratch.b1[w] &= !bit;
    }
    if (val & 4) != 0 {
        state.d4_scratch.b2[w] |= bit;
    } else {
        state.d4_scratch.b2[w] &= !bit;
    }
}

#[inline(always)]
fn get_d2_load4(state: &SearchState, q: usize) -> u8 {
    let w = q >> 6;
    let bit = q & 63;
    let l2 = ((state.load_ge1[w] >> bit) & 1) + ((state.load_ge2[w] >> bit) & 1);
    (l2 * 2) as u8
}

/// Run `W32-B4a` (`--w32-eq-flow` / `+w32eqflow`) post-`S18`/`D2` in `w6.rs::post_dual_w6`.
pub fn run_w32_eqflow(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    trace_tag: &'static str,
) -> PruneDecision {
    if state.sw <= 0 || code.n == 0 || code.m == 0 || code.n > MAX_EQFLOW_N {
        return PruneDecision::Continue;
    }
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    if eff_b == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let nw = code.n_words;
    let exact_wt_ok = !state.s12_exact_wt || code.parity.even;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw && exact_wt_ok;
    let can_use_d4 = state.d4_valid
        && (state.d4_pure_row_h || use_u_alive)
        && state.d4_scratch.total >= 0
        && exact_wt_ok;
    let can_use_d2 = !can_use_d4
        && state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0;
    let dual_pdep = (can_use_d4 || use_u_alive) && state.d4_prefix_dep;

    let decision = EQFLOW_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.prepare(code.n);

        // 1. Collect alive sites & initialize parity union-find on alive sites only.
        for w in 0..nw {
            let mut fm = state.free_mask[w];
            if use_u_alive {
                fm &= state.u_alive[w];
            }
            let base = w << 6;
            while fm != 0 {
                let bit = fm.trailing_zeros() as usize;
                fm &= fm - 1;
                let q = base + bit;
                if q >= code.n {
                    break;
                }
                sc.parent[q] = q as u16;
                sc.par[q] = 0;
                sc.fixed[q] = -1;
                sc.alive_sites.push(q as u32);
            }
        }
        if sc.alive_sites.is_empty() {
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        // 2. Scan checks for `|c ∩ A| <= 2` constraints (and collect unsatisfied checks).
        let mut any_eq = false;
        for c in 0..code.m {
            let unsat = state.unsatisfied(c);
            let mut cnt = 0usize;
            let mut s0 = 0usize;
            let mut s1 = 0usize;
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if is_alive(state, use_u_alive, q) {
                    if cnt == 0 {
                        s0 = q;
                    } else if cnt == 1 {
                        s1 = q;
                    }
                    cnt += 1;
                    if cnt > 2 {
                        break;
                    }
                }
            }
            if cnt == 0 {
                if unsat {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            } else if cnt == 1 {
                any_eq = true;
                if !sc.fix_site(s0, u8::from(unsat)) {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            } else if cnt == 2 {
                any_eq = true;
                if !sc.unite_eq(s0, s1, u8::from(unsat)) {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            } else if unsat {
                sc.unsat_c.push(c as u32);
            }
        }

        if !any_eq {
            return PruneDecision::Continue;
        }

        // 3. Phase 1: Collapse unsatisfied checks modulo `(root, par)` (catching empty-odd
        //    contradictions and collapsed unit fixes even when `!can_use_d4`, and performing
        //    monotone pure-`H_X` `EqFlow` `D4` augmentation when `can_use_d4`!).
        let mut d4_lifted = false;
        if !sc.unsat_c.is_empty() {
            if can_use_d4 {
                // Find minimum-load `par == 0` representative `best_p0_site[r]` for each unfixed root `r`.
                for idx in 0..sc.alive_sites.len() {
                    let q = sc.alive_sites[idx] as usize;
                    let (r, _) = sc.find(q);
                    sc.best_p0_site[r] = u32::MAX;
                    sc.best_p0_load[r] = 5;
                }
                for idx in 0..sc.alive_sites.len() {
                    let q = sc.alive_sites[idx] as usize;
                    let (r, p) = sc.find(q);
                    if sc.fixed[r] < 0 && p == 0 {
                        let l4 = get_d4_load(state, q);
                        if l4 < sc.best_p0_load[r] {
                            sc.best_p0_load[r] = l4;
                            sc.best_p0_site[r] = q as u32;
                        }
                    }
                }
            }

            let mut reps = [0usize; 16];
            for ci in 0..sc.unsat_c.len() {
                let c = sc.unsat_c[ci] as usize;
                let ep = sc.next_r_epoch();
                sc.live_rs.clear();
                let mut rhs = 1u8; // check `c` is unsatisfied!
                for &q_u32 in code.hr(c) {
                    let q = q_u32 as usize;
                    if !is_alive(state, use_u_alive, q) {
                        continue;
                    }
                    let (r, p) = sc.find(q);
                    if sc.fixed[r] >= 0 {
                        rhs ^= (sc.fixed[r] as u8) ^ p;
                    } else {
                        rhs ^= p;
                        if sc.r_seen[r] != ep {
                            sc.r_seen[r] = ep;
                            sc.r_par_cnt[r] = 1;
                            sc.live_rs.push(r);
                        } else {
                            sc.r_par_cnt[r] ^= 1;
                        }
                    }
                }
                let mut n_rem = 0usize;
                let mut overflow_rem = false;
                for i in 0..sc.live_rs.len() {
                    let r = sc.live_rs[i];
                    if sc.r_par_cnt[r] == 1 {
                        if n_rem < reps.len() {
                            reps[n_rem] = r;
                            n_rem += 1;
                        } else {
                            overflow_rem = true;
                            break;
                        }
                    }
                }
                if overflow_rem {
                    continue;
                }
                if n_rem == 0 {
                    if rhs != 0 {
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    continue;
                }
                if n_rem == 1 {
                    // Collapsed unit equation `y_{reps[0]} == rhs`!
                    sc.fixed[reps[0]] = rhs as i8;
                    if rhs == 0 {
                        continue;
                    }
                } else if rhs == 0 {
                    continue;
                }
                if !can_use_d4 {
                    continue;
                }
                // Surviving odd equation `XOR_{i=0..n_rem} y_{reps[i]} == 1`!
                // Pick minimum-load `par == 0` twin `b_i` for each `reps[i]`.
                let mut delta = 4u8;
                let mut ok = true;
                for i in 0..n_rem {
                    let r = reps[i];
                    let b_u32 = sc.best_p0_site[r];
                    if b_u32 == u32::MAX {
                        ok = false;
                        break;
                    }
                    let hr = 4u8.saturating_sub(get_d4_load(state, b_u32 as usize));
                    if hr < delta {
                        delta = hr;
                        if delta == 0 {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && delta >= 1 {
                    for i in 0..n_rem {
                        let r = reps[i];
                        let b = sc.best_p0_site[r] as usize;
                        let new_l = get_d4_load(state, b) + delta;
                        set_d4_load(state, b, new_l);
                        sc.best_p0_load[r] = new_l;
                    }
                    state.d4_scratch.total += i64::from(delta);
                    if use_u_alive {
                        // Clear IMMEDIATELY on first restricted lift so an early contradiction
                        // return on a later row can never leave `d4_pure_row_h == true`!
                        state.d4_pure_row_h = false;
                    }
                    d4_lifted = true;
                    // Refresh `best_p0_site` for unfixed components if another twin has smaller load.
                    for idx in 0..sc.alive_sites.len() {
                        let q = sc.alive_sites[idx] as usize;
                        let (r, p) = sc.find(q);
                        if sc.fixed[r] < 0 && p == 0 {
                            let l4 = get_d4_load(state, q);
                            if l4 < sc.best_p0_load[r] {
                                sc.best_p0_load[r] = l4;
                                sc.best_p0_site[r] = q as u32;
                            }
                        }
                    }
                }
            }

            if d4_lifted {
                let eff_b_cap = eff_b.min(sc.alive_sites.len());
                // Re-check `Top-b` immediately after monotone `EqFlow`!
                let mut n4 = 0usize;
                let mut n3 = 0usize;
                let mut n2 = 0usize;
                let mut n1 = 0usize;
                for w in 0..nw {
                    let mut fm = state.free_mask[w];
                    if use_u_alive {
                        fm &= state.u_alive[w];
                    }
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
                if top_k_sum_d4(eff_b_cap, n4, n3, n2, n1) < state.d4_scratch.total {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            }
        }

        // 4. Phase 2: Exact zero-double-count unused-capacity prune using FINAL consistent `(T_4, load4)`!
        let eff_b_cap = eff_b.min(sc.alive_sites.len());
        let t4: i64 = if can_use_d4 {
            state.d4_scratch.total
        } else if can_use_d2 {
            2i64.saturating_mul(state.completion_total)
        } else {
            0
        };

        let ep_c = sc.next_r_epoch();
        sc.live_rs.clear();
        let mut e_fixed = 0i64;
        for idx in 0..sc.alive_sites.len() {
            let q = sc.alive_sites[idx] as usize;
            let (r, p) = sc.find(q);
            let l4 = if can_use_d4 {
                get_d4_load(state, q)
            } else if can_use_d2 {
                get_d2_load4(state, q)
            } else {
                0
            };
            let rc = i64::from(4u8.saturating_sub(l4));
            if sc.fixed[r] >= 0 {
                let x_val = (sc.fixed[r] as u8) ^ p;
                if x_val == 1 {
                    e_fixed += rc;
                }
            } else {
                if sc.r_seen[r] != ep_c {
                    sc.r_seen[r] = ep_c;
                    sc.cost0[r] = 0;
                    sc.cost1[r] = 0;
                    sc.live_rs.push(r);
                }
                if p == 1 {
                    sc.cost0[r] += rc; // when y_r = 0, x_q = 1
                } else {
                    sc.cost1[r] += rc; // when y_r = 1, x_q = 1
                }
            }
        }

        let mut unused_lb = e_fixed;
        for i in 0..sc.live_rs.len() {
            let r = sc.live_rs[i];
            unused_lb += sc.cost0[r].min(sc.cost1[r]);
        }

        if t4.saturating_add(unused_lb) > 4i64 * (eff_b_cap as i64) {
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        PruneDecision::Continue
    });

    if !matches!(decision, PruneDecision::Continue) {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
    }
    decision
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_code(n: usize, checks: &[&[usize]]) -> CsrCode {
        let prob = SectorProblem {
            label: "w32_eqflow_test".to_string(),
            sector: Sector::Z,
            n,
            checks: checks
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn eqflow_phase1_bypasses_b2_via_twin_and_phase2_unused_cap_prunes() {
        // Phase 1 test (100% realizable incoming D4!):
        // Sites 0..5 (even code since `c0 ^ c2 = all-1s` -> use `wt = 2, budget = 2` so `eff_b = 2`!):
        //   c0 = [0, 1] (sat -> x_0 == x_1, twin pair!)
        //   c1 = [0, 2, 3] (unsat)
        //   c2 = [2, 3, 4] (sat)
        //   Incoming D4 = `2*c1 + 2*(c1 ^ c2) = 2*[0, 2, 3] + 2*[0, 4]`:
        //   load4[0] = 4 (B_2!), load4[1] = 0, load4[2] = 2, load4[3] = 2, load4[4] = 2, `T_4 = 4`!
        //   With EqFlow Phase 1: `y_0` has twin `1` (`load4 = 0`), sites 2, 3 have `load4 = 2` ->
        //   adds `delta = 2` to `{1, 2, 3}` and `total += 2` (4 -> 6)!
        let code = mk_code(5, &[&[0, 1], &[0, 2, 3], &[2, 3, 4]]);
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b010; // c1 unsat
        st.sw = 1;
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b1[0] = (1 << 2) | (1 << 3) | (1 << 4); // sites 2, 3, 4: load4 = 2
        st.d4_scratch.b2[0] = 1 << 0; // site 0: load4 = 4 (B_2!), site 1: load4 = 0!
        st.d4_scratch.total = 4; // budget = 2, wt = 2 -> eff_b = 2 -> 4*2 = 8

        let dec = run_w32_eqflow(&code, &mut st, 2, 2, "test_eq1");
        assert!(matches!(dec, PruneDecision::Continue));
        assert_eq!(st.d4_scratch.total, 6, "EqFlow must lift total 4 -> 6 via twin 1");
        assert_eq!(get_d4_load(&st, 1), 2);
        assert!(st.d4_pure_row_h, "EqFlow without u_alive is 100% pure H_X");

        // Regression test: restricted (`use_u_alive = true`) lift followed by early contradiction
        // on a genuinely REACHABLE search state (site 4 selected & blocked -> c2, c3 unsat)
        // MUST immediately clear `state.d4_pure_row_h = false` before returning Prune!
        let code_r = mk_code(5, &[&[0, 1], &[2, 3], &[0, 2, 3, 4], &[0, 1, 2, 3, 4]]);
        let mut st_r = SearchState::new(&code_r, 6);
        st_r.block_site(&code_r, 4);
        st_r.flip_add(&code_r, 4, false); // c2 & c3 unsat, c0 & c1 sat!
        st_r.d4_valid = true;
        st_r.d4_pure_row_h = true;
        st_r.u_alive_valid = true;
        st_r.u_alive = st_r.free_mask.clone();
        st_r.d4_scratch.ensure_words(code_r.n_words);
        st_r.d4_scratch.total = 0;
        let dec_r = run_w32_eqflow(&code_r, &mut st_r, 1, 4, "test_eq_early");
        assert!(matches!(dec_r, PruneDecision::Prune(PruneReason::Fractional)));
        assert!(
            !st_r.d4_pure_row_h,
            "restricted lift before early contradiction must clear d4_pure_row_h"
        );

        // Phase 2 zero-double-count unused-capacity test (100% realizable incoming D4!):
        // Sites 0..7 (site 6 isolated -> non-even code):
        //   c0 = [0, 1] (unsat), c1 = [2, 3] (unsat), c2 = [3, 4] (sat -> x_3==x_4), c3 = [2, 5] (sat -> x_2==x_5).
        //   Realizable incoming D4 = `4*c0 + 4*c1` (disjoint!):
        //   load4[0]=load4[1]=load4[2]=load4[3]=4, load4[4]=load4[5]=0, `T_4 = 8`.
        //   - At `budget = 2` (`4*2 = 8`): `T_4 = 8 <= 8` and `Top-2 = 8 >= 8` (naive D4 cannot prune!),
        //     yet component `{2,3,4,5}` has `cost0 = rc[3]+rc[4] = 4`, `cost1 = rc[2]+rc[5] = 4`,
        //     so `T_4 + unused_lb = 8 + 4 = 12 > 8` -> PRUNE!
        //   - At `budget = 3` (`4*3 = 12`): `T_4 + unused_lb = 12 <= 12` -> CONTINUE (valid wt-3 `{0, 2, 5}`)!
        let code2 = mk_code(7, &[&[0, 1], &[2, 3], &[3, 4], &[2, 5]]);
        let mut st2 = SearchState::new(&code2, 8);
        st2.syndrome[0] = 0b0011; // c0, c1 unsat
        st2.sw = 2;
        st2.d4_valid = true;
        st2.d4_pure_row_h = true;
        st2.d4_scratch.ensure_words(code2.n_words);
        st2.d4_scratch.b2[0] = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3);
        st2.d4_scratch.total = 8;

        let dec2_p = run_w32_eqflow(&code2, &mut st2, 1, 2, "test_eq2_prune");
        assert!(matches!(dec2_p, PruneDecision::Prune(PruneReason::Fractional)));
        let dec2_k = run_w32_eqflow(&code2, &mut st2, 1, 3, "test_eq2_keep");
        assert!(matches!(dec2_k, PruneDecision::Continue));
        // Overflow guard: huge budget must never wrap negative and false-prune (32/64-bit portable)!
        let dec2_big = run_w32_eqflow(&code2, &mut st2, 1, usize::MAX, "test_eq2_big");
        assert!(matches!(dec2_big, PruneDecision::Continue));
    }

    #[test]
    fn eqflow_end_to_end_exact_parity_and_mt_determinism_vs_p0() {
        let prob = SectorProblem {
            label: "w32_eqflow_e2e_ext16".to_string(),
            sector: Sector::Z,
            n: 16,
            checks: vec![
                BitVec::from_support(16, &[1, 3, 5, 7, 9, 11, 13, 15]).unwrap(),
                BitVec::from_support(16, &[2, 3, 6, 7, 10, 11, 14, 15]).unwrap(),
                BitVec::from_support(16, &[4, 5, 6, 7, 12, 13, 14, 15]).unwrap(),
                BitVec::from_support(16, &[8, 9, 10, 11, 12, 13, 14, 15]).unwrap(),
                BitVec::from_support(
                    16,
                    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                )
                .unwrap(),
            ],
            stabilizers: vec![
                BitVec::from_support(16, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(16, &[4, 5, 6, 7]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        for cutoff in [3usize, 4] {
            let mut cfg1 = crate::state::SolverConfig::default();
            cfg1.cutoff = cutoff;
            cfg1.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg1).unwrap();
            let r_t1 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w32eqflow",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w32eqflow",
                &prob,
                &cfg4,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_t1.status, "cutoff={cutoff}");
            assert_eq!(r_t1.status, r_t4.status, "cutoff={cutoff}");
            if cutoff == 3 {
                assert_eq!(r_t1.status, crate::state::SearchStatus::Excluded);
                assert_eq!(r_t1.stats.nodes, r_t4.stats.nodes, "nodes(4) == nodes(1)");
            } else {
                assert_eq!(r_t1.status, crate::state::SearchStatus::Witness);
                assert_eq!(r_t1.witness.as_ref().expect("wt-4 witness").weight, 4);
            }
        }
    }
}
