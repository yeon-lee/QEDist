//! Wave 34 Pillar `W34-B3` (`--w34-rc-branch` / `+w34rcbranch` & `--w34-d4pair` / `+w34d4pair`):
//! 100% Stateless `gmt`-Safe Exponential-`rc4` Check Selector & Two-Site `D4` Failed-Literal Blocker!
//!
//! Strictly implements `docs/proposals/code/w34/w34_turnkey_spec.md §2 (W34-B3)` + `#90` guard #2:
//! - **100% Stateless per Node (`gmt` work-stealing safe!):** ZERO worker-local conflict counters
//!   or history tables that could diverge between `-t 1` and `-t 4` under dynamic work-stealing.
//! - **`+w34rcbranch` (`select_check_w34_rcbranch`):**
//!   - Runs when `minavail >= 3 && wt >= 2 && (d4_valid || used_bitboard_d2) && !u_alive_valid`.
//!   - Scans unsatisfied checks `row` in `&state.ids[..state.unsat_count]` with
//!     `avail_deg <= max_deg` (`minavail` on ASYM `|Aut| == 1` to avoid widening degree;
//!     `(minavail + 1).min(10)` on symmetric codes!).
//!   - Scores each live site `q in row ∩ free_mask` by exact exponential subtree weight:
//!     `rc > g4 => 0`, `rc == g4 => 1`, else `[32, 18, 10, 5, 2][rc]`.
//!   - Deterministic tie-break: `argmin (sum_weight, avail_deg, row)`.
//! - **`+w34d4pair` (`run_w34_d4pair`):**
//!   - Strictly sums `a_{qp} = sum_{j: q,p in u_j} lambda_j` ONLY over **verified odd `row(H_X)`
//!     parity equations** (`c in U` or `H_{c1} ^ H_{c2}` with `c1 in U, c2 ∉ U`!) satisfying
//!     `load[q] = sum_{j: q in u_j} lambda_j <= 4` and `(!state.s12_exact_wt || code.parity.even)`.
//!   - **Exact Odd-Parity Pair Theorem (`#90` verified):** If a valid completion `x` (`|x| <= B_eff`)
//!     contains BOTH `q` and `p`, then for every odd equation `u_j` containing `{q, p}`,
//!     `|x ∩ u_j|` is odd and `>= 2`, hence `>= 3` (`|x ∩ u_j| - 1 >= 2`), giving:
//!     `4 * |x| >= L + r_q + r_p + 2 * a_{qp}`!
//!   - For each candidate site `q` on up to 2 shortest unsatisfied checks, if `r_q > gap4` OR there
//!     exists a satisfied check `h in code.vc(q)` (which becomes ODD upon selecting `q`) such that
//!     EVERY live `p in (h ∩ F) \ {q}` satisfies `r_q + r_p + 2 * a_{qp} > gap4`, then `q` is a
//!     **100% certified parent-wide failed literal** (pure `H_X`, ZERO prefix/coset dependence)!
//! - 100% pure portable safe Rust (`0` `unsafe`, zero AVX-512 intrinsics).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::w30_g6rc::active_dual_g4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const EXP_WEIGHT: [u32; 5] = [32, 18, 10, 5, 2];
const MAX_PACK_EQS: usize = 64;

#[inline(always)]
fn site_rc4_current(state: &SearchState, is_d4: bool, q: usize) -> u8 {
    let w = q >> 6;
    let bit = q & 63;
    if is_d4 {
        let l4 = (((state.d4_scratch.b2[w] >> bit) & 1) << 2)
            | (((state.d4_scratch.b1[w] >> bit) & 1) << 1)
            | ((state.d4_scratch.b0[w] >> bit) & 1);
        4u8.saturating_sub(l4 as u8)
    } else {
        let l2 = ((state.load_ge1[w] >> bit) & 1) + ((state.load_ge2[w] >> bit) & 1);
        4u8.saturating_sub((l2 * 2) as u8)
    }
}

#[inline(always)]
fn check_avail_deg(code: &CsrCode, state: &SearchState, row: usize) -> usize {
    if code.single_word_checks {
        state.avail_word(code, row).count_ones() as usize
    } else {
        let mut d = 0usize;
        for &q_u32 in code.hr(row) {
            let q = q_u32 as usize;
            if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                d += 1;
            }
        }
        d
    }
}

/// Wave 34 `W34-B3a` (`--w34-rc-branch` / `+w34rcbranch`):
/// 100% stateless exponential-`rc4` expected-subtree-size check selector!
/// Returns `Some(best_row)` when an active `D4`/`D2` dual yields a deterministic choice.
#[inline]
pub fn select_check_w34_rcbranch(
    code: &CsrCode,
    state: &SearchState,
    wt: usize,
    budget: usize,
    minavail: usize,
) -> Option<usize> {
    if minavail < 3 || wt < 2 || state.sw <= 0 || state.u_alive_valid {
        return None;
    }
    let (g4, is_d4) = active_dual_g4(code, state, wt, budget)?;
    if g4 < 0 || g4 > 16 || (state.s12_exact_wt && !code.parity.even) {
        return None;
    }

    // Keep ASYM (`|Aut| == 1`) strictly within `avail_deg == minavail`; allow `+1` (capped `<= 10`)
    // on symmetric codes where `rc4 >= 2` children prune immediately via `+w34ancd4`!
    let max_deg = if code.generators.is_empty() {
        minavail
    } else {
        (minavail + 1).min(10)
    };

    let mut best_row: Option<usize> = None;
    let mut best_key = (u32::MAX, usize::MAX, usize::MAX);

    for wi in 0..code.m_words {
        let mut sb = state.syndrome[wi];
        let base = wi << 6;
        while sb != 0 {
            let bit = sb.trailing_zeros() as usize;
            sb &= sb - 1;
            let row = base + bit;
            if row >= code.m {
                break;
            }
            let deg = check_avail_deg(code, state, row);
            if deg < minavail || deg > max_deg {
                continue;
            }
            let mut score = 0u32;
            for &q_u32 in code.hr(row) {
                let q = q_u32 as usize;
                if ((state.free_mask[q >> 6] >> (q & 63)) & 1) == 0 {
                    continue;
                }
                let rc = site_rc4_current(state, is_d4, q);
                let r_i64 = i64::from(rc);
                if r_i64 > g4 {
                    continue;
                } else if r_i64 == g4 {
                    score = score.saturating_add(1);
                } else {
                    score = score.saturating_add(EXP_WEIGHT[(rc as usize).min(4)]);
                }
            }
            let key = (score, deg, row);
            if key < best_key {
                best_key = key;
                best_row = Some(row);
            }
        }
    }
    best_row
}

struct D4PairScratch {
    /// Explicit verified odd-`row(H_X)` packing load `load[q] in 0..=4` (stamped by `epoch`).
    load_mark: Vec<u32>,
    load_val: Vec<u8>,
    /// Bitmask of packed odd equations `0..64` containing site `q` (stamped by `epoch`).
    eq_mask: Vec<u64>,
    eq_lam: [u8; MAX_PACK_EQS],
    epoch: u32,
    u_list: Vec<(usize, usize)>,
    cands: Vec<u32>,
    killed: Vec<u32>,
    tmp_sites: Vec<u32>,
}

impl Default for D4PairScratch {
    fn default() -> Self {
        Self {
            load_mark: Vec::new(),
            load_val: Vec::new(),
            eq_mask: Vec::new(),
            eq_lam: [0u8; MAX_PACK_EQS],
            epoch: 0,
            u_list: Vec::new(),
            cands: Vec::new(),
            killed: Vec::new(),
            tmp_sites: Vec::new(),
        }
    }
}

impl D4PairScratch {
    #[inline]
    fn prepare(&mut self, n: usize) -> u32 {
        if self.load_mark.len() < n {
            self.load_mark.resize(n, 0);
            self.load_val.resize(n, 0);
            self.eq_mask.resize(n, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.load_mark.fill(0);
            self.epoch = 1;
        }
        self.u_list.clear();
        self.cands.clear();
        self.killed.clear();
        self.epoch
    }

    #[inline(always)]
    fn get_load(&self, ep: u32, q: usize) -> u8 {
        if self.load_mark[q] == ep {
            self.load_val[q]
        } else {
            0
        }
    }

    #[inline(always)]
    fn get_mask(&self, ep: u32, q: usize) -> u64 {
        if self.load_mark[q] == ep {
            self.eq_mask[q]
        } else {
            0
        }
    }

    #[inline(always)]
    fn add_eq_site(&mut self, ep: u32, q: usize, lam: u8, eq_bit: u64) {
        if self.load_mark[q] != ep {
            self.load_mark[q] = ep;
            self.load_val[q] = lam;
            self.eq_mask[q] = eq_bit;
        } else {
            self.load_val[q] += lam;
            self.eq_mask[q] |= eq_bit;
        }
    }
}

thread_local! {
    static D4PAIR_SCRATCH: RefCell<D4PairScratch> = RefCell::new(D4PairScratch::default());
}

/// Wave 34 `W34-B3b` (`--w34-d4pair` / `+w34d4pair`):
/// Pure-`H_X`, 100% stateless `gmt`-safe Two-Site `D4` Failed-Literal Blocker!
/// Uses ONLY explicitly verified odd `row(H_X)` equations (`#90` guard #2).
pub fn run_w34_d4pair(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_lock: bool,
    trace_tag: &'static str,
) -> PruneDecision {
    if !allow_lock
        || state.sw <= 0
        || code.n == 0
        || code.m == 0
        || (state.s12_exact_wt && !code.parity.even)
    {
        return PruneDecision::Continue;
    }
    let b_cap = budget.min(code.n);
    let eff_b =
        b_cap.saturating_sub(usize::from(code.parity.even && ((wt ^ b_cap) & 1) != 0));
    if eff_b == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let (pruned, killed) = D4PAIR_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        let ep = sc.prepare(code.n);

        // 1. Collect unsatisfied checks `U` via ground-truth `state.syndrome` bitscan,
        //    sorted by ascending `(avail_deg, row)`.
        for wi in 0..code.m_words {
            let mut sb = state.syndrome[wi];
            let base = wi << 6;
            while sb != 0 {
                let bit = sb.trailing_zeros() as usize;
                sb &= sb - 1;
                let row = base + bit;
                if row >= code.m {
                    break;
                }
                let deg = check_avail_deg(code, state, row);
                if deg == 0 {
                    return (true, Vec::new());
                }
                sc.u_list.push((deg, row));
            }
        }
        if sc.u_list.is_empty() {
            return (false, Vec::new());
        }
        sc.u_list.sort_unstable();

        // 2. Build explicit verified pure-`row(H_X)` odd-equation quarter-price packing
        //    `sum_{j: q in u_j} lambda_j <= 4` (`L = sum lambda_j`)!
        //    First pack direct unsatisfied checks `c in U` with greedy `lam = min(4 - max_load)`!
        let mut n_eqs = 0usize;
        let mut total_l = 0i64;
        for idx in 0..sc.u_list.len() {
            if n_eqs >= MAX_PACK_EQS {
                break;
            }
            let c = sc.u_list[idx].1;
            let mut max_l = 0u8;
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if ((state.free_mask[q >> 6] >> (q & 63)) & 1) == 0 {
                    continue;
                }
                let l = sc.get_load(ep, q);
                if l > max_l {
                    max_l = l;
                    if max_l == 4 {
                        break;
                    }
                }
            }
            let avail = 4u8.saturating_sub(max_l);
            if avail == 0 {
                continue;
            }
            let eq_bit = 1u64 << n_eqs;
            sc.eq_lam[n_eqs] = avail;
            n_eqs += 1;
            total_l += i64::from(avail);
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if ((state.free_mask[q >> 6] >> (q & 63)) & 1) == 0 {
                    continue;
                }
                sc.add_eq_site(ep, q, avail, eq_bit);
            }
        }

        // Also try packing up to `MAX_PACK_EQS - n_eqs` verified 2-check odd `row(H_X)` cuts
        // `u = H_{c1} ^ H_{c2}` (c1 unsat blocked at load 4, c2 sat cancelling a load-4 site)!
        for idx in 0..sc.u_list.len().min(24) {
            if n_eqs >= MAX_PACK_EQS {
                break;
            }
            let c1 = sc.u_list[idx].1;
            let mut sat_q = None;
            for &q_u32 in code.hr(c1) {
                let q = q_u32 as usize;
                if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 && sc.get_load(ep, q) == 4 {
                    sat_q = Some(q);
                    break;
                }
            }
            let Some(pq) = sat_q else {
                continue;
            };
            let mut tried = 0usize;
            for &c2_u32 in code.vc(pq) {
                let c2 = c2_u32 as usize;
                if c2 == c1 || state.unsatisfied(c2) {
                    continue;
                }
                tried += 1;
                if tried > 3 {
                    break;
                }
                // Build symmetric difference `(c1 ^ c2) ∩ free_mask` into `sc.tmp_sites`.
                sc.tmp_sites.clear();
                let r1 = code.hr(c1);
                let r2 = code.hr(c2);
                let (mut i1, mut i2) = (0usize, 0usize);
                while i1 < r1.len() && i2 < r2.len() {
                    let a = r1[i1];
                    let b = r2[i2];
                    if a == b {
                        i1 += 1;
                        i2 += 1;
                    } else if a < b {
                        let q = a as usize;
                        if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                            sc.tmp_sites.push(a);
                        }
                        i1 += 1;
                    } else {
                        let q = b as usize;
                        if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                            sc.tmp_sites.push(b);
                        }
                        i2 += 1;
                    }
                }
                while i1 < r1.len() {
                    let a = r1[i1];
                    let q = a as usize;
                    if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                        sc.tmp_sites.push(a);
                    }
                    i1 += 1;
                }
                while i2 < r2.len() {
                    let b = r2[i2];
                    let q = b as usize;
                    if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                        sc.tmp_sites.push(b);
                    }
                    i2 += 1;
                }
                if sc.tmp_sites.is_empty() {
                    // Empty odd `row(H_X)` cut -> instant exact prune!
                    return (true, Vec::new());
                }
                let mut max_l = 0u8;
                for &q_u32 in &sc.tmp_sites {
                    let l = sc.get_load(ep, q_u32 as usize);
                    if l > max_l {
                        max_l = l;
                        if max_l == 4 {
                            break;
                        }
                    }
                }
                let avail = 4u8.saturating_sub(max_l);
                if avail == 0 {
                    continue;
                }
                let eq_bit = 1u64 << n_eqs;
                sc.eq_lam[n_eqs] = avail;
                n_eqs += 1;
                total_l += i64::from(avail);
                for idx_t in 0..sc.tmp_sites.len() {
                    let q = sc.tmp_sites[idx_t] as usize;
                    sc.add_eq_site(ep, q, avail, eq_bit);
                }
                break;
            }
        }

        let gap4 = 4i64 * (eff_b as i64) - total_l;
        if gap4 < 0 {
            return (true, Vec::new());
        }
        if gap4 >= 8 || n_eqs == 0 {
            return (false, Vec::new());
        }

        // 3. Collect candidate branch sites from the top 2 shortest unsatisfied checks.
        for idx in 0..sc.u_list.len().min(2) {
            let c = sc.u_list[idx].1;
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                    sc.cands.push(q_u32);
                }
            }
        }
        sc.cands.sort_unstable();
        sc.cands.dedup();

        // 4. Test each candidate `q`: if `r_q > gap4` OR some satisfied `h in vc(q)` has
        //    `r_q + r_p + 2 * a_{qp} > gap4` for EVERY live `p in (h ∩ F) \ {q}`, `q` is DEAD!
        for idx in 0..sc.cands.len() {
            let q_u32 = sc.cands[idx];
            let q = q_u32 as usize;
            let rq = i64::from(4u8.saturating_sub(sc.get_load(ep, q)));
            if rq > gap4 {
                sc.killed.push(q_u32);
                continue;
            }
            let mq = sc.get_mask(ep, q);
            let mut is_dead = false;
            for &h_u32 in code.vc(q) {
                let h = h_u32 as usize;
                if state.unsatisfied(h) {
                    continue;
                }
                // `h` becomes ODD upon including `q`, so any completion must pick >= 1 live `p != q` in `h`!
                let mut any_surviving_p = false;
                for &p_u32 in code.hr(h) {
                    if p_u32 == q_u32 {
                        continue;
                    }
                    let p = p_u32 as usize;
                    if ((state.free_mask[p >> 6] >> (p & 63)) & 1) == 0 {
                        continue;
                    }
                    let rp = i64::from(4u8.saturating_sub(sc.get_load(ep, p)));
                    let mut shared = mq & sc.get_mask(ep, p);
                    let mut a_qp = 0i64;
                    while shared != 0 {
                        let ei = shared.trailing_zeros() as usize;
                        shared &= shared - 1;
                        a_qp += i64::from(sc.eq_lam[ei]);
                    }
                    if rq + rp + 2 * a_qp <= gap4 {
                        any_surviving_p = true;
                        break;
                    }
                }
                if !any_surviving_p {
                    is_dead = true;
                    break;
                }
            }
            if is_dead {
                sc.killed.push(q_u32);
            }
        }

        if sc.killed.is_empty() {
            (false, Vec::new())
        } else {
            (false, sc.killed.clone())
        }
    });

    if pruned {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    if !killed.is_empty() {
        state.s1_unit_q.clear();
        state.s1_sat_q.clear();
        let mut zero_avail = false;
        let mut blocked = 0usize;
        for q_u32 in killed {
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
                state.u_alive_count = state.u_alive_count.saturating_sub(1);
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
        if zero_avail {
            state.set_trace_tag(trace_tag);
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        if state.u_alive_valid && state.u_alive_count == 0 {
            if state.d4_prefix_dep {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            state.set_trace_tag(trace_tag);
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        if (created_unit || blocked > 0) && state.g6rc_restarts < 2 {
            state.g6rc_restarts = state.g6rc_restarts.saturating_add(1);
            state.s1_need_full_scan = true;
            state.s18_rearm = true;
            state.prep_restart = true;
        } else if blocked > 0 {
            state.s1_need_full_scan = true;
        }
    }

    PruneDecision::Continue
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn d4pair_kills_zero_rc_literal_via_2_a_qp_odd_parity_bonus() {
        // Construct an explicit `r_q = r_p = 0` odd-parity pair kill!
        // `n = 6`:
        //   c0 = [0, 1, 2, 5] (unsat after selecting site 5 -> `lambda(c0) = 4`, `L = 4`!)
        //   c1 = [0, 1]       (sat! Contains `{0, 1}` ONLY — both inside `c0`!)
        // At `budget = 2` (`4 * 2 = 8`, `gap4 = 8 - 4 = 4`):
        //   - Sites `0, 1, 2` have `load = 4` (`rc4 = 0`!).
        //   - Standard RC (`rc4[0] + rc4[1] = 0 <= 4`) CANNOT kill `0` or `1`!
        //   - Yet if `0` is chosen, sat check `c1 = [0, 1]` forces `p = 1`, which shares `c0`
        //     (`lambda = 4`) with `0` -> `a_{0,1} = 4`, so `r_0 + r_1 + 2 * a_{0,1} = 0 + 0 + 8 = 8 > gap4 = 4`!
        //     (Because `{0, 1}` in `c0` forces a 3rd site in `c0`, requiring weight `>= 3 > 2`!)
        //   - `+w34d4pair` MUST kill BOTH `0` and `1` (leaving only `2` in `c0`)!
        let prob = SectorProblem {
            label: "w34_d4pair_2aqp".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: vec![
                BitVec::from_support(6, &[0, 1, 2, 5]).unwrap(),
                BitVec::from_support(6, &[0, 1]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 8);
        st.block_site(&code, 5);
        st.flip_add(&code, 5, false);

        let dec = run_w34_d4pair(&code, &mut st, 1, 2, true, "test_d4pair");
        assert!(matches!(dec, PruneDecision::Continue));
        assert!(st.is_forbidden(0), "site 0 must be killed by 2*a_qp = 8 > gap4 = 4!");
        assert!(st.is_forbidden(1), "site 1 must be killed by 2*a_qp = 8 > gap4 = 4!");
        assert!(!st.is_forbidden(2), "site 2 (wt-1 completion {{2}}) must remain alive!");
    }

    #[test]
    fn rcbranch_and_d4pair_end_to_end_exact_parity_and_mt_determinism_vs_p0() {
        let prob = SectorProblem {
            label: "w34_branch_e2e_ext16".to_string(),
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
                "w28-base+w34rcbranch+w34d4pair",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w34rcbranch+w34d4pair",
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
