//! Wave 34 Pillar `W34-B4b` (`--w34-lowk-cut` / `+w34lowk`):
//! Priced Disjoint Dual-Coset Representative Packing for Low-`k` Codes (`1 <= dual_k <= 18`)!
//!
//! Strictly implements `docs/proposals/code/w34/w34_turnkey_spec.md §2 (W34-B4 #2)` & `astra_w34_lp §3`:
//! - Targets `684-4-63` (`k = 4`, `102.65h`), `open_684` (`k = 12`, `129.6h`), `684-14-54` (`k = 14`),
//!   `406/558/620` (`k = 8, 12, 14`), `640` (`k = 16`), `bb_2880` (`k = 12`)!
//! - Precomputes ONCE per `W6Protocol::new` up to `MAX_REPS = 16` **globally pairwise-disjoint**
//!   sparse representatives `L_{u,j} = u^T D ^ a_j^T H_X` per dual direction `u` by solving the
//!   exact GF(2) disjointness system `H_{:, T}^T a = (u^T D)|_T` (with zero-`T` greedy sparsification!).
//! - At each DFS node, for every valid nontrivial completion `q = P ^ y` (`y ⊆ A`, `|y| <= B_eff`,
//!   `D(q) = lambda != 0`), EVERY representative `L_{u,j}` satisfies:
//!   `⟨L_{u,j}|_A, y⟩ = (u · lambda) ^ ⟨L_{u,j}, P⟩`.
//! - Tests **BOTH** `b = u · lambda == 0` and `b = u · lambda == 1` (respecting the `lambda = u = (1,1) => u·lambda = 0` catch!).
//! - Because `{L_{u,j}}` are pairwise disjoint, for assumed bit `b ∈ {0, 1}` with required odd set
//!   `J_b = { j : (b ^ ⟨L_{u,j}, P⟩) == 1 }`, bit `b` is **certified infeasible** if ANY of:
//!   1. Some `j in J_b` has `L_{u,j} ∩ A == ∅`, OR
//!   2. `|J_b| > B_eff`, OR
//!   3. `has_dual && sum_{j in J_b} min_{q in L_{u,j} ∩ A} rc4[q] > g4`!
//! - Combines across directions:
//!   - `k <= 4`: intersects exact `(2^k - 1)`-bit surviving class mask `surv: u16`; `surv == 0 => Prune`!
//!   - `5 <= k <= 18`: `!can_b0 && !can_b1 => Prune`; if all `k` unit directions force `lambda_i == 0`
//!     (`!can_b1`), then `lambda == 0` (trivial!) => `Prune`!
//! - Always bumps `state.hom_dep_events` and `state.prefix_dep_events` on prune!
//! - 100% pure portable safe Rust (`0` `unsafe`), deterministic (`gmt`, `gshd`, `gisa` exact).

use crate::csr::CsrCode;
use crate::protocols::w30_g6rc::active_dual_g4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_LOWK: usize = 18;
const MAX_N: usize = 3072;
const MAX_REPS: usize = 16;
const MAX_T_BITS: usize = 512;
const MAX_T_WORDS: usize = MAX_T_BITS / 64;

#[derive(Clone, Debug)]
struct DualDirReps {
    /// Dual direction bitmask `u` (`1 <= u < (1 << k)`).
    u_mask: u32,
    /// Up to `MAX_REPS` globally pairwise-disjoint sparse representatives `L_{u,j}` (sorted `u16` site IDs).
    reps: Vec<Vec<u16>>,
}

/// Precomputed disjoint dual-coset packing tables for `1 <= code.dual_k <= 18`.
#[derive(Clone, Debug)]
pub struct W34LowKData {
    k: usize,
    dirs: Vec<DualDirReps>,
}

/// Greedily sparsify `vec_words` by XOR-ing check rows `H_c` that strictly shrink weight
/// AND do not touch any forbidden site in `forbid_t` (preserving disjointness from `T`!).
fn sparsify_avoiding_t(code: &CsrCode, vec_words: &mut [u64], forbid_t: &[u64]) {
    let nw = code.n_words;
    for _pass in 0..3 {
        let mut improved = false;
        let mut cur_sites = Vec::new();
        for wi in 0..nw {
            let mut w = vec_words[wi];
            let base = wi << 6;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                let q = base + b;
                if q < code.n {
                    cur_sites.push(q);
                }
            }
        }
        // Try candidate checks incident to current support.
        let mut seen_c = vec![false; code.m];
        for q in cur_sites {
            for &c_u32 in code.vc(q) {
                let c = c_u32 as usize;
                if seen_c[c] {
                    continue;
                }
                seen_c[c] = true;
                let row = code.hr(c);
                let mut hits_t = false;
                let mut ov = 0usize;
                for &u_u32 in row {
                    let u = u_u32 as usize;
                    let uw = u >> 6;
                    let ubit = 1u64 << (u & 63);
                    if (forbid_t[uw] & ubit) != 0 {
                        hits_t = true;
                        break;
                    }
                    if (vec_words[uw] & ubit) != 0 {
                        ov += 1;
                    }
                }
                if !hits_t && 2 * ov > row.len() {
                    for &u_u32 in row {
                        let u = u_u32 as usize;
                        vec_words[u >> 6] ^= 1u64 << (u & 63);
                    }
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
}

/// Solve `H_{:, T}^T a = v_0|_T` over GF(2) to find a check combination `a^T H_X` that cancels
/// every bit of `v_0` on `T`, returning `Some(v_0 ^ a^T H_X)` disjoint from `T`!
fn find_disjoint_rep(
    code: &CsrCode,
    v0_words: &[u64],
    t_sites: &[usize],
    t_pos: &[u16],
) -> Option<Vec<u64>> {
    let t_len = t_sites.len();
    if t_len == 0 || t_len > MAX_T_BITS {
        return None;
    }
    let nw = code.n_words;
    let tw = t_len.div_ceil(64);

    // Collect checks touching `T` (only checks with `H_c ∩ T != ∅` can cancel bits in `T`!).
    let mut cand_checks: Vec<usize> = Vec::new();
    let mut seen_c = vec![false; code.m];
    for &q in t_sites {
        for &c_u32 in code.vc(q) {
            let c = c_u32 as usize;
            if !seen_c[c] {
                seen_c[c] = true;
                cand_checks.push(c);
            }
        }
    }
    cand_checks.sort_unstable();

    // Build GF(2) echelon basis of `H_c|_T` carrying full `H_c` word vectors!
    let mut piv_t: Vec<Option<[u64; MAX_T_WORDS]>> = vec![None; t_len];
    let mut piv_full: Vec<Vec<u64>> = vec![Vec::new(); t_len];

    for c in cand_checks {
        let mut rt = [0u64; MAX_T_WORDS];
        let mut rfull = vec![0u64; nw];
        for &q_u32 in code.hr(c) {
            let q = q_u32 as usize;
            rfull[q >> 6] |= 1u64 << (q & 63);
            let tp = t_pos[q];
            if tp != u16::MAX {
                let ti = tp as usize;
                rt[ti >> 6] |= 1u64 << (ti & 63);
            }
        }
        loop {
            let mut piv = None;
            for wi in 0..tw {
                if rt[wi] != 0 {
                    piv = Some((wi << 6) + (rt[wi].trailing_zeros() as usize));
                    break;
                }
            }
            let Some(p) = piv else {
                break;
            };
            if let Some(ref pt) = piv_t[p] {
                for wi in 0..tw {
                    rt[wi] ^= pt[wi];
                }
                let pf = &piv_full[p];
                for wi in 0..nw {
                    rfull[wi] ^= pf[wi];
                }
            } else {
                piv_t[p] = Some(rt);
                piv_full[p] = rfull;
                break;
            }
        }
    }

    // Reduce `v0|_T` against the echelon basis!
    let mut rem_t = [0u64; MAX_T_WORDS];
    for (ti, &q) in t_sites.iter().enumerate() {
        if ((v0_words[q >> 6] >> (q & 63)) & 1) != 0 {
            rem_t[ti >> 6] |= 1u64 << (ti & 63);
        }
    }
    let mut out = v0_words.to_vec();
    loop {
        let mut piv = None;
        for wi in 0..tw {
            if rem_t[wi] != 0 {
                piv = Some((wi << 6) + (rem_t[wi].trailing_zeros() as usize));
                break;
            }
        }
        let Some(p) = piv else {
            return Some(out);
        };
        if let Some(ref pt) = piv_t[p] {
            for wi in 0..tw {
                rem_t[wi] ^= pt[wi];
            }
            let pf = &piv_full[p];
            for wi in 0..nw {
                out[wi] ^= pf[wi];
            }
        } else {
            return None;
        }
    }
}

impl W34LowKData {
    /// Build disjoint dual-coset representative tables when `1 <= code.dual_k <= 18`.
    pub fn build(code: &CsrCode) -> Option<Self> {
        let k = code.dual_k;
        if code.g == 0
            || k == 0
            || k > MAX_LOWK
            || code.n == 0
            || code.n > MAX_N
            || code.dual_rows_dense.len() < k * code.n_words
        {
            return None;
        }
        let nw = code.n_words;

        // Build target dual directions `u_mask`:
        // - `k <= 4`: ALL `2^k - 1` nonzero directions!
        // - `5 <= k <= 18`: all `k` unit directions + cyclic adjacent pairs!
        let mut u_masks: Vec<u32> = Vec::new();
        if k <= 4 {
            for u in 1u32..(1u32 << k) {
                u_masks.push(u);
            }
        } else {
            for i in 0..k {
                u_masks.push(1u32 << i);
            }
            for i in 0..k {
                let j = (i + 1) % k;
                u_masks.push((1u32 << i) | (1u32 << j));
            }
        }

        let mut dirs = Vec::with_capacity(u_masks.len());
        let mut t_pos = vec![u16::MAX; code.n];
        let mut t_sites: Vec<usize> = Vec::new();
        let mut forbid_t = vec![0u64; nw];

        for u_mask in u_masks {
            // Compute initial `v0 = u^T D`.
            let mut v0 = vec![0u64; nw];
            for li in 0..k {
                if ((u_mask >> li) & 1) != 0 {
                    let dr = code.dual_row(li);
                    for wi in 0..nw {
                        v0[wi] ^= dr[wi];
                    }
                }
            }
            t_sites.clear();
            forbid_t.fill(0);
            let mut reps: Vec<Vec<u16>> = Vec::new();

            for rep_idx in 0..MAX_REPS {
                let mut cand = if rep_idx == 0 {
                    v0.clone()
                } else {
                    match find_disjoint_rep(code, &v0, &t_sites, &t_pos) {
                        Some(v) => v,
                        None => break,
                    }
                };
                sparsify_avoiding_t(code, &mut cand, &forbid_t);
                // Extract sorted `u16` support and verify strict disjointness from `T`!
                let mut supp: Vec<u16> = Vec::new();
                let mut valid = true;
                for wi in 0..nw {
                    if (cand[wi] & forbid_t[wi]) != 0 {
                        valid = false;
                        break;
                    }
                    let mut w = cand[wi];
                    let base = wi << 6;
                    while w != 0 {
                        let b = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let q = base + b;
                        if q < code.n {
                            supp.push(q as u16);
                        }
                    }
                }
                if !valid || supp.is_empty() {
                    break;
                }
                if t_sites.len() + supp.len() > MAX_T_BITS {
                    reps.push(supp);
                    break;
                }
                for &q16 in &supp {
                    let q = q16 as usize;
                    t_pos[q] = t_sites.len() as u16;
                    t_sites.push(q);
                    forbid_t[q >> 6] |= 1u64 << (q & 63);
                }
                reps.push(supp);
            }

            // Reset `t_pos` cleanly!
            for &q in &t_sites {
                t_pos[q] = u16::MAX;
            }
            if !reps.is_empty() {
                dirs.push(DualDirReps { u_mask, reps });
            }
        }

        if dirs.is_empty() {
            None
        } else {
            Some(Self { k, dirs })
        }
    }

    /// Evaluate disjoint dual-coset packing bounds post-`S18`/`D2`!
    #[inline]
    pub fn post_dual_probe(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
        trace_tag: &'static str,
    ) -> PruneDecision {
        if state.sw <= 0 {
            return PruneDecision::Continue;
        }
        let b_cap = budget.min(code.n);
        let eff_b =
            b_cap.saturating_sub(usize::from(code.parity.even && ((wt ^ b_cap) & 1) != 0));
        if eff_b == 0 {
            state.set_trace_tag(trace_tag);
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        let exact_wt_ok = !state.s12_exact_wt || code.parity.even;
        let nw = code.n_words;
        let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw && exact_wt_ok;
        let dual_opt = if exact_wt_ok {
            active_dual_g4(code, state, wt, budget)
        } else {
            None
        };
        let (has_dual, g4, is_d4) = match dual_opt {
            Some((g, d4)) => {
                if d4 && (!state.d4_pure_row_h && !use_u_alive || state.d4_scratch.total < 0) {
                    (false, i64::MAX, false)
                } else if !d4 && state.completion_total < 0 {
                    (false, i64::MAX, false)
                } else if g < 0 {
                    if (d4 && (state.d4_prefix_dep || !state.d4_pure_row_h)) || use_u_alive {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                } else {
                    (true, g, d4)
                }
            }
            None => (false, i64::MAX, false),
        };

        let sel_words = state.selected.words();
        let mut surv_k4: u16 = if self.k <= 4 {
            ((1u32 << (1usize << self.k)) - 2) as u16
        } else {
            0
        };
        let mut unit_forced_zero: u32 = 0;

        for dir in &self.dirs {
            let mut cnt0 = 0usize;
            let mut cnt1 = 0usize;
            let mut rc_sum0 = 0i64;
            let mut rc_sum1 = 0i64;
            let mut empty0 = false;
            let mut empty1 = false;

            for rep in &dir.reps {
                let mut p_par = 0u32;
                let mut has_live = false;
                let mut min_rc = 4u8;

                for &q16 in rep {
                    let q = q16 as usize;
                    let w = q >> 6;
                    let bit = 1u64 << (q & 63);
                    if (sel_words[w] & bit) != 0 {
                        p_par ^= 1;
                    }
                    let alive = if use_u_alive {
                        ((state.free_mask[w] & state.u_alive[w]) & bit) != 0
                    } else {
                        (state.free_mask[w] & bit) != 0
                    };
                    if alive {
                        has_live = true;
                        if has_dual {
                            let rc = if is_d4 {
                                let l4 = (((state.d4_scratch.b2[w] >> (q & 63)) & 1) << 2)
                                    | (((state.d4_scratch.b1[w] >> (q & 63)) & 1) << 1)
                                    | ((state.d4_scratch.b0[w] >> (q & 63)) & 1);
                                4u8.saturating_sub(l4 as u8)
                            } else {
                                let l2 = ((state.load_ge1[w] >> (q & 63)) & 1)
                                    + ((state.load_ge2[w] >> (q & 63)) & 1);
                                4u8.saturating_sub((l2 * 2) as u8)
                            };
                            if rc < min_rc {
                                min_rc = rc;
                            }
                        }
                    }
                }

                // If `b == 0` (`u · lambda == 0`), this rep is odd iff `p_par == 1`.
                if p_par == 1 {
                    if !has_live {
                        empty0 = true;
                    } else {
                        cnt0 += 1;
                        if has_dual {
                            rc_sum0 += i64::from(min_rc);
                        }
                    }
                } else {
                    // If `b == 1` (`u · lambda == 1`), this rep is odd iff `p_par == 0`.
                    if !has_live {
                        empty1 = true;
                    } else {
                        cnt1 += 1;
                        if has_dual {
                            rc_sum1 += i64::from(min_rc);
                        }
                    }
                }
            }

            let can_b0 = !empty0 && cnt0 <= eff_b && (!has_dual || rc_sum0 <= g4);
            let can_b1 = !empty1 && cnt1 <= eff_b && (!has_dual || rc_sum1 <= g4);

            if !can_b0 && !can_b1 {
                state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }

            if self.k <= 4 {
                let u = dir.u_mask;
                let mut m = surv_k4;
                while m != 0 {
                    let lam = m.trailing_zeros();
                    m &= m - 1;
                    let dot = (u & lam).count_ones() & 1;
                    if (dot == 0 && !can_b0) || (dot == 1 && !can_b1) {
                        surv_k4 &= !(1u16 << lam);
                    }
                }
                if surv_k4 == 0 {
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            } else if dir.u_mask.is_power_of_two() && !can_b1 {
                unit_forced_zero |= dir.u_mask;
                if unit_forced_zero == ((1u32 << self.k) - 1) {
                    // Every dual coordinate forced to 0 -> `lambda == 0` (trivial!) -> Prune!
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            }
        }

        PruneDecision::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn lowk_builds_disjoint_reps_and_preserves_exact_mt_parity_vs_p0() {
        // `[[16, 4, 4]]` extended Hamming-like CSS code (`n = 16, m = 5, g = 2 -> k <= 9`)!
        let prob = SectorProblem {
            label: "w34_lowk_ext16".to_string(),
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
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let data = W34LowKData::build(&code).expect("must build low-k disjoint dual reps");
        // Verify strict pairwise disjointness of all representatives in every direction!
        for dir in &data.dirs {
            let mut seen = vec![false; code.n];
            for rep in &dir.reps {
                assert!(!rep.is_empty());
                for &q16 in rep {
                    let q = q16 as usize;
                    assert!(!seen[q], "reps in dir {} must be pairwise disjoint!", dir.u_mask);
                    seen[q] = true;
                }
            }
        }

        for cutoff in [3usize, 4] {
            let mut cfg1 = crate::state::SolverConfig::default();
            cfg1.cutoff = cutoff;
            cfg1.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg1).unwrap();
            let r_t1 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w34lowk",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w34lowk",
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
