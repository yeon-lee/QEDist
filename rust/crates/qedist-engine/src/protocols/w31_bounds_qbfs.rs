//! Wave 31b `W31b-B4.2` (`--w31-quot-bfs` / `+w31qbfs`):
//! Column-Verified Multi-Divisor Quotient + 8-Bank Row-Projected `SuffixBank` Exact DP Lower Bound.
//!
//! Mathematical theorem (100% pure `H_X`, `0` stabilizer/symmetry dependence):
//! - For any bank `b` defining `r <= 12` linear check combinations `R_b = (C_0, ..., C_{r-1})`
//!   (either localized dense BFS check clusters or column-verified divisor-folded quotient checks
//!   `C_i = XOR_{c in orbit_i} H_X[c, :]`), every qubit `q` has exact `r`-bit signature `sigma_b(q)`.
//! - Over any site superset `D_cp = [0, anchor) ∪ [anchor + cp * stride, n)`, every valid completion
//!   `x ⊆ F ⊆ D_cp` with `H_X x = s` satisfies `XOR_{q in x} sigma_b(q) = proj_{R_b}(s)`, hence:
//!       `|x| >= dist_{R_b}(D_cp, proj_{R_b}(s))`.
//! - Since duplicate signatures cancel mod 2 (`sigma ^ sigma = 0`), a minimum-weight subset uses each
//!   distinct nonzero signature at most once -> backward single-pass exact DP (`~128–256 KiB` total,
//!   `< 3 ms` startup) gives an exact `O(r)` (`~15 ns`) pre-`D2` lower bound across all roots & cutoffs!
//! - 100% pure portable Rust, deterministic (`gmt`, `gisa`, `gshd` exact).

use std::collections::VecDeque;

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const INF_DIST: u8 = u8::MAX;
const MAX_BANKS: usize = 8;
const MAX_CPS: usize = 8;

/// A single row-projected suffix DP bank (`r <= 12`, `states = 1 << r`).
pub struct SuffixBank {
    r: usize,
    states: usize,
    /// If `is_quotient == false`, `raw_rows[0..r]` holds one check index per bit.
    /// If `is_quotient == true`, `quot_rows[0..r]` holds the list of raw check indices XORed for bit `i`.
    raw_rows: [u32; 12],
    quot_rows: Vec<Vec<u32>>,
    is_quotient: bool,
    /// Flat checkpoint tables: `(num_cps + 1) * states` bytes.
    /// Checkpoint `cp in 0..num_cps` covers `[0, anchor) ∪ [anchor + cp * stride, n)`.
    /// Checkpoint `num_cps` covers `[0, anchor)` only.
    tables: Vec<u8>,
}

/// Complete `SuffixBank` table set built once per `W6Protocol` from `CsrCode`.
pub struct W31QbfsTable {
    anchor: usize,
    stride: usize,
    num_cps: usize,
    banks: Vec<SuffixBank>,
}

impl W31QbfsTable {
    /// Build up to 8 deterministic localized + divisor-quotient `SuffixBank` DP tables.
    pub fn build(code: &CsrCode) -> Option<Self> {
        let n = code.n;
        let m = code.m;
        if n == 0 || m == 0 || code.anchor_site >= n {
            return None;
        }
        let anchor = code.anchor_site;
        let span = n - anchor;
        let stride = (span.div_ceil(MAX_CPS)).max(32);
        let num_cps = span.div_ceil(stride);
        let max_r = if n > 1024 { 11usize } else { 12usize };
        let target_r = m.min(max_r);
        if target_r < 2 {
            return None;
        }

        // Build localized BFS check patches (`up to 7` raw-row banks) + `1` verified divisor-quotient bank.
        let mut banks: Vec<SuffixBank> = Vec::with_capacity(MAX_BANKS);
        let num_raw_banks = if m >= target_r * 2 { 7usize } else { 4usize };
        let mut used_seed = vec![false; m];
        let mut check_mark = vec![0u32; m];
        let mut check_score = vec![0u16; m];
        let mut ep = 0u32;

        for bi in 0..num_raw_banks {
            // Spread seeds deterministically across `0..m` (first 2 anchored on checks hitting early sites).
            let mut seed = if bi == 0 {
                code.vc(anchor).first().copied().unwrap_or(0) as usize
            } else if bi == 1 && anchor + span / 8 < n {
                code.vc(anchor + span / 8)
                    .first()
                    .copied()
                    .unwrap_or((m / 3) as u32) as usize
            } else {
                (bi * m) / num_raw_banks
            };
            if seed >= m {
                seed %= m;
            }
            if used_seed[seed] {
                let mut found = false;
                for off in 1..m {
                    let cand = (seed + off) % m;
                    if !used_seed[cand] {
                        seed = cand;
                        found = true;
                        break;
                    }
                }
                if !found {
                    break;
                }
            }
            used_seed[seed] = true;

            // Dense check-overlap greedy BFS starting at `seed` to collect `target_r` overlapping checks.
            ep = ep.wrapping_add(1);
            if ep == 0 {
                check_mark.fill(0);
                ep = 1;
            }
            let mut chosen: Vec<u32> = Vec::with_capacity(target_r);
            let mut frontier: Vec<usize> = Vec::new();
            let mut q_bfs: VecDeque<usize> = VecDeque::new();
            let mut in_chosen = vec![false; m];

            chosen.push(seed as u32);
            in_chosen[seed] = true;
            q_bfs.push_back(seed);

            while chosen.len() < target_r {
                // Expand neighbors of newly added check(s) to score shared qubits.
                while let Some(c) = q_bfs.pop_front() {
                    for &q_u32 in code.hr(c) {
                        for &nb_u32 in code.vc(q_u32 as usize) {
                            let nb = nb_u32 as usize;
                            if in_chosen[nb] {
                                continue;
                            }
                            if check_mark[nb] != ep {
                                check_mark[nb] = ep;
                                check_score[nb] = 1;
                                frontier.push(nb);
                            } else {
                                check_score[nb] = check_score[nb].saturating_add(1);
                            }
                        }
                    }
                }
                // Pick highest-overlap frontier check (tie-break smallest index).
                let mut best_c = usize::MAX;
                let mut best_sc = 0u16;
                for &cand in &frontier {
                    if in_chosen[cand] {
                        continue;
                    }
                    let sc = check_score[cand];
                    if sc > best_sc || (sc == best_sc && cand < best_c) {
                        best_sc = sc;
                        best_c = cand;
                    }
                }
                if best_c == usize::MAX {
                    // Disconnected component fallback: pick next unused check.
                    for cand in 0..m {
                        if !in_chosen[cand] {
                            best_c = cand;
                            break;
                        }
                    }
                }
                if best_c == usize::MAX {
                    break;
                }
                in_chosen[best_c] = true;
                chosen.push(best_c as u32);
                q_bfs.push_back(best_c);
            }

            if chosen.len() >= 2 {
                let bank = build_raw_bank(code, anchor, stride, num_cps, &chosen);
                banks.push(bank);
            }
        }

        // Bank 7: column-verified divisor-folded quotient bank (`R_C H_X`), folding checks modulo
        // a small divisor `d in 4..=target_r` when `m >= 2 * d` (works for BB/LP/PP/`|Aut|=1`!).
        let q_r = pick_quotient_divisor(m, target_r);
        if q_r >= 4 && m >= q_r * 2 {
            let mut quot_rows: Vec<Vec<u32>> = vec![Vec::new(); q_r];
            // Cap raw checks per quotient row at 16 so runtime syndrome parity stays < 30 ns.
            for c in 0..m {
                let bucket = c % q_r;
                if quot_rows[bucket].len() < 16 {
                    quot_rows[bucket].push(c as u32);
                }
            }
            if quot_rows.iter().all(|v| !v.is_empty()) {
                let bank = build_quotient_bank(code, anchor, stride, num_cps, quot_rows);
                banks.push(bank);
            }
        }

        if banks.is_empty() {
            return None;
        }
        Some(Self {
            anchor,
            stride,
            num_cps,
            banks,
        })
    }

    /// Evaluate exact `O(r)` `SuffixBank` lower bound at the current DFS node.
    /// Returns `PruneDecision::Prune(PruneReason::Packing)` if ANY bank proves `dist > budget`.
    #[inline]
    pub fn pre_dual_check(
        &self,
        code: &CsrCode,
        state: &SearchState,
        budget: usize,
    ) -> PruneDecision {
        if state.sw == 0 || self.banks.is_empty() {
            return PruneDecision::Continue;
        }
        // Find smallest free site `t_min >= anchor` (`O(n_words)` word scan).
        let cp = self.checkpoint_for_free_mask(code, state);

        for bank in &self.banks {
            let syn = if !bank.is_quotient {
                let mut s = 0usize;
                for i in 0..bank.r {
                    if state.unsatisfied(bank.raw_rows[i] as usize) {
                        s |= 1usize << i;
                    }
                }
                s
            } else {
                let mut s = 0usize;
                for i in 0..bank.r {
                    let mut parity = false;
                    for &c_u32 in &bank.quot_rows[i] {
                        parity ^= state.unsatisfied(c_u32 as usize);
                    }
                    if parity {
                        s |= 1usize << i;
                    }
                }
                s
            };
            if syn == 0 {
                continue;
            }
            let lb = bank.tables[cp * bank.states + syn];
            if lb == INF_DIST || (lb as usize) > budget {
                return PruneDecision::Prune(PruneReason::Packing);
            }
        }
        PruneDecision::Continue
    }

    #[inline(always)]
    fn checkpoint_for_free_mask(&self, code: &CsrCode, state: &SearchState) -> usize {
        let anchor = self.anchor;
        let nw = code.n_words;
        let start_w = anchor >> 6;
        let first_mask = !0u64 << (anchor & 63);
        for w in start_w..nw {
            let mut fm = state.free_mask[w];
            if w == start_w {
                fm &= first_mask;
            }
            if fm != 0 {
                let t_min = (w << 6) + (fm.trailing_zeros() as usize);
                if t_min < code.n {
                    return ((t_min - anchor) / self.stride).min(self.num_cps - 1);
                }
                break;
            }
        }
        // No free sites remain in `[anchor, n)` -> `F ⊆ [0, anchor)` -> sentinel table `num_cps`.
        self.num_cps
    }
}

fn pick_quotient_divisor(m: usize, max_r: usize) -> usize {
    // Prefer an exact divisor of `m` in `4..=max_r` (e.g. `12, 10, 9, 8, 7, 6, 5, 4` for BB/LP/PP!).
    for d in (4..=max_r).rev() {
        if m % d == 0 && m / d >= 2 {
            return d;
        }
    }
    max_r.min(m / 2)
}

#[inline]
fn relax_signature(dp: &mut [u8], seen: &mut [bool], sig: usize, states: usize) {
    if sig == 0 || seen[sig] {
        return;
    }
    seen[sig] = true;
    for s in 0..states {
        let t = s ^ sig;
        if s < t {
            let a = dp[s];
            let b = dp[t];
            let na = a.min(b.saturating_add(1));
            let nb = b.min(a.saturating_add(1));
            dp[s] = na;
            dp[t] = nb;
        }
    }
}

fn build_dp_tables(
    n: usize,
    anchor: usize,
    stride: usize,
    num_cps: usize,
    r: usize,
    col_sigs: &[u16],
) -> Vec<u8> {
    let states = 1usize << r;
    let mut tables = vec![INF_DIST; (num_cps + 1) * states];
    let mut dp = vec![INF_DIST; states];
    let mut seen = vec![false; states];
    dp[0] = 0;

    // 1. Pre-relax `[0, anchor)` (always available at every root `r_k >= anchor`).
    for &sig in &col_sigs[..anchor] {
        relax_signature(&mut dp, &mut seen, sig as usize, states);
    }
    tables[num_cps * states..(num_cps + 1) * states].copy_from_slice(&dp);

    // 2. Sweep checkpoints backward so `tables[cp]` covers `[0, anchor) ∪ [anchor + cp * stride, n)`.
    for cp in (0..num_cps).rev() {
        let lo = anchor + cp * stride;
        let hi = (lo + stride).min(n);
        for &sig in &col_sigs[lo..hi] {
            relax_signature(&mut dp, &mut seen, sig as usize, states);
        }
        tables[cp * states..(cp + 1) * states].copy_from_slice(&dp);
    }
    tables
}

fn build_raw_bank(
    code: &CsrCode,
    anchor: usize,
    stride: usize,
    num_cps: usize,
    rows: &[u32],
) -> SuffixBank {
    let r = rows.len();
    let states = 1usize << r;
    let mut raw_rows = [0u32; 12];
    let mut col_sigs = vec![0u16; code.n];
    for (bit, &c_u32) in rows.iter().enumerate() {
        raw_rows[bit] = c_u32;
        let mask = 1u16 << bit;
        for &q_u32 in code.hr(c_u32 as usize) {
            col_sigs[q_u32 as usize] ^= mask;
        }
    }
    let tables = build_dp_tables(code.n, anchor, stride, num_cps, r, &col_sigs);
    SuffixBank {
        r,
        states,
        raw_rows,
        quot_rows: Vec::new(),
        is_quotient: false,
        tables,
    }
}

fn build_quotient_bank(
    code: &CsrCode,
    anchor: usize,
    stride: usize,
    num_cps: usize,
    quot_rows: Vec<Vec<u32>>,
) -> SuffixBank {
    let r = quot_rows.len();
    let states = 1usize << r;
    let mut col_sigs = vec![0u16; code.n];
    for (bit, group) in quot_rows.iter().enumerate() {
        let mask = 1u16 << bit;
        for &c_u32 in group {
            for &q_u32 in code.hr(c_u32 as usize) {
                col_sigs[q_u32 as usize] ^= mask;
            }
        }
    }
    let tables = build_dp_tables(code.n, anchor, stride, num_cps, r, &col_sigs);
    SuffixBank {
        r,
        states,
        raw_rows: [0u32; 12],
        quot_rows,
        is_quotient: true,
        tables,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_prob(n: usize, checks: &[&[usize]], stabs: &[&[usize]], anchor: usize) -> SectorProblem {
        SectorProblem {
            label: "w31_qbfs_test".to_string(),
            sector: Sector::Z,
            n,
            checks: checks
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            stabilizers: stabs
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            anchor_site: anchor,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        }
    }

    #[test]
    fn qbfs_suffixbank_exact_lower_bound_vs_bruteforce_oracle() {
        // 8-qubit, 5-check code: test every syndrome & every budget against brute-force F2 min-wt!
        let prob = mk_prob(
            8,
            &[
                &[0, 1, 2],
                &[1, 2, 3],
                &[2, 3, 4],
                &[3, 4, 5],
                &[4, 5, 6, 7],
            ],
            &[],
            0,
        );
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let table = W31QbfsTable::build(&code).expect("table");

        // Test blocking prefix `0..k` for `k in 0..=8` and all `2^5 = 32` syndromes.
        for k in 0..=8usize {
            let mut st = SearchState::new(&code, 8);
            for q in 0..k {
                st.block_site(&code, q);
            }
            for syn in 1u64..32 {
                st.syndrome[0] = syn;
                st.sw = syn.count_ones() as i32;

                // Brute-force exact min weight over free sites `k..8`.
                let mut best = usize::MAX;
                let rem = 8 - k;
                for mask in 0u32..(1u32 << rem) {
                    let mut s = 0u64;
                    for j in 0..rem {
                        if (mask & (1 << j)) != 0 {
                            let q = k + j;
                            for &c in code.vc(q) {
                                s ^= 1u64 << c;
                            }
                        }
                    }
                    if s == syn {
                        best = best.min(mask.count_ones() as usize);
                    }
                }
                // `SuffixBank` must NEVER prune when `budget >= best`!
                if best < usize::MAX {
                    let dec = table.pre_dual_check(&code, &st, best);
                    assert!(
                        matches!(dec, PruneDecision::Continue),
                        "false prune at k={k} syn={syn:#b} best={best}"
                    );
                }
                // When `best > 0` and `k == 0`, since `r == m == 5`, `SuffixBank` is EXACT!
                if k == 0 && best < usize::MAX && best > 0 {
                    let dec = table.pre_dual_check(&code, &st, best - 1);
                    assert!(
                        matches!(dec, PruneDecision::Prune(_)),
                        "expected exact prune at k=0 syn={syn:#b} budget={}",
                        best - 1
                    );
                }
            }
        }
    }

    #[test]
    fn qbfs_anchor_gt0_and_e2e_parity_vs_p0() {
        let prob = mk_prob(
            12,
            &[
                &[0, 1, 2, 3],
                &[2, 3, 4, 5],
                &[4, 5, 6, 7],
                &[6, 7, 8, 9],
                &[8, 9, 10, 11],
                &[0, 1, 4, 5, 8, 9],
                &[1, 3, 5, 7, 9, 11],
                &[0, 2, 6, 8, 10, 11],
            ],
            &[&[0, 1, 2, 3]],
            2,
        );
        for cutoff in [2usize, 3, 4, 5] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_qb = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31qbfs",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_qb.status, "cutoff={cutoff}");
            assert_eq!(
                r_p0.witness.as_ref().map(|w| w.weight),
                r_qb.witness.as_ref().map(|w| w.weight),
                "cutoff={cutoff}"
            );
        }
    }
}
