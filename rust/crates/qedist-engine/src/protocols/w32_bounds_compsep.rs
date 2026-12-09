//! Wave 32 `W32-B4b` (`--w32-comp-sep` / `+w32compsep`):
//! Full-Tanner Connected-Component Decomposition & Exact `Best2` Signature-Aware Lower Bound.
//!
//! Implements Astra-PP §4 Theorem & `@brainstorm-neon` `#56` #7b guards:
//! 1. Builds connected components of the **FULL live Tanner graph `H|_A`** (`A = free_mask`),
//!    including **ALL** checks with `>= 2` live sites (both satisfied AND unsatisfied bridges!).
//!    (Empty odd check `|c ∩ A| == 0 && unsat` -> instant `Prune(Fractional)`.)
//! 2. Fast-bails immediately when `H|_A` has only 1 component (`< 2 us`).
//! 3. When `H|_A` disconnects into `K >= 2` variable- and check-disjoint components `C_0..C_{K-1}`:
//!    - Small component (`|sites_i| <= 32`, GF(2) RREF nullity `nu_i <= 12`):
//!      solves `H|_{C_i} x_i = s_i` exactly via Gray enumeration for `Best2(C_i) = (m_i, a_i; delta_i)`:
//!      - `m_i = min |x_i|` with logical signature `a_i` (inconsistent -> instant `Prune`!)
//!      - `delta_i = min_{sig(x_i) != a_i} (|x_i| - m_i)` (`usize::MAX` if absent).
//!    - Larger component (`|sites_i| > 32` or `nu_i > 12`):
//!      sound pure-`H_X` local lower bound `lb_i` via greedy disjoint unsatisfied check packing.
//! 4. **Exact Combination Theorem:**
//!    - `sum_i lb_i > B_eff` -> **PRUNE IMMEDIATELY (`PruneReason::Fractional`)**!
//!    - When ALL components are solved exactly AND `code.g > 0 && has_full_dual_sig256`
//!      (`dual_k in 1..=256`, exact `dual_k_words == dual_k.div_ceil(64)`):
//!      if `d_S ^ XOR_i a_i == 0` and `sum_i m_i + min_i delta_i > B_eff` ->
//!      bump `hom_dep_events` + `prefix_dep_events` and **PRUNE IMMEDIATELY**!
//! - 100% pure portable Rust, deterministic (`gmt`, `gisa`, `gshd` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_COMP_N: usize = 2048;
const MAX_EXACT_SITES: usize = 32;
const MAX_EXACT_NU: usize = 12;

#[derive(Default)]
struct CompSepScratch {
    parent: Vec<u16>,
    alive_sites: Vec<u32>,
    live_checks: Vec<(u32, u32)>,
    site_to_comp: Vec<u16>,
    comp_sites: Vec<Vec<u32>>,
    comp_checks: Vec<Vec<u32>>,
    // Disjoint-check packing scratch for large components.
    site_used: Vec<u32>,
    used_ep: u32,
}

impl CompSepScratch {
    #[inline]
    fn prepare(&mut self, n: usize) {
        if self.parent.len() < n {
            self.parent.resize(n, 0);
            self.site_to_comp.resize(n, u16::MAX);
            self.site_used.resize(n, 0);
        }
        self.alive_sites.clear();
        self.live_checks.clear();
        for v in &mut self.comp_sites {
            v.clear();
        }
        for v in &mut self.comp_checks {
            v.clear();
        }
    }

    #[inline(always)]
    fn next_used_ep(&mut self) -> u32 {
        self.used_ep = self.used_ep.wrapping_add(1);
        if self.used_ep == 0 {
            self.site_used.fill(0);
            self.used_ep = 1;
        }
        self.used_ep
    }

    #[inline(always)]
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] as usize != x {
            let p = self.parent[x] as usize;
            self.parent[x] = self.parent[p];
            x = self.parent[x] as usize;
        }
        x
    }

    #[inline(always)]
    fn unite(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra as u16;
            } else {
                self.parent[ra] = rb as u16;
            }
        }
    }
}

thread_local! {
    static COMPSEP_SCRATCH: RefCell<CompSepScratch> = RefCell::new(CompSepScratch::default());
}

#[inline(always)]
fn site_dual_sig(code: &CsrCode, q: usize, has_d64: bool, has_d256: bool) -> [u64; 4] {
    let mut sig = [0u64; 4];
    if has_d64 {
        sig[0] = code.dual_col_u64[q];
    } else if has_d256 {
        let kw = code.dual_k_words;
        let base = q * kw;
        for j in 0..kw {
            sig[j] = code.dual_col_words[base + j];
        }
    }
    sig
}

#[inline(always)]
fn xor_sig(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
}

enum CompSolve {
    Infeasible,
    Exact {
        min_wt: usize,
        min_sig: [u64; 4],
        delta: usize, // `usize::MAX` if no second distinct signature exists
    },
    LowerBound(usize),
}

/// Solve a single small connected component (`|sites| <= 32`) via exact GF(2) RREF + Gray `Best2`.
fn solve_small_component(
    code: &CsrCode,
    state: &SearchState,
    sites: &[u32],
    checks: &[u32],
    has_d64: bool,
    has_d256: bool,
) -> CompSolve {
    let k = sites.len();
    debug_assert!(k <= MAX_EXACT_SITES);
    let track_hom = has_d64 || has_d256;

    // Forward GF(2) elimination into `u32` bitmasks (`k <= 32`).
    let mut piv_row = [0u32; MAX_EXACT_SITES];
    let mut piv_rhs = [0u8; MAX_EXACT_SITES];
    let mut has_piv = [false; MAX_EXACT_SITES];
    let mut rank = 0usize;

    for &c_u32 in checks {
        let c = c_u32 as usize;
        let mut mask = 0u32;
        for &q_u32 in code.hr(c) {
            if let Ok(pos) = sites.binary_search(&q_u32) {
                mask |= 1u32 << pos;
            }
        }
        let mut rhs = u8::from(state.unsatisfied(c));
        while mask != 0 {
            let p = mask.trailing_zeros() as usize;
            if has_piv[p] {
                mask ^= piv_row[p];
                rhs ^= piv_rhs[p];
            } else {
                piv_row[p] = mask;
                piv_rhs[p] = rhs;
                has_piv[p] = true;
                rank += 1;
                break;
            }
        }
        if mask == 0 && rhs != 0 {
            return CompSolve::Infeasible;
        }
    }

    let nu = k - rank;
    if nu > MAX_EXACT_NU {
        // Fallback: greedy disjoint unsatisfied check packing inside this component (`k <= 32`)!
        let mut used_mask = 0u32;
        let mut lb = 0usize;
        for &c_u32 in checks {
            let c = c_u32 as usize;
            if !state.unsatisfied(c) {
                continue;
            }
            let mut cmask = 0u32;
            for &q_u32 in code.hr(c) {
                if let Ok(pos) = sites.binary_search(&q_u32) {
                    cmask |= 1u32 << pos;
                }
            }
            if cmask != 0 && (cmask & used_mask) == 0 {
                used_mask |= cmask;
                lb += 1;
            }
        }
        return CompSolve::LowerBound(lb);
    }

    // Back-substitution to strict RREF.
    for p in (0..k).rev() {
        if !has_piv[p] {
            continue;
        }
        let prow = piv_row[p];
        let prhs = piv_rhs[p];
        let pbit = 1u32 << p;
        for q in 0..p {
            if has_piv[q] && (piv_row[q] & pbit) != 0 {
                piv_row[q] ^= prow;
                piv_rhs[q] ^= prhs;
            }
        }
    }

    // Build particular solution `x0: u32` and nullspace basis `basis[0..nu]: u32` + precomputed
    // dual signatures `sig0` and `basis_sig[0..nu]`!
    let mut free_cols = [0usize; MAX_EXACT_NU];
    let mut nf = 0usize;
    for col in 0..k {
        if !has_piv[col] {
            free_cols[nf] = col;
            nf += 1;
        }
    }
    let mut x0 = 0u32;
    let mut basis = [0u32; MAX_EXACT_NU];
    for j in 0..nu {
        basis[j] |= 1u32 << free_cols[j];
    }
    for p in 0..k {
        if !has_piv[p] {
            continue;
        }
        let pbit = 1u32 << p;
        if piv_rhs[p] != 0 {
            x0 |= pbit;
        }
        let prow = piv_row[p];
        for j in 0..nu {
            if (prow & (1u32 << free_cols[j])) != 0 {
                basis[j] |= pbit;
            }
        }
    }

    let sig_of_mask = |m: u32| -> [u64; 4] {
        let mut s = [0u64; 4];
        if !track_hom {
            return s;
        }
        let mut bits = m;
        while bits != 0 {
            let pos = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            s = xor_sig(
                s,
                site_dual_sig(code, sites[pos] as usize, has_d64, has_d256),
            );
        }
        s
    };

    let mut cur_x = x0;
    let mut cur_sig = sig_of_mask(x0);
    let mut basis_sig = [[0u64; 4]; MAX_EXACT_NU];
    for j in 0..nu {
        basis_sig[j] = sig_of_mask(basis[j]);
    }

    // Exact Gray-code enumeration over all `2^nu` local solutions -> `Best2`!
    let total = 1usize << nu;
    let mut best1_wt = usize::MAX;
    let mut best1_sig = [0u64; 4];
    let mut best2_wt = usize::MAX;

    for step in 0..total {
        if step > 0 {
            let bit = step.trailing_zeros() as usize;
            cur_x ^= basis[bit];
            if track_hom {
                cur_sig = xor_sig(cur_sig, basis_sig[bit]);
            }
        }
        let w = cur_x.count_ones() as usize;
        if !track_hom {
            if w < best1_wt {
                best1_wt = w;
            }
            continue;
        }
        if best1_wt == usize::MAX {
            best1_wt = w;
            best1_sig = cur_sig;
        } else if cur_sig == best1_sig {
            if w < best1_wt {
                best1_wt = w;
            }
        } else if w < best1_wt {
            best2_wt = best1_wt;
            best1_wt = w;
            best1_sig = cur_sig;
        } else if w < best2_wt {
            best2_wt = w;
        }
    }

    let delta = if best2_wt == usize::MAX {
        usize::MAX
    } else {
        best2_wt.saturating_sub(best1_wt)
    };
    CompSolve::Exact {
        min_wt: best1_wt,
        min_sig: best1_sig,
        delta,
    }
}

/// Run `W32-B4b` (`--w32-comp-sep` / `+w32compsep`) in `w6.rs::post_bound_inner`.
pub fn run_w32_compsep(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    trace_tag: &'static str,
) -> PruneDecision {
    if state.sw <= 0 || code.n == 0 || code.m == 0 || code.n > MAX_COMP_N {
        return PruneDecision::Continue;
    }
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    if eff_b == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let has_d64 =
        code.g > 0 && (1..=64).contains(&code.dual_k) && code.dual_col_u64.len() >= code.n;
    let has_d256 = code.g > 0
        && (65..=256).contains(&code.dual_k)
        && code.dual_k_words == code.dual_k.div_ceil(64)
        && code.dual_k_words <= 4
        && code.dual_col_words.len() >= code.n * code.dual_k_words;
    let track_hom = has_d64 || has_d256;

    let (dec, used_hom) = COMPSEP_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.prepare(code.n);

        // 1. Collect all free sites in `A = free_mask`.
        let nw = code.n_words;
        for w in 0..nw {
            let mut fm = state.free_mask[w];
            let base = w << 6;
            while fm != 0 {
                let bit = fm.trailing_zeros() as usize;
                fm &= fm - 1;
                let q = base + bit;
                if q >= code.n {
                    break;
                }
                sc.parent[q] = q as u16;
                sc.alive_sites.push(q as u32);
            }
        }
        if sc.alive_sites.is_empty() {
            return (PruneDecision::Prune(PruneReason::Fractional), false);
        }

        // 2. Unite free sites across ALL checks (both satisfied and unsatisfied!) with `>= 2` live sites.
        for c in 0..code.m {
            let mut first = usize::MAX;
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if !state.is_forbidden(q) {
                    if first == usize::MAX {
                        first = q;
                    } else {
                        sc.unite(first, q);
                    }
                }
            }
            if first == usize::MAX {
                if state.unsatisfied(c) {
                    return (PruneDecision::Prune(PruneReason::Fractional), false);
                }
            } else {
                sc.live_checks.push((c as u32, first as u32));
            }
        }

        // 3. Assign compact component IDs `0..num_comps`. Fast-bail if only 1 component!
        let mut num_comps = 0usize;
        for i in 0..sc.alive_sites.len() {
            let q = sc.alive_sites[i] as usize;
            let r = sc.find(q);
            if r == q {
                sc.site_to_comp[r] = num_comps as u16;
                num_comps += 1;
            }
        }
        if num_comps < 2 {
            return (PruneDecision::Continue, false);
        }
        if sc.comp_sites.len() < num_comps {
            sc.comp_sites.resize_with(num_comps, Vec::new);
            sc.comp_checks.resize_with(num_comps, Vec::new);
        }
        for i in 0..sc.alive_sites.len() {
            let q = sc.alive_sites[i] as usize;
            let r = sc.find(q);
            let cid = sc.site_to_comp[r] as usize;
            sc.comp_sites[cid].push(q as u32);
        }
        for i in 0..sc.live_checks.len() {
            let (c_u32, rep_q) = sc.live_checks[i];
            let r = sc.find(rep_q as usize);
            let cid = sc.site_to_comp[r] as usize;
            sc.comp_checks[cid].push(c_u32);
        }

        // 4. Solve each component `C_0..C_{num_comps - 1}` and aggregate exact `Best2`!
        let mut sum_lb = 0usize;
        let mut all_exact = true;
        let mut total_sig = [0u64; 4];
        let mut min_delta = usize::MAX;

        if track_hom {
            for &q_u32 in &state.selected_list {
                total_sig = xor_sig(
                    total_sig,
                    site_dual_sig(code, q_u32 as usize, has_d64, has_d256),
                );
            }
        }

        for cid in 0..num_comps {
            let n_sites = sc.comp_sites[cid].len();
            if n_sites <= MAX_EXACT_SITES {
                // `alive_sites` was collected in strictly ascending order -> `comp_sites[cid]` is sorted!
                match solve_small_component(
                    code,
                    state,
                    &sc.comp_sites[cid],
                    &sc.comp_checks[cid],
                    has_d64,
                    has_d256,
                ) {
                    CompSolve::Infeasible => {
                        return (PruneDecision::Prune(PruneReason::Fractional), false);
                    }
                    CompSolve::Exact {
                        min_wt,
                        min_sig,
                        delta,
                    } => {
                        sum_lb = sum_lb.saturating_add(min_wt);
                        if sum_lb > eff_b {
                            return (PruneDecision::Prune(PruneReason::Fractional), false);
                        }
                        if track_hom {
                            total_sig = xor_sig(total_sig, min_sig);
                            if delta < min_delta {
                                min_delta = delta;
                            }
                        }
                    }
                    CompSolve::LowerBound(lb) => {
                        all_exact = false;
                        sum_lb = sum_lb.saturating_add(lb);
                        if sum_lb > eff_b {
                            return (PruneDecision::Prune(PruneReason::Fractional), false);
                        }
                    }
                }
            } else {
                all_exact = false;
                // Greedy disjoint unsatisfied check packing inside component `cid`.
                let ep = sc.next_used_ep();
                let mut lb = 0usize;
                for ci in 0..sc.comp_checks[cid].len() {
                    let c = sc.comp_checks[cid][ci] as usize;
                    if !state.unsatisfied(c) {
                        continue;
                    }
                    let mut disj = true;
                    for &q_u32 in code.hr(c) {
                        let q = q_u32 as usize;
                        if !state.is_forbidden(q) && sc.site_used[q] == ep {
                            disj = false;
                            break;
                        }
                    }
                    if disj {
                        lb += 1;
                        for &q_u32 in code.hr(c) {
                            let q = q_u32 as usize;
                            if !state.is_forbidden(q) {
                                sc.site_used[q] = ep;
                            }
                        }
                    }
                }
                sum_lb = sum_lb.saturating_add(lb);
                if sum_lb > eff_b {
                    return (PruneDecision::Prune(PruneReason::Fractional), false);
                }
            }
        }

        // 5. Exact `Best2` homology prune when ALL components solved exactly & `total_sig == 0`!
        if all_exact && track_hom && total_sig == [0u64; 4] {
            if min_delta == usize::MAX || sum_lb.saturating_add(min_delta) > eff_b {
                return (PruneDecision::Prune(PruneReason::Fractional), true);
            }
        }

        (PruneDecision::Continue, false)
    });

    if !matches!(dec, PruneDecision::Continue) {
        if used_hom {
            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
    }
    dec
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn compsep_best2_exact_homology_prunes_trivial_cheapest_and_preserves_oracle() {
        // Two disconnected components with stabilizer `z = [0, 1, 2, 3, 4, 5]`:
        // Select site 0 (`wt = 1`), leaving:
        // - Component A = {1, 2} with check c0 = [0, 1, 2] (unsat -> min wt 1: `{1}` or `{2}`)
        //   and check c1 = [1, 2] (Wait: c1 = [1, 2] satisfied -> x_1 == x_2 -> {1, 2} is unique ->
        //   Wait: use c0 = [0, 1], c1 = [0, 2] so `{1, 2}` is forced in A, weight 2!).
        // - Component B = {3, 4, 5} with checks c2 = [3, 4], c3 = [4, 5] (both satisfied ->
        //   solutions in B are `∅` (weight 0) and `{3, 4, 5}` (weight 3)!).
        // Check CSS orthogonality with `z = [0, 1, 2, 3, 4, 5]`?
        //   c0=[0,1] (2), c1=[0,2] (2), c2=[3,4] (2), c3=[4,5] (2) -> ALL EVEN!
        // Look at `{0, 1, 2}` vs `{0, 1, 2, 3, 4, 5}`:
        // - Wait: here `{0, 1, 2}` is NONTRIVIAL and `{0, 1, 2, 3, 4, 5} == z` is TRIVIAL!
        // Flip it so the CHEAPEST completion `{0, 1, 2}` IS the stabilizer `z = [0, 1, 2]` (no,
        // `c0=[0,1], c1=[0,2]` intersect `z=[0,1,2]` in 2 each = EVEN -> valid CSS stabilizer `z = [0,1,2]`!)!
        // NOW check!
        // - Component A = {1, 2}: unique completion `{1, 2}` (weight 2) makes `{0, 1, 2} == z` (TRIVIAL, `total_sig == 0`, `delta_A = INF`!).
        // - Component B = {3, 4, 5}: `∅` (weight 0, `sig = 0`) vs `{3, 4, 5}` (weight 3, `sig != 0`, `delta_B = 3`!).
        // Therefore minimum NONTRIVIAL completion weight = `2 + 3 = 5` (`{1, 2, 3, 4, 5}`, full wt 6)!
        // - At `budget = 4`: `sum_lb = 2 <= 4`, `total_sig == 0`, `2 + delta_B = 5 > 4` -> MUST PRUNE & bump `hom_dep_events` + `prefix_dep_events`!
        // - At `budget = 5`: `2 + 3 = 5 <= 5` -> MUST CONTINUE (preserving valid weight-6 logical `{0,1,2,3,4,5}`)!
        let prob = SectorProblem {
            label: "w32_compsep_best2".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: vec![
                BitVec::from_support(6, &[0, 1]).unwrap(),
                BitVec::from_support(6, &[0, 2]).unwrap(),
                BitVec::from_support(6, &[3, 4]).unwrap(),
                BitVec::from_support(6, &[4, 5]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(6, &[0, 1, 2]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 8);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);

        let h0 = st.hom_dep_events;
        let p0 = st.prefix_dep_events;
        let dec_p = run_w32_compsep(&code, &mut st, 1, 4, "test_best2_prune");
        assert!(matches!(dec_p, PruneDecision::Prune(PruneReason::Fractional)));
        assert!(st.hom_dep_events > h0);
        assert!(st.prefix_dep_events > p0);

        let dec_k = run_w32_compsep(&code, &mut st, 1, 5, "test_best2_keep");
        assert!(matches!(dec_k, PruneDecision::Continue));
    }

    #[test]
    fn compsep_end_to_end_exact_parity_and_mt_determinism_vs_p0() {
        let prob = SectorProblem {
            label: "w32_compsep_e2e_ext16".to_string(),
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
                "w28-base+w32compsep",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w32compsep",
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
