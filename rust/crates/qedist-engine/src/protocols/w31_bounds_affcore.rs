//! Wave 31b `W31b-B1.3` (`--w31-affcore` / `+w31affcore`):
//! Exact `1-Peel + 2-Contract` Parity Union-Find `AffCore` Root Collapse (`wt <= 3`, ALL `max_row`).
//!
//! Removes `w6.rs`'s `max_row >= 8` restriction on confined-kernel root collapse so weight-6
//! codes (`bb_2880`, `bb_1728`, `pk_b3_1270`, `640-16-40`, and all `|Aut| == 1` codes) collapse
//! low-nullity roots directly at `wt <= 3`:
//! 1. Reduces `H_F x = b` via parity union-find `x_j = y_{root(j)} ^ par(j)`:
//!    - Empty odd row (`0 == 1`) -> instant `Prune(Fractional)`.
//!    - Singleton row (`y_g = v`) -> `1-Peel`: fix group `g` and accumulate exact physical weight.
//!    - 2-group row (`y_a ^ y_b = rel`) -> `2-Contract`: merge `b` into `a`, tracking exact
//!      2-orientation physical weights `(cnt0, cnt1)` so `x_u ^ x_v = 1` has costs `[1, 1]`, not `2`!
//! 2. Re-orients every surviving free group `z_g = y_g ^ pref[g]` so `cost(z_g) = min + delta_g * z_g`
//!    (`delta_g = |cnt0 - cnt1| >= 0`), yielding immediate `base_wt > budget` pruning.
//! 3. Runs exact GF(2) RREF on the contracted groups (`nu <= 20`) and exact DP-counted weighted
//!    enumeration (`<= 32_768` feasible free-variable assignments), returning `Witness` on any
//!    valid nontrivial logical or `Prune(Fractional)` when 100% exhausted!
//! - 100% pure portable Rust, deterministic (`gmt`, `gisa`, `gshd` exact).

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{SearchState, Witness};

const MAX_AFF_FREE: usize = 1024;
const MAX_AFF_NU: usize = 20;
const MAX_AFF_ENUM: u64 = 32_768;
const MAX_PEEL_PASSES: usize = 16;

struct ParityUf {
    parent: Vec<u16>,
    par: Vec<u8>,
    cnt0: Vec<u16>,
    cnt1: Vec<u16>,
    fixed: Vec<i8>, // -1 = unfixed, 0 or 1 = fixed value of `y_root`
}

impl ParityUf {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).map(|i| i as u16).collect(),
            par: vec![0u8; n],
            cnt0: vec![1u16; n],
            cnt1: vec![0u16; n],
            fixed: vec![-1i8; n],
        }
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

    /// Merge distinct unfixed root `b` into root `a` under `y_b = y_a ^ rel`.
    #[inline]
    fn union_roots(&mut self, a: usize, b: usize, rel: u8) {
        debug_assert_ne!(a, b);
        debug_assert_eq!(self.parent[a] as usize, a);
        debug_assert_eq!(self.parent[b] as usize, b);
        self.parent[b] = a as u16;
        self.par[b] = rel;
        if rel == 0 {
            self.cnt0[a] += self.cnt0[b];
            self.cnt1[a] += self.cnt1[b];
        } else {
            self.cnt0[a] += self.cnt1[b];
            self.cnt1[a] += self.cnt0[b];
        }
    }
}

#[inline(always)]
fn first_set_bit(words: &[u64]) -> Option<usize> {
    for (wi, &w) in words.iter().enumerate() {
        if w != 0 {
            return Some((wi << 6) + (w.trailing_zeros() as usize));
        }
    }
    None
}

#[inline(always)]
fn words_weight(words: &[u64]) -> usize {
    words.iter().map(|&w| w.count_ones() as usize).sum()
}

struct AffEnumCtx<'a> {
    code: &'a CsrCode,
    nw: usize,
    wt: usize,
    base_wt: usize,
    b_rem: usize,
    max_wt: usize,
    base_words: &'a [u64],
    group_sites: &'a [Vec<u32>],
    delta_vec: &'a [usize],
    free_cols: &'a [usize],
    piv_cols: &'a [usize],
    piv_rhs: &'a [u8],
    piv_free_mask: &'a [u32],
    free_order: &'a [usize],
    cand_words: Vec<u64>,
}

impl<'a> AffEnumCtx<'a> {
    fn dfs(&mut self, idx: usize, alpha: u32, free_cost: usize) -> Option<Witness> {
        if idx == self.free_order.len() {
            let mut total_excess = free_cost;
            for pi in 0..self.piv_cols.len() {
                let p_val = self.piv_rhs[pi]
                    ^ (((self.piv_free_mask[pi] & alpha).count_ones() & 1) as u8);
                if p_val != 0 {
                    total_excess += self.delta_vec[self.piv_cols[pi]];
                    if total_excess > self.b_rem {
                        return None;
                    }
                }
            }
            // Reconstruct exact physical codeword `base_words ^ XOR_{g: z_g == 1} group_sites[g]`.
            self.cand_words.copy_from_slice(self.base_words);
            let mut a = alpha;
            while a != 0 {
                let j = a.trailing_zeros() as usize;
                a &= a - 1;
                let g = self.free_cols[j];
                for &q_u32 in &self.group_sites[g] {
                    let q = q_u32 as usize;
                    self.cand_words[q >> 6] ^= 1u64 << (q & 63);
                }
            }
            for pi in 0..self.piv_cols.len() {
                let p_val = self.piv_rhs[pi]
                    ^ (((self.piv_free_mask[pi] & alpha).count_ones() & 1) as u8);
                if p_val != 0 {
                    let g = self.piv_cols[pi];
                    for &q_u32 in &self.group_sites[g] {
                        let q = q_u32 as usize;
                        self.cand_words[q >> 6] ^= 1u64 << (q & 63);
                    }
                }
            }
            let cur_wt = words_weight(&self.cand_words);
            debug_assert_eq!(cur_wt, self.wt + self.base_wt + total_excess);
            if cur_wt > 0
                && cur_wt <= self.max_wt
                && self.code.stab_basis.is_nontrivial_words(&self.cand_words)
            {
                let mut sup = Vec::with_capacity(cur_wt);
                for w in 0..self.nw {
                    let mut m = self.cand_words[w];
                    let base = w << 6;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        m &= m - 1;
                        sup.push(base + b);
                    }
                }
                return Some(Witness {
                    support: sup,
                    weight: cur_wt,
                });
            }
            return None;
        }

        let j = self.free_order[idx];
        let dj = self.delta_vec[self.free_cols[j]];
        // Branch `z_{free_j} = 0` first, then `1` if excess budget permits.
        if let Some(w) = self.dfs(idx + 1, alpha, free_cost) {
            return Some(w);
        }
        if free_cost + dj <= self.b_rem {
            if let Some(w) = self.dfs(idx + 1, alpha | (1u32 << j), free_cost + dj) {
                return Some(w);
            }
        }
        None
    }
}

/// Run exact `1-Peel + 2-Contract` parity union-find `AffCore` collapse at `wt <= 3`.
pub fn run_w31_affcore(
    code: &CsrCode,
    state: &SearchState,
    wt: usize,
    budget: usize,
) -> PruneDecision {
    let nw = code.n_words;
    let mut free_cnt = 0usize;
    for w in 0..nw {
        free_cnt += state.free_mask[w].count_ones() as usize;
    }
    if free_cnt == 0 || free_cnt > MAX_AFF_FREE {
        return PruneDecision::Continue;
    }

    // Collect free sites `0..nf`.
    let mut free_sites: Vec<u32> = Vec::with_capacity(free_cnt);
    let mut site_to_col = vec![u16::MAX; code.n];
    for w in 0..nw {
        let mut fm = state.free_mask[w];
        let base = w << 6;
        while fm != 0 {
            let q = base + (fm.trailing_zeros() as usize);
            fm &= fm - 1;
            if q < code.n {
                site_to_col[q] = free_sites.len() as u16;
                free_sites.push(q as u32);
            }
        }
    }
    let nf = free_sites.len();
    if nf == 0 {
        return PruneDecision::Continue;
    }
    // Every completion uses at most `nf` additional free sites (prevents unbounded DP allocation).
    let budget = budget.min(nf);

    // Build active check list over `0..nf`.
    let mut chk_cols: Vec<Vec<u16>> = Vec::new();
    let mut chk_rhs: Vec<u8> = Vec::new();
    for ci in 0..code.m {
        let rhs = u8::from(state.unsatisfied(ci));
        let mut cols = Vec::new();
        for &q_u32 in code.hr(ci) {
            let col = site_to_col[q_u32 as usize];
            if col != u16::MAX {
                cols.push(col);
            }
        }
        if cols.is_empty() {
            if rhs != 0 {
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            continue;
        }
        chk_cols.push(cols);
        chk_rhs.push(rhs);
    }
    let mut chk_alive = vec![true; chk_cols.len()];

    // Iterative `1-Peel + 2-Contract` parity union-find reduction.
    let mut uf = ParityUf::new(nf);
    let mut fixed_wt = 0usize;
    let mut g_seen = vec![0u32; nf];
    let mut g_cnt = vec![0u8; nf];
    let mut ep = 0u32;
    let mut live_gs: Vec<usize> = Vec::with_capacity(16);

    for _pass in 0..MAX_PEEL_PASSES {
        let mut progress = false;
        for ci in 0..chk_cols.len() {
            if !chk_alive[ci] {
                continue;
            }
            ep = ep.wrapping_add(1);
            if ep == 0 {
                g_seen.fill(0);
                ep = 1;
            }
            live_gs.clear();
            let mut rhs = chk_rhs[ci];
            for &col_u16 in &chk_cols[ci] {
                let (g, p) = uf.find(col_u16 as usize);
                if uf.fixed[g] >= 0 {
                    rhs ^= (uf.fixed[g] as u8) ^ p;
                } else {
                    rhs ^= p;
                    if g_seen[g] != ep {
                        g_seen[g] = ep;
                        g_cnt[g] = 1;
                        live_gs.push(g);
                    } else {
                        g_cnt[g] ^= 1;
                    }
                }
            }
            live_gs.retain(|&g| g_cnt[g] == 1);
            match live_gs.len() {
                0 => {
                    if rhs != 0 {
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    chk_alive[ci] = false;
                }
                1 => {
                    let g0 = live_gs[0];
                    uf.fixed[g0] = rhs as i8;
                    fixed_wt += if rhs == 0 {
                        uf.cnt1[g0] as usize
                    } else {
                        uf.cnt0[g0] as usize
                    };
                    if fixed_wt > budget {
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    chk_alive[ci] = false;
                    progress = true;
                }
                2 => {
                    let g0 = live_gs[0];
                    let g1 = live_gs[1];
                    uf.union_roots(g0, g1, rhs);
                    chk_alive[ci] = false;
                    progress = true;
                }
                _ => {}
            }
        }
        if !progress {
            break;
        }
    }

    // Collect surviving unfixed groups `0..ng` and compute exact `base_wt`, `pref`, `delta`.
    let mut root_to_gi = vec![usize::MAX; nf];
    let mut pref_vec: Vec<u8> = Vec::new();
    let mut delta_vec: Vec<usize> = Vec::new();
    let mut base_wt = fixed_wt;
    for r in 0..nf {
        if uf.parent[r] as usize == r && uf.fixed[r] < 0 {
            let c0 = uf.cnt0[r] as usize;
            let c1 = uf.cnt1[r] as usize;
            let (mn, pref, del) = if c0 < c1 {
                (c0, 1u8, c1 - c0)
            } else {
                (c1, 0u8, c0 - c1)
            };
            base_wt += mn;
            root_to_gi[r] = pref_vec.len();
            pref_vec.push(pref);
            delta_vec.push(del);
        }
    }
    if base_wt > budget {
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    let ng = pref_vec.len();
    let b_rem = budget - base_wt;
    let max_wt = wt + budget;

    // Build `base_words` (state.selected + all sites active when `z = 0`) and `group_sites`.
    let mut base_words = state.selected.words().to_vec();
    let mut group_sites: Vec<Vec<u32>> = vec![Vec::new(); ng];
    for col in 0..nf {
        let (r, p) = uf.find(col);
        let q = free_sites[col] as usize;
        if uf.fixed[r] >= 0 {
            let x_val = (uf.fixed[r] as u8) ^ p;
            if x_val != 0 {
                base_words[q >> 6] ^= 1u64 << (q & 63);
            }
        } else {
            let gi = root_to_gi[r];
            let x_default = pref_vec[gi] ^ p;
            if x_default != 0 {
                base_words[q >> 6] ^= 1u64 << (q & 63);
            }
            group_sites[gi].push(q as u32);
        }
    }

    if ng == 0 {
        // Verify EVERY surviving active row against the unique fixed assignment before returning!
        for ci in 0..chk_cols.len() {
            if !chk_alive[ci] {
                continue;
            }
            let mut rhs = chk_rhs[ci];
            for &col_u16 in &chk_cols[ci] {
                let (r, p) = uf.find(col_u16 as usize);
                rhs ^= (uf.fixed[r] as u8) ^ p;
            }
            if rhs != 0 {
                return PruneDecision::Prune(PruneReason::Fractional);
            }
        }
        let cur_wt = words_weight(&base_words);
        debug_assert_eq!(cur_wt, wt + base_wt);
        if cur_wt > 0 && cur_wt <= max_wt && code.stab_basis.is_nontrivial_words(&base_words) {
            let mut sup = Vec::with_capacity(cur_wt);
            for w in 0..nw {
                let mut m = base_words[w];
                let base = w << 6;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    sup.push(base + b);
                }
            }
            return PruneDecision::Witness(Witness {
                support: sup,
                weight: cur_wt,
            });
        }
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    // Fast pre-gate before RREF on surviving unfixed groups.
    let act_m = chk_alive.iter().filter(|&&b| b).count();
    if ng > act_m + MAX_AFF_NU {
        return PruneDecision::Continue;
    }

    // Forward GF(2) elimination on `ng` oriented group variables `z_0..z_{ng-1}`.
    let g_words = ng.div_ceil(64);
    let mut piv_rows: Vec<Option<Vec<u64>>> = vec![None; ng];
    let mut piv_rhs_all = vec![0u8; ng];
    let mut rank = 0usize;
    let mut row_buf = vec![0u64; g_words];
    let mut rem_act = act_m;

    for ci in 0..chk_cols.len() {
        if !chk_alive[ci] {
            continue;
        }
        if ng > rank + rem_act + MAX_AFF_NU {
            return PruneDecision::Continue;
        }
        rem_act -= 1;

        ep = ep.wrapping_add(1);
        if ep == 0 {
            g_seen.fill(0);
            ep = 1;
        }
        live_gs.clear();
        let mut rhs = chk_rhs[ci];
        for &col_u16 in &chk_cols[ci] {
            let (g, p) = uf.find(col_u16 as usize);
            if uf.fixed[g] >= 0 {
                rhs ^= (uf.fixed[g] as u8) ^ p;
            } else {
                rhs ^= p;
                if g_seen[g] != ep {
                    g_seen[g] = ep;
                    g_cnt[g] = 1;
                    live_gs.push(g);
                } else {
                    g_cnt[g] ^= 1;
                }
            }
        }
        row_buf.fill(0);
        let mut any_bit = false;
        for &g in &live_gs {
            if g_cnt[g] == 1 {
                let gi = root_to_gi[g];
                rhs ^= pref_vec[gi];
                row_buf[gi >> 6] |= 1u64 << (gi & 63);
                any_bit = true;
            }
        }
        if !any_bit {
            if rhs != 0 {
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            continue;
        }

        loop {
            let Some(p) = first_set_bit(&row_buf) else {
                if rhs != 0 {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                break;
            };
            if let Some(ref prow) = piv_rows[p] {
                for w in 0..g_words {
                    row_buf[w] ^= prow[w];
                }
                rhs ^= piv_rhs_all[p];
            } else {
                piv_rows[p] = Some(row_buf.clone());
                piv_rhs_all[p] = rhs;
                rank += 1;
                break;
            }
        }
    }

    let nu = ng - rank;
    if nu > MAX_AFF_NU {
        return PruneDecision::Continue;
    }

    // Back-substitution to strict RREF.
    for p in (0..ng).rev() {
        let Some(prow) = piv_rows[p].clone() else {
            continue;
        };
        let prhs = piv_rhs_all[p];
        let pw = p >> 6;
        let pbit = 1u64 << (p & 63);
        for q in 0..p {
            if let Some(ref mut qrow) = piv_rows[q] {
                if (qrow[pw] & pbit) != 0 {
                    for w in 0..g_words {
                        qrow[w] ^= prow[w];
                    }
                    piv_rhs_all[q] ^= prhs;
                }
            }
        }
    }

    let mut free_cols: Vec<usize> = Vec::with_capacity(nu);
    let mut piv_cols: Vec<usize> = Vec::with_capacity(rank);
    for g in 0..ng {
        if piv_rows[g].is_some() {
            piv_cols.push(g);
        } else {
            free_cols.push(g);
        }
    }
    debug_assert_eq!(free_cols.len(), nu);

    // Exact DP count of feasible free-variable assignments with `sum delta[f_j] * alpha_j <= b_rem`.
    let mut dp = vec![0u64; b_rem + 1];
    dp[0] = 1;
    for &fc in &free_cols {
        let d = delta_vec[fc];
        if d == 0 {
            for x in dp.iter_mut() {
                *x = x.saturating_mul(2);
            }
        } else if d <= b_rem {
            for w in (d..=b_rem).rev() {
                dp[w] = dp[w].saturating_add(dp[w - d]);
            }
        }
    }
    let total_feas: u64 = dp.iter().copied().fold(0u64, u64::saturating_add);
    if total_feas > MAX_AFF_ENUM {
        return PruneDecision::Continue;
    }

    // Extract compact `u32` free-column masks for each pivot row (`nu <= 20`).
    let mut piv_rhs: Vec<u8> = Vec::with_capacity(piv_cols.len());
    let mut piv_free_mask: Vec<u32> = Vec::with_capacity(piv_cols.len());
    for &p in &piv_cols {
        let prow = piv_rows[p].as_ref().expect("pivot");
        let mut fm = 0u32;
        for (j, &fc) in free_cols.iter().enumerate() {
            if (prow[fc >> 6] & (1u64 << (fc & 63))) != 0 {
                fm |= 1u32 << j;
            }
        }
        piv_rhs.push(piv_rhs_all[p]);
        piv_free_mask.push(fm);
    }

    // Order free variables by descending `delta` so heavy excess costs prune earliest.
    let mut free_order: Vec<usize> = (0..nu).collect();
    free_order.sort_by_key(|&j| (usize::MAX - delta_vec[free_cols[j]], j));

    let mut ctx = AffEnumCtx {
        code,
        nw,
        wt,
        base_wt,
        b_rem,
        max_wt,
        base_words: &base_words,
        group_sites: &group_sites,
        delta_vec: &delta_vec,
        free_cols: &free_cols,
        piv_cols: &piv_cols,
        piv_rhs: &piv_rhs,
        piv_free_mask: &piv_free_mask,
        free_order: &free_order,
        cand_words: vec![0u64; nw],
    };

    if let Some(witness) = ctx.dfs(0, 0, 0) {
        PruneDecision::Witness(witness)
    } else {
        PruneDecision::Prune(PruneReason::Fractional)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_prob(n: usize, checks: &[&[usize]], stabs: &[&[usize]]) -> SectorProblem {
        SectorProblem {
            label: "w31_affcore_test".to_string(),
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
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        }
    }

    #[test]
    fn affcore_2contract_exact_orientation_weight_and_witness() {
        // Test exact 2-orientation cost on `x_1 ^ x_2 = 1`:
        // Checks:
        //   c0 = [0, 1, 2]  (when site 0 is selected -> rhs = 1 -> x_1 ^ x_2 = 1, cost = [1, 1], NOT 2!)
        //   c1 = [1, 3]     (x_1 ^ x_3 = 0 -> x_3 = x_1)
        //   c2 = [2, 4]     (x_2 ^ x_4 = 0 -> x_4 = x_2)
        // Total group {1,3,2,4}:
        //   - if y = 0: x_1=0, x_3=0, x_2=1, x_4=1 -> weight 2 on F -> full codeword {0, 2, 4} (weight 3)!
        //   - if y = 1: x_1=1, x_3=1, x_2=0, x_4=0 -> weight 2 on F -> full codeword {0, 1, 3} (weight 3)!
        // With budget = 2 (max_wt = 3): MUST find Witness of weight 3!
        // With budget = 1 (max_wt = 2): base_wt = 2 > 1 -> MUST Prune(Fractional)!
        let prob = mk_prob(5, &[&[0, 1, 2], &[1, 3], &[2, 4]], &[]);
        let code = CsrCode::from_sector_problem(&prob).unwrap();

        let mut st = SearchState::new(&code, 5);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);

        let dec_prune = run_w31_affcore(&code, &st, 1, 1);
        assert!(matches!(dec_prune, PruneDecision::Prune(PruneReason::Fractional)));

        let dec_wit = run_w31_affcore(&code, &st, 1, 2);
        match dec_wit {
            PruneDecision::Witness(w) => {
                assert_eq!(w.weight, 3);
                assert!(w.support == vec![0, 2, 4] || w.support == vec![0, 1, 3]);
            }
            other => panic!("expected weight-3 witness, got {other:?}"),
        }
    }

    #[test]
    fn affcore_end_to_end_w6_parity_vs_p0() {
        // Weight-4/6 CSS code (max_row = 6 < 8, where legacy `w19_r1_b2` is disabled!):
        // Verify `w28-base+w31affcore` matches `P0` across cutoffs 3..=6!
        let prob = mk_prob(
            12,
            &[
                &[0, 1, 2, 3],
                &[2, 3, 4, 5],
                &[4, 5, 6, 7],
                &[6, 7, 8, 9],
                &[8, 9, 10, 11],
                &[0, 1, 4, 5, 8, 9],
            ],
            &[&[0, 1, 2, 3], &[6, 7, 8, 9]],
        );
        for cutoff in [3usize, 4, 5, 6] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_aff = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31affcore",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_aff.status, "cutoff={cutoff}");
            assert_eq!(
                r_p0.witness.as_ref().map(|w| w.weight),
                r_aff.witness.as_ref().map(|w| w.weight),
                "cutoff={cutoff}"
            );
        }
    }
}
