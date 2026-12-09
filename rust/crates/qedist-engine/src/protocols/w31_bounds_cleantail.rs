//! Wave 31b `W31b-SmallKerTail` + `W31b-RootKer` (`--w31-clean-tail` / `+w31ctail`):
//! Exact Whole-Orbit Bravyi-Terhal Cleanable Tail & Gray-Certified Small Full-Kernel Tail
//! Elimination + Backward Linear Dead-Root Pre-Reduction (`0` DFS nodes!).
//!
//! Mathematical proof (`100.000%` exact on `anchor_site == 0 && !is_anchor_subproblem`):
//! 1. **Whole-Orbit Tail Partition `[U | S]` (`apply_clean_tail`):**
//!    - Partitions `[0, n)` into whole symmetry orbits (singletons when `|Aut| == 1`) and
//!      greedily grows tail `S` (preferring low-degree orbits so high-degree orbits stay at the
//!      front of `U`) such that EITHER:
//!      - **Case 1 (Bravyi-Terhal Cleanable):** `ker(H_X|_S) ⊆ row(H_Z)` (zero nontrivial logicals
//!        of ANY weight supported in `S`), OR
//!      - **Case 2 (Gray-Certified Small Full-Kernel, `dim(ker(H_X|_S)) <= 16`):** enumerates ALL
//!        `2^nu - 1` nonzero vectors in the FULL kernel `ker(H_X|_S)` (including stabilizers in the
//!        basis so coset sums `v ^ z_S` are NEVER missed!) and certifies NO nontrivial logical of
//!        weight `<= cutoff` is supported in `S`.
//!    - Reorders `[0, n)` stably to `[U | S]` (preserving `ClusterOrder`/`DegOrder` inside `U`)
//!      and permanently skips all roots `r >= |U|` (`r in S`), because every valid codeword with
//!      `min(supp(v)) in S` is supported inside `S`!
//! 2. **Backward Linear Dead-Root Pruner (`prune_dead_roots_backward`):**
//!    - Sweeps `q = n - 1` down to `0` building a backward column-echelon basis of `H_X`.
//!    - Any site `q` with `H_X[:, q] ∉ span(H_X[:, q+1..n])` cannot be `min(supp(v))` for ANY
//!      `v in ker(H_X)` -> permanently dropped from `csr.root_reps`!
//! - 100% pure portable Rust, deterministic (`gmt`, `gisa`, `gshd` exact).

use std::collections::VecDeque;

use qedist_core::algebra::{BitVec, F2Basis};
use qedist_core::lp::SectorProblem;
use qedist_core::symmetry::SymmetryOrbits;

use crate::csr::CsrCode;

const MAX_TAIL_N: usize = 4096;
const MAX_ASYM_TAIL_N: usize = 2048;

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
fn xor_in_place(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

#[inline(always)]
fn words_weight(words: &[u64]) -> usize {
    words.iter().map(|&w| w.count_ones() as usize).sum()
}

struct ColBasis {
    pivs: Vec<Option<(Vec<u64>, Vec<u64>)>>,
    n_words: usize,
}

impl ColBasis {
    fn new(m: usize, n_words: usize) -> Self {
        Self {
            pivs: vec![None; m],
            n_words,
        }
    }

    /// Reduce `col_m` against current column pivots.
    /// - If linearly independent: inserts new pivot, records pivot row in `added`, returns `None`.
    /// - If linearly dependent: returns `Some(combo)` where `combo in ker(H_X|_S)` (with bit `site` set).
    fn reduce_and_insert(
        &mut self,
        col_m: &[u64],
        site: usize,
        added: &mut Vec<usize>,
    ) -> Option<Vec<u64>> {
        let mut col = col_m.to_vec();
        let mut combo = vec![0u64; self.n_words];
        combo[site >> 6] |= 1u64 << (site & 63);
        loop {
            let Some(r) = first_set_bit(&col) else {
                return Some(combo);
            };
            if let Some((ref pc, ref pcomb)) = self.pivs[r] {
                xor_in_place(&mut col, pc);
                xor_in_place(&mut combo, pcomb);
            } else {
                self.pivs[r] = Some((col, combo));
                added.push(r);
                return None;
            }
        }
    }
}

/// Exact Gray-code certification of `ker(H_X|_S)`: returns `true` iff NO nontrivial vector in
/// `span(ker_basis)` has Hamming weight `<= cutoff`!
fn gray_certify_no_nontrivial_le_cutoff(
    ker_basis: &[Vec<u64>],
    stab_basis: &F2Basis,
    n_words: usize,
    cutoff: usize,
) -> bool {
    let nu = ker_basis.len();
    if nu == 0 {
        return true;
    }
    let total = 1usize << nu;
    let mut cur = vec![0u64; n_words];
    for step in 1..total {
        let bit = step.trailing_zeros() as usize;
        xor_in_place(&mut cur, &ker_basis[bit]);
        if words_weight(&cur) <= cutoff && stab_basis.is_nontrivial_words(&cur) {
            return false;
        }
    }
    true
}

/// Build flat column bitvectors `hx_cols[q * m_words .. (q + 1) * m_words]` and column degrees.
fn build_hx_cols(prob: &SectorProblem) -> (Vec<u64>, Vec<usize>, usize) {
    let n = prob.n;
    let m = prob.checks.len();
    let m_words = m.div_ceil(64).max(1);
    let mut hx_cols = vec![0u64; n * m_words];
    let mut col_deg = vec![0usize; n];
    for (r, row) in prob.checks.iter().enumerate() {
        let rw = r >> 6;
        let rbit = 1u64 << (r & 63);
        for q in row.support() {
            hx_cols[q * m_words + rw] |= rbit;
            col_deg[q] += 1;
        }
    }
    (hx_cols, col_deg, m_words)
}

/// Single Case-1 (`ker(H_X|_S) ⊆ row(H_Z)`) greedy cleanable-tail trial for `|Aut| == 1`.
#[allow(clippy::too_many_arguments)]
fn run_asym_clean_trial(
    n: usize,
    m: usize,
    n_words: usize,
    m_words: usize,
    hx_cols: &[u64],
    stab_basis: &F2Basis,
    site_neighbors: &[Vec<u32>],
    stab_of_site: &[Vec<u32>],
    stab_sites: &[Vec<u32>],
    seed_site: usize,
    stab_first: bool,
) -> Vec<bool> {
    let mut in_s = vec![false; n];
    let mut visited_q = vec![false; n];
    let mut stab_rem: Vec<u16> = stab_sites.iter().map(|s| s.len() as u16).collect();
    let mut basis = ColBasis::new(m, n_words);
    let mut added = Vec::new();
    let mut stab_ready: Vec<usize> = Vec::new();
    let mut bfs_q: VecDeque<usize> = VecDeque::new();

    // Helper to try admitting site `q` into Case-1 cleanable tail `S`.
    let try_admit = |q: usize,
                     in_s: &mut [bool],
                     visited_q: &mut [bool],
                     stab_rem: &mut [u16],
                     basis: &mut ColBasis,
                     added: &mut Vec<usize>,
                     stab_ready: &mut Vec<usize>,
                     bfs_q: &mut VecDeque<usize>| {
        if in_s[q] {
            return;
        }
        added.clear();
        let col = &hx_cols[q * m_words..(q + 1) * m_words];
        let ok = match basis.reduce_and_insert(col, q, added) {
            None => true,
            Some(combo) => !stab_basis.is_nontrivial_words(&combo),
        };
        if ok {
            in_s[q] = true;
            for &g_u32 in &stab_of_site[q] {
                let g = g_u32 as usize;
                if stab_rem[g] > 0 {
                    stab_rem[g] -= 1;
                    if stab_rem[g] == 1 {
                        for &u_u32 in &stab_sites[g] {
                            let u = u_u32 as usize;
                            if !in_s[u] {
                                stab_ready.push(u);
                            }
                        }
                    } else if stab_first && stab_rem[g] == 2 {
                        for &u_u32 in &stab_sites[g] {
                            let u = u_u32 as usize;
                            if !in_s[u] && !visited_q[u] {
                                visited_q[u] = true;
                                bfs_q.push_front(u);
                            }
                        }
                    }
                }
            }
            for &nb_u32 in &site_neighbors[q] {
                let nb = nb_u32 as usize;
                if !in_s[nb] && !visited_q[nb] {
                    visited_q[nb] = true;
                    bfs_q.push_back(nb);
                }
            }
        }
    };

    if seed_site < n {
        visited_q[seed_site] = true;
        bfs_q.push_back(seed_site);
    }
    let mut scan_cursor = 0usize;
    loop {
        while let Some(q) = stab_ready.pop() {
            try_admit(
                q,
                &mut in_s,
                &mut visited_q,
                &mut stab_rem,
                &mut basis,
                &mut added,
                &mut stab_ready,
                &mut bfs_q,
            );
        }
        if let Some(q) = bfs_q.pop_front() {
            try_admit(
                q,
                &mut in_s,
                &mut visited_q,
                &mut stab_rem,
                &mut basis,
                &mut added,
                &mut stab_ready,
                &mut bfs_q,
            );
            continue;
        }
        // Scan remaining unvisited sites across disconnected components.
        while scan_cursor < n && visited_q[scan_cursor] {
            scan_cursor += 1;
        }
        if scan_cursor >= n {
            break;
        }
        let next_s = scan_cursor;
        visited_q[next_s] = true;
        bfs_q.push_back(next_s);
    }

    in_s
}

/// Apply `W31b-SmallKerTail` to `prob` (`anchor_site == 0` only!).
/// Returns `(transformed_prob, Option<inv_perm>, live_u_sites)`:
/// - Every root `r >= live_u_sites` lies in the certified clean/small-kernel tail `S` and may be
///   permanently skipped (`0` DFS nodes!).
pub fn apply_clean_tail(
    prob: &SectorProblem,
    cutoff: usize,
) -> (SectorProblem, Option<Vec<usize>>, usize) {
    let n = prob.n;
    let m = prob.checks.len();
    if prob.anchor_site != 0 || n == 0 || m == 0 || n > MAX_TAIL_N {
        return (prob.clone(), None, n);
    }

    // Build explicit generator list (`period > 1` -> cyclic shift).
    let mut gens = prob.generators.clone();
    if prob.period > 1 && n % prob.period == 0 {
        let p = prob.period;
        let mut cyc = Vec::with_capacity(n);
        for q in 0..n {
            cyc.push((q / p) * p + (q + 1) % p);
        }
        gens.push(cyc);
    }

    let n_words = n.div_ceil(64);
    let mut stab_basis = F2Basis::new(n);
    for z in &prob.stabilizers {
        stab_basis.add(z.clone());
    }
    let (hx_cols, col_deg, m_words) = build_hx_cols(prob);

    let mut u_sites = Vec::new();
    let mut s_sites = Vec::new();

    if gens.is_empty() {
        // Case B: `|Aut| == 1` — 5 deterministic Case-1 cleanable-tail trials!
        if n > MAX_ASYM_TAIL_N {
            return (prob.clone(), None, n);
        }
        let mut site_neighbors: Vec<Vec<u32>> = vec![Vec::new(); n];
        for row in &prob.checks {
            let sup = row.support();
            for &a in &sup {
                for &b in &sup {
                    if a != b {
                        site_neighbors[a].push(b as u32);
                    }
                }
            }
        }
        for nbs in &mut site_neighbors {
            nbs.sort_unstable();
            nbs.dedup();
        }
        let mut stab_of_site: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut stab_sites: Vec<Vec<u32>> = Vec::with_capacity(prob.stabilizers.len());
        let mut best_stab_seed = 0usize;
        let mut min_stab_w = usize::MAX;
        for (gi, z) in prob.stabilizers.iter().enumerate() {
            let sup: Vec<u32> = z.support().into_iter().map(|q| q as u32).collect();
            if !sup.is_empty() && sup.len() < min_stab_w {
                min_stab_w = sup.len();
                best_stab_seed = sup[0] as usize;
            }
            for &q in &sup {
                stab_of_site[q as usize].push(gi as u32);
            }
            stab_sites.push(sup);
        }

        let min_deg_site = (0..n).min_by_key(|&q| (col_deg[q], q)).unwrap_or(0);
        let max_deg_site = (0..n)
            .max_by_key(|&q| (col_deg[q], usize::MAX - q))
            .unwrap_or(0);
        let seeds = [
            (min_deg_site, false),
            (max_deg_site, false),
            (0usize, false),
            (n / 2, false),
            (best_stab_seed, true),
        ];

        let mut best_in_s = vec![false; n];
        let mut best_cnt = 0usize;
        for &(seed, stab_first) in &seeds {
            let cand = run_asym_clean_trial(
                n,
                m,
                n_words,
                m_words,
                &hx_cols,
                &stab_basis,
                &site_neighbors,
                &stab_of_site,
                &stab_sites,
                seed,
                stab_first,
            );
            let cnt = cand.iter().filter(|&&b| b).count();
            if cnt > best_cnt {
                best_cnt = cnt;
                best_in_s = cand;
            }
        }
        if best_cnt == 0 {
            return (prob.clone(), None, n);
        }
        for q in 0..n {
            if best_in_s[q] {
                s_sites.push(q);
            } else {
                u_sites.push(q);
            }
        }
        // Basis-Last refinement (`#26` Catch W31b-2): place a maximal linearly independent
        // column basis `I ⊆ S` (selected in reverse order) at the very end of tail `S` so
        // `S6` solves `H_I^T lambda = 1_I` cleanly on the suffix without losing any tail cleanup.
        if s_sites.len() >= 2 {
            let mut basis_pivs: Vec<Option<Vec<u64>>> = vec![None; m];
            let mut col_tmp = vec![0u64; m_words];
            let mut s_basis_rev: Vec<usize> = Vec::new();
            let mut s_nonbasis_rev: Vec<usize> = Vec::new();
            for &q in s_sites.iter().rev() {
                col_tmp.copy_from_slice(&hx_cols[q * m_words..(q + 1) * m_words]);
                let mut is_indep = false;
                loop {
                    let Some(r) = first_set_bit(&col_tmp) else {
                        break;
                    };
                    if let Some(ref pc) = basis_pivs[r] {
                        xor_in_place(&mut col_tmp, pc);
                    } else {
                        basis_pivs[r] = Some(col_tmp.clone());
                        is_indep = true;
                        break;
                    }
                }
                if is_indep {
                    s_basis_rev.push(q);
                } else {
                    s_nonbasis_rev.push(q);
                }
            }
            s_nonbasis_rev.reverse();
            s_basis_rev.reverse();
            s_sites.clear();
            s_sites.extend_from_slice(&s_nonbasis_rev);
            s_sites.extend_from_slice(&s_basis_rev);
        }
    } else {
        // Case A: Multi-orbit symmetric code (`3 <= B <= 100`).
        let orbits_info = match SymmetryOrbits::compute(n, &gens, 1) {
            Ok(o) => o,
            Err(_) => return (prob.clone(), None, n),
        };
        let mut rep_to_idx = vec![usize::MAX; n];
        let mut orbs: Vec<Vec<usize>> = Vec::new();
        for q in 0..n {
            let rep = orbits_info.site_rep[q];
            let idx = if rep_to_idx[rep] == usize::MAX {
                let id = orbs.len();
                rep_to_idx[rep] = id;
                orbs.push(Vec::new());
                id
            } else {
                rep_to_idx[rep]
            };
            orbs[idx].push(q);
        }
        let b = orbs.len();
        if !(3..=100).contains(&b) {
            return (prob.clone(), None, n);
        }

        // Order candidate tail orbits by ascending average degree (low-degree orbits into `S` first
        // so high-degree orbits remain at the front of `U`!). Use `u128` to be 32/64-bit identical.
        let mut cand_orbs: Vec<usize> = (0..b).collect();
        cand_orbs.sort_by_key(|&oi| {
            let orb = &orbs[oi];
            let sum_deg: u128 = orb.iter().map(|&q| col_deg[q] as u128).sum();
            ((sum_deg * 100u128) / (orb.len().max(1) as u128), orb[0])
        });

        let max_nu = if n > 1000 { 14usize } else { 16usize };
        let mut basis = ColBasis::new(m, n_words);
        let mut ker_basis: Vec<Vec<u64>> = Vec::new();
        let mut in_s = vec![false; b];
        let mut all_clean = true;
        let mut added_pivs = Vec::new();

        for &oi in &cand_orbs {
            added_pivs.clear();
            let old_ker_len = ker_basis.len();
            for &q in &orbs[oi] {
                let col = &hx_cols[q * m_words..(q + 1) * m_words];
                if let Some(combo) = basis.reduce_and_insert(col, q, &mut added_pivs) {
                    ker_basis.push(combo);
                }
            }
            // Case 1: Bravyi-Terhal cleanable (`ker(H_X|_S) ⊆ row(H_Z)`).
            let new_all_clean = all_clean
                && ker_basis[old_ker_len..]
                    .iter()
                    .all(|v| !stab_basis.is_nontrivial_words(v));
            if new_all_clean {
                in_s[oi] = true;
                all_clean = true;
                continue;
            }
            // Case 2: Exact Gray-certified small full kernel (`dim(ker(H_X|_S)) <= max_nu`).
            if cutoff > 0
                && ker_basis.len() <= max_nu
                && gray_certify_no_nontrivial_le_cutoff(&ker_basis, &stab_basis, n_words, cutoff)
            {
                in_s[oi] = true;
                all_clean = false;
                continue;
            }
            // Rollback `oi`: keep in `U`.
            for &r in &added_pivs {
                basis.pivs[r] = None;
            }
            ker_basis.truncate(old_ker_len);
        }

        if !in_s.iter().any(|&b| b) {
            return (prob.clone(), None, n);
        }
        for (oi, orb) in orbs.iter().enumerate() {
            if in_s[oi] {
                s_sites.extend_from_slice(orb);
            } else {
                u_sites.extend_from_slice(orb);
            }
        }
    }

    let live_u_sites = u_sites.len();
    let mut inv_perm = Vec::with_capacity(n);
    inv_perm.extend_from_slice(&u_sites);
    inv_perm.extend_from_slice(&s_sites);
    debug_assert_eq!(inv_perm.len(), n);

    if inv_perm.iter().enumerate().all(|(i, &q)| i == q) {
        return (prob.clone(), None, live_u_sites);
    }

    let mut perm = vec![0usize; n];
    for (new_q, &old_q) in inv_perm.iter().enumerate() {
        perm[old_q] = new_q;
    }

    let new_checks: Vec<BitVec> = prob.checks.iter().map(|r| r.permute(&perm)).collect();
    let new_stabs: Vec<BitVec> = prob.stabilizers.iter().map(|r| r.permute(&perm)).collect();
    let new_gens: Vec<Vec<usize>> = gens
        .iter()
        .map(|g| (0..n).map(|new_q| perm[g[inv_perm[new_q]]]).collect())
        .collect();

    let mut transformed = prob.clone();
    transformed.checks = new_checks;
    transformed.stabilizers = new_stabs;
    transformed.generators = new_gens;
    transformed.period = 1;
    (transformed, Some(inv_perm), live_u_sites)
}

/// Companion `W31b-RootKer`: exact single-pass Reverse Suffix Rank-and-Homology Sieve.
/// Supports BOTH `anchor_site == 0` AND `anchor_site > 0` (`!is_anchor_subproblem`):
/// - Preloads `[0..anchor_site)` into the column-echelon basis first (since those sites remain
///   free at every root `r_k >= anchor_site`).
/// - Sweeps `q = n - 1` down to `anchor_site`, carrying exact `dual_sig256` (`[u64; 4]`) and
///   `suffix_ker_has_logical: bool`:
///   1. If `H_X[:, q] ∉ span(H_X[:, 0..anchor) ∪ H_X[:, q+1..n))`: zero `ker(H_X)` codewords
///      have `min(supp(v) ∩ [anchor, n)) == q` -> drop `q`!
///   2. Else if `code.g > 0 && has_full_dual_sig256` and `hat_g_q == 0 && !suffix_ker_has_logical`:
///      100% of `ker(H_X)` completions at root `q` are trivial stabilizers -> drop `q`!
pub fn prune_dead_roots_backward(csr: &mut CsrCode) {
    if csr.is_anchor_subproblem
        || csr.n == 0
        || csr.m == 0
        || csr.anchor_site >= csr.n
        || csr.n > MAX_TAIL_N
        || csr.m > MAX_TAIL_N
        || csr.root_reps.is_empty()
    {
        return;
    }
    let m = csr.m;
    let m_words = m.div_ceil(64);
    let anchor = csr.anchor_site;
    let has_dual64 =
        csr.g > 0 && (1..=64).contains(&csr.dual_k) && csr.dual_col_u64.len() >= csr.n;
    let has_dual256 = csr.g > 0
        && (65..=256).contains(&csr.dual_k)
        && csr.dual_k_words == csr.dual_k.div_ceil(64)
        && csr.dual_k_words <= 4
        && csr.dual_col_words.len() >= csr.n * csr.dual_k_words;
    let track_hom = has_dual64 || has_dual256;

    let mut pivs: Vec<Option<(Vec<u64>, [u64; 4])>> = vec![None; m];
    let mut dead = vec![false; csr.n];
    let mut col = vec![0u64; m_words];
    let mut suffix_ker_has_logical = false;

    let load_col_sig = |q: usize, col_buf: &mut [u64]| -> [u64; 4] {
        col_buf.fill(0);
        for &r_u32 in csr.vc(q) {
            let r = r_u32 as usize;
            col_buf[r >> 6] |= 1u64 << (r & 63);
        }
        let mut sig = [0u64; 4];
        if has_dual64 {
            sig[0] = csr.dual_col_u64[q];
        } else if has_dual256 {
            let kw = csr.dual_k_words;
            let base = q * kw;
            for j in 0..kw {
                sig[j] = csr.dual_col_words[base + j];
            }
        }
        sig
    };

    // Preload `[0..anchor)` first so every root `q >= anchor` is tested against
    // `span(H_X[:, 0..anchor) ∪ H_X[:, q+1..n))`!
    for q in 0..anchor {
        let mut sig = load_col_sig(q, &mut col);
        let mut is_dep = true;
        loop {
            let Some(r) = first_set_bit(&col) else {
                break;
            };
            if let Some((ref pc, psig)) = pivs[r] {
                xor_in_place(&mut col, pc);
                if track_hom {
                    sig[0] ^= psig[0];
                    sig[1] ^= psig[1];
                    sig[2] ^= psig[2];
                    sig[3] ^= psig[3];
                }
            } else {
                pivs[r] = Some((col.clone(), sig));
                is_dep = false;
                break;
            }
        }
        if is_dep && track_hom && (sig[0] | sig[1] | sig[2] | sig[3]) != 0 {
            suffix_ker_has_logical = true;
        }
    }

    for q in (anchor..csr.n).rev() {
        let mut sig = load_col_sig(q, &mut col);
        let mut is_dep = true;
        loop {
            let Some(r) = first_set_bit(&col) else {
                break;
            };
            if let Some((ref pc, psig)) = pivs[r] {
                xor_in_place(&mut col, pc);
                if track_hom {
                    sig[0] ^= psig[0];
                    sig[1] ^= psig[1];
                    sig[2] ^= psig[2];
                    sig[3] ^= psig[3];
                }
            } else {
                pivs[r] = Some((col.clone(), sig));
                dead[q] = true;
                is_dep = false;
                break;
            }
        }
        if is_dep && track_hom {
            let nonzero_hom = (sig[0] | sig[1] | sig[2] | sig[3]) != 0;
            if nonzero_hom {
                suffix_ker_has_logical = true;
            } else if !suffix_ker_has_logical {
                // Every kernel completion with `min_supp ∩ [anchor, n) == q` is a trivial stabilizer!
                dead[q] = true;
            }
        }
    }

    csr.root_reps.retain(|&r| r < dead.len() && !dead[r]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::code::Sector;

    fn mk_prob(
        n: usize,
        rows: &[&[usize]],
        stabs: &[&[usize]],
        gens: Vec<Vec<usize>>,
    ) -> SectorProblem {
        SectorProblem {
            label: "w31_cleantail_test".to_string(),
            sector: Sector::Z,
            n,
            checks: rows.iter().map(|r| BitVec::from_support(n, r).unwrap()).collect(),
            stabilizers: stabs
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: gens,
        }
    }

    #[test]
    fn cleantail_case2_never_misses_coset_shifted_logical_in_tail() {
        // Adversarial test: 3 orbits of size 3 (n = 9), cyclic shift `g = [1,2,0, 4,5,3, 7,8,6]`.
        // Tail orbit O2 = {6, 7, 8} has:
        // - Z-stabilizer `z = {6, 7, 8}` (weight 3) in `row(H_Z)` (all checks touch O2 in 0 or 2 bits?
        //   Make orbit O2 of size 4 -> n = 12, shift of order 4: O0={0..4}, O1={4..8}, O2={8..12}!).
        // On O2 = {8, 9, 10, 11}:
        // - Checks on O2: c0=[0,1,8,9], c1=[1,2,9,10], c2=[2,3,10,11], c3=[3,0,11,8] (symmetric under C4!).
        // - Stabilizer z_S = {8, 9, 10, 11} (weight 4, commutes with all c0..c3!).
        // - Logical v_S inside O2? Wait: on O2 alone, ker(H_X|_O2) = span({8,9,10,11}), which is just z_S (clean!).
        // Make O2 ALSO contain a nontrivial logical v = {8, 10} (weight 2!) by having checks touch {8,10} evenly:
        // Checks: [0,1, 8,9,10,11], [1,2, 8,9,10,11], [2,3, 8,9,10,11], [3,0, 8,9,10,11] + [0,2,4,6] + [1,3,5,7]:
        // - Stabilizer z_S = {8, 9, 10, 11} (weight 4 -> commutes with all checks!).
        // - Nontrivial logical v = {8, 9, 10} has weight 3? No, hits [0,1,8,9,10,11] 3 times (odd!).
        // - Nontrivial logical v = {8, 9} has weight 2 (even hits on [0,1,8,9,10,11]!), and v ^ z_S = {10, 11} (weight 2)!
        // Test BOTH cutoffs:
        // - cutoff = 1 (< 2): O2 MUST be admitted into tail S (`live_u_sites <= 8`)!
        // - cutoff = 2 (>= 2): Case 2 Gray check MUST detect weight-2 nontrivial logical {8, 9}
        //   and REFUSE to put O2 into tail S (preserving the exact witness)!
        let c4 = vec![1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8];
        let prob = mk_prob(
            12,
            &[
                &[0, 1, 8, 9, 10, 11],
                &[1, 2, 8, 9, 10, 11],
                &[2, 3, 8, 9, 10, 11],
                &[3, 0, 8, 9, 10, 11],
                &[0, 2, 4, 6],
                &[1, 3, 5, 7],
            ],
            &[&[8, 9, 10, 11]],
            vec![c4],
        );

        let (_, _, live_w1) = apply_clean_tail(&prob, 1);
        assert!(live_w1 <= 8, "at cutoff=1 (< min_wt 2), O2 must be eliminated into tail S, got live_u={live_w1}");

        // End-to-end exact distance parity at cutoff=2 (must find weight-2 logical!) and cutoff=1 (Certified!).
        for cutoff in [1usize, 2] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_ct = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31ctail",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_ct.status, "cutoff={cutoff}");
            assert_eq!(
                r_p0.witness.as_ref().map(|w| w.weight),
                r_ct.witness.as_ref().map(|w| w.weight),
                "cutoff={cutoff}"
            );
        }
    }

    #[test]
    fn cleantail_asym_and_rootker_exact_parity_vs_p0() {
        // |Aut| == 1 CSS code with 12 qubits and 2 stabilizers: verify Case 1 cleanable tail +
        // backward dead-root pruning shrinks root_reps while matching P0 across cutoffs 3..=6!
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
            Vec::new(),
        );
        let (p_ct, _, live_u) = apply_clean_tail(&prob, 5);
        assert!(live_u < prob.n, "Case 1 clean tail must reduce live roots on |Aut|=1");
        let mut csr = CsrCode::from_sector_problem(&p_ct).unwrap();
        let before_roots = csr.root_reps.len();
        csr.root_reps.retain(|&r| r < live_u);
        prune_dead_roots_backward(&mut csr);
        assert!(csr.root_reps.len() < before_roots);

        for cutoff in [3usize, 4, 5, 6] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_ct = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31ctail",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_ct.status, "cutoff={cutoff}");
            assert_eq!(
                r_p0.witness.as_ref().map(|w| w.weight),
                r_ct.witness.as_ref().map(|w| w.weight),
                "cutoff={cutoff}"
            );
        }
    }

    #[test]
    fn rootker_anchor_gt0_preloads_prefix_and_matches_p0() {
        // Code with `anchor_site = 2` where a valid weight-3 logical `{0, 2, 3}` uses site `0 < anchor`
        // AND site `2 >= anchor`, while site `5` is linearly independent of `[0..2) ∪ (5..6)`.
        // `prune_dead_roots_backward` MUST keep root `2` (because col[2] ∈ span(col[0..2) ∪ col[3..6)))
        // and MUST drop dead root `5`!
        let mut prob = mk_prob(
            6,
            &[&[0, 2, 3], &[1, 3, 4], &[4, 5]],
            &[],
            Vec::new(),
        );
        prob.anchor_site = 2;
        let mut csr = CsrCode::from_sector_problem(&prob).unwrap();
        assert!(csr.root_reps.contains(&2));
        assert!(csr.root_reps.contains(&5));
        prune_dead_roots_backward(&mut csr);
        assert!(csr.root_reps.contains(&2), "live root 2 with prefix support in [0..anchor) must survive");
        assert!(!csr.root_reps.contains(&5), "dead root 5 must be pruned");

        for cutoff in [1usize, 2, 3, 4] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_ct = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31ctail",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_ct.status, "cutoff={cutoff}");
            if let Some(ref w) = r_ct.witness {
                assert!(w.weight <= cutoff, "cutoff={cutoff} weight={}", w.weight);
            }
            if cutoff <= 2 {
                assert_eq!(
                    r_p0.witness.as_ref().map(|w| w.weight),
                    r_ct.witness.as_ref().map(|w| w.weight),
                    "exact minimum distance parity at cutoff={cutoff}"
                );
            }
        }
    }
}
