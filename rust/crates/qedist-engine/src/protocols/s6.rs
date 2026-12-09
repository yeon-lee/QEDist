//! Protocol `S6a`: Generalized Local & Suffix Parity Certificates.
//!
//! Strictly implements `docs/proposals/search_protocols.md §9.2` and `verify/soundness_audit.md`
//! (`Cond S6a-1`, `Cond S6a-2`, `Cond S6a-3`, `Cond S6b-1`):
//! - Computes backward-pivot RREF remainder `r^(0) in 1 + row(H)` (prioritizing `[0, anchor_site)`
//!   first in LP anchor mode per `Cond S6b-1`), plus up to `L = 8` diverse sparse remainders.
//! - Every remainder `r^(l)` is independently verified (`1 ^ r^(l) in row(H)`).
//! - Root-level suffix shortcut (`Cond S6a-1`, `Cond S6a-3`, `anchor_site == 0` only):
//!   `v > r_thresh => even`, `v == r_thresh => odd`.
//! - Dynamic deep-node parity (`Cond S6a-2`, works for BOTH `css` and `lp`):
//!   tracks `forced_parity: Option<usize>` across all `L` remainders (pruning on conflict),
//!   keeps `w_local = *wt + *budget` strictly frame-local, and performs singleton-remainder
//!   budget-1 forcing guarded by `state.sw > 0`.

use qedist_core::algebra::{BitVec, F2Basis};
use qedist_core::lp::SectorProblem;
use qedist_core::symmetry::SymmetryOrbits;

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason, SearchProtocol};
use crate::state::{SearchState, Witness};

const MAX_REMAINDERS: usize = 8;

/// `S6b` Preprocessing: Parity-Optimal Whole-Orbit Coordinate Reordering (`Cond S6b-1`, `Cond S6b-2`, `Cond S2-3`).
///
/// Activates ONLY when `!kernel_even && cutoff % 2 == 1` (odd cutoff!).
/// Permutes whole symmetry orbits so the parity remainder `r* in 1 + row(H)` concentrates
/// on the lowest-index orbits, unlocking even-weight suffix reduction (`W -> W - 1`) on
/// 60%–92% of all roots while preserving `anchor_site` segregation (`Cond S6b-1`) and
/// unified orbit-consistent `S2` ranking (`Cond S2-3` / `C1`)!
pub fn apply_s6b_preprocess(
    prob: &SectorProblem,
    cutoff: usize,
    use_parity_cutoff: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    let (transformed, inv, _) = apply_s6b_preprocess_w20(prob, cutoff, use_parity_cutoff, false);
    (transformed, inv)
}

/// Wave 20 `W20-A2` (`#917`/`#919`/`#925`): returns `(transformed, Some(inv_perm), num_rem_orbs)`
/// so `apply_a8_transverse_bfs_w20` can run two-tier greedy orbit ordering within `[0..num_rem_orbs)`
/// and `[num_rem_orbs..num_orbits)` independently (unlocking `W18-R1` pair-closure on `994-142-40` odd `W`!).
pub fn apply_s6b_preprocess_w20(
    prob: &SectorProblem,
    cutoff: usize,
    use_parity_cutoff: bool,
    _w20_a2_s6b: bool,
) -> (SectorProblem, Option<Vec<usize>>, usize) {
    let n = prob.n;
    if !use_parity_cutoff || (cutoff % 2 == 0) || n == 0 {
        return (prob.clone(), None, 0);
    }

    // Check global parity first; if already even, S6b is a no-op.
    let mut row_basis = F2Basis::new(n);
    for r in &prob.checks {
        row_basis.add(r.clone());
    }
    if !row_basis.is_nontrivial(&BitVec::all_ones(n)) {
        return (prob.clone(), None, 0);
    }

    // Build explicit generator list (Cond S6b-2: convert period > 1 to explicit generator).
    let mut gens = prob.generators.clone();
    if prob.period > 1 && n % prob.period == 0 {
        let p = prob.period;
        let mut cyc = Vec::with_capacity(n);
        for q in 0..n {
            cyc.push((q / p) * p + (q + 1) % p);
        }
        gens.push(cyc);
    }

    // Partition [0..n) into orbits (keeping [0, anchor) and [anchor, n) strictly segregated per Cond S6b-1).
    let orbits_info = match SymmetryOrbits::compute(n, &gens, 1) {
        Ok(o) => o,
        Err(_) => return (prob.clone(), None, 0),
    };
    let anchor = prob.anchor_site;
    let mut orbit_map: std::collections::BTreeMap<(bool, usize), Vec<usize>> =
        std::collections::BTreeMap::new();
    for q in 0..n {
        let rep = orbits_info.site_rep[q];
        let in_anchor = q >= anchor;
        orbit_map.entry((in_anchor, rep)).or_default().push(q);
    }

    // Compute column degrees for difficulty ranking (lower degree = harder -> higher pivot priority).
    let mut col_deg = vec![0usize; n];
    for r in &prob.checks {
        for q in r.support() {
            col_deg[q] += 1;
        }
    }

    let mut pre_orbits: Vec<Vec<usize>> = Vec::new();
    let mut post_orbits: Vec<Vec<usize>> = Vec::new();
    for ((in_anchor, _), sites) in orbit_map {
        if in_anchor {
            post_orbits.push(sites);
        } else {
            pre_orbits.push(sites);
        }
    }
    if post_orbits.len() <= 1 {
        return (prob.clone(), None, 0);
    }
    // #62 §1 (fixes `tile_259` 2.8x blowup!): gate S6b strictly to nontrivial symmetric-orbit codes
    // where average orbit size >= 4 and at most 32 anchor orbits!
    let post_sites = n - anchor;
    if post_orbits.len() > 32 || post_sites < post_orbits.len() * 4 {
        return (prob.clone(), None, 0);
    }

    // Preserve original orbit order (sorted by min site) while ranking for RREF pivot priority.
    let mut rref_order_idx: Vec<usize> = (0..post_orbits.len()).collect();
    rref_order_idx.sort_by_key(|&idx| {
        let orb = &post_orbits[idx];
        let sum_deg: usize = orb.iter().map(|&q| col_deg[q]).sum();
        (sum_deg / orb.len().max(1), orb[0])
    });

    // Build RREF column priority order:
    // Cond S6b-1: ALL [0, anchor) columns FIRST, then post_orbits in difficulty priority order!
    let mut col_order = Vec::with_capacity(n);
    for orb in &pre_orbits {
        col_order.extend_from_slice(orb);
    }
    for &idx in &rref_order_idx {
        col_order.extend_from_slice(&post_orbits[idx]);
    }

    let mut rank_of = vec![0usize; n];
    for (rank, &col) in col_order.iter().enumerate() {
        rank_of[col] = rank;
    }

    let mut pivots: Vec<Option<BitVec>> = vec![None; n];
    for row in &prob.checks {
        let mut cur = row.clone();
        loop {
            let mut best_rank = usize::MAX;
            for (wi, &w) in cur.words().iter().enumerate() {
                let mut bits = w;
                let base = wi << 6;
                while bits != 0 {
                    let b = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    let r = rank_of[b];
                    if r < best_rank {
                        best_rank = r;
                    }
                }
            }
            if best_rank == usize::MAX {
                break;
            }
            if let Some(ref piv) = pivots[best_rank] {
                cur.xor_assign(piv);
            } else {
                pivots[best_rank] = Some(cur);
                break;
            }
        }
    }

    let mut rem = BitVec::all_ones(n);
    for (rank, &col) in col_order.iter().enumerate() {
        if rem.get(col) {
            if let Some(ref piv) = pivots[rank] {
                rem.xor_assign(piv);
            }
        }
    }
    // Zero-trust verification: 1 ^ rem MUST lie in row(H).
    let mut diff = BitVec::all_ones(n);
    diff.xor_assign(&rem);
    if row_basis.is_nontrivial(&diff) {
        return (prob.clone(), None, 0);
    }
    // #62 §1: in LP anchor mode, abort if any unblocked [0, anchor) bit remains set in `rem`.
    if anchor > 0 && (0..anchor).any(|q| rem.get(q)) {
        return (prob.clone(), None, 0);
    }

    // Partition post_orbits (already in original orbit order!) into remainder-touching vs even-suffix.
    let mut rem_orbs = Vec::new();
    let mut even_orbs = Vec::new();
    for orb in post_orbits {
        if orb.iter().any(|&q| rem.get(q)) {
            rem_orbs.push(orb);
        } else {
            even_orbs.push(orb);
        }
    }
    if even_orbs.is_empty() {
        return (prob.clone(), None, 0);
    }
    let num_rem_orbs = rem_orbs.len();

    // Construct bijection `inv_perm[new_q] = old_q` and `perm[old_q] = new_q`,
    // keeping [0, anchor) fixed in place and reordering only [anchor, n) by whole orbits!
    let mut inv_perm = Vec::with_capacity(n);
    for q in 0..anchor {
        inv_perm.push(q);
    }
    for orb in rem_orbs.into_iter().chain(even_orbs.into_iter()) {
        inv_perm.extend_from_slice(&orb);
    }
    debug_assert_eq!(inv_perm.len(), n);
    let mut perm = vec![0usize; n];
    for (new_q, &old_q) in inv_perm.iter().enumerate() {
        perm[old_q] = new_q;
    }

    // Apply `perm` uniformly to checks, stabilizers, and generators (gamma -> perm * gamma * perm^-1).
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
    (transformed, Some(inv_perm), num_rem_orbs)
}

/// Wave 31 `W31-Cluster-S6b` (`--w31-cluster-s6b` / `+w31cs6b`):
/// Post-`ClusterOrder` parity-optimal suffix partition for `|Aut|=1` and high-orbit odd-cutoff codes.
///
/// Pivots `H` right-to-left along the existing `ClusterOrder` (`[0, anchor)` first per `Cond S6b-1`,
/// then `(anchor..n).rev()`), verifies `1 ^ rem in row(H)`, and stably partitions `[anchor, n)`
/// (keeping symmetry orbits intact; singletons when `|Aut| == 1`) into `[rem_sites | zero_sites]`
/// while preserving `ClusterOrder` relative order inside BOTH halves.
/// Guarantees `S6a`'s backward-pivot `r^(0)` vanishes on all `zero_sites` (`~rank(H)` roots),
/// unlocking `W -> W - 1` even-suffix reduction without disturbing `ClusterOrder` locality.
pub fn apply_s6b_cluster(
    prob: &SectorProblem,
    cutoff: usize,
    use_parity_cutoff: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    let n = prob.n;
    if !use_parity_cutoff || (cutoff % 2 == 0) || n == 0 {
        return (prob.clone(), None);
    }

    // Check global parity first; if already even (`1 in row(H)`), no-op.
    let mut row_basis = F2Basis::new(n);
    for r in &prob.checks {
        row_basis.add(r.clone());
    }
    if !row_basis.is_nontrivial(&BitVec::all_ones(n)) {
        return (prob.clone(), None);
    }

    let anchor = prob.anchor_site.min(n);
    if n - anchor <= 1 {
        return (prob.clone(), None);
    }

    // Column priority order: `[0, anchor)` reversed first (`Cond S6b-1`), then `(anchor..n).rev()`.
    let mut col_order = Vec::with_capacity(n);
    for c in (0..anchor).rev() {
        col_order.push(c);
    }
    for c in (anchor..n).rev() {
        col_order.push(c);
    }
    let mut rank_of = vec![0usize; n];
    for (rank, &col) in col_order.iter().enumerate() {
        rank_of[col] = rank;
    }

    let mut pivots: Vec<Option<BitVec>> = vec![None; n];
    for row in &prob.checks {
        let mut cur = row.clone();
        loop {
            let mut best_rank = usize::MAX;
            for (wi, &w) in cur.words().iter().enumerate() {
                let mut bits = w;
                let base = wi << 6;
                while bits != 0 {
                    let b = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    let r = rank_of[b];
                    if r < best_rank {
                        best_rank = r;
                    }
                }
            }
            if best_rank == usize::MAX {
                break;
            }
            if let Some(ref piv) = pivots[best_rank] {
                cur.xor_assign(piv);
            } else {
                pivots[best_rank] = Some(cur);
                break;
            }
        }
    }

    let mut rem = BitVec::all_ones(n);
    for (rank, &col) in col_order.iter().enumerate() {
        if rem.get(col) {
            if let Some(ref piv) = pivots[rank] {
                rem.xor_assign(piv);
            }
        }
    }
    // Zero-trust verification: `1 ^ rem` MUST lie in `row(H)`.
    let mut diff = BitVec::all_ones(n);
    diff.xor_assign(&rem);
    if row_basis.is_nontrivial(&diff) {
        return (prob.clone(), None);
    }
    // `Cond S6b-1`: in LP anchor mode, abort if any `[0, anchor)` bit remains set in `rem`.
    if anchor > 0 && (0..anchor).any(|q| rem.get(q)) {
        return (prob.clone(), None);
    }

    // Build explicit generator list (converting `period > 1` to explicit cyclic shift).
    let mut gens = prob.generators.clone();
    if prob.period > 1 && n % prob.period == 0 {
        let p = prob.period;
        let mut cyc = Vec::with_capacity(n);
        for q in 0..n {
            cyc.push((q / p) * p + (q + 1) % p);
        }
        gens.push(cyc);
    }

    let mut rem_sites = Vec::new();
    let mut zero_sites = Vec::new();
    if gens.is_empty() {
        // Pure `|Aut| == 1` fast path: stably partition `[anchor, n)` preserving exact `ClusterOrder`.
        for q in anchor..n {
            if rem.get(q) {
                rem_sites.push(q);
            } else {
                zero_sites.push(q);
            }
        }
    } else {
        // High-orbit symmetric code: classify each orbit by whether it intersects `rem`,
        // then scan `[anchor, n)` in original order so BOTH whole orbits AND exact relative
        // `ClusterOrder` inside both halves are preserved!
        let orbits_info = match SymmetryOrbits::compute(n, &gens, 1) {
            Ok(o) => o,
            Err(_) => return (prob.clone(), None),
        };
        let mut rep_in_rem = vec![false; n];
        for q in anchor..n {
            if rem.get(q) {
                rep_in_rem[orbits_info.site_rep[q]] = true;
            }
        }
        for q in anchor..n {
            if rep_in_rem[orbits_info.site_rep[q]] {
                rem_sites.push(q);
            } else {
                zero_sites.push(q);
            }
        }
    }

    if zero_sites.is_empty() || rem_sites.is_empty() {
        return (prob.clone(), None);
    }

    let mut inv_perm = Vec::with_capacity(n);
    for q in 0..anchor {
        inv_perm.push(q);
    }
    inv_perm.extend_from_slice(&rem_sites);
    inv_perm.extend_from_slice(&zero_sites);
    debug_assert_eq!(inv_perm.len(), n);
    if inv_perm.iter().enumerate().all(|(i, &q)| i == q) {
        return (prob.clone(), None);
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
    (transformed, Some(inv_perm))
}

/// Compute a single parity remainder `r in 1 + row(H)` by reducing `1` against an echelon basis
/// built using column priority order `col_order` (earlier in `col_order` = higher pivot priority).
fn compute_remainder_with_order(code: &CsrCode, col_order: &[usize], row_basis: &F2Basis) -> BitVec {
    let n = code.n;
    // Map col -> priority rank (smaller = eliminated first).
    let mut rank_of = vec![0usize; n];
    for (rank, &col) in col_order.iter().enumerate() {
        rank_of[col] = rank;
    }

    // Build echelon basis keyed by minimum rank bit in each row.
    let mut pivots: Vec<Option<BitVec>> = vec![None; n];
    for row in &code.check_rows {
        let mut cur = row.clone();
        loop {
            // Find set bit in `cur` with minimum rank_of[bit].
            let mut best_rank = usize::MAX;
            let mut best_bit = 0usize;
            for (wi, &w) in cur.words().iter().enumerate() {
                let mut bits = w;
                let base = wi << 6;
                while bits != 0 {
                    let b = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    let r = rank_of[b];
                    if r < best_rank {
                        best_rank = r;
                        best_bit = b;
                    }
                }
            }
            if best_rank == usize::MAX {
                break;
            }
            if let Some(ref piv) = pivots[best_rank] {
                cur.xor_assign(piv);
            } else {
                let _ = best_bit;
                pivots[best_rank] = Some(cur);
                break;
            }
        }
    }

    // Reduce all-ones vector against `pivots` in ascending priority order.
    let mut rem = BitVec::all_ones(n);
    for (rank, &col) in col_order.iter().enumerate() {
        if rem.get(col) {
            if let Some(ref piv) = pivots[rank] {
                rem.xor_assign(piv);
            }
        }
    }

    // Independent zero-trust verification: `1 ^ rem` MUST lie in `row(H)`!
    let mut diff = BitVec::all_ones(n);
    diff.xor_assign(&rem);
    debug_assert!(
        !row_basis.is_nontrivial(&diff),
        "S6a internal error: parity remainder failed row(H) certificate check"
    );
    if row_basis.is_nontrivial(&diff) {
        // Fallback: all-ones remainder (always trivially valid since 1 ^ 1 = 0 in row(H)).
        return BitVec::all_ones(n);
    }
    rem
}

#[derive(Clone, Debug)]
pub struct S6aProtocol {
    pub active: bool,
    pub use_coset: bool,
    /// `max(supp(r^(0)))` for `anchor_site == 0` (`None` if `r^(0)` is empty).
    pub r_thresh: Option<usize>,
    /// Compact bitmasks of verified remainders `r^(0..L)` (each length `code.n_words`).
    pub rems: Vec<Vec<u64>>,
    /// Exact Hamming weight of each remainder `r^(l)` (`#61` §3.6 O(1) skip!).
    pub rem_weights: Vec<usize>,
    pub min_rem_weight: usize,
    /// Wave 5 Pillar 7 (`anchor_site == 0` only): exact count of initially-free sites in `0..=v`.
    pub prefix_init_free: Vec<u16>,
    /// Wave 5 Pillar 7 (`anchor_site == 0` only): `min_l |supp(r^(l)) ∩ initial_free ∩ (v+1..n)|`.
    pub min_rem_tail_wt: Vec<u16>,
}

impl S6aProtocol {
    pub fn build(code: &CsrCode, use_parity_cutoff: bool, use_coset: bool) -> Self {
        if !use_parity_cutoff || code.parity.even || code.n == 0 {
            return Self {
                active: false,
                use_coset,
                r_thresh: None,
                rems: Vec::new(),
                rem_weights: Vec::new(),
                min_rem_weight: usize::MAX,
                prefix_init_free: Vec::new(),
                min_rem_tail_wt: Vec::new(),
            };
        }

        let n = code.n;
        let anchor = code.anchor_site;
        let mut row_basis = F2Basis::new(n);
        for r in &code.check_rows {
            row_basis.add(r.clone());
        }

        // Order 0: backward-pivot order (largest index first; in LP anchor mode, [0, anchor)
        // columns are prioritized FIRST per Cond S6b-1 so unblocked first-block bits clear!).
        // Wave 18.1 (`#776`): when `!code.generators.is_empty()`, order `[anchor, n)` by
        // `(orb_id[c], c).rev()` (`100.000%` identical to `(anchor..n).rev()` on contiguous orbits,
        // and preserves `W -> W - 1` `S6b`/`S6a` even-orbit reduction under Transverse-BFS!).
        let mut order0 = Vec::with_capacity(n);
        if anchor > 0 {
            for c in (0..anchor).rev() {
                order0.push(c);
            }
        }
        let mut tail_cols: Vec<usize> = (anchor..n).collect();
        if !code.generators.is_empty() && anchor < n {
            let act_gens: Vec<Vec<usize>> = if anchor == 0 {
                code.generators.clone()
            } else {
                code.generators
                    .iter()
                    .filter(|g| (anchor..g.len()).all(|q| g[q] >= anchor))
                    .cloned()
                    .collect()
            };
            if !act_gens.is_empty() {
                if let Ok(orbits) = SymmetryOrbits::compute(n, &act_gens, 1) {
                    let mut rep_to_id = vec![usize::MAX; n];
                    let mut next_id = 0usize;
                    for q in anchor..n {
                        let rep = orbits.site_rep[q];
                        if rep_to_id[rep] == usize::MAX {
                            rep_to_id[rep] = next_id;
                            next_id += 1;
                        }
                    }
                    tail_cols.sort_unstable_by(|&a, &b| {
                        let oa = rep_to_id[orbits.site_rep[a]];
                        let ob = rep_to_id[orbits.site_rep[b]];
                        ob.cmp(&oa).then_with(|| b.cmp(&a))
                    });
                } else {
                    tail_cols.reverse();
                }
            } else {
                tail_cols.reverse();
            }
        } else {
            tail_cols.reverse();
        }
        order0.extend_from_slice(&tail_cols);

        let r0 = compute_remainder_with_order(code, &order0, &row_basis);
        let r_thresh = if anchor == 0 && !code.is_anchor_subproblem {
            r0.highest_bit()
        } else {
            None
        };

        let mut rems_bv: Vec<BitVec> = Vec::with_capacity(MAX_REMAINDERS);
        let mut seen_union = vec![false; n];
        for s in r0.support() {
            seen_union[s] = true;
        }
        rems_bv.push(r0);

        // Build diverse additional remainders by pushing previously-hit sites to highest priority.
        for attempt in 1..MAX_REMAINDERS {
            let mut order = Vec::with_capacity(n);
            if anchor > 0 {
                // Keep [0, anchor) first, with previously-seen sites earliest.
                for c in (0..anchor).rev() {
                    if seen_union[c] {
                        order.push(c);
                    }
                }
                for c in (0..anchor).rev() {
                    if !seen_union[c] {
                        order.push(c);
                    }
                }
                for c in (anchor..n).rev() {
                    if seen_union[c] {
                        order.push(c);
                    }
                }
                for c in (anchor..n).rev() {
                    if !seen_union[c] {
                        order.push(c);
                    }
                }
            } else {
                // Rotate/prioritize previously-seen sites first so new remainder avoids them.
                for c in (0..n).rev() {
                    if seen_union[c] {
                        order.push(c);
                    }
                }
                // Alternate ascending/descending on unseen sites for diversity.
                if attempt % 2 == 1 {
                    for c in 0..n {
                        if !seen_union[c] {
                            order.push(c);
                        }
                    }
                } else {
                    for c in (0..n).rev() {
                        if !seen_union[c] {
                            order.push(c);
                        }
                    }
                }
            }
            let r = compute_remainder_with_order(code, &order, &row_basis);
            if !rems_bv.iter().any(|prev| prev == &r) {
                for s in r.support() {
                    seen_union[s] = true;
                }
                rems_bv.push(r);
            } else {
                break;
            }
        }

        let rem_weights: Vec<usize> = rems_bv.iter().map(|bv| bv.weight()).collect();
        let min_rem_weight = rem_weights.iter().copied().min().unwrap_or(usize::MAX);
        let rems: Vec<Vec<u64>> = rems_bv.into_iter().map(|bv| bv.words().to_vec()).collect();

        // Wave 5 Pillar 7: precompute work-stealing-safe per-root tail guard (`anchor_site == 0`).
        let mut prefix_init_free = Vec::new();
        let mut min_rem_tail_wt = Vec::new();
        if anchor == 0 && !code.is_anchor_subproblem && n <= u16::MAX as usize {
            prefix_init_free = vec![0u16; n];
            let mut acc = 0usize;
            for q in 0..n {
                if ((code.initial_free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                    acc += 1;
                }
                prefix_init_free[q] = acc as u16;
            }
            min_rem_tail_wt = vec![u16::MAX; n];
            for rem in &rems {
                let mut tail = 0usize;
                for v in (0..n).rev() {
                    let t = tail.min(u16::MAX as usize) as u16;
                    if t < min_rem_tail_wt[v] {
                        min_rem_tail_wt[v] = t;
                    }
                    let bit = 1u64 << (v & 63);
                    if ((rem[v >> 6] & code.initial_free_mask[v >> 6]) & bit) != 0 {
                        tail += 1;
                    }
                }
            }
        }

        Self {
            active: true,
            use_coset,
            r_thresh,
            rems,
            rem_weights,
            min_rem_weight,
            prefix_init_free,
            min_rem_tail_wt,
        }
    }
}

impl SearchProtocol for S6aProtocol {
    const USES_FORCED_SELECT: bool = true;
    const HOOK_PRE_BOUND: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        "S6a"
    }

    #[inline(always)]
    fn on_root_start(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        _root_idx: usize,
        v: usize,
        effective_w: usize,
    ) -> Option<usize> {
        if !self.active {
            return Some(effective_w);
        }
        let mut w = effective_w;
        let mut forced_parity: Option<usize> = None;

        // Cond S6a-1 & Cond S6a-3: exact root threshold shortcut when anchor_site == 0.
        if code.anchor_site == 0 && !code.is_anchor_subproblem {
            if let Some(rt) = self.r_thresh {
                if v > rt {
                    forced_parity = Some(0);
                } else if v == rt {
                    forced_parity = Some(1);
                }
            } else {
                forced_parity = Some(0);
            }
        }

        // Also check all L remainders against current free_mask (v is already blocked in free_mask
        // and will be selected right after on_root_start returns).
        let n_words = code.n_words;
        let vw = v >> 6;
        let vbit = 1u64 << (v & 63);
        for rem in &self.rems {
            let mut avail = 0u32;
            for wi in 0..n_words {
                avail += (unsafe { *rem.get_unchecked(wi) & *state.free_mask.get_unchecked(wi) })
                    .count_ones();
                if avail > 0 {
                    break;
                }
            }
            if avail == 0 {
                let par = usize::from((unsafe { *rem.get_unchecked(vw) } & vbit) != 0);
                if let Some(fp) = forced_parity {
                    if fp != par {
                        return None;
                    }
                } else {
                    forced_parity = Some(par);
                }
            }
        }

        state.root_parity_fixed = forced_parity.is_some();
        if let Some(par) = forced_parity {
            if (w & 1) != par {
                w = w.saturating_sub(1);
            }
        }
        if w == 0 {
            None
        } else {
            Some(w)
        }
    }

    #[inline(always)]
    fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        if !self.active || state.root_parity_fixed {
            return PruneDecision::Continue;
        }
        // Wave 5 Pillar 7: exact 2-cycle per-root tail guard (`anchor_site == 0`, work-stealing safe!).
        if !self.min_rem_tail_wt.is_empty() {
            if let Some(&root_u32) = state.selected_list.first() {
                let root_v = root_u32 as usize;
                let pref = unsafe { *self.prefix_init_free.get_unchecked(root_v) } as usize;
                if state.block_trail.len() >= pref {
                    let extra_blocked = state.block_trail.len() - pref;
                    if extra_blocked + 1
                        < (unsafe { *self.min_rem_tail_wt.get_unchecked(root_v) } as usize)
                    {
                        return PruneDecision::Continue;
                    }
                }
            }
        }
        // #61 §3.6 (Cond S6-3): exact O(1) skip whenever blocked + 1 < min_rem_weight.
        let blocked = code.initial_blocked + state.block_trail.len();
        if blocked + 1 < self.min_rem_weight {
            return PruneDecision::Continue;
        }
        let n_words = code.n_words;
        let mut forced_parity: Option<usize> = None;
        let mut singleton_force: Option<(usize, usize)> = None; // (site, required_val)

        for (rem_idx, rem) in self.rems.iter().enumerate() {
            if blocked + 1 < unsafe { *self.rem_weights.get_unchecked(rem_idx) } {
                continue;
            }
            let mut avail_cnt = 0u32;
            let mut single_site = 0usize;
            let mut sel_par = 0u32;
            for wi in 0..n_words {
                let rw = unsafe { *rem.get_unchecked(wi) };
                let av = rw & unsafe { *state.free_mask.get_unchecked(wi) };
                if av != 0 {
                    let c = av.count_ones();
                    if avail_cnt == 0 && c == 1 {
                        single_site = (wi << 6) + (av.trailing_zeros() as usize);
                    }
                    avail_cnt += c;
                    if avail_cnt > 1 {
                        break;
                    }
                }
                let sel = rw & unsafe { *state.selected.words().get_unchecked(wi) };
                sel_par ^= sel.count_ones();
            }

            if avail_cnt == 0 {
                let par = (sel_par & 1) as usize;
                if let Some(fp) = forced_parity {
                    if fp != par {
                        return PruneDecision::Prune(PruneReason::Even);
                    }
                } else {
                    forced_parity = Some(par);
                }
            } else if avail_cnt == 1 && *budget == 1 && state.sw > 0 {
                let req = ((*wt + 1) ^ ((sel_par & 1) as usize)) & 1;
                singleton_force = Some((single_site, req));
            }
        }

        if let Some(par) = forced_parity {
            let w_local = *wt + *budget;
            if (w_local & 1) != par {
                if *budget <= 1 {
                    // Since state.sw > 0 on entry to pre_bound, dropping budget to 0 prunes!
                    return PruneDecision::Prune(PruneReason::Even);
                }
                *budget -= 1;
            }
        }

        // Cond S6a-2: singleton-remainder budget-1 forcing (guarded by *budget == 1 && sw > 0).
        if *budget == 1 && state.sw > 0 {
            if let Some((u, req)) = singleton_force {
                if !state.is_forbidden(u) {
                    if req == 0 {
                        state.block_site(code, u);
                    } else {
                        state.block_site(code, u);
                        state.flip_add(code, u, self.use_coset);
                        *wt += 1;
                        *budget -= 1;
                        if state.bad > 0 {
                            return PruneDecision::Prune(PruneReason::Coset);
                        }
                        if state.sw == 0 {
                            if code.stab_basis.is_nontrivial_words(state.selected.words()) {
                                let sup = state.selected.support();
                                return PruneDecision::Witness(Witness {
                                    weight: sup.len(),
                                    support: sup,
                                });
                            } else {
                                return PruneDecision::Prune(PruneReason::Even);
                            }
                        }
                        // Budget is now 0 and sw > 0 -> prune!
                        return PruneDecision::Prune(PruneReason::Even);
                    }
                }
            }
        }

        PruneDecision::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::code::Sector;

    fn mk_aut1_odd_prob(n: usize, rows: &[&[usize]], stabs: &[&[usize]], anchor: usize) -> SectorProblem {
        SectorProblem {
            label: "w31_cluster_s6b_test".to_string(),
            sector: Sector::Z,
            n,
            checks: rows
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
    fn w31_cluster_s6b_collapses_r_thresh_and_preserves_cluster_order() {
        // |Aut|=1 odd-parity code where backward-pivot `r^(0)` hits `{1, 5}` (`r_thresh == 5`):
        // Checks: `[0,1,2]`, `[2,3,4]`, `[5,6]`, `[0,5,7]` -> pivots at cols 7, 6, 4, 2;
        // reducing all-ones leaves `rem = {1, 5}` (`1 ^ rem = c1 ^ c2 ^ c3`).
        // Legacy `apply_s6b_preprocess_w20` skips (8 singleton orbits, avg orbit size 1 < 4).
        // `apply_s6b_cluster` stably partitions `[0..8)` into `rem=[1,5]` | `zero=[0,2,3,4,6,7]`,
        // lowering `S6aProtocol::r_thresh` from 5 -> <= 1 (unlocking W -> W-1 on 6/8 roots)!
        let prob = mk_aut1_odd_prob(8, &[&[0, 1, 2], &[2, 3, 4], &[5, 6], &[0, 5, 7]], &[], 0);
        let (_, legacy_inv, _) = apply_s6b_preprocess_w20(&prob, 5, true, false);
        assert!(legacy_inv.is_none(), "legacy S6b must skip |Aut|=1");

        let csr_before = CsrCode::from_sector_problem(&prob).unwrap();
        let s6_before = S6aProtocol::build(&csr_before, true, false);
        assert!(s6_before.active);
        assert_eq!(s6_before.r_thresh, Some(5));

        let (p_after, inv_opt) = apply_s6b_cluster(&prob, 5, true);
        let inv = inv_opt.expect("apply_s6b_cluster must partition |Aut|=1 odd-cutoff code");
        assert_eq!(inv, vec![1, 5, 0, 2, 3, 4, 6, 7]);

        let csr_after = CsrCode::from_sector_problem(&p_after).unwrap();
        let s6_after = S6aProtocol::build(&csr_after, true, false);
        assert!(s6_after.active);
        assert!(
            s6_after.r_thresh.is_some_and(|rt| rt <= 1),
            "r_thresh must drop to <= 1, got {:?}",
            s6_after.r_thresh
        );

        // Even cutoff or parity disabled must be a strict no-op.
        let (_, inv_even) = apply_s6b_cluster(&prob, 4, true);
        assert!(inv_even.is_none());
        let (_, inv_nopar) = apply_s6b_cluster(&prob, 5, false);
        assert!(inv_nopar.is_none());
    }

    #[test]
    fn w31_cluster_s6b_preserves_anchor_block_and_exact_distance() {
        // Anchor mode: `[0, 2)` fixed, `[2, 8)` partitioned cleanly when `[0, 2)` clears in `rem`.
        // Checks: {0, 2}, {1, 3}, {2, 4, 5}, {5, 6, 7} -> pivots clear 1,0,7,5 leaving rem = {4} (0 on [0,2)!).
        let prob = mk_aut1_odd_prob(
            8,
            &[&[0, 2], &[1, 3], &[2, 4, 5], &[5, 6, 7]],
            &[],
            2,
        );
        let (p_after, inv_opt) = apply_s6b_cluster(&prob, 5, true);
        let inv = inv_opt.expect("anchor-safe partition must activate");
        assert_eq!(&inv[..2], &[0, 1], "[0, anchor) must stay fixed pointwise");
        assert_eq!(inv, vec![0, 1, 4, 2, 3, 5, 6, 7]);

        // End-to-end exact distance parity vs P0 on an |Aut|=1 odd-cutoff CSS code!
        // Checks orthogonal to stabilizer `[0,1,3,4,6,7]`, and `1 not in row(H)`.
        let css_prob = mk_aut1_odd_prob(
            9,
            &[&[0, 1, 2], &[2, 3, 4], &[4, 5, 6], &[6, 7, 8], &[0, 2, 3]],
            &[&[0, 1, 3, 4, 6, 7]],
            0,
        );
        // Exact minimum distance of `css_prob` is `d = 3` (logical `{1, 2, 3}`):
        // check `Excluded` at `cutoff = 2`, exact `Witness(3)` at `cutoff = 3`, and valid `<= cutoff`
        // witnesses at `cutoff in {4, 5}`!
        for cutoff in [2usize, 3, 4, 5] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let res_p0 = crate::protocols::run_sector_problem_by_name("P0", &css_prob, &cfg).unwrap();
            let res_w31 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31cs6b",
                &css_prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(res_p0.status, res_w31.status, "cutoff={cutoff}");
            if let Some(ref w) = res_w31.witness {
                assert!(w.weight <= cutoff, "witness weight {} > cutoff={cutoff}", w.weight);
            }
            if cutoff <= 3 {
                assert_eq!(
                    res_p0.witness.as_ref().map(|w| w.weight),
                    res_w31.witness.as_ref().map(|w| w.weight),
                    "exact minimum distance parity at cutoff={cutoff}"
                );
            }
        }
    }
}
