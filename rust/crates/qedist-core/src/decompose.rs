//! Protocol `A5`: Zero-Metadata Generalized Anchor–Stripe (`A5a`) & Exact HGP Künneth (`A5b`)
//! Decompositions.
//!
//! Strictly obeys all `verify/soundness_audit.md` conditions:
//! - `Cond A5a-1`: Connected components of `H_X|_{V_1}` include degree-0 vertices as singletons.
//! - `Cond A5a-2`: Stripe orbit collapsing ONLY uses generators explicitly verified to permute
//!   the component partition `{B_1, ..., B_s}`.
//! - `Cond A5a-3`: Intra-stripe symmetry is restricted to `{g : g(B_j) == B_j}` and verified on
//!   `(H^{(j)}, S_j)`.
//! - `Cond A5b-1`: Mandatory Zero-Trust GF(2) `same_span` gate on both `H_X` and `H_Z`.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::algebra::{same_span, BitVec, F2Basis};
use crate::automorphism::{
    are_stripes_isomorphic_prepared, discover_symmetries, wl_qubit_cells, wl_qubit_cells_w26,
    AutoConfig, PreparedStripeIso,
};
use crate::code::{CSSCode, Sector};
use crate::lp::SectorProblem;
use crate::symmetry::{validate_generators, validate_generators_raw, SymmetryOrbits};

/// Verified Hypergraph Product decomposition `HGP(H_1, H_2)` (Theorem `A5.2`–`A5.3`).
#[derive(Clone, Debug)]
pub struct HgpDecomposition {
    pub m1: usize,
    pub n1: usize,
    pub m2: usize,
    pub n2: usize,
    pub h1: Vec<BitVec>,
    pub h2: Vec<BitVec>,
    /// Physical qubit index for `(x, b)` in `V_1` (`x * n2 + b`).
    pub grid_v1: Vec<usize>,
    /// Physical qubit index for `(i, j)` in `V_2` (`i * m2 + j`).
    pub grid_v2: Vec<usize>,
}

/// Classical constituent subproblem produced by `A5b` (Exact HGP Künneth).
#[derive(Clone, Debug)]
pub struct HgpConstituentTask {
    pub label: String,
    pub problem: SectorProblem,
    /// Mapping from classical coordinate `idx` -> physical qubit index on `CSSCode`.
    pub phys_map: Vec<usize>,
}

/// Verified Generalized Anchor–Stripe decomposition (`A5a`, Theorem `A5.1`).
#[derive(Clone, Debug)]
pub struct AnchorStripeDecomposition {
    pub sector: Sector,
    /// Anchor subproblem (reordered so `V_1` is `0..|V_1|` and `V_2` is `|V_1|..n`, `anchor_site = |V_1|`).
    pub anchor_problem: SectorProblem,
    /// Inverse permutation `anchor_inv_perm[reordered_q] = physical_q`.
    pub anchor_inv_perm: Vec<usize>,
    /// Representative confined stripe subproblems (one per `G_stripe`-orbit of components,
    /// omitting trivial stripes where `ker(H^{(j)}) <= S_j`).
    pub stripes: Vec<StripeTask>,
    /// Number of total connected components in `V_1`.
    pub total_components: usize,
    /// Number of anchor root orbits vs whole-code root orbits.
    pub anchor_roots: usize,
    pub whole_roots: usize,
}

#[derive(Clone, Debug)]
pub struct StripeTask {
    pub problem: SectorProblem,
    /// Mapping from local stripe coordinate `0..|B_j|` -> physical qubit index on `CSSCode`.
    pub phys_sites: Vec<usize>,
}

/// Unified decomposition outcome for a sector.
#[derive(Clone, Debug)]
pub enum SectorDecomposition {
    /// Exact HGP Künneth reduction (`A5b`) into 1 or 2 tiny classical minimum-distance problems!
    HgpKunneth(Vec<HgpConstituentTask>),
    /// Generalized Anchor–Stripe reduction (`A5a`).
    AnchorStripe(AnchorStripeDecomposition),
    /// Decomposition not profitable or not applicable; solve whole sector directly.
    Whole,
}

/// Transpose a binary matrix `m x n` (`m` rows of length `n`) into `n x m`.
fn transpose_matrix(rows: &[BitVec], n: usize) -> Vec<BitVec> {
    let m = rows.len();
    let mut cols = vec![BitVec::zeros(m); n];
    for (r_idx, row) in rows.iter().enumerate() {
        for c in row.support() {
            cols[c].set(r_idx);
        }
    }
    cols
}

/// Connected components of the qubit co-occurrence graph of `rows` restricted to `subset`.
/// Explicitly includes degree-0 vertices of `subset` as singleton components (`Cond A5a-1`).
fn subset_components(n: usize, rows: &[BitVec], subset: &[usize]) -> Vec<Vec<usize>> {
    let mut in_sub = vec![usize::MAX; n];
    for (local, &q) in subset.iter().enumerate() {
        in_sub[q] = local;
    }
    let k = subset.len();
    let mut parent: Vec<usize> = (0..k).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut active = Vec::new();
    for row in rows {
        active.clear();
        for q in row.support() {
            let loc = in_sub[q];
            if loc != usize::MAX {
                active.push(loc);
            }
        }
        if active.len() >= 2 {
            let root = find(&mut parent, active[0]);
            for &loc in &active[1..] {
                let r = find(&mut parent, loc);
                if r != root {
                    let lo = root.min(r);
                    let hi = root.max(r);
                    parent[hi] = lo;
                }
            }
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for (local, &q) in subset.iter().enumerate() {
        let r = find(&mut parent, local);
        groups.entry(r).or_default().push(q);
    }
    let mut comps: Vec<Vec<usize>> = groups.into_values().collect();
    for c in &mut comps {
        c.sort_unstable();
    }
    comps.sort_by_key(|c| c[0]);
    comps
}

/// Stage 1: Build `Gamma_XZ` co-occurrence graph (edge `(u,v)` iff `u,v` share >=1 X-check AND >=1 Z-check)
/// and attempt BFS 2-coloring. Returns `Some((S_0, S_1))` iff `Gamma_XZ` is bipartite with two nonempty sides.
pub fn gamma_xz_bipartition(code: &CSSCode) -> Option<(Vec<usize>, Vec<usize>)> {
    let n = code.n;
    if n < 2 {
        return None;
    }
    // Build X-check incidence and Z-check incidence per qubit.
    let mut x_checks_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, row) in code.hx.iter().enumerate() {
        for q in row.support() {
            x_checks_of[q].push(ci);
        }
    }
    let mut z_checks_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, row) in code.hz.iter().enumerate() {
        for q in row.support() {
            z_checks_of[q].push(ci);
        }
    }
    let hx_sups: Vec<Vec<usize>> = code.hx.iter().map(|r| r.support()).collect();
    let hz_sups: Vec<Vec<usize>> = code.hz.iter().map(|r| r.support()).collect();

    // Build adjacency of Gamma_XZ using epoch marking (O(n * deg_X * w_X + n * deg_Z * w_Z)).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut mark_x = vec![0u32; n];
    let mut mark_e = vec![0u32; n];
    let mut epoch = 0u32;

    for u in 0..n {
        epoch += 1;
        for &cx in &x_checks_of[u] {
            for &v in &hx_sups[cx] {
                if v != u {
                    mark_x[v] = epoch;
                }
            }
        }
        for &cz in &z_checks_of[u] {
            for &v in &hz_sups[cz] {
                if v != u && mark_x[v] == epoch && mark_e[v] != epoch {
                    mark_e[v] = epoch;
                    adj[u].push(v);
                }
            }
        }
    }

    // Check that Gamma_XZ has at least one edge (otherwise bipartition is arbitrary).
    if adj.iter().all(|a| a.is_empty()) {
        return None;
    }

    // BFS 2-coloring across all connected components of Gamma_XZ.
    let mut color = vec![-1i8; n];
    let mut queue = VecDeque::new();
    let mut num_nonisolated_comps = 0usize;

    for start in 0..n {
        if color[start] != -1 || adj[start].is_empty() {
            continue;
        }
        num_nonisolated_comps += 1;
        color[start] = 0;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            let next_c = 1 - color[u];
            for &v in &adj[u] {
                if color[v] == -1 {
                    color[v] = next_c;
                    queue.push_back(v);
                } else if color[v] != next_c {
                    return None; // Odd cycle => not bipartite!
                }
            }
        }
    }

    // If Gamma_XZ has > 1 disconnected component, 2-coloring isn't unique without aligning check components;
    // still assign any isolated vertices (color == -1) to side 0 if single component.
    if num_nonisolated_comps != 1 {
        // Assign remaining vertices consistently if possible; for multi-component codes,
        // Stage 2 (1-WL) or simple component 2-coloring handles them safely via Theorem A5.1!
        for c in &mut color {
            if *c == -1 {
                *c = 0;
            }
        }
    } else {
        for c in &mut color {
            if *c == -1 {
                *c = 0;
            }
        }
    }

    let mut s0 = Vec::new();
    let mut s1 = Vec::new();
    for q in 0..n {
        if color[q] == 0 {
            s0.push(q);
        } else {
            s1.push(q);
        }
    }
    if s0.is_empty() || s1.is_empty() {
        return None;
    }
    Some((s0, s1))
}

/// Attempt to recognize and zero-trust verify an exact Hypergraph Product `HGP(H_1, H_2)`
/// from a candidate bipartition `(s0, s1)`.
fn try_reconstruct_hgp(code: &CSSCode, v1: &[usize], v2: &[usize]) -> Option<HgpDecomposition> {
    let n = code.n;
    // On V_1: H_X|_{V_1} components = columns C_b (n2), H_Z|_{V_1} components = rows R_x (n1).
    let cols_v1 = subset_components(n, &code.hx, v1);
    let rows_v1 = subset_components(n, &code.hz, v1);
    let n2 = cols_v1.len();
    let n1 = rows_v1.len();
    if n1 == 0 || n2 == 0 || n1 * n2 != v1.len() {
        return None;
    }

    let mut col_of_v1 = vec![usize::MAX; n];
    for (b, comp) in cols_v1.iter().enumerate() {
        if comp.len() != n1 {
            return None;
        }
        for &q in comp {
            col_of_v1[q] = b;
        }
    }
    let mut row_of_v1 = vec![usize::MAX; n];
    let mut grid_v1 = vec![usize::MAX; n1 * n2];
    for (x, comp) in rows_v1.iter().enumerate() {
        if comp.len() != n2 {
            return None;
        }
        for &q in comp {
            row_of_v1[q] = x;
            let b = col_of_v1[q];
            if b == usize::MAX || grid_v1[x * n2 + b] != usize::MAX {
                return None;
            }
            grid_v1[x * n2 + b] = q;
        }
    }

    // On V_2: H_X|_{V_2} components = rows D_i (m1), H_Z|_{V_2} components = columns E_j (m2).
    let rows_v2 = subset_components(n, &code.hx, v2);
    let cols_v2 = subset_components(n, &code.hz, v2);
    let m1 = rows_v2.len();
    let m2 = cols_v2.len();
    if m1 == 0 || m2 == 0 || m1 * m2 != v2.len() {
        return None;
    }

    let mut row_of_v2 = vec![usize::MAX; n];
    for (i, comp) in rows_v2.iter().enumerate() {
        if comp.len() != m2 {
            return None;
        }
        for &q in comp {
            row_of_v2[q] = i;
        }
    }
    let mut col_of_v2 = vec![usize::MAX; n];
    let mut grid_v2 = vec![usize::MAX; m1 * m2];
    for (j, comp) in cols_v2.iter().enumerate() {
        if comp.len() != m1 {
            return None;
        }
        for &q in comp {
            col_of_v2[q] = j;
            let i = row_of_v2[q];
            if i == usize::MAX || grid_v2[i * m2 + j] != usize::MAX {
                return None;
            }
            grid_v2[i * m2 + j] = q;
        }
    }

    // Reconstruct H_1 (m1 x n1) and H_2 (m2 x n2) from cross-block incidence.
    let mut h1 = vec![BitVec::zeros(n1); m1];
    let mut h2 = vec![BitVec::zeros(n2); m2];

    for row in &code.hx {
        let sup = row.support();
        let mut b_opt: Option<usize> = None;
        let mut i_opt: Option<usize> = None;
        let mut xs = Vec::new();
        let mut js = Vec::new();
        let mut ok = true;
        for &q in &sup {
            if col_of_v1[q] != usize::MAX {
                let b = col_of_v1[q];
                if let Some(prev) = b_opt {
                    if prev != b {
                        ok = false;
                        break;
                    }
                } else {
                    b_opt = Some(b);
                }
                xs.push(row_of_v1[q]);
            } else if row_of_v2[q] != usize::MAX {
                let i = row_of_v2[q];
                if let Some(prev) = i_opt {
                    if prev != i {
                        ok = false;
                        break;
                    }
                } else {
                    i_opt = Some(i);
                }
                js.push(col_of_v2[q]);
            }
        }
        if ok {
            if let (Some(i), Some(b)) = (i_opt, b_opt) {
                for x in xs {
                    h1[i].set(x);
                }
                for j in js {
                    h2[j].set(b);
                }
            }
        }
    }

    for row in &code.hz {
        let sup = row.support();
        let mut x_opt: Option<usize> = None;
        let mut j_opt: Option<usize> = None;
        let mut bs = Vec::new();
        let mut is = Vec::new();
        let mut ok = true;
        for &q in &sup {
            if row_of_v1[q] != usize::MAX {
                let x = row_of_v1[q];
                if let Some(prev) = x_opt {
                    if prev != x {
                        ok = false;
                        break;
                    }
                } else {
                    x_opt = Some(x);
                }
                bs.push(col_of_v1[q]);
            } else if col_of_v2[q] != usize::MAX {
                let j = col_of_v2[q];
                if let Some(prev) = j_opt {
                    if prev != j {
                        ok = false;
                        break;
                    }
                } else {
                    j_opt = Some(j);
                }
                is.push(row_of_v2[q]);
            }
        }
        if ok {
            if let (Some(x), Some(j)) = (x_opt, j_opt) {
                for b in bs {
                    h2[j].set(b);
                }
                for i in is {
                    h1[i].set(x);
                }
            }
        }
    }

    // MANDATORY ZERO-TRUST GF(2) VERIFICATION GATE (Theorem A5.2, Cond A5b-1):
    // Reconstruct full physical H_X_hat and H_Z_hat and assert exact `same_span`!
    let mut hx_hat = Vec::with_capacity(m1 * n2);
    for i in 0..m1 {
        let h1_xs = h1[i].support();
        for b in 0..n2 {
            let mut r = BitVec::zeros(n);
            for &x in &h1_xs {
                r.set(grid_v1[x * n2 + b]);
            }
            for j in 0..m2 {
                if h2[j].get(b) {
                    r.set(grid_v2[i * m2 + j]);
                }
            }
            hx_hat.push(r);
        }
    }
    let mut hz_hat = Vec::with_capacity(n1 * m2);
    for x in 0..n1 {
        for j in 0..m2 {
            let mut r = BitVec::zeros(n);
            for b in h2[j].support() {
                r.set(grid_v1[x * n2 + b]);
            }
            for i in 0..m1 {
                if h1[i].get(x) {
                    r.set(grid_v2[i * m2 + j]);
                }
            }
            hz_hat.push(r);
        }
    }

    if !same_span(n, &hx_hat, &code.hx) || !same_span(n, &hz_hat, &code.hz) {
        return None;
    }

    Some(HgpDecomposition {
        m1,
        n1,
        m2,
        n2,
        h1,
        h2,
        grid_v1,
        grid_v2,
    })
}

/// Detect exact HGP Künneth structure (`A5b`) via `Gamma_XZ` bipartition + zero-trust GF(2) gate.
pub fn detect_hgp(code: &CSSCode) -> Option<HgpDecomposition> {
    let (s0, s1) = gamma_xz_bipartition(code)?;
    try_reconstruct_hgp(code, &s0, &s1).or_else(|| try_reconstruct_hgp(code, &s1, &s0))
}

/// Build the 1 or 2 exact classical constituent problems for `sector` from a verified `HgpDecomposition`
/// (Theorem `A5.3` — works for arbitrary rank-deficient constituents!).
pub fn hgp_kunneth_tasks(hgp: &HgpDecomposition, sector: Sector) -> Vec<HgpConstituentTask> {
    let h1t = transpose_matrix(&hgp.h1, hgp.n1);
    let h2t = transpose_matrix(&hgp.h2, hgp.n2);

    let ker_h1 = F2Basis::from_rows(hgp.n1, &hgp.h1).kernel_basis();
    let ker_h1t = F2Basis::from_rows(hgp.m1, &h1t).kernel_basis();
    let ker_h2 = F2Basis::from_rows(hgp.n2, &hgp.h2).kernel_basis();
    let ker_h2t = F2Basis::from_rows(hgp.m2, &h2t).kernel_basis();

    let mut tasks = Vec::new();
    match sector {
        Sector::Z => {
            // Term 1: d(ker H_1) active iff k_1 > 0 && k_2 > 0
            if !ker_h1.is_empty() && !ker_h2.is_empty() {
                let b0 = ker_h2[0].first_one().unwrap();
                let phys_map: Vec<usize> =
                    (0..hgp.n1).map(|x| hgp.grid_v1[x * hgp.n2 + b0]).collect();
                tasks.push(HgpConstituentTask {
                    label: "Z-hgp-kerH1".into(),
                    problem: SectorProblem {
                        label: "Z-hgp-kerH1".into(),
                        sector: Sector::Z,
                        n: hgp.n1,
                        checks: hgp.h1.clone(),
                        stabilizers: Vec::new(),
                        anchor_site: 0,
                        stripes: Vec::new(),
                        fiber: 0,
                        period: 1,
                        generators: Vec::new(),
                    },
                    phys_map,
                });
            }
            // Term 2: d(ker H_2^T) active iff k_1^T > 0 && k_2^T > 0
            if !ker_h1t.is_empty() && !ker_h2t.is_empty() {
                let i0 = ker_h1t[0].first_one().unwrap();
                let phys_map: Vec<usize> =
                    (0..hgp.m2).map(|j| hgp.grid_v2[i0 * hgp.m2 + j]).collect();
                tasks.push(HgpConstituentTask {
                    label: "Z-hgp-kerH2T".into(),
                    problem: SectorProblem {
                        label: "Z-hgp-kerH2T".into(),
                        sector: Sector::Z,
                        n: hgp.m2,
                        checks: h2t,
                        stabilizers: Vec::new(),
                        anchor_site: 0,
                        stripes: Vec::new(),
                        fiber: 0,
                        period: 1,
                        generators: Vec::new(),
                    },
                    phys_map,
                });
            }
        }
        Sector::X => {
            // Term 1: d(ker H_2) active iff k_1 > 0 && k_2 > 0
            if !ker_h1.is_empty() && !ker_h2.is_empty() {
                let x0 = ker_h1[0].first_one().unwrap();
                let phys_map: Vec<usize> =
                    (0..hgp.n2).map(|b| hgp.grid_v1[x0 * hgp.n2 + b]).collect();
                tasks.push(HgpConstituentTask {
                    label: "X-hgp-kerH2".into(),
                    problem: SectorProblem {
                        label: "X-hgp-kerH2".into(),
                        sector: Sector::X,
                        n: hgp.n2,
                        checks: hgp.h2.clone(),
                        stabilizers: Vec::new(),
                        anchor_site: 0,
                        stripes: Vec::new(),
                        fiber: 0,
                        period: 1,
                        generators: Vec::new(),
                    },
                    phys_map,
                });
            }
            // Term 2: d(ker H_1^T) active iff k_1^T > 0 && k_2^T > 0
            if !ker_h1t.is_empty() && !ker_h2t.is_empty() {
                let j0 = ker_h2t[0].first_one().unwrap();
                let phys_map: Vec<usize> =
                    (0..hgp.m1).map(|i| hgp.grid_v2[i * hgp.m2 + j0]).collect();
                tasks.push(HgpConstituentTask {
                    label: "X-hgp-kerH1T".into(),
                    problem: SectorProblem {
                        label: "X-hgp-kerH1T".into(),
                        sector: Sector::X,
                        n: hgp.m1,
                        checks: h1t,
                        stabilizers: Vec::new(),
                        anchor_site: 0,
                        stripes: Vec::new(),
                        fiber: 0,
                        period: 1,
                        generators: Vec::new(),
                    },
                    phys_map,
                });
            }
        }
    }
    tasks
}

/// Representatives of linear combinations whose first component is zero (for exact `S_j`).
///
/// `CODE-W6-N1c`: Uses an `O(1)` `pivot_idx` lookup + `first_one_from(w)` + `xor_assign_from_word`
/// on `image`, FULL `rep.xor_assign` on `rep` (Astra `#206`: never suffix-only on `rep`!), and
/// canonical `.to_rref()` output (Fable `#208`: insertion-order-independent canonical basis).
fn zero_images(pairs: Vec<(BitVec, BitVec)>, rep_n: usize) -> Vec<BitVec> {
    let Some(first) = pairs.first() else {
        return Vec::new();
    };
    let img_n = first.0.len();
    let mut pivot_idx = vec![u32::MAX; img_n];
    let mut pivots: Vec<(BitVec, BitVec)> = Vec::new();
    let mut kernel = Vec::new();
    'pairs: for (mut image, mut rep) in pairs {
        debug_assert_eq!(image.len(), img_n);
        debug_assert_eq!(rep.len(), rep_n);
        let mut w = 0usize;
        while let Some(p) = image.first_one_from(w) {
            let pw = p >> 6;
            let idx = pivot_idx[p];
            if idx != u32::MAX {
                let (ref p_img, ref p_rep) = pivots[idx as usize];
                image.xor_assign_from_word(p_img, pw);
                rep.xor_assign(p_rep);
                w = pw;
            } else {
                pivot_idx[p] = pivots.len() as u32;
                pivots.push((image, rep));
                continue 'pairs;
            }
        }
        if !rep.is_zero() {
            kernel.push(rep);
        }
    }
    if kernel.is_empty() {
        return Vec::new();
    }
    F2Basis::from_rows(rep_n, &kernel).to_rref().rows().to_vec()
}

/// Compute exact confined stabilizer space `pi_{subset}(row(rows) ∩ F_2^{subset})` packed onto
/// `0..subset.len()`, packing `outside` onto `0..(n - subset.len())` for half-width elimination!
fn confined_stabilizers_from_rows(n: usize, rows: &[BitVec], subset: &[usize]) -> Vec<BitVec> {
    if rows.is_empty() || subset.is_empty() {
        return Vec::new();
    }
    let local_n = subset.len();
    let mut in_sub = vec![usize::MAX; n];
    for (loc, &q) in subset.iter().enumerate() {
        in_sub[q] = loc;
    }
    let out_n = n - local_n;
    let mut out_pos = vec![usize::MAX; n];
    let mut o_idx = 0usize;
    for q in 0..n {
        if in_sub[q] == usize::MAX {
            out_pos[q] = o_idx;
            o_idx += 1;
        }
    }
    debug_assert_eq!(o_idx, out_n);

    // Fast exact check: if NO row has mixed support (both inside and outside `subset`), then
    // confined stabilizers are simply the rows already completely inside `subset`!
    let mut any_mixed = false;
    let mut direct_inside: Vec<BitVec> = Vec::new();
    let mut pairs: Vec<(BitVec, BitVec)> = Vec::with_capacity(rows.len());

    for row in rows {
        let mut inside = BitVec::zeros(local_n);
        let mut outside = BitVec::zeros(out_n);
        let mut has_in = false;
        let mut has_out = false;
        for (wi, &word) in row.words().iter().enumerate() {
            let mut m = word;
            let base = wi << 6;
            while m != 0 {
                let q = base + (m.trailing_zeros() as usize);
                m &= m - 1;
                if q < n {
                    let loc = in_sub[q];
                    if loc != usize::MAX {
                        inside.set(loc);
                        has_in = true;
                    } else {
                        outside.set(out_pos[q]);
                        has_out = true;
                    }
                }
            }
        }
        if has_in && !has_out {
            direct_inside.push(inside.clone());
            pairs.push((outside, inside));
        } else if has_in && has_out {
            any_mixed = true;
            pairs.push((outside, inside));
        } else if has_out {
            // Purely outside rows may still cancel outside bits of mixed rows!
            pairs.push((outside, inside));
        }
    }

    if !any_mixed {
        if direct_inside.is_empty() {
            return Vec::new();
        }
        return F2Basis::from_rows(local_n, &direct_inside)
            .to_rref()
            .rows()
            .to_vec();
    }
    zero_images(pairs, local_n)
}

/// Compute exact confined stabilizer space `S_j = pi_{B_j}(row(stabilizers) ∩ F_2^{B_j})`.
#[allow(dead_code)]
fn confined_stabilizers(n: usize, stab_basis: &F2Basis, stripe: &[usize]) -> Vec<BitVec> {
    confined_stabilizers_from_rows(n, stab_basis.rows(), stripe)
}

/// Evaluate a candidate bipartition `(v1, v2)` for `A5a` generalized anchor-stripe decomposition.
/// Returns `(decomposition, max_stripe_ker)` so callers skip a redundant `F2Basis` rebuild.
#[allow(clippy::too_many_arguments)]
fn build_anchor_stripe_candidate(
    code: &CSSCode,
    sector: Sector,
    v1: &[usize],
    v2: &[usize],
    all_gens: &[Vec<usize>],
    whole_roots: usize,
    b2_ker_cap: usize,
    fast_prune: bool,
) -> Option<(AnchorStripeDecomposition, usize)> {
    if v1.is_empty() || v2.is_empty() {
        return None;
    }
    let n = code.n;
    let (checks, stabilizers, stab_basis) = code.sector_matrices(sector);

    let mut is_v2 = vec![false; n];
    for &q in v2 {
        is_v2[q] = true;
    }

    // G_block = generators preserving V_2 (and therefore V_1).
    let g_block: Vec<Vec<usize>> = all_gens
        .iter()
        .filter(|g| (0..n).all(|q| is_v2[q] == is_v2[g[q]]))
        .cloned()
        .collect();

    // Reorder coordinates: `0..|V_1|` = V_1, `|V_1|..n` = V_2.
    let anchor_site = v1.len();
    let mut inv_perm = Vec::with_capacity(n);
    inv_perm.extend_from_slice(v1);
    inv_perm.extend_from_slice(v2);
    let mut fwd_perm = vec![0usize; n];
    for (new_q, &old_q) in inv_perm.iter().enumerate() {
        fwd_perm[old_q] = new_q;
    }

    let g_block_reordered: Vec<Vec<usize>> = g_block
        .iter()
        .map(|g| {
            (0..n)
                .map(|new_q| fwd_perm[g[inv_perm[new_q]]])
                .collect()
        })
        .collect();

    let anchor_orbits = SymmetryOrbits::compute(n, &g_block_reordered, 1).ok()?;
    let anchor_roots = anchor_orbits.representatives_from(anchor_site).len();

    // Profitable activation gate: MUST strictly reduce root orbits!
    if anchor_roots >= whole_roots {
        return None;
    }
    // Wave 28 (`#650`): necessary condition for `root_gain_ok` before `subset_components` / RREF!
    if fast_prune
        && !(anchor_roots * 2 < whole_roots
            || (whole_roots != 2 && anchor_roots * 2 <= whole_roots + 1)
            || (whole_roots == 2 && anchor_roots == 1))
    {
        return None;
    }

    // Connected components of `checks|_{V_1}`, INCLUDING degree-0 vertices as singletons (`Cond A5a-1`).
    let comps = subset_components(n, checks, v1);
    let total_components = comps.len();

    // Map each vertex in V_1 -> component ID.
    let mut comp_of = vec![usize::MAX; n];
    for (cid, comp) in comps.iter().enumerate() {
        for &q in comp {
            comp_of[q] = cid;
        }
    }

    // Cond A5a-2: Filter `G_stripe` = generators in `G_block` EXPLICITLY VERIFIED to permute `{B_1..B_s}`!
    let mut g_stripe: Vec<&Vec<usize>> = Vec::new();
    let mut comp_parent: Vec<usize> = (0..total_components).collect();
    fn uf_find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for gen in &g_block {
        let mut permutes_comps = true;
        let mut comp_img = vec![usize::MAX; total_components];
        for (cid, comp) in comps.iter().enumerate() {
            let target = comp_of[gen[comp[0]]];
            if target == usize::MAX || comps[target].len() != comp.len() {
                permutes_comps = false;
                break;
            }
            for &q in &comp[1..] {
                if comp_of[gen[q]] != target {
                    permutes_comps = false;
                    break;
                }
            }
            if !permutes_comps {
                break;
            }
            comp_img[cid] = target;
        }
        if permutes_comps {
            g_stripe.push(gen);
            for (cid, &tgt) in comp_img.iter().enumerate() {
                let a = uf_find(&mut comp_parent, cid);
                let b = uf_find(&mut comp_parent, tgt);
                let lo = a.min(b);
                let hi = a.max(b);
                comp_parent[hi] = lo;
            }
        }
    }

    // Select one representative stripe per `G_stripe`-orbit of components.
    let mut rep_cids = Vec::new();
    for cid in 0..total_components {
        if uf_find(&mut comp_parent, cid) == cid {
            rep_cids.push(cid);
        }
    }

    // `CODE-W6-N1c`:
    // 1. Eliminate `V_2` ONCE before `rep_cids`: `S_{V_1} = pi_{V_1}(row(S) ∩ F_2^{V_1})`,
    //    because `B_j ⊆ V_1 => row(S) ∩ F_2^{B_j} = (row(S) ∩ F_2^{V_1}) ∩ F_2^{B_j}`!
    let s_v1 = confined_stabilizers_from_rows(n, stab_basis.rows(), v1);
    let v1_len = v1.len();

    // 2. Bucket checks touching representative stripes in ONE pass over `checks` (zero per-stripe full scans!).
    let mut rep_slot = vec![usize::MAX; total_components];
    for (r_idx, &cid) in rep_cids.iter().enumerate() {
        rep_slot[cid] = r_idx;
    }
    let mut rep_check_ids: Vec<Vec<usize>> = vec![Vec::new(); rep_cids.len()];
    let mut row_seen_rep = vec![usize::MAX; rep_cids.len()];
    for (ri, row) in checks.iter().enumerate() {
        for (wi, &word) in row.words().iter().enumerate() {
            let mut m = word;
            let base = wi << 6;
            while m != 0 {
                let q = base + (m.trailing_zeros() as usize);
                m &= m - 1;
                if q < n {
                    let cid = comp_of[q];
                    if cid != usize::MAX {
                        let slot = rep_slot[cid];
                        if slot != usize::MAX && row_seen_rep[slot] != ri {
                            row_seen_rep[slot] = ri;
                            rep_check_ids[slot].push(ri);
                        }
                    }
                }
            }
        }
    }

    let mut stripes = Vec::new();
    let mut max_stripe_ker = 0usize;
    let mut local_of = vec![usize::MAX; n];
    for (r_idx, &cid) in rep_cids.iter().enumerate() {
        let comp = &comps[cid];
        let local_n = comp.len();
        for (loc, &q) in comp.iter().enumerate() {
            local_of[q] = loc;
        }

        // Local check matrix H^{(j)} (deduplicated nonzero projections onto B_j).
        let mut seen_rows: HashSet<BitVec> = HashSet::new();
        let mut local_checks = Vec::new();
        for &ri in &rep_check_ids[r_idx] {
            let row = &checks[ri];
            let mut lr = BitVec::zeros(local_n);
            let mut any = false;
            for (wi, &word) in row.words().iter().enumerate() {
                let mut m = word;
                let base = wi << 6;
                while m != 0 {
                    let q = base + (m.trailing_zeros() as usize);
                    m &= m - 1;
                    if q < n {
                        let loc = local_of[q];
                        if loc != usize::MAX {
                            lr.set(loc);
                            any = true;
                        }
                    }
                }
            }
            if any && seen_rows.insert(lr.clone()) {
                local_checks.push(lr);
            }
        }

        let local_stabs = if s_v1.is_empty() {
            Vec::new()
        } else {
            let comp_v1: Vec<usize> = comp.iter().map(|&q| fwd_perm[q]).collect();
            confined_stabilizers_from_rows(v1_len, &s_v1, &comp_v1)
        };
        let cb = F2Basis::from_rows(local_n, &local_checks);
        let sb = F2Basis::from_rows(local_n, &local_stabs);
        let check_rank = cb.rank();
        let stab_rank = sb.rank();
        let local_k = local_n.saturating_sub(check_rank + stab_rank);
        if local_k == 0 {
            for &q in comp {
                local_of[q] = usize::MAX;
            }
            // Zero nontrivial confined logicals in this stripe -> 0 nodes!
            continue;
        }
        let stripe_ker = local_n.saturating_sub(check_rank);
        if stripe_ker > max_stripe_ker {
            max_stripe_ker = stripe_ker;
        }
        // Wave 28 (`#650`): abort immediately before per-generator validation & 952 row permutes
        // whenever this stripe already makes `stripe_ok && root_gain_ok` provably false!
        if fast_prune {
            let this_stripe_ok = stripe_ker <= 24 || (total_components >= 2 && local_n * 2 <= n);
            let this_low_ker = stripe_ker <= 16;
            let this_root_gain_ok = (anchor_roots * 2 < whole_roots)
                || (whole_roots != 2 && this_low_ker && anchor_roots * 2 <= whole_roots + 1)
                || (whole_roots == 2 && anchor_roots == 1 && stripe_ker <= b2_ker_cap);
            if !this_stripe_ok || !this_root_gain_ok {
                return None;
            }
        }

        // Cond A5a-3: intra-stripe symmetries restricted to `{g in G_stripe : g(B_j) == B_j}`
        // AND explicitly verified on `(H^{(j)}, S_j)` reusing `(cb, sb)` (0 extra RREFs!).
        let mut local_gens = Vec::new();
        for gen in &g_stripe {
            if comp.iter().all(|&q| local_of[gen[q]] != usize::MAX) {
                let lg: Vec<usize> = comp.iter().map(|&q| local_of[gen[q]]).collect();
                if validate_generators(std::slice::from_ref(&lg), local_n, &cb, &sb).is_ok() {
                    local_gens.push(lg);
                }
            }
        }
        for &q in comp {
            local_of[q] = usize::MAX;
        }

        stripes.push(StripeTask {
            problem: SectorProblem {
                label: format!("{}-a5-stripe{}", sector.as_str(), r_idx),
                sector,
                n: local_n,
                checks: local_checks,
                stabilizers: local_stabs,
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: local_gens,
            },
            phys_sites: comp.clone(),
        });
    }

    // Build reordered anchor SectorProblem.
    let anchor_checks: Vec<BitVec> = checks.iter().map(|r| r.permute(&fwd_perm)).collect();
    let anchor_stabs: Vec<BitVec> = stabilizers.iter().map(|r| r.permute(&fwd_perm)).collect();
    let anchor_problem = SectorProblem {
        label: format!("{}-a5-anchor", sector.as_str()),
        sector,
        n,
        checks: anchor_checks,
        stabilizers: anchor_stabs,
        anchor_site,
        stripes: Vec::new(),
        fiber: 0,
        period: 1,
        generators: g_block_reordered,
    };

    Some((
        AnchorStripeDecomposition {
            sector,
            anchor_problem,
            anchor_inv_perm: inv_perm,
            stripes,
            total_components,
            anchor_roots,
            whole_roots,
        },
        max_stripe_ker,
    ))
}

/// Full zero-metadata `A5` decomposition detector (`A5b` HGP Künneth first, then `A5a` Anchor-Stripe).
pub fn decompose_sector(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
) -> SectorDecomposition {
    decompose_sector_w20(code, sector, use_symmetry, false)
}

/// Wave 20 `W20-C1c` (`#924`/`#925`): adds `w20_c1_opt` tightening `whole_roots == 2 && max_row >= 8`
/// `max_stripe_ker <= 12` (unlocks `+23.4%` free gain on `682-32-38` while keeping `100%` W6–W19.1 parity!).
pub fn decompose_sector_w20(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
    w20_c1_opt: bool,
) -> SectorDecomposition {
    decompose_sector_w27(code, sector, use_symmetry, w20_c1_opt, false)
}

/// Wave 27 `W27-P3b` (`#376`): widens 1-WL color-cell `A5a` decomposition from `2..=8` to `2..=16`
/// (with `r > 6` cumulative masks) strictly when `w27_p3b_wide == true` (`100.000%` `w25d-final`
/// bit-exact when `false`!).
pub fn decompose_sector_w27(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
    w20_c1_opt: bool,
    w27_p3b_wide: bool,
) -> SectorDecomposition {
    decompose_sector_w27_canon(code, sector, use_symmetry, w20_c1_opt, w27_p3b_wide, false)
}

pub fn decompose_sector_w27_canon(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
    w20_c1_opt: bool,
    w27_p3b_wide: bool,
    w26_sym_canon: bool,
) -> SectorDecomposition {
    decompose_sector_w27_cfg(
        code,
        sector,
        use_symmetry,
        w20_c1_opt,
        w27_p3b_wide,
        w26_sym_canon,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decompose_sector_w27_cfg(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
    w20_c1_opt: bool,
    w27_p3b_wide: bool,
    w26_sym_canon: bool,
    clock_free: bool,
) -> SectorDecomposition {
    decompose_sector_w28_cfg(
        code,
        sector,
        use_symmetry,
        w20_c1_opt,
        w27_p3b_wide,
        w26_sym_canon,
        clock_free,
        false,
    )
}

/// Wave 28 `W28-SymFast` Part B (`#79 §1 & §3`): when `w28_sym_fast == true`, deduplicates stripes
/// lazily against already-kept representatives `(a = ci, b = ki, gens2 = ki.generators)` and runs
/// `W7-A1` per-stripe symmetry discovery strictly ONLY on kept unique stripes (`13x-63x` startup!).
#[allow(clippy::too_many_arguments)]
pub fn decompose_sector_w28_cfg(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
    w20_c1_opt: bool,
    w27_p3b_wide: bool,
    w26_sym_canon: bool,
    clock_free: bool,
    w28_sym_fast: bool,
) -> SectorDecomposition {
    decompose_sector_w29_cfg(
        code,
        sector,
        use_symmetry,
        w20_c1_opt,
        w27_p3b_wide,
        w26_sym_canon,
        clock_free,
        w28_sym_fast,
        false,
    )
}

/// Wave 29 BB-Track #1 (`+bbc`, `Theorem BB-Decomp.1`): zero-trust verification of proposed
/// site permutations directly against original `(H_X, H_Z)` row multisets.
pub fn bbc_verify_actions(
    n: usize,
    mut families: [Vec<Vec<usize>>; 2],
    actions: &mut Vec<Vec<usize>>,
) {
    for family in &mut families {
        for row in family.iter_mut() {
            if row.iter().any(|&q| q >= n) {
                actions.clear();
                return;
            }
            row.sort_unstable();
        }
        family.sort_unstable();
    }

    actions.retain(|g| {
        if g.len() != n {
            return false;
        }
        let mut seen = vec![false; n];
        for &q in g {
            if q >= n || seen[q] {
                return false;
            }
            seen[q] = true;
        }
        for family in &families {
            let mut image = Vec::with_capacity(family.len());
            for row in family {
                let mut mapped: Vec<usize> = row.iter().map(|&q| g[q]).collect();
                mapped.sort_unstable();
                image.push(mapped);
            }
            image.sort_unstable();
            if image.as_slice() != family.as_slice() {
                return false;
            }
        }
        true
    });
}

fn bbc_append_halves(candidates: &mut Vec<(Vec<usize>, Vec<usize>)>, site_rep: &[usize]) {
    if site_rep.is_empty() || site_rep.len() % 2 != 0 {
        return;
    }

    let first = site_rep[0];
    let Some(second) = site_rep.iter().copied().find(|&r| r != first) else {
        return;
    };
    let mut a = Vec::new();
    let mut b = Vec::new();
    for (q, &rep) in site_rep.iter().enumerate() {
        if rep == first {
            a.push(q);
        } else if rep == second {
            b.push(q);
        } else {
            return;
        }
    }
    if a.len() != b.len() {
        return;
    }

    for (v1, v2, rep) in [(&a, &b, second), (&b, &a, first)] {
        let exists = candidates.iter().any(|(_, old_v2)| {
            old_v2.len() == v2.len()
                && old_v2.iter().all(|&q| site_rep.get(q) == Some(&rep))
        });
        if !exists {
            candidates.push((v1.clone(), v2.clone()));
        }
    }
}

/// Wave 29 `#948` (`+a5hd`): adds opt-in `w29_a5_highdeg` (`cand_b2_ker_cap = 16` strictly when
/// `whole_roots == 2 && (avg_deg_v2 - avg_deg_v1) >= 0.5`), preserving `100%` `w25d-final` parity when `false`.
#[allow(clippy::too_many_arguments)]
pub fn decompose_sector_w29_cfg(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
    w20_c1_opt: bool,
    w27_p3b_wide: bool,
    w26_sym_canon: bool,
    clock_free: bool,
    w28_sym_fast: bool,
    w29_a5_highdeg: bool,
) -> SectorDecomposition {
    decompose_sector_w29_bbc_cfg(
        code,
        sector,
        use_symmetry,
        w20_c1_opt,
        w27_p3b_wide,
        w26_sym_canon,
        clock_free,
        w28_sym_fast,
        w29_a5_highdeg,
        false,
    )
}

/// Wave 29 BB-Track #1 (`+bbc`, `Theorem BB-Decomp.1`): adds zero-trust `2`-orbit `A5a` fallback
/// when `w29_g_orbit_split == true` (`100%` `w25d-final` parity when `false`).
#[allow(clippy::too_many_arguments)]
pub fn decompose_sector_w29_bbc_cfg(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
    w20_c1_opt: bool,
    w27_p3b_wide: bool,
    w26_sym_canon: bool,
    clock_free: bool,
    w28_sym_fast: bool,
    w29_a5_highdeg: bool,
    w29_g_orbit_split: bool,
) -> SectorDecomposition {
    let clock_free = clock_free || w26_sym_canon || w27_p3b_wide || w29_g_orbit_split;
    // 1. Check Exact HGP Künneth (`A5b`) first!
    if let Some(hgp) = detect_hgp(code) {
        let tasks = hgp_kunneth_tasks(&hgp, sector);
        if !tasks.is_empty() {
            return SectorDecomposition::HgpKunneth(tasks);
        }
    }

    // 2. Collect active verified symmetry generators (including cyclic translation if period > 1).
    let mut all_gens: Vec<Vec<usize>> = Vec::new();
    if use_symmetry {
        if code.cyclic_period > 1 && (!w29_g_orbit_split || code.n % code.cyclic_period == 0) {
            let p = code.cyclic_period;
            all_gens.push((0..code.n).map(|j| (j / p) * p + (j + 1) % p).collect());
        }
        all_gens.extend(code.symmetry_generators.iter().cloned());
    }
    if w29_g_orbit_split && use_symmetry {
        let families = [&code.hx, &code.hz].map(|family| {
            family
                .iter()
                .map(|row| row.support().into_iter().collect::<Vec<usize>>())
                .collect::<Vec<_>>()
        });
        bbc_verify_actions(code.n, families, &mut all_gens);
    }
    let orbits = SymmetryOrbits::compute(code.n, &all_gens, 1).ok();
    let whole_roots = orbits
        .as_ref()
        .map_or(code.n, |o| o.representatives.len());
    if whole_roots <= 1 {
        // Already a single root orbit — anchor-stripe cannot reduce root count!
        return SectorDecomposition::Whole;
    }

    // Gather candidate bipartitions (V_1, V_2).
    let mut candidates: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();

    // Stage 1: Gamma_XZ bipartition.
    if let Some((s0, s1)) = gamma_xz_bipartition(code) {
        candidates.push((s0.clone(), s1.clone()));
        candidates.push((s1, s0));
    }

    // Stage 2: 1-WL qubit color-cell decoupling (`W27-P3b`: widened `2..=16` strictly when
    // `w27_p3b_wide == true`, preserving 100.000% `w25d-final` `2..=8` parity when `false`!).
    let max_cells = if w27_p3b_wide { 16 } else { 8 };
    let mut cells = wl_qubit_cells(code);
    if w26_sym_canon && !(2..=max_cells).contains(&cells.len()) {
        cells = wl_qubit_cells_w26(code, true);
    }
    if (2..=max_cells).contains(&cells.len()) {
        let r = cells.len();
        let full_mask: u16 = ((1u32 << r) - 1) as u16;
        let mut seen_masks = [0u16; 32];
        let mut seen_cnt = 0usize;
        let mut emit_mask = |mask: u16| {
            if mask == 0
                || mask == full_mask
                || seen_cnt >= seen_masks.len()
                || seen_masks[..seen_cnt].contains(&mask)
            {
                return;
            }
            seen_masks[seen_cnt] = mask;
            seen_cnt += 1;
            let mut v2 = Vec::new();
            let mut m = mask;
            while m != 0 {
                let ci = m.trailing_zeros() as usize;
                m &= m - 1;
                v2.extend_from_slice(&cells[ci]);
            }
            v2.sort_unstable();
            let mut is_v2 = vec![false; code.n];
            for &q in &v2 {
                is_v2[q] = true;
            }
            let v1: Vec<usize> = (0..code.n).filter(|&q| !is_v2[q]).collect();
            if !v1.is_empty() && !v2.is_empty() {
                candidates.push((v1, v2));
            }
        };
        for i in 0..r {
            emit_mask(1u16 << i);
        }
        if (3..=6).contains(&r) {
            for i in 0..r {
                for j in (i + 1)..r {
                    emit_mask((1u16 << i) | (1u16 << j));
                }
            }
        }
        if w27_p3b_wide && r > 6 {
            let mut order: Vec<usize> = (0..r).collect();
            order.sort_unstable_by_key(|&i| (cells[i].len(), cells[i].first().copied().unwrap_or(0), i));
            let mut acc = 0u16;
            for &i in &order[..r - 1] {
                acc |= 1u16 << i;
                emit_mask(acc);
            }
        }
    }
    if w29_g_orbit_split && use_symmetry && whole_roots == 2 {
        if let Some(o) = orbits.as_ref() {
            bbc_append_halves(&mut candidates, &o.site_rep);
        }
    }

    // Precompute check-column degrees for `A5a-HighDeg` (`#167` #1, `Cond A5a-HD-1..3`):
    // when stripes are tiny (`max_stripe_ker <= 4`), preferring the higher-degree anchor block `V_2`
    // within `|delta_roots| <= 1` gives 1.82x–2.07x on `453-2-32` & `676-2-39` at 0 runtime cost!
    let checks_for_deg = match sector {
        Sector::Z => &code.hx,
        Sector::X => &code.hz,
    };
    let max_row_check = checks_for_deg.iter().map(|r| r.weight()).max().unwrap_or(0);
    let b2_ker_cap = if w20_c1_opt && max_row_check >= 8 {
        12usize
    } else {
        16usize
    };
    let mut col_deg = vec![0u32; code.n];
    for row in checks_for_deg {
        for q in row.support() {
            col_deg[q] += 1;
        }
    }

    // Select best profitable candidate minimizing `anchor_roots`, tie-broken by `A5a-HighDeg`
    // (when `max_stripe_ker <= 4`) or smallest max stripe dim.
    let mut best: Option<(usize, usize, f64, AnchorStripeDecomposition)> = None;
    for (v1, v2) in candidates {
        let sum_deg_v1: u64 = v1.iter().map(|&q| col_deg[q] as u64).sum();
        let avg_deg_v1 = if v1.is_empty() {
            0.0
        } else {
            (sum_deg_v1 as f64) / (v1.len() as f64)
        };
        let sum_deg_v2: u64 = v2.iter().map(|&q| col_deg[q] as u64).sum();
        let avg_deg_v2 = if v2.is_empty() {
            0.0
        } else {
            (sum_deg_v2 as f64) / (v2.len() as f64)
        };
        let cand_b2_ker_cap = if w29_a5_highdeg
            && whole_roots == 2
            && (avg_deg_v2 - avg_deg_v1) >= 0.5
        {
            b2_ker_cap.max(16)
        } else {
            b2_ker_cap
        };
        if let Some((decomp, max_stripe_ker)) = build_anchor_stripe_candidate(
            code,
            sector,
            &v1,
            &v2,
            &all_gens,
            whole_roots,
            cand_b2_ker_cap,
            w28_sym_fast,
        ) {
            // Require stripes to actually decouple or be meaningfully smaller than n
            // (avoiding a giant un-decoupled single stripe of size ~0.8n with huge dim!).
            let max_stripe_n = decomp.stripes.iter().map(|s| s.problem.n).max().unwrap_or(0);
            // Wave 7 `W7-A3` (`Cond A5a-SS-5`): `<= 16` unlocks `PK-B3-1270` (`ker=14`, `2x`)
            // under `--profile css` while still strictly rejecting `bb_392`/`bb_756`/`bb_1152`/`twobga_600` (`ker >= 24`)!
            let low_ker_stripe = decomp.stripes.is_empty() || max_stripe_ker <= 16;
            let root_gain_ok = (decomp.anchor_roots * 2 < whole_roots)
                || (whole_roots != 2
                    && low_ker_stripe
                    && decomp.anchor_roots * 2 <= whole_roots + 1)
                || (whole_roots == 2
                    && decomp.anchor_roots == 1
                    && (decomp.stripes.is_empty() || max_stripe_ker <= cand_b2_ker_cap));
            let stripe_ok = decomp.stripes.is_empty()
                || max_stripe_ker <= 24
                || (decomp.total_components >= 2 && max_stripe_n * 2 <= code.n);
            let profitable = root_gain_ok && stripe_ok;
            if !profitable {
                continue;
            }
            let cand_roots = decomp.anchor_roots;
            let cand_ker = max_stripe_ker;
            let is_better = match best.as_ref() {
                None => true,
                Some(&(br, bk, bdeg, _)) => {
                    if cand_ker <= 4
                        && bk <= 4
                        && cand_roots.abs_diff(br) <= 1
                        && (avg_deg_v2 - bdeg).abs() >= 0.5
                    {
                        avg_deg_v2 > bdeg
                    } else {
                        (cand_roots, cand_ker) < (br, bk)
                    }
                }
            };
            if is_better {
                best = Some((cand_roots, cand_ker, avg_deg_v2, decomp));
            }
        }
    }

    match best {
        Some((_, _, _, mut d)) => {
            // Wave 7 `W7-A1` + `W7-A2` (`A5a-StripeSym`, Theorem `A5.5`, `Cond A5a-SS-1..4, 6`):
            // Run ONLY on the winning decomposition and strictly when `use_symmetry == true`!
            if use_symmetry && !d.stripes.is_empty() && w28_sym_fast {
                // `W28-SymFast` Part B (`#79 §3`): deduplicate against kept stripes FIRST (`a=ci, b=ki,
                // gens2=ki.generators`), running `W7-A1` strictly ONLY on kept unique stripes!
                let many = d.stripes.len() > 1;
                let mut flags = Vec::with_capacity(if many { d.stripes.len() } else { 0 });
                {
                    let mut kept: Vec<(PreparedStripeIso<'_>, &[Vec<usize>])> = Vec::new();
                    for st in &mut d.stripes {
                        let p = &mut st.problem;
                        let n = p.n;
                        let h = &p.checks[..];
                        let s = &p.stabilizers[..];
                        let gens = &mut p.generators;

                        let prepared = many.then(|| PreparedStripeIso::new(n, h, s));
                        if let Some(a) = prepared.as_ref() {
                            if kept.iter().any(|(b, target_gens)| {
                                are_stripes_isomorphic_prepared(
                                    a,
                                    b,
                                    target_gens,
                                    w26_sym_canon,
                                    clock_free,
                                )
                            }) {
                                flags.push(false);
                                continue;
                            }
                        }

                        if n >= 32
                            && SymmetryOrbits::compute(n, gens, 1)
                                .map(|o| o.representatives.len())
                                .unwrap_or(n)
                                > 2
                        {
                            let hx: Vec<Vec<usize>> = h.iter().map(|r| r.support()).collect();
                            let hz: Vec<Vec<usize>> = s.iter().map(|r| r.support()).collect();
                            if let Ok(stripe_code) = CSSCode::from_sparse(
                                None,
                                n,
                                &hx,
                                &hz,
                                1,
                                gens.clone(),
                                None,
                                &[],
                                &[],
                                None,
                            ) {
                                let disc = discover_symmetries(
                                    &stripe_code,
                                    AutoConfig {
                                        max_time_ms: 40,
                                        max_refine_nodes: 2048,
                                        enable_small_enrichment: false,
                                        discover_exchange: false,
                                        exchange_time_ms: 0,
                                        exchange_refine_nodes: 0,
                                        w26_sym_canon,
                                        clock_free,
                                    },
                                );
                                let mut existing: HashSet<Vec<usize>> =
                                    gens.iter().cloned().collect();
                                for lg in disc.generators {
                                    if !existing.contains(&lg)
                                        && validate_generators(
                                            std::slice::from_ref(&lg),
                                            n,
                                            &stripe_code.bx,
                                            &stripe_code.bz,
                                        )
                                        .is_ok()
                                    {
                                        existing.insert(lg.clone());
                                        gens.push(lg);
                                    }
                                }
                            }
                        }

                        if let Some(a) = prepared {
                            flags.push(true);
                            kept.push((a, &p.generators[..]));
                        }
                    }
                }
                if many {
                    let mut flags = flags.into_iter();
                    d.stripes.retain(|_| flags.next().unwrap());
                }
            } else if use_symmetry && !d.stripes.is_empty() {
                // `W7-A1`: Per-stripe bounded `A2` discovery (strictly isolated to each `anchor_site == 0` stripe).
                for st in &mut d.stripes {
                    let ln = st.problem.n;
                    if ln < 32 {
                        continue;
                    }
                    let cur_roots = SymmetryOrbits::compute(ln, &st.problem.generators, 1)
                        .map(|o| o.representatives.len())
                        .unwrap_or(ln);
                    if cur_roots <= 2 {
                        continue;
                    }
                    let hx_sp: Vec<Vec<usize>> =
                        st.problem.checks.iter().map(|r| r.support()).collect();
                    let hz_sp: Vec<Vec<usize>> =
                        st.problem.stabilizers.iter().map(|r| r.support()).collect();
                    if let Ok(stripe_code) = CSSCode::from_sparse(
                        None,
                        ln,
                        &hx_sp,
                        &hz_sp,
                        1,
                        st.problem.generators.clone(),
                        None,
                        &[],
                        &[],
                        None,
                    ) {
                        let disc = discover_symmetries(
                            &stripe_code,
                            AutoConfig {
                                max_time_ms: 40,
                                max_refine_nodes: 2048,
                                enable_small_enrichment: false,
                                discover_exchange: false,
                                exchange_time_ms: 0,
                                exchange_refine_nodes: 0,
                                w26_sym_canon,
                                clock_free,
                            },
                        );
                        let mut existing: HashSet<Vec<usize>> =
                            st.problem.generators.iter().cloned().collect();
                        for lg in disc.generators {
                            if !existing.contains(&lg)
                                && validate_generators_raw(
                                    std::slice::from_ref(&lg),
                                    ln,
                                    &st.problem.checks,
                                    &st.problem.stabilizers,
                                )
                                .is_ok()
                            {
                                existing.insert(lg.clone());
                                st.problem.generators.push(lg);
                            }
                        }
                    }
                }
                // `W7-A2` + `W28-SymFast` (`Theorem W28-5c.3`): Zero-trust same-sector stripe-to-stripe
                // isomorphism deduplication with per-stripe lazy canonicalization memo (`<= 2S` calls!).
                if d.stripes.len() >= 2 {
                    let mut keep_flags = vec![false; d.stripes.len()];
                    {
                        let prepared: Vec<PreparedStripeIso<'_>> = d
                            .stripes
                            .iter()
                            .map(|st| {
                                PreparedStripeIso::new(
                                    st.problem.n,
                                    &st.problem.checks,
                                    &st.problem.stabilizers,
                                )
                            })
                            .collect();
                        let mut kept_ids: Vec<usize> = Vec::with_capacity(d.stripes.len());
                        for ci in 0..d.stripes.len() {
                            let cand_gens = &d.stripes[ci].problem.generators;
                            let dup = kept_ids.iter().any(|&ki| {
                                are_stripes_isomorphic_prepared(
                                    &prepared[ki],
                                    &prepared[ci],
                                    cand_gens,
                                    w26_sym_canon,
                                    clock_free,
                                )
                            });
                            if !dup {
                                kept_ids.push(ci);
                                keep_flags[ci] = true;
                            }
                        }
                    }
                    let mut idx = 0usize;
                    d.stripes.retain(|_| {
                        let keep = keep_flags[idx];
                        idx += 1;
                        keep
                    });
                }
            }
            SectorDecomposition::AnchorStripe(d)
        }
        None => SectorDecomposition::Whole,
    }
}

#[cfg(test)]
mod w29_a5hd_tests {
    use super::*;

    fn build_two_orbit_code(p0: &[usize], p1: &[usize]) -> CSSCode {
        let l = 30usize;
        let mut hx = Vec::with_capacity(l);
        for r in 0..l {
            let mut row = Vec::with_capacity(p0.len() + p1.len());
            for &d in p0 {
                row.push((r + d) % l);
            }
            for &d in p1 {
                row.push(l + ((r + d) % l));
            }
            row.sort_unstable();
            hx.push(row);
        }
        CSSCode::from_sparse(
            Some("w29_a5hd_test".into()),
            2 * l,
            &hx,
            &[],
            l,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap()
    }

    #[test]
    fn a5hd_unlocks_asymmetric_degree_two_root_code_and_skips_regular_code() {
        let p0 = [0usize, 1, 3, 15, 16, 18]; // deg=6, ker=15 (connected)
        let p1 = [0usize, 1, 2, 4, 15, 16, 17, 19]; // deg=8, ker=16 (connected)

        // Asymmetric: deg(O_0)=6, deg(O_1)=8 -> avg_deg_v2 - avg_deg_v1 = +2.0 >= 0.5, ker=15 in 13..=16.
        let asym = build_two_orbit_code(&p0, &p1);
        assert!(matches!(
            decompose_sector_w29_cfg(&asym, Sector::Z, true, true, false, false, true, true, false),
            SectorDecomposition::Whole
        ));
        match decompose_sector_w29_cfg(&asym, Sector::Z, true, true, false, false, true, true, true) {
            SectorDecomposition::AnchorStripe(d) => {
                assert_eq!(d.anchor_roots, 1);
                assert_eq!(d.stripes.len(), 1);
                assert_eq!(d.stripes[0].problem.n, 30);
            }
            other => panic!("expected AnchorStripe under +a5hd, got {:?}", std::mem::discriminant(&other)),
        }

        // Degree-regular control: deg(O_0)=deg(O_1)=6 -> avg_deg_v2 - avg_deg_v1 = 0.0 -> must stay Whole!
        let reg = build_two_orbit_code(&p0, &p0);
        assert!(matches!(
            decompose_sector_w29_cfg(&reg, Sector::Z, true, true, false, false, true, true, true),
            SectorDecomposition::Whole
        ));
    }

    #[test]
    fn w6_n1c_shared_v2_confined_stabilizers_matches_naive_oracle_and_canonical_rref() {
        // Construct n = 160 (> 2 words, testing word-boundary & low-word rep XOR per Astra #206!):
        // V_1 = 0..100 split into B_0 = 0..40, B_1 = 40..100; V_2 = 100..160.
        // Build stabilizers where:
        // - r0, r1 cancel on V_2 at high bits (>= 128) leaving support purely in B_0 at word 0 (bit 3, 17)!
        // - r2, r3 cancel on V_2 and B_1 leaving support purely in B_0!
        // - r4 is purely inside B_0; r5 is purely outside B_0.
        let n = 160usize;
        let v1: Vec<usize> = (0..100).collect();
        let b0: Vec<usize> = (0..40).collect();
        let b1: Vec<usize> = (40..100).collect();

        let mk = |sup: &[usize]| BitVec::from_support(n, sup).unwrap();
        let raw_rows = vec![
            mk(&[3, 17, 130, 145]),           // r0: B_0 + high V_2
            mk(&[5, 19, 130, 145]),           // r1: r0^r1 = {3,5,17,19} in B_0!
            mk(&[7, 45, 80, 105, 155]),       // r2: B_0 + B_1 + V_2
            mk(&[9, 45, 80, 105, 155]),       // r3: r2^r3 = {7,9} in B_0!
            mk(&[11, 25, 39]),                // r4: direct inside B_0
            mk(&[45, 80, 99, 110]),           // r5: B_1 + V_2
            mk(&[60, 75, 99, 110]),           // r6: r5^r6 = {45,60,75,80} in B_1!
            mk(&[101, 120, 159]),             // r7: pure V_2
        ];

        // Independent naive reference: full-width linear-scan zero_images directly on (n, raw_rows, b0).
        let naive_confined = |rows: &[BitVec], sub: &[usize]| -> Vec<BitVec> {
            let mut in_sub = vec![usize::MAX; n];
            for (loc, &q) in sub.iter().enumerate() {
                in_sub[q] = loc;
            }
            let mut pivs: Vec<(usize, BitVec, BitVec)> = Vec::new();
            let mut ker = Vec::new();
            for row in rows {
                let mut out = row.clone();
                for &q in sub {
                    out.clear(q);
                }
                let mut rep = row.clone();
                for &(p, ref po, ref pr) in &pivs {
                    if out.get(p) {
                        out.xor_assign(po);
                        rep.xor_assign(pr);
                    }
                }
                if let Some(p) = out.first_one() {
                    pivs.push((p, out, rep));
                } else if !rep.is_zero() {
                    let mut loc = BitVec::zeros(sub.len());
                    for q in rep.support() {
                        loc.set(in_sub[q]);
                    }
                    ker.push(loc);
                }
            }
            F2Basis::from_rows(sub.len(), &ker).to_rref().rows().to_vec()
        };

        let stab_basis = F2Basis::from_rows(n, &raw_rows);
        let s_v1 = confined_stabilizers_from_rows(n, stab_basis.rows(), &v1);

        for sub in [&b0, &b1] {
            let expected = naive_confined(&raw_rows, sub);
            let direct_fast = confined_stabilizers(n, &stab_basis, sub);
            let two_stage = confined_stabilizers_from_rows(v1.len(), &s_v1, sub);
            assert_eq!(direct_fast, expected, "direct O(1) confined_stabilizers must match canonical RREF oracle");
            assert_eq!(two_stage, expected, "shared-V2 two-stage confined_stabilizers must match canonical RREF oracle");

            // Insertion-order invariance (Fable #208): reverse raw_rows and confirm identical RREF rows!
            let mut rev_rows = raw_rows.clone();
            rev_rows.reverse();
            let rev_basis = F2Basis::from_rows(n, &rev_rows);
            let rev_v1 = confined_stabilizers_from_rows(n, rev_basis.rows(), &v1);
            let rev_two_stage = confined_stabilizers_from_rows(v1.len(), &rev_v1, sub);
            assert_eq!(rev_two_stage, expected, "canonical RREF must be invariant under row permutation");
        }
    }
}
