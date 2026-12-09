//! Wave-7 verified span-preserving CSS check/stabilizer basis canonicalization
//! (`CODE-W7-D3-1a` `CANON-LOCAL-SPAN` & `CODE-W7-D3-1b` `MP-SPARSIFY`).
//!
//! All transforms enforce Astra `#249` guardrails:
//! - Both-way GF(2) physical row-space equality (`row(H'_X) == row(H_X)` and `row(H'_Z) == row(H_Z)`)
//! - Exact CSS commutation (`H'_X (H'_Z)^T = 0 mod 2`) and `k` preservation via `CSSCode::from_sparse`
//! - Deterministic component/tie/row ordering and complete BindKey binding of original + transformed matrices.

use qedist_core::{BitVec, CSSCode, F2Basis};
use std::collections::HashSet;

/// Metadata describing a verified span-preserving CSS check/stabilizer basis transform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BasisTransformMeta {
    pub tag: &'static str,
    pub min_ov_x: usize,
    pub min_ov_z: usize,
    pub blocks_x: usize,
    pub blocks_z: usize,
    pub ops_x: usize,
    pub ops_z: usize,
}

/// Verify BOTH directions of GF(2) row-space equality (`row(orig) == row(cand)`) plus equal rank.
pub fn verify_exact_both_way_span(
    n: usize,
    orig_rows: &[BitVec],
    orig_basis: &F2Basis,
    cand_rows: &[BitVec],
) -> bool {
    let cand_basis = F2Basis::from_rows(n, cand_rows);
    if cand_basis.rank() != orig_basis.rank() {
        return false;
    }
    if !orig_rows.iter().all(|r| cand_basis.contains(r)) {
        return false;
    }
    if !cand_rows.iter().all(|r| orig_basis.contains(r)) {
        return false;
    }
    orig_basis.same_span(&cand_basis) && cand_basis.same_span(orig_basis)
}

/// Wave-7 `CODE-W7-D3-1a` (`CANON-LOCAL-SPAN`): Pure-matrix, span-preserving local-block
/// min-weight check/stabilizer canonicalization for homogeneous 9-row/36-site Quantum Tanner codes.
pub fn canonicalize_local_span_qt(code: &CSSCode) -> (CSSCode, Option<BasisTransformMeta>) {
    let Some((min_ov_x, comps_x)) = find_homogeneous_qt_row_blocks(code.n, &code.hx) else {
        return (code.clone(), None);
    };
    let Some((min_ov_z, comps_z)) = find_homogeneous_qt_row_blocks(code.n, &code.hz) else {
        return (code.clone(), None);
    };
    let new_hx = expand_local_blocks_min_weight(code.n, &code.hx, &comps_x);
    let new_hz = expand_local_blocks_min_weight(code.n, &code.hz, &comps_z);

    if !verify_exact_both_way_span(code.n, &code.hx, &code.bx, &new_hx)
        || !verify_exact_both_way_span(code.n, &code.hz, &code.bz, &new_hz)
    {
        return (code.clone(), None);
    }

    let hx_sp: Vec<Vec<usize>> = new_hx.iter().map(|r| r.support()).collect();
    let hz_sp: Vec<Vec<usize>> = new_hz.iter().map(|r| r.support()).collect();
    let wx_sp: Vec<Vec<usize>> = code.known_witnesses_x.iter().map(|w| w.support()).collect();
    let wz_sp: Vec<Vec<usize>> = code.known_witnesses_z.iter().map(|w| w.support()).collect();
    let Ok(rebuilt) = CSSCode::from_sparse(
        code.name.clone(),
        code.n,
        &hx_sp,
        &hz_sp,
        code.cyclic_period,
        code.symmetry_generators.clone(),
        code.sector_exchange.clone(),
        &wx_sp,
        &wz_sp,
        code.lp_layout.clone(),
    ) else {
        return (code.clone(), None);
    };
    if rebuilt.k != code.k
        || rebuilt.bx.rank() != code.bx.rank()
        || rebuilt.bz.rank() != code.bz.rank()
    {
        return (code.clone(), None);
    }
    let blk_x = comps_x.iter().filter(|c| c.len() >= 2).count();
    let blk_z = comps_z.iter().filter(|c| c.len() >= 2).count();
    let meta = BasisTransformMeta {
        tag: "W7-CANON-LOCAL-SPAN-QT9X36-V1",
        min_ov_x,
        min_ov_z,
        blocks_x: blk_x,
        blocks_z: blk_z,
        ops_x: 0,
        ops_z: 0,
    };
    (rebuilt, Some(meta))
}

/// Wave-7 `CODE-W7-D3-1b` (`MP-SPARSIFY`): Heaviest-first multi-pass sequential strict 2-row
/// XOR sparsification (`r_i <- r_i ^ r_j` strictly iff `2*|r_i & r_j| > |r_j|` and result nonzero,
/// `m_new == m_old`), preserving exact GF(2) row space, live incidences after each update,
/// deterministic target/donor ties, and zero mutation when no strict reduction exists.
pub fn mp_sparsify_css(code: &CSSCode) -> (CSSCode, Option<BasisTransformMeta>) {
    // Cheap structural cap: skip massive n > 4096 codes (0 overhead on n=9216/10240/28800).
    if code.n > 4096 || code.hx.len() > 4096 || code.hz.len() > 4096 {
        return (code.clone(), None);
    }
    let (new_hx, ops_x) = mp_sparsify_matrix(code.n, &code.hx);
    let (new_hz, ops_z) = mp_sparsify_matrix(code.n, &code.hz);
    if ops_x == 0 && ops_z == 0 {
        return (code.clone(), None);
    }
    if !verify_exact_both_way_span(code.n, &code.hx, &code.bx, &new_hx)
        || !verify_exact_both_way_span(code.n, &code.hz, &code.bz, &new_hz)
    {
        return (code.clone(), None);
    }
    let hx_sp: Vec<Vec<usize>> = new_hx.iter().map(|r| r.support()).collect();
    let hz_sp: Vec<Vec<usize>> = new_hz.iter().map(|r| r.support()).collect();
    let wx_sp: Vec<Vec<usize>> = code.known_witnesses_x.iter().map(|w| w.support()).collect();
    let wz_sp: Vec<Vec<usize>> = code.known_witnesses_z.iter().map(|w| w.support()).collect();
    let Ok(rebuilt) = CSSCode::from_sparse(
        code.name.clone(),
        code.n,
        &hx_sp,
        &hz_sp,
        code.cyclic_period,
        code.symmetry_generators.clone(),
        code.sector_exchange.clone(),
        &wx_sp,
        &wz_sp,
        code.lp_layout.clone(),
    ) else {
        return (code.clone(), None);
    };
    if rebuilt.k != code.k
        || rebuilt.bx.rank() != code.bx.rank()
        || rebuilt.bz.rank() != code.bz.rank()
    {
        return (code.clone(), None);
    }
    let meta = BasisTransformMeta {
        tag: "W7-MP-SPARSIFY-V1",
        min_ov_x: 0,
        min_ov_z: 0,
        blocks_x: 0,
        blocks_z: 0,
        ops_x,
        ops_z,
    };
    (rebuilt, Some(meta))
}

fn mp_sparsify_matrix(n: usize, orig_rows: &[BitVec]) -> (Vec<BitVec>, usize) {
    let m = orig_rows.len();
    if m < 2 {
        return (orig_rows.to_vec(), 0);
    }
    let mut rows: Vec<BitVec> = orig_rows.to_vec();
    let mut sups: Vec<Vec<usize>> = rows.iter().map(|r| r.support()).collect();
    let mut wts: Vec<usize> = sups.iter().map(|s| s.len()).collect();
    let mut col_inc: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ri, sup) in sups.iter().enumerate() {
        for &q in sup {
            col_inc[q].push(ri);
        }
    }
    let mut counts = vec![0u16; m];
    let mut touched: Vec<usize> = Vec::new();
    let mut order: Vec<usize> = (0..m).collect();
    let mut total_ops = 0usize;

    for _pass in 0..8usize {
        // Deterministic heaviest-first order, tie-break smallest row index.
        order.sort_unstable_by(|&a, &b| wts[b].cmp(&wts[a]).then_with(|| a.cmp(&b)));
        let mut pass_ops = 0usize;
        for &i in &order {
            let wi = wts[i];
            if wi <= 3 {
                continue;
            }
            for &q in &sups[i] {
                for &j in &col_inc[q] {
                    if j != i {
                        if counts[j] == 0 {
                            touched.push(j);
                        }
                        counts[j] = counts[j].saturating_add(1);
                    }
                }
            }
            let mut best_j: Option<usize> = None;
            let mut best_w = wi;
            for &j in &touched {
                let ov = counts[j] as usize;
                counts[j] = 0;
                let wj = wts[j];
                // Strict weight reduction: |r_i ^ r_j| = wi + wj - 2*ov < wi <=> 2*ov > wj.
                if 2 * ov > wj {
                    let nw = wi + wj - 2 * ov;
                    if nw > 0
                        && (nw < best_w || (nw == best_w && best_j.is_none_or(|bj| j < bj)))
                    {
                        best_w = nw;
                        best_j = Some(j);
                    }
                }
            }
            touched.clear();
            if let Some(j) = best_j {
                // Remove old incidences of row `i` before updating `rows[i]`.
                for &q in &sups[i] {
                    if let Some(pos) = col_inc[q].iter().position(|&r| r == i) {
                        col_inc[q].swap_remove(pos);
                    }
                }
                let donor = rows[j].clone();
                rows[i].xor_assign(&donor);
                let new_sup = rows[i].support();
                debug_assert_eq!(new_sup.len(), best_w);
                for &q in &new_sup {
                    col_inc[q].push(i);
                }
                sups[i] = new_sup;
                wts[i] = best_w;
                pass_ops += 1;
            }
        }
        total_ops += pass_ops;
        if pass_ops == 0 {
            break;
        }
    }
    (rows, total_ops)
}

/// Apply Wave-7 verified basis canonicalization in precedence order:
/// 1. `CANON-LOCAL-SPAN` (homogeneous 9x36 QT blocks)
/// 2. `MP-SPARSIFY` (sequential strict 2-row XOR reduction, skipped if `CANON` fired)
pub fn canonicalize_css_basis(code: &CSSCode) -> (CSSCode, Option<BasisTransformMeta>) {
    let (c1, m1) = canonicalize_local_span_qt(code);
    if m1.is_some() {
        return (c1, m1);
    }
    mp_sparsify_css(code)
}

/// Detect homogeneous 9-row / 36-site QT local row-overlap components (`min_ov in 3..=6`).
/// Rows in different components may share physical qubits (double-cover square complex).
fn find_homogeneous_qt_row_blocks(n: usize, rows: &[BitVec]) -> Option<(usize, Vec<Vec<usize>>)> {
    let m = rows.len();
    if m < 9 || n < 36 {
        return None;
    }
    let sups: Vec<Vec<usize>> = rows.iter().map(|r| r.support()).collect();
    let mut col_inc: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ri, sup) in sups.iter().enumerate() {
        for &q in sup {
            col_inc[q].push(ri);
        }
    }
    let mut ov_edges: Vec<(usize, usize, u16)> = Vec::new();
    let mut counts = vec![0u16; m];
    let mut touched: Vec<usize> = Vec::new();
    for r1 in 0..m {
        for &q in &sups[r1] {
            for &r2 in &col_inc[q] {
                if r2 > r1 {
                    if counts[r2] == 0 {
                        touched.push(r2);
                    }
                    counts[r2] = counts[r2].saturating_add(1);
                }
            }
        }
        for &r2 in &touched {
            let c = counts[r2];
            counts[r2] = 0;
            if c >= 3 {
                ov_edges.push((r1, r2, c));
            }
        }
        touched.clear();
    }
    if ov_edges.is_empty() {
        return None;
    }

    for min_ov in 3..=6usize {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
        for &(r1, r2, c) in &ov_edges {
            if (c as usize) >= min_ov {
                adj[r1].push(r2);
                adj[r2].push(r1);
            }
        }
        let mut vis = vec![false; m];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        let mut covered_rows = 0usize;
        let mut nontrivial_cnt = 0usize;
        let mut ok = true;
        let mut site_mark = vec![0u32; n];
        let mut mark_epoch = 0u32;
        for start in 0..m {
            if vis[start] {
                continue;
            }
            let mut stack = vec![start];
            vis[start] = true;
            let mut comp = Vec::new();
            while let Some(u) = stack.pop() {
                comp.push(u);
                if comp.len() > 14 {
                    ok = false;
                    break;
                }
                for &v in &adj[u] {
                    if !vis[v] {
                        vis[v] = true;
                        stack.push(v);
                    }
                }
            }
            if !ok {
                break;
            }
            comp.sort_unstable();
            if comp.len() >= 2 {
                if comp.len() != 9 {
                    ok = false;
                    break;
                }
                mark_epoch = mark_epoch.wrapping_add(1);
                let mut union_sites = 0usize;
                for &ri in &comp {
                    for &q in &sups[ri] {
                        if site_mark[q] != mark_epoch {
                            site_mark[q] = mark_epoch;
                            union_sites += 1;
                        }
                    }
                }
                if union_sites != 36 {
                    ok = false;
                    break;
                }
                let comp_rows: Vec<BitVec> = comp.iter().map(|&ri| rows[ri].clone()).collect();
                let rdim = F2Basis::from_rows(n, &comp_rows).rank();
                if !(4..=9).contains(&rdim) {
                    ok = false;
                    break;
                }
                covered_rows += comp.len();
                nontrivial_cnt += 1;
            }
            comps.push(comp);
        }
        if ok && nontrivial_cnt > 0 && covered_rows * 5 >= 4 * m {
            comps.sort();
            return Some((min_ov, comps));
        }
    }
    None
}

/// Deterministically expand each local block to all minimum-weight vectors in its GF(2) span,
/// completing any deficient span with independent original rows and retaining uncovered rows.
fn expand_local_blocks_min_weight(
    n: usize,
    rows: &[BitVec],
    comps: &[Vec<usize>],
) -> Vec<BitVec> {
    let mut out: Vec<BitVec> = Vec::new();
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    let mut push_unique = |bv: BitVec| {
        let sup = bv.support();
        if !sup.is_empty() && seen.insert(sup) {
            out.push(bv);
        }
    };

    for comp in comps {
        if comp.len() < 2 {
            for &ri in comp {
                push_unique(rows[ri].clone());
            }
            continue;
        }
        let comp_rows: Vec<BitVec> = comp.iter().map(|&ri| rows[ri].clone()).collect();
        let rref = F2Basis::from_rows(n, &comp_rows).to_rref();
        let basis = rref.rows();
        let rdim = basis.len();
        debug_assert!(rdim <= 12);
        let total_masks = 1usize << rdim;
        let mut cur = BitVec::zeros(n);
        let mut best_w = usize::MAX;
        let mut min_vecs: Vec<BitVec> = Vec::new();
        for mask in 1..total_masks {
            let bit = mask.trailing_zeros() as usize;
            cur.xor_assign(&basis[bit]);
            let w = cur.weight();
            if w > 0 {
                if w < best_w {
                    best_w = w;
                    min_vecs.clear();
                    min_vecs.push(cur.clone());
                } else if w == best_w {
                    min_vecs.push(cur.clone());
                }
            }
        }
        let mut min_with_sup: Vec<(Vec<usize>, BitVec)> = min_vecs
            .into_iter()
            .map(|bv| (bv.support(), bv))
            .collect();
        min_with_sup.sort_by(|a, b| a.0.cmp(&b.0));

        let mut local_basis = F2Basis::new(n);
        for (_, bv) in min_with_sup {
            local_basis.add(bv.clone());
            push_unique(bv);
        }
        if local_basis.rank() < rdim {
            for &ri in comp {
                if !local_basis.contains(&rows[ri]) {
                    local_basis.add(rows[ri].clone());
                    push_unique(rows[ri].clone());
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w7_canon_deficient_min_weight_span_is_completed_and_verified() {
        // Astra `#249` counterexample: `11110` and `11101` overlap in 3 sites; their unique
        // minimum-weight nonzero sum is `00011` (rank 1 < 2). `expand_local_blocks_min_weight`
        // MUST complete the deficient span with an independent original row so BOTH-WAY span holds!
        let n = 5;
        let r0 = BitVec::from_support(n, &[0, 1, 2, 3]).unwrap();
        let r1 = BitVec::from_support(n, &[0, 1, 2, 4]).unwrap();
        let orig = vec![r0, r1];
        let orig_b = F2Basis::from_rows(n, &orig);
        let expanded = expand_local_blocks_min_weight(n, &orig, &[vec![0, 1]]);
        assert!(verify_exact_both_way_span(n, &orig, &orig_b, &expanded));
        assert!(expanded.iter().any(|v| v.support() == vec![3, 4]));
    }

    #[test]
    fn w7_canon_does_not_trigger_on_max_ov_2_or_non_qt_code() {
        let l = 4usize;
        let n = 2 * l * l;
        let h_edge = |x: usize, y: usize| -> usize { (y % l) * l + (x % l) };
        let v_edge = |x: usize, y: usize| -> usize { l * l + (y % l) * l + (x % l) };
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for y in 0..l {
            for x in 0..l {
                let mut sx = vec![
                    h_edge(x, y),
                    h_edge((x + l - 1) % l, y),
                    v_edge(x, y),
                    v_edge(x, (y + l - 1) % l),
                ];
                sx.sort_unstable();
                hx.push(sx);
                let mut sz = vec![
                    h_edge(x, y),
                    h_edge(x, (y + 1) % l),
                    v_edge(x, y),
                    v_edge((x + 1) % l, y),
                ];
                sz.sort_unstable();
                hz.push(sz);
            }
        }
        let code = CSSCode::from_sparse(
            Some("toric_L4".into()),
            n,
            &hx,
            &hz,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let (out, meta) = canonicalize_local_span_qt(&code);
        assert!(meta.is_none());
        assert_eq!(out.hx.len(), code.hx.len());
        assert_eq!(out.hz.len(), code.hz.len());
        // Toric L=4 has weight-4 checks with max_ov <= 2 (2*ov <= 4 == w_j), so MP-SPARSIFY MUST do 0 ops!
        let (out_mp, meta_mp) = mp_sparsify_css(&code);
        assert!(meta_mp.is_none());
        assert_eq!(out_mp.hx.len(), code.hx.len());
    }

    #[test]
    fn w7_mp_sparsify_strict_reduction_equality_skip_and_span_invariance() {
        // Row 0: wt 8 [0..8], Row 1: wt 6 [0..6] (ov=6, 2*6 > 6 => reduces Row 0 to [6,7] wt 2!)
        // Row 2: wt 6 [8..14], Row 3: wt 6 [11..17] (ov=3, 2*3 == 6 => EQUALITY, MUST NOT reduce!)
        let n = 17;
        let orig = vec![
            BitVec::from_support(n, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap(),
            BitVec::from_support(n, &[0, 1, 2, 3, 4, 5]).unwrap(),
            BitVec::from_support(n, &[8, 9, 10, 11, 12, 13]).unwrap(),
            BitVec::from_support(n, &[11, 12, 13, 14, 15, 16]).unwrap(),
        ];
        let orig_b = F2Basis::from_rows(n, &orig);
        let (out, ops) = mp_sparsify_matrix(n, &orig);
        assert_eq!(ops, 1, "only strict 2*ov > w_j pair may fire; equality 2*3==6 stays untouched");
        assert_eq!(out.len(), orig.len());
        assert_eq!(out[0].support(), vec![6, 7]);
        assert_eq!(out[2].support(), vec![8, 9, 10, 11, 12, 13]);
        assert_eq!(out[3].support(), vec![11, 12, 13, 14, 15, 16]);
        assert!(verify_exact_both_way_span(n, &orig, &orig_b, &out));
    }
}
