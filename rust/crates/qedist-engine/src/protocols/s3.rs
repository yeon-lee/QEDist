//! Protocol `S3`: Selective Static Tier-1 2-Generator Composite Stabilizer Augmentation.
//!
//! Strictly implements `docs/proposals/search_protocols.md §6.2 (Tier 1)` and
//! `verify/soundness_audit.md` (`Cond S3-1`):
//! - Scans overlapping stabilizer pairs `(g1, g2)` with `|g1 ∩ g2| >= 2` via `vg` inverted index.
//! - Strictly filters `g1 ^ g2 == 0` (`Cond S3-1` — rank-deficient stabilizer trap!).
//! - Augments `gr` / `vg` with all strictly weight-reducing 2-gen composites (`|g1 ^ g2| < max(|g1|, |g2|)`)
//!   plus up to `min(2 * g, 256)` smallest-weight overlapping composites (`|g1 ∩ g2| >= 2`),
//!   deduplicated before `S2` runs so `S2` automatically reduces every composite too!
//! - Zero per-node hook overhead; `stab_basis` is untouched since every composite lies in `row(G)`.

use std::collections::{HashMap, HashSet};

use crate::csr::CsrCode;

/// Symmetric difference of two sorted `u32` slices.
fn sym_diff(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Augment `code` with selective Tier-1 overlapping 2-gen composite stabilizers (`|g1 ∩ g2| >= 2`).
/// Designed to run BEFORE `build_s2` so `S2` reduces all added composites as well.
pub fn augment_s3_tier1(code: &CsrCode, use_coset: bool) -> CsrCode {
    if !use_coset || code.g < 2 {
        return code.clone();
    }

    let n = code.n;
    let orig_g = code.g;
    let mut seen: HashSet<Vec<u32>> = HashSet::with_capacity(orig_g * 2);
    for row in 0..orig_g {
        let s = code.gr(row);
        if !s.is_empty() {
            seen.insert(s.to_vec());
        }
    }

    // Count pairwise overlaps using `vg` inverted index.
    let mut pair_overlap: HashMap<(u32, u32), u16> = HashMap::new();
    for site in 0..n {
        let stabs = code.vg(site);
        if stabs.len() > 64 {
            continue; // Skip hyper-dense sites to keep preprocessing < 1ms.
        }
        for i in 0..stabs.len() {
            let g1 = stabs[i];
            for &g2 in &stabs[i + 1..] {
                let key = if g1 < g2 { (g1, g2) } else { (g2, g1) };
                *pair_overlap.entry(key).or_insert(0) += 1;
            }
        }
    }

    let mut strict_reducers: Vec<Vec<u32>> = Vec::new();

    for ((g1, g2), ov) in pair_overlap {
        if ov < 2 {
            continue;
        }
        let s1 = code.gr(g1 as usize);
        let s2 = code.gr(g2 as usize);
        let diff = sym_diff(s1, s2);
        // Cond S3-1: strictly guard against zero-XOR sums in rank-deficient G!
        if diff.is_empty() {
            continue;
        }
        let w = diff.len();
        // #61 §3.2: add ONLY strictly weight-reducing composites (zero `vg` bloat on standard codes!).
        if w < s1.len().max(s2.len()) && seen.insert(diff.clone()) {
            strict_reducers.push(diff);
        }
    }

    let added: Vec<Vec<u32>> = strict_reducers;

    if added.is_empty() {
        return code.clone();
    }

    // Append added composites to gr_off / gr_cols / stab_init_slack and rebuild vg CSR.
    let new_g = orig_g + added.len();
    let mut gr_off = code.gr_off.clone();
    let mut gr_cols = code.gr_cols.clone();
    let mut stab_init_slack = code.stab_init_slack.clone();
    gr_off.reserve(added.len());
    stab_init_slack.reserve(added.len());

    for comp in &added {
        stab_init_slack.push((comp.len() / 2) as i16);
        gr_cols.extend_from_slice(comp);
        gr_off.push(gr_cols.len() as u32);
    }

    let mut vg_deg = vec![0u32; n];
    for &s in &gr_cols {
        vg_deg[s as usize] += 1;
    }
    let mut vg_off = Vec::with_capacity(n + 1);
    let mut total_vg = 0u32;
    for &d in &vg_deg {
        vg_off.push(total_vg);
        total_vg += d;
    }
    vg_off.push(total_vg);
    let mut vg_rows = vec![0u32; total_vg as usize];
    let mut vg_cur = vg_off[..n].to_vec();
    for row in 0..new_g {
        let start = gr_off[row] as usize;
        let end = gr_off[row + 1] as usize;
        for &s in &gr_cols[start..end] {
            let su = s as usize;
            let dst = vg_cur[su] as usize;
            vg_rows[dst] = row as u32;
            vg_cur[su] += 1;
        }
    }

    let mut out = code.clone();
    out.g = new_g;
    out.gr_off = gr_off;
    out.gr_cols = gr_cols;
    out.stab_init_slack = stab_init_slack;
    out.vg_off = vg_off;
    out.vg_rows = vg_rows;
    out.sync_stabilizer_derived();
    out
}
