#![forbid(unsafe_code)]
//! Wave 11 — Zero-Alloc `C19-BF-DSIMPLEX` Turbo (`G0`–`G7` + `G9b`, `#241`–`#246`).
//!
//! Architecture & Soundness Invariants:
//! - `#![forbid(unsafe_code)]`, zero new Cargo dependencies, zero `.mul_add()`, zero `RandomState`
//!   in solver hot paths, zero serialized `code_prep.bin` bytes, and ZERO steady-state heap
//!   allocations inside `solve_node_arena` (`G0`: flat CSR active/candidate/external arenas).
//! - Solves the box-constrained LP relaxation over active live columns `F`:
//!     `min sum_{j in F} x_j   s.t.  A x >= b,  0 <= x_j <= 1`
//!   using Koberstein 1-pass Bound-Flipping Ratio Test (BFRT) dual simplex (`BOX_MAX_ROWS = 224`)
//!   with fixed-stride `224` `inv_b`, 1-pass min-`theta` fast path, `k + 1 < bfrt_cands.len()`
//!   guard, incremental `O(m)` `x_b`/`y` + `O(nnz(alpha))` `rc` updates, 32-pivot sign/primal
//!   hygiene refresh, 8-pivot early exact-`i128` prune (`SimplexStatus::CertifiedPrune`), and
//!   in-place exact `O(m^2)` basic-slack row compaction (`BOX_AGE_THRESH = 176`).
//! - Cut families:
//!   1. `FullParity` odd-set cuts (`sum_{S\F} x_j - sum_F x_j >= 1 - |F|`) on all `H_X` rows.
//!   2. Round-robin `Bank2Row` (`<= 2048` distinct 2-row XOR checks, 100% row coverage) + on-the-fly
//!      active fractional 2-row XOR on top-24 `H_X` rows (`G6`).
//!   3. Top-40 `col_bloom` box-repaired `{0, 1/2}-CG` cuts (overlapping pairs + mixed triples
//!      `(upper, p1, p2)` + 3-parity odd-cycle triples `(p1, p2, p3)` + certified empty-cut
//!      infeasibility prune) in exact checked `i64` arithmetic (`#242` Guard #3), propagating
//!      `is_hom` whenever any parent cut is homology-dependent (`G2`).
//!   4. Dynamically separated active `CleanStrip` cuts via zero-alloc `ExternalHomCutArena`
//!      (`G9b`: never evicted by `seed_cap = 96`, always tagged `is_hom = true`).
//!   5. Strictly-guarded (`#175` #4c + `#242` #2) residual Z-Stabilizer Weight-Half Caps
//!      (`StabCapBank`, mined from `0..code.g` `code.gr(row)` with verified `H_X * z == 0`,
//!      `4 <= |z| <= 12`, `anchor_site not in z`, always tagged `is_hom = true`, `G4`).
//! - Independent exact `i128` certificate verifier (`verify_box_dual_csr_exact_i128` /
//!   `verify_box_dual_exact_i128`, `Q = 1024`) + 4-rung geometric Farkas ladder + immediate
//!   zero-alloc `rc_forced` scratch refutation cascade (`#175` #4a/#4b).

use crate::csr::CsrCode;

/// Exact dual multiplier scaling factor (`Q = 1024`).
pub const BOX_Q_SCALE: i64 = 1024;
/// Maximum active rows in the dual-simplex basis (`inv_b` is `224 x 224` f64 = 392 KiB).
pub const BOX_MAX_ROWS: usize = 224;
/// Row-compaction trigger threshold for non-binding basic slacks.
pub const BOX_AGE_THRESH: usize = 176;
/// Maximum allowed integer dual multiplier per cut in exact `i128` verification.
pub const BOX_MAX_Y_INT: i64 = 1 << 24;
/// Maximum absolute coefficient allowed in `{0, 1/2}-CG` cuts.
pub const BOX_CG_MAX_HALF_COEFF: i64 = 1024;
/// Maximum absolute RHS allowed in `{0, 1/2}-CG` cuts.
const BOX_CG_MAX_HALF_RHS: i64 = 1_000_000;
/// Maximum distinct 2-row XOR cuts mined into `Bank2Row` (`G6` round-robin coverage).
pub const BANK2ROW_MAX_CUTS: usize = 2048;
/// Maximum low-weight verified Z-stabilizers retained in `StabCapBank` (`G4`).
pub const STAB_CAP_MAX_CUTS: usize = 4096;

const BOX_PIVOT_EPS: f64 = 1e-8;
const BOX_PRIMAL_FEAS_TOL: f64 = 1e-7;
const BOX_DUAL_TOL: f64 = 1e-9;
const BOX_CUT_VIOL_EPS: f64 = 0.01;
const BOX_DEFAULT_SEED_CAP: usize = 96;

// ---------------------------------------------------------------------------
// Exact Integer & Hashing Helpers (Zero `RandomState`, Zero `.mul_add()`)
// ---------------------------------------------------------------------------

/// Exact ceiling division by 2 for ALL `i64` values (positive, zero, negative, `MIN`, `MAX`).
#[inline]
pub fn ceil_div2_i64(v: i64) -> i64 {
    let q = v / 2;
    let r = v % 2;
    if r > 0 {
        q + 1
    } else {
        q
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic FNV-1a hash of a canonical sparse cut `(rhs, cols, coeffs)`.
#[inline]
pub fn hash_sparse_cut(cols: &[u32], coeffs: &[i64], rhs: i64) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    h ^= rhs as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01B3);
    for (&col, &coef) in cols.iter().zip(coeffs.iter()) {
        h ^= u64::from(col);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        h ^= coef as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Deterministic FNV-1a hash of a flat-CSR sparse cut `(rhs, cols: &[u16], coeffs: &[i16])`.
#[inline]
fn hash_csr_cut(cols: &[u16], coeffs: &[i16], rhs: i32) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    h ^= (rhs as i64) as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01B3);
    for (&col, &coef) in cols.iter().zip(coeffs.iter()) {
        h ^= u64::from(col);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        h ^= (coef as i64) as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Deterministic FNV-1a hash of a sorted `u32` support slice.
#[inline]
fn hash_u32_slice(cols: &[u32]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    h ^= cols.len() as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01B3);
    for &c in cols {
        h ^= u64::from(c);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn bit_is_set(words: &[u64], bit: usize) -> bool {
    let w = bit >> 6;
    w < words.len() && ((words[w] >> (bit & 63)) & 1) != 0
}

/// Sparse linear inequality `sum_k coeffs[k] * x_{cols[k]} >= rhs` over local columns `0..n_cols`.
/// Retained for standalone API compatibility & tests (`verify_box_dual_exact_i128`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseCut {
    /// Strictly ascending local column indices in `0..n_cols`.
    pub cols: Vec<u32>,
    /// Non-zero integer coefficients aligned with `cols`.
    pub coeffs: Vec<i64>,
    /// Integer right-hand side.
    pub rhs: i64,
    /// Deterministic FNV-1a hash of `(rhs, cols, coeffs)`.
    pub hash: u64,
    /// True iff this cut (or any CG parent) depends on a homology/CleanStrip/StabCap constraint.
    pub is_hom: bool,
}

impl SparseCut {
    /// Construct a canonical `SparseCut`, verifying strictly ascending columns and non-zero coeffs.
    pub fn new(cols: Vec<u32>, coeffs: Vec<i64>, rhs: i64, is_hom: bool) -> Option<Self> {
        if cols.len() != coeffs.len() {
            return None;
        }
        let mut prev: Option<u32> = None;
        for (&c, &a) in cols.iter().zip(coeffs.iter()) {
            if a == 0 {
                return None;
            }
            if let Some(p) = prev {
                if c <= p {
                    return None;
                }
            }
            prev = Some(c);
        }
        let hash = hash_sparse_cut(&cols, &coeffs, rhs);
        Some(Self {
            cols,
            coeffs,
            rhs,
            hash,
            is_hom,
        })
    }
}

/// Optional external homology/CleanStrip cut (`sum_{v in global_cols} x_v >= rhs`) passed by caller.
#[derive(Clone, Debug)]
pub struct ExternalHomCut {
    /// Sorted unique physical qubit indices `0..code.n`.
    pub global_cols: Vec<u32>,
    /// Required lower bound (`>= 1`).
    pub rhs: i64,
}

/// Wave-11 `G0` zero-allocation flat CSR arena for external homology/CleanStrip cuts.
/// `cut i` spans `cols[off[i]..off[i+1]]` with lower bound `rhs[i]`.
#[derive(Clone, Debug, Default)]
pub struct ExternalHomCutArena {
    pub cols: Vec<u32>,
    pub off: Vec<u32>,
    pub rhs: Vec<i64>,
}

impl ExternalHomCutArena {
    #[inline]
    pub fn clear(&mut self) {
        self.cols.clear();
        self.off.clear();
        self.rhs.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rhs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rhs.is_empty()
    }

    #[inline]
    pub fn push_cut(&mut self, global_cols: &[u32], rhs: i64) {
        if self.off.is_empty() {
            self.off.push(0);
        }
        self.cols.extend_from_slice(global_cols);
        self.off.push(self.cols.len() as u32);
        self.rhs.push(rhs);
    }

    #[inline]
    pub fn cut_cols(&self, idx: usize) -> &[u32] {
        let s = self.off[idx] as usize;
        let e = self.off[idx + 1] as usize;
        &self.cols[s..e]
    }
}

/// Flat CSR metadata for one active cut inside `BoxDualScratch` (`G0`, zero per-cut heap allocs).
#[derive(Clone, Copy, Debug, Default)]
pub struct CutMeta {
    pub off: u32,
    pub len: u16,
    pub rhs: i32,
    pub hash: u64,
    pub is_hom: bool,
    pub pinned: bool,
    pub age: u8,
}

/// Flat CSR metadata for one candidate cut inside `BoxDualScratch` (`G0`).
#[derive(Clone, Copy, Debug, Default)]
struct CandMeta {
    viol: f64,
    off: u32,
    len: u16,
    rhs: i32,
    hash: u64,
    is_hom: bool,
    pinned: bool,
}

// ---------------------------------------------------------------------------
// Independent Exact `i128` Dual Certificate Verifiers (`#175` Guard #4a)
// ---------------------------------------------------------------------------

/// Result of exact `i128` verification for a non-negative integer dual vector `y_int`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedBoxDual {
    /// Certified scaled lower bound `d_q` (`q_scale * sum x_j >= d_q` for all `x in {0,1}^n` with `A x >= b`).
    pub lb_q: i128,
    /// True iff at least one cut with `y_int[i] > 0` has `is_hom == true`.
    pub used_hom_cuts: bool,
}

/// Independently verify a non-negative integer dual certificate `y_int` against `cuts` over unit-weight
/// binary variables `x in {0, 1}^{n_cols}` in checked `i128` arithmetic (`#175` #4a).
pub fn verify_box_dual_exact_i128(
    n_cols: usize,
    cuts: &[SparseCut],
    y_int: &[i64],
    q_scale: i64,
    s_buf: &mut Vec<i128>,
    rc_out: &mut Vec<i128>,
) -> Option<VerifiedBoxDual> {
    if q_scale <= 0 || y_int.len() != cuts.len() {
        return None;
    }
    s_buf.clear();
    if s_buf.capacity() < n_cols {
        s_buf.try_reserve_exact(n_cols - s_buf.capacity()).ok()?;
    }
    s_buf.resize(n_cols, 0i128);

    let mut rhs_sum: i128 = 0;
    let mut used_hom_cuts = false;

    for (cut, &yi) in cuts.iter().zip(y_int.iter()) {
        if !(0..=BOX_MAX_Y_INT).contains(&yi) {
            return None;
        }
        if cut.cols.len() != cut.coeffs.len() {
            return None;
        }
        let mut prev_col: Option<u32> = None;
        for (&col, &coef) in cut.cols.iter().zip(cut.coeffs.iter()) {
            if coef == 0 || (col as usize) >= n_cols {
                return None;
            }
            if let Some(prev) = prev_col {
                if col <= prev {
                    return None;
                }
            }
            prev_col = Some(col);
        }
        if yi == 0 {
            continue;
        }
        if cut.is_hom {
            used_hom_cuts = true;
        }
        let y128 = i128::from(yi);
        let term_rhs = y128.checked_mul(i128::from(cut.rhs))?;
        rhs_sum = rhs_sum.checked_add(term_rhs)?;
        for (&col, &coef) in cut.cols.iter().zip(cut.coeffs.iter()) {
            let add = y128.checked_mul(i128::from(coef))?;
            let slot = &mut s_buf[col as usize];
            *slot = slot.checked_add(add)?;
        }
    }

    rc_out.clear();
    if rc_out.capacity() < n_cols {
        rc_out.try_reserve_exact(n_cols - rc_out.capacity()).ok()?;
    }
    let q128 = i128::from(q_scale);
    let mut u_sum: i128 = 0;
    for &sj in s_buf.iter() {
        let rj = q128.checked_sub(sj)?;
        if rj < 0 {
            let uj = rj.checked_neg()?;
            u_sum = u_sum.checked_add(uj)?;
        }
        rc_out.push(rj);
    }
    let lb_q = rhs_sum.checked_sub(u_sum)?;
    Some(VerifiedBoxDual {
        lb_q,
        used_hom_cuts,
    })
}

/// Zero-allocation exact `i128` verifier operating directly on the flat-CSR active cuts arena
/// (`#175` #4a: strictly validates ascending unique in-range columns and non-zero coeffs on EVERY cut).
pub fn verify_box_dual_csr_exact_i128(
    n_cols: usize,
    act_meta: &[CutMeta],
    act_cols: &[u16],
    act_coeffs: &[i16],
    y_int: &[i64],
    q_scale: i64,
    s_buf: &mut Vec<i128>,
    rc_out: &mut Vec<i128>,
) -> Option<VerifiedBoxDual> {
    if q_scale <= 0 || y_int.len() != act_meta.len() || act_cols.len() != act_coeffs.len() {
        return None;
    }
    s_buf.clear();
    if s_buf.capacity() < n_cols {
        s_buf.try_reserve_exact(n_cols - s_buf.capacity()).ok()?;
    }
    s_buf.resize(n_cols, 0i128);

    let mut rhs_sum: i128 = 0;
    let mut used_hom_cuts = false;

    for (meta, &yi) in act_meta.iter().zip(y_int.iter()) {
        if !(0..=BOX_MAX_Y_INT).contains(&yi) {
            return None;
        }
        let off = meta.off as usize;
        let len = usize::from(meta.len);
        let end = off.checked_add(len)?;
        if end > act_cols.len() {
            return None;
        }
        let cols = &act_cols[off..end];
        let coeffs = &act_coeffs[off..end];

        let mut prev_col: Option<u16> = None;
        for (&col, &coef) in cols.iter().zip(coeffs.iter()) {
            if coef == 0 || usize::from(col) >= n_cols {
                return None;
            }
            if let Some(prev) = prev_col {
                if col <= prev {
                    return None;
                }
            }
            prev_col = Some(col);
        }
        if yi == 0 {
            continue;
        }
        if meta.is_hom {
            used_hom_cuts = true;
        }
        let y128 = i128::from(yi);
        let term_rhs = y128.checked_mul(i128::from(meta.rhs))?;
        rhs_sum = rhs_sum.checked_add(term_rhs)?;
        for (&col, &coef) in cols.iter().zip(coeffs.iter()) {
            let add = y128.checked_mul(i128::from(coef))?;
            let slot = &mut s_buf[usize::from(col)];
            *slot = slot.checked_add(add)?;
        }
    }

    rc_out.clear();
    if rc_out.capacity() < n_cols {
        rc_out.try_reserve_exact(n_cols - rc_out.capacity()).ok()?;
    }
    let q128 = i128::from(q_scale);
    let mut u_sum: i128 = 0;
    for &sj in s_buf.iter() {
        let rj = q128.checked_sub(sj)?;
        if rj < 0 {
            let uj = rj.checked_neg()?;
            u_sum = u_sum.checked_add(uj)?;
        }
        rc_out.push(rj);
    }
    let lb_q = rhs_sum.checked_sub(u_sum)?;
    Some(VerifiedBoxDual {
        lb_q,
        used_hom_cuts,
    })
}

// ---------------------------------------------------------------------------
// Round-Robin Sparse 2-Row XOR Bank (`Bank2Row`, `G6`) & Verified Z-Stabilizer Caps (`G4`)
// ---------------------------------------------------------------------------

/// A verified 2-row GF(2) XOR combination `h = H_{r1} XOR H_{r2}`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Bank2RowEntry {
    pub r1: u32,
    pub r2: u32,
    /// Strictly ascending physical qubit indices of `H_{r1} XOR H_{r2}`.
    pub cols: Vec<u32>,
}

/// Compute the `S2` coordinate rank `pi(j)` matching `protocols::s2::s2_rank` (`s2.rs:19-27`).
#[inline]
fn s2_rank(site: usize, n: usize, anchor_site: usize) -> usize {
    if anchor_site == 0 {
        site
    } else if site >= anchor_site {
        site - anchor_site
    } else {
        site + (n - anchor_site)
    }
}

/// Verified low-weight Z-stabilizer cap bank (`G4`, `#242` Guard #2, Wave-12 post-`S2` fix `#267`/`#268`/`#270` #3):
/// Every entry `z` originates from `0..code.g` (`code.gr(row)`), is verified in `rowspace(H_Z)` via
/// `!code.stab_basis.is_nontrivial_words`, excludes `code.anchor_site`, and supports BOTH intact
/// (`H_X * z == 0`, `drop_site == u32::MAX`) and `S2`-reduced even stabilizers (`H_X * (z U {q_drop}) == 0`,
/// `s2_rank(q_drop) < min s2_rank(z)`). Stored in flat CSR for zero pointer-chasing.
#[derive(Clone, Debug, Default)]
pub struct StabCapBank {
    pub off: Vec<u32>,
    pub cols: Vec<u32>,
    pub half_cap: Vec<u8>,
    /// `u32::MAX` for intact stabilizers (`H_X * z == 0`), or verified dropped `q_min < code.n`
    /// for post-`S2` even stabilizers (checked against `effective_domain_f` at runtime!).
    pub drop_site: Vec<u32>,
}

impl StabCapBank {
    #[inline]
    pub fn len(&self) -> usize {
        self.half_cap.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.half_cap.is_empty()
    }

    #[inline]
    pub fn stab_cols(&self, idx: usize) -> &[u32] {
        let s = self.off[idx] as usize;
        let e = self.off[idx + 1] as usize;
        &self.cols[s..e]
    }

    /// Collect and independently verify intact & post-`S2` low-weight Z-stabilizers strictly from
    /// `0..code.g` (`code.gr(row)`, NEVER dense echelon `code.stab_basis`, `#242` #2 / `#268` #1 / `#270` #3).
    pub fn mine_from_csr(code: &CsrCode, max_cuts: usize) -> Self {
        let cap = max_cuts.min(STAB_CAP_MAX_CUTS);
        if cap == 0 || code.g == 0 || code.n == 0 || code.stab_basis.n() != code.n {
            return Self::default();
        }
        let anchor_u32 = u32::try_from(code.anchor_site).unwrap_or(u32::MAX);

        // Pre-index sorted deduplicated `H_X` columns `(hash, len, q)` in a flat Vec (zero RandomState!).
        let mut col_idx: Vec<(u64, usize, u32)> = Vec::with_capacity(code.n);
        let mut vc_buf: Vec<u32> = Vec::with_capacity(16);
        for q in 0..code.n {
            vc_buf.clear();
            for &r_u32 in code.vc(q) {
                if (r_u32 as usize) < code.m {
                    vc_buf.push(r_u32);
                }
            }
            vc_buf.sort_unstable();
            vc_buf.dedup();
            if !vc_buf.is_empty() {
                col_idx.push((hash_u32_slice(&vc_buf), vc_buf.len(), q as u32));
            }
        }
        col_idx.sort_unstable();

        let nw = code.n.div_ceil(64);
        let mut z_full_bits = vec![0u64; nw];
        let mut raw_stabs: Vec<(Vec<u32>, u32, u8)> = Vec::new();
        let mut row_parity = vec![0u8; code.m];
        let mut touched_rows: Vec<usize> = Vec::with_capacity(64);
        let mut syn_r: Vec<u32> = Vec::with_capacity(32);
        let mut z_buf: Vec<u32> = Vec::with_capacity(16);

        for row_idx in 0..code.g {
            let gr = code.gr(row_idx);
            if gr.len() < 3 || gr.len() > 24 {
                continue;
            }
            z_buf.clear();
            let mut valid = true;
            for &q_u32 in gr {
                let q = q_u32 as usize;
                if q >= code.n {
                    valid = false;
                    break;
                }
                z_buf.push(q_u32);
            }
            if !valid {
                continue;
            }
            z_buf.sort_unstable();
            z_buf.dedup();
            if z_buf.len() < 3 || z_buf.len() > 12 {
                continue;
            }
            // `#242` Guard #2: strictly forbid stabilizers containing `code.anchor_site`!
            if z_buf.binary_search(&anchor_u32).is_ok() {
                continue;
            }
            // Read authoritative cap from `code.stab_init_slack[row_idx]`.
            let cap_i16 = code.stab_init_slack.get(row_idx).copied().unwrap_or(0);
            if cap_i16 < 1 || cap_i16 > 6 || (cap_i16 as usize) > z_buf.len() / 2 {
                continue;
            }

            // Compute sorted odd-parity residual syndrome `syn_r = H_X * z_buf`.
            touched_rows.clear();
            for &q_u32 in &z_buf {
                for &r_u32 in code.vc(q_u32 as usize) {
                    let r = r_u32 as usize;
                    if r < code.m {
                        if row_parity[r] == 0 {
                            touched_rows.push(r);
                        }
                        row_parity[r] ^= 1;
                    }
                }
            }
            syn_r.clear();
            for &r in &touched_rows {
                if row_parity[r] != 0 {
                    syn_r.push(r as u32);
                }
                row_parity[r] = 0;
            }
            syn_r.sort_unstable();

            if syn_r.is_empty() {
                // Case A: Intact pre-`S2` or odd-weight stabilizer (`H_X * z == 0`).
                // `#270` Guard #3: strictly require `|z| >= 4` and `cap_i16 == |z| / 2`.
                if z_buf.len() < 4 || (cap_i16 as usize) != z_buf.len() / 2 {
                    continue;
                }
                for &v in &z_buf {
                    z_full_bits[(v as usize) >> 6] |= 1u64 << ((v as usize) & 63);
                }
                let in_rowspace = !code.stab_basis.is_nontrivial_words(&z_full_bits);
                for &v in &z_buf {
                    z_full_bits[(v as usize) >> 6] = 0;
                }
                if in_rowspace {
                    raw_stabs.push((z_buf.clone(), u32::MAX, cap_i16 as u8));
                }
            } else {
                // Case B: Post-`S2` even-weight stabilizer missing `q_min` (`|z| + 1` even, `cap == (|z|+1)/2 - 1`).
                let full_wt = z_buf.len() + 1;
                if (full_wt & 1) != 0 || (cap_i16 as usize) != full_wt / 2 - 1 {
                    continue;
                }
                let mut min_z_rank = usize::MAX;
                for &v in &z_buf {
                    let rk = s2_rank(v as usize, code.n, code.anchor_site);
                    if rk < min_z_rank {
                        min_z_rank = rk;
                    }
                }
                let h_syn = hash_u32_slice(&syn_r);
                let syn_len = syn_r.len();
                // `#270` Guard #3: `partition_point` scans the FULL equal-`(hash, len)` range!
                let start = col_idx.partition_point(|&(h, len, _)| (h, len) < (h_syn, syn_len));
                let mut idx = start;
                while idx < col_idx.len() && col_idx[idx].0 == h_syn && col_idx[idx].1 == syn_len {
                    let q_drop = col_idx[idx].2;
                    idx += 1;
                    // Guard 1: `q_drop != anchor_site` and `q_drop not in z_buf`.
                    if q_drop == anchor_u32 || z_buf.binary_search(&q_drop).is_ok() {
                        continue;
                    }
                    // Guard 2: `s2_rank(q_drop) < min_{v in z_buf} s2_rank(v)`.
                    if s2_rank(q_drop as usize, code.n, code.anchor_site) >= min_z_rank {
                        continue;
                    }
                    // Exact `vc_sorted(q_drop) == syn_r` check.
                    vc_buf.clear();
                    for &r_u32 in code.vc(q_drop as usize) {
                        if (r_u32 as usize) < code.m {
                            vc_buf.push(r_u32);
                        }
                    }
                    vc_buf.sort_unstable();
                    vc_buf.dedup();
                    if vc_buf != syn_r {
                        continue;
                    }
                    // Guard 3 (`#268` Guard #1): MANDATORY `!code.stab_basis.is_nontrivial_words(z U {q_drop})`!
                    for &v in &z_buf {
                        z_full_bits[(v as usize) >> 6] |= 1u64 << ((v as usize) & 63);
                    }
                    z_full_bits[(q_drop as usize) >> 6] |= 1u64 << ((q_drop as usize) & 63);
                    let in_rowspace = !code.stab_basis.is_nontrivial_words(&z_full_bits);
                    // Guard 4: sparse clear `z_full_bits`.
                    for &v in &z_buf {
                        z_full_bits[(v as usize) >> 6] = 0;
                    }
                    z_full_bits[(q_drop as usize) >> 6] = 0;
                    if in_rowspace {
                        raw_stabs.push((z_buf.clone(), q_drop, cap_i16 as u8));
                        break;
                    }
                }
            }
        }

        // Deterministic total order & dedup by `(z.len(), z, drop_site, cap)` (`#270` Guard #3).
        raw_stabs.sort_unstable_by(|a, b| {
            a.0.len()
                .cmp(&b.0.len())
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        raw_stabs.dedup();
        if raw_stabs.len() > cap {
            raw_stabs.truncate(cap);
        }

        let mut off = Vec::with_capacity(raw_stabs.len() + 1);
        let total_cols: usize = raw_stabs.iter().map(|v| v.0.len()).sum();
        let mut cols = Vec::with_capacity(total_cols);
        let mut half_cap = Vec::with_capacity(raw_stabs.len());
        let mut drop_site = Vec::with_capacity(raw_stabs.len());
        off.push(0);
        for (z, dq, hc) in raw_stabs {
            half_cap.push(hc);
            drop_site.push(dq);
            cols.extend_from_slice(&z);
            off.push(cols.len() as u32);
        }
        Self {
            off,
            cols,
            half_cap,
            drop_site,
        }
    }
}

/// Code-level immutable 2-row XOR parity bank (`<= 2048` round-robin rows, `G6`) +
/// verified Z-stabilizer weight-half cap bank (`G4`), mined once per `CsrCode`.
#[derive(Clone, Debug, Default)]
pub struct Bank2Row {
    pub entries: Vec<Bank2RowEntry>,
    pub stab_caps: StabCapBank,
}

impl Bank2Row {
    /// Mine up to `max_cuts` distinct 2-row XOR sums `H_{r1} XOR H_{r2}` (`r1 < r2`) using
    /// round-robin row coverage across ALL `r in 0..code.m` (`G6`), plus verified `StabCapBank` (`G4`).
    pub fn mine_2row_xor(code: &CsrCode, max_cuts: usize) -> Self {
        let stab_caps = StabCapBank::mine_from_csr(code, STAB_CAP_MAX_CUTS);
        let cap = max_cuts.min(BANK2ROW_MAX_CUTS);
        if cap == 0 || code.m < 2 || code.n == 0 {
            return Self {
                entries: Vec::new(),
                stab_caps,
            };
        }
        let max_row_wt = (0..code.m).map(|r| code.hr(r).len()).max().unwrap_or(0);
        if max_row_wt == 0 {
            return Self {
                entries: Vec::new(),
                stab_caps,
            };
        }

        // Collect `(r1, r2)` pair share counts deterministically via column adjacency.
        let mut raw_pairs: Vec<(u32, u32)> = Vec::new();
        let max_raw_pairs: usize = 500_000;
        'outer: for v in 0..code.n {
            let vc = code.vc(v);
            if vc.len() < 2 || vc.len() > 32 {
                continue;
            }
            for i in 0..vc.len() {
                let a = vc[i];
                for &b in &vc[i + 1..] {
                    let pair = if a < b { (a, b) } else { (b, a) };
                    raw_pairs.push(pair);
                    if raw_pairs.len() >= max_raw_pairs {
                        break 'outer;
                    }
                }
            }
        }
        raw_pairs.sort_unstable();

        // Group candidates per `r1` for uniform round-robin coverage across ALL `0..code.m` (`G6`)!
        let mut by_r1_sh2: Vec<Vec<(usize, u32)>> = vec![Vec::new(); code.m];
        let mut by_r1_sh1: Vec<Vec<(usize, u32)>> = vec![Vec::new(); code.m];
        let mut idx = 0usize;
        while idx < raw_pairs.len() {
            let (r1, r2) = raw_pairs[idx];
            let mut end = idx + 1;
            while end < raw_pairs.len() && raw_pairs[end] == (r1, r2) {
                end += 1;
            }
            let sh = end - idx;
            let w1 = code.hr(r1 as usize).len();
            let w2 = code.hr(r2 as usize).len();
            let xor_wt = (w1 + w2).saturating_sub(2 * sh);
            if xor_wt >= 2 && xor_wt <= 2 * max_row_wt {
                if sh >= 2 {
                    by_r1_sh2[r1 as usize].push((xor_wt, r2));
                } else if sh == 1 && xor_wt <= 2 * max_row_wt.saturating_sub(1) {
                    by_r1_sh1[r1 as usize].push((xor_wt, r2));
                }
            }
            idx = end;
        }
        for bucket in &mut by_r1_sh2 {
            bucket.sort_unstable();
        }
        for bucket in &mut by_r1_sh1 {
            bucket.sort_unstable();
        }

        // Pre-hash single `H_X` rows so we don't duplicate an existing single check row.
        let mut seen_hashes: Vec<(u64, Vec<u32>)> = Vec::with_capacity(code.m);
        let mut tmp = Vec::with_capacity(max_row_wt * 2);
        for r in 0..code.m {
            tmp.clear();
            tmp.extend_from_slice(code.hr(r));
            tmp.sort_unstable();
            tmp.dedup();
            let h = hash_u32_slice(&tmp);
            seen_hashes.push((h, tmp.clone()));
        }
        seen_hashes.sort_unstable_by_key(|x| x.0);

        let mut entries = Vec::with_capacity(cap);
        let mut entry_hashes: Vec<(u64, usize)> = Vec::with_capacity(cap);
        let mut a_buf: Vec<u32> = Vec::with_capacity(max_row_wt);
        let mut b_buf: Vec<u32> = Vec::with_capacity(max_row_wt);

        let mut try_add = |r1: u32, r2: u32, entries: &mut Vec<Bank2RowEntry>| -> bool {
            if entries.len() >= cap {
                return false;
            }
            a_buf.clear();
            a_buf.extend_from_slice(code.hr(r1 as usize));
            a_buf.sort_unstable();
            a_buf.dedup();
            b_buf.clear();
            b_buf.extend_from_slice(code.hr(r2 as usize));
            b_buf.sort_unstable();
            b_buf.dedup();

            // Exact symmetric difference `a XOR b`, strictly ascending.
            let mut cols = Vec::with_capacity(a_buf.len() + b_buf.len());
            let (mut i, mut j) = (0usize, 0usize);
            while i < a_buf.len() && j < b_buf.len() {
                if a_buf[i] < b_buf[j] {
                    cols.push(a_buf[i]);
                    i += 1;
                } else if b_buf[j] < a_buf[i] {
                    cols.push(b_buf[j]);
                    j += 1;
                } else {
                    i += 1;
                    j += 1;
                }
            }
            cols.extend_from_slice(&a_buf[i..]);
            cols.extend_from_slice(&b_buf[j..]);

            if cols.len() < 2 {
                return false;
            }
            let h = hash_u32_slice(&cols);
            let pos = seen_hashes.partition_point(|x| x.0 < h);
            let mut k = pos;
            while k < seen_hashes.len() && seen_hashes[k].0 == h {
                if seen_hashes[k].1 == cols {
                    return false;
                }
                k += 1;
            }
            for &(eh, eidx) in &entry_hashes {
                if eh == h && entries[eidx].cols == cols {
                    return false;
                }
            }
            let eidx = entries.len();
            entry_hashes.push((h, eidx));
            entries.push(Bank2RowEntry { r1, r2, cols });
            true
        };

        // Round-robin waves over `by_r1_sh2` (100% row coverage!), then `by_r1_sh1` if still `< cap`.
        for buckets in [&by_r1_sh2, &by_r1_sh1] {
            if entries.len() >= cap {
                break;
            }
            let mut cursor = vec![0usize; code.m];
            loop {
                let mut progressed = false;
                for r1 in 0..code.m {
                    if entries.len() >= cap {
                        break;
                    }
                    let b = &buckets[r1];
                    while cursor[r1] < b.len() {
                        let (_, r2) = b[cursor[r1]];
                        cursor[r1] += 1;
                        if try_add(r1 as u32, r2, &mut entries) {
                            progressed = true;
                            break;
                        }
                    }
                }
                if !progressed || entries.len() >= cap {
                    break;
                }
            }
        }

        Self { entries, stab_caps }
    }
}

// ---------------------------------------------------------------------------
// Parameters & Outcomes
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct BoxDualParams {
    pub max_rounds: usize,
    pub max_pivots_per_round: usize,
    pub max_total_pivots: usize,
    pub max_cuts_per_round: usize,
    pub seed_cap: usize,
    /// `G9b`-safe `G12-BAIL` early bailout threshold (`i128::MAX` disables bailout).
    /// Bails at Round 0 if `ext_hom_arena.is_empty()`, or Round 1 if `!ext_hom_arena.is_empty()`.
    pub bailout_gap_q: i128,
}

impl Default for BoxDualParams {
    fn default() -> Self {
        Self {
            max_rounds: 6,
            max_pivots_per_round: 160,
            max_total_pivots: 768,
            max_cuts_per_round: 40,
            seed_cap: BOX_DEFAULT_SEED_CAP,
            bailout_gap_q: 3 * i128::from(BOX_Q_SCALE),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoxDualOutcome {
    /// Certified infeasible for weight `<= eff_b` (by exact `i128` dual, emptiness, CG empty-cut,
    /// violated residual `StabCap`, or `rc_forced` cascade).
    Pruned { used_hom_cuts: bool },
    /// Survived with exact `i128` lower bound `lb_q` (`Q = 1024`) and optional global locked sites
    /// stored in `scratch.rc_banned_glob` / `scratch.rc_forced_glob`.
    Survived {
        lb_q: i128,
        used_hom_cuts: bool,
        rc_banned_len: usize,
        rc_forced_len: usize,
    },
    /// Solver hit allocation or numerical guard; fail-closed continue with zero deductions.
    Aborted,
}

// ---------------------------------------------------------------------------
// Immediate `rc_forced` Scratch Refutation Cascade (`#174` §3.1 #4 + `#175` #4b)
// ---------------------------------------------------------------------------

#[inline]
fn mask_tail_words(words: &mut [u64], n_bits: usize) {
    let rem = n_bits & 63;
    if rem != 0 {
        if let Some(last) = words.last_mut() {
            *last &= (1u64 << rem) - 1;
        }
    }
}

#[inline]
fn has_any_bit_in_prefix(words: &[u64], n_bits: usize) -> bool {
    let n_words = n_bits.div_ceil(64);
    if n_words == 0 {
        return false;
    }
    let rem = n_bits & 63;
    for (i, &w) in words[..n_words].iter().enumerate() {
        let masked = if i + 1 == n_words && rem != 0 {
            w & ((1u64 << rem) - 1)
        } else {
            w
        };
        if masked != 0 {
            return true;
        }
    }
    false
}

/// Zero-allocation internal helper for `run_rc_forced_refutation_cascade`.
#[allow(clippy::too_many_arguments)]
fn run_rc_forced_refutation_cascade_zero_alloc(
    code: &CsrCode,
    live: &[u64],
    syndrome: &[u64],
    eff_b: usize,
    rc_banned_glob: &[u32],
    rc_forced_glob: &[u32],
    scratch_live: &mut Vec<u64>,
    scratch_syn: &mut Vec<u64>,
    forced_seen: &mut Vec<u64>,
) -> bool {
    if rc_forced_glob.is_empty() {
        return false;
    }
    let nw = code.n.div_ceil(64);
    let mw = code.m.div_ceil(64);
    if live.len() < nw || syndrome.len() < mw {
        return false;
    }

    scratch_live.clear();
    scratch_live.extend_from_slice(&live[..nw]);
    mask_tail_words(scratch_live, code.n);
    scratch_syn.clear();
    scratch_syn.extend_from_slice(&syndrome[..mw]);
    mask_tail_words(scratch_syn, code.m);

    // 1. Apply `x_j = 0` for all `rc_banned_glob`.
    for &q_u32 in rc_banned_glob {
        let q = q_u32 as usize;
        if q < code.n {
            scratch_live[q >> 6] &= !(1u64 << (q & 63));
        }
    }

    // 2. Apply `x_j = 1` for all unique sites in `rc_forced_glob` (deduping duplicates cleanly, `#200` #3b).
    forced_seen.clear();
    forced_seen.resize(nw, 0u64);
    let mut rem_b = eff_b;
    for &q_u32 in rc_forced_glob {
        let q = q_u32 as usize;
        if q >= code.n {
            return false;
        }
        let w = q >> 6;
        let bit = 1u64 << (q & 63);
        if (forced_seen[w] & bit) != 0 {
            continue;
        }
        if (scratch_live[w] & bit) == 0 {
            return true;
        }
        if rem_b == 0 {
            return true;
        }
        rem_b -= 1;
        forced_seen[w] |= bit;
        scratch_live[w] &= !bit;
        for &r_u32 in code.vc(q) {
            let r = r_u32 as usize;
            if r < code.m {
                scratch_syn[r >> 6] ^= 1u64 << (r & 63);
            }
        }
    }

    // 3. Iterated odd-check unit propagation (strictly terminates in <= rem_b + 1 passes).
    loop {
        let mut changed = false;
        for wi in 0..mw {
            let mut sw = scratch_syn[wi];
            let base = wi << 6;
            while sw != 0 {
                let tz = sw.trailing_zeros() as usize;
                sw &= sw - 1;
                let r = base + tz;
                if r >= code.m {
                    break;
                }
                if ((scratch_syn[r >> 6] >> (r & 63)) & 1) == 0 {
                    continue;
                }
                let mut live_cnt = 0usize;
                let mut only_site = 0usize;
                for &q_u32 in code.hr(r) {
                    let q = q_u32 as usize;
                    if q < code.n && ((scratch_live[q >> 6] >> (q & 63)) & 1) != 0 {
                        live_cnt += 1;
                        only_site = q;
                        if live_cnt >= 2 {
                            break;
                        }
                    }
                }
                if live_cnt == 0 {
                    return true;
                }
                if live_cnt == 1 {
                    if rem_b == 0 {
                        return true;
                    }
                    rem_b -= 1;
                    scratch_live[only_site >> 6] &= !(1u64 << (only_site & 63));
                    for &r2_u32 in code.vc(only_site) {
                        let r2 = r2_u32 as usize;
                        if r2 < code.m {
                            scratch_syn[r2 >> 6] ^= 1u64 << (r2 & 63);
                        }
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // 4. Final check: if `rem_b == 0`, prune ONLY when `scratch_syn != 0` (`#175` #4b!).
    if rem_b == 0 {
        return scratch_syn.iter().any(|&w| w != 0);
    }
    false
}

/// Test whether forcing `x_j = 1` for all `j in rc_forced_glob` and `x_j = 0` for all
/// `j in rc_banned_glob` triggers a contradiction via budget exhaustion or odd-check unit propagation
/// on a scratch copy of `(live, syndrome)`.
#[allow(clippy::too_many_arguments)]
pub fn run_rc_forced_refutation_cascade(
    code: &CsrCode,
    live: &[u64],
    syndrome: &[u64],
    eff_b: usize,
    rc_banned_glob: &[u32],
    rc_forced_glob: &[u32],
    scratch_live: &mut Vec<u64>,
    scratch_syn: &mut Vec<u64>,
) -> bool {
    let mut forced_seen = Vec::new();
    run_rc_forced_refutation_cascade_zero_alloc(
        code,
        live,
        syndrome,
        eff_b,
        rc_banned_glob,
        rc_forced_glob,
        scratch_live,
        scratch_syn,
        &mut forced_seen,
    )
}

// ---------------------------------------------------------------------------
// Reusable Worker-Local Zero-Alloc Dual-Simplex Scratch (`G0` + `G1`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SimplexStatus {
    OptimalOrCap,
    FarkasRay,
    CertifiedPrune { used_hom_cuts: bool },
}

#[derive(Default)]
pub struct BoxDualScratch {
    // Active column maps
    n_cols: usize,
    glob_to_loc: Vec<i32>,
    loc_to_glob: Vec<u32>,

    // Flat-CSR active cut arena (`m <= BOX_MAX_ROWS`, ZERO per-cut `Vec`s!)
    act_cols: Vec<u16>,
    act_coeffs: Vec<i16>,
    act_meta: Vec<CutMeta>,
    act_cols_tmp: Vec<u16>,
    act_coeffs_tmp: Vec<i16>,

    // Flat-CSR candidate cut arena (shared by Round-0 seeding and Sep 1/2/3!)
    cand_cols: Vec<u16>,
    cand_coeffs: Vec<i16>,
    cand_meta: Vec<CandMeta>,
    cand_order: Vec<usize>,
    ext_hom_order: Vec<(f64, usize)>,
    stab_cap_order: Vec<(f64, i32, usize)>,

    /// Basis variable IDs (`< n_cols` structural, `>= n_cols` slack `n_cols + row_idx`).
    basis: Vec<usize>,
    /// Non-basic status (`0` = basic, `1` = LB 0, `2` = UB 1 structural only).
    nb_state: Vec<u8>,
    /// Perturbed objective `c[0..n_cols]` (`1.0 + eps_j`).
    cost: Vec<f64>,
    /// Fixed-stride `BOX_MAX_ROWS` (`224`) row-major `inv_b` (`50,176` `f64` = 392 KiB, allocated ONCE).
    inv_b: Vec<f64>,

    // Dual & primal workspace
    y: Vec<f64>,
    rc: Vec<f64>,
    x_b: Vec<f64>,
    x_star: Vec<f64>,
    alpha: Vec<f64>,
    d_col: Vec<f64>,
    /// BFRT candidates `(theta, var, alpha_var)`.
    bfrt_cands: Vec<(f64, usize, f64)>,

    // Exact `i128` verification scratch
    y_int_buf: Vec<i64>,
    s_i128_buf: Vec<i128>,
    rc_i128_buf: Vec<i128>,
    rc_alt_i128: Vec<i128>,
    best_rc_i128: Vec<i128>,

    // Separation scratch (zero alloc in steady state!)
    sep_sites_u16: Vec<u16>,
    xor_a_u16: Vec<u16>,
    xor_b_u16: Vec<u16>,
    active_hx_rows: Vec<(f64, u64, usize)>,
    cg_epoch: u32,
    cg_mark: Vec<u32>,
    cg_is_upper: Vec<u8>,
    cg_acc: Vec<i64>,
    cg_touched: Vec<u16>,
    tight_scored: Vec<(f64, f64, usize)>,

    // Output locked global sites & cascade scratch
    pub rc_banned_glob: Vec<u32>,
    pub rc_forced_glob: Vec<u32>,
    cascade_live: Vec<u64>,
    cascade_syn: Vec<u64>,
    cascade_forced_seen: Vec<u64>,
    // Fallback arena for `solve_node(&[ExternalHomCut])` wrapper
    compat_ext_arena: ExternalHomCutArena,
}

impl BoxDualScratch {
    /// Zero-copy slice mapping local LP columns `0..n_cols` to global physical qubit IDs.
    #[inline]
    pub fn loc_to_glob(&self) -> &[u32] {
        &self.loc_to_glob[..self.n_cols.min(self.loc_to_glob.len())]
    }

    /// Zero-copy slice of exact `i128` reduced costs `r_q[0..n_cols]` from the winning verified dual.
    #[inline]
    pub fn best_rc_i128(&self) -> &[i128] {
        &self.best_rc_i128[..self.n_cols.min(self.best_rc_i128.len())]
    }

    /// Preallocate all internal buffers once for code dimensions `(n, m_hx)` so steady-state
    /// `solve_node_arena` calls perform ZERO heap allocations (`G0`).
    fn ensure_workspace(&mut self, n: usize, m_hx: usize) -> Result<(), ()> {
        let inv_sz = BOX_MAX_ROWS * BOX_MAX_ROWS;
        if self.inv_b.len() < inv_sz {
            self.inv_b
                .try_reserve_exact(inv_sz - self.inv_b.len())
                .map_err(|_| ())?;
            self.inv_b.resize(inv_sz, 0.0);
        }

        let max_cols = n.min(usize::from(u16::MAX));
        let max_tot = max_cols + BOX_MAX_ROWS;
        let nw = n.div_ceil(64);
        let mw = m_hx.div_ceil(64);

        macro_rules! reserve_cap {
            ($vec:expr, $need:expr) => {
                if $vec.capacity() < $need {
                    $vec.try_reserve_exact($need - $vec.capacity())
                        .map_err(|_| ())?;
                }
            };
        }

        reserve_cap!(self.glob_to_loc, n);
        reserve_cap!(self.loc_to_glob, max_cols);
        reserve_cap!(self.act_meta, BOX_MAX_ROWS);
        reserve_cap!(self.act_cols, BOX_MAX_ROWS * 32);
        reserve_cap!(self.act_coeffs, BOX_MAX_ROWS * 32);
        reserve_cap!(self.act_cols_tmp, BOX_MAX_ROWS * 32);
        reserve_cap!(self.act_coeffs_tmp, BOX_MAX_ROWS * 32);
        reserve_cap!(self.cand_meta, 512);
        reserve_cap!(self.cand_order, 512);
        reserve_cap!(self.cand_cols, 16_384);
        reserve_cap!(self.cand_coeffs, 16_384);
        reserve_cap!(self.ext_hom_order, 256);
        reserve_cap!(self.stab_cap_order, 256);

        reserve_cap!(self.basis, BOX_MAX_ROWS);
        reserve_cap!(self.nb_state, max_tot);
        reserve_cap!(self.cost, max_cols);
        reserve_cap!(self.y, BOX_MAX_ROWS);
        reserve_cap!(self.rc, max_tot);
        reserve_cap!(self.x_b, BOX_MAX_ROWS);
        reserve_cap!(self.x_star, max_cols);
        reserve_cap!(self.alpha, max_tot);
        reserve_cap!(self.d_col, BOX_MAX_ROWS);
        reserve_cap!(self.bfrt_cands, max_tot);

        reserve_cap!(self.y_int_buf, BOX_MAX_ROWS);
        reserve_cap!(self.s_i128_buf, max_cols);
        reserve_cap!(self.rc_i128_buf, max_cols);
        reserve_cap!(self.rc_alt_i128, max_cols);
        reserve_cap!(self.best_rc_i128, max_cols);

        reserve_cap!(self.sep_sites_u16, max_cols.min(512).max(64));
        reserve_cap!(self.xor_a_u16, 64);
        reserve_cap!(self.xor_b_u16, 64);
        reserve_cap!(self.active_hx_rows, m_hx);
        reserve_cap!(self.cg_mark, max_cols);
        reserve_cap!(self.cg_is_upper, max_cols);
        reserve_cap!(self.cg_acc, max_cols);
        reserve_cap!(self.cg_touched, max_cols);
        reserve_cap!(self.tight_scored, BOX_MAX_ROWS);

        reserve_cap!(self.rc_banned_glob, max_cols);
        reserve_cap!(self.rc_forced_glob, max_cols);
        reserve_cap!(self.cascade_live, nw);
        reserve_cap!(self.cascade_syn, mw);
        reserve_cap!(self.cascade_forced_seen, nw);

        if self.cg_mark.len() < max_cols {
            self.cg_mark.resize(max_cols, 0);
        }
        if self.cg_is_upper.len() < max_cols {
            self.cg_is_upper.resize(max_cols, 0);
        }
        if self.cg_acc.len() < max_cols {
            self.cg_acc.resize(max_cols, 0);
        }
        Ok(())
    }

    /// Reset tableau to empty (`0` rows) for `n_cols` active binary variables.
    fn init_empty_tableau(&mut self, n_cols: usize) -> Result<(), ()> {
        if n_cols > usize::from(u16::MAX) {
            return Err(());
        }
        let inv_sz = BOX_MAX_ROWS * BOX_MAX_ROWS;
        if self.inv_b.len() < inv_sz {
            self.inv_b
                .try_reserve_exact(inv_sz - self.inv_b.len())
                .map_err(|_| ())?;
            self.inv_b.resize(inv_sz, 0.0);
        }
        self.n_cols = n_cols;
        self.act_cols.clear();
        self.act_coeffs.clear();
        self.act_meta.clear();
        self.basis.clear();
        self.y.clear();
        self.x_b.clear();

        self.nb_state.clear();
        if self.nb_state.capacity() < n_cols + BOX_MAX_ROWS {
            self.nb_state
                .try_reserve_exact(n_cols + BOX_MAX_ROWS - self.nb_state.capacity())
                .map_err(|_| ())?;
        }
        self.nb_state.resize(n_cols, 1u8);

        self.cost.clear();
        if self.cost.capacity() < n_cols {
            self.cost
                .try_reserve_exact(n_cols - self.cost.capacity())
                .map_err(|_| ())?;
        }
        let denom = (n_cols + 1) as f64;
        for j in 0..n_cols {
            let h = splitmix64((j as u64) ^ 0xA5A5_5A5A_1234_5678) & 0xFFFF;
            let eps = ((h as f64) / 65536.0 + ((j + 1) as f64) / denom) * 1e-7;
            self.cost.push(1.0 + eps);
        }

        self.rc.clear();
        if self.rc.capacity() < n_cols + BOX_MAX_ROWS {
            self.rc
                .try_reserve_exact(n_cols + BOX_MAX_ROWS - self.rc.capacity())
                .map_err(|_| ())?;
        }
        self.rc.extend_from_slice(&self.cost);

        self.x_star.clear();
        if self.x_star.capacity() < n_cols {
            self.x_star
                .try_reserve_exact(n_cols - self.x_star.capacity())
                .map_err(|_| ())?;
        }
        self.x_star.resize(n_cols, 0.0);

        if self.cg_mark.len() < n_cols {
            self.cg_mark.resize(n_cols, 0);
        }
        if self.cg_is_upper.len() < n_cols {
            self.cg_is_upper.resize(n_cols, 0);
        }
        if self.cg_acc.len() < n_cols {
            self.cg_acc.resize(n_cols, 0);
        }

        self.rc_banned_glob.clear();
        self.rc_forced_glob.clear();
        self.best_rc_i128.clear();
        Ok(())
    }

    #[inline]
    fn act_slice(&self, r: usize) -> (&[u16], &[i16]) {
        let meta = self.act_meta[r];
        let s = meta.off as usize;
        let e = s + usize::from(meta.len);
        (&self.act_cols[s..e], &self.act_coeffs[s..e])
    }

    #[inline]
    fn act_slack_f64(&self, r: usize) -> f64 {
        let meta = self.act_meta[r];
        let s = meta.off as usize;
        let e = s + usize::from(meta.len);
        let mut lhs = 0.0f64;
        for idx in s..e {
            lhs += f64::from(self.act_coeffs[idx]) * self.x_star[usize::from(self.act_cols[idx])];
        }
        lhs - f64::from(meta.rhs)
    }

    #[inline]
    fn has_duplicate_act(&self, cols: &[u16], coeffs: &[i16], rhs: i32, hash: u64) -> bool {
        let len = cols.len();
        for meta in &self.act_meta {
            if meta.hash == hash && meta.rhs == rhs && usize::from(meta.len) == len {
                let s = meta.off as usize;
                let e = s + len;
                if &self.act_cols[s..e] == cols && &self.act_coeffs[s..e] == coeffs {
                    return true;
                }
            }
        }
        false
    }

    /// Push a validated candidate cut directly into the flat CSR candidate arena (ZERO allocs!).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn push_cand_cut(
        &mut self,
        viol: f64,
        cols: &[u16],
        coeffs: &[i16],
        rhs: i32,
        is_hom: bool,
        pinned: bool,
    ) {
        if cols.is_empty() || cols.len() != coeffs.len() || cols.len() > usize::from(u16::MAX) {
            return;
        }
        let hash = hash_csr_cut(cols, coeffs, rhs);
        if self.has_duplicate_act(cols, coeffs, rhs, hash) {
            return;
        }
        let off = self.cand_cols.len() as u32;
        self.cand_cols.extend_from_slice(cols);
        self.cand_coeffs.extend_from_slice(coeffs);
        self.cand_meta.push(CandMeta {
            viol,
            off,
            len: cols.len() as u16,
            rhs,
            hash,
            is_hom,
            pinned,
        });
    }

    /// Closed-form in-place block-inverse append of candidate `cand_idx` using fixed-stride
    /// `BOX_MAX_ROWS` `inv_b`, preserving 100% dual feasibility with ZERO copies (`G1`).
    fn append_cand_cut(&mut self, cand_idx: usize) -> Result<bool, ()> {
        let m_old = self.act_meta.len();
        if m_old >= BOX_MAX_ROWS {
            return Ok(false);
        }
        let cm = self.cand_meta[cand_idx];
        let cs = cm.off as usize;
        let ce = cs + usize::from(cm.len);
        if cs == ce {
            return Ok(false);
        }
        // Duplicate check against active cuts.
        for meta in &self.act_meta {
            if meta.hash == cm.hash && meta.rhs == cm.rhs && meta.len == cm.len {
                let as_ = meta.off as usize;
                let ae = as_ + usize::from(meta.len);
                if self.act_cols[as_..ae] == self.cand_cols[cs..ce]
                    && self.act_coeffs[as_..ae] == self.cand_coeffs[cs..ce]
                {
                    return Ok(false);
                }
            }
        }

        let new_row = m_old;
        let new_off = new_row * BOX_MAX_ROWS;
        for col in 0..m_old {
            self.inv_b[new_off + col] = 0.0;
        }
        for p in 0..m_old {
            self.inv_b[p * BOX_MAX_ROWS + new_row] = 0.0;
            let bv = self.basis[p];
            if bv < self.n_cols {
                let bv_u16 = bv as u16;
                if let Ok(pos) = self.cand_cols[cs..ce].binary_search(&bv_u16) {
                    let a = f64::from(self.cand_coeffs[cs + pos]);
                    let p_off = p * BOX_MAX_ROWS;
                    for col in 0..m_old {
                        let v = self.inv_b[new_off + col] + a * self.inv_b[p_off + col];
                        if !v.is_finite() {
                            return Err(());
                        }
                        self.inv_b[new_off + col] = v;
                    }
                }
            }
        }
        self.inv_b[new_off + new_row] = -1.0;

        // Initial basic surplus value `s_new = A_new * x_star - b_new`.
        let mut lhs = 0.0f64;
        for k in cs..ce {
            lhs += f64::from(self.cand_coeffs[k]) * self.x_star[usize::from(self.cand_cols[k])];
        }
        let slack = lhs - f64::from(cm.rhs);
        if !slack.is_finite() {
            return Err(());
        }

        let act_off = self.act_cols.len() as u32;
        self.act_cols.extend_from_slice(&self.cand_cols[cs..ce]);
        self.act_coeffs.extend_from_slice(&self.cand_coeffs[cs..ce]);
        self.act_meta.push(CutMeta {
            off: act_off,
            len: cm.len,
            rhs: cm.rhs,
            hash: cm.hash,
            is_hom: cm.is_hom,
            pinned: cm.pinned,
            age: 0,
        });
        self.basis.push(self.n_cols + new_row);
        self.nb_state.push(0u8);
        self.rc.push(0.0);
        self.x_b.push(slack);
        self.y.push(0.0);
        Ok(true)
    }

    /// Exact zero-alloc in-place `O(m^2)` row compaction removing non-binding unpinned basic slacks.
    fn compact_basic_slack_rows(&mut self, min_slack: f64, min_age: u8) -> Result<usize, ()> {
        let m = self.act_meta.len();
        if m == 0 {
            return Ok(0);
        }
        let mut drop_row = [false; BOX_MAX_ROWS];
        let mut drop_pos = [false; BOX_MAX_ROWS];
        let mut n_drop = 0usize;

        for p in 0..m {
            let bv = self.basis[p];
            if bv < self.n_cols {
                continue;
            }
            let r = bv - self.n_cols;
            if r >= m
                || self.act_meta[r].pinned
                || self.act_meta[r].age < min_age
                || self.x_b[p] <= min_slack
            {
                continue;
            }
            // Verify column `r` of `inv_b` is numerically `-e_p` before deleting!
            if (self.inv_b[p * BOX_MAX_ROWS + r] + 1.0).abs() > 1e-5 {
                continue;
            }
            let mut clean_col = true;
            for q in 0..m {
                if q != p && self.inv_b[q * BOX_MAX_ROWS + r].abs() > 1e-5 {
                    clean_col = false;
                    break;
                }
            }
            if !clean_col {
                continue;
            }
            drop_row[r] = true;
            drop_pos[p] = true;
            n_drop += 1;
        }
        if n_drop == 0 {
            return Ok(0);
        }

        let mut new_row_of = [usize::MAX; BOX_MAX_ROWS];
        let mut m_new = 0usize;
        for r in 0..m {
            if !drop_row[r] {
                new_row_of[r] = m_new;
                m_new += 1;
            }
        }

        // In-place compaction of fixed-stride `inv_b` (alias-safe: `dst_p <= src_p`, `dst_r <= src_r`).
        let mut dst_p = 0usize;
        for src_p in 0..m {
            if drop_pos[src_p] {
                continue;
            }
            let src_off = src_p * BOX_MAX_ROWS;
            let dst_off = dst_p * BOX_MAX_ROWS;
            let mut dst_r = 0usize;
            for src_r in 0..m {
                if !drop_row[src_r] {
                    self.inv_b[dst_off + dst_r] = self.inv_b[src_off + src_r];
                    dst_r += 1;
                }
            }
            dst_p += 1;
        }

        // Compact flat CSR `(act_cols, act_coeffs)` via preallocated swap buffers + `act_meta`, `y`.
        self.act_cols_tmp.clear();
        self.act_coeffs_tmp.clear();
        let mut w_r = 0usize;
        for r in 0..m {
            if !drop_row[r] {
                let mut meta = self.act_meta[r];
                let old_s = meta.off as usize;
                let old_e = old_s + usize::from(meta.len);
                let new_off = self.act_cols_tmp.len() as u32;
                self.act_cols_tmp.extend_from_slice(&self.act_cols[old_s..old_e]);
                self.act_coeffs_tmp
                    .extend_from_slice(&self.act_coeffs[old_s..old_e]);
                meta.off = new_off;
                self.act_meta[w_r] = meta;
                self.y[w_r] = self.y[r];
                w_r += 1;
            }
        }
        std::mem::swap(&mut self.act_cols, &mut self.act_cols_tmp);
        std::mem::swap(&mut self.act_coeffs, &mut self.act_coeffs_tmp);
        self.act_meta.truncate(m_new);
        self.y.truncate(m_new);

        // Compact `basis` and `x_b`, remapping surviving slack indices.
        let mut w_p = 0usize;
        for p in 0..m {
            if !drop_pos[p] {
                let old_bv = self.basis[p];
                let new_bv = if old_bv >= self.n_cols {
                    let nr = new_row_of[old_bv - self.n_cols];
                    if nr >= m_new {
                        return Err(());
                    }
                    self.n_cols + nr
                } else {
                    old_bv
                };
                self.basis[w_p] = new_bv;
                self.x_b[w_p] = self.x_b[p];
                w_p += 1;
            }
        }
        self.basis.truncate(m_new);
        self.x_b.truncate(m_new);

        // Compact slack portion of `nb_state` and `rc`.
        let mut w_s = self.n_cols;
        for r in 0..m {
            if !drop_row[r] {
                self.nb_state[w_s] = self.nb_state[self.n_cols + r];
                self.rc[w_s] = self.rc[self.n_cols + r];
                w_s += 1;
            }
        }
        self.nb_state.truncate(self.n_cols + m_new);
        self.rc.truncate(self.n_cols + m_new);

        self.recompute_dual_and_rc(true)?;
        self.sync_x_star();
        Ok(n_drop)
    }

    /// Recompute `x_star[0..n_cols]` from `(basis, x_b, nb_state)`.
    #[inline]
    fn sync_x_star(&mut self) {
        for j in 0..self.n_cols {
            self.x_star[j] = if self.nb_state[j] == 2 { 1.0 } else { 0.0 };
        }
        for p in 0..self.basis.len() {
            let bv = self.basis[p];
            if bv < self.n_cols {
                self.x_star[bv] = self.x_b[p];
            }
        }
    }

    /// Recompute `y = c_B^T B^{-1}` and all `rc[0..n_cols + m]`, optionally repairing nonbasic
    /// sign drift (`AtLower && rc < -1e-9 => AtUpper`, `AtUpper && rc > 1e-9 => AtLower`) and
    /// refreshing exact `x_b = B^{-1} (b - A_up * 1)` (`c19_box_dual_lp.rs:1175-1243`).
    fn recompute_dual_and_rc(&mut self, repair_state_and_xb: bool) -> Result<(), ()> {
        let m = self.act_meta.len();
        for p in 0..m {
            let p_off = p * BOX_MAX_ROWS;
            for r in 0..m {
                if !self.inv_b[p_off + r].is_finite() {
                    return Err(());
                }
            }
        }
        self.y.clear();
        self.y.resize(m, 0.0);
        for p in 0..m {
            let bv = self.basis[p];
            if bv < self.n_cols {
                let cb = self.cost[bv];
                let p_off = p * BOX_MAX_ROWS;
                for r in 0..m {
                    self.y[r] += cb * self.inv_b[p_off + r];
                }
            }
        }
        for r in 0..m {
            if !self.y[r].is_finite() {
                return Err(());
            }
        }

        self.rc.clear();
        self.rc.extend_from_slice(&self.cost[..self.n_cols]);
        self.rc.resize(self.n_cols + m, 0.0);
        for r in 0..m {
            let yr = self.y[r];
            self.rc[self.n_cols + r] = yr;
            if yr != 0.0 {
                let meta = self.act_meta[r];
                let s = meta.off as usize;
                let e = s + usize::from(meta.len);
                for k in s..e {
                    let c = usize::from(self.act_cols[k]);
                    let val = self.rc[c] - yr * f64::from(self.act_coeffs[k]);
                    if !val.is_finite() {
                        return Err(());
                    }
                    self.rc[c] = val;
                }
            }
        }
        for p in 0..m {
            self.rc[self.basis[p]] = 0.0;
        }

        if repair_state_and_xb {
            for j in 0..self.n_cols {
                let st = self.nb_state[j];
                if st == 1 && self.rc[j] < -BOX_DUAL_TOL {
                    self.nb_state[j] = 2;
                } else if st == 2 && self.rc[j] > BOX_DUAL_TOL {
                    self.nb_state[j] = 1;
                }
            }
            let mut rhs_eff = [0.0f64; BOX_MAX_ROWS];
            for r in 0..m {
                let meta = self.act_meta[r];
                let mut re = f64::from(meta.rhs);
                let s = meta.off as usize;
                let e = s + usize::from(meta.len);
                for k in s..e {
                    if self.nb_state[usize::from(self.act_cols[k])] == 2 {
                        re -= f64::from(self.act_coeffs[k]);
                    }
                }
                if !re.is_finite() {
                    return Err(());
                }
                rhs_eff[r] = re;
            }
            self.x_b.resize(m, 0.0);
            for p in 0..m {
                let p_off = p * BOX_MAX_ROWS;
                let mut sum = 0.0f64;
                for r in 0..m {
                    sum += self.inv_b[p_off + r] * rhs_eff[r];
                }
                if !sum.is_finite() {
                    return Err(());
                }
                self.x_b[p] = sum;
            }
        }
        Ok(())
    }

    /// Koberstein 1-pass Bound-Flipping Dual Simplex (`G1`, matching `c19_box_dual_lp.rs:1247-1586`)
    /// with 1-pass min-`theta` fast path, `k + 1 < bfrt_cands.len()` guard, incremental `O(m)`
    /// `x_b`/`y` + `O(nnz(alpha))` `rc`, 32-pivot refresh, and 8-pivot early exact-`i128` prune!
    fn run_dual_simplex(
        &mut self,
        max_pivots: usize,
        eff_b: usize,
        budget_q: i128,
        farkas_out: &mut [f64; BOX_MAX_ROWS],
    ) -> Result<(SimplexStatus, usize), ()> {
        let m = self.act_meta.len();
        if m == 0 {
            return Ok((SimplexStatus::OptimalOrCap, 0));
        }
        let n_cols = self.n_cols;
        let n_tot = n_cols + m;
        self.alpha.resize(n_tot, 0.0);
        self.d_col.resize(m, 0.0);
        let budget_thresh = (eff_b as f64) + 0.002;

        let mut did_pivots = false;
        let mut pivs_done = 0usize;
        let mut q_rows: [(usize, f64); BOX_MAX_ROWS] = [(0, 0.0); BOX_MAX_ROWS];

        for piv_idx in 0..max_pivots {
            // 1. Dantzig most-violated leaving row selection.
            let mut p_leave = usize::MAX;
            let mut best_viol = BOX_PRIMAL_FEAS_TOL;
            let mut leave_below = true;
            for p in 0..m {
                let xb = self.x_b[p];
                if !xb.is_finite() {
                    return Err(());
                }
                if xb < -best_viol {
                    best_viol = -xb;
                    p_leave = p;
                    leave_below = true;
                } else if self.basis[p] < n_cols && xb > 1.0 + best_viol {
                    best_viol = xb - 1.0;
                    p_leave = p;
                    leave_below = false;
                }
            }
            if p_leave == usize::MAX {
                break;
            }

            // 2. Compute tableau row `alpha = e_{p_leave}^T B^{-1} N` in sparse O(nnz(A) + m).
            self.alpha[..n_cols].fill(0.0);
            let p_leave_off = p_leave * BOX_MAX_ROWS;
            for r in 0..m {
                let rho_r = self.inv_b[p_leave_off + r];
                if !rho_r.is_finite() {
                    return Err(());
                }
                if rho_r != 0.0 {
                    let meta = self.act_meta[r];
                    let s = meta.off as usize;
                    let e = s + usize::from(meta.len);
                    for k in s..e {
                        self.alpha[usize::from(self.act_cols[k])] +=
                            rho_r * f64::from(self.act_coeffs[k]);
                    }
                }
                self.alpha[n_cols + r] = -rho_r;
            }

            // 3. Collect eligible entering nonbasic candidates + 1-pass min-`theta` fast path!
            self.bfrt_cands.clear();
            let mut best_theta = f64::INFINITY;
            let mut best_q = usize::MAX;
            let mut best_a = 0.0f64;
            for q in 0..n_tot {
                let a = self.alpha[q];
                if a == 0.0 {
                    continue;
                }
                let st = self.nb_state[q];
                if st == 0 {
                    continue;
                }
                if !a.is_finite() {
                    return Err(());
                }
                let rc_q = self.rc[q];
                if !rc_q.is_finite() {
                    return Err(());
                }
                let (elig, denom, num) = match (leave_below, st) {
                    (true, 1) => (a < -BOX_PIVOT_EPS, -a, rc_q.max(0.0)),
                    (true, 2) => (a > BOX_PIVOT_EPS, a, (-rc_q).max(0.0)),
                    (false, 1) => (a > BOX_PIVOT_EPS, a, rc_q.max(0.0)),
                    (false, 2) => (a < -BOX_PIVOT_EPS, -a, (-rc_q).max(0.0)),
                    _ => (false, 1.0, 0.0),
                };
                if elig {
                    let theta = num / denom;
                    if theta.is_finite() {
                        if theta < best_theta || (theta == best_theta && q < best_q) {
                            best_theta = theta;
                            best_q = q;
                            best_a = a;
                        }
                        self.bfrt_cands.push((theta, q, a));
                    }
                }
            }

            if best_q == usize::MAX {
                // Dual unbounded => Farkas infeasibility ray!
                let sign = if leave_below { -1.0f64 } else { 1.0f64 };
                for r in 0..m {
                    let v = sign * self.inv_b[p_leave_off + r];
                    if !v.is_finite() {
                        return Err(());
                    }
                    farkas_out[r] = v.max(0.0);
                }
                return Ok((SimplexStatus::FarkasRay, pivs_done + 1));
            }

            // 4. 1-pass min-`theta` fast path vs full Koberstein BFRT with mandatory `k + 1 < len` guard!
            let (q_enter, piv_a) = if best_q >= n_cols
                || best_a.abs() >= best_viol - BOX_PRIMAL_FEAS_TOL
                || self.bfrt_cands.len() == 1
            {
                (best_q, best_a)
            } else {
                self.bfrt_cands.sort_unstable_by(|a, b| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                });
                let mut rem_viol = best_viol;
                let mut enter_idx = 0usize;
                let mut n_flips = 0usize;
                for k in 0..self.bfrt_cands.len() {
                    let (_theta, q, a) = self.bfrt_cands[k];
                    let step_gain = a.abs();
                    if q < n_cols
                        && step_gain < rem_viol - BOX_PRIMAL_FEAS_TOL
                        && k + 1 < self.bfrt_cands.len()
                    {
                        rem_viol -= step_gain;
                        n_flips += 1;
                    } else {
                        enter_idx = k;
                        break;
                    }
                }
                // Immediately update `x_b[0..m] -= dx * (B^{-1} A_q)` for every flipped variable!
                for k in 0..n_flips {
                    let q = self.bfrt_cands[k].1;
                    let dx = if self.nb_state[q] == 1 {
                        self.nb_state[q] = 2;
                        1.0f64
                    } else {
                        self.nb_state[q] = 1;
                        -1.0f64
                    };
                    let mut nq = 0usize;
                    let q_u16 = q as u16;
                    for r in 0..m {
                        let meta = self.act_meta[r];
                        let s = meta.off as usize;
                        let e = s + usize::from(meta.len);
                        if let Ok(pos) = self.act_cols[s..e].binary_search(&q_u16) {
                            q_rows[nq] = (r, f64::from(self.act_coeffs[s + pos]));
                            nq += 1;
                        }
                    }
                    if nq > 0 {
                        for p in 0..m {
                            let p_off = p * BOX_MAX_ROWS;
                            let mut s = 0.0f64;
                            for r_idx in 0..nq {
                                let (r, a_rq) = q_rows[r_idx];
                                s += self.inv_b[p_off + r] * a_rq;
                            }
                            self.x_b[p] -= dx * s;
                        }
                    }
                }
                let (_theta_e, qe, pa) = self.bfrt_cands[enter_idx];
                (qe, pa)
            };

            // 5. Pivot entering variable `q_enter` into basis position `p_leave`!
            if !piv_a.is_finite() || piv_a.abs() < BOX_PIVOT_EPS {
                return Err(());
            }
            if q_enter < n_cols {
                let mut nq = 0usize;
                let q_u16 = q_enter as u16;
                for r in 0..m {
                    let meta = self.act_meta[r];
                    let s = meta.off as usize;
                    let e = s + usize::from(meta.len);
                    if let Ok(pos) = self.act_cols[s..e].binary_search(&q_u16) {
                        q_rows[nq] = (r, f64::from(self.act_coeffs[s + pos]));
                        nq += 1;
                    }
                }
                for p in 0..m {
                    let p_off = p * BOX_MAX_ROWS;
                    let mut s = 0.0f64;
                    for r_idx in 0..nq {
                        let (r, a_rq) = q_rows[r_idx];
                        s += self.inv_b[p_off + r] * a_rq;
                    }
                    self.d_col[p] = s;
                }
            } else {
                let s_row = q_enter - n_cols;
                for p in 0..m {
                    self.d_col[p] = -self.inv_b[p * BOX_MAX_ROWS + s_row];
                }
            }
            let piv_col = self.d_col[p_leave];
            if !piv_col.is_finite() || piv_col.abs() < BOX_PIVOT_EPS {
                return Err(());
            }
            let inv_piv = 1.0 / piv_col;
            if !inv_piv.is_finite() {
                return Err(());
            }

            // Incremental `O(m)` `x_b` update.
            let target_leave = if leave_below { 0.0f64 } else { 1.0f64 };
            let delta_leave = self.x_b[p_leave] - target_leave;
            let enter_start = if self.nb_state[q_enter] == 2 {
                1.0f64
            } else {
                0.0f64
            };
            let delta_enter = delta_leave * inv_piv;
            let new_enter_val = enter_start + delta_enter;
            if !new_enter_val.is_finite() {
                return Err(());
            }
            for p in 0..m {
                if p != p_leave {
                    let nx = self.x_b[p] - self.d_col[p] * delta_enter;
                    if !nx.is_finite() {
                        return Err(());
                    }
                    self.x_b[p] = nx;
                }
            }
            self.x_b[p_leave] = new_enter_val;

            // Rank-1 ETA update on fixed-stride `inv_b`.
            for col in 0..m {
                self.inv_b[p_leave_off + col] *= inv_piv;
            }
            for p in 0..m {
                if p == p_leave {
                    continue;
                }
                let mult = self.d_col[p];
                if mult == 0.0 {
                    continue;
                }
                let p_off = p * BOX_MAX_ROWS;
                for col in 0..m {
                    self.inv_b[p_off + col] -= mult * self.inv_b[p_leave_off + col];
                }
            }

            // Update `basis` and `nb_state`.
            let old_leave = self.basis[p_leave];
            self.basis[p_leave] = q_enter;
            self.nb_state[q_enter] = 0u8;
            self.nb_state[old_leave] = if leave_below { 1u8 } else { 2u8 };

            // Incremental `O(nnz(alpha))` `rc` and `O(m)` `y` update.
            let dual_step = self.rc[q_enter] / piv_col;
            if !dual_step.is_finite() {
                return Err(());
            }
            for q in 0..n_tot {
                let a = self.alpha[q];
                if a != 0.0 && self.nb_state[q] != 0 {
                    let nr = self.rc[q] - dual_step * a;
                    if !nr.is_finite() {
                        return Err(());
                    }
                    self.rc[q] = if nr.abs() < BOX_DUAL_TOL { 0.0 } else { nr };
                }
            }
            self.rc[q_enter] = 0.0;
            self.rc[old_leave] = -dual_step;
            for r in 0..m {
                self.y[r] -= dual_step * self.alpha[n_cols + r];
            }

            did_pivots = true;
            pivs_done = piv_idx + 1;

            // 32-pivot dual-sign repair + exact `x_b` hygiene refresh!
            if (piv_idx & 31) == 31 {
                self.recompute_dual_and_rc(true)?;
            }

            // 8-pivot early exact-`i128` prune check (`G1`, `#242` Guard #3 carries `used_hom_cuts`!).
            if (piv_idx & 7) == 7 {
                let mut dual_est = 0.0f64;
                for r in 0..m {
                    let yr = self.y[r];
                    if yr > 0.0 {
                        dual_est += yr * f64::from(self.act_meta[r].rhs);
                    }
                }
                for j in 0..n_cols {
                    let rj = self.rc[j];
                    if rj < 0.0 {
                        dual_est += rj;
                    }
                }
                if dual_est.is_finite() && dual_est > budget_thresh {
                    let mut y_tmp = [0.0f64; BOX_MAX_ROWS];
                    y_tmp[..m].copy_from_slice(&self.y[..m]);
                    if let Some(ver) = self.certify_dual_vector(&y_tmp[..m]) {
                        if ver.lb_q > budget_q {
                            return Ok((
                                SimplexStatus::CertifiedPrune {
                                    used_hom_cuts: ver.used_hom_cuts,
                                },
                                pivs_done,
                            ));
                        }
                    }
                }
            }
        }

        if did_pivots {
            self.recompute_dual_and_rc(true)?;
        }

        // Update cut ages for basic slack compaction.
        for meta in &mut self.act_meta {
            meta.age = 0;
        }
        for p in 0..m {
            let bv = self.basis[p];
            if bv >= n_cols && self.x_b[p] > 1e-5 {
                let r = bv - n_cols;
                self.act_meta[r].age = self.act_meta[r].age.saturating_add(1);
            }
        }

        Ok((SimplexStatus::OptimalOrCap, pivs_done))
    }

    /// Separate the most-violated `FullParity` odd-set cut directly from sorted unique local columns
    /// `local_cols` and target `parity in {0, 1}`, pushing straight into flat CSR `cand_*` (ZERO alloc!).
    fn separate_parity_local(&mut self, local_cols: &[u16], parity: u8) {
        if local_cols.is_empty() {
            return;
        }
        let mut f_cnt = 0usize;
        let mut best_flip_idx = 0usize;
        let mut best_flip_dist = f64::INFINITY;
        let mut cost = 0.0f64;

        for (idx, &loc_u16) in local_cols.iter().enumerate() {
            let x = self.x_star[usize::from(loc_u16)].clamp(0.0, 1.0);
            let dist = (x - 0.5).abs();
            if dist < best_flip_dist {
                best_flip_dist = dist;
                best_flip_idx = idx;
            }
            if x > 0.5 {
                f_cnt += 1;
                cost += 1.0 - x;
            } else {
                cost += x;
            }
        }

        let need_flip = ((f_cnt & 1) as u8) == (parity & 1);
        if need_flip {
            let x = self.x_star[usize::from(local_cols[best_flip_idx])].clamp(0.0, 1.0);
            cost += (2.0 * x - 1.0).abs();
            if x > 0.5 {
                f_cnt -= 1;
            } else {
                f_cnt += 1;
            }
        }

        let viol = 1.0 - cost;
        if !viol.is_finite() || viol <= BOX_CUT_VIOL_EPS {
            return;
        }

        let rhs = 1i32 - (f_cnt as i32);
        let off = self.cand_cols.len() as u32;
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        h ^= (rhs as i64) as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        for (idx, &loc_u16) in local_cols.iter().enumerate() {
            let x = self.x_star[usize::from(loc_u16)].clamp(0.0, 1.0);
            let in_f = (x > 0.5) ^ (need_flip && idx == best_flip_idx);
            let coef: i16 = if in_f { -1 } else { 1 };
            self.cand_cols.push(loc_u16);
            self.cand_coeffs.push(coef);
            h ^= u64::from(loc_u16);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
            h ^= (coef as i64) as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        let s = off as usize;
        let len = local_cols.len();
        if self.has_duplicate_act(&self.cand_cols[s..s + len], &self.cand_coeffs[s..s + len], rhs, h) {
            self.cand_cols.truncate(s);
            self.cand_coeffs.truncate(s);
            return;
        }
        self.cand_meta.push(CandMeta {
            viol,
            off,
            len: len as u16,
            rhs,
            hash: h,
            is_hom: false,
            pinned: false,
        });
    }

    /// Separate `FullParity` on a global parity row `global_row`, using `self.sep_sites_u16`.
    fn separate_parity_global(&mut self, global_row: &[u32], parity: u8) {
        self.sep_sites_u16.clear();
        for &q_u32 in global_row {
            let loc = self.glob_to_loc[q_u32 as usize];
            if loc >= 0 {
                self.sep_sites_u16.push(loc as u16);
            }
        }
        if self.sep_sites_u16.is_empty() {
            return;
        }
        self.sep_sites_u16.sort_unstable();
        self.sep_sites_u16.dedup();
        // Borrow-free call via swap into temporary local copy? No — inline using index scan on `sep_sites_u16`!
        let n_loc_row = self.sep_sites_u16.len();
        let mut f_cnt = 0usize;
        let mut best_flip_idx = 0usize;
        let mut best_flip_dist = f64::INFINITY;
        let mut cost = 0.0f64;

        for idx in 0..n_loc_row {
            let x = self.x_star[usize::from(self.sep_sites_u16[idx])].clamp(0.0, 1.0);
            let dist = (x - 0.5).abs();
            if dist < best_flip_dist {
                best_flip_dist = dist;
                best_flip_idx = idx;
            }
            if x > 0.5 {
                f_cnt += 1;
                cost += 1.0 - x;
            } else {
                cost += x;
            }
        }
        let need_flip = ((f_cnt & 1) as u8) == (parity & 1);
        if need_flip {
            let x = self.x_star[usize::from(self.sep_sites_u16[best_flip_idx])].clamp(0.0, 1.0);
            cost += (2.0 * x - 1.0).abs();
            if x > 0.5 {
                f_cnt -= 1;
            } else {
                f_cnt += 1;
            }
        }
        let viol = 1.0 - cost;
        if !viol.is_finite() || viol <= BOX_CUT_VIOL_EPS {
            return;
        }

        let rhs = 1i32 - (f_cnt as i32);
        let off = self.cand_cols.len() as u32;
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        h ^= (rhs as i64) as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        for idx in 0..n_loc_row {
            let loc_u16 = self.sep_sites_u16[idx];
            let x = self.x_star[usize::from(loc_u16)].clamp(0.0, 1.0);
            let in_f = (x > 0.5) ^ (need_flip && idx == best_flip_idx);
            let coef: i16 = if in_f { -1 } else { 1 };
            self.cand_cols.push(loc_u16);
            self.cand_coeffs.push(coef);
            h ^= u64::from(loc_u16);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
            h ^= (coef as i64) as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        let s = off as usize;
        if self.has_duplicate_act(
            &self.cand_cols[s..s + n_loc_row],
            &self.cand_coeffs[s..s + n_loc_row],
            rhs,
            h,
        ) {
            self.cand_cols.truncate(s);
            self.cand_coeffs.truncate(s);
            return;
        }
        self.cand_meta.push(CandMeta {
            viol,
            off,
            len: n_loc_row as u16,
            rhs,
            hash: h,
            is_hom: false,
            pinned: false,
        });
    }

    /// Exact zero-alloc box-repaired `{0, 1/2}`-Chvátal-Gomory cut generator on active cut subset `rows`
    /// (`G2` + `#242` Guard #3 checked `i64` arithmetic!).
    ///
    /// Returns:
    /// - `Err(used_hom)` ONLY on certified empty-cut infeasibility (`nz_cnt == 0 && b_half > 0`,
    ///   with zero overflow and zero dropped coefficients!).
    /// - `Ok(true)` if a violated `{0, 1/2}`-CG cut was appended directly into `cand_*`.
    /// - `Ok(false)` otherwise (including on any checked `i64` overflow!).
    fn try_box_repair_012_cg_subset(&mut self, rows: &[usize]) -> Result<bool, bool> {
        if rows.is_empty() {
            return Ok(false);
        }
        self.cg_epoch = self.cg_epoch.wrapping_add(1);
        if self.cg_epoch == 0 {
            self.cg_mark[..self.n_cols].fill(0);
            self.cg_epoch = 1;
        }
        let ep = self.cg_epoch;
        self.cg_touched.clear();
        let mut b_sum: i64 = 0;
        let mut cut_is_hom = false;
        let mut overflow = false;

        'sum: for &ri in rows {
            let meta = self.act_meta[ri];
            cut_is_hom |= meta.is_hom;
            match b_sum.checked_add(i64::from(meta.rhs)) {
                Some(v) => b_sum = v,
                None => {
                    overflow = true;
                    break 'sum;
                }
            }
            let s = meta.off as usize;
            let e = s + usize::from(meta.len);
            for k in s..e {
                let c = self.act_cols[k];
                let cu = usize::from(c);
                if cu < self.n_cols {
                    if self.cg_mark[cu] != ep {
                        self.cg_mark[cu] = ep;
                        self.cg_acc[cu] = 0;
                        self.cg_touched.push(c);
                    }
                    match self.cg_acc[cu].checked_add(i64::from(self.act_coeffs[k])) {
                        Some(v) => self.cg_acc[cu] = v,
                        None => {
                            overflow = true;
                            break 'sum;
                        }
                    }
                }
            }
        }

        if overflow {
            for &c in &self.cg_touched {
                self.cg_acc[usize::from(c)] = 0;
            }
            return Ok(false);
        }

        // Box-repair every odd column coefficient in checked `i64`; track best flip candidate.
        let mut flip_col = u16::MAX;
        let mut flip_dist = f64::INFINITY;
        for &c in &self.cg_touched {
            let cu = usize::from(c);
            let aj = self.cg_acc[cu];
            if (aj & 1) != 0 {
                let xv = self.x_star[cu].clamp(0.0, 1.0);
                if xv <= 0.5 {
                    match aj.checked_add(1) {
                        Some(v) => self.cg_acc[cu] = v,
                        None => {
                            overflow = true;
                            break;
                        }
                    }
                    self.cg_is_upper[cu] = 0;
                } else {
                    match (aj.checked_sub(1), b_sum.checked_sub(1)) {
                        (Some(va), Some(vb)) => {
                            self.cg_acc[cu] = va;
                            b_sum = vb;
                        }
                        _ => {
                            overflow = true;
                            break;
                        }
                    }
                    self.cg_is_upper[cu] = 1;
                }
                let d = (1.0 - 2.0 * xv).abs();
                if d < flip_dist || (d == flip_dist && c < flip_col) {
                    flip_dist = d;
                    flip_col = c;
                }
            }
        }

        if !overflow && (b_sum & 1) == 0 {
            if flip_col == u16::MAX {
                for &c in &self.cg_touched {
                    self.cg_acc[usize::from(c)] = 0;
                }
                return Ok(false);
            }
            let fc = usize::from(flip_col);
            if self.cg_is_upper[fc] != 0 {
                match (self.cg_acc[fc].checked_add(2), b_sum.checked_add(1)) {
                    (Some(va), Some(vb)) => {
                        self.cg_acc[fc] = va;
                        b_sum = vb;
                    }
                    _ => overflow = true,
                }
            } else {
                match (self.cg_acc[fc].checked_sub(2), b_sum.checked_sub(1)) {
                    (Some(va), Some(vb)) => {
                        self.cg_acc[fc] = va;
                        b_sum = vb;
                    }
                    _ => overflow = true,
                }
            }
        }

        if overflow {
            for &c in &self.cg_touched {
                self.cg_acc[usize::from(c)] = 0;
            }
            return Ok(false);
        }

        // Defensive parity + bounds verification BEFORE `i16`/`i32` casts (`#242` Guard #3!).
        let b_half = ceil_div2_i64(b_sum);
        let mut valid = (b_sum & 1) != 0 && b_half.abs() <= BOX_CG_MAX_HALF_RHS;
        let mut lhs = 0.0f64;
        let mut nz_cnt = 0usize;
        if valid {
            for &c in &self.cg_touched {
                let cu = usize::from(c);
                let aj = self.cg_acc[cu];
                if (aj & 1) != 0 {
                    valid = false;
                    break;
                }
                let a_half = aj >> 1;
                if a_half.abs() > BOX_CG_MAX_HALF_COEFF {
                    valid = false;
                    break;
                }
                if a_half != 0 {
                    nz_cnt += 1;
                    lhs += (a_half as f64) * self.x_star[cu];
                }
            }
        }

        let mut res: Result<bool, bool> = Ok(false);
        if valid {
            if nz_cnt == 0 {
                if b_half > 0 {
                    // Certified `0 >= b_half > 0` empty-cut infeasibility!
                    res = Err(cut_is_hom);
                }
            } else {
                let viol = (b_half as f64) - lhs;
                if viol.is_finite() && viol > BOX_CUT_VIOL_EPS {
                    self.cg_touched.sort_unstable();
                    let off = self.cand_cols.len() as u32;
                    let rhs_i32 = b_half as i32;
                    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
                    h ^= (rhs_i32 as i64) as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                    let mut written = 0usize;
                    for &c in &self.cg_touched {
                        let a_half = self.cg_acc[usize::from(c)] >> 1;
                        if a_half != 0 {
                            let coef = a_half as i16;
                            self.cand_cols.push(c);
                            self.cand_coeffs.push(coef);
                            h ^= u64::from(c);
                            h = h.wrapping_mul(0x0000_0100_0000_01B3);
                            h ^= (coef as i64) as u64;
                            h = h.wrapping_mul(0x0000_0100_0000_01B3);
                            written += 1;
                        }
                    }
                    let s = off as usize;
                    if written == 0
                        || written > usize::from(u16::MAX)
                        || self.has_duplicate_act(
                            &self.cand_cols[s..s + written],
                            &self.cand_coeffs[s..s + written],
                            rhs_i32,
                            h,
                        )
                    {
                        self.cand_cols.truncate(s);
                        self.cand_coeffs.truncate(s);
                    } else {
                        self.cand_meta.push(CandMeta {
                            viol,
                            off,
                            len: written as u16,
                            rhs: rhs_i32,
                            hash: h,
                            is_hom: cut_is_hom,
                            pinned: false,
                        });
                        res = Ok(true);
                    }
                }
            }
        }

        for &c in &self.cg_touched {
            self.cg_acc[usize::from(c)] = 0;
        }
        res
    }

    /// Full Top-40 `col_bloom` `{0, 1/2}`-CG separator (`G2`, matching `c19_box_dual_lp.rs:1845-1986`):
    /// 1. Overlapping tight pairs `(a, b)`
    /// 2. Mixed triples `(upper, p1, p2)` (`rhs < 0` or any `coeff < 0`, e.g. `StabCap` / parity odd-set!)
    /// 3. 3-parity odd-cycle triples `(p1, p2, p3)` among top-14 `tight_parity` (`1+1+1=3 -> ceil=2`!)
    /// Returns `Err(used_hom)` ONLY on certified empty-cut infeasibility!
    fn separate_cg_half_cuts(&mut self) -> Result<(), bool> {
        let m = self.act_meta.len();
        if m < 2 {
            return Ok(());
        }

        // Collect up to 40 tightest active cuts (`|slack| < 0.35`), preferring positive dual `y`.
        self.tight_scored.clear();
        for r in 0..m {
            let sl = self.act_slack_f64(r);
            if sl.is_finite() && sl.abs() < 0.35 {
                let yr = self.y[r].max(0.0);
                self.tight_scored.push((yr, sl.max(0.0), r));
            }
        }
        if self.tight_scored.len() < 2 {
            return Ok(());
        }
        self.tight_scored.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let n_tight = self.tight_scored.len().min(40);

        let mut tight_idx = [0usize; 40];
        let mut tight_sl = [0.0f64; 40];
        let mut col_bloom = [0u64; 40];
        let mut tight_upper = [0usize; 12];
        let mut n_upper = 0usize;
        let mut tight_parity = [0usize; 20];
        let mut n_parity = 0usize;

        for k in 0..n_tight {
            let ri = self.tight_scored[k].2;
            tight_idx[k] = ri;
            tight_sl[k] = self.tight_scored[k].1;
            let meta = self.act_meta[ri];
            let s = meta.off as usize;
            let e = s + usize::from(meta.len);
            let mut bm = 0u64;
            let mut has_neg = meta.rhs < 0;
            for j in s..e {
                bm |= 1u64 << (usize::from(self.act_cols[j]) & 63);
                if self.act_coeffs[j] < 0 {
                    has_neg = true;
                }
            }
            col_bloom[k] = bm;
            if has_neg {
                if n_upper < 12 {
                    tight_upper[n_upper] = k;
                    n_upper += 1;
                }
            } else if n_parity < 20 {
                tight_parity[n_parity] = k;
                n_parity += 1;
            }
        }

        // 1. Overlapping tight pairs `(a, b)` with `sl_a + sl_b < 0.95`.
        for a in 0..n_tight {
            let ba = col_bloom[a];
            let sa = tight_sl[a];
            let ra = tight_idx[a];
            for b in (a + 1)..n_tight {
                if sa + tight_sl[b] >= 0.95 || (ba & col_bloom[b]) == 0 {
                    continue;
                }
                let _ = self.try_box_repair_012_cg_subset(&[ra, tight_idx[b]])?;
            }
        }

        // 2. Mixed triples `(upper, p1, p2)` with `sl_sum < 0.95`.
        for ui in 0..n_upper {
            let uk = tight_upper[ui];
            let bu = col_bloom[uk];
            let su = tight_sl[uk];
            let ru = tight_idx[uk];
            for pi1 in 0..n_parity {
                let k1 = tight_parity[pi1];
                if su + tight_sl[k1] >= 0.95 || (bu & col_bloom[k1]) == 0 {
                    continue;
                }
                let r1 = tight_idx[k1];
                let bu1 = bu | col_bloom[k1];
                let su1 = su + tight_sl[k1];
                for pi2 in (pi1 + 1)..n_parity {
                    let k2 = tight_parity[pi2];
                    if su1 + tight_sl[k2] >= 0.95 || (bu1 & col_bloom[k2]) == 0 {
                        continue;
                    }
                    let _ = self.try_box_repair_012_cg_subset(&[ru, r1, tight_idx[k2]])?;
                }
            }
        }

        // 3. 3-parity odd-cycle triples among top 14 tight parity cuts (`1+1+1=3 -> ceil=2`!).
        let np3 = n_parity.min(14);
        for pi1 in 0..np3 {
            let k1 = tight_parity[pi1];
            let b1 = col_bloom[k1];
            let s1 = tight_sl[k1];
            let r1 = tight_idx[k1];
            for pi2 in (pi1 + 1)..np3 {
                let k2 = tight_parity[pi2];
                if s1 + tight_sl[k2] >= 0.95 || (b1 & col_bloom[k2]) == 0 {
                    continue;
                }
                let b12 = b1 | col_bloom[k2];
                let s12 = s1 + tight_sl[k2];
                let r2 = tight_idx[k2];
                for pi3 in (pi2 + 1)..np3 {
                    let k3 = tight_parity[pi3];
                    if s12 + tight_sl[k3] >= 0.95 || (b12 & col_bloom[k3]) == 0 {
                        continue;
                    }
                    let _ = self.try_box_repair_012_cg_subset(&[r1, r2, tight_idx[k3]])?;
                }
            }
        }

        Ok(())
    }

    /// Zero-alloc certification of a floating dual vector `y_src` in exact `i128` (`Q = BOX_Q_SCALE`),
    /// returning the tighter of `.round()` and `.floor()` quantization.
    fn certify_dual_vector(&mut self, y_src: &[f64]) -> Option<VerifiedBoxDual> {
        let m = self.act_meta.len();
        if y_src.len() != m {
            return None;
        }
        let mut max_y = 0.0f64;
        for &yi in y_src {
            if !yi.is_finite() {
                return None;
            }
            if yi > max_y {
                max_y = yi;
            }
        }
        let scale_f = if max_y * (BOX_Q_SCALE as f64) > (BOX_MAX_Y_INT as f64) {
            (BOX_MAX_Y_INT as f64) / max_y
        } else {
            BOX_Q_SCALE as f64
        };
        if !scale_f.is_finite() || scale_f <= 0.0 {
            return None;
        }

        self.y_int_buf.clear();
        for &yi in y_src {
            let q = (yi.max(0.0) * scale_f)
                .round()
                .clamp(0.0, BOX_MAX_Y_INT as f64) as i64;
            self.y_int_buf.push(q);
        }
        let res_round = verify_box_dual_csr_exact_i128(
            self.n_cols,
            &self.act_meta,
            &self.act_cols,
            &self.act_coeffs,
            &self.y_int_buf,
            BOX_Q_SCALE,
            &mut self.s_i128_buf,
            &mut self.rc_i128_buf,
        )?;

        let mut best = res_round;
        if (scale_f - (BOX_Q_SCALE as f64)).abs() < 1e-9 {
            let mut floor_y = [0i64; BOX_MAX_ROWS];
            let mut diff = false;
            for (i, &yi) in y_src.iter().enumerate() {
                let q = (yi.max(0.0) * scale_f)
                    .floor()
                    .clamp(0.0, BOX_MAX_Y_INT as f64) as i64;
                floor_y[i] = q;
                if q != self.y_int_buf[i] {
                    diff = true;
                }
            }
            if diff {
                if let Some(res_floor) = verify_box_dual_csr_exact_i128(
                    self.n_cols,
                    &self.act_meta,
                    &self.act_cols,
                    &self.act_coeffs,
                    &floor_y[..m],
                    BOX_Q_SCALE,
                    &mut self.s_i128_buf,
                    &mut self.rc_alt_i128,
                ) {
                    if res_floor.lb_q > best.lb_q {
                        best = res_floor;
                        std::mem::swap(&mut self.rc_i128_buf, &mut self.rc_alt_i128);
                    }
                }
            }
        }
        Some(best)
    }

    /// Certify a dual vector scaled by an explicit `scale` (`0..=BOX_MAX_Y_INT`) in exact `i128`.
    fn certify_scaled_dual(&mut self, y_src: &[f64], scale: f64) -> Option<VerifiedBoxDual> {
        let m = self.act_meta.len();
        if y_src.len() != m || !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        self.y_int_buf.clear();
        for &yi in y_src {
            if !yi.is_finite() {
                return None;
            }
            let q = (yi.max(0.0) * scale)
                .round()
                .clamp(0.0, BOX_MAX_Y_INT as f64) as i64;
            self.y_int_buf.push(q);
        }
        verify_box_dual_csr_exact_i128(
            self.n_cols,
            &self.act_meta,
            &self.act_cols,
            &self.act_coeffs,
            &self.y_int_buf,
            BOX_Q_SCALE,
            &mut self.s_i128_buf,
            &mut self.rc_i128_buf,
        )
    }

    /// Backwards-compatible wrapper accepting `&[ExternalHomCut]` (delegates to `solve_node_arena`
    /// with `allow_stab_caps = false`).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_node(
        &mut self,
        code: &CsrCode,
        bank2: Option<&Bank2Row>,
        live: &[u64],
        syndrome: &[u64],
        eff_b: usize,
        extra_hom_cuts: &[ExternalHomCut],
        params: BoxDualParams,
    ) -> BoxDualOutcome {
        let mut arena = std::mem::take(&mut self.compat_ext_arena);
        arena.clear();
        for hc in extra_hom_cuts {
            arena.push_cut(&hc.global_cols, hc.rhs);
        }
        let out = self.solve_node_arena(
            code,
            bank2,
            live,
            syndrome,
            eff_b,
            &arena,
            &[],
            &[],
            false,
            params,
        );
        self.compat_ext_arena = arena;
        out
    }

    /// Wave-11 Zero-Alloc Box-Constrained Cutting-Plane Dual Simplex (`G0`–`G6` + `G9b`).
    ///
    /// - `#218` #1: clears outputs (`n_cols`, `loc_to_glob`, `best_rc_i128`, `rc_banned_glob`,
    ///   `rc_forced_glob`) at the very top before ANY early return.
    /// - `G0`: ZERO steady-state heap allocations inside `solve_node_arena`.
    /// - `G4` (`#242` Guard #2): separates `bank2.stab_caps` STRICTLY ONLY when `allow_stab_caps`
    ///   is true, skipping any stabilizer touching `effective_domain_f`, counting `sel_z` strictly
    ///   from `selected` bitboard, and tagging every emitted cut `is_hom = true`.
    /// - `G9b`: checks all `ext_hom_arena` cuts for immediate `deg < rhs` emptiness, seeds only
    ///   short `deg <= 16` external cuts at Round 0 (so `seed_cap = 96` never evicts wide strips!),
    ///   and dynamically separates `ext_hom_arena` in `Sep 1` (`top-16` most violated, `is_hom = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_node_arena(
        &mut self,
        code: &CsrCode,
        bank2: Option<&Bank2Row>,
        live: &[u64],
        syndrome: &[u64],
        eff_b: usize,
        ext_hom_arena: &ExternalHomCutArena,
        selected: &[u64],
        effective_domain_f: &[u64],
        allow_stab_caps: bool,
        params: BoxDualParams,
    ) -> BoxDualOutcome {
        // `#218` #1: ALWAYS clear previous-node outputs before ANY early return!
        self.n_cols = 0;
        self.loc_to_glob.clear();
        self.best_rc_i128.clear();
        self.rc_banned_glob.clear();
        self.rc_forced_glob.clear();

        let n = code.n;
        let m_hx = code.m;
        let nw = n.div_ceil(64);
        let mw = m_hx.div_ceil(64);
        if n == 0 || m_hx == 0 || live.len() < nw || syndrome.len() < mw {
            return BoxDualOutcome::Aborted;
        }
        if self.ensure_workspace(n, m_hx).is_err() {
            return BoxDualOutcome::Aborted;
        }

        // 0. `G4` Immediate entry check on residual Z-Stabilizer Weight-Half Caps (`rem_cap < 0 => Prune`).
        if allow_stab_caps {
            if let Some(bank) = bank2 {
                if !bank.stab_caps.is_empty() && selected.len() >= nw {
                    let has_f = !effective_domain_f.is_empty();
                    for si in 0..bank.stab_caps.len() {
                        let z_cols = bank.stab_caps.stab_cols(si);
                        let drop_q = bank.stab_caps.drop_site[si];
                        if has_f
                            && (z_cols
                                .iter()
                                .any(|&v| bit_is_set(effective_domain_f, v as usize))
                                || (drop_q != u32::MAX
                                    && bit_is_set(effective_domain_f, drop_q as usize)))
                        {
                            continue;
                        }
                        let mut sel_z = 0i32;
                        for &v in z_cols {
                            if bit_is_set(selected, v as usize) {
                                sel_z += 1;
                            }
                        }
                        let rem_cap = i32::from(bank.stab_caps.half_cap[si]) - sel_z;
                        if rem_cap < 0 {
                            return BoxDualOutcome::Pruned {
                                used_hom_cuts: true,
                            };
                        }
                    }
                }
            }
        }

        // 1. Compress active live columns `0..n_cols` (`u16::MAX` guard, `G0`).
        self.glob_to_loc.clear();
        self.glob_to_loc.resize(n, -1);
        self.loc_to_glob.clear();
        for wi in 0..nw {
            let mut w = live[wi];
            let base = wi << 6;
            while w != 0 {
                let q = base + (w.trailing_zeros() as usize);
                w &= w - 1;
                if q < n {
                    let loc = self.loc_to_glob.len();
                    if loc >= usize::from(u16::MAX) {
                        self.loc_to_glob.clear();
                        return BoxDualOutcome::Aborted;
                    }
                    self.glob_to_loc[q] = loc as i32;
                    self.loc_to_glob.push(q as u32);
                }
            }
        }
        let n_cols = self.loc_to_glob.len();
        if n_cols == 0 {
            let syn_nz = has_any_bit_in_prefix(&syndrome[..mw], m_hx);
            if syn_nz {
                return BoxDualOutcome::Pruned {
                    used_hom_cuts: false,
                };
            }
            for ci in 0..ext_hom_arena.len() {
                if ext_hom_arena.rhs[ci] > 0 {
                    return BoxDualOutcome::Pruned {
                        used_hom_cuts: true,
                    };
                }
            }
            return BoxDualOutcome::Survived {
                lb_q: 0,
                used_hom_cuts: false,
                rc_banned_len: 0,
                rc_forced_len: 0,
            };
        }

        if self.init_empty_tableau(n_cols).is_err() {
            return BoxDualOutcome::Aborted;
        }

        let Some(budget_q) = i128::from(BOX_Q_SCALE).checked_mul(i128::from(eff_b as u64)) else {
            return BoxDualOutcome::Aborted;
        };

        // 2. Round-0 seeding (`G3` + `G9b`):
        //    - Check ALL `ext_hom_arena` cuts for immediate `deg < rhs` emptiness (`Pruned { used_hom_cuts: true }`).
        //    - Seed all odd `H_X` checks (immediate `Pruned { used_hom_cuts: false }` if empty!)
        //      + short `deg <= 16` external homology cuts (e.g. Rule-C rows!), sorted by `len asc`,
        //      capped to `params.seed_cap` (`96`), while wide `deg > 16` strips are separated
        //      dynamically in `Sep 1` (unless Round 0 would otherwise be empty!).
        self.cand_cols.clear();
        self.cand_coeffs.clear();
        self.cand_meta.clear();

        for wi in 0..mw {
            let mut sw = syndrome[wi];
            let base = wi << 6;
            while sw != 0 {
                let r = base + (sw.trailing_zeros() as usize);
                sw &= sw - 1;
                if r >= m_hx {
                    break;
                }
                self.sep_sites_u16.clear();
                for &q_u32 in code.hr(r) {
                    let loc = self.glob_to_loc[q_u32 as usize];
                    if loc >= 0 {
                        self.sep_sites_u16.push(loc as u16);
                    }
                }
                if self.sep_sites_u16.is_empty() {
                    return BoxDualOutcome::Pruned {
                        used_hom_cuts: false,
                    };
                }
                self.sep_sites_u16.sort_unstable();
                self.sep_sites_u16.dedup();
                let deg = self.sep_sites_u16.len();
                let off = self.cand_cols.len() as u32;
                let mut h: u64 = 0xCBF2_9CE4_8422_2325;
                h ^= 1u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
                for idx in 0..deg {
                    let c = self.sep_sites_u16[idx];
                    self.cand_cols.push(c);
                    self.cand_coeffs.push(1i16);
                    h ^= u64::from(c);
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                    h ^= 1u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
                self.cand_meta.push(CandMeta {
                    viol: 1.0,
                    off,
                    len: deg as u16,
                    rhs: 1,
                    hash: h,
                    is_hom: false,
                    pinned: true,
                });
            }
        }

        let mut has_wide_ext = false;
        for ci in 0..ext_hom_arena.len() {
            let rhs64 = ext_hom_arena.rhs[ci];
            if rhs64 <= 0 || rhs64 > i64::from(i32::MAX) {
                continue;
            }
            self.sep_sites_u16.clear();
            for &q_u32 in ext_hom_arena.cut_cols(ci) {
                let q = q_u32 as usize;
                if q < n {
                    let loc = self.glob_to_loc[q];
                    if loc >= 0 {
                        self.sep_sites_u16.push(loc as u16);
                    }
                }
            }
            self.sep_sites_u16.sort_unstable();
            self.sep_sites_u16.dedup();
            let deg = self.sep_sites_u16.len();
            if (deg as i64) < rhs64 {
                return BoxDualOutcome::Pruned {
                    used_hom_cuts: true,
                };
            }
            if deg <= 16 {
                let rhs = rhs64 as i32;
                let off = self.cand_cols.len() as u32;
                let mut h: u64 = 0xCBF2_9CE4_8422_2325;
                h ^= (rhs as i64) as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
                for idx in 0..deg {
                    let c = self.sep_sites_u16[idx];
                    self.cand_cols.push(c);
                    self.cand_coeffs.push(1i16);
                    h ^= u64::from(c);
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                    h ^= 1u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
                self.cand_meta.push(CandMeta {
                    viol: rhs as f64,
                    off,
                    len: deg as u16,
                    rhs,
                    hash: h,
                    is_hom: true,
                    pinned: true,
                });
            } else {
                has_wide_ext = true;
            }
        }

        // Edge-case fallback: if `syndrome == 0` and only wide `deg > 16` external cuts exist,
        // seed them in Round 0 so we don't exit prematurely with `lb_q = 0`!
        if self.cand_meta.is_empty() && has_wide_ext {
            for ci in 0..ext_hom_arena.len() {
                let rhs64 = ext_hom_arena.rhs[ci];
                if rhs64 <= 0 || rhs64 > i64::from(i32::MAX) {
                    continue;
                }
                self.sep_sites_u16.clear();
                for &q_u32 in ext_hom_arena.cut_cols(ci) {
                    let q = q_u32 as usize;
                    if q < n {
                        let loc = self.glob_to_loc[q];
                        if loc >= 0 {
                            self.sep_sites_u16.push(loc as u16);
                        }
                    }
                }
                self.sep_sites_u16.sort_unstable();
                self.sep_sites_u16.dedup();
                let deg = self.sep_sites_u16.len();
                if deg > 0 && deg <= usize::from(u16::MAX) {
                    let rhs = rhs64 as i32;
                    let off = self.cand_cols.len() as u32;
                    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
                    h ^= (rhs as i64) as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                    for idx in 0..deg {
                        let c = self.sep_sites_u16[idx];
                        self.cand_cols.push(c);
                        self.cand_coeffs.push(1i16);
                        h ^= u64::from(c);
                        h = h.wrapping_mul(0x0000_0100_0000_01B3);
                        h ^= 1u64;
                        h = h.wrapping_mul(0x0000_0100_0000_01B3);
                    }
                    self.cand_meta.push(CandMeta {
                        viol: rhs as f64,
                        off,
                        len: deg as u16,
                        rhs,
                        hash: h,
                        is_hom: true,
                        pinned: false,
                    });
                }
            }
        }

        if self.cand_meta.is_empty() {
            return BoxDualOutcome::Survived {
                lb_q: 0,
                used_hom_cuts: false,
                rc_banned_len: 0,
                rc_forced_len: 0,
            };
        }

        // Seed up to `seed_cap` (`96`) shortest cuts into Round-0 basis!
        self.cand_order.clear();
        for idx in 0..self.cand_meta.len() {
            self.cand_order.push(idx);
        }
        let cand_meta_ref = &self.cand_meta;
        self.cand_order.sort_unstable_by(|&a, &b| {
            cand_meta_ref[a]
                .len
                .cmp(&cand_meta_ref[b].len)
                .then_with(|| cand_meta_ref[a].hash.cmp(&cand_meta_ref[b].hash))
        });

        let seed_cap = params.seed_cap.clamp(16, BOX_MAX_ROWS.saturating_sub(32));
        let mut seeded = 0usize;
        for pos in 0..self.cand_order.len() {
            if seeded >= seed_cap {
                break;
            }
            let cidx = self.cand_order[pos];
            match self.append_cand_cut(cidx) {
                Ok(true) => seeded += 1,
                Ok(false) => {}
                Err(()) => return BoxDualOutcome::Aborted,
            }
        }
        if self.act_meta.is_empty() {
            return BoxDualOutcome::Survived {
                lb_q: 0,
                used_hom_cuts: false,
                rc_banned_len: 0,
                rc_forced_len: 0,
            };
        }

        // 3. Cutting-plane loop (`0..max_rounds`, NEVER aborting on PivotCap — `G3`!).
        let mut best_lb_q: i128 = i128::MIN;
        let mut best_used_hom = false;
        let mut has_best = false;
        self.best_rc_i128.clear();

        let mut total_pivots = 0usize;
        let mut farkas_buf = [0.0f64; BOX_MAX_ROWS];
        let mut y_snap = [0.0f64; BOX_MAX_ROWS];
        let max_rounds = params.max_rounds.clamp(1, 8);
        // `G9b`-safe `G12-BAIL` (`#266`/`#268` Guard #2): wide external strips enter in Round 1 (`Sep 1a`),
        // so bail after Round 0 ONLY when `ext_hom_arena.is_empty()`, otherwise after Round 1!
        let bail_round = if ext_hom_arena.is_empty() { 0usize } else { 1usize };

        for round in 0..max_rounds {
            let rem_pivs = params.max_total_pivots.saturating_sub(total_pivots);
            if rem_pivs == 0 {
                break;
            }
            let round_cap = if round == 0 {
                params
                    .max_pivots_per_round
                    .min(if ext_hom_arena.is_empty() { 96 } else { 128 })
            } else {
                params.max_pivots_per_round
            };
            let piv_lim = round_cap.min(rem_pivs);
            let (status, pivs_used) =
                match self.run_dual_simplex(piv_lim, eff_b, budget_q, &mut farkas_buf) {
                    Ok(res) => res,
                    Err(()) => break,
                };
            total_pivots = total_pivots.saturating_add(pivs_used);

            match status {
                SimplexStatus::CertifiedPrune { used_hom_cuts } => {
                    return BoxDualOutcome::Pruned { used_hom_cuts };
                }
                SimplexStatus::FarkasRay => {
                    // 4-rung geometric Farkas ladder (`G3`, matching `c19_box_dual_lp.rs:2211-2274`)!
                    let m_cur = self.act_meta.len();
                    let mut fmax = 0.0f64;
                    for r in 0..m_cur {
                        if farkas_buf[r] > fmax {
                            fmax = farkas_buf[r];
                        }
                    }
                    if fmax > 1e-12 && fmax.is_finite() {
                        let max_t = ((BOX_MAX_Y_INT as f64) / (2.0 * (BOX_Q_SCALE as f64))) / fmax;
                        let ladders = [32.0 / fmax, 512.0 / fmax, max_t];
                        let mut y_probe = [0.0f64; BOX_MAX_ROWS];
                        for &t in &ladders {
                            if !t.is_finite() || t <= 0.0 {
                                continue;
                            }
                            for r in 0..m_cur {
                                y_probe[r] = (self.y[r].max(0.0) + t * farkas_buf[r]).max(0.0);
                            }
                            if let Some(ver) =
                                self.certify_scaled_dual(&y_probe[..m_cur], BOX_Q_SCALE as f64)
                            {
                                if ver.lb_q > budget_q {
                                    return BoxDualOutcome::Pruned {
                                        used_hom_cuts: ver.used_hom_cuts,
                                    };
                                }
                                if !has_best || ver.lb_q > best_lb_q {
                                    best_lb_q = ver.lb_q;
                                    best_used_hom = ver.used_hom_cuts;
                                    has_best = true;
                                    self.best_rc_i128.clear();
                                    self.best_rc_i128.extend_from_slice(&self.rc_i128_buf);
                                }
                            }
                        }
                        let pure_scale = ((BOX_MAX_Y_INT / 4) as f64) / fmax;
                        if let Some(ver) =
                            self.certify_scaled_dual(&farkas_buf[..m_cur], pure_scale)
                        {
                            if ver.lb_q > budget_q {
                                return BoxDualOutcome::Pruned {
                                    used_hom_cuts: ver.used_hom_cuts,
                                };
                            }
                            if !has_best || ver.lb_q > best_lb_q {
                                best_lb_q = ver.lb_q;
                                best_used_hom = ver.used_hom_cuts;
                                has_best = true;
                                self.best_rc_i128.clear();
                                self.best_rc_i128.extend_from_slice(&self.rc_i128_buf);
                            }
                        }
                    }
                    // Also certify current `y` before breaking on FarkasRay.
                    y_snap[..m_cur].copy_from_slice(&self.y[..m_cur]);
                    if let Some(ver) = self.certify_dual_vector(&y_snap[..m_cur]) {
                        if ver.lb_q > budget_q {
                            return BoxDualOutcome::Pruned {
                                used_hom_cuts: ver.used_hom_cuts,
                            };
                        }
                        if !has_best || ver.lb_q > best_lb_q {
                            best_lb_q = ver.lb_q;
                            best_used_hom = ver.used_hom_cuts;
                            has_best = true;
                            self.best_rc_i128.clear();
                            self.best_rc_i128.extend_from_slice(&self.rc_i128_buf);
                        }
                    }
                    break;
                }
                SimplexStatus::OptimalOrCap => {}
            }

            // Always verify current dual in exact `i128` (`#175` #4a)!
            let m_cur = self.act_meta.len();
            y_snap[..m_cur].copy_from_slice(&self.y[..m_cur]);
            if let Some(ver) = self.certify_dual_vector(&y_snap[..m_cur]) {
                if ver.lb_q > budget_q {
                    return BoxDualOutcome::Pruned {
                        used_hom_cuts: ver.used_hom_cuts,
                    };
                }
                if !has_best || ver.lb_q > best_lb_q {
                    best_lb_q = ver.lb_q;
                    best_used_hom = ver.used_hom_cuts;
                    has_best = true;
                    self.best_rc_i128.clear();
                    self.best_rc_i128.extend_from_slice(&self.rc_i128_buf);
                }
            }

            if round == bail_round
                && params.bailout_gap_q < i128::MAX
                && (!has_best || budget_q.saturating_sub(best_lb_q) > params.bailout_gap_q)
            {
                break;
            }

            if round + 1 >= max_rounds {
                break;
            }

            // Extract fractional `x_star` and run dynamic separators!
            self.sync_x_star();
            self.cand_cols.clear();
            self.cand_coeffs.clear();
            self.cand_meta.clear();

            // Sep 1a (`G9b`): Dynamic `ExternalHomCutArena` strip separation (top-16 most violated, `is_hom = true`).
            if !ext_hom_arena.is_empty() {
                self.ext_hom_order.clear();
                for ci in 0..ext_hom_arena.len() {
                    let rhs64 = ext_hom_arena.rhs[ci];
                    if rhs64 <= 0 || rhs64 > i64::from(i32::MAX) {
                        continue;
                    }
                    let mut sum_x = 0.0f64;
                    for &q_u32 in ext_hom_arena.cut_cols(ci) {
                        let q = q_u32 as usize;
                        if q < n {
                            let loc = self.glob_to_loc[q];
                            if loc >= 0 {
                                sum_x += self.x_star[loc as usize];
                            }
                        }
                    }
                    let viol = (rhs64 as f64) - sum_x;
                    if viol.is_finite() && viol > BOX_CUT_VIOL_EPS {
                        self.ext_hom_order.push((viol, ci));
                    }
                }
                if !self.ext_hom_order.is_empty() {
                    self.ext_hom_order
                        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let keep = self.ext_hom_order.len().min(16);
                    for idx in 0..keep {
                        let (viol, ci) = self.ext_hom_order[idx];
                        let rhs = ext_hom_arena.rhs[ci] as i32;
                        self.sep_sites_u16.clear();
                        for &q_u32 in ext_hom_arena.cut_cols(ci) {
                            let q = q_u32 as usize;
                            if q < n {
                                let loc = self.glob_to_loc[q];
                                if loc >= 0 {
                                    self.sep_sites_u16.push(loc as u16);
                                }
                            }
                        }
                        self.sep_sites_u16.sort_unstable();
                        self.sep_sites_u16.dedup();
                        let deg = self.sep_sites_u16.len();
                        if deg > 0 && deg <= usize::from(u16::MAX) {
                            let off = self.cand_cols.len() as u32;
                            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
                            h ^= (rhs as i64) as u64;
                            h = h.wrapping_mul(0x0000_0100_0000_01B3);
                            for k in 0..deg {
                                let c = self.sep_sites_u16[k];
                                self.cand_cols.push(c);
                                self.cand_coeffs.push(1i16);
                                h ^= u64::from(c);
                                h = h.wrapping_mul(0x0000_0100_0000_01B3);
                                h ^= 1u64;
                                h = h.wrapping_mul(0x0000_0100_0000_01B3);
                            }
                            let s = off as usize;
                            if self.has_duplicate_act(
                                &self.cand_cols[s..s + deg],
                                &self.cand_coeffs[s..s + deg],
                                rhs,
                                h,
                            ) {
                                self.cand_cols.truncate(s);
                                self.cand_coeffs.truncate(s);
                            } else {
                                self.cand_meta.push(CandMeta {
                                    viol,
                                    off,
                                    len: deg as u16,
                                    rhs,
                                    hash: h,
                                    is_hom: true,
                                    pinned: false,
                                });
                            }
                        }
                    }
                }
            }

            // Sep 1b (`G4` + `#242` Guard #2): Strictly-guarded Residual Z-Stabilizer Weight-Half Caps
            // (`-sum_{v in z cap F} x_v >= -rem_cap`, `is_hom = true`, top-16 most violated)!
            if allow_stab_caps {
                if let Some(bank) = bank2 {
                    if !bank.stab_caps.is_empty() && selected.len() >= nw {
                        let has_f = !effective_domain_f.is_empty();
                        self.stab_cap_order.clear();
                        for si in 0..bank.stab_caps.len() {
                            let z_cols = bank.stab_caps.stab_cols(si);
                            let drop_q = bank.stab_caps.drop_site[si];
                            if has_f
                                && (z_cols
                                    .iter()
                                    .any(|&v| bit_is_set(effective_domain_f, v as usize))
                                    || (drop_q != u32::MAX
                                        && bit_is_set(effective_domain_f, drop_q as usize)))
                            {
                                continue;
                            }
                            let mut sel_z = 0i32;
                            let mut live_z = 0i32;
                            let mut sum_x = 0.0f64;
                            for &v_u32 in z_cols {
                                let v = v_u32 as usize;
                                if bit_is_set(selected, v) {
                                    sel_z += 1;
                                } else {
                                    let loc = self.glob_to_loc[v];
                                    if loc >= 0 {
                                        live_z += 1;
                                        sum_x += self.x_star[loc as usize];
                                    }
                                }
                            }
                            let rem_cap = i32::from(bank.stab_caps.half_cap[si]) - sel_z;
                            if rem_cap < 0 {
                                return BoxDualOutcome::Pruned {
                                    used_hom_cuts: true,
                                };
                            }
                            if live_z > rem_cap && sum_x > (rem_cap as f64) + BOX_CUT_VIOL_EPS {
                                let viol = sum_x - (rem_cap as f64);
                                if viol.is_finite() {
                                    self.stab_cap_order.push((viol, rem_cap, si));
                                }
                            }
                        }
                        if !self.stab_cap_order.is_empty() {
                            self.stab_cap_order.sort_unstable_by(|a, b| {
                                b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2))
                            });
                            let keep = self.stab_cap_order.len().min(16);
                            for idx in 0..keep {
                                let (viol, rem_cap, si) = self.stab_cap_order[idx];
                                self.sep_sites_u16.clear();
                                for &v_u32 in bank.stab_caps.stab_cols(si) {
                                    let v = v_u32 as usize;
                                    if !bit_is_set(selected, v) {
                                        let loc = self.glob_to_loc[v];
                                        if loc >= 0 {
                                            self.sep_sites_u16.push(loc as u16);
                                        }
                                    }
                                }
                                self.sep_sites_u16.sort_unstable();
                                self.sep_sites_u16.dedup();
                                let deg = self.sep_sites_u16.len();
                                if deg > 0 && deg <= usize::from(u16::MAX) {
                                    let rhs = -rem_cap;
                                    let off = self.cand_cols.len() as u32;
                                    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
                                    h ^= (rhs as i64) as u64;
                                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                                    for k in 0..deg {
                                        let c = self.sep_sites_u16[k];
                                        self.cand_cols.push(c);
                                        self.cand_coeffs.push(-1i16);
                                        h ^= u64::from(c);
                                        h = h.wrapping_mul(0x0000_0100_0000_01B3);
                                        h ^= (-1i64) as u64;
                                        h = h.wrapping_mul(0x0000_0100_0000_01B3);
                                    }
                                    let s = off as usize;
                                    if self.has_duplicate_act(
                                        &self.cand_cols[s..s + deg],
                                        &self.cand_coeffs[s..s + deg],
                                        rhs,
                                        h,
                                    ) {
                                        self.cand_cols.truncate(s);
                                        self.cand_coeffs.truncate(s);
                                    } else {
                                        self.cand_meta.push(CandMeta {
                                            viol,
                                            off,
                                            len: deg as u16,
                                            rhs,
                                            hash: h,
                                            is_hom: true,
                                            pinned: false,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Sep 2a: `FullParity` odd-set cuts on all `H_X` rows + collect top-24 active fractional rows (`G6`).
            self.active_hx_rows.clear();
            for r in 0..m_hx {
                let parity = ((syndrome[r >> 6] >> (r & 63)) & 1) as u8;
                let hr = code.hr(r);
                self.sep_sites_u16.clear();
                let mut sum_x = 0.0f64;
                let mut frac_bloom = 0u64;
                for &q_u32 in hr {
                    let loc = self.glob_to_loc[q_u32 as usize];
                    if loc >= 0 {
                        let loc_u = loc as usize;
                        let xv = self.x_star[loc_u].clamp(0.0, 1.0);
                        sum_x += xv;
                        if xv > 0.05 {
                            frac_bloom |= 1u64 << (loc_u & 63);
                        }
                        self.sep_sites_u16.push(loc as u16);
                    }
                }
                if self.sep_sites_u16.is_empty() {
                    continue;
                }
                if sum_x > 0.15 && frac_bloom != 0 {
                    self.active_hx_rows.push((sum_x, frac_bloom, r));
                }
                self.sep_sites_u16.sort_unstable();
                self.sep_sites_u16.dedup();
                let tmp_local = std::mem::take(&mut self.sep_sites_u16);
                self.separate_parity_local(&tmp_local, parity);
                self.sep_sites_u16 = tmp_local;
            }

            // Sep 2b (`G6`): Round-robin `Bank2Row` (`<= 2048` mined 2-row XOR checks).
            if let Some(bank) = bank2 {
                for entry in &bank.entries {
                    let r1 = entry.r1 as usize;
                    let r2 = entry.r2 as usize;
                    let p1 = ((syndrome[r1 >> 6] >> (r1 & 63)) & 1) as u8;
                    let p2 = ((syndrome[r2 >> 6] >> (r2 & 63)) & 1) as u8;
                    self.separate_parity_global(&entry.cols, p1 ^ p2);
                }
            }

            // Sep 2c (`G6`): On-the-fly active fractional 2-row XOR among top-24 `H_X` rows!
            if self.active_hx_rows.len() >= 2 {
                self.active_hx_rows
                    .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                let top_k = self.active_hx_rows.len().min(24);
                for ai in 0..top_k {
                    let (_, ba, r1) = self.active_hx_rows[ai];
                    let p1 = ((syndrome[r1 >> 6] >> (r1 & 63)) & 1) as u8;
                    self.xor_a_u16.clear();
                    for &q_u32 in code.hr(r1) {
                        let loc = self.glob_to_loc[q_u32 as usize];
                        if loc >= 0 {
                            self.xor_a_u16.push(loc as u16);
                        }
                    }
                    self.xor_a_u16.sort_unstable();
                    self.xor_a_u16.dedup();

                    for bi in (ai + 1)..top_k {
                        let (_, bb, r2) = self.active_hx_rows[bi];
                        if (ba & bb) == 0 {
                            continue;
                        }
                        let p2 = ((syndrome[r2 >> 6] >> (r2 & 63)) & 1) as u8;
                        self.xor_b_u16.clear();
                        for &q_u32 in code.hr(r2) {
                            let loc = self.glob_to_loc[q_u32 as usize];
                            if loc >= 0 {
                                self.xor_b_u16.push(loc as u16);
                            }
                        }
                        self.xor_b_u16.sort_unstable();
                        self.xor_b_u16.dedup();

                        // Exact symmetric difference `xor_a_u16 XOR xor_b_u16` into `sep_sites_u16`.
                        self.sep_sites_u16.clear();
                        let (mut ia, mut ib) = (0usize, 0usize);
                        let (la, lb) = (self.xor_a_u16.len(), self.xor_b_u16.len());
                        while ia < la && ib < lb {
                            let va = self.xor_a_u16[ia];
                            let vb = self.xor_b_u16[ib];
                            if va < vb {
                                self.sep_sites_u16.push(va);
                                ia += 1;
                            } else if vb < va {
                                self.sep_sites_u16.push(vb);
                                ib += 1;
                            } else {
                                ia += 1;
                                ib += 1;
                            }
                        }
                        if ia < la {
                            self.sep_sites_u16.extend_from_slice(&self.xor_a_u16[ia..]);
                        }
                        if ib < lb {
                            self.sep_sites_u16.extend_from_slice(&self.xor_b_u16[ib..]);
                        }
                        if !self.sep_sites_u16.is_empty() {
                            let tmp_local = std::mem::take(&mut self.sep_sites_u16);
                            self.separate_parity_local(&tmp_local, p1 ^ p2);
                            self.sep_sites_u16 = tmp_local;
                        }
                    }
                }
            }

            // Sep 3 (`G2`): Full top-40 `col_bloom` `{0, 1/2}`-CG separator (Pairs + Mixed Triples +
            // 3-Parity Odd-Cycle Triples + immediate certified empty-cut infeasibility prune!).
            if let Err(used_hom_cuts) = self.separate_cg_half_cuts() {
                return BoxDualOutcome::Pruned { used_hom_cuts };
            }

            if self.cand_meta.is_empty() {
                break;
            }

            // Pick top-K most violated distinct candidates deterministically (zero copies!).
            self.cand_order.clear();
            for idx in 0..self.cand_meta.len() {
                self.cand_order.push(idx);
            }
            let cand_meta_ref = &self.cand_meta;
            self.cand_order.sort_unstable_by(|&a, &b| {
                cand_meta_ref[b]
                    .viol
                    .total_cmp(&cand_meta_ref[a].viol)
                    .then_with(|| cand_meta_ref[a].len.cmp(&cand_meta_ref[b].len))
                    .then_with(|| cand_meta_ref[a].hash.cmp(&cand_meta_ref[b].hash))
            });

            // Compact non-binding basic slacks if approaching `BOX_MAX_ROWS`.
            let want_add = self.cand_order.len().min(params.max_cuts_per_round);
            if self.act_meta.len() + want_add > BOX_AGE_THRESH {
                if self.compact_basic_slack_rows(1e-5, 2).is_err() {
                    break;
                }
                if self.act_meta.len() + want_add > BOX_MAX_ROWS {
                    if self.compact_basic_slack_rows(1e-4, 0).is_err() {
                        break;
                    }
                }
            }
            if self.act_meta.len() >= BOX_MAX_ROWS {
                break;
            }

            let mut added = 0usize;
            for pos in 0..self.cand_order.len() {
                if added >= params.max_cuts_per_round || self.act_meta.len() >= BOX_MAX_ROWS {
                    break;
                }
                let cidx = self.cand_order[pos];
                match self.append_cand_cut(cidx) {
                    Ok(true) => added += 1,
                    Ok(false) => {}
                    Err(()) => {
                        added = 0;
                        break;
                    }
                }
            }
            if added == 0 {
                break;
            }
        }

        if !has_best {
            return BoxDualOutcome::Aborted;
        }

        // 4. Extract certified `rc_banned` (`r_q[j] > gap_q`) and `rc_forced` (`r_q[j] < -gap_q`).
        let Some(gap_q) = budget_q.checked_sub(best_lb_q) else {
            return BoxDualOutcome::Aborted;
        };
        if gap_q < 0 {
            return BoxDualOutcome::Pruned {
                used_hom_cuts: best_used_hom,
            };
        }
        let neg_gap_q = match gap_q.checked_neg() {
            Some(v) => v,
            None => return BoxDualOutcome::Aborted,
        };

        self.rc_banned_glob.clear();
        self.rc_forced_glob.clear();
        for (loc, &rj) in self.best_rc_i128.iter().enumerate() {
            if rj > gap_q {
                self.rc_banned_glob.push(self.loc_to_glob[loc]);
            } else if rj < neg_gap_q {
                self.rc_forced_glob.push(self.loc_to_glob[loc]);
            }
        }

        // 5. Immediate zero-alloc `rc_forced` scratch refutation cascade (`#174` §3.1 #4 + `#175` #4b).
        if !self.rc_forced_glob.is_empty() {
            let cascade_pruned = run_rc_forced_refutation_cascade_zero_alloc(
                code,
                live,
                syndrome,
                eff_b,
                &self.rc_banned_glob,
                &self.rc_forced_glob,
                &mut self.cascade_live,
                &mut self.cascade_syn,
                &mut self.cascade_forced_seen,
            );
            if cascade_pruned {
                return BoxDualOutcome::Pruned {
                    used_hom_cuts: best_used_hom,
                };
            }
        }

        BoxDualOutcome::Survived {
            lb_q: best_lb_q,
            used_hom_cuts: best_used_hom,
            rc_banned_len: self.rc_banned_glob.len(),
            rc_forced_len: self.rc_forced_glob.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Wave-10C + Wave-11 Soundness & Unit Test Suite
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::{BitVec, Sector, SectorProblem};

    fn make_csr_from_rows(n: usize, hx_rows: &[Vec<usize>]) -> CsrCode {
        let checks: Vec<BitVec> = hx_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let prob = SectorProblem {
            label: "box_dual_test".into(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    fn make_csr_with_stabs(
        n: usize,
        hx_rows: &[Vec<usize>],
        hz_rows: &[Vec<usize>],
        anchor_site: usize,
    ) -> CsrCode {
        let checks: Vec<BitVec> = hx_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let stabilizers: Vec<BitVec> = hz_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let prob = SectorProblem {
            label: "box_dual_stab_test".into(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers,
            anchor_site,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    /// Brute-force exact minimum weight over all `2^n` assignments on `live` matching `syndrome`.
    fn brute_force_min_weight(
        code: &CsrCode,
        live_mask: u32,
        syn_mask: u32,
    ) -> (Option<usize>, Vec<u32>) {
        let n = code.n;
        let m = code.m;
        let mut min_w: Option<usize> = None;
        let mut all_sols: Vec<u32> = Vec::new();
        for x in 0u32..(1u32 << n) {
            if (x & !live_mask) != 0 {
                continue;
            }
            let mut s = 0u32;
            for r in 0..m {
                let mut p = 0u32;
                for &q in code.hr(r) {
                    p ^= (x >> q) & 1;
                }
                if p != 0 {
                    s |= 1u32 << r;
                }
            }
            if s == syn_mask {
                let w = x.count_ones() as usize;
                min_w = Some(min_w.map_or(w, |cur| cur.min(w)));
                all_sols.push(x);
            }
        }
        (min_w, all_sols)
    }

    #[test]
    fn test_w10_ceil_div2_i64_exhaustive_signs() {
        let cases = [
            (-5, -2),
            (-4, -2),
            (-3, -1),
            (-2, -1),
            (-1, 0),
            (0, 0),
            (1, 1),
            (2, 1),
            (3, 2),
            (4, 2),
            (5, 3),
            (i64::MIN, i64::MIN / 2),
            (i64::MAX, i64::MAX / 2 + 1),
        ];
        for (inp, exp) in cases {
            assert_eq!(ceil_div2_i64(inp), exp, "ceil_div2_i64({inp}) failed");
        }
    }

    #[test]
    fn test_w10_verify_box_dual_exact_i128_guards_and_boundary() {
        let mut s_buf = Vec::new();
        let mut rc_buf = Vec::new();

        // 1. Reject duplicate / unsorted column indices (`#175` #4a).
        let bad_dup = SparseCut {
            cols: vec![1, 1],
            coeffs: vec![1, 1],
            rhs: 1,
            hash: 0,
            is_hom: false,
        };
        assert!(verify_box_dual_exact_i128(3, &[bad_dup], &[1024], BOX_Q_SCALE, &mut s_buf, &mut rc_buf).is_none());

        let bad_unsorted = SparseCut {
            cols: vec![2, 1],
            coeffs: vec![1, 1],
            rhs: 1,
            hash: 0,
            is_hom: false,
        };
        assert!(verify_box_dual_exact_i128(3, &[bad_unsorted], &[0], BOX_Q_SCALE, &mut s_buf, &mut rc_buf).is_none());

        let bad_zero_coef = SparseCut {
            cols: vec![0, 2],
            coeffs: vec![1, 0],
            rhs: 1,
            hash: 0,
            is_hom: false,
        };
        assert!(verify_box_dual_exact_i128(3, &[bad_zero_coef], &[512], BOX_Q_SCALE, &mut s_buf, &mut rc_buf).is_none());

        let bad_oob = SparseCut {
            cols: vec![3],
            coeffs: vec![1],
            rhs: 1,
            hash: 0,
            is_hom: false,
        };
        assert!(verify_box_dual_exact_i128(3, &[bad_oob], &[512], BOX_Q_SCALE, &mut s_buf, &mut rc_buf).is_none());

        // 2. Reject negative or oversized `y_int`.
        let ok_cut = SparseCut::new(vec![0, 1], vec![1, 1], 1, false).unwrap();
        assert!(verify_box_dual_exact_i128(2, &[ok_cut.clone()], &[-1], BOX_Q_SCALE, &mut s_buf, &mut rc_buf).is_none());
        assert!(verify_box_dual_exact_i128(2, &[ok_cut], &[BOX_MAX_Y_INT + 1], BOX_Q_SCALE, &mut s_buf, &mut rc_buf).is_none());

        // 3. Boundary test: `d_q == 1024 * B` survives, `d_q == 1024 * B + 1` prunes!
        let c_two = SparseCut::new(vec![0, 1], vec![1, 1], 2, false).unwrap();
        let v_eq = verify_box_dual_exact_i128(2, &[c_two], &[1024], BOX_Q_SCALE, &mut s_buf, &mut rc_buf).unwrap();
        assert_eq!(v_eq.lb_q, 2 * i128::from(BOX_Q_SCALE));
        assert!(!(v_eq.lb_q > 2 * i128::from(BOX_Q_SCALE)));

        let c_three = SparseCut::new(vec![0, 1], vec![1, 1], 3, true).unwrap();
        let v_gt = verify_box_dual_exact_i128(2, &[c_three], &[1025], BOX_Q_SCALE, &mut s_buf, &mut rc_buf).unwrap();
        assert!(v_gt.used_hom_cuts);
        assert_eq!(v_gt.lb_q, 3 * i128::from(BOX_Q_SCALE) + 1);
    }

    #[test]
    fn test_w10_compact_basic_slack_rows_preserves_exact_inverse() {
        let mut sc = BoxDualScratch::default();
        sc.ensure_workspace(4, 4).unwrap();
        sc.init_empty_tableau(4).unwrap();
        sc.cand_cols.clear();
        sc.cand_coeffs.clear();
        sc.cand_meta.clear();
        sc.push_cand_cut(1.0, &[0, 1], &[1, 1], 1, false, false);
        sc.push_cand_cut(1.0, &[1, 2], &[1, 1], 1, false, false);
        sc.push_cand_cut(1.0, &[0, 1, 2, 3], &[1, 1, 1, 1], 1, false, false);
        sc.push_cand_cut(1.0, &[2, 3], &[1, 1], 1, false, false);
        for i in 0..sc.cand_meta.len() {
            sc.append_cand_cut(i).unwrap();
        }
        let mut farkas = [0.0f64; BOX_MAX_ROWS];
        let (st, _) = sc.run_dual_simplex(64, 10, 10 * 1024, &mut farkas).unwrap();
        assert_eq!(st, SimplexStatus::OptimalOrCap);

        let before_m = sc.act_meta.len();
        let dropped = sc.compact_basic_slack_rows(1e-4, 0).unwrap();
        assert!(dropped >= 1, "expected at least 1 redundant basic slack compacted");
        let m = sc.act_meta.len();
        assert_eq!(m, before_m - dropped);

        // Independently assemble `B` and verify `inv_b * B == I` to `< 1e-10`!
        let mut b_mat = vec![0.0f64; m * m];
        for (col_p, &var) in sc.basis.iter().enumerate() {
            if var < sc.n_cols {
                for r in 0..m {
                    let (cols, coeffs) = sc.act_slice(r);
                    if let Ok(pos) = cols.binary_search(&(var as u16)) {
                        b_mat[r * m + col_p] = f64::from(coeffs[pos]);
                    }
                }
            } else {
                let sr = var - sc.n_cols;
                b_mat[sr * m + col_p] = -1.0;
            }
        }
        for i in 0..m {
            for j in 0..m {
                let mut prod = 0.0;
                for k in 0..m {
                    prod += sc.inv_b[i * BOX_MAX_ROWS + k] * b_mat[k * m + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (prod - expected).abs() < 1e-10,
                    "inv_b * B mismatch at ({i},{j}): got {prod}, exp {expected}"
                );
            }
        }
    }

    #[test]
    fn test_w10_nan_inf_fail_closed_abort() {
        let mut sc = BoxDualScratch::default();
        sc.ensure_workspace(2, 1).unwrap();
        sc.init_empty_tableau(2).unwrap();
        sc.cand_cols.clear();
        sc.cand_coeffs.clear();
        sc.cand_meta.clear();
        sc.push_cand_cut(1.0, &[0, 1], &[1, 1], 1, false, false);
        sc.append_cand_cut(0).unwrap();

        sc.inv_b[0] = f64::NAN;
        assert!(sc.recompute_dual_and_rc(true).is_err());
        assert!(sc.recompute_dual_and_rc(false).is_err());
        assert!(sc.certify_dual_vector(&[f64::NAN]).is_none());
        assert!(sc.certify_dual_vector(&[f64::INFINITY]).is_none());
        assert!(sc.certify_dual_vector(&[f64::NEG_INFINITY]).is_none());
    }

    #[test]
    fn test_w10_rc_forced_refutation_cascade_guard_4b() {
        let code = make_csr_from_rows(3, &[vec![0, 1], vec![1, 2]]);
        let live = [0b111u64];
        let syn = [0b11u64 | (1u64 << 63)];
        let mut sl = Vec::new();
        let mut ss = Vec::new();
        assert!(!run_rc_forced_refutation_cascade(
            &code, &live, &syn, 1, &[], &[1, 1], &mut sl, &mut ss,
        ));
        assert!(run_rc_forced_refutation_cascade(
            &code, &live, &syn, 1, &[], &[0], &mut sl, &mut ss,
        ));

        let code4 = make_csr_from_rows(4, &[vec![0, 1], vec![1, 2], vec![2, 3]]);
        let live4 = [0b1111u64];
        let syn4 = [0b101u64];
        assert!(run_rc_forced_refutation_cascade(
            &code4, &live4, &syn4, 1, &[0, 3], &[1], &mut sl, &mut ss,
        ));
        assert!(!run_rc_forced_refutation_cascade(
            &code4, &live4, &syn4, 2, &[0, 3], &[1], &mut sl, &mut ss,
        ));
    }

    #[test]
    fn test_w10_box_dual_exhaustive_2n() {
        let mut rng: u64 = 0xCAFE_BABE_10C0_2026;
        let mut scratch = BoxDualScratch::default();
        let params = BoxDualParams::default();

        let mut total_cases = 0usize;
        let mut total_prunes = 0usize;
        let mut total_rc_banned = 0usize;
        let mut total_rc_forced = 0usize;

        for inst in 0..300 {
            let n = 6 + ((lcg_next(&mut rng) as usize) % 7);
            let m = 4 + ((lcg_next(&mut rng) as usize) % 7);
            let mut rows = Vec::with_capacity(m);
            for _ in 0..m {
                let mut row = Vec::new();
                for q in 0..n {
                    if (lcg_next(&mut rng) % 100) < 42 {
                        row.push(q);
                    }
                }
                if row.len() < 2 {
                    let a = (lcg_next(&mut rng) as usize) % n;
                    let b = (a + 1 + ((lcg_next(&mut rng) as usize) % (n - 1))) % n;
                    row = if a < b { vec![a, b] } else { vec![b, a] };
                }
                rows.push(row);
            }
            let code = make_csr_from_rows(n, &rows);
            let bank2 = Bank2Row::mine_2row_xor(&code, 64);

            for e in &bank2.entries {
                let mut mask = 0u32;
                for &q in code.hr(e.r1 as usize) {
                    mask ^= 1u32 << q;
                }
                for &q in code.hr(e.r2 as usize) {
                    mask ^= 1u32 << q;
                }
                let mut emask = 0u32;
                for &q in &e.cols {
                    emask |= 1u32 << q;
                }
                assert_eq!(mask, emask, "Bank2Row XOR mismatch on inst {inst}");
            }

            for probe in 0..4 {
                let full_mask = (1u32 << n) - 1;
                let live_mask = if probe == 0 {
                    full_mask
                } else {
                    let mut lm = 0u32;
                    for q in 0..n {
                        if (lcg_next(&mut rng) % 100) < 80 {
                            lm |= 1u32 << q;
                        }
                    }
                    if lm == 0 { full_mask } else { lm }
                };
                let syn_mask = ((lcg_next(&mut rng) as u32) & ((1u32 << m) - 1)).max(1);
                let (min_w, all_sols) = brute_force_min_weight(&code, live_mask, syn_mask);

                let eff_b = match min_w {
                    Some(w) if probe % 2 == 0 => w,
                    Some(w) => w.saturating_sub(1).max(1),
                    None => 1 + ((lcg_next(&mut rng) as usize) % 4),
                };

                let live_words = [u64::from(live_mask)];
                let syn_words = [u64::from(syn_mask)];

                let out = scratch.solve_node(
                    &code,
                    Some(&bank2),
                    &live_words,
                    &syn_words,
                    eff_b,
                    &[],
                    params,
                );
                total_cases += 1;

                let valid_sols: Vec<u32> = all_sols
                    .iter()
                    .copied()
                    .filter(|&x| (x.count_ones() as usize) <= eff_b)
                    .collect();

                match out {
                    BoxDualOutcome::Pruned { used_hom_cuts } => {
                        assert!(!used_hom_cuts);
                        assert!(
                            valid_sols.is_empty(),
                            "UNSOUND PRUNE on inst={inst} probe={probe} n={n} m={m} eff_b={eff_b}: found valid sol {:#b}",
                            valid_sols[0]
                        );
                        total_prunes += 1;
                    }
                    BoxDualOutcome::Survived {
                        lb_q,
                        used_hom_cuts,
                        rc_banned_len,
                        rc_forced_len,
                    } => {
                        assert!(!used_hom_cuts);
                        if let Some(mw) = min_w {
                            assert!(
                                lb_q <= i128::from(BOX_Q_SCALE) * i128::from(mw as u64),
                                "UNSOUND LB on inst={inst} probe={probe}: lb_q={lb_q} > 1024 * min_w({mw})"
                            );
                        }
                        for &q in &scratch.rc_banned_glob {
                            for &sol in &valid_sols {
                                assert_eq!((sol >> q) & 1, 0);
                            }
                        }
                        for &q in &scratch.rc_forced_glob {
                            for &sol in &valid_sols {
                                assert_eq!((sol >> q) & 1, 1);
                            }
                        }
                        total_rc_banned += rc_banned_len;
                        total_rc_forced += rc_forced_len;
                    }
                    BoxDualOutcome::Aborted => {}
                }
            }
        }

        assert_eq!(total_cases, 1200);
        assert!(total_prunes > 50);
        assert!(total_rc_banned > 0 || total_rc_forced > 0);
    }

    #[test]
    fn test_w10_box_dual_cg_half_and_hom_cut_soundness() {
        let code = make_csr_from_rows(
            6,
            &[
                vec![0, 1],
                vec![1, 2],
                vec![0, 2],
                vec![3, 4],
                vec![4, 5],
                vec![3, 5],
            ],
        );
        let live = [0b11_1111u64];
        let syn = [0b11_1111u64];
        let mut sc = BoxDualScratch::default();
        let out = sc.solve_node(&code, None, &live, &syn, 3, &[], BoxDualParams::default());
        assert_eq!(out, BoxDualOutcome::Pruned { used_hom_cuts: false });

        let code2 = make_csr_from_rows(4, &[vec![0, 1], vec![2, 3]]);
        let live2 = [0b1111u64];
        let syn2 = [0b01u64];
        let hom_cut = ExternalHomCut {
            global_cols: vec![0, 1, 2, 3],
            rhs: 2,
        };
        let out_hom = sc.solve_node(
            &code2,
            None,
            &live2,
            &syn2,
            1,
            &[hom_cut],
            BoxDualParams::default(),
        );
        assert_eq!(out_hom, BoxDualOutcome::Pruned { used_hom_cuts: true });

        // `#218` #1 regression: reusing `BoxDualScratch` across zero-syndrome or empty-live nodes.
        let _ = sc.solve_node(&code2, None, &live2, &syn2, 2, &[], BoxDualParams::default());
        assert!(!sc.best_rc_i128().is_empty());
        let out_zero_syn =
            sc.solve_node(&code2, None, &live2, &[0u64], 2, &[], BoxDualParams::default());
        assert_eq!(
            out_zero_syn,
            BoxDualOutcome::Survived {
                lb_q: 0,
                used_hom_cuts: false,
                rc_banned_len: 0,
                rc_forced_len: 0,
            }
        );
        assert!(sc.best_rc_i128().is_empty());
        let _ = sc.solve_node(&code2, None, &live2, &syn2, 2, &[], BoxDualParams::default());
        let out_empty_live =
            sc.solve_node(&code2, None, &[0u64], &[0u64], 2, &[], BoxDualParams::default());
        assert!(matches!(out_empty_live, BoxDualOutcome::Survived { .. }));
        assert!(sc.best_rc_i128().is_empty() && sc.loc_to_glob().is_empty());
    }

    #[test]
    fn test_w10_box_dual_gross_144_witness_preservation() {
        let (l, m_tor) = (12usize, 6usize);
        let lm = l * m_tor;
        let n = 2 * lm;
        let idx = |blk: usize, x: usize, y: usize| blk * lm + (x % l) * m_tor + (y % m_tor);

        let mut hx = Vec::with_capacity(lm);
        let mut hz = Vec::with_capacity(lm);
        for x in 0..l {
            for y in 0..m_tor {
                let mut rx = vec![
                    idx(0, (x + 3) % l, y),
                    idx(0, x, (y + 1) % m_tor),
                    idx(0, x, (y + 2) % m_tor),
                    idx(1, x, (y + 3) % m_tor),
                    idx(1, (x + 1) % l, y),
                    idx(1, (x + 2) % l, y),
                ];
                rx.sort_unstable();
                hx.push(rx);

                let mut rz = vec![
                    idx(0, x, (y + m_tor - 3) % m_tor),
                    idx(0, (x + l - 1) % l, y),
                    idx(0, (x + l - 2) % l, y),
                    idx(1, (x + l - 3) % l, y),
                    idx(1, x, (y + m_tor - 1) % m_tor),
                    idx(1, x, (y + m_tor - 2) % m_tor),
                ];
                rz.sort_unstable();
                hz.push(rz);
            }
        }
        let code = make_csr_from_rows(n, &hx);
        let bank2 = Bank2Row::mine_2row_xor(&code, BANK2ROW_MAX_CUTS);
        assert!(bank2.entries.len() >= 100);

        let mut witness: Vec<usize> = hz[0].clone();
        witness.extend_from_slice(&hz[6 * m_tor + 3]);
        witness.sort_unstable();
        witness.dedup();
        assert_eq!(witness.len(), 12);

        let nw = n.div_ceil(64);
        let mw = code.m.div_ceil(64);
        let mut scratch = BoxDualScratch::default();
        let params = BoxDualParams::default();
        for k in 1..witness.len() {
            let prefix = &witness[..k];
            let rem = &witness[k..];
            let eff_b = rem.len();
            let mut live = vec![!0u64; nw];
            let rem_bits = n & 63;
            if rem_bits != 0 {
                live[nw - 1] &= (1u64 << rem_bits) - 1;
            }
            let mut syn = vec![0u64; mw];
            for &q in prefix {
                live[q >> 6] &= !(1u64 << (q & 63));
                for &r in code.vc(q) {
                    syn[(r as usize) >> 6] ^= 1u64 << ((r as usize) & 63);
                }
            }
            let out = scratch.solve_node(&code, Some(&bank2), &live, &syn, eff_b, &[], params);
            match out {
                BoxDualOutcome::Pruned { .. } => {
                    panic!("UNSOUND PRUNE on Gross [[144,12,12]] witness prefix k={k}");
                }
                BoxDualOutcome::Survived { lb_q, .. } => {
                    assert!(lb_q <= i128::from(BOX_Q_SCALE) * i128::from(eff_b as u64));
                    for &b in &scratch.rc_banned_glob {
                        assert!(!rem.contains(&(b as usize)));
                    }
                    for &f in &scratch.rc_forced_glob {
                        assert!(rem.contains(&(f as usize)));
                    }
                }
                BoxDualOutcome::Aborted => {}
            }
        }
    }

    // -----------------------------------------------------------------------
    // Wave-11 Mandatory Verification & Soundness Tests (`turnkey_w11` §4)
    // -----------------------------------------------------------------------

    #[test]
    fn test_w11_box_dual_zero_alloc_steady_state() {
        // Gross `[[144,12,12]]` WITH Z-stabilizers + wide & narrow `ExternalHomCutArena` cuts:
        // assert capacity() of EVERY Vec in `BoxDualScratch` & `ExternalHomCutArena` is strictly
        // unchanged across 20 post-warmup `solve_node_arena` calls (ZERO heap allocations!).
        let (l, m_tor) = (12usize, 6usize);
        let lm = l * m_tor;
        let n = 2 * lm;
        let idx = |blk: usize, x: usize, y: usize| blk * lm + (x % l) * m_tor + (y % m_tor);

        let mut hx = Vec::with_capacity(lm);
        let mut hz = Vec::with_capacity(lm);
        for x in 0..l {
            for y in 0..m_tor {
                let mut rx = vec![
                    idx(0, (x + 3) % l, y),
                    idx(0, x, (y + 1) % m_tor),
                    idx(0, x, (y + 2) % m_tor),
                    idx(1, x, (y + 3) % m_tor),
                    idx(1, (x + 1) % l, y),
                    idx(1, (x + 2) % l, y),
                ];
                rx.sort_unstable();
                hx.push(rx);

                let mut rz = vec![
                    idx(0, x, (y + m_tor - 3) % m_tor),
                    idx(0, (x + l - 1) % l, y),
                    idx(0, (x + l - 2) % l, y),
                    idx(1, (x + l - 3) % l, y),
                    idx(1, x, (y + m_tor - 1) % m_tor),
                    idx(1, x, (y + m_tor - 2) % m_tor),
                ];
                rz.sort_unstable();
                hz.push(rz);
            }
        }
        let code = make_csr_with_stabs(n, &hx, &hz, 0);
        let bank2 = Bank2Row::mine_2row_xor(&code, BANK2ROW_MAX_CUTS);
        assert!(bank2.stab_caps.len() >= 60);

        let nw = n.div_ceil(64);
        let mw = code.m.div_ceil(64);
        let mut scratch = BoxDualScratch::default();
        let mut arena = ExternalHomCutArena::default();
        let params = BoxDualParams::default();

        let cap_snap = |sc: &BoxDualScratch, ar: &ExternalHomCutArena| -> Vec<usize> {
            vec![
                sc.glob_to_loc.capacity(),
                sc.loc_to_glob.capacity(),
                sc.act_cols.capacity(),
                sc.act_coeffs.capacity(),
                sc.act_meta.capacity(),
                sc.act_cols_tmp.capacity(),
                sc.act_coeffs_tmp.capacity(),
                sc.cand_cols.capacity(),
                sc.cand_coeffs.capacity(),
                sc.cand_meta.capacity(),
                sc.cand_order.capacity(),
                sc.ext_hom_order.capacity(),
                sc.stab_cap_order.capacity(),
                sc.basis.capacity(),
                sc.nb_state.capacity(),
                sc.cost.capacity(),
                sc.inv_b.capacity(),
                sc.y.capacity(),
                sc.rc.capacity(),
                sc.x_b.capacity(),
                sc.x_star.capacity(),
                sc.alpha.capacity(),
                sc.d_col.capacity(),
                sc.bfrt_cands.capacity(),
                sc.y_int_buf.capacity(),
                sc.s_i128_buf.capacity(),
                sc.rc_i128_buf.capacity(),
                sc.rc_alt_i128.capacity(),
                sc.best_rc_i128.capacity(),
                sc.sep_sites_u16.capacity(),
                sc.xor_a_u16.capacity(),
                sc.xor_b_u16.capacity(),
                sc.active_hx_rows.capacity(),
                sc.cg_mark.capacity(),
                sc.cg_is_upper.capacity(),
                sc.cg_acc.capacity(),
                sc.cg_touched.capacity(),
                sc.tight_scored.capacity(),
                sc.rc_banned_glob.capacity(),
                sc.rc_forced_glob.capacity(),
                sc.cascade_live.capacity(),
                sc.cascade_syn.capacity(),
                sc.cascade_forced_seen.capacity(),
                ar.cols.capacity(),
                ar.off.capacity(),
                ar.rhs.capacity(),
            ]
        };

        // Pre-warm arena with 4 wide strips (each 24 cols) so arena capacity is settled.
        let mut strip_buf: Vec<u32> = Vec::with_capacity(24);
        let fill_arena = |ar: &mut ExternalHomCutArena, shift: usize, buf: &mut Vec<u32>| {
            ar.clear();
            for s in 0..4 {
                buf.clear();
                for k in 0..24 {
                    buf.push(((shift + s * 24 + k) % n) as u32);
                }
                buf.sort_unstable();
                buf.dedup();
                ar.push_cut(buf, 1);
            }
        };

        let mut rng: u64 = 0x11_2026_CAFE_F00Du64;
        let mut live = vec![0u64; nw];
        let mut selected = vec![0u64; nw];
        let mut syn = vec![0u64; mw];
        let mut caps_after_warmup: Vec<usize> = Vec::new();

        for iter in 0..22 {
            live.fill(!0u64);
            mask_tail_words(&mut live, n);
            selected.fill(0u64);
            syn.fill(0u64);
            for _ in 0..4 {
                let q = (lcg_next(&mut rng) as usize) % n;
                if ((selected[q >> 6] >> (q & 63)) & 1) == 0 {
                    selected[q >> 6] |= 1u64 << (q & 63);
                    live[q >> 6] &= !(1u64 << (q & 63));
                    for &r in code.vc(q) {
                        syn[(r as usize) >> 6] ^= 1u64 << ((r as usize) & 63);
                    }
                }
            }
            fill_arena(&mut arena, iter * 7, &mut strip_buf);
            let _ = scratch.solve_node_arena(
                &code,
                Some(&bank2),
                &live,
                &syn,
                8,
                &arena,
                &selected,
                &[],
                true,
                params,
            );
            if iter == 1 {
                caps_after_warmup = cap_snap(&scratch, &arena);
            } else if iter >= 2 {
                assert_eq!(
                    cap_snap(&scratch, &arena),
                    caps_after_warmup,
                    "ZERO-ALLOC VIOLATION at steady-state call iter={iter}!"
                );
            }
        }
    }

    #[test]
    fn test_w11_incremental_simplex_bfrt_and_8piv_prune() {
        // 1. Round-robin `Bank2Row` 100% row coverage on `m = 400` synthetic code (`G6`)!
        let m_big = 400usize;
        let n_big = 400usize;
        let mut rows_big = Vec::with_capacity(m_big);
        for r in 0..m_big {
            let mut row = vec![r, (r + 1) % n_big, (r + 2) % n_big, (r + 5) % n_big];
            row.sort_unstable();
            row.dedup();
            rows_big.push(row);
        }
        let code_big = make_csr_from_rows(n_big, &rows_big);
        let bank_big = Bank2Row::mine_2row_xor(&code_big, BANK2ROW_MAX_CUTS);
        assert!(bank_big.entries.len() >= 400);
        let mut covered = vec![false; m_big];
        for e in &bank_big.entries {
            covered[e.r1 as usize] = true;
            covered[e.r2 as usize] = true;
        }
        let cov_cnt = covered.iter().filter(|&&c| c).count();
        assert_eq!(
            cov_cnt, m_big,
            "Round-robin Bank2Row MUST cover 100% of rows on m={m_big} (covered {cov_cnt})"
        );

        // 2. 1,000+ exhaustive `2^n` checks exercising incremental `x_b`/`y`/`rc`, BFRT last-cand
        //    guard, 32-piv repair, 8-piv early prune, 4-rung Farkas ladder, 3-parity odd-cycle CG
        //    triples, mixed triples, empty-cut infeasibility prune, and `G9b` dynamic external cuts!
        let mut rng: u64 = 0xBEEF_1111_F00D_2026;
        let mut sc = BoxDualScratch::default();
        let params = BoxDualParams::default();
        let mut arena = ExternalHomCutArena::default();

        let mut checked = 0usize;
        let mut pruned = 0usize;
        for inst in 0..250 {
            let n = 6 + ((lcg_next(&mut rng) as usize) % 7);
            let m = 5 + ((lcg_next(&mut rng) as usize) % 8);
            let mut rows = Vec::with_capacity(m);
            for _ in 0..m {
                let mut row = Vec::new();
                for q in 0..n {
                    if (lcg_next(&mut rng) % 100) < 38 {
                        row.push(q);
                    }
                }
                if row.len() < 2 {
                    let a = (lcg_next(&mut rng) as usize) % n;
                    let b = (a + 1 + ((lcg_next(&mut rng) as usize) % (n - 1))) % n;
                    row = if a < b { vec![a, b] } else { vec![b, a] };
                }
                rows.push(row);
            }
            let code = make_csr_from_rows(n, &rows);
            let bank2 = Bank2Row::mine_2row_xor(&code, 128);

            for probe in 0..4 {
                let full_mask = (1u32 << n) - 1;
                let mut live_mask = full_mask;
                if probe > 0 {
                    live_mask = 0;
                    for q in 0..n {
                        if (lcg_next(&mut rng) % 100) < 82 {
                            live_mask |= 1u32 << q;
                        }
                    }
                    if live_mask == 0 {
                        live_mask = full_mask;
                    }
                }
                let syn_mask = ((lcg_next(&mut rng) as u32) & ((1u32 << m) - 1)).max(1);
                let (min_w, all_sols) = brute_force_min_weight(&code, live_mask, syn_mask);
                let eff_b = match min_w {
                    Some(w) if probe % 2 == 0 => w,
                    Some(w) => w.saturating_sub(1).max(1),
                    None => 1 + ((lcg_next(&mut rng) as usize) % 4),
                };

                arena.clear();
                let out = sc.solve_node_arena(
                    &code,
                    Some(&bank2),
                    &[u64::from(live_mask)],
                    &[u64::from(syn_mask)],
                    eff_b,
                    &arena,
                    &[0u64],
                    &[],
                    false,
                    params,
                );
                checked += 1;

                let valid_sols: Vec<u32> = all_sols
                    .iter()
                    .copied()
                    .filter(|&x| (x.count_ones() as usize) <= eff_b)
                    .collect();

                match out {
                    BoxDualOutcome::Pruned { used_hom_cuts } => {
                        assert!(!used_hom_cuts);
                        assert!(
                            valid_sols.is_empty(),
                            "UNSOUND W11 PRUNE inst={inst} probe={probe} eff_b={eff_b}"
                        );
                        pruned += 1;
                    }
                    BoxDualOutcome::Survived {
                        lb_q,
                        used_hom_cuts,
                        ..
                    } => {
                        assert!(!used_hom_cuts);
                        if let Some(mw) = min_w {
                            assert!(lb_q <= i128::from(BOX_Q_SCALE) * i128::from(mw as u64));
                        }
                        for &q in &sc.rc_banned_glob {
                            for &sol in &valid_sols {
                                assert_eq!((sol >> q) & 1, 0);
                            }
                        }
                        for &q in &sc.rc_forced_glob {
                            for &sol in &valid_sols {
                                assert_eq!((sol >> q) & 1, 1);
                            }
                        }
                    }
                    BoxDualOutcome::Aborted => {}
                }
            }
        }
        assert_eq!(checked, 1000);
        assert!(pruned > 50);

        // 3. `G9b` non-eviction test: 110 odd checks + 1 wide `deg = 24` ExternalHomCut (`rhs = 2`):
        //    even with `seed_cap = 96`, `Sep 1` MUST dynamically separate the wide ExternalHomCut!
        let n_g9 = 140usize;
        let mut hx_g9 = Vec::with_capacity(110);
        for r in 0..110 {
            hx_g9.push(vec![r, (r + 1) % 110]);
        }
        let code_g9 = make_csr_from_rows(n_g9, &hx_g9);
        let nw_g9 = n_g9.div_ceil(64);
        let mw_g9 = code_g9.m.div_ceil(64);
        let mut live_g9 = vec![!0u64; nw_g9];
        mask_tail_words(&mut live_g9, n_g9);
        let mut syn_g9 = vec![!0u64; mw_g9];
        mask_tail_words(&mut syn_g9, code_g9.m);
        // Wide ExternalHomCut on qubits 110..134 (`deg = 24 > 16`) requiring `sum >= 10`:
        // pure H_X checks on 0..110 have min weight 55 (every odd site {1,3,...,109} covers all 110),
        // adding wide strip requiring 10 more on disjoint qubits 110..134 forces min weight 65!
        arena.clear();
        let wide_cols: Vec<u32> = (110..134u32).collect();
        arena.push_cut(&wide_cols, 10);
        let out_g9 = sc.solve_node_arena(
            &code_g9,
            None,
            &live_g9,
            &syn_g9,
            60, // > 55 (pure H_X) but < 65 (with wide strip!)
            &arena,
            &vec![0u64; nw_g9],
            &[],
            false,
            params,
        );
        assert_eq!(
            out_g9,
            BoxDualOutcome::Pruned {
                used_hom_cuts: true
            },
            "G9b: wide deg=24 ExternalHomCut MUST NOT be evicted by seed_cap=96!"
        );

        // 4. Unique optimal dual `rc_forced` test (`r_q[0] = -1024 < -gap_q`):
        //    `r0 = {5, 6}` odd + ExternalHomCuts `{0, 1, 2} >= 2`, `{0, 3, 4} >= 2`, `eff_b = 4`:
        //    ANY dual with `y_A + y_B <= 1` has `lb <= 3 < 4`, so `y_A = y_B = y_r0 = 1024`
        //    (`s_0 = 2048`, `u_0 = 1024`, `lb_q = 4096`, `r_q[0] = -1024 < 0`) is 100% UNIQUE!
        let code_f = make_csr_from_rows(7, &[vec![5, 6]]);
        arena.clear();
        arena.push_cut(&[0, 1, 2], 2);
        arena.push_cut(&[0, 3, 4], 2);
        let out_f = sc.solve_node_arena(
            &code_f,
            None,
            &[0b111_1111u64],
            &[0b1u64],
            4,
            &arena,
            &[0u64],
            &[],
            false,
            params,
        );
        assert_eq!(
            out_f,
            BoxDualOutcome::Survived {
                lb_q: 4096,
                used_hom_cuts: true,
                rc_banned_len: 0,
                rc_forced_len: 1,
            }
        );
        assert_eq!(sc.rc_forced_glob, vec![0u32]);
    }

    #[test]
    fn test_w11_stab_cap_guards_2n() {
        // 1. Verify `StabCapBank::mine_from_csr` guards (`#242` Guard #2):
        //    - Rejects non-commuting `H_X * z != 0` row
        //    - Rejects stabilizer containing `anchor_site`
        //    - Rejects weight < 4 or > 12
        //    - Accepts intact commuting `4 <= |z| <= 12` stabilizer disjoint from anchor!
        let hx = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![0, 2, 4, 6]];
        let hz = vec![
            vec![0, 1, 2, 3],       // contains anchor=0 -> MUST reject!
            vec![4, 5, 6, 7],       // commutes with all hx, wt=4, no anchor -> MUST accept!
            vec![1, 2, 4, 5],       // H_X * z != 0 on r2={0,2,4,6} (overlap 2 -> wait {2,4} commutes! Check r0:{1,2}=2, r1:{4,5}=2, r2:{2,4}=2)
            vec![1, 4, 5, 7],       // r0 overlap {1} = 1 (odd!) -> MUST reject!
            vec![4, 5],             // wt=2 < 4 -> MUST reject!
        ];
        let code_g = make_csr_with_stabs(8, &hx, &hz, 0);
        let bank_g = Bank2Row::mine_2row_xor(&code_g, 64);
        assert_eq!(bank_g.stab_caps.len(), 2, "expected exactly 2 valid commuting stabilizers");
        for si in 0..bank_g.stab_caps.len() {
            let z = bank_g.stab_caps.stab_cols(si);
            assert!(!z.contains(&0), "anchor_site must NEVER appear in StabCapBank");
            assert!(z.len() >= 4 && z.len() <= 12);
        }

        // 2. 500+ exhaustive `2^n` checks on CSS codes with Z-stabilizers:
        //    verify `StabCap` (`allow_stab_caps = true`) NEVER prunes ANY minimum-weight witness
        //    in its coset (disjoint from `effective_domain_f` and fixing `anchor_site`),
        //    respects `effective_domain_f` exclusion, counts `sel_z` strictly from `selected`
        //    (NOT `!live`!), and propagates `used_hom_cuts = true`!
        let mut sc = BoxDualScratch::default();
        let params = BoxDualParams::default();
        let arena = ExternalHomCutArena::default();

        // Build Steane `[[7, 1, 3]]` expanded with 2 disjoint copies -> `n = 14`, `d = 3`,
        // where `H_X` and `H_Z` are identical Hamming `[7, 4, 3]` checks (wt 4, `H_X * H_Z^T = 0`)!
        let mut hx_s = Vec::new();
        let mut hz_s = Vec::new();
        let ham = [
            vec![0usize, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        for blk in 0..2 {
            let off = blk * 7;
            for r in &ham {
                let shifted: Vec<usize> = r.iter().map(|&q| q + off).collect();
                hx_s.push(shifted.clone());
                hz_s.push(shifted);
            }
        }
        let code_s = make_csr_with_stabs(14, &hx_s, &hz_s, 0);
        let bank_s = Bank2Row::mine_2row_xor(&code_s, 64);
        assert!(bank_s.stab_caps.len() >= 4);

        let mut rng: u64 = 0x57AB_CA95_2026_1111;
        let mut total_checks = 0usize;
        let mut hom_prunes = 0usize;

        for trial in 0..550 {
            // Pick random `selected` (disjoint from `live`, and possibly extra blocked bits in `!live \ selected`)
            // + optional `effective_domain_f`!
            let mut sel_mask = 0u32;
            let mut blk_mask = 0u32;
            let mut dom_f_mask = 0u32;
            for q in 1..14 {
                let r = lcg_next(&mut rng) % 100;
                if r < 15 {
                    sel_mask |= 1u32 << q;
                } else if r < 30 {
                    blk_mask |= 1u32 << q;
                }
                if trial % 3 == 0 && (lcg_next(&mut rng) % 100) < 12 {
                    dom_f_mask |= 1u32 << q;
                }
            }
            // Domain F bits are fixed zero (not selected, not live).
            sel_mask &= !dom_f_mask;
            blk_mask |= dom_f_mask;
            let live_mask = ((1u32 << 14) - 1) & !(sel_mask | blk_mask);

            // Compute syndrome of `selected`.
            let mut syn_mask = 0u32;
            for r in 0..code_s.m {
                let mut p = 0u32;
                for &q in code_s.hr(r) {
                    p ^= (sel_mask >> q) & 1;
                }
                if p != 0 {
                    syn_mask |= 1u32 << r;
                }
            }
            let eff_b = 1 + ((lcg_next(&mut rng) as usize) % 4);
            let dom_f_slice = if dom_f_mask != 0 {
                vec![u64::from(dom_f_mask)]
            } else {
                Vec::new()
            };

            let out = sc.solve_node_arena(
                &code_s,
                Some(&bank_s),
                &[u64::from(live_mask)],
                &[u64::from(syn_mask)],
                eff_b,
                &arena,
                &[u64::from(sel_mask)],
                &dom_f_slice,
                true,
                params,
            );
            total_checks += 1;

            // Check soundness against ALL completions `x subset live` of weight `<= eff_b` that are
            // coset-minimal w.r.t. every valid stabilizer `z` (`| (sel|x) cap z | <= |z|/2`)!
            let mut min_valid_coset_w: Option<usize> = None;
            let (_, all_sols) = brute_force_min_weight(&code_s, live_mask, syn_mask);
            for &x in &all_sols {
                let w = x.count_ones() as usize;
                let full = sel_mask | x;
                let mut coset_min = true;
                for si in 0..bank_s.stab_caps.len() {
                    let z = bank_s.stab_caps.stab_cols(si);
                    if dom_f_mask != 0 && z.iter().any(|&v| ((dom_f_mask >> v) & 1) != 0) {
                        continue;
                    }
                    let mut ov = 0usize;
                    for &v in z {
                        if ((full >> v) & 1) != 0 {
                            ov += 1;
                        }
                    }
                    if ov > usize::from(bank_s.stab_caps.half_cap[si]) {
                        coset_min = false;
                        break;
                    }
                }
                if coset_min {
                    min_valid_coset_w = Some(min_valid_coset_w.map_or(w, |c| c.min(w)));
                }
            }

            match out {
                BoxDualOutcome::Pruned { used_hom_cuts } => {
                    if used_hom_cuts {
                        hom_prunes += 1;
                    }
                    if let Some(mw) = min_valid_coset_w {
                        assert!(
                            mw > eff_b,
                            "UNSOUND StabCap PRUNE trial={trial}: valid coset-min completion has w={mw} <= eff_b={eff_b}!"
                        );
                    }
                }
                BoxDualOutcome::Survived { lb_q, .. } => {
                    if let Some(mw) = min_valid_coset_w {
                        assert!(
                            lb_q <= i128::from(BOX_Q_SCALE) * i128::from(mw as u64),
                            "UNSOUND StabCap LB trial={trial}: lb_q={lb_q} > 1024*{mw}"
                        );
                    }
                }
                BoxDualOutcome::Aborted => {}
            }
        }
        assert_eq!(total_checks, 550);
        assert!(hom_prunes > 0, "expected StabCap to trigger homology-tagged prunes");

        // 3. Explicit `!live` vs `selected` regression (`#242` Guard #2):
        //    blocking 3 sites of a wt-4 stabilizer `{8,9,12,13}` (NOT selected!) must NOT trigger
        //    `rem_cap < 0` prune, whereas selecting 3 sites of `{8,9,12,13}` MUST trigger it!
        let st_z = [8u32, 9, 12, 13]; // blk=1, ham[1] = {1+7, 2+7, 5+7, 6+7} = {8, 9, 12, 13}
        let blocked3 = (1u64 << st_z[0]) | (1u64 << st_z[1]) | (1u64 << st_z[2]);
        let live_blk3 = ((1u64 << 14) - 1) & !blocked3;
        let out_blk = sc.solve_node_arena(
            &code_s,
            Some(&bank_s),
            &[live_blk3],
            &[0u64],
            4,
            &arena,
            &[0u64], // selected is EMPTY!
            &[],
            true,
            params,
        );
        assert!(
            matches!(out_blk, BoxDualOutcome::Survived { .. }),
            "Blocked (non-selected) sites must NEVER count toward sel_z!"
        );
        let out_sel = sc.solve_node_arena(
            &code_s,
            Some(&bank_s),
            &[live_blk3],
            &[0u64],
            4,
            &arena,
            &[blocked3], // 3 sites SELECTED in wt-4 stab -> rem_cap = 2 - 3 = -1 -> PRUNE!
            &[],
            true,
            params,
        );
        assert_eq!(
            out_sel,
            BoxDualOutcome::Pruned {
                used_hom_cuts: true
            }
        );
        // Same `selected = blocked3`, but with `allow_stab_caps = false` (`s12_exact_wt` disable!):
        // MUST NOT prune!
        let out_dis = sc.solve_node_arena(
            &code_s,
            Some(&bank_s),
            &[live_blk3],
            &[0u64],
            4,
            &arena,
            &[blocked3],
            &[],
            false,
            params,
        );
        assert!(
            matches!(out_dis, BoxDualOutcome::Survived { .. }),
            "allow_stab_caps=false MUST completely disable StabCap!"
        );
    }

    // -----------------------------------------------------------------------
    // Wave-12 Mandatory Verification & Soundness Tests (`turnkey_w12` §4 C1)
    // -----------------------------------------------------------------------

    #[test]
    fn test_w12_stab_cap_post_s2_zero_trust() {
        // 1. Gross `[[144,12,12]]` (`w_Z = 6`) AFTER `s2::build_s2(&code, true)`!
        //    Wave-11 `mine_from_csr` yielded `0` stabilizers post-S2; Wave-12 MUST recover 100%
        //    of `s2`-reduced even stabilizers disjoint from `anchor_site` (`drop_site == q_min`)!
        let (l, m_tor) = (12usize, 6usize);
        let lm = l * m_tor;
        let n = 2 * lm;
        let idx = |blk: usize, x: usize, y: usize| blk * lm + (x % l) * m_tor + (y % m_tor);

        let mut hx = Vec::with_capacity(lm);
        let mut hz = Vec::with_capacity(lm);
        for x in 0..l {
            for y in 0..m_tor {
                let mut rx = vec![
                    idx(0, (x + 3) % l, y),
                    idx(0, x, (y + 1) % m_tor),
                    idx(0, x, (y + 2) % m_tor),
                    idx(1, x, (y + 3) % m_tor),
                    idx(1, (x + 1) % l, y),
                    idx(1, (x + 2) % l, y),
                ];
                rx.sort_unstable();
                hx.push(rx);

                let mut rz = vec![
                    idx(0, x, (y + m_tor - 3) % m_tor),
                    idx(0, (x + l - 1) % l, y),
                    idx(0, (x + l - 2) % l, y),
                    idx(1, (x + l - 3) % l, y),
                    idx(1, x, (y + m_tor - 1) % m_tor),
                    idx(1, x, (y + m_tor - 2) % m_tor),
                ];
                rz.sort_unstable();
                hz.push(rz);
            }
        }
        let code_raw = make_csr_with_stabs(n, &hx, &hz, 0);
        let expected_no_anchor = hz.iter().filter(|r| !r.contains(&0)).count();
        let (code_s2, _s2_proto) = crate::protocols::s2::build_s2(&code_raw, true);
        let bank_s2 = Bank2Row::mine_2row_xor(&code_s2, BANK2ROW_MAX_CUTS);
        assert_eq!(
            bank_s2.stab_caps.len(),
            expected_no_anchor,
            "Wave-12 StabCapBank MUST recover 100% of post-S2 Gross [[144,12,12]] even stabilizers!"
        );
        for si in 0..bank_s2.stab_caps.len() {
            assert_eq!(bank_s2.stab_caps.stab_cols(si).len(), 5);
            assert_eq!(bank_s2.stab_caps.half_cap[si], 2);
            let dq = bank_s2.stab_caps.drop_site[si];
            assert!(dq != u32::MAX && (dq as usize) < n && dq != 0);
            for &v in bank_s2.stab_caps.stab_cols(si) {
                assert!(dq < v, "q_drop must have strictly smaller s2_rank than z_buf!");
            }
        }

        // 2. Forged nontrivial logical rejection (`#268` Guard #1):
        //    Synthetic `[[7,1,3]]` + 1 extra block -> `n = 14`, `w_Z = 6` CSS code:
        //    Use 2 copies of Steane `[[7,1,3]]` (`H_X = H_Z = Hamming[7,4,3]`).
        //    Take a weight-6 NONTRIVIAL logical operator `L = {1,2,3} U {8,9,10}` (`H_X * L == 0`,
        //    NOT in `rowspace(H_Z)`!): forge an S2-reduced `gr` row `[2,3,8,9,10]` with
        //    `stab_init_slack = 2` (so restoring `q_drop = 1` gives `L`, matching `H_X` and `s2_rank`!).
        //    `mine_from_csr` MUST REJECT it because `stab_basis.is_nontrivial_words(L) == true`!
        let ham = [
            vec![0usize, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        let mut hx_f = Vec::new();
        let mut hz_f = Vec::new();
        for blk in 0..2 {
            let off = blk * 7;
            for r in &ham {
                let s: Vec<usize> = r.iter().map(|&q| q + off).collect();
                hx_f.push(s.clone());
                hz_f.push(s);
            }
        }
        let code_steane = make_csr_with_stabs(14, &hx_f, &hz_f, 0);
        let (mut code_forged, _) = crate::protocols::s2::build_s2(&code_steane, true);
        let bank_clean = StabCapBank::mine_from_csr(&code_forged, STAB_CAP_MAX_CUTS);
        let clean_len = bank_clean.len();
        assert!(clean_len >= 4, "expected post-S2 Steane stabilizers to be mined");

        // Verify `L = {1, 2, 3, 8, 9, 10}` commutes with `H_X` and is nontrivial modulo `stab_basis`!
        // Note in Hamming[7,4,3]: `{0,1,3}` is a weight-3 logical (`r0:{0}=1` wait check:
        // r0={0,2,4,6}, r1={1,2,5,6}, r2={3,4,5,6}; `{1,3,5}` has r0:0, r1:{1,5}=2, r2:{3,5}=2 -> weight-3 logical!).
        // So `L = {1, 3, 5, 8, 10, 12}` has weight 6, `H_X * L == 0`, and `L not in rowspace(H_Z)`!
        let logical6 = [1u32, 3, 5, 8, 10, 12];
        let mut lbits = [0u64; 1];
        for &q in &logical6 {
            lbits[0] |= 1u64 << q;
        }
        assert!(
            code_forged.stab_basis.is_nontrivial_words(&lbits),
            "fixture L={logical6:?} must be a nontrivial logical operator"
        );
        // Append forged S2-reduced row `[3, 5, 8, 10, 12]` with `stab_init_slack = 2`!
        code_forged.gr_cols.extend_from_slice(&logical6[1..]);
        code_forged.gr_off.push(code_forged.gr_cols.len() as u32);
        code_forged.stab_init_slack.push(2);
        code_forged.g += 1;
        let bank_forged = StabCapBank::mine_from_csr(&code_forged, STAB_CAP_MAX_CUTS);
        assert_eq!(
            bank_forged.len(),
            clean_len,
            "#268 Guard #1: forged nontrivial logical operator MUST be rejected by !is_nontrivial_words!"
        );

        // 3. Runtime `effective_domain_f` guard on `drop_site[si]` (`#270` Guard #3):
        //    Pick stabilizer 0 from `bank_s2` (Gross `[[144,12,12]]`): `z_cols` len 5, `half_cap = 2`,
        //    `drop_site = dq`. Select 3 sites of `z_cols` (`rem_cap = 2 - 3 = -1`):
        //    - With `effective_domain_f = []` -> MUST PRUNE (`used_hom_cuts = true`)!
        //    - With `effective_domain_f = {dq}` (ONLY `drop_site` in `F`, disjoint from `z_cols`!) ->
        //      MUST skip stabilizer 0 and SURVIVE!
        let mut sc = BoxDualScratch::default();
        let arena = ExternalHomCutArena::default();
        let params = BoxDualParams::default();
        let nw = n.div_ceil(64);
        let mw = code_s2.m.div_ceil(64);
        let z0: Vec<u32> = bank_s2.stab_caps.stab_cols(0).to_vec();
        let dq0 = bank_s2.stab_caps.drop_site[0] as usize;
        let mut sel = vec![0u64; nw];
        for &v in &z0[..3] {
            sel[(v as usize) >> 6] |= 1u64 << ((v as usize) & 63);
        }
        let mut live = vec![!0u64; nw];
        mask_tail_words(&mut live, n);
        for w in 0..nw {
            live[w] &= !sel[w];
        }
        let syn = vec![0u64; mw];

        let out_no_f = sc.solve_node_arena(
            &code_s2,
            Some(&bank_s2),
            &live,
            &syn,
            4,
            &arena,
            &sel,
            &[],
            true,
            params,
        );
        assert_eq!(
            out_no_f,
            BoxDualOutcome::Pruned {
                used_hom_cuts: true
            },
            "Post-S2 StabCap MUST prune when 3 of 5 z_cols are selected (half_cap=2)!"
        );

        // Now mark `dq0` in `effective_domain_f` (and keep `z0` out of `effective_domain_f`) —
        // build a single-entry bank containing ONLY stabilizer 0 so other Gross stabilizers don't interfere!
        let mut single_bank = Bank2Row::default();
        single_bank.stab_caps = StabCapBank {
            off: vec![0, z0.len() as u32],
            cols: z0.clone(),
            half_cap: vec![bank_s2.stab_caps.half_cap[0]],
            drop_site: vec![dq0 as u32],
        };
        let mut dom_f = vec![0u64; nw];
        dom_f[dq0 >> 6] |= 1u64 << (dq0 & 63);
        live[dq0 >> 6] &= !(1u64 << (dq0 & 63));
        let out_drop_f = sc.solve_node_arena(
            &code_s2,
            Some(&single_bank),
            &live,
            &syn,
            4,
            &arena,
            &sel,
            &dom_f,
            true,
            params,
        );
        assert!(
            matches!(out_drop_f, BoxDualOutcome::Survived { .. }),
            "Post-S2 StabCap MUST skip stabilizer when drop_site is in effective_domain_f!"
        );
    }

    #[test]
    fn test_w12_box_dual_g9b_round1_bailout() {
        // 1. Empty `ext_hom_arena` with `gap0_q > 3072`: MUST bail cleanly at Round 0 (no Sep-1 cuts
        //    added!), whereas `bailout_gap_q = i128::MAX` proceeds into Round 1+ and adds cuts!
        //    Construct 3 odd 2-checks sharing qubits (`{0,1}, {1,2}, {0,2}`) + 2 disjoint odd checks
        //    so Round 0 seeds 5 cuts (`lb0 = 3.5`? Wait: triangle `{0,1},{1,2},{0,2}` has LP lb = 1.5,
        //    integer min = 2, and Round-1 CG adds `x0 + x1 + x2 >= 2` raising lb to 2.0!).
        //    Give `eff_b = 6` => `gap0_q = 6144 - 1536 = 4608 > 3072`!
        let code_tri = make_csr_from_rows(3, &[vec![0, 1], vec![1, 2], vec![0, 2]]);
        let mut sc = BoxDualScratch::default();
        let arena_empty = ExternalHomCutArena::default();

        let p_bail = BoxDualParams::default(); // bailout_gap_q = 3072
        let out_bail = sc.solve_node_arena(
            &code_tri,
            None,
            &[0b111u64],
            &[0b111u64],
            6,
            &arena_empty,
            &[0u64],
            &[],
            false,
            p_bail,
        );
        let acts_bail = sc.act_meta.len();
        assert!(matches!(out_bail, BoxDualOutcome::Survived { .. }));
        assert_eq!(
            acts_bail, 3,
            "Empty ext_hom_arena with gap0_q > 3072 MUST bail at Round 0 without adding CG cuts!"
        );

        let mut p_nobail = BoxDualParams::default();
        p_nobail.bailout_gap_q = i128::MAX;
        let out_nobail = sc.solve_node_arena(
            &code_tri,
            None,
            &[0b111u64],
            &[0b111u64],
            6,
            &arena_empty,
            &[0u64],
            &[],
            false,
            p_nobail,
        );
        assert!(
            matches!(out_nobail, BoxDualOutcome::Pruned { used_hom_cuts: false })
                || sc.act_meta.len() > 3,
            "With bailout disabled, Round 1+ MUST separate cuts / prune infeasible triangle!"
        );

        // 2. Non-empty `ext_hom_arena` with wide `deg = 24 > 16` strip (where Round-0 gap > 3072!):
        //    `bail_round` MUST be `1` (`G9b` guard!), so the wide strip enters at Round 1 and PRUNES!
        let n_g9 = 140usize;
        let mut hx_g9 = Vec::with_capacity(110);
        for r in 0..110 {
            hx_g9.push(vec![r, (r + 1) % 110]);
        }
        let code_g9 = make_csr_from_rows(n_g9, &hx_g9);
        let nw_g9 = n_g9.div_ceil(64);
        let mw_g9 = code_g9.m.div_ceil(64);
        let mut live_g9 = vec![!0u64; nw_g9];
        mask_tail_words(&mut live_g9, n_g9);
        let mut syn_g9 = vec![!0u64; mw_g9];
        mask_tail_words(&mut syn_g9, code_g9.m);
        let mut arena_wide = ExternalHomCutArena::default();
        let wide_cols: Vec<u32> = (110..134u32).collect();
        arena_wide.push_cut(&wide_cols, 10);
        // Round-0 seeds 96 checks (`lb0 ~ 48`), `eff_b = 60` => `gap0 ~ 12 > 3` (`12288 > 3072`),
        // yet `ext_hom_arena` is NON-EMPTY so `bail_round = 1` -> wide strip enters in Round 1 and PRUNES!
        let out_g9 = sc.solve_node_arena(
            &code_g9,
            None,
            &live_g9,
            &syn_g9,
            60,
            &arena_wide,
            &vec![0u64; nw_g9],
            &[],
            false,
            p_bail,
        );
        assert_eq!(
            out_g9,
            BoxDualOutcome::Pruned {
                used_hom_cuts: true
            },
            "G9b: wide deg=24 ExternalHomCut MUST enter at Round 1 and prune even when gap0_q > 3072!"
        );
    }
}
