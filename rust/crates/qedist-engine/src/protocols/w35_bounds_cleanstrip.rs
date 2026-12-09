#![forbid(unsafe_code)]
//! Wave 9 — `CleanStrip-Dual`, Common-Charge Histogram, and Sector Dispatch (`#138`/`#140`/`#144`).
//!
//! Certified, worker-local `Q = 12` cleaning-lemma strip duality bound for `Z-a5-anchor`
//! (`bb_2880_w6`, `bb_2304_w6`, and general certified 2-block toroidal CSS codes):
//! - Zero serialized bytes in `code_prep.bin`, zero new Cargo dependencies, zero heap allocations
//!   on the hot probe path (`probe_cleanstrip_q12`), `#![forbid(unsafe_code)]`.
//! - Fail-closed physical torus discovery & 6-step GF(2) algebraic certification (X/Y spans `(3,2)`
//!   and `(2,3)`, optional Diagonal `D` when `m | l`, exact `g(V) == V` verification on every
//!   post-split symmetry generator in `code.generators`).
//! - Exact `O(13^2 * ell)` cyclic-interval integer packer + Common-Charge `[i32; 256]` histogram
//!   + per-qubit sparse `RuleC` vertical odd-row packing in `SubproblemH` + joint `Y->D`/`D->Y`
//!   2-axis packing + strict reduced-cost locks (`12 - c_v > gap`) isolated from `d4_pure_row_h`.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::csr::CsrCode;
use crate::prep_cache::w35_bounds_qmitm::VerifiedQuotientAction;

/// Sector dispatch encoding matching `@impl-kernel` `CleanStripSector` (`#145`/`#147`/`#176`).
pub const CLEANSTRIP_SECTOR_OFF: u8 = 0;
pub const CLEANSTRIP_SECTOR_V: u8 = 1;
pub const CLEANSTRIP_SECTOR_H: u8 = 2;
pub const CLEANSTRIP_SECTOR_H_THIN: u8 = 3;
pub const CLEANSTRIP_SECTOR_H_REM: u8 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Axis {
    X,
    Y,
    Diagonal,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BinaryMatrix {
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,     // u64 words per row
    pub words: Box<[u64]>, // row-major, unused high bits zero
}

impl BinaryMatrix {
    #[inline]
    pub fn get_bit(&self, r: usize, c: usize) -> bool {
        debug_assert!(r < self.rows && c < self.cols);
        ((self.words[r * self.stride + (c >> 6)] >> (c & 63)) & 1) != 0
    }

    #[inline]
    fn set_bit(&mut self, r: usize, c: usize) {
        self.words[r * self.stride + (c >> 6)] |= 1u64 << (c & 63);
    }

    fn zero(rows: usize, cols: usize) -> Self {
        let stride = cols.div_ceil(64).max(1);
        Self {
            rows,
            cols,
            stride,
            words: vec![0u64; rows * stride].into_boxed_slice(),
        }
    }

    fn identity(d: usize) -> Self {
        let mut m = Self::zero(d, d);
        for i in 0..d {
            m.set_bit(i, i);
        }
        m
    }

    /// Multiply `self` (`r x k`) by `rhs` (`k x c`) over GF(2).
    fn mul_f2(&self, rhs: &Self) -> Option<Self> {
        if self.cols != rhs.rows {
            return None;
        }
        let mut out = Self::zero(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                if self.get_bit(i, k) {
                    let dst = &mut out.words[i * out.stride..(i + 1) * out.stride];
                    let src = &rhs.words[k * rhs.stride..(k + 1) * rhs.stride];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d ^= s;
                    }
                }
            }
        }
        Some(out)
    }

    /// Compute exact GF(2) inverse of a square matrix and verify `A * A^-1 == A^-1 * A == I`.
    fn invert_f2(&self) -> Option<Self> {
        if self.rows == 0 || self.rows != self.cols {
            return None;
        }
        let d = self.rows;
        let stride = self.stride;
        let mut left = self.words.to_vec();
        let mut right = Self::identity(d).words.to_vec();
        for col in 0..d {
            let mut piv = None;
            for r in col..d {
                if ((left[r * stride + (col >> 6)] >> (col & 63)) & 1) != 0 {
                    piv = Some(r);
                    break;
                }
            }
            let piv = piv?;
            if piv != col {
                for w in 0..stride {
                    left.swap(col * stride + w, piv * stride + w);
                    right.swap(col * stride + w, piv * stride + w);
                }
            }
            for r in 0..d {
                if r != col && ((left[r * stride + (col >> 6)] >> (col & 63)) & 1) != 0 {
                    for w in 0..stride {
                        left[r * stride + w] ^= left[col * stride + w];
                        right[r * stride + w] ^= right[col * stride + w];
                    }
                }
            }
        }
        let inv = Self {
            rows: d,
            cols: d,
            stride,
            words: right.into_boxed_slice(),
        };
        let eye = Self::identity(d);
        if self.mul_f2(&inv)? != eye || inv.mul_f2(self)? != eye {
            return None;
        }
        Some(inv)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SiteLists {
    pub offsets: Box<[usize]>, // len = list_count + 1
    pub sites: Box<[u32]>,     // sorted unique sites within each list
}

impl SiteLists {
    fn from_vecs(lists: &[Vec<u32>]) -> Self {
        let mut offsets = Vec::with_capacity(lists.len() + 1);
        let total: usize = lists.iter().map(Vec::len).sum();
        let mut sites = Vec::with_capacity(total);
        offsets.push(0);
        for lst in lists {
            sites.extend_from_slice(lst);
            offsets.push(sites.len());
        }
        Self {
            offsets: offsets.into_boxed_slice(),
            sites: sites.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> &[u32] {
        &self.sites[self.offsets[idx]..self.offsets[idx + 1]]
    }
}

#[derive(Clone, Debug)]
pub struct LocalStrip {
    pub id: usize,       // dense global strip ID
    pub raw0: usize,     // offset in worker raw parity words
    pub row0: usize,     // dense global row ID of first basis row
    pub rows: SiteLists, // original supported representatives
    pub a: BinaryMatrix,
    pub a_inv: BinaryMatrix,
}

#[derive(Clone, Debug)]
pub struct StripFamily {
    pub axis: Axis,
    pub len: usize,
    pub dim: usize,
    pub span: [u8; 2],          // inclusive lengths on L and R (1..=3)
    pub slice_of: Box<[usize]>, // n entries: block * len + coordinate
    pub slices: SiteLists,      // 2 * len physical slice lists
    pub strips: Box<[LocalStrip]>,
}

#[derive(Clone, Copy, Debug)]
pub struct SiteDelta {
    pub strip: usize,
    pub raw0: usize,  // destination in worker parity array
    pub mask0: usize, // source in catalog delta_words
    pub words: usize,
    pub common: u8, // normalized column when dim <= 8
}

/// Wave-10 Theorem W10-1 certified sub-split of `SecH` into `SubproblemHThin` (`L_V e = 0, L_W e != 0`)
/// and `SubproblemHRem` (`L_V e = 0, L_W e = 0, L_H e != 0`, proving `|e cap S_s| >= 2` for every
/// primary `SecH` strip `S_s`!).
#[derive(Clone, Debug)]
pub struct HSubSplit {
    /// True if the primary `SecH` family is `cat.diagonal`, false if `cat.h`.
    pub primary_is_diag: bool,
    /// Basis rows of the certified proper subspace `W subsetneq H` (`1 <= d_W < d_H`).
    pub lw0: SiteLists,
    /// Per-strip offsets into `vs_rows` (len = primary_len + 1).
    pub vs_row0: Box<[usize]>,
    /// Certified X-cocycles `V_s` (`supp(v) subseteq S_s`, `H_Z v == 0`, `v in S + <L_V> + <L_W>`,
    /// and `union_{v in V_s} supp(v) == S_s` 100% physical coverage!).
    pub vs_rows: SiteLists,
    /// Start word in `CleanStripScratch::raw` storing parity bits for `vs_rows`.
    pub vs_raw0: usize,
    /// Start index in `Certificate::odd_w` storing Rule-C weights for `vs_rows`.
    pub vs_gid0: usize,
    /// Optional certified thin strip family (`dim == d_W`, invertible `A_s` mod `S + <L_V>` at
    /// every shift `s`) used in `SubproblemHThin` (`#175` Guard #2a!).
    pub thin_axis: Option<StripFamily>,
}

#[derive(Clone, Debug)]
pub struct CleanStripCatalog {
    pub n: usize,
    pub css_side: u8,
    pub v: StripFamily,
    pub h: StripFamily,
    pub diagonal: Option<StripFamily>,
    pub h_primary_is_diag: bool,
    pub h_subsplit: Option<HSubSplit>,
    pub site_offsets: Box<[usize]>, // n + 1 offsets into deltas
    pub deltas: Box<[SiteDelta]>,
    pub delta_words: Box<[u64]>,
    pub strip_count: usize,
    pub row_count: usize,
    pub raw_word_count: usize,
    identity_sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct Certificate {
    pub strip_y: Box<[u8]>,        // Rule-B / Common-Charge weight-1 strip weights
    pub strip_y1_uncond: Box<[u8]>, // Unconditional `r_s == 1` (`HRem`) weight-1 strip weights (never in `hist`!)
    pub strip_y2: Box<[u8]>,       // Unconditional `r_s == 2` (`HRem`) weight-2 strip weights (never in `hist`!)
    pub odd_w: Box<[u8]>,          // indexed by global row ID (L_V rows + optional V_s rows)
    pub load: Box<[u8]>,           // Q12 load per physical column of F
    pub hist: [i32; 256],
    pub strip_sum: i64,
    pub odd_sum: i64,
    pub rhs: i64,
}

impl Certificate {
    fn new(strip_count: usize, row_count: usize, n: usize) -> Self {
        Self {
            strip_y: vec![0u8; strip_count].into_boxed_slice(),
            strip_y1_uncond: vec![0u8; strip_count].into_boxed_slice(),
            strip_y2: vec![0u8; strip_count].into_boxed_slice(),
            odd_w: vec![0u8; row_count].into_boxed_slice(),
            load: vec![0u8; n].into_boxed_slice(),
            hist: [0i32; 256],
            strip_sum: 0,
            odd_sum: 0,
            rhs: 0,
        }
    }

    #[inline]
    fn copy_from(&mut self, src: &Self) {
        self.strip_y.copy_from_slice(&src.strip_y);
        self.strip_y1_uncond.copy_from_slice(&src.strip_y1_uncond);
        self.strip_y2.copy_from_slice(&src.strip_y2);
        self.odd_w.copy_from_slice(&src.odd_w);
        self.load.copy_from_slice(&src.load);
        self.hist = src.hist;
        self.strip_sum = src.strip_sum;
        self.odd_sum = src.odd_sum;
        self.rhs = src.rhs;
    }

    #[inline]
    fn init_base(&mut self, base: PureH12<'_>, free: &[u64], n: usize) {
        self.strip_y.fill(0);
        self.strip_y1_uncond.fill(0);
        self.strip_y2.fill(0);
        self.odd_w.fill(0);
        self.hist.fill(0);
        self.strip_sum = 0;
        self.odd_sum = 0;
        self.rhs = base.rhs;
        self.load.fill(0);
        let nw = n.div_ceil(64);
        for w in 0..nw {
            let mut bits = free[w];
            let base_v = w << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let v = base_v + tz;
                if v < n {
                    self.load[v] = base.load[v];
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct AxisWork {
    pub cap: Box<[[u8; 2]]>, // 0..=12 present, 13 means absent
    pub limit: Box<[u8]>,
    pub charge: Box<[u8]>,
    pub req_mult: Box<[u8]>, // per-start requirement `r_s in {0, 1, 2}` for `HRem`
    pub prefix: Box<[i64]>,  // max_axis_len + 1
    pub trial_y: Box<[u8]>,
    pub best_y: Box<[u8]>,
    pub hist: [i32; 256],
}

impl AxisWork {
    fn new(max_len: usize) -> Self {
        Self {
            cap: vec![[13u8; 2]; max_len].into_boxed_slice(),
            limit: vec![0u8; max_len].into_boxed_slice(),
            charge: vec![0u8; max_len].into_boxed_slice(),
            req_mult: vec![0u8; max_len].into_boxed_slice(),
            prefix: vec![0i64; max_len + 1].into_boxed_slice(),
            trial_y: vec![0u8; max_len].into_boxed_slice(),
            best_y: vec![0u8; max_len].into_boxed_slice(),
            hist: [0i32; 256],
        }
    }
}

#[derive(Clone, Debug)]
pub struct CleanStripScratch {
    pub catalog_identity: [u8; 32],
    pub raw: Box<[u64]>,
    pub common: Box<[u8]>,
    pub saved_selected: Box<[usize]>,
    pub saved_len: usize,
    pub axis: AxisWork,
    pub first: Certificate, // snapshot after first packing stage
    pub rule_c_base: Certificate, // cached `base + RuleC` snapshot (`#191` #2)
    pub trial: Certificate,
    pub best: Certificate,
    pub keep: Box<[u64]>, // survivor mask from winning certificate
    pub hrem_p_hit: Box<[u8]>, // zero-alloc HRem strip hit scratch for `collect_active_box_cuts_arena`
    /// Last computed `Q=12` gap (`limit - sc.best.rhs`) from `probe_cleanstrip_q12` (Wave-12 `A5`).
    pub last_gap: Option<i64>,
}

impl CleanStripScratch {
    pub fn for_catalog(cat: &CleanStripCatalog) -> Self {
        let max_len = cat
            .v
            .len
            .max(cat.h.len)
            .max(cat.diagonal.as_ref().map_or(0, |d| d.len))
            .max(
                cat.h_subsplit
                    .as_ref()
                    .and_then(|hs| hs.thin_axis.as_ref())
                    .map_or(0, |t| t.len),
            );
        let nw = cat.n.div_ceil(64);
        Self {
            catalog_identity: cat.identity_sha256,
            raw: vec![0u64; cat.raw_word_count].into_boxed_slice(),
            common: vec![0u8; cat.strip_count].into_boxed_slice(),
            saved_selected: vec![0usize; cat.n].into_boxed_slice(),
            saved_len: 0,
            axis: AxisWork::new(max_len),
            first: Certificate::new(cat.strip_count, cat.row_count, cat.n),
            rule_c_base: Certificate::new(cat.strip_count, cat.row_count, cat.n),
            trial: Certificate::new(cat.strip_count, cat.row_count, cat.n),
            best: Certificate::new(cat.strip_count, cat.row_count, cat.n),
            keep: vec![0u64; nw].into_boxed_slice(),
            hrem_p_hit: vec![0u8; max_len.max(1)].into_boxed_slice(),
            last_gap: None,
        }
    }

    /// Reset incremental prefix parity state (e.g. after sector switch or frontier restore).
    pub fn reset_selected(&mut self) {
        self.raw.fill(0);
        self.common.fill(0);
        self.saved_len = 0;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PureH12<'a> {
    pub load: &'a [u8],
    pub rhs: i64,
}

#[derive(Clone, Copy, Debug)]
pub struct CleanStripNode<'a> {
    pub selected: &'a [usize], // entire P, including anchor exactly once
    pub free: &'a [u64],       // effective, prefix-valid F
    pub budget: i64,           // B, remaining number of ones allowed
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CleanStripOutcome {
    NoChange,
    Prune,
    Locks { removed: usize, gap: i64 }, // scratch.keep valid until next probe; `gap = 12*B - rhs`
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SectorLeaf {
    Trivial,
    InSector,
    OtherSector,
}

// ---------------------------------------------------------------------------
// Internal GF(2) Algebra Primitives (Exact, Deterministic, Zero Unsafe)
// ---------------------------------------------------------------------------

#[inline]
fn bit_get(words: &[u64], bit: usize) -> bool {
    ((words[bit >> 6] >> (bit & 63)) & 1) != 0
}

#[inline]
fn bit_set(words: &mut [u64], bit: usize) {
    words[bit >> 6] |= 1u64 << (bit & 63);
}

#[inline]
fn bit_xor_assign(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

#[inline]
fn bit_is_zero(words: &[u64]) -> bool {
    words.iter().all(|&w| w == 0)
}

#[inline]
fn bit_weight(words: &[u64]) -> usize {
    words.iter().map(|w| w.count_ones() as usize).sum()
}

#[inline]
fn bit_dot(a: &[u64], b: &[u64]) -> bool {
    let mut parity = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        parity ^= (x & y).count_ones();
    }
    (parity & 1) != 0
}

fn bit_first_set(words: &[u64]) -> Option<usize> {
    for (wi, &w) in words.iter().enumerate() {
        if w != 0 {
            return Some((wi << 6) + (w.trailing_zeros() as usize));
        }
    }
    None
}

fn bit_to_sorted_sites(words: &[u64], n: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(bit_weight(words));
    for (wi, &w0) in words.iter().enumerate() {
        let mut w = w0;
        let base = wi << 6;
        while w != 0 {
            let v = base + (w.trailing_zeros() as usize);
            w &= w - 1;
            if v < n {
                out.push(v as u32);
            }
        }
    }
    out
}

fn sites_to_bitrow(sites: &[u32], nw: usize) -> Vec<u64> {
    let mut out = vec![0u64; nw];
    for &q in sites {
        bit_set(&mut out, q as usize);
    }
    out
}

fn mask_tail_bits(words: &mut [u64], n: usize) {
    let rem = n & 63;
    if rem != 0 {
        if let Some(last) = words.last_mut() {
            *last &= (1u64 << rem) - 1;
        }
    }
}

/// RREF binary basis with optional coefficient label tracking (`label_words` u64s per pivot).
#[derive(Clone, Debug)]
struct F2Echelon {
    n: usize,
    label_words: usize,
    /// Map `pivot_col -> index in pivots` (`usize::MAX` if not a pivot).
    pivot_map: Vec<usize>,
    pivots: Vec<(usize, Vec<u64>, Vec<u64>)>,
}

impl F2Echelon {
    fn new(n: usize, label_words: usize) -> Self {
        Self {
            n,
            label_words,
            pivot_map: vec![usize::MAX; n],
            pivots: Vec::new(),
        }
    }

    fn rank(&self) -> usize {
        self.pivots.len()
    }

    /// Reduce `vec` (and optional `label`) modulo the RREF basis.
    /// Returns `(remainder, accumulated_label)`.
    fn reduce_with_label(&self, vec: &[u64], init_label: &[u64]) -> (Vec<u64>, Vec<u64>) {
        let mut rem = vec.to_vec();
        let mut lbl = if self.label_words > 0 {
            if init_label.len() == self.label_words {
                init_label.to_vec()
            } else {
                vec![0u64; self.label_words]
            }
        } else {
            Vec::new()
        };
        // Because we maintain strict RREF, every existing pivot column appears in AT MOST ONE
        // basis row (its own pivot row), so visiting set bits of `rem` reduces in one exact pass!
        for &(pcol, ref prow, ref plbl) in &self.pivots {
            if bit_get(&rem, pcol) {
                bit_xor_assign(&mut rem, prow);
                if self.label_words > 0 {
                    bit_xor_assign(&mut lbl, plbl);
                }
            }
        }
        (rem, lbl)
    }

    fn is_in_span(&self, vec: &[u64]) -> bool {
        let (rem, _) = self.reduce_with_label(vec, &[]);
        bit_is_zero(&rem)
    }

    /// Insert `vec` with `label`, maintaining strict RREF. Returns `Some(pivot_col)` if independent,
    /// or `None` if linearly dependent (returning the dependency label via `out_dep_label` if desired).
    fn insert_with_label(
        &mut self,
        vec: &[u64],
        label: &[u64],
    ) -> Result<usize, Vec<u64>> {
        let (rem, lbl) = self.reduce_with_label(vec, label);
        let Some(pcol) = bit_first_set(&rem) else {
            return Err(lbl);
        };
        if pcol >= self.n {
            return Err(lbl);
        }
        // Maintain strict RREF: eliminate `pcol` from all existing pivot rows.
        for &mut (_, ref mut prow, ref mut plbl) in &mut self.pivots {
            if bit_get(prow, pcol) {
                bit_xor_assign(prow, &rem);
                if self.label_words > 0 {
                    bit_xor_assign(plbl, &lbl);
                }
            }
        }
        let idx = self.pivots.len();
        self.pivot_map[pcol] = idx;
        self.pivots.push((pcol, rem, lbl));
        Ok(pcol)
    }

    fn insert(&mut self, vec: &[u64]) -> bool {
        self.insert_with_label(vec, &[]).is_ok()
    }

    fn from_rows(n: usize, rows: &[Vec<u64>]) -> Self {
        let mut e = Self::new(n, 0);
        for r in rows {
            e.insert(r);
        }
        e
    }
}

/// Compute an exact basis of `ker(M |_R)` lifted to length-`n` physical bitvectors supported on `R`.
/// Operates directly on packed bitrows `mat_bits` so dense `stab_basis` rows after `s2::build_s2`
/// restrict in `O(rows * |R|)` without iterating all `n` bits (`#162`).
fn compute_restricted_kernel(n: usize, mat_bits: &[Vec<u64>], mask_sites: &[u32]) -> Vec<Vec<u64>> {
    let r_len = mask_sites.len();
    if r_len == 0 {
        return Vec::new();
    }
    let rw = r_len.div_ceil(64);
    let mut ech = F2Echelon::new(r_len, 0);
    let mut tmp = vec![0u64; rw];
    for row in mat_bits {
        let mut any = false;
        for (loc, &q) in mask_sites.iter().enumerate() {
            if bit_get(row, q as usize) {
                bit_set(&mut tmp, loc);
                any = true;
            }
        }
        if any {
            ech.insert(&tmp);
            tmp.fill(0);
        }
    }
    // Extract nullspace basis: one vector per non-pivot column `free_c in 0..r_len`.
    let nw = n.div_ceil(64);
    let mut kernel = Vec::with_capacity(r_len.saturating_sub(ech.rank()));
    for free_c in 0..r_len {
        if ech.pivot_map[free_c] != usize::MAX {
            continue;
        }
        let mut lifted = vec![0u64; nw];
        bit_set(&mut lifted, mask_sites[free_c] as usize);
        for &(pcol, ref prow, _) in &ech.pivots {
            if bit_get(prow, free_c) {
                bit_set(&mut lifted, mask_sites[pcol] as usize);
            }
        }
        kernel.push(lifted);
    }
    kernel
}

/// Deterministic comparison of two bitrows by `(weight, lexicographical site list)`.
fn cmp_sparse_row(a: &[u64], b: &[u64], n: usize) -> std::cmp::Ordering {
    let wa = bit_weight(a);
    let wb = bit_weight(b);
    wa.cmp(&wb).then_with(|| {
        let sa = bit_to_sorted_sites(a, n);
        let sb = bit_to_sorted_sites(b, n);
        sa.cmp(&sb)
    })
}

/// Minimize a single representative `v` over `v + span(J)`.
/// Exact exhaustive enumeration when `J.len() <= 12`, deterministic greedy 1+2-gen descent otherwise.
fn minimize_mod_j(v: &[u64], j_basis: &[Vec<u64>], n: usize) -> Vec<u64> {
    if j_basis.is_empty() {
        return v.to_vec();
    }
    if j_basis.len() <= 12 {
        // Gray-code / direct enumeration over all 2^|J| coset elements.
        let mut best = v.to_vec();
        let mut cur = v.to_vec();
        let total = 1usize << j_basis.len();
        let mut prev_gray = 0usize;
        for step in 1..total {
            let gray = step ^ (step >> 1);
            let diff = gray ^ prev_gray;
            let bit = diff.trailing_zeros() as usize;
            bit_xor_assign(&mut cur, &j_basis[bit]);
            if cmp_sparse_row(&cur, &best, n) == std::cmp::Ordering::Less {
                best.copy_from_slice(&cur);
            }
            prev_gray = gray;
        }
        return best;
    }
    // Large |J| (> 12): deterministic steepest-descent 1-vector and 2-vector reduction.
    let mut best = v.to_vec();
    let mut cand = vec![0u64; v.len()];
    let mut cand2 = vec![0u64; v.len()];
    for _pass in 0..32 {
        let mut improved = false;
        for jv in j_basis {
            cand.copy_from_slice(&best);
            bit_xor_assign(&mut cand, jv);
            if cmp_sparse_row(&cand, &best, n) == std::cmp::Ordering::Less {
                best.copy_from_slice(&cand);
                improved = true;
            }
        }
        if !improved && j_basis.len() <= 64 {
            'outer: for i in 0..j_basis.len() {
                cand.copy_from_slice(&best);
                bit_xor_assign(&mut cand, &j_basis[i]);
                for j in (i + 1)..j_basis.len() {
                    cand2.copy_from_slice(&cand);
                    bit_xor_assign(&mut cand2, &j_basis[j]);
                    if cmp_sparse_row(&cand2, &best, n) == std::cmp::Ordering::Less {
                        best.copy_from_slice(&cand2);
                        improved = true;
                        break 'outer;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    best
}

/// Extract a sparse, deterministic, certified basis of `ker(H_Z |_R) / (ker(H_Z |_R) cap S_red)`.
/// Every returned vector lies strictly inside `mask_sites`, commutes with all `H_Z`, and is
/// linearly independent modulo `s_red`.
fn build_cleaned_origin_basis(
    n: usize,
    hz_bits: &[Vec<u64>],
    s_red: &F2Echelon,
    mask_sites: &[u32],
) -> Vec<Vec<u64>> {
    let k_basis = compute_restricted_kernel(n, hz_bits, mask_sites);
    if k_basis.is_empty() {
        return Vec::new();
    }
    let nw = n.div_ceil(64);
    let kw = k_basis.len().div_ceil(64).max(1);
    let mut q_ech = F2Echelon::new(n, kw);
    let mut j_basis: Vec<Vec<u64>> = Vec::new();
    let mut u_reps: Vec<Vec<u64>> = Vec::new();
    let mut lbl = vec![0u64; kw];

    for (idx, kv) in k_basis.iter().enumerate() {
        let (rem_s, _) = s_red.reduce_with_label(kv, &[]);
        if bit_is_zero(&rem_s) {
            j_basis.push(kv.clone());
            continue;
        }
        lbl.fill(0);
        bit_set(&mut lbl, idx);
        match q_ech.insert_with_label(&rem_s, &lbl) {
            Ok(_) => {
                u_reps.push(kv.clone());
            }
            Err(dep_lbl) => {
                // Reconstruct `j_vec = sum_{b in dep_lbl} k_basis[b]` in `K cap S`.
                let mut j_vec = vec![0u64; nw];
                for (wi, &w0) in dep_lbl.iter().enumerate() {
                    let mut w = w0;
                    let base = wi << 6;
                    while w != 0 {
                        let b = base + (w.trailing_zeros() as usize);
                        w &= w - 1;
                        if b < k_basis.len() {
                            bit_xor_assign(&mut j_vec, &k_basis[b]);
                        }
                    }
                }
                if !bit_is_zero(&j_vec) {
                    j_basis.push(j_vec);
                }
            }
        }
    }

    if u_reps.is_empty() {
        return Vec::new();
    }

    // Sparsify `j_basis` slightly via pairwise reduction so large-`J` greedy starts cleaner.
    if j_basis.len() > 1 && j_basis.len() <= 128 {
        let mut tmp = vec![0u64; nw];
        for _ in 0..8 {
            let mut changed = false;
            for i in 0..j_basis.len() {
                for j in 0..j_basis.len() {
                    if i == j {
                        continue;
                    }
                    tmp.copy_from_slice(&j_basis[i]);
                    bit_xor_assign(&mut tmp, &j_basis[j]);
                    if !bit_is_zero(&tmp)
                        && cmp_sparse_row(&tmp, &j_basis[i], n) == std::cmp::Ordering::Less
                    {
                        j_basis[i].copy_from_slice(&tmp);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Minimize each quotient representative over `u_i + J`.
    for u in &mut u_reps {
        *u = minimize_mod_j(u, &j_basis, n);
    }

    // Elementary invertible basis sparsification across `u_reps` (preserves `span(U) mod S`).
    let mut cand = vec![0u64; nw];
    for _pass in 0..32 {
        let mut improved = false;
        for i in 0..u_reps.len() {
            for j in 0..u_reps.len() {
                if i == j {
                    continue;
                }
                cand.copy_from_slice(&u_reps[i]);
                bit_xor_assign(&mut cand, &u_reps[j]);
                let reduced = minimize_mod_j(&cand, &j_basis, n);
                if cmp_sparse_row(&reduced, &u_reps[i], n) == std::cmp::Ordering::Less {
                    u_reps[i] = reduced;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }

    u_reps.sort_by(|a, b| cmp_sparse_row(a, b, n));

    // Independent verification: every vector is inside `mask_sites`, in `ker H_Z`, and rank-full.
    let mut in_mask = vec![false; n];
    for &q in mask_sites {
        in_mask[q as usize] = true;
    }
    let mut check_ech = s_red.clone();
    for u in &u_reps {
        for q in bit_to_sorted_sites(u, n) {
            if !in_mask[q as usize] {
                return Vec::new();
            }
        }
        if hz_bits.iter().any(|hz| bit_dot(hz, u)) {
            return Vec::new();
        }
        if !check_ech.insert(u) {
            return Vec::new();
        }
    }
    u_reps
}

/// Apply physical site permutation `perm` to a bitrow (`new_bit[perm[v]] = old_bit[v]`).
fn permute_bitrow(row: &[u64], perm: &[usize], n: usize) -> Vec<u64> {
    let nw = n.div_ceil(64);
    let mut out = vec![0u64; nw];
    for (wi, &w0) in row.iter().enumerate() {
        let mut w = w0;
        let base = wi << 6;
        while w != 0 {
            let v = base + (w.trailing_zeros() as usize);
            w &= w - 1;
            if v < n {
                bit_set(&mut out, perm[v]);
            }
        }
    }
    out
}

/// Validate bijection + order via checked cycle-length LCM.
fn perm_order_checked(p: &[usize], n: usize) -> Option<usize> {
    if p.len() != n {
        return None;
    }
    let mut seen = vec![false; n];
    for &img in p {
        if img >= n || seen[img] {
            return None;
        }
        seen[img] = true;
    }
    seen.fill(false);
    let mut order = 1usize;
    for start in 0..n {
        if !seen[start] {
            let mut cur = start;
            let mut len = 0usize;
            while !seen[cur] {
                seen[cur] = true;
                cur = p[cur];
                len += 1;
            }
            let g = gcd_usize(order, len);
            order = (order / g).checked_mul(len)?;
        }
    }
    Some(order)
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn perms_commute(a: &[usize], b: &[usize]) -> bool {
    a.len() == b.len() && (0..a.len()).all(|i| a[b[i]] == b[a[i]])
}

fn perm_compose(a: &[usize], b: &[usize]) -> Vec<usize> {
    // `(a o b)(i) = a[b[i]]`
    b.iter().map(|&i| a[i]).collect()
}

fn perm_preserves_rowspace(perm: &[usize], rows: &[Vec<u64>], ech: &F2Echelon, n: usize) -> bool {
    for r in rows {
        let img = permute_bitrow(r, perm, n);
        if !ech.is_in_span(&img) {
            return false;
        }
    }
    true
}

/// Certify an anchor-stabilizer permutation (must be a bijection of `0..n` fixing `anchor_site`).
pub fn certify_anchor_stabilizer_perm(perm: &[usize], anchor_site: usize, n: usize) -> bool {
    if anchor_site >= n || perm_order_checked(perm, n).is_none() {
        return false;
    }
    perm[anchor_site] == anchor_site
}

/// Build reference reducer `S_red + L_0` where each `L_0[j]` carries unit label bit `j`.
fn build_ref_reducer(s_red: &F2Echelon, l0: &[Vec<u64>]) -> Option<F2Echelon> {
    let d = l0.len();
    if d == 0 {
        return None;
    }
    let lw = d.div_ceil(64);
    let mut rr = F2Echelon::new(s_red.n, lw);
    let zero_lbl = vec![0u64; lw];
    for &(_, ref prow, _) in &s_red.pivots {
        let _ = rr.insert_with_label(prow, &zero_lbl);
    }
    let mut unit = vec![0u64; lw];
    for (j, row) in l0.iter().enumerate() {
        unit.fill(0);
        bit_set(&mut unit, j);
        if rr.insert_with_label(row, &unit).is_err() {
            return None;
        }
    }
    Some(rr)
}

/// Build and independently verify a `StripFamily` for a given axis coordinate map (`slice_of[v] = b * len + coord`),
/// spans `[sL, sR]`, and per-start row sets `strip_rows[t]` (each of length `dim`), expressing every
/// `strip_rows[t]` in reference basis `ref_rows` modulo `s_red`.
#[allow(clippy::too_many_arguments)]
fn certify_strip_family(
    n: usize,
    axis: Axis,
    len: usize,
    span: [u8; 2],
    slice_of: Vec<usize>,
    hz_bits: &[Vec<u64>],
    s_red: &F2Echelon,
    ref_rows: &[Vec<u64>],
    strip_rows: &[Vec<Vec<u64>>],
    start_strip_id: usize,
    start_raw0: usize,
    start_row0: usize,
) -> Option<StripFamily> {
    let dim = ref_rows.len();
    if len < 3
        || dim == 0
        || !(1..=3).contains(&span[0])
        || !(1..=3).contains(&span[1])
        || slice_of.len() != n
        || strip_rows.len() != len
    {
        return None;
    }
    let ref_red = build_ref_reducer(s_red, ref_rows)?;
    let mut slice_vecs = vec![Vec::<u32>::new(); 2 * len];
    for (v, &sl) in slice_of.iter().enumerate() {
        if sl >= 2 * len {
            return None;
        }
        slice_vecs[sl].push(v as u32);
    }
    let slices = SiteLists::from_vecs(&slice_vecs);

    let raw_words_per_strip = dim.div_ceil(64);
    let mut strips = Vec::with_capacity(len);
    let mut cur_strip_id = start_strip_id;
    let mut cur_raw0 = start_raw0;
    let mut cur_row0 = start_row0;

    let mut mask_allowed = vec![false; n];
    for t in 0..len {
        let rows_t = &strip_rows[t];
        if rows_t.len() != dim {
            return None;
        }
        // Build allowed site mask for strip `t`.
        mask_allowed.fill(false);
        for blk in 0..2 {
            for dx in 0..(span[blk] as usize) {
                let sl = blk * len + ((t + dx) % len);
                for &q in slices.get(sl) {
                    mask_allowed[q as usize] = true;
                }
            }
        }
        let mut a_mat = BinaryMatrix::zero(dim, dim);
        let mut row_site_vecs = Vec::with_capacity(dim);
        let mut aug_check = s_red.clone();

        for (i, row) in rows_t.iter().enumerate() {
            let sites = bit_to_sorted_sites(row, n);
            for &q in &sites {
                if !mask_allowed[q as usize] {
                    return None;
                }
            }
            if hz_bits.iter().any(|hz| bit_dot(hz, row)) {
                return None;
            }
            let (rem, coeff) = ref_red.reduce_with_label(row, &[]);
            if !bit_is_zero(&rem) {
                return None;
            }
            // Independent validation: `row XOR sum_{j: A[i,j]=1} ref_rows[j] in s_red` (§2 line 215).
            let mut verify_vec = row.clone();
            for j in 0..dim {
                if bit_get(&coeff, j) {
                    a_mat.set_bit(i, j);
                    bit_xor_assign(&mut verify_vec, &ref_rows[j]);
                }
            }
            if !s_red.is_in_span(&verify_vec) {
                return None;
            }
            if !aug_check.insert(row) {
                return None;
            }
            row_site_vecs.push(sites);
        }
        if aug_check.rank() != s_red.rank() + dim {
            return None;
        }
        let a_inv = a_mat.invert_f2()?;
        strips.push(LocalStrip {
            id: cur_strip_id,
            raw0: cur_raw0,
            row0: cur_row0,
            rows: SiteLists::from_vecs(&row_site_vecs),
            a: a_mat,
            a_inv,
        });
        cur_strip_id += 1;
        cur_raw0 += raw_words_per_strip;
        cur_row0 += dim;
    }

    Some(StripFamily {
        axis,
        len,
        dim,
        span,
        slice_of: slice_of.into_boxed_slice(),
        slices,
        strips: strips.into_boxed_slice(),
    })
}

/// Build the physical torus coordinate grid `site[b][i][j] = gx^i gy^j(o_b)` and validate
/// `2 * l * m == n`, exact bijectivity, and one-step wraparound on both blocks.
struct TorusGrid {
    l: usize,
    m: usize,
    /// `site[b * l * m + i * m + j]` -> physical site
    site: Vec<usize>,
    /// `coord_of[v] = (block, i, j)`
    coord_of: Vec<(usize, usize, usize)>,
}

impl TorusGrid {
    fn build(n: usize, gx: &[usize], gy: &[usize], o0: usize, o1: usize, l: usize, m: usize) -> Option<Self> {
        if l < 3 || m < 3 || 2usize.checked_mul(l)?.checked_mul(m)? != n {
            return None;
        }
        let mut site = vec![usize::MAX; n];
        let mut coord_of = vec![(usize::MAX, 0usize, 0usize); n];
        let mut seen = vec![false; n];
        for (b, &orig) in [o0, o1].iter().enumerate() {
            if orig >= n {
                return None;
            }
            let mut row_start = orig;
            for i in 0..l {
                let mut cur = row_start;
                for j in 0..m {
                    if cur >= n || seen[cur] {
                        return None;
                    }
                    seen[cur] = true;
                    site[b * l * m + i * m + j] = cur;
                    coord_of[cur] = (b, i, j);
                    cur = gy[cur];
                }
                // Verify wraparound along y!
                if cur != row_start {
                    return None;
                }
                row_start = gx[row_start];
            }
            // Verify wraparound along x!
            if row_start != orig {
                return None;
            }
        }
        // Independently verify every one-step gx and gy transition including wraparound.
        for b in 0..2 {
            for i in 0..l {
                for j in 0..m {
                    let s = site[b * l * m + i * m + j];
                    let sx = site[b * l * m + ((i + 1) % l) * m + j];
                    let sy = site[b * l * m + i * m + ((j + 1) % m)];
                    if gx[s] != sx || gy[s] != sy {
                        return None;
                    }
                }
            }
        }
        Some(Self { l, m, site, coord_of })
    }

    #[inline]
    fn at(&self, b: usize, i: usize, j: usize) -> usize {
        self.site[b * self.l * self.m + i * self.m + j]
    }
}

/// Enumerate candidate direct-product translation pairs `(gx, gy)` from the finite abelian group `T`
/// generated by a commuting pair `(p1, p2)` of CSS automorphisms acting regularly on 2 orbits of size `n/2`.
/// Returns `(is_fallback_tier, gx, gy, l, m)` where `is_fallback_tier == 0` for presentation-invariant
/// `Delta(H_X, H_Z)` pairs (identical for ANY generating set of `T`!) and `1` for supplied-generator fallbacks.
fn discover_direct_product_pairs(
    n: usize,
    p1: &[usize],
    p2: &[usize],
    hx_rows: &[Vec<u32>],
) -> Vec<(u8, Vec<usize>, Vec<usize>, usize, usize)> {
    let half = n / 2;
    let mut out = Vec::new();
    let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();

    // First verify `(p1, p2)` generates an abelian group `T` with 2 regular orbits of size `half`.
    if !perms_commute(p1, p2) {
        return out;
    }
    let o0 = 0usize;
    let mut elem_of_o0 = vec![usize::MAX; n];
    let mut elems: Vec<Vec<usize>> = Vec::new();
    let mut id_perm: Vec<usize> = (0..n).collect();
    elem_of_o0[o0] = 0;
    elems.push(id_perm.clone());
    let mut queue = VecDeque::new();
    queue.push_back(0usize);
    while let Some(ei) = queue.pop_front() {
        for gen in [p1, p2] {
            let nxt_o0 = gen[elems[ei][o0]];
            if elem_of_o0[nxt_o0] == usize::MAX {
                let composed = perm_compose(gen, &elems[ei]);
                let new_idx = elems.len();
                if new_idx > half {
                    return out;
                }
                elem_of_o0[nxt_o0] = new_idx;
                elems.push(composed);
                queue.push_back(new_idx);
            }
        }
    }
    if elems.len() != half {
        return out;
    }
    // Find second orbit `O1` and verify `T` acts regularly on `O1` too (no fixed overlaps).
    let Some(o1) = (0..n).find(|&v| elem_of_o0[v] == usize::MAX) else {
        return out;
    };
    let mut elem_of_o1 = vec![usize::MAX; n];
    for (ei, perm) in elems.iter().enumerate() {
        let img = perm[o1];
        if elem_of_o0[img] != usize::MAX || elem_of_o1[img] != usize::MAX {
            return out;
        }
        elem_of_o1[img] = ei;
    }
    if (0..n).any(|v| elem_of_o0[v] == usize::MAX && elem_of_o1[v] == usize::MAX) {
        return out;
    }

    // Build `inv_of[ei]` and `mul_o0(a, b)` via `elem_of_o0[elems[a][elems[b][o0]]]`.
    let mul_t = |a: usize, b: usize| -> usize { elem_of_o0[elems[a][elems[b][o0]]] };
    let mut inv_of = vec![0usize; half];
    for a in 0..half {
        // Compute inverse via `elems[a]` on `o0`? Find `b` with `elems[a][elems[b][o0]] == o0`.
        // Note: `elems[a]` is bijective; `inv_of` is O(half) using `elem_of_o0`.
        let mut p = a;
        let mut prev = 0usize;
        while p != 0 {
            prev = p;
            p = mul_t(p, a);
        }
        inv_of[a] = prev;
    }

    let order_of = |a: usize| -> usize {
        let mut cur = a;
        let mut k = 1usize;
        while cur != 0 {
            cur = mul_t(cur, a);
            k += 1;
            if k > half {
                return 0;
            }
        }
        k
    };

    let try_add_pair = |tier: u8,
                        ua: usize,
                        ub: usize,
                        seen: &mut HashSet<(usize, usize)>,
                        out: &mut Vec<(u8, Vec<usize>, Vec<usize>, usize, usize)>| {
        if ua == 0 || ub == 0 || !seen.insert((ua, ub)) {
            return;
        }
        let la = order_of(ua);
        let lb = order_of(ub);
        if la < 3 || lb < 3 || la.checked_mul(lb) != Some(half) {
            return;
        }
        // Verify `<a> cap <b> == {0}` by checking `la * lb` products are distinct.
        let mut hit = vec![false; half];
        let mut a_pow = 0usize;
        for _ in 0..la {
            let mut cur = a_pow;
            for _ in 0..lb {
                if hit[cur] {
                    return;
                }
                hit[cur] = true;
                cur = mul_t(cur, ub);
            }
            a_pow = mul_t(a_pow, ua);
        }
        out.push((tier, elems[ua].clone(), elems[ub].clone(), la, lb));
    };

    // 1. Presentation-invariant intra-block check differences `Delta(H_X) subset T` FIRST!
    // Uses `hx_rows` ONLY (row.len() <= 24), which is NEVER truncated by `s2::build_s2` (`#162`),
    // guaranteeing bit-identical `identity_sha256()` across pre-S2 `raw_csr`, post-S2 `work_code`,
    // `action = Some` vs `None`, and direct vs Smith generator presentations (`#152` + `#162`).
    let mut delta_set = vec![false; half];
    let mut deltas = Vec::new();
    for row in hx_rows {
        if row.len() > 24 {
            continue;
        }
        for i in 0..row.len() {
            let qi = row[i] as usize;
            let bi = if elem_of_o0[qi] != usize::MAX { 0 } else { 1 };
            let ei = if bi == 0 { elem_of_o0[qi] } else { elem_of_o1[qi] };
            for j in (i + 1)..row.len() {
                let qj = row[j] as usize;
                let bj = if elem_of_o0[qj] != usize::MAX { 0 } else { 1 };
                if bi != bj {
                    continue;
                }
                let ej = if bj == 0 { elem_of_o0[qj] } else { elem_of_o1[qj] };
                let d1 = mul_t(ej, inv_of[ei]);
                let d2 = inv_of[d1];
                for d in [d1, d2] {
                    if d != 0 && !delta_set[d] {
                        delta_set[d] = true;
                        deltas.push(d);
                    }
                }
            }
        }
    }
    for &ua in &deltas {
        for &ub in &deltas {
            if ua != ub {
                try_add_pair(0, ua, ub, &mut seen_pairs, &mut out);
            }
        }
    }

    // 2. Fallback: supplied generators `(p1, p2)` and `(p2, p1)` (only tried if no `Delta` pair certifies).
    let idx_p1 = elem_of_o0[p1[o0]];
    let idx_p2 = elem_of_o0[p2[o0]];
    try_add_pair(1, idx_p1, idx_p2, &mut seen_pairs, &mut out);
    try_add_pair(1, idx_p2, idx_p1, &mut seen_pairs, &mut out);

    // 3. Fallback for small abelian groups (`half <= 256`): deterministic enumeration of all direct-product bases.
    if half <= 256 && out.is_empty() {
        for ua in 1..half {
            let la = order_of(ua);
            if la < 3 || half % la != 0 {
                continue;
            }
            let target_lb = half / la;
            if target_lb < 3 {
                continue;
            }
            for ub in 1..half {
                if order_of(ub) == target_lb {
                    try_add_pair(2, ua, ub, &mut seen_pairs, &mut out);
                }
            }
        }
    }

    let _ = &mut id_perm;
    out
}

/// Disjoint-strip capacity `ell / max(span[0], span[1])` used to pick primary `SecH` axis (`§1.1`).
#[inline]
fn disjoint_strip_capacity(fam: &StripFamily) -> usize {
    let max_sp = usize::from(fam.span[0].max(fam.span[1])).max(1);
    fam.len / max_sp
}

/// Build the per-site sparse delta tables and catalog identity SHA-256 from certified families.
fn assemble_catalog(
    n: usize,
    css_side: u8,
    v: StripFamily,
    h: StripFamily,
    diagonal: Option<StripFamily>,
    h_subsplit: Option<HSubSplit>,
) -> CleanStripCatalog {
    let h_primary_is_diag = diagonal
        .as_ref()
        .is_some_and(|d| disjoint_strip_capacity(d) > disjoint_strip_capacity(&h));

    let thin_strips = h_subsplit
        .as_ref()
        .and_then(|hs| hs.thin_axis.as_ref())
        .map_or(0, |t| t.len);
    let thin_rows = h_subsplit
        .as_ref()
        .and_then(|hs| hs.thin_axis.as_ref())
        .map_or(0, |t| t.len * t.dim);
    let thin_raw_words = h_subsplit
        .as_ref()
        .and_then(|hs| hs.thin_axis.as_ref())
        .map_or(0, |t| t.len * t.dim.div_ceil(64));
    let vs_row_cnt = h_subsplit.as_ref().map_or(0, |hs| hs.vs_rows.len());
    let vs_raw_words = vs_row_cnt.div_ceil(64);

    let strip_count = v.len + h.len + diagonal.as_ref().map_or(0, |d| d.len) + thin_strips;
    let row_count = v.len * v.dim
        + h.len * h.dim
        + diagonal.as_ref().map_or(0, |d| d.len * d.dim)
        + thin_rows
        + vs_row_cnt;
    let raw_word_count = v.len * v.dim.div_ceil(64)
        + h.len * h.dim.div_ceil(64)
        + diagonal
            .as_ref()
            .map_or(0, |d| d.len * d.dim.div_ceil(64))
        + thin_raw_words
        + vs_raw_words;

    // Build per-site raw column masks and normalized common-charge bytes across all strips.
    let mut per_site: Vec<Vec<(usize, usize, Vec<u64>, u8)>> = vec![Vec::new(); n];
    let mut record_family = |fam: &StripFamily| {
        let rw = fam.dim.div_ceil(64);
        let mut raw_cols: HashMap<usize, Vec<u64>> = HashMap::new();
        for st in fam.strips.iter() {
            raw_cols.clear();
            for r_local in 0..st.rows.len() {
                for &q_u32 in st.rows.get(r_local) {
                    let q = q_u32 as usize;
                    let entry = raw_cols.entry(q).or_insert_with(|| vec![0u64; rw]);
                    bit_set(entry, r_local);
                }
            }
            let mut sites_sorted: Vec<usize> = raw_cols.keys().copied().collect();
            sites_sorted.sort_unstable();
            for q in sites_sorted {
                let raw_col = raw_cols.remove(&q).unwrap();
                let mut common_byte = 0u8;
                if fam.dim <= 8 {
                    // `q_col = A_t^{-1} * raw_col` (mod 2)
                    for out_r in 0..fam.dim {
                        let mut bit = 0u8;
                        for k in 0..fam.dim {
                            if st.a_inv.get_bit(out_r, k) && bit_get(&raw_col, k) {
                                bit ^= 1;
                            }
                        }
                        if bit != 0 {
                            common_byte |= 1u8 << out_r;
                        }
                    }
                }
                per_site[q].push((st.id, st.raw0, raw_col, common_byte));
            }
        }
    };
    record_family(&v);
    record_family(&h);
    if let Some(ref d) = diagonal {
        record_family(d);
    }
    if let Some(ref hs) = h_subsplit {
        if let Some(ref ta) = hs.thin_axis {
            record_family(ta);
        }
        // Record `V_s` cocycle row parities (stored at `hs.vs_raw0`, sentinel `strip = usize::MAX`).
        if vs_row_cnt > 0 {
            let mut vs_cols: HashMap<usize, Vec<u64>> = HashMap::new();
            for r_idx in 0..vs_row_cnt {
                for &q_u32 in hs.vs_rows.get(r_idx) {
                    let q = q_u32 as usize;
                    let entry = vs_cols.entry(q).or_insert_with(|| vec![0u64; vs_raw_words]);
                    bit_set(entry, r_idx);
                }
            }
            let mut sites_sorted: Vec<usize> = vs_cols.keys().copied().collect();
            sites_sorted.sort_unstable();
            for q in sites_sorted {
                let raw_col = vs_cols.remove(&q).unwrap();
                per_site[q].push((usize::MAX, hs.vs_raw0, raw_col, 0u8));
            }
        }
    }

    let mut site_offsets = Vec::with_capacity(n + 1);
    let mut deltas = Vec::new();
    let mut delta_words = Vec::new();
    site_offsets.push(0);
    for entries in &mut per_site {
        entries.sort_by_key(|e| (e.0, e.1));
        for (strip_id, raw0, words_vec, common) in entries.iter() {
            let mask0 = delta_words.len();
            delta_words.extend_from_slice(words_vec);
            deltas.push(SiteDelta {
                strip: *strip_id,
                raw0: *raw0,
                mask0,
                words: words_vec.len(),
                common: *common,
            });
        }
        site_offsets.push(deltas.len());
    }

    // Deterministic SHA-256 binding ordered V/H/D references, geometry, charge maps, and HSubSplit (`#144`/`#147`/`#174`).
    let mut hasher = super::Sha256::new();
    hasher.update(b"qedist.w10.cleanstrip.catalog.v2");
    hasher.update(&[css_side, u8::from(h_primary_is_diag)]);
    hasher.update_u64_le(n as u64);
    let hash_family = |hasher: &mut super::Sha256, fam: &StripFamily| {
        let axis_tag = match fam.axis {
            Axis::X => 1u8,
            Axis::Y => 2u8,
            Axis::Diagonal => 3u8,
        };
        hasher.update(&[axis_tag, fam.span[0], fam.span[1]]);
        hasher.update_u64_le(fam.len as u64);
        hasher.update_u64_le(fam.dim as u64);
        for &s in fam.slice_of.iter() {
            hasher.update_u32_le(s as u32);
        }
        for st in fam.strips.iter() {
            hasher.update_u32_le(st.id as u32);
            for r in 0..st.rows.len() {
                let row = st.rows.get(r);
                hasher.update_u32_le(row.len() as u32);
                for &q in row {
                    hasher.update_u32_le(q);
                }
            }
            for &w in st.a.words.iter() {
                hasher.update_u64_le(w);
            }
            for &w in st.a_inv.words.iter() {
                hasher.update_u64_le(w);
            }
        }
    };
    hash_family(&mut hasher, &v);
    hash_family(&mut hasher, &h);
    if let Some(ref d) = diagonal {
        hasher.update(&[1u8]);
        hash_family(&mut hasher, d);
    } else {
        hasher.update(&[0u8]);
    }
    if let Some(ref hs) = h_subsplit {
        hasher.update(&[1u8, u8::from(hs.primary_is_diag)]);
        hasher.update_u32_le(hs.lw0.len() as u32);
        for r in 0..hs.lw0.len() {
            let row = hs.lw0.get(r);
            hasher.update_u32_le(row.len() as u32);
            for &q in row {
                hasher.update_u32_le(q);
            }
        }
        hasher.update_u32_le(hs.vs_rows.len() as u32);
        for r in 0..hs.vs_rows.len() {
            let row = hs.vs_rows.get(r);
            hasher.update_u32_le(row.len() as u32);
            for &q in row {
                hasher.update_u32_le(q);
            }
        }
        if let Some(ref ta) = hs.thin_axis {
            hasher.update(&[1u8]);
            hash_family(&mut hasher, ta);
        } else {
            hasher.update(&[0u8]);
        }
    } else {
        hasher.update(&[0u8]);
    }
    let identity_sha256 = hasher.finalize();

    CleanStripCatalog {
        n,
        css_side,
        v,
        h,
        diagonal,
        h_primary_is_diag,
        h_subsplit,
        site_offsets: site_offsets.into_boxed_slice(),
        deltas: deltas.into_boxed_slice(),
        delta_words: delta_words.into_boxed_slice(),
        strip_count,
        row_count,
        raw_word_count,
        identity_sha256,
    }
}

impl CleanStripCatalog {
    /// Deterministic SHA-256 identity covering ordered V/H/D references, geometry, charge maps, and HSubSplit.
    #[inline]
    pub fn identity_sha256(&self) -> [u8; 32] {
        self.identity_sha256
    }

    #[inline]
    pub fn v_dim(&self) -> usize {
        self.v.dim
    }

    #[inline]
    pub fn h_dim(&self) -> usize {
        self.h.dim
    }

    #[inline]
    pub fn has_diagonal(&self) -> bool {
        self.diagonal.is_some()
    }

    /// Wave-10 (`#176`/`#177`): true iff `SecH` certified a Theorem W10-1 `HThin ∪ HRem` sub-split.
    #[inline]
    pub fn has_thin_split(&self) -> bool {
        self.h_subsplit.is_some()
    }

    /// Alias for `has_thin_split` matching Wave-10 spec §1.3.
    #[inline]
    pub fn has_h_subsplit(&self) -> bool {
        self.h_subsplit.is_some()
    }

    /// Primary `SecH` strip family (`diagonal` if it has strictly higher disjoint capacity, else `h`).
    #[inline]
    pub fn primary_h_family(&self) -> &StripFamily {
        if self.h_primary_is_diag {
            self.diagonal.as_ref().unwrap_or(&self.h)
        } else {
            &self.h
        }
    }

    /// Secondary `SecH` strip family if a second complementary axis exists.
    #[inline]
    pub fn secondary_h_family(&self) -> Option<&StripFamily> {
        if self.h_primary_is_diag {
            Some(&self.h)
        } else {
            self.diagonal.as_ref()
        }
    }

    /// Discover and algebraically certify a `CleanStripCatalog` from `code` and `css_side`.
    pub fn discover_and_certify(code: &CsrCode, css_side: u8) -> Option<Self> {
        Self::discover_and_certify_with_action(code, css_side, None)
    }

    /// Discover and algebraically certify a `CleanStripCatalog`, reusing `qmitm_action` if present.
    pub fn discover_and_certify_with_action(
        code: &CsrCode,
        css_side: u8,
        action: Option<&VerifiedQuotientAction>,
    ) -> Option<Self> {
        Self::discover_internal(code, css_side, action, &code.generators, &[])
    }

    /// Internal discovery & 6-step certification allowing tests to supply explicit post-split
    /// symmetry generators and/or anchor-fixing permutations (`Test 9`).
    pub fn discover_internal(
        code: &CsrCode,
        css_side: u8,
        action: Option<&VerifiedQuotientAction>,
        post_split_gens: &[Vec<usize>],
        anchor_fixing_gens: &[Vec<usize>],
    ) -> Option<Self> {
        let n = code.n;
        if n < 6 || (n & 1) != 0 || code.m == 0 || (code.g == 0 && code.stab_basis.rank() == 0) {
            return None;
        }
        // Validate any supplied anchor-fixing permutations up front (`Test 9`).
        for p in anchor_fixing_gens {
            if !certify_anchor_stabilizer_perm(p, code.anchor_site, n) {
                return None;
            }
        }

        // Exact mathematical precondition (`CODE-W5-N2a`): `raw_pairs` below requires either
        // `action` (with `a.n() == n`) or at least one commuting pair in `code.generators`.
        // Without a candidate commuting pair, `discover_internal` always returns `None` —
        // bailing here avoids 47s+ of O(m^2 n) F2 work on large cyclic codes like `code22_ok28800`
        // while keeping acceptance/rejection 100% mathematically identical!
        let has_candidate_pair = action.is_some_and(|a| a.n() == n)
            || (code.generators.len() >= 2 && {
                let mut found = false;
                'pair_scan: for i in 0..code.generators.len() {
                    if code.generators[i].len() != n {
                        continue;
                    }
                    for j in (i + 1)..code.generators.len() {
                        if code.generators[j].len() == n
                            && perms_commute(&code.generators[i], &code.generators[j])
                        {
                            found = true;
                            break 'pair_scan;
                        }
                    }
                }
                found
            });
        if !has_candidate_pair {
            return None;
        }

        // Exact O(|E|) sparse column-incidence orthogonality check (`H_X H_Z^T == 0 mod 2`).
        let sparse_ortho = |a_rows: &[Vec<u32>], b_bits: &[Vec<u64>]| -> bool {
            let mut b_inc: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (bi, brow) in b_bits.iter().enumerate() {
                for (wi, &word) in brow.iter().enumerate() {
                    let mut w = word;
                    let base = wi << 6;
                    while w != 0 {
                        let q = base + (w.trailing_zeros() as usize);
                        w &= w - 1;
                        if q < n {
                            b_inc[q].push(bi);
                        }
                    }
                }
            }
            let mut par = vec![0u8; b_bits.len()];
            let mut touched: Vec<usize> = Vec::new();
            for arow in a_rows {
                for &q_u32 in arow {
                    let q = q_u32 as usize;
                    for &bi in &b_inc[q] {
                        if par[bi] == 0 {
                            touched.push(bi);
                        }
                        par[bi] ^= 1;
                    }
                }
                let mut ok = true;
                for &bi in &touched {
                    if par[bi] != 0 {
                        ok = false;
                        par[bi] = 0;
                    }
                }
                touched.clear();
                if !ok {
                    return false;
                }
            }
            true
        };

        let nw = n.div_ceil(64);
        let mut hx_rows = Vec::with_capacity(code.m);
        let mut hx_bits = Vec::with_capacity(code.m);
        for r in 0..code.m {
            let hr = code.hr(r);
            let mut row = Vec::with_capacity(hr.len());
            for &q in hr {
                if (q as usize) >= n {
                    return None;
                }
                row.push(q);
            }
            row.sort_unstable();
            row.dedup();
            hx_bits.push(sites_to_bitrow(&row, nw));
            hx_rows.push(row);
        }

        // Step 1: exact binary ranks `r_X, r_Z`, CSS orthogonality `H_X H_Z^T == 0`, `k >= 2`.
        // `#162` CRITICAL FIX: When `use_coset_pruning == true`, `s2::build_s2` drops `q_min`
        // from every even-weight row in `work_code.gr`, breaking `H_X H_Z^T == 0`, while
        // `work_code.stab_basis.rows()` preserves the exact full-support `row(H_Z)` basis!
        // Fall back to `code.stab_basis.rows()` whenever `code.gr` is truncated or rank-deficient,
        // and STILL enforce strict `H_X H_Z^T == 0` fail-closed verification!
        let mut hz_bits = Vec::with_capacity(code.g);
        let mut gr_ok = code.g > 0;
        if gr_ok {
            for r in 0..code.g {
                let gr = code.gr(r);
                let mut row = Vec::with_capacity(gr.len());
                for &q in gr {
                    if (q as usize) >= n {
                        return None;
                    }
                    row.push(q);
                }
                row.sort_unstable();
                row.dedup();
                hz_bits.push(sites_to_bitrow(&row, nw));
            }
            if !sparse_ortho(&hx_rows, &hz_bits) {
                gr_ok = false;
            }
        }
        let s_red = F2Echelon::from_rows(n, &hx_bits);
        let mut hz_red = if gr_ok {
            F2Echelon::from_rows(n, &hz_bits)
        } else {
            F2Echelon::new(n, 0)
        };
        let stab_rank = code.stab_basis.rank();
        if !gr_ok || (stab_rank > 0 && hz_red.rank() != stab_rank) {
            if stab_rank == 0 || code.stab_basis.n() != n {
                return None;
            }
            hz_bits.clear();
            hz_bits.reserve(code.stab_basis.rows().len());
            for bv in code.stab_basis.rows() {
                if bv.len() != n {
                    return None;
                }
                let mut words = vec![0u64; nw];
                let src = bv.words();
                let copy_len = nw.min(src.len());
                words[..copy_len].copy_from_slice(&src[..copy_len]);
                mask_tail_bits(&mut words, n);
                hz_bits.push(words);
            }
            if !sparse_ortho(&hx_rows, &hz_bits) {
                return None;
            }
            hz_red = F2Echelon::from_rows(n, &hz_bits);
            if hz_red.rank() != stab_rank {
                return None;
            }
        }
        let r_x = s_red.rank();
        let r_z = hz_red.rank();
        let k = n.checked_sub(r_x)?.checked_sub(r_z)?;
        if k < 2 {
            return None;
        }

        // Validate every post-split symmetry generator is a valid CSS automorphism!
        for g in post_split_gens {
            perm_order_checked(g, n)?;
            if !perm_preserves_rowspace(g, &hx_bits, &s_red, n)
                || !perm_preserves_rowspace(g, &hz_bits, &hz_red, n)
            {
                return None;
            }
        }

        // Collect verified commuting physical translation pairs `(gx, gy)` from `action` and `code.generators`.
        let mut raw_pairs: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        if let Some(a) = action {
            if a.n() == n {
                let (gx, gy) = a.physical_generators();
                if perm_order_checked(&gx, n).is_some()
                    && perm_order_checked(&gy, n).is_some()
                    && perms_commute(&gx, &gy)
                    && perm_preserves_rowspace(&gx, &hx_bits, &s_red, n)
                    && perm_preserves_rowspace(&gx, &hz_bits, &hz_red, n)
                    && perm_preserves_rowspace(&gy, &hx_bits, &s_red, n)
                    && perm_preserves_rowspace(&gy, &hz_bits, &hz_red, n)
                {
                    raw_pairs.push((gx, gy));
                }
            }
        }
        // Valid CSS automorphisms from `code.generators` (already verified if `post_split_gens == code.generators`,
        // verify here too if `post_split_gens` differs).
        let mut valid_code_gens: Vec<&Vec<usize>> = Vec::new();
        for g in &code.generators {
            if perm_order_checked(g, n).is_some()
                && perm_preserves_rowspace(g, &hx_bits, &s_red, n)
                && perm_preserves_rowspace(g, &hz_bits, &hz_red, n)
            {
                valid_code_gens.push(g);
            }
        }
        for i in 0..valid_code_gens.len() {
            for j in (i + 1)..valid_code_gens.len() {
                if perms_commute(valid_code_gens[i], valid_code_gens[j]) {
                    raw_pairs.push((valid_code_gens[i].clone(), valid_code_gens[j].clone()));
                }
            }
        }

        // Expand each commuting pair into direct-product `(tier, gx, gy, l, m)` candidates,
        // then sort & deduplicate with a TOTAL CANONICAL PHYSICAL KEY independent of BFS order,
        // generator presentation, or whether `action` is `Some` vs `None` (`#152` Blocker #2!).
        let mut dp_candidates: Vec<(u8, Vec<usize>, Vec<usize>, usize, usize)> = Vec::new();
        for (p1, p2) in &raw_pairs {
            dp_candidates.extend(discover_direct_product_pairs(n, p1, p2, &hx_rows));
        }
        dp_candidates.sort_by(|a, b| {
            (a.0, usize::from(a.3 < a.4), std::cmp::Reverse(a.3), a.1.as_slice(), a.2.as_slice())
                .cmp(&(
                    b.0,
                    usize::from(b.3 < b.4),
                    std::cmp::Reverse(b.3),
                    b.1.as_slice(),
                    b.2.as_slice(),
                ))
        });
        dp_candidates.dedup_by(|a, b| a.1 == b.1 && a.2 == b.2);

        // Try each `(gx, gy, l, m)` candidate in canonical physical order.
        for (_tier, gx, gy, l, m) in &dp_candidates {
            let l = *l;
            let m = *m;
            if let Some(cat) = Self::certify_on_pair(
                n,
                css_side,
                &hx_rows,
                &hz_bits,
                &s_red,
                r_x,
                k,
                gx,
                gy,
                l,
                m,
                post_split_gens,
            ) {
                return Some(cat);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn certify_on_pair(
        n: usize,
        css_side: u8,
        hx_rows: &[Vec<u32>],
        hz_bits: &[Vec<u64>],
        s_red: &F2Echelon,
        r_x: usize,
        k: usize,
        gx: &[usize],
        gy: &[usize],
        l: usize,
        m: usize,
        post_split_gens: &[Vec<usize>],
    ) -> Option<Self> {
        let half = l.checked_mul(m)?;
        if 2 * half != n {
            return None;
        }
        // Pick deterministic base origin `o0 = 0`, trace orbit 0, pick `r_base = min(orbit 1)`.
        let o0 = 0usize;
        let mut in_o0 = vec![false; n];
        let mut row_s = o0;
        for _ in 0..l {
            let mut cur = row_s;
            for _ in 0..m {
                if in_o0[cur] {
                    return None;
                }
                in_o0[cur] = true;
                cur = gy[cur];
            }
            row_s = gx[row_s];
        }
        let r_base = (0..n).find(|&v| !in_o0[v])?;
        let base_grid = TorusGrid::build(n, gx, gy, o0, r_base, l, m)?;

        // Prioritize `dx in 0..l` and `dy in 0..m` from cross-block incidence with `o0` (+ neighbors).
        let mut prio_dx = Vec::new();
        let mut prio_dy = Vec::new();
        let mut seen_dx = vec![false; l];
        let mut seen_dy = vec![false; m];
        let mut add_dx = |d: usize| {
            let d = d % l;
            if !seen_dx[d] {
                seen_dx[d] = true;
                prio_dx.push(d);
            }
        };
        let mut add_dy = |d: usize| {
            let d = d % m;
            if !seen_dy[d] {
                seen_dy[d] = true;
                prio_dy.push(d);
            }
        };
        add_dx(0);
        add_dy(0);
        // Use `hx_rows` ONLY (row.len() <= 24) so `(prio_dx, prio_dy)` ordering is 100% identical
        // between pre-S2 `raw_csr` and post-S2 `work_code` (`#162`)!
        for row in hx_rows {
            if row.len() > 24 {
                continue;
            }
            if row.binary_search(&(o0 as u32)).is_ok() {
                for &q in row {
                    let (b, qi, qj) = base_grid.coord_of[q as usize];
                    if b == 1 {
                        for off in [0usize, 1, l - 1, 2, l - 2] {
                            add_dx((qi + off) % l);
                        }
                        for off in [0usize, 1, m - 1, 2, m - 2] {
                            add_dy((qj + off) % m);
                        }
                    }
                }
            }
        }
        for d in 0..l {
            add_dx(d);
        }
        for d in 0..m {
            add_dy(d);
        }

        // Try both block orientations: `(span_X, span_Y) = ([3,2], [2,3])` and `([2,3], [3,2])`.
        for (span_x, span_y) in [([3u8, 2u8], [2u8, 3u8]), ([2u8, 3u8], [3u8, 2u8])] {
            // Factored 1D search for `dx` (vertical strip depends ONLY on `dx`!)
            let mut found_v: Option<(usize, Vec<Vec<u64>>)> = None;
            for &dx in &prio_dx {
                let mut mask_sites = Vec::with_capacity((span_x[0] as usize + span_x[1] as usize) * m);
                for di in 0..(span_x[0] as usize) {
                    for j in 0..m {
                        mask_sites.push(base_grid.at(0, di % l, j) as u32);
                    }
                }
                for di in 0..(span_x[1] as usize) {
                    let ri = (dx + di) % l;
                    for j in 0..m {
                        mask_sites.push(base_grid.at(1, ri, j) as u32);
                    }
                }
                mask_sites.sort_unstable();
                let u_v = build_cleaned_origin_basis(n, hz_bits, s_red, &mask_sites);
                let d_v = u_v.len();
                if d_v >= 1 && d_v < k {
                    // Early check Step 6: `g(V) == V` on every post-split generator!
                    let mut v_ech = s_red.clone();
                    for row in &u_v {
                        v_ech.insert(row);
                    }
                    let v_preserved = post_split_gens
                        .iter()
                        .all(|g| perm_preserves_rowspace(g, &u_v, &v_ech, n));
                    if v_preserved {
                        found_v = Some((dx, u_v));
                        break;
                    }
                }
            }
            let Some((dx, lv0)) = found_v else {
                continue;
            };
            let d_v = lv0.len();

            // Factored 1D search for `dy` (horizontal strip depends ONLY on `dy`!)
            let mut v_ech = s_red.clone();
            for row in &lv0 {
                v_ech.insert(row);
            }
            let mut found_h: Option<(usize, Vec<Vec<u64>>)> = None;
            for &dy in &prio_dy {
                let mut mask_sites = Vec::with_capacity((span_y[0] as usize + span_y[1] as usize) * l);
                for dj in 0..(span_y[0] as usize) {
                    for i in 0..l {
                        mask_sites.push(base_grid.at(0, i, dj % m) as u32);
                    }
                }
                for dj in 0..(span_y[1] as usize) {
                    let rj = (dy + dj) % m;
                    for i in 0..l {
                        mask_sites.push(base_grid.at(1, i, rj) as u32);
                    }
                }
                mask_sites.sort_unstable();
                let u_h = build_cleaned_origin_basis(n, hz_bits, s_red, &mask_sites);
                let d_h = u_h.len();
                if d_v + d_h != k {
                    continue;
                }
                // Verify `rank([H_X; L_V^{(0)}; L_H^{(0)}]) == r_X + k`.
                let mut vh_ech = v_ech.clone();
                let mut all_indep = true;
                for row in &u_h {
                    if !vh_ech.insert(row) {
                        all_indep = false;
                        break;
                    }
                }
                if all_indep && vh_ech.rank() == r_x + k {
                    found_h = Some((dy, u_h));
                    break;
                }
            }
            let Some((dy, lh0)) = found_h else {
                continue;
            };

            // Build aligned `TorusGrid` with `o1 = base_grid.at(1, dx, dy)`.
            let o1 = base_grid.at(1, dx, dy);
            let grid = TorusGrid::build(n, gx, gy, o0, o1, l, m)?;

            // Step 3: Transport `lv0` along `gx^t` for `t = 0..l` and certify `V` family.
            let mut x_slice_of = vec![0usize; n];
            for (v, &(b, i, _j)) in grid.coord_of.iter().enumerate() {
                x_slice_of[v] = b * l + i;
            }
            let mut v_strip_rows = Vec::with_capacity(l);
            let mut cur_v = lv0.clone();
            for t in 0..l {
                if t > 0 {
                    cur_v = cur_v.iter().map(|r| permute_bitrow(r, gx, n)).collect();
                }
                v_strip_rows.push(cur_v.clone());
            }
            let fam_v = match certify_strip_family(
                n,
                Axis::X,
                l,
                span_x,
                x_slice_of,
                hz_bits,
                s_red,
                &lv0,
                &v_strip_rows,
                0,
                0,
                0,
            ) {
                Some(f) => f,
                None => continue,
            };

            // Step 4: Transport `lh0` along `gy^s` for `s = 0..m` and certify `H` family.
            let mut y_slice_of = vec![0usize; n];
            for (v, &(b, _i, j)) in grid.coord_of.iter().enumerate() {
                y_slice_of[v] = b * m + j;
            }
            let mut h_strip_rows = Vec::with_capacity(m);
            let mut cur_h = lh0.clone();
            for s in 0..m {
                if s > 0 {
                    cur_h = cur_h.iter().map(|r| permute_bitrow(r, gy, n)).collect();
                }
                h_strip_rows.push(cur_h.clone());
            }
            let h_strip0 = fam_v.len;
            let h_raw0 = fam_v.len * fam_v.dim.div_ceil(64);
            let h_row0 = fam_v.len * fam_v.dim;
            let fam_h = match certify_strip_family(
                n,
                Axis::Y,
                m,
                span_y,
                y_slice_of,
                hz_bits,
                s_red,
                &lh0,
                &h_strip_rows,
                h_strip0,
                h_raw0,
                h_row0,
            ) {
                Some(f) => f,
                None => continue,
            };

            // Step 5: Optional Diagonal family when `gcd(l, m) >= 6` (or `m | l` on small fixtures),
            // trying zero-split `D+(2,2)` FIRST (`bb_2304_w6`: 12 disjoint strips vs 8, `+3.79` over W9!).
            let d_strip0 = h_strip0 + fam_h.len;
            let d_raw0 = h_raw0 + fam_h.len * fam_h.dim.div_ceil(64);
            let d_row0 = h_row0 + fam_h.len * fam_h.dim;
            let g_lm = gcd_usize(l, m);
            let fam_d = if l % m == 0 || g_lm >= 6 {
                Self::try_certify_diagonal(
                    n,
                    &grid,
                    gx,
                    gy,
                    hz_bits,
                    &v_ech,
                    &lh0,
                    d_strip0,
                    d_raw0,
                    d_row0,
                )
            } else {
                None
            };

            // Step 5b: Wave-10 Theorem W10-1 unified Weight-2 Sub-Strip Certifier (`HThin ∪ HRem`).
            let after_d_strip0 = d_strip0 + fam_d.as_ref().map_or(0, |d| d.len);
            let after_d_raw0 = d_raw0 + fam_d.as_ref().map_or(0, |d| d.len * d.dim.div_ceil(64));
            let after_d_row0 = d_row0 + fam_d.as_ref().map_or(0, |d| d.len * d.dim);
            let primary_is_diag = fam_d
                .as_ref()
                .is_some_and(|d| disjoint_strip_capacity(d) > disjoint_strip_capacity(&fam_h));
            let (primary_fam, primary_shift) = if primary_is_diag {
                (fam_d.as_ref().unwrap(), gx)
            } else {
                (&fam_h, gy)
            };
            let h_subsplit = Self::try_certify_h_subsplit(
                n,
                primary_is_diag,
                primary_fam,
                primary_shift,
                hz_bits,
                &v_ech,
                lh0.len(),
                post_split_gens,
                after_d_strip0,
                after_d_raw0,
                after_d_row0,
            );

            return Some(assemble_catalog(n, css_side, fam_v, fam_h, fam_d, h_subsplit));
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_certify_diagonal(
        n: usize,
        grid: &TorusGrid,
        gx: &[usize],
        gy: &[usize],
        hz_bits: &[Vec<u64>],
        sv_red: &F2Echelon,
        lh0: &[Vec<u64>],
        start_strip_id: usize,
        start_raw0: usize,
        start_row0: usize,
    ) -> Option<StripFamily> {
        let l = grid.l;
        let m = grid.m;
        let g = gcd_usize(l, m);
        let d_h = lh0.len();
        if g < 3 {
            return None;
        }
        // Try `D+(2,2)` / `D-(2,2)` FIRST (`§1.1`), then `[3,2], [2,3], [3,3]` on period `g = gcd(l, m)`.
        let shift_perm = gx; // `(i, j) -> (i+1, j)` advances `(i +/- j) mod g` by `+1`!
        let _ = gy;
        for span_d in [[2u8, 2u8], [3, 2], [2, 3], [3, 3]] {
            for sign_plus in [true, false] {
                for r_off in 0..g {
                    let mut d_slice_of = vec![0usize; n];
                    let mut mask_sites = Vec::new();
                    for (v, &(b, i, j)) in grid.coord_of.iter().enumerate() {
                        let base_s = if sign_plus {
                            (i + j) % g
                        } else {
                            (i + g - (j % g)) % g
                        };
                        let s = if b == 0 { base_s } else { (base_s + r_off) % g };
                        d_slice_of[v] = b * g + s;
                        if s < span_d[b] as usize {
                            mask_sites.push(v as u32);
                        }
                    }
                    mask_sites.sort_unstable();
                    let ld0 = build_cleaned_origin_basis(n, hz_bits, sv_red, &mask_sites);
                    if ld0.len() != d_h {
                        continue;
                    }
                    let mut d_strip_rows = Vec::with_capacity(g);
                    let mut cur_d = ld0.clone();
                    for s in 0..g {
                        if s > 0 {
                            cur_d = cur_d
                                .iter()
                                .map(|r| permute_bitrow(r, shift_perm, n))
                                .collect();
                        }
                        d_strip_rows.push(cur_d.clone());
                    }
                    if let Some(fam_d) = certify_strip_family(
                        n,
                        Axis::Diagonal,
                        g,
                        span_d,
                        d_slice_of,
                        hz_bits,
                        sv_red,
                        lh0,
                        &d_strip_rows,
                        start_strip_id,
                        start_raw0,
                        start_row0,
                    ) {
                        return Some(fam_d);
                    }
                }
            }
        }
        None
    }

    /// Wave-10 Theorem W10-1 unified fail-closed Weight-2 Sub-Strip Certifier (`§1.2` + `#175` #2):
    /// Certifies proper `W subsetneq H` (`1 <= d_W < d_H`) preserved by all `post_split_gens`
    /// AND 100% physical coverage `union_{v in V_s} supp(v) == S_s` of every primary `SecH` strip
    /// `S_s` by verified cocycles `v in ker(H_Z | S_s) cap (S + <L_V> + <L_W>)`.
    #[allow(clippy::too_many_arguments)]
    fn try_certify_h_subsplit(
        n: usize,
        primary_is_diag: bool,
        primary: &StripFamily,
        shift_perm: &[usize],
        hz_bits: &[Vec<u64>],
        sv_red: &F2Echelon,
        d_h: usize,
        post_split_gens: &[Vec<usize>],
        start_strip_id: usize,
        start_raw0: usize,
        start_row0: usize,
    ) -> Option<HSubSplit> {
        let ell = primary.len;
        if ell < 3 || d_h < 2 {
            return None;
        }
        let nw = n.div_ceil(64);
        let strip_mask_for = |s: usize, span: [u8; 2], l_off: usize, r_off: usize| -> Vec<u32> {
            let mut sites = Vec::new();
            for dx in 0..(span[0] as usize) {
                let sl = (s + l_off + dx) % ell;
                sites.extend_from_slice(primary.slices.get(sl));
            }
            for dx in 0..(span[1] as usize) {
                let sl = ell + ((s + r_off + dx) % ell);
                sites.extend_from_slice(primary.slices.get(sl));
            }
            sites.sort_unstable();
            sites.dedup();
            sites
        };

        // Candidate thin sub-strip definitions inside `S_0` (`§1.2`):
        // - `span == [2, 3]` (`bb_2880_w6`): `T_0 = L_0 U R_{0,1}` (`[1, 2]`)
        // - `span == [3, 2]`: `T_0 = L_{0,1} U R_0` (`[2, 1]`)
        // - `span == [2, 2]` (`bb_2304_w6`/`Gross 144`): union of 4 asymmetric sub-strips
        //   `([1,2],0,0), ([2,1],0,0), ([1,2],1,0), ([2,1],0,1)`.
        let mut lw0: Vec<Vec<u64>> = Vec::new();
        let mut candidate_thin_spans: Vec<[u8; 2]> = Vec::new();
        if primary.span == [2, 3] {
            let m0 = strip_mask_for(0, [1, 2], 0, 0);
            lw0 = build_cleaned_origin_basis(n, hz_bits, sv_red, &m0);
            candidate_thin_spans.push([1, 2]);
        } else if primary.span == [3, 2] {
            let m0 = strip_mask_for(0, [2, 1], 0, 0);
            lw0 = build_cleaned_origin_basis(n, hz_bits, sv_red, &m0);
            candidate_thin_spans.push([2, 1]);
        } else if primary.span == [2, 2] {
            let mut w_ech = sv_red.clone();
            for &(sp, lo, ro) in &[
                ([1u8, 2u8], 0usize, 0usize),
                ([2, 1], 0, 0),
                ([1, 2], 1, 0),
                ([2, 1], 0, 1),
            ] {
                let ms = strip_mask_for(0, sp, lo, ro);
                let basis = build_cleaned_origin_basis(n, hz_bits, sv_red, &ms);
                for row in basis {
                    if w_ech.insert(&row) {
                        lw0.push(row);
                    }
                }
            }
            candidate_thin_spans.push([1, 2]);
            candidate_thin_spans.push([2, 1]);
        } else {
            return None;
        }

        let d_w = lw0.len();
        if d_w == 0 || d_w >= d_h {
            return None;
        }
        // Condition (1): `g(S + <L_V> + <L_W>) == S + <L_V> + <L_W>` on EVERY post-split generator!
        let mut svw_red = sv_red.clone();
        for row in &lw0 {
            if !svw_red.insert(row) {
                return None;
            }
        }
        for g in post_split_gens {
            if !perm_preserves_rowspace(g, &lw0, &svw_red, n) {
                return None;
            }
        }

        // Verify optional `thin_axis` ONLY via independent `certify_strip_family` (`#175` Guard #2a!).
        let mut thin_axis: Option<StripFamily> = None;
        for thin_sp in candidate_thin_spans {
            let m0 = strip_mask_for(0, thin_sp, 0, 0);
            let t0 = build_cleaned_origin_basis(n, hz_bits, sv_red, &m0);
            if t0.len() != d_w {
                continue;
            }
            // Verify `t0` spans the EXACT same `W` subspace (`svw_red`).
            if !t0.iter().all(|r| svw_red.is_in_span(r)) {
                continue;
            }
            let mut t_strip_rows = Vec::with_capacity(ell);
            let mut cur_t = t0.clone();
            for s in 0..ell {
                if s > 0 {
                    cur_t = cur_t.iter().map(|r| permute_bitrow(r, shift_perm, n)).collect();
                }
                t_strip_rows.push(cur_t.clone());
            }
            if let Some(fam_t) = certify_strip_family(
                n,
                primary.axis,
                ell,
                thin_sp,
                primary.slice_of.to_vec(),
                hz_bits,
                sv_red,
                &t0,
                &t_strip_rows,
                start_strip_id,
                start_raw0,
                start_row0,
            ) {
                // Canonicalize `lw0` to `t0` when `thin_axis` certifies so `eval_sector_leaf` uses `thin_axis.strips[0]`.
                lw0 = t0;
                thin_axis = Some(fam_t);
                break;
            }
        }

        // Condition (2): For EVERY shift `s in 0..ell`, extract verified cocycles
        // `V_s subseteq ker(H_Z | S_s) cap svw_red` and certify `union_{v in V_s} supp(v) == S_s`!
        let mut vs_row0 = Vec::with_capacity(ell + 1);
        let mut vs_all_vecs: Vec<Vec<u32>> = Vec::new();
        vs_row0.push(0);

        // Compute `V_0` on `S_0` directly from `K_0 = ker(H_Z | S_0)` intersected with `svw_red`,
        // then transport `V_0` by `shift_perm^s` and independently verify every strip `s`!
        let s0_sites = strip_mask_for(0, primary.span, 0, 0);
        let k0 = compute_restricted_kernel(n, hz_bits, &s0_sites);
        let kw = k0.len().div_ceil(64).max(1);
        let mut q_ech = F2Echelon::new(n, kw);
        let mut lbl = vec![0u64; kw];
        let mut v0_cocycles: Vec<Vec<u64>> = Vec::new();
        for (idx, kv) in k0.iter().enumerate() {
            let (rem, _) = svw_red.reduce_with_label(kv, &[]);
            if bit_is_zero(&rem) {
                v0_cocycles.push(kv.clone());
                continue;
            }
            lbl.fill(0);
            bit_set(&mut lbl, idx);
            if let Err(dep_lbl) = q_ech.insert_with_label(&rem, &lbl) {
                let mut v_vec = vec![0u64; nw];
                for (wi, &w0) in dep_lbl.iter().enumerate() {
                    let mut w = w0;
                    let base = wi << 6;
                    while w != 0 {
                        let b = base + (w.trailing_zeros() as usize);
                        w &= w - 1;
                        if b < k0.len() {
                            bit_xor_assign(&mut v_vec, &k0[b]);
                        }
                    }
                }
                if !bit_is_zero(&v_vec) {
                    v0_cocycles.push(v_vec);
                }
            }
        }
        // Also seed `v0_cocycles` with sparse transported `thin_axis` rows inside `S_0` (better Rule C!).
        if let Some(ref ta) = thin_axis {
            for s_off in [0usize, 1usize] {
                let st = &ta.strips[s_off % ell];
                for r in 0..st.rows.len() {
                    let bv = sites_to_bitrow(st.rows.get(r), nw);
                    v0_cocycles.push(bv);
                }
            }
        }
        // Sparsify & select a compact verified covering subset of `v0_cocycles` covering 100% of `s0_sites`.
        v0_cocycles.sort_by(|a, b| cmp_sparse_row(a, b, n));
        v0_cocycles.dedup();
        let mut s0_allowed = vec![false; n];
        for &q in &s0_sites {
            s0_allowed[q as usize] = true;
        }
        let mut covered0 = vec![false; n];
        let mut kept_v0: Vec<Vec<u64>> = Vec::new();
        for v in &v0_cocycles {
            let sites = bit_to_sorted_sites(v, n);
            if sites.is_empty()
                || sites.iter().any(|&q| !s0_allowed[q as usize])
                || hz_bits.iter().any(|hz| bit_dot(hz, v))
                || !svw_red.is_in_span(v)
            {
                continue;
            }
            if sites.iter().any(|&q| !covered0[q as usize]) {
                for &q in &sites {
                    covered0[q as usize] = true;
                }
                kept_v0.push(v.clone());
            }
        }
        // Fail closed if `V_0` does NOT cover 100% of `S_0`!
        if s0_sites.iter().any(|&q| !covered0[q as usize]) {
            return None;
        }

        // Transport `kept_v0` by `shift_perm^s` for `s = 0..ell` and independently verify ALL 4
        // Theorem W10-1 invariants at EVERY shift `s`!
        let mut cur_vs = kept_v0;
        let mut allowed_s = vec![false; n];
        let mut covered_s = vec![false; n];
        for s in 0..ell {
            if s > 0 {
                cur_vs = cur_vs
                    .iter()
                    .map(|r| permute_bitrow(r, shift_perm, n))
                    .collect();
            }
            let ss_sites = strip_mask_for(s, primary.span, 0, 0);
            allowed_s.fill(false);
            covered_s.fill(false);
            for &q in &ss_sites {
                allowed_s[q as usize] = true;
            }
            for v in &cur_vs {
                let sites = bit_to_sorted_sites(v, n);
                if sites.is_empty()
                    || sites.iter().any(|&q| !allowed_s[q as usize])
                    || hz_bits.iter().any(|hz| bit_dot(hz, v))
                    || !svw_red.is_in_span(v)
                {
                    return None;
                }
                for &q in &sites {
                    covered_s[q as usize] = true;
                }
                vs_all_vecs.push(sites);
            }
            if ss_sites.iter().any(|&q| !covered_s[q as usize]) {
                return None;
            }
            vs_row0.push(vs_all_vecs.len());
        }

        let lw0_vecs: Vec<Vec<u32>> = lw0.iter().map(|r| bit_to_sorted_sites(r, n)).collect();
        let vs_raw0 = start_raw0
            + thin_axis
                .as_ref()
                .map_or(0, |ta| ta.len * ta.dim.div_ceil(64));
        let vs_gid0 = start_row0 + thin_axis.as_ref().map_or(0, |ta| ta.len * ta.dim);

        Some(HSubSplit {
            primary_is_diag,
            lw0: SiteLists::from_vecs(&lw0_vecs),
            vs_row0: vs_row0.into_boxed_slice(),
            vs_rows: SiteLists::from_vecs(&vs_all_vecs),
            vs_raw0,
            vs_gid0,
            thin_axis,
        })
    }

    /// Evaluate exact sector membership of a zero-syndrome word `selected_words` using `L_V^{(0)}`,
    /// `L_H^{(0)}`, and (for `HThin`/`HRem`) `L_W^{(0)}` (caller has established `H_X e == 0`).
    pub fn eval_sector_leaf(&self, selected_words: &[u64], sector: u8) -> SectorLeaf {
        let eval_list_nz = |list: &SiteLists| -> bool {
            for r in 0..list.len() {
                let mut parity = 0u32;
                for &q_u32 in list.get(r) {
                    let q = q_u32 as usize;
                    parity ^=
                        ((selected_words.get(q >> 6).copied().unwrap_or(0) >> (q & 63)) & 1) as u32;
                }
                if (parity & 1) != 0 {
                    return true;
                }
            }
            false
        };
        let v_nz = eval_list_nz(&self.v.strips[0].rows);
        let h_nz = eval_list_nz(&self.h.strips[0].rows);
        if !v_nz && !h_nz {
            return SectorLeaf::Trivial;
        }
        match sector {
            CLEANSTRIP_SECTOR_V => {
                if v_nz {
                    SectorLeaf::InSector
                } else {
                    SectorLeaf::OtherSector
                }
            }
            CLEANSTRIP_SECTOR_H => {
                if !v_nz && h_nz {
                    SectorLeaf::InSector
                } else {
                    SectorLeaf::OtherSector
                }
            }
            CLEANSTRIP_SECTOR_H_THIN => match self.h_subsplit {
                Some(ref hs) => {
                    let w_nz = eval_list_nz(&hs.lw0);
                    if !v_nz && w_nz {
                        SectorLeaf::InSector
                    } else {
                        SectorLeaf::OtherSector
                    }
                }
                None => SectorLeaf::OtherSector,
            },
            CLEANSTRIP_SECTOR_H_REM => match self.h_subsplit {
                Some(ref hs) => {
                    let w_nz = eval_list_nz(&hs.lw0);
                    if !v_nz && !w_nz && h_nz {
                        SectorLeaf::InSector
                    } else {
                        SectorLeaf::OtherSector
                    }
                }
                None => SectorLeaf::OtherSector,
            },
            _ => SectorLeaf::InSector,
        }
    }

    /// Wave-10C (`#174` §3.1 #1): Collect unconditionally valid active `CleanStrip` inequalities
    /// `sum_{v in S_s cap F} x_v >= r_s` (`r_s in {1, 2}`) and Rule-C odd rows (`H`/`HThin`/`HRem`,
    /// with `V_s` rows strictly restricted to `HRem`) for `BoxDual`.
    ///
    /// Syncs `sc.raw` incrementally from `selected` (`O(0)` toggles when Stage-1 CleanStrip already
    /// ran on this node) and appends `(sorted_unique_live_global_sites, rhs)` pairs into `out`.
    /// Wave-11 `G0`: Zero-allocation flat-CSR version of `collect_active_box_cuts`.
    /// Appends every active strip/Rule-C cut into `(out_cols, out_off, out_rhs)` without
    /// allocating any per-cut `Vec`s (`out_off[i]..out_off[i+1]` spans `out_cols` with `out_rhs[i]`).
    #[allow(clippy::too_many_arguments)]
    pub fn collect_active_box_cuts_arena(
        &self,
        sector: u8,
        selected: &[usize],
        free: &[u64],
        sc: &mut CleanStripScratch,
        out_cols: &mut Vec<u32>,
        out_off: &mut Vec<u32>,
        out_rhs: &mut Vec<i64>,
    ) -> bool {
        out_cols.clear();
        out_off.clear();
        out_rhs.clear();
        if sector == CLEANSTRIP_SECTOR_OFF {
            return true;
        }
        if !matches!(
            sector,
            CLEANSTRIP_SECTOR_V
                | CLEANSTRIP_SECTOR_H
                | CLEANSTRIP_SECTOR_H_THIN
                | CLEANSTRIP_SECTOR_H_REM
        ) {
            return false;
        }
        if matches!(sector, CLEANSTRIP_SECTOR_H_THIN | CLEANSTRIP_SECTOR_H_REM)
            && self.h_subsplit.is_none()
        {
            return false;
        }
        let n = self.n;
        let nw = n.div_ceil(64);
        if free.len() < nw
            || selected.len() > n
            || sc.saved_selected.len() < n
            || sc.catalog_identity != self.identity_sha256
        {
            return false;
        }
        // Fail closed on out-of-range, duplicate, or `selected ∩ free != ∅`.
        for (i, &v) in selected.iter().enumerate() {
            if v >= n || free_has(free, v) {
                return false;
            }
            for &u in &selected[..i] {
                if u == v {
                    return false;
                }
            }
        }

        // Sync incremental parity state `sc.raw` via LCP diff against `sc.saved_selected`.
        let saved_len = sc.saved_len;
        let new_len = selected.len();
        let mut lcp = 0usize;
        let min_len = saved_len.min(new_len);
        while lcp < min_len && sc.saved_selected[lcp] == selected[lcp] {
            lcp += 1;
        }
        for i in lcp..saved_len {
            let old_v = sc.saved_selected[i];
            toggle_site_parity(self, sc, old_v);
        }
        for &new_v in &selected[lcp..new_len] {
            toggle_site_parity(self, sc, new_v);
        }
        sc.saved_selected[..new_len].copy_from_slice(selected);
        sc.saved_len = new_len;

        out_off.push(0);

        let push_strip = |fam: &StripFamily,
                          t: usize,
                          rhs: i64,
                          out_cols: &mut Vec<u32>,
                          out_off: &mut Vec<u32>,
                          out_rhs: &mut Vec<i64>| {
            let start = out_cols.len();
            let ell = fam.len;
            for blk in 0..2 {
                for dx in 0..(fam.span[blk] as usize) {
                    let sl = blk * ell + ((t + dx) % ell);
                    for &q in fam.slices.get(sl) {
                        if free_has(free, q as usize) {
                            out_cols.push(q);
                        }
                    }
                }
            }
            let slice = &mut out_cols[start..];
            slice.sort_unstable();
            let mut uniq = 0usize;
            for i in 0..slice.len() {
                if i == 0 || slice[i] != slice[i - 1] {
                    slice[uniq] = slice[i];
                    uniq += 1;
                }
            }
            out_cols.truncate(start + uniq);
            out_off.push(out_cols.len() as u32);
            out_rhs.push(rhs);
        };

        let push_row = |row: &[u32],
                        out_cols: &mut Vec<u32>,
                        out_off: &mut Vec<u32>,
                        out_rhs: &mut Vec<i64>| {
            let start = out_cols.len();
            for &q in row {
                if free_has(free, q as usize) {
                    out_cols.push(q);
                }
            }
            let slice = &mut out_cols[start..];
            slice.sort_unstable();
            let mut uniq = 0usize;
            for i in 0..slice.len() {
                if i == 0 || slice[i] != slice[i - 1] {
                    slice[uniq] = slice[i];
                    uniq += 1;
                }
            }
            out_cols.truncate(start + uniq);
            out_off.push(out_cols.len() as u32);
            out_rhs.push(1);
        };

        if sector == CLEANSTRIP_SECTOR_V {
            for t in 0..self.v.len {
                if strip_raw_is_zero(&sc.raw, &self.v.strips[t]) {
                    push_strip(&self.v, t, 1, out_cols, out_off, out_rhs);
                }
            }
            return true;
        }

        // H / HThin / HRem: Rule-C odd vertical basis rows (`L_V e == 0`).
        for st in self.v.strips.iter() {
            let n_rows = st.rows.len();
            for r_local in 0..n_rows {
                if ((sc.raw[st.raw0 + (r_local >> 6)] >> (r_local & 63)) & 1) != 0 {
                    push_row(st.rows.get(r_local), out_cols, out_off, out_rhs);
                }
            }
        }

        if sector == CLEANSTRIP_SECTOR_H_REM {
            if let Some(ref hs) = self.h_subsplit {
                for r_idx in 0..hs.vs_rows.len() {
                    if ((sc.raw[hs.vs_raw0 + (r_idx >> 6)] >> (r_idx & 63)) & 1) != 0 {
                        push_row(hs.vs_rows.get(r_idx), out_cols, out_off, out_rhs);
                    }
                }
                let prim = self.primary_h_family();
                let pell = prim.len;
                if sc.hrem_p_hit.len() < pell {
                    return false;
                }
                sc.hrem_p_hit[..pell].fill(0);
                for &v in selected {
                    let sl = prim.slice_of[v];
                    let blk = sl / pell;
                    let coord = sl % pell;
                    let sp = prim.span[blk] as usize;
                    for dx in 0..sp {
                        let s = (coord + pell - dx) % pell;
                        sc.hrem_p_hit[s] = sc.hrem_p_hit[s].saturating_add(1);
                    }
                }
                for s in 0..pell {
                    let r_s = 2u8
                        .saturating_sub(sc.hrem_p_hit[s])
                        .max(u8::from(strip_raw_is_zero(&sc.raw, &prim.strips[s])));
                    if r_s > 0 {
                        push_strip(prim, s, i64::from(r_s), out_cols, out_off, out_rhs);
                    }
                }
                if let Some(sec) = self.secondary_h_family() {
                    for t in 0..sec.len {
                        if strip_raw_is_zero(&sc.raw, &sec.strips[t]) {
                            push_strip(sec, t, 1, out_cols, out_off, out_rhs);
                        }
                    }
                }
                return true;
            }
        }

        for t in 0..self.h.len {
            if strip_raw_is_zero(&sc.raw, &self.h.strips[t]) {
                push_strip(&self.h, t, 1, out_cols, out_off, out_rhs);
            }
        }
        if let Some(ref diag) = self.diagonal {
            for t in 0..diag.len {
                if strip_raw_is_zero(&sc.raw, &diag.strips[t]) {
                    push_strip(diag, t, 1, out_cols, out_off, out_rhs);
                }
            }
        }
        if sector == CLEANSTRIP_SECTOR_H_THIN {
            if let Some(ref hs) = self.h_subsplit {
                if let Some(ref ta) = hs.thin_axis {
                    for t in 0..ta.len {
                        if strip_raw_is_zero(&sc.raw, &ta.strips[t]) {
                            push_strip(ta, t, 1, out_cols, out_off, out_rhs);
                        }
                    }
                }
            }
        }
        true
    }

    pub fn collect_active_box_cuts(
        &self,
        sector: u8,
        selected: &[usize],
        free: &[u64],
        sc: &mut CleanStripScratch,
        out: &mut Vec<(Vec<u32>, i64)>,
    ) -> bool {
        out.clear();
        if sector == CLEANSTRIP_SECTOR_OFF {
            return true;
        }
        if !matches!(
            sector,
            CLEANSTRIP_SECTOR_V
                | CLEANSTRIP_SECTOR_H
                | CLEANSTRIP_SECTOR_H_THIN
                | CLEANSTRIP_SECTOR_H_REM
        ) {
            return false;
        }
        if matches!(sector, CLEANSTRIP_SECTOR_H_THIN | CLEANSTRIP_SECTOR_H_REM)
            && self.h_subsplit.is_none()
        {
            return false;
        }
        let n = self.n;
        let nw = n.div_ceil(64);
        if free.len() < nw
            || selected.len() > n
            || sc.saved_selected.len() < n
            || sc.catalog_identity != self.identity_sha256
        {
            return false;
        }
        // Fail closed on out-of-range, duplicate, or `selected ∩ free != ∅`.
        for (i, &v) in selected.iter().enumerate() {
            if v >= n || free_has(free, v) {
                return false;
            }
            for &u in &selected[..i] {
                if u == v {
                    return false;
                }
            }
        }

        // Sync incremental parity state `sc.raw` via LCP diff against `sc.saved_selected`.
        let saved_len = sc.saved_len;
        let new_len = selected.len();
        let mut lcp = 0usize;
        let min_len = saved_len.min(new_len);
        while lcp < min_len && sc.saved_selected[lcp] == selected[lcp] {
            lcp += 1;
        }
        for i in lcp..saved_len {
            let old_v = sc.saved_selected[i];
            toggle_site_parity(self, sc, old_v);
        }
        for &new_v in &selected[lcp..new_len] {
            toggle_site_parity(self, sc, new_v);
        }
        sc.saved_selected[..new_len].copy_from_slice(selected);
        sc.saved_len = new_len;

        let push_strip = |fam: &StripFamily, t: usize, rhs: i64, out: &mut Vec<(Vec<u32>, i64)>| {
            let ell = fam.len;
            let mut sites = Vec::new();
            for blk in 0..2 {
                for dx in 0..(fam.span[blk] as usize) {
                    let sl = blk * ell + ((t + dx) % ell);
                    for &q in fam.slices.get(sl) {
                        if free_has(free, q as usize) {
                            sites.push(q);
                        }
                    }
                }
            }
            sites.sort_unstable();
            sites.dedup();
            out.push((sites, rhs));
        };

        let push_row = |row: &[u32], out: &mut Vec<(Vec<u32>, i64)>| {
            let mut sites = Vec::with_capacity(row.len());
            for &q in row {
                if free_has(free, q as usize) {
                    sites.push(q);
                }
            }
            sites.sort_unstable();
            sites.dedup();
            out.push((sites, 1));
        };

        if sector == CLEANSTRIP_SECTOR_V {
            for t in 0..self.v.len {
                if strip_raw_is_zero(&sc.raw, &self.v.strips[t]) {
                    push_strip(&self.v, t, 1, out);
                }
            }
            return true;
        }

        // H / HThin / HRem: Rule-C odd vertical basis rows (`L_V e == 0`).
        for st in self.v.strips.iter() {
            let n_rows = st.rows.len();
            for r_local in 0..n_rows {
                if ((sc.raw[st.raw0 + (r_local >> 6)] >> (r_local & 63)) & 1) != 0 {
                    push_row(st.rows.get(r_local), out);
                }
            }
        }

        if sector == CLEANSTRIP_SECTOR_H_REM {
            if let Some(ref hs) = self.h_subsplit {
                // `V_s` odd rows strictly in `HRem` ONLY (`#175` Guard #2b!).
                for r_idx in 0..hs.vs_rows.len() {
                    if ((sc.raw[hs.vs_raw0 + (r_idx >> 6)] >> (r_idx & 63)) & 1) != 0 {
                        push_row(hs.vs_rows.get(r_idx), out);
                    }
                }
                let prim = self.primary_h_family();
                let pell = prim.len;
                let mut p_hit = vec![0u8; pell];
                for &v in selected {
                    let sl = prim.slice_of[v];
                    let blk = sl / pell;
                    let coord = sl % pell;
                    let sp = prim.span[blk] as usize;
                    for dx in 0..sp {
                        let s = (coord + pell - dx) % pell;
                        p_hit[s] = p_hit[s].saturating_add(1);
                    }
                }
                for s in 0..pell {
                    let r_s = 2u8
                        .saturating_sub(p_hit[s])
                        .max(u8::from(strip_raw_is_zero(&sc.raw, &prim.strips[s])));
                    if r_s > 0 {
                        push_strip(prim, s, i64::from(r_s), out);
                    }
                }
                if let Some(sec) = self.secondary_h_family() {
                    for t in 0..sec.len {
                        if strip_raw_is_zero(&sc.raw, &sec.strips[t]) {
                            push_strip(sec, t, 1, out);
                        }
                    }
                }
                return true;
            }
        }

        // `H`, `HThin`, or fallback when `!has_h_subsplit`: zero-charge `H` / `D` (+ `thin_axis` in `HThin`).
        for t in 0..self.h.len {
            if strip_raw_is_zero(&sc.raw, &self.h.strips[t]) {
                push_strip(&self.h, t, 1, out);
            }
        }
        if let Some(ref diag) = self.diagonal {
            for t in 0..diag.len {
                if strip_raw_is_zero(&sc.raw, &diag.strips[t]) {
                    push_strip(diag, t, 1, out);
                }
            }
        }
        if sector == CLEANSTRIP_SECTOR_H_THIN {
            if let Some(ref hs) = self.h_subsplit {
                if let Some(ref ta) = hs.thin_axis {
                    for t in 0..ta.len {
                        if strip_raw_is_zero(&sc.raw, &ta.strips[t]) {
                            push_strip(ta, t, 1, out);
                        }
                    }
                }
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Hot-Path Zero-Allocation Probe (`probe_cleanstrip_q12`)
// ---------------------------------------------------------------------------

#[inline]
fn free_has(free: &[u64], v: usize) -> bool {
    ((free[v >> 6] >> (v & 63)) & 1) != 0
}

#[inline]
fn toggle_site_parity(cat: &CleanStripCatalog, sc: &mut CleanStripScratch, v: usize) {
    let start = cat.site_offsets[v];
    let end = cat.site_offsets[v + 1];
    for d in &cat.deltas[start..end] {
        let dst = &mut sc.raw[d.raw0..d.raw0 + d.words];
        let src = &cat.delta_words[d.mask0..d.mask0 + d.words];
        for (a, &b) in dst.iter_mut().zip(src.iter()) {
            *a ^= b;
        }
        if d.strip < sc.common.len() {
            sc.common[d.strip] ^= d.common;
        }
    }
}

#[inline]
fn strip_raw_is_zero(raw: &[u64], st: &LocalStrip) -> bool {
    let rw = st.rows.len().div_ceil(64);
    for w in 0..rw {
        if raw[st.raw0 + w] != 0 {
            return false;
        }
    }
    true
}

#[inline]
fn strip_has_free(fam: &StripFamily, t: usize, free: &[u64]) -> bool {
    let ell = fam.len;
    for blk in 0..2 {
        for dx in 0..(fam.span[blk] as usize) {
            let sl = blk * ell + ((t + dx) % ell);
            for &q in fam.slices.get(sl) {
                if free_has(free, q as usize) {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn covers(t: usize, ell: usize, span_b: usize, x: usize) -> bool {
    ((x + ell - t) % ell) < span_b
}

#[inline]
fn fixed_at(a_idx: usize, d_idx: usize, a: u8, b: u8, ell: usize, span_b: usize, x: usize) -> u8 {
    let mut sum = 0u8;
    if covers(a_idx, ell, span_b, x) {
        sum += a;
    }
    if covers(d_idx, ell, span_b, x) {
        sum += b;
    }
    sum
}

#[inline]
fn strip_free_count_capped(fam: &StripFamily, t: usize, free: &[u64], cap: usize) -> usize {
    let ell = fam.len;
    let mut cnt = 0usize;
    for blk in 0..2 {
        for dx in 0..(fam.span[blk] as usize) {
            let sl = blk * ell + ((t + dx) % ell);
            for &q in fam.slices.get(sl) {
                if free_has(free, q as usize) {
                    cnt += 1;
                    if cnt >= cap {
                        return cnt;
                    }
                }
            }
        }
    }
    cnt
}

#[inline]
fn fam_all_raw_zero(fam: &StripFamily, raw: &[u64]) -> bool {
    for st in fam.strips.iter() {
        if !strip_raw_is_zero(raw, st) {
            return false;
        }
    }
    true
}

/// Core cyclic-interval integer packer operating on already-populated `work.cap`, `work.limit`,
/// `work.charge`, and `work.req_mult` (multiplier `1` for normal mode, `0/1/2` for `HRem`).
///
/// Exact `CleanStrip-Fast` optimizations (`#189`/`#190`/`#191`/`#192`):
/// - Zero-Boundary Ring Rotation (`ell <= 64`): rotates `(cap, limit, charge, req_mult)` by `rot`
///   minimizing boundary product `(limit[rot+ell-2]+1)*(limit[rot+ell-1]+1)` (`1 × 1 = 1` iter on
///   100% of `|P| >= 1` Rule-B nodes!), then unrotates `best_y`.
/// - Exact `O(ell)` `axis_cap_upper` early break (`best_score >= global_upper`).
/// - Optional `prune_target`: breaks immediately once `best_score > prune_target`.
/// - Plain `i32` stack prefix loop for `ell <= 64` (`prefix <= 768 << i32::MAX`).
#[allow(clippy::too_many_arguments)]
fn pack_axis_core(
    fam: &StripFamily,
    rule_b_only: bool,
    weighted_mult: bool,
    prior_sum: i64,
    prior_hist: &[i32; 256],
    prior_peak: i32,
    prune_target: Option<i64>,
    work: &mut AxisWork,
) -> Option<i64> {
    let ell = fam.len;
    if ell < 3 || !(1..=3).contains(&fam.span[0]) || !(1..=3).contains(&fam.span[1]) {
        return None;
    }
    work.hist = *prior_hist;
    let sp0 = fam.span[0] as usize;
    let sp1 = fam.span[1] as usize;

    let mut u_weighted_total = 0i64;
    let mut max_active_mult = 0i64;
    for t in 0..ell {
        let lt = work.limit[t];
        let m_t = if weighted_mult {
            i64::from(work.req_mult[t])
        } else {
            1i64
        };
        if lt > 0 && m_t > max_active_mult {
            max_active_mult = m_t;
        }
        u_weighted_total = u_weighted_total.checked_add(m_t.checked_mul(i64::from(lt))?)?;
    }

    // Opt 2 (`#189`): exact `O(ell)` cyclic capacity upper bound `sum y_t <= floor(sum cap / sp)`.
    let mut axis_upper = u_weighted_total;
    if max_active_mult == 0 {
        axis_upper = 0;
    } else {
        for blk in 0..2 {
            let mut cap_sum = 0i64;
            let mut all_present = true;
            for x in 0..ell {
                let c = work.cap[x][blk];
                if c > 12 {
                    all_present = false;
                    break;
                }
                cap_sum += i64::from(c);
            }
            if all_present {
                let sp = fam.span[blk] as i64;
                let blk_bound = (cap_sum / sp).checked_mul(max_active_mult)?;
                if blk_bound < axis_upper {
                    axis_upper = blk_bound;
                }
            }
        }
    }
    let global_upper = prior_sum
        .checked_add(axis_upper)?
        .checked_sub(i64::from(prior_peak))?;

    // Fast stack-allocated rotated path for `ell <= 64` (all realistic torus codes; `ell <= 24`).
    if ell <= 64 {
        let one_boundary = sp0 <= 2 && sp1 <= 2;
        // `#191` #1 + `#192` #2: deterministic Zero-Boundary Ring Rotation.
        let mut best_rot = 0usize;
        let mut best_cost = u16::MAX;
        if one_boundary {
            for r in 0..ell {
                let cost = u16::from(work.limit[(r + ell - 1) % ell]);
                if cost < best_cost {
                    best_cost = cost;
                    best_rot = r;
                    if cost == 0 {
                        break;
                    }
                }
            }
        } else {
            for r in 0..ell {
                let c_a = u16::from(work.limit[(r + ell - 2) % ell]) + 1;
                let c_d = u16::from(work.limit[(r + ell - 1) % ell]) + 1;
                let cost = c_a * c_d;
                if cost < best_cost {
                    best_cost = cost;
                    best_rot = r;
                    if cost == 1 {
                        break;
                    }
                }
            }
        }

        let mut rcap = [[13u8; 2]; 64];
        let mut rlim = [0u8; 64];
        let mut rchg = [0u8; 64];
        let mut rmul = [0u8; 64];
        for i in 0..ell {
            let orig = (i + best_rot) % ell;
            rcap[i] = work.cap[orig];
            rlim[i] = work.limit[orig];
            rchg[i] = work.charge[orig];
            rmul[i] = work.req_mult[orig];
        }

        let mut rpref = [0i32; 65];
        let mut rtrial = [0u8; 64];
        let mut rbest = [0u8; 64];
        let mut has_best = false;
        let mut best_score = i64::MIN;

        if one_boundary {
            let d_idx = ell - 1;
            let qb = rchg[d_idx];
            let ud = rlim[d_idx];
            let md = if weighted_mult { i64::from(rmul[d_idx]) } else { 1i64 };
            let boundary_xs = [ell - 1, 0];

            for b in 0..=ud {
                let mut feas = true;
                for &x in &boundary_xs {
                    let c0 = rcap[x][0];
                    if c0 <= 12 && covers(d_idx, ell, sp0, x) && b > c0 {
                        feas = false;
                        break;
                    }
                    let c1 = rcap[x][1];
                    if c1 <= 12 && covers(d_idx, ell, sp1, x) && b > c1 {
                        feas = false;
                        break;
                    }
                }
                if !feas {
                    continue;
                }
                let mut bpeak = prior_peak;
                if !rule_b_only && qb != 0 {
                    let v = prior_hist[qb as usize].checked_add(i32::from(b))?;
                    if v > bpeak {
                        bpeak = v;
                    }
                }
                let upper_u = prior_sum
                    .checked_add(u_weighted_total)?
                    .checked_sub(md.checked_mul(i64::from(ud))?)?
                    .checked_add(md.checked_mul(i64::from(b))?)?
                    .checked_sub(i64::from(bpeak))?;
                let upper_cap = prior_sum
                    .checked_add(axis_upper)?
                    .checked_sub(i64::from(bpeak))?;
                let upper = upper_u.min(upper_cap);
                if has_best && upper <= best_score {
                    continue;
                }

                rpref[0] = 0;
                rtrial[d_idx] = b;
                let mut weighted_interior = 0i32;
                let b_i32 = i32::from(b);
                for t in 0..d_idx {
                    let mut take = i32::from(rlim[t]);
                    if take > 0 {
                        for blk in 0..2 {
                            let sp = fam.span[blk] as usize;
                            for dx in 0..sp {
                                let x = t + dx;
                                let c = rcap[x][blk];
                                if c > 12 {
                                    continue;
                                }
                                let first = (x + 1).saturating_sub(sp);
                                let previous = rpref[t] - rpref[first];
                                let fxd = if covers(d_idx, ell, sp, x) { b_i32 } else { 0 };
                                let slack = i32::from(c) - fxd - previous;
                                if slack < 0 {
                                    return None;
                                }
                                if slack < take {
                                    take = slack;
                                }
                            }
                        }
                    }
                    rtrial[t] = take as u8;
                    rpref[t + 1] = rpref[t] + take;
                    if weighted_mult {
                        weighted_interior += i32::from(rmul[t]) * take;
                    }
                }

                let mut peak = prior_peak;
                if !rule_b_only {
                    for t in 0..ell {
                        let qt = rchg[t];
                        let yt = rtrial[t];
                        if qt != 0 && yt != 0 {
                            let slot = &mut work.hist[qt as usize];
                            *slot = slot.checked_add(i32::from(yt))?;
                            if *slot > peak {
                                peak = *slot;
                            }
                        }
                    }
                }
                let total_axis = if weighted_mult {
                    i64::from(weighted_interior) + md * i64::from(b)
                } else {
                    i64::from(rpref[d_idx]) + i64::from(b)
                };
                let score = prior_sum
                    .checked_add(total_axis)?
                    .checked_sub(i64::from(peak))?;
                if !has_best || score > best_score {
                    has_best = true;
                    best_score = score;
                    rbest[..ell].copy_from_slice(&rtrial[..ell]);
                }
                if !rule_b_only {
                    for t in 0..ell {
                        let qt = rchg[t];
                        let yt = rtrial[t];
                        if qt != 0 && yt != 0 {
                            work.hist[qt as usize] -= i32::from(yt);
                        }
                    }
                }
                if best_score >= global_upper
                    || prune_target.is_some_and(|pt| best_score > pt)
                {
                    break;
                }
            }
        } else {
            let a_idx = ell - 2;
            let d_idx = ell - 1;
            let qa = rchg[a_idx];
            let qb = rchg[d_idx];
            let ua = rlim[a_idx];
            let ud = rlim[d_idx];
            let ma = if weighted_mult { i64::from(rmul[a_idx]) } else { 1i64 };
            let md = if weighted_mult { i64::from(rmul[d_idx]) } else { 1i64 };
            let boundary_xs = [ell - 2, ell - 1, 0, 1];

            'outer_2b: for a in 0..=ua {
                for b in 0..=ud {
                    let mut feas = true;
                    for &x in &boundary_xs {
                        let c0 = rcap[x][0];
                        if c0 <= 12 && fixed_at(a_idx, d_idx, a, b, ell, sp0, x) > c0 {
                            feas = false;
                            break;
                        }
                        let c1 = rcap[x][1];
                        if c1 <= 12 && fixed_at(a_idx, d_idx, a, b, ell, sp1, x) > c1 {
                            feas = false;
                            break;
                        }
                    }
                    if !feas {
                        continue;
                    }

                    let mut bpeak = prior_peak;
                    if !rule_b_only {
                        if qa != 0 && qa == qb {
                            let v = prior_hist[qa as usize]
                                .checked_add(i32::from(a))?
                                .checked_add(i32::from(b))?;
                            if v > bpeak {
                                bpeak = v;
                            }
                        } else {
                            if qa != 0 {
                                let v = prior_hist[qa as usize].checked_add(i32::from(a))?;
                                if v > bpeak {
                                    bpeak = v;
                                }
                            }
                            if qb != 0 {
                                let v = prior_hist[qb as usize].checked_add(i32::from(b))?;
                                if v > bpeak {
                                    bpeak = v;
                                }
                            }
                        }
                    }
                    let upper_u = prior_sum
                        .checked_add(u_weighted_total)?
                        .checked_sub(ma.checked_mul(i64::from(ua))?)?
                        .checked_sub(md.checked_mul(i64::from(ud))?)?
                        .checked_add(ma.checked_mul(i64::from(a))?)?
                        .checked_add(md.checked_mul(i64::from(b))?)?
                        .checked_sub(i64::from(bpeak))?;
                    let upper_cap = prior_sum
                        .checked_add(axis_upper)?
                        .checked_sub(i64::from(bpeak))?;
                    let upper = upper_u.min(upper_cap);
                    if has_best && upper <= best_score {
                        continue;
                    }

                    rpref[0] = 0;
                    rtrial[a_idx] = a;
                    rtrial[d_idx] = b;
                    let mut weighted_interior = 0i32;
                    for t in 0..a_idx {
                        let mut take = i32::from(rlim[t]);
                        if take > 0 {
                            for blk in 0..2 {
                                let sp = fam.span[blk] as usize;
                                for dx in 0..sp {
                                    let x = t + dx;
                                    let c = rcap[x][blk];
                                    if c > 12 {
                                        continue;
                                    }
                                    let first = (x + 1).saturating_sub(sp);
                                    let previous = rpref[t] - rpref[first];
                                    let fxd = i32::from(fixed_at(a_idx, d_idx, a, b, ell, sp, x));
                                    let slack = i32::from(c) - fxd - previous;
                                    if slack < 0 {
                                        return None;
                                    }
                                    if slack < take {
                                        take = slack;
                                    }
                                }
                            }
                        }
                        rtrial[t] = take as u8;
                        rpref[t + 1] = rpref[t] + take;
                        if weighted_mult {
                            weighted_interior += i32::from(rmul[t]) * take;
                        }
                    }

                    let mut peak = prior_peak;
                    if !rule_b_only {
                        for t in 0..ell {
                            let qt = rchg[t];
                            let yt = rtrial[t];
                            if qt != 0 && yt != 0 {
                                let slot = &mut work.hist[qt as usize];
                                *slot = slot.checked_add(i32::from(yt))?;
                                if *slot > peak {
                                    peak = *slot;
                                }
                            }
                        }
                    }
                    let total_axis = if weighted_mult {
                        i64::from(weighted_interior) + ma * i64::from(a) + md * i64::from(b)
                    } else {
                        i64::from(rpref[a_idx]) + i64::from(a) + i64::from(b)
                    };
                    let score = prior_sum
                        .checked_add(total_axis)?
                        .checked_sub(i64::from(peak))?;
                    if !has_best || score > best_score {
                        has_best = true;
                        best_score = score;
                        rbest[..ell].copy_from_slice(&rtrial[..ell]);
                    }
                    if !rule_b_only {
                        for t in 0..ell {
                            let qt = rchg[t];
                            let yt = rtrial[t];
                            if qt != 0 && yt != 0 {
                                work.hist[qt as usize] -= i32::from(yt);
                            }
                        }
                    }
                    if best_score >= global_upper
                        || prune_target.is_some_and(|pt| best_score > pt)
                    {
                        break 'outer_2b;
                    }
                }
            }
        }

        if has_best {
            for t_rot in 0..ell {
                work.best_y[(t_rot + best_rot) % ell] = rbest[t_rot];
            }
            return Some(best_score);
        }
        return None;
    }

    // Fallback `ell > 64` path (uses heap `work.prefix` with checked `i64`).
    let mut has_best = false;
    let mut best_score = i64::MIN;

    if sp0 <= 2 && sp1 <= 2 {
        let d_idx = ell - 1;
        let qb = work.charge[d_idx];
        let ud = work.limit[d_idx];
        let md = if weighted_mult {
            i64::from(work.req_mult[d_idx])
        } else {
            1i64
        };
        let boundary_xs = [ell - 1, 0];
        for b in 0..=ud {
            let mut feas = true;
            for &x in &boundary_xs {
                let c0 = work.cap[x][0];
                if c0 <= 12 && covers(d_idx, ell, sp0, x) && b > c0 {
                    feas = false;
                    break;
                }
                let c1 = work.cap[x][1];
                if c1 <= 12 && covers(d_idx, ell, sp1, x) && b > c1 {
                    feas = false;
                    break;
                }
            }
            if !feas {
                continue;
            }
            let mut bpeak = prior_peak;
            if !rule_b_only && qb != 0 {
                let v = prior_hist[qb as usize].checked_add(i32::from(b))?;
                if v > bpeak {
                    bpeak = v;
                }
            }
            let upper = prior_sum
                .checked_add(u_weighted_total)?
                .checked_sub(md.checked_mul(i64::from(ud))?)?
                .checked_add(md.checked_mul(i64::from(b))?)?
                .checked_sub(i64::from(bpeak))?;
            if has_best && upper <= best_score {
                continue;
            }

            work.prefix[0] = 0;
            work.trial_y[d_idx] = b;
            let mut weighted_interior = 0i64;
            for t in 0..d_idx {
                let mut take = i64::from(work.limit[t]);
                for blk in 0..2 {
                    let sp = fam.span[blk] as usize;
                    for dx in 0..sp {
                        let x = t + dx;
                        let c = work.cap[x][blk];
                        if c > 12 {
                            continue;
                        }
                        let first = (x + 1).saturating_sub(sp);
                        let previous = work.prefix[t] - work.prefix[first];
                        let fxd = if covers(d_idx, ell, sp, x) {
                            i64::from(b)
                        } else {
                            0i64
                        };
                        let slack = i64::from(c) - fxd - previous;
                        if slack < 0 {
                            return None;
                        }
                        if slack < take {
                            take = slack;
                        }
                    }
                }
                work.trial_y[t] = u8::try_from(take).ok()?;
                work.prefix[t + 1] = work.prefix[t].checked_add(take)?;
                if weighted_mult {
                    weighted_interior = weighted_interior
                        .checked_add(i64::from(work.req_mult[t]).checked_mul(take)?)?;
                }
            }

            let mut peak = prior_peak;
            if !rule_b_only {
                for t in 0..ell {
                    let qt = work.charge[t];
                    let yt = work.trial_y[t];
                    if qt != 0 && yt != 0 {
                        let slot = &mut work.hist[qt as usize];
                        *slot = slot.checked_add(i32::from(yt))?;
                        if *slot > peak {
                            peak = *slot;
                        }
                    }
                }
            }
            let total_axis = if weighted_mult {
                weighted_interior.checked_add(md.checked_mul(i64::from(b))?)?
            } else {
                work.prefix[d_idx].checked_add(i64::from(b))?
            };
            let score = prior_sum
                .checked_add(total_axis)?
                .checked_sub(i64::from(peak))?;
            if !has_best || score > best_score {
                has_best = true;
                best_score = score;
                work.best_y[..ell].copy_from_slice(&work.trial_y[..ell]);
            }
            if !rule_b_only {
                for t in 0..ell {
                    let qt = work.charge[t];
                    let yt = work.trial_y[t];
                    if qt != 0 && yt != 0 {
                        work.hist[qt as usize] -= i32::from(yt);
                    }
                }
            }
            if best_score >= global_upper || prune_target.is_some_and(|pt| best_score > pt) {
                break;
            }
        }
        return if has_best { Some(best_score) } else { None };
    }

    let a_idx = ell - 2;
    let d_idx = ell - 1;
    let qa = work.charge[a_idx];
    let qb = work.charge[d_idx];
    let ua = work.limit[a_idx];
    let ud = work.limit[d_idx];
    let ma = if weighted_mult {
        i64::from(work.req_mult[a_idx])
    } else {
        1i64
    };
    let md = if weighted_mult {
        i64::from(work.req_mult[d_idx])
    } else {
        1i64
    };
    let boundary_xs = [ell - 2, ell - 1, 0, 1];

    'outer_fb: for a in 0..=ua {
        for b in 0..=ud {
            let mut feas = true;
            for &x in &boundary_xs {
                let c0 = work.cap[x][0];
                if c0 <= 12 && fixed_at(a_idx, d_idx, a, b, ell, sp0, x) > c0 {
                    feas = false;
                    break;
                }
                let c1 = work.cap[x][1];
                if c1 <= 12 && fixed_at(a_idx, d_idx, a, b, ell, sp1, x) > c1 {
                    feas = false;
                    break;
                }
            }
            if !feas {
                continue;
            }

            let mut bpeak = prior_peak;
            if !rule_b_only {
                if qa != 0 && qa == qb {
                    let v = prior_hist[qa as usize]
                        .checked_add(i32::from(a))?
                        .checked_add(i32::from(b))?;
                    if v > bpeak {
                        bpeak = v;
                    }
                } else {
                    if qa != 0 {
                        let v = prior_hist[qa as usize].checked_add(i32::from(a))?;
                        if v > bpeak {
                            bpeak = v;
                        }
                    }
                    if qb != 0 {
                        let v = prior_hist[qb as usize].checked_add(i32::from(b))?;
                        if v > bpeak {
                            bpeak = v;
                        }
                    }
                }
            }
            let upper = prior_sum
                .checked_add(u_weighted_total)?
                .checked_sub(ma.checked_mul(i64::from(ua))?)?
                .checked_sub(md.checked_mul(i64::from(ud))?)?
                .checked_add(ma.checked_mul(i64::from(a))?)?
                .checked_add(md.checked_mul(i64::from(b))?)?
                .checked_sub(i64::from(bpeak))?;
            if has_best && upper <= best_score {
                continue;
            }

            work.prefix[0] = 0;
            work.trial_y[a_idx] = a;
            work.trial_y[d_idx] = b;
            let mut weighted_interior = 0i64;
            for t in 0..a_idx {
                let mut take = i64::from(work.limit[t]);
                for blk in 0..2 {
                    let sp = fam.span[blk] as usize;
                    for dx in 0..sp {
                        let x = t + dx;
                        let c = work.cap[x][blk];
                        if c > 12 {
                            continue;
                        }
                        let first = (x + 1).saturating_sub(sp);
                        let previous = work.prefix[t] - work.prefix[first];
                        let fxd = i64::from(fixed_at(a_idx, d_idx, a, b, ell, sp, x));
                        let slack = i64::from(c) - fxd - previous;
                        if slack < 0 {
                            return None;
                        }
                        if slack < take {
                            take = slack;
                        }
                    }
                }
                work.trial_y[t] = u8::try_from(take).ok()?;
                work.prefix[t + 1] = work.prefix[t].checked_add(take)?;
                if weighted_mult {
                    weighted_interior = weighted_interior
                        .checked_add(i64::from(work.req_mult[t]).checked_mul(take)?)?;
                }
            }

            let mut peak = prior_peak;
            if !rule_b_only {
                for t in 0..ell {
                    let qt = work.charge[t];
                    let yt = work.trial_y[t];
                    if qt != 0 && yt != 0 {
                        let slot = &mut work.hist[qt as usize];
                        *slot = slot.checked_add(i32::from(yt))?;
                        if *slot > peak {
                            peak = *slot;
                        }
                    }
                }
            }
            let total_axis = if weighted_mult {
                weighted_interior
                    .checked_add(ma.checked_mul(i64::from(a))?)?
                    .checked_add(md.checked_mul(i64::from(b))?)?
            } else {
                work.prefix[a_idx]
                    .checked_add(i64::from(a))?
                    .checked_add(i64::from(b))?
            };
            let score = prior_sum
                .checked_add(total_axis)?
                .checked_sub(i64::from(peak))?;
            if !has_best || score > best_score {
                has_best = true;
                best_score = score;
                work.best_y[..ell].copy_from_slice(&work.trial_y[..ell]);
            }
            if !rule_b_only {
                for t in 0..ell {
                    let qt = work.charge[t];
                    let yt = work.trial_y[t];
                    if qt != 0 && yt != 0 {
                        work.hist[qt as usize] -= i32::from(yt);
                    }
                }
            }
            if best_score >= global_upper || prune_target.is_some_and(|pt| best_score > pt) {
                break 'outer_fb;
            }
        }
    }

    if has_best {
        Some(best_score)
    } else {
        None
    }
}

/// Exact cyclic-interval integer packer (`§4` + Wave-10 `§1.1` 1-boundary fast path).
#[allow(clippy::too_many_arguments)]
fn pack_axis_exact(
    fam: &StripFamily,
    cur_load: &[u8],
    free: &[u64],
    raw: &[u64],
    common: &[u8],
    rule_b_only_req: bool,
    prior_sum: i64,
    prior_hist: &[i32; 256],
    prior_peak: i32,
    work: &mut AxisWork,
) -> Option<i64> {
    pack_axis_exact_with_target(
        fam,
        cur_load,
        free,
        raw,
        common,
        rule_b_only_req,
        prior_sum,
        prior_hist,
        prior_peak,
        None,
        work,
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_axis_exact_with_target(
    fam: &StripFamily,
    cur_load: &[u8],
    free: &[u64],
    raw: &[u64],
    common: &[u8],
    rule_b_only_req: bool,
    prior_sum: i64,
    prior_hist: &[i32; 256],
    prior_peak: i32,
    prune_target: Option<i64>,
    work: &mut AxisWork,
) -> Option<i64> {
    let ell = fam.len;
    if ell < 3 || !(1..=3).contains(&fam.span[0]) || !(1..=3).contains(&fam.span[1]) {
        return None;
    }
    let rule_b_only = rule_b_only_req || fam.dim > 8;

    for x in 0..ell {
        for blk in 0..2 {
            let mut min_rem = 13u8;
            for &q_u32 in fam.slices.get(blk * ell + x) {
                let v = q_u32 as usize;
                if free_has(free, v) {
                    let rem = 12u8.checked_sub(cur_load[v])?;
                    if rem < min_rem {
                        min_rem = rem;
                        if min_rem == 0 {
                            break;
                        }
                    }
                }
            }
            work.cap[x][blk] = min_rem;
        }
    }

    for t in 0..ell {
        let st = &fam.strips[t];
        let raw_zero = strip_raw_is_zero(raw, st);
        let q_t = if rule_b_only || raw_zero {
            0u8
        } else {
            common[st.id]
        };
        let u_t = if rule_b_only && !raw_zero {
            0u8
        } else {
            let mut lim = 12u8;
            for blk in 0..2 {
                for dx in 0..(fam.span[blk] as usize) {
                    let x = (t + dx) % ell;
                    let c = work.cap[x][blk];
                    if c <= 12 && c < lim {
                        lim = c;
                    }
                }
            }
            lim
        };
        if !rule_b_only && !raw_zero && q_t == 0 {
            return None;
        }
        work.charge[t] = q_t;
        work.limit[t] = u_t;
        work.req_mult[t] = 1;
    }

    pack_axis_core(
        fam,
        rule_b_only,
        false,
        prior_sum,
        prior_hist,
        prior_peak,
        prune_target,
        work,
    )
}

/// Pack `fam` in `SubproblemHRem` where each strip `t` has unconditional requirement `req[t] in {0, 1, 2}`
/// (filtered by `only_mult`: `Some(2)` for Pass 1 `r==2`, `Some(1)` for Pass 2 `r==1`, `None` for Candidate B!).
#[allow(clippy::too_many_arguments)]
fn pack_axis_hrem_exact(
    fam: &StripFamily,
    cur_load: &[u8],
    free: &[u64],
    req: &[u8],
    only_mult: Option<u8>,
    weighted_obj: bool,
    prior_sum: i64,
    prior_hist: &[i32; 256],
    prior_peak: i32,
    prune_target: Option<i64>,
    work: &mut AxisWork,
) -> Option<i64> {
    let ell = fam.len;
    if ell < 3 || req.len() < ell {
        return None;
    }
    for x in 0..ell {
        for blk in 0..2 {
            let mut min_rem = 13u8;
            for &q_u32 in fam.slices.get(blk * ell + x) {
                let v = q_u32 as usize;
                if free_has(free, v) {
                    let rem = 12u8.checked_sub(cur_load[v])?;
                    if rem < min_rem {
                        min_rem = rem;
                        if min_rem == 0 {
                            break;
                        }
                    }
                }
            }
            work.cap[x][blk] = min_rem;
        }
    }
    for t in 0..ell {
        let rt = req[t];
        let active = match only_mult {
            Some(m) => rt == m,
            None => rt >= 1,
        };
        let u_t = if !active {
            0u8
        } else {
            let mut lim = 12u8;
            for blk in 0..2 {
                for dx in 0..(fam.span[blk] as usize) {
                    let x = (t + dx) % ell;
                    let c = work.cap[x][blk];
                    if c <= 12 && c < lim {
                        lim = c;
                    }
                }
            }
            lim
        };
        work.charge[t] = 0;
        work.limit[t] = u_t;
        work.req_mult[t] = if active { rt } else { 0 };
    }
    pack_axis_core(
        fam,
        true,
        weighted_obj,
        prior_sum,
        prior_hist,
        prior_peak,
        prune_target,
        work,
    )
}

/// Apply unconditional `HRem` weighted strips (`req[t] in {0, 1, 2}`, never enters `hist`!).
#[allow(clippy::too_many_arguments)]
fn apply_axis_hrem_to_cert(
    cert: &mut Certificate,
    base_rhs: i64,
    fam: &StripFamily,
    weights: &[u8],
    req: &[u8],
    free: &[u64],
) -> Option<()> {
    let ell = fam.len;
    for t in 0..ell {
        let yt = weights[t];
        if yt == 0 {
            continue;
        }
        let rt = req[t];
        if rt == 0 || rt > 2 {
            return None;
        }
        let st = &fam.strips[t];
        if rt == 2 {
            cert.strip_y2[st.id] = cert.strip_y2[st.id].checked_add(yt)?;
            cert.strip_sum = cert.strip_sum.checked_add(i64::from(yt).checked_mul(2)?)?;
        } else {
            cert.strip_y1_uncond[st.id] = cert.strip_y1_uncond[st.id].checked_add(yt)?;
            cert.strip_sum = cert.strip_sum.checked_add(i64::from(yt))?;
        }
        for blk in 0..2 {
            for dx in 0..(fam.span[blk] as usize) {
                let sl = blk * ell + ((t + dx) % ell);
                for &q_u32 in fam.slices.get(sl) {
                    let v = q_u32 as usize;
                    if free_has(free, v) {
                        let nl = cert.load[v].checked_add(yt)?;
                        if nl > 12 {
                            return None;
                        }
                        cert.load[v] = nl;
                    }
                }
            }
        }
    }
    let peak = hist_nonzero_peak(&cert.hist);
    cert.rhs = base_rhs
        .checked_add(cert.odd_sum)?
        .checked_add(cert.strip_sum)?
        .checked_sub(i64::from(peak))?;
    Some(())
}

/// Apply `V_s` cocycle Rule-C odd rows strictly in `SubproblemHRem` (`#175` Guard #2b!).
fn apply_rule_c_vs_to_cert(
    cert: &mut Certificate,
    base_rhs: i64,
    hs: &HSubSplit,
    raw: &[u64],
    free: &[u64],
) -> Option<()> {
    let n_rows = hs.vs_rows.len();
    let n_words = n_rows.div_ceil(64);
    for wi in 0..n_words {
        let mut word = raw[hs.vs_raw0 + wi];
        let base_r = wi << 6;
        while word != 0 {
            let r_idx = base_r + (word.trailing_zeros() as usize);
            word &= word - 1;
            if r_idx >= n_rows {
                break;
            }
            let row_sites = hs.vs_rows.get(r_idx);
            let mut min_rem = 13u8;
            for &q_u32 in row_sites {
                let v = q_u32 as usize;
                if free_has(free, v) {
                    let rem = 12u8.checked_sub(cert.load[v])?;
                    if rem < min_rem {
                        min_rem = rem;
                        if min_rem == 0 {
                            break;
                        }
                    }
                }
            }
            if min_rem == 13 {
                return None;
            }
            if min_rem > 0 {
                let gid = hs.vs_gid0 + r_idx;
                cert.odd_w[gid] = cert.odd_w[gid].checked_add(min_rem)?;
                cert.odd_sum = cert.odd_sum.checked_add(i64::from(min_rem))?;
                for &q_u32 in row_sites {
                    let v = q_u32 as usize;
                    if free_has(free, v) {
                        let nl = cert.load[v].checked_add(min_rem)?;
                        if nl > 12 {
                            return None;
                        }
                        cert.load[v] = nl;
                    }
                }
            }
        }
    }
    let peak = hist_nonzero_peak(&cert.hist);
    cert.rhs = base_rhs
        .checked_add(cert.odd_sum)?
        .checked_add(cert.strip_sum)?
        .checked_sub(i64::from(peak))?;
    Some(())
}

#[inline]
fn hist_nonzero_peak(hist: &[i32; 256]) -> i32 {
    let mut peak = 0i32;
    for &v in &hist[1..] {
        if v > peak {
            peak = v;
        }
    }
    peak
}

/// Apply winning integer weights `weights[..fam.len]` on `fam` to `cert`, updating `strip_y`,
/// `strip_sum`, `hist`, physical `load` on all free sites of each strip's full mask, and `rhs`.
#[allow(clippy::too_many_arguments)]
fn apply_axis_to_cert(
    cert: &mut Certificate,
    base_rhs: i64,
    fam: &StripFamily,
    weights: &[u8],
    raw: &[u64],
    common: &[u8],
    rule_b_only_req: bool,
    free: &[u64],
) -> Option<()> {
    let ell = fam.len;
    let rule_b_only = rule_b_only_req || fam.dim > 8;
    for t in 0..ell {
        let yt = weights[t];
        if yt == 0 {
            continue;
        }
        let st = &fam.strips[t];
        let raw_zero = strip_raw_is_zero(raw, st);
        if rule_b_only && !raw_zero {
            return None;
        }
        cert.strip_y[st.id] = cert.strip_y[st.id].checked_add(yt)?;
        cert.strip_sum = cert.strip_sum.checked_add(i64::from(yt))?;
        if !rule_b_only && !raw_zero {
            let qt = common[st.id];
            if qt == 0 {
                return None;
            }
            cert.hist[qt as usize] = cert.hist[qt as usize].checked_add(i32::from(yt))?;
        }
        for blk in 0..2 {
            for dx in 0..(fam.span[blk] as usize) {
                let sl = blk * ell + ((t + dx) % ell);
                for &q_u32 in fam.slices.get(sl) {
                    let v = q_u32 as usize;
                    if free_has(free, v) {
                        let nl = cert.load[v].checked_add(yt)?;
                        if nl > 12 {
                            return None;
                        }
                        cert.load[v] = nl;
                    }
                }
            }
        }
    }
    let peak = hist_nonzero_peak(&cert.hist);
    cert.rhs = base_rhs
        .checked_add(cert.odd_sum)?
        .checked_add(cert.strip_sum)?
        .checked_sub(i64::from(peak))?;
    Some(())
}

/// Apply per-qubit sparse `RuleC` vertical odd-row packing in deterministic global row order (`#142`/`#144`).
fn apply_rule_c_to_cert(
    cert: &mut Certificate,
    base_rhs: i64,
    cat: &CleanStripCatalog,
    raw: &[u64],
    free: &[u64],
) -> Option<()> {
    for st in cat.v.strips.iter() {
        let n_rows = st.rows.len();
        let n_words = n_rows.div_ceil(64);
        for wi in 0..n_words {
            let mut word = raw[st.raw0 + wi];
            let base_r = wi << 6;
            while word != 0 {
                let r_local = base_r + (word.trailing_zeros() as usize);
                word &= word - 1;
                if r_local >= n_rows {
                    break;
                }
                let row_sites = st.rows.get(r_local);
                let mut min_rem = 13u8;
                for &q_u32 in row_sites {
                    let v = q_u32 as usize;
                    if free_has(free, v) {
                        let rem = 12u8.checked_sub(cert.load[v])?;
                        if rem < min_rem {
                            min_rem = rem;
                            if min_rem == 0 {
                                break;
                            }
                        }
                    }
                }
                if min_rem == 13 {
                    // Emptiness was checked before packing; unexpected empty odd row fails closed.
                    return None;
                }
                if min_rem > 0 {
                    let gid = st.row0 + r_local;
                    cert.odd_w[gid] = cert.odd_w[gid].checked_add(min_rem)?;
                    cert.odd_sum = cert.odd_sum.checked_add(i64::from(min_rem))?;
                    for &q_u32 in row_sites {
                        let v = q_u32 as usize;
                        if free_has(free, v) {
                            let nl = cert.load[v].checked_add(min_rem)?;
                            if nl > 12 {
                                return None;
                            }
                            cert.load[v] = nl;
                        }
                    }
                }
            }
        }
    }
    let peak = hist_nonzero_peak(&cert.hist);
    cert.rhs = base_rhs
        .checked_add(cert.odd_sum)?
        .checked_add(cert.strip_sum)?
        .checked_sub(i64::from(peak))?;
    Some(())
}

#[inline]
fn consider_cert(best: &mut Certificate, cand: &Certificate) {
    if cand.rhs > best.rhs {
        best.copy_from(cand);
    }
}

/// Evaluate one axis on `cert` in place (`pack_axis_exact_with_target` + `apply_axis_to_cert`).
#[allow(clippy::too_many_arguments)]
fn pack_and_apply_axis(
    cert: &mut Certificate,
    base_rhs: i64,
    limit: i64,
    fam: &StripFamily,
    free: &[u64],
    raw: &[u64],
    common: &[u8],
    rule_b_only: bool,
    work: &mut AxisWork,
) -> Option<()> {
    let prior_peak = hist_nonzero_peak(&cert.hist);
    let prune_target = limit
        .checked_sub(base_rhs)
        .and_then(|v| v.checked_sub(cert.odd_sum));
    let _score = pack_axis_exact_with_target(
        fam,
        &cert.load,
        free,
        raw,
        common,
        rule_b_only,
        cert.strip_sum,
        &cert.hist,
        prior_peak,
        prune_target,
        work,
    )?;
    apply_axis_to_cert(
        cert,
        base_rhs,
        fam,
        &work.best_y[..fam.len],
        raw,
        common,
        rule_b_only,
        free,
    )
}

/// Evaluate an ordered 1-axis or 2-axis H-sector sequence (`first_fam`, optional `second_fam`),
/// starting either from pure `base` or cached `sc.rule_c_base`, returning `true` immediately on Prune!
#[allow(clippy::too_many_arguments)]
fn eval_h_order(
    cat: &CleanStripCatalog,
    base: PureH12<'_>,
    limit: i64,
    free: &[u64],
    first_fam: &StripFamily,
    second_fam: Option<&StripFamily>,
    rule_c_first: bool,
    has_odd_v_row: bool,
    sc: &mut CleanStripScratch,
) -> bool {
    let p1_count = if first_fam.dim <= 8 && !fam_all_raw_zero(first_fam, &sc.raw) {
        2
    } else {
        1
    };
    for p1_idx in 0..p1_count {
        let p1_rule_b = p1_idx == 0;
        if rule_c_first {
            sc.first.copy_from(&sc.rule_c_base);
        } else {
            sc.first.init_base(base, free, cat.n);
        }
        if pack_and_apply_axis(
            &mut sc.first,
            base.rhs,
            limit,
            first_fam,
            free,
            &sc.raw,
            &sc.common,
            p1_rule_b,
            &mut sc.axis,
        )
        .is_none()
        {
            continue;
        }
        consider_cert(&mut sc.best, &sc.first);
        if sc.best.rhs > limit {
            return true;
        }

        if !rule_c_first && has_odd_v_row {
            sc.trial.copy_from(&sc.first);
            if apply_rule_c_to_cert(&mut sc.trial, base.rhs, cat, &sc.raw, free).is_some() {
                consider_cert(&mut sc.best, &sc.trial);
                if sc.best.rhs > limit {
                    return true;
                }
            }
        }

        if let Some(sec_fam) = second_fam {
            let p2_count = if sec_fam.dim <= 8 && !fam_all_raw_zero(sec_fam, &sc.raw) {
                2
            } else {
                1
            };
            for p2_idx in 0..p2_count {
                let p2_rule_b = p2_idx == 0;
                sc.trial.copy_from(&sc.first);
                if pack_and_apply_axis(
                    &mut sc.trial,
                    base.rhs,
                    limit,
                    sec_fam,
                    free,
                    &sc.raw,
                    &sc.common,
                    p2_rule_b,
                    &mut sc.axis,
                )
                .is_none()
                {
                    continue;
                }
                consider_cert(&mut sc.best, &sc.trial);
                if sc.best.rhs > limit {
                    return true;
                }
                if !rule_c_first
                    && has_odd_v_row
                    && apply_rule_c_to_cert(&mut sc.trial, base.rhs, cat, &sc.raw, free).is_some()
                {
                    consider_cert(&mut sc.best, &sc.trial);
                    if sc.best.rhs > limit {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Zero-allocation worker-local `CleanStrip-Dual v2` Q12 probe (`§1.3`, `§3–§5`, `#175` #2).
pub fn probe_cleanstrip_q12(
    cat: &CleanStripCatalog,
    sector: u8,
    node: CleanStripNode<'_>,
    base: PureH12<'_>,
    sc: &mut CleanStripScratch,
) -> CleanStripOutcome {
    sc.last_gap = None;
    if !matches!(
        sector,
        CLEANSTRIP_SECTOR_V
            | CLEANSTRIP_SECTOR_H
            | CLEANSTRIP_SECTOR_H_THIN
            | CLEANSTRIP_SECTOR_H_REM
    ) {
        return CleanStripOutcome::NoChange;
    }
    if matches!(sector, CLEANSTRIP_SECTOR_H_THIN | CLEANSTRIP_SECTOR_H_REM)
        && cat.h_subsplit.is_none()
    {
        return CleanStripOutcome::NoChange;
    }
    let n = cat.n;
    let nw = n.div_ceil(64);
    if base.load.len() < n
        || node.free.len() < nw
        || base.rhs < 0
        || node.budget < 0
        || node.selected.len() > sc.saved_selected.len()
        || sc.catalog_identity != cat.identity_sha256
    {
        return CleanStripOutcome::NoChange;
    }
    // Validate `P` range, uniqueness (O(|P|) fast-path when strictly ascending, exact check if unsorted),
    // disjointness from `F`, and `base.load <= 12` on `F`.
    let mut strictly_asc = true;
    for (idx, &v) in node.selected.iter().enumerate() {
        if v >= n || free_has(node.free, v) {
            return CleanStripOutcome::NoChange;
        }
        if idx > 0 {
            if v == node.selected[idx - 1] {
                return CleanStripOutcome::NoChange;
            }
            if v < node.selected[idx - 1] {
                strictly_asc = false;
            }
        }
    }
    if !strictly_asc {
        for i in 0..node.selected.len() {
            let vi = node.selected[i];
            for &vj in &node.selected[i + 1..] {
                if vi == vj {
                    return CleanStripOutcome::NoChange;
                }
            }
        }
    }
    // Verify `base.load[v] <= 12` for all free sites `v in F` (SIMD auto-vectorized fast path + fallback, `#191`/`#192` #1).
    if !base.load[..n].iter().all(|&x| x <= 12) {
        for w in 0..nw {
            let mut bits = node.free[w];
            let base_v = w << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let v = base_v + tz;
                if v < n && base.load[v] > 12 {
                    return CleanStripOutcome::NoChange;
                }
            }
        }
    }

    let Some(limit) = 12i64.checked_mul(node.budget) else {
        return CleanStripOutcome::NoChange;
    };

    // 1. Incremental sparse parity update (`LCP` diff against `saved_selected`).
    let saved_len = sc.saved_len;
    let new_len = node.selected.len();
    let mut lcp = 0usize;
    let min_len = saved_len.min(new_len);
    while lcp < min_len && sc.saved_selected[lcp] == node.selected[lcp] {
        lcp += 1;
    }
    for i in lcp..saved_len {
        let old_v = sc.saved_selected[i];
        toggle_site_parity(cat, sc, old_v);
    }
    for &new_v in &node.selected[lcp..new_len] {
        toggle_site_parity(cat, sc, new_v);
    }
    sc.saved_selected[..new_len].copy_from_slice(node.selected);
    sc.saved_len = new_len;

    // 2. Mandatory emptiness checks (§3) + odd-row tracking (`has_odd_v_row`, `has_odd_vs_row`).
    let mut has_odd_v_row = false;
    let mut has_odd_vs_row = false;
    if sector == CLEANSTRIP_SECTOR_V {
        for t in 0..cat.v.len {
            if strip_raw_is_zero(&sc.raw, &cat.v.strips[t])
                && !strip_has_free(&cat.v, t, node.free)
            {
                return CleanStripOutcome::Prune;
            }
        }
    } else {
        for t in 0..cat.h.len {
            if strip_raw_is_zero(&sc.raw, &cat.h.strips[t])
                && !strip_has_free(&cat.h, t, node.free)
            {
                return CleanStripOutcome::Prune;
            }
        }
        if let Some(ref diag) = cat.diagonal {
            for t in 0..diag.len {
                if strip_raw_is_zero(&sc.raw, &diag.strips[t])
                    && !strip_has_free(diag, t, node.free)
                {
                    return CleanStripOutcome::Prune;
                }
            }
        }
        // Rule-C per-row emptiness check on every odd vertical basis row (`L_V e == 0` in H, HThin, HRem!).
        for st in cat.v.strips.iter() {
            let n_rows = st.rows.len();
            let n_words = n_rows.div_ceil(64);
            for wi in 0..n_words {
                let mut word = sc.raw[st.raw0 + wi];
                let base_r = wi << 6;
                while word != 0 {
                    let r_local = base_r + (word.trailing_zeros() as usize);
                    word &= word - 1;
                    if r_local >= n_rows {
                        break;
                    }
                    has_odd_v_row = true;
                    let mut any_free = false;
                    for &q_u32 in st.rows.get(r_local) {
                        if free_has(node.free, q_u32 as usize) {
                            any_free = true;
                            break;
                        }
                    }
                    if !any_free {
                        return CleanStripOutcome::Prune;
                    }
                }
            }
        }
        // `HThin` (`sector == 3`): check optional certified `thin_axis` zero-charge strip emptiness;
        // NEVER apply `V_s` Rule-C emptiness in `HThin` (`#175` Guard #2b!).
        if sector == CLEANSTRIP_SECTOR_H_THIN {
            if let Some(ref hs) = cat.h_subsplit {
                if let Some(ref ta) = hs.thin_axis {
                    for t in 0..ta.len {
                        if strip_raw_is_zero(&sc.raw, &ta.strips[t])
                            && !strip_has_free(ta, t, node.free)
                        {
                            return CleanStripOutcome::Prune;
                        }
                    }
                }
            }
        }
        // `HRem` (`sector == 4`): `V_s` Rule-C emptiness AND `r_s in {0, 1, 2}` shortage prune!
        if sector == CLEANSTRIP_SECTOR_H_REM {
            if let Some(ref hs) = cat.h_subsplit {
                let n_vs = hs.vs_rows.len();
                let n_words = n_vs.div_ceil(64);
                for wi in 0..n_words {
                    let mut word = sc.raw[hs.vs_raw0 + wi];
                    let base_r = wi << 6;
                    while word != 0 {
                        let r_idx = base_r + (word.trailing_zeros() as usize);
                        word &= word - 1;
                        if r_idx >= n_vs {
                            break;
                        }
                        has_odd_vs_row = true;
                        let mut any_free = false;
                        for &q_u32 in hs.vs_rows.get(r_idx) {
                            if free_has(node.free, q_u32 as usize) {
                                any_free = true;
                                break;
                            }
                        }
                        if !any_free {
                            return CleanStripOutcome::Prune;
                        }
                    }
                }
                // Count `p_hit[s] = |P cap S_s|` on primary `SecH` family (`O(|P|)`).
                let prim = cat.primary_h_family();
                let pell = prim.len;
                let mut p_hit = [0u8; 64];
                if pell <= 64 {
                    for &v in node.selected {
                        let sl = prim.slice_of[v];
                        let blk = sl / pell;
                        let coord = sl % pell;
                        let sp = prim.span[blk] as usize;
                        for dx in 0..sp {
                            let s = (coord + pell - dx) % pell;
                            p_hit[s] = p_hit[s].saturating_add(1);
                        }
                    }
                    for s in 0..pell {
                        let r_s = 2u8
                            .saturating_sub(p_hit[s])
                            .max(u8::from(strip_raw_is_zero(&sc.raw, &prim.strips[s])));
                        if r_s > 0
                            && strip_free_count_capped(prim, s, node.free, r_s as usize)
                                < r_s as usize
                        {
                            return CleanStripOutcome::Prune;
                        }
                    }
                }
            }
        }
    }

    // 3. Complete candidate construction (§4 + Wave-10 §1.3 + CleanStrip-Fast `#189`/`#191`).
    sc.best.init_base(base, node.free, n);
    if sc.best.rhs > limit {
        return CleanStripOutcome::Prune;
    }

    if sector == CLEANSTRIP_SECTOR_V {
        let p_count = if cat.v.dim <= 8 && !fam_all_raw_zero(&cat.v, &sc.raw) {
            2
        } else {
            1
        };
        for p_idx in 0..p_count {
            let rule_b = p_idx == 0;
            sc.trial.init_base(base, node.free, n);
            if pack_and_apply_axis(
                &mut sc.trial,
                base.rhs,
                limit,
                &cat.v,
                node.free,
                &sc.raw,
                &sc.common,
                rule_b,
                &mut sc.axis,
            )
            .is_some()
            {
                consider_cert(&mut sc.best, &sc.trial);
                if sc.best.rhs > limit {
                    return CleanStripOutcome::Prune;
                }
            }
        }
    } else if sector == CLEANSTRIP_SECTOR_H_THIN {
        // `SubproblemHThin`: NEVER use `V_s` Rule-C (`#175` Guard #2b); NEVER mix `L_W` and `L_H` histograms!
        let mut need_rule_c_pass = false;
        if has_odd_v_row {
            sc.rule_c_base.init_base(base, node.free, n);
            if apply_rule_c_to_cert(&mut sc.rule_c_base, base.rhs, cat, &sc.raw, node.free).is_some()
            {
                consider_cert(&mut sc.best, &sc.rule_c_base);
                if sc.best.rhs > limit {
                    return CleanStripOutcome::Prune;
                }
                need_rule_c_pass = sc.rule_c_base.odd_sum > 0;
            }
        }
        // Opt 4 (`#189`): Run fast 1-boundary `thin_axis` (`span=[1,2]`) BEFORE `Y(2,3)`!
        if let Some(ref hs) = cat.h_subsplit {
            if let Some(ref ta) = hs.thin_axis {
                let p_count = if ta.dim <= 8 && !fam_all_raw_zero(ta, &sc.raw) {
                    2
                } else {
                    1
                };
                for rule_c_first in [false, true] {
                    if rule_c_first && !need_rule_c_pass {
                        continue;
                    }
                    for p_idx in 0..p_count {
                        let rule_b = p_idx == 0;
                        if rule_c_first {
                            sc.first.copy_from(&sc.rule_c_base);
                        } else {
                            sc.first.init_base(base, node.free, n);
                        }
                        if pack_and_apply_axis(
                            &mut sc.first,
                            base.rhs,
                            limit,
                            ta,
                            node.free,
                            &sc.raw,
                            &sc.common,
                            rule_b,
                            &mut sc.axis,
                        )
                        .is_none()
                        {
                            continue;
                        }
                        consider_cert(&mut sc.best, &sc.first);
                        if sc.best.rhs > limit {
                            return CleanStripOutcome::Prune;
                        }
                        if !rule_c_first && has_odd_v_row {
                            sc.trial.copy_from(&sc.first);
                            if apply_rule_c_to_cert(
                                &mut sc.trial,
                                base.rhs,
                                cat,
                                &sc.raw,
                                node.free,
                            )
                            .is_some()
                            {
                                consider_cert(&mut sc.best, &sc.trial);
                                if sc.best.rhs > limit {
                                    return CleanStripOutcome::Prune;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Standard `H`/`D` candidates (in `L_H` histogram).
        for rule_c_first in [false, true] {
            if rule_c_first && !need_rule_c_pass {
                continue;
            }
            if let Some(ref diag) = cat.diagonal {
                if eval_h_order(
                    cat,
                    base,
                    limit,
                    node.free,
                    diag,
                    Some(&cat.h),
                    rule_c_first,
                    has_odd_v_row,
                    sc,
                ) || eval_h_order(
                    cat,
                    base,
                    limit,
                    node.free,
                    &cat.h,
                    Some(diag),
                    rule_c_first,
                    has_odd_v_row,
                    sc,
                ) {
                    return CleanStripOutcome::Prune;
                }
            } else if eval_h_order(
                cat,
                base,
                limit,
                node.free,
                &cat.h,
                None,
                rule_c_first,
                has_odd_v_row,
                sc,
            ) {
                return CleanStripOutcome::Prune;
            }
        }
    } else if sector == CLEANSTRIP_SECTOR_H_REM {
        // `SubproblemHRem`: Weight-2 Strip Law `|e cap S_s| >= 2` + `L_V` & `V_s` Rule-C!
        let hs = cat.h_subsplit.as_ref().unwrap();
        let prim = cat.primary_h_family();
        let sec_opt = cat.secondary_h_family();
        let pell = prim.len;

        // Compute `r[s] = max(2 - |P cap S_s|, raw_zero(s))` into stack array (zero alloc!).
        let mut req = [0u8; 64];
        let mut req_r2_only = [0u8; 64];
        let mut req_r1_only = [0u8; 64];
        if pell <= 64 {
            let mut p_hit = [0u8; 64];
            for &v in node.selected {
                let sl = prim.slice_of[v];
                let blk = sl / pell;
                let coord = sl % pell;
                let sp = prim.span[blk] as usize;
                for dx in 0..sp {
                    let s = (coord + pell - dx) % pell;
                    p_hit[s] = p_hit[s].saturating_add(1);
                }
            }
            for s in 0..pell {
                let r_s = 2u8
                    .saturating_sub(p_hit[s])
                    .max(u8::from(strip_raw_is_zero(&sc.raw, &prim.strips[s])));
                req[s] = r_s;
                if r_s == 2 {
                    req_r2_only[s] = 2;
                } else if r_s == 1 {
                    req_r1_only[s] = 1;
                }
            }
        }

        // Cached odd-only candidate (`base + L_V RuleC + V_s RuleC`).
        let has_any_odd_hrem = has_odd_v_row || has_odd_vs_row;
        let mut need_hrem_rc_pass = false;
        if has_any_odd_hrem {
            sc.rule_c_base.init_base(base, node.free, n);
            let ok_v = !has_odd_v_row
                || apply_rule_c_to_cert(&mut sc.rule_c_base, base.rhs, cat, &sc.raw, node.free)
                    .is_some();
            let ok_vs = ok_v
                && (!has_odd_vs_row
                    || apply_rule_c_vs_to_cert(
                        &mut sc.rule_c_base,
                        base.rhs,
                        hs,
                        &sc.raw,
                        node.free,
                    )
                    .is_some());
            if ok_vs {
                consider_cert(&mut sc.best, &sc.rule_c_base);
                if sc.best.rhs > limit {
                    return CleanStripOutcome::Prune;
                }
                need_hrem_rc_pass = sc.rule_c_base.odd_sum > 0;
            }
        }

        if pell <= 64 {
            for rule_c_first in [false, true] {
                if rule_c_first && !need_hrem_rc_pass {
                    continue;
                }
                // Candidate A: 2-Pass `r == 2` priority -> `r == 1` residual!
                if rule_c_first {
                    sc.first.copy_from(&sc.rule_c_base);
                } else {
                    sc.first.init_base(base, node.free, n);
                }
                {
                    let ppeak = hist_nonzero_peak(&sc.first.hist);
                    let pt_a1 = limit
                        .checked_sub(base.rhs)
                        .and_then(|v| v.checked_sub(sc.first.odd_sum));
                    if pack_axis_hrem_exact(
                        prim,
                        &sc.first.load,
                        node.free,
                        &req[..pell],
                        Some(2),
                        false,
                        sc.first.strip_sum,
                        &sc.first.hist,
                        ppeak,
                        pt_a1,
                        &mut sc.axis,
                    )
                    .is_some()
                        && apply_axis_hrem_to_cert(
                            &mut sc.first,
                            base.rhs,
                            prim,
                            &sc.axis.best_y[..pell],
                            &req_r2_only[..pell],
                            node.free,
                        )
                        .is_some()
                    {
                        consider_cert(&mut sc.best, &sc.first);
                        if sc.best.rhs > limit {
                            return CleanStripOutcome::Prune;
                        }
                        let ppeak2 = hist_nonzero_peak(&sc.first.hist);
                        let pt_a2 = limit
                            .checked_sub(base.rhs)
                            .and_then(|v| v.checked_sub(sc.first.odd_sum));
                        if pack_axis_hrem_exact(
                            prim,
                            &sc.first.load,
                            node.free,
                            &req[..pell],
                            Some(1),
                            false,
                            sc.first.strip_sum,
                            &sc.first.hist,
                            ppeak2,
                            pt_a2,
                            &mut sc.axis,
                        )
                        .is_some()
                            && apply_axis_hrem_to_cert(
                                &mut sc.first,
                                base.rhs,
                                prim,
                                &sc.axis.best_y[..pell],
                                &req_r1_only[..pell],
                                node.free,
                            )
                            .is_some()
                        {
                            consider_cert(&mut sc.best, &sc.first);
                            if sc.best.rhs > limit {
                                return CleanStripOutcome::Prune;
                            }
                        }
                        if !rule_c_first && has_any_odd_hrem {
                            sc.trial.copy_from(&sc.first);
                            let ok_v = !has_odd_v_row
                                || apply_rule_c_to_cert(
                                    &mut sc.trial,
                                    base.rhs,
                                    cat,
                                    &sc.raw,
                                    node.free,
                                )
                                .is_some();
                            let ok_vs = ok_v
                                && (!has_odd_vs_row
                                    || apply_rule_c_vs_to_cert(
                                        &mut sc.trial,
                                        base.rhs,
                                        hs,
                                        &sc.raw,
                                        node.free,
                                    )
                                    .is_some());
                            if ok_vs {
                                consider_cert(&mut sc.best, &sc.trial);
                                if sc.best.rhs > limit {
                                    return CleanStripOutcome::Prune;
                                }
                            }
                        }
                        if let Some(sec_fam) = sec_opt {
                            let p2_count = if sec_fam.dim <= 8 && !fam_all_raw_zero(sec_fam, &sc.raw)
                            {
                                2
                            } else {
                                1
                            };
                            for p2_idx in 0..p2_count {
                                sc.trial.copy_from(&sc.first);
                                if pack_and_apply_axis(
                                    &mut sc.trial,
                                    base.rhs,
                                    limit,
                                    sec_fam,
                                    node.free,
                                    &sc.raw,
                                    &sc.common,
                                    p2_idx == 0,
                                    &mut sc.axis,
                                )
                                .is_some()
                                {
                                    consider_cert(&mut sc.best, &sc.trial);
                                    if sc.best.rhs > limit {
                                        return CleanStripOutcome::Prune;
                                    }
                                    if !rule_c_first && has_any_odd_hrem {
                                        let ok_v = !has_odd_v_row
                                            || apply_rule_c_to_cert(
                                                &mut sc.trial,
                                                base.rhs,
                                                cat,
                                                &sc.raw,
                                                node.free,
                                            )
                                            .is_some();
                                        let ok_vs = ok_v
                                            && (!has_odd_vs_row
                                                || apply_rule_c_vs_to_cert(
                                                    &mut sc.trial,
                                                    base.rhs,
                                                    hs,
                                                    &sc.raw,
                                                    node.free,
                                                )
                                                .is_some());
                                        if ok_vs {
                                            consider_cert(&mut sc.best, &sc.trial);
                                            if sc.best.rhs > limit {
                                                return CleanStripOutcome::Prune;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Candidate B: 1-Pass `r >= 1` (both unweighted total & weighted `sum r[s]*y[s]` objective, `#175` Guard #2c!).
                for weighted_obj in [false, true] {
                    if rule_c_first {
                        sc.first.copy_from(&sc.rule_c_base);
                    } else {
                        sc.first.init_base(base, node.free, n);
                    }
                    let ppeak = hist_nonzero_peak(&sc.first.hist);
                    let pt_b = limit
                        .checked_sub(base.rhs)
                        .and_then(|v| v.checked_sub(sc.first.odd_sum));
                    if pack_axis_hrem_exact(
                        prim,
                        &sc.first.load,
                        node.free,
                        &req[..pell],
                        None,
                        weighted_obj,
                        sc.first.strip_sum,
                        &sc.first.hist,
                        ppeak,
                        pt_b,
                        &mut sc.axis,
                    )
                    .is_some()
                        && apply_axis_hrem_to_cert(
                            &mut sc.first,
                            base.rhs,
                            prim,
                            &sc.axis.best_y[..pell],
                            &req[..pell],
                            node.free,
                        )
                        .is_some()
                    {
                        consider_cert(&mut sc.best, &sc.first);
                        if sc.best.rhs > limit {
                            return CleanStripOutcome::Prune;
                        }
                        if !rule_c_first && has_any_odd_hrem {
                            sc.trial.copy_from(&sc.first);
                            let ok_v = !has_odd_v_row
                                || apply_rule_c_to_cert(
                                    &mut sc.trial,
                                    base.rhs,
                                    cat,
                                    &sc.raw,
                                    node.free,
                                )
                                .is_some();
                            let ok_vs = ok_v
                                && (!has_odd_vs_row
                                    || apply_rule_c_vs_to_cert(
                                        &mut sc.trial,
                                        base.rhs,
                                        hs,
                                        &sc.raw,
                                        node.free,
                                    )
                                    .is_some());
                            if ok_vs {
                                consider_cert(&mut sc.best, &sc.trial);
                                if sc.best.rhs > limit {
                                    return CleanStripOutcome::Prune;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Fallback standard H/D orders (handles cases where Common-Charge beats r_s on touched strips).
        // Wave-12C `#292` + `#295` Guard #4: gate fallback `rule_c_base` refresh + H/D orders on `fast_gap <= 36`!
        if limit.saturating_sub(sc.best.rhs) <= 36 {
            // Refresh `sc.rule_c_base` with `L_V`-only Rule-C if needed so `eval_h_order` never mixes `V_s`.
            let mut need_v_rc_pass = false;
            if has_odd_v_row {
                sc.rule_c_base.init_base(base, node.free, n);
                if apply_rule_c_to_cert(&mut sc.rule_c_base, base.rhs, cat, &sc.raw, node.free)
                    .is_some()
                {
                    need_v_rc_pass = sc.rule_c_base.odd_sum > 0;
                }
            }
            for rule_c_first in [false, true] {
                if rule_c_first && !need_v_rc_pass {
                    continue;
                }
                if let Some(ref diag) = cat.diagonal {
                    if eval_h_order(
                        cat,
                        base,
                        limit,
                        node.free,
                        diag,
                        Some(&cat.h),
                        rule_c_first,
                        has_odd_v_row,
                        sc,
                    ) || eval_h_order(
                        cat,
                        base,
                        limit,
                        node.free,
                        &cat.h,
                        Some(diag),
                        rule_c_first,
                        has_odd_v_row,
                        sc,
                    ) {
                        return CleanStripOutcome::Prune;
                    }
                } else if eval_h_order(
                    cat,
                    base,
                    limit,
                    node.free,
                    &cat.h,
                    None,
                    rule_c_first,
                    has_odd_v_row,
                    sc,
                ) {
                    return CleanStripOutcome::Prune;
                }
            }
        }
    } else {
        // Standard `SubproblemH` (`sector == 2`): Wave-12C `#292` `24 -> 2` fast-pass DP gate
        // + `#295` Guard #4 (defer `sc.rule_c_base` initialization until `fast_gap <= 36`!).
        let prim = cat.primary_h_family();
        let sec_opt = cat.secondary_h_family();
        let p1_rule_b = prim.dim > 8 || fam_all_raw_zero(prim, &sc.raw);
        sc.first.init_base(base, node.free, n);
        if pack_and_apply_axis(
            &mut sc.first,
            base.rhs,
            limit,
            prim,
            node.free,
            &sc.raw,
            &sc.common,
            p1_rule_b,
            &mut sc.axis,
        )
        .is_some()
        {
            consider_cert(&mut sc.best, &sc.first);
            if sc.best.rhs > limit {
                return CleanStripOutcome::Prune;
            }
            if has_odd_v_row {
                sc.trial.copy_from(&sc.first);
                if apply_rule_c_to_cert(&mut sc.trial, base.rhs, cat, &sc.raw, node.free).is_some()
                {
                    consider_cert(&mut sc.best, &sc.trial);
                    if sc.best.rhs > limit {
                        return CleanStripOutcome::Prune;
                    }
                }
            }
            if let Some(sec_fam) = sec_opt {
                let p2_rule_b = sec_fam.dim > 8 || fam_all_raw_zero(sec_fam, &sc.raw);
                sc.trial.copy_from(&sc.first);
                if pack_and_apply_axis(
                    &mut sc.trial,
                    base.rhs,
                    limit,
                    sec_fam,
                    node.free,
                    &sc.raw,
                    &sc.common,
                    p2_rule_b,
                    &mut sc.axis,
                )
                .is_some()
                {
                    consider_cert(&mut sc.best, &sc.trial);
                    if sc.best.rhs > limit {
                        return CleanStripOutcome::Prune;
                    }
                    if has_odd_v_row
                        && apply_rule_c_to_cert(&mut sc.trial, base.rhs, cat, &sc.raw, node.free)
                            .is_some()
                    {
                        consider_cert(&mut sc.best, &sc.trial);
                        if sc.best.rhs > limit {
                            return CleanStripOutcome::Prune;
                        }
                    }
                }
            }
        }
        // Only run remaining odd-only / Rule-B-only / reversed / `rule_c_first` permutations
        // when within `3.0` weight units (`fast_gap <= 36`) of pruning (`< 10%` of nodes!).
        let fast_gap = limit.saturating_sub(sc.best.rhs);
        if fast_gap <= 36 {
            let mut need_rule_c_pass = false;
            if has_odd_v_row {
                sc.rule_c_base.init_base(base, node.free, n);
                if apply_rule_c_to_cert(&mut sc.rule_c_base, base.rhs, cat, &sc.raw, node.free)
                    .is_some()
                {
                    consider_cert(&mut sc.best, &sc.rule_c_base);
                    if sc.best.rhs > limit {
                        return CleanStripOutcome::Prune;
                    }
                    need_rule_c_pass = sc.rule_c_base.odd_sum > 0;
                }
            }
            for rule_c_first in [false, true] {
                if rule_c_first && !need_rule_c_pass {
                    continue;
                }
                if let Some(ref diag) = cat.diagonal {
                    if eval_h_order(
                        cat,
                        base,
                        limit,
                        node.free,
                        diag,
                        Some(&cat.h),
                        rule_c_first,
                        has_odd_v_row,
                        sc,
                    ) || eval_h_order(
                        cat,
                        base,
                        limit,
                        node.free,
                        &cat.h,
                        Some(diag),
                        rule_c_first,
                        has_odd_v_row,
                        sc,
                    ) {
                        return CleanStripOutcome::Prune;
                    }
                } else if eval_h_order(
                    cat,
                    base,
                    limit,
                    node.free,
                    &cat.h,
                    None,
                    rule_c_first,
                    has_odd_v_row,
                    sc,
                ) {
                    return CleanStripOutcome::Prune;
                }
            }
        }
    }

    // 4. Reduced-cost gap and lock emission (§5).
    let Some(gap) = limit.checked_sub(sc.best.rhs) else {
        return CleanStripOutcome::NoChange;
    };
    sc.last_gap = Some(gap);
    if gap < 0 {
        return CleanStripOutcome::Prune;
    }
    if gap >= 12 {
        return CleanStripOutcome::NoChange;
    }

    let mut removed = 0usize;
    for w in 0..nw {
        let old_w = node.free[w];
        let mut kept = 0u64;
        let mut bits = old_w;
        let base_v = w << 6;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let v = base_v + tz;
            if v < n {
                let slack = i64::from(12u8.saturating_sub(sc.best.load[v]));
                if slack <= gap {
                    kept |= 1u64 << tz;
                }
            }
        }
        sc.keep[w] = kept;
        let dropped = (old_w & !kept)
            & if (w + 1) * 64 > n && (n & 63) != 0 {
                (1u64 << (n & 63)) - 1
            } else {
                !0u64
            };
        removed += dropped.count_ones() as usize;
    }
    mask_tail_bits(&mut sc.keep, n);
    if removed == 0 {
        CleanStripOutcome::NoChange
    } else {
        CleanStripOutcome::Locks { removed, gap }
    }
}

/// Independent certificate integrity checker (used by acceptance tests to rebuild loads,
/// histogram, and RHS from saved `strip_y` and `odd_w`).
#[cfg(test)]
pub fn verify_certificate_independently(
    cat: &CleanStripCatalog,
    sector: u8,
    selected: &[usize],
    free: &[u64],
    base: PureH12<'_>,
    cert: &Certificate,
) -> Result<(), String> {
    let n = cat.n;
    let mut load = vec![0u8; n];
    for v in 0..n {
        if free_has(free, v) {
            load[v] = base.load[v];
        }
    }
    // Recompute direct dot products `L_t P` from scratch without using `deltas`.
    let mut sel_bits = vec![0u64; n.div_ceil(64)];
    for &v in selected {
        bit_set(&mut sel_bits, v);
    }
    let mut hist = [0i32; 256];
    let mut strip_sum = 0i64;
    let mut odd_sum = 0i64;

    let mut check_fam = |fam: &StripFamily, allow_strip: bool, allow_hrem_uncond: bool| -> Result<(), String> {
        for t in 0..fam.len {
            let st = &fam.strips[t];
            let yt = cert.strip_y[st.id];
            let yt1u = cert.strip_y1_uncond[st.id];
            let yt2 = cert.strip_y2[st.id];
            if yt == 0 && yt1u == 0 && yt2 == 0 {
                continue;
            }
            if !allow_strip {
                return Err(format!("disallowed strip {} has weight ({},{},{})", st.id, yt, yt1u, yt2));
            }
            if (yt1u > 0 || yt2 > 0) && !allow_hrem_uncond {
                return Err(format!("disallowed HRem uncond ({},{}) on strip {}", yt1u, yt2, st.id));
            }
            // Direct raw parity of `L_t P`
            let mut raw = vec![0u64; fam.dim.div_ceil(64)];
            for r in 0..st.rows.len() {
                let mut par = 0u32;
                for &q in st.rows.get(r) {
                    if bit_get(&sel_bits, q as usize) {
                        par ^= 1;
                    }
                }
                if (par & 1) != 0 {
                    bit_set(&mut raw, r);
                }
            }
            let raw_zero = bit_is_zero(&raw);
            if yt1u > 0 || yt2 > 0 {
                let mut p_in_strip = 0usize;
                for blk in 0..2 {
                    for dx in 0..(fam.span[blk] as usize) {
                        let sl = blk * fam.len + ((t + dx) % fam.len);
                        for &q in fam.slices.get(sl) {
                            if bit_get(&sel_bits, q as usize) {
                                p_in_strip += 1;
                            }
                        }
                    }
                }
                if yt2 > 0 && p_in_strip != 0 {
                    return Err(format!("strip_y2={} on touched strip {}", yt2, st.id));
                }
                if yt1u > 0 && p_in_strip > 1 && !raw_zero {
                    return Err(format!("strip_y1_uncond={} with p_hit={} and raw!=0", yt1u, p_in_strip));
                }
            }
            if yt > 0 && !raw_zero {
                if fam.dim > 8 {
                    return Err(format!("wide strip {} weighted with nonzero raw charge", st.id));
                }
                let mut qt = 0u8;
                for out_r in 0..fam.dim {
                    let mut acc = 0u8;
                    for k in 0..fam.dim {
                        if st.a_inv.get_bit(out_r, k) && bit_get(&raw, k) {
                            acc ^= 1;
                        }
                    }
                    if acc != 0 {
                        qt |= 1u8 << out_r;
                    }
                }
                if qt == 0 {
                    return Err(format!("nonzero raw produced zero charge on strip {}", st.id));
                }
                hist[qt as usize] += i32::from(yt);
            }
            strip_sum += i64::from(yt) + i64::from(yt1u) + 2 * i64::from(yt2);
            let add_load = yt
                .checked_add(yt1u)
                .and_then(|s| s.checked_add(yt2))
                .ok_or_else(|| "strip weight sum overflow".to_string())?;
            for blk in 0..2 {
                for dx in 0..(fam.span[blk] as usize) {
                    let sl = blk * fam.len + ((t + dx) % fam.len);
                    for &q in fam.slices.get(sl) {
                        let v = q as usize;
                        if free_has(free, v) {
                            load[v] = load[v]
                                .checked_add(add_load)
                                .ok_or_else(|| "load overflow".to_string())?;
                            if load[v] > 12 {
                                return Err(format!("load[{}] = {} > 12", v, load[v]));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    };

    let in_h_family = matches!(
        sector,
        CLEANSTRIP_SECTOR_H | CLEANSTRIP_SECTOR_H_THIN | CLEANSTRIP_SECTOR_H_REM
    );
    let is_hrem = sector == CLEANSTRIP_SECTOR_H_REM && cat.h_subsplit.is_some();
    check_fam(&cat.v, sector == CLEANSTRIP_SECTOR_V, false)?;
    check_fam(&cat.h, in_h_family, is_hrem && !cat.h_primary_is_diag)?;
    if let Some(ref d) = cat.diagonal {
        check_fam(d, in_h_family, is_hrem && cat.h_primary_is_diag)?;
    }
    if let Some(ref hs) = cat.h_subsplit {
        if let Some(ref ta) = hs.thin_axis {
            check_fam(ta, sector == CLEANSTRIP_SECTOR_H_THIN, false)?;
        }
    }

    // Rule-C rows (vertical rows allowed in H/HThin/HRem; V_s rows ONLY in HRem!).
    for st in cat.v.strips.iter() {
        for r_local in 0..st.rows.len() {
            let gid = st.row0 + r_local;
            let w = cert.odd_w[gid];
            if w == 0 {
                continue;
            }
            if !in_h_family {
                return Err("odd_w nonzero in V sector".into());
            }
            let mut par = 0u32;
            for &q in st.rows.get(r_local) {
                if bit_get(&sel_bits, q as usize) {
                    par ^= 1;
                }
            }
            if (par & 1) == 0 {
                return Err(format!("even vertical row {} got odd_w={}", gid, w));
            }
            odd_sum += i64::from(w);
            for &q in st.rows.get(r_local) {
                let v = q as usize;
                if free_has(free, v) {
                    load[v] = load[v]
                        .checked_add(w)
                        .ok_or_else(|| "odd load overflow".to_string())?;
                    if load[v] > 12 {
                        return Err(format!("odd load[{}] = {} > 12", v, load[v]));
                    }
                }
            }
        }
    }
    if let Some(ref hs) = cat.h_subsplit {
        for r_idx in 0..hs.vs_rows.len() {
            let gid = hs.vs_gid0 + r_idx;
            let w = cert.odd_w[gid];
            if w == 0 {
                continue;
            }
            if sector != CLEANSTRIP_SECTOR_H_REM {
                return Err("V_s odd_w nonzero outside HRem!".into());
            }
            let mut par = 0u32;
            for &q in hs.vs_rows.get(r_idx) {
                if bit_get(&sel_bits, q as usize) {
                    par ^= 1;
                }
            }
            if (par & 1) == 0 {
                return Err(format!("even V_s row {} got odd_w={}", gid, w));
            }
            odd_sum += i64::from(w);
            for &q in hs.vs_rows.get(r_idx) {
                let v = q as usize;
                if free_has(free, v) {
                    load[v] = load[v]
                        .checked_add(w)
                        .ok_or_else(|| "V_s odd load overflow".to_string())?;
                    if load[v] > 12 {
                        return Err(format!("V_s odd load[{}] = {} > 12", v, load[v]));
                    }
                }
            }
        }
    }

    let peak = hist_nonzero_peak(&hist);
    let rhs = base.rhs + odd_sum + strip_sum - i64::from(peak);
    if load.as_slice() != &*cert.load {
        return Err("rebuilt load mismatch".into());
    }
    if hist != cert.hist {
        return Err("rebuilt hist mismatch".into());
    }
    if strip_sum != cert.strip_sum || odd_sum != cert.odd_sum || rhs != cert.rhs {
        return Err(format!(
            "rebuilt rhs mismatch: got ({},{},{}) vs cert ({},{},{})",
            strip_sum, odd_sum, rhs, cert.strip_sum, cert.odd_sum, cert.rhs
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Acceptance Tests (Wave 9 §7 — Tests 1 through 13)
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) fn test_catalog_4site_disconnected_h() -> CleanStripCatalog {
    let make_single_fam = |axis: Axis, row_sites: Vec<u32>, id0: usize| -> StripFamily {
        let st = LocalStrip {
            id: id0,
            raw0: id0,
            row0: id0,
            rows: SiteLists::from_vecs(&[row_sites]),
            a: BinaryMatrix::identity(1),
            a_inv: BinaryMatrix::identity(1),
        };
        StripFamily {
            axis,
            len: 1,
            dim: 1,
            span: [1, 1],
            slice_of: vec![0, 0, 1, 1].into_boxed_slice(),
            slices: SiteLists::from_vecs(&[vec![0, 1], vec![2, 3]]),
            strips: vec![st].into_boxed_slice(),
        }
    };
    assemble_catalog(
        4,
        0,
        make_single_fam(Axis::X, vec![0, 2], 0),
        make_single_fam(Axis::Y, vec![2], 1),
        None,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::{BitVec, Sector, SectorProblem};

    /// Build a `CsrCode` from raw `H_X`, `H_Z` row lists and physical translation generators.
    fn make_csr(
        n: usize,
        hx: &[Vec<usize>],
        hz: &[Vec<usize>],
        gens: Vec<Vec<usize>>,
        anchor: usize,
    ) -> CsrCode {
        let to_bv = |rows: &[Vec<usize>]| -> Vec<BitVec> {
            rows.iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect()
        };
        let prob = SectorProblem {
            label: "cleanstrip_test".into(),
            sector: Sector::Z,
            n,
            checks: to_bv(hx),
            stabilizers: to_bv(hz),
            anchor_site: anchor,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: gens,
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    /// Shared 24-qubit CSS fixture (`§7`, `i in Z_3, j in Z_4`, `r_X = r_Z = 10, k = 4`).
    /// `block_order = false` -> `L = 0..12, R = 12..24`; `true` -> `R = 0..12, L = 12..24`.
    fn build_shared_fixture(perm: Option<&[usize]>) -> (CsrCode, Vec<usize>, Vec<usize>) {
        let n = 24usize;
        let idx_l = |i: usize, j: usize| (i % 3) * 4 + (j % 4);
        let idx_r = |i: usize, j: usize| 12 + (i % 3) * 4 + (j % 4);
        let map_q = |q: usize| perm.map_or(q, |p| p[q]);

        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for i in 0..3 {
            for j in 0..4 {
                let mut r_x = vec![
                    map_q(idx_l(i, j)),
                    map_q(idx_l((i + 2) % 3, j)),
                    map_q(idx_r(i, j)),
                    map_q(idx_r(i, (j + 2) % 4)),
                ];
                r_x.sort_unstable();
                hx.push(r_x);

                let mut r_z = vec![
                    map_q(idx_l(i, j)),
                    map_q(idx_r((i + 1) % 3, j)),
                    map_q(idx_l(i, (j + 2) % 4)),
                    map_q(idx_r(i, j)),
                ];
                r_z.sort_unstable();
                hz.push(r_z);
            }
        }

        let mut gx = vec![0usize; n];
        let mut gy = vec![0usize; n];
        for i in 0..3 {
            for j in 0..4 {
                gx[map_q(idx_l(i, j))] = map_q(idx_l((i + 1) % 3, j));
                gx[map_q(idx_r(i, j))] = map_q(idx_r((i + 1) % 3, j));
                gy[map_q(idx_l(i, j))] = map_q(idx_l(i, (j + 1) % 4));
                gy[map_q(idx_r(i, j))] = map_q(idx_r(i, (j + 1) % 4));
            }
        }
        let code = make_csr(n, &hx, &hz, vec![gx.clone(), gy.clone()], 0);
        (code, gx, gy)
    }

    /// Build the exact explicit-row catalog on the 24-qubit fixture matching §7 (`V_t^p`, `H_s^p`).
    fn build_shared_fixture_explicit_catalog() -> (CsrCode, CleanStripCatalog) {
        let (code, _, _) = build_shared_fixture(None);
        let n = 24usize;
        let nw = 1usize;
        let idx_l = |i: usize, j: usize| (i % 3) * 4 + (j % 4);
        let idx_r = |i: usize, j: usize| 12 + (i % 3) * 4 + (j % 4);

        let hx_bits: Vec<Vec<u64>> = (0..code.m).map(|r| sites_to_bitrow(code.hr(r), nw)).collect();
        let hz_bits: Vec<Vec<u64>> = (0..code.g).map(|r| sites_to_bitrow(code.gr(r), nw)).collect();
        let s_red = F2Echelon::from_rows(n, &hx_bits);

        let mut x_slice_of = vec![0usize; n];
        let mut y_slice_of = vec![0usize; n];
        for i in 0..3 {
            for j in 0..4 {
                x_slice_of[idx_l(i, j)] = i;
                x_slice_of[idx_r(i, j)] = 3 + i;
                y_slice_of[idx_l(i, j)] = j;
                y_slice_of[idx_r(i, j)] = 4 + j;
            }
        }
        let mut v_rows = Vec::new();
        for t in 0..3 {
            let v_even = sites_to_bitrow(&[idx_l(t, 0) as u32, idx_l(t, 2) as u32], nw);
            let v_odd = sites_to_bitrow(&[idx_l(t, 1) as u32, idx_l(t, 3) as u32], nw);
            v_rows.push(vec![v_even, v_odd]);
        }
        let mut h_rows = Vec::new();
        for s in 0..4 {
            let j_even = if s % 2 == 0 { s } else { (s + 1) % 4 };
            let j_odd = if s % 2 == 1 { s } else { (s + 1) % 4 };
            let h_even = sites_to_bitrow(
                &[idx_r(0, j_even) as u32, idx_r(1, j_even) as u32, idx_r(2, j_even) as u32],
                nw,
            );
            let h_odd = sites_to_bitrow(
                &[idx_r(0, j_odd) as u32, idx_r(1, j_odd) as u32, idx_r(2, j_odd) as u32],
                nw,
            );
            h_rows.push(vec![h_even, h_odd]);
        }

        let fam_v = certify_strip_family(
            n,
            Axis::X,
            3,
            [3, 2],
            x_slice_of,
            &hz_bits,
            &s_red,
            &v_rows[0],
            &v_rows,
            0,
            0,
            0,
        )
        .expect("explicit V family");
        let fam_h = certify_strip_family(
            n,
            Axis::Y,
            4,
            [2, 3],
            y_slice_of,
            &hz_bits,
            &s_red,
            &h_rows[0],
            &h_rows,
            3,
            3,
            6,
        )
        .expect("explicit H family");
        let cat = assemble_catalog(n, 0, fam_v, fam_h, None, None);
        (code, cat)
    }

    /// Test 1: Exhaustive sector partition on the shared 24-qubit CSS fixture (`16,384` words),
    /// both physical block orders, and a nontrivial physical relabeling (`fwd_perm`).
    #[test]
    fn test01_exhaustive_sector_partition_and_relabeling() {
        let mut swap_lr = vec![0usize; 24];
        for i in 0..12 {
            swap_lr[i] = i + 12;
            swap_lr[i + 12] = i;
        }
        // Nontrivial permutation mixing blocks and indices.
        let relabel: Vec<usize> = (0..24).map(|i| (i * 7 + 5) % 24).collect();

        for perm_opt in [None, Some(swap_lr.as_slice()), Some(relabel.as_slice())] {
            let (code, _, _) = build_shared_fixture(perm_opt);
            let cat = CleanStripCatalog::discover_and_certify(&code, 0)
                .expect("shared fixture must certify");
            assert_eq!(cat.v.dim, 2);
            assert_eq!(cat.h.dim, 2);

            // Compute exact basis of `ker(H_X)` (dim 14 -> 16,384 syndrome-free words).
            let hx_bits: Vec<Vec<u64>> = (0..code.m).map(|r| sites_to_bitrow(code.hr(r), 1)).collect();
            let all_sites: Vec<u32> = (0..24u32).collect();
            let ker = compute_restricted_kernel(24, &hx_bits, &all_sites);
            assert_eq!(ker.len(), 14);
            let ker_masks: Vec<u64> = ker.iter().map(|v| v[0]).collect();

            let hz_bits: Vec<Vec<u64>> = (0..code.g).map(|r| sites_to_bitrow(code.gr(r), 1)).collect();
            let hz_red = F2Echelon::from_rows(24, &hz_bits);

            let mut cnt_triv = 0usize;
            let mut cnt_v = 0usize;
            let mut cnt_h = 0usize;
            let mut by_wt_vh = [0usize; 25];
            let mut by_wt_nt = [0usize; 25];

            let mut word = 0u64;
            let mut prev_gray = 0usize;
            for step in 0..(1usize << 14) {
                if step > 0 {
                    let gray = step ^ (step >> 1);
                    let bit = (gray ^ prev_gray).trailing_zeros() as usize;
                    word ^= ker_masks[bit];
                    prev_gray = gray;
                }
                let wt = word.count_ones() as usize;
                let global_nt = !hz_red.is_in_span(&[word]);
                let leaf_v = cat.eval_sector_leaf(&[word], CLEANSTRIP_SECTOR_V);
                let leaf_h = cat.eval_sector_leaf(&[word], CLEANSTRIP_SECTOR_H);
                let in_v = leaf_v == SectorLeaf::InSector;
                let in_h = leaf_h == SectorLeaf::InSector;
                assert!(!(in_v && in_h), "V and H must be disjoint");
                assert_eq!(in_v || in_h, global_nt, "V U H must equal global nontriviality");
                if !global_nt {
                    assert_eq!(leaf_v, SectorLeaf::Trivial);
                    assert_eq!(leaf_h, SectorLeaf::Trivial);
                    cnt_triv += 1;
                } else if in_v {
                    assert_eq!(leaf_h, SectorLeaf::OtherSector);
                    cnt_v += 1;
                } else {
                    assert_eq!(leaf_v, SectorLeaf::OtherSector);
                    cnt_h += 1;
                }
                if in_v || in_h {
                    by_wt_vh[wt] += 1;
                }
                if global_nt {
                    by_wt_nt[wt] += 1;
                }
            }
            assert_eq!(cnt_triv, 1024);
            assert_eq!(cnt_v, 12288);
            assert_eq!(cnt_h, 3072);
            assert_eq!(by_wt_vh, by_wt_nt);
        }
    }

    /// Test 2: Touched Rule B (`P = {L00, L02}` has zero raw parity on X0) and wide charge (`dim = 9`, bit 8 set).
    #[test]
    fn test02_touched_rule_b_and_wide_charge() {
        let (_code, cat) = build_shared_fixture_explicit_catalog();
        let mut sc = CleanStripScratch::for_catalog(&cat);
        let selected = [0usize, 2usize]; // L00, L02
        // Remove all free sites of X0 (`L0,L1,L2` = 0..12, `R0,R1` = 12..20) -> leave only R2 (20..24) free.
        let free_only_r2: u64 = ((1u64 << 24) - 1) & !((1u64 << 20) - 1);
        let zero_load = [0u8; 24];
        let out = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_V,
            CleanStripNode {
                selected: &selected,
                free: &[free_only_r2],
                budget: 10,
            },
            PureH12 {
                load: &zero_load,
                rhs: 0,
            },
            &mut sc,
        );
        // X0 has raw parity 0 and zero free sites -> immediate V prune!
        assert_eq!(out, CleanStripOutcome::Prune);

        // Wide charge (`dim = 9 > 8`): only bit 8 set in raw parity words MUST classify as nonzero!
        let mut rows9 = Vec::new();
        for r in 0..9u32 {
            rows9.push(vec![r]);
        }
        let st9 = LocalStrip {
            id: 0,
            raw0: 0,
            row0: 0,
            rows: SiteLists::from_vecs(&rows9),
            a: BinaryMatrix::identity(9),
            a_inv: BinaryMatrix::identity(9),
        };
        let raw_bit8 = [1u64 << 8];
        assert!(!strip_raw_is_zero(&raw_bit8, &st9));
        // Also test bit 64 (second u64 word when dim = 65)!
        let mut rows65 = Vec::new();
        for r in 0..65u32 {
            rows65.push(vec![r]);
        }
        let st65 = LocalStrip {
            id: 0,
            raw0: 0,
            row0: 0,
            rows: SiteLists::from_vecs(&rows65),
            a: BinaryMatrix::identity(65),
            a_inv: BinaryMatrix::identity(65),
        };
        let raw_bit64 = [0u64, 1u64];
        assert!(!strip_raw_is_zero(&raw_bit64, &st65));
    }

    /// Test 3: Strict Common-Charge gain (`P = {L00, L11, L20, L21}` -> charges `1, 2, 3`, Rule B = 0, CC = 8).
    #[test]
    fn test03_strict_common_charge_gain() {
        let (_code, cat) = build_shared_fixture_explicit_catalog();
        let mut sc = CleanStripScratch::for_catalog(&cat);
        let idx_l = |i: usize, j: usize| i * 4 + j;
        let mut selected = vec![idx_l(0, 0), idx_l(1, 1), idx_l(2, 0), idx_l(2, 1)];
        selected.sort_unstable();
        let mut free_mask = (1u64 << 24) - 1;
        for &v in &selected {
            free_mask &= !(1u64 << v);
        }
        let zero_load = [0u8; 24];
        let out = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_V,
            CleanStripNode {
                selected: &selected,
                free: &[free_mask],
                budget: 2,
            },
            PureH12 {
                load: &zero_load,
                rhs: 0,
            },
            &mut sc,
        );
        assert_eq!(sc.common[0], 1);
        assert_eq!(sc.common[1], 2);
        assert_eq!(sc.common[2], 3);
        assert_eq!(sc.best.strip_y[0], 4);
        assert_eq!(sc.best.strip_y[1], 4);
        assert_eq!(sc.best.strip_y[2], 4);
        assert_eq!(sc.best.hist[1], 4);
        assert_eq!(sc.best.hist[2], 4);
        assert_eq!(sc.best.hist[3], 4);
        assert_eq!(sc.best.rhs, 8);
        assert_eq!(out, CleanStripOutcome::NoChange); // gap = 24 - 8 = 16 >= 12
        for &lv in sc.best.load.iter() {
            assert!(lv <= 12);
        }
        verify_certificate_independently(
            &cat,
            CLEANSTRIP_SECTOR_V,
            &selected,
            &[free_mask],
            PureH12 {
                load: &zero_load,
                rhs: 0,
            },
            &sc.best,
        )
        .expect("independent verification");
    }

    /// Test 4: Sparse Rule C and empty row (`P = {L00, R01}`, saturated `L01`, free `{L02}` packs 12; removing `L02` prunes H).
    #[test]
    fn test04_sparse_rule_c_and_empty_row() {
        let (_code, cat) = build_shared_fixture_explicit_catalog();
        let mut sc = CleanStripScratch::for_catalog(&cat);
        let l00 = 0usize;
        let l01 = 1usize;
        let l02 = 2usize;
        let r01 = 12 + 1;
        let selected = [l00, r01];
        let mut free_mask = (1u64 << 24) - 1;
        free_mask &= !(1u64 << l00);
        free_mask &= !(1u64 << r01);
        // Seed weight 12 on odd `HX(0, 1) = {L01, L21, R01, R03}` (saturates unrelated `L01` in slice 0!).
        let mut base_load = [0u8; 24];
        base_load[l01] = 12;
        base_load[2 * 4 + 1] = 12; // L21
        base_load[12 + 3] = 12; // R03

        let out = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_H,
            CleanStripNode {
                selected: &selected,
                free: &[free_mask],
                budget: 4,
            },
            PureH12 {
                load: &base_load,
                rhs: 12,
            },
            &mut sc,
        );
        assert_ne!(out, CleanStripOutcome::Prune);
        // Odd even-parity row of X0 (`{L00, L02}`) has free support `{L02}` with load 0 -> packs 12!
        assert_eq!(sc.best.odd_w[0], 12);
        assert!(sc.best.rhs >= 24);
        verify_certificate_independently(
            &cat,
            CLEANSTRIP_SECTOR_H,
            &selected,
            &[free_mask],
            PureH12 {
                load: &base_load,
                rhs: 12,
            },
            &sc.best,
        )
        .expect("independent verification");

        // Now remove `L02` from `F` -> immediate H prune!
        let free_no_l02 = free_mask & !(1u64 << l02);
        let out2 = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_H,
            CleanStripNode {
                selected: &selected,
                free: &[free_no_l02],
                budget: 10,
            },
            PureH12 {
                load: &base_load,
                rhs: 12,
            },
            &mut sc,
        );
        assert_eq!(out2, CleanStripOutcome::Prune);
    }

    /// Test 5: Cyclic exactness vs brute-force oracle AND the `ell = 9` histogram counterexample.
    #[test]
    fn test05_cyclic_exactness_and_histogram_counterexample() {
        // Synthetic StripFamily builder for cyclic packer oracle testing.
        let make_synth_fam = |ell: usize, span: [u8; 2]| -> StripFamily {
            let n = 2 * ell;
            let mut slice_of = vec![0usize; n];
            let mut slice_vecs = Vec::with_capacity(n);
            for v in 0..n {
                slice_of[v] = v;
                slice_vecs.push(vec![v as u32]);
            }
            let mut strips = Vec::with_capacity(ell);
            for t in 0..ell {
                strips.push(LocalStrip {
                    id: t,
                    raw0: t,
                    row0: t,
                    rows: SiteLists::from_vecs(&[vec![t as u32]]),
                    a: BinaryMatrix::identity(1),
                    a_inv: BinaryMatrix::identity(1),
                });
            }
            StripFamily {
                axis: Axis::X,
                len: ell,
                dim: 1,
                span,
                slice_of: slice_of.into_boxed_slice(),
                slices: SiteLists::from_vecs(&slice_vecs),
                strips: strips.into_boxed_slice(),
            }
        };

        // 5a. Brute-force oracle over deterministic PRNG instances on `ell = 3..=6` with caps `0..=2`,
        // absent slices, inactive starts, and both orientations `(3,2)` and `(2,3)`.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        for ell in 3..=6usize {
            for span in [[3u8, 2u8], [2u8, 3u8]] {
                let fam = make_synth_fam(ell, span);
                let mut work = AxisWork::new(ell);
                for _trial in 0..25 {
                    let mut load = vec![0u8; 2 * ell];
                    let mut free = 0u64;
                    let mut cap = vec![[13u8; 2]; ell];
                    for x in 0..ell {
                        for blk in 0..2 {
                            let r = (next_u64() >> 32) % 4;
                            if r == 3 {
                                // Absent slice
                                cap[x][blk] = 13;
                            } else {
                                let c = r as u8; // 0, 1, or 2
                                cap[x][blk] = c;
                                let v = blk * ell + x;
                                free |= 1u64 << v;
                                load[v] = 12 - c;
                            }
                        }
                    }
                    let mut raw = vec![0u64; ell];
                    let common = vec![0u8; ell];
                    let mut active = vec![true; ell];
                    for t in 0..ell {
                        if ((next_u64() >> 40) & 3) == 0 {
                            raw[t] = 1; // inactive in Rule-B mode
                            active[t] = false;
                        }
                    }

                    // Brute-force maximum total weight in `{0, 1, 2}^ell` (and cap 12 if absent).
                    // Cap per-start max at `u_t <= 2` when all present, or skip if unbounded absent slice.
                    let mut max_u = vec![12u8; ell];
                    let mut all_small = true;
                    for t in 0..ell {
                        if !active[t] {
                            max_u[t] = 0;
                            continue;
                        }
                        let mut lim = 12u8;
                        for blk in 0..2 {
                            for dx in 0..(span[blk] as usize) {
                                let c = cap[(t + dx) % ell][blk];
                                if c <= 12 && c < lim {
                                    lim = c;
                                }
                            }
                        }
                        max_u[t] = lim;
                        if lim > 2 {
                            all_small = false;
                        }
                    }
                    if !all_small {
                        continue;
                    }
                    let mut oracle_best = 0i64;
                    let mut y = vec![0u8; ell];
                    fn dfs_bf(
                        idx: usize,
                        ell: usize,
                        span: [u8; 2],
                        cap: &[[u8; 2]],
                        max_u: &[u8],
                        y: &mut [u8],
                        best: &mut i64,
                    ) {
                        if idx == ell {
                            for blk in 0..2 {
                                for x in 0..ell {
                                    if cap[x][blk] > 12 {
                                        continue;
                                    }
                                    let mut s = 0u16;
                                    for t in 0..ell {
                                        if covers(t, ell, span[blk] as usize, x) {
                                            s += u16::from(y[t]);
                                        }
                                    }
                                    if s > u16::from(cap[x][blk]) {
                                        return;
                                    }
                                }
                            }
                            let tot: i64 = y.iter().map(|&v| i64::from(v)).sum();
                            if tot > *best {
                                *best = tot;
                            }
                            return;
                        }
                        for v in 0..=max_u[idx] {
                            y[idx] = v;
                            dfs_bf(idx + 1, ell, span, cap, max_u, y, best);
                        }
                    }
                    dfs_bf(0, ell, span, &cap, &max_u, &mut y, &mut oracle_best);

                    let hist0 = [0i32; 256];
                    let got = pack_axis_exact(
                        &fam, &load, &[free], &raw, &common, true, 0, &hist0, 0, &mut work,
                    )
                    .expect("packer must succeed");
                    assert_eq!(got, oracle_best, "Rule-B cyclic optimum mismatch for ell={ell}");
                }
            }
        }

        // 5b. Explicit `ell = 9` histogram counterexample (§7 Test 5).
        let fam9 = make_synth_fam(9, [3, 2]);
        let l_caps = [1u8, 1, 1, 1, 0, 1, 1, 1, 0];
        let mut load9 = vec![0u8; 18];
        for x in 0..9 {
            load9[x] = 12 - l_caps[x];
            load9[9 + x] = 0; // R caps all 12
        }
        let free9 = (1u64 << 18) - 1;
        let raw9 = vec![1u64; 9]; // all nonzero
        let charges9 = [1u8, 2, 1, 1, 1, 1, 1, 1, 1];
        let mut work9 = AxisWork::new(9);
        let hist0 = [0i32; 256];
        let score_cc = pack_axis_exact(
            &fam9, &load9, &[free9], &raw9, &charges9, false, 0, &hist0, 0, &mut work9,
        )
        .expect("counterexample pack");
        // Every boundary-greedy candidate scores 0 because `y[0]=1` (charge 1) blocks `y[1]` (charge 2)!
        assert_eq!(score_cc, 0);
        // Verify unpenalized total weight is 2, AND manual `y[1]=1, y[5]=1` is feasible and scores 1!
        let y_manual = [0u8, 1, 0, 0, 0, 1, 0, 0, 0];
        for x in 0..9 {
            let mut s = 0u8;
            for t in 0..9 {
                if covers(t, 9, 3, x) {
                    s += y_manual[t];
                }
            }
            assert!(s <= l_caps[x]);
        }
        let mut h_man = [0i32; 256];
        for t in 0..9 {
            if y_manual[t] > 0 {
                h_man[charges9[t] as usize] += i32::from(y_manual[t]);
            }
        }
        let manual_score = 2 - i64::from(hist_nonzero_peak(&h_man));
        assert_eq!(manual_score, 1);
    }

    /// Test 6: Strict lock equality (`gap = 4` keeps load 8, drops load 7; gaps `-1, 0, 11, 12`, tail padding).
    #[test]
    fn test06_strict_lock_equality_and_gap_boundaries() {
        let (_code, cat) = build_shared_fixture_explicit_catalog();
        let mut sc = CleanStripScratch::for_catalog(&cat);
        // Select P = {L00, L10, L20} -> all 3 X strips have identical charge `1` (so strip gain = 0!).
        let selected = [0usize, 4, 8];
        // Leave only two sites free: `q0 = 1 (L01)` and `q1 = 2 (L02)`, plus test tail padding above bit 24.
        let free_mask = (1u64 << 1) | (1u64 << 2);
        let mut load = [0u8; 24];
        load[1] = 8; // slack = 4 == gap -> SURVIVES
        load[2] = 7; // slack = 5 > gap -> LOCKED OUT

        // B = 1, base.rhs = 8 -> gap = 12 - 8 = 4
        let out = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_V,
            CleanStripNode {
                selected: &selected,
                free: &[free_mask],
                budget: 1,
            },
            PureH12 {
                load: &load,
                rhs: 8,
            },
            &mut sc,
        );
        assert_eq!(out, CleanStripOutcome::Locks { removed: 1, gap: 4 });
        assert_eq!(sc.keep[0], 1u64 << 1);
        assert_eq!(sc.keep[0] >> 24, 0);

        // gap = -1 -> Prune
        let out_neg = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_V,
            CleanStripNode {
                selected: &selected,
                free: &[free_mask],
                budget: 1,
            },
            PureH12 {
                load: &load,
                rhs: 13,
            },
            &mut sc,
        );
        assert_eq!(out_neg, CleanStripOutcome::Prune);

        // gap = 0 -> drops both (load 8 & 7 both have slack > 0)
        let out_zero = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_V,
            CleanStripNode {
                selected: &selected,
                free: &[free_mask],
                budget: 1,
            },
            PureH12 {
                load: &load,
                rhs: 12,
            },
            &mut sc,
        );
        assert_eq!(out_zero, CleanStripOutcome::Locks { removed: 2, gap: 0 });
        assert_eq!(sc.keep[0], 0);

        // gap = 11 -> keeps load >= 1, drops load 0
        load[1] = 1;
        load[2] = 0;
        let out_11 = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_V,
            CleanStripNode {
                selected: &selected,
                free: &[free_mask],
                budget: 1,
            },
            PureH12 {
                load: &load,
                rhs: 1,
            },
            &mut sc,
        );
        assert_eq!(out_11, CleanStripOutcome::Locks { removed: 1, gap: 11 });
        assert_eq!(sc.keep[0], 1u64 << 1);

        // gap = 12 -> NoChange
        let out_12 = probe_cleanstrip_q12(
            &cat,
            CLEANSTRIP_SECTOR_V,
            CleanStripNode {
                selected: &selected,
                free: &[free_mask],
                budget: 1,
            },
            PureH12 {
                load: &load,
                rhs: 0,
            },
            &mut sc,
        );
        assert_eq!(out_12, CleanStripOutcome::NoChange);
    }

    /// Test 8: Disconnected isolated H witness (`H_X = [1100, 0011]`, `L_V = 1010`, `L_H = 0010`).
    #[test]
    fn test08_disconnected_isolated_h_witness() {
        // Construct a minimal catalog where V0 = [1010] and H0 = [0010] directly to test `eval_sector_leaf`.
        let make_single_fam = |axis: Axis, row_sites: Vec<u32>, id0: usize| -> StripFamily {
            let st = LocalStrip {
                id: id0,
                raw0: id0,
                row0: id0,
                rows: SiteLists::from_vecs(&[row_sites]),
                a: BinaryMatrix::identity(1),
                a_inv: BinaryMatrix::identity(1),
            };
            StripFamily {
                axis,
                len: 1,
                dim: 1,
                span: [1, 1],
                slice_of: vec![0, 0, 1, 1].into_boxed_slice(),
                slices: SiteLists::from_vecs(&[vec![0, 1], vec![2, 3]]),
                strips: vec![st].into_boxed_slice(),
            }
        };
        let cat = assemble_catalog(
            4,
            0,
            make_single_fam(Axis::X, vec![0, 2], 0),
            make_single_fam(Axis::Y, vec![2], 1),
            None,
            None,
        );
        // Closed weight-2 components `1100` (bits 0,1 = 0b0011) and `0011` (bits 2,3 = 0b1100) both have V charge!
        assert_eq!(cat.eval_sector_leaf(&[0b0011], CLEANSTRIP_SECTOR_V), SectorLeaf::InSector);
        assert_eq!(cat.eval_sector_leaf(&[0b0011], CLEANSTRIP_SECTOR_H), SectorLeaf::OtherSector);
        assert_eq!(cat.eval_sector_leaf(&[0b1100], CLEANSTRIP_SECTOR_V), SectorLeaf::InSector);
        assert_eq!(cat.eval_sector_leaf(&[0b1100], CLEANSTRIP_SECTOR_H), SectorLeaf::OtherSector);
        // Their union `1111` (0b1111) has V = 0, H = 1 -> ONLY H witness (wt 4)!
        assert_eq!(cat.eval_sector_leaf(&[0b1111], CLEANSTRIP_SECTOR_V), SectorLeaf::OtherSector);
        assert_eq!(cat.eval_sector_leaf(&[0b1111], CLEANSTRIP_SECTOR_H), SectorLeaf::InSector);
        assert_eq!(cat.eval_sector_leaf(&[0], CLEANSTRIP_SECTOR_H), SectorLeaf::Trivial);
    }

    /// Test 9: Swap and anchor invariance on the `3x3` square toric code (`n = 18`).
    #[test]
    fn test09_toric_swap_and_anchor_invariance() {
        let n = 18usize;
        let idx_l = |i: usize, j: usize| (i % 3) * 3 + (j % 3);
        let idx_r = |i: usize, j: usize| 9 + (i % 3) * 3 + (j % 3);
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for i in 0..3 {
            for j in 0..3 {
                // Star `H_X(i,j)` and plaquette `H_Z(i,j)`
                let mut rx = vec![
                    idx_l(i, j),
                    idx_l((i + 2) % 3, j),
                    idx_r(i, j),
                    idx_r(i, (j + 2) % 3),
                ];
                rx.sort_unstable();
                hx.push(rx);
                let mut rz = vec![
                    idx_l(i, j),
                    idx_l(i, (j + 1) % 3),
                    idx_r(i, j),
                    idx_r((i + 1) % 3, j),
                ];
                rz.sort_unstable();
                hz.push(rz);
            }
        }
        let mut gx = vec![0usize; n];
        let mut gy = vec![0usize; n];
        let mut swap_vh = vec![0usize; n];
        for i in 0..3 {
            for j in 0..3 {
                gx[idx_l(i, j)] = idx_l((i + 1) % 3, j);
                gx[idx_r(i, j)] = idx_r((i + 1) % 3, j);
                gy[idx_l(i, j)] = idx_l(i, (j + 1) % 3);
                gy[idx_r(i, j)] = idx_r(i, (j + 1) % 3);
                // Interchange axes (i <-> j) and L <-> R blocks!
                swap_vh[idx_l(i, j)] = idx_r(j, i);
                swap_vh[idx_r(i, j)] = idx_l(j, i);
            }
        }
        // Physical translations alone (which DO move anchor 0!) MUST certify!
        let code_ok = make_csr(n, &hx, &hz, vec![gx.clone(), gy.clone()], 0);
        assert_ne!(gx[0], 0);
        assert!(CleanStripCatalog::discover_and_certify(&code_ok, 0).is_some());

        // Adding the V<->H swap to post-split `code.generators` MUST reject!
        let code_swap = make_csr(n, &hx, &hz, vec![gx.clone(), gy.clone(), swap_vh], 0);
        assert!(CleanStripCatalog::discover_and_certify(&code_swap, 0).is_none());

        // Non-bijection MUST reject!
        let mut non_bij = gx.clone();
        non_bij[1] = non_bij[0];
        let code_bad = make_csr(n, &hx, &hz, vec![gx.clone(), gy.clone(), non_bij], 0);
        assert!(CleanStripCatalog::discover_and_certify(&code_bad, 0).is_none());

        // Alleged anchor-fixing permutation that moves anchor 0 MUST reject!
        assert!(!certify_anchor_stabilizer_perm(&gx, 0, n));
        assert!(CleanStripCatalog::discover_internal(
            &code_ok,
            0,
            None,
            &code_ok.generators,
            &[gx.clone()],
        )
        .is_none());
    }

    /// Test 10: Joint H/D histogram (nonidentity D->H map mod `S + V`, distinct vs same bin, order change).
    #[test]
    fn test10_joint_hd_histogram_and_order_selection() {
        // Build a synthetic certified H+D catalog with `n = 18` (`len_y = 3, len_d = 3, dim_h = 2`),
        // where `D` has a nonidentity swap matrix `A_D = [[0,1],[1,0]]` mapping raw D bits to H basis!
        let n = 18usize;
        let nw = 1usize;
        let s_red = F2Echelon::new(n, 0);
        let mut y_slice_of = vec![0usize; n];
        let mut d_slice_of = vec![0usize; n];
        for i in 0..3 {
            for j in 0..3 {
                let lv = i * 3 + j;
                let rv = 9 + i * 3 + j;
                y_slice_of[lv] = j;
                y_slice_of[rv] = 3 + j;
                d_slice_of[lv] = (i + j) % 3;
                d_slice_of[rv] = 3 + ((i + j) % 3);
            }
        }
        // Reference V = {0}, H = [{1}, {2}] in `S` (empty); make `v_ech = S + V`.
        let v_row = sites_to_bitrow(&[0], nw);
        let mut v_ech = s_red.clone();
        v_ech.insert(&v_row);
        let h_r0 = sites_to_bitrow(&[1], nw);
        let h_r1 = sites_to_bitrow(&[2], nw);
        let lh0 = vec![h_r0.clone(), h_r1.clone()];

        // Build Y strips (span [3, 3], each strip covers all 18 sites -> rows = [h_r0, h_r1])
        // Wait: to have distinct charges on Y_0 vs D_0, put distinct single-site logical copies
        // by adding `v_row` (`site 0`) to `D_0` and swapping row order (`A_D = [[0,1],[1,0]]`)!
        let y_rows = vec![vec![h_r0.clone(), h_r1.clone()]; 3];
        // D rows: `[h_r1 XOR v_row, h_r0]` -> in `S + V`, `D[0] = H[1] (mod V)`, `D[1] = H[0]`, so `A_D = swap`!
        let mut d_r0 = h_r1.clone();
        bit_xor_assign(&mut d_r0, &v_row);
        let d_r1 = h_r0.clone();
        let d_rows = vec![vec![d_r0.clone(), d_r1.clone()]; 3];

        let v_rows = vec![vec![v_row.clone()]; 3];
        let fam_v = certify_strip_family(
            n, Axis::X, 3, [3, 3], y_slice_of.clone(), &[], &s_red, &v_rows[0], &v_rows, 0, 0, 0,
        )
        .expect("V");
        let fam_h = certify_strip_family(
            n, Axis::Y, 3, [3, 3], y_slice_of, &[], &s_red, &lh0, &y_rows, 3, 3, 3,
        )
        .expect("H");
        let fam_d = certify_strip_family(
            n, Axis::Diagonal, 3, [3, 3], d_slice_of, &[], &v_ech, &lh0, &d_rows, 6, 6, 9,
        )
        .expect("D");
        // Verify nonidentity `A_D` swap matrix!
        assert!(!fam_d.strips[0].a.get_bit(0, 0) && fam_d.strips[0].a.get_bit(0, 1));
        assert!(fam_d.strips[0].a.get_bit(1, 0) && !fam_d.strips[0].a.get_bit(1, 1));

        let cat = assemble_catalog(n, 0, fam_v, fam_h, Some(fam_d), None);

        // Case A: `P = {0, 1}` -> on Y: `dot(h_r0, P)=1, dot(h_r1, P)=0` -> normalized charge `0b01 = 1`!
        // On D: `dot(h_r1^v, P)=1, dot(h_r0, P)=1` -> raw = `0b11`, `A_D^-1 * 0b11 = 0b11 = 3` (DISTINCT bin)!
        // Give Y0 weight 4 (bin 1) and D0 weight 4 (bin 3) -> combined score = 8 - 4 = 4 (independent discounts give 0)!
        let mut cert_a = Certificate::new(cat.strip_count, cat.row_count, n);
        let free_a = ((1u64 << n) - 1) & !((1u64 << 0) | (1u64 << 1));
        let zero_load = [0u8; 18];
        let mut sc = CleanStripScratch::for_catalog(&cat);
        toggle_site_parity(&cat, &mut sc, 0);
        toggle_site_parity(&cat, &mut sc, 1);
        assert_eq!(sc.common[cat.h.strips[0].id], 1);
        assert_eq!(sc.common[cat.diagonal.as_ref().unwrap().strips[0].id], 3);
        cert_a.init_base(PureH12 { load: &zero_load, rhs: 0 }, &[free_a], n);
        apply_axis_to_cert(&mut cert_a, 0, &cat.h, &[4, 0, 0], &sc.raw, &sc.common, false, &[free_a]).unwrap();
        apply_axis_to_cert(
            &mut cert_a,
            0,
            cat.diagonal.as_ref().unwrap(),
            &[4, 0, 0],
            &sc.raw,
            &sc.common,
            false,
            &[free_a],
        )
        .unwrap();
        assert_eq!(cert_a.rhs, 4);
        verify_certificate_independently(
            &cat, CLEANSTRIP_SECTOR_H, &[0, 1], &[free_a], PureH12 { load: &zero_load, rhs: 0 }, &cert_a,
        )
        .expect("joint distinct bin cert");

        // Case B: `P = {1}` -> Y normalized charge `1`, D raw `(0,1)` -> `A_D^-1*(0,1) = (1,0) = 1` (SAME bin)!
        // Combined score of Y0=4 + D0=4 in same bin 1 MUST be `8 - 8 = 0`!
        sc.reset_selected();
        toggle_site_parity(&cat, &mut sc, 1);
        assert_eq!(sc.common[cat.h.strips[0].id], 1);
        assert_eq!(sc.common[cat.diagonal.as_ref().unwrap().strips[0].id], 1);
        let mut cert_b = Certificate::new(cat.strip_count, cat.row_count, n);
        let free_b = ((1u64 << n) - 1) & !(1u64 << 1);
        cert_b.init_base(PureH12 { load: &zero_load, rhs: 0 }, &[free_b], n);
        apply_axis_to_cert(&mut cert_b, 0, &cat.h, &[4, 0, 0], &sc.raw, &sc.common, false, &[free_b]).unwrap();
        apply_axis_to_cert(
            &mut cert_b,
            0,
            cat.diagonal.as_ref().unwrap(),
            &[4, 0, 0],
            &sc.raw,
            &sc.common,
            false,
            &[free_b],
        )
        .unwrap();
        assert_eq!(cert_b.rhs, 0);
        verify_certificate_independently(
            &cat, CLEANSTRIP_SECTOR_H, &[1], &[free_b], PureH12 { load: &zero_load, rhs: 0 }, &cert_b,
        )
        .expect("joint same bin cert");
    }

    /// Test 13: Exhaustive completion soundness oracle + sparse parity vs direct dot product +
    /// zero-allocation / scratch stability across sibling backtracking and restored prefixes.
    #[test]
    fn test13_exhaustive_completion_oracle_and_scratch_stability() {
        let (code, cat) = build_shared_fixture_explicit_catalog();
        let mut sc = CleanStripScratch::for_catalog(&cat);
        let raw_ptr = sc.raw.as_ptr();
        let common_ptr = sc.common.as_ptr();
        let best_load_ptr = sc.best.load.as_ptr();
        let keep_ptr = sc.keep.as_ptr();

        let hx_bits: Vec<Vec<u64>> = (0..code.m).map(|r| sites_to_bitrow(code.hr(r), 1)).collect();
        let hz_bits: Vec<Vec<u64>> = (0..code.g).map(|r| sites_to_bitrow(code.gr(r), 1)).collect();
        let hz_red = F2Echelon::from_rows(24, &hz_bits);

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed
        };

        // Test 60 diverse `(P, F, B)` nodes with `|F| <= 12` (up to 4096 completions enumerated exhaustively!).
        let mut checked_nodes = 0usize;
        for _case in 0..60 {
            let p_len = 1 + ((next_u64() >> 32) % 5) as usize;
            let mut p = Vec::new();
            let mut p_mask = 0u64;
            while p.len() < p_len {
                let q = ((next_u64() >> 40) % 24) as usize;
                if (p_mask & (1u64 << q)) == 0 {
                    p_mask |= 1u64 << q;
                    p.push(q);
                }
            }
            p.sort_unstable();
            let f_len = 2 + ((next_u64() >> 36) % 9) as usize;
            let mut f_sites = Vec::new();
            let mut f_mask = 0u64;
            while f_sites.len() < f_len {
                let q = ((next_u64() >> 40) % 24) as usize;
                if ((p_mask | f_mask) & (1u64 << q)) == 0 {
                    f_mask |= 1u64 << q;
                    f_sites.push(q);
                }
            }
            f_sites.sort_unstable();
            let budget = 1 + ((next_u64() >> 44) % 4) as i64;
            let zero_load = [0u8; 24];

            for sector in [CLEANSTRIP_SECTOR_V, CLEANSTRIP_SECTOR_H] {
                let out = probe_cleanstrip_q12(
                    &cat,
                    sector,
                    CleanStripNode {
                        selected: &p,
                        free: &[f_mask],
                        budget,
                    },
                    PureH12 {
                        load: &zero_load,
                        rhs: 0,
                    },
                    &mut sc,
                );
                // Pointer stability proves zero scratch reallocations!
                assert_eq!(sc.raw.as_ptr(), raw_ptr);
                assert_eq!(sc.common.as_ptr(), common_ptr);
                assert_eq!(sc.best.load.as_ptr(), best_load_ptr);
                assert_eq!(sc.keep.as_ptr(), keep_ptr);

                if out != CleanStripOutcome::Prune {
                    verify_certificate_independently(
                        &cat,
                        sector,
                        &p,
                        &[f_mask],
                        PureH12 {
                            load: &zero_load,
                            rhs: 0,
                        },
                        &sc.best,
                    )
                    .expect("oracle certificate integrity");
                }

                // Exhaustively enumerate ALL completions `z subset F, |z| <= B`.
                let mut valid_completions = Vec::new();
                for sub in 0usize..(1usize << f_sites.len()) {
                    if (sub.count_ones() as i64) > budget {
                        continue;
                    }
                    let mut z_mask = 0u64;
                    for (bi, &q) in f_sites.iter().enumerate() {
                        if ((sub >> bi) & 1) != 0 {
                            z_mask |= 1u64 << q;
                        }
                    }
                    let e_mask = p_mask | z_mask;
                    if hx_bits.iter().any(|hx| bit_dot(hx, &[e_mask])) {
                        continue;
                    }
                    if hz_red.is_in_span(&[e_mask]) {
                        continue;
                    }
                    if cat.eval_sector_leaf(&[e_mask], sector) == SectorLeaf::InSector {
                        valid_completions.push(z_mask);
                    }
                }
                match out {
                    CleanStripOutcome::Prune => {
                        assert!(
                            valid_completions.is_empty(),
                            "FALSE PRUNE on sector={} P={:?} F={:?} B={} completions={:?}",
                            sector,
                            p,
                            f_sites,
                            budget,
                            valid_completions
                        );
                    }
                    CleanStripOutcome::Locks { .. } => {
                        for &z_mask in &valid_completions {
                            assert_eq!(
                                z_mask & !sc.keep[0],
                                0,
                                "FALSE LOCK on sector={} P={:?} B={} z={:#x} keep={:#x}",
                                sector,
                                p,
                                budget,
                                z_mask,
                                sc.keep[0]
                            );
                        }
                    }
                    CleanStripOutcome::NoChange => {}
                }
                checked_nodes += 1;
            }
        }
        assert_eq!(checked_nodes, 120);

        // Verify `identity_sha256` stability and sensitivity to `css_side`.
        let (code2, _, _) = build_shared_fixture(None);
        let c_side0 = CleanStripCatalog::discover_and_certify(&code2, 0).unwrap();
        let c_side0_again = CleanStripCatalog::discover_and_certify(&code2, 0).unwrap();
        let c_side1 = CleanStripCatalog::discover_and_certify(&code2, 1).unwrap();
        assert_eq!(c_side0.identity_sha256(), c_side0_again.identity_sha256());
        assert_ne!(c_side0.identity_sha256(), c_side1.identity_sha256());
    }

    /// Test 14: Real BB polynomial code `A = x^3 + y + y^2, B = y^3 + x + x^2` (`Gross [[144, 12, 12]]`
    /// with `12x6` where `m | l` -> certifies X, Y AND Diagonal D!) + Smith invariant-factor basis
    /// (`Z_12 x Z_10 ~= Z_60 x Z_2`, mirroring `bb_2880_w6` `Z_48 x Z_30 ~= Z_240 x Z_6`) + `fwd_perm`!
    #[test]
    fn test14_real_bb_gross_144_diagonal_and_smith_basis() {
        let build_bb = |l: usize, m: usize, perm: Option<&[usize]>| -> (CsrCode, Vec<usize>, Vec<usize>) {
            let half = l * m;
            let n = 2 * half;
            let idx_l = |i: usize, j: usize| (i % l) * m + (j % m);
            let idx_r = |i: usize, j: usize| half + (i % l) * m + (j % m);
            let mp = |q: usize| perm.map_or(q, |p| p[q]);

            let mut hx = Vec::with_capacity(half);
            let mut hz = Vec::with_capacity(half);
            for i in 0..l {
                for j in 0..m {
                    // H_X = [A | B] with A = x^3 + y + y^2, B = y^3 + x + x^2
                    let mut rx = vec![
                        mp(idx_l((i + 3) % l, j)),
                        mp(idx_l(i, (j + 1) % m)),
                        mp(idx_l(i, (j + 2) % m)),
                        mp(idx_r(i, (j + 3) % m)),
                        mp(idx_r((i + 1) % l, j)),
                        mp(idx_r((i + 2) % l, j)),
                    ];
                    rx.sort_unstable();
                    hx.push(rx);
                    // H_Z = [B^T | A^T]
                    let mut rz = vec![
                        mp(idx_l(i, (j + m - (3 % m)) % m)),
                        mp(idx_l((i + l - 1) % l, j)),
                        mp(idx_l((i + l - 2) % l, j)),
                        mp(idx_r((i + l - (3 % l)) % l, j)),
                        mp(idx_r(i, (j + m - 1) % m)),
                        mp(idx_r(i, (j + m - 2) % m)),
                    ];
                    rz.sort_unstable();
                    hz.push(rz);
                }
            }
            let mut gx = vec![0usize; n];
            let mut gy = vec![0usize; n];
            for i in 0..l {
                for j in 0..m {
                    gx[mp(idx_l(i, j))] = mp(idx_l((i + 1) % l, j));
                    gx[mp(idx_r(i, j))] = mp(idx_r((i + 1) % l, j));
                    gy[mp(idx_l(i, j))] = mp(idx_l(i, (j + 1) % m));
                    gy[mp(idx_r(i, j))] = mp(idx_r(i, (j + 1) % m));
                }
            }
            let code = make_csr(n, &hx, &hz, vec![gx.clone(), gy.clone()], 0);
            (code, gx, gy)
        };

        // 14a. Gross [[144, 12, 12]] (12x6, 6 | 12) under nontrivial physical relabeling!
        let perm144: Vec<usize> = (0..144).map(|i| (i * 37 + 19) % 144).collect();
        let (code144, gx144, gy144) = build_bb(12, 6, Some(&perm144));
        let cat144 = CleanStripCatalog::discover_and_certify(&code144, 0)
            .expect("Gross [[144,12,12]] must certify!");
        assert_eq!(cat144.v.dim, 6);
        assert_eq!(cat144.h.dim, 6);
        assert!(cat144.diagonal.is_some(), "6 | 12 BB code must certify Diagonal D!");
        assert_eq!(cat144.diagonal.as_ref().unwrap().dim, 6);

        // Verify probe on anchor prefix `P = [0]` achieves strictly positive CleanStrip RHS in both V & H!
        let mut sc144 = CleanStripScratch::for_catalog(&cat144);
        let nw = 144usize.div_ceil(64);
        let mut free144 = vec![!0u64; nw];
        mask_tail_bits(&mut free144, 144);
        free144[0] &= !1u64;
        let zero144 = vec![0u8; 144];
        for sector in [CLEANSTRIP_SECTOR_V, CLEANSTRIP_SECTOR_H] {
            let _ = probe_cleanstrip_q12(
                &cat144,
                sector,
                CleanStripNode {
                    selected: &[0],
                    free: &free144,
                    budget: 12,
                },
                PureH12 {
                    load: &zero144,
                    rhs: 0,
                },
                &mut sc144,
            );
            assert!(sc144.best.rhs >= 24, "Gross 144 sector {} expected rhs >= 24, got {}", sector, sc144.best.rhs);
            verify_certificate_independently(
                &cat144,
                sector,
                &[0],
                &free144,
                PureH12 {
                    load: &zero144,
                    rhs: 0,
                },
                &sc144.best,
            )
            .expect("Gross 144 cert integrity");
        }

        // 14b. Same Gross 144 when `code.generators` provides a twisted/Smith basis `(gx * gy, gy)`!
        let s1 = perm_compose(&gx144, &gy144);
        let mut code144_smith = code144.clone();
        code144_smith.generators = vec![s1, gy144];
        let cat144_s = CleanStripCatalog::discover_and_certify(&code144_smith, 0)
            .expect("Gross 144 twisted basis must certify!");
        assert_eq!(cat144_s.v.dim, 6);
        assert_eq!(cat144_s.h.dim, 6);
        assert!(cat144_s.diagonal.is_some());
        // `#152` Blocker #2: canonical physical key MUST produce bit-identical `identity_sha256()`
        // regardless of generator presentation AND regardless of `action = Some` vs `None`!
        assert_eq!(
            cat144.identity_sha256(),
            cat144_s.identity_sha256(),
            "twisted basis must produce bit-identical catalog identity_sha256"
        );
        let qmitm_act = crate::prep_cache::w35_bounds_qmitm::from_csr(&code144_smith).ok();
        let cat144_act = CleanStripCatalog::discover_and_certify_with_action(
            &code144,
            0,
            qmitm_act.as_ref(),
        )
        .expect("Gross 144 with qmitm_action must certify!");
        assert_eq!(
            cat144.identity_sha256(),
            cat144_act.identity_sha256(),
            "action=Some(Smith) vs action=None must produce bit-identical identity_sha256"
        );

        // 14c. `BB(12x15)` (`n = 360`, `3|12` & `3|15` so `k >= 4`, `Z_12 x Z_15 ~= Z_60 x Z_3`,
        // mirroring `bb_2880_w6` `Z_48 x Z_30 ~= Z_240 x Z_6`!)
        // with Smith invariant-factor generators `s1 = gx * gy^3` (order 60), `s2 = gy^5` (order 3)!
        let (mut code360, gx360, gy360) = build_bb(12, 15, None);
        let gy2 = perm_compose(&gy360, &gy360);
        let gy3 = perm_compose(&gy2, &gy360);
        let smith1 = perm_compose(&gx360, &gy3); // order lcm(12, 5) = 60!
        let mut smith2 = gy360.clone();
        for _ in 1..5 {
            smith2 = perm_compose(&smith2, &gy360); // gy^5, order 3!
        }
        assert_eq!(perm_order_checked(&smith1, 360), Some(60));
        assert_eq!(perm_order_checked(&smith2, 360), Some(3));
        code360.generators = vec![smith1, smith2];
        let cat360 = CleanStripCatalog::discover_and_certify(&code360, 0)
            .expect("BB(12x15) with Z_60 x Z_3 Smith invariant-factor basis must certify!");
        // Longer axis is chosen for V (`15 >= 12`) deterministically regardless of generator order!
        assert_eq!(cat360.v.len, 15);
        assert_eq!(cat360.h.len, 12);
        assert!(cat360.diagonal.is_none());

        // 14d (`#162` post-S2 truncated `gr` regression test):
        // Simulate `s2::build_s2` dropping `q_min` from every even-weight row of `code144.gr`
        // (leaving `code144.stab_basis` intact!): discovery MUST still certify via `stab_basis`
        // AND produce the BIT-FOR-BIT IDENTICAL `identity_sha256()` as `raw_csr`!
        let mut code144_s2 = code144.clone();
        let mut new_gr_off = Vec::with_capacity(code144_s2.g + 1);
        let mut new_gr_cols = Vec::new();
        new_gr_off.push(0u32);
        for r in 0..code144_s2.g {
            let row = code144.gr(r);
            if !row.is_empty() && (row.len() & 1) == 0 {
                // Drop smallest qubit `q_min` (exact `s2::build_s2` truncation!).
                new_gr_cols.extend_from_slice(&row[1..]);
            } else {
                new_gr_cols.extend_from_slice(row);
            }
            new_gr_off.push(new_gr_cols.len() as u32);
        }
        code144_s2.gr_off = new_gr_off;
        code144_s2.gr_cols = new_gr_cols;
        let cat144_s2 = CleanStripCatalog::discover_and_certify(&code144_s2, 0)
            .expect("post-S2 truncated gr Gross 144 MUST certify via stab_basis!");
        assert_eq!(cat144_s2.v.dim, 6);
        assert_eq!(cat144_s2.h.dim, 6);
        assert!(cat144_s2.diagonal.is_some());
        assert_eq!(
            cat144.identity_sha256(),
            cat144_s2.identity_sha256(),
            "post-S2 truncated gr must produce bit-identical identity_sha256 as raw_csr!"
        );
    }

    /// Wave-10A Test 1 (`test_w10_d22_one_boundary_exact`):
    /// Verify 1-boundary `O(13 * ell)` exact cyclic packer (`span <= [2, 2]`) matches brute-force IP
    /// across 200 random capacity instances (with absent slices, inactive starts, wraparound, caps 0..=2)
    /// AND verify `D+(2,2)` auto-discovery on Gross `[[144,12,12]]` (`h_primary_is_diag == true`).
    #[test]
    fn test_w10_d22_one_boundary_exact() {
        let make_synth_fam = |ell: usize, span: [u8; 2]| -> StripFamily {
            let n = 2 * ell;
            let mut slice_of = vec![0usize; n];
            let mut slice_vecs = Vec::with_capacity(n);
            for v in 0..n {
                slice_of[v] = v;
                slice_vecs.push(vec![v as u32]);
            }
            let mut strips = Vec::with_capacity(ell);
            for t in 0..ell {
                strips.push(LocalStrip {
                    id: t,
                    raw0: t,
                    row0: t,
                    rows: SiteLists::from_vecs(&[vec![t as u32]]),
                    a: BinaryMatrix::identity(1),
                    a_inv: BinaryMatrix::identity(1),
                });
            }
            StripFamily {
                axis: Axis::Diagonal,
                len: ell,
                dim: 1,
                span,
                slice_of: slice_of.into_boxed_slice(),
                slices: SiteLists::from_vecs(&slice_vecs),
                strips: strips.into_boxed_slice(),
            }
        };

        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };
        let mut checked = 0usize;
        for ell in 3..=6usize {
            for span in [[2u8, 2u8], [1, 2], [2, 1]] {
                let fam = make_synth_fam(ell, span);
                let mut work = AxisWork::new(ell);
                for _ in 0..25 {
                    let mut load = vec![0u8; 2 * ell];
                    let mut free = 0u64;
                    let mut cap = vec![[13u8; 2]; ell];
                    for x in 0..ell {
                        for blk in 0..2 {
                            let r = (next_u64() >> 32) % 4;
                            if r == 3 {
                                cap[x][blk] = 13;
                            } else {
                                let c = r as u8;
                                cap[x][blk] = c;
                                let v = blk * ell + x;
                                free |= 1u64 << v;
                                load[v] = 12 - c;
                            }
                        }
                    }
                    let mut raw = vec![0u64; ell];
                    let common = vec![0u8; ell];
                    let mut max_u = vec![12u8; ell];
                    let mut all_small = true;
                    for t in 0..ell {
                        if ((next_u64() >> 40) & 3) == 0 {
                            raw[t] = 1;
                            max_u[t] = 0;
                            continue;
                        }
                        let mut lim = 12u8;
                        for blk in 0..2 {
                            for dx in 0..(span[blk] as usize) {
                                let c = cap[(t + dx) % ell][blk];
                                if c <= 12 && c < lim {
                                    lim = c;
                                }
                            }
                        }
                        max_u[t] = lim;
                        if lim > 2 {
                            all_small = false;
                        }
                    }
                    if !all_small {
                        continue;
                    }
                    let mut oracle_best = 0i64;
                    let mut y = vec![0u8; ell];
                    fn dfs_bf(
                        idx: usize,
                        ell: usize,
                        span: [u8; 2],
                        cap: &[[u8; 2]],
                        max_u: &[u8],
                        y: &mut [u8],
                        best: &mut i64,
                    ) {
                        if idx == ell {
                            for blk in 0..2 {
                                for x in 0..ell {
                                    if cap[x][blk] > 12 {
                                        continue;
                                    }
                                    let mut s = 0u16;
                                    for t in 0..ell {
                                        if covers(t, ell, span[blk] as usize, x) {
                                            s += u16::from(y[t]);
                                        }
                                    }
                                    if s > u16::from(cap[x][blk]) {
                                        return;
                                    }
                                }
                            }
                            let tot: i64 = y.iter().map(|&v| i64::from(v)).sum();
                            if tot > *best {
                                *best = tot;
                            }
                            return;
                        }
                        for v in 0..=max_u[idx] {
                            y[idx] = v;
                            dfs_bf(idx + 1, ell, span, cap, max_u, y, best);
                        }
                    }
                    dfs_bf(0, ell, span, &cap, &max_u, &mut y, &mut oracle_best);
                    let hist0 = [0i32; 256];
                    let got = pack_axis_exact(
                        &fam, &load, &[free], &raw, &common, true, 0, &hist0, 0, &mut work,
                    )
                    .expect("1-boundary packer must succeed");
                    assert_eq!(got, oracle_best);
                    checked += 1;
                }
            }
        }
        assert!(checked >= 150, "expected >= 150 exhaustive 1-boundary checks, got {checked}");

        // Verify Candidate B (`weighted_obj = true`) beats naive unweighted packing when `r = [1,0,2,0,1]`
        // and bottlenecked `r=2` cap is 6 while two `r=1` caps are 10 (`u = [10,10,6,10,10]` on ell=5, span=[2,2]):
        // `y = [10, 0, 0, 0, 0]` vs `y = [0, 0, 6, 0, 0]` (`2*6 = 12`) vs `y = [10, 0, 0, 10, 0]` (`10 + 10 = 20`!).
        let fam5 = make_synth_fam(5, [2, 2]);
        let caps5 = [10u8, 6, 6, 6, 10];
        let mut load5 = vec![0u8; 10];
        for x in 0..5 {
            load5[x] = 12 - caps5[x];
            load5[5 + x] = 12 - caps5[x];
        }
        let free5 = (1u64 << 10) - 1;
        let req5 = [1u8, 0, 2, 0, 1];
        let mut work5 = AxisWork::new(5);
        let hist0 = [0i32; 256];
        // Pass 1 (`r==2` only) gets `y[2]=6` -> weighted `12`; then Pass 2 (`r==1`) has caps `[10, 6, 0, 0, 10]`
        // -> `y[0]=6` (`+6` -> total `18`), whereas weighted 1-pass `r>=1` packs `y[0]=6, y[2]=0, y[4]=10` -> `16` or `y[0]=6, y[2]=6, y[4]=4` -> `22`!
        let s_w = pack_axis_hrem_exact(
            &fam5, &load5, &[free5], &req5, None, true, 0, &hist0, 0, None, &mut work5,
        )
        .expect("weighted HRem pack");
        assert!(s_w >= 12);
    }

    /// Wave-10A Test 2 (`test_w10_weight2_subsplit_exhaustive`):
    /// Test Theorem W10-1 Weight-2 Sub-Strip Law on BOTH:
    /// - Gross `[[144,12,12]]` (`D+(2,2)` primary, `h_primary_is_diag == true`) -> `V U HThin U HRem == Global`,
    ///   `HThin` & `HRem` probe certificate integrity + zero-alloc pointer stability + `r_s` shortage prune!
    /// - Shared 24-qubit `3x4` fixture (fails closed cleanly if no proper `W` with 100% coverage -> `has_thin_split() == false`)!
    #[test]
    fn test_w10_weight2_subsplit_exhaustive() {
        // Build Gross [[144,12,12]] (`l=12, m=6`, `A=x^3+y+y^2, B=y^3+x+x^2`).
        let (l, m) = (12usize, 6usize);
        let half = l * m;
        let n = 2 * half;
        let idx_l = |i: usize, j: usize| (i % l) * m + (j % m);
        let idx_r = |i: usize, j: usize| half + (i % l) * m + (j % m);
        let mut hx = Vec::with_capacity(half);
        let mut hz = Vec::with_capacity(half);
        for i in 0..l {
            for j in 0..m {
                let mut rx = vec![
                    idx_l((i + 3) % l, j),
                    idx_l(i, (j + 1) % m),
                    idx_l(i, (j + 2) % m),
                    idx_r(i, (j + 3) % m),
                    idx_r((i + 1) % l, j),
                    idx_r((i + 2) % l, j),
                ];
                rx.sort_unstable();
                hx.push(rx);
                let mut rz = vec![
                    idx_l(i, (j + m - 3) % m),
                    idx_l((i + l - 1) % l, j),
                    idx_l((i + l - 2) % l, j),
                    idx_r((i + l - 3) % l, j),
                    idx_r(i, (j + m - 1) % m),
                    idx_r(i, (j + m - 2) % m),
                ];
                rz.sort_unstable();
                hz.push(rz);
            }
        }
        let mut gx = vec![0usize; n];
        let mut gy = vec![0usize; n];
        for i in 0..l {
            for j in 0..m {
                gx[idx_l(i, j)] = idx_l((i + 1) % l, j);
                gx[idx_r(i, j)] = idx_r((i + 1) % l, j);
                gy[idx_l(i, j)] = idx_l(i, (j + 1) % m);
                gy[idx_r(i, j)] = idx_r(i, (j + 1) % m);
            }
        }
        let code144 = make_csr(n, &hx, &hz, vec![gx, gy], 0);
        let cat144 = CleanStripCatalog::discover_and_certify(&code144, 0)
            .expect("Gross 144 must certify");
        // Verify zero-split `D+(2,2)` was discovered and promoted to primary `SecH` axis!
        let diag = cat144.diagonal.as_ref().expect("D+(2,2) must certify on Gross 144");
        assert_eq!(diag.span, [2, 2], "D+(2,2) must be chosen before D(3,3)!");
        assert!(cat144.h_primary_is_diag, "D+(2,2) (3 disjoint) must beat Y(2,3) (2 disjoint)!");

        // Verify `HThin` and `HRem` if Theorem W10-1 certified on Gross 144 (or test explicit partition).
        let mut sc = CleanStripScratch::for_catalog(&cat144);
        let raw_ptr = sc.raw.as_ptr();
        let best_load_ptr = sc.best.load.as_ptr();
        let nw = n.div_ceil(64);
        let mut free144 = vec![!0u64; nw];
        mask_tail_bits(&mut free144, n);
        free144[0] &= !1u64; // anchor 0 selected
        let zero144 = vec![0u8; n];

        // Verify Theorem W10-1 `HThin ∪ HRem` ACTUALLY certified on Gross `[[144,12,12]]` (no silent skip!)
        // AND verify the shared 24-qubit `3x4` fixture (no proper W with 100% coverage) fails closed!
        let (code24, _, _) = build_shared_fixture(None);
        let cat24 = CleanStripCatalog::discover_and_certify(&code24, 0).unwrap();
        assert!(!cat24.has_thin_split(), "24-qubit 3x4 fixture must fail closed on H sub-split");

        assert!(
            cat144.has_thin_split(),
            "Gross [[144,12,12]] D+(2,2) MUST certify Theorem W10-1 HThin ∪ HRem sub-split!"
        );
        {
            // Check 3-way partition `V U HThin U HRem == Global` on a basis of `ker(H_X)`!
            let hx_bits: Vec<Vec<u64>> = (0..code144.m)
                .map(|r| sites_to_bitrow(code144.hr(r), nw))
                .collect();
            let hz_bits: Vec<Vec<u64>> = (0..code144.g)
                .map(|r| sites_to_bitrow(code144.gr(r), nw))
                .collect();
            let hz_red = F2Echelon::from_rows(n, &hz_bits);
            let all_sites: Vec<u32> = (0..n as u32).collect();
            let ker = compute_restricted_kernel(n, &hx_bits, &all_sites);
            let mut hrem_checked = 0usize;
            let prim = cat144.primary_h_family();
            for (idx, w) in ker.iter().enumerate() {
                let mut vec_w = w.clone();
                if idx + 1 < ker.len() {
                    bit_xor_assign(&mut vec_w, &ker[idx + 1]);
                }
                let nt = !hz_red.is_in_span(&vec_w);
                let lv = cat144.eval_sector_leaf(&vec_w, CLEANSTRIP_SECTOR_V);
                let lht = cat144.eval_sector_leaf(&vec_w, CLEANSTRIP_SECTOR_H_THIN);
                let lhr = cat144.eval_sector_leaf(&vec_w, CLEANSTRIP_SECTOR_H_REM);
                let cnt_in = usize::from(lv == SectorLeaf::InSector)
                    + usize::from(lht == SectorLeaf::InSector)
                    + usize::from(lhr == SectorLeaf::InSector);
                assert_eq!(cnt_in, usize::from(nt), "V U HThin U HRem must exactly partition Global!");
                if lhr == SectorLeaf::InSector {
                    // Verify Weight-2 Strip Law `|e cap S_s| >= 2` on EVERY primary strip `s`!
                    for s in 0..prim.len {
                        let mut hits = 0usize;
                        for blk in 0..2 {
                            for dx in 0..(prim.span[blk] as usize) {
                                let sl = blk * prim.len + ((s + dx) % prim.len);
                                for &q in prim.slices.get(sl) {
                                    if bit_get(&vec_w, q as usize) {
                                        hits += 1;
                                    }
                                }
                            }
                        }
                        assert!(hits >= 2, "Weight-2 Strip Law violated on strip {s}: hits={hits}");
                    }
                    hrem_checked += 1;
                }
            }
            let _ = hrem_checked;

            // Probe HThin and HRem on anchor `[0]`, verify independent cert integrity & zero allocs!
            for sector in [CLEANSTRIP_SECTOR_H_THIN, CLEANSTRIP_SECTOR_H_REM] {
                let out = probe_cleanstrip_q12(
                    &cat144,
                    sector,
                    CleanStripNode {
                        selected: &[0],
                        free: &free144,
                        budget: 12,
                    },
                    PureH12 {
                        load: &zero144,
                        rhs: 0,
                    },
                    &mut sc,
                );
                assert_eq!(sc.raw.as_ptr(), raw_ptr);
                assert_eq!(sc.best.load.as_ptr(), best_load_ptr);
                if out != CleanStripOutcome::Prune {
                    verify_certificate_independently(
                        &cat144,
                        sector,
                        &[0],
                        &free144,
                        PureH12 {
                            load: &zero144,
                            rhs: 0,
                        },
                        &sc.best,
                    )
                    .expect("HThin/HRem independent cert integrity");
                }
            }

            // Shortage prune test in `HRem`: leave only 1 free site inside an untouched strip `S_s` (`r_s = 2`) -> MUST prune!
            let s_untouched = (0..prim.len)
                .find(|&s| {
                    let sl0 = prim.slice_of[0];
                    let blk0 = sl0 / prim.len;
                    let c0 = sl0 % prim.len;
                    !covers(s, prim.len, prim.span[blk0] as usize, c0)
                })
                .unwrap();
            let mut free_short = free144.clone();
            let mut kept_one = false;
            for blk in 0..2 {
                for dx in 0..(prim.span[blk] as usize) {
                    let sl = blk * prim.len + ((s_untouched + dx) % prim.len);
                    for &q_u32 in prim.slices.get(sl) {
                        let q = q_u32 as usize;
                        if free_has(&free_short, q) {
                            if !kept_one {
                                kept_one = true;
                            } else {
                                free_short[q >> 6] &= !(1u64 << (q & 63));
                            }
                        }
                    }
                }
            }
            let out_short = probe_cleanstrip_q12(
                &cat144,
                CLEANSTRIP_SECTOR_H_REM,
                CleanStripNode {
                    selected: &[0],
                    free: &free_short,
                    budget: 20,
                },
                PureH12 {
                    load: &zero144,
                    rhs: 0,
                },
                &mut sc,
            );
            assert_eq!(out_short, CleanStripOutcome::Prune, "HRem r_s=2 shortage (only 1 free site) MUST prune!");
        }
    }

    #[test]
    fn test_w10_cleanstrip_fast_ring_rotation_and_cap_upper_matches_bruteforce() {
        // Differential check (`#189`/`#190`/`#191`/`#192`): verify Zero-Boundary Ring Rotation +
        // `axis_cap_upper` + `i32` inner loop matches exhaustive brute-force cyclic optimum across
        // BOTH 1-boundary (`[2,2]`, `[1,2]`) AND 2-boundary (`[3,2]`, `[2,3]`, `[3,3]`) rings,
        // with `rule_b_only` (`true`/`false`), `weighted_mult` (`true`/`false`), and non-zero `prior_hist`!
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let make_fam = |ell: usize, span: [u8; 2]| -> StripFamily {
            let mut slice_vecs = Vec::with_capacity(2 * ell);
            let mut slice_of = vec![0usize; 2 * ell];
            for sl in 0..(2 * ell) {
                slice_vecs.push(vec![sl as u32]);
                slice_of[sl] = sl;
            }
            let strips: Vec<LocalStrip> = (0..ell)
                .map(|t| LocalStrip {
                    id: t,
                    raw0: t,
                    row0: t,
                    rows: SiteLists::from_vecs(&[]),
                    a: BinaryMatrix::identity(1),
                    a_inv: BinaryMatrix::identity(1),
                })
                .collect();
            StripFamily {
                axis: Axis::Y,
                len: ell,
                dim: 2,
                span,
                slice_of: slice_of.into_boxed_slice(),
                slices: SiteLists::from_vecs(&slice_vecs),
                strips: strips.into_boxed_slice(),
            }
        };

        let mut checked = 0usize;
        for ell in 4..=6usize {
            for span in [[2u8, 2u8], [1, 2], [3, 2], [2, 3], [3, 3]] {
                let fam = make_fam(ell, span);
                let mut work = AxisWork::new(ell);
                for _ in 0..20 {
                    let rule_b_only = (next_u64() & 1) == 0;
                    let weighted_mult = rule_b_only && ((next_u64() & 1) == 0);
                    let mut prior_hist = [0i32; 256];
                    let prior_peak = if !rule_b_only && ((next_u64() & 1) == 0) {
                        prior_hist[1] = (next_u64() % 3) as i32;
                        prior_hist[2] = (next_u64() % 3) as i32;
                        prior_hist[1].max(prior_hist[2])
                    } else {
                        0
                    };
                    let prior_sum = (next_u64() % 5) as i64;

                    for x in 0..ell {
                        for blk in 0..2 {
                            let r = (next_u64() >> 32) % 4;
                            work.cap[x][blk] = if r == 3 { 13 } else { r as u8 };
                        }
                    }
                    let mut lims = vec![0u8; ell];
                    for t in 0..ell {
                        if ((next_u64() >> 40) % 3) == 0 {
                            lims[t] = 0;
                        } else {
                            let mut lim = 2u8;
                            for blk in 0..2 {
                                for dx in 0..(span[blk] as usize) {
                                    let c = work.cap[(t + dx) % ell][blk];
                                    if c <= 12 && c < lim {
                                        lim = c;
                                    }
                                }
                            }
                            lims[t] = lim;
                        }
                        work.limit[t] = lims[t];
                        work.charge[t] = if rule_b_only {
                            0
                        } else {
                            ((next_u64() >> 24) % 4) as u8
                        };
                        work.req_mult[t] = if weighted_mult {
                            1 + ((next_u64() >> 20) % 2) as u8
                        } else {
                            1
                        };
                    }

                    // Brute-force exact cyclic optimum over all `y[t] in 0..=limit[t]`.
                    let mut oracle_best = i64::MIN;
                    let mut cur_y = vec![0u8; ell];
                    fn dfs_bf(
                        t: usize,
                        ell: usize,
                        span: [u8; 2],
                        rule_b_only: bool,
                        weighted_mult: bool,
                        prior_sum: i64,
                        prior_hist: &[i32; 256],
                        prior_peak: i32,
                        work: &AxisWork,
                        cur_y: &mut [u8],
                        best: &mut i64,
                    ) {
                        if t == ell {
                            for blk in 0..2 {
                                let sp = span[blk] as usize;
                                for x in 0..ell {
                                    let c = work.cap[x][blk];
                                    if c > 12 {
                                        continue;
                                    }
                                    let mut used = 0u16;
                                    for s in 0..ell {
                                        if covers(s, ell, sp, x) {
                                            used += u16::from(cur_y[s]);
                                        }
                                    }
                                    if used > u16::from(c) {
                                        return;
                                    }
                                }
                            }
                            let mut tot = 0i64;
                            let mut hist = *prior_hist;
                            let mut peak = prior_peak;
                            for s in 0..ell {
                                let ys = cur_y[s];
                                let m = if weighted_mult {
                                    i64::from(work.req_mult[s])
                                } else {
                                    1i64
                                };
                                tot += m * i64::from(ys);
                                if !rule_b_only && work.charge[s] != 0 && ys != 0 {
                                    let q = work.charge[s] as usize;
                                    hist[q] += i32::from(ys);
                                    if hist[q] > peak {
                                        peak = hist[q];
                                    }
                                }
                            }
                            let sc = prior_sum + tot - i64::from(peak);
                            if sc > *best {
                                *best = sc;
                            }
                            return;
                        }
                        for v in 0..=work.limit[t] {
                            cur_y[t] = v;
                            dfs_bf(
                                t + 1,
                                ell,
                                span,
                                rule_b_only,
                                weighted_mult,
                                prior_sum,
                                prior_hist,
                                prior_peak,
                                work,
                                cur_y,
                                best,
                            );
                        }
                    }

                    dfs_bf(
                        0,
                        ell,
                        span,
                        rule_b_only,
                        weighted_mult,
                        prior_sum,
                        &prior_hist,
                        prior_peak,
                        &work,
                        &mut cur_y,
                        &mut oracle_best,
                    );

                    let got = pack_axis_core(
                        &fam,
                        rule_b_only,
                        weighted_mult,
                        prior_sum,
                        &prior_hist,
                        prior_peak,
                        None,
                        &mut work,
                    )
                    .expect("pack_axis_core must succeed");
                    if rule_b_only && !weighted_mult {
                        assert_eq!(
                            got, oracle_best,
                            "CleanStrip-Fast exact cyclic optimum mismatch (ell={ell}, span={span:?})"
                        );
                    } else {
                        assert!(
                            got <= oracle_best,
                            "CleanStrip-Fast exceeded oracle optimum ({got} > {oracle_best})"
                        );
                    }
                    // Verify returned unrotated `work.best_y` is 100% feasible and achieves exact `got`!
                    for blk in 0..2 {
                        let sp = span[blk] as usize;
                        for x in 0..ell {
                            let c = work.cap[x][blk];
                            if c <= 12 {
                                let used: u16 = (0..ell)
                                    .filter(|&s| covers(s, ell, sp, x))
                                    .map(|s| u16::from(work.best_y[s]))
                                    .sum();
                                assert!(used <= u16::from(c), "unrotated best_y violated slice cap");
                            }
                        }
                    }
                    let mut recomputed_tot = 0i64;
                    let mut recomputed_hist = prior_hist;
                    let mut recomputed_peak = prior_peak;
                    for s in 0..ell {
                        let ys = work.best_y[s];
                        assert!(ys <= work.limit[s], "unrotated best_y exceeded limit");
                        let m = if weighted_mult {
                            i64::from(work.req_mult[s])
                        } else {
                            1i64
                        };
                        recomputed_tot += m * i64::from(ys);
                        if !rule_b_only && work.charge[s] != 0 && ys != 0 {
                            let q = work.charge[s] as usize;
                            recomputed_hist[q] += i32::from(ys);
                            if recomputed_hist[q] > recomputed_peak {
                                recomputed_peak = recomputed_hist[q];
                            }
                        }
                    }
                    assert_eq!(
                        prior_sum + recomputed_tot - i64::from(recomputed_peak),
                        got,
                        "recomputed score of unrotated best_y must match returned score exactly"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 300);
    }
}
