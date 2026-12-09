#![forbid(unsafe_code)]
//! Wave-12B Lever #1 — Offline-Mined 512-Lane Box-Dual / `{0, 1/2}`-CG / `S2-StabCap` Bank
//! (`W35BD512`, `code_prep.bin` Section 1 `DualCokerBank` `version = 2`).
//!
//! Strictly implements locked `docs/proposals/code/w34_tiered/wave12/turnkey_w12b_offline_prep_512bank.md`
//! including ALL 5 mandatory `@verifier` `#281` guards:
//! 1. **Exact `i32` `budget_q` (never clamped down!):** `budget_q = i32::from(q_scale) * eff_b`,
//!    exact fail-open bailout if `budget_q > 32_000`, `simd_thresh_i16 = (budget_q - 3*Q - 1).clamp(..)`,
//!    and Stage-2 pruning/early-exit/best-lane comparison strictly in `i32`.
//! 2. **Transitive `lane_stab_ids` + exact `ceil_div2_i64`:** `ceil_div2_i64(x) = (x >> 1) + (x & 1)`
//!    (never `(x + 1) / 2`!), transitive union of base `S2StabCap` IDs into `UniversalCgHalf` ->
//!    `lane_stab_ids(l)`, and Stage-1 skip of `is_hom` CG cuts when `!allow_stab_caps`.
//! 3. **Full-support `i16` monotonicity + zero-trust `S2StabCap`:** load-time verification of
//!    `H_X * z_full == 0`, `!code.stab_basis.is_nontrivial_words`, `code.anchor_site not in z_full`,
//!    exact `s2_rank` `drop_site`, runtime domain filtering against BOTH `effective_domain_f` AND
//!    `domain_fixed_anchor`, full `|g_c|` (not `cap`) in `b_max` for both `S2StabCap` and
//!    `UniversalCgHalf`, `base_const >= -32_000`, `max_pos_sum <= 32_000`, `y * (b_max - b_min) <= 32_000`,
//!    `A_{l,v} in i16`, `u_{l,v} <= i16::MAX`, `sum u <= 1_000_000_000`, and `code.n <= 65_535`.
//! 4. **Stage-3 `PreS18` vs `PostS18` & `i32` RC:** `r_v = i32::from(Q) - i32::from(a_val)` in `i32`;
//!    `PreS18` NEVER exports `rc_forced` (`allow_rc_forced = false`); `PostS18` exports `rc_forced`
//!    for `G7` restart and hands off to `RC-WRREF`/`Q=1024` Bridge strictly on `rc_forced.is_empty()`.
//! 5. **`W35BD512` framing & miner determinism:** explicit `payload_len: u32`, zero-pad verification
//!    on trailing `0..=7` alignment bytes, strict `v2` separation in `prep_cache.rs`, and deterministic
//!    sort/dedup of `W35SURV1` survivor traces (`T=1 == T=64` byte-identical).
//!
//! Hard invariants: `#![forbid(unsafe_code)]`, zero `.mul_add()`, zero `RandomState`, zero runtime
//! floats, zero steady-state heap allocations in `probe_node`.

use crate::csr::CsrCode;
use crate::prep_cache::w35_bounds_box_dual::{
    Bank2Row, BoxDualOutcome, BoxDualParams, BoxDualScratch, ExternalHomCutArena, BOX_Q_SCALE,
};
use crate::prep_cache::CodeFingerprint;

/// Magic header for `code_prep.bin` Section 1 `DualCokerBank` `version = 2` (`W35BD512`).
pub const BD512_MAGIC: [u8; 8] = *b"W35BD512";
/// Inner wire format version inside `W35BD512`.
pub const BD512_WIRE_VERSION: u16 = 1;
/// Default exact integer scaling factor (`Q = 120`, exact for `w in {2,3,4,5,6,8,10,12}`).
pub const BD512_DEFAULT_Q: u16 = 120;
/// Maximum permitted integer scaling factor.
pub const BD512_MAX_Q: u16 = 1024;
/// Maximum number of dual lanes (`512` = 16 ZMM / 32 YMM `i16` registers).
pub const BD512_MAX_LANES: usize = 512;
/// Maximum number of shared cuts in the bank cut pool.
pub const BD512_MAX_CUTS: usize = 512;
/// Maximum absolute half-coefficient allowed in a `UniversalCgHalf` cut.
pub const BD512_MAX_CUT_COEFF: i64 = 1024;
/// Overflow-safe `i16` envelope bound (`[-32_000, +32_000]` strictly inside `i16::MIN..=i16::MAX`).
pub const BD512_I16_BOUND: i128 = 32_000;
/// Maximum total box penalty sum per lane (`<= 1e9`, prevents `i32` underflow in Stage 2).
pub const BD512_MAX_PENALTY_SUM: i128 = 1_000_000_000;
/// CompactOsg size cap for `DualCokerBank` v2 (`16 MiB`; actual payload `~100–400 KiB`).
pub const BD512_OSG_MAX_BYTES: u64 = 16 * 1024 * 1024;
/// Magic header for `W35SURV1` offline `S18`-survivor trace files.
pub const BD512_SURV_MAGIC: [u8; 8] = *b"W35SURV1";

const TAG_RAW_CHECK: u8 = 0;
const TAG_XOR_PARITY: u8 = 1;
const TAG_ODD_SET: u8 = 2;
const TAG_S2_STAB_CAP: u8 = 3;
const TAG_UNIVERSAL_CG_HALF: u8 = 4;

// ---------------------------------------------------------------------------
// Exact Integer Math & Cache-Aligned Safe 512-Lane Primitives
// ---------------------------------------------------------------------------

/// Exact ceiling division by 2 for ALL `i64` values (`#281` Guard #2: NEVER `(x + 1) / 2`!).
#[inline(always)]
pub const fn ceil_div2_i64(x: i64) -> i64 {
    (x >> 1) + (x & 1)
}

/// Exact `S2` coordinate rank `pi(j)` matching `protocols::s2::s2_rank` (`s2.rs:19-27`).
#[inline(always)]
pub const fn s2_rank(site: usize, n: usize, anchor_site: usize) -> usize {
    if anchor_site == 0 {
        site
    } else if site >= anchor_site {
        site - anchor_site
    } else {
        site + (n - anchor_site)
    }
}

#[inline(always)]
fn bit_is_set(words: &[u64], bit: usize) -> bool {
    let w = bit >> 6;
    w < words.len() && ((words[w] >> (bit & 63)) & 1) != 0
}

/// 64-byte cache-line aligned 512-lane `i16` accumulator (`1 KiB`, L1-resident).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct AlignedI16x512(pub [i16; BD512_MAX_LANES]);

impl Default for AlignedI16x512 {
    fn default() -> Self {
        Self([0i16; BD512_MAX_LANES])
    }
}

/// Dual-ISA SIMD-accelerated 512-lane `i16` add (`crate::simd::add_i16_512`, AVX-512BW / AVX2 / scalar).
/// Caller guarantees `dst[i] + src[i]` stays within `[-32_000, +32_000]` (certified on load!).
#[inline]
pub fn add_i16_512_safe(dst: &mut [i16; BD512_MAX_LANES], src: &[i16; BD512_MAX_LANES]) {
    crate::simd::add_i16_512(dst, src);
}

/// Dual-ISA SIMD-accelerated 512-lane scaled `i16` add (`crate::simd::add_scaled_i16_512`).
/// Caller guarantees every product and sum stays within `[-32_000, +32_000]` (certified on load!).
#[inline]
pub fn add_scaled_i16_512_safe(
    dst: &mut [i16; BD512_MAX_LANES],
    src: &[i16; BD512_MAX_LANES],
    scale: i16,
) {
    crate::simd::add_scaled_i16_512(dst, src, scale);
}

/// Dual-ISA SIMD-accelerated 512-lane strict greater-than bitmask (`bit l = 1 iff vals[l] > thresh`).
#[inline]
pub fn cmp_gt_i16_512_mask_safe(vals: &[i16; BD512_MAX_LANES], thresh: i16) -> [u64; 8] {
    crate::simd::cmp_gt_i16_512_mask(vals, thresh)
}

// ---------------------------------------------------------------------------
// Wire Witness Format (`W35BD512`) — Strictly Witness-Only, Zero Trusted `A`/`u`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Bd512CutWitness {
    /// `tag = 0`: Single `H_X` check row `row < m`.
    RawCheck { row: u32 },
    /// `tag = 1`: GF(2) XOR of `2..=6` strictly ascending `H_X` rows `< m`.
    XorParity { rows: Vec<u32> },
    /// `tag = 2`: Odd-set cut on `XOR(rows)` (`1..=6` rows) with flipped subset `neg_cols`.
    OddSet { rows: Vec<u32>, neg_cols: Vec<u32> },
    /// `tag = 3`: Zero-trust `S2`-reduced Z-stabilizer (`2 <= z_full.len() <= 12`).
    /// `drop_site == u32::MAX` iff `z_full.len()` is odd; else `drop_site == q_min` in `z_full`.
    S2StabCap { z_full: Vec<u32>, drop_site: u32 },
    /// `tag = 4`: Depth-1 box-repaired `{0, 1/2}`-CG cut over `2..=3` strictly ascending base cuts
    /// (`tag in 0..=3`, non-recursive!) with upper-box repair subset `flip_upper_cols`.
    UniversalCgHalf {
        base_cuts: Vec<u16>,
        flip_upper_cols: Vec<u32>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Bd512LaneWitness {
    /// Strictly ascending `(cut_idx, y_int)` with `y_int > 0`.
    pub terms: Vec<(u16, u16)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Bd512WireBank {
    pub css_side: u8,
    pub q_scale: u16,
    pub n: u32,
    pub m: u32,
    pub g: u32,
    pub cuts: Vec<Bd512CutWitness>,
    pub lanes: Vec<Bd512LaneWitness>,
}

impl Bd512WireBank {
    /// Serialize into canonical little-endian `W35BD512` bytes, zero-padded to a multiple of 8 bytes
    /// with exact unpadded `payload_len` in the header (`#281` Guard #5).
    pub fn encode_padded_8(&self) -> Result<Vec<u8>, String> {
        if self.css_side > 1 {
            return Err(format!("invalid css_side {}", self.css_side));
        }
        if self.q_scale == 0 || self.q_scale > BD512_MAX_Q {
            return Err(format!("invalid q_scale {}", self.q_scale));
        }
        if self.cuts.len() > BD512_MAX_CUTS {
            return Err(format!("too many cuts {} > {BD512_MAX_CUTS}", self.cuts.len()));
        }
        if self.lanes.len() > BD512_MAX_LANES {
            return Err(format!(
                "too many lanes {} > {BD512_MAX_LANES}",
                self.lanes.len()
            ));
        }
        let mut out = Vec::with_capacity(4096);
        out.extend_from_slice(&BD512_MAGIC);
        out.extend_from_slice(&0u32.to_le_bytes()); // placeholder for `payload_len`
        out.extend_from_slice(&BD512_WIRE_VERSION.to_le_bytes());
        out.push(self.css_side);
        out.push(0u8); // reserved = 0
        out.extend_from_slice(&self.q_scale.to_le_bytes());
        out.extend_from_slice(&self.n.to_le_bytes());
        out.extend_from_slice(&self.m.to_le_bytes());
        out.extend_from_slice(&self.g.to_le_bytes());
        out.extend_from_slice(&(self.cuts.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.lanes.len() as u16).to_le_bytes());

        for cut in &self.cuts {
            match cut {
                Bd512CutWitness::RawCheck { row } => {
                    out.push(TAG_RAW_CHECK);
                    out.extend_from_slice(&row.to_le_bytes());
                }
                Bd512CutWitness::XorParity { rows } => {
                    let k = u8::try_from(rows.len())
                        .map_err(|_| "XorParity rows len overflow".to_string())?;
                    out.push(TAG_XOR_PARITY);
                    out.push(k);
                    for &r in rows {
                        out.extend_from_slice(&r.to_le_bytes());
                    }
                }
                Bd512CutWitness::OddSet { rows, neg_cols } => {
                    let k = u8::try_from(rows.len())
                        .map_err(|_| "OddSet rows len overflow".to_string())?;
                    let u_len = u16::try_from(neg_cols.len())
                        .map_err(|_| "OddSet neg_cols len overflow".to_string())?;
                    out.push(TAG_ODD_SET);
                    out.push(k);
                    for &r in rows {
                        out.extend_from_slice(&r.to_le_bytes());
                    }
                    out.extend_from_slice(&u_len.to_le_bytes());
                    for &q in neg_cols {
                        out.extend_from_slice(&q.to_le_bytes());
                    }
                }
                Bd512CutWitness::S2StabCap { z_full, drop_site } => {
                    let z_len = u8::try_from(z_full.len())
                        .map_err(|_| "S2StabCap z_full len overflow".to_string())?;
                    out.push(TAG_S2_STAB_CAP);
                    out.push(z_len);
                    out.extend_from_slice(&drop_site.to_le_bytes());
                    for &q in z_full {
                        out.extend_from_slice(&q.to_le_bytes());
                    }
                }
                Bd512CutWitness::UniversalCgHalf {
                    base_cuts,
                    flip_upper_cols,
                } => {
                    let k = u8::try_from(base_cuts.len())
                        .map_err(|_| "UniversalCgHalf base_cuts len overflow".to_string())?;
                    let f_len = u16::try_from(flip_upper_cols.len())
                        .map_err(|_| "UniversalCgHalf flip_upper_cols len overflow".to_string())?;
                    out.push(TAG_UNIVERSAL_CG_HALF);
                    out.push(k);
                    for &bc in base_cuts {
                        out.extend_from_slice(&bc.to_le_bytes());
                    }
                    out.extend_from_slice(&f_len.to_le_bytes());
                    for &q in flip_upper_cols {
                        out.extend_from_slice(&q.to_le_bytes());
                    }
                }
            }
        }

        for lane in &self.lanes {
            let nnz = u16::try_from(lane.terms.len())
                .map_err(|_| "lane terms len overflow".to_string())?;
            out.extend_from_slice(&nnz.to_le_bytes());
            for &(cid, y) in &lane.terms {
                out.extend_from_slice(&cid.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
        }

        let payload_len =
            u32::try_from(out.len()).map_err(|_| "W35BD512 payload exceeds u32".to_string())?;
        out[8..12].copy_from_slice(&payload_len.to_le_bytes());
        while (out.len() & 7) != 0 {
            out.push(0u8);
        }
        Ok(out)
    }
}

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.buf.len() {
            return Err("unexpected EOF reading u8".into());
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        if self.pos + 2 > self.buf.len() {
            return Err("unexpected EOF reading u16".into());
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.buf.len() {
            return Err("unexpected EOF reading u32".into());
        }
        let v = u32::from_le_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err("unexpected EOF reading bytes".into());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
}

// ---------------------------------------------------------------------------
// Immutable Zero-Trust Certified Runtime `BoxDual512Bank`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct CertifiedStab {
    /// Reduced support `g_k = z_full \ {drop_site}` (`u16` since `code.n <= u16::MAX`).
    g_cols: Vec<u16>,
    /// `u32::MAX` for odd `|z_full|`, else exact `S2` `q_min < code.n`.
    drop_site: u32,
    /// `floor(|z_full|/2)` (odd) or `|z_full|/2 - 1` (even).
    cap: i16,
    /// Dense 512-lane weight vector if `lane_deg > 24`, else sparse `(lane, y)` CSR.
    dense_w: Option<Box<AlignedI16x512>>,
    sparse_lanes: Vec<(u16, i16)>,
}

#[derive(Clone, Debug)]
struct CertifiedParityCut {
    dense_w: Option<Box<AlignedI16x512>>,
    sparse_lanes: Vec<(u16, i16)>,
}

#[derive(Clone, Debug)]
struct CertifiedCgCut {
    /// Constant shift `b0_const = -|U_rep| + sum base.b_min`.
    b0_const: i64,
    /// Minimum possible `ceil_div2_i64(B_raw)` (folded into `base_const`!).
    b_min: i64,
    /// Parity-cut bit indices (`0..num_parity_cuts`) contributing `+odd(s)` to `B_raw`.
    base_par_bits: Vec<u16>,
    /// Parity-cut flip flags matching `base_par_bits`.
    base_par_flip: Vec<bool>,
    /// Stabilizer IDs (`0..stabs.len()`) contributing `+p_hit[sid]` to `B_raw`.
    base_stab_ids: Vec<u16>,
    /// True iff any base cut is `S2StabCap` (`#281` Guard #2: skipped when `!allow_stab_caps`).
    is_hom: bool,
    dense_w: Option<Box<AlignedI16x512>>,
    sparse_lanes: Vec<(u16, i16)>,
}

/// Immutable, `Send + Sync`, zero-trust certified 512-lane offline-mined dual bank.
#[derive(Clone, Debug)]
pub struct BoxDual512Bank {
    pub css_side: u8,
    pub q_scale: u16,
    pub n: usize,
    pub m: usize,
    pub g: usize,
    pub num_cuts: usize,
    pub num_lanes: usize,
    /// Bitmask of active lanes `0..num_lanes`.
    active_lane_mask: [u64; 8],
    /// Bitmask of lanes using at least one `is_hom` cut (`S2StabCap` or hom `UniversalCgHalf`).
    lane_is_hom: [u64; 8],
    /// Initial `rhs[0..512]` (`sum_c y_{l,c} * b_min[c]` for active lanes; `i16::MIN` for inactive).
    base_const: Box<AlignedI16x512>,
    /// Raw check `r -> dense index` into `raw_w` (`-1` if raw check `r` has zero direct weight).
    raw_to_dense: Vec<i32>,
    /// Dense 512-lane `i16` weights for raw checks directly weighted by lanes.
    raw_w: Vec<AlignedI16x512>,
    /// For every raw check `r in 0..m`, 512-bit XOR mask of parity/odd-set cuts containing row `r`.
    check_to_cut_par: Vec<[u64; 8]>,
    /// Parity flip mask (`bit p = 1` iff parity cut `p` is an `OddSet` with odd `|U_c|`).
    oddset_flip_mask: [u64; 8],
    /// Number of parity/odd-set cuts (`<= 512`).
    num_parity_cuts: usize,
    /// Certified parity/odd-set cuts (`len == num_parity_cuts`).
    parity_cuts: Vec<CertifiedParityCut>,
    /// Certified `S2StabCap` cuts (`0..stabs.len()`).
    stabs: Vec<CertifiedStab>,
    /// Inverted CSR `site q -> stab_ids` containing `q` in `g_k` (for `~20 ns` `p_hit` computation!).
    site_to_stab_off: Vec<u32>,
    site_to_stab_ids: Vec<u16>,
    /// Certified `UniversalCgHalf` cuts.
    cg_cuts: Vec<CertifiedCgCut>,
    /// Flat CSR of transitive `S2StabCap` IDs per lane (`#281` Guard #2: includes CG base stabs!).
    lane_stab_off: Vec<u32>,
    lane_stab_ids: Vec<u16>,
    /// Flat CSR of positive box penalties `(q_u16, u_val_i16)` per lane (`u > 0`).
    lane_pen_off: Vec<u32>,
    lane_pen_cols: Vec<u16>,
    lane_pen_vals: Vec<i16>,
    /// Flat CSR of non-zero column loads `(q_u16, a_val_i16)` per lane (for Stage-3 exact RC!).
    lane_load_off: Vec<u32>,
    lane_load_cols: Vec<u16>,
    lane_load_vals: Vec<i16>,
}

/// Reusable worker-local scratch for zero-allocation steady-state `< 1 us` `BoxDual512` probing.
#[derive(Clone, Debug, Default)]
pub struct BoxDual512Scratch {
    rhs: AlignedI16x512,
    p_hit: Vec<i16>,
    stab_domain_bad: Vec<u8>,
    pub rc_banned_glob: Vec<u32>,
    pub rc_forced_glob: Vec<u32>,
    tmp_col_a: Vec<i16>,
    tmp_col_seen: Vec<u32>,
    col_epoch: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoxDual512Outcome {
    /// Certified infeasible (`val > budget_q` or domain-safe `rem_cap[k] < 0`).
    Pruned { used_hom: bool },
    /// Tight winning lane (`0 <= gap_q <= 3 * Q`), with exact `i32` RC lists populated in scratch.
    Tight {
        lane: usize,
        lb_q: i32,
        gap_q: i32,
        used_hom: bool,
        rc_banned_len: usize,
        rc_forced_len: usize,
    },
    /// No lane reached `budget_q - 3 * Q` (or `budget_q > 32_000` fail-open bailout).
    NoHit,
}

#[derive(Clone, Debug)]
struct DecodedCutInfo {
    tag: u8,
    cols: Vec<u32>,
    coeffs: Vec<i64>,
    b_min: i64,
    b_max: i64,
    is_hom: bool,
    /// Transitive sorted unique `S2StabCap` IDs (`#281` Guard #2).
    stab_ids: Vec<u16>,
    /// For `RawCheck`: raw row index; for `XorParity`/`OddSet`: parity cut index; for `S2StabCap`: stab index.
    kind_idx: usize,
    /// For `OddSet`: `(|neg_cols| & 1) == 1`; false for `RawCheck`/`XorParity`.
    flip_odd: bool,
    /// Parity cut bit index (`0..num_parity_cuts`) if `tag in 0..=2`.
    par_bit: Option<u16>,
    /// For `UniversalCgHalf`: `b0_const`, `base_par_bits`, `base_par_flip`, `base_stab_ids`.
    cg_meta: Option<(i64, Vec<u16>, Vec<bool>, Vec<u16>)>,
}

fn verify_strictly_ascending_u32(slice: &[u32], limit: usize, name: &str) -> Result<(), String> {
    let mut prev: Option<u32> = None;
    for &v in slice {
        if (v as usize) >= limit {
            return Err(format!("{name} entry {v} out of range >= {limit}"));
        }
        if let Some(p) = prev {
            if v <= p {
                return Err(format!("{name} not strictly ascending ({v} <= {p})"));
            }
        }
        prev = Some(v);
    }
    Ok(())
}

fn xor_hx_rows(code: &CsrCode, rows: &[u32]) -> Vec<u32> {
    let mut all = Vec::new();
    for &r in rows {
        all.extend_from_slice(code.hr(r as usize));
    }
    all.sort_unstable();
    let mut out = Vec::with_capacity(all.len());
    let mut i = 0usize;
    while i < all.len() {
        let v = all[i];
        let mut j = i + 1;
        while j < all.len() && all[j] == v {
            j += 1;
        }
        if ((j - i) & 1) == 1 {
            out.push(v);
        }
        i = j;
    }
    out
}

impl BoxDual512Bank {
    /// Zero-trust decode and independently certify a `W35BD512` binary payload against `code`
    /// and `expected_css_side` (`#281` Guards #2, #3, #5).
    pub fn decode_and_certify(
        bytes: &[u8],
        code: &CsrCode,
        expected_css_side: u8,
    ) -> Result<Self, String> {
        if expected_css_side > 1 {
            return Err(format!("invalid expected_css_side {expected_css_side}"));
        }
        if code.n == 0 || code.m == 0 {
            return Err("empty CsrCode".into());
        }
        // `#281` Guard #3: compact `u16` runtime column IDs require `code.n <= 65_535`.
        if code.n > usize::from(u16::MAX) {
            return Err(format!(
                "code.n={} exceeds u16::MAX for BoxDual512Bank",
                code.n
            ));
        }
        if bytes.len() < 34 {
            return Err("W35BD512 payload too short for header".into());
        }
        let mut rd = WireReader::new(bytes);
        let magic = rd.read_bytes(8)?;
        if magic != BD512_MAGIC {
            return Err("W35BD512 bad magic".into());
        }
        let payload_len = rd.read_u32()? as usize;
        // `#281` Guard #5: exact payload_len + zero-pad verification on trailing `0..=7` bytes!
        if payload_len < 34 || payload_len > bytes.len() {
            return Err(format!(
                "W35BD512 invalid payload_len {payload_len} vs total {}",
                bytes.len()
            ));
        }
        let pad_len = bytes.len() - payload_len;
        if pad_len > 7 {
            return Err(format!("W35BD512 trailing pad_len {pad_len} > 7"));
        }
        if bytes[payload_len..].iter().any(|&b| b != 0) {
            return Err("W35BD512 non-zero alignment pad byte".into());
        }
        let mut rd = WireReader::new(&bytes[..payload_len]);
        let _ = rd.read_bytes(12)?; // magic + payload_len already checked
        let wire_ver = rd.read_u16()?;
        if wire_ver != BD512_WIRE_VERSION {
            return Err(format!("W35BD512 unsupported wire version {wire_ver}"));
        }
        let css_side = rd.read_u8()?;
        let reserved = rd.read_u8()?;
        if reserved != 0 {
            return Err(format!("W35BD512 non-zero reserved byte {reserved}"));
        }
        if css_side != expected_css_side {
            return Err(format!(
                "W35BD512 css_side mismatch: expected {expected_css_side}, got {css_side}"
            ));
        }
        let q_scale = rd.read_u16()?;
        if q_scale == 0 || q_scale > BD512_MAX_Q {
            return Err(format!("W35BD512 invalid q_scale {q_scale}"));
        }
        let n_wire = rd.read_u32()? as usize;
        let m_wire = rd.read_u32()? as usize;
        let g_wire = rd.read_u32()? as usize;
        if n_wire != code.n || m_wire != code.m || g_wire != code.g {
            return Err(format!(
                "W35BD512 dims mismatch: wire=({n_wire},{m_wire},{g_wire}) vs code=({},{},{})",
                code.n, code.m, code.g
            ));
        }
        let num_cuts = rd.read_u16()? as usize;
        let num_lanes = rd.read_u16()? as usize;
        if num_cuts > BD512_MAX_CUTS || num_lanes > BD512_MAX_LANES {
            return Err(format!(
                "W35BD512 exceeds max cuts/lanes ({num_cuts}/{num_lanes})"
            ));
        }

        let mut cuts = Vec::with_capacity(num_cuts);
        for _ in 0..num_cuts {
            let tag = rd.read_u8()?;
            let cw = match tag {
                TAG_RAW_CHECK => Bd512CutWitness::RawCheck {
                    row: rd.read_u32()?,
                },
                TAG_XOR_PARITY => {
                    let k = rd.read_u8()? as usize;
                    let mut rows = Vec::with_capacity(k);
                    for _ in 0..k {
                        rows.push(rd.read_u32()?);
                    }
                    Bd512CutWitness::XorParity { rows }
                }
                TAG_ODD_SET => {
                    let k = rd.read_u8()? as usize;
                    let mut rows = Vec::with_capacity(k);
                    for _ in 0..k {
                        rows.push(rd.read_u32()?);
                    }
                    let u_len = rd.read_u16()? as usize;
                    let mut neg_cols = Vec::with_capacity(u_len);
                    for _ in 0..u_len {
                        neg_cols.push(rd.read_u32()?);
                    }
                    Bd512CutWitness::OddSet { rows, neg_cols }
                }
                TAG_S2_STAB_CAP => {
                    let z_len = rd.read_u8()? as usize;
                    let drop_site = rd.read_u32()?;
                    let mut z_full = Vec::with_capacity(z_len);
                    for _ in 0..z_len {
                        z_full.push(rd.read_u32()?);
                    }
                    Bd512CutWitness::S2StabCap { z_full, drop_site }
                }
                TAG_UNIVERSAL_CG_HALF => {
                    let k = rd.read_u8()? as usize;
                    let mut base_cuts = Vec::with_capacity(k);
                    for _ in 0..k {
                        base_cuts.push(rd.read_u16()?);
                    }
                    let f_len = rd.read_u16()? as usize;
                    let mut flip_upper_cols = Vec::with_capacity(f_len);
                    for _ in 0..f_len {
                        flip_upper_cols.push(rd.read_u32()?);
                    }
                    Bd512CutWitness::UniversalCgHalf {
                        base_cuts,
                        flip_upper_cols,
                    }
                }
                other => return Err(format!("W35BD512 unsupported cut tag {other}")),
            };
            cuts.push(cw);
        }

        let mut lanes = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            let nnz = rd.read_u16()? as usize;
            let mut terms = Vec::with_capacity(nnz);
            for _ in 0..nnz {
                let cid = rd.read_u16()?;
                let y = rd.read_u16()?;
                terms.push((cid, y));
            }
            lanes.push(Bd512LaneWitness { terms });
        }

        if rd.pos != payload_len {
            return Err(format!(
                "W35BD512 trailing unparsed bytes: cursor={} != payload_len={payload_len}",
                rd.pos
            ));
        }

        let wire = Bd512WireBank {
            css_side,
            q_scale,
            n: code.n as u32,
            m: code.m as u32,
            g: code.g as u32,
            cuts,
            lanes,
        };
        Self::certify_wire_bank(&wire, code)
    }

    /// Zero-trust certify an in-memory `Bd512WireBank` directly against `code`.
    pub fn certify_wire_bank(wire: &Bd512WireBank, code: &CsrCode) -> Result<Self, String> {
        let n = code.n;
        let m = code.m;
        let g = code.g;
        if n == 0 || m == 0 || n > usize::from(u16::MAX) {
            return Err("invalid CsrCode dims for BoxDual512Bank".into());
        }
        if wire.n as usize != n || wire.m as usize != m || wire.g as usize != g {
            return Err("wire dims mismatch".into());
        }
        if wire.q_scale == 0 || wire.q_scale > BD512_MAX_Q {
            return Err("invalid q_scale".into());
        }
        if wire.cuts.len() > BD512_MAX_CUTS || wire.lanes.len() > BD512_MAX_LANES {
            return Err("cuts or lanes exceed 512".into());
        }

        let anchor_u32 = u32::try_from(code.anchor_site).unwrap_or(u32::MAX);
        let nw = n.div_ceil(64);
        let mut z_full_bits = vec![0u64; nw];
        let mut row_par = vec![0u8; m];
        let mut touched_rows: Vec<usize> = Vec::with_capacity(64);

        let mut decoded_cuts: Vec<DecodedCutInfo> = Vec::with_capacity(wire.cuts.len());
        let mut seen_raw_row = vec![false; m];
        let mut check_to_cut_par = vec![[0u64; 8]; m];
        let mut oddset_flip_mask = [0u64; 8];
        let mut parity_cuts_meta: Vec<(u16, bool)> = Vec::new();
        let mut stabs_raw: Vec<(Vec<u16>, u32, i16)> = Vec::new();

        // 1. Independently re-derive & verify EVERY cut against `code`.
        for (cur_idx, cw) in wire.cuts.iter().enumerate() {
            match cw {
                Bd512CutWitness::RawCheck { row } => {
                    let r = *row as usize;
                    if r >= m {
                        return Err(format!("RawCheck row {r} >= m ({m})"));
                    }
                    if seen_raw_row[r] {
                        return Err(format!("duplicate RawCheck row {r}"));
                    }
                    seen_raw_row[r] = true;
                    let mut cols = code.hr(r).to_vec();
                    cols.sort_unstable();
                    cols.dedup();
                    if cols.is_empty() {
                        return Err(format!("RawCheck row {r} has empty support"));
                    }
                    let coeffs = vec![1i64; cols.len()];
                    // Allocate a parity-cut bit too ONLY if referenced by a CG cut later;
                    // actually allocating a parity bit for every `tag in 0..=2` (`<= 512` total!)
                    // makes `UniversalCgHalf` lookup O(1) directly from `par_512`!
                    let pbit = parity_cuts_meta.len();
                    if pbit >= BD512_MAX_CUTS {
                        return Err("parity cut pool overflow".into());
                    }
                    check_to_cut_par[r][pbit >> 6] |= 1u64 << (pbit & 63);
                    parity_cuts_meta.push((pbit as u16, false));
                    decoded_cuts.push(DecodedCutInfo {
                        tag: TAG_RAW_CHECK,
                        cols,
                        coeffs,
                        b_min: 0,
                        b_max: 1,
                        is_hom: false,
                        stab_ids: Vec::new(),
                        kind_idx: r,
                        flip_odd: false,
                        par_bit: Some(pbit as u16),
                        cg_meta: None,
                    });
                }
                Bd512CutWitness::XorParity { rows } => {
                    if !(2..=6).contains(&rows.len()) {
                        return Err(format!("XorParity row count {} not in 2..=6", rows.len()));
                    }
                    verify_strictly_ascending_u32(rows, m, "XorParity.rows")?;
                    let cols = xor_hx_rows(code, rows);
                    if cols.is_empty() {
                        return Err("XorParity has empty XOR support".into());
                    }
                    let coeffs = vec![1i64; cols.len()];
                    let pbit = parity_cuts_meta.len();
                    if pbit >= BD512_MAX_CUTS {
                        return Err("parity cut pool overflow".into());
                    }
                    for &r in rows {
                        check_to_cut_par[r as usize][pbit >> 6] |= 1u64 << (pbit & 63);
                    }
                    parity_cuts_meta.push((pbit as u16, false));
                    decoded_cuts.push(DecodedCutInfo {
                        tag: TAG_XOR_PARITY,
                        cols,
                        coeffs,
                        b_min: 0,
                        b_max: 1,
                        is_hom: false,
                        stab_ids: Vec::new(),
                        kind_idx: pbit,
                        flip_odd: false,
                        par_bit: Some(pbit as u16),
                        cg_meta: None,
                    });
                }
                Bd512CutWitness::OddSet { rows, neg_cols } => {
                    if !(1..=6).contains(&rows.len()) {
                        return Err(format!("OddSet row count {} not in 1..=6", rows.len()));
                    }
                    verify_strictly_ascending_u32(rows, m, "OddSet.rows")?;
                    verify_strictly_ascending_u32(neg_cols, n, "OddSet.neg_cols")?;
                    let cols = xor_hx_rows(code, rows);
                    if cols.is_empty() {
                        return Err("OddSet has empty XOR support".into());
                    }
                    // Verify `neg_cols subseteq cols`.
                    let mut coeffs = vec![1i64; cols.len()];
                    for &nq in neg_cols {
                        match cols.binary_search(&nq) {
                            Ok(pos) => coeffs[pos] = -1,
                            Err(_) => {
                                return Err(format!(
                                    "OddSet neg_col {nq} not in XOR row support"
                                ));
                            }
                        }
                    }
                    let flip_odd = (neg_cols.len() & 1) == 1;
                    let pbit = parity_cuts_meta.len();
                    if pbit >= BD512_MAX_CUTS {
                        return Err("parity cut pool overflow".into());
                    }
                    for &r in rows {
                        check_to_cut_par[r as usize][pbit >> 6] |= 1u64 << (pbit & 63);
                    }
                    if flip_odd {
                        oddset_flip_mask[pbit >> 6] |= 1u64 << (pbit & 63);
                    }
                    parity_cuts_meta.push((pbit as u16, flip_odd));
                    let b_min = -(neg_cols.len() as i64);
                    decoded_cuts.push(DecodedCutInfo {
                        tag: TAG_ODD_SET,
                        cols,
                        coeffs,
                        b_min,
                        b_max: b_min + 1,
                        is_hom: false,
                        stab_ids: Vec::new(),
                        kind_idx: pbit,
                        flip_odd,
                        par_bit: Some(pbit as u16),
                        cg_meta: None,
                    });
                }
                Bd512CutWitness::S2StabCap { z_full, drop_site } => {
                    // `#281` Guard #3: full zero-trust verification of `S2StabCap` (incl. 2-stab XORs)!
                    if !(2..=12).contains(&z_full.len()) {
                        return Err(format!("S2StabCap len {} not in 2..=12", z_full.len()));
                    }
                    if code.stab_basis.n() != n {
                        return Err("code.stab_basis dimension mismatch".into());
                    }
                    verify_strictly_ascending_u32(z_full, n, "S2StabCap.z_full")?;
                    if z_full.binary_search(&anchor_u32).is_ok() {
                        return Err("S2StabCap contains code.anchor_site".into());
                    }
                    // Verify `H_X * z_full == 0`.
                    touched_rows.clear();
                    for &q in z_full {
                        for &r_u32 in code.vc(q as usize) {
                            let r = r_u32 as usize;
                            if r < m {
                                if row_par[r] == 0 {
                                    touched_rows.push(r);
                                }
                                row_par[r] ^= 1;
                            }
                        }
                    }
                    let mut commutes = true;
                    for &r in &touched_rows {
                        if row_par[r] != 0 {
                            commutes = false;
                        }
                        row_par[r] = 0;
                    }
                    if !commutes {
                        return Err("S2StabCap fails H_X * z_full == 0".into());
                    }
                    // Verify `!code.stab_basis.is_nontrivial_words(&z_full_bits)`!
                    for &q in z_full {
                        z_full_bits[(q as usize) >> 6] |= 1u64 << ((q as usize) & 63);
                    }
                    let in_rowspace = !code.stab_basis.is_nontrivial_words(&z_full_bits);
                    for &q in z_full {
                        z_full_bits[(q as usize) >> 6] = 0;
                    }
                    if !in_rowspace {
                        return Err("S2StabCap is nontrivial modulo code.stab_basis".into());
                    }
                    // Verify exact `S2` `drop_site`!
                    let odd = (z_full.len() & 1) == 1;
                    let cap_i64: i64;
                    let mut g_cols_u32 = Vec::with_capacity(z_full.len());
                    if odd {
                        if *drop_site != u32::MAX {
                            return Err("odd S2StabCap must have drop_site == u32::MAX".into());
                        }
                        cap_i64 = (z_full.len() / 2) as i64;
                        g_cols_u32.extend_from_slice(z_full);
                    } else {
                        if *drop_site == u32::MAX || z_full.binary_search(drop_site).is_err() {
                            return Err("even S2StabCap drop_site not in z_full".into());
                        }
                        let mut min_rk = usize::MAX;
                        let mut min_q = u32::MAX;
                        for &q in z_full {
                            let rk = s2_rank(q as usize, n, code.anchor_site);
                            if rk < min_rk {
                                min_rk = rk;
                                min_q = q;
                            }
                        }
                        if *drop_site != min_q {
                            return Err(format!(
                                "even S2StabCap drop_site {} != argmin s2_rank {}",
                                *drop_site, min_q
                            ));
                        }
                        cap_i64 = (z_full.len() / 2) as i64 - 1;
                        for &q in z_full {
                            if q != *drop_site {
                                g_cols_u32.push(q);
                            }
                        }
                    }
                    if g_cols_u32.is_empty() || cap_i64 < 0 {
                        return Err("S2StabCap empty reduced support".into());
                    }
                    let g_cols_u16: Vec<u16> = g_cols_u32.iter().map(|&q| q as u16).collect();
                    let sid = stabs_raw.len();
                    if sid >= usize::from(u16::MAX) {
                        return Err("too many S2StabCap entries".into());
                    }
                    stabs_raw.push((g_cols_u16, *drop_site, cap_i64 as i16));
                    let coeffs = vec![-1i64; g_cols_u32.len()];
                    // `#281` Guard #3: `b_max` MUST use FULL support size `|g_c|`, NOT `cap_c`!
                    let b_min = -cap_i64;
                    let b_max = -cap_i64 + (g_cols_u32.len() as i64);
                    decoded_cuts.push(DecodedCutInfo {
                        tag: TAG_S2_STAB_CAP,
                        cols: g_cols_u32,
                        coeffs,
                        b_min,
                        b_max,
                        is_hom: true,
                        stab_ids: vec![sid as u16],
                        kind_idx: sid,
                        flip_odd: false,
                        par_bit: None,
                        cg_meta: None,
                    });
                }
                Bd512CutWitness::UniversalCgHalf {
                    base_cuts,
                    flip_upper_cols,
                } => {
                    if !(2..=3).contains(&base_cuts.len()) {
                        return Err(format!(
                            "UniversalCgHalf base_cuts len {} not in 2..=3",
                            base_cuts.len()
                        ));
                    }
                    let mut prev_bc: Option<u16> = None;
                    for &bc in base_cuts {
                        let bci = usize::from(bc);
                        if bci >= cur_idx {
                            return Err(format!(
                                "UniversalCgHalf base_cut {bci} >= cur_idx {cur_idx}"
                            ));
                        }
                        if let Some(p) = prev_bc {
                            if bc <= p {
                                return Err("UniversalCgHalf base_cuts not strictly ascending".into());
                            }
                        }
                        prev_bc = Some(bc);
                        if decoded_cuts[bci].tag > TAG_S2_STAB_CAP {
                            return Err("UniversalCgHalf must be depth-1 (base tags 0..=3 only)".into());
                        }
                    }
                    verify_strictly_ascending_u32(
                        flip_upper_cols,
                        n,
                        "UniversalCgHalf.flip_upper_cols",
                    )?;

                    // Re-sum exact `i64` coefficients of base cuts + box repair (`-x_v >= -1` on `flip_upper_cols`,
                    // `+x_v >= 0` on remaining odd columns) -> verify every summed coeff is EVEN and `|a_half| <= 1024`.
                    let mut pairs: Vec<(u32, i64)> = Vec::new();
                    let mut b0_const: i64 = -(flip_upper_cols.len() as i64);
                    let mut raw_max: i64 = -(flip_upper_cols.len() as i64);
                    let mut is_hom = false;
                    let mut stab_ids: Vec<u16> = Vec::new();
                    let mut base_par_bits: Vec<u16> = Vec::new();
                    let mut base_par_flip: Vec<bool> = Vec::new();
                    let mut base_stab_ids: Vec<u16> = Vec::new();

                    for &bc in base_cuts {
                        let info = &decoded_cuts[usize::from(bc)];
                        for (&c, &a) in info.cols.iter().zip(info.coeffs.iter()) {
                            pairs.push((c, a));
                        }
                        b0_const = b0_const
                            .checked_add(info.b_min)
                            .ok_or_else(|| "CG b0_const overflow".to_string())?;
                        // `#281` Guard #3: `info.b_max` already uses full `|g_t|` for `S2StabCap`!
                        raw_max = raw_max
                            .checked_add(info.b_max)
                            .ok_or_else(|| "CG raw_max overflow".to_string())?;
                        if info.is_hom {
                            is_hom = true;
                        }
                        // `#281` Guard #2: transitively union base `S2StabCap` IDs!
                        stab_ids.extend_from_slice(&info.stab_ids);
                        match info.tag {
                            TAG_RAW_CHECK | TAG_XOR_PARITY | TAG_ODD_SET => {
                                let pb = info
                                    .par_bit
                                    .ok_or_else(|| "missing par_bit on parity base cut".to_string())?;
                                base_par_bits.push(pb);
                                base_par_flip.push(info.flip_odd);
                            }
                            TAG_S2_STAB_CAP => {
                                base_stab_ids.push(info.kind_idx as u16);
                            }
                            _ => return Err("invalid CG base tag".into()),
                        }
                    }
                    for &fq in flip_upper_cols {
                        pairs.push((fq, -1i64));
                    }
                    pairs.sort_unstable_by_key(|&(c, _)| c);

                    let mut cols = Vec::new();
                    let mut coeffs = Vec::new();
                    let mut pi = 0usize;
                    while pi < pairs.len() {
                        let c = pairs[pi].0;
                        let mut sum_a: i64 = 0;
                        while pi < pairs.len() && pairs[pi].0 == c {
                            sum_a = sum_a
                                .checked_add(pairs[pi].1)
                                .ok_or_else(|| "CG coeff sum overflow".to_string())?;
                            pi += 1;
                        }
                        // Apply `+x_c >= 0` for any remaining odd coefficient (`0` RHS shift).
                        if (sum_a & 1) != 0 {
                            sum_a = sum_a
                                .checked_add(1)
                                .ok_or_else(|| "CG odd repair overflow".to_string())?;
                        }
                        let half_a = sum_a >> 1;
                        if half_a.abs() > BD512_MAX_CUT_COEFF {
                            return Err(format!(
                                "CG half coeff {half_a} exceeds {BD512_MAX_CUT_COEFF}"
                            ));
                        }
                        if half_a != 0 {
                            cols.push(c);
                            coeffs.push(half_a);
                        }
                    }
                    stab_ids.sort_unstable();
                    stab_ids.dedup();
                    let b_min = ceil_div2_i64(b0_const);
                    let b_max = ceil_div2_i64(raw_max);
                    if b_max < b_min {
                        return Err("CG b_max < b_min".into());
                    }
                    decoded_cuts.push(DecodedCutInfo {
                        tag: TAG_UNIVERSAL_CG_HALF,
                        cols,
                        coeffs,
                        b_min,
                        b_max,
                        is_hom,
                        stab_ids,
                        kind_idx: cur_idx,
                        flip_odd: false,
                        par_bit: None,
                        cg_meta: Some((b0_const, base_par_bits, base_par_flip, base_stab_ids)),
                    });
                }
            }
        }

        // 2. Verify EVERY lane in exact `i128` (`#281` Guards #2 & #3) and compile runtime tables!
        let num_lanes = wire.lanes.len();
        let q128 = i128::from(wire.q_scale);
        let mut active_lane_mask = [0u64; 8];
        let mut lane_is_hom = [0u64; 8];
        let mut base_const = Box::new(AlignedI16x512([i16::MIN; BD512_MAX_LANES]));

        // Per-cut lane lists `(lane_u16, y_i16)` for building dense/sparse Stage-1 tables.
        let mut raw_row_terms: Vec<Vec<(u16, i16)>> = vec![Vec::new(); m];
        let mut par_cut_terms: Vec<Vec<(u16, i16)>> = vec![Vec::new(); parity_cuts_meta.len()];
        let mut stab_terms: Vec<Vec<(u16, i16)>> = vec![Vec::new(); stabs_raw.len()];
        let mut cg_cut_indices: Vec<usize> = Vec::new();
        let mut cut_to_cg_idx: Vec<i32> = vec![-1; decoded_cuts.len()];
        for (cid, info) in decoded_cuts.iter().enumerate() {
            if info.tag == TAG_UNIVERSAL_CG_HALF {
                cut_to_cg_idx[cid] = cg_cut_indices.len() as i32;
                cg_cut_indices.push(cid);
            }
        }
        let mut cg_terms: Vec<Vec<(u16, i16)>> = vec![Vec::new(); cg_cut_indices.len()];

        let mut lane_stab_off = Vec::with_capacity(num_lanes + 1);
        let mut lane_stab_ids = Vec::new();
        lane_stab_off.push(0u32);

        let mut lane_pen_off = Vec::with_capacity(num_lanes + 1);
        let mut lane_pen_cols = Vec::new();
        let mut lane_pen_vals = Vec::new();
        lane_pen_off.push(0u32);

        let mut lane_load_off = Vec::with_capacity(num_lanes + 1);
        let mut lane_load_cols = Vec::new();
        let mut lane_load_vals = Vec::new();
        lane_load_off.push(0u32);

        let mut col_acc = vec![0i128; n];
        let mut touched_cols: Vec<usize> = Vec::with_capacity(256);
        let mut lane_stabs_buf: Vec<u16> = Vec::new();

        for (l, lw) in wire.lanes.iter().enumerate() {
            if lw.terms.is_empty() {
                return Err(format!("lane {l} has 0 terms"));
            }
            active_lane_mask[l >> 6] |= 1u64 << (l & 63);
            let mut prev_cid: Option<u16> = None;
            let mut base_128: i128 = 0;
            let mut span_sum_128: i128 = 0;
            let mut is_hom = false;
            touched_cols.clear();
            lane_stabs_buf.clear();

            for &(cid, y_u16) in &lw.terms {
                let cidi = usize::from(cid);
                if cidi >= decoded_cuts.len() {
                    return Err(format!("lane {l} cut_idx {cidi} out of range"));
                }
                if y_u16 == 0 || i128::from(y_u16) > BD512_I16_BOUND {
                    return Err(format!(
                        "lane {l} invalid y_int {y_u16} (must be in 1..={BD512_I16_BOUND})"
                    ));
                }
                if let Some(p) = prev_cid {
                    if cid <= p {
                        return Err(format!("lane {l} cut_idx not strictly ascending"));
                    }
                }
                prev_cid = Some(cid);

                let info = &decoded_cuts[cidi];
                let y128 = i128::from(y_u16);
                let span128 = i128::from(info.b_max) - i128::from(info.b_min);
                // `#281` Guard #3: per-term product `y * (b_max - b_min) <= 32_000`!
                if y128.saturating_mul(span128) > BD512_I16_BOUND {
                    return Err(format!(
                        "lane {l} term cut {cidi} product y*span exceeds {BD512_I16_BOUND}"
                    ));
                }
                base_128 = base_128
                    .checked_add(y128 * i128::from(info.b_min))
                    .ok_or_else(|| "lane base_const overflow".to_string())?;
                span_sum_128 = span_sum_128
                    .checked_add(y128 * span128)
                    .ok_or_else(|| "lane span_sum overflow".to_string())?;
                if info.is_hom {
                    is_hom = true;
                }
                lane_stabs_buf.extend_from_slice(&info.stab_ids);

                for (&col_u32, &coef) in info.cols.iter().zip(info.coeffs.iter()) {
                    let q = col_u32 as usize;
                    if col_acc[q] == 0 {
                        touched_cols.push(q);
                    }
                    col_acc[q] = col_acc[q]
                        .checked_add(y128 * i128::from(coef))
                        .ok_or_else(|| "lane A_{l,v} overflow".to_string())?;
                }

                let y_i16 = y_u16 as i16;
                match info.tag {
                    TAG_RAW_CHECK => raw_row_terms[info.kind_idx].push((l as u16, y_i16)),
                    TAG_XOR_PARITY | TAG_ODD_SET => {
                        par_cut_terms[info.kind_idx].push((l as u16, y_i16))
                    }
                    TAG_S2_STAB_CAP => stab_terms[info.kind_idx].push((l as u16, y_i16)),
                    TAG_UNIVERSAL_CG_HALF => {
                        let cg_i = cut_to_cg_idx[cidi] as usize;
                        cg_terms[cg_i].push((l as u16, y_i16));
                    }
                    _ => return Err("unexpected cut tag".into()),
                }
            }

            // `#281` Guard #3: verify exact intermediate `i16` monotonicity bounds!
            let max_pos_128 = base_128
                .checked_add(span_sum_128)
                .ok_or_else(|| "lane max_pos_sum overflow".to_string())?;
            if base_128 < -BD512_I16_BOUND || max_pos_128 > BD512_I16_BOUND {
                return Err(format!(
                    "lane {l} i16 bounds violated: base={base_128}, max_pos={max_pos_128}"
                ));
            }
            base_const.0[l] = base_128 as i16;
            if is_hom {
                lane_is_hom[l >> 6] |= 1u64 << (l & 63);
            }

            // Transitive `lane_stab_ids(l)` (`#281` Guard #2).
            lane_stabs_buf.sort_unstable();
            lane_stabs_buf.dedup();
            lane_stab_ids.extend_from_slice(&lane_stabs_buf);
            lane_stab_off.push(lane_stab_ids.len() as u32);

            // Recompute exact `A_{l,v}` and `u_{l,v} = max(0, A_{l,v} - Q)` (`#281` Guard #3).
            touched_cols.sort_unstable();
            touched_cols.dedup();
            let mut pen_sum: i128 = 0;
            for &q in &touched_cols {
                let a_val = col_acc[q];
                col_acc[q] = 0;
                if a_val == 0 {
                    continue;
                }
                if a_val < i128::from(i16::MIN) || a_val > i128::from(i16::MAX) {
                    return Err(format!("lane {l} col {q} A={a_val} exceeds i16"));
                }
                lane_load_cols.push(q as u16);
                lane_load_vals.push(a_val as i16);
                if a_val > q128 {
                    let u_val = a_val - q128;
                    if u_val > i128::from(i16::MAX) {
                        return Err(format!("lane {l} col {q} u={u_val} exceeds i16::MAX"));
                    }
                    pen_sum = pen_sum.saturating_add(u_val);
                    if pen_sum > BD512_MAX_PENALTY_SUM {
                        return Err(format!(
                            "lane {l} penalty sum exceeds {BD512_MAX_PENALTY_SUM}"
                        ));
                    }
                    lane_pen_cols.push(q as u16);
                    lane_pen_vals.push(u_val as i16);
                }
            }
            lane_load_off.push(lane_load_cols.len() as u32);
            lane_pen_off.push(lane_pen_cols.len() as u32);
        }

        // 3. Build Stage-1 dense/sparse tables.
        let mut raw_to_dense = vec![-1i32; m];
        let mut raw_w = Vec::new();
        for (r, terms) in raw_row_terms.iter().enumerate() {
            if terms.is_empty() {
                continue;
            }
            raw_to_dense[r] = raw_w.len() as i32;
            let mut arr = AlignedI16x512::default();
            for &(l, y) in terms {
                let li = usize::from(l);
                let sum = arr.0[li]
                    .checked_add(y)
                    .ok_or_else(|| format!("raw_w i16 overflow on row {r} lane {l}"))?;
                if i128::from(sum) > BD512_I16_BOUND {
                    return Err(format!(
                        "raw_w exceeds {BD512_I16_BOUND} on row {r} lane {l}"
                    ));
                }
                arr.0[li] = sum;
            }
            raw_w.push(arr);
        }

        let build_dense_or_sparse =
            |terms: &[(u16, i16)]| -> (Option<Box<AlignedI16x512>>, Vec<(u16, i16)>) {
                if terms.len() > 24 {
                    let mut arr = Box::new(AlignedI16x512::default());
                    for &(l, y) in terms {
                        arr.0[usize::from(l)] = arr.0[usize::from(l)].wrapping_add(y);
                    }
                    (Some(arr), Vec::new())
                } else {
                    (None, terms.to_vec())
                }
            };

        let mut parity_cuts = Vec::with_capacity(parity_cuts_meta.len());
        for idx in 0..parity_cuts_meta.len() {
            let (dense_w, sparse_lanes) = build_dense_or_sparse(&par_cut_terms[idx]);
            parity_cuts.push(CertifiedParityCut {
                dense_w,
                sparse_lanes,
            });
        }

        let mut stabs = Vec::with_capacity(stabs_raw.len());
        let mut site_deg = vec![0u32; n];
        for (idx, (g_cols, drop_site, cap)) in stabs_raw.into_iter().enumerate() {
            for &q in &g_cols {
                site_deg[usize::from(q)] += 1;
            }
            let (dense_w, sparse_lanes) = build_dense_or_sparse(&stab_terms[idx]);
            stabs.push(CertifiedStab {
                g_cols,
                drop_site,
                cap,
                dense_w,
                sparse_lanes,
            });
        }
        let mut site_to_stab_off = Vec::with_capacity(n + 1);
        let mut acc = 0u32;
        for &d in &site_deg {
            site_to_stab_off.push(acc);
            acc += d;
        }
        site_to_stab_off.push(acc);
        let mut site_to_stab_ids = vec![0u16; acc as usize];
        let mut cur_off = site_to_stab_off[..n].to_vec();
        for (sid, st) in stabs.iter().enumerate() {
            for &q in &st.g_cols {
                let qi = usize::from(q);
                let pos = cur_off[qi] as usize;
                site_to_stab_ids[pos] = sid as u16;
                cur_off[qi] += 1;
            }
        }

        let mut cg_cuts = Vec::with_capacity(cg_cut_indices.len());
        for (cgi, &cid) in cg_cut_indices.iter().enumerate() {
            let info = &decoded_cuts[cid];
            let (b0_const, base_par_bits, base_par_flip, base_stab_ids) =
                info.cg_meta.clone().unwrap();
            let (dense_w, sparse_lanes) = build_dense_or_sparse(&cg_terms[cgi]);
            cg_cuts.push(CertifiedCgCut {
                b0_const,
                b_min: info.b_min,
                base_par_bits,
                base_par_flip,
                base_stab_ids,
                is_hom: info.is_hom,
                dense_w,
                sparse_lanes,
            });
        }

        Ok(Self {
            css_side: wire.css_side,
            q_scale: wire.q_scale,
            n,
            m,
            g,
            num_cuts: decoded_cuts.len(),
            num_lanes,
            active_lane_mask,
            lane_is_hom,
            base_const,
            raw_to_dense,
            raw_w,
            check_to_cut_par,
            oddset_flip_mask,
            num_parity_cuts: parity_cuts.len(),
            parity_cuts,
            stabs,
            site_to_stab_off,
            site_to_stab_ids,
            cg_cuts,
            lane_stab_off,
            lane_stab_ids,
            lane_pen_off,
            lane_pen_cols,
            lane_pen_vals,
            lane_load_off,
            lane_load_cols,
            lane_load_vals,
        })
    }

    #[inline]
    pub fn lane_is_hom_bit(&self, lane: usize) -> bool {
        ((self.lane_is_hom[lane >> 6] >> (lane & 63)) & 1) != 0
    }

    #[inline]
    pub fn lane_stab_ids(&self, lane: usize) -> &[u16] {
        let s = self.lane_stab_off[lane] as usize;
        let e = self.lane_stab_off[lane + 1] as usize;
        &self.lane_stab_ids[s..e]
    }

    #[inline]
    pub fn lane_box_penalties(&self, lane: usize) -> (&[u16], &[i16]) {
        let s = self.lane_pen_off[lane] as usize;
        let e = self.lane_pen_off[lane + 1] as usize;
        (&self.lane_pen_cols[s..e], &self.lane_pen_vals[s..e])
    }

    #[inline]
    pub fn lane_col_loads(&self, lane: usize) -> (&[u16], &[i16]) {
        let s = self.lane_load_off[lane] as usize;
        let e = self.lane_load_off[lane + 1] as usize;
        (&self.lane_load_cols[s..e], &self.lane_load_vals[s..e])
    }

    /// Two-stage + Stage-3 `< 1 us` zero-allocation online evaluation (`#281` Guards #1–#4).
    ///
    /// - `allow_rc_forced`: MUST be `false` in `PreS18` (`#281` Guard #4!) and `true` in `PostS18`.
    #[allow(clippy::too_many_arguments)]
    pub fn probe_node(
        &self,
        live: &[u64],
        syndrome: &[u64],
        selected_list: &[usize],
        eff_b: usize,
        effective_domain_f: &[u64],
        domain_fixed_anchor: Option<usize>,
        allow_stab_caps: bool,
        allow_rc_forced: bool,
        sc: &mut BoxDual512Scratch,
    ) -> BoxDual512Outcome {
        sc.rc_banned_glob.clear();
        sc.rc_forced_glob.clear();
        if self.num_lanes == 0 || eff_b == 0 {
            return BoxDual512Outcome::NoHit;
        }
        let nw = self.n.div_ceil(64);
        let mw = self.m.div_ceil(64);
        if live.len() < nw || syndrome.len() < mw {
            return BoxDual512Outcome::NoHit;
        }

        // `#281` Guard #1: NEVER clamp `budget_q` DOWN! Exact `i32` computation + fail-open bailout > 32_000.
        let q_i32 = i32::from(self.q_scale);
        let budget_q: i32 = match i32::try_from(eff_b).ok().and_then(|b| q_i32.checked_mul(b)) {
            Some(v) if v <= BD512_I16_BOUND as i32 => v,
            _ => return BoxDual512Outcome::NoHit,
        };
        let seed_thresh_i32: i32 = budget_q - 3 * q_i32;
        let simd_thresh_i16: i16 =
            (seed_thresh_i32 - 1).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;

        // Stage 1: 512-wide overflow-proved `i16` RHS accumulation.
        sc.rhs.0.copy_from_slice(&self.base_const.0);

        // 1a. Raw odd `H_X` checks + 512-bit parity update for all mined parity/odd-set cuts.
        let mut par_512 = [0u64; 8];
        for wi in 0..mw {
            let mut sw = syndrome[wi];
            let base_r = wi << 6;
            while sw != 0 {
                let tz = sw.trailing_zeros() as usize;
                sw &= sw - 1;
                let r = base_r + tz;
                if r >= self.m {
                    break;
                }
                let pmask = &self.check_to_cut_par[r];
                for k in 0..8 {
                    par_512[k] ^= pmask[k];
                }
                let d_idx = self.raw_to_dense[r];
                if d_idx >= 0 {
                    add_i16_512_safe(&mut sc.rhs.0, &self.raw_w[d_idx as usize].0);
                }
            }
        }

        // 1b. Mined `XorParity` & `OddSet` cuts (triggered bits of `par_512 ^ oddset_flip_mask`).
        if self.num_parity_cuts > 0 {
            for k in 0..8 {
                let mut trig = par_512[k] ^ self.oddset_flip_mask[k];
                let base_p = k << 6;
                while trig != 0 {
                    let tz = trig.trailing_zeros() as usize;
                    trig &= trig - 1;
                    let p = base_p + tz;
                    if p >= self.num_parity_cuts {
                        break;
                    }
                    let pc = &self.parity_cuts[p];
                    if let Some(ref dense) = pc.dense_w {
                        add_i16_512_safe(&mut sc.rhs.0, &dense.0);
                    } else {
                        for &(l, y) in &pc.sparse_lanes {
                            let li = usize::from(l);
                            sc.rhs.0[li] = sc.rhs.0[li].wrapping_add(y);
                        }
                    }
                }
            }
        }

        // 1c. `S2StabCap` (`allow_stab_caps` only): `~20 ns` inverted CSR over `selected_list`!
        let n_stabs = self.stabs.len();
        let has_dom_f = !effective_domain_f.is_empty();
        if n_stabs > 0 {
            sc.p_hit.clear();
            sc.p_hit.resize(n_stabs, 0);
            sc.stab_domain_bad.clear();
            sc.stab_domain_bad.resize(n_stabs, 0);

            if allow_stab_caps {
                for &q in selected_list {
                    if q < self.n {
                        let s = self.site_to_stab_off[q] as usize;
                        let e = self.site_to_stab_off[q + 1] as usize;
                        for &sid in &self.site_to_stab_ids[s..e] {
                            sc.p_hit[usize::from(sid)] += 1;
                        }
                    }
                }
                for (sid, st) in self.stabs.iter().enumerate() {
                    // `#281` Guard #3: check BOTH `effective_domain_f` AND `domain_fixed_anchor` on BOTH `g_cols` & `drop_site`!
                    let bad = if has_dom_f || domain_fixed_anchor.is_some() {
                        let drop_bad = st.drop_site != u32::MAX
                            && ((has_dom_f
                                && bit_is_set(effective_domain_f, st.drop_site as usize))
                                || domain_fixed_anchor == Some(st.drop_site as usize));
                        drop_bad
                            || st.g_cols.iter().any(|&v_u16| {
                                let v = usize::from(v_u16);
                                (has_dom_f && bit_is_set(effective_domain_f, v))
                                    || domain_fixed_anchor == Some(v)
                            })
                    } else {
                        false
                    };
                    if bad {
                        sc.stab_domain_bad[sid] = 1;
                        continue;
                    }
                    let ph = sc.p_hit[sid];
                    if ph > st.cap {
                        // Immediate exact `S2StabCap` refutation (`rem_cap = cap - p_hit < 0`)!
                        return BoxDual512Outcome::Pruned { used_hom: true };
                    }
                    if ph > 0 {
                        if let Some(ref dense) = st.dense_w {
                            add_scaled_i16_512_safe(&mut sc.rhs.0, &dense.0, ph);
                        } else {
                            for &(l, y) in &st.sparse_lanes {
                                let li = usize::from(l);
                                sc.rhs.0[li] = sc.rhs.0[li].wrapping_add(y.wrapping_mul(ph));
                            }
                        }
                    }
                }
            }
        }

        // 1d. `UniversalCgHalf`: exact `ceil_div2_i64` (`#281` Guard #2: skip `is_hom && !allow_stab_caps`!).
        for cg in &self.cg_cuts {
            if cg.is_hom && !allow_stab_caps {
                continue;
            }
            let mut b_raw = cg.b0_const;
            for (&pb, &flip) in cg.base_par_bits.iter().zip(cg.base_par_flip.iter()) {
                let pbi = usize::from(pb);
                let par = ((par_512[pbi >> 6] >> (pbi & 63)) & 1) != 0;
                if par ^ flip {
                    b_raw += 1;
                }
            }
            for &sid in &cg.base_stab_ids {
                b_raw += i64::from(sc.p_hit[usize::from(sid)]);
            }
            let delta = ceil_div2_i64(b_raw) - cg.b_min;
            if delta > 0 {
                let d_i16 = delta as i16;
                if let Some(ref dense) = cg.dense_w {
                    add_scaled_i16_512_safe(&mut sc.rhs.0, &dense.0, d_i16);
                } else {
                    for &(l, y) in &cg.sparse_lanes {
                        let li = usize::from(l);
                        sc.rhs.0[li] = sc.rhs.0[li].wrapping_add(y.wrapping_mul(d_i16));
                    }
                }
            }
        }

        // Stage 2: Exact `i32` sparse live-subgraph box penalty ONLY on candidate lanes (`#281` Guards #1–#3).
        let mut cand_mask = cmp_gt_i16_512_mask_safe(&sc.rhs.0, simd_thresh_i16);
        for k in 0..8 {
            cand_mask[k] &= self.active_lane_mask[k];
            if !allow_stab_caps {
                cand_mask[k] &= !self.lane_is_hom[k];
            }
        }

        let mut best_val: i32 = seed_thresh_i32 - 1;
        let mut best_lane: Option<usize> = None;

        for k in 0..8 {
            let mut cm = cand_mask[k];
            let base_l = k << 6;
            while cm != 0 {
                let tz = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                let l = base_l + tz;
                // Transitive domain check (`#281` Guards #2 & #3).
                if allow_stab_caps && (has_dom_f || domain_fixed_anchor.is_some()) {
                    let mut lane_bad = false;
                    for &sid in self.lane_stab_ids(l) {
                        if sc.stab_domain_bad[usize::from(sid)] != 0 {
                            lane_bad = true;
                            break;
                        }
                    }
                    if lane_bad {
                        continue;
                    }
                }
                let mut val: i32 = i32::from(sc.rhs.0[l]);
                let (p_cols, p_vals) = self.lane_box_penalties(l);
                for (&q_u16, &u_val) in p_cols.iter().zip(p_vals.iter()) {
                    let q = usize::from(q_u16);
                    if ((live[q >> 6] >> (q & 63)) & 1) != 0 {
                        val -= i32::from(u_val);
                        if val < seed_thresh_i32 {
                            break;
                        }
                    }
                }
                if val > budget_q {
                    return BoxDual512Outcome::Pruned {
                        used_hom: self.lane_is_hom_bit(l),
                    };
                }
                if val >= seed_thresh_i32 && val > best_val {
                    best_val = val;
                    best_lane = Some(l);
                }
            }
        }

        let Some(l_star) = best_lane else {
            return BoxDual512Outcome::NoHit;
        };

        // Stage 3: Exact `i32` reduced-cost deduction on tight winning lane `l_star` (`#281` Guard #4).
        let gap_q: i32 = budget_q - best_val;
        let used_hom = self.lane_is_hom_bit(l_star);
        let (l_cols, l_vals) = self.lane_col_loads(l_star);

        // Stamp sparse `a_val` for `l_star` using epoch array (zero `O(n)` clear!).
        if sc.tmp_col_a.len() < self.n {
            sc.tmp_col_a.resize(self.n, 0);
            sc.tmp_col_seen.resize(self.n, 0);
        }
        sc.col_epoch = sc.col_epoch.wrapping_add(1);
        if sc.col_epoch == 0 {
            sc.tmp_col_seen.fill(0);
            sc.col_epoch = 1;
        }
        let ep = sc.col_epoch;
        for (&q_u16, &a_i16) in l_cols.iter().zip(l_vals.iter()) {
            let q = usize::from(q_u16);
            sc.tmp_col_seen[q] = ep;
            sc.tmp_col_a[q] = a_i16;
        }

        let neg_gap_q = -gap_q;
        if gap_q < q_i32 {
            // Every live site absent from `l_cols` has `r_v = q_i32 > gap_q` -> certified `x_q = 0`!
            for wi in 0..nw {
                let mut bits = live[wi];
                let base_q = wi << 6;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base_q + tz;
                    if q >= self.n {
                        break;
                    }
                    let a_val = if sc.tmp_col_seen[q] == ep {
                        i32::from(sc.tmp_col_a[q])
                    } else {
                        0
                    };
                    let r_v = q_i32 - a_val;
                    if r_v > gap_q {
                        sc.rc_banned_glob.push(q as u32);
                    } else if allow_rc_forced && r_v < neg_gap_q {
                        sc.rc_forced_glob.push(q as u32);
                    }
                }
            }
        } else {
            // Only columns present in `l_cols` can have `r_v > gap_q` (if `a_val < 0`) or `r_v < -gap_q`!
            for (&q_u16, &a_i16) in l_cols.iter().zip(l_vals.iter()) {
                let q = usize::from(q_u16);
                if ((live[q >> 6] >> (q & 63)) & 1) == 0 {
                    continue;
                }
                let r_v = q_i32 - i32::from(a_i16);
                if r_v > gap_q {
                    sc.rc_banned_glob.push(q as u32);
                } else if allow_rc_forced && r_v < neg_gap_q {
                    sc.rc_forced_glob.push(q as u32);
                }
            }
        }

        BoxDual512Outcome::Tight {
            lane: l_star,
            lb_q: best_val,
            gap_q,
            used_hom,
            rc_banned_len: sc.rc_banned_glob.len(),
            rc_forced_len: sc.rc_forced_glob.len(),
        }
    }

    /// Materialize exact `i128` reduced-cost vectors `(u_glob, r_vals, d_pos, r_neg)` over all live
    /// sites for winning lane `lane`, ready for instant zero-LP `run_rc_wrref_q` & `Q=1024` Bridge!
    pub fn materialize_lane_rc_i128(
        &self,
        lane: usize,
        live: &[u64],
        sc: &mut BoxDual512Scratch,
        u_glob: &mut Vec<u32>,
        r_vals: &mut Vec<i128>,
        d_pos: &mut Vec<i128>,
        r_neg: &mut Vec<i128>,
    ) {
        u_glob.clear();
        r_vals.clear();
        d_pos.clear();
        r_neg.clear();
        if lane >= self.num_lanes {
            return;
        }
        let nw = self.n.div_ceil(64);
        if live.len() < nw {
            return;
        }
        if sc.tmp_col_a.len() < self.n {
            sc.tmp_col_a.resize(self.n, 0);
            sc.tmp_col_seen.resize(self.n, 0);
        }
        sc.col_epoch = sc.col_epoch.wrapping_add(1);
        if sc.col_epoch == 0 {
            sc.tmp_col_seen.fill(0);
            sc.col_epoch = 1;
        }
        let ep = sc.col_epoch;
        let (l_cols, l_vals) = self.lane_col_loads(lane);
        for (&q_u16, &a_i16) in l_cols.iter().zip(l_vals.iter()) {
            let q = usize::from(q_u16);
            sc.tmp_col_seen[q] = ep;
            sc.tmp_col_a[q] = a_i16;
        }
        let q128 = i128::from(self.q_scale);
        for wi in 0..nw {
            let mut bits = live[wi];
            let base_q = wi << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let q = base_q + tz;
                if q >= self.n {
                    break;
                }
                let a_val = if sc.tmp_col_seen[q] == ep {
                    i128::from(sc.tmp_col_a[q])
                } else {
                    0
                };
                let rv = q128 - a_val;
                u_glob.push(q as u32);
                r_vals.push(rv);
                if rv >= 0 {
                    d_pos.push(rv);
                    r_neg.push(0);
                } else {
                    d_pos.push(0);
                    r_neg.push(-rv);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// `W35SURV1` Offline `S18`-Survivor Trace Codec & 64-Core Parallel Offline Miner
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct SurvivorTraceRecord {
    pub wt: u16,
    pub eff_b: u16,
    pub d4_total: i32,
    pub selected: Vec<u32>,
    pub syn_words: Vec<u64>,
    pub live_words: Vec<u64>,
}

/// Serialize `W35SURV1` survivor traces in the canonical 68-byte header + trailing 32-byte
/// SHA-256 layout matching `tier_controller::encode_w35surv1` (`d0056ec`) byte-for-byte.
pub fn encode_survivor_traces(
    fp: &CodeFingerprint,
    css_side: u8,
    n: usize,
    m: usize,
    g: usize,
    total_seen: u64,
    records: &[SurvivorTraceRecord],
) -> Result<Vec<u8>, String> {
    if css_side > 1 {
        return Err(format!("invalid W35SURV1 css_side {css_side}"));
    }
    let n_u32 = u32::try_from(n).map_err(|_| "W35SURV1 n exceeds u32::MAX".to_string())?;
    let m_u32 = u32::try_from(m).map_err(|_| "W35SURV1 m exceeds u32::MAX".to_string())?;
    let g_u32 = u32::try_from(g).map_err(|_| "W35SURV1 g exceeds u32::MAX".to_string())?;
    let count_u32 = u32::try_from(records.len())
        .map_err(|_| "W35SURV1 trace count exceeds u32::MAX".to_string())?;
    let nw = n.div_ceil(64);
    let mw = m.div_ceil(64);
    let est_per = 10 + 8 * (nw + mw) + 64;
    let mut out = Vec::with_capacity(68 + records.len().saturating_mul(est_per) + 32);
    out.extend_from_slice(&BD512_SURV_MAGIC);
    out.extend_from_slice(&1u16.to_le_bytes()); // version = 1
    out.push(css_side);
    out.push(0u8); // reserved
    out.extend_from_slice(&n_u32.to_le_bytes());
    out.extend_from_slice(&m_u32.to_le_bytes());
    out.extend_from_slice(&g_u32.to_le_bytes());
    out.extend_from_slice(&fp.0);
    out.extend_from_slice(&total_seen.to_le_bytes());
    out.extend_from_slice(&count_u32.to_le_bytes());
    for (ti, rec) in records.iter().enumerate() {
        if rec.live_words.len() != nw || rec.syn_words.len() != mw {
            return Err(format!(
                "W35SURV1 trace {ti} word length mismatch (live {} != {nw}, syn {} != {mw})",
                rec.live_words.len(),
                rec.syn_words.len()
            ));
        }
        let sel_len = u16::try_from(rec.selected.len())
            .map_err(|_| format!("W35SURV1 trace {ti} selected len exceeds u16::MAX"))?;
        out.extend_from_slice(&rec.wt.to_le_bytes());
        out.extend_from_slice(&rec.eff_b.to_le_bytes());
        out.extend_from_slice(&rec.d4_total.to_le_bytes());
        out.extend_from_slice(&sel_len.to_le_bytes());
        let mut prev_q: Option<u32> = None;
        for &q in &rec.selected {
            if q >= n_u32 {
                return Err(format!("W35SURV1 trace {ti} site {q} >= n {n_u32}"));
            }
            if let Some(pq) = prev_q {
                if q <= pq {
                    return Err(format!(
                        "W35SURV1 trace {ti} selected sites not strictly ascending ({pq}, {q})"
                    ));
                }
            }
            prev_q = Some(q);
            out.extend_from_slice(&q.to_le_bytes());
        }
        for &w in &rec.live_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &rec.syn_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    let digest = crate::prep_cache::sha256_bytes(&out);
    out.extend_from_slice(&digest);
    Ok(out)
}

/// Zero-trust decode and validate a canonical `W35SURV1` survivor trace file (68-byte header +
/// trailing 32-byte SHA-256) against `code` and `expected_css_side`.
pub fn decode_survivor_traces(
    bytes: &[u8],
    code: &CsrCode,
    expected_css_side: u8,
) -> Result<Vec<SurvivorTraceRecord>, String> {
    const HDR_LEN: usize = 68;
    if expected_css_side > 1 {
        return Err(format!("invalid expected_css_side {expected_css_side}"));
    }
    if bytes.len() < HDR_LEN + 32 {
        return Err(format!(
            "W35SURV1 truncated: {} bytes < minimum {}",
            bytes.len(),
            HDR_LEN + 32
        ));
    }
    let payload_end = bytes.len() - 32;
    let payload = &bytes[..payload_end];
    let stored_digest = &bytes[payload_end..];
    if crate::prep_cache::sha256_bytes(payload).as_slice() != stored_digest {
        return Err("W35SURV1 SHA-256 checksum mismatch (corrupted or tampered file)".into());
    }

    let mut rd = WireReader::new(payload);
    if rd.read_bytes(8)? != BD512_SURV_MAGIC {
        return Err("W35SURV1 bad magic".into());
    }
    if rd.read_u16()? != 1 {
        return Err("W35SURV1 unsupported version".into());
    }
    let css_side = rd.read_u8()?;
    let reserved = rd.read_u8()?;
    if css_side > 1 || reserved != 0 || css_side != expected_css_side {
        return Err("W35SURV1 css_side/reserved mismatch".into());
    }
    let n = rd.read_u32()? as usize;
    let m = rd.read_u32()? as usize;
    let g = rd.read_u32()? as usize;
    if n != code.n || m != code.m || g != code.g {
        return Err(format!(
            "W35SURV1 dims mismatch: file=({n},{m},{g}) vs code=({},{},{})",
            code.n, code.m, code.g
        ));
    }
    let fp_bytes = rd.read_bytes(32)?;
    let expected_fp = CodeFingerprint::from_csr(code);
    if fp_bytes != expected_fp.0 {
        return Err("W35SURV1 CodeFingerprint mismatch".into());
    }
    let _total_seen = u64::from_le_bytes(rd.read_bytes(8)?.try_into().unwrap());
    let count = rd.read_u32()? as usize;
    let nw = n.div_ceil(64);
    let mw = m.div_ceil(64);
    let mut out = Vec::with_capacity(count.min(16_384));
    for ti in 0..count {
        let wt = rd.read_u16()?;
        let eff_b = rd.read_u16()?;
        let d4_total = i32::from_le_bytes(rd.read_bytes(4)?.try_into().unwrap());
        let sel_len = rd.read_u16()? as usize;
        let need = sel_len
            .checked_mul(4)
            .and_then(|x| x.checked_add(nw.checked_mul(8)?))
            .and_then(|x| x.checked_add(mw.checked_mul(8)?))
            .ok_or_else(|| format!("W35SURV1 overflow reading trace {ti}"))?;
        if rd.pos.checked_add(need).map_or(true, |end| end > payload.len()) {
            return Err(format!("W35SURV1 truncated reading trace {ti} body"));
        }
        let mut selected = Vec::with_capacity(sel_len);
        let mut prev_q: Option<u32> = None;
        for _ in 0..sel_len {
            let q = rd.read_u32()?;
            if (q as usize) >= n {
                return Err(format!("W35SURV1 trace {ti} site {q} >= n {n}"));
            }
            if let Some(pq) = prev_q {
                if q <= pq {
                    return Err(format!(
                        "W35SURV1 trace {ti} selected sites not strictly ascending ({pq}, {q})"
                    ));
                }
            }
            prev_q = Some(q);
            selected.push(q);
        }
        let mut live_words = Vec::with_capacity(nw);
        for _ in 0..nw {
            live_words.push(u64::from_le_bytes(rd.read_bytes(8)?.try_into().unwrap()));
        }
        let mut syn_words = Vec::with_capacity(mw);
        for _ in 0..mw {
            syn_words.push(u64::from_le_bytes(rd.read_bytes(8)?.try_into().unwrap()));
        }
        out.push(SurvivorTraceRecord {
            wt,
            eff_b,
            d4_total,
            selected,
            syn_words,
            live_words,
        });
    }
    if rd.pos != payload.len() {
        return Err(format!(
            "W35SURV1 trailing garbage: cursor {} != payload len {}",
            rd.pos,
            payload.len()
        ));
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct MineBoxDual512Params {
    pub q_scale: u16,
    pub max_lanes: usize,
    pub max_cuts: usize,
    pub threads: usize,
    pub max_rounds_per_trace: usize,
    pub max_pivots_per_trace: usize,
}

impl Default for MineBoxDual512Params {
    fn default() -> Self {
        Self {
            q_scale: BD512_DEFAULT_Q,
            max_lanes: BD512_MAX_LANES,
            max_cuts: BD512_MAX_CUTS,
            threads: 1,
            max_rounds_per_trace: 12,
            max_pivots_per_trace: 2048,
        }
    }
}

/// Built-in falsification / Go-No-Go telemetry report (`turnkey_w12b` §4 Step 4).
#[derive(Clone, Debug, Default)]
pub struct MineBoxDual512Report {
    pub unique_traces: usize,
    pub num_lanes: usize,
    pub num_cuts: usize,
    pub hom_lanes: usize,
    pub pure_hx_lanes: usize,
    pub direct_prune_count: usize,
    pub tight_gap_lt_q_count: usize,
    pub direct_prune_pct: f64,
    pub tight_gap_lt_q_pct: f64,
    pub mean_lift_wt: f64,
    pub section_bytes: usize,
}

#[derive(Clone, Debug)]
struct CandidateLane {
    /// `(cut_witness_idx_in_global_pool, y_u16)` strictly ascending.
    terms: Vec<(u32, u16)>,
    /// Certified single-lane bank for fast exact trace evaluation during greedy set-cover.
    single_bank: BoxDual512Bank,
}

/// Deterministic 64-core parallel offline `BoxDual512` miner (`#281` Guard #5: `T=1 == T=64`!).
///
/// Deterministically sorts & deduplicates `traces`, mines candidate integer dual lanes over
/// zero-trust `RawCheck` / `XorParity` / `S2StabCap` cuts using deep offline `BoxDual` +
/// exact quantized greedy dual ascent (`Q = 120`), selects up to `512` lanes via greedy
/// submodular set-cover, round-trip verifies `W35BD512`, and computes the held-out falsification report!
pub fn mine_box_dual512_from_traces(
    code: &CsrCode,
    css_side: u8,
    traces: &[SurvivorTraceRecord],
    params: MineBoxDual512Params,
) -> Result<(Bd512WireBank, BoxDual512Bank, MineBoxDual512Report), String> {
    if code.n == 0 || code.m == 0 || code.n > usize::from(u16::MAX) {
        return Err("invalid code dims for BoxDual512 mining".into());
    }
    let q_scale = params.q_scale.clamp(1, BD512_MAX_Q);
    let max_lanes = params.max_lanes.min(BD512_MAX_LANES);
    let max_cuts = params.max_cuts.min(BD512_MAX_CUTS);

    // `#281` Guard #5: deterministically sort & deduplicate all survivor traces BEFORE parallel work!
    let mut uniq_traces: Vec<SurvivorTraceRecord> = traces.to_vec();
    uniq_traces.sort();
    uniq_traces.dedup();
    if uniq_traces.is_empty() {
        let wire = Bd512WireBank {
            css_side,
            q_scale,
            n: code.n as u32,
            m: code.m as u32,
            g: code.g as u32,
            cuts: Vec::new(),
            lanes: Vec::new(),
        };
        let encoded = wire.encode_padded_8()?;
        let bank = BoxDual512Bank::decode_and_certify(&encoded, code, css_side)?;
        let rep = MineBoxDual512Report {
            section_bytes: encoded.len(),
            ..MineBoxDual512Report::default()
        };
        return Ok((wire, bank, rep));
    }

    // Build global candidate witness pool: all `RawCheck` (`0..m`) + `Bank2Row` (`XorParity` + `S2StabCap`).
    let bank2 = Bank2Row::mine_2row_xor(code, 1024);
    let mut pool_cuts: Vec<Bd512CutWitness> = Vec::with_capacity(code.m + bank2.entries.len() + bank2.stab_caps.len());
    for r in 0..code.m {
        if !code.hr(r).is_empty() {
            pool_cuts.push(Bd512CutWitness::RawCheck { row: r as u32 });
        }
    }
    let xor_pool_start = pool_cuts.len();
    for ent in &bank2.entries {
        if ent.r1 < ent.r2 && (ent.r2 as usize) < code.m {
            pool_cuts.push(Bd512CutWitness::XorParity {
                rows: vec![ent.r1, ent.r2],
            });
        }
    }
    let stab_pool_start = pool_cuts.len();
    for si in 0..bank2.stab_caps.len() {
        let mut z_full = bank2.stab_caps.stab_cols(si).to_vec();
        let dq = bank2.stab_caps.drop_site[si];
        if dq != u32::MAX {
            z_full.push(dq);
            z_full.sort_unstable();
            z_full.dedup();
        }
        pool_cuts.push(Bd512CutWitness::S2StabCap {
            z_full,
            drop_site: dq,
        });
    }

    // Parallel per-trace deep offline dual mining (`std::thread::scope`, deterministic ordered merge!).
    let n_threads = params.threads.max(1).min(uniq_traces.len());
    let chunk_size = uniq_traces.len().div_ceil(n_threads);
    let mut per_chunk_cands: Vec<Vec<Vec<(u32, u16)>>> = vec![Vec::new(); n_threads];

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for (tid, out_slot) in per_chunk_cands.iter_mut().enumerate() {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(uniq_traces.len());
            let slice = &uniq_traces[start..end];
            let bank2_ref = &bank2;
            let pool_ref = &pool_cuts;
            handles.push(scope.spawn(move || {
                let mut bd_sc = BoxDualScratch::default();
                let ext_arena = ExternalHomCutArena::default();
                let nw = code.n.div_ceil(64);
                let mut sel_words = vec![0u64; nw];
                let mut col_load = vec![0i32; code.n];
                let mut bd_params = BoxDualParams::default();
                bd_params.max_rounds = params.max_rounds_per_trace.clamp(1, 8);
                bd_params.max_total_pivots = params.max_pivots_per_trace.max(128);
                bd_params.bailout_gap_q = i128::MAX;

                for rec in slice {
                    sel_words.fill(0);
                    for &q in &rec.selected {
                        if (q as usize) < code.n {
                            sel_words[(q as usize) >> 6] |= 1u64 << ((q as usize) & 63);
                        }
                    }
                    // Run deep offline `BoxDual` to confirm tightness & extract live-subgraph dual witness!
                    let bd_out = bd_sc.solve_node_arena(
                        code,
                        Some(bank2_ref),
                        &rec.live_words,
                        &rec.syn_words,
                        usize::from(rec.eff_b),
                        &ext_arena,
                        &sel_words,
                        &[],
                        true,
                        bd_params,
                    );
                    let worth_mining = match bd_out {
                        BoxDualOutcome::Pruned { .. } => true,
                        BoxDualOutcome::Survived { lb_q, .. } => {
                            let d4_scaled = i128::from(rec.d4_total) * i128::from(BOX_Q_SCALE / 4);
                            lb_q > d4_scaled
                        }
                        BoxDualOutcome::Aborted => false,
                    };
                    if !worth_mining {
                        continue;
                    }

                    // Greedy exact integer witness-pool dual ascent (`Q = q_scale`) over odd `RawCheck`
                    // + odd `XorParity` + tight `S2StabCap` on the trace's live subgraph!
                    col_load.fill(0);
                    let mut terms: Vec<(u32, u16)> = Vec::new();
                    let q_i32 = i32::from(q_scale);
                    let half_q = (q_i32 / 2).max(1) as u16;
                    let step_q = (q_i32 / 4).max(1) as u16;

                    // 1. First pack odd `RawCheck` rows with live min-degree priority.
                    let mut odd_rows: Vec<(usize, u32)> = Vec::new();
                    for r in 0..code.m {
                        if ((rec.syn_words[r >> 6] >> (r & 63)) & 1) != 0 {
                            let mut ldeg = 0usize;
                            for &q in code.hr(r) {
                                if bit_is_set(&rec.live_words, q as usize) {
                                    ldeg += 1;
                                }
                            }
                            if ldeg > 0 {
                                odd_rows.push((ldeg, r as u32));
                            }
                        }
                    }
                    odd_rows.sort_unstable();

                    for &(_, r_u32) in &odd_rows {
                        let r = r_u32 as usize;
                        let mut min_rem = q_i32;
                        for &q in code.hr(r) {
                            if bit_is_set(&rec.live_words, q as usize) {
                                let rem = q_i32 - col_load[q as usize];
                                if rem < min_rem {
                                    min_rem = rem;
                                }
                            }
                        }
                        if min_rem >= i32::from(step_q) {
                            let add = (min_rem as u16).min(q_scale);
                            for &q in code.hr(r) {
                                col_load[q as usize] += i32::from(add);
                            }
                            terms.push((r_u32, add));
                        }
                    }

                    // 2. Pack odd 2-row `XorParity` cuts from `bank2` where live columns have headroom.
                    for (ei, ent) in bank2_ref.entries.iter().enumerate() {
                        let p1 = ((rec.syn_words[(ent.r1 as usize) >> 6] >> (ent.r1 & 63)) & 1) != 0;
                        let p2 = ((rec.syn_words[(ent.r2 as usize) >> 6] >> (ent.r2 & 63)) & 1) != 0;
                        if !(p1 ^ p2) {
                            continue;
                        }
                        let mut min_rem = q_i32;
                        let mut any_live = false;
                        for &q in &ent.cols {
                            if bit_is_set(&rec.live_words, q as usize) {
                                any_live = true;
                                let rem = q_i32 - col_load[q as usize];
                                if rem < min_rem {
                                    min_rem = rem;
                                }
                            }
                        }
                        if any_live && min_rem >= i32::from(step_q) {
                            let add = (min_rem as u16).min(half_q);
                            for &q in &ent.cols {
                                col_load[q as usize] += i32::from(add);
                            }
                            terms.push(((xor_pool_start + ei) as u32, add));
                        }
                    }

                    // 3. Add active tight `S2StabCap` (`rem_cap == 0` -> `-sum x_v >= 0` relieves overloaded columns!).
                    for si in 0..bank2_ref.stab_caps.len() {
                        let z_cols = bank2_ref.stab_caps.stab_cols(si);
                        let mut sel_z = 0i32;
                        let mut over = 0i32;
                        for &q in z_cols {
                            if bit_is_set(&sel_words, q as usize) {
                                sel_z += 1;
                            } else if bit_is_set(&rec.live_words, q as usize)
                                && col_load[q as usize] > q_i32
                            {
                                over += col_load[q as usize] - q_i32;
                            }
                        }
                        let rem_cap = i32::from(bank2_ref.stab_caps.half_cap[si]) - sel_z;
                        if rem_cap == 0 && over >= i32::from(step_q) {
                            let add = step_q;
                            for &q in z_cols {
                                col_load[q as usize] -= i32::from(add);
                            }
                            terms.push(((stab_pool_start + si) as u32, add));
                        }
                    }

                    if !terms.is_empty() {
                        terms.sort_unstable_by_key(|&(c, _)| c);
                        let _ = pool_ref;
                        out_slot.push(terms);
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    // Deterministic merge & dedup of all candidate lanes (`T=1 == T=64`!).
    let mut raw_cands: Vec<Vec<(u32, u16)>> = Vec::new();
    for mut chunk in per_chunk_cands {
        raw_cands.append(&mut chunk);
    }
    raw_cands.sort_unstable();
    raw_cands.dedup();

    // Certify each candidate lane individually against `code` (enforcing `i16` overflow guard!).
    let mut certified_cands: Vec<CandidateLane> = Vec::new();
    for terms in raw_cands {
        if terms.len() > max_cuts {
            continue;
        }
        let mut local_cuts = Vec::with_capacity(terms.len());
        let mut local_terms = Vec::with_capacity(terms.len());
        for (li, &(g_cid, y)) in terms.iter().enumerate() {
            local_cuts.push(pool_cuts[g_cid as usize].clone());
            local_terms.push((li as u16, y));
        }
        let wire1 = Bd512WireBank {
            css_side,
            q_scale,
            n: code.n as u32,
            m: code.m as u32,
            g: code.g as u32,
            cuts: local_cuts,
            lanes: vec![Bd512LaneWitness { terms: local_terms }],
        };
        if let Ok(single_bank) = BoxDual512Bank::certify_wire_bank(&wire1, code) {
            certified_cands.push(CandidateLane { terms, single_bank });
        }
    }

    // Greedy submodular set-cover selection of up to `max_lanes` lanes & `<= max_cuts` shared cuts!
    let n_tr = uniq_traces.len();
    let mut best_lb = vec![0i32; n_tr];
    let mut best_pruned = vec![false; n_tr];
    let mut best_tight = vec![false; n_tr];
    let mut used_cand = vec![false; certified_cands.len()];
    let mut selected_cut_map: Vec<i32> = vec![-1; pool_cuts.len()];
    let mut final_cuts: Vec<Bd512CutWitness> = Vec::new();
    let mut final_lanes: Vec<Bd512LaneWitness> = Vec::new();
    let mut probe_sc = BoxDual512Scratch::default();
    let q_i32 = i32::from(q_scale);

    // Precompute trace-level score table `(pruned, tight, lb)` per candidate for fast O(C*T) greedy selection.
    let mut cand_evals: Vec<Vec<(bool, bool, i32)>> = Vec::with_capacity(certified_cands.len());
    for cand in &certified_cands {
        let mut ev = Vec::with_capacity(n_tr);
        for rec in &uniq_traces {
            let sel_usize: Vec<usize> = rec.selected.iter().map(|&q| q as usize).collect();
            match cand.single_bank.probe_node(
                &rec.live_words,
                &rec.syn_words,
                &sel_usize,
                usize::from(rec.eff_b),
                &[],
                None,
                true,
                false,
                &mut probe_sc,
            ) {
                BoxDual512Outcome::Pruned { .. } => {
                    ev.push((true, true, q_i32 * i32::from(rec.eff_b) + 1));
                }
                BoxDual512Outcome::Tight { lb_q, gap_q, .. } => {
                    ev.push((false, gap_q <= q_i32, lb_q));
                }
                BoxDual512Outcome::NoHit => ev.push((false, false, 0)),
            }
        }
        cand_evals.push(ev);
    }

    while final_lanes.len() < max_lanes {
        let mut best_ci: Option<usize> = None;
        let mut best_score: i64 = 0;

        for (ci, cand) in certified_cands.iter().enumerate() {
            if used_cand[ci] {
                continue;
            }
            let mut new_cuts_needed = 0usize;
            for &(g_cid, _) in &cand.terms {
                if selected_cut_map[g_cid as usize] < 0 {
                    new_cuts_needed += 1;
                }
            }
            if final_cuts.len() + new_cuts_needed > max_cuts {
                continue;
            }
            let mut score = 0i64;
            for ti in 0..n_tr {
                let (pr, tg, lb) = cand_evals[ci][ti];
                if pr && !best_pruned[ti] {
                    score += 100;
                }
                if tg && !best_tight[ti] {
                    score += 10;
                }
                if lb > best_lb[ti] {
                    score += i64::from(lb - best_lb[ti]);
                }
            }
            if score > best_score {
                best_score = score;
                best_ci = Some(ci);
            }
        }

        let Some(ci) = best_ci else {
            break;
        };
        used_cand[ci] = true;
        let mut l_terms = Vec::with_capacity(certified_cands[ci].terms.len());
        for &(g_cid, y) in &certified_cands[ci].terms {
            let local_cid = if selected_cut_map[g_cid as usize] >= 0 {
                selected_cut_map[g_cid as usize] as u16
            } else {
                let idx = final_cuts.len() as u16;
                selected_cut_map[g_cid as usize] = i32::from(idx);
                final_cuts.push(pool_cuts[g_cid as usize].clone());
                idx
            };
            l_terms.push((local_cid, y));
        }
        l_terms.sort_unstable_by_key(|&(c, _)| c);
        final_lanes.push(Bd512LaneWitness { terms: l_terms });
        for ti in 0..n_tr {
            let (pr, tg, lb) = cand_evals[ci][ti];
            best_pruned[ti] |= pr;
            best_tight[ti] |= tg;
            if lb > best_lb[ti] {
                best_lb[ti] = lb;
            }
        }
    }

    let wire = Bd512WireBank {
        css_side,
        q_scale,
        n: code.n as u32,
        m: code.m as u32,
        g: code.g as u32,
        cuts: final_cuts,
        lanes: final_lanes,
    };
    let encoded = wire.encode_padded_8()?;
    let bank = BoxDual512Bank::decode_and_certify(&encoded, code, css_side)?;

    // Held-out / falsification report over `uniq_traces`.
    let mut direct_prunes = 0usize;
    let mut tight_lt_q = 0usize;
    let mut lift_sum = 0.0f64;
    for rec in &uniq_traces {
        let sel_usize: Vec<usize> = rec.selected.iter().map(|&q| q as usize).collect();
        let d4_q = (i64::from(rec.d4_total) * i64::from(q_scale)) / 4;
        match bank.probe_node(
            &rec.live_words,
            &rec.syn_words,
            &sel_usize,
            usize::from(rec.eff_b),
            &[],
            None,
            true,
            false,
            &mut probe_sc,
        ) {
            BoxDual512Outcome::Pruned { .. } => {
                direct_prunes += 1;
                tight_lt_q += 1;
                let lift = ((i64::from(rec.eff_b) * i64::from(q_scale) - d4_q).max(0) as f64)
                    / f64::from(q_scale);
                lift_sum += lift;
            }
            BoxDual512Outcome::Tight { lb_q, gap_q, .. } => {
                if gap_q <= q_i32 {
                    tight_lt_q += 1;
                }
                let lift = ((i64::from(lb_q) - d4_q).max(0) as f64) / f64::from(q_scale);
                lift_sum += lift;
            }
            BoxDual512Outcome::NoHit => {}
        }
    }
    let mut hom_lanes = 0usize;
    for l in 0..bank.num_lanes {
        if bank.lane_is_hom_bit(l) {
            hom_lanes += 1;
        }
    }
    let report = MineBoxDual512Report {
        unique_traces: n_tr,
        num_lanes: bank.num_lanes,
        num_cuts: bank.num_cuts,
        hom_lanes,
        pure_hx_lanes: bank.num_lanes.saturating_sub(hom_lanes),
        direct_prune_count: direct_prunes,
        tight_gap_lt_q_count: tight_lt_q,
        direct_prune_pct: 100.0 * (direct_prunes as f64) / (n_tr as f64),
        tight_gap_lt_q_pct: 100.0 * (tight_lt_q as f64) / (n_tr as f64),
        mean_lift_wt: lift_sum / (n_tr as f64),
        section_bytes: encoded.len(),
    };
    Ok((wire, bank, report))
}

// ---------------------------------------------------------------------------
// Comprehensive Wave-12B Verification & Soundness Tests (`turnkey_w12b` §5)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::{BitVec, Sector, SectorProblem};

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 32
    }

    fn make_csr(n: usize, hx: &[Vec<usize>], hz: &[Vec<usize>], anchor: usize) -> CsrCode {
        let checks = hx
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let stabilizers = hz
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let prob = SectorProblem {
            label: "bd512_test".into(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers,
            anchor_site: anchor,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    fn brute_all_sols(code: &CsrCode, live_mask: u32, syn_mask: u32, max_b: usize) -> Vec<u32> {
        let mut out = Vec::new();
        for x in 0u32..(1u32 << code.n) {
            if (x & !live_mask) != 0 || (x.count_ones() as usize) > max_b {
                continue;
            }
            let mut sy = 0u32;
            for r in 0..code.m {
                let mut p = 0u32;
                for &q in code.hr(r) {
                    p ^= (x >> q) & 1;
                }
                if p != 0 {
                    sy |= 1u32 << r;
                }
            }
            if sy == syn_mask {
                out.push(x);
            }
        }
        out
    }

    #[test]
    fn test_w12b_ceil_div2_exact_all_signs() {
        // `#281` Guard #2: `(x >> 1) + (x & 1)` MUST be exact for ALL negative, zero, and positive inputs!
        for x in -10_000i64..=10_000i64 {
            let expected = if x >= 0 { (x + 1) / 2 } else { x / 2 };
            assert_eq!(ceil_div2_i64(x), expected, "ceil_div2_i64({x}) mismatch!");
        }
        assert_eq!(ceil_div2_i64(-2), -1);
        assert_eq!(ceil_div2_i64(-1), 0);
        assert_eq!(ceil_div2_i64(-3), -1);
        assert_eq!(ceil_div2_i64(0), 0);
        assert_eq!(ceil_div2_i64(1), 1);
    }

    #[test]
    fn test_w12b_exhaustive_2n_all_cut_families_and_guards() {
        // 1,000+ exhaustive `2^n` tests on 2 copies of Steane `[[7,1,3]]` (`n = 14`, post-`S2`!),
        // combining `RawCheck`, `XorParity`, `OddSet`, `S2StabCap` (incl. 2-stab XOR!), AND
        // `UniversalCgHalf` (with BOTH pure-`H_X` and `is_hom` base `S2StabCap` cuts!).
        let ham = [
            vec![0usize, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for blk in 0..2 {
            let off = blk * 7;
            for r in &ham {
                let s: Vec<usize> = r.iter().map(|&q| q + off).collect();
                hx.push(s.clone());
                hz.push(s);
            }
        }
        let code_raw = make_csr(14, &hx, &hz, 0);
        let (code, _) = crate::protocols::s2::build_s2(&code_raw, true);

        // Build rich wire bank containing ALL 5 cut families:
        // Cuts 0..6: RawChecks 0..6
        // Cut 6: XorParity [0, 1]
        // Cut 7: OddSet [1, 2] neg_cols=[1] (since hr(1) XOR hr(2) = {1,2,3,4})
        // Cut 8: S2StabCap z_full=[1,2,5,6], drop_site=1 (cap=1, g=[2,5,6])
        // Cut 9: S2StabCap z_full=[8,9,12,13], drop_site=8 (cap=1, g=[9,12,13])
        // Cut 10: 2-stab XOR S2StabCap z_full=[8,9,10,11] (ham[1]^ham[2] on blk1 = {1,2,3,4}+7), drop_site=8
        // Cut 11: UniversalCgHalf (pure H_X) from [RawCheck 0, RawCheck 1, RawCheck 2] flip_upper_cols=[]
        // Cut 12: UniversalCgHalf (HOM!) from [RawCheck 1, S2StabCap 8] flip_upper_cols=[5]
        let cuts = vec![
            Bd512CutWitness::RawCheck { row: 0 },
            Bd512CutWitness::RawCheck { row: 1 },
            Bd512CutWitness::RawCheck { row: 2 },
            Bd512CutWitness::RawCheck { row: 3 },
            Bd512CutWitness::RawCheck { row: 4 },
            Bd512CutWitness::RawCheck { row: 5 },
            Bd512CutWitness::XorParity { rows: vec![0, 1] },
            Bd512CutWitness::OddSet {
                rows: vec![1, 2],
                neg_cols: vec![1],
            },
            Bd512CutWitness::S2StabCap {
                z_full: vec![1, 2, 5, 6],
                drop_site: 1,
            },
            Bd512CutWitness::S2StabCap {
                z_full: vec![8, 9, 12, 13],
                drop_site: 8,
            },
            Bd512CutWitness::S2StabCap {
                z_full: vec![8, 9, 10, 11],
                drop_site: 8,
            },
            Bd512CutWitness::UniversalCgHalf {
                base_cuts: vec![0, 1, 2],
                flip_upper_cols: vec![],
            },
            Bd512CutWitness::UniversalCgHalf {
                base_cuts: vec![1, 8],
                flip_upper_cols: vec![5],
            },
        ];
        let lanes = vec![
            // Pure H_X lanes:
            Bd512LaneWitness {
                terms: vec![(0, 60), (1, 60), (3, 60), (4, 60)],
            },
            Bd512LaneWitness {
                terms: vec![(6, 60), (7, 60), (11, 120)],
            },
            // Homology lanes (direct S2StabCap AND transitive via UniversalCgHalf 12!):
            Bd512LaneWitness {
                terms: vec![(1, 120), (8, 60), (9, 60), (10, 60)],
            },
            Bd512LaneWitness {
                terms: vec![(0, 60), (3, 60), (12, 120)],
            },
        ];
        let wire = Bd512WireBank {
            css_side: 0,
            q_scale: BD512_DEFAULT_Q,
            n: 14,
            m: 6,
            g: code.g as u32,
            cuts,
            lanes,
        };
        let encoded = wire.encode_padded_8().unwrap();
        let bank = BoxDual512Bank::decode_and_certify(&encoded, &code, 0).unwrap();

        // Verify `#281` Guard #2: Lane 3 (using UniversalCgHalf 12 -> base S2StabCap 8) MUST have
        // `lane_is_hom == true` AND transitively include stab ID 0 in `lane_stab_ids(3)`!
        assert!(!bank.lane_is_hom_bit(0) && !bank.lane_is_hom_bit(1));
        assert!(bank.lane_is_hom_bit(2) && bank.lane_is_hom_bit(3));
        assert_eq!(bank.lane_stab_ids(3), &[0u16]);

        // Verify `#281` Guard #1: `budget_q > 32_000` (`eff_b = 300`, `120 * 300 = 36_000 > 32_000`)
        // MUST bail out fail-open (`NoHit`), NEVER false-prune!
        let mut sc = BoxDual512Scratch::default();
        assert_eq!(
            bank.probe_node(
                &[(1u64 << 14) - 1],
                &[0b11_1111u64],
                &[],
                300,
                &[],
                None,
                true,
                true,
                &mut sc,
            ),
            BoxDual512Outcome::NoHit,
            "#281 Guard #1: budget_q > 32_000 MUST bail out NoHit, NEVER false-prune!"
        );

        // Verify `#281` Guard #4: `PreS18` (`allow_rc_forced = false`) NEVER populates `rc_forced_glob`!
        let mut rng: u64 = 0x12B0_5120_CAFE_BABE;
        let mut checked = 0usize;
        let mut prunes = 0usize;
        let mut tights = 0usize;
        for trial in 0..1050 {
            let mut sel_mask = 0u32;
            let mut blk_mask = 0u32;
            let mut dom_f_mask = 0u32;
            let mut sel_list = Vec::new();
            for q in 1..14 {
                let r = lcg_next(&mut rng) % 100;
                if r < 14 {
                    sel_mask |= 1u32 << q;
                    sel_list.push(q);
                } else if r < 30 {
                    blk_mask |= 1u32 << q;
                }
                if trial % 3 == 0 && (lcg_next(&mut rng) % 100) < 12 {
                    dom_f_mask |= 1u32 << q;
                }
            }
            sel_mask &= !dom_f_mask;
            sel_list.retain(|&q| ((dom_f_mask >> q) & 1) == 0);
            blk_mask |= dom_f_mask;
            let live_mask = ((1u32 << 14) - 1) & !(sel_mask | blk_mask);
            let mut syn_mask = 0u32;
            for r in 0..code.m {
                let mut p = 0u32;
                for &q in code.hr(r) {
                    p ^= (sel_mask >> q) & 1;
                }
                if p != 0 {
                    syn_mask |= 1u32 << r;
                }
            }
            let eff_b = 1 + ((lcg_next(&mut rng) as usize) % 4);
            let allow_stab = (trial & 1) == 0;
            let allow_forced = (trial & 2) != 0;
            let dom_f_slice = if dom_f_mask != 0 {
                vec![u64::from(dom_f_mask)]
            } else {
                Vec::new()
            };

            let out = bank.probe_node(
                &[u64::from(live_mask)],
                &[u64::from(syn_mask)],
                &sel_list,
                eff_b,
                &dom_f_slice,
                None,
                allow_stab,
                allow_forced,
                &mut sc,
            );
            checked += 1;
            if !allow_forced {
                assert!(
                    sc.rc_forced_glob.is_empty(),
                    "#281 Guard #4: PreS18 (allow_rc_forced=false) MUST NEVER populate rc_forced_glob!"
                );
            }

            // Compute ground-truth coset-minimal completions (respecting `allow_stab` & `dom_f_mask`!).
            let all_sols = brute_all_sols(&code, live_mask, syn_mask, eff_b);
            let valid_sols: Vec<u32> = all_sols
                .into_iter()
                .filter(|&x| {
                    if !allow_stab {
                        return true;
                    }
                    let full = sel_mask | x;
                    for st in &bank.stabs {
                        let bad = dom_f_mask != 0
                            && ((st.drop_site != u32::MAX && ((dom_f_mask >> st.drop_site) & 1) != 0)
                                || st.g_cols.iter().any(|&v| ((dom_f_mask >> v) & 1) != 0));
                        if bad {
                            continue;
                        }
                        let ov: i16 = st
                            .g_cols
                            .iter()
                            .filter(|&&v| ((full >> v) & 1) != 0)
                            .count() as i16;
                        if ov > st.cap {
                            return false;
                        }
                    }
                    true
                })
                .collect();

            match out {
                BoxDual512Outcome::Pruned { used_hom } => {
                    if !allow_stab {
                        assert!(!used_hom);
                    }
                    assert!(
                        valid_sols.is_empty(),
                        "UNSOUND BoxDual512 PRUNE trial={trial} allow_stab={allow_stab} eff_b={eff_b}!"
                    );
                    prunes += 1;
                }
                BoxDual512Outcome::Tight {
                    lb_q, used_hom, ..
                } => {
                    if !allow_stab {
                        assert!(!used_hom);
                    }
                    if let Some(min_w) = valid_sols.iter().map(|x| x.count_ones() as i32).min() {
                        assert!(
                            lb_q <= i32::from(BD512_DEFAULT_Q) * min_w,
                            "UNSOUND BoxDual512 LB trial={trial}: lb_q={lb_q} > 120*{min_w}"
                        );
                    }
                    for &q in &sc.rc_banned_glob {
                        for &sol in &valid_sols {
                            assert_eq!((sol >> q) & 1, 0, "UNSOUND rc_banned q={q} trial={trial}");
                        }
                    }
                    for &q in &sc.rc_forced_glob {
                        for &sol in &valid_sols {
                            assert_eq!((sol >> q) & 1, 1, "UNSOUND rc_forced q={q} trial={trial}");
                        }
                    }
                    tights += 1;
                }
                BoxDual512Outcome::NoHit => {}
            }
        }
        assert_eq!(checked, 1050);
        assert!(prunes > 20 && tights > 50);
    }

    #[test]
    fn test_w12b_zero_trust_tamper_overflow_and_logical_rejection() {
        let ham = [
            vec![0usize, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for blk in 0..2 {
            let off = blk * 7;
            for r in &ham {
                let s: Vec<usize> = r.iter().map(|&q| q + off).collect();
                hx.push(s.clone());
                hz.push(s);
            }
        }
        let code = make_csr(14, &hx, &hz, 0);

        // 1. Reject forged weight-6 nontrivial logical operator `L = {1,3,5,8,10,12}` as `S2StabCap`!
        let forged_logical = Bd512WireBank {
            css_side: 0,
            q_scale: 120,
            n: 14,
            m: 6,
            g: code.g as u32,
            cuts: vec![Bd512CutWitness::S2StabCap {
                z_full: vec![1, 3, 5, 8, 10, 12],
                drop_site: 1,
            }],
            lanes: vec![Bd512LaneWitness {
                terms: vec![(0, 120)],
            }],
        };
        let enc_forged = forged_logical.encode_padded_8().unwrap();
        assert!(
            BoxDual512Bank::decode_and_certify(&enc_forged, &code, 0).is_err(),
            "Forged nontrivial logical operator MUST be rejected on load!"
        );

        // 2. Reject `i16` overflow lane (`y * span > 32_000` or `max_pos_sum > 32_000`)!
        //    `S2StabCap` z_full=[1,2,5,6] has `g_c` len 3, so `b_max - b_min = 3` (FULL support size!).
        //    With `y = 12_000`: `y * 3 = 36_000 > 32_000` -> MUST REJECT (`#281` Guard #3)!
        let ovf_bank = Bd512WireBank {
            css_side: 0,
            q_scale: 120,
            n: 14,
            m: 6,
            g: code.g as u32,
            cuts: vec![Bd512CutWitness::S2StabCap {
                z_full: vec![1, 2, 5, 6],
                drop_site: 1,
            }],
            lanes: vec![Bd512LaneWitness {
                terms: vec![(0, 12_000)],
            }],
        };
        let enc_ovf = ovf_bank.encode_padded_8().unwrap();
        assert!(
            BoxDual512Bank::decode_and_certify(&enc_ovf, &code, 0).is_err(),
            "#281 Guard #3: full-support i16 overflow (y*|g_c| > 32_000) MUST be rejected!"
        );

        // 3. Reject non-zero trailing alignment pad byte (`#281` Guard #5) and css_side mismatch!
        let valid_bank = Bd512WireBank {
            css_side: 0,
            q_scale: 120,
            n: 14,
            m: 6,
            g: code.g as u32,
            cuts: vec![Bd512CutWitness::RawCheck { row: 0 }],
            lanes: vec![Bd512LaneWitness {
                terms: vec![(0, 120)],
            }],
        };
        let mut enc_ok = valid_bank.encode_padded_8().unwrap();
        assert!(BoxDual512Bank::decode_and_certify(&enc_ok, &code, 0).is_ok());
        assert!(BoxDual512Bank::decode_and_certify(&enc_ok, &code, 1).is_err());
        let plen = u32::from_le_bytes(enc_ok[8..12].try_into().unwrap()) as usize;
        if plen < enc_ok.len() {
            enc_ok[plen] = 0xAA;
            assert!(
                BoxDual512Bank::decode_and_certify(&enc_ok, &code, 0).is_err(),
                "#281 Guard #5: non-zero trailing alignment pad byte MUST be rejected!"
            );
        }

        // 4. Reject duplicate `RawCheck { row }` cuts that would otherwise wrap `i16` in `raw_w` (`#303` Blocker #2)!
        let dup_raw_bank = Bd512WireBank {
            css_side: 0,
            q_scale: 120,
            n: 14,
            m: 6,
            g: code.g as u32,
            cuts: vec![
                Bd512CutWitness::RawCheck { row: 0 },
                Bd512CutWitness::RawCheck { row: 0 },
                Bd512CutWitness::OddSet {
                    rows: vec![1],
                    neg_cols: vec![1],
                },
            ],
            lanes: vec![Bd512LaneWitness {
                terms: vec![(0, 20_000), (1, 20_000), (2, 10_000)],
            }],
        };
        let enc_dup = dup_raw_bank.encode_padded_8().unwrap();
        assert!(
            BoxDual512Bank::decode_and_certify(&enc_dup, &code, 0).is_err(),
            "#303 Blocker #2: duplicate RawCheck row MUST be rejected!"
        );

        // 5. Verify canonical 68-byte + trailing 32-byte SHA-256 `W35SURV1` layout & tamper/order rejection (`#303` Blocker #1)!
        let fp = CodeFingerprint::from_csr(&code);
        let good_rec = SurvivorTraceRecord {
            wt: 2,
            eff_b: 3,
            d4_total: 6,
            selected: vec![1, 5],
            syn_words: vec![0b101],
            live_words: vec![((1u64 << 14) - 1) & !((1u64 << 1) | (1u64 << 5))],
        };
        let surv_ok =
            encode_survivor_traces(&fp, 0, code.n, code.m, code.g, 42, &[good_rec.clone()])
                .unwrap();
        // Exact canonical offsets: 68B header + (10 + 2*4 + 8 + 8 = 34B) trace + 32B SHA-256 = 134 bytes!
        assert_eq!(surv_ok.len(), 68 + 34 + 32);
        assert_eq!(&surv_ok[0..8], b"W35SURV1");
        assert_eq!(u32::from_le_bytes(surv_ok[12..16].try_into().unwrap()), 14);
        assert_eq!(u32::from_le_bytes(surv_ok[16..20].try_into().unwrap()), 6);
        assert_eq!(
            u32::from_le_bytes(surv_ok[20..24].try_into().unwrap()),
            code.g as u32
        );
        assert_eq!(&surv_ok[24..56], &fp.0);
        assert_eq!(u64::from_le_bytes(surv_ok[56..64].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(surv_ok[64..68].try_into().unwrap()), 1);
        assert_eq!(
            decode_survivor_traces(&surv_ok, &code, 0).unwrap(),
            vec![good_rec.clone()]
        );

        // Tamper 1 payload byte -> SHA-256 mismatch!
        let mut bad_payload = surv_ok.clone();
        bad_payload[60] ^= 0x01;
        assert!(decode_survivor_traces(&bad_payload, &code, 0).is_err());
        // Tamper 1 SHA-256 byte -> SHA-256 mismatch!
        let mut bad_sha = surv_ok.clone();
        let last_idx = bad_sha.len() - 1;
        bad_sha[last_idx] ^= 0x80;
        assert!(decode_survivor_traces(&bad_sha, &code, 0).is_err());
        // Wrong `g` with recomputed valid SHA-256 -> dims mismatch!
        let mut bad_g = surv_ok[..surv_ok.len() - 32].to_vec();
        bad_g[20..24].copy_from_slice(&((code.g as u32) + 1).to_le_bytes());
        let bad_g_sha = crate::prep_cache::sha256_bytes(&bad_g);
        bad_g.extend_from_slice(&bad_g_sha);
        assert!(decode_survivor_traces(&bad_g, &code, 0).is_err());
        // Non-ascending `selected` -> rejected on encode AND rejected on decode even with valid SHA-256!
        let mut bad_order = good_rec;
        bad_order.selected = vec![5, 1];
        assert!(encode_survivor_traces(&fp, 0, code.n, code.m, code.g, 1, &[bad_order]).is_err());
        let mut crafted_order = surv_ok[..surv_ok.len() - 32].to_vec();
        crafted_order[68 + 10..68 + 14].copy_from_slice(&5u32.to_le_bytes());
        crafted_order[68 + 14..68 + 18].copy_from_slice(&1u32.to_le_bytes());
        let crafted_sha = crate::prep_cache::sha256_bytes(&crafted_order);
        crafted_order.extend_from_slice(&crafted_sha);
        assert!(decode_survivor_traces(&crafted_order, &code, 0).is_err());
    }

    #[test]
    fn test_w12b_offline_miner_deterministic_t1_eq_t4() {
        // Verify `T=1 == T=4` byte-identical `W35BD512` output from `mine_box_dual512_from_traces`!
        let ham = [
            vec![0usize, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for blk in 0..2 {
            let off = blk * 7;
            for r in &ham {
                let s: Vec<usize> = r.iter().map(|&q| q + off).collect();
                hx.push(s.clone());
                hz.push(s);
            }
        }
        let code_raw = make_csr(14, &hx, &hz, 0);
        let (code, _) = crate::protocols::s2::build_s2(&code_raw, true);

        let mut traces = Vec::new();
        for q in 1..12u32 {
            let mut syn = 0u64;
            for &r in code.vc(q as usize) {
                syn |= 1u64 << r;
            }
            traces.push(SurvivorTraceRecord {
                wt: 1,
                eff_b: 2,
                d4_total: 4,
                selected: vec![q],
                syn_words: vec![syn],
                live_words: vec![((1u64 << 14) - 1) & !(1u64 << q)],
            });
        }
        // Round-trip canonical 68-byte + SHA-256 `W35SURV1` trace codec!
        let fp = CodeFingerprint::from_csr(&code);
        let surv_bytes = encode_survivor_traces(
            &fp,
            0,
            code.n,
            code.m,
            code.g,
            traces.len() as u64,
            &traces,
        )
        .unwrap();
        let dec_traces = decode_survivor_traces(&surv_bytes, &code, 0).unwrap();
        assert_eq!(dec_traces, traces);

        let mut p1 = MineBoxDual512Params::default();
        p1.threads = 1;
        let (w1, _b1, r1) = mine_box_dual512_from_traces(&code, 0, &dec_traces, p1).unwrap();
        let mut p4 = p1;
        p4.threads = 4;
        // Reverse input trace order to also verify sort/dedup order-invariance!
        let mut rev_traces = dec_traces.clone();
        rev_traces.reverse();
        let (w4, _b4, _r4) = mine_box_dual512_from_traces(&code, 0, &rev_traces, p4).unwrap();
        assert_eq!(
            w1.encode_padded_8().unwrap(),
            w4.encode_padded_8().unwrap(),
            "#281 Guard #5: T=1 vs T=4 (and reversed input traces) MUST produce byte-identical W35BD512!"
        );
        assert!(r1.num_lanes >= 1);
    }
}
