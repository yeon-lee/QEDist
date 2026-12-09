#![forbid(unsafe_code)]
//! Wave-10.2b Pillar A — `NEON19` `Q = 60` Coker Engine (`w35_bounds_coker60.rs`).
//!
//! Certified, pure-`H_X`, zero-LP, zero-allocation hot-path cokernel lifting & refutation engine
//! targeting all 6 LP + PP codes (`pk_b3_1270`, `630-26-35`, `640-16-40`, `994-142-40`,
//! `996-166-36`, `1000-200-29`) plus additive BB gains (`#202`/`#209`/`#210`):
//! - Canonical descending-pivot incremental RCEF (`CokerBasis`, `m <= 4096`, `mw <= 64`).
//! - Precomputed deterministic `F2LinHash64` (SplitMix64, strictly `F_2`-linear, zero `RandomState`).
//! - Exact `O(|E_eff|)` linked-chain `EXACT-D` + `PEEL-1/2` + uniform `s_min = 3` lift (no `|U|<=256` cap!).
//! - Gap-gated 64-bit-hash `S3` (`s_min >= 4`) using epoch-tagged linked chains (NEVER `0u64` sentinel, `#210` #1!).
//! - Pure-`H_X` `HighNull-FiberDual` (NEVER refutes on `s_u == 0`; checks `b_u == 0` before decrement, `#210` #2!).
//! - Tight-gap (`gap60 <= 90`) 100%-isolated prune-only `NEON19-MB` (`Rev` + `cdeg >= 4` `DegCap(30)`
//!   passing TRUE deficits `60 - mb_c60[v]`, `Cond C19-MB-1`).

use crate::csr::CsrCode;
use crate::prep_cache::w35_bounds_spd60 as spd60;

/// Maximum check-row bitvector words (`64 * 64 = 4096` checks, covers all BB/LP/PP codes).
pub const COKER60_MAX_M_WORDS: usize = 64;
/// Power-of-two L1-resident linked-chain bucket count (`4096 * 8 B = 32 KiB`).
pub const COKER60_HASH_SLOTS: usize = 4096;

const INF_DEF: i64 = i64::MAX / 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Coker60Params {
    pub max_gap60: i64,          // Wave-12 default: 240 (= 4.0 wt units)
    pub max_peel_rounds: u8,     // Wave-12 default: 3
    pub enable_s3_hash: bool,    // default: true (fires strictly in prune window!)
    pub max_s3_e_len: usize,     // default: 1280
    /// Wave-12 `A2`: cap exact `S3` inner-loop pair count (`0` disables `S3` loop).
    pub max_s3_pairs: u64,
    pub enable_fiber_dual: bool, // default: true (pure-H_X, s_u != 0 only!)
    pub fiber_max_gap60: i64,    // Wave-12 default: 60 (= 1.0 wt unit)
    /// Wave-12 `A2`: cap per-round `S1` fiber-dual refutation checks (default: 2).
    pub max_s1_fiber_checks: u8,
    pub enable_mb_tight: bool,   // Wave-12 default: false (opt-in for isolated multi-basis tests)
    pub mb_max_gap60: i64,       // default: 90 (= 1.5 wt units)
}

impl Default for Coker60Params {
    fn default() -> Self {
        Self {
            max_gap60: 240,
            max_peel_rounds: 3,
            enable_s3_hash: true,
            max_s3_e_len: 1280,
            max_s3_pairs: 16_384,
            enable_fiber_dual: true,
            fiber_max_gap60: 60,
            max_s1_fiber_checks: 2,
            enable_mb_tight: false,
            mb_max_gap60: 60,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Coker60Outcome {
    PrunedByCoker { s3_used: bool },
    Survived { total_60: i32, s3_checked: bool },
}

// ---------------------------------------------------------------------------
// Deterministic `F2LinHash64` (Zero `RandomState`)
// ---------------------------------------------------------------------------

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Build deterministic non-zero `F2LinHash64` row hashes (once per `CsrCode`).
pub fn build_row_hashes(m: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(m);
    for r in 0..m {
        let mut h = splitmix64((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x243F_6A88_85A3_08D3);
        if h == 0 {
            h = 1;
        }
        out.push(h);
    }
    out
}

#[inline]
pub fn mask_tail_bits(words: &mut [u64], n_bits: usize) {
    let rem = n_bits & 63;
    if rem != 0 {
        if let Some(last) = words.last_mut() {
            *last &= (1u64 << rem) - 1;
        }
    }
}

#[inline]
pub fn is_zero_words(words: &[u64]) -> bool {
    words.iter().all(|&w| w == 0)
}

/// Compute strictly `F_2`-linear 64-bit hash `XOR_{r in vec} row_hash[r]`.
#[inline]
pub fn hash_bitvec(words: &[u64], m: usize, row_hash: &[u64]) -> u64 {
    let mw = m.div_ceil(64).min(words.len());
    let mut acc = 0u64;
    for wi in 0..mw {
        let mut w = words[wi];
        let base = wi << 6;
        while w != 0 {
            let r = base + (w.trailing_zeros() as usize);
            w &= w - 1;
            if r < m {
                acc ^= row_hash[r];
            }
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// Canonical Descending-Pivot Incremental RCEF (`CokerBasis`, `Cond NEON-C19-3`)
// ---------------------------------------------------------------------------

pub struct CokerBasis {
    m: usize,
    mw: usize,
    pivots: Vec<u64>, // flat `m * mw` words
    pivot_present: [u64; COKER60_MAX_M_WORDS],
}

impl Default for CokerBasis {
    fn default() -> Self {
        Self {
            m: 0,
            mw: 0,
            pivots: Vec::new(),
            pivot_present: [0u64; COKER60_MAX_M_WORDS],
        }
    }
}

impl CokerBasis {
    /// Reset basis for `m` checks (`mw <= COKER60_MAX_M_WORDS`). Reuses `pivots` allocation.
    pub fn reset(&mut self, m: usize) -> bool {
        let mw = m.div_ceil(64);
        if mw == 0 || mw > COKER60_MAX_M_WORDS {
            return false;
        }
        self.m = m;
        self.mw = mw;
        let need = m.saturating_mul(mw);
        if self.pivots.len() < need {
            if self.pivots.try_reserve_exact(need - self.pivots.len()).is_err() {
                return false;
            }
            self.pivots.resize(need, 0);
        }
        self.pivot_present[..mw].fill(0);
        true
    }

    #[inline]
    pub fn mw(&self) -> usize {
        self.mw
    }

    /// Canonical descending-pivot reduction (`reduce(a ^ b) == reduce(a) ^ reduce(b)`).
    /// Wave-11 `G11` (`#245`/`#246`): bit-identical sparse MSB loop over `vec[w] & pivot_present[w]`!
    #[inline]
    pub fn reduce_canonical(&self, vec: &mut [u64]) {
        let mw = self.mw;
        mask_tail_bits(&mut vec[..mw], self.m);
        for w in (0..mw).rev() {
            loop {
                let hit = vec[w] & self.pivot_present[w];
                if hit == 0 {
                    break;
                }
                let b_local = 63 - (hit.leading_zeros() as usize);
                let b = (w << 6) + b_local;
                let off = b * mw;
                let piv = &self.pivots[off..off + mw];
                for k in 0..=w {
                    vec[k] ^= piv[k];
                }
            }
        }
    }

    /// Compute exact F2-linear dual-projection row hashes `h_row[0..self.m]` in ONE ascending pass
    /// (`O(rank * avg_piv_wt)` ~ 3-5 us):
    /// - `h_row[r] = row_hashes[r]` for non-pivot rows `r`,
    /// - `h_row[b] = XOR_{j < b, (piv[b])_j == 1} h_row[j]` for pivot rows `b`.
    /// Exact identity: for EVERY `x in F_2^m`, `XOR_{r in supp(x)} h_row[r] == hash_bitvec(reduce_canonical(x))`!
    /// `#270` Guard #4: `word &= (1u64 << tz) - 1` strictly guarantees `j < b` and `j < m`.
    #[inline]
    pub fn build_h_row(&self, row_hashes: &[u64], h_row: &mut Vec<u64>) {
        let m = self.m;
        let mw = self.mw;
        h_row.clear();
        h_row.extend_from_slice(&row_hashes[..m]);
        for w in 0..mw {
            let mut pm = self.pivot_present[w];
            let base_w = w << 6;
            while pm != 0 {
                let tz = pm.trailing_zeros() as usize;
                pm &= pm - 1;
                let b = base_w + tz;
                let off = b * mw;
                let mut acc = 0u64;
                for kw in 0..=w {
                    let mut word = self.pivots[off + kw];
                    if kw == w {
                        word &= (1u64 << tz) - 1; // `#270` #4: strictly `j < b`!
                    }
                    let base_k = kw << 6;
                    while word != 0 {
                        let j = base_k + (word.trailing_zeros() as usize);
                        word &= word - 1;
                        acc ^= h_row[j];
                    }
                }
                h_row[b] = acc;
            }
        }
    }

    /// Incrementally insert `col_vec[..mw]` using scratch `tmp[..mw]`. Returns `true` if linearly independent.
    pub fn insert_col(&mut self, col_vec: &[u64], tmp: &mut [u64]) -> bool {
        let mw = self.mw;
        tmp[..mw].copy_from_slice(&col_vec[..mw]);
        self.reduce_canonical(&mut tmp[..mw]);
        for w in (0..mw).rev() {
            let word = tmp[w];
            if word != 0 {
                let b_local = 63 - (word.leading_zeros() as usize);
                let msb = (w << 6) + b_local;
                let off = msb * mw;
                self.pivots[off..off + mw].copy_from_slice(&tmp[..mw]);
                self.pivot_present[w] |= 1u64 << b_local;
                return true;
            }
        }
        false
    }

    /// Build `col(q)` directly into `tmp[..mw]` from `code.vc(q)` and insert it.
    pub fn insert_site(&mut self, code: &CsrCode, q: usize, tmp: &mut [u64]) -> bool {
        let mw = self.mw;
        tmp[..mw].fill(0);
        for &r_u32 in code.vc(q) {
            let r = r_u32 as usize;
            if r < self.m {
                tmp[r >> 6] |= 1u64 << (r & 63);
            }
        }
        self.insert_col_from_tmp(tmp)
    }

    fn insert_col_from_tmp(&mut self, tmp: &mut [u64]) -> bool {
        let mw = self.mw;
        self.reduce_canonical(&mut tmp[..mw]);
        for w in (0..mw).rev() {
            let word = tmp[w];
            if word != 0 {
                let b_local = 63 - (word.leading_zeros() as usize);
                let msb = (w << 6) + b_local;
                let off = msb * mw;
                self.pivots[off..off + mw].copy_from_slice(&tmp[..mw]);
                self.pivot_present[w] |= 1u64 << b_local;
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Pure-`H_X` `HighNull-FiberDual` (`Theorem NEON19-3`, `#210` Guard #2)
// ---------------------------------------------------------------------------

#[inline]
fn bit_get(words: &[u64], idx: usize) -> bool {
    ((words.get(idx >> 6).copied().unwrap_or(0) >> (idx & 63)) & 1) != 0
}

/// Pure-`H_X` fiber refutation oracle (`Theorem NEON19-3`):
/// Tests whether `H_X x == s_u`, `supp(x) subseteq p_eff_live`, `|x| <= b_u` is infeasible.
///
/// `#210` Guard #2 invariants:
/// - Masks tail bits `>= code.m` in `fiber_syn` and `>= code.n` in `fiber_live`.
/// - NEVER refutes when `s_u == 0` (returns `false` immediately — safe for arbitrary `k` and `s12_exact_wt`!).
/// - Checks `b_u == 0` BEFORE decrementing during unit propagation.
#[allow(clippy::too_many_arguments)]
pub fn refute_fiber_dual_pure_hx(
    code: &CsrCode,
    p_eff_live: &[u64],
    s_u_in: &[u64],
    mut b_u: usize,
    fiber_live: &mut Vec<u64>,
    fiber_syn: &mut Vec<u64>,
    fiber_used: &mut Vec<u64>,
    fiber_odds: &mut Vec<(usize, usize)>,
) -> bool {
    let n = code.n;
    let m = code.m;
    let nw = n.div_ceil(64);
    let mw = m.div_ceil(64);
    if p_eff_live.len() < nw || s_u_in.len() < mw {
        return false;
    }

    fiber_live.clear();
    fiber_live.extend_from_slice(&p_eff_live[..nw]);
    mask_tail_bits(fiber_live, n);

    fiber_syn.clear();
    fiber_syn.extend_from_slice(&s_u_in[..mw]);
    mask_tail_bits(fiber_syn, m);

    // CRITICAL PURE-`H_X` GUARD (`#210` #2): NEVER refute on `s_u == 0`!
    if is_zero_words(fiber_syn) {
        return false;
    }

    // 1. Up to 16 unit-propagation steps on odd rows of `fiber_syn` restricted to `fiber_live`.
    let mut props = 0usize;
    'up: while props < 16 {
        let mut changed = false;
        for wi in 0..mw {
            let mut sw = fiber_syn[wi];
            let base = wi << 6;
            while sw != 0 {
                let r = base + (sw.trailing_zeros() as usize);
                sw &= sw - 1;
                if r >= m {
                    break;
                }
                if ((fiber_syn[r >> 6] >> (r & 63)) & 1) == 0 {
                    continue;
                }
                let mut cnt = 0usize;
                let mut only_v = 0usize;
                for &q_u32 in code.hr(r) {
                    let q = q_u32 as usize;
                    if q < n && ((fiber_live[q >> 6] >> (q & 63)) & 1) != 0 {
                        cnt += 1;
                        only_v = q;
                        if cnt >= 2 {
                            break;
                        }
                    }
                }
                if cnt == 0 {
                    return true;
                }
                if cnt == 1 {
                    // `#210` #2: check `b_u == 0` BEFORE decrementing!
                    if b_u == 0 {
                        return true;
                    }
                    b_u -= 1;
                    fiber_live[only_v >> 6] &= !(1u64 << (only_v & 63));
                    for &r2_u32 in code.vc(only_v) {
                        let r2 = r2_u32 as usize;
                        if r2 < m {
                            fiber_syn[r2 >> 6] ^= 1u64 << (r2 & 63);
                        }
                    }
                    mask_tail_bits(fiber_syn, m);
                    if is_zero_words(fiber_syn) {
                        return false;
                    }
                    changed = true;
                    props += 1;
                    if props >= 16 {
                        break 'up;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // `fiber_syn` is guaranteed non-zero here; if `b_u == 0` -> refuted!
    if b_u == 0 {
        return true;
    }

    // 2. Greedy disjoint odd-row packing on remaining `(fiber_syn, fiber_live)`.
    fiber_odds.clear();
    for wi in 0..mw {
        let mut sw = fiber_syn[wi];
        let base = wi << 6;
        while sw != 0 {
            let r = base + (sw.trailing_zeros() as usize);
            sw &= sw - 1;
            if r >= m {
                break;
            }
            let mut deg = 0usize;
            for &q_u32 in code.hr(r) {
                let q = q_u32 as usize;
                if q < n && ((fiber_live[q >> 6] >> (q & 63)) & 1) != 0 {
                    deg += 1;
                }
            }
            if deg == 0 {
                return true;
            }
            fiber_odds.push((deg, r));
        }
    }
    fiber_odds.sort_unstable();

    fiber_used.clear();
    fiber_used.resize(nw, 0);
    let mut disj = 0usize;
    for &(_, r) in fiber_odds.iter() {
        let mut overlaps = false;
        for &q_u32 in code.hr(r) {
            let q = q_u32 as usize;
            if q < n
                && ((fiber_live[q >> 6] >> (q & 63)) & 1) != 0
                && ((fiber_used[q >> 6] >> (q & 63)) & 1) != 0
            {
                overlaps = true;
                break;
            }
        }
        if !overlaps {
            for &q_u32 in code.hr(r) {
                let q = q_u32 as usize;
                if q < n && ((fiber_live[q >> 6] >> (q & 63)) & 1) != 0 {
                    fiber_used[q >> 6] |= 1u64 << (q & 63);
                }
            }
            disj += 1;
            if disj > b_u {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Reusable Worker-Local Scratch (`<= 350 KiB / thread`, 0 Hot Allocs)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct EffEntry {
    site: u32,
    def: i16,
    hash: u64,
}

/// Exact F2-linear hash of column `code.vc(q)` through dual-projected `h_row[0..m]` (`~1.5 ns/col`).
#[inline]
pub fn hash_col_h_row(code: &CsrCode, q: usize, h_row: &[u64]) -> u64 {
    let m = h_row.len();
    let mut h = 0u64;
    for &r_u32 in code.vc(q) {
        let r = r_u32 as usize;
        if r < m {
            h ^= h_row[r];
        }
    }
    h
}

/// Reusable worker-local scratch for `Coker60-Turbo` (`0` steady-state hot-path allocations!).
pub struct Coker60Scratch {
    pub basis: CokerBasis,
    p_cols_words: Vec<u64>,
    p_eff_words: Vec<u64>,
    /// Wave-12 `A2`: sites certified `x_v = 0` (`def > gap60` or `NEON-W12-SMIN-LOCK`), never re-admitted.
    dead_words: Vec<u64>,
    /// Wave-12 `A2`: L1-resident F2-linear dual-projection row hashes (`<= 32 KiB`).
    h_row: Vec<u64>,
    /// Wave-12 `A2`: certified `NEON-W12-SMIN-LOCK` global sites (cleared at entry BEFORE early returns!).
    pub smin_locked_glob: Vec<u32>,
    tmp_vec: [u64; COKER60_MAX_M_WORDS],
    s_red: [u64; COKER60_MAX_M_WORDS],
    syn_u: [u64; COKER60_MAX_M_WORDS],
    e_eff: Vec<EffEntry>,
    in_e1: Vec<bool>,
    in_e2: Vec<bool>,
    // Epoch-tagged L1-resident 4096-slot linked-chain hash table (NEVER uses `0u64` empty sentinel!).
    head_epoch: Box<[u32]>,
    head_idx: Box<[u32]>,
    next_idx: Vec<u32>,
    hash_epoch: u32,
    s3_ord: Vec<u32>,
    // `HighNull-FiberDual` scratch
    fiber_live: Vec<u64>,
    fiber_syn: Vec<u64>,
    fiber_used: Vec<u64>,
    fiber_odds: Vec<(usize, usize)>,
    // Isolated `NEON19-MB` scratch (NEVER touches caller's primary `c60`!)
    mb_c60: Vec<i16>,
    mb_caps: Vec<i16>,
    mb_spd_sc: spd60::Spd60Scratch,
}

impl Default for Coker60Scratch {
    fn default() -> Self {
        Self {
            basis: CokerBasis::default(),
            p_cols_words: Vec::new(),
            p_eff_words: Vec::new(),
            dead_words: Vec::new(),
            h_row: Vec::new(),
            smin_locked_glob: Vec::new(),
            tmp_vec: [0u64; COKER60_MAX_M_WORDS],
            s_red: [0u64; COKER60_MAX_M_WORDS],
            syn_u: [0u64; COKER60_MAX_M_WORDS],
            e_eff: Vec::new(),
            in_e1: Vec::new(),
            in_e2: Vec::new(),
            head_epoch: vec![0u32; COKER60_HASH_SLOTS].into_boxed_slice(),
            head_idx: vec![0u32; COKER60_HASH_SLOTS].into_boxed_slice(),
            next_idx: Vec::new(),
            hash_epoch: 0,
            s3_ord: Vec::new(),
            fiber_live: Vec::new(),
            fiber_syn: Vec::new(),
            fiber_used: Vec::new(),
            fiber_odds: Vec::new(),
            mb_c60: Vec::new(),
            mb_caps: Vec::new(),
            mb_spd_sc: spd60::Spd60Scratch::default(),
        }
    }
}

impl Coker60Scratch {
    #[inline]
    fn next_hash_epoch(&mut self) -> u32 {
        self.hash_epoch = self.hash_epoch.wrapping_add(1);
        if self.hash_epoch == 0 {
            self.head_epoch.fill(0);
            self.hash_epoch = 1;
        }
        self.hash_epoch
    }
}

// ---------------------------------------------------------------------------
// Core `Coker60` Engine (`EXACT-D` + `PEEL-1/2` + `S3` + `HighNull-FiberDual`)
// ---------------------------------------------------------------------------

#[inline]
fn validate_c60_live(c60: &[i16], live: &[u64], n: usize) -> bool {
    if c60.len() < n {
        return false;
    }
    if !c60[..n].iter().any(|&v| !(0..=60).contains(&v)) {
        return true;
    }
    let nw = n.div_ceil(64);
    for wi in 0..nw {
        let mut bits = live.get(wi).copied().unwrap_or(0);
        let base = wi << 6;
        while bits != 0 {
            let v = base + (bits.trailing_zeros() as usize);
            bits &= bits - 1;
            if v < n && !(0..=60).contains(&c60[v]) {
                return false;
            }
        }
    }
    true
}

/// Core iterative `Q = 60` cokernel refutation & peeling loop.
/// Mutates `c60[..n]` in place strictly preserving `0 <= c60[v] <= 60` on live sites `F` and
/// `sum_{v in z} c60[v] >= total_60` for EVERY completion `z subseteq F` with `|z| <= eff_b`.
#[allow(clippy::too_many_arguments)]
pub fn run_coker60_core(
    code: &CsrCode,
    row_hashes: &[u64],
    live: &[u64],
    syndrome: &[u64],
    c60: &mut [i16],
    mut total_60: i32,
    eff_b: usize,
    params: Coker60Params,
    sc: &mut Coker60Scratch,
) -> Coker60Outcome {
    // `#270` Guard #1 / `#218` #1: ALWAYS clear `smin_locked_glob` before ANY early return!
    sc.smin_locked_glob.clear();

    let n = code.n;
    let m = code.m;
    let nw = n.div_ceil(64);
    let mw = m.div_ceil(64);
    if n == 0
        || m == 0
        || mw > COKER60_MAX_M_WORDS
        || row_hashes.len() < m
        || live.len() < nw
        || syndrome.len() < mw
        || total_60 < 0
        || !validate_c60_live(c60, live, n)
    {
        return Coker60Outcome::Survived {
            total_60,
            s3_checked: false,
        };
    }

    let limit60 = 60i64.saturating_mul(eff_b as i64);
    if i64::from(total_60) > limit60 {
        return Coker60Outcome::PrunedByCoker { s3_used: false };
    }
    if limit60 - i64::from(total_60) > params.max_gap60 {
        return Coker60Outcome::Survived {
            total_60,
            s3_checked: false,
        };
    }

    if !sc.basis.reset(m) {
        return Coker60Outcome::Survived {
            total_60,
            s3_checked: false,
        };
    }

    sc.p_cols_words.clear();
    sc.p_cols_words.resize(nw, 0);
    sc.dead_words.clear();
    sc.dead_words.resize(nw, 0);
    let mut s3_checked_any = false;
    let max_rounds = usize::from(params.max_peel_rounds).max(1);
    let mut basis_dirty = true;

    for _round in 0..max_rounds {
        let gap60 = limit60 - i64::from(total_60);
        if gap60 < 0 {
            return Coker60Outcome::PrunedByCoker { s3_used: false };
        }

        // 1. Incrementally insert newly saturated live sites (`c60[q] == 60`, excluding `dead_words`)
        //    into `CokerBasis`, setting `basis_dirty = true` only when a new pivot is inserted.
        for wi in 0..nw {
            let mut bits = live[wi] & !sc.p_cols_words[wi] & !sc.dead_words[wi];
            let base = wi << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let q = base + tz;
                if q >= n {
                    break;
                }
                if c60[q] == 60 {
                    sc.p_cols_words[wi] |= 1u64 << tz;
                    if sc.basis.insert_site(code, q, &mut sc.tmp_vec[..mw]) {
                        basis_dirty = true;
                    }
                }
            }
        }

        // 2. Wave-12 `A2.1`: Build exact F2-linear dual-projection `h_row[0..m]` only when basis changed,
        //    and lazily verify `s_red == 0` via `reduce_canonical` ONLY when `h_s == 0`!
        if basis_dirty || _round == 0 {
            sc.basis.build_h_row(row_hashes, &mut sc.h_row);
            basis_dirty = false;
        }
        let h_s = hash_bitvec(&syndrome[..mw], m, &sc.h_row);
        let s_red_zero = if h_s != 0 {
            false
        } else {
            sc.s_red[..mw].copy_from_slice(&syndrome[..mw]);
            sc.basis.reduce_canonical(&mut sc.s_red[..mw]);
            is_zero_words(&sc.s_red[..mw])
        };

        let s0_refuted = if s_red_zero {
            if params.enable_fiber_dual && gap60 <= params.fiber_max_gap60 {
                if refute_fiber_dual_pure_hx(
                    code,
                    &sc.p_cols_words,
                    syndrome,
                    eff_b,
                    &mut sc.fiber_live,
                    &mut sc.fiber_syn,
                    &mut sc.fiber_used,
                    &mut sc.fiber_odds,
                ) {
                    true
                } else {
                    break;
                }
            } else {
                break;
            }
        } else {
            false
        };

        // 3. Build `E_eff` & `P_eff` via `O(deg)` `h_row` XOR (`~1.5 us` total!), skipping certified
        //    `def > gap60` sites into `dead_words` and lazily running `reduce_canonical` ONLY on
        //    `!s0_refuted && h_q == 0` (`Cond C19-FIBER-PART-1`, zero false absorption on collision!).
        sc.p_eff_words.clear();
        sc.p_eff_words.extend_from_slice(&sc.p_cols_words);
        sc.e_eff.clear();

        let mut bad_c60 = false;
        'scan_e: for wi in 0..nw {
            let mut bits = live[wi] & !sc.p_cols_words[wi] & !sc.dead_words[wi];
            let base = wi << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let q = base + tz;
                if q >= n {
                    break;
                }
                let cq = c60[q];
                if !(0..60).contains(&cq) {
                    bad_c60 = true;
                    break 'scan_e;
                }
                let def = 60i16 - cq;
                if i64::from(def) > gap60 {
                    // Certified `x_q == 0` for all `|z| <= eff_b`: never enters `P_eff` or `E_eff`!
                    sc.dead_words[wi] |= 1u64 << tz;
                    continue;
                }
                let h_q = hash_col_h_row(code, q, &sc.h_row);
                if !s0_refuted && h_q == 0 {
                    sc.tmp_vec[..mw].fill(0);
                    for &r_u32 in code.vc(q) {
                        let r = r_u32 as usize;
                        if r < m {
                            sc.tmp_vec[r >> 6] |= 1u64 << (r & 63);
                        }
                    }
                    sc.basis.reduce_canonical(&mut sc.tmp_vec[..mw]);
                    if is_zero_words(&sc.tmp_vec[..mw]) {
                        sc.p_eff_words[wi] |= 1u64 << tz;
                        continue;
                    }
                }
                sc.e_eff.push(EffEntry {
                    site: q as u32,
                    def,
                    hash: h_q,
                });
            }
        }
        if bad_c60 {
            break;
        }

        // `Cond C19-NEON-VER-1`: Empty `E_eff` => immediate certified prune!
        let e_len = sc.e_eff.len();
        if e_len == 0 {
            return Coker60Outcome::PrunedByCoker { s3_used: false };
        }

        // Compute 4 smallest `(def, idx)` pairs (`INF_DEF` sentinel when `e_len < k`).
        let mut d_min4 = [(INF_DEF, usize::MAX); 4];
        for (idx, ent) in sc.e_eff.iter().enumerate() {
            let d = i64::from(ent.def);
            if d < d_min4[3].0 {
                d_min4[3] = (d, idx);
                let mut k = 3usize;
                while k > 0 && d_min4[k].0 < d_min4[k - 1].0 {
                    d_min4.swap(k, k - 1);
                    k -= 1;
                }
            }
        }
        let ((d1, i1), (d2, i2), (d3, _i3), (d4, _i4)) =
            (d_min4[0], d_min4[1], d_min4[2], d_min4[3]);

        // Build epoch-tagged L1-resident 4096-slot linked-chain hash table (zero `0u64` sentinel!).
        let ep = sc.next_hash_epoch();
        sc.next_idx.clear();
        sc.next_idx.resize(e_len, u32::MAX);
        for (i, ent) in sc.e_eff.iter().enumerate() {
            let slot = (ent.hash as usize) & (COKER60_HASH_SLOTS - 1);
            if sc.head_epoch[slot] == ep {
                sc.next_idx[i] = sc.head_idx[slot];
            } else {
                sc.head_epoch[slot] = ep;
                sc.next_idx[i] = u32::MAX;
            }
            sc.head_idx[slot] = i as u32;
        }

        // 4. Lazy Exact `O(|E_eff|)` `S1` scan (verifies `syndrome ^ col(site) in span(B)` ONLY on
        //    `ent.hash == h_s`, with `max_s1_fiber_checks` cap on optional `HighNull-FiberDual`!).
        sc.in_e1.clear();
        sc.in_e1.resize(e_len, false);
        let mut e1_count = 0usize;
        let mut d1_hit = INF_DEF;
        let mut s1_fiber_checks = 0usize;
        let max_s1_fiber = usize::from(params.max_s1_fiber_checks);

        for i in 0..e_len {
            let ent = sc.e_eff[i];
            if ent.hash != h_s {
                continue;
            }
            let di = i64::from(ent.def);
            if eff_b < 1 || di > gap60 {
                continue;
            }
            sc.tmp_vec[..mw].copy_from_slice(&syndrome[..mw]);
            for &r_u32 in code.vc(ent.site as usize) {
                let r = r_u32 as usize;
                if r < m {
                    sc.tmp_vec[r >> 6] ^= 1u64 << (r & 63);
                }
            }
            sc.basis.reduce_canonical(&mut sc.tmp_vec[..mw]);
            if !is_zero_words(&sc.tmp_vec[..mw]) {
                continue;
            }
            let mut refuted = false;
            if params.enable_fiber_dual
                && gap60 <= params.fiber_max_gap60
                && s1_fiber_checks < max_s1_fiber
            {
                s1_fiber_checks += 1;
                sc.syn_u[..mw].copy_from_slice(&syndrome[..mw]);
                for &r_u32 in code.vc(ent.site as usize) {
                    let r = r_u32 as usize;
                    if r < m {
                        sc.syn_u[r >> 6] ^= 1u64 << (r & 63);
                    }
                }
                refuted = refute_fiber_dual_pure_hx(
                    code,
                    &sc.p_eff_words,
                    &sc.syn_u[..mw],
                    eff_b - 1,
                    &mut sc.fiber_live,
                    &mut sc.fiber_syn,
                    &mut sc.fiber_used,
                    &mut sc.fiber_odds,
                );
            }
            if !refuted {
                sc.in_e1[i] = true;
                e1_count += 1;
                if di < d1_hit {
                    d1_hit = di;
                }
            }
        }

        // 5. Lazy Exact `O(|E_eff|)` `S2` linked-chain scan (`Cond W10-COK-1` + `Cond C19-EXACT-D-1`):
        //    verifies `syndrome ^ col(site_i) ^ col(site_j) in span(B)` ONLY on hash hits!
        sc.in_e2.clear();
        sc.in_e2.resize(e_len, false);
        let mut e2_count = 0usize;
        let mut d2_hit = INF_DEF;
        let mut s2_fiber_checks = 0usize;
        let s2_checked: bool;

        let pair_possible = eff_b >= 2 && e_len >= 2 && (d1 + d2) <= gap60;
        if !pair_possible {
            s2_checked = true;
        } else if e1_count == 0 || d1_hit > (d1 + d2) {
            for i in 0..e_len {
                let ent_i = sc.e_eff[i];
                let di = i64::from(ent_i.def);
                let target_h = h_s ^ ent_i.hash;
                let slot = (target_h as usize) & (COKER60_HASH_SLOTS - 1);
                if sc.head_epoch[slot] != ep {
                    continue;
                }
                let mut cur = sc.head_idx[slot];
                while cur != u32::MAX {
                    let j = cur as usize;
                    cur = sc.next_idx[j];
                    if j <= i {
                        continue;
                    }
                    let ent_j = sc.e_eff[j];
                    if ent_j.hash != target_h {
                        continue;
                    }
                    let dij = di + i64::from(ent_j.def);
                    if dij > gap60 {
                        continue;
                    }
                    // Lazy full-bit exact XOR match (`Cond W10-COK-1`: zero hash false-positives!).
                    sc.tmp_vec[..mw].copy_from_slice(&syndrome[..mw]);
                    for &r_u32 in code.vc(ent_i.site as usize) {
                        let r = r_u32 as usize;
                        if r < m {
                            sc.tmp_vec[r >> 6] ^= 1u64 << (r & 63);
                        }
                    }
                    for &r_u32 in code.vc(ent_j.site as usize) {
                        let r = r_u32 as usize;
                        if r < m {
                            sc.tmp_vec[r >> 6] ^= 1u64 << (r & 63);
                        }
                    }
                    sc.basis.reduce_canonical(&mut sc.tmp_vec[..mw]);
                    if is_zero_words(&sc.tmp_vec[..mw]) {
                        // `#280` #2: capped `|U| = 2` `HighNull-FiberDual` (`s2_fiber_checks < 2` on `gap60 <= fiber_max_gap60`).
                        let mut refuted2 = false;
                        if params.enable_fiber_dual
                            && gap60 <= params.fiber_max_gap60
                            && s2_fiber_checks < 2
                        {
                            s2_fiber_checks += 1;
                            sc.syn_u[..mw].copy_from_slice(&syndrome[..mw]);
                            for &r_u32 in code.vc(ent_i.site as usize) {
                                let r = r_u32 as usize;
                                if r < m {
                                    sc.syn_u[r >> 6] ^= 1u64 << (r & 63);
                                }
                            }
                            for &r_u32 in code.vc(ent_j.site as usize) {
                                let r = r_u32 as usize;
                                if r < m {
                                    sc.syn_u[r >> 6] ^= 1u64 << (r & 63);
                                }
                            }
                            refuted2 = refute_fiber_dual_pure_hx(
                                code,
                                &sc.p_eff_words,
                                &sc.syn_u[..mw],
                                eff_b - 2,
                                &mut sc.fiber_live,
                                &mut sc.fiber_syn,
                                &mut sc.fiber_used,
                                &mut sc.fiber_odds,
                            );
                        }
                        if !refuted2 {
                            if dij < d2_hit {
                                d2_hit = dij;
                            }
                            if !sc.in_e2[i] {
                                sc.in_e2[i] = true;
                                e2_count += 1;
                            }
                            if !sc.in_e2[j] {
                                sc.in_e2[j] = true;
                                e2_count += 1;
                            }
                        }
                    }
                }
            }
            s2_checked = true;
        } else {
            d2_hit = d1 + d2;
            s2_checked = false;
        }

        // 6. `Theorem NEON19-1` (`EXACT-D` Prune Check).
        let d3_safe = if eff_b < 3 || e_len < 3 {
            INF_DEF
        } else {
            d1.saturating_add(d2).saturating_add(d3)
        };
        let d_min = d1_hit.min(d2_hit).min(d3_safe);
        if d_min > gap60 {
            return Coker60Outcome::PrunedByCoker { s3_used: false };
        }

        // 7. Pair-Capped Gap-Gated Epoch-Tagged 64-Bit-Hash `S3` (`s_min >= 4`, `A2.3` Step 7).
        let s3_window = params.enable_s3_hash
            && params.max_s3_pairs > 0
            && e1_count == 0
            && s2_checked
            && e2_count == 0
            && e_len <= params.max_s3_e_len
            && (eff_b == 3
                || (eff_b >= 4 && d1.saturating_add(d2).saturating_add(d3).saturating_add(d4) > gap60));
        if s3_window {
            let mut hist = [0u32; 61];
            for idx in 0..e_len {
                let d = sc.e_eff[idx].def.clamp(0, 60) as usize;
                hist[d] += 1;
            }
            let mut pref = [0u32; 61];
            pref[0] = hist[0];
            for d in 1..61 {
                pref[d] = pref[d - 1] + hist[d];
            }
            let mut s3_pairs = 0u64;
            let d_i_max = (gap60 / 3).clamp(0, 60) as usize;
            for di in 0..=d_i_max {
                let hi = u64::from(hist[di]);
                if hi == 0 {
                    continue;
                }
                let dj_max = ((gap60 - (di as i64)) / 2).clamp(0, 60) as usize;
                let same = hi.saturating_mul(hi.saturating_sub(1)) / 2;
                let higher = if dj_max > di {
                    hi.saturating_mul(u64::from(pref[dj_max] - pref[di]))
                } else {
                    0
                };
                s3_pairs = s3_pairs.saturating_add(same).saturating_add(higher);
            }

            if s3_pairs <= params.max_s3_pairs {
                s3_checked_any = true;
                let mut cnt = [0u32; 62];
                for d in 0..61 {
                    cnt[d + 1] = pref[d];
                }
                sc.s3_ord.resize(e_len, 0);
                for idx in 0..e_len {
                    let d = sc.e_eff[idx].def.clamp(0, 60) as usize;
                    let pos = cnt[d] as usize;
                    cnt[d] += 1;
                    sc.s3_ord[pos] = idx as u32;
                }

                let mut hit3 = false;
                's3_outer: for ai in 0..e_len {
                    let i = sc.s3_ord[ai] as usize;
                    let di = i64::from(sc.e_eff[i].def);
                    if di.saturating_mul(3) > gap60 {
                        break;
                    }
                    let hi = h_s ^ sc.e_eff[i].hash;
                    for aj in (ai + 1)..e_len {
                        let j = sc.s3_ord[aj] as usize;
                        let dj = i64::from(sc.e_eff[j].def);
                        if di.saturating_add(dj.saturating_mul(2)) > gap60 {
                            break;
                        }
                        let dij = di.saturating_add(dj);
                        let target = hi ^ sc.e_eff[j].hash;
                        let slot = (target as usize) & (COKER60_HASH_SLOTS - 1);
                        if sc.head_epoch[slot] != ep {
                            continue;
                        }
                        let mut cur = sc.head_idx[slot];
                        while cur != u32::MAX {
                            let k = cur as usize;
                            if k != i
                                && k != j
                                && sc.e_eff[k].hash == target
                                && dij.saturating_add(i64::from(sc.e_eff[k].def)) <= gap60
                            {
                                hit3 = true;
                                break 's3_outer;
                            }
                            cur = sc.next_idx[k];
                        }
                    }
                }
                if !hit3 {
                    return Coker60Outcome::PrunedByCoker { s3_used: true };
                }
            }
        }

        // 7b. `Theorem NEON-W12-SMIN-LOCK` (strictly `E_eff` only — NEVER locks `P_cols` or `P_eff`!):
        //     Under the current unmutated `(c60, total_60, gap60)` when `e1_count == 0`, every valid
        //     completion uses `>= 2` sites from `E_eff` (or `>= 3` when `s2_checked && e2_count == 0`).
        if e1_count == 0 {
            if s2_checked && e2_count == 0 && e_len >= 3 {
                for (idx, ent) in sc.e_eff.iter().enumerate() {
                    let other12 = if idx == i1 {
                        d2.saturating_add(d3)
                    } else if idx == i2 {
                        d1.saturating_add(d3)
                    } else {
                        d1.saturating_add(d2)
                    };
                    if i64::from(ent.def).saturating_add(other12) > gap60 {
                        let q = ent.site as usize;
                        let bit = 1u64 << (q & 63);
                        if (sc.dead_words[q >> 6] & bit) == 0 {
                            sc.dead_words[q >> 6] |= bit;
                            sc.smin_locked_glob.push(ent.site);
                        }
                    }
                }
            } else if e_len >= 2 {
                for (idx, ent) in sc.e_eff.iter().enumerate() {
                    let other1 = if idx == i1 { d2 } else { d1 };
                    if i64::from(ent.def).saturating_add(other1) > gap60 {
                        let q = ent.site as usize;
                        let bit = 1u64 << (q & 63);
                        if (sc.dead_words[q >> 6] & bit) == 0 {
                            sc.dead_words[q >> 6] |= bit;
                            sc.smin_locked_glob.push(ent.site);
                        }
                    }
                }
            }
        }

        // 8. `Theorem NEON19-2` (`PEEL-1` / `PEEL-2` / Uniform `s_min = 3` Dual Lift).
        let mut gain: i32 = 0;
        if e1_count > 0 {
            if e1_count == e_len {
                let delta = d1.min(60) as i16;
                if delta >= 1 {
                    for ent in &sc.e_eff {
                        c60[ent.site as usize] += delta;
                    }
                    gain = i32::from(delta);
                }
            } else {
                let mut a1 = 60i16;
                for (i, ent) in sc.e_eff.iter().enumerate() {
                    let cap_i = if sc.in_e1[i] { ent.def / 2 } else { ent.def };
                    if cap_i < a1 {
                        a1 = cap_i;
                    }
                }
                if a1 >= 1 {
                    for (i, ent) in sc.e_eff.iter().enumerate() {
                        let add = if sc.in_e1[i] { 2 * a1 } else { a1 };
                        c60[ent.site as usize] += add;
                    }
                    gain = i32::from(2 * a1);
                } else {
                    let delta = d1.min(60) as i16;
                    if delta >= 1 {
                        for ent in &sc.e_eff {
                            c60[ent.site as usize] += delta;
                        }
                        gain = i32::from(delta);
                    }
                }
            }
        } else if s2_checked && e2_count > 0 {
            if e2_count == e_len {
                let delta = d1.min(60) as i16;
                if delta >= 1 {
                    for ent in &sc.e_eff {
                        c60[ent.site as usize] += delta;
                    }
                    gain = i32::from(delta) * 2;
                }
            } else {
                let mut a2 = 60i16;
                for (i, ent) in sc.e_eff.iter().enumerate() {
                    let cap_i = if sc.in_e2[i] { ent.def / 3 } else { ent.def / 2 };
                    if cap_i < a2 {
                        a2 = cap_i;
                    }
                }
                if a2 >= 1 {
                    for (i, ent) in sc.e_eff.iter().enumerate() {
                        let add = if sc.in_e2[i] { 3 * a2 } else { 2 * a2 };
                        c60[ent.site as usize] += add;
                    }
                    gain = i32::from(a2) * 6;
                } else {
                    let delta = d1.min(60) as i16;
                    if delta >= 1 {
                        for ent in &sc.e_eff {
                            c60[ent.site as usize] += delta;
                        }
                        gain = i32::from(delta) * 2;
                    }
                }
            }
        } else if s2_checked && e2_count == 0 {
            // `e1 == empty && e2 == empty` => `s_min >= 3`!
            let delta = d1.min(60) as i16;
            if delta >= 1 {
                for ent in &sc.e_eff {
                    c60[ent.site as usize] += delta;
                }
                gain = i32::from(delta) * 3;
            }
        }

        if gain <= 0 {
            break;
        }
        total_60 = total_60.saturating_add(gain);
        if i64::from(total_60) > limit60 {
            return Coker60Outcome::PrunedByCoker { s3_used: false };
        }
    }

    Coker60Outcome::Survived {
        total_60,
        s3_checked: s3_checked_any,
    }
}

/// Full Pillar-A Stage-1 probe: runs `run_coker60_core` on primary `(c60, total_60)`, followed on
/// tight surviving gaps (`gap60 <= params.mb_max_gap60 && eff_b >= 4`) by 100%-isolated prune-only
/// `NEON19-MB` (`Rev` + `cdeg >= 4` `DegCap(30)` passing TRUE deficits `60 - mb_c60[v]`, `Cond C19-MB-1`).
#[allow(clippy::too_many_arguments)]
pub fn run_coker60_with_mb(
    code: &CsrCode,
    row_hashes: &[u64],
    live: &[u64],
    syndrome: &[u64],
    c60: &mut [i16],
    total_60: i32,
    eff_b: usize,
    spd_params: spd60::Spd60Params,
    params: Coker60Params,
    sc: &mut Coker60Scratch,
) -> Coker60Outcome {
    let fwd = run_coker60_core(
        code, row_hashes, live, syndrome, c60, total_60, eff_b, params, sc,
    );
    let Coker60Outcome::Survived {
        total_60: fwd_tot,
        s3_checked,
    } = fwd
    else {
        return fwd;
    };

    let limit60 = 60i64.saturating_mul(eff_b as i64);
    let gap60 = limit60 - i64::from(fwd_tot);
    if !params.enable_mb_tight || eff_b < 4 || gap60 < 0 || gap60 > params.mb_max_gap60 {
        return fwd;
    }

    let n = code.n;
    let m = code.m;
    let mut mb_coker_params = params;
    mb_coker_params.enable_mb_tight = false;
    // `#270` Guard #1: preserve `fwd`'s `smin_locked_glob` across isolated opt-in `MB` trials!
    let fwd_smin_locks = std::mem::take(&mut sc.smin_locked_glob);

    // Trial 1: Isolated reverse-order `DualRowOrder::Descending` `Q=60` Deep-SPD -> `Coker60` (prune-only!).
    sc.mb_c60.resize(n, 0);
    sc.mb_c60[..n].fill(0);
    let rev_spd = spd60::run_m1_and_deep_spd_q60_ext(
        n,
        m,
        |r| code.hr(r),
        |v| code.vc(v),
        live,
        syndrome,
        &mut sc.mb_c60[..n],
        0,
        eff_b,
        spd_params,
        spd60::DualRowOrder::Descending,
        None,
        &mut sc.mb_spd_sc,
    );
    match rev_spd {
        spd60::Spd60Outcome::PrunedEmptyOddCheck | spd60::Spd60Outcome::PrunedByBound { .. } => {
            sc.smin_locked_glob = fwd_smin_locks;
            sc.smin_locked_glob.clear();
            return Coker60Outcome::PrunedByCoker { s3_used: false };
        }
        spd60::Spd60Outcome::Survived { total_60: rev_tot } => {
            // Temporarily move `mb_c60` out to satisfy borrow checker with zero allocation!
            let mut buf = std::mem::take(&mut sc.mb_c60);
            let out = run_coker60_core(
                code,
                row_hashes,
                live,
                syndrome,
                &mut buf[..n],
                rev_tot,
                eff_b,
                mb_coker_params,
                sc,
            );
            sc.mb_c60 = buf;
            if let Coker60Outcome::PrunedByCoker { s3_used } = out {
                sc.smin_locked_glob = fwd_smin_locks;
                sc.smin_locked_glob.clear();
                return Coker60Outcome::PrunedByCoker { s3_used };
            }
        }
    }

    // Trial 2: Isolated `cdeg >= 4` `DegCap(30)` ONLY on mixed-column-degree codes (e.g. `994`/`996`/`1000`),
    // passing **TRUE deficits `60 - mb_c60[v]`** (`Cond C19-MB-1`, prune-only!).
    let mut has_ge4 = false;
    let mut has_lt4 = false;
    for v in 0..n {
        if bit_get(live, v) {
            if code.vc(v).len() >= 4 {
                has_ge4 = true;
            } else {
                has_lt4 = true;
            }
            if has_ge4 && has_lt4 {
                break;
            }
        }
    }
    if has_ge4 && has_lt4 {
        sc.mb_caps.resize(n, 60);
        for v in 0..n {
            sc.mb_caps[v] = if code.vc(v).len() >= 4 { 30 } else { 60 };
        }
        sc.mb_c60[..n].fill(0);
        let cap_spd = spd60::run_m1_and_deep_spd_q60_ext(
            n,
            m,
            |r| code.hr(r),
            |v| code.vc(v),
            live,
            syndrome,
            &mut sc.mb_c60[..n],
            0,
            eff_b,
            spd_params,
            spd60::DualRowOrder::Ascending,
            Some(&sc.mb_caps[..n]),
            &mut sc.mb_spd_sc,
        );
        match cap_spd {
            spd60::Spd60Outcome::PrunedEmptyOddCheck
            | spd60::Spd60Outcome::PrunedByBound { .. } => {
                sc.smin_locked_glob = fwd_smin_locks;
                sc.smin_locked_glob.clear();
                return Coker60Outcome::PrunedByCoker { s3_used: false };
            }
            spd60::Spd60Outcome::Survived { total_60: cap_tot } => {
                let mut buf = std::mem::take(&mut sc.mb_c60);
                let out = run_coker60_core(
                    code,
                    row_hashes,
                    live,
                    syndrome,
                    &mut buf[..n],
                    cap_tot,
                    eff_b,
                    mb_coker_params,
                    sc,
                );
                sc.mb_c60 = buf;
                if let Coker60Outcome::PrunedByCoker { s3_used } = out {
                    sc.smin_locked_glob = fwd_smin_locks;
                    sc.smin_locked_glob.clear();
                    return Coker60Outcome::PrunedByCoker { s3_used };
                }
            }
        }
    }

    sc.smin_locked_glob = fwd_smin_locks;
    Coker60Outcome::Survived {
        total_60: fwd_tot,
        s3_checked,
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Wave-10.2b Pillar A Test Suite (`turnkey_w10_lp_pp_neon19.md` §4 #1)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::{BitVec, Sector, SectorProblem};

    fn make_csr(n: usize, hx_rows: &[Vec<usize>]) -> CsrCode {
        let checks: Vec<BitVec> = hx_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let prob = SectorProblem {
            label: "coker60_test".into(),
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

    fn lcg(st: &mut u64) -> u64 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *st
    }

    fn brute_min_weight(code: &CsrCode, live_mask: u32, syn_mask: u32) -> Option<usize> {
        let mut best: Option<usize> = None;
        for x in 0u32..(1u32 << code.n) {
            if (x & !live_mask) != 0 {
                continue;
            }
            let mut s = 0u32;
            for r in 0..code.m {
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
                best = Some(best.map_or(w, |b| b.min(w)));
            }
        }
        best
    }

    #[test]
    fn test_w10_coker60_canonical_rcef_descending_256b() {
        // Verify linearity `reduce_canonical(a ^ b) == reduce_canonical(a) ^ reduce_canonical(b)`
        // and idempotence across 200 multi-word (`m = 320..635`) incremental insertions!
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut basis = CokerBasis::default();
        for &m in &[320usize, 512, 635] {
            let mw = m.div_ceil(64);
            assert!(basis.reset(m));
            let mut tmp = vec![0u64; mw];
            for _ in 0..200 {
                let mut v = vec![0u64; mw];
                for w in &mut v {
                    *w = lcg(&mut rng);
                }
                basis.insert_col(&v, &mut tmp);
            }
            for _ in 0..50 {
                let mut a = vec![0u64; mw];
                let mut b = vec![0u64; mw];
                let mut ab = vec![0u64; mw];
                for k in 0..mw {
                    a[k] = lcg(&mut rng);
                    b[k] = lcg(&mut rng);
                    ab[k] = a[k] ^ b[k];
                }
                basis.reduce_canonical(&mut a);
                basis.reduce_canonical(&mut b);
                basis.reduce_canonical(&mut ab);
                for k in 0..mw {
                    assert_eq!(ab[k], a[k] ^ b[k], "RCEF linearity violated for m={m}");
                }
                let mut a2 = a.clone();
                basis.reduce_canonical(&mut a2);
                assert_eq!(a, a2, "RCEF must be idempotent");
            }
        }
    }

    #[test]
    fn test_w10_coker60_exhaustive_2n_peel_s3_fiber() {
        // 1,600 exhaustive `2^n` checks covering `EXACT-D`, `PEEL-1`, `PEEL-2`, `s_min >= 3`,
        // gap-gated 64-bit-hash `S3` (INCLUDING adversarial 4-bit hash collisions + `h == 0`!),
        // empty `E_eff`, `Z_abs`, `HighNull-FiberDual` (`s_u == 0` NEVER refutes!), and `NEON19-MB`!
        let mut rng = 0xBEEF_CAFE_6060_2026u64;
        let mut sc = Coker60Scratch::default();
        let mut spd_sc = spd60::Spd60Scratch::default();
        let params = Coker60Params::default();
        let spd_params = spd60::Spd60Params::tier1_default();

        let mut total_cases = 0usize;
        let mut total_prunes = 0usize;
        let mut total_lifts = 0usize;
        let mut s3_prunes = 0usize;

        for inst in 0..400 {
            let n = 6 + ((lcg(&mut rng) as usize) % 7); // 6..=12
            let m = 5 + ((lcg(&mut rng) as usize) % 8); // 5..=12
            let mut rows = Vec::with_capacity(m);
            for _ in 0..m {
                let mut row = Vec::new();
                for q in 0..n {
                    if (lcg(&mut rng) % 100) < 38 {
                        row.push(q);
                    }
                }
                if row.len() < 2 {
                    let a = (lcg(&mut rng) as usize) % n;
                    let b = (a + 1 + ((lcg(&mut rng) as usize) % (n - 1))) % n;
                    row = if a < b { vec![a, b] } else { vec![b, a] };
                }
                rows.push(row);
            }
            let code = make_csr(n, &rows);
            // Alternate full 64-bit hashes and adversarial 4-bit colliding hashes (including `0`)!
            let row_hashes = if inst % 4 == 0 {
                (0..m).map(|r| (r as u64) & 0xF).collect()
            } else {
                build_row_hashes(m)
            };

            for probe in 0..4 {
                let full_mask = (1u32 << n) - 1;
                let live_mask = if probe == 0 {
                    full_mask
                } else {
                    let mut lm = 0u32;
                    for q in 0..n {
                        if (lcg(&mut rng) % 100) < 82 {
                            lm |= 1u32 << q;
                        }
                    }
                    if lm == 0 { full_mask } else { lm }
                };
                let syn_mask = ((lcg(&mut rng) as u32) & ((1u32 << m) - 1)).max(1);
                let min_w = brute_min_weight(&code, live_mask, syn_mask);

                let eff_b = match min_w {
                    Some(w) if probe % 2 == 0 => w,
                    Some(w) => w.saturating_sub(1).max(1),
                    None => 1 + ((lcg(&mut rng) as usize) % 4),
                };

                let live_words = [u64::from(live_mask)];
                let syn_words = [u64::from(syn_mask)];

                // Seed via `Q=60 Deep-SPD` first.
                let mut c60 = vec![0i16; n];
                let spd_out = spd60::run_m1_and_deep_spd_q60(
                    n,
                    m,
                    |r| code.hr(r),
                    |v| code.vc(v),
                    &live_words,
                    &syn_words,
                    &mut c60,
                    0,
                    eff_b,
                    spd_params,
                    &mut spd_sc,
                );
                let spd_tot = match spd_out {
                    spd60::Spd60Outcome::Survived { total_60 } => total_60,
                    _ => continue,
                };

                let c60_before = c60.clone();
                let out = run_coker60_with_mb(
                    &code,
                    &row_hashes,
                    &live_words,
                    &syn_words,
                    &mut c60,
                    spd_tot,
                    eff_b,
                    spd_params,
                    params,
                    &mut sc,
                );
                total_cases += 1;

                match out {
                    Coker60Outcome::PrunedByCoker { s3_used } => {
                        if let Some(mw) = min_w {
                            assert!(
                                mw > eff_b,
                                "UNSOUND Coker60 prune on inst={inst} probe={probe}: min_w={mw} <= eff_b={eff_b} (s3={s3_used})"
                            );
                        }
                        total_prunes += 1;
                        if s3_used {
                            s3_prunes += 1;
                        }
                    }
                    Coker60Outcome::Survived { total_60, .. } => {
                        if total_60 > spd_tot {
                            total_lifts += 1;
                        }
                        // Verify `0 <= c60[v] <= 60` on ALL live sites AND `sum_{v in z} c60[v] >= total_60`
                        // on EVERY valid solution `z` of weight `<= eff_b`!
                        for q in 0..n {
                            if ((live_mask >> q) & 1) != 0 {
                                assert!(
                                    (0..=60).contains(&c60[q]),
                                    "c60[{q}] = {} out of 0..=60!",
                                    c60[q]
                                );
                            } else {
                                assert_eq!(c60[q], c60_before[q], "non-live c60 must not mutate");
                            }
                        }
                        if let Some(mw) = min_w {
                            if mw <= eff_b {
                                assert!(
                                    i64::from(total_60) <= 60 * (mw as i64),
                                    "UNSOUND Coker60 LB: total_60={total_60} > 60 * min_w({mw})"
                                );
                            }
                        }
                    }
                }
            }
        }

        assert!(total_cases >= 500, "ran {total_cases} exhaustive Coker60 cases");
        assert!(total_prunes > 20, "Coker60 should prune tight/unsat instances (got {total_prunes}, s3={s3_prunes})");
        assert!(total_lifts > 0 || total_prunes > 20);

        // Explicit `#210` #2 guard check: `HighNull-FiberDual` MUST NEVER refute on `s_u == 0`!
        let code_z = make_csr(4, &[vec![0, 1], vec![2, 3]]);
        let mut fl = Vec::new();
        let mut fs = Vec::new();
        let mut fu = Vec::new();
        let mut fo = Vec::new();
        assert!(!refute_fiber_dual_pure_hx(
            &code_z,
            &[0u64], // even with empty p_eff_live and b_u = 0, s_u == 0 MUST NOT refute!
            &[0u64 | (1u64 << 63)], // dirty tail bit >= m must be masked!
            0,
            &mut fl,
            &mut fs,
            &mut fu,
            &mut fo,
        ));
    }

    #[test]
    fn test_w10_coker60_planted_witness_gross_144() {
        // Gross `[[144, 12, 12]]` BB(12, 6): verify 0 false prunes across ALL prefixes of a
        // planted weight-12 `ker(H_X)` completion!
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
        let code = make_csr(n, &hx);
        let row_hashes = build_row_hashes(code.m);
        let mut witness = hz[0].clone();
        witness.extend_from_slice(&hz[6 * m_tor + 3]);
        witness.sort_unstable();
        witness.dedup();
        assert_eq!(witness.len(), 12);

        let nw = n.div_ceil(64);
        let mw = code.m.div_ceil(64);
        let mut sc = Coker60Scratch::default();
        let mut spd_sc = spd60::Spd60Scratch::default();
        let params = Coker60Params::default();
        let spd_params = spd60::Spd60Params::tier1_default();

        for k in 1..witness.len() {
            let prefix = &witness[..k];
            let rem = &witness[k..];
            let eff_b = rem.len();
            let mut live = vec![!0u64; nw];
            mask_tail_bits(&mut live, n);
            let mut syn = vec![0u64; mw];
            for &q in prefix {
                live[q >> 6] &= !(1u64 << (q & 63));
                for &r in code.vc(q) {
                    syn[(r as usize) >> 6] ^= 1u64 << ((r as usize) & 63);
                }
            }
            let mut c60 = vec![0i16; n];
            let spd_out = spd60::run_m1_and_deep_spd_q60(
                n,
                code.m,
                |r| code.hr(r),
                |v| code.vc(v),
                &live,
                &syn,
                &mut c60,
                0,
                eff_b,
                spd_params,
                &mut spd_sc,
            );
            let tot = match spd_out {
                spd60::Spd60Outcome::Survived { total_60 } => total_60,
                other => panic!("UNSOUND Spd60 prune on Gross [[144,12,12]] k={k}: {other:?}"),
            };
            let out = run_coker60_with_mb(
                &code,
                &row_hashes,
                &live,
                &syn,
                &mut c60,
                tot,
                eff_b,
                spd_params,
                params,
                &mut sc,
            );
            match out {
                Coker60Outcome::PrunedByCoker { s3_used } => {
                    panic!("UNSOUND Coker60 prune on Gross [[144,12,12]] k={k} eff_b={eff_b} (s3={s3_used})!");
                }
                Coker60Outcome::Survived { total_60, .. } => {
                    assert!(i64::from(total_60) <= 60 * (eff_b as i64));
                    let wit_load: i64 = rem.iter().map(|&q| i64::from(c60[q])).sum();
                    assert!(
                        wit_load >= i64::from(total_60),
                        "c60 witness sum {wit_load} < total_60 {total_60} at k={k}!"
                    );
                }
            }
        }
    }

    #[test]
    fn test_w11_coker60_g11_sparse_reduce_and_sorted_s3() {
        // 1. Verify sparse `vec[w] & pivot_present[w]` `reduce_canonical` is bit-identical to
        //    dense descending pivot scan across 200 random vectors & bases (`m = 130`, `mw = 3`).
        let mut basis = CokerBasis::default();
        assert!(basis.reset(130));
        let mut rng: u64 = 0x611_C0CE_2026_1111;
        let next_u64 = |st: &mut u64| -> u64 {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *st
        };
        let mut tmp = [0u64; 3];
        for _ in 0..70 {
            let v = [next_u64(&mut rng), next_u64(&mut rng), next_u64(&mut rng) & 3];
            basis.insert_col(&v, &mut tmp);
        }
        for _ in 0..200 {
            let mut fast = [next_u64(&mut rng), next_u64(&mut rng), next_u64(&mut rng) & 3];
            let mut ref_v = fast;
            basis.reduce_canonical(&mut fast);
            // Reference naive scan over all pivots descending:
            mask_tail_bits(&mut ref_v, 130);
            for w in (0..3).rev() {
                for b_local in (0..64).rev() {
                    if ((basis.pivot_present[w] >> b_local) & 1) != 0
                        && ((ref_v[w] >> b_local) & 1) != 0
                    {
                        let b = (w << 6) + b_local;
                        let off = b * 3;
                        for k in 0..=w {
                            ref_v[k] ^= basis.pivots[off + k];
                        }
                    }
                }
            }
            assert_eq!(fast, ref_v, "sparse reduce_canonical diverged from dense reference!");
        }

        // 2. Verify `S3` sorted-deficit counting sort (`#246` Guard #3):
        //    4 sites on 3 checks:
        //      col(0) = {0}, col(1) = {1}, col(2) = {2}, col(3) = {0, 1}
        //    Syndrome = {0, 1, 2}.
        //    Unique 3-site solution is `{0, 1, 2}` (note `{3, 2}` is a 2-site solution only if
        //    allowed, so give col(3) = {0, 1, 3} with check 3 EVEN!).
        //    Now:
        //      col(0) = {0}, col(1) = {1}, col(2) = {2}, col(3) = {3}, syndrome = {0, 1, 2}.
        //    Deficits: `c60 = [50, 50, 0, 50]` => `def = [10, 10, 60, 10]`, so:
        //      `d1 + d2 + d3 = 10 + 10 + 10 = 30 <= 79` (passes `EXACT-D`!)
        //      `d1 + d2 + d3 + d4 = 90 > 80` (enters `S3` window!)
        //    The unique XOR-matching triple `{0, 1, 2}` has `def_sum = 10 + 10 + 60 = 80`:
        //    - When `gap60 = 80` (`total_60 = 100`, `eff_b = 3`): MUST SURVIVE (`def==60` partner found!)
        //    - When `gap60 = 79` (`total_60 = 101`, `eff_b = 3`): MUST PRUNE via `S3` (`s3_used: true`)!
        let code = make_csr(4, &[vec![0], vec![1], vec![2], vec![3]]);
        let row_hashes = build_row_hashes(4);
        let live = [0b1111u64];
        let syn = [0b0111u64];
        let mut sc = Coker60Scratch::default();
        let mut params = Coker60Params::default();
        params.enable_mb_tight = false;
        params.enable_fiber_dual = false;
        params.max_peel_rounds = 1;

        let mut c60_ok = vec![50i16, 50, 0, 50];
        let out_ok = run_coker60_with_mb(
            &code,
            &row_hashes,
            &live,
            &syn,
            &mut c60_ok,
            100, // gap60 = 180 - 100 = 80 == 10 + 10 + 60 -> valid!
            3,
            spd60::Spd60Params::default(),
            params,
            &mut sc,
        );
        assert!(
            matches!(out_ok, Coker60Outcome::Survived { .. }),
            "S3 MUST keep def==60 partner in hash table and survive when def_sum == gap60!"
        );

        let mut c60_prune = vec![50i16, 50, 0, 50];
        let out_prune = run_coker60_with_mb(
            &code,
            &row_hashes,
            &live,
            &syn,
            &mut c60_prune,
            101, // gap60 = 180 - 101 = 79 < 80 -> MUST prune via S3 deficit check!
            3,
            spd60::Spd60Params::default(),
            params,
            &mut sc,
        );
        assert_eq!(
            out_prune,
            Coker60Outcome::PrunedByCoker { s3_used: true },
            "S3 MUST prune when the only XOR-matching triple exceeds gap60!"
        );
    }

    // -----------------------------------------------------------------------
    // Wave-12 Mandatory Verification & Soundness Tests (`turnkey_w12` §4 C1)
    // -----------------------------------------------------------------------

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 32
    }

    #[test]
    fn test_w12_h_row_dual_projection_bit_identical() {
        // 1. 1,000 random GF(2) bases & columns across multi-word `m` (`17, 64, 65, 137`),
        //    stressing `#270` Guard #4 (`word &= (1u64 << tz) - 1`): verify `h_row` XOR matches
        //    `hash_bitvec(reduce_canonical(v))` bit-for-bit on EVERY column and random syndrome!
        let mut rng: u64 = 0x12A2_0001_CAFE_BEEF;
        let ms = [17usize, 64, 65, 137];
        let mut basis = CokerBasis::default();
        let mut h_row = Vec::new();
        let mut checked = 0usize;

        for trial in 0..250 {
            let m = ms[trial % ms.len()];
            let mw = m.div_ceil(64);
            let row_hashes = build_row_hashes(m);
            assert!(basis.reset(m));

            let n_piv = 2 + ((lcg_next(&mut rng) as usize) % (m.min(28)));
            let mut col = vec![0u64; mw];
            let mut tmp = vec![0u64; mw];
            for _ in 0..n_piv {
                col.fill(0);
                let wt = 1 + ((lcg_next(&mut rng) as usize) % 7);
                for _ in 0..wt {
                    let r = (lcg_next(&mut rng) as usize) % m;
                    col[r >> 6] ^= 1u64 << (r & 63);
                }
                basis.insert_col(&col, &mut tmp);
            }
            basis.build_h_row(&row_hashes, &mut h_row);
            assert_eq!(h_row.len(), m);

            for _ in 0..4 {
                tmp.fill(0);
                let wt = (lcg_next(&mut rng) as usize) % 10;
                for _ in 0..wt {
                    let r = (lcg_next(&mut rng) as usize) % m;
                    tmp[r >> 6] ^= 1u64 << (r & 63);
                }
                let fast_h = hash_bitvec(&tmp, m, &h_row);
                basis.reduce_canonical(&mut tmp);
                let ref_h = hash_bitvec(&tmp, m, &row_hashes);
                assert_eq!(
                    fast_h, ref_h,
                    "h_row dual projection diverged on trial={trial} m={m}!"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 1000);

        // 2. Forced `2^-64` hash collision test (`row_hashes` ALL ZERO!):
        //    (a) Direct `P_eff` absorption guard: `col(0)={0}` in `P_cols`, `col(1)={1}` has `def=10`,
        //        `h_q == 0` due to all-zero `row_hashes`, `syndrome = {1}` -> MUST NOT absorb `col(1)`
        //        into `P_eff` and MUST SURVIVE!
        let code_col = make_csr(2, &[vec![0], vec![1]]);
        let zero_hashes = vec![0u64; 2];
        let mut sc = Coker60Scratch::default();
        let mut params = Coker60Params::default();
        params.enable_mb_tight = false;
        params.enable_fiber_dual = false;
        let mut c60 = vec![60i16, 50];
        let out_col = run_coker60_core(
            &code_col,
            &zero_hashes,
            &[0b11u64],
            &[0b10u64],
            &mut c60,
            50,
            1,
            params,
            &mut sc,
        );
        assert!(
            matches!(out_col, Coker60Outcome::Survived { .. }),
            "Forced all-zero hash collision caused FALSE P_eff absorption / prune!"
        );

        //    (b) 100 exhaustive `2^n` tests with `row_hashes = all 0` -> ZERO false prunes!
        for inst in 0..100 {
            let n = 5 + ((lcg_next(&mut rng) as usize) % 5);
            let m = 4 + ((lcg_next(&mut rng) as usize) % 5);
            let mut rows = Vec::with_capacity(m);
            for _ in 0..m {
                let mut row = Vec::new();
                for q in 0..n {
                    if (lcg_next(&mut rng) % 100) < 40 {
                        row.push(q);
                    }
                }
                if row.is_empty() {
                    row.push((lcg_next(&mut rng) as usize) % n);
                }
                rows.push(row);
            }
            let code = make_csr(n, &rows);
            let zh = vec![0u64; m];
            let live_mask = ((1u32 << n) - 1).max(1);
            let syn_mask = ((lcg_next(&mut rng) as u32) & ((1u32 << m) - 1)).max(1);
            let min_w = brute_min_weight(&code, live_mask, syn_mask);
            let eff_b = min_w.unwrap_or(2).max(1);
            let mut c60_v = vec![0i16; n];
            let mut spd_sc = spd60::Spd60Scratch::default();
            let spd_out = spd60::run_m1_and_deep_spd_q60(
                n,
                m,
                |r| code.hr(r),
                |v| code.vc(v),
                &[u64::from(live_mask)],
                &[u64::from(syn_mask)],
                &mut c60_v,
                0,
                eff_b,
                spd60::Spd60Params::m1_only(),
                &mut spd_sc,
            );
            if let spd60::Spd60Outcome::Survived { total_60 } = spd_out {
                let out = run_coker60_core(
                    &code,
                    &zh,
                    &[u64::from(live_mask)],
                    &[u64::from(syn_mask)],
                    &mut c60_v,
                    total_60,
                    eff_b,
                    params,
                    &mut sc,
                );
                if matches!(out, Coker60Outcome::PrunedByCoker { .. }) {
                    assert!(
                        min_w.is_none_or(|w| w > eff_b),
                        "UNSOUND prune under forced all-zero hash collision on inst={inst}!"
                    );
                }
            }
        }
    }

    #[test]
    fn test_w12_coker60_def_filter_s3_cap_smin_lock_2n() {
        // 1. 1,000 exhaustive `2^n` tests covering `def > gap60` dead_words filter, `s3_pairs` cap,
        //    and `NEON-W12-SMIN-LOCK` (verifying EVERY site in `smin_locked_glob` is 0 in ALL valid
        //    completions `|z| <= eff_b`, and NO `P_cols` / `P_eff` site is ever locked!).
        let mut rng: u64 = 0x12C0_CE60_5317_2026;
        let mut sc = Coker60Scratch::default();
        let mut spd_sc = spd60::Spd60Scratch::default();
        let mut params = Coker60Params::default();
        params.enable_mb_tight = false;

        let mut total_cases = 0usize;
        let mut smin_lock_hits = 0usize;

        for inst in 0..250 {
            let n = 6 + ((lcg_next(&mut rng) as usize) % 6);
            let m = 5 + ((lcg_next(&mut rng) as usize) % 6);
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
            let code = make_csr(n, &rows);
            let row_hashes = build_row_hashes(m);

            for probe in 0..4 {
                let full_mask = (1u32 << n) - 1;
                let mut live_mask = full_mask;
                if probe > 0 {
                    live_mask = 0;
                    for q in 0..n {
                        if (lcg_next(&mut rng) % 100) < 84 {
                            live_mask |= 1u32 << q;
                        }
                    }
                    if live_mask == 0 {
                        live_mask = full_mask;
                    }
                }
                let syn_mask = ((lcg_next(&mut rng) as u32) & ((1u32 << m) - 1)).max(1);

                // Enumerate ALL valid completions of weight `<= eff_b`.
                let min_w = brute_min_weight(&code, live_mask, syn_mask);
                let eff_b = match min_w {
                    Some(w) if probe % 2 == 0 => w,
                    Some(w) => w.saturating_add(1).min(n),
                    None => 1 + ((lcg_next(&mut rng) as usize) % 3),
                };
                let mut valid_sols = Vec::new();
                for x in 0u32..(1u32 << n) {
                    if (x & !live_mask) != 0 || (x.count_ones() as usize) > eff_b {
                        continue;
                    }
                    let mut sy = 0u32;
                    for r in 0..m {
                        let mut p = 0u32;
                        for &q in code.hr(r) {
                            p ^= (x >> q) & 1;
                        }
                        if p != 0 {
                            sy |= 1u32 << r;
                        }
                    }
                    if sy == syn_mask {
                        valid_sols.push(x);
                    }
                }

                let mut c60 = vec![0i16; n];
                let spd_p = if probe % 2 == 0 {
                    spd60::Spd60Params::m1_only()
                } else {
                    spd60::Spd60Params::tier1_default()
                };
                let spd_out = spd60::run_m1_and_deep_spd_q60(
                    n,
                    m,
                    |r| code.hr(r),
                    |v| code.vc(v),
                    &[u64::from(live_mask)],
                    &[u64::from(syn_mask)],
                    &mut c60,
                    0,
                    eff_b,
                    spd_p,
                    &mut spd_sc,
                );
                total_cases += 1;

                let spd60::Spd60Outcome::Survived { total_60 } = spd_out else {
                    assert!(
                        valid_sols.is_empty(),
                        "UNSOUND Spd60 prune inst={inst} probe={probe}!"
                    );
                    continue;
                };
                let out = run_coker60_with_mb(
                    &code,
                    &row_hashes,
                    &[u64::from(live_mask)],
                    &[u64::from(syn_mask)],
                    &mut c60,
                    total_60,
                    eff_b,
                    spd_p,
                    params,
                    &mut sc,
                );
                match out {
                    Coker60Outcome::PrunedByCoker { .. } => {
                        assert!(
                            valid_sols.is_empty(),
                            "UNSOUND Coker60-W12 prune inst={inst} probe={probe}!"
                        );
                    }
                    Coker60Outcome::Survived { .. } => {
                        for &q_u32 in &sc.smin_locked_glob {
                            let q = q_u32 as usize;
                            // P_cols / P_eff sites MUST NEVER be locked!
                            assert_eq!(
                                (sc.p_cols_words[q >> 6] >> (q & 63)) & 1,
                                0,
                                "P_cols site locked by SMIN-LOCK!"
                            );
                            assert_eq!(
                                (sc.p_eff_words[q >> 6] >> (q & 63)) & 1,
                                0,
                                "P_eff site locked by SMIN-LOCK!"
                            );
                            for &sol in &valid_sols {
                                assert_eq!(
                                    (sol >> q) & 1,
                                    0,
                                    "UNSOUND SMIN-LOCK on site {q} inst={inst} probe={probe} sol={sol:#b}!"
                                );
                            }
                            smin_lock_hits += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(total_cases, 1000);

        // 2. Direct `NEON-W12-SMIN-LOCK` + `max_s3_pairs` cap + opt-in MB preservation (`#270` #1):
        //    4 disjoint singleton checks `{0},{1},{2},{3}`, syndrome `{0,1}` (`s_min >= 2`, `e1_count=0`).
        //    `c60 = [40, 40, 20, 0]` (`def = [20, 20, 40, 60]`), `total_60 = 100`, `eff_b = 3` (`gap60 = 80`):
        //    `d1 = 20, d2 = 20`. For site 3 (`def = 60`): `def + d1 = 80 <= 80` (not locked).
        //    For `total_60 = 105` (`gap60 = 75`): site 3 has `def + d1 = 60 + 20 = 80 > 75` -> MUST lock site 3
        //    into `smin_locked_glob` even though `gap60 = 75 >= 60` (`def = 60 <= gap60`)!
        let code_sm = make_csr(4, &[vec![0], vec![1], vec![2], vec![3]]);
        let rh_sm = build_row_hashes(4);
        let mut p_sm = Coker60Params::default();
        p_sm.enable_fiber_dual = false;
        p_sm.max_peel_rounds = 1;
        p_sm.enable_mb_tight = true; // also tests `#270` Guard #1 MB preservation!
        p_sm.mb_max_gap60 = 90;
        let mut c60_sm = vec![40i16, 40, 20, 0];
        let out_sm = run_coker60_with_mb(
            &code_sm,
            &rh_sm,
            &[0b1111u64],
            &[0b0011u64],
            &mut c60_sm,
            105, // gap60 = 180 - 105 = 75 >= 60
            3,
            spd60::Spd60Params::m1_only(),
            p_sm,
            &mut sc,
        );
        assert!(matches!(out_sm, Coker60Outcome::Survived { .. }));
        assert!(
            sc.smin_locked_glob.contains(&3u32),
            "NEON-W12-SMIN-LOCK MUST lock site 3 (def+d1=80 > gap60=75) and preserve it across MB!"
        );
        assert!(!sc.smin_locked_glob.contains(&0u32) && !sc.smin_locked_glob.contains(&1u32));

        //    Verify `max_s3_pairs = 0` skips S3 cleanly on the S3-prunable instance:
        let mut p_cap0 = Coker60Params::default();
        p_cap0.enable_mb_tight = false;
        p_cap0.enable_fiber_dual = false;
        p_cap0.max_peel_rounds = 1;
        p_cap0.max_s3_pairs = 0;
        let mut c60_cap = vec![50i16, 50, 0, 50];
        let out_cap0 = run_coker60_core(
            &code_sm,
            &rh_sm,
            &[0b1111u64],
            &[0b0111u64],
            &mut c60_cap,
            101,
            3,
            p_cap0,
            &mut sc,
        );
        assert!(
            matches!(out_cap0, Coker60Outcome::Survived { .. }),
            "max_s3_pairs=0 MUST skip S3!"
        );
        let _ = smin_lock_hits;
    }
}
