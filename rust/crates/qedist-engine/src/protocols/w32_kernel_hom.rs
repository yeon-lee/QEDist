//! Wave 32 `W32-K1` (`+w32asymhom`, `+w32hcutw`): `0.000%`-drift `|Aut|=1` Homology & Wide-PP `HCut0` Kernels.
//!
//! Targets `21.2%` of all `|Aut|=1` cycles on Sapphire Rapids (`astra_feedback_w30.md §3`):
//! 1. `transposed_layer2_annihilate_limb`: `60 ns` bit-parallel transposed `u64` sweep replacing
//!    sequential `t = 0..k_dual` scatter/reduction in `run_w13_a1_post_elim` (`6.7%` ASYM) and
//!    `run_w13_a1_wide256` (PP giants `994/996/972`, Limb-0 short-circuit!).
//! 2. `HomHxCache512`: `'hom_classes`-scoped `32x -> 1x` `H_X` echelon cache (strictly isolated
//!    from `S18Scratch512` so nested `PROBE_1R` never clobbers cached pivots, and reset per
//!    `'hom_classes` invocation so cross-node syndromes never alias!) + `1 ZMM` (`v4`) / `2xYMM` (`v3`)
//!    vectorized `PW512` Gauss & Gray8 (`14.5%` ASYM).
//!
//! Strictly Dual-ISA pure (`0/0/0/0` forbidden AVX-512 on `x86_64-v3` musl; compile-time 5-feature
//! `v4` `#[cfg]` gates; zero `_pext_u64`/`_pdep_u64`; release bounds checks on all public APIs).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::simd::IsaLevel;
use crate::state::SearchState;

pub const PW4: usize = 4;
pub const PW512: usize = 8;
pub const MAX_COLS_512: usize = 511;

/// `60 ns` bit-parallel transposed `u64` Layer-2 annihilation check for one 64-logical limb
/// (`1 <= limb_k <= 64`).
///
/// Exact theorem (`astra_w32_pp §1`, `neon_w32 §2`, `#56` Catch #1):
/// - Propagates `h_col[j]: u64` (bit `t` = logical `t` at tight site `j`) across occupied pivots
///   `p` in strictly ascending order, recording `alpha_col[p] = h_col[p]` (pivot-index space)
///   and folding `if pivot_rhs[p] != 0 { h_acc ^= m; }`.
/// - ALL `t in 0..limb_k` satisfy `d_t in rowspan(P) && rhs_t == 0` **iff**:
///   `((h_acc | OR_{j free in 0..last_k} h_col[j]) & k_mask) == 0` (bitwise **OR**, never XOR!).
/// - On failure (`>90%` of calls!), returns `false` immediately without touching `l_combo_out`.
/// - On success, expands `alpha_col[p]` through `piv_combo(p)` into check-row combination space
///   `l_combo_out[0..limb_k]` (`0.000%` drift vs sequential `t = 0..limb_k` reduction!).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn transposed_layer2_annihilate_limb<FP, FC>(
    last_k: usize,
    last_has_pivot: [u64; PW4],
    piv_p: FP,
    piv_combo: FC,
    pivot_rhs: &[u8],
    h_col_in: &[u64],
    r_init: u64,
    limb_k: usize,
    l_combo_out: &mut [[u64; PW4]],
) -> bool
where
    FP: Fn(usize) -> [u64; PW4],
    FC: Fn(usize) -> [u64; PW4],
{
    assert!(last_k <= 255);
    assert!((last_has_pivot[3] >> 63) == 0);
    assert!((1..=64).contains(&limb_k));
    assert!(h_col_in.len() >= last_k);
    assert!(pivot_rhs.len() >= 255);
    assert!(l_combo_out.len() >= limb_k);

    let k_mask: u64 = if limb_k >= 64 {
        u64::MAX
    } else {
        (1u64 << limb_k) - 1
    };

    let mut h_col = [0u64; 256];
    for j in 0..last_k {
        h_col[j] = h_col_in[j] & k_mask;
    }
    let mut alpha_col = [0u64; 256];
    let mut h_acc = r_init & k_mask;

    for wi in 0..PW4 {
        let mut hp = last_has_pivot[wi];
        let base_p = wi << 6;
        while hp != 0 {
            let b_idx = hp.trailing_zeros() as usize;
            hp &= hp - 1;
            let p = base_p + b_idx;
            let m = h_col[p];
            alpha_col[p] = m;
            if m == 0 {
                continue;
            }
            if pivot_rhs[p] != 0 {
                h_acc ^= m;
            }
            let pv = piv_p(p);
            for w2 in wi..PW4 {
                let mut mask = pv[w2];
                if w2 == wi {
                    mask &= !(1u64 << b_idx);
                }
                let base2 = w2 << 6;
                while mask != 0 {
                    let j = base2 + (mask.trailing_zeros() as usize);
                    mask &= mask - 1;
                    h_col[j] ^= m;
                }
            }
        }
    }

    // Exact free-column check: MUST use bitwise OR across all free `j in 0..last_k`!
    let mut fail = h_acc;
    for j in 0..last_k {
        if ((last_has_pivot[j >> 6] >> (j & 63)) & 1) == 0 {
            fail |= h_col[j];
        }
    }
    if (fail & k_mask) != 0 {
        return false;
    }

    // Expand `alpha_col[p]` (pivot-index space) -> `l_combo_out[t]` (check-row combination space).
    for row in &mut l_combo_out[..limb_k] {
        *row = [0u64; PW4];
    }
    for wi in 0..PW4 {
        let mut hp = last_has_pivot[wi];
        let base_p = wi << 6;
        while hp != 0 {
            let b_idx = hp.trailing_zeros() as usize;
            hp &= hp - 1;
            let p = base_p + b_idx;
            let mut m = alpha_col[p] & k_mask;
            if m == 0 {
                continue;
            }
            let pc = piv_combo(p);
            while m != 0 {
                let t = m.trailing_zeros() as usize;
                m &= m - 1;
                let dst = &mut l_combo_out[t];
                dst[0] ^= pc[0];
                dst[1] ^= pc[1];
                dst[2] ^= pc[2];
                dst[3] ^= pc[3];
            }
        }
    }
    true
}

/// Vectorized `PW512` (`[u64; 8]`) XOR-assign: `dst[i] ^= src[i]` (`0..8`).
/// - Native `v4`: 1 ZMM `_mm512_xor_si512`
/// - Portable `v3` (`AVX2`): 2×YMM `_mm256_xor_si256`
/// - Scalar fallback: exact loop.
#[inline(always)]
pub fn xor_pw8_vec(dst: &mut [u64; PW512], src: &[u64; PW512], isa: IsaLevel) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if isa >= IsaLevel::Avx512Vpopcntdq {
            use std::arch::x86_64::{_mm512_loadu_si512, _mm512_storeu_si512, _mm512_xor_si512};
            unsafe {
                let a = _mm512_loadu_si512(dst.as_ptr().cast());
                let b = _mm512_loadu_si512(src.as_ptr().cast());
                _mm512_storeu_si512(dst.as_mut_ptr().cast(), _mm512_xor_si512(a, b));
            }
            return;
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if isa >= IsaLevel::Avx2 {
            // SAFETY: compile-time `avx2` guaranteed (zero runtime `OnceLock` check!).
            unsafe { xor_pw8_avx2(dst, src) };
            return;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if isa >= IsaLevel::Avx2 && crate::simd::detect_isa_level() >= IsaLevel::Avx2 {
            // SAFETY: `detect_isa_level() >= Avx2` checked `avx2`.
            unsafe { xor_pw8_avx2(dst, src) };
            return;
        }
    }
    let _ = isa;
    for j in 0..PW512 {
        dst[j] ^= src[j];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn xor_pw8_avx2(dst: &mut [u64; PW512], src: &[u64; PW512]) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256};
    let a0 = _mm256_loadu_si256(dst.as_ptr().cast());
    let b0 = _mm256_loadu_si256(src.as_ptr().cast());
    _mm256_storeu_si256(dst.as_mut_ptr().cast(), _mm256_xor_si256(a0, b0));
    let a1 = _mm256_loadu_si256(dst.as_ptr().add(4).cast());
    let b1 = _mm256_loadu_si256(src.as_ptr().add(4).cast());
    _mm256_storeu_si256(dst.as_mut_ptr().add(4).cast(), _mm256_xor_si256(a1, b1));
}

/// Vectorized `S20-Gray8` (`nu <= 8`, `PW512`) minimum-weight check:
/// returns `true` iff EVERY vector `x0 ^ span(basis[..nu])` has Hamming weight `> budget`.
#[inline]
pub fn gray8_min_wt_exceeds_budget(
    x0: &[u64; PW512],
    basis: &[[u64; PW512]; 8],
    nu: usize,
    budget: usize,
    isa: IsaLevel,
) -> bool {
    assert!(nu <= 8);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if isa >= IsaLevel::Avx512Vpopcntdq {
            // SAFETY: compile-time native `v4` guaranteed.
            return unsafe { gray8_exceeds_v4(x0, basis, nu, budget) };
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "popcnt"
    ))]
    {
        if isa >= IsaLevel::Avx2 {
            // SAFETY: compile-time `avx2,popcnt` guaranteed (zero runtime `OnceLock` check!).
            return unsafe { gray8_exceeds_avx2(x0, basis, nu, budget) };
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "popcnt"))
    ))]
    {
        if isa >= IsaLevel::Avx2 && crate::simd::detect_isa_level() >= IsaLevel::Avx2 {
            // SAFETY: `detect_isa_level() >= Avx2` checked `avx2,popcnt`.
            return unsafe { gray8_exceeds_avx2(x0, basis, nu, budget) };
        }
    }
    let _ = isa;
    gray8_exceeds_scalar(x0, basis, nu, budget)
}

#[inline]
pub fn gray8_exceeds_scalar(
    x0: &[u64; PW512],
    basis: &[[u64; PW512]; 8],
    nu: usize,
    budget: usize,
) -> bool {
    assert!(nu <= 8);
    let mut cur = *x0;
    let mut w0 = 0usize;
    for &w in &cur {
        w0 += w.count_ones() as usize;
    }
    if w0 <= budget {
        return false;
    }
    let total_steps = 1usize << nu;
    for step in 1..total_steps {
        let bit = step.trailing_zeros() as usize;
        let mut wt_cur = 0usize;
        for w in 0..PW512 {
            cur[w] ^= basis[bit][w];
            wt_cur += cur[w].count_ones() as usize;
        }
        if wt_cur <= budget {
            return false;
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn gray8_exceeds_avx2(
    x0: &[u64; PW512],
    basis: &[[u64; PW512]; 8],
    nu: usize,
    budget: usize,
) -> bool {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256};
    let mut cur_lo = _mm256_loadu_si256(x0.as_ptr().cast());
    let mut cur_hi = _mm256_loadu_si256(x0.as_ptr().add(4).cast());
    let mut lanes = *x0;
    let w0 = (lanes[0].count_ones()
        + lanes[1].count_ones()
        + lanes[2].count_ones()
        + lanes[3].count_ones()
        + lanes[4].count_ones()
        + lanes[5].count_ones()
        + lanes[6].count_ones()
        + lanes[7].count_ones()) as usize;
    if w0 <= budget {
        return false;
    }
    let mut b_lo = [_mm256_loadu_si256(x0.as_ptr().cast()); 8];
    let mut b_hi = [_mm256_loadu_si256(x0.as_ptr().add(4).cast()); 8];
    for i in 0..nu {
        b_lo[i] = _mm256_loadu_si256(basis[i].as_ptr().cast());
        b_hi[i] = _mm256_loadu_si256(basis[i].as_ptr().add(4).cast());
    }
    let total_steps = 1usize << nu;
    for step in 1..total_steps {
        let bit = step.trailing_zeros() as usize;
        cur_lo = _mm256_xor_si256(cur_lo, *b_lo.get_unchecked(bit));
        cur_hi = _mm256_xor_si256(cur_hi, *b_hi.get_unchecked(bit));
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), cur_lo);
        _mm256_storeu_si256(lanes.as_mut_ptr().add(4).cast(), cur_hi);
        let wt_cur = (lanes[0].count_ones()
            + lanes[1].count_ones()
            + lanes[2].count_ones()
            + lanes[3].count_ones()
            + lanes[4].count_ones()
            + lanes[5].count_ones()
            + lanes[6].count_ones()
            + lanes[7].count_ones()) as usize;
        if wt_cur <= budget {
            return false;
        }
    }
    true
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn gray8_exceeds_v4(
    x0: &[u64; PW512],
    basis: &[[u64; PW512]; 8],
    nu: usize,
    budget: usize,
) -> bool {
    use std::arch::x86_64::{
        _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_reduce_add_epi64, _mm512_xor_si512,
    };
    let mut cur = _mm512_loadu_si512(x0.as_ptr().cast());
    let w0 = _mm512_reduce_add_epi64(_mm512_popcnt_epi64(cur)) as usize;
    if w0 <= budget {
        return false;
    }
    let mut bv = [cur; 8];
    for i in 0..nu {
        bv[i] = _mm512_loadu_si512(basis[i].as_ptr().cast());
    }
    let total_steps = 1usize << nu;
    for step in 1..total_steps {
        let bit = step.trailing_zeros() as usize;
        cur = _mm512_xor_si512(cur, *bv.get_unchecked(bit));
        let wt_cur = _mm512_reduce_add_epi64(_mm512_popcnt_epi64(cur)) as usize;
        if wt_cur <= budget {
            return false;
        }
    }
    true
}

// =========================================================================
// `'hom_classes`-Scoped `32x -> 1x` `H_X` Echelon Cache (`HomHxCache512`)
// Strictly isolated from `S18Scratch512` (`PROBE_1R` cannot clobber it) and
// reset at every `'hom_classes` entry (cross-node syndromes never alias!).
// =========================================================================

pub struct HomHxCache512 {
    valid: bool,
    cached_nw: usize,
    cached_mask: [u64; 48],
    k: usize,
    a_words: usize,
    overflow: bool,
    hx_inconsistent: bool,
    tight_sites: [u32; MAX_COLS_512],
    has_pivot_hx: [u64; PW512],
    prhs_hx: [u64; PW512],
    piv_p_only: [[u64; PW512]; MAX_COLS_512],
    row_epoch: Vec<u16>,
    cur_epoch: u16,
    cand_rows: Vec<u32>,
    cand_p: Vec<[u64; PW512]>,
}

impl HomHxCache512 {
    pub fn new() -> Box<Self> {
        Box::new(Self {
            valid: false,
            cached_nw: 0,
            cached_mask: [0u64; 48],
            k: 0,
            a_words: 0,
            overflow: false,
            hx_inconsistent: false,
            tight_sites: [0u32; MAX_COLS_512],
            has_pivot_hx: [0u64; PW512],
            prhs_hx: [0u64; PW512],
            piv_p_only: [[0u64; PW512]; MAX_COLS_512],
            row_epoch: Vec::new(),
            cur_epoch: 0,
            cand_rows: Vec::with_capacity(1024),
            cand_p: Vec::new(),
        })
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.valid = false;
    }

    #[inline]
    fn ensure_m(&mut self, m: usize) {
        if self.row_epoch.len() < m + 1 {
            self.row_epoch.resize(m + 1, 0);
        }
        if self.cand_p.len() < m + 1 {
            self.cand_p.resize(m + 1, [0u64; PW512]);
        }
    }

    #[inline(always)]
    fn next_epoch(&mut self) -> u16 {
        self.cur_epoch = self.cur_epoch.wrapping_add(1);
        if self.cur_epoch == 0 {
            self.row_epoch.fill(0);
            self.cur_epoch = 1;
        }
        self.cur_epoch
    }

    /// Factor `H_X` on `mask[..nw]` ONCE per distinct `cb_mask` inside `'hom_classes`, then
    /// reduce ONLY `eq_slices` + run vectorized `S20-Gray8` (`0.000%` drift vs uncached!).
    ///
    /// **CRITICAL SOUNDNESS CONTRACT:** Caller MUST call `reset()` at the start of every
    /// `'hom_classes` loop (so `state.syndrome` / `state.ids` are 100% invariant across hits!).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn eval_with_extra(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        mask: &[u64],
        nw: usize,
        budget: usize,
        eq_slices: &[&[u64]],
        eq_rhs: &[u8],
        isa: IsaLevel,
    ) -> bool {
        assert!(
            nw <= 48
                && nw <= code.n_words
                && mask.len() >= nw
                && eq_slices.len() == eq_rhs.len()
                && state.ids.len() >= state.unsat_count
        );
        for &erow in eq_slices {
            assert!(erow.len() >= nw);
        }
        let cache_hit =
            self.valid && self.cached_nw == nw && self.cached_mask[..nw] == mask[..nw];

        if !cache_hit {
            self.valid = true;
            self.cached_nw = nw;
            self.cached_mask[..nw].copy_from_slice(&mask[..nw]);
            self.overflow = false;
            self.hx_inconsistent = false;

            let mut k = 0usize;
            for w in 0..nw {
                let mut bits = mask[w];
                let base = w << 6;
                while bits != 0 {
                    let q = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if q >= code.n {
                        continue;
                    }
                    if k >= MAX_COLS_512 {
                        self.overflow = true;
                        break;
                    }
                    self.tight_sites[k] = q as u32;
                    k += 1;
                }
                if self.overflow {
                    break;
                }
            }
            self.k = k;
            if self.overflow {
                return false;
            }
            if k == 0 {
                self.hx_inconsistent = state.unsat_count > 0;
                return self.hx_inconsistent || eq_rhs.iter().any(|&r| r != 0);
            }

            self.ensure_m(code.m);
            let epoch = self.next_epoch();
            self.cand_rows.clear();
            if code.single_word_checks {
                for i in 0..k {
                    let q = self.tight_sites[i] as usize;
                    let wi = i >> 6;
                    let bit = 1u64 << (i & 63);
                    for &packed in code.vc_packed(q) {
                        let c = (packed >> 6) as usize;
                        if unsafe { *self.row_epoch.get_unchecked(c) } != epoch {
                            unsafe {
                                *self.row_epoch.get_unchecked_mut(c) = epoch;
                                let p = self.cand_p.get_unchecked_mut(c);
                                *p = [0u64; PW512];
                                *p.get_unchecked_mut(wi) = bit;
                            }
                            self.cand_rows.push(c as u32);
                        } else {
                            unsafe {
                                *self.cand_p.get_unchecked_mut(c).get_unchecked_mut(wi) |= bit;
                            }
                        }
                    }
                }
            } else {
                for i in 0..k {
                    let q = self.tight_sites[i] as usize;
                    let wi = i >> 6;
                    let bit = 1u64 << (i & 63);
                    for &c_u32 in code.vc(q) {
                        let c = c_u32 as usize;
                        if unsafe { *self.row_epoch.get_unchecked(c) } != epoch {
                            unsafe {
                                *self.row_epoch.get_unchecked_mut(c) = epoch;
                                let p = self.cand_p.get_unchecked_mut(c);
                                *p = [0u64; PW512];
                                *p.get_unchecked_mut(wi) = bit;
                            }
                            self.cand_rows.push(c_u32);
                        } else {
                            unsafe {
                                *self.cand_p.get_unchecked_mut(c).get_unchecked_mut(wi) |= bit;
                            }
                        }
                    }
                }
            }

            let unsat_cnt = state.unsat_count;
            for ui in 0..unsat_cnt {
                let r = state.ids[ui] as usize;
                if self.row_epoch[r] != epoch {
                    self.hx_inconsistent = true;
                    return true;
                }
            }

            let a_words = (k + 63) >> 6;
            self.a_words = a_words;
            let mut has_pivot = [0u64; PW512];
            let mut prhs = [0u64; PW512];
            let rlen = self.cand_rows.len();
            for ri in 0..rlen {
                let c = unsafe { *self.cand_rows.get_unchecked(ri) as usize };
                let mut p = unsafe { *self.cand_p.get_unchecked(c) };
                let mut rhs = state.unsatisfied(c) as u8;
                let mut stored = false;
                'red_hx: for w in 0..a_words {
                    while p[w] != 0 {
                        let b_idx = p[w].trailing_zeros() as usize;
                        let bit = 1u64 << b_idx;
                        let piv = (w << 6) + b_idx;
                        if (has_pivot[w] & bit) != 0 {
                            let pv = unsafe { *self.piv_p_only.get_unchecked(piv) };
                            xor_pw8_vec(&mut p, &pv, isa);
                            rhs ^= ((prhs[w] >> b_idx) & 1) as u8;
                        } else {
                            unsafe {
                                *self.piv_p_only.get_unchecked_mut(piv) = p;
                            }
                            prhs[w] |= (rhs as u64) << b_idx;
                            has_pivot[w] |= bit;
                            stored = true;
                            break 'red_hx;
                        }
                    }
                }
                if !stored && rhs != 0 {
                    self.hx_inconsistent = true;
                    return true;
                }
            }
            self.has_pivot_hx = has_pivot;
            self.prhs_hx = prhs;
        }

        if self.overflow {
            return false;
        }
        if self.hx_inconsistent {
            return true;
        }
        if self.k == 0 {
            return eq_rhs.iter().any(|&r| r != 0);
        }

        // Fast incremental `eq_slices` reduction against cached `H_X` echelon!
        // Note: newly installed `eq` pivots ONLY land in slots where `self.has_pivot_hx` is 0,
        // so `self.piv_p_only` at occupied `H_X` slots is NEVER modified!
        let k = self.k;
        let a_words = self.a_words;
        let mut has_pivot = self.has_pivot_hx;
        let mut prhs = self.prhs_hx;

        for ei in 0..eq_slices.len() {
            let erow = eq_slices[ei];
            let mut p = [0u64; PW512];
            for i in 0..k {
                let q = self.tight_sites[i] as usize;
                if ((unsafe { *erow.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0 {
                    p[i >> 6] |= 1u64 << (i & 63);
                }
            }
            let mut rhs = eq_rhs[ei];
            let mut stored = false;
            'red_eq: for w in 0..a_words {
                while p[w] != 0 {
                    let b_idx = p[w].trailing_zeros() as usize;
                    let bit = 1u64 << b_idx;
                    let piv = (w << 6) + b_idx;
                    if (has_pivot[w] & bit) != 0 {
                        let pv = unsafe { *self.piv_p_only.get_unchecked(piv) };
                        xor_pw8_vec(&mut p, &pv, isa);
                        rhs ^= ((prhs[w] >> b_idx) & 1) as u8;
                    } else {
                        unsafe {
                            *self.piv_p_only.get_unchecked_mut(piv) = p;
                        }
                        prhs[w] |= (rhs as u64) << b_idx;
                        has_pivot[w] |= bit;
                        stored = true;
                        break 'red_eq;
                    }
                }
            }
            if !stored && rhs != 0 {
                return true;
            }
        }

        let mut rank = 0usize;
        for w in 0..a_words {
            rank += has_pivot[w].count_ones() as usize;
        }
        let nu = k - rank;
        if nu > 8 {
            return false;
        }

        let mut free_cols = [0u16; 8];
        let mut free_idx = [0u16; MAX_COLS_512];
        let mut fcnt = 0usize;
        for j in 0..k {
            if ((has_pivot[j >> 6] >> (j & 63)) & 1) == 0 {
                free_cols[fcnt] = j as u16;
                free_idx[j] = fcnt as u16;
                fcnt += 1;
            }
        }

        let mut rhs_eff = [0u8; MAX_COLS_512];
        let mut free_mask = [0u16; MAX_COLS_512];
        for p in (0..k).rev() {
            if ((has_pivot[p >> 6] >> (p & 63)) & 1) != 0 {
                let mut re = ((prhs[p >> 6] >> (p & 63)) & 1) as u8;
                let mut fm = 0u16;
                let mut r = unsafe { *self.piv_p_only.get_unchecked(p) };
                r[p >> 6] ^= 1u64 << (p & 63);
                for w in (p >> 6)..a_words {
                    let mut bits = r[w];
                    let base = w << 6;
                    while bits != 0 {
                        let q = base + (bits.trailing_zeros() as usize);
                        bits &= bits - 1;
                        if ((has_pivot[q >> 6] >> (q & 63)) & 1) != 0 {
                            re ^= rhs_eff[q];
                            fm ^= free_mask[q];
                        } else {
                            fm ^= 1u16 << (free_idx[q] as usize);
                        }
                    }
                }
                rhs_eff[p] = re;
                free_mask[p] = fm;
            }
        }

        let mut x0 = [0u64; PW512];
        let mut basis = [[0u64; PW512]; 8];
        for fi in 0..nu {
            let fc = free_cols[fi] as usize;
            basis[fi][fc >> 6] |= 1u64 << (fc & 63);
        }
        for p in 0..k {
            if ((has_pivot[p >> 6] >> (p & 63)) & 1) != 0 {
                let pw = p >> 6;
                let pbit = 1u64 << (p & 63);
                if rhs_eff[p] != 0 {
                    x0[pw] |= pbit;
                }
                let mut fm = free_mask[p];
                while fm != 0 {
                    let fi = fm.trailing_zeros() as usize;
                    fm &= fm - 1;
                    basis[fi][pw] |= pbit;
                }
            }
        }

        gray8_min_wt_exceeds_budget(&x0, &basis, nu, budget, isa)
    }
}

thread_local! {
    static HOM_HX_CACHE: RefCell<Option<Box<HomHxCache512>>> = const { RefCell::new(None) };
}

/// Reset the dedicated `'hom_classes` `H_X` echelon cache at the start of every `'hom_classes` loop.
#[inline]
pub fn reset_hom_hx_cache() {
    HOM_HX_CACHE.with(|cell| {
        if let Some(c) = cell.borrow_mut().as_mut() {
            c.reset();
        }
    });
}

/// Evaluate `zero_ca_and_gray8_with_extra` using the `'hom_classes`-scoped `H_X` echelon cache.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_hom_hx_cached(
    code: &CsrCode,
    state: &SearchState,
    mask: &[u64],
    nw: usize,
    budget: usize,
    eq_slices: &[&[u64]],
    eq_rhs: &[u8],
    isa: IsaLevel,
) -> bool {
    HOM_HX_CACHE.with(|cell| {
        let mut opt = cell.borrow_mut();
        let cache = opt.get_or_insert_with(HomHxCache512::new);
        cache.eval_with_extra(code, state, mask, nw, budget, eq_slices, eq_rhs, isa)
    })
}

// =========================================================================
// Wave 32 `W32-K3` (`+w32cutbr`, `S18CutBranch`):
// Exact `row(H_X)` odd-cut branch capture from sharpened `S18` `cut_ca`.
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutBranchCapture {
    None,
    Prune,
    Captured {
        sites: [u32; 8],
        len: u8,
        dropped_any: bool,
    },
}

/// Scan pure `row(H_X)` odd cuts `cut_ca[0..cut_cnt * stride]` (each `K = h_combo & free_mask`
/// with `h_combo in row(H_X)`, `h_combo . selected == 1 (mod 2)`).
///
/// Soundness theorem:
/// Every valid completion `x subseteq free_mask` of weight `<= budget` satisfies
/// `sum_{q in x} ell_q >= total_d4` and `ell_q <= 4`, hence EVERY `q in x` satisfies
/// `4 - ell_q <= g4` where `g4 = 4 * budget - total_d4`. Since `|x cap K|` is odd (`>= 1`),
/// `x` MUST intersect `V(K) = {q in K & free_mask : 4 - ell_q <= g4}`.
/// - If any cut has `V(K) == empty` -> `CutBranchCapture::Prune` (sound exact prune!).
/// - Otherwise returns the tightest cut with `1 <= |V(K)| <= 6` minimizing `(|V(K)|, sum_ell, first_site)`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn capture_s18_cut_branch(
    cut_ca: &[u64],
    stride: usize,
    cut_cnt: usize,
    nw: usize,
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    free_mask: &[u64],
    total_d4: i64,
    budget: usize,
) -> CutBranchCapture {
    assert!(stride > 0 && nw <= stride && nw <= 48);
    assert!(b0.len() >= nw && b1.len() >= nw && b2.len() >= nw && free_mask.len() >= nw);
    if cut_cnt == 0 {
        return CutBranchCapture::None;
    }
    let max_ci = cut_cnt.min(cut_ca.len() / stride);
    if max_ci == 0 {
        return CutBranchCapture::None;
    }
    if budget == 0 {
        return CutBranchCapture::Prune;
    }
    let g4: i128 = 4i128 * (budget as i128) - i128::from(total_d4);
    if g4 < 0 {
        return CutBranchCapture::Prune;
    }
    if g4 > 12 {
        for ci in 0..max_ci {
            let base = ci * stride;
            let mut any_free = 0u64;
            for w in 0..nw {
                any_free |= cut_ca[base + w] & free_mask[w];
            }
            if any_free == 0 {
                return CutBranchCapture::Prune;
            }
        }
        return CutBranchCapture::None;
    }

    let mut alive_mask = [0u64; 48];
    for w in 0..nw {
        let fm = free_mask[w];
        let b2w = b2[w];
        let b1w = b1[w];
        let b0w = b0[w];
        let lv_ok = match g4 {
            0 => b2w,
            1 => b2w | (b1w & b0w),
            2 => b2w | b1w,
            3 => b2w | b1w | b0w,
            _ => !0u64,
        };
        alive_mask[w] = fm & lv_ok;
    }

    let mut best_key = (u32::MAX, u32::MAX, u32::MAX);
    let mut best_sites = [0u32; 8];
    let mut best_len = 0u8;
    let mut best_dropped = false;

    for ci in 0..max_ci {
        let base = ci * stride;
        let mut v_pop = 0u32;
        let mut dropped_mask = 0u64;
        for w in 0..nw {
            let kf = cut_ca[base + w] & free_mask[w];
            let vm = kf & alive_mask[w];
            v_pop += vm.count_ones();
            dropped_mask |= kf & !vm;
        }
        if v_pop == 0 {
            return CutBranchCapture::Prune;
        }
        if v_pop > 6 || v_pop > best_key.0 {
            continue;
        }
        let mut sites = [0u32; 8];
        let mut idx = 0usize;
        let mut sum_ell = 0u32;
        for w in 0..nw {
            let mut vm = cut_ca[base + w] & alive_mask[w];
            let b2w = b2[w];
            let b1w = b1[w];
            let b0w = b0[w];
            let wbase = (w << 6) as u32;
            while vm != 0 {
                let bit = vm.trailing_zeros();
                vm &= vm - 1;
                sites[idx] = wbase + bit;
                idx += 1;
                let ell = if ((b2w >> bit) & 1) != 0 {
                    4u32
                } else {
                    ((((b1w >> bit) & 1) << 1) | ((b0w >> bit) & 1)) as u32
                };
                sum_ell += ell;
            }
        }
        debug_assert_eq!(idx, v_pop as usize);
        let key = (v_pop, sum_ell, sites[0]);
        if key < best_key {
            best_key = key;
            best_sites = sites;
            best_len = idx as u8;
            best_dropped = dropped_mask != 0;
        }
    }

    if best_len > 0 {
        CutBranchCapture::Captured {
            sites: best_sites,
            len: best_len,
            dropped_any: best_dropped,
        }
    } else {
        CutBranchCapture::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::detect_isa_level;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    #[test]
    fn transposed_layer2_exact_parity_vs_sequential() {
        let mut seed = 0x5733_324B_3154_5201u64;
        for limb_k in [1usize, 7, 14, 32, 63, 64] {
            let k_mask = if limb_k == 64 {
                u64::MAX
            } else {
                (1u64 << limb_k) - 1
            };
            for trial in 0..40usize {
                let last_k = 40 + (trial * 5) % 210;
                // Build a valid upper-triangular pivot table over `0..last_k`:
                let mut hp = [0u64; PW4];
                let mut piv_p = [[0u64; PW4]; 256];
                let mut piv_c = [[0u64; PW4]; 256];
                let mut piv_rhs = [0u8; 256];
                let mut installed_pivs = Vec::new();
                for p in 0..last_k {
                    if (lcg(&mut seed) % 4) != 0 {
                        let wi = p >> 6;
                        let bi = p & 63;
                        hp[wi] |= 1u64 << bi;
                        let mut row = [0u64; PW4];
                        row[wi] = 1u64 << bi;
                        for j in (p + 1)..last_k {
                            if (lcg(&mut seed) & 7) == 0 {
                                row[j >> 6] |= 1u64 << (j & 63);
                            }
                        }
                        piv_p[p] = row;
                        // Production pivot invariant: `piv_c[p][w] == 0` for `w > (p >> 6)`
                        // (each pivot only combines rows at indices `<= p`!).
                        let mut pc = [0u64; PW4];
                        for cw in 0..=wi {
                            pc[cw] = lcg(&mut seed);
                        }
                        pc[wi] &= u64::MAX >> (63 - (p & 63));
                        piv_c[p] = pc;
                        piv_rhs[p] = (lcg(&mut seed) & 1) as u8;
                        installed_pivs.push(p);
                    }
                }

                // Construct `h_col_in` and `r_init`:
                // Even trials -> force 100% contractible (linear combination of pivots + matching r_init)!
                // Odd trials -> perturb one free column or one RHS bit!
                let mut h_col_in = [0u64; 256];
                let mut r_init = 0u64;
                for t in 0..limb_k {
                    let tbit = 1u64 << t;
                    let mut rhs_t = 0u8;
                    for &p in &installed_pivs {
                        if (lcg(&mut seed) & 3) == 0 {
                            for w in 0..PW4 {
                                let mut bits = piv_p[p][w];
                                while bits != 0 {
                                    let j = (w << 6) + (bits.trailing_zeros() as usize);
                                    bits &= bits - 1;
                                    h_col_in[j] |= 0; // touch
                                    h_col_in[j] ^= tbit;
                                }
                            }
                            rhs_t ^= piv_rhs[p];
                        }
                    }
                    if rhs_t != 0 {
                        r_init |= tbit;
                    }
                }
                if trial % 3 == 1 {
                    // Flip one RHS bit -> MUST fail!
                    r_init ^= 1u64 << (trial % limb_k);
                } else if trial % 3 == 2 {
                    // Inject nonzero free column on TWO distinct free cols with same mask
                    // (verifies OR vs XOR bug never passes!)
                    let free_cols: Vec<usize> = (0..last_k)
                        .filter(|&j| ((hp[j >> 6] >> (j & 63)) & 1) == 0)
                        .collect();
                    if free_cols.len() >= 2 {
                        let bit = 1u64 << (trial % limb_k);
                        h_col_in[free_cols[0]] ^= bit;
                        h_col_in[free_cols[1]] ^= bit;
                    }
                }

                // Exact sequential reference (`s18_tightker.rs:6463-6625`):
                let mut seq_ok = true;
                let mut seq_combo = [[0u64; PW4]; 64];
                for t in 0..limb_k {
                    let mut p = [0u64; PW4];
                    for j in 0..last_k {
                        if ((h_col_in[j] >> t) & 1) != 0 {
                            p[j >> 6] |= 1u64 << (j & 63);
                        }
                    }
                    let mut c = [0u64; PW4];
                    let mut rhs = ((r_init >> t) & 1) as u8;
                    for w in 0..PW4 {
                        let mut rem = p[w] & hp[w];
                        while rem != 0 {
                            let b = rem.trailing_zeros() as usize;
                            let piv = (w << 6) + b;
                            for j in w..PW4 {
                                p[j] ^= piv_p[piv][j];
                            }
                            for j in 0..=w {
                                c[j] ^= piv_c[piv][j];
                            }
                            rhs ^= piv_rhs[piv];
                            rem = p[w] & hp[w];
                        }
                        if p[w] != 0 {
                            seq_ok = false;
                            break;
                        }
                    }
                    if !seq_ok || rhs != 0 {
                        seq_ok = false;
                        break;
                    }
                    seq_combo[t] = c;
                }

                let mut got_combo = [[0xDEAD_BEEFu64; PW4]; 64];
                let got_ok = transposed_layer2_annihilate_limb(
                    last_k,
                    hp,
                    |p| piv_p[p],
                    |p| piv_c[p],
                    &piv_rhs,
                    &h_col_in,
                    r_init & k_mask,
                    limb_k,
                    &mut got_combo[..limb_k],
                );
                assert_eq!(got_ok, seq_ok, "limb_k={limb_k} trial={trial}");
                if seq_ok {
                    assert_eq!(
                        &got_combo[..limb_k],
                        &seq_combo[..limb_k],
                        "l_combo mismatch limb_k={limb_k} trial={trial}"
                    );
                }
            }
        }
    }

    #[test]
    fn xor_pw8_and_gray8_vec_exact_parity() {
        let isa = detect_isa_level();
        let mut seed = 0x5733_3247_5241_5938u64;
        for _ in 0..64 {
            let mut a: [u64; PW512] = std::array::from_fn(|_| lcg(&mut seed));
            let b: [u64; PW512] = std::array::from_fn(|_| lcg(&mut seed));
            let mut ref_a = a;
            for j in 0..PW512 {
                ref_a[j] ^= b[j];
            }
            xor_pw8_vec(&mut a, &b, isa);
            assert_eq!(a, ref_a);
        }
        for nu in 0..=8usize {
            for trial in 0..12usize {
                let x0: [u64; PW512] = std::array::from_fn(|_| lcg(&mut seed) & lcg(&mut seed));
                let basis: [[u64; PW512]; 8] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| lcg(&mut seed) & lcg(&mut seed))
                });
                let budget = 80 + (trial * 19) % 120;
                let exp = gray8_exceeds_scalar(&x0, &basis, nu, budget);
                let got = gray8_min_wt_exceeds_budget(&x0, &basis, nu, budget, isa);
                assert_eq!(got, exp, "gray8 mismatch nu={nu} budget={budget}");
            }
        }
    }

    #[test]
    fn capture_s18_cut_branch_exact_cases() {
        let free = [0xFFFF_FFFF_FFFF_FFFFu64; 2];
        // Build (b0, b1, b2) levels:
        // site 0: ell=4 (b2=1)
        // site 1: ell=3 (b1=1, b0=1)
        // site 2: ell=2 (b1=1)
        // site 3: ell=1 (b0=1)
        // site 4: ell=0
        // site 5: ell=1 (b0=1)
        let b2 = [1u64 << 0, 0];
        let b1 = [(1u64 << 1) | (1u64 << 2), 0];
        let b0 = [(1u64 << 1) | (1u64 << 3) | (1u64 << 5), 0];

        // Case 1: g4 = 0 (budget=4, total_d4=16) -> only ell==4 alive.
        // Cut {1, 2, 3} has V(K) == empty -> Prune!
        let cut_empty = [(1u64 << 1) | (1u64 << 2) | (1u64 << 3), 0];
        assert_eq!(
            capture_s18_cut_branch(&cut_empty, 2, 1, 2, &b0, &b1, &b2, &free, 16, 4),
            CutBranchCapture::Prune
        );

        // Case 2: g4 = 1 (budget=4, total_d4=15) -> ell >= 3 alive ({0, 1}).
        // Cut0 = {0, 1, 4} -> V = {0, 1}, dropped_any = true, sum_ell = 7.
        // Cut1 = {0, 2, 3} -> V = {0}, dropped_any = true, sum_ell = 4 (smaller |V| wins!).
        let cuts_two = [
            (1u64 << 0) | (1u64 << 1) | (1u64 << 4),
            0,
            (1u64 << 0) | (1u64 << 2) | (1u64 << 3),
            0,
        ];
        match capture_s18_cut_branch(&cuts_two, 2, 2, 2, &b0, &b1, &b2, &free, 15, 4) {
            CutBranchCapture::Captured {
                sites,
                len,
                dropped_any,
            } => {
                assert_eq!(len, 1);
                assert_eq!(sites[0], 0);
                assert!(dropped_any);
            }
            other => panic!("unexpected capture: {other:?}"),
        }

        // Case 3: g4 = 4 (budget=4, total_d4=12) -> ALL sites alive (dropped_any == false!).
        // Cut0 = {0, 1} (sum_ell = 7), Cut1 = {3, 4} (sum_ell = 1) -> Cut1 wins lower sum_ell!
        let cuts_tie = [
            (1u64 << 0) | (1u64 << 1),
            0,
            (1u64 << 3) | (1u64 << 4),
            0,
        ];
        match capture_s18_cut_branch(&cuts_tie, 2, 2, 2, &b0, &b1, &b2, &free, 12, 4) {
            CutBranchCapture::Captured {
                sites,
                len,
                dropped_any,
            } => {
                assert_eq!(len, 2);
                assert_eq!(&sites[..2], &[3, 4]);
                assert!(!dropped_any);
            }
            other => panic!("unexpected capture: {other:?}"),
        }

        // Case 4: g4 = 13 -> None (wide gap skipped).
        assert_eq!(
            capture_s18_cut_branch(&cuts_tie, 2, 2, 2, &b0, &b1, &b2, &free, 3, 4),
            CutBranchCapture::None
        );
    }

    #[test]
    fn w32_kernel_end_to_end_exact_parity_and_mt() {
        use crate::state::{SearchStatus, SolverConfig};
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;

        // Build a 12-qubit weight-6 check code (exercises `D2` `hr_fixed8`/`row6` + `S18-Cut` + `W13-A1`!).
        let checks = vec![
            BitVec::from_support(12, &[0, 1, 2, 3, 4, 5]).unwrap(),
            BitVec::from_support(12, &[2, 3, 6, 7, 8, 9]).unwrap(),
            BitVec::from_support(12, &[4, 5, 8, 9, 10, 11]).unwrap(),
            BitVec::from_support(12, &[0, 1, 6, 7, 10, 11]).unwrap(),
            BitVec::from_support(12, &[0, 2, 4, 6, 8, 10]).unwrap(),
        ];
        let prob = SectorProblem {
            label: "w32_kernel_parity".into(),
            sector: Sector::X,
            n: 12,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };

        for cutoff in [1usize, 2, 3] {
            let mut cfg1 = SolverConfig::default();
            cfg1.threads = 1;
            cfg1.cutoff = cutoff;
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;

            let base =
                crate::protocols::run_sector_problem_by_name("w28-base", &prob, &cfg1).unwrap();

            // `0.000%` node-drift toggles: `+w32asymhom`, `+w32wd2`, and combined!
            for proto in [
                "w28-base+w32asymhom",
                "w28-base+w32wd2",
                "w28-base+w32asymhom+w32wd2",
            ] {
                let r1 = crate::protocols::run_sector_problem_by_name(proto, &prob, &cfg1).unwrap();
                let r4 = crate::protocols::run_sector_problem_by_name(proto, &prob, &cfg4).unwrap();
                assert_eq!(r1.status, base.status, "status drift {proto} cutoff={cutoff}");
                assert_eq!(r4.status, base.status, "mt status drift {proto} cutoff={cutoff}");
                assert_eq!(
                    r1.stats.nodes, base.stats.nodes,
                    "node drift {proto} cutoff={cutoff}"
                );
                if base.status == SearchStatus::Excluded {
                    assert_eq!(
                        r4.stats.nodes, r1.stats.nodes,
                        "mt node drift {proto} cutoff={cutoff}"
                    );
                } else {
                    assert!(
                        r4.witness.is_some(),
                        "mt missing witness {proto} cutoff={cutoff}"
                    );
                }
            }

            // Node-reducing toggles: `+w32hcutw`, `+w32cutbr`, and all-4 combined!
            for proto in [
                "w28-base+w32hcutw",
                "w28-base+w32cutbr",
                "w28-base+w32asymhom+w32hcutw+w32wd2+w32cutbr",
            ] {
                let r1 = crate::protocols::run_sector_problem_by_name(proto, &prob, &cfg1).unwrap();
                let r4 = crate::protocols::run_sector_problem_by_name(proto, &prob, &cfg4).unwrap();
                assert_eq!(r1.status, base.status, "status drift {proto} cutoff={cutoff}");
                assert_eq!(r4.status, base.status, "mt status drift {proto} cutoff={cutoff}");
                if base.status == SearchStatus::Excluded {
                    assert_eq!(
                        r4.stats.nodes, r1.stats.nodes,
                        "mt excluded node drift {proto} cutoff={cutoff}"
                    );
                }
            }
        }
    }
}
