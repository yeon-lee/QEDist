//! Wave 31b Kernel Primitives (`W31b-K1/K2/K3`, `0.000%` node drift, Dual-ISA pure):
//! - `W31b-K1` (`+w31s512v4`, `+w31panel`): Single-ZMM `PW=8` `v4` ops (`vpternlogq(0x78)`, `vpopcntq`, `vptestmq`)
//!   and 2-Pivot Method-of-Four-Russians 4-entry LUT panels for `PW=4` & `PW=8` (accelerates BOTH `v3` AVX2 & `v4`!).
//! - `W31b-K2` (`+w31step25`): Harley-Seal CSA 4/8-word AVX2 popcount (`v3`) + `VPOPCNTDQ` (`v4`).
//! - `W31b-K3` (`+w31v4d2d4`, `+w31cokerv4`): ZMM `D2` load update (`ge2 |= ge1 & M; ge1 |= M`) +
//!   batched `VPOPCNTDQ` Gray-code weight sweep (`gray_sweep_min_wt_words`, reusable by `w17_coker` / `W31b-B1/B2`).

use crate::simd::IsaLevel;

// =========================================================================
// W31b-K1 (`+w31panel`): 2-Pivot Method-of-Four-Russians 4-Entry LUT Panels
// Exact sequential reduction semantics `(r ^= bit0*P0) ^= bit1*P1` in ONE pass!
// =========================================================================

/// 2-pivot Method-of-Four-Russians reduction over a batch of `PW=4` (`256`-bit) rows + RHS bits.
///
/// Exact sequential identity:
/// - Let `b01 = (p0[p1_col >> 6] >> (p1_col & 63)) & 1`.
/// - Sequential `(r ^= bit0 * P0) ^= eff1 * P1` has `eff1 = bit1 ^ (bit0 & b01)`.
/// - Uses a 4-entry stack LUT `[0, P0, P1, P0 ^ P1]` so each target row performs at most ONE
///   256-bit XOR (`vpxor` on `v3` AVX2 & `v4`) instead of two sequential passes!
#[inline]
pub fn panel2_reduce_pw4(
    rows: &mut [[u64; 4]],
    rhs: &mut [u8],
    p0_col: usize,
    p0: &[u64; 4],
    p0_rhs: u8,
    p1_col: usize,
    p1: &[u64; 4],
    p1_rhs: u8,
    isa: IsaLevel,
) {
    assert_eq!(rows.len(), rhs.len());
    assert!(p0_col < 256 && p1_col < 256 && p0_col != p1_col);
    #[cfg(target_arch = "x86_64")]
    {
        if isa >= IsaLevel::Avx2 && crate::simd::detect_isa_level() >= IsaLevel::Avx2 {
            // SAFETY: `detect_isa_level() >= Avx2` checked `avx2`.
            unsafe {
                panel2_reduce_pw4_avx2(rows, rhs, p0_col, p0, p0_rhs, p1_col, p1, p1_rhs);
            }
            return;
        }
    }
    let _ = isa;
    panel2_reduce_pw4_scalar(rows, rhs, p0_col, p0, p0_rhs, p1_col, p1, p1_rhs);
}

#[inline]
pub fn panel2_reduce_pw4_scalar(
    rows: &mut [[u64; 4]],
    rhs: &mut [u8],
    p0_col: usize,
    p0: &[u64; 4],
    p0_rhs: u8,
    p1_col: usize,
    p1: &[u64; 4],
    p1_rhs: u8,
) {
    assert_eq!(rows.len(), rhs.len());
    assert!(p0_col < 256 && p1_col < 256 && p0_col != p1_col);
    let w0 = p0_col >> 6;
    let s0 = p0_col & 63;
    let w1 = p1_col >> 6;
    let s1 = p1_col & 63;
    let b01 = ((p0[w1] >> s1) & 1) as usize;

    let lut: [[u64; 4]; 4] = [
        [0; 4],
        *p0,
        *p1,
        [p0[0] ^ p1[0], p0[1] ^ p1[1], p0[2] ^ p1[2], p0[3] ^ p1[3]],
    ];
    let lut_rhs: [u8; 4] = [0, p0_rhs, p1_rhs, p0_rhs ^ p1_rhs];

    for (row, r_rhs) in rows.iter_mut().zip(rhs.iter_mut()) {
        let bit0 = ((row[w0] >> s0) & 1) as usize;
        let bit1 = ((row[w1] >> s1) & 1) as usize;
        let eff1 = bit1 ^ (bit0 & b01);
        let idx = bit0 | (eff1 << 1);
        if idx != 0 {
            let v = &lut[idx];
            row[0] ^= v[0];
            row[1] ^= v[1];
            row[2] ^= v[2];
            row[3] ^= v[3];
            *r_rhs ^= lut_rhs[idx];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn panel2_reduce_pw4_avx2(
    rows: &mut [[u64; 4]],
    rhs: &mut [u8],
    p0_col: usize,
    p0: &[u64; 4],
    p0_rhs: u8,
    p1_col: usize,
    p1: &[u64; 4],
    p1_rhs: u8,
) {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_xor_si256,
    };
    let w0 = p0_col >> 6;
    let s0 = p0_col & 63;
    let w1 = p1_col >> 6;
    let s1 = p1_col & 63;
    let b01 = ((p0[w1] >> s1) & 1) as usize;

    let v0 = _mm256_loadu_si256(p0.as_ptr().cast());
    let v1 = _mm256_loadu_si256(p1.as_ptr().cast());
    let lut = [_mm256_setzero_si256(), v0, v1, _mm256_xor_si256(v0, v1)];
    let lut_rhs: [u8; 4] = [0, p0_rhs, p1_rhs, p0_rhs ^ p1_rhs];

    for (row, r_rhs) in rows.iter_mut().zip(rhs.iter_mut()) {
        let bit0 = ((*row.get_unchecked(w0) >> s0) & 1) as usize;
        let bit1 = ((*row.get_unchecked(w1) >> s1) & 1) as usize;
        let eff1 = bit1 ^ (bit0 & b01);
        let idx = bit0 | (eff1 << 1);
        if idx != 0 {
            let cur = _mm256_loadu_si256(row.as_ptr().cast());
            _mm256_storeu_si256(row.as_mut_ptr().cast(), _mm256_xor_si256(cur, *lut.get_unchecked(idx)));
            *r_rhs ^= *lut_rhs.get_unchecked(idx);
        }
    }
}

/// 2-pivot Method-of-Four-Russians reduction over a batch of `PW=8` (`512`-bit) rows + RHS bits.
/// Uses a single 512-bit ZMM LUT on native `v4` (`1` XOR/row) and 2×YMM LUT on portable `v3` AVX2!
#[inline]
pub fn panel2_reduce_pw8(
    rows: &mut [[u64; 8]],
    rhs: &mut [u8],
    p0_col: usize,
    p0: &[u64; 8],
    p0_rhs: u8,
    p1_col: usize,
    p1: &[u64; 8],
    p1_rhs: u8,
    isa: IsaLevel,
) {
    assert_eq!(rows.len(), rhs.len());
    assert!(p0_col < 512 && p1_col < 512 && p0_col != p1_col);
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
            unsafe {
                panel2_reduce_pw8_v4(rows, rhs, p0_col, p0, p0_rhs, p1_col, p1, p1_rhs);
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if isa >= IsaLevel::Avx2 && crate::simd::detect_isa_level() >= IsaLevel::Avx2 {
            // SAFETY: `detect_isa_level() >= Avx2` checked `avx2`.
            unsafe {
                panel2_reduce_pw8_avx2(rows, rhs, p0_col, p0, p0_rhs, p1_col, p1, p1_rhs);
            }
            return;
        }
    }
    panel2_reduce_pw8_scalar(rows, rhs, p0_col, p0, p0_rhs, p1_col, p1, p1_rhs);
}

#[inline]
pub fn panel2_reduce_pw8_scalar(
    rows: &mut [[u64; 8]],
    rhs: &mut [u8],
    p0_col: usize,
    p0: &[u64; 8],
    p0_rhs: u8,
    p1_col: usize,
    p1: &[u64; 8],
    p1_rhs: u8,
) {
    assert_eq!(rows.len(), rhs.len());
    assert!(p0_col < 512 && p1_col < 512 && p0_col != p1_col);
    let w0 = p0_col >> 6;
    let s0 = p0_col & 63;
    let w1 = p1_col >> 6;
    let s1 = p1_col & 63;
    let b01 = ((p0[w1] >> s1) & 1) as usize;

    let mut p01 = [0u64; 8];
    for i in 0..8 {
        p01[i] = p0[i] ^ p1[i];
    }
    let lut: [[u64; 8]; 4] = [[0; 8], *p0, *p1, p01];
    let lut_rhs: [u8; 4] = [0, p0_rhs, p1_rhs, p0_rhs ^ p1_rhs];

    for (row, r_rhs) in rows.iter_mut().zip(rhs.iter_mut()) {
        let bit0 = ((row[w0] >> s0) & 1) as usize;
        let bit1 = ((row[w1] >> s1) & 1) as usize;
        let eff1 = bit1 ^ (bit0 & b01);
        let idx = bit0 | (eff1 << 1);
        if idx != 0 {
            let v = &lut[idx];
            for i in 0..8 {
                row[i] ^= v[i];
            }
            *r_rhs ^= lut_rhs[idx];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn panel2_reduce_pw8_avx2(
    rows: &mut [[u64; 8]],
    rhs: &mut [u8],
    p0_col: usize,
    p0: &[u64; 8],
    p0_rhs: u8,
    p1_col: usize,
    p1: &[u64; 8],
    p1_rhs: u8,
) {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_xor_si256,
    };
    let w0 = p0_col >> 6;
    let s0 = p0_col & 63;
    let w1 = p1_col >> 6;
    let s1 = p1_col & 63;
    let b01 = ((p0[w1] >> s1) & 1) as usize;

    let z = _mm256_setzero_si256();
    let p0_lo = _mm256_loadu_si256(p0.as_ptr().cast());
    let p0_hi = _mm256_loadu_si256(p0.as_ptr().add(4).cast());
    let p1_lo = _mm256_loadu_si256(p1.as_ptr().cast());
    let p1_hi = _mm256_loadu_si256(p1.as_ptr().add(4).cast());
    let lut_lo = [z, p0_lo, p1_lo, _mm256_xor_si256(p0_lo, p1_lo)];
    let lut_hi = [z, p0_hi, p1_hi, _mm256_xor_si256(p0_hi, p1_hi)];
    let lut_rhs: [u8; 4] = [0, p0_rhs, p1_rhs, p0_rhs ^ p1_rhs];

    for (row, r_rhs) in rows.iter_mut().zip(rhs.iter_mut()) {
        let bit0 = ((*row.get_unchecked(w0) >> s0) & 1) as usize;
        let bit1 = ((*row.get_unchecked(w1) >> s1) & 1) as usize;
        let eff1 = bit1 ^ (bit0 & b01);
        let idx = bit0 | (eff1 << 1);
        if idx != 0 {
            let r_lo = _mm256_loadu_si256(row.as_ptr().cast());
            let r_hi = _mm256_loadu_si256(row.as_ptr().add(4).cast());
            _mm256_storeu_si256(
                row.as_mut_ptr().cast(),
                _mm256_xor_si256(r_lo, *lut_lo.get_unchecked(idx)),
            );
            _mm256_storeu_si256(
                row.as_mut_ptr().add(4).cast(),
                _mm256_xor_si256(r_hi, *lut_hi.get_unchecked(idx)),
            );
            *r_rhs ^= *lut_rhs.get_unchecked(idx);
        }
    }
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
unsafe fn panel2_reduce_pw8_v4(
    rows: &mut [[u64; 8]],
    rhs: &mut [u8],
    p0_col: usize,
    p0: &[u64; 8],
    p0_rhs: u8,
    p1_col: usize,
    p1: &[u64; 8],
    p1_rhs: u8,
) {
    use std::arch::x86_64::{
        _mm512_loadu_si512, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_xor_si512,
    };
    let w0 = p0_col >> 6;
    let s0 = p0_col & 63;
    let w1 = p1_col >> 6;
    let s1 = p1_col & 63;
    let b01 = ((p0[w1] >> s1) & 1) as usize;

    let v0 = _mm512_loadu_si512(p0.as_ptr().cast());
    let v1 = _mm512_loadu_si512(p1.as_ptr().cast());
    let lut = [_mm512_setzero_si512(), v0, v1, _mm512_xor_si512(v0, v1)];
    let lut_rhs: [u8; 4] = [0, p0_rhs, p1_rhs, p0_rhs ^ p1_rhs];

    for (row, r_rhs) in rows.iter_mut().zip(rhs.iter_mut()) {
        let bit0 = ((*row.get_unchecked(w0) >> s0) & 1) as usize;
        let bit1 = ((*row.get_unchecked(w1) >> s1) & 1) as usize;
        let eff1 = bit1 ^ (bit0 & b01);
        let idx = bit0 | (eff1 << 1);
        if idx != 0 {
            let cur = _mm512_loadu_si512(row.as_ptr().cast());
            _mm512_storeu_si512(
                row.as_mut_ptr().cast(),
                _mm512_xor_si512(cur, *lut.get_unchecked(idx)),
            );
            *r_rhs ^= *lut_rhs.get_unchecked(idx);
        }
    }
}

// =========================================================================
// W31b-K1 (`+w31s512v4`): Single-ZMM `PW=8` Native `v4` Primitives
// =========================================================================

/// Single-ZMM `PW=8` masked XOR: `dst[i] ^= piv[i] & mask[i]`.
/// Uses single-instruction `_mm512_ternarylogic_epi64::<0x78>` on native `v4`.
#[inline(always)]
pub fn pw8_xor_masked(dst: &mut [u64; 8], piv: &[u64; 8], mask: &[u64; 8]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        use std::arch::x86_64::{
            _mm512_loadu_si512, _mm512_storeu_si512, _mm512_ternarylogic_epi64,
        };
        unsafe {
            let vd = _mm512_loadu_si512(dst.as_ptr().cast());
            let vp = _mm512_loadu_si512(piv.as_ptr().cast());
            let vm = _mm512_loadu_si512(mask.as_ptr().cast());
            // `0x78`: `A ^ (B & C)`
            _mm512_storeu_si512(
                dst.as_mut_ptr().cast(),
                _mm512_ternarylogic_epi64::<0x78>(vd, vp, vm),
            );
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    )))]
    {
        for i in 0..8 {
            dst[i] ^= piv[i] & mask[i];
        }
    }
}

/// Single-ZMM `PW=8` GF(2) dot parity `popcnt(a & b) & 1`.
#[inline(always)]
pub fn pw8_parity_dot(a: &[u64; 8], b: &[u64; 8]) -> u8 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        use std::arch::x86_64::{
            _mm512_and_si512, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_reduce_add_epi64,
        };
        unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().cast());
            let vb = _mm512_loadu_si512(b.as_ptr().cast());
            (_mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(va, vb))) & 1) as u8
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    )))]
    {
        let x = (a[0] & b[0])
            ^ (a[1] & b[1])
            ^ (a[2] & b[2])
            ^ (a[3] & b[3])
            ^ (a[4] & b[4])
            ^ (a[5] & b[5])
            ^ (a[6] & b[6])
            ^ (a[7] & b[7]);
        (x.count_ones() & 1) as u8
    }
}

/// Single-ZMM `PW=8` 8-lane intersection bitmask (`vptestmq` on native `v4`).
#[inline(always)]
pub fn pw8_test_mask(a: &[u64; 8], b: &[u64; 8]) -> u8 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        use std::arch::x86_64::{_mm512_loadu_si512, _mm512_test_epi64_mask};
        unsafe {
            let va = _mm512_loadu_si512(a.as_ptr().cast());
            let vb = _mm512_loadu_si512(b.as_ptr().cast());
            _mm512_test_epi64_mask(va, vb)
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    )))]
    {
        let mut m = 0u8;
        for i in 0..8 {
            if (a[i] & b[i]) != 0 {
                m |= 1u8 << i;
            }
        }
        m
    }
}

// =========================================================================
// W31b-K2 (`+w31step25`): Harley-Seal CSA AVX2 Popcount (`v3`) + `VPOPCNTDQ` (`v4`)
// =========================================================================

/// Fast popcount over `u64` slice using Harley-Seal CSA 16-word AVX2 reduction on portable `v3`
/// and `VPOPCNTDQ` on `v4` (`0/0/0/0` forbidden ISA on `v3`!).
#[inline]
pub fn csa_popcount_words(words: &[u64], isa: IsaLevel) -> u32 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if isa >= IsaLevel::Avx512Vpopcntdq && words.len() >= 4 {
            return crate::simd::popcount_words(words);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if isa >= IsaLevel::Avx2
            && words.len() >= 16
            && crate::simd::detect_isa_level() >= IsaLevel::Avx2
        {
            // SAFETY: `detect_isa_level() >= Avx2` checked `avx2`.
            return unsafe { csa_popcount_avx2(words) };
        }
    }
    let _ = isa;
    words.iter().map(|w| w.count_ones()).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn csa256(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
    c: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::{_mm256_and_si256, _mm256_or_si256, _mm256_xor_si256};
    let u = _mm256_xor_si256(a, b);
    let ones = _mm256_xor_si256(u, c);
    let twos = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    (ones, twos)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn popcnt256_lut(v: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        _mm256_add_epi8, _mm256_and_si256, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
    };
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, //
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let low4 = _mm256_set1_epi8(0x0F);
    let lo = _mm256_and_si256(v, low4);
    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), low4);
    let p = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
    _mm256_sad_epu8(p, _mm256_setzero_si256())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn csa_popcount_avx2(words: &[u64]) -> u32 {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_slli_epi64,
        _mm256_storeu_si256,
    };
    let n = words.len();
    let mut i = 0usize;
    let mut total = _mm256_setzero_si256();
    let mut ones = _mm256_setzero_si256();
    let mut twos = _mm256_setzero_si256();
    let mut fours = _mm256_setzero_si256();

    // Harley-Seal 16-word (4xYMM -> 1x popcnt256_lut of `eights`) CSA loop:
    while i + 16 <= n {
        let v0 = _mm256_loadu_si256(words.as_ptr().add(i).cast());
        let v1 = _mm256_loadu_si256(words.as_ptr().add(i + 4).cast());
        let (o1, tw_a) = csa256(ones, v0, v1);
        let v2 = _mm256_loadu_si256(words.as_ptr().add(i + 8).cast());
        let v3 = _mm256_loadu_si256(words.as_ptr().add(i + 12).cast());
        let (o2, tw_b) = csa256(o1, v2, v3);
        ones = o2;
        let (t1, fr_a) = csa256(twos, tw_a, tw_b);
        twos = t1;
        // Wait: 4 YMMs produce at most 2 carries into `twos` -> 1 carry into `fours`;
        // accumulate `fours` every 2 iterations (32 words) or fold `fr_a` directly via 1 LUT!
        let f1 = std::arch::x86_64::_mm256_xor_si256(fours, fr_a);
        let eights = std::arch::x86_64::_mm256_and_si256(fours, fr_a);
        fours = f1;
        total = _mm256_add_epi64(total, popcnt256_lut(eights));
        i += 16;
    }

    total = _mm256_slli_epi64::<3>(total);
    total = _mm256_add_epi64(total, _mm256_slli_epi64::<2>(popcnt256_lut(fours)));
    total = _mm256_add_epi64(total, _mm256_slli_epi64::<1>(popcnt256_lut(twos)));
    total = _mm256_add_epi64(total, popcnt256_lut(ones));

    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), total);
    let mut acc = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i < n {
        acc += words.get_unchecked(i).count_ones() as u64;
        i += 1;
    }
    acc as u32
}

// =========================================================================
// W31b-K3 (`+w31v4d2d4` & `+w31cokerv4`): ZMM `D2` Update + Batched Gray Sweep
// =========================================================================

/// Bit-parallel `D2` thermometer load increment: `ge2 |= ge1 & mask; ge1 |= mask`.
/// Single-pass 512-bit ZMM on native `v4`, 256-bit AVX2 on `v3`, scalar fallback.
#[inline]
pub fn d2_add_mask_words(ge1: &mut [u64], ge2: &mut [u64], mask: &[u64]) {
    assert_eq!(ge1.len(), ge2.len());
    assert_eq!(ge1.len(), mask.len());
    let n = ge1.len();
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        use std::arch::x86_64::{
            _mm512_loadu_si512, _mm512_or_si512, _mm512_storeu_si512, _mm512_ternarylogic_epi64,
        };
        let mut i = 0;
        while i + 8 <= n {
            unsafe {
                let g1 = _mm512_loadu_si512(ge1.as_ptr().add(i).cast());
                let g2 = _mm512_loadu_si512(ge2.as_ptr().add(i).cast());
                let m = _mm512_loadu_si512(mask.as_ptr().add(i).cast());
                // `0xF8` = `A | (B & C)` = `g2 | (g1 & m)`
                _mm512_storeu_si512(
                    ge2.as_mut_ptr().add(i).cast(),
                    _mm512_ternarylogic_epi64::<0xF8>(g2, g1, m),
                );
                _mm512_storeu_si512(ge1.as_mut_ptr().add(i).cast(), _mm512_or_si512(g1, m));
            }
            i += 8;
        }
        while i < n {
            let m = unsafe { *mask.get_unchecked(i) };
            let g1 = unsafe { *ge1.get_unchecked(i) };
            unsafe {
                *ge2.get_unchecked_mut(i) |= g1 & m;
                *ge1.get_unchecked_mut(i) = g1 | m;
            }
            i += 1;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    )))]
    {
        for i in 0..n {
            let m = mask[i];
            ge2[i] |= ge1[i] & m;
            ge1[i] |= m;
        }
    }
}

/// Batched `VPOPCNTDQ` / scalar Gray-code minimum-weight sweep over affine subspace `base ^ span(basis)`.
///
/// Returns `(min_wt, best_gray_mask)` over all `2^(basis.len())` vectors (with `basis.len() <= 20`).
/// Exported for `w17_coker.rs`, `W31b-B1` (`+w31ctail`), and `W31b-B2` (`+w31afftail`)!
#[inline]
pub fn gray_sweep_min_wt_words<const W: usize>(
    base: &[u64; W],
    basis: &[[u64; W]],
    isa: IsaLevel,
) -> (u32, u32) {
    debug_assert!(basis.len() <= 20);
    let dim = basis.len();
    let total = 1usize << dim;
    let mut cur = *base;
    let mut cur_mask = 0u32;
    let mut best_wt = fast_wt_w::<W>(&cur, isa);
    let mut best_mask = 0u32;

    for step in 1..total {
        let j = step.trailing_zeros() as usize;
        cur_mask ^= 1u32 << j;
        let bj = unsafe { basis.get_unchecked(j) };
        fast_xor_w::<W>(&mut cur, bj);
        let wt = fast_wt_w::<W>(&cur, isa);
        if wt < best_wt {
            best_wt = wt;
            best_mask = cur_mask;
            if best_wt == 0 {
                break;
            }
        }
    }
    (best_wt, best_mask)
}

#[inline(always)]
fn fast_xor_w<const W: usize>(dst: &mut [u64; W], src: &[u64; W]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        use std::arch::x86_64::{
            _mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256, _mm512_loadu_si512,
            _mm512_storeu_si512, _mm512_xor_si512,
        };
        let mut i = 0;
        while i + 8 <= W {
            unsafe {
                let a = _mm512_loadu_si512(dst.as_ptr().add(i).cast());
                let b = _mm512_loadu_si512(src.as_ptr().add(i).cast());
                _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), _mm512_xor_si512(a, b));
            }
            i += 8;
        }
        if i + 4 <= W {
            unsafe {
                let a = _mm256_loadu_si256(dst.as_ptr().add(i).cast());
                let b = _mm256_loadu_si256(src.as_ptr().add(i).cast());
                _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), _mm256_xor_si256(a, b));
            }
            i += 4;
        }
        while i < W {
            dst[i] ^= src[i];
            i += 1;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    )))]
    {
        for i in 0..W {
            dst[i] ^= src[i];
        }
    }
}

#[inline(always)]
fn fast_wt_w<const W: usize>(v: &[u64; W], isa: IsaLevel) -> u32 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if isa >= IsaLevel::Avx512Vpopcntdq && W >= 4 {
            use std::arch::x86_64::{
                _mm256_loadu_si256, _mm256_popcnt_epi64, _mm256_storeu_si256, _mm512_add_epi64,
                _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_reduce_add_epi64,
                _mm512_setzero_si512,
            };
            let mut i = 0;
            let mut acc = 0u64;
            if W >= 8 {
                let mut z = unsafe { _mm512_setzero_si512() };
                while i + 8 <= W {
                    unsafe {
                        z = _mm512_add_epi64(
                            z,
                            _mm512_popcnt_epi64(_mm512_loadu_si512(v.as_ptr().add(i).cast())),
                        );
                    }
                    i += 8;
                }
                acc += unsafe { _mm512_reduce_add_epi64(z) } as u64;
            }
            if i + 4 <= W {
                let mut lanes = [0u64; 4];
                unsafe {
                    let pc = _mm256_popcnt_epi64(_mm256_loadu_si256(v.as_ptr().add(i).cast()));
                    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), pc);
                }
                acc += lanes[0] + lanes[1] + lanes[2] + lanes[3];
                i += 4;
            }
            while i < W {
                acc += v[i].count_ones() as u64;
                i += 1;
            }
            return acc as u32;
        }
    }
    let _ = isa;
    let mut acc = 0u32;
    for &w in v {
        acc += w.count_ones();
    }
    acc
}

// =========================================================================
// W31b-K1 (`+w31panel`, `#26 Catch W31b-4`): Aligned 2-Bit Pair-Pivot Shortcut
// Exact 0.000%-drift 25%-fewer-steps echelon reduction for `PW=4` & `PW=8`
// =========================================================================

/// Aligned 2-bit pair-pivot metadata for upper-triangular row-by-row echelon tables (`PW=4` or `PW=8`).
///
/// Invariant for every word `w in 0..PW` and even column `2k`:
/// - `ready[w]` only ever has EVEN bits (`0, 2, ..., 62`) set.
/// - Bit `2k` of `ready[w]` is `1` iff BOTH pivots `64*w + 2k` and `64*w + 2k + 1` are installed
///   AND the caller's paired-XOR table holds `pair[32*w + k] = piv[64*w + 2k] ^ piv[64*w + 2k + 1]`.
/// - Bit `2k+1` of `b01[w]` equals bit `2k+1` of `piv[64*w + 2k].p[w]` whenever bit `2k` of `ready[w]` is `1`.
///
/// Inner loop decision (100% branchless, zero shift overflow even at `b == 63`):
/// - `let is_pair = ((ready_w & ((cur ^ b01_w) >> 1)) & bit) != 0;`
/// - When `is_pair == true`, sequential 1-bit elimination would hit BOTH `b = 2k` AND `b + 1 = 2k + 1`,
///   so XORing `pair[32*w + (b >> 1)]` once clears BOTH bits identically (`0.000%` drift, `25%` fewer serial steps!).
/// - In trace mode, `tw |= bit | ((bit << 1) & 0u64.wrapping_sub(u64::from(is_pair)))`.
#[derive(Clone, Copy)]
pub struct PairPivotMeta<const PW: usize> {
    pub ready: [u64; PW],
    pub b01: [u64; PW],
}

impl<const PW: usize> PairPivotMeta<PW> {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            ready: [0u64; PW],
            b01: [0u64; PW],
        }
    }

    /// Returns `true` iff sequential elimination from lowest set bit `bit = 1u64 << b` of `cur`
    /// hits BOTH `b` (even) and `b + 1`, and the precomputed pair-XOR entry is ready.
    #[inline(always)]
    pub fn should_use_pair(ready_w: u64, b01_w: u64, cur: u64, bit: u64) -> bool {
        ((ready_w & ((cur ^ b01_w) >> 1)) & bit) != 0
    }

    /// Branchless trace-word update: sets `bit`, plus `bit << 1` iff `is_pair` is `true`.
    #[inline(always)]
    pub fn trace_bits(bit: u64, is_pair: bool) -> u64 {
        bit | ((bit << 1) & 0u64.wrapping_sub(u64::from(is_pair)))
    }

    /// Update metadata when pivot `(w, b)` has just been installed into `hp[w]` (`hp[w] |= 1 << b`).
    /// Returns `Some(even_b)` iff the aligned pair `(even_b, even_b + 1)` just became complete and
    /// the caller must write `pair[32*w + (even_b >> 1)] = piv[64*w + even_b] ^ piv[64*w + even_b + 1]`
    /// and pass `p0_w = piv[64*w + even_b].p[w]` to `commit_pair`.
    #[inline(always)]
    pub fn pair_just_completed(hp_w: u64, b: usize) -> Option<usize> {
        let even_b = b & !1;
        let pair_mask = 3u64 << even_b;
        if (hp_w & pair_mask) == pair_mask {
            Some(even_b)
        } else {
            None
        }
    }

    /// Record a completed aligned pair `(even_b, even_b + 1)` in word `w` using `p0_w = piv[64*w + even_b].p[w]`.
    #[inline(always)]
    pub fn commit_pair(&mut self, w: usize, even_b: usize, p0_w: u64) {
        self.b01[w] |= p0_w & (1u64 << (even_b + 1));
        self.ready[w] |= 1u64 << even_b;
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
    fn panel2_pw4_and_pw8_exact_sequential_parity() {
        let isa = detect_isa_level();
        let mut seed = 0x5041_4E45_4C32_0001u64;

        // PW=4: verify BOTH `b01 == 0` AND `b01 == 1` against true sequential 2-step reduction!
        for force_b01 in [0u64, 1u64] {
            let p0_col = 17usize;
            let p1_col = 143usize;
            let mut p0 = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
            let mut p1 = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
            p0[p0_col >> 6] |= 1u64 << (p0_col & 63);
            if force_b01 == 1 {
                p0[p1_col >> 6] |= 1u64 << (p1_col & 63);
            } else {
                p0[p1_col >> 6] &= !(1u64 << (p1_col & 63));
            }
            p1[p1_col >> 6] |= 1u64 << (p1_col & 63);
            let p0_rhs = (lcg(&mut seed) & 1) as u8;
            let p1_rhs = (lcg(&mut seed) & 1) as u8;

            let mut rows_seq: Vec<[u64; 4]> = (0..64)
                .map(|_| [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)])
                .collect();
            let mut rhs_seq: Vec<u8> = (0..64).map(|_| (lcg(&mut seed) & 1) as u8).collect();
            let mut rows_got = rows_seq.clone();
            let mut rhs_got = rhs_seq.clone();

            // True sequential oracle:
            for (r, rr) in rows_seq.iter_mut().zip(rhs_seq.iter_mut()) {
                if ((r[p0_col >> 6] >> (p0_col & 63)) & 1) != 0 {
                    for i in 0..4 {
                        r[i] ^= p0[i];
                    }
                    *rr ^= p0_rhs;
                }
                if ((r[p1_col >> 6] >> (p1_col & 63)) & 1) != 0 {
                    for i in 0..4 {
                        r[i] ^= p1[i];
                    }
                    *rr ^= p1_rhs;
                }
            }

            panel2_reduce_pw4(
                &mut rows_got,
                &mut rhs_got,
                p0_col,
                &p0,
                p0_rhs,
                p1_col,
                &p1,
                p1_rhs,
                isa,
            );
            assert_eq!(rows_got, rows_seq, "PW=4 panel2 row mismatch b01={force_b01}");
            assert_eq!(rhs_got, rhs_seq, "PW=4 panel2 rhs mismatch b01={force_b01}");
        }

        // PW=8: verify BOTH `b01 == 0` AND `b01 == 1` against true sequential 2-step reduction!
        for force_b01 in [0u64, 1u64] {
            let p0_col = 73usize;
            let p1_col = 419usize;
            let mut p0: [u64; 8] = std::array::from_fn(|_| lcg(&mut seed));
            let mut p1: [u64; 8] = std::array::from_fn(|_| lcg(&mut seed));
            p0[p0_col >> 6] |= 1u64 << (p0_col & 63);
            if force_b01 == 1 {
                p0[p1_col >> 6] |= 1u64 << (p1_col & 63);
            } else {
                p0[p1_col >> 6] &= !(1u64 << (p1_col & 63));
            }
            p1[p1_col >> 6] |= 1u64 << (p1_col & 63);
            let p0_rhs = (lcg(&mut seed) & 1) as u8;
            let p1_rhs = (lcg(&mut seed) & 1) as u8;

            let mut rows_seq: Vec<[u64; 8]> = (0..64)
                .map(|_| std::array::from_fn(|_| lcg(&mut seed)))
                .collect();
            let mut rhs_seq: Vec<u8> = (0..64).map(|_| (lcg(&mut seed) & 1) as u8).collect();
            let mut rows_got = rows_seq.clone();
            let mut rhs_got = rhs_seq.clone();

            for (r, rr) in rows_seq.iter_mut().zip(rhs_seq.iter_mut()) {
                if ((r[p0_col >> 6] >> (p0_col & 63)) & 1) != 0 {
                    for i in 0..8 {
                        r[i] ^= p0[i];
                    }
                    *rr ^= p0_rhs;
                }
                if ((r[p1_col >> 6] >> (p1_col & 63)) & 1) != 0 {
                    for i in 0..8 {
                        r[i] ^= p1[i];
                    }
                    *rr ^= p1_rhs;
                }
            }

            panel2_reduce_pw8(
                &mut rows_got,
                &mut rhs_got,
                p0_col,
                &p0,
                p0_rhs,
                p1_col,
                &p1,
                p1_rhs,
                isa,
            );
            assert_eq!(rows_got, rows_seq, "PW=8 panel2 row mismatch b01={force_b01}");
            assert_eq!(rhs_got, rhs_seq, "PW=8 panel2 rhs mismatch b01={force_b01}");
        }
    }

    #[test]
    fn pw8_ops_csa_popcnt_d2_update_and_gray_sweep_exact_parity() {
        let isa = detect_isa_level();
        let mut seed = 0x5733_3162_0000_BEEFu64;

        // PW=8 masked XOR, dot parity, test mask
        for _ in 0..64 {
            let mut dst: [u64; 8] = std::array::from_fn(|_| lcg(&mut seed));
            let piv: [u64; 8] = std::array::from_fn(|_| lcg(&mut seed));
            let mask: [u64; 8] = std::array::from_fn(|_| lcg(&mut seed));
            let mut ref_dst = dst;
            for i in 0..8 {
                ref_dst[i] ^= piv[i] & mask[i];
            }
            pw8_xor_masked(&mut dst, &piv, &mask);
            assert_eq!(dst, ref_dst);

            let ref_par = ((0..8).fold(0u64, |acc, i| acc ^ (piv[i] & mask[i])).count_ones() & 1) as u8;
            assert_eq!(pw8_parity_dot(&piv, &mask), ref_par);

            let ref_tm = (0..8).fold(0u8, |acc, i| acc | if (piv[i] & mask[i]) != 0 { 1 << i } else { 0 });
            assert_eq!(pw8_test_mask(&piv, &mask), ref_tm);
        }

        // CSA popcount across nw = 0..=64
        for nw in 0..=64usize {
            let w: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let exp: u32 = w.iter().map(|x| x.count_ones()).sum();
            assert_eq!(csa_popcount_words(&w, isa), exp, "CSA popcount mismatch nw={nw}");
        }

        // d2_add_mask_words across nw = 0..=48
        for nw in 0..=48usize {
            let mut g1: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let mut g2: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let m: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let mut ref1 = g1.clone();
            let mut ref2 = g2.clone();
            for i in 0..nw {
                ref2[i] |= ref1[i] & m[i];
                ref1[i] |= m[i];
            }
            d2_add_mask_words(&mut g1, &mut g2, &m);
            assert_eq!(g1, ref1);
            assert_eq!(g2, ref2);
        }

        // Gray sweep exact parity against brute-force enumeration (`dim = 8`, `W = 12`)
        let base: [u64; 12] = std::array::from_fn(|_| lcg(&mut seed));
        let basis: Vec<[u64; 12]> = (0..8)
            .map(|_| std::array::from_fn(|_| lcg(&mut seed)))
            .collect();
        let (got_wt, got_mask) = gray_sweep_min_wt_words::<12>(&base, &basis, isa);
        let mut exp_wt = u32::MAX;
        for m in 0u32..(1u32 << 8) {
            let mut v = base;
            for j in 0..8 {
                if ((m >> j) & 1) != 0 {
                    for w in 0..12 {
                        v[w] ^= basis[j][w];
                    }
                }
            }
            let wt: u32 = v.iter().map(|x| x.count_ones()).sum();
            if wt < exp_wt {
                exp_wt = wt;
            }
        }
        assert_eq!(got_wt, exp_wt);
        // Verify returned `got_mask` actually achieves `got_wt`!
        let mut check_v = base;
        for j in 0..8 {
            if ((got_mask >> j) & 1) != 0 {
                for w in 0..12 {
                    check_v[w] ^= basis[j][w];
                }
            }
        }
        assert_eq!(check_v.iter().map(|x| x.count_ones()).sum::<u32>(), got_wt);
    }

    #[test]
    fn pair_pivot_shortcut_exact_parity_pw4_and_pw8() {
        fn check_pw<const PW: usize, const HALF: usize>(seed_init: u64) {
            let mut seed = seed_init;
            let cols = 64 * PW;
            let n_rows = cols + 160;
            let rows: Vec<[u64; PW]> = (0..n_rows)
                .map(|r| {
                    let mut v = [0u64; PW];
                    for w in 0..PW {
                        // Mix dense & sparse & high-bit (bit 62/63) rows to hit all edge cases!
                        let x = lcg(&mut seed);
                        v[w] = if r % 5 == 0 {
                            x & lcg(&mut seed)
                        } else if r % 7 == 0 {
                            x | (3u64 << 62)
                        } else {
                            x
                        };
                    }
                    v
                })
                .collect();

            // Reference 1-bit sequential echelon + combo + trace:
            let mut hp_ref = [0u64; PW];
            let mut piv_p_ref = vec![[0u64; PW]; cols];
            let mut piv_c_ref = vec![[0u64; PW]; cols];
            let mut dep_ref: Vec<([u64; PW], [u64; PW])> = Vec::new();

            for &row in &rows {
                let mut p = row;
                let mut combo = [0u64; PW];
                let mut tr = [0u64; PW];
                let mut installed = false;
                'r: for w in 0..PW {
                    while p[w] != 0 {
                        let b = p[w].trailing_zeros() as usize;
                        let bit = 1u64 << b;
                        let idx = (w << 6) + b;
                        if (hp_ref[w] & bit) == 0 {
                            combo[w] |= bit;
                            piv_p_ref[idx] = p;
                            piv_c_ref[idx] = combo;
                            hp_ref[w] |= bit;
                            installed = true;
                            break 'r;
                        }
                        for j in 0..PW {
                            p[j] ^= piv_p_ref[idx][j];
                            combo[j] ^= piv_c_ref[idx][j];
                        }
                        tr[w] |= bit;
                    }
                }
                if !installed {
                    dep_ref.push((combo, tr));
                }
            }

            // Pair-Pivot Shortcut echelon (also re-seeding half-way to test non-zero `hp_init`!):
            let mut hp = [0u64; PW];
            let mut piv_p = vec![[0u64; PW]; cols];
            let mut piv_c = vec![[0u64; PW]; cols];
            let mut pair_p = vec![[0u64; PW]; HALF];
            let mut pair_c = vec![[0u64; PW]; HALF];
            let mut meta = PairPivotMeta::<PW>::new();
            let mut dep_got: Vec<([u64; PW], [u64; PW])> = Vec::new();
            let mut pair_hits = 0usize;

            for (ri, &row) in rows.iter().enumerate() {
                if ri == 37 {
                    // Simulate entering a second bucket with pre-existing `hp` by rebuilding `meta`!
                    meta = PairPivotMeta::<PW>::new();
                    for w in 0..PW {
                        let mut both = (hp[w] & (hp[w] >> 1)) & 0x5555_5555_5555_5555u64;
                        while both != 0 {
                            let eb = both.trailing_zeros() as usize;
                            both &= both - 1;
                            let k = (w << 5) + (eb >> 1);
                            let i0 = (w << 6) + eb;
                            let i1 = i0 + 1;
                            for j in 0..PW {
                                pair_p[k][j] = piv_p[i0][j] ^ piv_p[i1][j];
                                pair_c[k][j] = piv_c[i0][j] ^ piv_c[i1][j];
                            }
                            meta.commit_pair(w, eb, piv_p[i0][w]);
                        }
                    }
                }
                let mut p = row;
                let mut combo = [0u64; PW];
                let mut tr = [0u64; PW];
                let mut installed = false;
                'r2: for w in 0..PW {
                    let occ = hp[w];
                    let ready_w = meta.ready[w];
                    let b01_w = meta.b01[w];
                    let mut cur = p[w];
                    let mut tw = 0u64;
                    while cur != 0 {
                        let b = cur.trailing_zeros() as usize;
                        let bit = 1u64 << b;
                        let idx = (w << 6) + b;
                        if (occ & bit) == 0 {
                            combo[w] |= bit;
                            piv_p[idx] = p;
                            piv_c[idx] = combo;
                            hp[w] |= bit;
                            if let Some(eb) = PairPivotMeta::<PW>::pair_just_completed(hp[w], b) {
                                let k = (w << 5) + (eb >> 1);
                                let i0 = (w << 6) + eb;
                                let i1 = i0 + 1;
                                for j in 0..PW {
                                    pair_p[k][j] = piv_p[i0][j] ^ piv_p[i1][j];
                                    pair_c[k][j] = piv_c[i0][j] ^ piv_c[i1][j];
                                }
                                meta.commit_pair(w, eb, piv_p[i0][w]);
                            }
                            installed = true;
                            break 'r2;
                        }
                        let is_pair = PairPivotMeta::<PW>::should_use_pair(ready_w, b01_w, cur, bit);
                        if is_pair {
                            pair_hits += 1;
                            let k = (w << 5) + (b >> 1);
                            cur ^= pair_p[k][w];
                            for j in 0..PW {
                                p[j] ^= pair_p[k][j];
                                combo[j] ^= pair_c[k][j];
                            }
                        } else {
                            cur ^= piv_p[idx][w];
                            for j in 0..PW {
                                p[j] ^= piv_p[idx][j];
                                combo[j] ^= piv_c[idx][j];
                            }
                        }
                        tw |= PairPivotMeta::<PW>::trace_bits(bit, is_pair);
                    }
                    tr[w] = tw;
                }
                if !installed {
                    dep_got.push((combo, tr));
                }
            }

            assert!(pair_hits > 0, "pair-pivot shortcut never triggered for PW={PW}");
            assert_eq!(hp, hp_ref, "hp mismatch PW={PW}");
            assert_eq!(piv_p, piv_p_ref, "piv_p mismatch PW={PW}");
            assert_eq!(piv_c, piv_c_ref, "piv_c mismatch PW={PW}");
            assert_eq!(dep_got, dep_ref, "dependent (combo, tr) mismatch PW={PW}");
        }

        check_pw::<4, 128>(0x5041_4952_5057_0004u64);
        check_pw::<8, 256>(0x5041_4952_5057_0008u64);
    }
}
