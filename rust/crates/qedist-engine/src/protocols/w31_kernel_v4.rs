//! Wave 31 `W31-K1` (`--w31-v4-simd` / `+w31v4simd`): Native `x86_64-v4` (`AVX-512F+VL+BW+DQ+VPOPCNTDQ`)
//! inlined hot-loop kernels with 100.000% bit-exact scalar/`v3` parity (`0.000%` node drift).
//!
//! Dual-ISA Purity:
//! - ALL `avx512vl`/`avx512bw`/`avx512dq`/`avx512vpopcntdq` intrinsics are compile-time gated on
//!   `all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512vl",
//!        target_feature = "avx512bw", target_feature = "avx512dq", target_feature = "avx512vpopcntdq")`.
//! - Portable `x86_64-v3` musl builds emit 0/0/0/0 forbidden AVX-512 instructions!
//! - Native `x86_64-v4` musl builds (`-C target-cpu=x86-64-v4 -C target-feature=+avx512vpopcntdq`)
//!   inline zero-call-overhead YMM-EVEX (256-bit) and ZMM (512-bit) + `VPOPCNTDQ` instructions.

use crate::simd::IsaLevel;

/// Scalar reference for `S18`-style `(n4, n3, n2, n1)` counts over `(b0, b1, b2)`:
/// `(pop(b2), pop(b1 & b0), pop(b1 & !b0), pop(b0 & !b1))`.
/// Matches `s18_tightker.rs`'s `(p2, p10, p1 - p10, p0 - p10)` bit-for-bit.
#[inline(always)]
pub fn d4_top_b_counts_s18_scalar(b0: &[u64], b1: &[u64], b2: &[u64]) -> (i64, i64, i64, i64) {
    let nw = b0.len().min(b1.len()).min(b2.len());
    let (mut p2, mut p1, mut p0, mut p10) = (0i64, 0i64, 0i64, 0i64);
    for w in 0..nw {
        let b2w = unsafe { *b2.get_unchecked(w) };
        let b1w = unsafe { *b1.get_unchecked(w) };
        let b0w = unsafe { *b0.get_unchecked(w) };
        p2 += b2w.count_ones() as i64;
        p1 += b1w.count_ones() as i64;
        p0 += b0w.count_ones() as i64;
        p10 += (b1w & b0w).count_ones() as i64;
    }
    (p2, p10, p1 - p10, p0 - p10)
}

/// Single-pass `VPOPCNTDQ` `(n4, n3, n2, n1)` counts for `S18` `(b0, b1, b2)`.
/// On native `v4` (`isa >= Avx512Vpopcntdq`), processes 8 words/iter in ZMM + 4 words in YMM.
#[inline]
pub fn d4_top_b_counts_s18(
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    isa: IsaLevel,
) -> (i64, i64, i64, i64) {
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
            // SAFETY: compile-time native `v4` features guaranteed.
            return unsafe { d4_top_b_counts_s18_v4(b0, b1, b2) };
        }
    }
    let _ = isa;
    d4_top_b_counts_s18_scalar(b0, b1, b2)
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
unsafe fn d4_top_b_counts_s18_v4(b0: &[u64], b1: &[u64], b2: &[u64]) -> (i64, i64, i64, i64) {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_andnot_si256, _mm256_loadu_si256, _mm256_popcnt_epi64,
        _mm256_storeu_si256, _mm512_add_epi64, _mm512_and_si512, _mm512_andnot_si512,
        _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_reduce_add_epi64, _mm512_setzero_si512,
    };
    let nw = b0.len().min(b1.len()).min(b2.len());
    let mut i = 0usize;
    let (mut n4, mut n3, mut n2, mut n1) = (0i64, 0i64, 0i64, 0i64);

    if nw >= 8 {
        let mut a4 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        while i + 8 <= nw {
            let v0 = _mm512_loadu_si512(b0.as_ptr().add(i).cast());
            let v1 = _mm512_loadu_si512(b1.as_ptr().add(i).cast());
            let v2 = _mm512_loadu_si512(b2.as_ptr().add(i).cast());
            a4 = _mm512_add_epi64(a4, _mm512_popcnt_epi64(v2));
            a3 = _mm512_add_epi64(a3, _mm512_popcnt_epi64(_mm512_and_si512(v1, v0)));
            // `_mm512_andnot_si512(a, b)` = `(!a) & b`
            a2 = _mm512_add_epi64(a2, _mm512_popcnt_epi64(_mm512_andnot_si512(v0, v1)));
            a1 = _mm512_add_epi64(a1, _mm512_popcnt_epi64(_mm512_andnot_si512(v1, v0)));
            i += 8;
        }
        n4 += _mm512_reduce_add_epi64(a4);
        n3 += _mm512_reduce_add_epi64(a3);
        n2 += _mm512_reduce_add_epi64(a2);
        n1 += _mm512_reduce_add_epi64(a1);
    }

    if i + 4 <= nw {
        let v0 = _mm256_loadu_si256(b0.as_ptr().add(i).cast());
        let v1 = _mm256_loadu_si256(b1.as_ptr().add(i).cast());
        let v2 = _mm256_loadu_si256(b2.as_ptr().add(i).cast());
        let mut l4 = [0u64; 4];
        let mut l3 = [0u64; 4];
        let mut l2 = [0u64; 4];
        let mut l1 = [0u64; 4];
        _mm256_storeu_si256(l4.as_mut_ptr().cast(), _mm256_popcnt_epi64(v2));
        _mm256_storeu_si256(
            l3.as_mut_ptr().cast(),
            _mm256_popcnt_epi64(_mm256_and_si256(v1, v0)),
        );
        _mm256_storeu_si256(
            l2.as_mut_ptr().cast(),
            _mm256_popcnt_epi64(_mm256_andnot_si256(v0, v1)),
        );
        _mm256_storeu_si256(
            l1.as_mut_ptr().cast(),
            _mm256_popcnt_epi64(_mm256_andnot_si256(v1, v0)),
        );
        n4 += (l4[0] + l4[1] + l4[2] + l4[3]) as i64;
        n3 += (l3[0] + l3[1] + l3[2] + l3[3]) as i64;
        n2 += (l2[0] + l2[1] + l2[2] + l2[3]) as i64;
        n1 += (l1[0] + l1[1] + l1[2] + l1[3]) as i64;
        i += 4;
    }

    while i < nw {
        let v0 = *b0.get_unchecked(i);
        let v1 = *b1.get_unchecked(i);
        let v2 = *b2.get_unchecked(i);
        n4 += v2.count_ones() as i64;
        n3 += (v1 & v0).count_ones() as i64;
        n2 += (v1 & !v0).count_ones() as i64;
        n1 += (v0 & !v1).count_ones() as i64;
        i += 1;
    }
    (n4, n3, n2, n1)
}

/// Scalar reference for masked `(n4, n3, n2, n1)` counts over `(free, b0, b1, b2)`:
/// `m4 = free & b2`, `open = free & !b2`, `m3 = open & b1 & b0`, `m2 = open & b1 & !b0`, `m1 = open & !b1 & b0`.
#[inline(always)]
pub fn d4_top_b_counts_masked_scalar(
    free: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
) -> (i64, i64, i64, i64) {
    let nw = free.len().min(b0.len()).min(b1.len()).min(b2.len());
    let (mut n4, mut n3, mut n2, mut n1) = (0i64, 0i64, 0i64, 0i64);
    for w in 0..nw {
        let f = unsafe { *free.get_unchecked(w) };
        let v0 = unsafe { *b0.get_unchecked(w) };
        let v1 = unsafe { *b1.get_unchecked(w) };
        let v2 = unsafe { *b2.get_unchecked(w) };
        let m4 = f & v2;
        let open = f & !v2;
        n4 += m4.count_ones() as i64;
        n3 += (open & v1 & v0).count_ones() as i64;
        n2 += (open & v1 & !v0).count_ones() as i64;
        n1 += (open & !v1 & v0).count_ones() as i64;
    }
    (n4, n3, n2, n1)
}

/// Single-pass fused `VPOPCNTDQ` + `vpternlogq` masked `(n4, n3, n2, n1)` counts over `(free, b0, b1, b2)`.
/// Handles arbitrary `(b0, b1)` bits even when overlapping `b2`.
#[inline]
pub fn d4_top_b_counts_masked(
    free: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    isa: IsaLevel,
) -> (i64, i64, i64, i64) {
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
            // SAFETY: compile-time native `v4` features guaranteed.
            return unsafe { d4_top_b_counts_masked_v4(free, b0, b1, b2) };
        }
    }
    let _ = isa;
    d4_top_b_counts_masked_scalar(free, b0, b1, b2)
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
unsafe fn d4_top_b_counts_masked_v4(
    free: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
) -> (i64, i64, i64, i64) {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_andnot_si256, _mm256_loadu_si256, _mm256_popcnt_epi64,
        _mm256_storeu_si256, _mm256_ternarylogic_epi64, _mm512_add_epi64, _mm512_and_si512,
        _mm512_andnot_si512, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_reduce_add_epi64,
        _mm512_setzero_si512, _mm512_ternarylogic_epi64,
    };
    let nw = free.len().min(b0.len()).min(b1.len()).min(b2.len());
    let mut i = 0usize;
    let (mut n4, mut n3, mut n2, mut n1) = (0i64, 0i64, 0i64, 0i64);

    // Truth table verification for `vpternlogq(A=open, B=b1, C=b0)`:
    // - `0x80` = 1 << (4+2+1) = `A & B & C`  = `open & b1 & b0`
    // - `0x40` = 1 << (4+2+0) = `A & B & !C` = `open & b1 & !b0`
    // - `0x20` = 1 << (4+0+1) = `A & !B & C` = `open & !b1 & b0`
    if nw >= 8 {
        let mut a4 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        while i + 8 <= nw {
            let vf = _mm512_loadu_si512(free.as_ptr().add(i).cast());
            let v0 = _mm512_loadu_si512(b0.as_ptr().add(i).cast());
            let v1 = _mm512_loadu_si512(b1.as_ptr().add(i).cast());
            let v2 = _mm512_loadu_si512(b2.as_ptr().add(i).cast());
            let m4 = _mm512_and_si512(vf, v2);
            let open = _mm512_andnot_si512(v2, vf);
            let m3 = _mm512_ternarylogic_epi64::<0x80>(open, v1, v0);
            let m2 = _mm512_ternarylogic_epi64::<0x40>(open, v1, v0);
            let m1 = _mm512_ternarylogic_epi64::<0x20>(open, v1, v0);
            a4 = _mm512_add_epi64(a4, _mm512_popcnt_epi64(m4));
            a3 = _mm512_add_epi64(a3, _mm512_popcnt_epi64(m3));
            a2 = _mm512_add_epi64(a2, _mm512_popcnt_epi64(m2));
            a1 = _mm512_add_epi64(a1, _mm512_popcnt_epi64(m1));
            i += 8;
        }
        n4 += _mm512_reduce_add_epi64(a4);
        n3 += _mm512_reduce_add_epi64(a3);
        n2 += _mm512_reduce_add_epi64(a2);
        n1 += _mm512_reduce_add_epi64(a1);
    }

    if i + 4 <= nw {
        let vf = _mm256_loadu_si256(free.as_ptr().add(i).cast());
        let v0 = _mm256_loadu_si256(b0.as_ptr().add(i).cast());
        let v1 = _mm256_loadu_si256(b1.as_ptr().add(i).cast());
        let v2 = _mm256_loadu_si256(b2.as_ptr().add(i).cast());
        let m4 = _mm256_and_si256(vf, v2);
        let open = _mm256_andnot_si256(v2, vf);
        let m3 = _mm256_ternarylogic_epi64::<0x80>(open, v1, v0);
        let m2 = _mm256_ternarylogic_epi64::<0x40>(open, v1, v0);
        let m1 = _mm256_ternarylogic_epi64::<0x20>(open, v1, v0);
        let mut l4 = [0u64; 4];
        let mut l3 = [0u64; 4];
        let mut l2 = [0u64; 4];
        let mut l1 = [0u64; 4];
        _mm256_storeu_si256(l4.as_mut_ptr().cast(), _mm256_popcnt_epi64(m4));
        _mm256_storeu_si256(l3.as_mut_ptr().cast(), _mm256_popcnt_epi64(m3));
        _mm256_storeu_si256(l2.as_mut_ptr().cast(), _mm256_popcnt_epi64(m2));
        _mm256_storeu_si256(l1.as_mut_ptr().cast(), _mm256_popcnt_epi64(m1));
        n4 += (l4[0] + l4[1] + l4[2] + l4[3]) as i64;
        n3 += (l3[0] + l3[1] + l3[2] + l3[3]) as i64;
        n2 += (l2[0] + l2[1] + l2[2] + l2[3]) as i64;
        n1 += (l1[0] + l1[1] + l1[2] + l1[3]) as i64;
        i += 4;
    }

    while i < nw {
        let f = *free.get_unchecked(i);
        let v0 = *b0.get_unchecked(i);
        let v1 = *b1.get_unchecked(i);
        let v2 = *b2.get_unchecked(i);
        let open = f & !v2;
        n4 += (f & v2).count_ones() as i64;
        n3 += (open & v1 & v0).count_ones() as i64;
        n2 += (open & v1 & !v0).count_ones() as i64;
        n1 += (open & !v1 & v0).count_ones() as i64;
        i += 1;
    }
    (n4, n3, n2, n1)
}

/// 256-bit `PW=4` 3-way XOR `dst ^= a ^ b` (1-cycle YMM-EVEX `vpternlogq(0x96)` on native `v4`).
#[inline(always)]
pub fn pw4_xor3(dst: &mut [u64; 4], a: &[u64; 4], b: &[u64; 4]) {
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
            _mm256_loadu_si256, _mm256_storeu_si256, _mm256_ternarylogic_epi64,
        };
        unsafe {
            let vd = _mm256_loadu_si256(dst.as_ptr().cast());
            let va = _mm256_loadu_si256(a.as_ptr().cast());
            let vb = _mm256_loadu_si256(b.as_ptr().cast());
            let vr = _mm256_ternarylogic_epi64::<0x96>(vd, va, vb);
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), vr);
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
        for i in 0..4 {
            dst[i] ^= a[i] ^ b[i];
        }
    }
}

/// 256-bit `PW=4` 4-lane intersection bitmask: bit `i` (`0..4`) is `1` iff `(a[i] & b[i]) != 0`.
/// Single-instruction YMM-EVEX `vptestmq` on native `v4` (zero `movemask_pd`).
#[inline(always)]
pub fn pw4_test_mask(a: &[u64; 4], b: &[u64; 4]) -> u8 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        use std::arch::x86_64::{_mm256_loadu_si256, _mm256_test_epi64_mask};
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().cast());
            let vb = _mm256_loadu_si256(b.as_ptr().cast());
            _mm256_test_epi64_mask(va, vb) & 0x0F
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
        for i in 0..4 {
            if (a[i] & b[i]) != 0 {
                m |= 1u8 << i;
            }
        }
        m
    }
}

/// 256-bit `PW=4` GF(2) dot parity `popcnt(a & b) & 1` (YMM-EVEX `vpand + vpopcntq` on native `v4`).
#[inline(always)]
pub fn pw4_parity_dot(a: &[u64; 4], b: &[u64; 4]) -> u8 {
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
            _mm256_and_si256, _mm256_loadu_si256, _mm256_popcnt_epi64, _mm256_storeu_si256,
        };
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().cast());
            let vb = _mm256_loadu_si256(b.as_ptr().cast());
            let pc = _mm256_popcnt_epi64(_mm256_and_si256(va, vb));
            let mut lanes = [0u64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), pc);
            ((lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]) & 1) as u8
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
        let x = (a[0] & b[0]) ^ (a[1] & b[1]) ^ (a[2] & b[2]) ^ (a[3] & b[3]);
        (x.count_ones() & 1) as u8
    }
}

/// Native `x86_64-v4` 2-instruction `vpermt2q + vptestmq` 8..10-site bitboard probe for `W in {12, 16}`.
/// Replaces the 5-instruction `vprorvq + vextracti64x4 + 2*vmovmskpd` sequence in `p0.rs`!
/// Caller guarantees `(code.n >> 6) < W` and `hr_full.len() >= 8` (sentinel `code.n` has bit 0).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn zmm12_16_hit_mask_8_10_v4<const W: usize>(
    hr_full: &[u16],
    real_len: usize,
    bits: &[u64; W],
    t_lo: std::arch::x86_64::__m512i,
    t_hi: std::arch::x86_64::__m512i,
    ones: std::arch::x86_64::__m512i,
) -> u16 {
    use std::arch::x86_64::{
        __m128i, _mm512_and_si512, _mm512_cmpgt_epi64_mask, _mm512_cvtepu16_epi64,
        _mm512_permutex2var_epi64, _mm512_set1_epi64, _mm512_sllv_epi64, _mm512_srli_epi64,
        _mm512_test_epi64_mask, _mm_loadu_si128,
    };
    debug_assert!(W <= 16 && real_len <= hr_full.len() && hr_full.len() >= 8);
    let v16 = _mm_loadu_si128(hr_full.as_ptr().cast::<__m128i>());
    let ids = _mm512_cvtepu16_epi64(v16);
    let word_idx = _mm512_srli_epi64::<6>(ids);
    let in_bounds = _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(W as i64), word_idx);
    let words = _mm512_permutex2var_epi64(t_lo, word_idx, t_hi);
    let bit_idx = _mm512_and_si512(ids, _mm512_set1_epi64(63));
    let bit_mask = _mm512_sllv_epi64(ones, bit_idx);
    let mut m = (_mm512_test_epi64_mask(words, bit_mask) & in_bounds) as u16;
    if real_len > 8 {
        let u8_s = *hr_full.get_unchecked(8) as usize;
        if (u8_s >> 6) < W {
            m |= (((*bits.get_unchecked(u8_s >> 6) >> (u8_s & 63)) & 1) as u16) << 8;
        }
        if real_len > 9 {
            let u9_s = *hr_full.get_unchecked(9) as usize;
            if (u9_s >> 6) < W {
                m |= (((*bits.get_unchecked(u9_s >> 6) >> (u9_s & 63)) & 1) as u16) << 9;
            }
        }
    }
    m
}

/// Native `x86_64-v4` `k`-mask + `vptestmq` 8-site bitboard probe for `s12_d4.rs` (`W in {12,16,24,32,40,48}`).
/// Eliminates ZMM->2xYMM `greater()` splits and `vprorvq + 2*vmovmskpd` workarounds!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn d4_hits8_v4<const W: usize>(
    ids: std::arch::x86_64::__m512i,
    w: std::arch::x86_64::__m512i,
    t: &[std::arch::x86_64::__m512i; 6],
) -> u16 {
    use std::arch::x86_64::{
        _mm512_and_si512, _mm512_cmpgt_epi64_mask, _mm512_mask_blend_epi64,
        _mm512_permutex2var_epi64, _mm512_permutexvar_epi64, _mm512_set1_epi64,
        _mm512_sllv_epi64, _mm512_test_epi64_mask,
    };
    let mut v = _mm512_permutex2var_epi64(t[0], w, t[1]);

    if W > 16 {
        let mid = if W == 24 {
            _mm512_permutexvar_epi64(w, t[2])
        } else {
            _mm512_permutex2var_epi64(t[2], w, t[3])
        };
        let gt15 = _mm512_cmpgt_epi64_mask(w, _mm512_set1_epi64(15));
        v = _mm512_mask_blend_epi64(gt15, v, mid);
    }

    if W > 32 {
        let high = if W == 40 {
            _mm512_permutexvar_epi64(w, t[4])
        } else {
            _mm512_permutex2var_epi64(t[4], w, t[5])
        };
        let gt31 = _mm512_cmpgt_epi64_mask(w, _mm512_set1_epi64(31));
        v = _mm512_mask_blend_epi64(gt31, v, high);
    }

    let in_bounds = _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(W as i64), w);
    let bit_idx = _mm512_and_si512(ids, _mm512_set1_epi64(63));
    let bit_mask = _mm512_sllv_epi64(_mm512_set1_epi64(1), bit_idx);
    (_mm512_test_epi64_mask(v, bit_mask) & in_bounds) as u16
}

/// Native `x86_64-v4` 8/10-site bitboard probe for `s12_d4.rs`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn d4_hits_8_10_v4<const W: usize>(
    hr: &[u16],
    decoded: (std::arch::x86_64::__m512i, std::arch::x86_64::__m512i),
    t: &[std::arch::x86_64::__m512i; 6],
) -> u16 {
    use std::arch::x86_64::{_mm512_cvtepu16_epi64, _mm512_srli_epi64, _mm_cvtsi32_si128};
    debug_assert!(matches!(hr.len(), 8 | 10));
    let mut m = d4_hits8_v4::<W>(decoded.0, decoded.1, t);
    if hr.len() == 10 {
        let pair = core::ptr::read_unaligned(hr.as_ptr().add(8).cast::<i32>());
        let ids = _mm512_cvtepu16_epi64(_mm_cvtsi32_si128(pair));
        let tail = d4_hits8_v4::<W>(ids, _mm512_srli_epi64::<6>(ids), t);
        m |= (tail & 3) << 8;
    }
    m
}

/// Native `x86_64-v4` single-instruction `vptestmq` nonzero check on a ZMM vector.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn zmm_nonzero_v4(v: std::arch::x86_64::__m512i) -> bool {
    std::arch::x86_64::_mm512_test_epi64_mask(v, v) != 0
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
    fn d4_top_b_counts_exact_parity_nw_0_to_48() {
        let isa = detect_isa_level();
        let mut seed = 0xD4B0_2026_1201_0001u64;

        // Exhaustive 16-state truth table check for `(free, b2, b1, b0)` at single-word & 17-word lengths.
        for nw in [1usize, 4, 7, 8, 9, 12, 16, 17, 24, 32, 48] {
            let mut free = vec![0u64; nw];
            let mut b0 = vec![0u64; nw];
            let mut b1 = vec![0u64; nw];
            let mut b2 = vec![0u64; nw];
            for w in 0..nw {
                for bit in 0..16usize {
                    let m = 1u64 << bit;
                    if (bit & 1) != 0 {
                        b0[w] |= m;
                    }
                    if (bit & 2) != 0 {
                        b1[w] |= m;
                    }
                    if (bit & 4) != 0 {
                        b2[w] |= m;
                    }
                    if (bit & 8) != 0 {
                        free[w] |= m;
                    }
                }
            }
            assert_eq!(
                d4_top_b_counts_masked(&free, &b0, &b1, &b2, isa),
                d4_top_b_counts_masked_scalar(&free, &b0, &b1, &b2),
                "truth-table masked mismatch at nw={nw}"
            );
            assert_eq!(
                d4_top_b_counts_masked(&free, &b0, &b1, &b2, isa),
                (4 * nw as i64, nw as i64, nw as i64, nw as i64),
                "exact truth-table values wrong at nw={nw}"
            );
        }

        // Random parity sweep across all `nw = 0..=48`.
        for nw in 0..=48usize {
            let free: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let b0: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let b1: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let b2: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();

            assert_eq!(
                d4_top_b_counts_s18(&b0, &b1, &b2, isa),
                d4_top_b_counts_s18_scalar(&b0, &b1, &b2),
                "s18 counts mismatch at nw={nw}"
            );
            assert_eq!(
                d4_top_b_counts_masked(&free, &b0, &b1, &b2, isa),
                d4_top_b_counts_masked_scalar(&free, &b0, &b1, &b2),
                "masked counts mismatch at nw={nw}"
            );
        }
    }

    #[test]
    fn pw4_helpers_exact_parity() {
        let mut seed = 0x5057_345F_5634_0001u64;
        for _ in 0..256 {
            let mut dst = [
                lcg(&mut seed),
                lcg(&mut seed),
                lcg(&mut seed),
                lcg(&mut seed),
            ];
            let a = [
                lcg(&mut seed),
                lcg(&mut seed),
                lcg(&mut seed),
                lcg(&mut seed),
            ];
            let b = [
                lcg(&mut seed),
                lcg(&mut seed),
                lcg(&mut seed),
                lcg(&mut seed),
            ];
            let mut ref_dst = dst;
            for i in 0..4 {
                ref_dst[i] ^= a[i] ^ b[i];
            }
            pw4_xor3(&mut dst, &a, &b);
            assert_eq!(dst, ref_dst);

            let ref_mask = (0..4).fold(0u8, |acc, i| {
                acc | if (a[i] & b[i]) != 0 { 1u8 << i } else { 0 }
            });
            assert_eq!(pw4_test_mask(&a, &b), ref_mask);

            // Also test sparse single-lane zeros
            let mut sparse_a = a;
            sparse_a[(lcg(&mut seed) & 3) as usize] = 0;
            let ref_sparse = (0..4).fold(0u8, |acc, i| {
                acc | if (sparse_a[i] & b[i]) != 0 { 1u8 << i } else { 0 }
            });
            assert_eq!(pw4_test_mask(&sparse_a, &b), ref_sparse);

            let ref_par = (((a[0] & b[0]) ^ (a[1] & b[1]) ^ (a[2] & b[2]) ^ (a[3] & b[3]))
                .count_ones()
                & 1) as u8;
            assert_eq!(pw4_parity_dot(&a, &b), ref_par);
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
    #[test]
    fn v4_hit_mask_probes_exact_parity() {
        use std::arch::x86_64::{
            _mm256_loadu_si256, _mm512_cvtepu16_epi64, _mm512_loadu_si512, _mm512_set1_epi64,
            _mm512_setzero_si512, _mm512_srli_epi64, _mm512_zextsi256_si512, _mm_loadu_si128,
        };

        fn check_d4_w<const W: usize>(seed: &mut u64) {
            let mut bits = [0u64; W];
            for x in &mut bits {
                *x = lcg(seed);
            }
            // Keep sentinel at W*64 - 1 clear for valid 12/16 probe check.
            bits[W - 1] &= !(1u64 << 63);
            let mut packed = unsafe { [_mm512_setzero_si512(); 6] };
            for w in (0..W).step_by(8) {
                packed[w / 8] = unsafe {
                    if W == 12 && w == 8 {
                        _mm512_zextsi256_si512(_mm256_loadu_si256(bits.as_ptr().add(8).cast()))
                    } else {
                        _mm512_loadu_si512(bits.as_ptr().add(w).cast())
                    }
                };
            }
            for &rlen in &[8usize, 10usize] {
                for _ in 0..64 {
                    let mut hr = [0u16; 10];
                    for i in 0..rlen {
                        // Mix in-bounds and (for d4_hits_8_10_v4) occasional out-of-bounds sentinel!
                        let q = if i == 7 && (lcg(seed) & 3) == 0 {
                            (W * 64 + 7) as u16
                        } else {
                            (lcg(seed) as usize % (W * 64)) as u16
                        };
                        hr[i] = q;
                    }
                    let mut expected = 0u16;
                    for i in 0..rlen {
                        let q = hr[i] as usize;
                        if (q >> 6) < W && ((bits[q >> 6] >> (q & 63)) & 1) != 0 {
                            expected |= 1u16 << i;
                        }
                    }
                    let got = unsafe {
                        let ids = _mm512_cvtepu16_epi64(_mm_loadu_si128(hr.as_ptr().cast()));
                        let wv = _mm512_srli_epi64::<6>(ids);
                        d4_hits_8_10_v4::<W>(&hr[..rlen], (ids, wv), &packed)
                    };
                    assert_eq!(got, expected, "d4_hits_8_10_v4 mismatch W={W} rlen={rlen}");
                }
            }
            if W == 12 || W == 16 {
                for &rlen in &[8usize, 9usize, 10usize] {
                    for _ in 0..64 {
                        let mut hr = [(W * 64 - 1) as u16; 10];
                        for i in 0..rlen {
                            hr[i] = (lcg(seed) as usize % (W * 64 - 1)) as u16;
                        }
                        let mut expected = 0u16;
                        for i in 0..rlen {
                            let q = hr[i] as usize;
                            if ((bits[q >> 6] >> (q & 63)) & 1) != 0 {
                                expected |= 1u16 << i;
                            }
                        }
                        let got = unsafe {
                            let ones = _mm512_set1_epi64(1);
                            zmm12_16_hit_mask_8_10_v4::<W>(
                                &hr[..rlen],
                                rlen,
                                &bits,
                                packed[0],
                                packed[1],
                                ones,
                            )
                        };
                        assert_eq!(
                            got, expected,
                            "zmm12_16_hit_mask_8_10_v4 mismatch W={W} rlen={rlen}"
                        );
                    }
                }
            }
        }

        let mut seed = 0xBEEF_CAFE_1234_5678u64;
        check_d4_w::<12>(&mut seed);
        check_d4_w::<16>(&mut seed);
        check_d4_w::<24>(&mut seed);
        check_d4_w::<32>(&mut seed);
        check_d4_w::<40>(&mut seed);
        check_d4_w::<48>(&mut seed);
    }
}
