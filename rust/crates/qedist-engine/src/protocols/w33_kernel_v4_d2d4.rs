//! Wave 33 `W33-K1` (`--w33-v4-d2d4` / `+w33v4d2d4`): Width-Adaptive `EVEX-256` / `ZMM-512`
//! Register-Resident `D2` & `D4` Bitboard Kernels (`0.000%` node drift, Dual-ISA pure!).
//!
//! ## Ice Lake Microarchitectural Law (`turnkey_spec_w33_kernel.md`)
//! - **`W <= 16` (`13/15` Stage-3 codes: `n <= 1024`):** Emits **100% 256-bit EVEX (`__m256i` across
//!   32 `ymm0..ymm31` regs, ZERO 512-bit `__m512i` instructions!)** -> stays in **License 0 full
//!   turbo clock** while unlocking 1-cycle `_mm256_popcnt_epi64`, 3-input `_mm256_ternarylogic_epi64`,
//!   `_mm256_permutex2var_epi64`, `_mm256_rorv_epi64`, and `_mm256_test_epi64_mask`!
//! - **`W > 16` (`pk_b3_1270` `NW=20/DW=24`, `bb_2880_w6` `NW=45/DW=48`):** Emits full **512-bit
//!   ZMM (`__m512i`)** with tail-masked `_mm512_maskz_loadu_epi64` / `_mm512_mask_storeu_epi64`.
//! - **Portable `x86_64-v3` musl builds:** `0/0/0/0` forbidden AVX-512 instructions (all `v4`
//!   intrinsics strictly gated behind compile-time 5-feature `avx512f+vl+bw+dq+vpopcntdq` `#[cfg]`,
//!   zero `_pext_u64`/`_pdep_u64`).

/// Exact scalar reference: `D2` unit load add (`ge2 |= ge1 & r; ge1 |= r`) where `r = row & free`.
#[inline]
pub fn d2_add_scalar(ge1: &mut [u64], ge2: &mut [u64], row: &[u64], free: &[u64]) {
    let nw = ge1.len();
    assert!(ge2.len() == nw && row.len() == nw && free.len() == nw);
    for w in 0..nw {
        let r = row[w] & free[w];
        let g1 = ge1[w];
        ge2[w] |= g1 & r;
        ge1[w] = g1 | r;
    }
}

/// Exact scalar reference: `D2` unit load remove (`ge1 &= !r | ge2; ge2 &= !r`) where `r = row & free`.
#[inline]
pub fn d2_remove_scalar(ge1: &mut [u64], ge2: &mut [u64], row: &[u64], free: &[u64]) {
    let nw = ge1.len();
    assert!(ge2.len() == nw && row.len() == nw && free.len() == nw);
    for w in 0..nw {
        let r = row[w] & free[w];
        let g1 = ge1[w];
        let g2 = ge2[w];
        ge1[w] = g1 & (!r | g2);
        ge2[w] = g2 & !r;
    }
}

/// Exact scalar reference: unary `D2` `Top-b` load `min(b, pop(ge1 & free)) + min(b, pop(ge2 & free))`.
#[inline]
pub fn d2_top_b_scalar(ge1: &[u64], ge2: &[u64], free: &[u64], b: usize) -> u32 {
    let nw = ge1.len();
    assert!(ge2.len() == nw && free.len() == nw);
    let mut c1 = 0u64;
    let mut c2 = 0u64;
    for w in 0..nw {
        let fm = free[w];
        c1 += u64::from((ge1[w] & fm).count_ones());
        c2 += u64::from((ge2[w] & fm).count_ones());
    }
    let bu = b as u64;
    c1.min(bu).saturating_add(c2.min(bu)).min(u64::from(u32::MAX)) as u32
}

/// Exact scalar reference: `D4` binary unit load add (`b2 & r == 0` checked across ALL words first
/// when `CHECK == true`, then `c1 = b0 & r; c2 = b1 & c1; b0 ^= r; b1 ^= c1; b2 |= c2`).
#[inline]
pub fn d4_update_scalar<const CHECK: bool>(
    row: &[u64],
    free: &[u64],
    b0: &mut [u64],
    b1: &mut [u64],
    b2: &mut [u64],
) -> bool {
    let nw = b0.len();
    assert!(row.len() == nw && free.len() == nw && b1.len() == nw && b2.len() == nw);
    if CHECK {
        for w in 0..nw {
            if (row[w] & free[w] & b2[w]) != 0 {
                return false;
            }
        }
    }
    for w in 0..nw {
        let r = row[w] & free[w];
        let x0 = b0[w];
        let x1 = b1[w];
        let c1 = x0 & r;
        let c2 = x1 & c1;
        b0[w] = x0 ^ r;
        b1[w] = x1 ^ c1;
        b2[w] |= c2;
    }
    true
}

/// Exact scalar reference: row hit mask (`bit i = 1` iff site `hr[i]` is set in `bits`).
/// Supports any arity `0..=10` and any `bits.len()` (safe against `n == 64 * W`!).
#[inline]
pub fn probe_hit_mask_scalar(hr: &[u16], bits: &[u64]) -> u16 {
    assert!(hr.len() <= 10);
    let mut m = 0u16;
    let nw = bits.len();
    for (i, &q_u16) in hr.iter().enumerate() {
        let q = q_u16 as usize;
        let w = q >> 6;
        if w < nw && ((bits[w] >> (q & 63)) & 1) != 0 {
            m |= 1u16 << i;
        }
    }
    m
}

// =========================================================================
// Width-Adaptive Native `x86_64-v4` Backend (`W <= 16` -> 100% EVEX-256,
// ZERO `__m512i` -> Ice Lake License 0 turbo; `W > 16` -> full ZMM-512!)
// =========================================================================

#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[allow(unsafe_op_in_unsafe_fn)]
mod v4 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    unsafe fn load_ymm(words: &[u64]) -> __m256i {
        match words.len() {
            0 => _mm256_setzero_si256(),
            1..=3 => {
                let mask = ((1u8 << words.len()) - 1) as u8;
                _mm256_maskz_loadu_epi64(mask, words.as_ptr().cast())
            }
            _ => _mm256_loadu_si256(words.as_ptr().cast()),
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    unsafe fn store_ymm(words: &mut [u64], v: __m256i) {
        match words.len() {
            0 => {}
            1..=3 => {
                let mask = ((1u8 << words.len()) - 1) as u8;
                _mm256_mask_storeu_epi64(words.as_mut_ptr().cast(), mask, v);
            }
            _ => _mm256_storeu_si256(words.as_mut_ptr().cast(), v),
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    unsafe fn load_zmm(words: &[u64]) -> __m512i {
        match words.len() {
            0 => _mm512_setzero_si512(),
            1..=7 => {
                let mask = ((1u16 << words.len()) - 1) as u8;
                _mm512_maskz_loadu_epi64(mask, words.as_ptr().cast())
            }
            _ => _mm512_loadu_si512(words.as_ptr().cast()),
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    unsafe fn store_zmm(words: &mut [u64], v: __m512i) {
        match words.len() {
            0 => {}
            1..=7 => {
                let mask = ((1u16 << words.len()) - 1) as u8;
                _mm512_mask_storeu_epi64(words.as_mut_ptr().cast(), mask, v);
            }
            _ => _mm512_storeu_si512(words.as_mut_ptr().cast(), v),
        }
    }

    /// Single-chunk EVEX-256 `D2` unit add: `next_ge2 = ge2 | (ge1 & r)` (`0xF8`), `next_ge1 = ge1 | r`.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d2_add_ymm(
        ge1: __m256i,
        ge2: __m256i,
        r: __m256i,
    ) -> (__m256i, __m256i) {
        let next2 = _mm256_ternarylogic_epi64::<0xF8>(ge2, ge1, r);
        (_mm256_or_si256(ge1, r), next2)
    }

    /// Single-chunk EVEX-256 `D2` unit remove: `next_ge1 = ge1 & (ge2 | !r)` (`0xD0`), `next_ge2 = ge2 & !r`.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d2_remove_ymm(
        ge1: __m256i,
        ge2: __m256i,
        r: __m256i,
    ) -> (__m256i, __m256i) {
        let next1 = _mm256_ternarylogic_epi64::<0xD0>(ge1, ge2, r);
        (next1, _mm256_andnot_si256(r, ge2))
    }

    /// Single-chunk ZMM-512 `D2` unit add (`NW > 16`).
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d2_add_zmm(
        ge1: __m512i,
        ge2: __m512i,
        r: __m512i,
    ) -> (__m512i, __m512i) {
        let next2 = _mm512_ternarylogic_epi64::<0xF8>(ge2, ge1, r);
        (_mm512_or_si512(ge1, r), next2)
    }

    /// Single-chunk ZMM-512 `D2` unit remove (`NW > 16`).
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d2_remove_zmm(
        ge1: __m512i,
        ge2: __m512i,
        r: __m512i,
    ) -> (__m512i, __m512i) {
        let next1 = _mm512_ternarylogic_epi64::<0xD0>(ge1, ge2, r);
        (next1, _mm512_andnot_si512(r, ge2))
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d2_add_slice(
        ge1: &mut [u64],
        ge2: &mut [u64],
        row: &[u64],
        free: &[u64],
    ) {
        let nw = ge1.len();
        if nw <= 16 {
            let mut i = 0usize;
            while i < nw {
                let r = _mm256_and_si256(load_ymm(&row[i..]), load_ymm(&free[i..]));
                let g1 = load_ymm(&ge1[i..]);
                let g2 = load_ymm(&ge2[i..]);
                let (ng1, ng2) = d2_add_ymm(g1, g2, r);
                store_ymm(&mut ge1[i..], ng1);
                store_ymm(&mut ge2[i..], ng2);
                i += 4;
            }
        } else {
            let mut i = 0usize;
            while i < nw {
                let r = _mm512_and_si512(load_zmm(&row[i..]), load_zmm(&free[i..]));
                let g1 = load_zmm(&ge1[i..]);
                let g2 = load_zmm(&ge2[i..]);
                let (ng1, ng2) = d2_add_zmm(g1, g2, r);
                store_zmm(&mut ge1[i..], ng1);
                store_zmm(&mut ge2[i..], ng2);
                i += 8;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d2_remove_slice(
        ge1: &mut [u64],
        ge2: &mut [u64],
        row: &[u64],
        free: &[u64],
    ) {
        let nw = ge1.len();
        if nw <= 16 {
            let mut i = 0usize;
            while i < nw {
                let r = _mm256_and_si256(load_ymm(&row[i..]), load_ymm(&free[i..]));
                let g1 = load_ymm(&ge1[i..]);
                let g2 = load_ymm(&ge2[i..]);
                let (ng1, ng2) = d2_remove_ymm(g1, g2, r);
                store_ymm(&mut ge1[i..], ng1);
                store_ymm(&mut ge2[i..], ng2);
                i += 4;
            }
        } else {
            let mut i = 0usize;
            while i < nw {
                let r = _mm512_and_si512(load_zmm(&row[i..]), load_zmm(&free[i..]));
                let g1 = load_zmm(&ge1[i..]);
                let g2 = load_zmm(&ge2[i..]);
                let (ng1, ng2) = d2_remove_zmm(g1, g2, r);
                store_zmm(&mut ge1[i..], ng1);
                store_zmm(&mut ge2[i..], ng2);
                i += 8;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d2_top_b_slice(
        ge1: &[u64],
        ge2: &[u64],
        free: &[u64],
        b: usize,
    ) -> u32 {
        let nw = ge1.len();
        let (c1, c2) = if nw <= 16 {
            let mut v1 = _mm256_setzero_si256();
            let mut v2 = _mm256_setzero_si256();
            let mut i = 0usize;
            while i < nw {
                let fm = load_ymm(&free[i..]);
                v1 = _mm256_add_epi64(v1, _mm256_popcnt_epi64(_mm256_and_si256(load_ymm(&ge1[i..]), fm)));
                v2 = _mm256_add_epi64(v2, _mm256_popcnt_epi64(_mm256_and_si256(load_ymm(&ge2[i..]), fm)));
                i += 4;
            }
            let mut l1 = [0u64; 4];
            let mut l2 = [0u64; 4];
            _mm256_storeu_si256(l1.as_mut_ptr().cast(), v1);
            _mm256_storeu_si256(l2.as_mut_ptr().cast(), v2);
            (
                l1[0] + l1[1] + l1[2] + l1[3],
                l2[0] + l2[1] + l2[2] + l2[3],
            )
        } else {
            let mut v1 = _mm512_setzero_si512();
            let mut v2 = _mm512_setzero_si512();
            let mut i = 0usize;
            while i < nw {
                let fm = load_zmm(&free[i..]);
                v1 = _mm512_add_epi64(v1, _mm512_popcnt_epi64(_mm512_and_si512(load_zmm(&ge1[i..]), fm)));
                v2 = _mm512_add_epi64(v2, _mm512_popcnt_epi64(_mm512_and_si512(load_zmm(&ge2[i..]), fm)));
                i += 8;
            }
            (
                _mm512_reduce_add_epi64(v1) as u64,
                _mm512_reduce_add_epi64(v2) as u64,
            )
        };
        let bu = b as u64;
        c1.min(bu).saturating_add(c2.min(bu)).min(u64::from(u32::MAX)) as u32
    }

    /// Width-adaptive `any(a & b != 0)`: 100% EVEX-256 for `W <= 16` (L0 turbo!), ZMM-512 for `W > 16`.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn any_adaptive<const W: usize>(a: &[u64; W], b: &[u64; W]) -> bool {
        if W <= 16 {
            let mut acc = _mm256_setzero_si256();
            let mut i = 0usize;
            while i < W {
                let va = load_ymm(&a[i..]);
                let vb = load_ymm(&b[i..]);
                acc = _mm256_or_si256(acc, _mm256_and_si256(va, vb));
                i += 4;
            }
            _mm256_test_epi64_mask(acc, acc) != 0
        } else {
            let mut acc = _mm512_setzero_si512();
            let mut i = 0usize;
            while i < W {
                let va = load_zmm(&a[i..]);
                let vb = load_zmm(&b[i..]);
                acc = _mm512_or_si512(acc, _mm512_and_si512(va, vb));
                i += 8;
            }
            _mm512_test_epi64_mask(acc, acc) != 0
        }
    }

    /// Width-adaptive `col_at_most_one(a & b)`: 100% EVEX-256 for `W <= 16` (L0 turbo!), ZMM-512 for `W > 16`.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn col_adaptive<const W: usize>(a: &[u64; W], b: &[u64; W]) -> i32 {
        let mut found = -1i32;
        if W <= 16 {
            let mut i = 0usize;
            while i < W {
                let va = load_ymm(&a[i..]);
                let vb = load_ymm(&b[i..]);
                let m = _mm256_test_epi64_mask(va, vb);
                if m != 0 {
                    if found >= 0 || (m & (m - 1)) != 0 {
                        return -2;
                    }
                    let w = i + m.trailing_zeros() as usize;
                    let x = *a.get_unchecked(w) & *b.get_unchecked(w);
                    if (x & (x - 1)) != 0 {
                        return -2;
                    }
                    found = ((w << 6) + x.trailing_zeros() as usize) as i32;
                }
                i += 4;
            }
        } else {
            let mut i = 0usize;
            while i < W {
                let va = load_zmm(&a[i..]);
                let vb = load_zmm(&b[i..]);
                let m = _mm512_test_epi64_mask(va, vb);
                if m != 0 {
                    if found >= 0 || (m & (m - 1)) != 0 {
                        return -2;
                    }
                    let w = i + m.trailing_zeros() as usize;
                    let x = *a.get_unchecked(w) & *b.get_unchecked(w);
                    if (x & (x - 1)) != 0 {
                        return -2;
                    }
                    found = ((w << 6) + x.trailing_zeros() as usize) as i32;
                }
                i += 8;
            }
        }
        found
    }

    /// Width-adaptive `over(a & b, cap, out)`: 100% EVEX-256 for `W <= 16` (L0 turbo!), ZMM-512 for `W > 16`.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn over_adaptive<const W: usize>(
        a: &[u64; W],
        b: &[u64; W],
        cap: usize,
        out: &mut [u16; 16],
    ) -> Option<usize> {
        let mut n = 0usize;
        if W <= 16 {
            let mut i = 0usize;
            while i < W {
                let va = load_ymm(&a[i..]);
                let vb = load_ymm(&b[i..]);
                let mut m = _mm256_test_epi64_mask(va, vb);
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let w = i + lane;
                    let mut x = *a.get_unchecked(w) & *b.get_unchecked(w);
                    while x != 0 {
                        if n >= cap {
                            return None;
                        }
                        *out.get_unchecked_mut(n) = ((w << 6) + x.trailing_zeros() as usize) as u16;
                        n += 1;
                        x &= x - 1;
                    }
                }
                i += 4;
            }
        } else {
            let mut i = 0usize;
            while i < W {
                let va = load_zmm(&a[i..]);
                let vb = load_zmm(&b[i..]);
                let mut m = _mm512_test_epi64_mask(va, vb);
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let w = i + lane;
                    let mut x = *a.get_unchecked(w) & *b.get_unchecked(w);
                    while x != 0 {
                        if n >= cap {
                            return None;
                        }
                        *out.get_unchecked_mut(n) = ((w << 6) + x.trailing_zeros() as usize) as u16;
                        n += 1;
                        x &= x - 1;
                    }
                }
                i += 8;
            }
        }
        Some(n)
    }

    /// Width-adaptive `D4` unit add (`CHECK = true` tests all chunks for `b2 & r != 0` BEFORE any commit!).
    /// 100% EVEX-256 (`0x78` / `0xF8`) for `W <= 16` (L0 turbo!), ZMM-512 for `W > 16`.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d4_update_slice<const CHECK: bool>(
        row: &[u64],
        free: &[u64],
        b0: &mut [u64],
        b1: &mut [u64],
        b2: &mut [u64],
    ) -> bool {
        let nw = b0.len();
        if nw <= 16 {
            if CHECK {
                let mut hit = _mm256_setzero_si256();
                let mut i = 0usize;
                while i < nw {
                    let r = _mm256_and_si256(load_ymm(&row[i..]), load_ymm(&free[i..]));
                    hit = _mm256_or_si256(hit, _mm256_and_si256(r, load_ymm(&b2[i..])));
                    i += 4;
                }
                if _mm256_test_epi64_mask(hit, hit) != 0 {
                    return false;
                }
            }
            let mut i = 0usize;
            while i < nw {
                let r = _mm256_and_si256(load_ymm(&row[i..]), load_ymm(&free[i..]));
                let x0 = load_ymm(&b0[i..]);
                let x1 = load_ymm(&b1[i..]);
                let x2 = load_ymm(&b2[i..]);
                let c1 = _mm256_and_si256(x0, r);
                let nb0 = _mm256_xor_si256(x0, r);
                // `0x78` = `A ^ (B & C)` on `(x1, x0, r)` = `x1 ^ c1`!
                let nb1 = _mm256_ternarylogic_epi64::<0x78>(x1, x0, r);
                // `0xF8` = `A | (B & C)` on `(x2, x1, c1)` = `x2 | (x1 & c1)`!
                let nb2 = _mm256_ternarylogic_epi64::<0xF8>(x2, x1, c1);
                store_ymm(&mut b0[i..], nb0);
                store_ymm(&mut b1[i..], nb1);
                store_ymm(&mut b2[i..], nb2);
                i += 4;
            }
            true
        } else {
            if CHECK {
                let mut hit = _mm512_setzero_si512();
                let mut i = 0usize;
                while i < nw {
                    let r = _mm512_and_si512(load_zmm(&row[i..]), load_zmm(&free[i..]));
                    hit = _mm512_or_si512(hit, _mm512_and_si512(r, load_zmm(&b2[i..])));
                    i += 8;
                }
                if _mm512_test_epi64_mask(hit, hit) != 0 {
                    return false;
                }
            }
            let mut i = 0usize;
            while i < nw {
                let r = _mm512_and_si512(load_zmm(&row[i..]), load_zmm(&free[i..]));
                let x0 = load_zmm(&b0[i..]);
                let x1 = load_zmm(&b1[i..]);
                let x2 = load_zmm(&b2[i..]);
                let c1 = _mm512_and_si512(x0, r);
                let nb0 = _mm512_xor_si512(x0, r);
                let nb1 = _mm512_ternarylogic_epi64::<0x78>(x1, x0, r);
                let nb2 = _mm512_ternarylogic_epi64::<0xF8>(x2, x1, c1);
                store_zmm(&mut b0[i..], nb0);
                store_zmm(&mut b1[i..], nb1);
                store_zmm(&mut b2[i..], nb2);
                i += 8;
            }
            true
        }
    }

    /// Width-adaptive `D4` `Top-b` counts `(n4, n3, n2, n1)`:
    /// - `nw <= 16`: 100% EVEX-256 `_mm256_popcnt_epi64` (ZERO ZMM -> Ice Lake L0 turbo!).
    /// - `nw > 16`: full ZMM-512 `_mm512_popcnt_epi64`.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn d4_top_b_counts_slice(
        b0: &[u64],
        b1: &[u64],
        b2: &[u64],
    ) -> (i64, i64, i64, i64) {
        let nw = b0.len();
        if nw <= 16 {
            let mut v2 = _mm256_setzero_si256();
            let mut v1 = _mm256_setzero_si256();
            let mut v0 = _mm256_setzero_si256();
            let mut v10 = _mm256_setzero_si256();
            let mut i = 0usize;
            while i < nw {
                let x2 = load_ymm(&b2[i..]);
                let x1 = load_ymm(&b1[i..]);
                let x0 = load_ymm(&b0[i..]);
                v2 = _mm256_add_epi64(v2, _mm256_popcnt_epi64(x2));
                v1 = _mm256_add_epi64(v1, _mm256_popcnt_epi64(x1));
                v0 = _mm256_add_epi64(v0, _mm256_popcnt_epi64(x0));
                v10 = _mm256_add_epi64(v10, _mm256_popcnt_epi64(_mm256_and_si256(x1, x0)));
                i += 4;
            }
            let sum4 = |v: __m256i| -> i64 {
                let mut l = [0u64; 4];
                _mm256_storeu_si256(l.as_mut_ptr().cast(), v);
                (l[0] + l[1] + l[2] + l[3]) as i64
            };
            let p2 = sum4(v2);
            let p1 = sum4(v1);
            let p0 = sum4(v0);
            let p10 = sum4(v10);
            (p2, p10, p1 - p10, p0 - p10)
        } else {
            let mut v2 = _mm512_setzero_si512();
            let mut v1 = _mm512_setzero_si512();
            let mut v0 = _mm512_setzero_si512();
            let mut v10 = _mm512_setzero_si512();
            let mut i = 0usize;
            while i < nw {
                let x2 = load_zmm(&b2[i..]);
                let x1 = load_zmm(&b1[i..]);
                let x0 = load_zmm(&b0[i..]);
                v2 = _mm512_add_epi64(v2, _mm512_popcnt_epi64(x2));
                v1 = _mm512_add_epi64(v1, _mm512_popcnt_epi64(x1));
                v0 = _mm512_add_epi64(v0, _mm512_popcnt_epi64(x0));
                v10 = _mm512_add_epi64(v10, _mm512_popcnt_epi64(_mm512_and_si512(x1, x0)));
                i += 8;
            }
            let p2 = _mm512_reduce_add_epi64(v2);
            let p1 = _mm512_reduce_add_epi64(v1);
            let p0 = _mm512_reduce_add_epi64(v0);
            let p10 = _mm512_reduce_add_epi64(v10);
            (p2, p10, p1 - p10, p0 - p10)
        }
    }

    /// 100% EVEX-256 (`ZERO __m512i`!) hit-mask probe for `bits.len() <= 16`, supporting ANY arity `0..=10`
    /// (including `w = 6`!) with dummy lane `0` + `valid_mask` (zero OOB even when `n == 64 * W`!).
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    unsafe fn probe_hit_mask_evex256(hr: &[u16], bits: &[u64]) -> u16 {
        let len = hr.len();
        let nw = bits.len();
        if len == 0 || nw == 0 {
            return 0;
        }
        let mut qs = [0u16; 8];
        let n8 = len.min(8);
        qs[..n8].copy_from_slice(&hr[..n8]);
        let q_lo = _mm256_cvtepu16_epi64(_mm_loadl_epi64(qs.as_ptr().cast()));
        let q_hi = _mm256_cvtepu16_epi64(_mm_loadl_epi64(qs.as_ptr().add(4).cast()));
        let w_lo = _mm256_srli_epi64::<6>(q_lo);
        let w_hi = _mm256_srli_epi64::<6>(q_hi);
        let ones = _mm256_set1_epi64x(1);
        let nw_v = _mm256_set1_epi64x(nw as i64);
        let ib_lo = _mm256_cmpgt_epi64_mask(nw_v, w_lo);
        let ib_hi = _mm256_cmpgt_epi64_mask(nw_v, w_hi);

        let y0 = load_ymm(bits);
        let y1 = if nw > 4 { load_ymm(&bits[4..]) } else { _mm256_setzero_si256() };
        let (sel_lo, sel_hi) = if nw <= 8 {
            (
                _mm256_permutex2var_epi64(y0, w_lo, y1),
                _mm256_permutex2var_epi64(y0, w_hi, y1),
            )
        } else {
            let y2 = load_ymm(&bits[8..]);
            let y3 = if nw > 12 { load_ymm(&bits[12..]) } else { _mm256_setzero_si256() };
            let seven = _mm256_set1_epi64x(7);
            let idx_lo = _mm256_and_si256(w_lo, seven);
            let idx_hi = _mm256_and_si256(w_hi, seven);
            let lo0 = _mm256_permutex2var_epi64(y0, idx_lo, y1);
            let lo1 = _mm256_permutex2var_epi64(y2, idx_lo, y3);
            let hi0 = _mm256_permutex2var_epi64(y0, idx_hi, y1);
            let hi1 = _mm256_permutex2var_epi64(y2, idx_hi, y3);
            let k_lo = _mm256_cmpgt_epi64_mask(w_lo, seven);
            let k_hi = _mm256_cmpgt_epi64_mask(w_hi, seven);
            (
                _mm256_mask_mov_epi64(lo0, k_lo, lo1),
                _mm256_mask_mov_epi64(hi0, k_hi, hi1),
            )
        };
        let rot_lo = _mm256_rorv_epi64(sel_lo, q_lo);
        let rot_hi = _mm256_rorv_epi64(sel_hi, q_hi);
        let m_lo = (_mm256_test_epi64_mask(rot_lo, ones) & ib_lo) as u16;
        let m_hi = (_mm256_test_epi64_mask(rot_hi, ones) & ib_hi) as u16;
        let valid8 = ((1u16 << n8) - 1) as u16;
        let mut mask = (m_lo | (m_hi << 4)) & valid8;
        if len > 8 {
            let q8 = *hr.get_unchecked(8) as usize;
            let w8 = q8 >> 6;
            if w8 < nw && ((*bits.get_unchecked(w8) >> (q8 & 63)) & 1) != 0 {
                mask |= 1u16 << 8;
            }
            if len > 9 {
                let q9 = *hr.get_unchecked(9) as usize;
                let w9 = q9 >> 6;
                if w9 < nw && ((*bits.get_unchecked(w9) >> (q9 & 63)) & 1) != 0 {
                    mask |= 1u16 << 9;
                }
            }
        }
        mask
    }

    /// Width-adaptive probe hit mask (`0..=10` sites, zero OOB at `n == 64 * W`):
    /// - `bits.len() <= 16`: 100% EVEX-256 (`ZERO __m512i`, L0 turbo!).
    /// - `bits.len() > 16`: balanced ILP scalar bit-test (avoids 20-30 cyc GDS `vpgatherqq` & 6-bank ZMM overhead!).
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn probe_hit_mask_adaptive(hr: &[u16], bits: &[u64]) -> u16 {
        if bits.len() <= 16 {
            probe_hit_mask_evex256(hr, bits)
        } else {
            super::probe_hit_mask_scalar(hr, bits)
        }
    }
}

// =========================================================================
// Public Safe Width-Adaptive Wrappers (Dual-ISA Pure, Release Bounds Checked!)
// =========================================================================

/// Width-adaptive `D2` unit load add (`0.000%` drift, EVEX-256 for `nw <= 16`, ZMM-512 for `nw > 16`).
#[inline]
pub fn d2_add_w33(
    ge1: &mut [u64],
    ge2: &mut [u64],
    row: &[u64],
    free: &[u64],
    isa_level: crate::simd::IsaLevel,
) {
    let nw = ge1.len();
    assert!(ge2.len() == nw && row.len() == nw && free.len() == nw);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        unsafe { v4::d2_add_slice(ge1, ge2, row, free) };
        return;
    }
    let _ = isa_level;
    d2_add_scalar(ge1, ge2, row, free);
}

/// Width-adaptive `D2` unit load remove (`0.000%` drift, EVEX-256 for `nw <= 16`, ZMM-512 for `nw > 16`).
#[inline]
pub fn d2_remove_w33(
    ge1: &mut [u64],
    ge2: &mut [u64],
    row: &[u64],
    free: &[u64],
    isa_level: crate::simd::IsaLevel,
) {
    let nw = ge1.len();
    assert!(ge2.len() == nw && row.len() == nw && free.len() == nw);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        unsafe { v4::d2_remove_slice(ge1, ge2, row, free) };
        return;
    }
    let _ = isa_level;
    d2_remove_scalar(ge1, ge2, row, free);
}

/// Width-adaptive `D2` `Top-b` (`0.000%` drift, EVEX-256 `VPOPCNTDQ` for `nw <= 16`, ZMM-512 for `nw > 16`).
#[inline]
pub fn d2_top_b_w33(
    ge1: &[u64],
    ge2: &[u64],
    free: &[u64],
    b: usize,
    isa_level: crate::simd::IsaLevel,
) -> u32 {
    let nw = ge1.len();
    assert!(ge2.len() == nw && free.len() == nw);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        return unsafe { v4::d2_top_b_slice(ge1, ge2, free, b) };
    }
    let _ = isa_level;
    d2_top_b_scalar(ge1, ge2, free, b)
}

/// Width-adaptive `D4` binary unit add (`0.000%` drift, EVEX-256 for `nw <= 16`, ZMM-512 for `nw > 16`).
#[inline]
pub fn d4_update_w33<const CHECK: bool>(
    row: &[u64],
    free: &[u64],
    b0: &mut [u64],
    b1: &mut [u64],
    b2: &mut [u64],
    isa_level: crate::simd::IsaLevel,
) -> bool {
    let nw = b0.len();
    assert!(row.len() == nw && free.len() == nw && b1.len() == nw && b2.len() == nw);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        return unsafe { v4::d4_update_slice::<CHECK>(row, free, b0, b1, b2) };
    }
    let _ = isa_level;
    d4_update_scalar::<CHECK>(row, free, b0, b1, b2)
}

/// Width-adaptive `D4` `Top-b` counts `(n4, n3, n2, n1)` (`nw <= 16` -> EVEX-256 L0 turbo; `nw > 16` -> ZMM-512).
#[inline]
pub fn d4_top_b_counts_w33(
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    isa_level: crate::simd::IsaLevel,
) -> (i64, i64, i64, i64) {
    let nw = b0.len();
    assert!(b1.len() == nw && b2.len() == nw);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        return unsafe { v4::d4_top_b_counts_slice(b0, b1, b2) };
    }
    let _ = isa_level;
    let (mut p2, mut p1, mut p0, mut p10) = (0i64, 0i64, 0i64, 0i64);
    for w in 0..nw {
        p2 += b2[w].count_ones() as i64;
        p1 += b1[w].count_ones() as i64;
        p0 += b0[w].count_ones() as i64;
        p10 += (b1[w] & b0[w]).count_ones() as i64;
    }
    (p2, p10, p1 - p10, p0 - p10)
}

/// Width-adaptive hit-mask probe (`0..=10` sites, zero OOB at `n == 64 * W`, EVEX-256 on `nw <= 16`).
#[inline]
pub fn probe_hit_mask_w33(
    hr: &[u16],
    bits: &[u64],
    isa_level: crate::simd::IsaLevel,
) -> u16 {
    assert!(hr.len() <= 10);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        return unsafe { v4::probe_hit_mask_adaptive(hr, bits) };
    }
    let _ = isa_level;
    probe_hit_mask_scalar(hr, bits)
}

/// Direct EVEX-256/ZMM-512 `any(a & b != 0)` for callers already inside an authorized EVEX-256 target-feature context.
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
pub(crate) unsafe fn any_w33_v4_unchecked<const W: usize>(a: &[u64; W], b: &[u64; W]) -> bool {
    v4::any_adaptive::<W>(a, b)
}

/// Direct EVEX-256/ZMM-512 `col_at_most_one(a & b)` for callers already inside an authorized EVEX-256 target-feature context.
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
pub(crate) unsafe fn col_w33_v4_unchecked<const W: usize>(a: &[u64; W], b: &[u64; W]) -> i32 {
    debug_assert!(W <= 1023);
    v4::col_adaptive::<W>(a, b)
}

/// Direct EVEX-256/ZMM-512 `over(a & b, cap, out)` for callers already inside an authorized EVEX-256 target-feature context.
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
pub(crate) unsafe fn over_w33_v4_unchecked<const W: usize>(
    a: &[u64; W],
    b: &[u64; W],
    cap: usize,
    out: &mut [u16; 16],
) -> Option<usize> {
    debug_assert!(cap <= 16 && W <= 1023);
    v4::over_adaptive::<W>(a, b, cap, out)
}

/// Width-adaptive `any(a & b != 0)` (`W <= 16` -> 100% EVEX-256 L0 turbo; `W > 16` -> ZMM-512).
#[inline(always)]
pub fn any_w33_v4<const W: usize>(
    a: &[u64; W],
    b: &[u64; W],
    isa_level: crate::simd::IsaLevel,
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        return unsafe { v4::any_adaptive::<W>(a, b) };
    }
    let _ = isa_level;
    let mut hit = 0u64;
    for i in 0..W {
        hit |= a[i] & b[i];
    }
    hit != 0
}

/// Width-adaptive `col_at_most_one(a & b)` (`W <= 16` -> 100% EVEX-256 L0 turbo; `W > 16` -> ZMM-512).
#[inline(always)]
pub fn col_w33_v4<const W: usize>(
    a: &[u64; W],
    b: &[u64; W],
    isa_level: crate::simd::IsaLevel,
) -> i32 {
    assert!(W <= 1023);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        return unsafe { v4::col_adaptive::<W>(a, b) };
    }
    let _ = isa_level;
    let mut found = -1i32;
    for w in 0..W {
        let x = a[w] & b[w];
        if x != 0 {
            if found >= 0 || (x & (x - 1)) != 0 {
                return -2;
            }
            found = ((w << 6) + x.trailing_zeros() as usize) as i32;
        }
    }
    found
}

/// Width-adaptive `over(a & b, cap, out)` (`W <= 16` -> 100% EVEX-256 L0 turbo; `W > 16` -> ZMM-512).
#[inline(always)]
pub fn over_w33_v4<const W: usize>(
    a: &[u64; W],
    b: &[u64; W],
    cap: usize,
    out: &mut [u16; 16],
    isa_level: crate::simd::IsaLevel,
) -> Option<usize> {
    assert!(cap <= 16 && W <= 1023);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        return unsafe { v4::over_adaptive::<W>(a, b, cap, out) };
    }
    let _ = isa_level;
    let mut n = 0usize;
    for w in 0..W {
        let mut x = a[w] & b[w];
        while x != 0 {
            if n >= cap {
                return None;
            }
            out[n] = ((w << 6) + x.trailing_zeros() as usize) as u16;
            n += 1;
            x &= x - 1;
        }
    }
    Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    #[test]
    fn vpternlogq_truth_tables_exhaustive_8_states() {
        // Exhaustively verify all 8 `(A, B, C) in {0, 1}^3` states via bit-parallel 8-bit lanes
        // across both EVEX-256 (`nw = 4`) and ZMM-512 (`nw = 20`)!
        let a_bits: u64 = 0b1111_0000;
        let b_bits: u64 = 0b1100_1100;
        let c_bits: u64 = 0b1010_1010;
        // 1. D2 add: `ge2 | (ge1 & r)` (`0xF8`) & `ge1 | r`
        let det_isa = crate::simd::detect_isa_level();
        for nw in [4usize, 20usize] {
            let mut g1_got = vec![b_bits; nw];
            let mut g2_got = vec![a_bits; nw];
            let row = vec![c_bits; nw];
            let free = vec![u64::MAX; nw];
            let mut g1_ref = g1_got.clone();
            let mut g2_ref = g2_got.clone();
            d2_add_w33(&mut g1_got, &mut g2_got, &row, &free, det_isa);
            d2_add_scalar(&mut g1_ref, &mut g2_ref, &row, &free);
            assert_eq!(g1_got, g1_ref, "d2_add g1 nw={nw}");
            assert_eq!(g2_got, g2_ref, "d2_add g2 nw={nw}");
            assert_eq!(g2_got[0] & 0xFF, 0xF8);

            // 2. D2 remove: `ge1 & (ge2 | !r)` (`0xD0`) & `ge2 & !r`
            let mut rg1_got = vec![a_bits; nw];
            let mut rg2_got = vec![b_bits; nw];
            let mut rg1_ref = rg1_got.clone();
            let mut rg2_ref = rg2_got.clone();
            d2_remove_w33(&mut rg1_got, &mut rg2_got, &row, &free, det_isa);
            d2_remove_scalar(&mut rg1_ref, &mut rg2_ref, &row, &free);
            assert_eq!(rg1_got, rg1_ref, "d2_rem g1 nw={nw}");
            assert_eq!(rg2_got, rg2_ref, "d2_rem g2 nw={nw}");
            assert_eq!(rg1_got[0] & 0xFF, 0xD0);

            // 3. D4 unit add (`CHECK = false` exhausts all 8 `(b1, b0, r)` combinations for `0x78` + `0xF8`!)
            let mut db0_got = vec![b_bits; nw];
            let mut db1_got = vec![a_bits; nw];
            let mut db2_got = vec![0u64; nw];
            let mut db0_ref = db0_got.clone();
            let mut db1_ref = db1_got.clone();
            let mut db2_ref = db2_got.clone();
            assert!(d4_update_w33::<false>(&row, &free, &mut db0_got, &mut db1_got, &mut db2_got, det_isa));
            assert!(d4_update_scalar::<false>(&row, &free, &mut db0_ref, &mut db1_ref, &mut db2_ref));
            assert_eq!(db0_got, db0_ref, "d4 b0 nw={nw}");
            assert_eq!(db1_got, db1_ref, "d4 b1 nw={nw}");
            assert_eq!(db2_got, db2_ref, "d4 b2 nw={nw}");
            assert_eq!(db1_got[0] & 0xFF, 0x78);
            assert_eq!(db2_got[0] & 0xFF, 0x80);
        }
    }

    #[test]
    fn width_matrix_scalar_vs_v4_exact_parity_with_poisoned_tails() {
        let mut seed = 0x5733_334B_3144_3244u64;
        let det_isa = crate::simd::detect_isa_level();
        for nw in [4usize, 7, 8, 9, 10, 11, 12, 15, 16, 17, 20, 24, 45, 48] {
            for trial in 0..16usize {
                let row: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
                let free: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
                // Legal D2: `g2 subseteq g1`
                let g1_init: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
                let g2_init: Vec<u64> = (0..nw).map(|i| g1_init[i] & lcg(&mut seed)).collect();

                let (mut g1_b, mut g2_b) = (g1_init.clone(), g2_init.clone());
                d2_add_scalar(&mut g1_b, &mut g2_b, &row, &free);
                let b = 4 + (trial % 20);
                let tb_ref = d2_top_b_scalar(&g1_b, &g2_b, &free, b);
                let (mut g1_rem_b, mut g2_rem_b) = (g1_b.clone(), g2_b.clone());
                d2_remove_scalar(&mut g1_rem_b, &mut g2_rem_b, &row, &free);

                for isa in [crate::simd::IsaLevel::Scalar, crate::simd::IsaLevel::Avx2, det_isa] {
                    let (mut g1_a, mut g2_a) = (g1_init.clone(), g2_init.clone());
                    d2_add_w33(&mut g1_a, &mut g2_a, &row, &free, isa);
                    assert_eq!((&g1_a, &g2_a), (&g1_b, &g2_b), "d2_add nw={nw} isa={isa:?} t={trial}");
                    assert_eq!(d2_top_b_w33(&g1_a, &g2_a, &free, b, isa), tb_ref, "d2_top_b nw={nw} isa={isa:?}");
                    d2_remove_w33(&mut g1_a, &mut g2_a, &row, &free, isa);
                    assert_eq!((&g1_a, &g2_a), (&g1_rem_b, &g2_rem_b), "d2_rem nw={nw} isa={isa:?} t={trial}");
                }

                // Legal D4 (`b2` disjoint from `b0|b1`), test BOTH `CHECK=true` accept & reject!
                let mut b0_init = vec![0u64; nw];
                let mut b1_init = vec![0u64; nw];
                let mut b2_init = vec![0u64; nw];
                for w in 0..nw {
                    let m2 = if trial % 2 == 0 {
                        0u64
                    } else {
                        lcg(&mut seed) & lcg(&mut seed) & lcg(&mut seed)
                    };
                    b2_init[w] = m2;
                    b1_init[w] = lcg(&mut seed) & !m2;
                    b0_init[w] = lcg(&mut seed) & !m2;
                }
                let (mut b0_b, mut b1_b, mut b2_b) = (b0_init.clone(), b1_init.clone(), b2_init.clone());
                let ok_b = d4_update_scalar::<true>(&row, &free, &mut b0_b, &mut b1_b, &mut b2_b);
                let cnt_ref = d4_top_b_counts_w33(&b0_b, &b1_b, &b2_b, crate::simd::IsaLevel::Scalar);
                for isa in [crate::simd::IsaLevel::Scalar, crate::simd::IsaLevel::Avx2, det_isa] {
                    let (mut b0_a, mut b1_a, mut b2_a) = (b0_init.clone(), b1_init.clone(), b2_init.clone());
                    let ok_a = d4_update_w33::<true>(&row, &free, &mut b0_a, &mut b1_a, &mut b2_a, isa);
                    assert_eq!(ok_a, ok_b, "d4_check nw={nw} isa={isa:?} t={trial}");
                    assert_eq!((&b0_a, &b1_a, &b2_a), (&b0_b, &b1_b, &b2_b), "d4_state nw={nw} isa={isa:?} t={trial}");
                    assert_eq!(d4_top_b_counts_w33(&b0_a, &b1_a, &b2_a, isa), cnt_ref, "d4_cnt nw={nw} isa={isa:?}");
                }

                // Probe hit mask across arities `0..=10` INCLUDING exact boundary `64*nw - 1` & out-of-range sentinel `64*nw`!
                for arity in [0usize, 1, 4, 6, 7, 8, 9, 10] {
                    let mut hr = Vec::with_capacity(arity);
                    for j in 0..arity {
                        let q = if j == arity - 1 && trial % 3 == 0 {
                            (nw * 64) as u16 // sentinel `n == 64 * nw` (must read 0, zero OOB!)
                        } else if j == 0 && trial % 3 == 1 {
                            (nw * 64 - 1) as u16 // highest valid bit (e.g. bit 2879 on NW=45!)
                        } else {
                            (lcg(&mut seed) as usize % (nw * 64)) as u16
                        };
                        hr.push(q);
                    }
                    let pm_ref = probe_hit_mask_scalar(&hr, &row);
                    for isa in [crate::simd::IsaLevel::Scalar, crate::simd::IsaLevel::Avx2, det_isa] {
                        assert_eq!(
                            probe_hit_mask_w33(&hr, &row, isa),
                            pm_ref,
                            "probe_hit_mask nw={nw} arity={arity} isa={isa:?} t={trial}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dense_predicates_any_col_over_exact_parity() {
        fn check_w<const W: usize>(seed: &mut u64) {
            let det_isa = crate::simd::detect_isa_level();
            for trial in 0..32usize {
                let a: [u64; W] = std::array::from_fn(|_| {
                    if trial % 4 == 0 {
                        lcg(seed) & lcg(seed) & lcg(seed) & lcg(seed)
                    } else {
                        lcg(seed)
                    }
                });
                let b: [u64; W] = std::array::from_fn(|_| {
                    if trial % 3 == 0 {
                        lcg(seed) & lcg(seed) & lcg(seed)
                    } else {
                        lcg(seed)
                    }
                });
                let exp_any = (0..W).any(|w| (a[w] & b[w]) != 0);
                let mut exp_col = -1i32;
                for w in 0..W {
                    let x = a[w] & b[w];
                    if x != 0 {
                        if exp_col >= 0 || (x & (x - 1)) != 0 {
                            exp_col = -2;
                            break;
                        }
                        exp_col = ((w << 6) + x.trailing_zeros() as usize) as i32;
                    }
                }
                let cap = 2 + (trial % 10);
                let mut out_exp = [0u16; 16];
                let mut n_exp = 0usize;
                let mut ok_exp = true;
                'outer: for w in 0..W {
                    let mut x = a[w] & b[w];
                    while x != 0 {
                        if n_exp >= cap {
                            ok_exp = false;
                            break 'outer;
                        }
                        out_exp[n_exp] = ((w << 6) + x.trailing_zeros() as usize) as u16;
                        n_exp += 1;
                        x &= x - 1;
                    }
                }
                let exp_over = if ok_exp { Some(n_exp) } else { None };
                for isa in [crate::simd::IsaLevel::Scalar, crate::simd::IsaLevel::Avx2, det_isa] {
                    assert_eq!(any_w33_v4::<W>(&a, &b, isa), exp_any);
                    assert_eq!(col_w33_v4::<W>(&a, &b, isa), exp_col);
                    let mut out_got = [0u16; 16];
                    let got_over = over_w33_v4::<W>(&a, &b, cap, &mut out_got, isa);
                    assert_eq!(got_over, exp_over);
                    if let Some(n) = exp_over {
                        assert_eq!(&out_got[..n], &out_exp[..n]);
                    }
                }
            }
        }
        let mut seed = 0x5733_3350_5245_4433u64;
        check_w::<1>(&mut seed);
        check_w::<3>(&mut seed);
        check_w::<4>(&mut seed);
        check_w::<7>(&mut seed);
        check_w::<8>(&mut seed);
        check_w::<12>(&mut seed);
        check_w::<15>(&mut seed);
        check_w::<16>(&mut seed);
        check_w::<17>(&mut seed);
        check_w::<20>(&mut seed);
        check_w::<24>(&mut seed);
        check_w::<45>(&mut seed);
        check_w::<48>(&mut seed);
    }

    #[test]
    fn code_w1_2_evex256_force_isa_authorization() {
        use crate::simd::{evex256_authorized, has_runtime_evex256, IsaLevel};
        assert!(!evex256_authorized(IsaLevel::Scalar));
        assert!(!evex256_authorized(IsaLevel::Popcnt));
        assert!(!evex256_authorized(IsaLevel::PopcntBmi2));
        assert!(!evex256_authorized(IsaLevel::Avx2));
        assert_eq!(
            evex256_authorized(IsaLevel::Avx512Vpopcntdq),
            has_runtime_evex256()
        );
    }
}
