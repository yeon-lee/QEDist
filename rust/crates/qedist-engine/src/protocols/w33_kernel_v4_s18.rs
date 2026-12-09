//! Wave 33 `W33-K2` (`--w33-v4-s18full` / `+w33v4s18full`) & `W33-K3` (`+w33v3fast`):
//! Width-Adaptive `EVEX-256` (`NW <= 16`, Ice Lake License 0 turbo!) / `ZMM-512` (`NW > 16`)
//! `S18` Emit, `Planes`, `Panel4`/`Panel2` Triangular Reduction, and Null Materialization Kernels.
//!
//! Strictly `0.000%` node drift & Dual-ISA pure (`0/0/0/0` forbidden AVX-512 on `x86_64-v3` musl;
//! all `v4` intrinsics behind 5-feature `avx512f+vl+bw+dq+vpopcntdq` `#[cfg]`; zero `_pext_u64`/`_pdep_u64`).

/// Exact sequential multiplier for 4 contiguous upper-unitriangular pivots `P_0..P_3`.
/// Given `heads[j]` = 4-bit projection of pivot `P_j` onto columns `4k..4k+3` (with bit `j` set
/// and bits `< j` zero), returns the 4-bit subset of pivots XORed when reducing input nibble `raw`.
#[inline(always)]
pub fn pivot_subset(mut raw: u8, heads: [u8; 4]) -> u8 {
    let mut used = 0u8;
    for (j, head) in heads.into_iter().enumerate() {
        let bit = 1u8 << j;
        if (raw & bit) != 0 {
            used |= bit;
            raw ^= head;
        }
    }
    debug_assert_eq!(raw & 0x0F, 0);
    used
}

/// Exact 2-pivot `Panel2` index for aligned pivots `(2k, 2k+1)` where `p0_has_p1 in {0, 1}` is
/// bit `2k+1` of `P_{2k}`: indexes `[0, P_{2k}, P_{2k+1}, P_{2k} ^ P_{2k+1}]`.
#[inline(always)]
pub fn pair_index(x: usize, y: usize, p0_has_p1: usize) -> usize {
    x | ((y ^ (x & p0_has_p1)) << 1)
}

/// 16-entry L1d-resident `Panel4` nibble table (`PW = 4` -> `1 KiB` total for `p` + `combo` + `rhs_bits`).
#[derive(Clone, Copy)]
pub struct Panel4Nibble<const PW: usize> {
    pub p: [[u64; PW]; 16],
    pub combo: [[u64; PW]; 16],
    pub rhs_bits: u16,
}

impl<const PW: usize> Panel4Nibble<PW> {
    /// Build a 16-entry `Panel4` lookup table for 4 contiguous upper-triangular pivots
    /// `P_0..P_3` at columns `4*nibble .. 4*nibble+3` inside word `wi` (`0 <= wi < PW`, `0 <= nibble < 16`).
    #[inline]
    pub fn build(
        wi: usize,
        nibble: usize,
        piv_p: &[[u64; PW]; 4],
        piv_c: &[[u64; PW]; 4],
        piv_rhs: [u8; 4],
    ) -> Self {
        assert!(wi < PW && nibble < 16);
        let shift = nibble << 2;
        let mut heads = [0u8; 4];
        for j in 0..4 {
            heads[j] = ((piv_p[j][wi] >> shift) & 0x0F) as u8;
            assert!((heads[j] & (1u8 << j)) != 0, "pivot {j} missing diagonal bit");
            assert!(
                (heads[j] & ((1u8 << j) - 1)) == 0,
                "pivot {j} not upper-triangular in nibble"
            );
        }

        // Backward-substituted basis `D_3 = P_3`, `D_i = P_i ^ XOR_{j>i: bit j in heads[i]} D_j`.
        let mut dp = [[0u64; PW]; 4];
        let mut dc = [[0u64; PW]; 4];
        let mut dr = [0u8; 4];
        for i in (0..4).rev() {
            dp[i] = piv_p[i];
            dc[i] = piv_c[i];
            dr[i] = piv_rhs[i] & 1;
            for j in (i + 1)..4 {
                if ((heads[i] >> j) & 1) != 0 {
                    for w in 0..PW {
                        dp[i][w] ^= dp[j][w];
                        dc[i][w] ^= dc[j][w];
                    }
                    dr[i] ^= dr[j];
                }
            }
        }

        let mut p = [[0u64; PW]; 16];
        let mut combo = [[0u64; PW]; 16];
        let mut rhs_bits = 0u16;
        for m in 1..16usize {
            let lsb = m.trailing_zeros() as usize;
            let prev = m & (m - 1);
            for w in 0..PW {
                p[m][w] = p[prev][w] ^ dp[lsb][w];
                combo[m][w] = combo[prev][w] ^ dc[lsb][w];
            }
            let r = (((rhs_bits >> prev) & 1) as u8) ^ dr[lsb];
            rhs_bits |= u16::from(r) << m;
        }
        Self { p, combo, rhs_bits }
    }

    /// Apply this `Panel4` nibble to `(row_p, row_c, row_rhs)` in 1 lookup + 1 XOR.
    #[inline(always)]
    pub fn apply(
        &self,
        wi: usize,
        nibble: usize,
        row_p: &mut [u64; PW],
        row_c: &mut [u64; PW],
        row_rhs: &mut u8,
    ) {
        assert!(wi < PW && nibble < 16);
        let m = ((row_p[wi] >> (nibble << 2)) & 0x0F) as usize;
        if m != 0 {
            let ep = &self.p[m];
            let ec = &self.combo[m];
            for w in 0..PW {
                row_p[w] ^= ep[w];
                row_c[w] ^= ec[w];
            }
            *row_rhs ^= ((self.rhs_bits >> m) & 1) as u8;
        }
    }
}

/// Scalar reference: 3-way XOR `dst[i] ^= r1[i] ^ r2[i]`.
#[inline]
pub fn xor3_words_scalar(dst: &mut [u64], r1: &[u64], r2: &[u64]) {
    let nw = dst.len();
    assert!(r1.len() >= nw && r2.len() >= nw);
    for w in 0..nw {
        dst[w] ^= r1[w] ^ r2[w];
    }
}

/// Scalar reference: `cpu18` level-mask extraction (`one = x & b0 & !b1`, `two = x & !b0 & b1`,
/// `three = x & b0 & b1`) using exact ternary truth-tables `0x40`, `0x20`, `0x80`.
#[inline]
pub fn planes_mask_cut_scalar(
    x: &[u64],
    b0: &[u64],
    b1: &[u64],
    one_out: &mut [u64],
    two_out: &mut [u64],
    three_out: &mut [u64],
) {
    let nw = x.len();
    assert!(
        b0.len() == nw
            && b1.len() == nw
            && one_out.len() == nw
            && two_out.len() == nw
            && three_out.len() == nw
    );
    for w in 0..nw {
        let xv = x[w];
        let v0 = b0[w];
        let v1 = b1[w];
        one_out[w] = xv & v0 & !v1;
        two_out[w] = xv & !v0 & v1;
        three_out[w] = xv & v0 & v1;
    }
}

/// Scalar reference: build `cpu18::Planes` (`one, two, three, ge1`) from `(b0, b1)`.
#[inline]
pub fn build_planes_scalar(
    b0: &[u64],
    b1: &[u64],
    one: &mut [u64],
    two: &mut [u64],
    three: &mut [u64],
    ge1: &mut [u64],
) {
    let nw = b0.len();
    assert!(
        b1.len() == nw
            && one.len() == nw
            && two.len() == nw
            && three.len() == nw
            && ge1.len() == nw
    );
    for w in 0..nw {
        let v0 = b0[w];
        let v1 = b1[w];
        one[w] = v0 & !v1;
        two[w] = v1 & !v0;
        three[w] = v0 & v1;
        ge1[w] = v0 | v1;
    }
}

// =========================================================================
// Width-Adaptive Native `x86_64-v4` Backend (`nw <= 16` -> 100% EVEX-256,
// ZERO `__m512i` -> Ice Lake L0 turbo; `nw > 16` -> full ZMM-512!)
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

    /// 3-way XOR `dst ^= r1 ^ r2` via `vpternlogq::<0x96>`:
    /// `nw <= 16`: 100% EVEX-256 (ZERO ZMM -> Ice Lake L0 turbo!); `nw > 16`: ZMM-512!
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn xor3_words_v4(dst: &mut [u64], r1: &[u64], r2: &[u64]) {
        let nw = dst.len();
        if nw <= 16 {
            let mut i = 0usize;
            while i < nw {
                let a = load_ymm(&dst[i..]);
                let b = load_ymm(&r1[i..nw]);
                let c = load_ymm(&r2[i..nw]);
                let res = _mm256_ternarylogic_epi64::<0x96>(a, b, c);
                store_ymm(&mut dst[i..], res);
                i += 4;
            }
        } else {
            let mut i = 0usize;
            while i < nw {
                let a = load_zmm(&dst[i..]);
                let b = load_zmm(&r1[i..nw]);
                let c = load_zmm(&r2[i..nw]);
                let res = _mm512_ternarylogic_epi64::<0x96>(a, b, c);
                store_zmm(&mut dst[i..], res);
                i += 8;
            }
        }
    }

    /// Width-adaptive `cpu18` level-mask extraction (`0x40`, `0x20`, `0x80`):
    /// `nw <= 16`: 100% EVEX-256 (L0 turbo!); `nw > 16`: ZMM-512!
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn planes_mask_cut_v4(
        x: &[u64],
        b0: &[u64],
        b1: &[u64],
        one_out: &mut [u64],
        two_out: &mut [u64],
        three_out: &mut [u64],
    ) {
        let nw = x.len();
        if nw <= 16 {
            let mut i = 0usize;
            while i < nw {
                let vx = load_ymm(&x[i..]);
                let v0 = load_ymm(&b0[i..]);
                let v1 = load_ymm(&b1[i..]);
                store_ymm(&mut one_out[i..], _mm256_ternarylogic_epi64::<0x40>(vx, v0, v1));
                store_ymm(&mut two_out[i..], _mm256_ternarylogic_epi64::<0x20>(vx, v0, v1));
                store_ymm(&mut three_out[i..], _mm256_ternarylogic_epi64::<0x80>(vx, v0, v1));
                i += 4;
            }
        } else {
            let mut i = 0usize;
            while i < nw {
                let vx = load_zmm(&x[i..]);
                let v0 = load_zmm(&b0[i..]);
                let v1 = load_zmm(&b1[i..]);
                store_zmm(&mut one_out[i..], _mm512_ternarylogic_epi64::<0x40>(vx, v0, v1));
                store_zmm(&mut two_out[i..], _mm512_ternarylogic_epi64::<0x20>(vx, v0, v1));
                store_zmm(&mut three_out[i..], _mm512_ternarylogic_epi64::<0x80>(vx, v0, v1));
                i += 8;
            }
        }
    }

    /// Width-adaptive `cpu18::Planes::new` (`nw <= 16`: EVEX-256 L0 turbo; `nw > 16`: ZMM-512).
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn build_planes_v4(
        b0: &[u64],
        b1: &[u64],
        one: &mut [u64],
        two: &mut [u64],
        three: &mut [u64],
        ge1: &mut [u64],
    ) {
        let nw = b0.len();
        if nw <= 16 {
            let mut i = 0usize;
            while i < nw {
                let v0 = load_ymm(&b0[i..]);
                let v1 = load_ymm(&b1[i..]);
                store_ymm(&mut one[i..], _mm256_andnot_si256(v1, v0));
                store_ymm(&mut two[i..], _mm256_andnot_si256(v0, v1));
                store_ymm(&mut three[i..], _mm256_and_si256(v0, v1));
                store_ymm(&mut ge1[i..], _mm256_or_si256(v0, v1));
                i += 4;
            }
        } else {
            let mut i = 0usize;
            while i < nw {
                let v0 = load_zmm(&b0[i..]);
                let v1 = load_zmm(&b1[i..]);
                store_zmm(&mut one[i..], _mm512_andnot_si512(v1, v0));
                store_zmm(&mut two[i..], _mm512_andnot_si512(v0, v1));
                store_zmm(&mut three[i..], _mm512_and_si512(v0, v1));
                store_zmm(&mut ge1[i..], _mm512_or_si512(v0, v1));
                i += 8;
            }
        }
    }

    /// 100% EVEX-256 (`ZERO ZMM`!) popcount + zero-clear of one `[u64; 4]` `PW=4` row (`Step-2` hot path!).
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn popcnt_and_clear_pw4_v4(slot: &mut [u64; 4]) -> u32 {
        let v = _mm256_loadu_si256(slot.as_ptr().cast());
        _mm256_storeu_si256(slot.as_mut_ptr().cast(), _mm256_setzero_si256());
        let pc = _mm256_popcnt_epi64(v);
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), pc);
        (lanes[0] + lanes[1] + lanes[2] + lanes[3]) as u32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn xor3_words_avx2(dst: &mut [u64], r1: &[u64], r2: &[u64]) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256};
    let nw = dst.len();
    let mut i = 0usize;
    while i + 4 <= nw {
        let a = _mm256_loadu_si256(dst.as_ptr().add(i).cast());
        let b = _mm256_loadu_si256(r1.as_ptr().add(i).cast());
        let c = _mm256_loadu_si256(r2.as_ptr().add(i).cast());
        let x = _mm256_xor_si256(a, _mm256_xor_si256(b, c));
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), x);
        i += 4;
    }
    while i < nw {
        dst[i] ^= r1[i] ^ r2[i];
        i += 1;
    }
}

/// Width-adaptive Dual-ISA `dst ^= r1 ^ r2` (`0.000%` drift, honors runtime `--force-isa`):
/// - `v4` (`isa == Avx512Vpopcntdq`): EVEX-256 `0x96` (`nw <= 16`, L0 turbo!) / ZMM-512 `0x96` (`nw > 16`).
/// - `v3` (`isa >= Avx2`): portable VEX AVX2 (`0/0/0/0` forbidden AVX-512).
/// - `Scalar`/`Popcnt`/`PopcntBmi2`: exact scalar fallback.
#[inline]
pub fn xor3_words_w33(dst: &mut [u64], r1: &[u64], r2: &[u64], isa: crate::simd::IsaLevel) {
    let nw = dst.len();
    assert!(r1.len() >= nw && r2.len() >= nw);
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa) {
        unsafe { v4::xor3_words_v4(dst, r1, r2) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if isa >= crate::simd::IsaLevel::Avx2 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe { xor3_words_avx2(dst, r1, r2) };
        return;
    }
    let _ = isa;
    xor3_words_scalar(dst, r1, r2);
}

/// Width-adaptive `cpu18` level-mask extraction (`0x40`, `0x20`, `0x80`).
#[inline]
pub fn planes_mask_cut_w33(
    x: &[u64],
    b0: &[u64],
    b1: &[u64],
    one_out: &mut [u64],
    two_out: &mut [u64],
    three_out: &mut [u64],
    isa_level: crate::simd::IsaLevel,
) {
    let nw = x.len();
    assert!(
        b0.len() == nw
            && b1.len() == nw
            && one_out.len() == nw
            && two_out.len() == nw
            && three_out.len() == nw
    );
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        unsafe { v4::planes_mask_cut_v4(x, b0, b1, one_out, two_out, three_out) };
        return;
    }
    let _ = isa_level;
    planes_mask_cut_scalar(x, b0, b1, one_out, two_out, three_out);
}

/// Direct EVEX-256/ZMM-512 `Planes::new` for callers already inside an authorized EVEX-256 target-feature context.
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
pub(crate) unsafe fn build_planes_w33_unchecked(
    b0: &[u64],
    b1: &[u64],
    one: &mut [u64],
    two: &mut [u64],
    three: &mut [u64],
    ge1: &mut [u64],
) {
    v4::build_planes_v4(b0, b1, one, two, three, ge1);
}

/// Width-adaptive `cpu18::Planes::new` (`nw <= 16`: EVEX-256 L0 turbo; `nw > 16`: ZMM-512).
#[inline]
pub fn build_planes_w33(
    b0: &[u64],
    b1: &[u64],
    one: &mut [u64],
    two: &mut [u64],
    three: &mut [u64],
    ge1: &mut [u64],
    isa_level: crate::simd::IsaLevel,
) {
    let nw = b0.len();
    assert!(
        b1.len() == nw
            && one.len() == nw
            && two.len() == nw
            && three.len() == nw
            && ge1.len() == nw
    );
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        unsafe { v4::build_planes_v4(b0, b1, one, two, three, ge1) };
        return;
    }
    let _ = isa_level;
    build_planes_scalar(b0, b1, one, two, three, ge1);
}

/// 100% EVEX-256 (`ZERO ZMM`!) popcount + zero-clear of one `[u64; 4]` `PW=4` row.
#[inline]
pub fn popcnt_and_clear_pw4_w33(slot: &mut [u64; 4], isa_level: crate::simd::IsaLevel) -> u32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if crate::simd::evex256_authorized(isa_level) {
        return unsafe { v4::popcnt_and_clear_pw4_v4(slot) };
    }
    let _ = isa_level;
    let c = slot[0].count_ones()
        + slot[1].count_ones()
        + slot[2].count_ones()
        + slot[3].count_ones();
    *slot = [0; 4];
    c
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
    fn panel4_matches_sequential_all_64_unitriangular_patterns_and_16_nibbles() {
        let mut seed = 0x5733_3350_414E_4534u64;
        // All 64 upper-unitriangular 4x4 heads (6 strict-upper-triangle bits: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)).
        for pat in 0..64u8 {
            let mut h = [1u8, 2u8, 4u8, 8u8];
            if (pat & 1) != 0 { h[0] |= 2; }
            if (pat & 2) != 0 { h[0] |= 4; }
            if (pat & 4) != 0 { h[0] |= 8; }
            if (pat & 8) != 0 { h[1] |= 4; }
            if (pat & 16) != 0 { h[1] |= 8; }
            if (pat & 32) != 0 { h[2] |= 8; }

            let wi = (pat as usize) % 4;
            let nib = (pat as usize * 3 + 1) % 16;
            let shift = nib << 2;
            let mut piv_p = [[0u64; 4]; 4];
            let mut piv_c = [[0u64; 4]; 4];
            let mut piv_r = [0u8; 4];
            for j in 0..4 {
                for w in wi..4 {
                    piv_p[j][w] = lcg(&mut seed);
                }
                // Clear bits below nibble in word `wi`, set exact head in nibble.
                let low_mask = if shift == 0 { 0u64 } else { (1u64 << shift) - 1 };
                piv_p[j][wi] &= !low_mask;
                piv_p[j][wi] &= !(0x0Fu64 << shift);
                piv_p[j][wi] |= u64::from(h[j]) << shift;
                for w in 0..=wi {
                    piv_c[j][w] = lcg(&mut seed);
                }
                piv_r[j] = (lcg(&mut seed) & 1) as u8;
            }

            let tbl = Panel4Nibble::<4>::build(wi, nib, &piv_p, &piv_c, piv_r);

            for raw in 0..16u8 {
                let used = pivot_subset(raw, h);
                let mut rp_seq = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
                rp_seq[wi] = (rp_seq[wi] & !(0x0Fu64 << shift)) | (u64::from(raw) << shift);
                let mut rc_seq = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
                let mut rr_seq = (lcg(&mut seed) & 1) as u8;

                let mut rp_got = rp_seq;
                let mut rc_got = rc_seq;
                let mut rr_got = rr_seq;

                // True sequential oracle:
                let mut seq_used = 0u8;
                for j in 0..4 {
                    if ((rp_seq[wi] >> (shift + j)) & 1) != 0 {
                        seq_used |= 1u8 << j;
                        for w in 0..4 {
                            rp_seq[w] ^= piv_p[j][w];
                            rc_seq[w] ^= piv_c[j][w];
                        }
                        rr_seq ^= piv_r[j];
                    }
                }
                assert_eq!(used, seq_used, "pivot_subset pat={pat} raw={raw}");
                assert_eq!((rp_seq[wi] >> shift) & 0x0F, 0);

                tbl.apply(wi, nib, &mut rp_got, &mut rc_got, &mut rr_got);
                assert_eq!(rp_got, rp_seq, "Panel4 p mismatch pat={pat} raw={raw}");
                assert_eq!(rc_got, rc_seq, "Panel4 c mismatch pat={pat} raw={raw}");
                assert_eq!(rr_got, rr_seq, "Panel4 rhs mismatch pat={pat} raw={raw}");
            }
        }
    }

    #[test]
    fn panel2_pair_index_all_8_states() {
        for x in 0..=1usize {
            for y in 0..=1usize {
                for b in 0..=1usize {
                    let mut c0 = x;
                    let mut c1 = y;
                    let mut used = 0usize;
                    if c0 != 0 {
                        used |= 1;
                        c0 ^= 1;
                        c1 ^= b;
                    }
                    if c1 != 0 {
                        used |= 2;
                        c1 ^= 1;
                    }
                    assert_eq!(c0 | c1, 0);
                    assert_eq!(pair_index(x, y, b), used);
                }
            }
        }
    }

    #[test]
    fn xor3_and_planes_vpternlogq_truth_tables_and_width_matrix() {
        // Exhaustive 8-state truth tables for `0x96`, `0x40`, `0x20`, `0x80` on both EVEX-256 (nw=4) and ZMM-512 (nw=20)!
        let a_bits: u64 = 0b1111_0000;
        let b_bits: u64 = 0b1100_1100;
        let c_bits: u64 = 0b1010_1010;
        let det_isa = crate::simd::detect_isa_level();
        for nw in [4usize, 20usize] {
            for isa in [
                crate::simd::IsaLevel::Scalar,
                crate::simd::IsaLevel::Avx2,
                det_isa,
            ] {
                let mut got_x3 = vec![a_bits; nw];
                let r1 = vec![b_bits; nw];
                let r2 = vec![c_bits; nw];
                xor3_words_w33(&mut got_x3, &r1, &r2, isa);
                assert_eq!(got_x3[0] & 0xFF, 0x96, "0x96 truth table nw={nw} isa={isa:?}");
            }

            let x = vec![a_bits; nw];
            let b0 = vec![b_bits; nw];
            let b1 = vec![c_bits; nw];
            let (mut o, mut t, mut th) = (vec![0u64; nw], vec![0u64; nw], vec![0u64; nw]);
            planes_mask_cut_w33(&x, &b0, &b1, &mut o, &mut t, &mut th, det_isa);
            assert_eq!(o[0] & 0xFF, 0x40, "0x40 truth table nw={nw}");
            assert_eq!(t[0] & 0xFF, 0x20, "0x20 truth table nw={nw}");
            assert_eq!(th[0] & 0xFF, 0x80, "0x80 truth table nw={nw}");
        }

        // Width matrix `4, 7, 8, 9, 10, 11, 12, 15, 16, 17, 20, 24, 45, 48` + `popcnt_and_clear_pw4_w33`:
        let mut seed = 0x5733_3353_3138_4B32u64;
        for nw in [4usize, 7, 8, 9, 10, 11, 12, 15, 16, 17, 20, 24, 45, 48] {
            let x: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let r1: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let r2: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();

            let mut d_ref = x.clone();
            xor3_words_scalar(&mut d_ref, &r1, &r2);
            let (mut o2, mut t2, mut th2, mut g2) =
                (vec![0u64; nw], vec![0u64; nw], vec![0u64; nw], vec![0u64; nw]);
            build_planes_scalar(&r1, &r2, &mut o2, &mut t2, &mut th2, &mut g2);
            let (mut mo2, mut mt2, mut mth2) = (vec![0u64; nw], vec![0u64; nw], vec![0u64; nw]);
            planes_mask_cut_scalar(&x, &r1, &r2, &mut mo2, &mut mt2, &mut mth2);
            for isa in [
                crate::simd::IsaLevel::Scalar,
                crate::simd::IsaLevel::Avx2,
                det_isa,
            ] {
                let mut d_got = x.clone();
                xor3_words_w33(&mut d_got, &r1, &r2, isa);
                assert_eq!(d_got, d_ref, "xor3 mismatch nw={nw} isa={isa:?}");

                let (mut o1, mut t1, mut th1, mut g1) =
                    (vec![0u64; nw], vec![0u64; nw], vec![0u64; nw], vec![0u64; nw]);
                build_planes_w33(&r1, &r2, &mut o1, &mut t1, &mut th1, &mut g1, isa);
                assert_eq!((&o1, &t1, &th1, &g1), (&o2, &t2, &th2, &g2), "build_planes nw={nw} isa={isa:?}");

                planes_mask_cut_w33(&x, &r1, &r2, &mut o1, &mut t1, &mut th1, isa);
                assert_eq!((&o1, &t1, &th1), (&mo2, &mt2, &mth2), "planes_mask_cut nw={nw} isa={isa:?}");
            }
        }

        for _ in 0..32 {
            let orig = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
            let exp: u32 = orig.iter().map(|v| v.count_ones()).sum();
            for isa in [crate::simd::IsaLevel::Scalar, crate::simd::IsaLevel::Avx2, det_isa] {
                let mut slot = orig;
                let got = popcnt_and_clear_pw4_w33(&mut slot, isa);
                assert_eq!(got, exp);
                assert_eq!(slot, [0u64; 4]);
            }
        }
    }

    #[test]
    fn w33_kernel_end_to_end_zero_drift_and_mt_parity() {
        use crate::state::SolverConfig;
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;

        let checks = vec![
            BitVec::from_support(12, &[0, 1, 2, 3, 4, 5]).unwrap(),
            BitVec::from_support(12, &[2, 3, 6, 7, 8, 9]).unwrap(),
            BitVec::from_support(12, &[4, 5, 8, 9, 10, 11]).unwrap(),
            BitVec::from_support(12, &[0, 1, 6, 7, 10, 11]).unwrap(),
            BitVec::from_support(12, &[0, 2, 4, 6, 8, 10]).unwrap(),
        ];
        let prob = SectorProblem {
            label: "w33_kernel_parity".into(),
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

            for proto in [
                "w28-base+w33v4d2d4",
                "w28-base+w33v4s18full",
                "w28-base+w33v3fast",
                "w28-base+w33v4d2d4+w33v4s18full+w33v3fast",
            ] {
                let r1 = crate::protocols::run_sector_problem_by_name(proto, &prob, &cfg1).unwrap();
                let r4 = crate::protocols::run_sector_problem_by_name(proto, &prob, &cfg4).unwrap();
                assert_eq!(r1.status, base.status, "status drift {proto} cutoff={cutoff}");
                assert_eq!(r4.status, base.status, "mt status drift {proto} cutoff={cutoff}");
                assert_eq!(
                    r1.stats.nodes, base.stats.nodes,
                    "node drift {proto} cutoff={cutoff}"
                );
                if base.status == crate::state::SearchStatus::Excluded {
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
        }

        // Also exercise wide `W > 16` (`n = 1100`, `nw = 18` -> `DW = 24` / `NW = 24` ZMM-512 tier,
        // `max_row = 12 > 10` so `xor3_words_w33` is NOT skipped, and guaranteed `d >= 4` -> `Excluded`
        // at `cutoff = 2` so `T=1 == T=4` node parity is 100% deterministic!).
        let wide_n = 1100usize;
        let mut wide_checks = Vec::new();
        for g in 0..100usize {
            let base = g * 11;
            let grp: Vec<usize> = (base..base + 11).collect();
            wide_checks.push(BitVec::from_support(wide_n, &grp).unwrap());
            for bit in 0..4usize {
                let mut sup = Vec::new();
                for k in 0..11usize {
                    if (((k + 1) >> bit) & 1) != 0 {
                        sup.push(base + k);
                    }
                }
                wide_checks.push(BitVec::from_support(wide_n, &sup).unwrap());
            }
        }
        wide_checks.push(
            BitVec::from_support(
                wide_n,
                &[0, 1, 11, 12, 22, 23, 33, 34, 44, 45, 1089, 1090],
            )
            .unwrap(),
        );
        let wide_prob = SectorProblem {
            label: "w33_kernel_wide_nw18".into(),
            sector: Sector::X,
            n: wide_n,
            checks: wide_checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let mut wcfg1 = SolverConfig::default();
        wcfg1.threads = 1;
        wcfg1.cutoff = 2;
        let mut wcfg4 = wcfg1.clone();
        wcfg4.threads = 4;
        let wbase =
            crate::protocols::run_sector_problem_by_name("w28-base", &wide_prob, &wcfg1).unwrap();
        assert_eq!(wbase.status, crate::state::SearchStatus::Excluded);
        for proto in [
            "w28-base+w33v4d2d4",
            "w28-base+w33v4s18full",
            "w28-base+w33v3fast",
            "w28-base+w33v4d2d4+w33v4s18full+w33v3fast",
        ] {
            let r1 =
                crate::protocols::run_sector_problem_by_name(proto, &wide_prob, &wcfg1).unwrap();
            let r4 =
                crate::protocols::run_sector_problem_by_name(proto, &wide_prob, &wcfg4).unwrap();
            assert_eq!(r1.status, wbase.status, "wide status drift {proto}");
            assert_eq!(r4.status, wbase.status, "wide mt status drift {proto}");
            assert_eq!(r1.stats.nodes, wbase.stats.nodes, "wide node drift {proto}");
            assert_eq!(r4.stats.nodes, r1.stats.nodes, "wide mt node drift {proto}");
        }
    }
}
