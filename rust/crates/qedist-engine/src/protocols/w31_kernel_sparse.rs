//! Wave 31 `W31-K2` (`--w31-sparse-rw` / `+w31sparserw`):
//! Compact `10 B/chunk` `RowWords` SoA masked ops + fused `fill_row2_masked` +
//! dirty-word-tracked sparse `S18`/`W17`/`D4` emission + word-parallel `rc4` extraction (`W31-G6RC-SIMD`).
//!
//! Runs on BOTH portable `x86_64-v3` musl (`0/0/0/0` forbidden ISA) AND native `x86_64-v4`
//! (`AVX-512BW+VL` 64-site-per-word `rc4` expansion), preserving `0.000%` node drift (`gisa` exact parity).

use crate::csr::CsrCode;
use crate::simd::IsaLevel;

/// Sentinel reduced-cost value for dead / non-alive sites (matches `w30_g6rc::DEAD_RC`).
pub const DEAD_RC: u8 = u8::MAX;

/// Sparse masked row fill: `out[..nw] = row(r) & fm[..nw]`.
/// Uses compact `10 B/chunk` `RowWords` SoA (`row_chunk_word_u16` + `row_chunk_mask`) when available,
/// avoiding dense `16..48`-word memory loads on wide codes (`994`, `pk_b3_1270`, `bb_2016`, `bb_2880`).
#[inline]
pub fn fill_row_sparse_masked(code: &CsrCode, row: usize, fm: &[u64], out: &mut [u64]) {
    let nw = fm.len();
    out[..nw].fill(0);
    if !code.row_chunk_word_u16.is_empty() {
        let (words, masks) = code.row_words_u16(row);
        for (&w_u16, &mask) in words.iter().zip(masks.iter()) {
            let w = w_u16 as usize;
            if w < nw {
                unsafe {
                    *out.get_unchecked_mut(w) = mask & *fm.get_unchecked(w);
                }
            }
        }
        return;
    }
    if code.has_u16_hr {
        for &q_u16 in code.hr_u16(row) {
            let q = q_u16 as usize;
            let w = q >> 6;
            if w < nw {
                let bit = 1u64 << (q & 63);
                unsafe {
                    *out.get_unchecked_mut(w) |= bit & *fm.get_unchecked(w);
                }
            }
        }
    } else {
        for &q_u32 in code.hr(row) {
            let q = q_u32 as usize;
            let w = q >> 6;
            if w < nw {
                let bit = 1u64 << (q & 63);
                unsafe {
                    *out.get_unchecked_mut(w) |= bit & *fm.get_unchecked(w);
                }
            }
        }
    }
}

/// Sparse masked row XOR: `out[..nw] ^= row(r) & fm[..nw]`.
#[inline]
pub fn xor_row_sparse_masked(code: &CsrCode, row: usize, fm: &[u64], out: &mut [u64]) {
    let nw = fm.len();
    assert!(out.len() >= nw);
    if !code.row_chunk_word_u16.is_empty() {
        let (words, masks) = code.row_words_u16(row);
        for (&w_u16, &mask) in words.iter().zip(masks.iter()) {
            let w = w_u16 as usize;
            if w < nw {
                unsafe {
                    *out.get_unchecked_mut(w) ^= mask & *fm.get_unchecked(w);
                }
            }
        }
        return;
    }
    if code.has_u16_hr {
        for &q_u16 in code.hr_u16(row) {
            let q = q_u16 as usize;
            let w = q >> 6;
            if w < nw {
                let bit = 1u64 << (q & 63);
                unsafe {
                    *out.get_unchecked_mut(w) ^= bit & *fm.get_unchecked(w);
                }
            }
        }
    } else {
        for &q_u32 in code.hr(row) {
            let q = q_u32 as usize;
            let w = q >> 6;
            if w < nw {
                let bit = 1u64 << (q & 63);
                unsafe {
                    *out.get_unchecked_mut(w) ^= bit & *fm.get_unchecked(w);
                }
            }
        }
    }
}

/// Fused 2-row sparse masked fill: `out[..nw] = (row(row_a) ^ row(row_b)) & fm[..nw]`.
#[inline]
pub fn fill_row2_masked(code: &CsrCode, row_a: usize, row_b: usize, fm: &[u64], out: &mut [u64]) {
    let nw = fm.len();
    out[..nw].fill(0);
    if !code.row_chunk_word_u16.is_empty() {
        let (wa, ma) = code.row_words_u16(row_a);
        for (&w_u16, &mask) in wa.iter().zip(ma.iter()) {
            let w = w_u16 as usize;
            if w < nw {
                unsafe {
                    *out.get_unchecked_mut(w) = mask & *fm.get_unchecked(w);
                }
            }
        }
        let (wb, mb) = code.row_words_u16(row_b);
        for (&w_u16, &mask) in wb.iter().zip(mb.iter()) {
            let w = w_u16 as usize;
            if w < nw {
                unsafe {
                    *out.get_unchecked_mut(w) ^= mask & *fm.get_unchecked(w);
                }
            }
        }
        return;
    }
    fill_row_sparse_masked(code, row_a, fm, out);
    xor_row_sparse_masked(code, row_b, fm, out);
}

/// Dirty-word-tracked sparse linear combination for `S18` / `W17` / `D4` emission (`nw <= NW <= 48`).
///
/// Computes `row(c) ^ XOR_{i in combo} row(piv_row_id[i])` masked by `cur_free[..nw]` using
/// ONLY the sparse `RowWords` chunks of the constituent rows and a single 64-bit dirty word mask.
///
/// Contract:
/// - `work[..NW]` MUST be all-zero on entry; this function restores `work[..NW]` to all-zero on EVERY exit!
/// - `NW <= 64`, `nw <= NW`, `!code.row_chunk_word_u16.is_empty()`, all row IDs `< code.m`.
/// - If `dst_opt` is `Some(dst)` (slice of length `>= NW`) AND the masked combination is nonzero,
///   writes the exact `NW`-word result (zeroing non-dirty words in `dst[..NW]`) and returns `true`.
/// - Returns `true` iff the masked combination has at least one nonzero bit.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn emit_combo_sparse_dirty<const NW: usize>(
    code: &CsrCode,
    piv_row_id: &[u16],
    c: usize,
    combo: [u64; 4],
    cur_free: &[u64; NW],
    nw: usize,
    work: &mut [u64],
    dst_opt: Option<&mut [u64]>,
) -> bool {
    assert!(NW <= 64 && nw <= NW && work.len() >= NW);
    assert!(!code.row_chunk_word_u16.is_empty());
    if let Some(ref dst) = dst_opt {
        assert!(dst.len() >= NW);
    }

    let mut dirty = 0u64;

    // Accumulate base row `c`.
    let (wc, mc) = code.row_words_u16(c);
    for (&w_u16, &mask) in wc.iter().zip(mc.iter()) {
        let w = w_u16 as usize;
        if w < nw {
            unsafe {
                *work.get_unchecked_mut(w) ^= mask;
            }
            dirty |= 1u64 << w;
        }
    }

    // Accumulate all pivot rows in `combo`.
    for (cw, &word_bits) in combo.iter().enumerate() {
        let mut bits = word_bits;
        let base = cw << 6;
        while bits != 0 {
            let pj = base + (bits.trailing_zeros() as usize);
            bits &= bits - 1;
            let rj = piv_row_id[pj] as usize;
            let (wr, mr) = code.row_words_u16(rj);
            for (&w_u16, &mask) in wr.iter().zip(mr.iter()) {
                let w = w_u16 as usize;
                if w < nw {
                    unsafe {
                        *work.get_unchecked_mut(w) ^= mask;
                    }
                    dirty |= 1u64 << w;
                }
            }
        }
    }

    // Mask dirty words by `cur_free` and track which words remain nonzero.
    // Note: any dirty word that masks to 0 is written back as 0 immediately, keeping `work` clean!
    let mut nz_mask = 0u64;
    let mut d = dirty;
    while d != 0 {
        let w = d.trailing_zeros() as usize;
        d &= d - 1;
        let v = unsafe { *work.get_unchecked(w) & *cur_free.get_unchecked(w) };
        unsafe {
            *work.get_unchecked_mut(w) = v;
        }
        if v != 0 {
            nz_mask |= 1u64 << w;
        }
    }

    if nz_mask == 0 {
        // Every dirty slot was already cleared to 0 above.
        return false;
    }

    if let Some(dst) = dst_opt {
        debug_assert!(dst.len() >= NW);
        dst[..NW].fill(0);
        let mut z = nz_mask;
        while z != 0 {
            let w = z.trailing_zeros() as usize;
            z &= z - 1;
            unsafe {
                *dst.get_unchecked_mut(w) = *work.get_unchecked(w);
                *work.get_unchecked_mut(w) = 0;
            }
        }
    } else {
        let mut z = nz_mask;
        while z != 0 {
            let w = z.trailing_zeros() as usize;
            z &= z - 1;
            unsafe {
                *work.get_unchecked_mut(w) = 0;
            }
        }
    }
    true
}

/// Scalar reference for `D4` reduced-cost byte extraction:
/// `out[q] = DEAD_RC` if `!alive(q)`, else `4u8.saturating_sub((b2<<2)|(b1<<1)|b0)`.
#[inline]
pub fn extract_rc4_bytes_d4_scalar(
    n: usize,
    free: &[u64],
    u_alive: Option<&[u64]>,
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    out: &mut [u8],
) {
    let nw = (n + 63) >> 6;
    for w in 0..nw {
        let alive_w = match u_alive {
            Some(ua) => free[w] & ua[w],
            None => free[w],
        };
        let base = w << 6;
        let lim = (n - base).min(64);
        if alive_w == 0 {
            out[base..base + lim].fill(DEAD_RC);
            continue;
        }
        let w0 = b0[w];
        let w1 = b1[w];
        let w2 = b2[w];
        for bit in 0..lim {
            let q = base + bit;
            if ((alive_w >> bit) & 1) == 0 {
                out[q] = DEAD_RC;
            } else {
                let l4 = (((w2 >> bit) & 1) << 2)
                    | (((w1 >> bit) & 1) << 1)
                    | ((w0 >> bit) & 1);
                out[q] = 4u8.saturating_sub(l4 as u8);
            }
        }
    }
}

/// Scalar reference for `D2` reduced-cost byte extraction (thermometer-coded `ge1`, `ge2`):
/// `out[q] = DEAD_RC` if `!alive(q)`, else `4u8.saturating_sub(2 * (ge1 + ge2))`.
#[inline]
pub fn extract_rc4_bytes_d2_scalar(
    n: usize,
    free: &[u64],
    u_alive: Option<&[u64]>,
    ge1: &[u64],
    ge2: &[u64],
    out: &mut [u8],
) {
    let nw = (n + 63) >> 6;
    for w in 0..nw {
        let alive_w = match u_alive {
            Some(ua) => free[w] & ua[w],
            None => free[w],
        };
        let base = w << 6;
        let lim = (n - base).min(64);
        if alive_w == 0 {
            out[base..base + lim].fill(DEAD_RC);
            continue;
        }
        let g1 = ge1[w];
        let g2 = ge2[w];
        for bit in 0..lim {
            let q = base + bit;
            if ((alive_w >> bit) & 1) == 0 {
                out[q] = DEAD_RC;
            } else {
                let l2 = ((g1 >> bit) & 1) + ((g2 >> bit) & 1);
                out[q] = 4u8.saturating_sub((l2 * 2) as u8);
            }
        }
    }
}

/// Word-parallel `D4` reduced-cost byte extraction (`W31-G6RC-SIMD`).
/// - Native `x86_64-v4` (`AVX-512BW`): 64 sites/word in 5 instructions!
/// - Portable `x86_64-v3` (`AVX2`): 32 sites/half-word via pure AVX2 `vpshufb` bit-to-byte expansion!
/// - Scalar fallback: exact bit-for-bit parity.
#[inline]
pub fn extract_rc4_bytes_d4(
    n: usize,
    free: &[u64],
    u_alive: Option<&[u64]>,
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    out: &mut [u8],
    isa: IsaLevel,
) {
    let nw = n.div_ceil(64);
    assert!(
        out.len() >= n
            && free.len() >= nw
            && b0.len() >= nw
            && b1.len() >= nw
            && b2.len() >= nw
    );
    if let Some(ua) = u_alive {
        assert!(ua.len() >= nw);
    }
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
            // SAFETY: compile-time native `v4` (`avx512bw`) guaranteed.
            unsafe { extract_rc4_bytes_d4_v4(n, free, u_alive, b0, b1, b2, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if isa >= IsaLevel::Avx2 && crate::simd::detect_isa_level() >= IsaLevel::Avx2 {
            // SAFETY: `detect_isa_level() >= Avx2` checked `avx2`.
            unsafe { extract_rc4_bytes_d4_avx2(n, free, u_alive, b0, b1, b2, out) };
            return;
        }
    }
    extract_rc4_bytes_d4_scalar(n, free, u_alive, b0, b1, b2, out);
}

/// Word-parallel `D2` reduced-cost byte extraction (`W31-G6RC-SIMD`).
#[inline]
pub fn extract_rc4_bytes_d2(
    n: usize,
    free: &[u64],
    u_alive: Option<&[u64]>,
    ge1: &[u64],
    ge2: &[u64],
    out: &mut [u8],
    isa: IsaLevel,
) {
    let nw = n.div_ceil(64);
    assert!(out.len() >= n && free.len() >= nw && ge1.len() >= nw && ge2.len() >= nw);
    if let Some(ua) = u_alive {
        assert!(ua.len() >= nw);
    }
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
            // SAFETY: compile-time native `v4` (`avx512bw`) guaranteed.
            unsafe { extract_rc4_bytes_d2_v4(n, free, u_alive, ge1, ge2, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if isa >= IsaLevel::Avx2 && crate::simd::detect_isa_level() >= IsaLevel::Avx2 {
            // SAFETY: `detect_isa_level() >= Avx2` checked `avx2`.
            unsafe { extract_rc4_bytes_d2_avx2(n, free, u_alive, ge1, ge2, out) };
            return;
        }
    }
    extract_rc4_bytes_d2_scalar(n, free, u_alive, ge1, ge2, out);
}

/// Portable `x86_64-v3` pure-AVX2 32-bit mask -> 32-byte `0xFF/0x00` vector expander.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn expand_mask32_avx2(
    mask32: u32,
    shuf: std::arch::x86_64::__m256i,
    bit_mask: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_set1_epi32, _mm256_shuffle_epi8,
    };
    let v = _mm256_set1_epi32(mask32 as i32);
    let b = _mm256_shuffle_epi8(v, shuf);
    _mm256_cmpeq_epi8(_mm256_and_si256(b, bit_mask), bit_mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn compute_half_d4_avx2(
    al32: u32,
    m0: u32,
    m1: u32,
    m2: u32,
    shuf: std::arch::x86_64::__m256i,
    bit_mask: std::arch::x86_64::__m256i,
    fours: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{_mm256_add_epi8, _mm256_andnot_si256, _mm256_or_si256};
    // `0xFF == -1i8`, so adding `m0_ff` subtracts 1, adding `2*m1_ff` subtracts 2!
    let b0_ff = expand_mask32_avx2(m0, shuf, bit_mask);
    let b1_ff = expand_mask32_avx2(m1, shuf, bit_mask);
    let b2_ff = expand_mask32_avx2(m2, shuf, bit_mask);
    let dead_ff = expand_mask32_avx2(!al32, shuf, bit_mask);
    let mut v = _mm256_add_epi8(fours, b0_ff);
    v = _mm256_add_epi8(v, _mm256_add_epi8(b1_ff, b1_ff));
    v = _mm256_andnot_si256(b2_ff, v);
    _mm256_or_si256(v, dead_ff)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn compute_half_d2_avx2(
    al32: u32,
    m1: u32,
    m2: u32,
    shuf: std::arch::x86_64::__m256i,
    bit_mask: std::arch::x86_64::__m256i,
    fours: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{_mm256_add_epi8, _mm256_or_si256};
    let g1_ff = expand_mask32_avx2(m1, shuf, bit_mask);
    let g2_ff = expand_mask32_avx2(m2, shuf, bit_mask);
    let dead_ff = expand_mask32_avx2(!al32, shuf, bit_mask);
    let mut v = _mm256_add_epi8(fours, _mm256_add_epi8(g1_ff, g1_ff));
    v = _mm256_add_epi8(v, _mm256_add_epi8(g2_ff, g2_ff));
    _mm256_or_si256(v, dead_ff)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn extract_rc4_bytes_d4_avx2(
    n: usize,
    free: &[u64],
    u_alive: Option<&[u64]>,
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    out: &mut [u8],
) {
    use std::arch::x86_64::{_mm256_set1_epi8, _mm256_setr_epi8, _mm256_storeu_si256};
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, //
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, //
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );
    let fours = _mm256_set1_epi8(4);
    let all_dead = _mm256_set1_epi8(-1);

    let nw = (n + 63) >> 6;
    for w in 0..nw {
        let alive_w = match u_alive {
            Some(ua) => *free.get_unchecked(w) & *ua.get_unchecked(w),
            None => *free.get_unchecked(w),
        };
        let base = w << 6;
        let lim = (n - base).min(64);
        if alive_w == 0 {
            if lim == 64 {
                _mm256_storeu_si256(out.as_mut_ptr().add(base).cast(), all_dead);
                _mm256_storeu_si256(out.as_mut_ptr().add(base + 32).cast(), all_dead);
            } else {
                out[base..base + lim].fill(DEAD_RC);
            }
            continue;
        }
        let w0 = *b0.get_unchecked(w);
        let w1 = *b1.get_unchecked(w);
        let w2 = *b2.get_unchecked(w);

        let lo = compute_half_d4_avx2(
            alive_w as u32,
            w0 as u32,
            w1 as u32,
            w2 as u32,
            shuf,
            bit_mask,
            fours,
        );
        if lim == 64 {
            let hi = compute_half_d4_avx2(
                (alive_w >> 32) as u32,
                (w0 >> 32) as u32,
                (w1 >> 32) as u32,
                (w2 >> 32) as u32,
                shuf,
                bit_mask,
                fours,
            );
            _mm256_storeu_si256(out.as_mut_ptr().add(base).cast(), lo);
            _mm256_storeu_si256(out.as_mut_ptr().add(base + 32).cast(), hi);
        } else {
            let mut tmp = [DEAD_RC; 64];
            _mm256_storeu_si256(tmp.as_mut_ptr().cast(), lo);
            if lim > 32 {
                let hi = compute_half_d4_avx2(
                    (alive_w >> 32) as u32,
                    (w0 >> 32) as u32,
                    (w1 >> 32) as u32,
                    (w2 >> 32) as u32,
                    shuf,
                    bit_mask,
                    fours,
                );
                _mm256_storeu_si256(tmp.as_mut_ptr().add(32).cast(), hi);
            }
            out[base..base + lim].copy_from_slice(&tmp[..lim]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn extract_rc4_bytes_d2_avx2(
    n: usize,
    free: &[u64],
    u_alive: Option<&[u64]>,
    ge1: &[u64],
    ge2: &[u64],
    out: &mut [u8],
) {
    use std::arch::x86_64::{_mm256_set1_epi8, _mm256_setr_epi8, _mm256_storeu_si256};
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, //
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, //
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );
    let fours = _mm256_set1_epi8(4);
    let all_dead = _mm256_set1_epi8(-1);

    let nw = (n + 63) >> 6;
    for w in 0..nw {
        let alive_w = match u_alive {
            Some(ua) => *free.get_unchecked(w) & *ua.get_unchecked(w),
            None => *free.get_unchecked(w),
        };
        let base = w << 6;
        let lim = (n - base).min(64);
        if alive_w == 0 {
            if lim == 64 {
                _mm256_storeu_si256(out.as_mut_ptr().add(base).cast(), all_dead);
                _mm256_storeu_si256(out.as_mut_ptr().add(base + 32).cast(), all_dead);
            } else {
                out[base..base + lim].fill(DEAD_RC);
            }
            continue;
        }
        let g1 = *ge1.get_unchecked(w);
        let g2 = *ge2.get_unchecked(w);

        let lo = compute_half_d2_avx2(
            alive_w as u32,
            g1 as u32,
            g2 as u32,
            shuf,
            bit_mask,
            fours,
        );
        if lim == 64 {
            let hi = compute_half_d2_avx2(
                (alive_w >> 32) as u32,
                (g1 >> 32) as u32,
                (g2 >> 32) as u32,
                shuf,
                bit_mask,
                fours,
            );
            _mm256_storeu_si256(out.as_mut_ptr().add(base).cast(), lo);
            _mm256_storeu_si256(out.as_mut_ptr().add(base + 32).cast(), hi);
        } else {
            let mut tmp = [DEAD_RC; 64];
            _mm256_storeu_si256(tmp.as_mut_ptr().cast(), lo);
            if lim > 32 {
                let hi = compute_half_d2_avx2(
                    (alive_w >> 32) as u32,
                    (g1 >> 32) as u32,
                    (g2 >> 32) as u32,
                    shuf,
                    bit_mask,
                    fours,
                );
                _mm256_storeu_si256(tmp.as_mut_ptr().add(32).cast(), hi);
            }
            out[base..base + lim].copy_from_slice(&tmp[..lim]);
        }
    }
}

/// Native `x86_64-v4` (`AVX-512BW`) 64-site-per-word `D4` reduced-cost expansion (5 instructions/word!).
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
unsafe fn extract_rc4_bytes_d4_v4(
    n: usize,
    free: &[u64],
    u_alive: Option<&[u64]>,
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    out: &mut [u8],
) {
    use std::arch::x86_64::{
        _mm512_mask_mov_epi8, _mm512_mask_sub_epi8, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_storeu_si512,
    };
    let fours = _mm512_set1_epi8(4);
    let ones = _mm512_set1_epi8(1);
    let twos = _mm512_set1_epi8(2);
    let zeros = _mm512_setzero_si512();
    let dead = _mm512_set1_epi8(-1);

    let nw = (n + 63) >> 6;
    for w in 0..nw {
        let alive_w = match u_alive {
            Some(ua) => *free.get_unchecked(w) & *ua.get_unchecked(w),
            None => *free.get_unchecked(w),
        };
        let base = w << 6;
        let lim = (n - base).min(64);
        let v = if alive_w == 0 {
            dead
        } else {
            let w0 = *b0.get_unchecked(w);
            let w1 = *b1.get_unchecked(w);
            let w2 = *b2.get_unchecked(w);
            let mut r = _mm512_mask_sub_epi8(fours, w0, fours, ones);
            r = _mm512_mask_sub_epi8(r, w1, r, twos);
            r = _mm512_mask_mov_epi8(r, w2, zeros);
            _mm512_mask_mov_epi8(r, !alive_w, dead)
        };
        if lim == 64 {
            _mm512_storeu_si512(out.as_mut_ptr().add(base).cast(), v);
        } else {
            let mut tmp = [DEAD_RC; 64];
            _mm512_storeu_si512(tmp.as_mut_ptr().cast(), v);
            out[base..base + lim].copy_from_slice(&tmp[..lim]);
        }
    }
}

/// Native `x86_64-v4` (`AVX-512BW`) 64-site-per-word `D2` reduced-cost expansion (3 instructions/word!).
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
unsafe fn extract_rc4_bytes_d2_v4(
    n: usize,
    free: &[u64],
    u_alive: Option<&[u64]>,
    ge1: &[u64],
    ge2: &[u64],
    out: &mut [u8],
) {
    use std::arch::x86_64::{
        _mm512_mask_mov_epi8, _mm512_mask_sub_epi8, _mm512_set1_epi8, _mm512_storeu_si512,
    };
    let fours = _mm512_set1_epi8(4);
    let twos = _mm512_set1_epi8(2);
    let dead = _mm512_set1_epi8(-1);

    let nw = (n + 63) >> 6;
    for w in 0..nw {
        let alive_w = match u_alive {
            Some(ua) => *free.get_unchecked(w) & *ua.get_unchecked(w),
            None => *free.get_unchecked(w),
        };
        let base = w << 6;
        let lim = (n - base).min(64);
        let v = if alive_w == 0 {
            dead
        } else {
            let g1 = *ge1.get_unchecked(w);
            let g2 = *ge2.get_unchecked(w);
            let mut r = _mm512_mask_sub_epi8(fours, g1, fours, twos);
            r = _mm512_mask_sub_epi8(r, g2, r, twos);
            _mm512_mask_mov_epi8(r, !alive_w, dead)
        };
        if lim == 64 {
            _mm512_storeu_si512(out.as_mut_ptr().add(base).cast(), v);
        } else {
            let mut tmp = [DEAD_RC; 64];
            _mm512_storeu_si512(tmp.as_mut_ptr().cast(), v);
            out[base..base + lim].copy_from_slice(&tmp[..lim]);
        }
    }
}

/// Fast `u16`-indexed check `(min1, arg1, min2)` helper for `w30_g6rc` / `W31-RC-4C`.
#[inline(always)]
pub fn compute_check_mins_fast(code: &CsrCode, rc4: &[u8], c: usize) -> (u8, u32, u8) {
    let mut m1 = DEAD_RC;
    let mut a1 = u32::MAX;
    let mut m2 = DEAD_RC;
    if code.has_u16_hr {
        for &q_u16 in code.hr_u16(c) {
            let r = rc4[q_u16 as usize];
            if r < m2 {
                if r < m1 {
                    m2 = m1;
                    m1 = r;
                    a1 = q_u16 as u32;
                } else {
                    m2 = r;
                }
            }
        }
    } else {
        for &q_u32 in code.hr(c) {
            let r = rc4[q_u32 as usize];
            if r < m2 {
                if r < m1 {
                    m2 = m1;
                    m1 = r;
                    a1 = q_u32;
                } else {
                    m2 = r;
                }
            }
        }
    }
    (m1, a1, m2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::detect_isa_level;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    fn mk_random_code(n: usize, m: usize, wt: usize, seed: &mut u64) -> CsrCode {
        let mut checks = Vec::with_capacity(m);
        for _ in 0..m {
            let mut sup = Vec::with_capacity(wt);
            while sup.len() < wt {
                let q = (lcg(seed) as usize) % n;
                if !sup.contains(&q) {
                    sup.push(q);
                }
            }
            sup.sort_unstable();
            checks.push(BitVec::from_support(n, &sup).unwrap());
        }
        let prob = SectorProblem {
            label: format!("sparse_test_{n}_{m}"),
            sector: Sector::Z,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn sparse_rw_fill_row2_and_dirty_xor_matches_dense() {
        let mut seed = 0x5731_4B32_0000_0001u64;
        for &(nw_cfg, n, m) in &[
            (8usize, 500usize, 80usize),
            (12, 740, 96),
            (16, 994, 120),
            (24, 1500, 140),
            (32, 2016, 160),
            (48, 2880, 180),
        ] {
            let code = mk_random_code(n, m, 8, &mut seed);
            assert!(!code.row_chunk_word_u16.is_empty());
            let nw = code.n_words;
            assert!(nw <= nw_cfg);

            let fm: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let mut dense_buf = vec![0u64; nw];
            let mut sparse_buf = vec![0u64; nw];

            // Test fill_row_sparse_masked, xor_row_sparse_masked, and fill_row2_masked
            for _ in 0..32 {
                let r1 = (lcg(&mut seed) as usize) % m;
                let r2 = (lcg(&mut seed) as usize) % m;

                // Reference via hr()
                dense_buf.fill(0);
                for &q in code.hr(r1) {
                    let qi = q as usize;
                    dense_buf[qi >> 6] |= (1u64 << (qi & 63)) & fm[qi >> 6];
                }
                fill_row_sparse_masked(&code, r1, &fm, &mut sparse_buf);
                assert_eq!(sparse_buf, dense_buf, "fill_row_sparse mismatch n={n}");

                // XOR r2
                for &q in code.hr(r2) {
                    let qi = q as usize;
                    dense_buf[qi >> 6] ^= (1u64 << (qi & 63)) & fm[qi >> 6];
                }
                xor_row_sparse_masked(&code, r2, &fm, &mut sparse_buf);
                assert_eq!(sparse_buf, dense_buf, "xor_row_sparse mismatch n={n}");

                // Fused fill_row2_masked
                fill_row2_masked(&code, r1, r2, &fm, &mut sparse_buf);
                assert_eq!(sparse_buf, dense_buf, "fill_row2_masked mismatch n={n}");

                // Duplicate-row cancellation (`r1 ^ r1 == 0`)
                fill_row2_masked(&code, r1, r1, &fm, &mut sparse_buf);
                assert!(
                    sparse_buf.iter().all(|&x| x == 0),
                    "self-cancellation failed n={n}"
                );
            }
        }
    }

    #[test]
    fn emit_combo_sparse_dirty_matches_reference_and_keeps_work_clean() {
        let mut seed = 0x5731_4B32_D147_9001u64;

        fn test_nw<const NW: usize>(n: usize, m: usize, seed: &mut u64) {
            let code = mk_random_code(n, m, 8, seed);
            let nw = code.n_words;
            let mut piv_row_id = [0u16; 256];
            for p in &mut piv_row_id {
                *p = (lcg(seed) as usize % m) as u16;
            }
            let mut work = [0u64; NW];

            for trial in 0..64 {
                let mut cur_free = [0u64; NW];
                for w in 0..nw {
                    cur_free[w] = lcg(seed);
                }
                let c = (lcg(seed) as usize) % m;
                let mut combo = [0u64; 4];
                let k = (lcg(seed) as usize) % 7; // 0..=6 pivot rows
                for _ in 0..k {
                    let pj = (lcg(seed) as usize) % 256;
                    combo[pj >> 6] |= 1u64 << (pj & 63);
                }
                // Force exact self-cancellation on trial 0
                if trial == 0 {
                    combo = [1u64, 0, 0, 0];
                    piv_row_id[0] = c as u16;
                }

                // Reference
                let mut expected = [0u64; NW];
                for &q in code.hr(c) {
                    let qi = q as usize;
                    expected[qi >> 6] ^= 1u64 << (qi & 63);
                }
                for cw in 0..4 {
                    let mut bits = combo[cw];
                    while bits != 0 {
                        let pj = (cw << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        for &q in code.hr(piv_row_id[pj] as usize) {
                            let qi = q as usize;
                            expected[qi >> 6] ^= 1u64 << (qi & 63);
                        }
                    }
                }
                for w in 0..nw {
                    expected[w] &= cur_free[w];
                }
                let exp_nz = expected.iter().any(|&x| x != 0);

                // Pre-fill dst with garbage to prove stale words are cleared!
                let mut dst = [0xDEAD_BEEF_CAFE_BABEu64; NW];
                let got_nz = emit_combo_sparse_dirty::<NW>(
                    &code,
                    &piv_row_id,
                    c,
                    combo,
                    &cur_free,
                    nw,
                    &mut work,
                    Some(&mut dst),
                );
                assert_eq!(got_nz, exp_nz, "nz mismatch NW={NW} trial={trial}");
                if exp_nz {
                    assert_eq!(dst, expected, "dst mismatch NW={NW} trial={trial}");
                }
                assert!(
                    work.iter().all(|&x| x == 0),
                    "work not clean after emit NW={NW} trial={trial}"
                );

                // Also test `dst_opt = None` (check-only) path
                let got_nz_only = emit_combo_sparse_dirty::<NW>(
                    &code,
                    &piv_row_id,
                    c,
                    combo,
                    &cur_free,
                    nw,
                    &mut work,
                    None,
                );
                assert_eq!(got_nz_only, exp_nz);
                assert!(work.iter().all(|&x| x == 0), "work not clean after None path");
            }
        }

        test_nw::<16>(994, 100, &mut seed);
        test_nw::<24>(1500, 120, &mut seed);
        test_nw::<32>(2016, 140, &mut seed);
        test_nw::<40>(2500, 140, &mut seed);
        test_nw::<48>(2880, 160, &mut seed);
    }

    #[test]
    fn extract_rc4_bytes_d4_and_d2_exact_parity_all_lengths() {
        let isa = detect_isa_level();
        let mut seed = 0x6736_7263_5349_4D44u64;

        for &n in &[
            0usize, 1, 7, 15, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 255, 513, 994, 2016,
        ] {
            let nw = (n + 63) >> 6;
            let free: Vec<u64> = (0..nw).map(|i| if i % 5 == 3 { 0 } else { lcg(&mut seed) }).collect();
            let ua: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let b0: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let b1: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let b2: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();

            for use_ua in [false, true] {
                let u_opt = if use_ua { Some(ua.as_slice()) } else { None };
                let mut ref_d4 = vec![0xAAu8; n];
                let mut got_d4 = vec![0xAAu8; n];
                extract_rc4_bytes_d4_scalar(n, &free, u_opt, &b0, &b1, &b2, &mut ref_d4);
                extract_rc4_bytes_d4(n, &free, u_opt, &b0, &b1, &b2, &mut got_d4, isa);
                assert_eq!(got_d4, ref_d4, "D4 rc4 mismatch n={n} ua={use_ua}");

                let mut ref_d2 = vec![0xBBu8; n];
                let mut got_d2 = vec![0xBBu8; n];
                extract_rc4_bytes_d2_scalar(n, &free, u_opt, &b0, &b1, &mut ref_d2);
                extract_rc4_bytes_d2(n, &free, u_opt, &b0, &b1, &mut got_d2, isa);
                assert_eq!(got_d2, ref_d2, "D2 rc4 mismatch n={n} ua={use_ua}");
            }
        }
    }
}
