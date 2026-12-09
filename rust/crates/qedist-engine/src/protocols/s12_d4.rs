//! Protocol `S12-D4` (`W7-B1` + `W8-B1` Turbo + `W8-C1` AVX-512 SIMD):
//! Pure-Bitboard 3-Plane Quarter-Integer (`SCALE = 4`) `K=5`-Hop Augmenting-Chain
//! Parity-Cut Dual + 4-Popcount `Top-b` + 2-Op Bitboard `RC-0`.
//!
//! Strictly implements:
//! - `docs/proposals/search_protocols.md §23–§24` (`Cond D4-1..8`)
//! - `docs/proposals/hardware_architecture_w8.md §2` (`Cond W8-HW-1`, `Cond W8-HW-1b`, `Cond W8-HW-3b`)
//! - `verify/soundness_audit.md §10–§11`
//!
//! Wave 8 (`W8-B1` + `W8-C1`) upgrades (`~3.5x–6x` faster `S12-D4`):
//! 1. 2-phase branchless AVX-512 `vpopcntq` `dense_col_at_most_one` (`~6` cycles vs `~50` cycles).
//! 2. Fused single-pass `vc(q0)` BFS entry (`bfs_head == 0` 1-hop fast path, zero `nb*` copy).
//! 3. Pure const `0..DW` loops via `as_arr::<DW>(&state.free_mask)` (zero `if w < nw` branches).
//! 4. Unified `for deg in state.minavail..=code.max_row` -> `ov_cnt`-bucketed check order
//!    (`b1..b4`, cap 256 each) with FRESH `ov_m` recompute (`Cond D4-7a`), monotonic `dead_tight`
//!    (`Cond D4-7b`), `max_passes = if target_d4 == total_d4 { 1 } else { 2 }`, and `#140`
//!    `alive_count` early-abort — 100% identical across dense `DW=4..40` & sparse (`Cond D4-8`)!
//! 5. Dirty-cleared `visited` (`((visited[uw] | forbid[uw]) & ubit) == 0`, `Cond W8-HW-1b`),
//!    stack `ov_sites: [u16; 12]`, branchless `sparse_d4_set_level`, and AVX-512-only `DW=40`.

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::p0;
use crate::protocols::{PruneDecision, PruneReason};
use crate::simd::IsaLevel;
use crate::state::SearchState;

const MAX_BFS_NODES: usize = 8;
const MAX_HOPS_CAP: usize = 5;
const BUCKET_CAP: usize = 256;

#[inline(always)]
unsafe fn as_arr<const W: usize>(s: &[u64]) -> &[u64; W] {
    &*(s.as_ptr() as *const [u64; W])
}

/// Compute exact top-`k` sum of quarter-integer loads given exact counts `(n4, n3, n2, n1)`.
#[inline(always)]
fn top_k_sum_d4(k: i64, n4: i64, n3: i64, n2: i64, n1: i64) -> i64 {
    if k <= 0 {
        return 0;
    }
    let t4 = k.min(n4);
    let r3 = k - t4;
    let t3 = r3.min(n3);
    let r2 = r3 - t3;
    let t2 = r2.min(n2);
    let r1 = r2 - t2;
    let t1 = r1.min(n1);
    4 * t4 + 3 * t3 + 2 * t2 + t1
}

/// 4-op bitboard quarter-integer increment `L += 1` for sites in `a` (`Cond D4-1`).
/// Precondition: `a ⊆ free_mask` AND `a & b2 == 0` strictly!
#[inline(always)]
fn d4_add_word(b0: &mut u64, b1: &mut u64, b2: &mut u64, a: u64) {
    debug_assert_eq!(a & *b2, 0);
    let c0 = *b0 & a;
    *b0 ^= a;
    *b2 |= *b1 & c0;
    *b1 ^= c0;
}

/// Wave 29 Stage-2 (`Astra Max #113`): zero-copy in-place chain commit step on `(tb0, tb1, tb2)`.
/// Collision check precedes all writes so a failing step leaves `tb0/tb1/tb2` untouched.
#[inline(always)]
fn d4_dense_chain_step<const DW: usize>(
    row: &[u64; DW],
    fm: &[u64; DW],
    piv: u32,
    npiv: u32,
    tb0: &mut [u64; DW],
    tb1: &mut [u64; DW],
    tb2: &mut [u64; DW],
) -> bool {
    let pw = (piv as usize) >> 6;
    let pbit = 1u64 << (piv & 63);
    let (nw, nbit) = if npiv == u32::MAX {
        (usize::MAX, 0u64)
    } else {
        ((npiv as usize) >> 6, 1u64 << (npiv & 63))
    };

    let mut hit = 0u64;
    for w in 0..DW {
        let mut bits = row[w];
        if w == pw {
            bits &= !pbit;
        }
        if w == nw {
            bits &= !nbit;
        }
        hit |= bits & tb2[w];
    }
    if hit != 0 {
        return false;
    }

    for w in 0..DW {
        let mut bits = row[w];
        if w == pw {
            bits &= !pbit;
        }
        if w == nw {
            bits &= !nbit;
        }
        let a = bits & fm[w];
        d4_add_word(&mut tb0[w], &mut tb1[w], &mut tb2[w], a);
    }
    true
}

/// Wave LP-4 (`+lpd4zmm`, `handoff_lp4 §2.3`): zero-STLF 2-ZMM AVX-512F helpers for `DW in {12, 16}`
/// (baseline AVX-512F + AVX2 ONLY: 0 `avx512vl/bw/dq`, 0 `kmov*`, 0 `_mm512_mask*`, 0 closures).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn d4_zmm_decode_ids(
    hr: &[u16],
) -> (core::arch::x86_64::__m512i, core::arch::x86_64::__m512i) {
    use core::arch::x86_64::{__m128i, _mm512_cvtepu16_epi64, _mm512_srli_epi64, _mm_loadu_si128};
    let v16 = _mm_loadu_si128(hr.as_ptr().cast::<__m128i>());
    let ids = _mm512_cvtepu16_epi64(v16);
    (ids, _mm512_srli_epi64::<6>(ids))
}

/// Wave BB-14 (`+bbd4zmm`): `0`-`kmov*` unified `DW in {12, 16, 24, 32, 40, 48}` AVX-512F + AVX2
/// `S12-D4` kernel module (`0.000%` drift, bounds-safe for all `q >= 64 * W` incl. `u16::MAX`).
#[cfg(target_arch = "x86_64")]
mod d4z {
    #![allow(unsafe_op_in_unsafe_fn)]

    use core::arch::x86_64::*;

    pub(super) struct Words([__m512i; 6]);

    #[derive(Clone, Copy)]
    pub(super) enum Omit<'a, const W: usize> {
        None,
        Pivots(u32, u32),
        Words(&'a [u64; W]),
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn load<const W: usize>(a: &[u64; W], w: usize) -> __m512i {
        let p = a.as_ptr().add(w);
        if W == 12 && w == 8 {
            _mm512_zextsi256_si512(_mm256_loadu_si256(p.cast()))
        } else {
            _mm512_loadu_si512(p.cast())
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn store<const W: usize>(a: &mut [u64; W], w: usize, v: __m512i) {
        let p = a.as_mut_ptr().add(w);
        if W == 12 && w == 8 {
            _mm256_storeu_si256(p.cast(), _mm512_castsi512_si256(v));
        } else {
            _mm512_storeu_si512(p.cast(), v);
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn pack<const W: usize>(a: &[u64; W]) -> Words {
        debug_assert!(matches!(W, 12 | 16 | 24 | 32 | 40 | 48));
        let mut t = Words([_mm512_setzero_si512(); 6]);
        for w in (0..W).step_by(8) {
            t.0[w / 8] = load(a, w);
        }
        t
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn join(lo: __m256i, hi: __m256i) -> __m512i {
        _mm512_inserti64x4::<1>(_mm512_zextsi256_si512(lo), hi)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn greater(w: __m512i, limit: i64) -> __m512i {
        let k = _mm256_set1_epi64x(limit);
        join(
            _mm256_cmpgt_epi64(_mm512_castsi512_si256(w), k),
            _mm256_cmpgt_epi64(_mm512_extracti64x4_epi64::<1>(w), k),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn hits8<const W: usize>(ids: __m512i, w: __m512i, t: &Words) -> u16 {
        let mut v = _mm512_permutex2var_epi64(t.0[0], w, t.0[1]);

        if W > 16 {
            let mid = if W == 24 {
                _mm512_permutexvar_epi64(w, t.0[2])
            } else {
                _mm512_permutex2var_epi64(t.0[2], w, t.0[3])
            };
            v = _mm512_ternarylogic_epi64::<0xCA>(greater(w, 15), mid, v);
        }

        if W > 32 {
            let high = if W == 40 {
                _mm512_permutexvar_epi64(w, t.0[4])
            } else {
                _mm512_permutex2var_epi64(t.0[4], w, t.0[5])
            };
            v = _mm512_ternarylogic_epi64::<0xCA>(greater(w, 31), high, v);
        }

        v = _mm512_andnot_si512(greater(w, W as i64 - 1), v);
        let sign = _mm512_slli_epi64::<63>(_mm512_rorv_epi64(v, ids));
        let lo = _mm256_movemask_pd(_mm256_castsi256_pd(_mm512_castsi512_si256(sign)));
        let hi = _mm256_movemask_pd(_mm256_castsi256_pd(_mm512_extracti64x4_epi64::<1>(sign)));
        (lo as u16) | ((hi as u16) << 4)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn hits<const W: usize>(
        hr: &[u16],
        decoded: (__m512i, __m512i),
        t: &Words,
    ) -> u16 {
        debug_assert!(matches!(hr.len(), 8 | 10));
        let mut m = hits8::<W>(decoded.0, decoded.1, t);
        if hr.len() == 10 {
            let pair = core::ptr::read_unaligned(hr.as_ptr().add(8).cast::<i32>());
            let ids = _mm512_cvtepu16_epi64(_mm_cvtsi32_si128(pair));
            let tail = hits8::<W>(ids, _mm512_srli_epi64::<6>(ids), t);
            m |= (tail & 3) << 8;
        }
        m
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
    pub(super) unsafe fn hits_v4<const W: usize>(
        hr: &[u16],
        decoded: (__m512i, __m512i),
        t: &Words,
    ) -> u16 {
        crate::protocols::w31_kernel_v4::d4_hits_8_10_v4::<W>(hr, decoded, &t.0)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn pivot(w: usize, q: u32) -> __m512i {
        let lane = _mm256_set1_epi64x(i64::from(q >> 6) - w as i64);
        let lo = _mm256_cmpeq_epi64(lane, _mm256_setr_epi64x(0, 1, 2, 3));
        let hi = _mm256_cmpeq_epi64(lane, _mm256_setr_epi64x(4, 5, 6, 7));
        let bit = _mm512_set1_epi64((1u64 << (q & 63)) as i64);
        _mm512_and_si512(join(lo, hi), bit)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn mark(t: &mut Words, q: u16) {
        let chunk = usize::from(q) / 512;
        t.0[chunk] = _mm512_or_si512(t.0[chunk], pivot(8 * chunk, u32::from(q)));
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn row_chunk<const W: usize>(row: &[u64; W], omit: Omit<'_, W>, w: usize) -> __m512i {
        let r = load(row, w);
        match omit {
            Omit::None => r,
            Omit::Words(ex) => _mm512_andnot_si512(load(ex, w), r),
            Omit::Pivots(p, n) => {
                let ex = _mm512_or_si512(pivot(w, p), pivot(w, n));
                _mm512_andnot_si512(ex, r)
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn d4_add_zmm(
        x: __m512i,
        y: __m512i,
        z: __m512i,
        a: __m512i,
    ) -> (__m512i, __m512i, __m512i) {
        let c = _mm512_and_si512(x, a);
        (
            _mm512_xor_si512(x, a),
            _mm512_xor_si512(y, c),
            _mm512_ternarylogic_epi64::<0xF8>(z, y, c),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn update<const W: usize, const CHECK: bool>(
        row: &[u64; W],
        fm: &[u64; W],
        omit: Omit<'_, W>,
        b0: &mut [u64; W],
        b1: &mut [u64; W],
        b2: &mut [u64; W],
    ) -> bool {
        if CHECK {
            let mut hit = _mm512_setzero_si512();
            for w in (0..W).step_by(8) {
                let r = row_chunk(row, omit, w);
                hit = _mm512_or_si512(hit, _mm512_and_si512(r, load(b2, w)));
            }
            let folded = _mm256_or_si256(
                _mm512_castsi512_si256(hit),
                _mm512_extracti64x4_epi64::<1>(hit),
            );
            if _mm256_testz_si256(folded, folded) == 0 {
                return false;
            }
        }

        for w in (0..W).step_by(8) {
            let a = _mm512_and_si512(row_chunk(row, omit, w), load(fm, w));
            let (x, y, z) = d4_add_zmm(load(b0, w), load(b1, w), load(b2, w), a);
            store(b0, w, x);
            store(b1, w, y);
            store(b2, w, z);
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
    pub(super) unsafe fn update_v4<const W: usize, const CHECK: bool>(
        row: &[u64; W],
        fm: &[u64; W],
        omit: Omit<'_, W>,
        b0: &mut [u64; W],
        b1: &mut [u64; W],
        b2: &mut [u64; W],
    ) -> bool {
        if CHECK {
            let mut hit = _mm512_setzero_si512();
            for w in (0..W).step_by(8) {
                let r = row_chunk(row, omit, w);
                hit = _mm512_or_si512(hit, _mm512_and_si512(r, load(b2, w)));
            }
            if crate::protocols::w31_kernel_v4::zmm_nonzero_v4(hit) {
                return false;
            }
        }
        for w in (0..W).step_by(8) {
            let a = _mm512_and_si512(row_chunk(row, omit, w), load(fm, w));
            let (x, y, z) = d4_add_zmm(load(b0, w), load(b1, w), load(b2, w), a);
            store(b0, w, x);
            store(b1, w, y);
            store(b2, w, z);
        }
        true
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn warm<const W: usize>(
        lg1: &[u64; W],
        lg2: &[u64; W],
        fm: &[u64; W],
        b1: &mut [u64; W],
        b2: &mut [u64; W],
    ) {
        for w in (0..W).step_by(8) {
            let free = load(fm, w);
            let g2 = _mm512_and_si512(load(lg2, w), free);
            let g1 = _mm512_and_si512(load(lg1, w), free);
            store(b1, w, _mm512_andnot_si512(g2, g1));
            store(b2, w, g2);
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn sum(v: __m512i) -> i64 {
        let four = _mm256_add_epi64(
            _mm512_castsi512_si256(v),
            _mm512_extracti64x4_epi64::<1>(v),
        );
        let two = _mm_add_epi64(
            _mm256_castsi256_si128(four),
            _mm256_extracti128_si256::<1>(four),
        );
        _mm_cvtsi128_si64(_mm_add_epi64(two, _mm_srli_si128::<8>(two)))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vpopcntdq,avx2")]
    pub(super) unsafe fn counts<const W: usize>(
        b0: &[u64; W],
        b1: &[u64; W],
        b2: &[u64; W],
    ) -> (i64, i64, i64, i64) {
        let zero = _mm512_setzero_si512();
        let (mut p2, mut p1, mut p0, mut p10) = (zero, zero, zero, zero);
        for w in (0..W).step_by(8) {
            let x = load(b0, w);
            let y = load(b1, w);
            p2 = _mm512_add_epi64(p2, _mm512_popcnt_epi64(load(b2, w)));
            p1 = _mm512_add_epi64(p1, _mm512_popcnt_epi64(y));
            p0 = _mm512_add_epi64(p0, _mm512_popcnt_epi64(x));
            p10 = _mm512_add_epi64(p10, _mm512_popcnt_epi64(_mm512_and_si512(y, x)));
        }
        (sum(p2), sum(p1), sum(p0), sum(p10))
    }
}

/// Wave LP-4 (`+lpd4zmm`) + Wave BB-14 (`+bbd4zmm`): unified `0`-`kmov*` AVX-512F pass driver
/// (`DW in {12, 16, 24, 32, 40, 48}`, `use_fixed_d4 == true`, `0.000%` node drift vs scalar).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn run_s12_d4_zmm_wide_passes<const DW: usize, const V4: bool>(
    code: &CsrCode,
    state: &SearchState,
    fm: &[u64; DW],
    b0: &mut [u64; DW],
    b1: &mut [u64; DW],
    b2: &mut [u64; DW],
    total_d4: &mut i64,
    target_d4: i64,
    eff_cap: usize,
    max_passes: usize,
    max_att: i64,
) -> Option<PruneDecision> {
    macro_rules! d4z_hits_call {
        ($hr:expr, $dec:expr, $t:expr $(,)?) => {{
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512vl",
                target_feature = "avx512bw",
                target_feature = "avx512dq",
                target_feature = "avx512vpopcntdq",
            ))]
            {
                if V4 {
                    d4z::hits_v4::<DW>($hr, $dec, $t)
                } else {
                    d4z::hits::<DW>($hr, $dec, $t)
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
                d4z::hits::<DW>($hr, $dec, $t)
            }
        }};
    }
    macro_rules! d4z_update_call {
        ($chk:literal, $row:expr, $fm:expr, $omit:expr, $b0:expr, $b1:expr, $b2:expr $(,)?) => {{
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512vl",
                target_feature = "avx512bw",
                target_feature = "avx512dq",
                target_feature = "avx512vpopcntdq",
            ))]
            {
                if V4 {
                    d4z::update_v4::<DW, $chk>($row, $fm, $omit, $b0, $b1, $b2)
                } else {
                    d4z::update::<DW, $chk>($row, $fm, $omit, $b0, $b1, $b2)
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
                d4z::update::<DW, $chk>($row, $fm, $omit, $b0, $b1, $b2)
            }
        }};
    }
    debug_assert!(
        matches!(DW, 12 | 16 | 24 | 32 | 40 | 48)
            && code.single_word_checks
            && matches!(code.hr_fixed_slot, 8 | 10)
    );
    let slot10 = code.hr_fixed_slot == 10;
    let max_deg = code.max_row;
    let mut attempts = 0i64;
    let mut dead_tight = [0u64; DW];
    let mut visited = [0u64; DW];
    let mut visited_list = [0u16; 16];
    let mut b1_rows = [0u16; BUCKET_CAP];
    let mut b2_rows = [0u16; BUCKET_CAP];
    let mut b3_rows = [0u16; BUCKET_CAP];
    let mut b4_rows = [0u16; BUCKET_CAP];
    let mut ov_sites = [0u16; 16];

    let mut hot = d4z::pack(b2);
    let mut holds_committed_b2 = true;
    let mut dead = d4z::pack(&dead_tight);

    for pass in 0..max_passes {
        let mut progressed = false;
        let mut b1_len = 0usize;
        let mut b2_len = 0usize;
        let mut b3_len = 0usize;
        let mut b4_len = 0usize;

        // Site 1: Outer unsat-row bucketing with hoisted ZMM boards.
        for deg in state.minavail..=max_deg {
            let mut k = *state.head.get_unchecked(deg);
            while k >= 0 {
                let k_idx = k as usize;
                let row = *state.ids.get_unchecked(k_idx) as usize;
                k = *state.next.get_unchecked(k_idx);
                let hr: &[u16] = if slot10 {
                    code.hr_fixed10(row)
                } else {
                    code.hr_fixed8(row)
                };
                let decoded = d4_zmm_decode_ids(hr);
                if d4z_hits_call!(hr, decoded, &dead) != 0 {
                    continue;
                }
                if !holds_committed_b2 {
                    hot = d4z::pack(b2);
                    holds_committed_b2 = true;
                }
                let ov_cnt = d4z_hits_call!(hr, decoded, &hot).count_ones() as usize;
                if ov_cnt == 0 {
                    let rbits = as_arr::<DW>(code.dense_row(row));
                    d4z_update_call!(false, rbits, fm, d4z::Omit::None, b0, b1, b2);
                    *total_d4 += 1;
                    progressed = true;
                    if *total_d4 > target_d4 {
                        return Some(PruneDecision::Prune(PruneReason::Fractional));
                    }
                    holds_committed_b2 = false;
                } else if ov_cnt == 1 {
                    if b1_len < BUCKET_CAP {
                        b1_rows[b1_len] = row as u16;
                        b1_len += 1;
                    }
                } else if ov_cnt == 2 {
                    if b2_len < BUCKET_CAP {
                        b2_rows[b2_len] = row as u16;
                        b2_len += 1;
                    }
                } else if ov_cnt == 3 {
                    if b3_len < BUCKET_CAP {
                        b3_rows[b3_len] = row as u16;
                        b3_len += 1;
                    }
                } else if ov_cnt <= eff_cap {
                    if b4_len < BUCKET_CAP {
                        b4_rows[b4_len] = row as u16;
                        b4_len += 1;
                    }
                }
            }
        }

        let mut rem_alive = (b1_len + b2_len + b3_len + b4_len) as i64;
        let stop_bound = if pass == 0 { target_d4 - 1 } else { target_d4 };
        let rem_passes_mult = (max_passes - pass) as i64;

        let buckets: [&[u16]; 4] = [
            &b1_rows[..b1_len],
            &b2_rows[..b2_len],
            &b3_rows[..b3_len],
            &b4_rows[..b4_len],
        ];

        'bucket_loop: for b_slice in buckets {
            for &row_u16 in b_slice {
                if attempts >= max_att {
                    break 'bucket_loop;
                }
                let rem_cap = (max_att - attempts).min(rem_alive * rem_passes_mult);
                if *total_d4 + rem_cap < stop_bound {
                    break 'bucket_loop;
                }
                rem_alive -= 1;

                let row = row_u16 as usize;
                // Site 2: Fresh `ov_m` + `ov_sites` using live ZMM boards.
                let hr: &[u16] = if slot10 {
                    code.hr_fixed10(row)
                } else {
                    code.hr_fixed8(row)
                };
                let decoded = d4_zmm_decode_ids(hr);
                if d4z_hits_call!(hr, decoded, &dead) != 0 {
                    continue;
                }
                if !holds_committed_b2 {
                    hot = d4z::pack(b2);
                    holds_committed_b2 = true;
                }
                let mut m = d4z_hits_call!(hr, decoded, &hot);
                let ov_len = m.count_ones() as usize;
                if ov_len == 0 {
                    let rbits = as_arr::<DW>(code.dense_row(row));
                    d4z_update_call!(false, rbits, fm, d4z::Omit::None, b0, b1, b2);
                    *total_d4 += 1;
                    progressed = true;
                    if *total_d4 > target_d4 {
                        return Some(PruneDecision::Prune(PruneReason::Fractional));
                    }
                    holds_committed_b2 = false;
                    continue;
                }
                if ov_len > eff_cap {
                    continue;
                }
                let mut ov_m = [0u64; DW];
                let mut oi_fill = 0usize;
                while m != 0 {
                    let pos = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let q_u16 = *hr.get_unchecked(pos);
                    let s = q_u16 as usize;
                    ov_m[s >> 6] |= 1u64 << (s & 63);
                    if oi_fill < 12 {
                        ov_sites[oi_fill] = q_u16;
                    }
                    oi_fill += 1;
                }

                attempts += 1;
                let mut tb0 = *b0;
                let mut tb1 = *b1;
                let mut tb2 = *b2;
                let mut forbid = ov_m;
                let mut ok = true;
                let mut bfs_failed_no_sink = false;

                'ov: for oi in 0..ov_len {
                    let q0 = ov_sites[oi] as usize;
                    let mut bfs: [(u32, u8, i8, u32); MAX_BFS_NODES] =
                        [(0, 0, -1, 0); MAX_BFS_NODES];
                    bfs[0] = (q0 as u32, 1, -1, 0);
                    let mut bfs_len = 1usize;
                    let mut bfs_head = 0usize;
                    let mut vis_len = 0usize;
                    let mut sink_hit: Option<(usize, u32)> = None;

                    // Site 3: Zero-STLF `packed & 63` BFS (`tb2` stays 100% read-only inside `'bfs`!).
                    hot = d4z::pack(&tb2);
                    holds_committed_b2 = false;
                    'bfs: while bfs_head < bfs_len {
                        let (piv_u32, depth, _, _) = bfs[bfs_head];
                        let piv = piv_u32 as usize;

                        for &packed in code.vc_packed(piv) {
                            let j = (packed >> 6) as usize;
                            if state.unsatisfied(j) {
                                continue;
                            }
                            let piv_pos = (packed & 63) as usize;
                            let jhr: &[u16] = if slot10 {
                                code.hr_fixed10(j)
                            } else {
                                code.hr_fixed8(j)
                            };
                            debug_assert!(piv_pos < jhr.len() && usize::from(jhr[piv_pos]) == piv);
                            let jm = d4z_hits_call!(jhr, d4_zmm_decode_ids(jhr), &hot)
                                & !(1u16 << piv_pos);
                            let res: i32 = if jm == 0 {
                                -1
                            } else if (jm & (jm - 1)) == 0 {
                                *jhr.get_unchecked(jm.trailing_zeros() as usize) as i32
                            } else {
                                -2
                            };
                            if res == -1 {
                                sink_hit = Some((bfs_head, j as u32));
                                break;
                            } else if res >= 0
                                && (depth as usize) < MAX_HOPS_CAP
                                && bfs_len < MAX_BFS_NODES
                            {
                                let u = res as usize;
                                let uw = u >> 6;
                                let ubit = 1u64 << (u & 63);
                                if ((visited[uw] | forbid[uw]) & ubit) == 0 {
                                    visited[uw] |= ubit;
                                    visited_list[vis_len] = u as u16;
                                    vis_len += 1;
                                    bfs[bfs_len] =
                                        (u as u32, depth + 1, bfs_head as i8, j as u32);
                                    bfs_len += 1;
                                }
                            }
                        }

                        if sink_hit.is_some() {
                            break 'bfs;
                        }
                        bfs_head += 1;
                    }

                    for vi in 0..vis_len {
                        let u = visited_list[vi] as usize;
                        visited[u >> 6] &= !(1u64 << (u & 63));
                    }

                    let Some((mut cur, sink_j)) = sink_hit else {
                        ok = false;
                        bfs_failed_no_sink = true;
                        break 'ov;
                    };

                    if cur == 0 {
                        let jbits = as_arr::<DW>(code.dense_row(sink_j as usize));
                        d4z::update::<DW, false>(
                            jbits,
                            fm,
                            d4z::Omit::Pivots(q0 as u32, u32::MAX),
                            &mut tb0,
                            &mut tb1,
                            &mut tb2,
                        );
                        continue;
                    }

                    let mut steps: [(u32, u32, u32); 6] = [(0, u32::MAX, 0); 6];
                    let mut slen = 0usize;
                    steps[slen] = (bfs[cur].0, u32::MAX, sink_j);
                    slen += 1;
                    while bfs[cur].2 >= 0 {
                        let p_idx = bfs[cur].2 as usize;
                        steps[slen] = (bfs[p_idx].0, bfs[cur].0, bfs[cur].3);
                        slen += 1;
                        cur = p_idx;
                    }

                    for si in (0..slen).rev() {
                        let (piv, npiv, cj) = steps[si];
                        let row_bits = as_arr::<DW>(code.dense_row(cj as usize));
                        if !d4z_update_call!(
                            true,
                            row_bits,
                            fm,
                            d4z::Omit::Pivots(piv, npiv),
                            &mut tb0,
                            &mut tb1,
                            &mut tb2,
                        ) {
                            ok = false;
                            break 'ov;
                        }
                    }
                    for si in 0..slen {
                        let npiv_u32 = steps[si].1;
                        if npiv_u32 != u32::MAX {
                            let np = npiv_u32 as usize;
                            forbid[np >> 6] |= 1u64 << (np & 63);
                        }
                    }
                }

                if ok {
                    let rbits = as_arr::<DW>(code.dense_row(row));
                    if d4z_update_call!(
                        true,
                        rbits,
                        fm,
                        d4z::Omit::Words(&ov_m),
                        &mut tb0,
                        &mut tb1,
                        &mut tb2,
                    ) {
                        *b0 = tb0;
                        *b1 = tb1;
                        *b2 = tb2;
                        *total_d4 += 1;
                        progressed = true;
                        if *total_d4 > target_d4 {
                            return Some(PruneDecision::Prune(PruneReason::Fractional));
                        }
                        holds_committed_b2 = false;
                    }
                } else if ov_len == 1 && bfs_failed_no_sink {
                    let q0 = ov_sites[0] as usize;
                    dead_tight[q0 >> 6] |= 1u64 << (q0 & 63);
                    d4z::mark(&mut dead, ov_sites[0]);
                }
            }
        }

        if !progressed || attempts >= max_att {
            break;
        }
    }
    None
}

/// Check if `row & tight != 0` on dense `DW`-word bitboards (`tight ⊆ free_mask`, 2-op!).
#[inline(always)]
fn dense_any_hit<const DW: usize>(row: &[u64; DW], tight: &[u64; DW]) -> bool {
    let mut acc = 0u64;
    for w in 0..DW {
        acc |= row[w] & tight[w];
    }
    acc != 0
}

#[inline(always)]
unsafe fn d4_any<const Q: usize, const DW: usize>(
    row: &[u64; DW],
    tight: &[u64; DW],
) -> bool {
    match Q {
        0 => dense_any_hit(row, tight),
        #[cfg(target_arch = "x86_64")]
        1 => unsafe { super::cpu18::any_y(row, tight) },
        #[cfg(target_arch = "x86_64")]
        2 => unsafe { super::cpu18::any_z(row, tight) },
        #[cfg(target_arch = "x86_64")]
        3 => super::w33_kernel_v4_d2d4::any_w33_v4(row, tight, IsaLevel::Avx512Vpopcntdq),
        _ => unreachable!("unsupported D4 predicate tier"),
    }
}

#[inline(always)]
unsafe fn d4_col<const Q: usize, const DW: usize>(
    row: &[u64; DW],
    tight: &[u64; DW],
) -> i32 {
    match Q {
        0 => {
            let mut site = -1i32;
            for w in 0..DW {
                let x = row[w] & tight[w];
                if x == 0 {
                    continue;
                }
                if site >= 0 || x & (x - 1) != 0 {
                    return -2;
                }
                site = (64 * w + x.trailing_zeros() as usize) as i32;
            }
            site
        }
        #[cfg(target_arch = "x86_64")]
        1 => unsafe { super::cpu18::col_y(row, tight) },
        #[cfg(target_arch = "x86_64")]
        2 => unsafe { super::cpu18::col_z(row, tight) },
        #[cfg(target_arch = "x86_64")]
        3 => super::w33_kernel_v4_d2d4::col_w33_v4(row, tight, IsaLevel::Avx512Vpopcntdq),
        _ => unreachable!("unsupported D4 predicate tier"),
    }
}

#[inline(always)]
unsafe fn d4_over<const Q: usize, const DW: usize>(
    row: &[u64; DW],
    tight: &[u64; DW],
    cap: usize,
    sites: &mut [u16; 16],
) -> Option<usize> {
    match Q {
        0 => super::cpu18::over_word(row, tight, cap, sites),
        #[cfg(target_arch = "x86_64")]
        1 => unsafe { super::cpu18::over_y(row, tight, cap, sites) },
        #[cfg(target_arch = "x86_64")]
        2 => unsafe { super::cpu18::over_z(row, tight, cap, sites) },
        #[cfg(target_arch = "x86_64")]
        3 => super::w33_kernel_v4_d2d4::over_w33_v4(row, tight, cap, sites, IsaLevel::Avx512Vpopcntdq),
        _ => unreachable!("unsupported D4 predicate tier"),
    }
}

/// Dense stack-resident `S12-D4` kernel (`DENSE_W in {4, 8, 12, 16, 24, 32, 40, 48}`)!
#[inline(always)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn run_s12_d4_dense<const Q: usize, const DW: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
) -> PruneDecision {
    debug_assert!(code.bitboard_words >= DW);
    // Wave 23 `W23-CPU-3` (`Cond W23-CPU-3a`): L1d-hot `hr_fixed8`/`hr_fixed10` BFS collision scan!
    let use_w23_fixed = (d4_cpu_flags & 1) != 0;
    let use_m6_journal = (d4_cpu_flags & 2) != 0;
    let use_fixed_d4 = use_w23_fixed
        && code.single_word_checks
        && (code.n >> 6) < DW
        && matches!(code.hr_fixed_slot, 8 | 10)
        && (DW >= 24 || (matches!(DW, 12 | 16) && code.m.saturating_mul(DW * 8) > 22 * 1024));
    let w31_v4 = crate::simd::HAS_NATIVE_V4
        && (((d4_cpu_flags & 16) != 0)
            || (state.w31_kernel_flags
                & (crate::state::W31K_V4_SIMD | crate::state::W31K_V4_D2D4))
                != 0);
    let use_zmm = cfg!(target_arch = "x86_64")
        && (Q == 2 || (Q == 3 && DW > 16))
        && use_fixed_d4
        && (w31_v4
            || Q == 3
            || match DW {
                12 | 16 => (d4_cpu_flags & 4) != 0,
                24 | 32 | 40 | 48 => (d4_cpu_flags & 8) != 0,
                _ => false,
            });
    let b = budget as i64;
    let target_d4 = 4 * b;
    let fm = unsafe { as_arr::<DW>(&state.free_mask) };

    let mut b0 = [0u64; DW];
    let mut b1 = [0u64; DW];
    let mut b2 = [0u64; DW];
    let mut total_d4: i64;

    if fresh {
        total_d4 = 0;
        let max_deg = code.max_row;
        for _ in 0..4 {
            let mut progressed = false;
            for deg in state.minavail..=max_deg {
                let mut k = unsafe { *state.head.get_unchecked(deg) };
                while k >= 0 {
                    let k_idx = k as usize;
                    let row = unsafe { *state.ids.get_unchecked(k_idx) } as usize;
                    k = unsafe { *state.next.get_unchecked(k_idx) };
                    let rbits = unsafe { as_arr::<DW>(code.dense_row(row)) };
                    let mut added = false;
                    #[cfg(target_arch = "x86_64")]
                    if use_zmm && Q != 3 {
                        added = unsafe {
                            d4z::update::<DW, true>(
                                rbits,
                                fm,
                                d4z::Omit::None,
                                &mut b0,
                                &mut b1,
                                &mut b2,
                            )
                        };
                    }
                    if Q == 3 {
                        added = super::w33_kernel_v4_d2d4::d4_update_w33::<true>(
                            rbits, fm, &mut b0, &mut b1, &mut b2, IsaLevel::Avx512Vpopcntdq,
                        );
                    } else if !use_zmm && unsafe { !d4_any::<Q, DW>(rbits, &b2) } {
                        for w in 0..DW {
                            d4_add_word(&mut b0[w], &mut b1[w], &mut b2[w], rbits[w] & fm[w]);
                        }
                        added = true;
                    }
                    if added {
                        total_d4 += 1;
                        progressed = true;
                        if total_d4 > target_d4 {
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                    }
                }
            }
            if !progressed {
                break;
            }
        }
    } else {
        // 3-ns Warm-Start from `D=2` (`Cond D4-1`: load_d2 0->0, 1->2, 2->4, pure const `0..DW`!)
        let lg1 = unsafe { as_arr::<DW>(&state.load_ge1) };
        let lg2 = unsafe { as_arr::<DW>(&state.load_ge2) };
        #[cfg(target_arch = "x86_64")]
        if use_zmm {
            unsafe { d4z::warm(lg1, lg2, fm, &mut b1, &mut b2) };
        }
        if !use_zmm {
            for w in 0..DW {
                let g2 = lg2[w] & fm[w];
                let g1 = lg1[w] & fm[w];
                b2[w] = g2;
                b1[w] = g1 & !g2;
            }
        }
        total_d4 = 2 * state.completion_total;
        if total_d4 > target_d4 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }
    }

    let eff_cap = (if code.max_row <= 10 {
        code.max_row.max(8)
    } else {
        8
    })
    .min(12);
    let max_passes = if target_d4 == total_d4 { 1usize } else { 2usize };
    let max_att = 40i64;
    let mut attempts = 0i64;
    let max_deg = code.max_row;

    #[cfg(target_arch = "x86_64")]
    if use_zmm {
        let res = if w31_v4 || Q == 3 {
            unsafe {
                run_s12_d4_zmm_wide_passes::<DW, true>(
                    code,
                    state,
                    fm,
                    &mut b0,
                    &mut b1,
                    &mut b2,
                    &mut total_d4,
                    target_d4,
                    eff_cap,
                    max_passes,
                    max_att,
                )
            }
        } else {
            unsafe {
                run_s12_d4_zmm_wide_passes::<DW, false>(
                    code,
                    state,
                    fm,
                    &mut b0,
                    &mut b1,
                    &mut b2,
                    &mut total_d4,
                    target_d4,
                    eff_cap,
                    max_passes,
                    max_att,
                )
            }
        };
        if let Some(dec) = res {
            return dec;
        }
    }
    if !use_zmm {
    // Monotonic `dead_tight` skip bitboard (`Cond D4-7b`) & dirty-cleared `visited` (`Cond W8-HW-1b`)!
    let mut dead_tight = [0u64; DW];
    let mut visited = [0u64; DW];
    let mut visited_list = [0u16; 16];

    // Stack `ov_cnt` buckets populated in unified degree-sorted order (`Cond D4-8`, `W9-INT8`: `u16` since `dense_w > 0 => m <= 1024`)!
    let mut b1_rows = [0u16; BUCKET_CAP];
    let mut b2_rows = [0u16; BUCKET_CAP];
    let mut b3_rows = [0u16; BUCKET_CAP];
    let mut b4_rows = [0u16; BUCKET_CAP];
    let mut ov_sites = [0u16; 16];

    for pass in 0..max_passes {
        let mut progressed = false;
        let mut b1_len = 0usize;
        let mut b2_len = 0usize;
        let mut b3_len = 0usize;
        let mut b4_len = 0usize;

        // Pass bucketing: iterate strictly `for deg in state.minavail..=max_deg` (`Cond D4-8`)!
        for deg in state.minavail..=max_deg {
            let mut k = unsafe { *state.head.get_unchecked(deg) };
            while k >= 0 {
                let k_idx = k as usize;
                let row = unsafe { *state.ids.get_unchecked(k_idx) } as usize;
                k = unsafe { *state.next.get_unchecked(k_idx) };
                let ov_cnt = if use_fixed_d4 {
                    let hr: &[u16] = if code.hr_fixed_slot == 8 {
                        code.hr_fixed8(row)
                    } else {
                        code.hr_fixed10(row)
                    };
                    let mut dead_hit = 0u64;
                    let mut cnt = 0usize;
                    for &q_u16 in hr {
                        let s = q_u16 as usize;
                        let sw = s >> 6;
                        let sh = s & 63;
                        dead_hit |= (dead_tight[sw] >> sh) & 1;
                        cnt += ((b2[sw] >> sh) & 1) as usize;
                    }
                    if dead_hit != 0 {
                        continue;
                    }
                    cnt
                } else {
                    let rbits = unsafe { as_arr::<DW>(code.dense_row(row)) };
                    if unsafe { d4_any::<Q, DW>(rbits, &dead_tight) } {
                        continue;
                    }
                    match unsafe { d4_over::<Q, DW>(rbits, &b2, eff_cap, &mut ov_sites) } {
                        Some(count) => count,
                        None => continue,
                    }
                };
                if ov_cnt == 0 {
                    // Immediate 0-hop +1/4 step!
                    let rbits = unsafe { as_arr::<DW>(code.dense_row(row)) };
                    if Q == 3 {
                        super::w33_kernel_v4_d2d4::d4_update_w33::<false>(
                            rbits, fm, &mut b0, &mut b1, &mut b2, IsaLevel::Avx512Vpopcntdq,
                        );
                    } else {
                        for w in 0..DW {
                            d4_add_word(&mut b0[w], &mut b1[w], &mut b2[w], rbits[w] & fm[w]);
                        }
                    }
                    total_d4 += 1;
                    progressed = true;
                    if total_d4 > target_d4 {
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                } else if ov_cnt == 1 {
                    if b1_len < BUCKET_CAP {
                        b1_rows[b1_len] = row as u16;
                        b1_len += 1;
                    }
                } else if ov_cnt == 2 {
                    if b2_len < BUCKET_CAP {
                        b2_rows[b2_len] = row as u16;
                        b2_len += 1;
                    }
                } else if ov_cnt == 3 {
                    if b3_len < BUCKET_CAP {
                        b3_rows[b3_len] = row as u16;
                        b3_len += 1;
                    }
                } else if ov_cnt <= eff_cap {
                    if b4_len < BUCKET_CAP {
                        b4_rows[b4_len] = row as u16;
                        b4_len += 1;
                    }
                }
            }
        }

        let mut rem_alive = (b1_len + b2_len + b3_len + b4_len) as i64;
        let stop_bound = if pass == 0 { target_d4 - 1 } else { target_d4 };
        let rem_passes_mult = (max_passes - pass) as i64;

        let buckets: [&[u16]; 4] = [
            &b1_rows[..b1_len],
            &b2_rows[..b2_len],
            &b3_rows[..b3_len],
            &b4_rows[..b4_len],
        ];

        'bucket_loop: for b_slice in buckets {
            for &row_u16 in b_slice {
                if attempts >= max_att {
                    break 'bucket_loop;
                }
                let rem_cap = (max_att - attempts).min(rem_alive * rem_passes_mult);
                if total_d4 + rem_cap < stop_bound {
                    break 'bucket_loop;
                }
                rem_alive -= 1;

                let row = row_u16 as usize;
                // Cond D4-7a (CRITICAL): ALWAYS recompute `ov_m = A_r & b2` FRESH!
                // Wave 25 `T1-3` (`Cond W25-S9-2`): use L1d `hr_fixed8/10` directly for `ov_m` + `ov_sites`!
                let mut ov_m = [0u64; DW];
                let mut ov_len = 0usize;
                if use_fixed_d4 {
                    let hr: &[u16] = if code.hr_fixed_slot == 8 {
                        code.hr_fixed8(row)
                    } else {
                        code.hr_fixed10(row)
                    };
                    let mut dead_hit = 0u64;
                    for &q_u16 in hr {
                        let s = q_u16 as usize;
                        let sw = s >> 6;
                        let sh = s & 63;
                        dead_hit |= (dead_tight[sw] >> sh) & 1;
                        if ((b2[sw] >> sh) & 1) != 0 {
                            ov_m[sw] |= 1u64 << sh;
                            if ov_len < 12 {
                                ov_sites[ov_len] = q_u16;
                            }
                            ov_len += 1;
                        }
                    }
                    if dead_hit != 0 {
                        continue;
                    }
                    if ov_len == 0 {
                        if use_m6_journal && DW >= 24 {
                            let mut gw = [0usize; 10];
                            let mut gb = [0u64; 10];
                            let mut glen = 0usize;
                            for &u_u16 in hr {
                                let u = u_u16 as usize;
                                if u >= code.n {
                                    continue;
                                }
                                let w = u >> 6;
                                let bit = 1u64 << (u & 63);
                                if glen > 0 && gw[glen - 1] == w {
                                    gb[glen - 1] |= bit;
                                } else {
                                    gw[glen] = w;
                                    gb[glen] = bit;
                                    glen += 1;
                                }
                            }
                            for gi in 0..glen {
                                let w = gw[gi];
                                let a = gb[gi] & fm[w];
                                if a != 0 {
                                    d4_add_word(&mut b0[w], &mut b1[w], &mut b2[w], a);
                                }
                            }
                        } else {
                            let rbits = unsafe { as_arr::<DW>(code.dense_row(row)) };
                            if Q == 3 {
                                super::w33_kernel_v4_d2d4::d4_update_w33::<false>(
                                    rbits, fm, &mut b0, &mut b1, &mut b2, IsaLevel::Avx512Vpopcntdq,
                                );
                            } else {
                                for w in 0..DW {
                                    d4_add_word(&mut b0[w], &mut b1[w], &mut b2[w], rbits[w] & fm[w]);
                                }
                            }
                        }
                        total_d4 += 1;
                        progressed = true;
                        if total_d4 > target_d4 {
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        continue;
                    }
                    if ov_len > eff_cap {
                        continue;
                    }
                } else {
                    let rbits = unsafe { as_arr::<DW>(code.dense_row(row)) };
                    if unsafe { d4_any::<Q, DW>(rbits, &dead_tight) } {
                        continue;
                    }
                    ov_len = match unsafe { d4_over::<Q, DW>(rbits, &b2, eff_cap, &mut ov_sites) } {
                        Some(count) => count,
                        None => continue,
                    };
                    if ov_len == 0 {
                        if Q == 3 {
                            super::w33_kernel_v4_d2d4::d4_update_w33::<false>(
                                rbits, fm, &mut b0, &mut b1, &mut b2, IsaLevel::Avx512Vpopcntdq,
                            );
                        } else {
                            for w in 0..DW {
                                d4_add_word(&mut b0[w], &mut b1[w], &mut b2[w], rbits[w] & fm[w]);
                            }
                        }
                        total_d4 += 1;
                        progressed = true;
                        if total_d4 > target_d4 {
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        continue;
                    }
                    for &q in &ov_sites[..ov_len] {
                        let site = usize::from(q);
                        ov_m[site >> 6] |= 1u64 << (site & 63);
                    }
                }

                attempts += 1;
                let mut tb0 = b0;
                let mut tb1 = b1;
                let mut tb2 = b2;
                let mut forbid = ov_m;
                let mut ok = true;
                let mut bfs_failed_no_sink = false;

                'ov: for oi in 0..ov_len {
                    let q0 = ov_sites[oi] as usize;

                    // Wave 8 `W8-C1` Fix 2: Fused single-pass `vc(q0)` BFS entry!
                    // `bfs_head == 0` handles 1-hop sink directly (zero `nb*` copy!) AND enqueues 2+ hop!
                    let mut bfs: [(u32, u8, i8, u32); MAX_BFS_NODES] =
                        [(0, 0, -1, 0); MAX_BFS_NODES];
                    bfs[0] = (q0 as u32, 1, -1, 0);
                    let mut bfs_len = 1usize;
                    let mut bfs_head = 0usize;
                    let mut vis_len = 0usize;
                    let mut sink_hit: Option<(usize, u32)> = None;

                    'bfs: while bfs_head < bfs_len {
                        let (piv_u32, depth, _, _) = bfs[bfs_head];
                        let piv = piv_u32 as usize;
                        let piv_w = piv >> 6;
                        let piv_bit = 1u64 << (piv & 63);
                        let piv_was_tight = (tb2[piv_w] & piv_bit) != 0;
                        if piv_was_tight {
                            tb2[piv_w] &= !piv_bit;
                        }

                        if code.single_word_checks {
                            for &packed in code.vc_packed(piv) {
                                let j = (packed >> 6) as usize;
                                if state.unsatisfied(j) {
                                    continue;
                                }
                                let res = if use_fixed_d4 {
                                    if code.hr_fixed_slot == 8 {
                                        p0::sparse_fixed_col_at_most_one::<8>(
                                            code.hr_fixed8(j),
                                            &tb2,
                                        )
                                    } else {
                                        p0::sparse_fixed_col_at_most_one::<10>(
                                            code.hr_fixed10(j),
                                            &tb2,
                                        )
                                    }
                                } else {
                                    let jbits = unsafe { as_arr::<DW>(code.dense_row(j)) };
                                    unsafe { d4_col::<Q, DW>(jbits, &tb2) }
                                };
                                if res == -1 {
                                    sink_hit = Some((bfs_head, j as u32));
                                    break;
                                } else if res >= 0
                                    && (depth as usize) < MAX_HOPS_CAP
                                    && bfs_len < MAX_BFS_NODES
                                {
                                    let u = res as usize;
                                    let uw = u >> 6;
                                    let ubit = 1u64 << (u & 63);
                                    // Cond W8-HW-1b: MUST check BOTH `visited` AND `forbid`!
                                    if ((visited[uw] | forbid[uw]) & ubit) == 0 {
                                        visited[uw] |= ubit;
                                        visited_list[vis_len] = u as u16;
                                        vis_len += 1;
                                        bfs[bfs_len] =
                                            (u as u32, depth + 1, bfs_head as i8, j as u32);
                                        bfs_len += 1;
                                    }
                                }
                            }
                        } else {
                            for &j_u32 in code.vc(piv) {
                                let j = j_u32 as usize;
                                if state.unsatisfied(j) {
                                    continue;
                                }
                                let jbits = unsafe { as_arr::<DW>(code.dense_row(j)) };
                                let res = unsafe { d4_col::<Q, DW>(jbits, &tb2) };
                                if res == -1 {
                                    sink_hit = Some((bfs_head, j_u32));
                                    break;
                                } else if res >= 0
                                    && (depth as usize) < MAX_HOPS_CAP
                                    && bfs_len < MAX_BFS_NODES
                                {
                                    let u = res as usize;
                                    let uw = u >> 6;
                                    let ubit = 1u64 << (u & 63);
                                    if ((visited[uw] | forbid[uw]) & ubit) == 0 {
                                        visited[uw] |= ubit;
                                        visited_list[vis_len] = u as u16;
                                        vis_len += 1;
                                        bfs[bfs_len] =
                                            (u as u32, depth + 1, bfs_head as i8, j_u32);
                                        bfs_len += 1;
                                    }
                                }
                            }
                        }

                        // Cond W8-HW-1: Unconditional restore of `piv_bit` BEFORE checking `sink_hit`!
                        if piv_was_tight {
                            tb2[piv_w] |= piv_bit;
                        }
                        if sink_hit.is_some() {
                            break 'bfs;
                        }
                        bfs_head += 1;
                    }

                    // Cond W8-HW-1b: Unconditional dirty-clear of `visited` on EVERY `q0` exit!
                    for vi in 0..vis_len {
                        let u = visited_list[vi] as usize;
                        visited[u >> 6] &= !(1u64 << (u & 63));
                    }

                    let Some((mut cur, sink_j)) = sink_hit else {
                        ok = false;
                        bfs_failed_no_sink = true;
                        break 'ov;
                    };

                    // Fast 1-hop commit (`cur == 0`, zero `nb*` copy, `tb2[q0_w]` already restored!)
                    if cur == 0 {
                        let q0_w = q0 >> 6;
                        let q0_bit = 1u64 << (q0 & 63);
                        if use_fixed_d4 && DW >= 24 {
                            // Wave 25B `G06-1` (`Cond W25G-06-D4ROW`): sparse 1-hop commit (`<= 10` sites vs `48` words!).
                            let hr: &[u16] = if code.hr_fixed_slot == 8 {
                                code.hr_fixed8(sink_j as usize)
                            } else {
                                code.hr_fixed10(sink_j as usize)
                            };
                            let mut gw = [0usize; 10];
                            let mut gb = [0u64; 10];
                            let mut glen = 0usize;
                            for &u_u16 in hr {
                                let u = u_u16 as usize;
                                if u >= code.n {
                                    continue;
                                }
                                let w = u >> 6;
                                let bit = 1u64 << (u & 63);
                                if glen > 0 && gw[glen - 1] == w {
                                    gb[glen - 1] |= bit;
                                } else {
                                    gw[glen] = w;
                                    gb[glen] = bit;
                                    glen += 1;
                                }
                            }
                            for gi in 0..glen {
                                let w = gw[gi];
                                let mut a = gb[gi] & fm[w];
                                if w == q0_w {
                                    a &= !q0_bit;
                                }
                                if a != 0 {
                                    d4_add_word(&mut tb0[w], &mut tb1[w], &mut tb2[w], a);
                                }
                            }
                        } else {
                            let jbits = unsafe { as_arr::<DW>(code.dense_row(sink_j as usize)) };
                            for w in 0..DW {
                                let mut a = jbits[w] & fm[w];
                                if w == q0_w {
                                    a &= !q0_bit;
                                }
                                d4_add_word(&mut tb0[w], &mut tb1[w], &mut tb2[w], a);
                            }
                        }
                        continue;
                    }

                    // Reconstruct multi-hop chain `(piv, npiv_or_u32max, cj)` on stack (`len <= 5`)!
                    let mut steps: [(u32, u32, u32); 6] = [(0, u32::MAX, 0); 6];
                    let mut slen = 0usize;
                    steps[slen] = (bfs[cur].0, u32::MAX, sink_j);
                    slen += 1;
                    while bfs[cur].2 >= 0 {
                        let p_idx = bfs[cur].2 as usize;
                        steps[slen] = (bfs[p_idx].0, bfs[cur].0, bfs[cur].3);
                        slen += 1;
                        cur = p_idx;
                    }

                    // Sequential overflow-safe chain commit (`Cond D4-2`)!
                    if use_fixed_d4 && use_m6_journal && DW >= 24 && DW <= 48 {
                        // `W25-CPU-Deep-Final` Module `M6` (`G06-2` + `#209` Astra Ultra zero-memset):
                        // `tb0..2` is already a per-`row` trial copy discarded on `ok = false; break 'ov;`!
                        // Mutate `tb0..2` directly in-place across `si in (0..slen).rev()` (`0 B` stack copy/memset!).
                        for si in (0..slen).rev() {
                            let (piv_u32, npiv_u32, cj_u32) = steps[si];
                            let piv = piv_u32 as usize;
                            let cj = cj_u32 as usize;
                            let p_w = piv >> 6;
                            let p_bit = 1u64 << (piv & 63);
                            let has_np = npiv_u32 != u32::MAX;
                            let np_w = if has_np { (npiv_u32 as usize) >> 6 } else { usize::MAX };
                            let np_bit = if has_np {
                                1u64 << ((npiv_u32 as usize) & 63)
                            } else {
                                0
                            };
                            let hr: &[u16] = if code.hr_fixed_slot == 8 {
                                code.hr_fixed8(cj)
                            } else {
                                code.hr_fixed10(cj)
                            };
                            let mut gw = [0usize; 10];
                            let mut gb = [0u64; 10];
                            let mut glen = 0usize;
                            for &u_u16 in hr {
                                let u = u_u16 as usize;
                                if u >= code.n {
                                    continue;
                                }
                                let w = u >> 6;
                                let bit = 1u64 << (u & 63);
                                if glen > 0 && gw[glen - 1] == w {
                                    gb[glen - 1] |= bit;
                                } else {
                                    gw[glen] = w;
                                    gb[glen] = bit;
                                    glen += 1;
                                }
                            }
                            let mut hit = 0u64;
                            for gi in 0..glen {
                                let w = gw[gi];
                                let mut m = gb[gi];
                                if w == p_w {
                                    m &= !p_bit;
                                }
                                if w == np_w {
                                    m &= !np_bit;
                                }
                                hit |= m & tb2[w];
                            }
                            if hit != 0 {
                                ok = false;
                                break 'ov;
                            }
                            for gi in 0..glen {
                                let w = gw[gi];
                                let mut a = gb[gi] & fm[w];
                                if w == p_w {
                                    a &= !p_bit;
                                }
                                if w == np_w {
                                    a &= !np_bit;
                                }
                                if a != 0 {
                                    d4_add_word(&mut tb0[w], &mut tb1[w], &mut tb2[w], a);
                                }
                            }
                        }
                    } else {
                        for si in (0..slen).rev() {
                            let (piv, npiv, cj) = steps[si];
                            let row_bits = unsafe { as_arr::<DW>(code.dense_row(cj as usize)) };
                            if !d4_dense_chain_step(
                                row_bits, fm, piv, npiv, &mut tb0, &mut tb1, &mut tb2,
                            ) {
                                ok = false;
                                break 'ov;
                            }
                        }
                    }
                    for si in 0..slen {
                        let npiv_u32 = steps[si].1;
                        if npiv_u32 != u32::MAX {
                            let np = npiv_u32 as usize;
                            forbid[np >> 6] |= 1u64 << (np & 63);
                        }
                    }
                }

                if ok {
                    // Step 5: verify `!any_hit(A_r \ ov_m, &tb2)` before applying `d4_add`!
                    if use_fixed_d4 && use_m6_journal && DW >= 24 {
                        let hr: &[u16] = if code.hr_fixed_slot == 8 {
                            code.hr_fixed8(row)
                        } else {
                            code.hr_fixed10(row)
                        };
                        let mut gw = [0usize; 10];
                        let mut gb = [0u64; 10];
                        let mut glen = 0usize;
                        for &u_u16 in hr {
                            let u = u_u16 as usize;
                            if u >= code.n {
                                continue;
                            }
                            let w = u >> 6;
                            let bit = 1u64 << (u & 63);
                            if glen > 0 && gw[glen - 1] == w {
                                gb[glen - 1] |= bit;
                            } else {
                                gw[glen] = w;
                                gb[glen] = bit;
                                glen += 1;
                            }
                        }
                        let mut hit = 0u64;
                        for gi in 0..glen {
                            let w = gw[gi];
                            hit |= (gb[gi] & !ov_m[w]) & tb2[w];
                        }
                        if hit == 0 {
                            for gi in 0..glen {
                                let w = gw[gi];
                                let a = (gb[gi] & !ov_m[w]) & fm[w];
                                if a != 0 {
                                    d4_add_word(&mut tb0[w], &mut tb1[w], &mut tb2[w], a);
                                }
                            }
                            b0 = tb0;
                            b1 = tb1;
                            b2 = tb2;
                            total_d4 += 1;
                            progressed = true;
                            if total_d4 > target_d4 {
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                        }
                    } else {
                        let rbits = unsafe { as_arr::<DW>(code.dense_row(row)) };
                        let mut hit = 0u64;
                        for w in 0..DW {
                            hit |= (rbits[w] & !ov_m[w]) & tb2[w];
                        }
                        if hit == 0 {
                            for w in 0..DW {
                                let a = (rbits[w] & !ov_m[w]) & fm[w];
                                d4_add_word(&mut tb0[w], &mut tb1[w], &mut tb2[w], a);
                            }
                            b0 = tb0;
                            b1 = tb1;
                            b2 = tb2;
                            total_d4 += 1;
                            progressed = true;
                            if total_d4 > target_d4 {
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                        }
                    }
                } else if ov_len == 1 && bfs_failed_no_sink {
                    // Cond D4-7b: monotonic `dead_tight` mark when fresh `ov_cnt == 1` fails BFS!
                    let q0 = ov_sites[0] as usize;
                    dead_tight[q0 >> 6] |= 1u64 << (q0 & 63);
                }
            }
        }

        if !progressed || attempts >= max_att {
            break;
        }
    }
    }

    // Optional `A9a-Polish` (`Cond W6-ALG-A9`, `Cond D4-4`): direct prune ONLY!
    if enable_a9_polish && a9_blk_syn != 0 {
        let mut blk_max = [0u8; 64];
        for w in 0..DW {
            let mut m = b2[w] | b1[w] | b0[w];
            let base = w << 6;
            while m != 0 {
                let q = base + (m.trailing_zeros() as usize);
                m &= m - 1;
                let bk = unsafe { *a9_block_of.get_unchecked(q) };
                if bk < 64 && ((a9_blk_syn >> bk) & 1) != 0 {
                    let lv = (((b2[w] >> (q & 63)) & 1) << 2)
                        | (((b1[w] >> (q & 63)) & 1) << 1)
                        | ((b0[w] >> (q & 63)) & 1);
                    let lv_u8 = lv as u8;
                    if lv_u8 > blk_max[bk as usize] {
                        blk_max[bk as usize] = lv_u8;
                    }
                }
            }
        }
        let mut polish_bonus = 0i64;
        let mut syn = a9_blk_syn;
        while syn != 0 {
            let bk = syn.trailing_zeros() as usize;
            syn &= syn - 1;
            polish_bonus += (4 - blk_max[bk]) as i64;
        }
        if total_d4 + polish_bonus > target_d4 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }
    }

    // 10-ns 4-Popcount `Top-b` Prune & 2-Op Bitboard `RC-0` (const `0..DW`, `Cond D4-3..4`)!
    let (n4, n3, n2, n1) = if Q == 3 {
        super::w33_kernel_v4_d2d4::d4_top_b_counts_w33(&b0, &b1, &b2, IsaLevel::Avx512Vpopcntdq)
    } else if w31_v4 && Q == 2 {
        super::w31_kernel_v4::d4_top_b_counts_s18(&b0, &b1, &b2, IsaLevel::Avx512Vpopcntdq)
    } else {
        let (mut p2, mut p1, mut p0, mut p10) = (0i64, 0i64, 0i64, 0i64);
        #[cfg(target_arch = "x86_64")]
        if use_zmm {
            (p2, p1, p0, p10) = unsafe { d4z::counts(&b0, &b1, &b2) };
        }
        if !use_zmm {
            for w in 0..DW {
                p2 += b2[w].count_ones() as i64;
                p1 += b1[w].count_ones() as i64;
                p0 += b0[w].count_ones() as i64;
                p10 += (b1[w] & b0[w]).count_ones() as i64;
            }
        }
        (p2, p10, p1 - p10, p0 - p10)
    };

    let phi_b = top_k_sum_d4(b, n4, n3, n2, n1);
    if phi_b < total_d4 {
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    let phi_bm1 = top_k_sum_d4(b - 1, n4, n3, n2, n1);
    if (total_d4 > 4 * (b - 1) || phi_bm1 < total_d4)
        && code.parity.even
        && ((wt + budget) & 1) != 0
    {
        return PruneDecision::Prune(PruneReason::Even);
    }

    let need = total_d4 - phi_bm1;
    if need > 4 {
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    if probe_only {
        let gap = (target_d4 - total_d4).max(0);
        if let Some(g) = out_gap {
            *g = gap;
        }
        // `Cond S23-8e` + `Cond S30-2` + `Cond S42-1/5a`: snapshot child `(b0, b1, b2)` into
        // `probe_sc.probe_b*` when `gap <= snap_max_gap` (`4` W12/W13, `6`/`8` W14) without touching `state.d4_scratch`!
        if gap <= snap_max_gap {
            if let Some(psc) = probe_sc {
                psc.ensure_probe_words(DW);
                psc.probe_b0[..DW].copy_from_slice(&b0);
                psc.probe_b1[..DW].copy_from_slice(&b1);
                psc.probe_b2[..DW].copy_from_slice(&b2);
            }
        }
        return PruneDecision::Continue;
    }
    if need >= 1 {
        let mut alive_cnt = 0usize;
        let prev_valid = state.u_alive_valid;
        let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
        state.u_alive_dirty = crate::state::DirtyMask::ZERO;
        for w in 0..DW {
            let d4_m = match need {
                4 => b2[w],
                3 => b2[w] | (b1[w] & b0[w]),
                2 => b2[w] | b1[w],
                _ => b2[w] | b1[w] | b0[w],
            };
            let m = if prev_valid {
                d4_m & unsafe { *state.u_alive.get_unchecked(w) }
            } else {
                d4_m
            };
            unsafe {
                *state.u_alive.get_unchecked_mut(w) = m;
            }
            if m != 0 {
                if track_u {
                    SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                }
                alive_cnt += m.count_ones() as usize;
            }
        }
        if alive_cnt == 0 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        state.u_alive_valid = true;
        state.u_alive_count = alive_cnt;
        state.d4_rc0_tight = (target_d4 - total_d4) <= 1;
    }

    // Wave 9 zero-copy `S12-D4 -> S18 -> W9-EA-COMP` snapshot (`#379`/`#380`, `Cond S18-9d`)!
    // Always write unpolished `(b0, b1, b2, total_d4)` when surviving `S12-D4` (only ~10 ns memcpy).
    state.d4_scratch.ensure_words(DW);
    state.d4_scratch.b0[..DW].copy_from_slice(&b0);
    state.d4_scratch.b1[..DW].copy_from_slice(&b1);
    state.d4_scratch.b2[..DW].copy_from_slice(&b2);
    state.d4_scratch.total = total_d4;
    state.d4_valid = true;
    state.d4_pure_row_h = true;

    PruneDecision::Continue
}

// ============================================================================
// Sparse `DENSE_W == 0` (`n > 2,048` & AVX2/scalar fallback for `DW=40`)
// 100% Unified Order & Rules with Dense (`Cond D4-8`) + Leak-Proof `'d4:` (`Cond D4-5`)
// ============================================================================

pub struct D4SparseScratch {
    b0: Vec<u64>,
    b1: Vec<u64>,
    b2: Vec<u64>,
    /// Wave 11 `S23-D4+` (`Cond S23-8e`): isolated child `(b0, b1, b2)` plane snapshot populated by
    /// `probe_d4_gap_only` when `0 <= gap4 <= 3` (keeps `sc.b0/b1/b2` 100% zeroed per `Cond D4-5`
    /// and caller's `state.d4_scratch` 100% untouched per `Cond S23-3`!).
    pub probe_b0: Vec<u64>,
    pub probe_b1: Vec<u64>,
    pub probe_b2: Vec<u64>,
    forbid: Vec<u64>,
    visited: Vec<u64>,
    dead_tight: Vec<u64>,
    row_sites: Vec<u32>,
    undo_sites: Vec<(u32, u8)>,
    chain_undo: Vec<(u32, u8)>,
}

impl D4SparseScratch {
    fn new() -> Self {
        Self {
            b0: Vec::new(),
            b1: Vec::new(),
            b2: Vec::new(),
            probe_b0: Vec::new(),
            probe_b1: Vec::new(),
            probe_b2: Vec::new(),
            forbid: Vec::new(),
            visited: Vec::new(),
            dead_tight: Vec::new(),
            row_sites: Vec::with_capacity(64),
            undo_sites: Vec::with_capacity(128),
            chain_undo: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn ensure_words(&mut self, nw: usize) {
        if self.b0.len() < nw {
            self.b0.resize(nw, 0);
            self.b1.resize(nw, 0);
            self.b2.resize(nw, 0);
            self.forbid.resize(nw, 0);
            self.visited.resize(nw, 0);
            self.dead_tight.resize(nw, 0);
        }
    }

    #[inline]
    fn ensure_probe_words(&mut self, nw: usize) {
        if self.probe_b0.len() < nw {
            self.probe_b0.resize(nw, 0);
            self.probe_b1.resize(nw, 0);
            self.probe_b2.resize(nw, 0);
        }
    }
}

thread_local! {
    static D4_SPARSE: RefCell<D4SparseScratch> = RefCell::new(D4SparseScratch::new());
}

/// Borrow the thread-local sparse `S12-D4` scratch ONCE outside a `#[target_feature]` dispatch
/// (`W11-S23-HW` / `W11-S24-HW`: avoids `LocalKey::with` SSE2 downgrade & per-probe TLS traffic!).
#[inline(always)]
pub fn with_d4_sparse_scratch<R, F: FnOnce(&mut D4SparseScratch) -> R>(f: F) -> R {
    D4_SPARSE.with(|cell| {
        let mut guard = cell.borrow_mut();
        f(&mut *guard)
    })
}

#[inline(always)]
fn sparse_bit_get(words: &[u64], q: usize) -> bool {
    ((unsafe { *words.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0
}

#[inline(always)]
fn sparse_d4_get_level(b0: &[u64], b1: &[u64], b2: &[u64], q: usize) -> u8 {
    let w = q >> 6;
    let sh = q & 63;
    let l2 = ((unsafe { *b2.get_unchecked(w) } >> sh) & 1) as u8;
    let l1 = ((unsafe { *b1.get_unchecked(w) } >> sh) & 1) as u8;
    let l0 = ((unsafe { *b0.get_unchecked(w) } >> sh) & 1) as u8;
    (l2 << 2) | (l1 << 1) | l0
}

/// Wave 8 `W8-C1` Fix 5: Branchless `sparse_d4_set_level` (0 branches)!
#[inline(always)]
fn sparse_d4_set_level(b0: &mut [u64], b1: &mut [u64], b2: &mut [u64], q: usize, lv: u8) {
    let w = q >> 6;
    let sh = q & 63;
    let clear = !(1u64 << sh);
    unsafe {
        let p0 = b0.get_unchecked_mut(w);
        let p1 = b1.get_unchecked_mut(w);
        let p2 = b2.get_unchecked_mut(w);
        *p0 = (*p0 & clear) | ((u64::from(lv & 1)) << sh);
        *p1 = (*p1 & clear) | ((u64::from((lv >> 1) & 1)) << sh);
        *p2 = (*p2 & clear) | ((u64::from((lv >> 2) & 1)) << sh);
    }
}

#[inline(always)]
fn sparse_any_hit(code: &CsrCode, state: &SearchState, tight: &[u64], j: usize) -> bool {
    if code.hr_fixed_slot == 8 {
        return p0::sparse_fixed_any_hit::<8>(code.hr_fixed8(j), tight);
    }
    if code.hr_fixed_slot == 10 {
        return p0::sparse_fixed_any_hit::<10>(code.hr_fixed10(j), tight);
    }
    if code.hr_fixed_slot == 12 {
        return p0::sparse_fixed_any_hit::<12>(code.hr_fixed12(j), tight);
    }
    if code.single_word_checks {
        let mut av = state.avail_word(code, j);
        if code.has_u16_hr {
            let hr = code.hr_u16(j);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                if sparse_bit_get(tight, u) {
                    return true;
                }
            }
        } else {
            let hr = code.hr(j);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                if sparse_bit_get(tight, u) {
                    return true;
                }
            }
        }
    } else {
        for &q_u32 in code.hr(j) {
            let u = q_u32 as usize;
            if !state.is_forbidden(u) && sparse_bit_get(tight, u) {
                return true;
            }
        }
    }
    false
}

#[inline(always)]
fn sparse_popcnt(code: &CsrCode, state: &SearchState, tight: &[u64], j: usize) -> usize {
    if code.hr_fixed_slot == 8 {
        return p0::sparse_fixed_popcnt::<8>(code.hr_fixed8(j), tight) as usize;
    }
    if code.hr_fixed_slot == 10 {
        return p0::sparse_fixed_popcnt::<10>(code.hr_fixed10(j), tight) as usize;
    }
    if code.hr_fixed_slot == 12 {
        return p0::sparse_fixed_popcnt::<12>(code.hr_fixed12(j), tight) as usize;
    }
    let mut cnt = 0usize;
    if code.single_word_checks {
        let mut av = state.avail_word(code, j);
        if code.has_u16_hr {
            let hr = code.hr_u16(j);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                if sparse_bit_get(tight, u) {
                    cnt += 1;
                }
            }
        } else {
            let hr = code.hr(j);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                if sparse_bit_get(tight, u) {
                    cnt += 1;
                }
            }
        }
    } else {
        for &q_u32 in code.hr(j) {
            let u = q_u32 as usize;
            if !state.is_forbidden(u) && sparse_bit_get(tight, u) {
                cnt += 1;
            }
        }
    }
    cnt
}

#[inline(always)]
fn sparse_col_at_most_one(code: &CsrCode, state: &SearchState, tight: &[u64], j: usize) -> i32 {
    if code.hr_fixed_slot == 8 {
        return p0::sparse_fixed_col_at_most_one::<8>(code.hr_fixed8(j), tight);
    }
    if code.hr_fixed_slot == 10 {
        return p0::sparse_fixed_col_at_most_one::<10>(code.hr_fixed10(j), tight);
    }
    if code.hr_fixed_slot == 12 {
        return p0::sparse_fixed_col_at_most_one::<12>(code.hr_fixed12(j), tight);
    }
    let mut found = -1i32;
    if code.single_word_checks {
        let mut av = state.avail_word(code, j);
        if code.has_u16_hr {
            let hr = code.hr_u16(j);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                if sparse_bit_get(tight, u) {
                    if found >= 0 {
                        return -2;
                    }
                    found = u as i32;
                }
            }
        } else {
            let hr = code.hr(j);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                if sparse_bit_get(tight, u) {
                    if found >= 0 {
                        return -2;
                    }
                    found = u as i32;
                }
            }
        }
    } else {
        for &q_u32 in code.hr(j) {
            let u = q_u32 as usize;
            if !state.is_forbidden(u) && sparse_bit_get(tight, u) {
                if found >= 0 {
                    return -2;
                }
                found = u as i32;
            }
        }
    }
    found
}

#[inline(always)]
fn collect_avail(code: &CsrCode, state: &SearchState, row: usize, out: &mut Vec<u32>) {
    out.clear();
    if code.single_word_checks {
        let mut av = state.avail_word(code, row);
        if code.has_u16_hr {
            let hr = code.hr_u16(row);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                out.push(unsafe { *hr.get_unchecked(idx) } as u32);
            }
        } else {
            let hr = code.hr(row);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                out.push(unsafe { *hr.get_unchecked(idx) });
            }
        }
    } else {
        for &q_u32 in code.hr(row) {
            if !state.is_forbidden(q_u32 as usize) {
                out.push(q_u32);
            }
        }
    }
}

/// Sparse `S12-D4` kernel — 100% unified order/rules with `run_s12_d4_dense` (`Cond D4-8`)!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_s12_d4_sparse<const PROBE_ONLY: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    snap_max_gap: i64,
) -> PruneDecision {
    let nw = code.n_words;
    let b = budget as i64;
    let target_d4 = 4 * b;
    let max_deg = code.max_row;

    sc.ensure_words(code.bitboard_words);

        let mut row_sites = std::mem::take(&mut sc.row_sites);
        let mut undo_sites = std::mem::take(&mut sc.undo_sites);
        let mut chain_undo = std::mem::take(&mut sc.chain_undo);

        let use_dirty = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
        let mut d4_dirty = crate::state::DirtyMask::ZERO;
        let mut dead_tight_list = [0u32; 64];
        let mut dead_tight_len = 0usize;

        let decision: PruneDecision = 'd4: {
            let mut total_d4: i64;

            if fresh {
                total_d4 = 0;
                for _ in 0..4 {
                    let mut progressed = false;
                    for deg in state.minavail..=max_deg {
                        let mut k = unsafe { *state.head.get_unchecked(deg) };
                        while k >= 0 {
                            let k_idx = k as usize;
                            let row = unsafe { *state.ids.get_unchecked(k_idx) } as usize;
                            k = unsafe { *state.next.get_unchecked(k_idx) };
                            if !sparse_any_hit(code, state, &sc.b2, row) {
                                collect_avail(code, state, row, &mut row_sites);
                                for &q_u32 in &row_sites {
                                    let q = q_u32 as usize;
                                    let lv = sparse_d4_get_level(&sc.b0, &sc.b1, &sc.b2, q);
                                    sparse_d4_set_level(
                                        &mut sc.b0,
                                        &mut sc.b1,
                                        &mut sc.b2,
                                        q,
                                        lv + 1,
                                    );
                                    if use_dirty {
                                        SearchState::mark_dirty(&mut d4_dirty, q >> 6);
                                    }
                                }
                                total_d4 += 1;
                                progressed = true;
                                if total_d4 > target_d4 {
                                    break 'd4 PruneDecision::Prune(PruneReason::Fractional);
                                }
                            }
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
            } else {
                // `#502` critical fix: `state.load_dirty` is ONLY maintained when `p0.rs` ran
                // `DENSE_W == 0`! When `code.dense_w == 48` (AVX-512 hybrid) or `code.dense_w == 40`
                // (non-AVX-512 fallback), `load_dirty` may be `[0, 0]`, so scan `0..nw` and mark `d4_dirty`!
                if use_dirty && code.dense_w == 0 {
                    d4_dirty = state.load_dirty;
                    d4_dirty.for_each_word(|wi| {
                        let fm = unsafe { *state.free_mask.get_unchecked(wi) };
                        let g2 = unsafe { *state.load_ge2.get_unchecked(wi) } & fm;
                        let g1 = unsafe { *state.load_ge1.get_unchecked(wi) } & fm;
                        unsafe {
                            *sc.b2.get_unchecked_mut(wi) = g2;
                            *sc.b1.get_unchecked_mut(wi) = g1 & !g2;
                            *sc.b0.get_unchecked_mut(wi) = 0;
                        }
                    });
                } else {
                    for wi in 0..nw {
                        let fm = unsafe { *state.free_mask.get_unchecked(wi) };
                        let g2 = unsafe { *state.load_ge2.get_unchecked(wi) } & fm;
                        let g1 = unsafe { *state.load_ge1.get_unchecked(wi) } & fm;
                        unsafe {
                            *sc.b2.get_unchecked_mut(wi) = g2;
                            *sc.b1.get_unchecked_mut(wi) = g1 & !g2;
                            *sc.b0.get_unchecked_mut(wi) = 0;
                        }
                        if use_dirty && (g1 | g2) != 0 {
                            SearchState::mark_dirty(&mut d4_dirty, wi);
                        }
                    }
                }
                total_d4 = 2 * state.completion_total;
                if total_d4 > target_d4 {
                    break 'd4 PruneDecision::Prune(PruneReason::Fractional);
                }
            }

            let eff_cap = (if code.max_row <= 10 {
                code.max_row.max(8)
            } else {
                8
            })
            .min(12);
            let max_passes = if target_d4 == total_d4 { 1usize } else { 2usize };
            let max_att = 40i64;
            let mut attempts = 0i64;

            let mut forbid_list = [0u32; 64];
            let mut visited_list = [0u32; 16];
            let mut b1_rows = [0u32; BUCKET_CAP];
            let mut b2_rows = [0u32; BUCKET_CAP];
            let mut b3_rows = [0u32; BUCKET_CAP];
            let mut b4_rows = [0u32; BUCKET_CAP];

            for pass in 0..max_passes {
                let mut progressed = false;
                let mut b1_len = 0usize;
                let mut b2_len = 0usize;
                let mut b3_len = 0usize;
                let mut b4_len = 0usize;

                for deg in state.minavail..=max_deg {
                    let mut k = unsafe { *state.head.get_unchecked(deg) };
                    while k >= 0 {
                        let k_idx = k as usize;
                        let row = unsafe { *state.ids.get_unchecked(k_idx) } as usize;
                        k = unsafe { *state.next.get_unchecked(k_idx) };
                        if dead_tight_len > 0 && sparse_any_hit(code, state, &sc.dead_tight, row) {
                            continue;
                        }
                        let ov_cnt = sparse_popcnt(code, state, &sc.b2, row);
                        if ov_cnt == 0 {
                            collect_avail(code, state, row, &mut row_sites);
                            for &q_u32 in &row_sites {
                                let q = q_u32 as usize;
                                let lv = sparse_d4_get_level(&sc.b0, &sc.b1, &sc.b2, q);
                                sparse_d4_set_level(&mut sc.b0, &mut sc.b1, &mut sc.b2, q, lv + 1);
                                if use_dirty {
                                    SearchState::mark_dirty(&mut d4_dirty, q >> 6);
                                }
                            }
                            total_d4 += 1;
                            progressed = true;
                            if total_d4 > target_d4 {
                                break 'd4 PruneDecision::Prune(PruneReason::Fractional);
                            }
                        } else if ov_cnt == 1 {
                            if b1_len < BUCKET_CAP {
                                b1_rows[b1_len] = row as u32;
                                b1_len += 1;
                            }
                        } else if ov_cnt == 2 {
                            if b2_len < BUCKET_CAP {
                                b2_rows[b2_len] = row as u32;
                                b2_len += 1;
                            }
                        } else if ov_cnt == 3 {
                            if b3_len < BUCKET_CAP {
                                b3_rows[b3_len] = row as u32;
                                b3_len += 1;
                            }
                        } else if ov_cnt <= eff_cap {
                            if b4_len < BUCKET_CAP {
                                b4_rows[b4_len] = row as u32;
                                b4_len += 1;
                            }
                        }
                    }
                }

                let mut rem_alive = (b1_len + b2_len + b3_len + b4_len) as i64;
                let stop_bound = if pass == 0 { target_d4 - 1 } else { target_d4 };
                let rem_passes_mult = (max_passes - pass) as i64;

                let buckets: [&[u32]; 4] = [
                    &b1_rows[..b1_len],
                    &b2_rows[..b2_len],
                    &b3_rows[..b3_len],
                    &b4_rows[..b4_len],
                ];

                'bucket_sp: for b_slice in buckets {
                    for &row_u32 in b_slice {
                        if attempts >= max_att {
                            break 'bucket_sp;
                        }
                        let rem_cap = (max_att - attempts).min(rem_alive * rem_passes_mult);
                        if total_d4 + rem_cap < stop_bound {
                            break 'bucket_sp;
                        }
                        rem_alive -= 1;

                        let row = row_u32 as usize;
                        if dead_tight_len > 0 && sparse_any_hit(code, state, &sc.dead_tight, row) {
                            continue;
                        }

                        // Cond D4-7a: ALWAYS recompute `ov` FRESH!
                        collect_avail(code, state, row, &mut row_sites);
                        let mut ov_sites = [0u32; 12];
                        let mut ov_len = 0usize;
                        let mut ov_overflow = false;
                        for &q_u32 in &row_sites {
                            if sparse_bit_get(&sc.b2, q_u32 as usize) {
                                if ov_len < eff_cap {
                                    ov_sites[ov_len] = q_u32;
                                    ov_len += 1;
                                } else {
                                    ov_overflow = true;
                                    break;
                                }
                            }
                        }
                        if ov_overflow {
                            continue;
                        }
                        if ov_len == 0 {
                            for &q_u32 in &row_sites {
                                let q = q_u32 as usize;
                                let lv = sparse_d4_get_level(&sc.b0, &sc.b1, &sc.b2, q);
                                sparse_d4_set_level(&mut sc.b0, &mut sc.b1, &mut sc.b2, q, lv + 1);
                                if use_dirty {
                                    SearchState::mark_dirty(&mut d4_dirty, q >> 6);
                                }
                            }
                            total_d4 += 1;
                            progressed = true;
                            if total_d4 > target_d4 {
                                break 'd4 PruneDecision::Prune(PruneReason::Fractional);
                            }
                            continue;
                        }

                        attempts += 1;
                        undo_sites.clear();
                        let mut forbid_len = 0usize;
                        for oi in 0..ov_len {
                            let q0_u32 = ov_sites[oi];
                            let q0 = q0_u32 as usize;
                            unsafe {
                                *sc.forbid.get_unchecked_mut(q0 >> 6) |= 1u64 << (q0 & 63);
                            }
                            if forbid_len < 64 {
                                forbid_list[forbid_len] = q0_u32;
                                forbid_len += 1;
                            }
                        }

                        let mut ok = true;
                        let mut bfs_failed_no_sink = false;
                        'ov_sp: for oi in 0..ov_len {
                            let q0_u32 = ov_sites[oi];
                            let q0 = q0_u32 as usize;

                            // Fused single-pass `vc(q0)` BFS entry (`W8-C1` Fix 2)!
                            let mut bfs: [(u32, u8, i8, u32); MAX_BFS_NODES] =
                                [(0, 0, -1, 0); MAX_BFS_NODES];
                            bfs[0] = (q0_u32, 1, -1, 0);
                            let mut bfs_len = 1usize;
                            let mut bfs_head = 0usize;
                            let mut vis_len = 0usize;
                            let mut sink_hit: Option<(usize, u32)> = None;

                            'bfs_sp: while bfs_head < bfs_len {
                                let (piv_u32, depth, _, _) = bfs[bfs_head];
                                let piv = piv_u32 as usize;
                                let piv_w = piv >> 6;
                                let piv_bit = 1u64 << (piv & 63);
                                let piv_was_tight =
                                    (unsafe { *sc.b2.get_unchecked(piv_w) } & piv_bit) != 0;
                                if piv_was_tight {
                                    unsafe {
                                        *sc.b2.get_unchecked_mut(piv_w) &= !piv_bit;
                                    }
                                }

                                if code.single_word_checks {
                                    for &packed in code.vc_packed(piv) {
                                        let j = (packed >> 6) as usize;
                                        if state.unsatisfied(j) {
                                            continue;
                                        }
                                        let res = sparse_col_at_most_one(code, state, &sc.b2, j);
                                        if res == -1 {
                                            sink_hit = Some((bfs_head, j as u32));
                                            break;
                                        } else if res >= 0
                                            && (depth as usize) < MAX_HOPS_CAP
                                            && bfs_len < MAX_BFS_NODES
                                        {
                                            let u = res as usize;
                                            if !sparse_bit_get(&sc.forbid, u)
                                                && !sparse_bit_get(&sc.visited, u)
                                            {
                                                unsafe {
                                                    *sc.visited.get_unchecked_mut(u >> 6) |=
                                                        1u64 << (u & 63);
                                                }
                                                if vis_len < 16 {
                                                    visited_list[vis_len] = u as u32;
                                                    vis_len += 1;
                                                }
                                                bfs[bfs_len] =
                                                    (u as u32, depth + 1, bfs_head as i8, j as u32);
                                                bfs_len += 1;
                                            }
                                        }
                                    }
                                } else {
                                    for &j_u32 in code.vc(piv) {
                                        let j = j_u32 as usize;
                                        if state.unsatisfied(j) {
                                            continue;
                                        }
                                        let res = sparse_col_at_most_one(code, state, &sc.b2, j);
                                        if res == -1 {
                                            sink_hit = Some((bfs_head, j_u32));
                                            break;
                                        } else if res >= 0
                                            && (depth as usize) < MAX_HOPS_CAP
                                            && bfs_len < MAX_BFS_NODES
                                        {
                                            let u = res as usize;
                                            if !sparse_bit_get(&sc.forbid, u)
                                                && !sparse_bit_get(&sc.visited, u)
                                            {
                                                unsafe {
                                                    *sc.visited.get_unchecked_mut(u >> 6) |=
                                                        1u64 << (u & 63);
                                                }
                                                if vis_len < 16 {
                                                    visited_list[vis_len] = u as u32;
                                                    vis_len += 1;
                                                }
                                                bfs[bfs_len] =
                                                    (u as u32, depth + 1, bfs_head as i8, j_u32);
                                                bfs_len += 1;
                                            }
                                        }
                                    }
                                }

                                // Cond W8-HW-1: Unconditional restore BEFORE checking `sink_hit`!
                                if piv_was_tight {
                                    unsafe {
                                        *sc.b2.get_unchecked_mut(piv_w) |= piv_bit;
                                    }
                                }
                                if sink_hit.is_some() {
                                    break 'bfs_sp;
                                }
                                bfs_head += 1;
                            }

                            for vi in 0..vis_len {
                                let u = visited_list[vi] as usize;
                                unsafe {
                                    *sc.visited.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
                                }
                            }

                            let Some((mut cur, sink_j)) = sink_hit else {
                                ok = false;
                                bfs_failed_no_sink = true;
                                break 'ov_sp;
                            };

                            // Fast 1-hop commit (`cur == 0`)!
                            if cur == 0 {
                                let j = sink_j as usize;
                                for &u_u32 in code.hr(j) {
                                    let u = u_u32 as usize;
                                    if u == q0 || state.is_forbidden(u) {
                                        continue;
                                    }
                                    let lv = sparse_d4_get_level(&sc.b0, &sc.b1, &sc.b2, u);
                                    undo_sites.push((u_u32, lv));
                                    sparse_d4_set_level(
                                        &mut sc.b0,
                                        &mut sc.b1,
                                        &mut sc.b2,
                                        u,
                                        lv + 1,
                                    );
                                    if use_dirty {
                                        SearchState::mark_dirty(&mut d4_dirty, u >> 6);
                                    }
                                }
                                continue;
                            }

                            let mut steps: [(u32, u32, u32); 6] = [(0, u32::MAX, 0); 6];
                            let mut slen = 0usize;
                            steps[slen] = (bfs[cur].0, u32::MAX, sink_j);
                            slen += 1;
                            while bfs[cur].2 >= 0 {
                                let p_idx = bfs[cur].2 as usize;
                                steps[slen] = (bfs[p_idx].0, bfs[cur].0, bfs[cur].3);
                                slen += 1;
                                cur = p_idx;
                            }

                            chain_undo.clear();
                            let mut chain_ok = true;
                            for si in (0..slen).rev() {
                                let (piv_u32, npiv_u32, cj_u32) = steps[si];
                                let piv = piv_u32 as usize;
                                let npiv = npiv_u32 as usize;
                                let cj = cj_u32 as usize;
                                for &u_u32 in code.hr(cj) {
                                    let u = u_u32 as usize;
                                    if u == piv || u == npiv || state.is_forbidden(u) {
                                        continue;
                                    }
                                    if sparse_bit_get(&sc.b2, u) {
                                        chain_ok = false;
                                        break;
                                    }
                                }
                                if !chain_ok {
                                    break;
                                }
                                for &u_u32 in code.hr(cj) {
                                    let u = u_u32 as usize;
                                    if u == piv || u == npiv || state.is_forbidden(u) {
                                        continue;
                                    }
                                    let lv = sparse_d4_get_level(&sc.b0, &sc.b1, &sc.b2, u);
                                    chain_undo.push((u_u32, lv));
                                    sparse_d4_set_level(
                                        &mut sc.b0,
                                        &mut sc.b1,
                                        &mut sc.b2,
                                        u,
                                        lv + 1,
                                    );
                                    if use_dirty {
                                        SearchState::mark_dirty(&mut d4_dirty, u >> 6);
                                    }
                                }
                            }

                            if !chain_ok {
                                for &(u_u32, prev_lv) in chain_undo.iter().rev() {
                                    sparse_d4_set_level(
                                        &mut sc.b0,
                                        &mut sc.b1,
                                        &mut sc.b2,
                                        u_u32 as usize,
                                        prev_lv,
                                    );
                                }
                                ok = false;
                                break 'ov_sp;
                            }
                            undo_sites.extend_from_slice(&chain_undo);
                            for si in 0..slen {
                                let npiv_u32 = steps[si].1;
                                if npiv_u32 != u32::MAX {
                                    let np = npiv_u32 as usize;
                                    if !sparse_bit_get(&sc.forbid, np) {
                                        unsafe {
                                            *sc.forbid.get_unchecked_mut(np >> 6) |=
                                                1u64 << (np & 63);
                                        }
                                        if forbid_len < 64 {
                                            forbid_list[forbid_len] = npiv_u32;
                                            forbid_len += 1;
                                        }
                                    }
                                }
                            }
                        }

                        // Step 5: `!any_hit(A_r \ ov_sites, &b2)` (using `ov_sites[..ov_len]`)!
                        if ok {
                            for &q_u32 in &row_sites {
                                if !ov_sites[..ov_len].contains(&q_u32)
                                    && sparse_bit_get(&sc.b2, q_u32 as usize)
                                {
                                    ok = false;
                                    break;
                                }
                            }
                        }

                        // Clear `forbid` via `forbid_list` (`[u32; 64]`, Cond D4-5)!
                        for fi in 0..forbid_len {
                            let u = forbid_list[fi] as usize;
                            unsafe {
                                *sc.forbid.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
                            }
                        }

                        if ok {
                            for &q_u32 in &row_sites {
                                if !ov_sites[..ov_len].contains(&q_u32) {
                                    let q = q_u32 as usize;
                                    let lv = sparse_d4_get_level(&sc.b0, &sc.b1, &sc.b2, q);
                                    sparse_d4_set_level(
                                        &mut sc.b0,
                                        &mut sc.b1,
                                        &mut sc.b2,
                                        q,
                                        lv + 1,
                                    );
                                    if use_dirty {
                                        SearchState::mark_dirty(&mut d4_dirty, q >> 6);
                                    }
                                }
                            }
                            total_d4 += 1;
                            progressed = true;
                            if total_d4 > target_d4 {
                                break 'd4 PruneDecision::Prune(PruneReason::Fractional);
                            }
                        } else {
                            for &(u_u32, prev_lv) in undo_sites.iter().rev() {
                                sparse_d4_set_level(
                                    &mut sc.b0,
                                    &mut sc.b1,
                                    &mut sc.b2,
                                    u_u32 as usize,
                                    prev_lv,
                                );
                            }
                            if ov_len == 1 && bfs_failed_no_sink && dead_tight_len < 64 {
                                let q0_u32 = ov_sites[0];
                                let q0 = q0_u32 as usize;
                                if !sparse_bit_get(&sc.dead_tight, q0) {
                                    unsafe {
                                        *sc.dead_tight.get_unchecked_mut(q0 >> 6) |=
                                            1u64 << (q0 & 63);
                                    }
                                    dead_tight_list[dead_tight_len] = q0_u32;
                                    dead_tight_len += 1;
                                }
                            }
                        }
                    }
                }

                if !progressed || attempts >= max_att {
                    break;
                }
            }

            // Optional `A9a-Polish` (`Cond W6-ALG-A9`, `Cond D4-4`)!
            if enable_a9_polish && a9_blk_syn != 0 {
                let mut blk_max = [0u8; 64];
                for wi in 0..nw {
                    let mut m = unsafe {
                        *sc.b2.get_unchecked(wi)
                            | *sc.b1.get_unchecked(wi)
                            | *sc.b0.get_unchecked(wi)
                    };
                    let base = wi << 6;
                    while m != 0 {
                        let q = base + (m.trailing_zeros() as usize);
                        m &= m - 1;
                        let bk = unsafe { *a9_block_of.get_unchecked(q) };
                        if bk < 64 && ((a9_blk_syn >> bk) & 1) != 0 {
                            let lv = sparse_d4_get_level(&sc.b0, &sc.b1, &sc.b2, q);
                            if lv > blk_max[bk as usize] {
                                blk_max[bk as usize] = lv;
                            }
                        }
                    }
                }
                let mut polish_bonus = 0i64;
                let mut syn = a9_blk_syn;
                while syn != 0 {
                    let bk = syn.trailing_zeros() as usize;
                    syn &= syn - 1;
                    polish_bonus += (4 - blk_max[bk]) as i64;
                }
                if total_d4 + polish_bonus > target_d4 {
                    break 'd4 PruneDecision::Prune(PruneReason::Fractional);
                }
            }

            // 4-Popcount `Top-b` & `RC-0` over `d4_dirty` (`bitboard_words <= 128`) or `0..nw`!
            let mut p2 = 0i64;
            let mut p1 = 0i64;
            let mut p0 = 0i64;
            let mut p10 = 0i64;
            if use_dirty {
                d4_dirty.for_each_word(|wi| {
                    let w2 = unsafe { *sc.b2.get_unchecked(wi) };
                    let w1 = unsafe { *sc.b1.get_unchecked(wi) };
                    let w0 = unsafe { *sc.b0.get_unchecked(wi) };
                    p2 += w2.count_ones() as i64;
                    p1 += w1.count_ones() as i64;
                    p0 += w0.count_ones() as i64;
                    p10 += (w1 & w0).count_ones() as i64;
                });
            } else {
                for wi in 0..nw {
                    let w2 = unsafe { *sc.b2.get_unchecked(wi) };
                    let w1 = unsafe { *sc.b1.get_unchecked(wi) };
                    let w0 = unsafe { *sc.b0.get_unchecked(wi) };
                    p2 += w2.count_ones() as i64;
                    p1 += w1.count_ones() as i64;
                    p0 += w0.count_ones() as i64;
                    p10 += (w1 & w0).count_ones() as i64;
                }
            }
            let n4 = p2;
            let n3 = p10;
            let n2 = p1 - p10;
            let n1 = p0 - p10;

            let phi_b = top_k_sum_d4(b, n4, n3, n2, n1);
            if phi_b < total_d4 {
                break 'd4 PruneDecision::Prune(PruneReason::Fractional);
            }
            let phi_bm1 = top_k_sum_d4(b - 1, n4, n3, n2, n1);
            if (total_d4 > 4 * (b - 1) || phi_bm1 < total_d4)
                && code.parity.even
                && ((wt + budget) & 1) != 0
            {
                break 'd4 PruneDecision::Prune(PruneReason::Even);
            }

            let need = total_d4 - phi_bm1;
            if need > 4 {
                break 'd4 PruneDecision::Prune(PruneReason::Fractional);
            }
            if PROBE_ONLY {
                let gap = (target_d4 - total_d4).max(0);
                if let Some(g) = out_gap {
                    *g = gap;
                }
                if gap <= snap_max_gap {
                    sc.ensure_probe_words(nw);
                    sc.probe_b0[..nw].copy_from_slice(&sc.b0[..nw]);
                    sc.probe_b1[..nw].copy_from_slice(&sc.b1[..nw]);
                    sc.probe_b2[..nw].copy_from_slice(&sc.b2[..nw]);
                }
                break 'd4 PruneDecision::Continue;
            }
            if need >= 1 {
                let mut alive_cnt = 0usize;
                if use_dirty {
                    let prev_valid = state.u_alive_valid;
                    if prev_valid {
                        state.u_alive_dirty.for_each_and_not_word(&d4_dirty, |wi| {
                            unsafe {
                                *state.u_alive.get_unchecked_mut(wi) = 0;
                            }
                        });
                        state.u_alive_dirty.and_assign(&d4_dirty);
                    } else {
                        state.u_alive_dirty.for_each_word(|wi| {
                            unsafe {
                                *state.u_alive.get_unchecked_mut(wi) = 0;
                            }
                        });
                        state.u_alive_dirty = d4_dirty;
                    }
                    let mut h = state.u_alive_dirty.hi_mask();
                    while h != 0 {
                        let hi = h.trailing_zeros() as usize;
                        h &= h - 1;
                        let mut dm = state.u_alive_dirty.word(hi);
                        let wbase = hi << 6;
                        while dm != 0 {
                            let wi = wbase + (dm.trailing_zeros() as usize);
                            dm &= dm - 1;
                            let w2 = unsafe { *sc.b2.get_unchecked(wi) };
                            let w1 = unsafe { *sc.b1.get_unchecked(wi) };
                            let w0 = unsafe { *sc.b0.get_unchecked(wi) };
                            let d4_m = match need {
                                4 => w2,
                                3 => w2 | (w1 & w0),
                                2 => w2 | w1,
                                _ => w2 | w1 | w0,
                            };
                            let m = if prev_valid {
                                d4_m & unsafe { *state.u_alive.get_unchecked(wi) }
                            } else {
                                d4_m
                            };
                            unsafe {
                                *state.u_alive.get_unchecked_mut(wi) = m;
                            }
                            alive_cnt += m.count_ones() as usize;
                        }
                    }
                } else {
                    let prev_valid = state.u_alive_valid;
                    for wi in 0..nw {
                        let w2 = unsafe { *sc.b2.get_unchecked(wi) };
                        let w1 = unsafe { *sc.b1.get_unchecked(wi) };
                        let w0 = unsafe { *sc.b0.get_unchecked(wi) };
                        let d4_m = match need {
                            4 => w2,
                            3 => w2 | (w1 & w0),
                            2 => w2 | w1,
                            _ => w2 | w1 | w0,
                        };
                        let m = if prev_valid {
                            d4_m & unsafe { *state.u_alive.get_unchecked(wi) }
                        } else {
                            d4_m
                        };
                        unsafe {
                            *state.u_alive.get_unchecked_mut(wi) = m;
                        }
                        alive_cnt += m.count_ones() as usize;
                    }
                }
                if alive_cnt == 0 {
                    break 'd4 PruneDecision::Prune(PruneReason::Fractional);
                }
                state.u_alive_valid = true;
                state.u_alive_count = alive_cnt;
                state.d4_rc0_tight = (target_d4 - total_d4) <= 1;
            }

            // Wave 9 zero-copy `S12-D4 -> S18 -> W9-EA-COMP` snapshot (`#379`/`#380`, `Cond S18-9d`)!
            state.d4_scratch.ensure_words(nw);
            state.d4_scratch.b0[..nw].copy_from_slice(&sc.b0[..nw]);
            state.d4_scratch.b1[..nw].copy_from_slice(&sc.b1[..nw]);
            state.d4_scratch.b2[..nw].copy_from_slice(&sc.b2[..nw]);
            state.d4_scratch.total = total_d4;
            state.d4_valid = true;
            state.d4_pure_row_h = true;

            PruneDecision::Continue
        };

        // Cond D4-5 + Cond D4-7b: Unconditional leak-proof dirty-clear of `b0/b1/b2` & `dead_tight`!
        for di in 0..dead_tight_len {
            let u = dead_tight_list[di] as usize;
            unsafe {
                *sc.dead_tight.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
            }
        }
        if use_dirty {
            d4_dirty.for_each_word(|wi| {
                unsafe {
                    *sc.b0.get_unchecked_mut(wi) = 0;
                    *sc.b1.get_unchecked_mut(wi) = 0;
                    *sc.b2.get_unchecked_mut(wi) = 0;
                }
            });
        } else {
            for wi in 0..nw {
                unsafe {
                    *sc.b0.get_unchecked_mut(wi) = 0;
                    *sc.b1.get_unchecked_mut(wi) = 0;
                    *sc.b2.get_unchecked_mut(wi) = 0;
                }
            }
        }

        sc.row_sites = row_sites;
        sc.undo_sites = undo_sites;
        sc.chain_undo = chain_undo;
        decision
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_s12_d4_dense_nw_w33_v4<const DW: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
) -> PruneDecision {
    unsafe {
        run_s12_d4_dense::<3, DW>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn run_s12_d4_dense_nw_avx512<const DW: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
) -> PruneDecision {
    unsafe {
        run_s12_d4_dense::<2, DW>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn run_s12_d4_dense_nw_avx2<const DW: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
) -> PruneDecision {
    unsafe {
        run_s12_d4_dense::<1, DW>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn run_s12_d4_dense_nw_bmi2<const DW: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
) -> PruneDecision {
    unsafe {
        run_s12_d4_dense::<0, DW>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn run_s12_d4_dense_nw_popcnt<const DW: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
) -> PruneDecision {
    unsafe {
        run_s12_d4_dense::<0, DW>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
        )
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_s12_d4_dense_nw_scalar<const DW: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
) -> PruneDecision {
    unsafe {
        run_s12_d4_dense::<0, DW>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
        )
    }
}

/// Wave 14 `W14-CPU-1d` (`#552`) + Wave 29 (`Astra Max #113`): Per-`DW` 5-tier `#[inline(never)]`
/// `#[target_feature]` dispatch for dense `S12-D4` with runtime `probe_only: bool` (`-50%` L1i)!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_s12_d4_dense_nw_dispatch<const DW: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
    isa_level: IsaLevel,
) -> PruneDecision {
    #[cfg(target_arch = "x86_64")]
    {
        match isa_level {
            IsaLevel::Avx512Vpopcntdq => unsafe {
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512vl",
                    target_feature = "avx512bw",
                    target_feature = "avx512dq",
                    target_feature = "avx512vpopcntdq",
                ))]
                if (state.w33_kernel_flags & crate::state::W33K_V4_D2D4) != 0 {
                    return run_s12_d4_dense_nw_w33_v4::<DW>(
                        code,
                        state,
                        wt,
                        budget,
                        fresh,
                        enable_a9_polish,
                        a9_blk_syn,
                        a9_block_of,
                        out_gap,
                        probe_sc,
                        snap_max_gap,
                        d4_cpu_flags,
                        probe_only,
                    );
                }
                #[cfg(feature = "strict_v3")]
                return run_s12_d4_dense_nw_avx2::<DW>(
                    code,
                    state,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    probe_sc,
                    snap_max_gap,
                    d4_cpu_flags,
                    probe_only,
                );
                #[cfg(not(feature = "strict_v3"))]
                return run_s12_d4_dense_nw_avx512::<DW>(
                    code,
                    state,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    probe_sc,
                    snap_max_gap,
                    d4_cpu_flags,
                    probe_only,
                );
            },
            IsaLevel::Avx2 => unsafe {
                return run_s12_d4_dense_nw_avx2::<DW>(
                    code,
                    state,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    probe_sc,
                    snap_max_gap,
                    d4_cpu_flags,
                    probe_only,
                );
            },
            IsaLevel::PopcntBmi2 => unsafe {
                return run_s12_d4_dense_nw_bmi2::<DW>(
                    code,
                    state,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    probe_sc,
                    snap_max_gap,
                    d4_cpu_flags,
                    probe_only,
                );
            },
            IsaLevel::Popcnt => unsafe {
                return run_s12_d4_dense_nw_popcnt::<DW>(
                    code,
                    state,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    probe_sc,
                    snap_max_gap,
                    d4_cpu_flags,
                    probe_only,
                );
            },
            IsaLevel::Scalar => {}
        }
    }
    let _ = isa_level;
    run_s12_d4_dense_nw_scalar::<DW>(
        code,
        state,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        out_gap,
        probe_sc,
        snap_max_gap,
        d4_cpu_flags,
        probe_only,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_s12_d4_dispatch<const ALLOW_DW40: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    probe_sc: Option<&mut D4SparseScratch>,
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    probe_only: bool,
    isa_level: IsaLevel,
) -> PruneDecision {
    match code.dense_w {
        4 => run_s12_d4_dense_nw_dispatch::<4>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
            isa_level,
        ),
        8 => run_s12_d4_dense_nw_dispatch::<8>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
            isa_level,
        ),
        12 => run_s12_d4_dense_nw_dispatch::<12>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
            isa_level,
        ),
        16 => run_s12_d4_dense_nw_dispatch::<16>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
            isa_level,
        ),
        24 => run_s12_d4_dense_nw_dispatch::<24>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
            isa_level,
        ),
        32 => run_s12_d4_dense_nw_dispatch::<32>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
            isa_level,
        ),
        40 if ALLOW_DW40 => run_s12_d4_dense_nw_dispatch::<40>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
            isa_level,
        ),
        48 if ALLOW_DW40 => run_s12_d4_dense_nw_dispatch::<48>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            out_gap,
            probe_sc,
            snap_max_gap,
            d4_cpu_flags,
            probe_only,
            isa_level,
        ),
        _ => PruneDecision::Continue,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s12_d4_sparse_nw_avx512<const PROBE_ONLY: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    snap_max_gap: i64,
) -> PruneDecision {
    run_s12_d4_sparse::<PROBE_ONLY>(
        code,
        state,
        sc,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        out_gap,
        snap_max_gap,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s12_d4_sparse_nw_avx2<const PROBE_ONLY: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    snap_max_gap: i64,
) -> PruneDecision {
    run_s12_d4_sparse::<PROBE_ONLY>(
        code,
        state,
        sc,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        out_gap,
        snap_max_gap,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s12_d4_sparse_nw_bmi2<const PROBE_ONLY: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    snap_max_gap: i64,
) -> PruneDecision {
    run_s12_d4_sparse::<PROBE_ONLY>(
        code,
        state,
        sc,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        out_gap,
        snap_max_gap,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s12_d4_sparse_nw_popcnt<const PROBE_ONLY: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    snap_max_gap: i64,
) -> PruneDecision {
    run_s12_d4_sparse::<PROBE_ONLY>(
        code,
        state,
        sc,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        out_gap,
        snap_max_gap,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_s12_d4_sparse_nw_scalar<const PROBE_ONLY: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    snap_max_gap: i64,
) -> PruneDecision {
    run_s12_d4_sparse::<PROBE_ONLY>(
        code,
        state,
        sc,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        out_gap,
        snap_max_gap,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_s12_d4_sparse_nw_dispatch<const PROBE_ONLY: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    out_gap: Option<&mut i64>,
    snap_max_gap: i64,
    isa_level: IsaLevel,
) -> PruneDecision {
    #[cfg(target_arch = "x86_64")]
    {
        match isa_level {
            IsaLevel::Avx512Vpopcntdq => unsafe {
                return run_s12_d4_sparse_nw_avx512::<PROBE_ONLY>(
                    code,
                    state,
                    sc,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    snap_max_gap,
                );
            },
            IsaLevel::Avx2 => unsafe {
                return run_s12_d4_sparse_nw_avx2::<PROBE_ONLY>(
                    code,
                    state,
                    sc,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    snap_max_gap,
                );
            },
            IsaLevel::PopcntBmi2 => unsafe {
                return run_s12_d4_sparse_nw_bmi2::<PROBE_ONLY>(
                    code,
                    state,
                    sc,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    snap_max_gap,
                );
            },
            IsaLevel::Popcnt => unsafe {
                return run_s12_d4_sparse_nw_popcnt::<PROBE_ONLY>(
                    code,
                    state,
                    sc,
                    wt,
                    budget,
                    fresh,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                    out_gap,
                    snap_max_gap,
                );
            },
            IsaLevel::Scalar => {}
        }
    }
    let _ = isa_level;
    run_s12_d4_sparse_nw_scalar::<PROBE_ONLY>(
        code,
        state,
        sc,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        out_gap,
        snap_max_gap,
    )
}

/// Wave 11/12/14 `W11-S23-HW` / `W11-S24-HW` / `W14-CPU-1d/2c` (`Cond S23-3`, `Cond S23-8e`, `Cond S42-1/5a`):
/// Zero-TLS, per-`DW` outlined `S12-D4` gap-only probe! Caller hoists `with_d4_sparse_scratch` ONCE.
/// Reads `state.{free_mask, head, ids, next, minavail, load_ge1, load_ge2, completion_total}`, skips
/// `u_alive` & `d4_scratch` writebacks completely, populates `sc.probe_b0/b1/b2` whenever
/// `0 <= gap4 <= snap_max_gap` (`4` W12/W13, `6`/`8` W14; leaving `sc.b0/b1/b2` zeroed!), and returns
/// `None` on prune else `Some((4 * budget - total_d4).max(0))`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn probe_d4_gap_only<const ALLOW_DW40: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    snap_max_gap: i64,
    d4_cpu_flags: u8,
    isa_level: IsaLevel,
) -> Option<i64> {
    if budget == 0 || state.unsat_count == 0 {
        return Some(0);
    }
    let mut gap: i64 = 0;
    let is_dense = code.m <= (u16::MAX as usize)
        && (matches!(code.dense_w, 4 | 8 | 12 | 16 | 24 | 32)
            || (ALLOW_DW40 && matches!(code.dense_w, 40 | 48)));
    let dec = if is_dense {
        run_s12_d4_dispatch::<ALLOW_DW40>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            Some(&mut gap),
            Some(sc),
            snap_max_gap,
            d4_cpu_flags,
            true,
            isa_level,
        )
    } else {
        run_s12_d4_sparse_nw_dispatch::<true>(
            code,
            state,
            sc,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            Some(&mut gap),
            snap_max_gap,
            isa_level,
        )
    };
    if matches!(dec, PruneDecision::Continue) {
        Some(gap)
    } else {
        None
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn w29_d4p_probe<const ALLOW_DW40: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut D4SparseScratch,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    d4_cpu_flags: u8,
    isa_level: IsaLevel,
) -> (PruneDecision, Option<i64>) {
    if budget == 0 || state.unsat_count == 0 {
        return (PruneDecision::Continue, None);
    }
    let mut gap4 = i64::MAX;
    let blk_syn = state.blk_syn;
    let dense = code.m <= (u16::MAX as usize)
        && (matches!(code.dense_w, 4 | 8 | 12 | 16 | 24 | 32)
            || (ALLOW_DW40 && matches!(code.dense_w, 40 | 48)));
    let decision = if dense {
        run_s12_d4_dispatch::<ALLOW_DW40>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            blk_syn,
            &code.a9_block_of,
            Some(&mut gap4),
            Some(&mut *sc),
            8,
            d4_cpu_flags,
            true,
            isa_level,
        )
    } else {
        run_s12_d4_sparse_nw_dispatch::<true>(
            code,
            state,
            sc,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            blk_syn,
            &code.a9_block_of,
            Some(&mut gap4),
            8,
            isa_level,
        )
    };
    let snapshot_gap = if matches!(&decision, PruneDecision::Continue) && (0..=6).contains(&gap4) {
        Some(gap4)
    } else {
        None
    };
    (decision, snapshot_gap)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w29_d4_prescreen(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    enable_s87: bool,
    d4_cpu_flags: u8,
    isa_level: IsaLevel,
) -> PruneDecision {
    let allow_hi_dw = matches!(isa_level, IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2);
    with_d4_sparse_scratch(|sc| {
        let (dec, snap_gap) = if allow_hi_dw {
            w29_d4p_probe::<true>(
                code,
                state,
                sc,
                wt,
                budget,
                fresh,
                enable_a9_polish,
                d4_cpu_flags,
                isa_level,
            )
        } else {
            w29_d4p_probe::<false>(
                code,
                state,
                sc,
                wt,
                budget,
                fresh,
                enable_a9_polish,
                d4_cpu_flags,
                isa_level,
            )
        };
        if !matches!(dec, PruneDecision::Continue) {
            return dec;
        }
        if let Some(gap4) = snap_gap {
            let nw = code.n_words;
            if enable_s87
                && code.s87_active
                && sc.probe_b0.len() >= nw
                && sc.probe_b1.len() >= nw
                && sc.probe_b2.len() >= nw
            {
                let total_d4 = 4 * (budget as i64) - gap4;
                if super::s18_tightker::probe_d4_s87_refutes(
                    code,
                    state,
                    &sc.probe_b0[..nw],
                    &sc.probe_b1[..nw],
                    &sc.probe_b2[..nw],
                    total_d4,
                    wt,
                    budget,
                ) {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            }
        }
        PruneDecision::Continue
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_s12_d4_sparse_isa(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    isa_level: IsaLevel,
) -> PruneDecision {
    D4_SPARSE.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc: &mut D4SparseScratch = &mut *sc_guard;
        run_s12_d4_sparse_nw_dispatch::<false>(
            code,
            state,
            sc,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            None,
            0,
            isa_level,
        )
    })
}

/// Outlined `S12-D4` entry point with per-`DW` 5-tier runtime `IsaLevel` `#[target_feature]` dispatch!
/// `W12-CPU-2` + `W14-CPU-1d`: `#[cold]` removed, each `DW` outlined `#[inline(never)]` for L1i-hot `-O3` AVX-512 codegen.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s12_d4(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    isa_level: IsaLevel,
) -> PruneDecision {
    run_s12_d4_w23(
        code,
        state,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        false,
        isa_level,
    )
}

/// Wave 23 `W23-CPU-3` (`Cond W23-CPU-3a`): `S12-D4` entry point with optional L1d `hr_fixed` BFS.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s12_d4_w23(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    use_w23_fixed: bool,
    isa_level: IsaLevel,
) -> PruneDecision {
    run_s12_d4_w25d(
        code,
        state,
        wt,
        budget,
        fresh,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
        u8::from(use_w23_fixed),
        isa_level,
    )
}

/// `W25-CPU-Deep-Final` Module `M6` (`G06-2`): `S12-D4` entry point (`d4_cpu_flags`: bit 0=`w23_cpu`, bit 1=`w25d_m6_d4j`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s12_d4_w25d(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    fresh: bool,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    d4_cpu_flags: u8,
    isa_level: IsaLevel,
) -> PruneDecision {
    if budget == 0 || state.unsat_count == 0 {
        return PruneDecision::Continue;
    }
    let allow_hi_dw = matches!(isa_level, IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2);
    let is_dense = code.m <= (u16::MAX as usize)
        && (matches!(code.dense_w, 4 | 8 | 12 | 16 | 24 | 32)
            || (allow_hi_dw && matches!(code.dense_w, 40 | 48)));
    if !is_dense {
        return run_s12_d4_sparse_isa(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            isa_level,
        );
    }
    if allow_hi_dw {
        run_s12_d4_dispatch::<true>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            None,
            None,
            0,
            d4_cpu_flags,
            false,
            isa_level,
        )
    } else {
        run_s12_d4_dispatch::<false>(
            code,
            state,
            wt,
            budget,
            fresh,
            enable_a9_polish,
            a9_blk_syn,
            a9_block_of,
            None,
            None,
            0,
            d4_cpu_flags,
            false,
            isa_level,
        )
    }
}

#[cfg(test)]
mod dense_d4_rewrite_tests {
    use super::*;

    #[inline(always)]
    unsafe fn check_case<const Q: usize, const W: usize>(
        row: &[u64; W],
        tight: &[u64; W],
    ) {
        let mut expected = Vec::new();
        for q in 0..64 * W {
            let bit = 1u64 << (q & 63);
            if row[q >> 6] & tight[q >> 6] & bit != 0 {
                expected.push(q as u16);
            }
        }

        let col = match expected.as_slice() {
            [] => -1,
            [q] => i32::from(*q),
            _ => -2,
        };
        assert_eq!(unsafe { d4_any::<Q, W>(row, tight) }, !expected.is_empty());
        assert_eq!(unsafe { d4_col::<Q, W>(row, tight) }, col);

        for cap in 0usize..=17 {
            let mut sites = [u16::MAX; 16];
            let got = unsafe { d4_over::<Q, W>(row, tight, cap, &mut sites) };
            let limit = cap.min(16);
            assert_eq!(got, (expected.len() <= limit).then_some(expected.len()));

            let written = expected.len().min(limit);
            assert_eq!(&sites[..written], &expected[..written]);
            for &unused in &sites[written..] {
                assert_eq!(unused, u16::MAX);
            }

            if let Some(n) = got {
                let mut rebuilt = [0u64; W];
                for &q in &sites[..n] {
                    let site = usize::from(q);
                    rebuilt[site >> 6] |= 1u64 << (site & 63);
                }
                for w in 0..W {
                    assert_eq!(rebuilt[w], row[w] & tight[w]);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn predicate_cases<const Q: usize, const W: usize>() {
        let row = [u64::MAX; W];
        let mut tight = [0u64; W];
        unsafe { check_case::<Q, W>(&row, &tight) };

        for w in 0..W {
            tight[w] = 1u64 << 63;
            unsafe { check_case::<Q, W>(&row, &tight) };
            tight[w] |= 1;
            unsafe { check_case::<Q, W>(&row, &tight) };
            tight[w] = 0;
        }

        // Same bit position in two different words.
        tight[0] = 1;
        tight[W - 1] = 1;
        unsafe { check_case::<Q, W>(&row, &tight) };

        // Every intersection size from 1 to 17, spread across words.
        tight = [0; W];
        for i in 0..17 {
            tight[i % W] |= 1u64 << (63 - i);
            unsafe { check_case::<Q, W>(&row, &tight) };
        }

        let a = [0xaaaa_aaaa_aaaa_aaaau64; W];
        let b = [0x5555_5555_5555_5555u64; W];
        unsafe { check_case::<Q, W>(&a, &b) };
    }

    macro_rules! feature_test {
        ($name:ident, $q:literal, $features:literal) => {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = $features)]
            unsafe fn $name<const W: usize>() {
                unsafe { predicate_cases::<$q, W>() }
            }
        };
    }

    feature_test!(pc, 0, "popcnt");
    feature_test!(bmi, 0, "bmi1,bmi2,popcnt");
    feature_test!(ymm, 1, "avx2,bmi1,bmi2,popcnt");
    feature_test!(zmm, 2, "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt");

    fn chain_cases<const W: usize>() {
        // Pivots 1 and 65 are tight. Site 130 is shared by both rows.
        let piv_bit = 2u64;
        let shared = 4u64;
        let blocked = 8u64;
        let side = 16u64;

        let mut fm = [0u64; W];
        let mut edge = [0u64; W];
        let mut sink = [0u64; W];
        fm[..3].copy_from_slice(&[piv_bit | side, piv_bit, shared]);
        edge[..3].copy_from_slice(&[piv_bit, piv_bit, shared | blocked]);
        sink[..3].copy_from_slice(&[side, piv_bit, shared | blocked]);

        for start_at_three in [false, true] {
            let mut base = ([0u64; W], [0u64; W], [0u64; W]);
            base.0[2] = if start_at_three { shared } else { 0 };
            base.1[2] = shared;
            base.2[..2].copy_from_slice(&[piv_bit, piv_bit]);

            let (mut t0, mut t1, mut t2) = base;
            assert!(d4_dense_chain_step(
                &edge, &fm, 1, 65, &mut t0, &mut t1, &mut t2,
            ));
            let after_edge = (t0, t1, t2);
            let ok = d4_dense_chain_step(
                &sink, &fm, 65, u32::MAX, &mut t0, &mut t1, &mut t2,
            );
            assert_eq!(ok, !start_at_three);

            if start_at_three {
                // The edge changed the trial. The failing sink writes no
                // words, including the earlier word containing `side`.
                assert_ne!(after_edge, base);
                assert_eq!((t0, t1, t2), after_edge);
                assert_eq!(t2[2], shared);
            } else {
                let mut expected = ([0u64; W], [0u64; W], [0u64; W]);
                expected.0[0] = side;
                expected.2[..3].copy_from_slice(&[piv_bit, piv_bit, shared]);
                assert_eq!((t0, t1, t2), expected);
            }
        }
    }

    fn width<const W: usize>() {
        assert!(matches!(W, 4 | 8 | 12 | 16 | 24 | 32 | 40 | 48));
        chain_cases::<W>();
        unsafe { predicate_cases::<0, W>() };

        #[cfg(target_arch = "x86_64")]
        {
            if !std::is_x86_feature_detected!("popcnt") {
                return;
            }
            unsafe { pc::<W>() };
            if !std::is_x86_feature_detected!("bmi1")
                || !std::is_x86_feature_detected!("bmi2")
            {
                return;
            }
            unsafe { bmi::<W>() };
            if !std::is_x86_feature_detected!("avx2") {
                return;
            }
            unsafe { ymm::<W>() };
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vpopcntdq")
            {
                unsafe { zmm::<W>() };
            }
        }
    }

    #[test]
    fn dense_widths_predicates_and_chains() {
        width::<4>();
        width::<8>();
        width::<12>();
        width::<16>();
        width::<24>();
        width::<32>();
        width::<40>();
        width::<48>();
    }

    fn fixed_hits(slots: &[u16], tight: &[u64]) -> Vec<u16> {
        let mut hits = Vec::new();
        for &q in slots {
            let site = usize::from(q);
            if tight[site >> 6] & (1u64 << (site & 63)) != 0 {
                hits.push(q);
            }
        }
        hits
    }

    #[test]
    fn fixed_rows_order_collisions_and_padding() {
        const N: usize = 1473;
        let mut f8 = [N as u16; 8];
        let mut f10 = [N as u16; 10];
        f8[..2].copy_from_slice(&[2, 65]);
        f10[..2].copy_from_slice(&[2, 65]);

        let mut row = [0u64; 24];
        row[0] = 1 << 2;
        row[1] = 1 << 1;

        for selection in 0..4 {
            let mut tight = [0u64; 24];
            if selection & 1 != 0 {
                tight[0] = row[0];
            }
            if selection & 2 != 0 {
                tight[1] = row[1];
            }
            let want = [-1, 2, 65, -2][selection];
            assert_eq!(p0::sparse_fixed_col_at_most_one::<8>(&f8, &tight), want);
            assert_eq!(p0::sparse_fixed_col_at_most_one::<10>(&f10, &tight), want);
        }

        let mut sites = [0u16; 16];
        assert_eq!(unsafe { d4_over::<0, 24>(&row, &row, 8, &mut sites) }, Some(2));
        assert_eq!(&sites[..2], &[2, 65]);

        f8.swap(0, 1);
        assert_eq!(fixed_hits(&f8, &row), vec![65, 2]);

        // Isolate the dependence of the unguarded scans on a clear sentinel.
        let mut padding_only = [0u64; 24];
        padding_only[N >> 6] = 1u64 << (N & 63);
        assert_eq!(fixed_hits(&f8, &padding_only), vec![N as u16; 6]);
        assert_eq!(
            unsafe { d4_over::<0, 24>(&row, &padding_only, 8, &mut sites) },
            Some(0),
        );
    }

    #[test]
    fn d4p_s87_five_bin_and_empty_probe_stale_plane_guard() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;

        let n = 24usize;
        let checks = vec![BitVec::from_support(n, &[0, 1]).unwrap()];
        let stabilizers = vec![BitVec::from_support(n, &[2, 3]).unwrap()];
        let prob = SectorProblem {
            label: "d4p_s87_fixture".to_string(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers,
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let mut code = CsrCode::from_sector_problem(&prob).expect("csr");
        code.s87_active = true;
        code.s87_k_groups = 2;
        code.s87_ker_len = 1;
        code.s87_ker_masks = vec![0u32].into_boxed_slice();
        code.s87_covers_all_n = true;
        code.s87_group_mask = vec![0x000F_FFu64, 0xFFF0_00u64];

        let mut state = SearchState::new(&code, 24);
        state.free_mask[0] = 0x00FF_FFFFu64;
        state.sw = 1;
        state.unsat_count = 1;
        let b0 = [0u64];
        let b1 = [0u64];
        let b2 = [0x000F_FFu64];

        // 12 load-4 sites in group 0 + 12 load-0 sites in group 1: unrestricted top-12 sum is 48,
        // so D4 alone cannot prune at b=12, total_d4=48. Requiring odd parity in both groups caps
        // any valid completion at 11*4 + 1*0 = 44 < 48 -> refuted!
        state.s87_syn = 0b11;
        assert!(crate::protocols::s18_tightker::probe_d4_s87_refutes(
            &code, &state, &b0, &b1, &b2, 48, 2, 12,
        ));
        // Even-even parity allows 12 from group 0 (sum 48 >= 48) -> must NOT refute!
        state.s87_syn = 0b00;
        assert!(!crate::protocols::s18_tightker::probe_d4_s87_refutes(
            &code, &state, &b0, &b1, &b2, 48, 2, 12,
        ));

        // Stale-plane guard: prime TLS probe_b* with a refuting snapshot and verify empty-probe
        // early exits (budget == 0 and unsat_count == 0) return Continue without reading it.
        state.s87_syn = 0b11;
        with_d4_sparse_scratch(|sc| {
            sc.ensure_probe_words(1);
            sc.probe_b0[0] = b0[0];
            sc.probe_b1[0] = b1[0];
            sc.probe_b2[0] = b2[0];
        });
        assert!(matches!(
            run_w29_d4_prescreen(&code, &mut state, 2, 0, true, false, true, 0, IsaLevel::Scalar),
            PruneDecision::Continue
        ));
        state.unsat_count = 0;
        state.sw = 0;
        assert!(matches!(
            run_w29_d4_prescreen(&code, &mut state, 2, 12, true, false, true, 0, IsaLevel::Scalar),
            PruneDecision::Continue
        ));
    }

    #[test]
    fn lp4_d4_zmm12_16_bit_exact_vs_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vpopcntdq")
                && std::is_x86_feature_detected!("avx2"))
            {
                return;
            }
            use qedist_core::algebra::BitVec;
            use qedist_core::code::Sector;
            use qedist_core::lp::SectorProblem;

            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            let mut rng = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };

            // Test BOTH `DW = 12, w = 10` (`n = 640`, `m = 320`, `m * 12 * 8 = 30.7 KiB > 22 KiB`)
            // and `DW = 16, w = 8` (`n = 994`, `m = 497`, `m * 16 * 8 = 63.6 KiB > 22 KiB`)!
            for (n, m, row_w) in [(640usize, 320usize, 10usize), (994usize, 497usize, 8usize)] {
                let mut checks = Vec::with_capacity(m);
                for r in 0..m {
                    let mut sup = Vec::with_capacity(row_w);
                    let mut x = (r * 17 + 3) % n;
                    while sup.len() < row_w {
                        if !sup.contains(&x) {
                            sup.push(x);
                        }
                        x = (x + 1 + ((rng() as usize) % 29)) % n;
                    }
                    sup.sort_unstable();
                    checks.push(BitVec::from_support(n, &sup).unwrap());
                }
                let prob = SectorProblem {
                    label: format!("lp4_d4_{n}_{row_w}"),
                    sector: Sector::X,
                    n,
                    checks,
                    stabilizers: Vec::new(),
                    anchor_site: 0,
                    stripes: Vec::new(),
                    fiber: 0,
                    period: 1,
                    generators: Vec::new(),
                };
                let code = CsrCode::from_sector_problem(&prob).expect("csr");
                assert!(matches!(code.dense_w, 12 | 16));
                assert!(matches!(code.hr_fixed_slot, 8 | 10));

                for trial in 0..20usize {
                    let flips = 2 + (trial % 5);
                    let mut flip_sites = Vec::with_capacity(flips);
                    for _ in 0..flips {
                        flip_sites.push((rng() as usize) % n);
                    }
                    let fresh = (trial & 1) == 0;
                    let mk_st = || {
                        let mut st = SearchState::new(&code, 40);
                        for &q in &flip_sites {
                            if !st.is_forbidden(q) && !st.selected.get(q) {
                                st.flip_add(&code, q, false);
                            }
                        }
                        if !fresh && st.sw != 0 {
                            let mut tot2 = 0i64;
                            for ui in 0..st.unsat_count.min(40) {
                                let r = st.ids[ui] as usize;
                                let mut hit = false;
                                for &q16 in code.hr_u16(r) {
                                    let q = q16 as usize;
                                    if (st.load_ge2[q >> 6] >> (q & 63)) & 1 != 0 {
                                        hit = true;
                                        break;
                                    }
                                }
                                if !hit {
                                    for &q16 in code.hr_u16(r) {
                                        let q = q16 as usize;
                                        let bit = 1u64 << (q & 63);
                                        if (st.load_ge1[q >> 6] & bit) != 0 {
                                            st.load_ge2[q >> 6] |= bit;
                                        } else {
                                            st.load_ge1[q >> 6] |= bit;
                                        }
                                    }
                                    tot2 += 1;
                                }
                            }
                            st.completion_total = tot2;
                            st.completion_denom = 2;
                            st.used_bitboard_d2 = true;
                        }
                        st
                    };
                    let mut st_ref = mk_st();
                    if st_ref.sw == 0 {
                        continue;
                    }
                    let mut st_zmm = mk_st();
                    let budget = 8 + (trial % 12);
                    let d_ref = run_s12_d4_w25d(
                        &code,
                        &mut st_ref,
                        flips,
                        budget,
                        fresh,
                        false,
                        0,
                        &[],
                        1, // w23_cpu only (scalar fixed)
                        IsaLevel::Avx512Vpopcntdq,
                    );
                    let d_zmm = run_s12_d4_w25d(
                        &code,
                        &mut st_zmm,
                        flips,
                        budget,
                        fresh,
                        false,
                        0,
                        &[],
                        5, // w23_cpu | lpd4zmm
                        IsaLevel::Avx512Vpopcntdq,
                    );
                    assert_eq!(format!("{d_ref:?}"), format!("{d_zmm:?}"), "n={n} trial={trial}");
                    assert_eq!(st_ref.d4_valid, st_zmm.d4_valid, "n={n} trial={trial}");
                    if st_ref.d4_valid {
                        assert_eq!(st_ref.d4_scratch.total, st_zmm.d4_scratch.total);
                        assert_eq!(st_ref.d4_scratch.b0, st_zmm.d4_scratch.b0);
                        assert_eq!(st_ref.d4_scratch.b1, st_zmm.d4_scratch.b1);
                        assert_eq!(st_ref.d4_scratch.b2, st_zmm.d4_scratch.b2);
                    }
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod bb_d4_zmm_tests {
    use super::{d4_add_word, d4_dense_chain_step, d4_zmm_decode_ids, d4z};

    fn board<const W: usize>(ids: &[u16]) -> [u64; W] {
        let mut b = [0u64; W];
        for &id in ids {
            let q = usize::from(id);
            if q / 64 < W {
                b[q / 64] |= 1u64 << (q & 63);
            }
        }
        b
    }

    fn scalar_mask<const W: usize>(row: &[u16], b: &[u64; W]) -> u16 {
        let mut m = 0;
        for (i, &id) in row.iter().enumerate() {
            let q = usize::from(id);
            if q / 64 < W && (b[q / 64] >> (q & 63)) & 1 != 0 {
                m |= 1u16 << i;
            }
        }
        m
    }

    fn scalar_counts<const W: usize>(
        x: &[u64; W],
        y: &[u64; W],
        z: &[u64; W],
    ) -> (i64, i64, i64, i64) {
        let mut p = (0, 0, 0, 0);
        for w in 0..W {
            p.0 += i64::from(z[w].count_ones());
            p.1 += i64::from(y[w].count_ones());
            p.2 += i64::from(x[w].count_ones());
            p.3 += i64::from((y[w] & x[w]).count_ones());
        }
        p
    }

    #[target_feature(enable = "avx512f,avx512vpopcntdq,avx2")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn exercise<const W: usize>() {
        let end = (64 * W) as u16;
        let ids = [
            0, 31, 32, 63, 64, 511, 512, 767, 768, 1023, 1024, 1535,
            1536, 2047, 2048, 2559, 2560, 3070, 3071, end - 1, end,
            end + 1, u16::MAX,
        ];

        for selected in 0..=ids.len() {
            let b = if selected == ids.len() {
                [u64::MAX; W]
            } else {
                board::<W>(&ids[selected..selected + 1])
            };
            let t = d4z::pack(&b);
            for start in 0..ids.len() {
                let mut row = [0u16; 10];
                for i in 0..10 {
                    row[i] = ids[(start + i) % ids.len()];
                }
                for slot in [8usize, 10] {
                    let hr = &row[..slot];
                    assert_eq!(
                        d4z::hits::<W>(hr, d4_zmm_decode_ids(hr), &t),
                        scalar_mask(hr, &b),
                        "W={W} slot={slot} start={start} selected={selected}",
                    );
                }
            }
        }

        let mut fm = [0u64; W];
        let mut lg1 = [0u64; W];
        let mut lg2 = [0u64; W];
        for w in 0..W {
            fm[w] = 0xf7ef_dfbf_7ffe_fdfbu64.rotate_left(w as u32);
            lg1[w] = 0x7337_7337_7337_7337u64.rotate_left(w as u32);
            lg2[w] = lg1[w] & 0x1111_2222_4444_8888;
        }

        for fresh in [true, false] {
            let (mut x, mut y, mut z) = ([0u64; W], [0u64; W], [0u64; W]);
            let (mut sx, mut sy, mut sz) = (x, y, z);
            if !fresh {
                d4z::warm(&lg1, &lg2, &fm, &mut y, &mut z);
                for w in 0..W {
                    sz[w] = lg2[w] & fm[w];
                    sy[w] = lg1[w] & fm[w] & !sz[w];
                }
                assert_eq!((x, y, z), (sx, sy, sz));
            }
            let mut row = [0u64; W];
            for w in 0..W {
                row[w] = !sz[w] & 0xdd77_bb33_ee55_99ff;
            }
            for round in 0..5 {
                let mut hit = 0;
                for w in 0..W {
                    hit |= row[w] & sz[w];
                }
                let accepted = hit == 0;
                if fresh {
                    assert_eq!(accepted, round < 4);
                }
                if accepted {
                    for w in 0..W {
                        d4_add_word(&mut sx[w], &mut sy[w], &mut sz[w], row[w] & fm[w]);
                    }
                }
                assert_eq!(
                    d4z::update::<W, true>(&row, &fm, d4z::Omit::None, &mut x, &mut y, &mut z),
                    accepted,
                );
                assert_eq!((x, y, z), (sx, sy, sz));
                assert_eq!(d4z::counts(&x, &y, &z), scalar_counts(&sx, &sy, &sz));
            }
        }

        let a = 63u16;
        let b = end - 2;
        let free = [u64::MAX; W];
        for slot in [8usize, 10] {
            let (mut x, mut y, mut z) = ([0u64; W], [0u64; W], board::<W>(&[a, b]));
            let (mut sx, mut sy, mut sz) = (x, y, z);

            let mut first = [u16::MAX; 10];
            first[0] = a;
            first[1] = 65;
            first[slot - 1] = b;
            let mut second = [u16::MAX; 10];
            second[0] = b;
            second[1] = 66;

            let hot = d4z::pack(&z);
            let j = &first[..slot];
            let k = &second[..slot];
            let mj = d4z::hits::<W>(j, d4_zmm_decode_ids(j), &hot);
            let mk = d4z::hits::<W>(k, d4_zmm_decode_ids(k), &hot);
            assert_eq!(mj & !1u16, 1u16 << (slot - 1));
            assert_eq!(mk & !1u16, 0);

            for (r, p, n) in [
                (board::<W>(j), u32::from(a), u32::from(b)),
                (board::<W>(k), u32::from(b), u32::MAX),
            ] {
                assert!(d4_dense_chain_step(&r, &free, p, n, &mut sx, &mut sy, &mut sz));
                assert!(d4z::update::<W, true>(
                    &r, &free, d4z::Omit::Pivots(p, n), &mut x, &mut y, &mut z,
                ));
                assert_eq!((x, y, z), (sx, sy, sz));
            }

            let candidate = board::<W>(&[a, 67]);
            let overlap = board::<W>(&[a]);
            assert!(d4z::update::<W, true>(
                &candidate, &free, d4z::Omit::Words(&overlap), &mut x, &mut y, &mut z,
            ));
            for w in 0..W {
                d4_add_word(&mut sx[w], &mut sy[w], &mut sz[w], candidate[w] & !overlap[w]);
            }
            assert_eq!((x, y, z), (sx, sy, sz));

            let mut dead = d4z::pack(&[0u64; W]);
            d4z::mark(&mut dead, b);
            assert_eq!(
                d4z::hits::<W>(j, d4_zmm_decode_ids(j), &dead),
                1u16 << (slot - 1),
            );

            let late = board::<W>(&[1, 2, b]);
            let mut restricted = free;
            restricted[usize::from(b) / 64] &= !(1u64 << (b & 63));
            let before = (x, y, z);
            assert!(!d4z::update::<W, true>(
                &late, &restricted, d4z::Omit::Pivots(1, u32::MAX),
                &mut x, &mut y, &mut z,
            ));
            assert_eq!((x, y, z), before);
        }
    }

    #[test]
    fn bb_d4_zmm_kernels_match_scalar() {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vpopcntdq")
            && std::is_x86_feature_detected!("avx2")
        {
            unsafe {
                exercise::<12>();
                exercise::<16>();
                exercise::<24>();
                exercise::<32>();
                exercise::<40>();
                exercise::<48>();
            }
        }
    }
}
