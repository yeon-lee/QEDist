//! Faithful `P0` (`rust-qedist`) **fully iterative** branch-and-bound core.
//!
//! Key hardware co-design properties (aligned with `#13` & `#18`):
//! - **100% iterative DFS + iterative MIS**: ZERO recursion, so LLVM compiles EVERY depth
//!   inside each `#[target_feature(...)]` specialization with native `popcnt`/`tzcnt`/`blsr`/
//!   `avx2`/`avx512vpopcntdq` instructions!
//! - **Dense fixed-width SIMD bitboards (`DENSE_W = 4, 8, 16`) + sparse word-chunk fallback (`DENSE_W = 0`)**:
//!   unrolled branchless AVX2/AVX-512 packing, 2-bit `fractional=2`, and single-pass non-destructive `even_bound_d2`.
//! - **Unified 4-byte `var_checks_packed` + zero-chase signed `stab_slack` + dirty-tracked `site_check_mask` MIS**.
//! - Work stealing checks for an idle worker and transfers remaining sibling branches
//!   from a shallow active frame.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use crossbeam_deque::Injector;

use super::cpu18;
use crate::csr::CsrCode;
use crate::parallel::{CachePadded, WorkTask};
use crate::protocols::{PruneDecision, PruneReason, SearchProtocol};
use crate::simd::{resolve_isa_level, IsaLevel};
use crate::state::{
    BranchOption, DfsFrame, FractionalMode, SearchState, SolverConfig, SolverStats, Witness,
    WitnessTraceReport,
};

/// One finite DFS allowance per solve, shared by frontier expansion and every worker.
/// The default unlimited search bypasses this counter entirely.
pub(crate) struct NodeBudget {
    remaining: AtomicU64,
    refused: AtomicBool,
}

impl NodeBudget {
    pub(crate) fn for_cap(cap: u64) -> Option<Self> {
        (cap != u64::MAX).then(|| Self {
            remaining: AtomicU64::new(cap),
            refused: AtomicBool::new(false),
        })
    }

    fn take(&self) -> bool {
        let claimed = self.remaining
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok();
        if !claimed {
            self.refused.store(true, Ordering::Relaxed);
        }
        claimed
    }

    pub(crate) fn refused(&self) -> bool {
        self.refused.load(Ordering::Relaxed)
    }
}

/// Runtime context shared (read-only / atomic) across DFS calls.
pub struct DfsContext<'a, P: SearchProtocol> {
    pub code: &'a CsrCode,
    pub config: &'a SolverConfig,
    pub protocol: &'a P,
    pub isa_level: IsaLevel,
    pub start: Instant,
    pub global_stop: &'a AtomicBool,
    pub(crate) node_budget: Option<&'a NodeBudget>,
    // Optional multicore work-stealing controls (`None` on single-thread zero-overhead path).
    pub idle_workers: Option<&'a AtomicUsize>,
    pub parked_workers: Option<&'a AtomicUsize>,
    pub injector: Option<&'a Injector<WorkTask>>,
    pub spawned_counter: Option<&'a AtomicU64>,
    pub active_tasks: Option<&'a AtomicUsize>,
    pub wake_pair: Option<&'a (Mutex<()>, Condvar)>,
    // Wave 20 Addendum 9 (`Cond W20-Prog-1`): refcounted frontier progress & 5-min heartbeat.
    pub frontier_inflight: Option<&'a [CachePadded<AtomicUsize>]>,
    /// Addendum 17b (`Theorem W27-Ckpt.1`): sticky-exhaustion root slots when `--checkpoint` is active.
    pub frontier_roots: Option<&'a [CachePadded<crate::checkpoint::Root<SolverStats>>]>,
    pub completed_frontier_tasks: Option<&'a AtomicU64>,
    pub total_frontier_tasks: u64,
    pub next_heartbeat_sec: Option<&'a AtomicU64>,
    pub total_nodes_approx: Option<&'a AtomicU64>,
    // === W35-TIER ===
    /// Current task's runtime escalation tier (`0` = base, `1` = Tier-1, `2` = Tier-2).
    pub escalation_tier: u8,
    /// Maximum straggler escalation tier (`0` when disabled).
    pub straggler_max_tier: u8,
    /// Task-local node threshold to trigger clean subtree peel (`0` = OFF, zero overhead on Tier 0).
    pub straggler_node_threshold: u64,
    /// Minimum remaining DFS `budget` required to peel a straggler subtree.
    pub straggler_min_budget: usize,
    /// Per-frontier-task highest escalation tier (`None` when straggler escalation is OFF).
    pub frontier_tier: Option<&'a [CachePadded<AtomicU8>]>,
    /// Telemetry counter of straggler subtrees peeled (`None` when OFF).
    pub straggler_peels: Option<&'a AtomicU64>,
    // === W35-ACCEL1 ===
    /// Cooperative drain signal for `--frontier-ckpt-secs` (`None` when OFF).
    pub frontier_ckpt_stop: Option<&'a AtomicBool>,
    /// Thread-safe sink collecting exact open subtrees from active workers on drain.
    pub drain_sink: Option<&'a Mutex<Vec<WorkTask>>>,
    // === W35-BOUNDS BRIDGE ===
    /// Shared immutable `W35BoundsContext` (`None` on Tier 0 -> zero overhead!).
    pub w35_bounds_ctx: Option<&'a crate::prep_cache::w35_bounds_bridge::W35BoundsContext>,
    /// Shared read-only Wave-3 Quotient-MITM sector (`None` when `--w35-mitm-tail` is OFF).
    pub w35_qmitm_sector: Option<&'a crate::prep_cache::w35_bounds_qmitm::QuotientSector<'a>>,
}

/// Exact `noalias` fixed-array bitboard helpers (unlocks pure 256b AVX2 / 512b AVX-512 codegen).
/// Note (`#191` / `Cond W6-HW-4`): since `used_bits`, `load_ge1`, `load_ge2`, `t_ge1`, `t_ge2`,
/// `u_alive`, and `s12_tight` are strictly subsets of `free_mask`, read-only tests drop `& free_mask`
/// (-33% memory loads & -33% SIMD instructions, 100% bit-exact!).
#[inline(always)]
pub fn dense_and2_any<const W: usize>(a: &[u64; W], b: &[u64; W]) -> bool {
    let mut hit = 0u64;
    for w in 0..W {
        hit |= a[w] & b[w];
    }
    hit != 0
}

/// 2-phase branchless AVX-512 `vpopcntq` collision counter (`W8-C2` + `W9-CPU3b`, `Cond W8-HW-2`):
/// returns `-1` if 0 collisions, `site as i32` (`>= 0`) if exactly 1 collision, `-2` if `>= 2`.
#[inline(always)]
pub fn dense_col2_at_most_one<const W: usize>(a: &[u64; W], b: &[u64; W]) -> i32 {
    let mut ov = [0u64; W];
    let mut cnt = 0u32;
    for w in 0..W {
        let x = a[w] & b[w];
        ov[w] = x;
        cnt += x.count_ones();
    }
    if cnt == 0 {
        return -1;
    }
    if cnt > 1 {
        return -2;
    }
    let mut fw = 0usize;
    let mut fx = 0u64;
    for w in 0..W {
        let x = ov[w];
        if x != 0 {
            fw = w;
            fx = x;
        }
    }
    ((fw << 6) + (fx.trailing_zeros() as usize)) as i32
}

/// Return the active fixed-stride sentinel-padded `u16` check slice (`W8-C3` sparse & `W12-CPU-1` `DW >= 40` hybrid).
#[inline(always)]
fn hr_fixed_slice(code: &CsrCode, row: usize) -> &[u16] {
    match code.hr_fixed_slot {
        8 => code.hr_fixed8(row),
        10 => code.hr_fixed10(row),
        _ => code.hr_fixed12(row),
    }
}

/// Wave 12 `W12-CPU-1` + Wave 25B `G06-1` (`Cond W25G-06-ROW6`): L1d-resident `hr_fixed` probe
/// helpers against stack `[u64; W]` bitboards (`max_row <= 6` uses 6-slot unroll, 100% bit-exact!).
#[inline(always)]
fn hybrid_fixed_any_hit(code: &CsrCode, row: usize, bits: &[u64]) -> bool {
    match code.hr_fixed_slot {
        8 => {
            let r = code.hr_fixed8(row);
            if code.max_row <= 6 {
                sparse_fixed_any_hit_6(r, bits)
            } else {
                sparse_fixed_any_hit::<8>(r, bits)
            }
        }
        10 => sparse_fixed_any_hit::<10>(code.hr_fixed10(row), bits),
        _ => sparse_fixed_any_hit::<12>(code.hr_fixed12(row), bits),
    }
}

#[inline(always)]
fn hybrid_fixed_col_at_most_one(code: &CsrCode, row: usize, bits: &[u64]) -> i32 {
    match code.hr_fixed_slot {
        8 => {
            let r = code.hr_fixed8(row);
            if code.max_row <= 6 {
                sparse_fixed_col_at_most_one_6(r, bits)
            } else {
                sparse_fixed_col_at_most_one::<8>(r, bits)
            }
        }
        10 => sparse_fixed_col_at_most_one::<10>(code.hr_fixed10(row), bits),
        _ => sparse_fixed_col_at_most_one::<12>(code.hr_fixed12(row), bits),
    }
}

#[inline(always)]
fn hybrid_fixed_popcnt(code: &CsrCode, row: usize, bits: &[u64]) -> u32 {
    match code.hr_fixed_slot {
        8 => {
            let r = code.hr_fixed8(row);
            if code.max_row <= 6 {
                sparse_fixed_popcnt_6(r, bits)
            } else {
                sparse_fixed_popcnt::<8>(r, bits)
            }
        }
        10 => sparse_fixed_popcnt::<10>(code.hr_fixed10(row), bits),
        _ => sparse_fixed_popcnt::<12>(code.hr_fixed12(row), bits),
    }
}

/// Wave 25 `T1-1` (`Cond W25-S8-1`) + Wave 25B `G06-1` (`Cond W25G-06-ROW6`) +
/// `W25-CPU-Deep-Final` Module `M5b` (`exact9`): flat shared `6..=10` `hr_fixed8/10` query helpers!
#[inline(always)]
fn hr_fixed_slice_8_10(code: &CsrCode, row: usize, exact9: bool) -> &[u16] {
    if code.hr_fixed_slot == 8 {
        let s = &code.hr_fixed8(row)[..];
        if code.max_row <= 6 {
            &s[..6]
        } else {
            s
        }
    } else {
        let s = &code.hr_fixed10(row)[..];
        if exact9 {
            let rlen = code.hr_len(row).clamp(6, 10);
            unsafe { s.get_unchecked(..rlen) }
        } else {
            s
        }
    }
}

#[inline(always)]
fn fixed_any_hit_8_10(hr: &[u16], bits: &[u64]) -> bool {
    let mut a = 0u64;
    let mut b = 0u64;
    for i in (0..6).step_by(2) {
        let u0 = unsafe { *hr.get_unchecked(i) } as usize;
        let u1 = unsafe { *hr.get_unchecked(i + 1) } as usize;
        a |= unsafe { *bits.get_unchecked(u0 >> 6) } >> (u0 & 63);
        b |= unsafe { *bits.get_unchecked(u1 >> 6) } >> (u1 & 63);
    }
    let len = hr.len();
    if len > 6 {
        let u6 = unsafe { *hr.get_unchecked(6) } as usize;
        a |= unsafe { *bits.get_unchecked(u6 >> 6) } >> (u6 & 63);
        if len > 7 {
            let u7 = unsafe { *hr.get_unchecked(7) } as usize;
            b |= unsafe { *bits.get_unchecked(u7 >> 6) } >> (u7 & 63);
            if len > 8 {
                let u8_s = unsafe { *hr.get_unchecked(8) } as usize;
                a |= unsafe { *bits.get_unchecked(u8_s >> 6) } >> (u8_s & 63);
                if len > 9 {
                    let u9_s = unsafe { *hr.get_unchecked(9) } as usize;
                    b |= unsafe { *bits.get_unchecked(u9_s >> 6) } >> (u9_s & 63);
                }
            }
        }
    }
    ((a | b) & 1) != 0
}

#[inline(always)]
fn fixed_col_at_most_one_8_10(hr: &[u16], bits: &[u64]) -> i32 {
    let mut cnt = 0u32;
    let mut xor_site = 0u32;
    for i in 0..6 {
        let u = unsafe { *hr.get_unchecked(i) } as usize;
        let b = ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
        cnt += b;
        xor_site ^= (u as u32) & 0u32.wrapping_sub(b);
    }
    let len = hr.len();
    if len > 6 {
        for i in 6..len {
            let u = unsafe { *hr.get_unchecked(i) } as usize;
            let b = ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
            cnt += b;
            xor_site ^= (u as u32) & 0u32.wrapping_sub(b);
        }
    }
    if cnt == 0 {
        -1
    } else if cnt == 1 {
        xor_site as i32
    } else {
        -2
    }
}

#[inline(always)]
fn fixed_popcnt_8_10(hr: &[u16], bits: &[u64]) -> u32 {
    let mut acc = 0u32;
    for i in 0..6 {
        let u = unsafe { *hr.get_unchecked(i) } as usize;
        acc += ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
    }
    let len = hr.len();
    if len > 6 {
        for i in 6..len {
            let u = unsafe { *hr.get_unchecked(i) } as usize;
            acc += ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
unsafe fn zmm12_16_words<const W: usize>(
    bits: &[u64; W],
) -> (core::arch::x86_64::__m512i, core::arch::x86_64::__m512i) {
    use core::arch::x86_64::{
        _mm256_loadu_si256, _mm512_loadu_si512, _mm512_zextsi256_si512,
    };

    debug_assert!(matches!(W, 12 | 16));
    let ptr = bits.as_ptr();
    unsafe {
        let lo = _mm512_loadu_si512(ptr.cast());
        let hi = if W == 12 {
            _mm512_zextsi256_si512(_mm256_loadu_si256(ptr.add(8).cast()))
        } else {
            _mm512_loadu_si512(ptr.add(8).cast())
        };
        (lo, hi)
    }
}

/// Pure AVX-512F 2-ZMM zero-gather
/// 8-site bitboard probe for `W in {12, 16}` (`ZERO` `avx512vl/bw/dq`, `ZERO` gathers, `ZERO` `_pext_`/`_pdep_`).
/// Caller guarantees `(code.n >> 6) < W` and `hr_full.len() >= 8` (sentinel `code.n` has bit `0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn zmm12_16_hit_mask_8_10<const W: usize>(
    hr_full: &[u16],
    real_len: usize,
    bits: &[u64; W],
    t_lo: std::arch::x86_64::__m512i,
    t_hi: std::arch::x86_64::__m512i,
    ones: std::arch::x86_64::__m512i,
    use_v4: bool,
) -> u16 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    if use_v4 {
        return super::w31_kernel_v4::zmm12_16_hit_mask_8_10_v4::<W>(
            hr_full, real_len, bits, t_lo, t_hi, ones,
        );
    }
    let _ = use_v4;
    use std::arch::x86_64::{
        __m128i, _mm256_castsi256_pd, _mm256_movemask_pd, _mm512_add_epi64,
        _mm512_castsi512_si256, _mm512_cvtepu16_epi64, _mm512_extracti64x4_epi64,
        _mm512_permutex2var_epi64, _mm512_rorv_epi64, _mm512_srli_epi64, _mm_loadu_si128,
    };
    let v16 = _mm_loadu_si128(hr_full.as_ptr().cast::<__m128i>());
    let ids = _mm512_cvtepu16_epi64(v16);
    let word_idx = _mm512_srli_epi64::<6>(ids);
    let words = _mm512_permutex2var_epi64(t_lo, word_idx, t_hi);
    // Wave BB-10 (`+d2zmm`): zero-`kmov*` sign-bit extraction via `VPRORVQ(ids + 1)` + `movemask_pd`.
    let signs = _mm512_rorv_epi64(words, _mm512_add_epi64(ids, ones));
    let low = _mm512_castsi512_si256(signs);
    let high = _mm512_extracti64x4_epi64::<1>(signs);
    let mut m = _mm256_movemask_pd(_mm256_castsi256_pd(low)) as u16;
    m |= (_mm256_movemask_pd(_mm256_castsi256_pd(high)) as u16) << 4;
    if real_len > 8 {
        let u8_s = *hr_full.get_unchecked(8) as usize;
        m |= (((*bits.get_unchecked(u8_s >> 6) >> (u8_s & 63)) & 1) as u16) << 8;
        if real_len > 9 {
            let u9_s = *hr_full.get_unchecked(9) as usize;
            m |= (((*bits.get_unchecked(u9_s >> 6) >> (u9_s & 63)) & 1) as u16) << 9;
        }
    }
    m
}

/// Wave BB-10 (`+d2zmm`): zero-`kmov*` overload mask wrapper over the actual fixed row slice (`<= 10`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn d2_over_mask<const W: usize>(hr: &[u16], g2: &[u64; W], use_v4: bool) -> u16 {
    debug_assert!(hr.len() <= 10);
    if hr.len() < 8 {
        let mut mask = 0u16;
        for i in 0..hr.len() {
            let q = usize::from(*hr.get_unchecked(i));
            mask |= (((*g2.get_unchecked(q >> 6) >> (q & 63)) & 1) as u16) << i;
        }
        return mask;
    }
    let (lo, hi) = zmm12_16_words(g2);
    let ones = std::arch::x86_64::_mm512_set1_epi64(1);
    zmm12_16_hit_mask_8_10(hr, hr.len(), g2, lo, hi, ones, use_v4)
}

#[inline]
fn d2_collect_hits(
    hr: &[u16],
    mut mask: u16,
    cap: usize,
    order_as_dense: bool,
    dst: &mut [u16],
    used: &mut usize,
) -> bool {
    let room = cap.min(16).saturating_sub(*used);
    let hits = mask.count_ones() as usize;
    let too_many = hits > room;

    for _ in 0..hits.min(room) {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        dst[*used] = hr[i];
        *used += 1;
    }

    if !too_many && order_as_dense {
        for i in 1..*used {
            let q = dst[i];
            if dst[i - 1] > q {
                let mut j = i;
                while j > 0 && dst[j - 1] > q {
                    dst[j] = dst[j - 1];
                    j -= 1;
                }
                dst[j] = q;
            }
        }
    }
    too_many
}

/// Wave BB-10 (`+d2zmm`): stack-resident lazy `G2-First` plane materialization (`0.000%` drift).
#[derive(Clone, Copy)]
struct D2Live<'a> {
    sites: &'a [u16],
    mask: u64,
}

const D2_EMPTY: D2Live<'static> = D2Live { sites: &[], mask: 0 };

impl D2Live<'_> {
    #[inline]
    fn take(&mut self) -> Option<usize> {
        if self.mask == 0 {
            return None;
        }
        let i = self.mask.trailing_zeros() as usize;
        self.mask &= self.mask - 1;
        Some(usize::from(self.sites[i]))
    }

    #[inline]
    fn contains(mut self, site: usize) -> bool {
        while let Some(q) = self.take() {
            if q == site {
                return true;
            }
        }
        false
    }
}

#[inline]
fn d2_trial_ge2<const W: usize>(
    base_ge1: &[u64; W],
    before_ge2: &[u64; W],
    mut added: D2Live<'_>,
    pending_ge1_row: D2Live<'_>,
) -> [u64; W] {
    let mut out = *before_ge2;
    while let Some(q) = added.take() {
        let w = q >> 6;
        let bit = 1u64 << (q & 63);
        out[w] |= base_ge1[w] & bit;
        if pending_ge1_row.contains(q) {
            out[w] |= bit;
        }
    }
    out
}

#[inline]
fn d2_ready_ge1<'a, const W: usize>(
    slot: &'a mut Option<[u64; W]>,
    base_ge1: &[u64; W],
    mut primary: D2Live<'_>,
) -> &'a mut [u64; W] {
    match slot {
        Some(ready) => ready,
        None => {
            let mut out = *base_ge1;
            while let Some(q) = primary.take() {
                out[q >> 6] |= 1u64 << (q & 63);
            }
            slot.insert(out)
        }
    }
}

/// Wave BB-11 (`+bb11cpu`): zero-`kmov*` hoisted 2-ZMM boolean hit predicate (`8..=10` slots).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn bb11_any_hit<const W: usize>(
    sites: &[u16],
    bits: &[u64; W],
    lo: core::arch::x86_64::__m512i,
    hi: core::arch::x86_64::__m512i,
) -> bool {
    use core::arch::x86_64::*;
    debug_assert!((8..=10).contains(&sites.len()));
    let ids = _mm512_cvtepu16_epi64(_mm_loadu_si128(sites.as_ptr().cast()));
    let wi = _mm512_srli_epi64::<6>(ids);
    let words = _mm512_permutex2var_epi64(lo, wi, hi);
    let signs = _mm512_slli_epi64::<63>(_mm512_rorv_epi64(words, ids));
    let a = _mm512_castsi512_si256(signs);
    let b = _mm512_extracti64x4_epi64::<1>(signs);
    let folded = _mm256_or_si256(a, b);
    if _mm256_movemask_pd(_mm256_castsi256_pd(folded)) != 0 {
        return true;
    }
    for &site in &sites[8..] {
        let q = usize::from(site);
        if (*bits.get_unchecked(q >> 6) >> (q & 63)) & 1 != 0 {
            return true;
        }
    }
    false
}

/// Wave BB-11 (`+bb11cpu`): hoisted 2-ZMM greedy (`FRAC = false`) & 2-pass fractional (`FRAC = true`)
/// D2 packing scan for `W in {12, 16}` (`0.000%` drift, zero `kmov*`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn bb11_probe_scan<const W: usize, const FRAC: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    first_bucket: usize,
    max_row: usize,
    limit: i64,
) -> Option<i64> {
    debug_assert!(matches!(W, 12 | 16));
    debug_assert!(matches!(code.hr_fixed_slot, 8 | 10));
    debug_assert!((code.n >> 6) < W);

    macro_rules! board {
        () => {{
            let b: &[u64] = if FRAC { &state.load_ge2 } else { &state.used_bits };
            as_arr::<W>(b)
        }};
    }

    let (mut lo, mut hi) = zmm12_16_words(board!());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    let use_v4 = (state.w31_kernel_flags & crate::state::W31K_V4_D2D4) != 0;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    let ones_v4 = std::arch::x86_64::_mm512_set1_epi64(1);
    let mut accepted = 0i64;
    let passes = if FRAC { 2 } else { 1 };
    for _ in 0..passes {
        let before = accepted;
        for degree in first_bucket..=max_row {
            let mut k = *state.head.get_unchecked(degree);
            while k >= 0 {
                let slot = k as usize;
                let row = *state.ids.get_unchecked(slot) as usize;
                k = *state.next.get_unchecked(slot);
                let sites = if code.hr_fixed_slot == 8 {
                    &code.hr_fixed8(row)[..]
                } else {
                    &code.hr_fixed10(row)[..]
                };
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512vl",
                    target_feature = "avx512bw",
                    target_feature = "avx512dq",
                    target_feature = "avx512vpopcntdq",
                ))]
                let hit = if use_v4 {
                    super::w31_kernel_v4::zmm12_16_hit_mask_8_10_v4::<W>(
                        sites,
                        sites.len(),
                        board!(),
                        lo,
                        hi,
                        ones_v4,
                    ) != 0
                } else {
                    bb11_any_hit(sites, board!(), lo, hi)
                };
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512vl",
                    target_feature = "avx512bw",
                    target_feature = "avx512dq",
                    target_feature = "avx512vpopcntdq",
                )))]
                let hit = bb11_any_hit(sites, board!(), lo, hi);
                #[cfg(test)]
                {
                    let scalar = if FRAC {
                        hybrid_fixed_any_hit(code, row, &state.load_ge2)
                    } else {
                        hybrid_fixed_any_hit(code, row, &state.used_bits)
                    };
                    assert_eq!(hit, scalar, "row {row}, previously accepted {accepted}");
                }
                if hit {
                    continue;
                }
                accepted += 1;
                if accepted > limit {
                    return None;
                }
                let av = state.avail_word(code, row);
                if FRAC {
                    hybrid_frac2_add_live::<W>(
                        code,
                        av,
                        row,
                        as_arr_mut::<W>(&mut state.load_ge1),
                        as_arr_mut::<W>(&mut state.load_ge2),
                    );
                } else {
                    hybrid_or_live::<W>(code, av, row, as_arr_mut::<W>(&mut state.used_bits));
                }
                (lo, hi) = zmm12_16_words(board!());
            }
        }
        if before == accepted {
            break;
        }
    }
    Some(accepted)
}

/// Wave PP-5 (`+ppb2av`): cold FIFO bucket re-link & restore + 1-hop `ov_b2` tie-break helpers.
#[inline(always)]
fn pp5_begin(tail: &mut [i32], next: &mut [i32], m: usize) {
    for (d, t) in tail.iter_mut().enumerate() {
        next[m + d] = -1;
        *t = (m + d) as i32;
    }
}

#[inline(always)]
fn pp5_push(tail: &mut [i32], next: &mut [i32], bucket: usize, slot: usize) {
    let old_tail = tail[bucket] as usize;
    next[slot] = -1;
    next[old_tail] = slot as i32;
    tail[bucket] = slot as i32;
}

#[inline(always)]
fn pp5_heads(head: &mut [i32], next: &[i32], m: usize) {
    head.copy_from_slice(&next[m..m + head.len()]);
}

#[cold]
#[inline(never)]
fn rebucket_unsat_avoid_b2(
    code: &CsrCode,
    state: &mut SearchState,
    count: usize,
    minavail: usize,
) -> usize {
    let nb = code.max_row + 1;
    let m = code.m;
    pp5_begin(&mut state.tail[..nb], &mut state.next, m);
    let mut first = nb;
    let mut visited = 0usize;
    let nw = code.n_words;
    for d in minavail..nb {
        let mut k = state.head[d];
        while k >= 0 {
            let slot = k as usize;
            debug_assert!(slot < count);
            k = state.next[slot];
            let row = state.ids[slot] as usize;
            let mut ov = 0usize;
            for &q_u32 in code.hr(row) {
                let q = q_u32 as usize;
                let w = q >> 6;
                debug_assert!(w < nw);
                ov += (((state.free_mask[w] & state.d4_scratch.b2[w]) >> (q & 63)) & 1) as usize;
            }
            debug_assert!(ov < nb);
            pp5_push(&mut state.tail[..nb], &mut state.next, ov, slot);
            if ov < first {
                first = ov;
            }
            visited += 1;
        }
    }
    debug_assert_eq!(visited, count);
    pp5_heads(&mut state.head[..nb], &state.next, m);
    first
}

#[cold]
#[inline(never)]
fn restore_unsat_degree_buckets<const SINGLE: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    count: usize,
) {
    let nb = code.max_row + 1;
    let m = code.m;
    pp5_begin(&mut state.tail[..nb], &mut state.next, m);
    let mut best = 0usize;
    let mut minavail = nb;
    for slot in 0..count {
        let row = state.ids[slot] as usize;
        let deg = if SINGLE {
            state.avail_word(code, row).count_ones() as usize
        } else {
            let start = code.avail_off[row] as usize;
            let end = code.avail_off[row + 1] as usize;
            let mut d = 0usize;
            for &w in &state.available[start..end] {
                d += w.count_ones() as usize;
            }
            d
        };
        pp5_push(&mut state.tail[..nb], &mut state.next, deg, slot);
        if deg < minavail {
            minavail = deg;
            best = row;
        }
    }
    pp5_heads(&mut state.head[..nb], &state.next, m);
    state.minavail = minavail;
    state.best_check = best;
}

#[cold]
#[inline(never)]
fn best_minc_avoid_b2(
    code: &CsrCode,
    ge1: &[u64],
    b2: &[u64],
    free: &[u64],
    fit_checks: &[u32],
) -> i32 {
    let mut best = (u32::MAX, u32::MAX);
    let mut repair = -1i32;
    for &check_u32 in fit_checks {
        let check = check_u32 as usize;
        let mut ov = 0u32;
        let mut hits = 0u32;
        for &q_u32 in code.hr(check) {
            let q = q_u32 as usize;
            let w = q >> 6;
            let sh = q & 63;
            ov += (((free[w] & b2[w]) >> sh) & 1) as u32;
            hits += ((ge1[w] >> sh) & 1) as u32;
        }
        let score = (ov, hits.saturating_sub(1));
        if score < best {
            best = score;
            repair = check as i32;
            if score == (0, 0) {
                break;
            }
        }
    }
    repair
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn zmm_hr_full_and_len(code: &CsrCode, check: usize, exact9: bool) -> (&[u16], usize) {
    if code.hr_fixed_slot == 8 {
        (&code.hr_fixed8(check)[..], 8)
    } else {
        let s = &code.hr_fixed10(check)[..];
        let rlen = if exact9 { code.hr_len(check) } else { 10 };
        (s, rlen)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn zmm12_16_scan_1hop<const W: usize>(
    code: &CsrCode,
    state: &SearchState,
    t_ge2: &[u64; W],
    vc_slice: &[u32],
    use_minc: bool,
    exact9: bool,
    mask_self_pos: bool,
    fit_checks: &mut [u32; 16],
) -> (i32, usize) {
    use std::arch::x86_64::_mm512_set1_epi64;
    let (t_lo, t_hi) = zmm12_16_words(t_ge2);
    let ones = _mm512_set1_epi64(1);
    let use_v4 = (state.w31_kernel_flags & (crate::state::W31K_V4_SIMD | crate::state::W31K_V4_D2D4)) != 0;
    let mut repair: i32 = -1;
    let mut n_fit = 0usize;
    for &entry in vc_slice {
        let check = (entry >> 6) as usize;
        if !state.unsatisfied(check) {
            let (hr, rlen) = zmm_hr_full_and_len(code, check, exact9);
            let mut m = zmm12_16_hit_mask_8_10(hr, rlen, t_ge2, t_lo, t_hi, ones, use_v4);
            if mask_self_pos {
                m &= !(1u16 << (entry & 63));
            }
            if m == 0 {
                if use_minc {
                    *fit_checks.get_unchecked_mut(n_fit) = check as u32;
                    n_fit += 1;
                } else {
                    repair = check as i32;
                    break;
                }
            }
        }
    }
    (repair, n_fit)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn zmm12_16_scan_2hop<const W: usize>(
    code: &CsrCode,
    state: &SearchState,
    t_ge2: &[u64; W],
    vc_slice: &[u32],
    use_minc: bool,
    exact9: bool,
    mask_self_pos: bool,
    fit_checks: &mut [u32; 16],
    cands_2hop: &mut [(u32, u32); 5],
) -> (i32, usize, usize) {
    use std::arch::x86_64::_mm512_set1_epi64;
    let (t_lo, t_hi) = zmm12_16_words(t_ge2);
    let ones = _mm512_set1_epi64(1);
    let use_v4 = (state.w31_kernel_flags & (crate::state::W31K_V4_SIMD | crate::state::W31K_V4_D2D4)) != 0;
    let mut repair: i32 = -1;
    let mut n_fit = 0usize;
    let mut n_2hop = 0usize;
    for &entry in vc_slice {
        let check = (entry >> 6) as usize;
        if !state.unsatisfied(check) {
            let (hr, rlen) = zmm_hr_full_and_len(code, check, exact9);
            let mut m = zmm12_16_hit_mask_8_10(hr, rlen, t_ge2, t_lo, t_hi, ones, use_v4);
            if mask_self_pos {
                m &= !(1u16 << (entry & 63));
            }
            if n_fit > 0 {
                *fit_checks.get_unchecked_mut(n_fit) = check as u32;
                n_fit += usize::from(m == 0);
                continue;
            }
            let col: i32 = if m == 0 {
                -1
            } else if (m & (m - 1)) == 0 {
                *hr.get_unchecked(m.trailing_zeros() as usize) as i32
            } else {
                -2
            };
            if use_minc {
                *fit_checks.get_unchecked_mut(n_fit) = check as u32;
                *cands_2hop.get_unchecked_mut(n_2hop) = (check as u32, col as u32);
                n_fit += usize::from(col == -1);
                n_2hop += usize::from(col >= 0 && n_2hop < 4);
            } else if col == -1 {
                repair = check as i32;
                break;
            } else {
                *cands_2hop.get_unchecked_mut(n_2hop) = (check as u32, col as u32);
                n_2hop += usize::from(col >= 0 && n_2hop < 4);
            }
        }
    }
    (repair, n_fit, n_2hop)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn zmm12_16_best_minc<const W: usize>(
    code: &CsrCode,
    t_ge1: &[u64; W],
    fit_checks: &[u32; 16],
    n_fit: usize,
    exact9: bool,
    use_v4: bool,
) -> i32 {
    use std::arch::x86_64::_mm512_set1_epi64;
    let (t_lo, t_hi) = zmm12_16_words(t_ge1);
    let ones = _mm512_set1_epi64(1);
    let mut best_c1 = u32::MAX;
    let mut repair = -1i32;
    for fi in 0..n_fit {
        let check = *fit_checks.get_unchecked(fi) as usize;
        let (hr, rlen) = zmm_hr_full_and_len(code, check, exact9);
        let c1 = zmm12_16_hit_mask_8_10(hr, rlen, t_ge1, t_lo, t_hi, ones, use_v4)
            .count_ones()
            .saturating_sub(1);
        if c1 < best_c1 {
            best_c1 = c1;
            repair = check as i32;
            if c1 == 0 {
                break;
            }
        }
    }
    repair
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn zmm12_16_scan_s11b<const W: usize>(
    code: &CsrCode,
    state: &SearchState,
    t2_ge2: &[u64; W],
    vc_w: &[u32],
    exact9: bool,
) -> i32 {
    use std::arch::x86_64::_mm512_set1_epi64;
    let (t_lo, t_hi) = zmm12_16_words(t2_ge2);
    let ones = _mm512_set1_epi64(1);
    let use_v4 = (state.w31_kernel_flags & (crate::state::W31K_V4_SIMD | crate::state::W31K_V4_D2D4)) != 0;
    for &entry2 in vc_w {
        let ch2 = (entry2 >> 6) as usize;
        if !state.unsatisfied(ch2) {
            let (hr, rlen) = zmm_hr_full_and_len(code, ch2, exact9);
            if zmm12_16_hit_mask_8_10(hr, rlen, t2_ge2, t_lo, t_hi, ones, use_v4) == 0 {
                return ch2 as i32;
            }
        }
    }
    -1
}

#[inline(always)]
fn hybrid_or_live<const W: usize>(
    code: &CsrCode,
    avail_mask: u64,
    row: usize,
    dst: &mut [u64; W],
) {
    let hr = hr_fixed_slice(code, row);
    let mut m = avail_mask;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        let u = unsafe { *hr.get_unchecked(i) } as usize;
        unsafe { *dst.get_unchecked_mut(u >> 6) |= 1u64 << (u & 63) };
    }
}

#[inline(always)]
fn hybrid_frac2_add_live<const W: usize>(
    code: &CsrCode,
    avail_mask: u64,
    row: usize,
    g1: &mut [u64; W],
    g2: &mut [u64; W],
) {
    let hr = hr_fixed_slice(code, row);
    let mut mask = avail_mask;
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let site = unsafe { *hr.get_unchecked(i) } as usize;
        let w = site >> 6;
        let bit = 1u64 << (site & 63);
        unsafe {
            let p1 = g1.get_unchecked_mut(w);
            let p2 = g2.get_unchecked_mut(w);
            *p2 |= *p1 & bit;
            *p1 |= bit;
        }
    }
}

/// SIMD popcount of 2-way bitboard intersection (`S11-MinC`, `#191` 2-operand).
#[inline(always)]
pub fn dense_and2_popcnt<const W: usize>(a: &[u64; W], b: &[u64; W]) -> u32 {
    let mut acc = 0u32;
    for w in 0..W {
        acc += (a[w] & b[w]).count_ones();
    }
    acc
}

/// Branchless OOO parallel gather (`#181`, `Cond W6-HW-4`):
/// strictly read-only against `free_mask`-subset bitboards (`used_bits`, `load_ge1`, `load_ge2`,
/// `u_alive`, `s12_tight`) where forbidden sites ALWAYS read `0`!
#[inline(always)]
pub fn sparse_hr_any_hit(hr: &[u16], bits: &[u64]) -> bool {
    let mut hit = 0u64;
    for &q in hr {
        let u = q as usize;
        hit |= (unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1;
    }
    hit != 0
}

/// 100% branchless OOO collision finder (`#181` + `W7-C1`):
/// returns `-1` if 0 hits, `site as i32` if 1 hit, `-2` if `>= 2` hits.
#[inline(always)]
pub fn sparse_hr_col_at_most_one(hr: &[u16], bits: &[u64]) -> i32 {
    let mut cnt = 0u32;
    let mut xor_site = 0u32;
    for &q in hr {
        let u = q as usize;
        let b = ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
        cnt += b;
        xor_site ^= (u as u32) & 0u32.wrapping_sub(b);
    }
    if cnt == 0 {
        -1
    } else if cnt == 1 {
        xor_site as i32
    } else {
        -2
    }
}

/// Branchless OOO popcount over `hr_u16` against a `free_mask`-subset bitboard (`#181`, `Cond W6-HW-4`).
#[inline(always)]
pub fn sparse_hr_popcnt(hr: &[u16], bits: &[u64]) -> u32 {
    let mut acc = 0u32;
    for &q in hr {
        let u = q as usize;
        acc += ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
    }
    acc
}

/// Wave 7 `W7-C1` (`Cond W7-HW-1`): unrolled fixed-stride sentinel-padded hit test (`SLOT = 8 | 12`).
#[inline(always)]
pub fn sparse_fixed_any_hit<const SLOT: usize>(row: &[u16; SLOT], bits: &[u64]) -> bool {
    let mut hit = 0u64;
    for i in 0..SLOT {
        let u = row[i] as usize;
        hit |= (unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1;
    }
    hit != 0
}

/// Wave 7 `W7-C1` (`Cond W7-HW-1`): 100% branchless unrolled collision finder (`SLOT = 8 | 12`).
#[inline(always)]
pub fn sparse_fixed_col_at_most_one<const SLOT: usize>(row: &[u16; SLOT], bits: &[u64]) -> i32 {
    let mut cnt = 0u32;
    let mut xor_site = 0u32;
    for i in 0..SLOT {
        let u = row[i] as usize;
        let b = ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
        cnt += b;
        xor_site ^= (u as u32) & 0u32.wrapping_sub(b);
    }
    if cnt == 0 {
        -1
    } else if cnt == 1 {
        xor_site as i32
    } else {
        -2
    }
}

/// Wave 7 `W7-C1` (`Cond W7-HW-1`): unrolled fixed-stride popcount (`SLOT = 8 | 12`).
#[inline(always)]
pub fn sparse_fixed_popcnt<const SLOT: usize>(row: &[u16; SLOT], bits: &[u64]) -> u32 {
    let mut acc = 0u32;
    for i in 0..SLOT {
        let u = row[i] as usize;
        acc += ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
    }
    acc
}

/// Wave 25B `G06-1` (`Cond W25G-06-ROW6`): 6-slot unrolled query helpers for `max_row <= 6`
/// (`hr_fixed8` slots 6..8 are always sentinel `n` with bit 0 -> 100% bit-exact!).
#[inline(always)]
fn sparse_fixed_any_hit_6(row: &[u16], bits: &[u64]) -> bool {
    let mut hit = 0u64;
    for i in 0..6 {
        let u = unsafe { *row.get_unchecked(i) } as usize;
        hit |= (unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1;
    }
    hit != 0
}

#[inline(always)]
fn sparse_fixed_col_at_most_one_6(row: &[u16], bits: &[u64]) -> i32 {
    let mut cnt = 0u32;
    let mut xor_site = 0u32;
    for i in 0..6 {
        let u = unsafe { *row.get_unchecked(i) } as usize;
        let b = ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
        cnt += b;
        xor_site ^= (u as u32) & 0u32.wrapping_sub(b);
    }
    if cnt == 0 {
        -1
    } else if cnt == 1 {
        xor_site as i32
    } else {
        -2
    }
}

#[inline(always)]
fn sparse_fixed_popcnt_6(row: &[u16], bits: &[u64]) -> u32 {
    let mut acc = 0u32;
    for i in 0..6 {
        let u = unsafe { *row.get_unchecked(i) } as usize;
        acc += ((unsafe { *bits.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
    }
    acc
}

#[inline(always)]
fn clear_dirty_1(arr: &mut [u64], dirty: &mut crate::state::DirtyMask) {
    dirty.for_each_word(|w| {
        unsafe { *arr.get_unchecked_mut(w) = 0 };
    });
    dirty.clear_all();
}

#[inline(always)]
fn clear_dirty_2(arr1: &mut [u64], arr2: &mut [u64], dirty: &mut crate::state::DirtyMask) {
    dirty.for_each_word(|w| {
        unsafe {
            *arr1.get_unchecked_mut(w) = 0;
            *arr2.get_unchecked_mut(w) = 0;
        }
    });
    dirty.clear_all();
}

#[inline(always)]
pub fn dense_or_and2<const W: usize>(dst: &mut [u64; W], a: &[u64; W], b: &[u64; W]) {
    for w in 0..W {
        dst[w] |= a[w] & b[w];
    }
}

#[inline(always)]
fn dense_frac2_add<const W: usize>(
    ge1: &mut [u64; W],
    ge2: &mut [u64; W],
    row: &[u64; W],
    free: &[u64; W],
) {
    for w in 0..W {
        let a = row[w] & free[w];
        ge2[w] |= ge1[w] & a;
        ge1[w] |= a;
    }
}

/// Wave 31b `W31b-K3` (`+w31v4d2d4`): Native `v4` ZMM `vpternlogq(0xF8)` dense `D2` update
/// (`ge2 |= ge1 & (row & free); ge1 |= row & free`).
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
unsafe fn dense_frac2_add_v4<const W: usize>(
    ge1: &mut [u64; W],
    ge2: &mut [u64; W],
    row: &[u64; W],
    free: &[u64; W],
) {
    use std::arch::x86_64::{
        _mm512_and_si512, _mm512_loadu_si512, _mm512_or_si512, _mm512_storeu_si512,
        _mm512_ternarylogic_epi64,
    };
    let mut w = 0usize;
    while w + 8 <= W {
        let a = _mm512_and_si512(
            _mm512_loadu_si512(row.as_ptr().add(w).cast()),
            _mm512_loadu_si512(free.as_ptr().add(w).cast()),
        );
        let g1 = _mm512_loadu_si512(ge1.as_ptr().add(w).cast());
        let g2 = _mm512_loadu_si512(ge2.as_ptr().add(w).cast());
        _mm512_storeu_si512(
            ge2.as_mut_ptr().add(w).cast(),
            _mm512_ternarylogic_epi64::<0xF8>(g2, g1, a),
        );
        _mm512_storeu_si512(ge1.as_mut_ptr().add(w).cast(), _mm512_or_si512(g1, a));
        w += 8;
    }
    while w < W {
        let a = row[w] & free[w];
        ge2[w] |= ge1[w] & a;
        ge1[w] |= a;
        w += 1;
    }
}

#[inline(always)]
fn dense_frac2_copy_add<const W: usize>(
    dst1: &mut [u64; W],
    dst2: &mut [u64; W],
    src1: &[u64; W],
    src2: &[u64; W],
    row: &[u64; W],
    free: &[u64; W],
) {
    for w in 0..W {
        let a = row[w] & free[w];
        dst2[w] = src2[w] | (src1[w] & a);
        dst1[w] = src1[w] | a;
    }
}

#[inline(always)]
fn dense_copy2<const W: usize>(
    dst1: &mut [u64; W],
    dst2: &mut [u64; W],
    src1: &[u64; W],
    src2: &[u64; W],
) {
    *dst1 = *src1;
    *dst2 = *src2;
}

#[inline(always)]
unsafe fn as_arr<const W: usize>(s: &[u64]) -> &[u64; W] {
    &*(s.as_ptr() as *const [u64; W])
}

#[inline(always)]
unsafe fn as_arr_mut<const W: usize>(s: &mut [u64]) -> &mut [u64; W] {
    &mut *(s.as_mut_ptr() as *mut [u64; W])
}

/// Dispatch iterative DFS task entry point to the resolved ISA & bitboard width specialization.
pub fn run_task_dispatched<P: SearchProtocol>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    wt: usize,
    frame_budget: Option<usize>,
    pending_options: Option<&[BranchOption]>,
    frontier_id: u32,
) {
    state.current_frontier_id = frontier_id;
    state.task_start_nodes = state.stats.nodes;
    state.task_escalated = false;
    let single = ctx.code.single_word_checks;
    let dw = ctx.code.dense_w;
    let chunks = ctx.code.use_chunks;
    macro_rules! dispatch_dw {
        ($fn_name:ident) => {
            match (single, dw, chunks) {
                (true, 4, _) => $fn_name::<P, true, 4, false>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
                (true, 8, _) => $fn_name::<P, true, 8, false>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
                (true, 12, _) => $fn_name::<P, true, 12, false>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
                (true, 16, _) => $fn_name::<P, true, 16, false>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
                (true, 24, _) if P::ENABLE_W6 => $fn_name::<P, true, 24, false>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
                (true, 32, _) if P::ENABLE_W6 => $fn_name::<P, true, 32, false>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
                (true, _, true) => $fn_name::<P, true, 0, true>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
                (true, _, false) => $fn_name::<P, true, 0, false>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
                (false, _, _) => $fn_name::<P, false, 0, false>(ctx, state, root_effective_w, wt, frame_budget, pending_options),
            }
        };
    }

    #[cfg(target_arch = "x86_64")]
    {
        match ctx.isa_level {
            #[cfg(not(feature = "strict_v3"))]
            IsaLevel::Avx512Vpopcntdq => {
                // SAFETY: `ctx.isa_level` verified by `resolve_isa_level()`.
                // `W8-C3` + `W12-CPU-1`: AVX-512-only `DENSE_W = 40` (5 ZMM) & `DENSE_W = 48` (6 ZMM, `n < 3072`)!
                if single && dw == 40 && P::ENABLE_W6 {
                    unsafe {
                        dfs_entry_avx512::<P, true, 40, false>(
                            ctx,
                            state,
                            root_effective_w,
                            wt,
                            frame_budget,
                            pending_options,
                        );
                    }
                    return;
                }
                if single && dw == 48 && P::ENABLE_W6 {
                    unsafe {
                        dfs_entry_avx512::<P, true, 48, false>(
                            ctx,
                            state,
                            root_effective_w,
                            wt,
                            frame_budget,
                            pending_options,
                        );
                    }
                    return;
                }
                unsafe { dispatch_dw!(dfs_entry_avx512) };
                return;
            }
            #[cfg(feature = "strict_v3")]
            IsaLevel::Avx512Vpopcntdq => {
                unreachable!("strict_v3 forbids IsaLevel::Avx512Vpopcntdq dispatch");
            }
            IsaLevel::Avx2 => {
                // Wave 18 `W18-CPU-2` (`#738`, `Cond W18-CPU-2a`): enable dense `DW = 40/48` on AVX2 too
                // (eliminates `bb_2016/2304/2880_w6` `19.36%` sparse fallback on OSG EPYC AVX2 workers!).
                if single && dw == 40 && P::ENABLE_W6 {
                    unsafe {
                        dfs_entry_avx2::<P, true, 40, false>(
                            ctx,
                            state,
                            root_effective_w,
                            wt,
                            frame_budget,
                            pending_options,
                        );
                    }
                    return;
                }
                if single && dw == 48 && P::ENABLE_W6 {
                    unsafe {
                        dfs_entry_avx2::<P, true, 48, false>(
                            ctx,
                            state,
                            root_effective_w,
                            wt,
                            frame_budget,
                            pending_options,
                        );
                    }
                    return;
                }
                unsafe { dispatch_dw!(dfs_entry_avx2) };
                return;
            }
            IsaLevel::PopcntBmi2 => {
                unsafe { dispatch_dw!(dfs_entry_popcnt_bmi2) };
                return;
            }
            IsaLevel::Popcnt => {
                unsafe { dispatch_dw!(dfs_entry_popcnt) };
                return;
            }
            IsaLevel::Scalar => {}
        }
    }
    dispatch_dw!(dfs_entry_scalar);
}

#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
unsafe fn dfs_entry_avx512<
    P: SearchProtocol,
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    wt: usize,
    frame_budget: Option<usize>,
    pending_options: Option<&[BranchOption]>,
) {
    dfs_iterative::<P, SINGLE, DENSE_W, USE_CHUNKS>(
        ctx,
        state,
        root_effective_w,
        wt,
        frame_budget,
        pending_options,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
unsafe fn dfs_entry_avx2<
    P: SearchProtocol,
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    wt: usize,
    frame_budget: Option<usize>,
    pending_options: Option<&[BranchOption]>,
) {
    dfs_iterative::<P, SINGLE, DENSE_W, USE_CHUNKS>(
        ctx,
        state,
        root_effective_w,
        wt,
        frame_budget,
        pending_options,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt,bmi1,bmi2")]
unsafe fn dfs_entry_popcnt_bmi2<
    P: SearchProtocol,
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    wt: usize,
    frame_budget: Option<usize>,
    pending_options: Option<&[BranchOption]>,
) {
    dfs_iterative::<P, SINGLE, DENSE_W, USE_CHUNKS>(
        ctx,
        state,
        root_effective_w,
        wt,
        frame_budget,
        pending_options,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn dfs_entry_popcnt<
    P: SearchProtocol,
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    wt: usize,
    frame_budget: Option<usize>,
    pending_options: Option<&[BranchOption]>,
) {
    dfs_iterative::<P, SINGLE, DENSE_W, USE_CHUNKS>(
        ctx,
        state,
        root_effective_w,
        wt,
        frame_budget,
        pending_options,
    );
}

fn dfs_entry_scalar<
    P: SearchProtocol,
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    wt: usize,
    frame_budget: Option<usize>,
    pending_options: Option<&[BranchOption]>,
) {
    dfs_iterative::<P, SINGLE, DENSE_W, USE_CHUNKS>(
        ctx,
        state,
        root_effective_w,
        wt,
        frame_budget,
        pending_options,
    );
}

/// Unified single-word availability lookup for disjoint struct borrows (`W9-INT2` `avail_u8` + `M5` `avail_u16`).
#[inline(always)]
fn avail_row_mask(
    code: &CsrCode,
    avail_u64: &[u64],
    avail_u8: &[u8],
    avail_u16: &[u16],
    row: usize,
) -> u64 {
    if code.has_avail_u8 {
        unsafe { *avail_u8.get_unchecked(row) as u64 }
    } else if code.has_avail_u16 {
        unsafe { *avail_u16.get_unchecked(row) as u64 }
    } else {
        unsafe { *avail_u64.get_unchecked(row) }
    }
}

/// Helper macro: iterate over all currently available qubit sites in check `row`
/// (`#1142/#1143`: 100% closure-free so `#[target_feature]` callers inline natively!).
macro_rules! p0_for_each_avail_site {
    (
        $single:expr,
        $code:expr,
        $available:expr,
        $available_u8:expr,
        $available_u16:expr,
        $row:expr,
        |$site:ident| $body:expr $(,)?
    ) => {{
        let _code = $code;
        let _available = $available;
        let _available_u8 = $available_u8;
        let _available_u16 = $available_u16;
        let _row = $row;
        let mut _completed = true;
        if $single {
            let mut _mask = avail_row_mask(_code, _available, _available_u8, _available_u16, _row);
            let _use_u16 = _code.has_u16_hr;
            let _hr16 = if _use_u16 { _code.hr_u16(_row) } else { &[] };
            let _hr32 = if !_use_u16 { _code.hr(_row) } else { &[] };
            while _mask != 0 {
                let _b = _mask.trailing_zeros() as usize;
                _mask &= _mask - 1;
                let $site = if _use_u16 {
                    unsafe { *_hr16.get_unchecked(_b) as usize }
                } else {
                    unsafe { *_hr32.get_unchecked(_b) as usize }
                };
                if !({ $body }) {
                    _completed = false;
                    break;
                }
            }
        } else {
            let _hr = _code.hr(_row);
            let _w_start = unsafe { *_code.avail_off.get_unchecked(_row) } as usize;
            let _w_end = unsafe { *_code.avail_off.get_unchecked(_row + 1) } as usize;
            let mut _col_base = 0usize;
            'p0_avail_words: for _w in _w_start.._w_end {
                let mut _mask = unsafe { *_available.get_unchecked(_w) };
                while _mask != 0 {
                    let _b = _mask.trailing_zeros() as usize;
                    _mask &= _mask - 1;
                    let $site = unsafe { *_hr.get_unchecked(_col_base + _b) } as usize;
                    if !({ $body }) {
                        _completed = false;
                        break 'p0_avail_words;
                    }
                }
                _col_base += 64;
            }
        }
        _completed
    }};
}

/// Fully **iterative** exact MIS check on <= 63 unsatisfied checks (step cap 120).
/// Guaranteed to inline 100% into every `#[target_feature]` wrapper with native `popcnt`/`tzcnt`/`blsr`!
#[inline(always)]
fn independent_iter(init_vertices: u64, init_need: i32, adjacency: &[u64; 63]) -> bool {
    let mut stack = [(0u64, 0i32); 64];
    let mut sp = 1usize;
    stack[0] = (init_vertices, init_need);
    let mut steps = 0i32;

    while sp > 0 {
        sp -= 1;
        let (vertices, need) = unsafe { *stack.get_unchecked(sp) };
        if need <= 0 {
            return true;
        }
        if (vertices.count_ones() as i32) < need {
            continue;
        }
        steps += 1;
        if steps > 120 {
            return false;
        }
        let mut selected_vertex = 0usize;
        let mut minimum = 100u32;
        let mut remaining = vertices;
        while remaining != 0 {
            let vertex = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let deg = (unsafe { *adjacency.get_unchecked(vertex) } & vertices).count_ones();
            if deg < minimum {
                selected_vertex = vertex;
                minimum = deg;
                if deg <= 1 {
                    break;
                }
            }
        }
        let adj_v = unsafe { *adjacency.get_unchecked(selected_vertex) };
        if minimum <= 2 {
            unsafe {
                *stack.get_unchecked_mut(sp) = (vertices & !adj_v, need - 1);
            }
            sp += 1;
        } else {
            // LIFO push: push "exclude" first so "include" is explored first (exact match to QEDist!).
            unsafe {
                *stack.get_unchecked_mut(sp) = (vertices & !(1u64 << selected_vertex), need);
                *stack.get_unchecked_mut(sp + 1) = (vertices & !adj_v, need - 1);
            }
            sp += 2;
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum S11dResult {
    Miss,
    Hit,
    Prune,
}

/// Cold `too_many`-only `S11d` 4-cycle XOR odd-check cut (`#123` §20.3, Theorem 20.1, `Cond S11d-1..2`):
/// tests precomputed satisfied neighbors `j` with `|H_row ∩ H_j| >= 2` and `D = (H_row ^ H_j) & free_mask`.
/// - `D == 0` -> immediate `Prune` (`Cond S11d-1`).
/// - `D & load_ge2 == 0` -> commits `D` to `(load_ge1, load_ge2)` (marking `load_dirty` on `DENSE_W == 0`,
///   and NEVER pushing to `even_repairs` per `Cond S11d-2`).
#[cold]
#[inline(never)]
fn try_s11d<const DENSE_W: usize>(
    code: &CsrCode,
    state: &mut SearchState,
    row: usize,
    track_dirty: bool,
) -> S11dResult {
    if DENSE_W > 0 {
        let rbits = code.dense_row(row);
        for &j_u32 in code.overlap_checks(row) {
            let j = j_u32 as usize;
            if state.unsatisfied(j) {
                continue;
            }
            let jbits = code.dense_row(j);
            let mut any_d = 0u64;
            let mut hit = 0u64;
            for w in 0..DENSE_W {
                let d = unsafe {
                    (*rbits.get_unchecked(w) ^ *jbits.get_unchecked(w))
                        & *state.free_mask.get_unchecked(w)
                };
                any_d |= d;
                hit |= d & unsafe { *state.load_ge2.get_unchecked(w) };
            }
            if any_d == 0 {
                return S11dResult::Prune;
            }
            if hit == 0 {
                for w in 0..DENSE_W {
                    let d = unsafe {
                        (*rbits.get_unchecked(w) ^ *jbits.get_unchecked(w))
                            & *state.free_mask.get_unchecked(w)
                    };
                    unsafe {
                        let p1 = state.load_ge1.get_unchecked_mut(w);
                        let p2 = state.load_ge2.get_unchecked_mut(w);
                        *p2 |= *p1 & d;
                        *p1 |= d;
                    }
                }
                return S11dResult::Hit;
            }
        }
    } else if !code.row_chunk_word_u16.is_empty() {
        let crw = code.row_chunk_words_u16(row);
        let crm = code.row_chunk_masks(row);
        for &j_u32 in code.overlap_checks(row) {
            let j = j_u32 as usize;
            if state.unsatisfied(j) {
                continue;
            }
            let cjw = code.row_chunk_words_u16(j);
            let cjm = code.row_chunk_masks(j);
            let mut ir = 0usize;
            let mut ij = 0usize;
            let mut any_d = 0u64;
            let mut hit = 0u64;
            while ir < crw.len() || ij < cjw.len() {
                let (w, xmask) =
                    if ij >= cjw.len() || (ir < crw.len() && crw[ir] < cjw[ij]) {
                        let w = unsafe { *crw.get_unchecked(ir) } as usize;
                        let m = unsafe { *crm.get_unchecked(ir) };
                        ir += 1;
                        (w, m)
                    } else if ir >= crw.len() || cjw[ij] < crw[ir] {
                        let w = unsafe { *cjw.get_unchecked(ij) } as usize;
                        let m = unsafe { *cjm.get_unchecked(ij) };
                        ij += 1;
                        (w, m)
                    } else {
                        let w = unsafe { *crw.get_unchecked(ir) } as usize;
                        let m =
                            unsafe { *crm.get_unchecked(ir) } ^ unsafe { *cjm.get_unchecked(ij) };
                        ir += 1;
                        ij += 1;
                        (w, m)
                    };
                let d = xmask & unsafe { *state.free_mask.get_unchecked(w) };
                any_d |= d;
                hit |= d & unsafe { *state.load_ge2.get_unchecked(w) };
            }
            if any_d == 0 {
                return S11dResult::Prune;
            }
            if hit == 0 {
                let mut ir = 0usize;
                let mut ij = 0usize;
                while ir < crw.len() || ij < cjw.len() {
                    let (w, xmask) =
                        if ij >= cjw.len() || (ir < crw.len() && crw[ir] < cjw[ij]) {
                            let w = unsafe { *crw.get_unchecked(ir) } as usize;
                            let m = unsafe { *crm.get_unchecked(ir) };
                            ir += 1;
                            (w, m)
                        } else if ir >= crw.len() || cjw[ij] < crw[ir] {
                            let w = unsafe { *cjw.get_unchecked(ij) } as usize;
                            let m = unsafe { *cjm.get_unchecked(ij) };
                            ij += 1;
                            (w, m)
                        } else {
                            let w = unsafe { *crw.get_unchecked(ir) } as usize;
                            let m = unsafe { *crm.get_unchecked(ir) }
                                ^ unsafe { *cjm.get_unchecked(ij) };
                            ir += 1;
                            ij += 1;
                            (w, m)
                        };
                    let d = xmask & unsafe { *state.free_mask.get_unchecked(w) };
                    if d != 0 {
                        unsafe {
                            let p1 = state.load_ge1.get_unchecked_mut(w);
                            let p2 = state.load_ge2.get_unchecked_mut(w);
                            *p2 |= *p1 & d;
                            *p1 |= d;
                        }
                        if track_dirty {
                            SearchState::mark_dirty(&mut state.load_dirty, w);
                        }
                    }
                }
                return S11dResult::Hit;
            }
        }
    }
    S11dResult::Miss
}

/// shared non-generic predicate selecting L1d-hot `hr_fixed` hybrid row scans over dense bitboards.
#[inline(always)]
fn fixed_dense_rows(dw: usize, n: usize, m: usize, slot: u8, w22_l1_hybrid: bool) -> bool {
    if slot == 0 || (n >> 6) >= dw {
        return false;
    }
    if dw >= 40 {
        return true;
    }
    w22_l1_hybrid
        && (dw >= 24
            || (matches!(dw, 12 | 16) && slot <= 10 && m.saturating_mul(dw * 8) > 22 * 1024))
}

/// Result of a single fixed-stride sparse `even_bound_d2` repair attempt (`W7-C1` + `W7-C2`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum FixedAttempt {
    Ok,
    Failed,
    TooMany,
}

/// Wave 7/8/9 `W7-C1` + `W7-C2` + `W8-C3` + `W9-INT8` + Wave 22 `G2-First` + Wave 27 `K4`:
/// Outlined `#[inline(never)]` (`SLOT=12` `#[cold]`) to cut `even_bound_d2` L1i on `NW=24..48`
/// from `42 KiB -> ~11 KiB` (`-74%` L1i!) while preserving `bmi1+bmi2+popcnt` codegen!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn even_attempt_fixed_body<const SLOT: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> FixedAttempt {
    debug_assert!(SLOT <= 12 && eff_cap <= 10);
    // Wave 25B `G06-1` (`Cond W25G-06-ROW6`): skip sentinel slots 6..8 on `max_row <= 6` (`SLOT == 8`).
    let row6 = SLOT == 8 && code.max_row <= 6;
    // 1. Zero-`available` overloaded collection (`load_ge2 ⊆ free_mask`, sentinel `n` reads `0`).
    let mut over_buf = [0u16; 12];
    let mut num_over = 0usize;
    let hr_row = unsafe { hr_tbl.get_unchecked(row) };
    let scan_lim = if row6 { 6 } else { SLOT };
    for i in 0..scan_lim {
        let u = hr_row[i] as usize;
        if ((unsafe { *state.load_ge2.get_unchecked(u >> 6) } >> (u & 63)) & 1) != 0 {
            if num_over >= eff_cap {
                return FixedAttempt::TooMany;
            }
            over_buf[num_over] = u as u16;
            num_over += 1;
        }
    }

    let repair_mark = if record_dual_cert {
        state.even_repairs.len()
    } else {
        0
    };

    // 2. Worker-state-hoisted dual-list `fixed_undo_g1`/`fixed_undo_g2` (`(1 + 2*10)*12 = 252 < 288`, 0 B memset!).
    let mut n_undo_g1 = 0usize;
    let mut n_undo_g2 = 0usize;

    // Add `row` via live-bit `while m != 0` (`W8-C3`: zero sentinel STLF stalls; `Cond W7-HW-2b`: skip `g2 == 1`!).
    // defer `load_ge1` updates past `oi == 0` probe when `g2_first && num_over > 0`.
    let m_row_orig = state.avail_word(code, row);
    let mut row_g1_pending = false;
    if g2_first && num_over > 0 {
        let mut m_row = m_row_orig;
        while m_row != 0 {
            let i = m_row.trailing_zeros() as usize;
            m_row &= m_row - 1;
            let u = unsafe { *hr_row.get_unchecked(i) } as usize;
            let w = u >> 6;
            let sh = u & 63;
            let bit = 1u64 << sh;
            unsafe {
                let p2 = state.load_ge2.get_unchecked_mut(w);
                let g2 = *p2;
                if (g2 & bit) == 0 {
                    let g1 = *state.load_ge1.get_unchecked(w);
                    if (g1 & bit) != 0 {
                        *p2 = g2 | bit;
                        *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                        n_undo_g2 += 1;
                    }
                }
            }
        }
        row_g1_pending = true;
    } else {
        let mut m_row = m_row_orig;
        while m_row != 0 {
            let i = m_row.trailing_zeros() as usize;
            m_row &= m_row - 1;
            let u = unsafe { *hr_row.get_unchecked(i) } as usize;
            let w = u >> 6;
            let sh = u & 63;
            let bit = 1u64 << sh;
            unsafe {
                let p2 = state.load_ge2.get_unchecked_mut(w);
                let g2 = *p2;
                if (g2 & bit) == 0 {
                    let p1 = state.load_ge1.get_unchecked_mut(w);
                    let g1 = *p1;
                    let was1 = ((g1 >> sh) & 1) as usize;
                    *p2 = g2 | (g1 & bit);
                    *p1 = g1 | bit;
                    *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                    n_undo_g2 += was1;
                    *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                    n_undo_g1 += 1 - was1;
                }
            }
        }
    }

    // 3. Repair each overloaded site via branchless `sparse_fixed_*` & `vc_packed`!
    let mut ok = true;
    let mut oi = 0usize;
    while oi < num_over {
        let site = unsafe { *over_buf.get_unchecked(oi) } as usize;
        oi += 1;
        let site_w = site >> 6;
        let site_bit = 1u64 << (site & 63);
        let mut repair_packed: i32 = -1;
        let mut cands_2hop = [(0u32, 0u32); 4];
        let mut n_2hop = 0usize;

        let vc_slice = code.vc_packed(site);
        let use_minc = enable_s11_w5 && vc_slice.len() <= 6;
        let mut fit_packed = [0u32; 8];
        let mut n_fit = 0usize;

        let mut saved_g2 = 0u64;
        if row_g1_pending {
            unsafe {
                *state.load_ge2.get_unchecked_mut(site_w) &= !site_bit;
            }
        } else {
            saved_g2 = unsafe { *state.load_ge2.get_unchecked(site_w) };
            unsafe {
                *state.load_ge2.get_unchecked_mut(site_w) = saved_g2 & !site_bit;
            }
        }
        {
            let g2 = &state.load_ge2;
            if !allow_two_hop {
                for &entry in vc_slice {
                    let check = (entry >> 6) as usize;
                    if !state.unsatisfied(check) {
                        let hr_c = unsafe { hr_tbl.get_unchecked(check) };
                        let hit = if row6 {
                            sparse_fixed_any_hit_6(hr_c, g2)
                        } else {
                            sparse_fixed_any_hit::<SLOT>(hr_c, g2)
                        };
                        if !hit {
                            if use_minc {
                                fit_packed[n_fit] = entry;
                                n_fit += 1;
                            } else {
                                repair_packed = entry as i32;
                                break;
                            }
                        }
                    }
                }
            } else {
                for &entry in vc_slice {
                    let check = (entry >> 6) as usize;
                    if !state.unsatisfied(check) {
                        let hr_c = unsafe { hr_tbl.get_unchecked(check) };
                        if n_fit > 0 {
                            let hit = if row6 {
                                sparse_fixed_any_hit_6(hr_c, g2)
                            } else {
                                sparse_fixed_any_hit::<SLOT>(hr_c, g2)
                            };
                            if !hit {
                                fit_packed[n_fit] = entry;
                                n_fit += 1;
                            }
                            continue;
                        }
                        let col = if row6 {
                            sparse_fixed_col_at_most_one_6(hr_c, g2)
                        } else {
                            sparse_fixed_col_at_most_one::<SLOT>(hr_c, g2)
                        };
                        if col == -1 {
                            if use_minc {
                                fit_packed[n_fit] = entry;
                                n_fit += 1;
                            } else {
                                repair_packed = entry as i32;
                                break;
                            }
                        } else if col >= 0 && n_2hop < 4 {
                            cands_2hop[n_2hop] = (entry, col as u32);
                            n_2hop += 1;
                        }
                    }
                }
            }
        }
        if row_g1_pending {
            unsafe {
                *state.load_ge2.get_unchecked_mut(site_w) |= site_bit;
            }
            if repair_packed < 0 && n_fit == 0 && (!allow_two_hop || n_2hop == 0) {
                for i in 0..n_undo_g2 {
                    let u = unsafe { *state.cold.fixed_undo_g2.get_unchecked(i) } as usize;
                    unsafe {
                        *state.load_ge2.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
                    }
                }
                return FixedAttempt::Failed;
            }
            // Phase 2: commit deferred `load_ge1` updates for `row` before `use_minc`/`repair`/`2-hop`.
            let mut m_row = m_row_orig;
            while m_row != 0 {
                let i = m_row.trailing_zeros() as usize;
                m_row &= m_row - 1;
                let u = unsafe { *hr_row.get_unchecked(i) } as usize;
                let w = u >> 6;
                let bit = 1u64 << (u & 63);
                unsafe {
                    let p1 = state.load_ge1.get_unchecked_mut(w);
                    let g1 = *p1;
                    if (g1 & bit) == 0 {
                        *p1 = g1 | bit;
                        *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                        n_undo_g1 += 1;
                    }
                }
            }
            row_g1_pending = false;
        } else {
            unsafe {
                *state.load_ge2.get_unchecked_mut(site_w) = saved_g2;
            }
        }

        if use_minc && n_fit > 0 {
            if n_fit == 1 {
                repair_packed = fit_packed[0] as i32;
            } else {
                let g1 = &state.load_ge1;
                let mut best_c1 = u32::MAX;
                for fi in 0..n_fit {
                    let entry = fit_packed[fi];
                    let check = (entry >> 6) as usize;
                    let hr_c = unsafe { hr_tbl.get_unchecked(check) };
                    let c1 = (if row6 {
                        sparse_fixed_popcnt_6(hr_c, g1)
                    } else {
                        sparse_fixed_popcnt::<SLOT>(hr_c, g1)
                    })
                    .saturating_sub(1);
                    if c1 < best_c1 {
                        best_c1 = c1;
                        repair_packed = entry as i32;
                        if c1 == 0 {
                            break;
                        }
                    }
                }
            }
        }

        if repair_packed >= 0 {
            let rp = repair_packed as usize;
            let r_check = rp >> 6;
            let r_pos = rp & 63;
            let mut m_r = state.avail_word(code, r_check) & !(1u64 << r_pos);
            let hr_r = unsafe { hr_tbl.get_unchecked(r_check) };
            while m_r != 0 {
                let i = m_r.trailing_zeros() as usize;
                m_r &= m_r - 1;
                let u = unsafe { *hr_r.get_unchecked(i) } as usize;
                let w = u >> 6;
                let sh = u & 63;
                let bit = 1u64 << sh;
                unsafe {
                    let p1 = state.load_ge1.get_unchecked_mut(w);
                    let p2 = state.load_ge2.get_unchecked_mut(w);
                    let g1 = *p1;
                    let was1 = ((g1 >> sh) & 1) as usize;
                    *p2 |= g1 & bit;
                    *p1 = g1 | bit;
                    *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                    n_undo_g2 += was1;
                    *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                    n_undo_g1 += 1 - was1;
                }
            }
            if record_dual_cert {
                state.even_repairs.push((r_check as u32, site as u32));
            }
        } else if n_2hop > 0 {
            let mut chained = false;
            for ci in 0..n_2hop {
                #[cfg(feature = "profile_stats")]
                {
                    state.stats.profile.s11b_probes += 1;
                }
                let j1_entry = cands_2hop[ci].0 as usize;
                let j1 = j1_entry >> 6;
                let j1_site_pos = j1_entry & 63;
                let w_site = cands_2hop[ci].1 as usize;
                let w_word = w_site >> 6;
                let w_bit = 1u64 << (w_site & 63);

                // Branchless `j1_sat` collection (no `available[j1]` read; `SLOT <= 12 < 16`).
                let mut j1_sat = [0u16; 16];
                let mut sat_cnt = 0usize;
                let hr_j1 = unsafe { hr_tbl.get_unchecked(j1) };
                for i in 0..scan_lim {
                    let u = hr_j1[i] as usize;
                    let w = u >> 6;
                    let sh = u & 63;
                    let g1 = (unsafe { *state.load_ge1.get_unchecked(w) } >> sh) & 1;
                    let g2 = (unsafe { *state.load_ge2.get_unchecked(w) } >> sh) & 1;
                    let take = ((g1 & (g2 ^ 1)) as usize) & usize::from(u != site && u != w_site);
                    unsafe {
                        *j1_sat.get_unchecked_mut(sat_cnt) = u as u16;
                    }
                    sat_cnt += take;
                }

                for idx in 0..sat_cnt {
                    let u = unsafe { *j1_sat.get_unchecked(idx) } as usize;
                    unsafe {
                        *state.load_ge2.get_unchecked_mut(u >> 6) |= 1u64 << (u & 63);
                    }
                }
                let saved_w = unsafe { *state.load_ge2.get_unchecked(w_word) };
                unsafe {
                    *state.load_ge2.get_unchecked_mut(w_word) = saved_w & !w_bit;
                }

                let mut j2_packed: i32 = -1;
                {
                    let g2 = &state.load_ge2;
                    for &entry2 in code.vc_packed(w_site) {
                        let ch2 = (entry2 >> 6) as usize;
                        if !state.unsatisfied(ch2) {
                            let hr_2 = unsafe { hr_tbl.get_unchecked(ch2) };
                            let hit2 = if row6 {
                                sparse_fixed_any_hit_6(hr_2, g2)
                            } else {
                                sparse_fixed_any_hit::<SLOT>(hr_2, g2)
                            };
                            if !hit2 {
                                j2_packed = entry2 as i32;
                                break;
                            }
                        }
                    }
                }

                // Exact aliasing-safe restore order (`Cond W5-HW-6b`): restore `w_word` FIRST, then `j1_sat`!
                unsafe {
                    *state.load_ge2.get_unchecked_mut(w_word) = saved_w;
                }
                for idx in 0..sat_cnt {
                    let u = unsafe { *j1_sat.get_unchecked(idx) } as usize;
                    unsafe {
                        *state.load_ge2.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
                    }
                }

                if j2_packed >= 0 {
                    let mut m_j1 = state.avail_word(code, j1) & !(1u64 << j1_site_pos);
                    while m_j1 != 0 {
                        let i = m_j1.trailing_zeros() as usize;
                        m_j1 &= m_j1 - 1;
                        let u = unsafe { *hr_j1.get_unchecked(i) } as usize;
                        if u != w_site {
                            let w = u >> 6;
                            let sh = u & 63;
                            let bit = 1u64 << sh;
                            unsafe {
                                let p1 = state.load_ge1.get_unchecked_mut(w);
                                let p2 = state.load_ge2.get_unchecked_mut(w);
                                let g1 = *p1;
                                let was1 = ((g1 >> sh) & 1) as usize;
                                *p2 |= g1 & bit;
                                *p1 = g1 | bit;
                                *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                                n_undo_g2 += was1;
                                *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                                n_undo_g1 += 1 - was1;
                            }
                        }
                    }
                    let j2p = j2_packed as usize;
                    let j2 = j2p >> 6;
                    let j2_pos = j2p & 63;
                    let mut m_j2 = state.avail_word(code, j2) & !(1u64 << j2_pos);
                    let hr_j2 = unsafe { hr_tbl.get_unchecked(j2) };
                    while m_j2 != 0 {
                        let i = m_j2.trailing_zeros() as usize;
                        m_j2 &= m_j2 - 1;
                        let u = unsafe { *hr_j2.get_unchecked(i) } as usize;
                        let w = u >> 6;
                        let sh = u & 63;
                        let bit = 1u64 << sh;
                        unsafe {
                            let p1 = state.load_ge1.get_unchecked_mut(w);
                            let p2 = state.load_ge2.get_unchecked_mut(w);
                            let g1 = *p1;
                            let was1 = ((g1 >> sh) & 1) as usize;
                            *p2 |= g1 & bit;
                            *p1 = g1 | bit;
                            *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                            n_undo_g2 += was1;
                            *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                            n_undo_g1 += 1 - was1;
                        }
                    }
                    if record_dual_cert {
                        state.even_repairs.push((j1 as u32, site as u32));
                        state.even_repairs.push((j2 as u32, w_site as u32));
                    }
                    #[cfg(feature = "profile_stats")]
                    {
                        state.stats.profile.s11b_wins += 1;
                        *used_s11b_this_row = true;
                    }
                    chained = true;
                    break;
                }
            }
            if !chained {
                ok = false;
                break;
            }
        } else {
            ok = false;
            break;
        }
    }

    if !ok {
        // 100% branchless rollback: `fixed_undo_g2` first, then `fixed_undo_g1` (zero `mark_dirty`!).
        for i in 0..n_undo_g2 {
            let u = unsafe { *state.cold.fixed_undo_g2.get_unchecked(i) } as usize;
            unsafe {
                *state.load_ge2.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
            }
        }
        for i in 0..n_undo_g1 {
            let u = unsafe { *state.cold.fixed_undo_g1.get_unchecked(i) } as usize;
            unsafe {
                *state.load_ge1.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
            }
        }
        if record_dual_cert {
            state.even_repairs.truncate(repair_mark);
        }
        return FixedAttempt::Failed;
    }

    // Mark `load_dirty` ONLY on `fixed_undo_g1` when `ok == true` (every `fixed_undo_g2` word is already dirty!).
    if track_dirty {
        for i in 0..n_undo_g1 {
            let u = unsafe { *state.cold.fixed_undo_g1.get_unchecked(i) } as usize;
            SearchState::mark_dirty(&mut state.load_dirty, u >> 6);
        }
    }
    FixedAttempt::Ok
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn even_attempt_fixed_bmi2<const SLOT: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> FixedAttempt {
    even_attempt_fixed_body::<SLOT>(
        code,
        hr_tbl,
        state,
        row,
        eff_cap,
        allow_two_hop,
        track_dirty,
        enable_s11_w5,
        record_dual_cert,
        g2_first,
        #[cfg(feature = "profile_stats")]
        used_s11b_this_row,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn even_attempt_fixed_base<const SLOT: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> FixedAttempt {
    even_attempt_fixed_body::<SLOT>(
        code,
        hr_tbl,
        state,
        row,
        eff_cap,
        allow_two_hop,
        track_dirty,
        enable_s11_w5,
        record_dual_cert,
        g2_first,
        #[cfg(feature = "profile_stats")]
        used_s11b_this_row,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn even_attempt_fixed_cold<const SLOT: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> FixedAttempt {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(
            state.isa_level,
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 | IsaLevel::PopcntBmi2
        ) {
            return unsafe {
                even_attempt_fixed_bmi2::<SLOT>(
                    code,
                    hr_tbl,
                    state,
                    row,
                    eff_cap,
                    allow_two_hop,
                    track_dirty,
                    enable_s11_w5,
                    record_dual_cert,
                    g2_first,
                    #[cfg(feature = "profile_stats")]
                    used_s11b_this_row,
                )
            };
        }
    }
    even_attempt_fixed_base::<SLOT>(
        code,
        hr_tbl,
        state,
        row,
        eff_cap,
        allow_two_hop,
        track_dirty,
        enable_s11_w5,
        record_dual_cert,
        g2_first,
        #[cfg(feature = "profile_stats")]
        used_s11b_this_row,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn even_attempt_fixed<const SLOT: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> FixedAttempt {
    if SLOT == 12 {
        return even_attempt_fixed_cold::<SLOT>(
            code,
            hr_tbl,
            state,
            row,
            eff_cap,
            allow_two_hop,
            track_dirty,
            enable_s11_w5,
            record_dual_cert,
            g2_first,
            #[cfg(feature = "profile_stats")]
            used_s11b_this_row,
        );
    }
    if (SLOT == 8 || SLOT == 10)
        && (state.w32_kernel_flags & crate::state::W32K_WIDE_D2) != 0
    {
        return match unsafe {
            super::w32_kernel_d2::even_attempt_fixed_w32_dispatch::<SLOT>(
                code,
                hr_tbl,
                state,
                row,
                eff_cap,
                allow_two_hop,
                track_dirty,
                enable_s11_w5,
                record_dual_cert,
                g2_first,
                #[cfg(feature = "profile_stats")]
                used_s11b_this_row,
            )
        } {
            super::w32_kernel_d2::W32FixedAttempt::Ok => FixedAttempt::Ok,
            super::w32_kernel_d2::W32FixedAttempt::Failed => FixedAttempt::Failed,
            super::w32_kernel_d2::W32FixedAttempt::TooMany => FixedAttempt::TooMany,
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(
            state.isa_level,
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 | IsaLevel::PopcntBmi2
        ) {
            return unsafe {
                even_attempt_fixed_bmi2::<SLOT>(
                    code,
                    hr_tbl,
                    state,
                    row,
                    eff_cap,
                    allow_two_hop,
                    track_dirty,
                    enable_s11_w5,
                    record_dual_cert,
                    g2_first,
                    #[cfg(feature = "profile_stats")]
                    used_s11b_this_row,
                )
            };
        }
    }
    even_attempt_fixed_base::<SLOT>(
        code,
        hr_tbl,
        state,
        row,
        eff_cap,
        allow_two_hop,
        track_dirty,
        enable_s11_w5,
        record_dual_cert,
        g2_first,
        #[cfg(feature = "profile_stats")]
        used_s11b_this_row,
    )
}

/// Wave 14 `W14-CPU-1c` (`Cond W14-CPU-1a`) + Wave 16 `W16-CPU-3` (`Cond W16-CPU-3a`):
/// 5-tier `#[inline(never)]` `#[target_feature]` per-`DW` outlining of `even_bound_d2`
/// deduplicated across protocols (`W6Protocol` & `P0Protocol` share ONE L1i-hot symbol per `(DW, ISA)`)!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn even_bound_d2_dispatch<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    even_repair_cap: usize,
    even_passes: usize,
    even_max_attempts: usize,
    dual_sw_half_gate: bool,
    enable_s11b_2hop: bool,
    w6_high_b_gap: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    enable_w6: bool,
    w22_l1_hybrid: bool,
    w23_sparse_2hop: bool,
    w24a_cfg: (u8, u16, u8, u8),
    total: &mut i64,
    isa_level: IsaLevel,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        match isa_level {
            IsaLevel::Avx512Vpopcntdq => unsafe {
                #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
                if crate::simd::evex256_authorized(isa_level)
                    && (DENSE_W <= 16
                        || (state.w33_kernel_flags & crate::state::W33K_V4_D2D4) != 0)
                {
                    return even_bound_d2_w33_v4::<SINGLE, DENSE_W, USE_CHUNKS>(
                        code,
                        state,
                        budget,
                        count,
                        minavail,
                        even_repair_cap,
                        even_passes,
                        even_max_attempts,
                        dual_sw_half_gate,
                        enable_s11b_2hop,
                        w6_high_b_gap,
                        enable_s11_w5,
                        record_dual_cert,
                        enable_w6,
                        w22_l1_hybrid,
                        w23_sparse_2hop,
                        w24a_cfg,
                        total,
                    );
                }
                if DENSE_W <= 16 {
                    return even_bound_d2_avx2::<SINGLE, DENSE_W, USE_CHUNKS>(
                        code,
                        state,
                        budget,
                        count,
                        minavail,
                        even_repair_cap,
                        even_passes,
                        even_max_attempts,
                        dual_sw_half_gate,
                        enable_s11b_2hop,
                        w6_high_b_gap,
                        enable_s11_w5,
                        record_dual_cert,
                        enable_w6,
                        w22_l1_hybrid,
                        w23_sparse_2hop,
                        w24a_cfg,
                        total,
                    );
                }
                #[cfg(feature = "strict_v3")]
                return even_bound_d2_avx2::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code,
                    state,
                    budget,
                    count,
                    minavail,
                    even_repair_cap,
                    even_passes,
                    even_max_attempts,
                    dual_sw_half_gate,
                    enable_s11b_2hop,
                    w6_high_b_gap,
                    enable_s11_w5,
                    record_dual_cert,
                    enable_w6,
                    w22_l1_hybrid,
                    w23_sparse_2hop,
                    w24a_cfg,
                    total,
                );
                #[cfg(not(feature = "strict_v3"))]
                return even_bound_d2_avx512::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code,
                    state,
                    budget,
                    count,
                    minavail,
                    even_repair_cap,
                    even_passes,
                    even_max_attempts,
                    dual_sw_half_gate,
                    enable_s11b_2hop,
                    w6_high_b_gap,
                    enable_s11_w5,
                    record_dual_cert,
                    enable_w6,
                    w22_l1_hybrid,
                    w23_sparse_2hop,
                    w24a_cfg,
                    total,
                );
            },
            IsaLevel::Avx2 => unsafe {
                return even_bound_d2_avx2::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code,
                    state,
                    budget,
                    count,
                    minavail,
                    even_repair_cap,
                    even_passes,
                    even_max_attempts,
                    dual_sw_half_gate,
                    enable_s11b_2hop,
                    w6_high_b_gap,
                    enable_s11_w5,
                    record_dual_cert,
                    enable_w6,
                    w22_l1_hybrid,
                    w23_sparse_2hop,
                    w24a_cfg,
                    total,
                );
            },
            IsaLevel::PopcntBmi2 => unsafe {
                return even_bound_d2_bmi2::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code,
                    state,
                    budget,
                    count,
                    minavail,
                    even_repair_cap,
                    even_passes,
                    even_max_attempts,
                    dual_sw_half_gate,
                    enable_s11b_2hop,
                    w6_high_b_gap,
                    enable_s11_w5,
                    record_dual_cert,
                    enable_w6,
                    w22_l1_hybrid,
                    w23_sparse_2hop,
                    w24a_cfg,
                    total,
                );
            },
            IsaLevel::Popcnt => unsafe {
                return even_bound_d2_popcnt::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code,
                    state,
                    budget,
                    count,
                    minavail,
                    even_repair_cap,
                    even_passes,
                    even_max_attempts,
                    dual_sw_half_gate,
                    enable_s11b_2hop,
                    w6_high_b_gap,
                    enable_s11_w5,
                    record_dual_cert,
                    enable_w6,
                    w22_l1_hybrid,
                    w23_sparse_2hop,
                    w24a_cfg,
                    total,
                );
            },
            IsaLevel::Scalar => {}
        }
    }
    let _ = isa_level;
    even_bound_d2_scalar::<SINGLE, DENSE_W, USE_CHUNKS>(
        code,
        state,
        budget,
        count,
        minavail,
        even_repair_cap,
        even_passes,
        even_max_attempts,
        dual_sw_half_gate,
        enable_s11b_2hop,
        w6_high_b_gap,
        enable_s11_w5,
        record_dual_cert,
        enable_w6,
        w22_l1_hybrid,
        w23_sparse_2hop,
        w24a_cfg,
        total,
    )
}

macro_rules! select_query {
    ($q:ident, $ymm:ident, $zmm:ident, $w33:ident, $base:path; $($arg:ident),+) => {{
        #[cfg(target_arch = "x86_64")]
        unsafe {
            #[cfg(not(feature = "strict_v3"))]
            if $q == 3 {
                return super::w33_kernel_v4_d2d4::$w33($($arg),+);
            }
            if $q == 2 {
                return cpu18::$zmm($($arg),+);
            }
            if $q == 1 {
                return cpu18::$ymm($($arg),+);
            }
        }
        $base($($arg),+)
    }};
}

// Safety: `Q` is fixed by the runtime-checked `even_bound_d2_*` entry point.
#[inline(always)]
#[allow(unused_unsafe, unsafe_op_in_unsafe_fn)]
unsafe fn d2_any<const Q: u8, const W: usize>(a: &[u64; W], b: &[u64; W]) -> bool {
    select_query!(Q, any_y, any_z, any_w33_v4_unchecked, dense_and2_any; a, b)
}

#[inline(always)]
#[allow(unused_unsafe, unsafe_op_in_unsafe_fn)]
unsafe fn d2_col<const Q: u8, const W: usize>(a: &[u64; W], b: &[u64; W]) -> i32 {
    select_query!(Q, col_y, col_z, col_w33_v4_unchecked, dense_col2_at_most_one; a, b)
}

#[inline(always)]
#[allow(unused_unsafe, unsafe_op_in_unsafe_fn)]
unsafe fn d2_over<const Q: u8, const W: usize>(
    a: &[u64; W],
    b: &[u64; W],
    cap: usize,
    out: &mut [u16; 16],
) -> Option<usize> {
    select_query!(Q, over_y, over_z, over_w33_v4_unchecked, cpu18::over_word; a, b, cap, out)
}

#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn even_bound_d2_w33_v4<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    even_repair_cap: usize,
    even_passes: usize,
    even_max_attempts: usize,
    dual_sw_half_gate: bool,
    enable_s11b_2hop: bool,
    w6_high_b_gap: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    enable_w6: bool,
    w22_l1_hybrid: bool,
    w23_sparse_2hop: bool,
    w24a_cfg: (u8, u16, u8, u8),
    total: &mut i64,
) -> bool {
    even_bound_d2::<SINGLE, DENSE_W, USE_CHUNKS, 3>(
        code,
        state,
        budget,
        count,
        minavail,
        even_repair_cap,
        even_passes,
        even_max_attempts,
        dual_sw_half_gate,
        enable_s11b_2hop,
        w6_high_b_gap,
        enable_s11_w5,
        record_dual_cert,
        enable_w6,
        w22_l1_hybrid,
        w23_sparse_2hop,
        w24a_cfg,
        total,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn even_bound_d2_avx512<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    even_repair_cap: usize,
    even_passes: usize,
    even_max_attempts: usize,
    dual_sw_half_gate: bool,
    enable_s11b_2hop: bool,
    w6_high_b_gap: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    enable_w6: bool,
    w22_l1_hybrid: bool,
    w23_sparse_2hop: bool,
    w24a_cfg: (u8, u16, u8, u8),
    total: &mut i64,
) -> bool {
    even_bound_d2::<SINGLE, DENSE_W, USE_CHUNKS, 2>(
        code,
        state,
        budget,
        count,
        minavail,
        even_repair_cap,
        even_passes,
        even_max_attempts,
        dual_sw_half_gate,
        enable_s11b_2hop,
        w6_high_b_gap,
        enable_s11_w5,
        record_dual_cert,
        enable_w6,
        w22_l1_hybrid,
        w23_sparse_2hop,
        w24a_cfg,
        total,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn even_bound_d2_avx2<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    even_repair_cap: usize,
    even_passes: usize,
    even_max_attempts: usize,
    dual_sw_half_gate: bool,
    enable_s11b_2hop: bool,
    w6_high_b_gap: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    enable_w6: bool,
    w22_l1_hybrid: bool,
    w23_sparse_2hop: bool,
    w24a_cfg: (u8, u16, u8, u8),
    total: &mut i64,
) -> bool {
    even_bound_d2::<SINGLE, DENSE_W, USE_CHUNKS, 1>(
        code,
        state,
        budget,
        count,
        minavail,
        even_repair_cap,
        even_passes,
        even_max_attempts,
        dual_sw_half_gate,
        enable_s11b_2hop,
        w6_high_b_gap,
        enable_s11_w5,
        record_dual_cert,
        enable_w6,
        w22_l1_hybrid,
        w23_sparse_2hop,
        w24a_cfg,
        total,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt,bmi1,bmi2")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn even_bound_d2_bmi2<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    even_repair_cap: usize,
    even_passes: usize,
    even_max_attempts: usize,
    dual_sw_half_gate: bool,
    enable_s11b_2hop: bool,
    w6_high_b_gap: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    enable_w6: bool,
    w22_l1_hybrid: bool,
    w23_sparse_2hop: bool,
    w24a_cfg: (u8, u16, u8, u8),
    total: &mut i64,
) -> bool {
    even_bound_d2::<SINGLE, DENSE_W, USE_CHUNKS, 0>(
        code,
        state,
        budget,
        count,
        minavail,
        even_repair_cap,
        even_passes,
        even_max_attempts,
        dual_sw_half_gate,
        enable_s11b_2hop,
        w6_high_b_gap,
        enable_s11_w5,
        record_dual_cert,
        enable_w6,
        w22_l1_hybrid,
        w23_sparse_2hop,
        w24a_cfg,
        total,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn even_bound_d2_popcnt<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    even_repair_cap: usize,
    even_passes: usize,
    even_max_attempts: usize,
    dual_sw_half_gate: bool,
    enable_s11b_2hop: bool,
    w6_high_b_gap: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    enable_w6: bool,
    w22_l1_hybrid: bool,
    w23_sparse_2hop: bool,
    w24a_cfg: (u8, u16, u8, u8),
    total: &mut i64,
) -> bool {
    even_bound_d2::<SINGLE, DENSE_W, USE_CHUNKS, 0>(
        code,
        state,
        budget,
        count,
        minavail,
        even_repair_cap,
        even_passes,
        even_max_attempts,
        dual_sw_half_gate,
        enable_s11b_2hop,
        w6_high_b_gap,
        enable_s11_w5,
        record_dual_cert,
        enable_w6,
        w22_l1_hybrid,
        w23_sparse_2hop,
        w24a_cfg,
        total,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn even_bound_d2_scalar<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    even_repair_cap: usize,
    even_passes: usize,
    even_max_attempts: usize,
    dual_sw_half_gate: bool,
    enable_s11b_2hop: bool,
    w6_high_b_gap: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    enable_w6: bool,
    w22_l1_hybrid: bool,
    w23_sparse_2hop: bool,
    w24a_cfg: (u8, u16, u8, u8),
    total: &mut i64,
) -> bool {
    even_bound_d2::<SINGLE, DENSE_W, USE_CHUNKS, 0>(
        code,
        state,
        budget,
        count,
        minavail,
        even_repair_cap,
        even_passes,
        even_max_attempts,
        dual_sw_half_gate,
        enable_s11b_2hop,
        w6_high_b_gap,
        enable_s11_w5,
        record_dual_cert,
        enable_w6,
        w22_l1_hybrid,
        w23_sparse_2hop,
        w24a_cfg,
        total,
    )
}

/// Addendum 18g `#110` (`+s11b4`) + `#1029` (`+s11b6`): exact monotone two-phase `S11b` 2-hop row budgeter.
/// Phase 0 (`wide_gap == 0`) is 100.000% identical to legacy `two_hop_reset_done`;
/// Phase 1 (`wide_gap > 0`, entered ONLY when Phase 0 ends with `gap in 3..=wide_gap`) allows up to
/// `wide_rows` (`16` for `+s11b4`, `24` for `+s11b6`) wide-gap 2-hop rows and uncapped 2-hop +
/// one-shot `failed_mask` reset once `gap <= 2`.
struct S11bRows {
    enabled: bool,
    two_hop_gap: i64,
    wide_rows_left: u8,
    two_hop_reset_done: bool,
    tight2_reset_done: bool,
}

impl S11bRows {
    #[inline(always)]
    fn new(enabled: bool, base_gap: i64, wide_gap: i64, wide_rows: u8) -> Self {
        let wide = wide_gap > 0;
        Self {
            enabled,
            two_hop_gap: if wide { wide_gap } else { base_gap },
            wide_rows_left: if wide { wide_rows } else { 0 },
            two_hop_reset_done: false,
            tight2_reset_done: !wide,
        }
    }

    #[inline(always)]
    fn enter_row(&mut self, gap: i64) -> (bool, bool) {
        let allow_two_hop = self.enabled
            && gap <= self.two_hop_gap
            && (gap <= 2 || self.wide_rows_left != 0);

        let first_reset = allow_two_hop && !self.two_hop_reset_done;
        let tight_reset = self.enabled && gap <= 2 && !self.tight2_reset_done;
        self.two_hop_reset_done |= first_reset;
        self.tight2_reset_done |= tight_reset;

        (allow_two_hop, first_reset || tight_reset)
    }

    #[inline(always)]
    fn charge_attempt(&mut self, gap: i64, allow_two_hop: bool) {
        if gap > 2 && allow_two_hop {
            self.wide_rows_left -= 1;
        }
    }

    #[inline(always)]
    fn reset_reachable(&self, best_gap: i64) -> bool {
        self.enabled
            && ((!self.two_hop_reset_done && best_gap <= self.two_hop_gap)
                || (!self.tight2_reset_done && best_gap <= 2))
    }
}

/// Addendum 18g `#110` (`+mpd2`): `probe_d2_mode = 4` `even_bound_d2` arguments
/// `(run_ev, ev_passes, ev_att, c1_gap, c1_att, c2_bridge)`.
#[inline(always)]
fn mid_pd2_even_args(gap: i64, repair_cap: usize) -> (bool, usize, usize, u8, u16, u8) {
    (
        repair_cap > 0 && gap <= 14,
        1,
        16,
        14,
        12,
        if gap <= 8 { u8::MAX } else { 6 },
    )
}

/// Wave BB-12 (`+bbpd2p`): overflow-safe fractional-D2 entry gate (`mode == 1 || mode == 5 || 2*sw > budget`).
#[inline(always)]
fn probe_runs_frac2(mode: u8, sw: usize, budget: usize) -> bool {
    mode == 1 || mode == 5 || sw > budget / 2
}

/// Wave BB-12 (`+bbpd2p`): `probe_d2_mode = 5` paced `even_bound_d2` arguments
/// `(run_ev, ev_passes, ev_att, c1_gap, c1_att, c2_bridge)`.
#[inline(always)]
fn bb12_even_args(gap: i64, enabled: bool) -> (bool, usize, usize, u8, u16, u8) {
    (enabled && gap <= 42, 1, 12, 24, 10, 4)
}

/// Wave BB-12 (`+bb620sb`): record observed execution of `even_bound_d2_dispatch` without altering
/// its return value or short-circuit semantics.
#[inline(always)]
fn record_even_call(even_called: &mut Option<&mut bool>, result: bool) -> bool {
    if let Some(flag) = even_called.as_deref_mut() {
        *flag = true;
    }
    result
}

/// Pure-SIMD Wave 5.5c (`#160`) fused non-destructive 2-bit bitboard `even_bound` for `D == 2`:
/// - **`DENSE_W > 0` (`4`, `8`, `12`, `16`)**: stack `[u64; DENSE_W]` in YMM/ZMM registers +
///   `d2_any` / `d2_col` / `d2_over` and the `n_fit == 1` `S11-MinC` case.
/// - **`DENSE_W == 0` & `W16-CPU-2b` (`DENSE_W >= 40`)**: zero-copy `even_attempt_fixed` +
///   AoS `RowChunk` (`USE_CHUNKS = true`) or single-loop `for_each_avail_site` +
///   zero-rollback `j1_sat: [u32; 32]` `S11b` 2-hop probe (`Cond W5-HW-6a/b`)!
/// - Runtime `enable_s11_w5`/`record_dual_cert`/`enable_w6` (`W16-CPU-3` L1i deduplication),
///   locked `Opt_p3` (`#146`/`#147`), `too_many`-only `#[cold] try_s11d`, and `#140` `alive_count` early-abort!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn even_bound_d2<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
    const Q: u8,
>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    even_repair_cap: usize,
    even_passes: usize,
    even_max_attempts: usize,
    dual_sw_half_gate: bool,
    enable_s11b_2hop: bool,
    w6_high_b_gap: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    enable_w6: bool,
    w22_l1_hybrid: bool,
    w23_sparse_2hop: bool,
    w24a_cfg: (u8, u16, u8, u8),
    total: &mut i64,
) -> bool {
    let target = 2 * budget;
    let (eff_cap, passes, max_attempts, init_gap_limit, two_hop_gap) = if enable_s11_w5 {
        // Locked `Opt_p3` (`S11-W5.5`, `#146`/`#147`) + Wave 6 `#195` high-budget cliff fix (`b >= 18`):
        let cap = if code.max_row <= 10 {
            code.max_row.max(8)
        } else {
            8
        };
        let (t_passes, t_max_att, t_gap0, t_h2_gap): (usize, i64, i64, i64) = match budget {
            ..=3 => (1, 12, 6, -1),
            4 => (2, 20, 8, 1),
            5 => (2, 36, 10, 2),
            6..=7 => (2, 44, 10, 2),
            // Wave 24A Cliff #1 (`#115/#116`) + Wave 25 `#01` scale-aware `c1_gap` clamp!
            _ if enable_w6 && w24a_cfg.0 > 0 => {
                let cap = w24a_cfg.0 as i64;
                let c1_gap_cap = if (w24a_cfg.3 & 2) != 0 && code.max_row >= 7 {
                    ((code.m / 12) as i64).clamp(14i64.min(cap), cap)
                } else {
                    cap
                };
                (
                    3,
                    (w24a_cfg.1 as i64).max(72),
                    (2 * budget).min(c1_gap_cap).max(budget.clamp(10, 14)),
                    2,
                )
            }
            8..=17 => (3, 56, budget.clamp(10, 14), 2),
            _ if enable_w6 && w6_high_b_gap => (3, 72, budget.min(24), 2),
            _ => (3, 56, budget.clamp(10, 14), 2),
        };
        (
            cap,
            t_passes,
            t_max_att,
            t_gap0,
            if enable_s11b_2hop { t_h2_gap } else { -1 },
        )
    } else {
        (
            even_repair_cap,
            even_passes.max(1),
            even_max_attempts as i64,
            if w24a_cfg.0 > 0 {
                w24a_cfg.0 as i64
            } else if dual_sw_half_gate {
                10i64
            } else {
                i64::MAX
            },
            if enable_s11b_2hop { 2i64 } else { -1i64 },
        )
    };

    if (target - *total) > init_gap_limit {
        return false;
    }

    state.stats.even_calls += 1;
    let mut attempts = 0i64;
    let max_row = code.max_row;
    let track_dirty = DENSE_W == 0 && code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
    let mut failed_mask: u64 = 0;
    let mut alive_count: i64 = count;
    let wide_max_gap: i64 = if enable_s11b_2hop && two_hop_gap == 2 && budget >= 14 {
        if (w24a_cfg.3 & 64) != 0 {
            6
        } else if (w24a_cfg.3 & 16) != 0 {
            4
        } else {
            0
        }
    } else {
        0
    };
    let mut wide_phase = false;
    let mut wide_no_prog = 0u8;
    let mut s11b_rows = S11bRows::new(enable_s11b_2hop, two_hop_gap, 0, 0);
    // `W12-CPU-1` + Wave 22 `W22-L1-Hybrid` + Wave 23-CPU-v2 (`Cond W23V2-1a`): compile-time
    // `DENSE_W >= 24` gate eliminates ~20 KiB of dead scalar `hr_fixed` code on `DW=12/16`!
    let use_hybrid = SINGLE
        && DENSE_W >= 24
        && fixed_dense_rows(DENSE_W, code.n, code.m, code.hr_fixed_slot, w22_l1_hybrid);
    // Wave 25 `T1-1` (`Cond W25-S8-1` + `#203` ISA gate) + `W25-CPU-Deep-Final` Modules `M4` & `M5b`:
    // - `!HAS_AVX512`: scalar `fixed16_q` (`~7%` EPYC AVX2 win).
    // - `HAS_AVX512 && w25d_m4`: pure AVX-512F 2-ZMM zero-gather `zmm16_hit_mask_8_10`!
    let w25_cpu = (w24a_cfg.3 & 1) != 0;
    #[cfg(target_arch = "x86_64")]
    let w25d_m4 = (w24a_cfg.3 & 4) != 0;
    let w25d_m5_exact9 = (w24a_cfg.3 & 8) != 0;
    let w29_bridge6 = (w24a_cfg.3 & 32) != 0;
    let w31_v4 = crate::simd::HAS_NATIVE_V4
        && (state.w31_kernel_flags & (crate::state::W31K_V4_SIMD | crate::state::W31K_V4_D2D4)) != 0;
    let d2zmm = (w24a_cfg.3 & 128) != 0 || w31_v4;
    let fixed12_16_eligible = SINGLE
        && matches!(DENSE_W, 12 | 16)
        && matches!(code.hr_fixed_slot, 8 | 10)
        && code.m.saturating_mul(DENSE_W * 8) > 16 * 1024
        && (code.n >> 6) < DENSE_W;
    let has_avx512 = Q >= 2;
    let fixed12_16_q = (!has_avx512 || Q == 3) && w25_cpu && fixed12_16_eligible;
    #[cfg(target_arch = "x86_64")]
    let use_zmm12_16 = has_avx512 && Q != 3 && (w25d_m4 || w31_v4) && fixed12_16_eligible;
    #[cfg(not(target_arch = "x86_64"))]
    let use_zmm12_16 = false;
    let compact_query = use_hybrid || fixed12_16_q;
    let compact_over = compact_query || use_zmm12_16 || (Q == 3 && fixed12_16_eligible);
    let use_sparse_2hop = w23_sparse_2hop && fixed12_16_eligible;
    let previously_fixed_over = fixed12_16_q
        && DENSE_W == 16
        && code.m.saturating_mul(16 * 8) > 48 * 1024;
    let order_as_dense = fixed12_16_eligible && !previously_fixed_over;

    let mut bridge_only = false;
    'repair_phase: loop {
        'repair_passes: {
    for pass in 0..passes {
        let mut alive_at_pass_start = alive_count;
        let mut pass_alive_tried = 0i64;
        let mut pass_attempts = 0i64;
        let mut pass_progress = false;
        let stop_bound = if record_dual_cert && pass == 0 {
            target - 1
        } else {
            target
        };

        for degree in minavail..=max_row {
            let mut k = unsafe { *state.head.get_unchecked(degree) };
            while k >= 0 {
                let k_idx = k as usize;
                let row = unsafe { *state.ids.get_unchecked(k_idx) } as usize;
                k = unsafe { *state.next.get_unchecked(k_idx) };

                // Trap #23 one-shot reset + `#109` `+c2b6` strict 1-hop bridge tail +
                // `#110` `+s11b4` exact monotone two-phase `S11bRows` budgeter.
                let cur_gap = target - *total;
                if (bridge_only && cur_gap <= 6)
                    || (wide_phase && cur_gap >= 5 && wide_no_prog >= 8)
                {
                    break 'repair_passes;
                }
                let (raw_two_hop, reset_failed) = s11b_rows.enter_row(cur_gap);
                let allow_two_hop = !bridge_only && raw_two_hop;
                if reset_failed && !bridge_only {
                    failed_mask = 0;
                    alive_count = count;
                    alive_at_pass_start = count;
                    pass_alive_tried = pass_attempts;
                }
                if pass > 0 && k_idx < 64 && (failed_mask & (1u64 << k_idx)) != 0 {
                    pass_attempts += 1;
                    continue;
                }

                if attempts >= max_attempts {
                    break 'repair_passes;
                }
                // `#140` / `#144` #5 exact `alive_count` early-abort + Wave 24A Cliff #2 (`#115/#117`):
                // when `w24a_cfg.2 > 0`, keep lifting while `*total < s18_need` AND `*total + rem_alive_cap >= s18_need`!
                let rem_this_pass = (alive_at_pass_start - pass_alive_tried).max(0);
                let rem_alive_cap = (max_attempts - attempts)
                    .min(rem_this_pass + ((passes - 1 - pass) as i64) * alive_count);
                let s18_bridge_done = if w24a_cfg.2 == 0 || wide_phase {
                    true
                } else if w24a_cfg.2 == u8::MAX {
                    false
                } else {
                    let s18_need = target.saturating_sub(w24a_cfg.2 as i64);
                    *total >= s18_need || *total + rem_alive_cap < s18_need
                };
                let stop_for_d2 = *total + rem_alive_cap <= stop_bound
                    && !s11b_rows.reset_reachable(target - (*total + rem_alive_cap));
                if stop_for_d2 {
                    if s18_bridge_done {
                        break 'repair_passes;
                    }
                    if w29_bridge6 && !wide_phase && cur_gap <= 12 {
                        bridge_only = true;
                    }
                }
                s11b_rows.charge_attempt(cur_gap, allow_two_hop);
                if wide_phase && cur_gap >= 5 {
                    wide_no_prog = wide_no_prog.saturating_add(1);
                }
                attempts += 1;
                pass_attempts += 1;
                pass_alive_tried += 1;
                state.stats.even_attempts += 1;

                // Wave 7/8/9 `W7-C1` + `W7-C2` + `W8-C3` + `W9-INT8` + Wave 16 `W16-CPU-2b` + Wave 22 `W22-L1-Hybrid`:
                // worker-state-hoisted dual-list undo + 2-phase `G2-First` when `w22_l1_hybrid && !track_dirty`.
                let mut too_many = false;
                let mut dense_over = [0u16; 16];
                let mut dense_num_over = 0usize;
                if SINGLE
                    && ((DENSE_W == 0 && !USE_CHUNKS)
                        || (DENSE_W >= 24
                            && fixed_dense_rows(
                                DENSE_W,
                                code.n,
                                code.m,
                                code.hr_fixed_slot,
                                w22_l1_hybrid,
                            )))
                    && eff_cap <= 10
                    && code.hr_fixed_slot != 0
                {
                    #[cfg(feature = "profile_stats")]
                    let mut used_s11b_this_row = false;
                    let g2_first = w22_l1_hybrid && !track_dirty;
                    let res = if code.hr_fixed_slot == 8 {
                        even_attempt_fixed::<8>(
                            code,
                            &code.hr_fixed8,
                            state,
                            row,
                            eff_cap,
                            allow_two_hop,
                            track_dirty,
                            enable_s11_w5,
                            record_dual_cert,
                            g2_first,
                            #[cfg(feature = "profile_stats")]
                            &mut used_s11b_this_row,
                        )
                    } else if code.hr_fixed_slot == 10 {
                        even_attempt_fixed::<10>(
                            code,
                            &code.hr_fixed10,
                            state,
                            row,
                            eff_cap,
                            allow_two_hop,
                            track_dirty,
                            enable_s11_w5,
                            record_dual_cert,
                            g2_first,
                            #[cfg(feature = "profile_stats")]
                            &mut used_s11b_this_row,
                        )
                    } else {
                        even_attempt_fixed::<12>(
                            code,
                            &code.hr_fixed12,
                            state,
                            row,
                            eff_cap,
                            allow_two_hop,
                            track_dirty,
                            enable_s11_w5,
                            record_dual_cert,
                            g2_first,
                            #[cfg(feature = "profile_stats")]
                            &mut used_s11b_this_row,
                        )
                    };
                    match res {
                        FixedAttempt::Ok => {
                            pass_progress = true;
                            wide_no_prog = 0;
                            state.stats.even_successes += 1;
                            *total += 1;
                            if *total > target {
                                state.stats.even_prunes += 1;
                                #[cfg(feature = "profile_stats")]
                                {
                                    if used_s11b_this_row {
                                        state.stats.profile.prune_s11b_2hop += 1;
                                    } else {
                                        state.stats.profile.prune_even_d2 += 1;
                                    }
                                }
                                return true;
                            }
                            continue;
                        }
                        FixedAttempt::Failed => {
                            if k_idx < 64 && (failed_mask & (1u64 << k_idx)) == 0 {
                                failed_mask |= 1u64 << k_idx;
                                alive_count -= 1;
                            }
                            continue;
                        }
                        FixedAttempt::TooMany => {
                            too_many = true;
                        }
                    }
                } else if DENSE_W > 0 {
                    if compact_over {
                        // `W12-CPU-1` + Wave 25 `T1-1` + `#119`: L1d `hr_fixed` overload scan (`16-20 B` vs `96-384 B` L2 `dense_row`!).
                        let hr = if matches!(DENSE_W, 12 | 16) {
                            hr_fixed_slice_8_10(code, row, w25d_m5_exact9)
                        } else {
                            hr_fixed_slice(code, row)
                        };
                        let cap_lim = eff_cap.min(16);
                        #[cfg(target_arch = "x86_64")]
                        let over_mask = if ((Q == 3 && fixed12_16_eligible)
                            || (d2zmm && use_zmm12_16))
                            && !too_many
                            && hr.len() <= 10
                        {
                            let ge2 = unsafe { as_arr::<DENSE_W>(&state.load_ge2) };
                            if Q == 3 {
                                Some(super::w33_kernel_v4_d2d4::probe_hit_mask_w33(
                                    hr,
                                    ge2,
                                    IsaLevel::Avx512Vpopcntdq,
                                ))
                            } else {
                                let use_v4 =
                                    (state.w31_kernel_flags & (crate::state::W31K_V4_SIMD | crate::state::W31K_V4_D2D4)) != 0;
                                Some(unsafe { d2_over_mask(hr, ge2, use_v4) })
                            }
                        } else {
                            None
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let over_mask: Option<u16> = None;
                        if let Some(mask) = over_mask {
                            too_many = d2_collect_hits(
                                hr,
                                mask,
                                cap_lim,
                                order_as_dense,
                                &mut dense_over[..],
                                &mut dense_num_over,
                            );
                        } else {
                            for &q_u16 in hr {
                                let u = q_u16 as usize;
                                if ((unsafe { *state.load_ge2.get_unchecked(u >> 6) } >> (u & 63))
                                    & 1)
                                    != 0
                                {
                                    if dense_num_over >= cap_lim {
                                        too_many = true;
                                        break;
                                    }
                                    unsafe {
                                        *dense_over.get_unchecked_mut(dense_num_over) = q_u16;
                                    }
                                    dense_num_over += 1;
                                }
                            }
                            if order_as_dense && !too_many && dense_num_over > 1 {
                                dense_over[..dense_num_over].sort_unstable();
                            }
                        }
                    } else {
                        // Zero-`popcnt` YMM/ZMM capped overload scan (`0` drift).
                        let row_bits = unsafe { as_arr::<DENSE_W>(code.dense_row(row)) };
                        let ge2 = unsafe { as_arr::<DENSE_W>(&state.load_ge2) };
                        let mut pending = [0u16; 16];
                        match unsafe { d2_over::<Q, DENSE_W>(row_bits, ge2, eff_cap, &mut pending) }
                        {
                            None => too_many = true,
                            Some(n) => {
                                let end = dense_num_over + n;
                                dense_over[dense_num_over..end].copy_from_slice(&pending[..n]);
                                dense_num_over = end;
                            }
                        }
                    }
                } else {
                    // Single-pass fused overload collection with immediate early exit when > eff_cap!
                    state.overloaded.clear();
                    if USE_CHUNKS {
                        let cw = code.row_chunk_words_u16(row);
                        let cm = code.row_chunk_masks(row);
                        for ci in 0..cw.len() {
                            let w = unsafe { *cw.get_unchecked(ci) } as usize;
                            let mut ov = unsafe { *cm.get_unchecked(ci) }
                                & unsafe { *state.load_ge2.get_unchecked(w) };
                            if ov != 0 {
                                if state.overloaded.len() + (ov.count_ones() as usize) > eff_cap {
                                    too_many = true;
                                    break;
                                }
                                let base = w << 6;
                                while ov != 0 {
                                    let b = ov.trailing_zeros() as usize;
                                    ov &= ov - 1;
                                    state.overloaded.push((base + b) as u32);
                                }
                            }
                        }
                    } else {
                        let avail = &state.available;
                        let avail8 = &state.available_u8;
                        let avail16 = &state.available_u16;
                        let g2 = &state.load_ge2;
                        let over = &mut state.overloaded;
                        if !p0_for_each_avail_site!(
                            SINGLE,
                            code,
                            avail,
                            avail8,
                            avail16,
                            row,
                            |site| {
                                if (unsafe { *g2.get_unchecked(site >> 6) }
                                    & (1u64 << (site & 63)))
                                    != 0
                                {
                                    if over.len() >= eff_cap {
                                        false
                                    } else {
                                        over.push(site as u32);
                                        true
                                    }
                                } else {
                                    true
                                }
                            },
                        ) {
                            too_many = true;
                        }
                    }
                }

                if too_many {
                    // `too_many`-only `S11d` (`#146`/`#147`); skipped for `w <= 10` under `W6-E` (`#191`: 0.0% prunes!).
                    if enable_s11_w5
                        && code.has_check_overlaps
                        && !(enable_w6 && code.max_row <= 10)
                    {
                        #[cfg(feature = "profile_stats")]
                        {
                            state.stats.profile.s11d_calls += 1;
                        }
                        match try_s11d::<DENSE_W>(code, state, row, track_dirty) {
                            S11dResult::Prune => {
                                state.stats.even_prunes += 1;
                                #[cfg(feature = "profile_stats")]
                                {
                                    state.stats.profile.s11d_hits += 1;
                                    state.stats.profile.s11d_empty_prunes += 1;
                                    state.stats.profile.prune_s11d += 1;
                                }
                                return true;
                            }
                            S11dResult::Hit => {
                                pass_progress = true;
                                wide_no_prog = 0;
                                state.stats.even_successes += 1;
                                #[cfg(feature = "profile_stats")]
                                {
                                    state.stats.profile.s11d_hits += 1;
                                }
                                *total += 1;
                                if *total > target {
                                    state.stats.even_prunes += 1;
                                    #[cfg(feature = "profile_stats")]
                                    {
                                        state.stats.profile.prune_s11d += 1;
                                    }
                                    return true;
                                }
                                continue;
                            }
                            S11dResult::Miss => {}
                        }
                    }
                    if k_idx < 64 && (failed_mask & (1u64 << k_idx)) == 0 {
                        failed_mask |= 1u64 << k_idx;
                        alive_count -= 1;
                    }
                    continue;
                }

                let repair_mark = if record_dual_cert {
                    state.even_repairs.len()
                } else {
                    0
                };
                #[cfg(feature = "profile_stats")]
                let mut used_s11b_this_row = false;

                if DENSE_W > 0 {
                    // Stack-resident `[u64; DENSE_W]` trial bitboards (0-cycle rollback!) + `W12-CPU-1` hybrid
                    // + Wave BB-10 (`+d2zmm`): `G2-First` lazy `t_ge1` materialization (`0.000%` drift).
                    let use_d2zmm_g2first = d2zmm && use_zmm12_16 && dense_num_over > 0;
                    let primary_live = if use_d2zmm_g2first {
                        let sites = if code.hr_fixed_slot == 8 {
                            &code.hr_fixed8(row)[..]
                        } else {
                            &code.hr_fixed10(row)[..]
                        };
                        D2Live {
                            sites,
                            mask: state.avail_word(code, row),
                        }
                    } else {
                        D2_EMPTY
                    };
                    let mut lazy_ge1: Option<[u64; DENSE_W]> = None;
                    let mut g1_pending = use_d2zmm_g2first;
                    let mut t_ge1 = [0u64; DENSE_W];
                    let mut t_ge2 = [0u64; DENSE_W];
                    if use_d2zmm_g2first {
                        t_ge2 = d2_trial_ge2(
                            unsafe { as_arr::<DENSE_W>(&state.load_ge1) },
                            unsafe { as_arr::<DENSE_W>(&state.load_ge2) },
                            primary_live,
                            D2_EMPTY,
                        );
                    } else if use_hybrid {
                        unsafe {
                            dense_copy2::<DENSE_W>(
                                &mut t_ge1,
                                &mut t_ge2,
                                as_arr::<DENSE_W>(&state.load_ge1),
                                as_arr::<DENSE_W>(&state.load_ge2),
                            );
                        }
                        hybrid_frac2_add_live::<DENSE_W>(
                            code,
                            state.avail_word(code, row),
                            row,
                            &mut t_ge1,
                            &mut t_ge2,
                        );
                    } else if Q == 3 {
                        unsafe {
                            t_ge1 = *as_arr::<DENSE_W>(&state.load_ge1);
                            t_ge2 = *as_arr::<DENSE_W>(&state.load_ge2);
                            super::w33_kernel_v4_d2d4::d2_add_w33(
                                &mut t_ge1,
                                &mut t_ge2,
                                as_arr::<DENSE_W>(code.dense_row(row)),
                                as_arr::<DENSE_W>(&state.free_mask),
                                IsaLevel::Avx512Vpopcntdq,
                            );
                        }
                    } else {
                        unsafe {
                            dense_frac2_copy_add::<DENSE_W>(
                                &mut t_ge1,
                                &mut t_ge2,
                                as_arr::<DENSE_W>(&state.load_ge1),
                                as_arr::<DENSE_W>(&state.load_ge2),
                                as_arr::<DENSE_W>(code.dense_row(row)),
                                as_arr::<DENSE_W>(&state.free_mask),
                            );
                        }
                    }
                    macro_rules! ensure_d2_ge1 {
                        () => {
                            if g1_pending {
                                t_ge1 = *d2_ready_ge1(
                                    &mut lazy_ge1,
                                    unsafe { as_arr::<DENSE_W>(&state.load_ge1) },
                                    primary_live,
                                );
                                g1_pending = false;
                            }
                        };
                    }

                    let num_over = dense_num_over;
                    let mut ok = true;
                    let mut oi = 0;
                    while oi < num_over {
                        let site = unsafe { *dense_over.get_unchecked(oi) } as usize;
                        oi += 1;
                        let site_w = site >> 6;
                        let site_bit = 1u64 << (site & 63);
                        let mut repair: i32 = -1;
                        let mut cands_2hop = [(0u32, 0u32); 5];
                        let mut n_2hop = 0usize;

                        let vc_slice = if SINGLE {
                            code.vc_packed(site)
                        } else {
                            code.vc(site)
                        };
                        // Zero-cost `#144` #4 `S11-MinC`: skips popcnt when `n_fit == 1`!
                        let use_minc = enable_s11_w5 && vc_slice.len() <= 6;
                        let mut fit_checks = [0u32; 16];
                        let mut n_fit = 0usize;

                        let zmm_no_stlf = SINGLE && use_zmm12_16 && d2zmm;
                        let saved_g2 = t_ge2[site_w];
                        if !zmm_no_stlf {
                            t_ge2[site_w] = saved_g2 & !site_bit;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if use_zmm12_16 {
                            if !allow_two_hop {
                                let (r, nf) = unsafe {
                                    zmm12_16_scan_1hop(
                                        code,
                                        state,
                                        &t_ge2,
                                        vc_slice,
                                        use_minc,
                                        w25d_m5_exact9,
                                        zmm_no_stlf,
                                        &mut fit_checks,
                                    )
                                };
                                repair = r;
                                n_fit = nf;
                            } else {
                                let (r, nf, n2) = unsafe {
                                    zmm12_16_scan_2hop(
                                        code,
                                        state,
                                        &t_ge2,
                                        vc_slice,
                                        use_minc,
                                        w25d_m5_exact9,
                                        zmm_no_stlf,
                                        &mut fit_checks,
                                        &mut cands_2hop,
                                    )
                                };
                                repair = r;
                                n_fit = nf;
                                n_2hop = n2;
                            }
                        } else if !allow_two_hop {
                            for &entry in vc_slice {
                                let check = if SINGLE {
                                    (entry >> 6) as usize
                                } else {
                                    entry as usize
                                };
                                if !state.unsatisfied(check) {
                                    let hit = if compact_query {
                                        if matches!(DENSE_W, 12 | 16) {
                                            fixed_any_hit_8_10(
                                                hr_fixed_slice_8_10(code, check, w25d_m5_exact9),
                                                &t_ge2,
                                            )
                                        } else {
                                            hybrid_fixed_any_hit(code, check, &t_ge2)
                                        }
                                    } else {
                                        unsafe {
                                            d2_any::<Q, DENSE_W>(
                                                as_arr::<DENSE_W>(code.dense_row(check)),
                                                &t_ge2,
                                            )
                                        }
                                    };
                                    if !hit {
                                        if use_minc {
                                            fit_checks[n_fit] = check as u32;
                                            n_fit += 1;
                                        } else {
                                            repair = check as i32;
                                            break;
                                        }
                                    }
                                }
                            }
                        } else {
                            for &entry in vc_slice {
                                let check = if SINGLE {
                                    (entry >> 6) as usize
                                } else {
                                    entry as usize
                                };
                                if !state.unsatisfied(check) {
                                    if n_fit > 0 {
                                        let hit = if compact_query {
                                            if matches!(DENSE_W, 12 | 16) {
                                                fixed_any_hit_8_10(
                                                    hr_fixed_slice_8_10(
                                                        code,
                                                        check,
                                                        w25d_m5_exact9,
                                                    ),
                                                    &t_ge2,
                                                )
                                            } else {
                                                hybrid_fixed_any_hit(code, check, &t_ge2)
                                            }
                                        } else {
                                            unsafe {
                                                d2_any::<Q, DENSE_W>(
                                                    as_arr::<DENSE_W>(code.dense_row(check)),
                                                    &t_ge2,
                                                )
                                            }
                                        };
                                        // `W9-CPU3b`: branchless predicated append (`n_fit <= 6 < 16`).
                                        unsafe {
                                            *fit_checks.get_unchecked_mut(n_fit) = check as u32;
                                        }
                                        n_fit += usize::from(!hit);
                                        continue;
                                    }
                                    let col = if compact_query || use_sparse_2hop {
                                        if matches!(DENSE_W, 12 | 16) {
                                            fixed_col_at_most_one_8_10(
                                                hr_fixed_slice_8_10(code, check, w25d_m5_exact9),
                                                &t_ge2,
                                            )
                                        } else {
                                            hybrid_fixed_col_at_most_one(code, check, &t_ge2)
                                        }
                                    } else {
                                        unsafe {
                                            d2_col::<Q, DENSE_W>(
                                                as_arr::<DENSE_W>(code.dense_row(check)),
                                                &t_ge2,
                                            )
                                        }
                                    };
                                    if use_minc {
                                        // `W9-CPU3b`: branchless predicated `fit_checks` & `cands_2hop` append!
                                        unsafe {
                                            *fit_checks.get_unchecked_mut(n_fit) = check as u32;
                                            *cands_2hop.get_unchecked_mut(n_2hop) =
                                                (check as u32, col as u32);
                                        }
                                        n_fit += usize::from(col == -1);
                                        n_2hop += usize::from(col >= 0 && n_2hop < 4);
                                    } else if col == -1 {
                                        repair = check as i32;
                                        break;
                                    } else {
                                        unsafe {
                                            *cands_2hop.get_unchecked_mut(n_2hop) =
                                                (check as u32, col as u32);
                                        }
                                        n_2hop += usize::from(col >= 0 && n_2hop < 4);
                                    }
                                }
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        if !allow_two_hop {
                            for &entry in vc_slice {
                                let check = if SINGLE {
                                    (entry >> 6) as usize
                                } else {
                                    entry as usize
                                };
                                if !state.unsatisfied(check) {
                                    let hit = if compact_query {
                                        if matches!(DENSE_W, 12 | 16) {
                                            fixed_any_hit_8_10(
                                                hr_fixed_slice_8_10(code, check, w25d_m5_exact9),
                                                &t_ge2,
                                            )
                                        } else {
                                            hybrid_fixed_any_hit(code, check, &t_ge2)
                                        }
                                    } else {
                                        unsafe {
                                            d2_any::<Q, DENSE_W>(
                                                as_arr::<DENSE_W>(code.dense_row(check)),
                                                &t_ge2,
                                            )
                                        }
                                    };
                                    if !hit {
                                        if use_minc {
                                            fit_checks[n_fit] = check as u32;
                                            n_fit += 1;
                                        } else {
                                            repair = check as i32;
                                            break;
                                        }
                                    }
                                }
                            }
                        } else {
                            for &entry in vc_slice {
                                let check = if SINGLE {
                                    (entry >> 6) as usize
                                } else {
                                    entry as usize
                                };
                                if !state.unsatisfied(check) {
                                    if n_fit > 0 {
                                        let hit = if compact_query {
                                            if matches!(DENSE_W, 12 | 16) {
                                                fixed_any_hit_8_10(
                                                    hr_fixed_slice_8_10(
                                                        code,
                                                        check,
                                                        w25d_m5_exact9,
                                                    ),
                                                    &t_ge2,
                                                )
                                            } else {
                                                hybrid_fixed_any_hit(code, check, &t_ge2)
                                            }
                                        } else {
                                            unsafe {
                                                d2_any::<Q, DENSE_W>(
                                                    as_arr::<DENSE_W>(code.dense_row(check)),
                                                    &t_ge2,
                                                )
                                            }
                                        };
                                        unsafe {
                                            *fit_checks.get_unchecked_mut(n_fit) = check as u32;
                                        }
                                        n_fit += usize::from(!hit);
                                        continue;
                                    }
                                    let col = if compact_query || use_sparse_2hop {
                                        if matches!(DENSE_W, 12 | 16) {
                                            fixed_col_at_most_one_8_10(
                                                hr_fixed_slice_8_10(code, check, w25d_m5_exact9),
                                                &t_ge2,
                                            )
                                        } else {
                                            hybrid_fixed_col_at_most_one(code, check, &t_ge2)
                                        }
                                    } else {
                                        unsafe {
                                            d2_col::<Q, DENSE_W>(
                                                as_arr::<DENSE_W>(code.dense_row(check)),
                                                &t_ge2,
                                            )
                                        }
                                    };
                                    if use_minc {
                                        unsafe {
                                            *fit_checks.get_unchecked_mut(n_fit) = check as u32;
                                            *cands_2hop.get_unchecked_mut(n_2hop) =
                                                (check as u32, col as u32);
                                        }
                                        n_fit += usize::from(col == -1);
                                        n_2hop += usize::from(col >= 0 && n_2hop < 4);
                                    } else if col == -1 {
                                        repair = check as i32;
                                        break;
                                    } else {
                                        unsafe {
                                            *cands_2hop.get_unchecked_mut(n_2hop) =
                                                (check as u32, col as u32);
                                        }
                                        n_2hop += usize::from(col >= 0 && n_2hop < 4);
                                    }
                                }
                            }
                        }
                        // Unconditionally restore `t_ge2[site_w]` before branching (#67 #1).
                        if !zmm_no_stlf {
                            t_ge2[site_w] = saved_g2;
                        }

                        if use_minc && n_fit > 0 {
                            if n_fit == 1 {
                                repair = fit_checks[0] as i32;
                            } else {
                                // Compositional fix (`#1306` #1): materialize lazy `t_ge1` BEFORE
                                // BOTH `best_minc_avoid_b2` (`PP-5`) and `zmm12_16_best_minc` (`BB-10`)!
                                ensure_d2_ge1!();
                                if state.s18_avoid_b2 {
                                    repair = best_minc_avoid_b2(
                                        code,
                                        &t_ge1,
                                        &state.d4_scratch.b2,
                                        &state.free_mask,
                                        &fit_checks[..n_fit],
                                    );
                                } else {
                                    #[cfg(target_arch = "x86_64")]
                                    if use_zmm12_16 {
                                        let use_v4 = (state.w31_kernel_flags
                                            & (crate::state::W31K_V4_SIMD
                                                | crate::state::W31K_V4_D2D4))
                                            != 0;
                                        repair = unsafe {
                                            zmm12_16_best_minc(
                                                code,
                                                &t_ge1,
                                                &fit_checks,
                                                n_fit,
                                                w25d_m5_exact9,
                                                use_v4,
                                            )
                                        };
                                    } else {
                                        let mut best_c1 = u32::MAX;
                                        for fi in 0..n_fit {
                                            let check = fit_checks[fi] as usize;
                                            let c1 = if compact_query {
                                                if matches!(DENSE_W, 12 | 16) {
                                                    fixed_popcnt_8_10(
                                                        hr_fixed_slice_8_10(
                                                            code,
                                                            check,
                                                            w25d_m5_exact9,
                                                        ),
                                                        &t_ge1,
                                                    )
                                                } else {
                                                    hybrid_fixed_popcnt(code, check, &t_ge1)
                                                }
                                            } else {
                                                unsafe {
                                                    dense_and2_popcnt::<DENSE_W>(
                                                        as_arr::<DENSE_W>(code.dense_row(check)),
                                                        &t_ge1,
                                                    )
                                                }
                                            }
                                            .saturating_sub(1);
                                            if c1 < best_c1 {
                                                best_c1 = c1;
                                                repair = check as i32;
                                                if c1 == 0 {
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    {
                                        let mut best_c1 = u32::MAX;
                                        for fi in 0..n_fit {
                                            let check = fit_checks[fi] as usize;
                                            let c1 = if compact_query {
                                                if matches!(DENSE_W, 12 | 16) {
                                                    fixed_popcnt_8_10(
                                                        hr_fixed_slice_8_10(
                                                            code,
                                                            check,
                                                            w25d_m5_exact9,
                                                        ),
                                                        &t_ge1,
                                                    )
                                                } else {
                                                    hybrid_fixed_popcnt(code, check, &t_ge1)
                                                }
                                            } else {
                                                unsafe {
                                                    dense_and2_popcnt::<DENSE_W>(
                                                        as_arr::<DENSE_W>(code.dense_row(check)),
                                                        &t_ge1,
                                                    )
                                                }
                                            }
                                            .saturating_sub(1);
                                            if c1 < best_c1 {
                                                best_c1 = c1;
                                                repair = check as i32;
                                                if c1 == 0 {
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if repair >= 0 {
                            ensure_d2_ge1!();
                            if use_hybrid {
                                hybrid_frac2_add_live::<DENSE_W>(
                                    code,
                                    state.avail_word(code, repair as usize),
                                    repair as usize,
                                    &mut t_ge1,
                                    &mut t_ge2,
                                );
                            } else if Q == 3 {
                                unsafe {
                                    super::w33_kernel_v4_d2d4::d2_add_w33(
                                        &mut t_ge1,
                                        &mut t_ge2,
                                        as_arr::<DENSE_W>(code.dense_row(repair as usize)),
                                        as_arr::<DENSE_W>(&state.free_mask),
                                        IsaLevel::Avx512Vpopcntdq,
                                    );
                                }
                            } else {
                                // `#191` #2: branchless SIMD commit (`site` already has `t_ge2 == t_ge1 == 1`!).
                                unsafe {
                                    dense_frac2_add::<DENSE_W>(
                                        &mut t_ge1,
                                        &mut t_ge2,
                                        as_arr::<DENSE_W>(code.dense_row(repair as usize)),
                                        as_arr::<DENSE_W>(&state.free_mask),
                                    );
                                }
                            }
                            if record_dual_cert {
                                state.even_repairs.push((repair as u32, site as u32));
                            }
                        } else if n_2hop > 0 {
                            ensure_d2_ge1!();
                            // Protocol `S11b` (`#191` #2 + `W12-CPU-1`): 1-instruction `vpternlogq` or L1d hybrid probe!
                            let mut chained = false;
                            for ci in 0..n_2hop {
                                #[cfg(feature = "profile_stats")]
                                {
                                    state.stats.profile.s11b_probes += 1;
                                }
                                let j1 = cands_2hop[ci].0 as usize;
                                let w_site = cands_2hop[ci].1 as usize;
                                let w_word = w_site >> 6;
                                let w_bit = 1u64 << (w_site & 63);
                                let mut t2_ge2 = [0u64; DENSE_W];
                                if use_hybrid {
                                    t2_ge2 = t_ge2;
                                    let hr_j1 = hr_fixed_slice(code, j1);
                                    let mut m_j1 = state.avail_word(code, j1);
                                    while m_j1 != 0 {
                                        let i = m_j1.trailing_zeros() as usize;
                                        m_j1 &= m_j1 - 1;
                                        let u = unsafe { *hr_j1.get_unchecked(i) } as usize;
                                        let w = u >> 6;
                                        let bit = 1u64 << (u & 63);
                                        t2_ge2[w] |= t_ge1[w] & bit;
                                    }
                                } else {
                                    let j1_bits = code.dense_row(j1);
                                    for w in 0..DENSE_W {
                                        t2_ge2[w] = t_ge2[w]
                                            | (t_ge1[w] & unsafe { *j1_bits.get_unchecked(w) });
                                    }
                                }
                                t2_ge2[w_word] &= !w_bit;
                                let mut j2: i32 = -1;
                                let vc_w = if SINGLE {
                                    code.vc_packed(w_site)
                                } else {
                                    code.vc(w_site)
                                };
                                #[cfg(target_arch = "x86_64")]
                                if use_zmm12_16 {
                                    j2 = unsafe {
                                        zmm12_16_scan_s11b(code, state, &t2_ge2, vc_w, w25d_m5_exact9)
                                    };
                                } else {
                                    for &entry2 in vc_w {
                                        let ch2 = if SINGLE {
                                            (entry2 >> 6) as usize
                                        } else {
                                            entry2 as usize
                                        };
                                        if !state.unsatisfied(ch2) {
                                            let hit2 = if compact_query {
                                                if matches!(DENSE_W, 12 | 16) {
                                                    fixed_any_hit_8_10(
                                                        hr_fixed_slice_8_10(
                                                            code,
                                                            ch2,
                                                            w25d_m5_exact9,
                                                        ),
                                                        &t2_ge2,
                                                    )
                                                } else {
                                                    hybrid_fixed_any_hit(code, ch2, &t2_ge2)
                                                }
                                            } else {
                                                unsafe {
                                                    d2_any::<Q, DENSE_W>(
                                                        as_arr::<DENSE_W>(code.dense_row(ch2)),
                                                        &t2_ge2,
                                                    )
                                                }
                                            };
                                            if !hit2 {
                                                j2 = ch2 as i32;
                                                break;
                                            }
                                        }
                                    }
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                for &entry2 in vc_w {
                                    let ch2 = if SINGLE {
                                        (entry2 >> 6) as usize
                                    } else {
                                        entry2 as usize
                                    };
                                    if !state.unsatisfied(ch2) {
                                        let hit2 = if compact_query {
                                            if matches!(DENSE_W, 12 | 16) {
                                                fixed_any_hit_8_10(
                                                    hr_fixed_slice_8_10(code, ch2, w25d_m5_exact9),
                                                    &t2_ge2,
                                                )
                                            } else {
                                                hybrid_fixed_any_hit(code, ch2, &t2_ge2)
                                            }
                                        } else {
                                            unsafe {
                                                dense_and2_any::<DENSE_W>(
                                                    as_arr::<DENSE_W>(code.dense_row(ch2)),
                                                    &t2_ge2,
                                                )
                                            }
                                        };
                                        if !hit2 {
                                            j2 = ch2 as i32;
                                            break;
                                        }
                                    }
                                }
                                if j2 >= 0 {
                                    // Commit `j1` then `j2` branchlessly (`site, w_site` already `1` in `t_ge2 ⊆ t_ge1`!).
                                    t2_ge2[w_word] |= w_bit;
                                    t_ge2 = t2_ge2;
                                    if use_hybrid {
                                        hybrid_or_live::<DENSE_W>(
                                            code,
                                            state.avail_word(code, j1),
                                            j1,
                                            &mut t_ge1,
                                        );
                                        hybrid_frac2_add_live::<DENSE_W>(
                                            code,
                                            state.avail_word(code, j2 as usize),
                                            j2 as usize,
                                            &mut t_ge1,
                                            &mut t_ge2,
                                        );
                                    } else {
                                        let j1_bits = code.dense_row(j1);
                                        unsafe {
                                            dense_or_and2::<DENSE_W>(
                                                &mut t_ge1,
                                                as_arr::<DENSE_W>(j1_bits),
                                                as_arr::<DENSE_W>(&state.free_mask),
                                            );
                                            dense_frac2_add::<DENSE_W>(
                                                &mut t_ge1,
                                                &mut t_ge2,
                                                as_arr::<DENSE_W>(code.dense_row(j2 as usize)),
                                                as_arr::<DENSE_W>(&state.free_mask),
                                            );
                                        }
                                    }
                                    if record_dual_cert {
                                        state.even_repairs.push((j1 as u32, site as u32));
                                        state.even_repairs.push((j2 as u32, w_site as u32));
                                    }
                                    #[cfg(feature = "profile_stats")]
                                    {
                                        state.stats.profile.s11b_wins += 1;
                                        used_s11b_this_row = true;
                                    }
                                    chained = true;
                                    break;
                                }
                            }
                            if !chained {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        if record_dual_cert {
                            state.even_repairs.truncate(repair_mark);
                        }
                        if k_idx < 64 && (failed_mask & (1u64 << k_idx)) == 0 {
                            failed_mask |= 1u64 << k_idx;
                            alive_count -= 1;
                        }
                        continue;
                    }
                    ensure_d2_ge1!();
                    unsafe {
                        dense_copy2::<DENSE_W>(
                            as_arr_mut::<DENSE_W>(&mut state.load_ge1),
                            as_arr_mut::<DENSE_W>(&mut state.load_ge2),
                            &t_ge1,
                            &t_ge2,
                        );
                    }
                } else {
                    // Sparse / word-chunk (`DENSE_W == 0`): exact 4-byte `state.even_undo` +
                    // `#121` Pillar 6 zero-rollback 2-hop probe (`Cond W5-HW-6a/b`) + `#181` branchless gather!
                    let use_gather = SINGLE && !USE_CHUNKS && code.has_u16_hr && code.max_row <= 16;
                    state.even_undo.clear();
                    if USE_CHUNKS {
                        let cw = code.row_chunk_words_u16(row);
                        let cm = code.row_chunk_masks(row);
                        for ci in 0..cw.len() {
                            let w = unsafe { *cw.get_unchecked(ci) } as usize;
                            let a = unsafe { *cm.get_unchecked(ci) }
                                & unsafe { *state.free_mask.get_unchecked(w) };
                            if a != 0 {
                                unsafe {
                                    let p2 = state.load_ge2.get_unchecked_mut(w);
                                    let not_g2 = a & !*p2;
                                    if not_g2 != 0 {
                                        let p1 = state.load_ge1.get_unchecked_mut(w);
                                        *p2 |= *p1 & not_g2;
                                        *p1 |= not_g2;
                                        if track_dirty {
                                            SearchState::mark_dirty(&mut state.load_dirty, w);
                                        }
                                        let base = w << 6;
                                        let mut m = not_g2;
                                        while m != 0 {
                                            let b = m.trailing_zeros() as usize;
                                            m &= m - 1;
                                            state.even_undo.push((base + b) as u32);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let avail = &state.available;
                        let avail8 = &state.available_u8;
                        let avail16 = &state.available_u16;
                        let g1_mut = &mut state.load_ge1;
                        let g2_mut = &mut state.load_ge2;
                        let undo_mut = &mut state.even_undo;
                        let dirty_mut = &mut state.load_dirty;
                        p0_for_each_avail_site!(SINGLE,
                            code,
                            avail,
                            avail8,
                            avail16,
                            row,
                            |site| {
                                let w = site >> 6;
                                let bit = 1u64 << (site & 63);
                                unsafe {
                                    let p2 = g2_mut.get_unchecked_mut(w);
                                    if (*p2 & bit) == 0 {
                                        let p1 = g1_mut.get_unchecked_mut(w);
                                        *p2 |= *p1 & bit;
                                        *p1 |= bit;
                                        undo_mut.push(site as u32);
                                        if track_dirty {
                                            SearchState::mark_dirty(dirty_mut, w);
                                        }
                                    }
                                }
                                true
                            },
                        );
                    }

                    let num_over = state.overloaded.len();
                    let mut ok = true;
                    let mut oi = 0;
                    while oi < num_over {
                        let site = unsafe { *state.overloaded.get_unchecked(oi) } as usize;
                        oi += 1;
                        let site_w = site >> 6;
                        let site_bit = 1u64 << (site & 63);
                        let mut repair: i32 = -1;
                        let mut cands_2hop = [(0u32, 0u32); 4];
                        let mut n_2hop = 0usize;

                        let vc_slice = if SINGLE {
                            code.vc_packed(site)
                        } else {
                            code.vc(site)
                        };
                        // Zero-cost `#144` #4 `S11-MinC`: skips `c1` completely when `n_fit == 1`!
                        let use_minc = enable_s11_w5 && vc_slice.len() <= 6;
                        let mut fit_checks = [0u32; 8];
                        let mut n_fit = 0usize;

                        let saved_g2 = unsafe { *state.load_ge2.get_unchecked(site_w) };
                        unsafe {
                            *state.load_ge2.get_unchecked_mut(site_w) = saved_g2 & !site_bit;
                        }
                        {
                            let avail = &state.available;
                            let avail8 = &state.available_u8;
                            let avail16 = &state.available_u16;
                            let g2 = &state.load_ge2;
                            if !allow_two_hop {
                                for &entry in vc_slice {
                                    let check = if SINGLE {
                                        (entry >> 6) as usize
                                    } else {
                                        entry as usize
                                    };
                                    if !state.unsatisfied(check) {
                                        let fits = if USE_CHUNKS {
                                            let cw = code.row_chunk_words_u16(check);
                                            let cm = code.row_chunk_masks(check);
                                            let mut hit = 0u64;
                                            for ci in 0..cw.len() {
                                                let w = unsafe { *cw.get_unchecked(ci) } as usize;
                                                hit |= unsafe { *cm.get_unchecked(ci) }
                                                    & unsafe { *g2.get_unchecked(w) };
                                            }
                                            hit == 0
                                        } else if use_gather {
                                            !sparse_hr_any_hit(code.hr_u16(check), g2)
                                        } else {
                                            p0_for_each_avail_site!(SINGLE,
                                                code,
                                                avail,
                                                avail8,
                                                avail16,
                                                check,
                                                |u| {
                                                    (unsafe { *g2.get_unchecked(u >> 6) }
                                                        & (1u64 << (u & 63)))
                                                        == 0
                                                },
                                            )
                                        };
                                        if fits {
                                            if use_minc {
                                                fit_checks[n_fit] = check as u32;
                                                n_fit += 1;
                                            } else {
                                                repair = check as i32;
                                                break;
                                            }
                                        }
                                    }
                                }
                            } else {
                                for &entry in vc_slice {
                                    let check = if SINGLE {
                                        (entry >> 6) as usize
                                    } else {
                                        entry as usize
                                    };
                                    if !state.unsatisfied(check) {
                                        if use_gather {
                                            if n_fit > 0 {
                                                if !sparse_hr_any_hit(code.hr_u16(check), g2) {
                                                    fit_checks[n_fit] = check as u32;
                                                    n_fit += 1;
                                                }
                                                continue;
                                            }
                                            let col = sparse_hr_col_at_most_one(code.hr_u16(check), g2);
                                            if col == -1 {
                                                if use_minc {
                                                    fit_checks[n_fit] = check as u32;
                                                    n_fit += 1;
                                                } else {
                                                    repair = check as i32;
                                                    break;
                                                }
                                            } else if col >= 0 && n_2hop < 4 {
                                                cands_2hop[n_2hop] = (check as u32, col as u32);
                                                n_2hop += 1;
                                            }
                                            continue;
                                        }
                                        let mut col_cnt = 0u32;
                                        let mut col_site = 0usize;
                                        if USE_CHUNKS {
                                            let cw = code.row_chunk_words_u16(check);
                                            let cm = code.row_chunk_masks(check);
                                            for ci in 0..cw.len() {
                                                let w = unsafe { *cw.get_unchecked(ci) } as usize;
                                                let ov = unsafe { *cm.get_unchecked(ci) }
                                                    & unsafe { *g2.get_unchecked(w) };
                                                if ov != 0 {
                                                    col_cnt += ov.count_ones();
                                                    if col_cnt > 1 || n_fit > 0 {
                                                        break;
                                                    }
                                                    col_site = (w << 6)
                                                        + (ov.trailing_zeros() as usize);
                                                }
                                            }
                                        } else {
                                            p0_for_each_avail_site!(
                                                SINGLE,
                                                code,
                                                avail,
                                                avail8,
                                                avail16,
                                                check,
                                                |u| {
                                                    if (unsafe { *g2.get_unchecked(u >> 6) }
                                                        & (1u64 << (u & 63)))
                                                        != 0
                                                    {
                                                        col_cnt += 1;
                                                        if col_cnt > 1 || n_fit > 0 {
                                                            false
                                                        } else {
                                                            col_site = u;
                                                            true
                                                        }
                                                    } else {
                                                        true
                                                    }
                                                },
                                            );
                                        }
                                        if col_cnt == 0 {
                                            if use_minc {
                                                fit_checks[n_fit] = check as u32;
                                                n_fit += 1;
                                            } else {
                                                repair = check as i32;
                                                break;
                                            }
                                        } else if col_cnt == 1 && n_fit == 0 && n_2hop < 4 {
                                            cands_2hop[n_2hop] = (check as u32, col_site as u32);
                                            n_2hop += 1;
                                        }
                                    }
                                }
                            }
                        }
                        // Unconditionally restore `load_ge2[site_w]` before branching (#67 #1).
                        unsafe {
                            *state.load_ge2.get_unchecked_mut(site_w) = saved_g2;
                        }

                        if use_minc && n_fit > 0 {
                            if n_fit == 1 {
                                repair = fit_checks[0] as i32;
                            } else if state.s18_avoid_b2 {
                                repair = best_minc_avoid_b2(
                                    code,
                                    &state.load_ge1,
                                    &state.d4_scratch.b2,
                                    &state.free_mask,
                                    &fit_checks[..n_fit],
                                );
                            } else {
                                let avail = &state.available;
                                let avail8 = &state.available_u8;
                                let avail16 = &state.available_u16;
                                let g1 = &state.load_ge1;
                                let mut best_c1 = u32::MAX;
                                for fi in 0..n_fit {
                                    let check = fit_checks[fi] as usize;
                                    let mut c1 = 0u32;
                                    if USE_CHUNKS {
                                        let cw = code.row_chunk_words_u16(check);
                                        let cm = code.row_chunk_masks(check);
                                        for ci in 0..cw.len() {
                                            let w = unsafe { *cw.get_unchecked(ci) } as usize;
                                            c1 += (unsafe { *cm.get_unchecked(ci) }
                                                & unsafe { *g1.get_unchecked(w) })
                                            .count_ones();
                                        }
                                        c1 = c1.saturating_sub(1);
                                    } else if use_gather {
                                        c1 = sparse_hr_popcnt(code.hr_u16(check), g1)
                                            .saturating_sub(1);
                                    } else {
                                        p0_for_each_avail_site!(SINGLE,
                                            code,
                                            avail,
                                            avail8,
                                            avail16,
                                            check,
                                            |u| {
                                                if u != site
                                                    && (unsafe { *g1.get_unchecked(u >> 6) }
                                                        & (1u64 << (u & 63)))
                                                        != 0
                                                {
                                                    c1 += 1;
                                                }
                                                true
                                            },
                                        );
                                    }
                                    if c1 < best_c1 {
                                        best_c1 = c1;
                                        repair = check as i32;
                                        if c1 == 0 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if repair >= 0 {
                            if USE_CHUNKS {
                                let cw = code.row_chunk_words_u16(repair as usize);
                                let cm = code.row_chunk_masks(repair as usize);
                                for ci in 0..cw.len() {
                                    let w = unsafe { *cw.get_unchecked(ci) } as usize;
                                    let mut a = unsafe { *cm.get_unchecked(ci) }
                                        & unsafe { *state.free_mask.get_unchecked(w) };
                                    if w == site_w {
                                        a &= !site_bit;
                                    }
                                    if a != 0 {
                                        unsafe {
                                            let p1 = state.load_ge1.get_unchecked_mut(w);
                                            let p2 = state.load_ge2.get_unchecked_mut(w);
                                            *p2 |= *p1 & a;
                                            *p1 |= a;
                                        }
                                        if track_dirty {
                                            SearchState::mark_dirty(&mut state.load_dirty, w);
                                        }
                                        let base = w << 6;
                                        let mut m = a;
                                        while m != 0 {
                                            let b = m.trailing_zeros() as usize;
                                            m &= m - 1;
                                            state.even_undo.push((base + b) as u32);
                                        }
                                    }
                                }
                            } else {
                                let avail = &state.available;
                                let avail8 = &state.available_u8;
                                let avail16 = &state.available_u16;
                                let g1_mut = &mut state.load_ge1;
                                let g2_mut = &mut state.load_ge2;
                                let undo_mut = &mut state.even_undo;
                                let dirty_mut = &mut state.load_dirty;
                                p0_for_each_avail_site!(SINGLE,
                                    code,
                                    avail,
                                    avail8,
                                    avail16,
                                    repair as usize,
                                    |u| {
                                        if u != site {
                                            let w = u >> 6;
                                            let bit = 1u64 << (u & 63);
                                            unsafe {
                                                let p1 = g1_mut.get_unchecked_mut(w);
                                                let p2 = g2_mut.get_unchecked_mut(w);
                                                *p2 |= *p1 & bit;
                                                *p1 |= bit;
                                            }
                                            undo_mut.push(u as u32);
                                            if track_dirty {
                                                SearchState::mark_dirty(dirty_mut, w);
                                            }
                                        }
                                        true
                                    },
                                );
                            }
                            if record_dual_cert {
                                state.even_repairs.push((repair as u32, site as u32));
                            }
                        } else if n_2hop > 0 {
                            // Protocol `S11b` zero-rollback 2-hop probe (`#121` Pillar 6, `Cond W5-HW-6a/b`).
                            let mut chained = false;
                            for ci in 0..n_2hop {
                                #[cfg(feature = "profile_stats")]
                                {
                                    state.stats.profile.s11b_probes += 1;
                                }
                                let j1 = cands_2hop[ci].0 as usize;
                                let w_site = cands_2hop[ci].1 as usize;
                                let w_word = w_site >> 6;
                                let w_bit = 1u64 << (w_site & 63);

                                let mut j1_sat = [0u32; 32];
                                let mut sat_cnt = 0usize;
                                let mut sat_overflow = false;
                                if USE_CHUNKS {
                                    let cw = code.row_chunk_words_u16(j1);
                                    let cm = code.row_chunk_masks(j1);
                                    for ci in 0..cw.len() {
                                        let w = unsafe { *cw.get_unchecked(ci) } as usize;
                                        let mut a = unsafe { *cm.get_unchecked(ci) }
                                            & unsafe { *state.free_mask.get_unchecked(w) };
                                        if w == site_w {
                                            a &= !site_bit;
                                        }
                                        if w == w_word {
                                            a &= !w_bit;
                                        }
                                        let mut sat = a
                                            & unsafe { *state.load_ge1.get_unchecked(w) }
                                            & !unsafe { *state.load_ge2.get_unchecked(w) };
                                        if sat != 0 {
                                            if sat_cnt + (sat.count_ones() as usize) > 32 {
                                                sat_overflow = true;
                                                break;
                                            }
                                            let base = w << 6;
                                            while sat != 0 {
                                                let b = sat.trailing_zeros() as usize;
                                                sat &= sat - 1;
                                                j1_sat[sat_cnt] = (base + b) as u32;
                                                sat_cnt += 1;
                                            }
                                        }
                                    }
                                } else {
                                    let avail = &state.available;
                                    let avail8 = &state.available_u8;
                                    let avail16 = &state.available_u16;
                                    let g1 = &state.load_ge1;
                                    let g2 = &state.load_ge2;
                                    p0_for_each_avail_site!(
                                        SINGLE,
                                        code,
                                        avail,
                                        avail8,
                                        avail16,
                                        j1,
                                        |u| {
                                            if u != site && u != w_site {
                                                let w = u >> 6;
                                                let bit = 1u64 << (u & 63);
                                                if (unsafe { *g1.get_unchecked(w) } & bit) != 0
                                                    && (unsafe { *g2.get_unchecked(w) } & bit) == 0
                                                {
                                                    if sat_cnt >= 32 {
                                                        sat_overflow = true;
                                                        false
                                                    } else {
                                                        j1_sat[sat_cnt] = u as u32;
                                                        sat_cnt += 1;
                                                        true
                                                    }
                                                } else {
                                                    true
                                                }
                                            } else {
                                                true
                                            }
                                        },
                                    );
                                }
                                if sat_overflow {
                                    continue;
                                }

                                for idx in 0..sat_cnt {
                                    let u = j1_sat[idx] as usize;
                                    unsafe {
                                        *state.load_ge2.get_unchecked_mut(u >> 6) |=
                                            1u64 << (u & 63);
                                    }
                                }
                                let saved_w = unsafe { *state.load_ge2.get_unchecked(w_word) };
                                unsafe {
                                    *state.load_ge2.get_unchecked_mut(w_word) = saved_w & !w_bit;
                                }

                                let mut j2: i32 = -1;
                                let vc_w = if SINGLE {
                                    code.vc_packed(w_site)
                                } else {
                                    code.vc(w_site)
                                };
                                {
                                    let avail = &state.available;
                                    let avail8 = &state.available_u8;
                                    let avail16 = &state.available_u16;
                                    let g2 = &state.load_ge2;
                                    for &entry2 in vc_w {
                                        let ch2 = if SINGLE {
                                            (entry2 >> 6) as usize
                                        } else {
                                            entry2 as usize
                                        };
                                        if !state.unsatisfied(ch2) {
                                            let fits2 = if USE_CHUNKS {
                                                let cw = code.row_chunk_words_u16(ch2);
                                                let cm = code.row_chunk_masks(ch2);
                                                let mut hit2 = 0u64;
                                                for ci in 0..cw.len() {
                                                    let w =
                                                        unsafe { *cw.get_unchecked(ci) } as usize;
                                                    hit2 |= unsafe { *cm.get_unchecked(ci) }
                                                        & unsafe { *g2.get_unchecked(w) };
                                                }
                                                hit2 == 0
                                            } else if use_gather {
                                                !sparse_hr_any_hit(code.hr_u16(ch2), g2)
                                            } else {
                                                p0_for_each_avail_site!(SINGLE,
                                                    code,
                                                    avail,
                                                    avail8,
                                                    avail16,
                                                    ch2,
                                                    |u| {
                                                        (unsafe { *g2.get_unchecked(u >> 6) }
                                                            & (1u64 << (u & 63)))
                                                            == 0
                                                    },
                                                )
                                            };
                                            if fits2 {
                                                j2 = ch2 as i32;
                                                break;
                                            }
                                        }
                                    }
                                }

                                // Exact aliasing-safe restore order (`Cond W5-HW-6b`):
                                // FIRST restore `load_ge2[w_word] = saved_w`, SECOND clear `j1_sat`!
                                unsafe {
                                    *state.load_ge2.get_unchecked_mut(w_word) = saved_w;
                                }
                                for idx in 0..sat_cnt {
                                    let u = j1_sat[idx] as usize;
                                    unsafe {
                                        *state.load_ge2.get_unchecked_mut(u >> 6) &=
                                            !(1u64 << (u & 63));
                                    }
                                }

                                if j2 >= 0 {
                                    if USE_CHUNKS {
                                        let cw1 = code.row_chunk_words_u16(j1);
                                        let cm1 = code.row_chunk_masks(j1);
                                        for ci in 0..cw1.len() {
                                            let w = unsafe { *cw1.get_unchecked(ci) } as usize;
                                            let mut a = unsafe { *cm1.get_unchecked(ci) }
                                                & unsafe { *state.free_mask.get_unchecked(w) };
                                            if w == site_w {
                                                a &= !site_bit;
                                            }
                                            if w == w_word {
                                                a &= !w_bit;
                                            }
                                            if a != 0 {
                                                unsafe {
                                                    let p1 = state.load_ge1.get_unchecked_mut(w);
                                                    let p2 = state.load_ge2.get_unchecked_mut(w);
                                                    *p2 |= *p1 & a;
                                                    *p1 |= a;
                                                }
                                                if track_dirty {
                                                    SearchState::mark_dirty(
                                                        &mut state.load_dirty,
                                                        w,
                                                    );
                                                }
                                                let base = w << 6;
                                                let mut m = a;
                                                while m != 0 {
                                                    let b = m.trailing_zeros() as usize;
                                                    m &= m - 1;
                                                    state.even_undo.push((base + b) as u32);
                                                }
                                            }
                                        }
                                        let cw2 = code.row_chunk_words_u16(j2 as usize);
                                        let cm2 = code.row_chunk_masks(j2 as usize);
                                        for ci in 0..cw2.len() {
                                            let w = unsafe { *cw2.get_unchecked(ci) } as usize;
                                            let mut a = unsafe { *cm2.get_unchecked(ci) }
                                                & unsafe { *state.free_mask.get_unchecked(w) };
                                            if w == w_word {
                                                a &= !w_bit;
                                            }
                                            if a != 0 {
                                                unsafe {
                                                    let p1 = state.load_ge1.get_unchecked_mut(w);
                                                    let p2 = state.load_ge2.get_unchecked_mut(w);
                                                    *p2 |= *p1 & a;
                                                    *p1 |= a;
                                                }
                                                if track_dirty {
                                                    SearchState::mark_dirty(
                                                        &mut state.load_dirty,
                                                        w,
                                                    );
                                                }
                                                let base = w << 6;
                                                let mut m = a;
                                                while m != 0 {
                                                    let b = m.trailing_zeros() as usize;
                                                    m &= m - 1;
                                                    state.even_undo.push((base + b) as u32);
                                                }
                                            }
                                        }
                                    } else {
                                        let avail = &state.available;
                                        let avail8 = &state.available_u8;
                                        let avail16 = &state.available_u16;
                                        let g1_mut = &mut state.load_ge1;
                                        let g2_mut = &mut state.load_ge2;
                                        let undo_mut = &mut state.even_undo;
                                        let dirty_mut = &mut state.load_dirty;
                                        p0_for_each_avail_site!(SINGLE,
                                            code,
                                            avail,
                                            avail8,
                                            avail16,
                                            j1,
                                            |u| {
                                                if u != site && u != w_site {
                                                    let w = u >> 6;
                                                    let bit = 1u64 << (u & 63);
                                                    unsafe {
                                                        let p1 = g1_mut.get_unchecked_mut(w);
                                                        let p2 = g2_mut.get_unchecked_mut(w);
                                                        *p2 |= *p1 & bit;
                                                        *p1 |= bit;
                                                    }
                                                    undo_mut.push(u as u32);
                                                    if track_dirty {
                                                        SearchState::mark_dirty(dirty_mut, w);
                                                    }
                                                }
                                                true
                                            },
                                        );
                                        p0_for_each_avail_site!(SINGLE,
                                            code,
                                            avail,
                                            avail8,
                                            avail16,
                                            j2 as usize,
                                            |u| {
                                                if u != w_site {
                                                    let w = u >> 6;
                                                    let bit = 1u64 << (u & 63);
                                                    unsafe {
                                                        let p1 = g1_mut.get_unchecked_mut(w);
                                                        let p2 = g2_mut.get_unchecked_mut(w);
                                                        *p2 |= *p1 & bit;
                                                        *p1 |= bit;
                                                    }
                                                    undo_mut.push(u as u32);
                                                    if track_dirty {
                                                        SearchState::mark_dirty(dirty_mut, w);
                                                    }
                                                }
                                                true
                                            },
                                        );
                                    }
                                    if record_dual_cert {
                                        state.even_repairs.push((j1 as u32, site as u32));
                                        state.even_repairs.push((j2 as u32, w_site as u32));
                                    }
                                    #[cfg(feature = "profile_stats")]
                                    {
                                        state.stats.profile.s11b_wins += 1;
                                        used_s11b_this_row = true;
                                    }
                                    chained = true;
                                    break;
                                }
                            }
                            if !chained {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }

                    if !ok {
                        while let Some(s) = state.even_undo.pop() {
                            let u = s as usize;
                            let w = u >> 6;
                            let bit = 1u64 << (u & 63);
                            unsafe {
                                let p2 = state.load_ge2.get_unchecked_mut(w);
                                if (*p2 & bit) != 0 {
                                    *p2 &= !bit;
                                } else {
                                    *state.load_ge1.get_unchecked_mut(w) &= !bit;
                                }
                            }
                        }
                        if record_dual_cert {
                            state.even_repairs.truncate(repair_mark);
                        }
                        if k_idx < 64 && (failed_mask & (1u64 << k_idx)) == 0 {
                            failed_mask |= 1u64 << k_idx;
                            alive_count -= 1;
                        }
                        continue;
                    }
                }

                pass_progress = true;
                wide_no_prog = 0;
                state.stats.even_successes += 1;
                *total += 1;
                if *total > target {
                    state.stats.even_prunes += 1;
                    #[cfg(feature = "profile_stats")]
                    {
                        if used_s11b_this_row {
                            state.stats.profile.prune_s11b_2hop += 1;
                        } else {
                            state.stats.profile.prune_even_d2 += 1;
                        }
                    }
                    return true;
                }
            }
        }

        if !pass_progress {
            break;
        }
    }
        }
        if wide_max_gap > 0 && !wide_phase && (3..=wide_max_gap).contains(&(target - *total)) {
            wide_phase = true;
            wide_no_prog = 0;
            bridge_only = false;
            let wide_rows = if wide_max_gap >= 6 { 24 } else { 16 };
            s11b_rows = S11bRows::new(enable_s11b_2hop, two_hop_gap, wide_max_gap, wide_rows);
            attempts = 0;
            failed_mask = 0;
            alive_count = count;
            continue 'repair_phase;
        }
        return false;
    }
}

#[inline(always)]
fn even_load_generic(state: &SearchState, site: usize) -> i16 {
    if unsafe { *state.frac_mark.get_unchecked(site) } == state.frac_epoch {
        unsafe { *state.frac_load.get_unchecked(site) }
    } else {
        0
    }
}

#[inline(always)]
fn even_add_generic(state: &mut SearchState, site: usize, delta: i16) {
    unsafe {
        let mark = state.frac_mark.get_unchecked_mut(site);
        let load = state.frac_load.get_unchecked_mut(site);
        if *mark != state.frac_epoch {
            *mark = state.frac_epoch;
            *load = delta;
        } else {
            *load += delta;
        }
    }
}

/// Generic `even_bound` fallback for non-default `D != 2` (e.g. `fractional=4`).
#[cold]
#[inline(never)]
fn even_bound_generic<const SINGLE: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    budget: i64,
    count: i64,
    minavail: usize,
    denominator: i64,
    even_repair_cap: usize,
    total: &mut i64,
) -> bool {
    state.stats.even_calls += 1;
    let mut attempts = 0i64;
    let d_i16 = denominator as i16;
    let target = denominator * budget;
    let max_row = code.max_row;

    for degree in minavail..=max_row {
        let mut k = unsafe { *state.head.get_unchecked(degree) };
        while k >= 0 {
            if attempts >= 16 {
                return false;
            }
            let rem_cap = (16 - attempts).min(count - attempts);
            if *total + rem_cap <= target {
                return false;
            }
            attempts += 1;
            state.stats.even_attempts += 1;
            let row = unsafe { *state.ids.get_unchecked(k as usize) } as usize;
            k = unsafe { *state.next.get_unchecked(k as usize) };

            state.changed_v.clear();
            state.changed_delta.clear();
            state.overloaded.clear();

            let hr = code.hr(row);
            if SINGLE {
                let mut mask = state.avail_word(code, row);
                while mask != 0 {
                    let b = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let site = unsafe { *hr.get_unchecked(b) } as usize;
                    even_add_generic(state, site, 1);
                    state.changed_v.push(site as u32);
                    state.changed_delta.push(1);
                    if even_load_generic(state, site) > d_i16 {
                        state.overloaded.push(site as u32);
                    }
                }
            } else {
                let w_start = unsafe { *code.avail_off.get_unchecked(row) } as usize;
                let w_end = unsafe { *code.avail_off.get_unchecked(row + 1) } as usize;
                let mut col_base = 0usize;
                for w in w_start..w_end {
                    let mut mask = unsafe { *state.available.get_unchecked(w) };
                    while mask != 0 {
                        let b = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let site = unsafe { *hr.get_unchecked(col_base + b) } as usize;
                        even_add_generic(state, site, 1);
                        state.changed_v.push(site as u32);
                        state.changed_delta.push(1);
                        if even_load_generic(state, site) > d_i16 {
                            state.overloaded.push(site as u32);
                        }
                    }
                    col_base += 64;
                }
            }

            let num_over = state.overloaded.len();
            let mut ok = num_over <= even_repair_cap;
            let mut oi = 0;
            while oi < num_over && ok {
                let site = unsafe { *state.overloaded.get_unchecked(oi) } as usize;
                oi += 1;
                let mut repair: i32 = -1;
                let vc_slice = if SINGLE {
                    code.vc_packed(site)
                } else {
                    code.vc(site)
                };
                for &entry in vc_slice {
                    let check = if SINGLE {
                        (entry >> 6) as usize
                    } else {
                        entry as usize
                    };
                    if !state.unsatisfied(check) {
                        let fits = p0_for_each_avail_site!(SINGLE,
                            code,
                            &state.available,
                            &state.available_u8,
                            &state.available_u16,
                            check,
                            |other| other == site || even_load_generic(state, other) < d_i16,
                        );
                        if fits {
                            repair = check as i32;
                            break;
                        }
                    }
                }
                if repair < 0 {
                    ok = false;
                    break;
                }
                let r_idx = repair as usize;
                let r_hr = code.hr(r_idx);
                if SINGLE {
                    let mut mask = state.avail_word(code, r_idx);
                    while mask != 0 {
                        let b = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let other = unsafe { *r_hr.get_unchecked(b) } as usize;
                        let delta = if other == site { -1 } else { 1 };
                        even_add_generic(state, other, delta);
                        state.changed_v.push(other as u32);
                        state.changed_delta.push(delta);
                    }
                } else {
                    let w_start = unsafe { *code.avail_off.get_unchecked(r_idx) } as usize;
                    let w_end = unsafe { *code.avail_off.get_unchecked(r_idx + 1) } as usize;
                    let mut col_base = 0usize;
                    for w in w_start..w_end {
                        let mut mask = unsafe { *state.available.get_unchecked(w) };
                        while mask != 0 {
                            let b = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let other = unsafe { *r_hr.get_unchecked(col_base + b) } as usize;
                            let delta = if other == site { -1 } else { 1 };
                            even_add_generic(state, other, delta);
                            state.changed_v.push(other as u32);
                            state.changed_delta.push(delta);
                        }
                        col_base += 64;
                    }
                }
            }

            if !ok {
                let mut idx = state.changed_v.len();
                while idx > 0 {
                    idx -= 1;
                    let v = unsafe { *state.changed_v.get_unchecked(idx) } as usize;
                    let d = unsafe { *state.changed_delta.get_unchecked(idx) };
                    even_add_generic(state, v, -d);
                }
                continue;
            }

            state.stats.even_successes += 1;
            *total += 1;
            if *total > target {
                state.stats.even_prunes += 1;
                return true;
            }
        }
    }
    false
}

/// Wave 9 `W9-L1I`: Cold-outlined `FractionalMode::Uniform` (0% executed on `p_best_w8/w9`).
/// Returns `Some((completion_total, completion_denominator))` if not pruned, or `None` if pruned!
#[cold]
#[inline(never)]
fn run_frac_uniform<const SINGLE: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    sw: usize,
    budget: usize,
    count: usize,
) -> Option<(i64, i64)> {
    state.stats.fractional_calls += 1;
    if state.frac_mark.len() < code.n {
        state.frac_mark.resize(code.n, 0);
        state.frac_load.resize(code.n, 0);
    }
    state.frac_epoch = state.frac_epoch.wrapping_add(1);
    if state.frac_epoch == 0 {
        state.frac_mark.fill(0);
        state.frac_epoch = 1;
    }
    let f_ep = state.frac_epoch;
    let mut maximum: i64 = 0;
    for i in 0..count {
        let row = unsafe { *state.ids.get_unchecked(i) } as usize;
        p0_for_each_avail_site!(SINGLE,
            code,
            &state.available,
            &state.available_u8,
            &state.available_u16,
            row,
            |site| {
                unsafe {
                    let m = state.frac_mark.get_unchecked_mut(site);
                    let l = state.frac_load.get_unchecked_mut(site);
                    if *m != f_ep {
                        *m = f_ep;
                        *l = 1;
                    } else {
                        *l += 1;
                    }
                    if (*l as i64) > maximum {
                        maximum = *l as i64;
                    }
                }
                true
            },
        );
    }
    if (sw as i64) > maximum * (budget as i64) {
        state.stats.fractional_prunes += 1;
        return None;
    }
    Some((sw as i64, maximum))
}

/// Wave 9 `W9-L1I`: Cold-outlined `FractionalMode::Denom(d != 2)` (0% executed on `p_best_w8/w9`).
#[cold]
#[inline(never)]
fn run_frac_generic<const SINGLE: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    denom_u16: u16,
    budget: usize,
    count: usize,
    minavail: usize,
    even_repair_cap: usize,
) -> Option<(i64, i64)> {
    state.stats.fractional_calls += 1;
    if state.frac_mark.len() < code.n {
        state.frac_mark.resize(code.n, 0);
        state.frac_load.resize(code.n, 0);
    }
    state.frac_epoch = state.frac_epoch.wrapping_add(1);
    if state.frac_epoch == 0 {
        state.frac_mark.fill(0);
        state.frac_epoch = 1;
    }
    let f_ep = state.frac_epoch;
    let denominator = denom_u16 as i64;
    let denom_i16 = denom_u16 as i16;
    let target = denominator * (budget as i64);
    let max_row = code.max_row;
    let mut total: i64 = 0;

    for _pass in 0..denom_u16 {
        let mut changed = false;
        for degree in minavail..=max_row {
            let mut k = unsafe { *state.head.get_unchecked(degree) };
            while k >= 0 {
                let row = unsafe { *state.ids.get_unchecked(k as usize) } as usize;
                k = unsafe { *state.next.get_unchecked(k as usize) };
                let fits = p0_for_each_avail_site!(SINGLE,
                    code,
                    &state.available,
                    &state.available_u8,
                    &state.available_u16,
                    row,
                    |site| unsafe {
                        *state.frac_mark.get_unchecked(site) != f_ep
                            || *state.frac_load.get_unchecked(site) < denom_i16
                    },
                );
                if !fits {
                    continue;
                }
                changed = true;
                total += 1;
                if total > target {
                    state.stats.fractional_prunes += 1;
                    return None;
                }
                p0_for_each_avail_site!(SINGLE,
                    code,
                    &state.available,
                    &state.available_u8,
                    &state.available_u16,
                    row,
                    |site| {
                        unsafe {
                            let m = state.frac_mark.get_unchecked_mut(site);
                            let l = state.frac_load.get_unchecked_mut(site);
                            if *m != f_ep {
                                *m = f_ep;
                                *l = 1;
                            } else {
                                *l += 1;
                            }
                        }
                        true
                    },
                );
            }
        }
        if !changed {
            break;
        }
    }

    if even_repair_cap > 0
        && even_bound_generic::<SINGLE>(
            code,
            state,
            budget as i64,
            count as i64,
            minavail,
            denominator,
            even_repair_cap,
            &mut total,
        )
    {
        return None;
    }
    Some((total, denominator))
}

/// Wave 9 `W9-L1I`: Cold-outlined exact MIS bound (0% executed when `leaf_fast == true`).
/// Returns `true` iff pruned!
#[cold]
#[inline(never)]
fn run_mis_bound<const SINGLE: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    count: usize,
    budget: usize,
) -> bool {
    #[cfg(feature = "profile_stats")]
    {
        state.stats.profile.mis_calls += 1;
    }
    if state.site_check_mask.len() < code.n {
        state.site_check_mask.resize(code.n, 0);
    }
    state.touched_sites.clear();
    let scm = &mut state.site_check_mask;
    let touched = &mut state.touched_sites;
    for i in 0..count {
        let row = unsafe { *state.ids.get_unchecked(i) } as usize;
        let bit = 1u64 << i;
        p0_for_each_avail_site!(SINGLE,
            code,
            &state.available,
            &state.available_u8,
            &state.available_u16,
            row,
            |site| {
                let entry = unsafe { scm.get_unchecked_mut(site) };
                if *entry == 0 {
                    touched.push(site as u32);
                }
                *entry |= bit;
                true
            },
        );
    }
    let mut adjacency = [0u64; 63];
    for i in 0..count {
        let mut adj = 1u64 << i;
        let row = unsafe { *state.ids.get_unchecked(i) } as usize;
        p0_for_each_avail_site!(SINGLE,
            code,
            &state.available,
            &state.available_u8,
            &state.available_u16,
            row,
            |site| {
                adj |= unsafe { *scm.get_unchecked(site) };
                true
            },
        );
        adjacency[i] = adj;
    }
    for &site_u32 in touched.iter() {
        unsafe { *scm.get_unchecked_mut(site_u32 as usize) = 0 };
    }
    let all_verts = (1u64 << count) - 1;
    if independent_iter(all_verts, (budget + 1) as i32, &adjacency) {
        state.stats.packing_prunes += 1;
        return true;
    }
    false
}

#[derive(Clone, Copy)]
enum PrepHook {
    PreBound,
    PreDual,
    PostDual,
    PostBound,
    PreBranch,
}

#[cold]
#[inline(never)]
fn store_selected_witness(state: &mut SearchState) {
    let sup = state.selected.support();
    state.found = Some(Witness {
        weight: sup.len(),
        support: sup,
    });
}

#[inline(always)]
fn opt_sort_key(
    opt: BranchOption,
    tie_anchor: u32,
    use_b2_first: bool,
    d4_b0: &[u64],
    d4_b1: &[u64],
    d4_b2: &[u64],
) -> u64 {
    let inv_score = (0xFFFFu32 - ((opt.score as i32 + 0x8000) as u32)) as u64;
    let base = (inv_score << 32) | (opt.site.wrapping_sub(tie_anchor) as u64);
    if use_b2_first {
        let q = opt.site as usize;
        let w = q >> 6;
        let sh = q & 63;
        let lv = (((unsafe { *d4_b2.get_unchecked(w) } >> sh) & 1) << 2)
            | (((unsafe { *d4_b1.get_unchecked(w) } >> sh) & 1) << 1)
            | ((unsafe { *d4_b0.get_unchecked(w) } >> sh) & 1);
        (4u64.saturating_sub(lv) << 48) | base
    } else {
        base
    }
}

#[cold]
#[inline(never)]
fn opts_sort_gt16(
    opts: &mut [BranchOption],
    tie_anchor: u32,
    use_b2_first: bool,
    d4_b0: &[u64],
    d4_b1: &[u64],
    d4_b2: &[u64],
) {
    opts.sort_unstable_by_key(|&o| opt_sort_key(o, tie_anchor, use_b2_first, d4_b0, d4_b1, d4_b2));
}

/// Exclusion-proof sibling sort prioritizing highest `x_q = 0` dual load
/// (`ordering_load DESC -> score DESC -> site tie`), never `x_q = 1` fail-first `hint_g2 ASC`!
#[inline(never)]
fn opts_sort_exclusion(
    opts: &mut [BranchOption],
    tie_anchor: u32,
    mut load: impl FnMut(u32) -> i64,
) {
    use core::cmp::Reverse;
    let n = opts.len();
    if n <= 16 {
        let mut keys = [(Reverse(0i64), 0u64); 16];
        for i in 0..n {
            let o = opts[i];
            keys[i] = (
                Reverse(load(o.site).max(0)),
                opt_sort_key(o, tie_anchor, false, &[], &[], &[]),
            );
        }
        for i in 1..n {
            let opt = opts[i];
            let k = keys[i];
            let mut j = i;
            while j > 0 && keys[j - 1] > k {
                opts[j] = opts[j - 1];
                keys[j] = keys[j - 1];
                j -= 1;
            }
            opts[j] = opt;
            keys[j] = k;
        }
    } else {
        opts.sort_unstable_by_key(|&o| {
            (
                Reverse(load(o.site).max(0)),
                opt_sort_key(o, tie_anchor, false, &[], &[], &[]),
            )
        });
    }
}

/// Wave 29 `#845` (`+s76ff` / `+usb`): outlined fail-first option sort using `S76OrderHints`
/// (`0` heap allocs, `0` icache growth inside `prepare_node`!).
/// - Tight parent `D4` (`tight_d4 == true`): Load-first `(4 - lv, hint_g2, Reverse(score), tie)`.
/// - Otherwise: Gap-first `(hint_g2, 4 - lv, Reverse(score), tie)`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn opts_sort_s76_hints(
    opts: &mut [BranchOption],
    hints: &crate::state::S76OrderHints,
    tie_anchor: u32,
    use_b2_first: bool,
    tight_d4: bool,
    d4_b0: &[u64],
    d4_b1: &[u64],
    d4_b2: &[u64],
) {
    let h_len = (hints.len as usize).min(10);
    let key_of = |opt: BranchOption| -> (i32, i32, u32, u32) {
        let mut hint_g2 = i32::MAX;
        for k in 0..h_len {
            if hints.site[k] == opt.site && (hints.live_mask & (1u16 << k)) != 0 {
                hint_g2 = hints.child_g2[k];
                break;
            }
        }
        let inv_lv: i32 = if use_b2_first {
            let q = opt.site as usize;
            let w = q >> 6;
            let sh = q & 63;
            let lv = (((unsafe { *d4_b2.get_unchecked(w) } >> sh) & 1) << 2)
                | (((unsafe { *d4_b1.get_unchecked(w) } >> sh) & 1) << 1)
                | ((unsafe { *d4_b0.get_unchecked(w) } >> sh) & 1);
            4i32.saturating_sub(lv as i32)
        } else {
            0
        };
        let inv_score = 0xFFFFu32 - ((opt.score as i32 + 0x8000) as u32);
        let tie = opt.site.wrapping_sub(tie_anchor);
        if tight_d4 {
            (inv_lv, hint_g2, inv_score, tie)
        } else {
            (hint_g2, inv_lv, inv_score, tie)
        }
    };
    let n = opts.len();
    if n <= 16 {
        let mut keys = [(0i32, 0i32, 0u32, 0u32); 16];
        for i in 0..n {
            keys[i] = key_of(opts[i]);
        }
        for i in 1..n {
            let opt = opts[i];
            let k = keys[i];
            let mut j = i;
            while j > 0 && keys[j - 1] > k {
                opts[j] = opts[j - 1];
                keys[j] = keys[j - 1];
                j -= 1;
            }
            opts[j] = opt;
            keys[j] = k;
        }
    } else {
        opts.sort_unstable_by_key(|&o| key_of(o));
    }
}

/// Prepare a single search node: runs pruning bounds, check selection, and appends a `DfsFrame`
/// onto `state.frames` (with options pushed onto `state.option_arena`) if branching is needed.
/// Returns `true` iff a new frame was pushed.
#[inline(always)]
fn prepare_node<
    P: SearchProtocol,
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    mut wt: usize,
) -> bool {
    let code = ctx.code;
    let config = ctx.config;

    if let Some(budget) = ctx.node_budget {
        if !budget.take() {
            state.incomplete = true;
            ctx.global_stop.store(true, Ordering::Release);
            return false;
        }
    }
    state.stats.nodes += 1;
    let nodes = state.stats.nodes;
    let base_stop_mask = if config.w6.w29_pp1_active_for(code) {
        63u64
    } else {
        16383u64
    };
    let stop_mask = if ctx.straggler_node_threshold > 0
        && ctx.straggler_node_threshold < base_stop_mask
    {
        (ctx.straggler_node_threshold.next_power_of_two() - 1).min(base_stop_mask)
    } else {
        base_stop_mask
    };
    if nodes == 1 || (nodes & stop_mask) == 0 {
        if ctx.straggler_node_threshold > 0
            && ctx.escalation_tier < ctx.straggler_max_tier
            && !state.stop_after_prepare
            && nodes.saturating_sub(state.task_start_nodes) >= ctx.straggler_node_threshold
        {
            state.task_escalated = true;
        }
        if ctx.next_heartbeat_sec.is_some() || ctx.total_nodes_approx.is_some() {
            maybe_emit_heartbeat(ctx, nodes);
        }
        if let Some(ckpt_stop) = ctx.frontier_ckpt_stop {
            if config.frontier_ckpt_secs > 0
                && ctx.start.elapsed().as_secs() >= config.frontier_ckpt_secs
            {
                ckpt_stop.store(true, Ordering::Release);
            }
        }
        if ctx.global_stop.load(Ordering::Relaxed)
            || ctx.start.elapsed().as_secs_f64() >= config.time_limit_secs
        {
            if !ctx.global_stop.load(Ordering::Relaxed) {
                state.incomplete = true;
                ctx.global_stop.store(true, Ordering::Release);
            }
            return false;
        }
    }

    let limit = root_effective_w.min(code.n);
    #[cfg(feature = "profile_stats")]
    {
        state.stats.profile.nodes_by_wt[wt.min(47)] += 1;
        state.stats.profile.nodes_by_budget[limit.saturating_sub(wt).min(47)] += 1;
    }

    if state.bad > 0 {
        state.stats.coset_prunes += 1;
        state.set_trace_tag("p0:coset_entry");
        #[cfg(feature = "profile_stats")]
        {
            state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
            state.stats.profile.prunes_by_budget[limit.saturating_sub(wt).min(47)] += 1;
            state.stats.profile.prune_coset_entry += 1;
        }
        return false;
    }

    if state.sw == 0 {
        // `#121` Pillar 3 (`Cond W5-HW-3`) + Wave-9 (`#144` §6): ~10 ns exact dual-logical test,
        // cross-verified via `stab_basis` on hit, strictly for nonempty support with `wt <= limit`.
        if !state.selected_list.is_empty()
            && state.selected_list.len() <= limit
            && code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
            && code.stab_basis.is_nontrivial_words(state.selected.words())
        {
            debug_assert!(code.in_kernel_words(state.selected.words()));
            store_selected_witness(state);
            ctx.global_stop.store(true, Ordering::Release);
        } else {
            state.set_trace_tag("p0:sw0_trivial");
            #[cfg(feature = "profile_stats")]
            {
                state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                state.stats.profile.prunes_by_budget[limit.saturating_sub(wt).min(47)] += 1;
                state.stats.profile.prune_sw0_trivial += 1;
            }
        }
        return false;
    }

    if wt >= limit {
        state.set_trace_tag("p0:wt_limit");
        #[cfg(feature = "profile_stats")]
        {
            state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
            state.stats.profile.prunes_by_budget[0] += 1;
            state.stats.profile.prune_wt_limit += 1;
        }
        return false;
    }
    let mut budget = limit - wt;
    // === W35-TIER ===
    // Per-subtree dynamic straggler escalation: `state.task_escalated` is ALWAYS `false` on Tier 0!
    if state.task_escalated
        && try_peel_straggler_subtree::<P>(ctx, state, root_effective_w, wt, budget)
    {
        return false;
    }
    #[cfg(feature = "midtree_forensics")]
    {
        crate::midtree_forensics::record_node_enter(wt, budget);
        state.mf_s76_active = false;
        state.mf_s76_top6.clear();
    }
    let sw = state.sw as usize;
    let eff_deg = effective_max_deg(code, config, &state.free_mask);
    if (sw as u64) > (budget as u64) * (eff_deg as u64) {
        if P::ENABLE_W6 && config.w6.w20_s85_wdeg && wt >= state.wdeg_min_depth as usize {
            state.bump_wdeg_syn(1);
        }
        state.set_trace_tag("p0:deg_cap");
        #[cfg(feature = "profile_stats")]
        {
            state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
            state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
            state.stats.profile.prune_deg_cap += 1;
        }
        return false;
    }

    let pre_blk_mark = state.trail_mark();
    let pre_sel_mark = state.select_mark();
    // `Cond S20-2`, `Cond S23-8c`, `Cond S40-7d`, `Cond S46-5`: reset per-node restart guards ONCE
    // before `'prep_loop` so `S20`/`S40`/`S23`/`S46` restarts stay strictly bounded.
    state.s18_cut_runs = 0;
    state.s18_last_blk_len = 0;
    state.probe_d2_mode = 0;
    state.s18_rearm = true;
    state.s18_avoid_b2 = false;
    state.s18_stall_used = false;
    state.s18_stall_pending = false;
    state.sb_ran = false;
    state.s46_restarts = 0;
    state.w28_pp1_runs = 0;
    state.w29_pp1_runs = 0;
    state.w29_pp_moat_restarts = 0;
    state.g6rc_restarts = 0;
    state.g6rc_valid = false;
    state.lp_price_repaired = false;
    state.lp_price_restarts = 0;
    state.lp_br_check = u32::MAX;
    state.lp_br_len = 0;
    state.lp_br_dead_mask = 0;
    state.w35_rc_branch_row = None;
    state.w35_forced_ones_buf.clear();
    state.w35_forced_ones_hom = false;
    state.w35_forced_ones_pdep = false;
    if let Some(ref mut lp) = state.w29_lp_price {
        lp.lp_d4_valid = false;
        state.lp_node_pre_mark = lp.mark();
    }
    state.s76_hints.valid = false;
    if let Some(ref mut inh) = state.w29_inh {
        inh.invalidate_from(state.frames.len());
    }

    macro_rules! check_hook {
        ($out:lifetime, $site:expr, $call:expr) => {{
            match $call {
                PruneDecision::Continue => {
                    if state.bad > 0 || state.sw == 0 {
                        break $out ($site, PruneDecision::Continue);
                    }
                    let eff_deg_post = if state.trail_mark() == pre_blk_mark {
                        eff_deg
                    } else {
                        effective_max_deg(code, config, &state.free_mask)
                    };
                    if budget == 0
                        || (state.sw as u64) > (budget as u64) * (eff_deg_post as u64)
                    {
                        break $out ($site, PruneDecision::Continue);
                    }
                }
                terminal => break $out ($site, terminal),
            }
        }};
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum Pp5Request {
        None,
        S40a,
        Stall,
    }
    let mut pp5_request = Pp5Request::None;

    let (site, decision) = 'hook_exit: {
    let (
        mut best,
        minavail,
        completion_total,
        completion_denominator,
        used_bitboard_d2,
        sibfwd_order,
        sibfwd_order_len,
        rc_branch_active,
    ) = 'prep_loop: loop {
    state.prep_restart = false;
    state.w35_rc_branch_row = None;
    state.w35_forced_ones_buf.clear();
    state.w35_forced_ones_hom = false;
    state.w35_forced_ones_pdep = false;
    if P::ENABLE_W6 && config.w6.pp5_b2av_active() && code.max_row >= 7 {
        let stall = core::mem::take(&mut state.s18_stall_pending);
        if core::mem::take(&mut state.s18_avoid_b2) {
            pp5_request = if stall {
                Pp5Request::Stall
            } else {
                Pp5Request::S40a
            };
        }
    }
    state.w28_r2a_has_opts = false;
    state.s76_hints.valid = false;
    if let Some(ref mut inh) = state.w29_inh {
        inh.invalidate_from(state.frames.len());
    }
    if let Some(ref mut lp) = state.w29_lp_price {
        lp.lp_d4_valid = false;
    }
    if P::ENABLE_W6
        && (config.w6.w29_upper_lp || config.w6.w29_mid_lp || config.w6.w29_bb_upper_sb)
        && !config.w6.w29_pp1_active_for(code)
    {
        if let Some(ref mut pp1) = state.w29_pp1 {
            pp1.invalidate_depth(state.frames.len());
        }
    }
    state.u_alive_valid = false;
    state.s12_exact_wt = false;
    state.d4_rc0_tight = false;
    state.d4_valid = false;
    state.w32_cut_branch_len = 0;
    state.w32_cut_branch_pdep = false;
    state.g6rc_valid = false;
    state.d4_pure_row_h = false;
    state.ea_best_check = usize::MAX;
    state.a8_front_q = u32::MAX;
    state.a8_boost_hi = 0;
    state.pack_tight_len = 0;
    if P::RECORD_DUAL_CERT {
        state.even_repairs.clear();
    }
    if P::HOOK_PRE_BOUND {
        #[cfg(feature = "profile_stats")]
        {
            state.stats.profile.pre_bound_calls += 1;
        }
        check_hook!(
            'hook_exit,
            PrepHook::PreBound,
            ctx.protocol.pre_bound(code, state, &mut wt, &mut budget)
        );
    }

    let sw = state.sw as usize;

    // Bucket unsatisfied checks by available degree (`W9-CPU3a`: zero-branch dummy-tail FIFO sentinel!).
    let max_row = code.max_row;
    let m_base = code.m;
    for d in 0..=max_row {
        let sent = (m_base + d) as i32;
        unsafe {
            *state.next.get_unchecked_mut(m_base + d) = -1;
            *state.tail.get_unchecked_mut(d) = sent;
        }
    }
    let mut count = 0usize;
    let mut best: usize = 0;
    let mut minavail = max_row + 1;

    macro_rules! bucket_word {
        ($wi:expr) => {{
            let mut mask = unsafe { *state.syndrome.get_unchecked($wi) };
            let base_row = $wi << 6;
            while mask != 0 {
                let row = base_row + (mask.trailing_zeros() as usize);
                mask &= mask - 1;
                let deg = if SINGLE {
                    let av = state.avail_word(code, row);
                    if av == 0 {
                        state.set_trace_tag("p0:dead_check");
                        #[cfg(feature = "profile_stats")]
                        {
                            state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                            state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                            state.stats.profile.prune_dead_check += 1;
                        }
                        rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
                        return false;
                    }
                    av.count_ones() as usize
                } else {
                    let ws = unsafe { *code.avail_off.get_unchecked(row) } as usize;
                    let we = unsafe { *code.avail_off.get_unchecked(row + 1) } as usize;
                    let mut d = 0usize;
                    for w in ws..we {
                        d += unsafe { *state.available.get_unchecked(w) }.count_ones() as usize;
                    }
                    if d == 0 {
                        state.set_trace_tag("p0:dead_check");
                        #[cfg(feature = "profile_stats")]
                        {
                            state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                            state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                            state.stats.profile.prune_dead_check += 1;
                        }
                        rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
                        return false;
                    }
                    d
                };
                unsafe {
                    *state.ids.get_unchecked_mut(count) = row as u32;
                    *state.next.get_unchecked_mut(count) = -1;
                    let t = *state.tail.get_unchecked(deg) as usize;
                    *state.next.get_unchecked_mut(t) = count as i32;
                    *state.tail.get_unchecked_mut(deg) = count as i32;
                }
                count += 1;
                if deg < minavail {
                    minavail = deg;
                    best = row;
                }
            }
        }};
    }

    if code.m_words <= 64 {
        let mut non_empty = state.syn_nonempty;
        while non_empty != 0 {
            let wi = non_empty.trailing_zeros() as usize;
            non_empty &= non_empty - 1;
            bucket_word!(wi);
        }
    } else if code.m_words <= 512 {
        let mut hi_mask = state.syn_ne_wide_hi;
        while hi_mask != 0 {
            let hi = hi_mask.trailing_zeros() as usize;
            hi_mask &= hi_mask - 1;
            let mut lo = state.syn_ne_wide[hi];
            let w_base = hi << 6;
            while lo != 0 {
                let wi = w_base + (lo.trailing_zeros() as usize);
                lo &= lo - 1;
                bucket_word!(wi);
            }
        }
    } else {
        for wi in 0..code.m_words {
            bucket_word!(wi);
        }
    }
    for d in 0..=max_row {
        unsafe {
            *state.head.get_unchecked_mut(d) = *state.next.get_unchecked(m_base + d);
        }
    }

    state.unsat_count = count;
    state.best_check = best;
    state.minavail = minavail;
    #[cfg(feature = "profile_stats")]
    {
        let wb = wt.min(47);
        state.stats.profile.bucket_cnt_by_wt[wb] += 1;
        state.stats.profile.minavail_sum_by_wt[wb] += minavail as u64;
        state.stats.profile.sw_sum_by_wt[wb] += sw as u64;
    }

    // `#121` Pillar 2 (`HOOK_PRE_DUAL`): fires after check bucketing (`best_check`, `minavail`, `ids[..unsat_count]` ready)
    // and BEFORE `packing`/`fractional`/`even_bound_d2` (e.g. `A3-3::pre_dual` leaf exact check).
    if P::HOOK_PRE_DUAL {
        #[cfg(feature = "profile_stats")]
        {
            state.stats.profile.pre_dual_calls += 1;
        }
        let wt_before_dual = wt;
        let blk_before_dual = state.trail_mark();
        check_hook!(
            'hook_exit,
            PrepHook::PreDual,
            ctx.protocol.pre_dual(code, state, &mut wt, &mut budget)
        );
        if (P::USES_FORCED_SELECT && wt != wt_before_dual)
            || state.trail_mark() != blk_before_dual
        {
            #[cfg(feature = "profile_stats")]
            {
                state.stats.profile.forced_restarts_pre_dual += 1;
            }
            continue 'prep_loop;
        }
    }

    // Wave 28 `W28-4` (`w28_r2b_replay`, `#563` #3): per-frontier-task L1 Eq.(1) ring probe!
    if P::ENABLE_W6
        && config.w6.w28_r2b_replay
        && sw > budget
        && wt >= state.wdeg_min_depth as usize
        && crate::protocols::w28_replay::probe_ring(code, state, wt, budget)
    {
        state.stats.fractional_prunes += 1;
        state.set_trace_tag("p0:w28_ring");
        rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
        return false;
    }

    let mut completion_total: i64 = 0;
    let mut completion_denominator: i64 = 0;
    let mut used_bitboard_d2 = false;
    let n_words = code.n_words;
    let track_dirty = DENSE_W == 0 && code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
    // `W12-CPU-1` + Wave 22 `W22-L1-Hybrid`: L1d-hot `hr_fixed` hybrid rows.
    let use_hybrid = SINGLE
        && fixed_dense_rows(
            DENSE_W,
            code.n,
            code.m,
            code.hr_fixed_slot,
            P::ENABLE_W6 && config.w6.w22_l1_hybrid,
        );
    let mut packing = 0usize;

    // 1. Bit-parallel greedy disjoint-check packing (`sw > budget`, plus `sw == budget` early-abort for `S9`).
    let run_pack = sw > budget
        || (P::RECORD_DUAL_CERT && config.dual_sw_half_gate && sw == budget && budget <= 64);
    if run_pack {
        if DENSE_W > 0 {
            for w in 0..DENSE_W {
                unsafe { *state.used_bits.get_unchecked_mut(w) = 0 };
            }
        } else if track_dirty {
            clear_dirty_1(&mut state.used_bits, &mut state.used_dirty);
        } else {
            state.used_bits[..n_words].fill(0);
        }
        let abort_on_collision = sw == budget;
        'pack_loop: for degree in minavail..=max_row {
            let mut k = unsafe { *state.head.get_unchecked(degree) };
            while k >= 0 {
                let row = unsafe { *state.ids.get_unchecked(k as usize) } as usize;
                k = unsafe { *state.next.get_unchecked(k as usize) };
                if DENSE_W > 0 {
                    let hit = if use_hybrid {
                        hybrid_fixed_any_hit(code, row, &state.used_bits)
                    } else {
                        unsafe {
                            dense_and2_any::<DENSE_W>(
                                as_arr::<DENSE_W>(code.dense_row(row)),
                                as_arr::<DENSE_W>(&state.used_bits),
                            )
                        }
                    };
                    if !hit {
                        packing += 1;
                        if packing > budget {
                            state.stats.packing_prunes += 1;
                            state.set_trace_tag("p0:packing");
                            if P::ENABLE_W6
                                && config.w6.w28_r2b_replay
                                && wt >= state.wdeg_min_depth as usize
                            {
                                crate::protocols::w28_replay::emit_cert_on_dual_prune(
                                    code, state, wt, budget, count, true, config.w6.w29_replay_128,
                                );
                            }
                            #[cfg(feature = "profile_stats")]
                            {
                                state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                                state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                                state.stats.profile.prune_packing += 1;
                            }
                            rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
                            return false;
                        }
                        if P::RECORD_DUAL_CERT && packing <= 64 {
                            state.pack_rows[packing - 1] = row as u32;
                        }
                        if use_hybrid {
                            let av = state.avail_word(code, row);
                            unsafe {
                                hybrid_or_live::<DENSE_W>(
                                    code,
                                    av,
                                    row,
                                    as_arr_mut::<DENSE_W>(&mut state.used_bits),
                                );
                            }
                        } else {
                            unsafe {
                                dense_or_and2::<DENSE_W>(
                                    as_arr_mut::<DENSE_W>(&mut state.used_bits),
                                    as_arr::<DENSE_W>(code.dense_row(row)),
                                    as_arr::<DENSE_W>(&state.free_mask),
                                );
                            }
                        }
                    } else if abort_on_collision {
                        break 'pack_loop;
                    }
                } else if USE_CHUNKS {
                    let cw = code.row_chunk_words_u16(row);
                    let cm = code.row_chunk_masks(row);
                    let mut hit = 0u64;
                    for ci in 0..cw.len() {
                        let w = unsafe { *cw.get_unchecked(ci) } as usize;
                        hit |= unsafe { *cm.get_unchecked(ci) }
                            & unsafe { *state.used_bits.get_unchecked(w) };
                    }
                    if hit == 0 {
                        packing += 1;
                        if packing > budget {
                            state.stats.packing_prunes += 1;
                            state.set_trace_tag("p0:packing");
                            if P::ENABLE_W6
                                && config.w6.w28_r2b_replay
                                && wt >= state.wdeg_min_depth as usize
                            {
                                crate::protocols::w28_replay::emit_cert_on_dual_prune(
                                    code, state, wt, budget, count, true, config.w6.w29_replay_128,
                                );
                            }
                            #[cfg(feature = "profile_stats")]
                            {
                                state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                                state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                                state.stats.profile.prune_packing += 1;
                            }
                            rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
                            return false;
                        }
                        if P::RECORD_DUAL_CERT && packing <= 64 {
                            state.pack_rows[packing - 1] = row as u32;
                        }
                        for ci in 0..cw.len() {
                            let w = unsafe { *cw.get_unchecked(ci) } as usize;
                            let a = unsafe { *cm.get_unchecked(ci) }
                                & unsafe { *state.free_mask.get_unchecked(w) };
                            if a != 0 {
                                unsafe { *state.used_bits.get_unchecked_mut(w) |= a };
                                if track_dirty {
                                    SearchState::mark_dirty(&mut state.used_dirty, w);
                                }
                            }
                        }
                    } else if abort_on_collision {
                        break 'pack_loop;
                    }
                } else {
                    let avail = &state.available;
                    let avail8 = &state.available_u8;
                    let avail16 = &state.available_u16;
                    let used = &state.used_bits;
                    let disjoint = if SINGLE && code.hr_fixed_slot == 8 {
                        !sparse_fixed_any_hit::<8>(code.hr_fixed8(row), used)
                    } else if SINGLE && code.hr_fixed_slot == 10 {
                        !sparse_fixed_any_hit::<10>(code.hr_fixed10(row), used)
                    } else if SINGLE && code.hr_fixed_slot == 12 {
                        !sparse_fixed_any_hit::<12>(code.hr_fixed12(row), used)
                    } else if SINGLE && code.has_u16_hr && code.max_row <= 16 {
                        !sparse_hr_any_hit(code.hr_u16(row), used)
                    } else {
                        p0_for_each_avail_site!(SINGLE,
                            code,
                            avail,
                            avail8,
                            avail16,
                            row,
                            |site| {
                                (unsafe { *used.get_unchecked(site >> 6) }
                                    & (1u64 << (site & 63)))
                                    == 0
                            },
                        )
                    };
                    if disjoint {
                        packing += 1;
                        if packing > budget {
                            state.stats.packing_prunes += 1;
                            state.set_trace_tag("p0:packing");
                            if P::ENABLE_W6
                                && config.w6.w28_r2b_replay
                                && wt >= state.wdeg_min_depth as usize
                            {
                                crate::protocols::w28_replay::emit_cert_on_dual_prune(
                                    code, state, wt, budget, count, true, config.w6.w29_replay_128,
                                );
                            }
                            #[cfg(feature = "profile_stats")]
                            {
                                state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                                state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                                state.stats.profile.prune_packing += 1;
                            }
                            rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
                            return false;
                        }
                        if P::RECORD_DUAL_CERT && packing <= 64 {
                            state.pack_rows[packing - 1] = row as u32;
                        }
                        // `W8-C3`: live-bit `while m != 0` write commit (zero sentinel STLF stalls!).
                        if SINGLE && code.hr_fixed_slot != 0 {
                            let mut m = state.avail_word(code, row);
                            let hr = hr_fixed_slice(code, row);
                            while m != 0 {
                                let i = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let u = unsafe { *hr.get_unchecked(i) } as usize;
                                let w = u >> 6;
                                unsafe {
                                    *state.used_bits.get_unchecked_mut(w) |= 1u64 << (u & 63);
                                }
                                if track_dirty {
                                    SearchState::mark_dirty(&mut state.used_dirty, w);
                                }
                            }
                        } else {
                            let avail = &state.available;
                            let avail8 = &state.available_u8;
                            let avail16 = &state.available_u16;
                            let used_mut = &mut state.used_bits;
                            let dirty_mut = &mut state.used_dirty;
                            p0_for_each_avail_site!(SINGLE,
                                code,
                                avail,
                                avail8,
                                avail16,
                                row,
                                |site| {
                                    let w = site >> 6;
                                    unsafe {
                                        *used_mut.get_unchecked_mut(w) |= 1u64 << (site & 63);
                                    }
                                    if track_dirty {
                                        SearchState::mark_dirty(dirty_mut, w);
                                    }
                                    true
                                },
                            );
                        }
                    } else if abort_on_collision {
                        break 'pack_loop;
                    }
                }
            }
        }
        if config.w6.w20_a3_parrow && budget >= 1 && packing == budget {
            state.s12_exact_wt = true;
        }
        if P::RECORD_DUAL_CERT && packing == budget && budget <= 64 {
            state.pack_tight_len = packing;
            #[cfg(feature = "profile_stats")]
            {
                state.stats.profile.pack_tight_hits += 1;
            }
        }
    }

    // 2. Fractional odd-check packing + even-check repairs (`sw > budget`, or `2*sw > budget` under `S11`).
    let req_here = core::mem::replace(&mut pp5_request, Pp5Request::None);
    let mut pp5_publish_stall = false;
    let run_frac = sw > budget || (config.dual_sw_half_gate && 2 * sw > budget);
    if run_frac {
        match config.fractional_mode {
            FractionalMode::Off => {}
            FractionalMode::Denom(2) => {
                state.stats.fractional_calls += 1;
                let pp5_b2_active = P::ENABLE_W6
                    && config.w6.pp5_b2av_active()
                    && code.max_row >= 7
                    && req_here != Pp5Request::None
                    && state.d4_scratch.b2.len() >= code.n_words;
                let d2_first_bucket = if pp5_b2_active {
                    rebucket_unsat_avoid_b2(code, state, count, minavail)
                } else {
                    minavail
                };
                if DENSE_W > 0 {
                    for w in 0..DENSE_W {
                        unsafe {
                            *state.load_ge1.get_unchecked_mut(w) = 0;
                            *state.load_ge2.get_unchecked_mut(w) = 0;
                        }
                    }
                } else if track_dirty {
                    clear_dirty_2(
                        &mut state.load_ge1,
                        &mut state.load_ge2,
                        &mut state.load_dirty,
                    );
                } else {
                    state.load_ge1[..n_words].fill(0);
                    state.load_ge2[..n_words].fill(0);
                }
                let target = 2 * (budget as i64);
                let mut total: i64 = 0;

                // Wave BB-11 (`+bb11cpu`) x Wave PP-5 (`+ppb2av`): hoisted 2-ZMM 2-pass fractional scan
                // using `d2_first_bucket` and restoring degree buckets on `None` (`#1306` #2).
                #[cfg(target_arch = "x86_64")]
                let use_bb11_frac = P::ENABLE_W6
                    && (config.w6.w29_bb11_cpu_pack || config.w6.w29_s18_fast_cpu)
                    && matches!(ctx.isa_level, IsaLevel::Avx512Vpopcntdq)
                    && use_hybrid
                    && matches!(DENSE_W, 12 | 16)
                    && matches!(code.hr_fixed_slot, 8 | 10)
                    && (code.n >> 6) < DENSE_W;
                #[cfg(not(target_arch = "x86_64"))]
                let use_bb11_frac = false;
                if use_bb11_frac {
                    #[cfg(target_arch = "x86_64")]
                    let bb11_res = if DENSE_W == 12 {
                        unsafe {
                            bb11_probe_scan::<12, true>(
                                code,
                                state,
                                d2_first_bucket,
                                max_row,
                                target,
                            )
                        }
                    } else {
                        unsafe {
                            bb11_probe_scan::<16, true>(
                                code,
                                state,
                                d2_first_bucket,
                                max_row,
                                target,
                            )
                        }
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let bb11_res: Option<i64> = None;
                    if let Some(acc) = bb11_res {
                        total = acc;
                    } else {
                        if pp5_b2_active {
                            restore_unsat_degree_buckets::<SINGLE>(code, state, count);
                        }
                        state.stats.fractional_prunes += 1;
                        state.set_trace_tag("p0:frac2");
                        if P::ENABLE_W6
                            && config.w6.w28_r2b_replay
                            && wt >= state.wdeg_min_depth as usize
                        {
                            crate::protocols::w28_replay::emit_cert_on_dual_prune(
                                code, state, wt, budget, count, false, config.w6.w29_replay_128,
                            );
                        }
                        #[cfg(feature = "profile_stats")]
                        {
                            state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                            state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                            state.stats.profile.prune_frac2 += 1;
                        }
                        rollback_pre::<P>(
                            code,
                            state,
                            pre_blk_mark,
                            pre_sel_mark,
                            config.use_coset_pruning,
                        );
                        return false;
                    }
                } else {
                for _pass in 0..2 {
                    let mut changed = false;
                    for degree in d2_first_bucket..=max_row {
                        let mut k = unsafe { *state.head.get_unchecked(degree) };
                        while k >= 0 {
                            let slot = k as usize;
                            let row = unsafe { *state.ids.get_unchecked(slot) } as usize;
                            k = unsafe { *state.next.get_unchecked(slot) };
                            if DENSE_W > 0 {
                                let hit = if use_hybrid {
                                    hybrid_fixed_any_hit(code, row, &state.load_ge2)
                                } else {
                                    unsafe {
                                        dense_and2_any::<DENSE_W>(
                                            as_arr::<DENSE_W>(code.dense_row(row)),
                                            as_arr::<DENSE_W>(&state.load_ge2),
                                        )
                                    }
                                };
                                if hit {
                                    continue;
                                }
                                changed = true;
                                total += 1;
                                if total > target {
                                    if pp5_b2_active {
                                        restore_unsat_degree_buckets::<SINGLE>(code, state, count);
                                    }
                                    state.stats.fractional_prunes += 1;
                                    state.set_trace_tag("p0:frac2");
                                    if P::ENABLE_W6
                                        && config.w6.w28_r2b_replay
                                        && wt >= state.wdeg_min_depth as usize
                                    {
                                        crate::protocols::w28_replay::emit_cert_on_dual_prune(
                                            code, state, wt, budget, count, false, config.w6.w29_replay_128,
                                        );
                                    }
                                    #[cfg(feature = "profile_stats")]
                                    {
                                        state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                                        state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                                        state.stats.profile.prune_frac2 += 1;
                                    }
                                    rollback_pre::<P>(
                                        code,
                                        state,
                                        pre_blk_mark,
                                        pre_sel_mark,
                                        config.use_coset_pruning,
                                    );
                                    return false;
                                }
                                if use_hybrid {
                                    let av = state.avail_word(code, row);
                                    unsafe {
                                        hybrid_frac2_add_live::<DENSE_W>(
                                            code,
                                            av,
                                            row,
                                            as_arr_mut::<DENSE_W>(&mut state.load_ge1),
                                            as_arr_mut::<DENSE_W>(&mut state.load_ge2),
                                        );
                                    }
                                } else {
                                    unsafe {
                                        dense_frac2_add::<DENSE_W>(
                                            as_arr_mut::<DENSE_W>(&mut state.load_ge1),
                                            as_arr_mut::<DENSE_W>(&mut state.load_ge2),
                                            as_arr::<DENSE_W>(code.dense_row(row)),
                                            as_arr::<DENSE_W>(&state.free_mask),
                                        );
                                    }
                                }
                            } else if USE_CHUNKS {
                                let cw = code.row_chunk_words_u16(row);
                                let cm = code.row_chunk_masks(row);
                                let mut hit = 0u64;
                                for ci in 0..cw.len() {
                                    let w = unsafe { *cw.get_unchecked(ci) } as usize;
                                    hit |= unsafe { *cm.get_unchecked(ci) }
                                        & unsafe { *state.load_ge2.get_unchecked(w) };
                                }
                                if hit != 0 {
                                    continue;
                                }
                                changed = true;
                                total += 1;
                                if total > target {
                                    if pp5_b2_active {
                                        restore_unsat_degree_buckets::<SINGLE>(code, state, count);
                                    }
                                    state.stats.fractional_prunes += 1;
                                    state.set_trace_tag("p0:frac2");
                                    if P::ENABLE_W6
                                        && config.w6.w28_r2b_replay
                                        && wt >= state.wdeg_min_depth as usize
                                    {
                                        crate::protocols::w28_replay::emit_cert_on_dual_prune(
                                            code, state, wt, budget, count, false, config.w6.w29_replay_128,
                                        );
                                    }
                                    #[cfg(feature = "profile_stats")]
                                    {
                                        state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                                        state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                                        state.stats.profile.prune_frac2 += 1;
                                    }
                                    rollback_pre::<P>(
                                        code,
                                        state,
                                        pre_blk_mark,
                                        pre_sel_mark,
                                        config.use_coset_pruning,
                                    );
                                    return false;
                                }
                                for ci in 0..cw.len() {
                                    let w = unsafe { *cw.get_unchecked(ci) } as usize;
                                    let a = unsafe { *cm.get_unchecked(ci) }
                                        & unsafe { *state.free_mask.get_unchecked(w) };
                                    if a != 0 {
                                        unsafe {
                                            let p1 = state.load_ge1.get_unchecked_mut(w);
                                            let p2 = state.load_ge2.get_unchecked_mut(w);
                                            *p2 |= *p1 & a;
                                            *p1 |= a;
                                        }
                                        if track_dirty {
                                            SearchState::mark_dirty(&mut state.load_dirty, w);
                                        }
                                    }
                                }
                            } else {
                                let avail = &state.available;
                                let avail8 = &state.available_u8;
                                let avail16 = &state.available_u16;
                                let g2 = &state.load_ge2;
                                let fits = if SINGLE && code.hr_fixed_slot == 8 {
                                    !sparse_fixed_any_hit::<8>(code.hr_fixed8(row), g2)
                                } else if SINGLE && code.hr_fixed_slot == 10 {
                                    !sparse_fixed_any_hit::<10>(code.hr_fixed10(row), g2)
                                } else if SINGLE && code.hr_fixed_slot == 12 {
                                    !sparse_fixed_any_hit::<12>(code.hr_fixed12(row), g2)
                                } else if SINGLE && code.has_u16_hr && code.max_row <= 16 {
                                    !sparse_hr_any_hit(code.hr_u16(row), g2)
                                } else {
                                    p0_for_each_avail_site!(SINGLE,
                                        code,
                                        avail,
                                        avail8,
                                        avail16,
                                        row,
                                        |site| {
                                            (unsafe { *g2.get_unchecked(site >> 6) }
                                                & (1u64 << (site & 63)))
                                                == 0
                                        },
                                    )
                                };
                                if !fits {
                                    continue;
                                }
                                changed = true;
                                total += 1;
                                if total > target {
                                    if pp5_b2_active {
                                        restore_unsat_degree_buckets::<SINGLE>(code, state, count);
                                    }
                                    state.stats.fractional_prunes += 1;
                                    state.set_trace_tag("p0:frac2");
                                    if P::ENABLE_W6
                                        && config.w6.w28_r2b_replay
                                        && wt >= state.wdeg_min_depth as usize
                                    {
                                        crate::protocols::w28_replay::emit_cert_on_dual_prune(
                                            code, state, wt, budget, count, false, config.w6.w29_replay_128,
                                        );
                                    }
                                    #[cfg(feature = "profile_stats")]
                                    {
                                        state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                                        state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                                        state.stats.profile.prune_frac2 += 1;
                                    }
                                    rollback_pre::<P>(
                                        code,
                                        state,
                                        pre_blk_mark,
                                        pre_sel_mark,
                                        config.use_coset_pruning,
                                    );
                                    return false;
                                }
                                // `W8-C3`: live-bit `while m != 0` write commit (zero sentinel STLF stalls!).
                                if SINGLE && code.hr_fixed_slot != 0 {
                                    let mut m = state.avail_word(code, row);
                                    let hr = hr_fixed_slice(code, row);
                                    while m != 0 {
                                        let i = m.trailing_zeros() as usize;
                                        m &= m - 1;
                                        let u = unsafe { *hr.get_unchecked(i) } as usize;
                                        let w = u >> 6;
                                        let bit = 1u64 << (u & 63);
                                        unsafe {
                                            let p1 = state.load_ge1.get_unchecked_mut(w);
                                            let p2 = state.load_ge2.get_unchecked_mut(w);
                                            *p2 |= *p1 & bit;
                                            *p1 |= bit;
                                        }
                                        if track_dirty {
                                            SearchState::mark_dirty(&mut state.load_dirty, w);
                                        }
                                    }
                                } else {
                                    let avail = &state.available;
                                    let avail8 = &state.available_u8;
                                    let avail16 = &state.available_u16;
                                    let g1_mut = &mut state.load_ge1;
                                    let g2_mut = &mut state.load_ge2;
                                    let dirty_mut = &mut state.load_dirty;
                                    p0_for_each_avail_site!(SINGLE,
                                        code,
                                        avail,
                                        avail8,
                                        avail16,
                                        row,
                                        |site| {
                                            let w = site >> 6;
                                            let bit = 1u64 << (site & 63);
                                            unsafe {
                                                let p1 = g1_mut.get_unchecked_mut(w);
                                                let p2 = g2_mut.get_unchecked_mut(w);
                                                *p2 |= *p1 & bit;
                                                *p1 |= bit;
                                            }
                                            if track_dirty {
                                                SearchState::mark_dirty(dirty_mut, w);
                                            }
                                            true
                                        },
                                    );
                                }
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                }

                let s11b4 = P::ENABLE_W6
                    && config.w6.w29_s11b_gap4
                    && budget >= 14
                    && wt + budget >= 26
                    && state.sw != 0;
                let s11b6 = P::ENABLE_W6
                    && config.w6.w29_s11b_gap6
                    && budget >= 14
                    && wt + budget >= 24
                    && state.sw != 0;
                let bridge6 = P::ENABLE_W6
                    && config.w6.w29_c2_bridge6
                    && config.w6.w24a_c2_bridge == 12
                    && (7..=10).contains(&code.max_row)
                    && budget >= 14
                    && wt + budget >= 26
                    && state.sw != 0;
                let even_pruned = if config.even_repair_cap > 0 {
                    if pp5_b2_active {
                        state.s18_avoid_b2 = true;
                    }
                    let pruned = even_bound_d2_dispatch::<SINGLE, DENSE_W, USE_CHUNKS>(
                        code,
                        state,
                        budget as i64,
                        count as i64,
                        d2_first_bucket,
                        config.even_repair_cap,
                        config.even_passes,
                        config.even_max_attempts,
                        config.dual_sw_half_gate,
                        config.enable_s11b_2hop,
                        P::ENABLE_W6 && config.w6.s12_enabled_for(code),
                        P::ENABLE_S11_W5,
                        P::RECORD_DUAL_CERT,
                        P::ENABLE_W6,
                        // Wave 22B (#56 PMU): keep `hr_fixed` hybrid in packing/frac2 (`-34%` win!),
                        // skip scalar undo-log `even_attempt_fixed` on `DW=12/16` (keep stack-ZMM `t_ge1/t_ge2`!).
                        P::ENABLE_W6
                            && config.w6.w22_l1_hybrid
                            && (!config.w6.w22b_cpu || DENSE_W == 0 || DENSE_W >= 24),
                        P::ENABLE_W6 && config.w6.w23_cpu,
                        if P::ENABLE_W6 {
                            (
                                config.w6.w24a_c1_gap,
                                config.w6.w24a_c1_att,
                                if bridge6 { 6 } else { config.w6.w24a_c2_bridge },
                                u8::from(config.w6.w25_cpu)
                                    | (u8::from(config.w6.w25_pace_v2) << 1)
                                    | (u8::from(config.w6.w25d_m4_zmm16) << 2)
                                    | (u8::from(config.w6.w25d_m5_exact9) << 3)
                                    | (u8::from(s11b4) << 4)
                                    | (u8::from(bridge6) << 5)
                                    | (u8::from(s11b6) << 6)
                                    | (u8::from(
                                        config.w6.w29_d2_dw12_g2first
                                            || config.w6.w29_s18_fast_cpu,
                                    ) << 7),
                            )
                        } else {
                            (0, 0, 0, 0)
                        },
                        &mut total,
                        ctx.isa_level,
                    );
                    state.s18_avoid_b2 = false;
                    pruned
                } else {
                    false
                };
                if pp5_b2_active {
                    restore_unsat_degree_buckets::<SINGLE>(code, state, count);
                }
                if even_pruned {
                    state.set_trace_tag("p0:even_d2");
                    if P::ENABLE_W6
                        && config.w6.w28_r2b_replay
                        && wt >= state.wdeg_min_depth as usize
                    {
                        crate::protocols::w28_replay::emit_cert_on_dual_prune(
                            code, state, wt, budget, count, false, config.w6.w29_replay_128,
                        );
                    }
                    #[cfg(feature = "profile_stats")]
                    {
                        state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
                        state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
                    }
                    if P::ENABLE_W6
                        && config.w6.w20_s85_wdeg
                        && wt >= state.wdeg_min_depth as usize
                    {
                        state.bump_wdeg_syn(1);
                    }
                    rollback_pre::<P>(
                        code,
                        state,
                        pre_blk_mark,
                        pre_sel_mark,
                        config.use_coset_pruning,
                    );
                    return false;
                }
                if req_here == Pp5Request::Stall {
                    pp5_publish_stall = true;
                }
                #[cfg(feature = "profile_stats")]
                {
                    let gap = (target - total).clamp(0, 15) as usize;
                    state.stats.profile.dual_gap_hist[gap] += 1;
                    if gap == 0 {
                        state.stats.profile.dual_tight_hits += 1;
                    } else if gap == 1 {
                        state.stats.profile.dual_gap1_hits += 1;
                    }
                }
                if config.w6.w20_a3_parrow && budget >= 1 && total > 2 * (budget as i64 - 1) {
                    state.s12_exact_wt = true;
                }
                completion_total = total;
                completion_denominator = 2;
                used_bitboard_d2 = true;
            }
            FractionalMode::Uniform => {
                if let Some((ct, cd)) = run_frac_uniform::<SINGLE>(code, state, sw, budget, count) {
                    completion_total = ct;
                    completion_denominator = cd;
                } else {
                    state.set_trace_tag("p0:frac_uniform");
                    rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
                    return false;
                }
            }
            FractionalMode::Denom(denom_u16) => {
                if let Some((ct, cd)) = run_frac_generic::<SINGLE>(
                    code,
                    state,
                    denom_u16,
                    budget,
                    count,
                    minavail,
                    config.even_repair_cap,
                ) {
                    completion_total = ct;
                    completion_denominator = cd;
                } else {
                    state.set_trace_tag("p0:frac_generic");
                    rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
                    return false;
                }
            }
        }
    }

    // 3. Exact iterative MIS bound (`W9-L1I`: cold-outlined `run_mis_bound`!).
    let run_mis = if P::ENABLE_W6 && config.w6.leaf_fast {
        false
    } else {
        sw > budget && sw <= 63 && packing + 3 > budget
    };
    if run_mis && run_mis_bound::<SINGLE>(code, state, count, budget) {
        state.set_trace_tag("p0:mis");
        #[cfg(feature = "profile_stats")]
        {
            state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
            state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
            state.stats.profile.prune_mis += 1;
        }
        rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
        return false;
    }

    // Expose dual, packing, and min-degree check state for `post_dual_w6` / `post_bound` / `select_check`.
    state.best_check = best;
    state.minavail = minavail;
    state.completion_total = completion_total;
    state.completion_denom = completion_denominator;
    state.used_bitboard_d2 = used_bitboard_d2;

    // === W35-ADDENDUM-C §1: Immediate canonical-root structural L2 straggler trigger ===
    // Checks `ctx.straggler_node_threshold > 0` first (already in register, 0 on Tier 0!).
    if ctx.straggler_node_threshold > 0
        && config.tier.straggler.structural_l2
        && ctx.escalation_tier < ctx.straggler_max_tier
        && state.frames.is_empty()
        && wt <= 6
        && !state.stop_after_prepare
    {
        let denom = completion_denominator.max(1) as i64;
        let lb4 = ((completion_total as i64) * 4) / denom;
        let gap4 = (budget as i64) * 4 - lb4;
        if gap4 >= 12 {
            let mut ksc = state.w35_kernel.take().unwrap_or_default();
            let scratch = ksc
                .nullity
                .get_or_insert_with(|| crate::tier_controller::NullityScratch::new(code.m));
            scratch.ensure_rows(code.m);
            let trig = {
                let view = crate::tier_controller::CsrParityView { code, state };
                crate::tier_controller::structural_l2(true, wt, gap4, &view, scratch)
            };
            state.w35_kernel = Some(ksc);
            if trig {
                state.task_escalated = true;
                if try_peel_straggler_subtree::<P>(ctx, state, root_effective_w, wt, budget) {
                    rollback_pre::<P>(
                        code,
                        state,
                        pre_blk_mark,
                        pre_sel_mark,
                        config.use_coset_pruning,
                    );
                    return false;
                }
            }
        }
    }

    // Wave 6 post-dual artillery hook (`W6-A`/`W6-B` `S12ab` + `A9a-Polish` + `RC-0` `u_alive` handoff):
    // Wave 8 (`#128`/`#130`/`#131`): Stage-1 W35 bounds (`PreS18`: `F2-HyperMoat`, `Local-Tile` D16,
    // `QMITM`, `Pack-k`, `Aut-Ply`, `Prefix-Dom`, + Tree-Mass Histogram) now run INSIDE `post_dual_w6`
    // RIGHT AFTER `s12_d4` (`state.d4_valid == true`!) AND BEFORE `S18-Cut`/`Coker`/`LP`!
    // Strictly `None` on Tier 0 / `--tier off` -> zero overhead!
    if P::ENABLE_W6 {
        if pp5_publish_stall {
            state.s18_stall_pending = true;
        }
        let wt_before_w6 = wt;
        let w35_pre_arg = ctx
            .w35_bounds_ctx
            .map(|bctx| (bctx, ctx.w35_qmitm_sector, root_effective_w));
        check_hook!(
            'hook_exit,
            PrepHook::PostDual,
            ctx.protocol.post_dual_w6(
                code,
                config,
                state,
                &mut wt,
                &mut budget,
                count,
                ctx.isa_level,
                w35_pre_arg,
            )
        );
        if (P::USES_FORCED_SELECT && wt != wt_before_w6) || state.prep_restart {
            continue 'prep_loop;
        }
        // === W35-KERNEL (`W7-D`): `A_elig`-Domain Lazy-Triangular RCEF `tau = 0` (`--w35-lazy-rcef`) ===
        if config.w6.w35_lazy_rcef && (budget <= 12 || (budget <= 20 && state.d4_valid)) {
            let rcef_pruned = try_w35_lazy_rcef_tau0(
                code,
                state,
                wt,
                budget,
                ctx.isa_level != IsaLevel::Scalar,
            );
            let wb = state
                .stats
                .w35_bounds
                .get_or_insert_with(crate::state::W35BridgeStats::default);
            wb.rcef_calls = wb.rcef_calls.saturating_add(1);
            if rcef_pruned {
                wb.rcef_prunes = wb.rcef_prunes.saturating_add(1);
                record_prune(&mut state.stats, PruneReason::Fractional);
                state.set_trace_tag("p0:w35_rcef_tau0");
                rollback_pre::<P>(
                    code,
                    state,
                    pre_blk_mark,
                    pre_sel_mark,
                    config.use_coset_pruning,
                );
                return false;
            }
        }
        // === WAVE-8 STAGE-2 POST-`S18` BOUNDS BRIDGE (`CDCL-XOR`, `A2`, `Coset-12`, tight `Graph-TJoin`) ===
        // Strictly `None` on Tier 0 / `--tier off` -> zero overhead!
        if let Some(bctx) = ctx.w35_bounds_ctx {
            match run_w35_bounds_bridge_hook(
                code,
                config,
                bctx,
                ctx.w35_qmitm_sector,
                state,
                wt,
                budget,
                root_effective_w,
                W35BridgeStage::PostS18,
            ) {
                PruneDecision::Continue => {}
                PruneDecision::Prune(reason) => {
                    record_prune(&mut state.stats, reason);
                    rollback_pre::<P>(
                        code,
                        state,
                        pre_blk_mark,
                        pre_sel_mark,
                        config.use_coset_pruning,
                    );
                    return false;
                }
                PruneDecision::Witness(w) => {
                    state.found = Some(w);
                    ctx.global_stop.store(true, Ordering::Release);
                    rollback_pre::<P>(
                        code,
                        state,
                        pre_blk_mark,
                        pre_sel_mark,
                        config.use_coset_pruning,
                    );
                    return false;
                }
            }
            // === Wave-11 `G7` (`#242` Guard #1): apply certified `rc_forced` (`x_j = 1`) sites ===
            if P::ENABLE_W6
                && P::USES_FORCED_SELECT
                && !state.stop_after_prepare
                && !state.w35_forced_ones_buf.is_empty()
            {
                match apply_w35_forced_ones_restart(
                    code,
                    config,
                    state,
                    limit,
                    &mut wt,
                    &mut budget,
                ) {
                    W35ForcedOnesOutcome::None => {}
                    W35ForcedOnesOutcome::Restart => {
                        continue 'prep_loop;
                    }
                    W35ForcedOnesOutcome::Prune(reason) => {
                        record_prune(&mut state.stats, reason);
                        state.set_trace_tag("p0:w35_rc_forced_prune");
                        rollback_pre::<P>(
                            code,
                            state,
                            pre_blk_mark,
                            pre_sel_mark,
                            config.use_coset_pruning,
                        );
                        return false;
                    }
                    W35ForcedOnesOutcome::Witness => {
                        ctx.global_stop.store(true, Ordering::Release);
                        rollback_pre::<P>(
                            code,
                            state,
                            pre_blk_mark,
                            pre_sel_mark,
                            config.use_coset_pruning,
                        );
                        return false;
                    }
                }
            }
        }
        // === Wave-12B (`W35SURV1`): cold `PostS18` survivor reservoir capture (`None` => 0 overhead!) ===
        if state.s18_survivor_reservoir.is_some() && !state.stop_after_prepare {
            observe_s18_survivor(code, state, wt, budget);
        }
    }

    if P::HOOK_POST_BOUND {
        #[cfg(feature = "profile_stats")]
        {
            state.stats.profile.post_bound_calls += 1;
        }
        let wt_before_post = wt;
        check_hook!(
            'hook_exit,
            PrepHook::PostBound,
            ctx.protocol
                .post_bound(code, state, &mut wt, &mut budget, count)
        );
        // #37 Fatal Bug #1 + `Cond S40-7c`: if post_bound forced any site to 1 or locked
        // `F \ u_alive` (`state.prep_restart`), restart `'prep_loop` to recompute bounds/loads!
        if (P::USES_FORCED_SELECT && wt != wt_before_post) || state.prep_restart {
            #[cfg(feature = "profile_stats")]
            {
                state.stats.profile.forced_restarts_post_bound += 1;
            }
            continue 'prep_loop;
        }
    }

    // Check selection tie-breaking (`repair_check` + Wave 22 `W22-S92` `Tie_All`).
    // Moved cleanly INSIDE `'prep_loop` (`Cond S23-8c`) so `S23` failed-literal blocking can
    // restart `'prep_loop` and harvest `S1a` cascades! (100% bit-exact for W6..W21 when `!use_s92`.)
    let use_s92 = P::ENABLE_W6 && config.w6.w22_s92_tie;
    if (config.repair_depth > 0 && wt <= config.repair_depth) || use_s92 {
        let first = unsafe { *state.head.get_unchecked(minavail) };
        if first >= 0 && unsafe { *state.next.get_unchecked(first as usize) } >= 0 {
            state.stats.repair_calls += 1;
            let mut winner = best;
            let mut k = first;
            if use_s92 {
                let has_d4 = state.d4_valid
                    && state.d4_scratch.b0.len() >= code.n_words
                    && state.d4_scratch.b1.len() >= code.n_words
                    && state.d4_scratch.b2.len() >= code.n_words;
                let mut best_score = i64::MIN;
                while k >= 0 {
                    let slot = k as usize;
                    let row = unsafe { *state.ids.get_unchecked(slot) } as usize;
                    k = unsafe { *state.next.get_unchecked(slot) };
                    let mut score = 0i64;
                    p0_for_each_avail_site!(SINGLE,
                        code,
                        &state.available,
                        &state.available_u8,
                        &state.available_u16,
                        row,
                        |site| {
                            let (deg, u) = if SINGLE {
                                let vc = code.vc_packed(site);
                                let mut sum = 0i64;
                                for &packed in vc {
                                    sum += state.unsatisfied((packed >> 6) as usize) as i64;
                                }
                                (vc.len() as i64, sum)
                            } else {
                                let vc = code.vc(site);
                                let mut sum = 0i64;
                                for &check in vc {
                                    sum += state.unsatisfied(check as usize) as i64;
                                }
                                (vc.len() as i64, sum)
                            };
                            let w = site >> 6;
                            let bit = 1u64 << (site & 63);
                            let load = if has_d4 {
                                let d = &state.d4_scratch;
                                if unsafe { *d.b2.get_unchecked(w) } & bit != 0 {
                                    4
                                } else {
                                    2 * ((unsafe { *d.b1.get_unchecked(w) } & bit != 0) as i64)
                                        + ((unsafe { *d.b0.get_unchecked(w) } & bit != 0) as i64)
                                }
                            } else if used_bitboard_d2 {
                                if unsafe { *state.load_ge2.get_unchecked(w) } & bit != 0 {
                                    4
                                } else {
                                    2 * ((unsafe { *state.load_ge1.get_unchecked(w) } & bit != 0)
                                        as i64)
                                }
                            } else {
                                0
                            };
                            score += 2 * (deg - 2 * u) + (4 - load);
                            true
                        },
                    );
                    if score > best_score {
                        winner = row;
                        best_score = score;
                    }
                }
            } else {
                let mut best_score = -1i64;
                while k >= 0 {
                    let slot = k as usize;
                    let row = unsafe { *state.ids.get_unchecked(slot) } as usize;
                    k = unsafe { *state.next.get_unchecked(slot) };
                    let mut score = 0i64;
                    p0_for_each_avail_site!(SINGLE,
                        code,
                        &state.available,
                        &state.available_u8,
                        &state.available_u16,
                        row,
                        |site| {
                            if SINGLE {
                                for &packed in code.vc_packed(site) {
                                    score += state.unsatisfied((packed >> 6) as usize) as i64;
                                }
                            } else {
                                for &check in code.vc(site) {
                                    score += state.unsatisfied(check as usize) as i64;
                                }
                            }
                            true
                        },
                    );
                    if score > best_score {
                        winner = row;
                        best_score = score;
                    }
                }
            }
            if winner != best {
                state.stats.repair_changes += 1;
                best = winner;
            }
        }
    }

    if P::HOOK_SELECT_CHECK {
        best = ctx
            .protocol
            .select_check(code, state, wt, budget, best, minavail);
    }

    // === W35-KERNEL: Wave-10 Unclamped M5 Top-Ply Strong Branching (`--w35-strong-branch`) ===
    // Strictly stateless node-local predicate (`#183` P0 fix: active in BOTH `expand_frontier_tasks`
    // and worker DFS so top plies `wt = 1..=max_sb_wt` preserve exact `T=1 == T=4` and shard-union
    // determinism across frontier splits & dynamic mid-DFS work-stealing!).
    let max_sb_wt = if code.max_row >= 8 { 6 } else { 5 };
    if P::ENABLE_W6
        && config.w6.w35_strong_branch
        && (1..=max_sb_wt).contains(&wt)
        && minavail >= 3
        && (wt <= 4 || minavail <= 4)
        && budget >= 12
    {
        let a8_protect = ctx.protocol.owns_a8_check(code, state, wt, minavail);
        match try_w35_strong_branch(
            code,
            config,
            state,
            wt,
            budget,
            &mut best,
            minavail,
            ctx.escalation_tier,
            ctx.isa_level,
            a8_protect,
        ) {
            W35SbAction::Keep => {}
            W35SbAction::Restart => {
                continue 'prep_loop;
            }
            W35SbAction::Prune => {
                record_prune(&mut state.stats, PruneReason::Fractional);
                state.set_trace_tag("p0:w35_sb_prune");
                rollback_pre::<P>(
                    code,
                    state,
                    pre_blk_mark,
                    pre_sel_mark,
                    config.use_coset_pruning,
                );
                return false;
            }
        }
    }

    // Wave 6 `S14-LA` / Wave 11 `S23-D4+` / Wave 12 `S29` `ZeroProbe-B2` + `S30` `Tight-1R`:
    // fires AFTER `select_check` and BEFORE `option_arena` build & `post_blk_mark` capture
    // (`Cond S14-1..4`, `Cond S23-8c`, `Cond S29-8e`).
    if P::ENABLE_W6
        && (config.w6.s14_probe || config.w6.w11_s23 || config.w6.w12_s29_zero)
    {
        let wt_before_pre = wt;
        check_hook!(
            'hook_exit,
            PrepHook::PreBranch,
            ctx.protocol.pre_branch_w6(
                code,
                config,
                state,
                &mut wt,
                &mut budget,
                &mut best,
                minavail,
                ctx.isa_level,
            )
        );
        if (P::USES_FORCED_SELECT && wt != wt_before_pre) || state.prep_restart {
            continue 'prep_loop;
        }
    }

    // Reduced-cost branch hint.
    // Re-verify suggested odd check `r*` from Stage-2 `BoxDual` before overriding `best`.
    let mut rc_branch_active = false;
    if P::ENABLE_W6
        && !state.stop_after_prepare
        && !(state.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
        && !state.w28_r2a_has_opts
    {
        if let Some(rc_row) = state.w35_rc_branch_row.take() {
            if rc_row < code.m && ((state.syndrome[rc_row >> 6] >> (rc_row & 63)) & 1) != 0 {
                let mut rc_avail = 0usize;
                for &q_u32 in code.hr(rc_row) {
                    let q = q_u32 as usize;
                    if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                        rc_avail += 1;
                    }
                }
                if rc_avail >= 2 {
                    best = rc_row;
                    minavail = rc_avail;
                    rc_branch_active = true;
                }
            }
        }
    } else {
        state.w35_rc_branch_row = None;
    }

    // Forward deductions to sibling branches.
    // Worker-only unconditional cover reduction + cross-sibling `dead_glob` bans + dependency-first order.
    let mut sibfwd_order = [0u32; 16];
    let mut sibfwd_order_len = 0usize;
    if P::ENABLE_W6
        && config.w6.w35_sib_fwd
        && !state.stop_after_prepare
        && !(state.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
        && wt >= state.wdeg_min_depth as usize
        && budget >= 6
        && (3..=10).contains(&minavail)
        && !state.w28_r2a_has_opts
    {
        match try_w35_sibling_fwd(code, config, state, budget, best, ctx.isa_level) {
            W35SibFwdAction::Keep => {}
            W35SibFwdAction::Prune => {
                record_prune(&mut state.stats, PruneReason::Fractional);
                state.set_trace_tag("p0:w35_sibfwd_prune");
                rollback_pre::<P>(
                    code,
                    state,
                    pre_blk_mark,
                    pre_sel_mark,
                    config.use_coset_pruning,
                );
                return false;
            }
            W35SibFwdAction::Restart => {
                continue 'prep_loop;
            }
            W35SibFwdAction::Order { sites, len } => {
                sibfwd_order = sites;
                sibfwd_order_len = len;
                state.w32_cut_branch_len = 0;
                state.lp_br_check = u32::MAX;
            }
        }
    }

    break 'prep_loop (
        best,
        minavail,
        completion_total,
        completion_denominator,
        used_bitboard_d2,
        sibfwd_order,
        sibfwd_order_len,
        rc_branch_active,
    );
    };

    // Push options directly into the flat reusable `option_arena`!
    // Note: if `pre_branch_w6` (`S14-LA`) ran `probe_dual_prune`, it cleared `state.used_bitboard_d2`
    // because `load_ge1`/`load_ge2` were reused as scratch — safely skip stale `proposed_additions`!
    let opt_start = state.option_arena.len();
    if P::ENABLE_W6 && config.w6.w28_r2a_branch && state.w28_r2a_has_opts {
        // Wave 28 `W28-2a` (`#563` #2): preserve EXACT probed option order WITHOUT re-sorting!
        let n_o = state.w28_r2a_opt_len as usize;
        state.option_arena.extend_from_slice(&state.w28_r2a_opts[..n_o]);
        state.w28_r2a_has_opts = false;
        if n_o == 0 {
            state.set_trace_tag("p0:no_opts");
            rollback_pre::<P>(code, state, pre_blk_mark, pre_sel_mark, config.use_coset_pruning);
            return false;
        }
    } else {
        // Wave 32 `W32-K3` (`+w32cutbr`, `S18CutBranch`, `#56` Catch #3a/b):
        // Branch directly on tightest pure `row(H_X)` odd cut `V(K*)` when narrower than `minavail`
        // (strictly guarded off shallow `A1b` orbital / `A8` frontier nodes, clearing `lp_br_check`
        // & `s76_hints.valid`, bumping `prefix_dep_events` if non-pure `D4` dropped any site, and
        // still running standard sort + `filter_options`!).
        let mut w32_cut_sites = [0u32; 8];
        let mut w32_cut_len = 0usize;
        if P::ENABLE_W6
            && config.w6.w32_cut_branch
            && state.w32_cut_branch_len >= 1
            && (state.w32_cut_branch_len as usize) <= 6
            && ((state.w32_cut_branch_len as usize) < minavail
                || (state.w32_cut_branch_len <= 4 && minavail >= 4))
            && !(state.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
            && !(state.a8_root_active && state.a8_front_q != u32::MAX && wt <= 6)
            && !(config.w6.w19_r1_b2
                && code.anchor_site == 0
                && code.max_row >= 8
                && wt == 1
                && state.a8_root_active)
        {
            let clen = state.w32_cut_branch_len as usize;
            let mut all_free = true;
            for i in 0..clen {
                let s = state.w32_cut_branch_sites[i] as usize;
                if s >= code.n || ((state.free_mask[s >> 6] >> (s & 63)) & 1) == 0 {
                    all_free = false;
                    break;
                }
            }
            if all_free {
                w32_cut_sites = state.w32_cut_branch_sites;
                w32_cut_len = clen;
                state.lp_br_check = u32::MAX;
                state.s76_hints.valid = false;
                if state.w32_cut_branch_pdep {
                    state.d4_pure_row_h = false;
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
            }
        }
        state.w32_cut_branch_len = 0;
        state.w32_cut_branch_pdep = false;

        let proposed = config.proposed_additions
            && completion_denominator > 0
            && (!used_bitboard_d2 || state.used_bitboard_d2);
        let prop_rhs = completion_denominator * ((budget - 1) as i64);
        let f_ep = state.frac_epoch;
        let mut prop_cands = 0u64;
        let syn_ref = &state.syndrome;
        let g1_ref = &state.load_ge1;
        let g2_ref = &state.load_ge2;
        let fmark_ref = &state.frac_mark;
        let fload_ref = &state.frac_load;
        let front_q = if P::ENABLE_W6 && config.w6.w9_a8_frontier && state.a8_root_active {
            state.a8_front_q
        } else {
            u32::MAX
        };
        let boost_hi = state.a8_boost_hi;
        let arena = &mut state.option_arena;

        if w32_cut_len > 0 {
            for i in 0..w32_cut_len {
                let site = w32_cut_sites[i] as usize;
                let mut score = 0i32;
                if SINGLE {
                    for &packed in code.vc_packed(site) {
                        let row = (packed >> 6) as usize;
                        let unsat =
                            ((unsafe { *syn_ref.get_unchecked(row >> 6) } >> (row & 63)) & 1) as i32;
                        score += unsat;
                    }
                } else {
                    for &check_u32 in code.vc(site) {
                        let row = check_u32 as usize;
                        let unsat =
                            ((unsafe { *syn_ref.get_unchecked(row >> 6) } >> (row & 63)) & 1) as i32;
                        score += unsat;
                    }
                }
                if P::ENABLE_W6 && config.w6.w9_a8_frontier && front_q != u32::MAX {
                    let su = site as u32;
                    if su == front_q {
                        score += 2;
                    } else if su > front_q && su <= boost_hi {
                        score += 1;
                    }
                }
                let impossible = if proposed {
                    let load: i64 = if used_bitboard_d2 {
                        let w = site >> 6;
                        let bit = site & 63;
                        let l1 = ((unsafe { *g1_ref.get_unchecked(w) } >> bit) & 1) as i64;
                        let l2 = ((unsafe { *g2_ref.get_unchecked(w) } >> bit) & 1) as i64;
                        l1 + l2
                    } else if unsafe { *fmark_ref.get_unchecked(site) } == f_ep {
                        (unsafe { *fload_ref.get_unchecked(site) }) as i64
                    } else {
                        0
                    };
                    completion_total - load > prop_rhs
                } else {
                    false
                };
                if impossible {
                    prop_cands += 1;
                }
                let score_i16 = score.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                arena.push(BranchOption {
                    site: site as u32,
                    score: score_i16,
                    impossible,
                });
            }
        } else {
            p0_for_each_avail_site!(SINGLE,
                code,
                &state.available,
                &state.available_u8,
                &state.available_u16,
                best,
                |site| {
                    let mut score = 0i32;
                    if SINGLE {
                        for &packed in code.vc_packed(site) {
                            let row = (packed >> 6) as usize;
                            let unsat =
                                ((unsafe { *syn_ref.get_unchecked(row >> 6) } >> (row & 63)) & 1) as i32;
                            score += unsat;
                        }
                    } else {
                        for &check_u32 in code.vc(site) {
                            let row = check_u32 as usize;
                            let unsat =
                                ((unsafe { *syn_ref.get_unchecked(row >> 6) } >> (row & 63)) & 1) as i32;
                            score += unsat;
                        }
                    }
                    // Wave 9 `W9-A1d` (`Cond W9-A1-1..6`): focused `A8` prefix option boost!
                    if P::ENABLE_W6 && config.w6.w9_a8_frontier && front_q != u32::MAX {
                        let su = site as u32;
                        if su == front_q {
                            score += 2;
                        } else if su > front_q && su <= boost_hi {
                            score += 1;
                        }
                    }
                    let impossible = if proposed {
                        let load: i64 = if used_bitboard_d2 {
                            let w = site >> 6;
                            let bit = site & 63;
                            let l1 = ((unsafe { *g1_ref.get_unchecked(w) } >> bit) & 1) as i64;
                            let l2 = ((unsafe { *g2_ref.get_unchecked(w) } >> bit) & 1) as i64;
                            l1 + l2
                        } else if unsafe { *fmark_ref.get_unchecked(site) } == f_ep {
                            (unsafe { *fload_ref.get_unchecked(site) }) as i64
                        } else {
                            0
                        };
                        completion_total - load > prop_rhs
                    } else {
                        false
                    };
                    if impossible {
                        prop_cands += 1;
                    }
                    // `Cond W9-INT-1b`: clamp `score` to `i16` cleanly.
                    let score_i16 = score.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    arena.push(BranchOption {
                        site: site as u32,
                        score: score_i16,
                        impossible,
                    });
                    true
                },
            );
        }
        state.stats.proposed_candidates += prop_cands;

        let opt_end = state.option_arena.len();
        let num_opts = opt_end - opt_start;
        if num_opts == 0 {
            state.set_trace_tag("p0:no_opts");
            rollback_pre::<P>(
                code,
                state,
                pre_blk_mark,
                pre_sel_mark,
                config.use_coset_pruning,
            );
            return false;
        }

        // Wave 9 `W9-A1a` + `W9-CPU3f` + Wave 11 `W11-S24-1` (`Tight-B_2-First`): single-`cmp`
        // packed-`u64` sort key strictly equivalent to `((4 - lv) ASC [when S24+d4_valid], score DESC, site.wrapping_sub(tie_anchor) ASC)`!
        let tie_anchor: u32 = if P::ENABLE_W6
            && (config.w6.w9_a8_frontier || config.w6.w9_a8_rank_only)
            && state.a8_root_active
        {
            code.anchor_site as u32
        } else {
            0
        };
        // `#499` #2: preserve `W9-A1d` `A8-Frontier` option priority on shallow `wt <= 6` cyclic `A8` nodes!
        // Wave 29 `#845` (`+s76ff`), `#118` (`+sb2`), & `#107 v2` (`+usb` exclusion-proof dual-load ordering):
        let use_s76_ff = P::ENABLE_W6
            && (config.w6.w29_s76_failfirst || config.w6.w29_upper_sb2)
            && !(state.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
            && !(state.a8_root_active && state.a8_front_q != u32::MAX && wt <= 6)
            && !(config.w6.w19_r1_b2
                && code.anchor_site == 0
                && code.max_row >= 8
                && wt == 1
                && state.a8_root_active);
        let use_usb_excl_order = P::ENABLE_W6
            && !config.w6.w29_pp1_active_for(code)
            && config.w6.upper_sb_node(code, state, wt, budget, config.even_repair_cap > 0)
            && !(state.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
            && !(state.a8_root_active && state.a8_front_q != u32::MAX && wt <= 6)
            && !(config.w6.w19_r1_b2
                && code.anchor_site == 0
                && code.max_row >= 8
                && wt == 1
                && state.a8_root_active);
        let active_hints = if use_s76_ff
            && state.s76_hints.valid
            && state.s76_hints.row_id == best as u32
            && state.s76_hints.len > 0
        {
            let h = state.s76_hints;
            state.s76_hints.valid = false;
            Some(h)
        } else {
            state.s76_hints.valid = false;
            None
        };
        let use_b2_first = P::ENABLE_W6
            && (use_s76_ff || (config.w6.w11_s24 && (!config.w6.w18_adaptive || code.max_row <= 6)))
            && state.d4_valid
            && state.d4_scratch.b0.len() >= code.n_words
            && !(state.a8_root_active && state.a8_front_q != u32::MAX && wt <= 6);
        let tight_d4_ff = use_b2_first && active_hints.is_some() && {
            let parity_step = code.parity.even && ((wt ^ budget) & 1) != 0;
            let eff_b = (budget as i64) - (parity_step as i64);
            4 * eff_b - state.d4_scratch.total <= 12
        };
        let d4_b0 = &state.d4_scratch.b0;
        let d4_b1 = &state.d4_scratch.b1;
        let d4_b2 = &state.d4_scratch.b2;
        let depth_for_excl = state.frames.len();
        let pp1_for_excl = state.w29_pp1.as_deref();

        // Inline insertion sort for typical LDPC option slices (<= 16), fallback to cold unstable sort.
        // Wave 25B `G09`: precompute `[u64; 16]` sort keys once when `use_b2_first && (2..=16)`!
        let opts = &mut state.option_arena[opt_start..opt_end];
        let mut lp_br_ordered = false;
        if sibfwd_order_len > 0 && sibfwd_order_len == num_opts && num_opts <= 16 {
            let mut ok_perm = true;
            for i in 0..num_opts {
                let target = sibfwd_order[i];
                let mut found = None;
                for j in i..num_opts {
                    if opts[j].site == target {
                        found = Some(j);
                        break;
                    }
                }
                if let Some(j) = found {
                    opts.swap(i, j);
                } else {
                    ok_perm = false;
                    break;
                }
            }
            lp_br_ordered = ok_perm;
        } else if rc_branch_active && num_opts >= 2 {
            if let Some(rc_sites) = state
                .w35_kernel
                .as_ref()
                .map(|k| k.rc_branch_sites.as_slice())
                .filter(|s| !s.is_empty())
            {
                let rc_key = |site: u32| -> (usize, u32) {
                    let pos = rc_sites
                        .iter()
                        .position(|&s| s == site)
                        .unwrap_or(usize::MAX);
                    (pos, site)
                };
                opts.sort_unstable_by_key(|o| rc_key(o.site));
                lp_br_ordered = true;
            }
        }
        if !lp_br_ordered
            && P::ENABLE_W6
            && state.lp_br_check == best as u32
            && num_opts == state.lp_br_len as usize
            && num_opts <= 10
        {
            let mut ok_perm = true;
            for i in 0..num_opts {
                let target = state.lp_br_sites[i];
                let mut found = None;
                for j in i..num_opts {
                    if opts[j].site == target {
                        found = Some(j);
                        break;
                    }
                }
                if let Some(j) = found {
                    opts.swap(i, j);
                } else {
                    ok_perm = false;
                    break;
                }
            }
            lp_br_ordered = ok_perm;
        }
        if lp_br_ordered {
            // Preserve exact cumulative sibling order proven by `score_disjoint_children` (`#1262`).
        } else if let Some(ref hints) = active_hints {
            if num_opts >= 2 {
                opts_sort_s76_hints(
                    opts,
                    hints,
                    tie_anchor,
                    use_b2_first,
                    tight_d4_ff,
                    d4_b0,
                    d4_b1,
                    d4_b2,
                );
            }
        } else if use_usb_excl_order && num_opts >= 2 {
            opts_sort_exclusion(opts, tie_anchor, |site| {
                pp1_for_excl.map_or(0, |sc| sc.ordering_load(depth_for_excl, code, site))
            });
        } else if num_opts <= 16 {
            if num_opts >= 2 && use_b2_first {
                let mut keys = [0u64; 16];
                for i in 0..num_opts {
                    keys[i] = opt_sort_key(
                        unsafe { *opts.get_unchecked(i) },
                        tie_anchor,
                        true,
                        d4_b0,
                        d4_b1,
                        d4_b2,
                    );
                }
                for i in 1..num_opts {
                    let key = unsafe { *opts.get_unchecked(i) };
                    let key_k = keys[i];
                    let mut j = i;
                    while j > 0 && keys[j - 1] > key_k {
                        unsafe { *opts.get_unchecked_mut(j) = *opts.get_unchecked(j - 1) };
                        keys[j] = keys[j - 1];
                        j -= 1;
                    }
                    unsafe { *opts.get_unchecked_mut(j) = key };
                    keys[j] = key_k;
                }
            } else {
                for i in 1..num_opts {
                    let key = unsafe { *opts.get_unchecked(i) };
                    let key_k = opt_sort_key(key, tie_anchor, use_b2_first, d4_b0, d4_b1, d4_b2);
                    let mut j = i;
                    while j > 0 {
                        let prev = unsafe { *opts.get_unchecked(j - 1) };
                        if opt_sort_key(prev, tie_anchor, use_b2_first, d4_b0, d4_b1, d4_b2) > key_k {
                            unsafe { *opts.get_unchecked_mut(j) = prev };
                            j -= 1;
                        } else {
                            break;
                        }
                    }
                    unsafe { *opts.get_unchecked_mut(j) = key };
                }
            }
        } else {
            opts_sort_gt16(opts, tie_anchor, use_b2_first, d4_b0, d4_b1, d4_b2);
        }

        if P::HOOK_FILTER_OPTIONS {
            let mut slice = std::mem::take(&mut state.option_arena);
            let imp_before = slice[opt_start..opt_end]
                .iter()
                .filter(|o| o.impossible)
                .count();
            ctx.protocol
                .filter_options(code, state, wt, budget, &mut slice[opt_start..opt_end]);
            let imp_after = slice[opt_start..opt_end]
                .iter()
                .filter(|o| o.impossible)
                .count();
            if imp_after > imp_before {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            state.option_arena = slice;
        }
        if P::ENABLE_W6
            && state.lp_br_check == best as u32
            && state.lp_br_dead_mask != 0
            && num_opts == state.lp_br_len as usize
        {
            let opts = &mut state.option_arena[opt_start..opt_end];
            if (0..num_opts).all(|i| opts[i].site == state.lp_br_sites[i]) {
                for (i, opt) in opts.iter_mut().enumerate() {
                    if (state.lp_br_dead_mask & (1u16 << i)) != 0 {
                        opt.impossible = true;
                    }
                }
            }
        }
        state.lp_br_check = u32::MAX;
    } // end else (!w28_r2a_has_opts)
    let opt_end = state.option_arena.len();

    #[cfg(feature = "midtree_forensics")]
    {
        let live_opts = state.option_arena[opt_start..opt_end]
            .iter()
            .filter(|o| !o.impossible)
            .count();
        crate::midtree_forensics::record_branch_node(
            code,
            state,
            wt,
            budget,
            best,
            live_opts,
            completion_total,
        );
    }

    #[cfg(feature = "profile_stats")]
    {
        let live_opts = state.option_arena[opt_start..opt_end]
            .iter()
            .filter(|o| !o.impossible)
            .count() as u64;
        let wb = wt.min(47);
        state.stats.profile.branch_cnt_by_wt[wb] += 1;
        state.stats.profile.branch_sum_by_wt[wb] += live_opts;
        if live_opts == 0 {
            state.stats.profile.prunes_by_wt[wb] += 1;
            state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
            state.stats.profile.prune_all_proposed_imp += 1;
        }
    }

    if P::ENABLE_W6
        && (config.w6.w29_upper_lp || config.w6.w29_mid_lp || config.w6.w29_bb_upper_sb)
        && !config.w6.w29_pp1_active_for(code)
    {
        if let Some(ref mut pp1) = state.w29_pp1 {
            pp1.invalidate_depth(state.frames.len());
        }
    }

    let post_blk_mark = state.trail_mark();
    let post_sel_mark = state.select_mark();
    let lp_skip_deep = P::ENABLE_W6 && config.w6.w29_lp_branch_only_active(code);
    if let Some(mut lp) = state.w29_lp_price.take() {
        if lp_skip_deep && wt > 12 {
            lp.frame_marks
                .push((state.lp_node_pre_mark, state.lp_node_pre_mark));
            lp.frame_ckpts.push(None);
        } else {
            if lp.active {
                let _ = lp.sync_from_trails(code, &state.selected_list, &state.block_trail);
            }
            let sib_mark = lp.mark();
            let ckpt = if lp.active {
                Some(std::sync::Arc::new(lp.checkpoint()))
            } else {
                None
            };
            lp.frame_marks.push((state.lp_node_pre_mark, sib_mark));
            lp.frame_ckpts.push(ckpt);
        }
        state.w29_lp_price = Some(lp);
    }
    state.frames.push(DfsFrame {
        opt_start: opt_start as u32,
        opt_end: opt_end as u32,
        next_opt: opt_start as u32,
        child: -1,
        pre_blk_mark: pre_blk_mark as u32,
        post_blk_mark: post_blk_mark as u32,
        push_blk_mark: post_blk_mark as u32,
        pre_sel_mark: pre_sel_mark as u16,
        post_sel_mark: post_sel_mark as u16,
        wt: wt as u16,
        budget: budget as u16,
        a8_prev_m_off: state.a8_prev_m_off,
        a8_prev_sel_len: state.a8_prev_sel_len,
        was_split: false,
    });
    return true;
    };

    macro_rules! hook_tag {
        ($suffix:literal) => {
            match site {
                PrepHook::PreBound => concat!("p0:pre_bound_", $suffix),
                PrepHook::PreDual => concat!("p0:pre_dual_", $suffix),
                PrepHook::PostDual => concat!("p0:post_dual_", $suffix),
                PrepHook::PostBound => concat!("p0:post_bound_", $suffix),
                PrepHook::PreBranch => concat!("p0:pre_branch_", $suffix),
            }
        };
    }

    let count_continue = matches!(
        site,
        PrepHook::PreBound | PrepHook::PreDual | PrepHook::PostBound
    );
    let _count_profile_prune = match decision {
        PruneDecision::Continue if state.bad > 0 => {
            state.stats.coset_prunes += 1;
            state.set_trace_tag(hook_tag!("bad"));
            count_continue
        }
        PruneDecision::Continue if state.sw == 0 => {
            if !state.selected_list.is_empty()
                && state.selected_list.len() <= limit
                && code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                && code.stab_basis.is_nontrivial_words(state.selected.words())
            {
                store_selected_witness(state);
                ctx.global_stop.store(true, Ordering::Release);
                false
            } else {
                state.set_trace_tag(hook_tag!("sw0"));
                count_continue
            }
        }
        PruneDecision::Continue => {
            state.set_trace_tag(hook_tag!("deg"));
            count_continue
        }
        PruneDecision::Prune(reason) => {
            record_prune(&mut state.stats, reason);
            state.set_trace_tag(hook_tag!("prune"));
            if P::ENABLE_W6 && config.w6.w20_s85_wdeg && wt >= state.wdeg_min_depth as usize {
                state.bump_wdeg_syn(2);
            }
            true
        }
        PruneDecision::Witness(w) => {
            state.found = Some(w);
            ctx.global_stop.store(true, Ordering::Release);
            false
        }
    };
    #[cfg(feature = "profile_stats")]
    {
        if _count_profile_prune {
            state.stats.profile.prunes_by_wt[wt.min(47)] += 1;
            state.stats.profile.prunes_by_budget[budget.min(47)] += 1;
            match site {
                PrepHook::PreBound => state.stats.profile.prune_pre_bound += 1,
                PrepHook::PreDual => state.stats.profile.prune_pre_dual += 1,
                PrepHook::PostDual | PrepHook::PostBound | PrepHook::PreBranch => {
                    state.stats.profile.prune_post_bound += 1;
                }
            }
        }
    }
    rollback_pre::<P>(
        code,
        state,
        pre_blk_mark,
        pre_sel_mark,
        config.use_coset_pruning,
    );
    false
}

/// Top-of-stack lazy DFS split: scans `state.frames` from shallowest downward and peels off
/// unvisited sibling options `[mid .. opt_end)` into the global injector whenever `idle_workers > 0`.
/// Each transferred option belongs to exactly one worker.
/// Outlined Wave-35 unified `w35_bounds_bridge` post-dual probe (`CG bank`, `Aut/Coset`,
/// `Quotient-MITM`, `CDCL-XOR leaf`). Returns in ~2 ns when no active engine applies at `(wt, budget)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum W35BridgeStage {
    PreS18,
    PostS18,
}

#[inline(never)]
fn verify_w35_witness(
    code: &CsrCode,
    state: &SearchState,
    w: &Witness,
    root_effective_w: usize,
) -> Option<Witness> {
    let mut sup = w.support.clone();
    sup.sort_unstable();
    sup.dedup();
    let mut w_words = vec![0u64; code.n_words];
    let mut ok = !sup.is_empty()
        && sup.len() == w.support.len()
        && sup.len() <= root_effective_w
        && (!code.parity.even || (sup.len() & 1) == 0)
        && (!state.s12_exact_wt || sup.len() == root_effective_w);
    if ok {
        for &q in &sup {
            if q >= code.n {
                ok = false;
                break;
            }
            w_words[q >> 6] |= 1u64 << (q & 63);
        }
    }
    if ok
        && code.in_kernel_words(&w_words)
        && (code.g == 0 || code.stab_basis.is_nontrivial_words(&w_words))
    {
        let verified_wt = sup.len();
        Some(Witness {
            weight: verified_wt,
            support: sup,
        })
    } else {
        None
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_w35_bounds_bridge_hook(
    code: &CsrCode,
    config: &SolverConfig,
    bctx: &crate::prep_cache::w35_bounds_bridge::W35BoundsContext,
    w35_qmitm_sector: Option<&crate::prep_cache::w35_bounds_qmitm::QuotientSector<'_>>,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    root_effective_w: usize,
    stage: W35BridgeStage,
) -> PruneDecision {
    use crate::prep_cache::w35_bounds_bridge::{
        probe_w35_bounds_post_s18, probe_w35_bounds_pre_s18, W35BoundsConfig, W35BoundsScratch,
    };
    use crate::prep_cache::w35_bounds_qmitm as qmitm;
    use crate::state::W35BridgeStats;
    use crate::tier_controller::TierLevel;

    let allow_coset = config.use_coset_pruning && code.g > 0 && !state.s12_exact_wt;
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    let d4_gap: Option<i64> = if state.d4_valid {
        Some((4 * eff_b as i64) - state.d4_scratch.total)
    } else {
        None
    };
    // Wave-10 (`#160`/`#174`/`#176`): unified `eff_gap4` falling back to certified `D2`
    // (`completion_denom == 2`) when `s12_d4` skipped (`94.9%–98.1%` of mid-tree nodes!).
    let eff_gap4: Option<i64> = d4_gap.or_else(|| {
        (state.used_bitboard_d2 && state.completion_denom == 2 && state.completion_total >= 0)
            .then(|| (4 * eff_b as i64) - (2 * state.completion_total))
    });

    // Wave-8/10 (`#130`/`#176`): Record 9-bucket Tree-Mass Histogram at the post-`s12_d4` / pre-`s18` boundary.
    // Strictly skipped on Tier 0 / `--tier off` (hook is `None`).
    if stage == W35BridgeStage::PreS18 {
        let wb = state.stats.w35_bounds.get_or_insert_with(W35BridgeStats::default);
        if eff_b <= 6 {
            wb.mass_b_le6 = wb.mass_b_le6.saturating_add(1);
        } else if eff_b <= 10 {
            wb.mass_b_7_10 = wb.mass_b_7_10.saturating_add(1);
        } else if eff_b <= 16 {
            wb.mass_b_11_16 = wb.mass_b_11_16.saturating_add(1);
        } else {
            wb.mass_b_gt16 = wb.mass_b_gt16.saturating_add(1);
        }
        match d4_gap {
            Some(g) if g <= 4 => wb.mass_g4_0_4 = wb.mass_g4_0_4.saturating_add(1),
            Some(g) if g <= 12 => wb.mass_g4_5_12 = wb.mass_g4_5_12.saturating_add(1),
            Some(g) if g <= 24 => wb.mass_g4_13_24 = wb.mass_g4_13_24.saturating_add(1),
            Some(_) => wb.mass_g4_gt24 = wb.mass_g4_gt24.saturating_add(1),
            None => wb.mass_g4_none = wb.mass_g4_none.saturating_add(1),
        }
    }

    let domain_fixed_anchor = if code.is_anchor_subproblem {
        Some(0u32)
    } else if code.anchor_site > 0 {
        u32::try_from(code.anchor_site).ok()
    } else {
        None
    };

    // Dynamic QMITM / Pack-k ceilings directly from the loaded/built sector header (`#106`/`#110`):
    // `Exact4` (`rows4 > 0`) -> `B <= 6 / 8`; `CompactExact3` (`rows3 > 0`) -> `B <= 5 / 7`; Bloom3 -> `B <= 3 / 0`.
    let has_rows4 = w35_qmitm_sector.is_some_and(|sec| sec.header().rows4 > 0);
    let (qmitm_max_b, pack_k_max_b) = match w35_qmitm_sector {
        Some(sec) if sec.header().rows4 > 0 => (6usize, 8usize),
        Some(sec) if sec.header().rows3 > 0 => (5usize, 7usize),
        Some(_) => (3usize, 0usize),
        None => (0usize, 0usize),
    };

    // Start from the audited Wave-5/6/7 tier preset, preserving all safe defaults.
    let mut bcfg = match config.tier.resolved_tier {
        TierLevel::Tier2 => W35BoundsConfig::tier2_default(),
        TierLevel::Tier1 => W35BoundsConfig::tier1_default(),
        TierLevel::Tier0 => {
            let mut c = W35BoundsConfig::default();
            c.enable_cg_bank = false;
            c.enable_qmitm = false;
            c.enable_coset_12 = false;
            c.enable_a2_full_live = false;
            c
        }
    };

    // Wave-7/8/10 (`#105`/`#110`/`#127`/`#131`/`#176`):
    // - Disable `graph_tjoin` in `tier1_default()` (4.08M dead calls on `pk1270` W=38).
    // - Disable `local_tile` in Tier-1/2 defaults unless explicit `+w35tile` (`0 / 5.12M` prunes in `#159`/`#163`).
    // - Disable `prefix_dom` whenever `rows4 == 0` unless explicitly requested via `+w35prefixdom`.
    if config.tier.resolved_tier == TierLevel::Tier1 && !config.w6.w35_graph_tjoin {
        bcfg.enable_graph_tjoin = false;
    }
    if !config.w6.w35_local_tile {
        bcfg.enable_local_tile = false;
    }
    if !has_rows4 && !config.w6.w35_prefix_dom {
        bcfg.enable_prefix_dom = false;
    }

    // Layer explicit per-engine `+w35...` protocol flags on top of the tier preset (`#90`).
    if config.w6.w35_coker_bank || config.w6.w35_cg_bank {
        bcfg.enable_cg_bank = true;
    }
    if config.w6.w35_hypermoat {
        bcfg.enable_hypermoat = true;
    }
    if config.w6.w35_graph_tjoin {
        bcfg.enable_graph_tjoin = true;
    }
    if config.w6.w35_local_tile {
        bcfg.enable_local_tile = true;
    }
    if config.w6.w35_aut_ply {
        bcfg.enable_aut_ply = true;
    }
    if config.w6.w35_coset12 {
        bcfg.enable_coset_12 = true;
    }
    if config.w6.w35_mitm_tail || config.w6.w35_qmitm {
        bcfg.enable_qmitm = true;
    }
    if config.w6.w35_pack_k {
        bcfg.enable_pack_k_mitm = true;
    }
    if config.w6.w35_prefix_dom {
        bcfg.enable_prefix_dom = true;
    }
    if config.w6.w35_a2_ref {
        bcfg.enable_a2_full_live = true;
    }
    if config.w6.w35_cdcl_xor_leaf {
        bcfg.enable_cdcl_leaf = true;
    }

    // === Wave-8/9 Pipeline Split (`#128`/`#130`/`#131`/`#144`) ===
    bcfg.complete_union_verdict = !state.stop_after_prepare && config.checkpoint.is_none();
    bcfg.requires_original_witness_trace = state.stop_after_prepare;
    let cleanstrip_sector_u8 = config.cleanstrip_sector.to_bridge_u8();
    bcfg.unrestricted_public_domain = domain_fixed_anchor.is_none()
        && cleanstrip_sector_u8 == 0
        && config.shard_total.is_none()
        && config.shard_chain.is_empty()
        && config.resume_frontier_loaded.is_none()
        && config.resume_frontier_path.is_none();

    // Track `spd60_want` independently of `w35_coker60`
    // (so `+w35coker60` alone selects `M1(1b)`-only fast path in `bridge.rs`), drop blind `eff_b <= 24`,
    // and tighten `gap4_cap` to `28` (`7.0` wt).
    let spd60_want = config.w6.w35_spd60 || config.tier.resolved_tier != TierLevel::Tier0;
    let coker60_want = config.w6.w35_coker60 || bcfg.enable_coker60;
    let gap4_cap = if coker60_want { 28i64 } else { 24i64 };
    let midtree_dual_gate = state.sw >= 2
        && (d4_gap.is_some_and(|g| g <= (bcfg.hypermoat_max_gap4 as i64).max(gap4_cap))
            || eff_gap4.is_some_and(|g| g <= gap4_cap)
            || (eff_gap4.is_none() && eff_b <= 12));
    match stage {
        W35BridgeStage::PreS18 => {
            // Stage 1 (INSIDE `post_dual_w6`, RIGHT AFTER `s12_d4` & BEFORE `S18-Cut`!):
            // Wave-11 (`#240`/`#243`): `Spd60` & `Coker60` moved strictly to `PostS18` to eliminate
            // `94.2%` `s18` pre-emption! `PreS18` runs `CleanStrip-Fast`, `HyperMoat`, `QMITM`,
            // `Pack-k`, `Aut-Ply`, `CG-Bank`.
            bcfg.enable_cleanstrip =
                cleanstrip_sector_u8 != 0 && bctx.cleanstrip_catalog().is_some();
            bcfg.cleanstrip_sector = if bcfg.enable_cleanstrip {
                cleanstrip_sector_u8
            } else {
                0
            };
            bcfg.enable_aut_ply &= bctx.bsgs_chain.is_some()
                && !state.s12_exact_wt
                && !state.stop_after_prepare
                && (1..=bcfg.aut_ply_max_wt).contains(&wt);
            bcfg.enable_cg_bank &= bctx.cg_bank().is_some();
            bcfg.enable_hypermoat &= midtree_dual_gate;
            // Wave-11 (`#240`/`#243`): `Spd60` & `Coker60` run strictly in `PostS18` (zero `PreS18`
            // `s18` pre-emption); `PostS18` feeds `gap4_from_60` straight into `BoxDual` (`G5`).
            bcfg.enable_spd60 = false;
            bcfg.enable_coker60 = false;
            bcfg.enable_rc_cascade = false;
            bcfg.enable_local_tile &=
                bctx.local_tile().is_some() && (eff_b <= 5 || d4_gap.is_some_and(|g| g <= 6));
            bcfg.enable_qmitm &= w35_qmitm_sector.is_some() && eff_b <= qmitm_max_b;
            bcfg.qmitm_max_budget = qmitm_max_b;
            bcfg.enable_pack_k_mitm &= w35_qmitm_sector.is_some()
                && pack_k_max_b >= 4
                && eff_b >= 4
                && eff_b <= pack_k_max_b;
            bcfg.enable_prefix_dom &= w35_qmitm_sector.is_some()
                && (has_rows4 || (config.w6.w35_prefix_dom && pack_k_max_b >= 4))
                && allow_coset
                && !state.s12_exact_wt
                && !state.stop_after_prepare
                && (4..=20).contains(&wt);
            // Stage-2-only heavy engines stay OFF pre-S18.
            bcfg.enable_graph_tjoin = false;
            bcfg.enable_coset_12 = false;
            bcfg.enable_a2_full_live = false;
            bcfg.enable_cdcl_leaf = false;
            bcfg.enable_box_dual = false;
            // Wave-12B (`W35BD512`): `<1 us` offline-mined 512-lane bank auto-active in PreS18 when loaded.
            bcfg.enable_box_dual512 = bctx.has_box_dual512() && state.sw >= 2;
            // Wave-12C (`W35ORB01`): `<0.2-1.5 us` G-equivariant Orbit-Parity dual in PreS18 (before CleanStrip).
            bcfg.enable_orbit_parity = bctx.has_orbit_parity() && state.sw >= 2;
        }
        W35BridgeStage::PostS18 => {
            // Stage 2 (AFTER `post_dual_w6`, survivors only): Wave-11 `Spd60 + Coker60` -> `BoxDual`
            // (`+w35boxdual` / `+w35rccascade`), `CDCL-XOR`, explicit `A2`, explicit `Coset-12`,
            // and tightly-gated `Graph-TJoin` (`d4_gap <= 4`).
            bcfg.enable_aut_ply = false;
            bcfg.enable_cg_bank = false;
            bcfg.enable_hypermoat = false;
            bcfg.enable_local_tile = false;
            bcfg.enable_qmitm = false;
            bcfg.enable_pack_k_mitm = false;
            bcfg.enable_prefix_dom = false;
            bcfg.enable_spd60 = spd60_want && midtree_dual_gate;
            bcfg.enable_coker60 = coker60_want && midtree_dual_gate;
            bcfg.box_dual_min_budget = if code.max_row <= 8 { 5 } else { 6 };
            // Wave-12 (`§3`): allow zero-`BoxDual` `+w35coker60+w35rccascade` (direct `Q=60 -> RC-WRREF`)
            // while preserving standalone `+w35rccascade` and `+w35boxdual+w35rccascade`.
            bcfg.enable_box_dual = (config.w6.w35_box_dual
                || (config.w6.w35_rc_cascade && !coker60_want))
                && state.sw >= 2
                && eff_b >= bcfg.box_dual_min_budget;
            bcfg.enable_rc_cascade = (config.w6.w35_rc_cascade || bcfg.enable_rc_cascade)
                && (bcfg.enable_box_dual || bcfg.enable_coker60);
            // Forward active CleanStrip sector into Stage-2 ONLY when `BoxDual` is enabled so `BoxDual`
            // can inject certified `ExternalHomCut`s from `CleanStripCatalog` (`#198`/`#204`).
            bcfg.enable_cleanstrip = bcfg.enable_box_dual
                && cleanstrip_sector_u8 != 0
                && bctx.cleanstrip_catalog().is_some();
            bcfg.cleanstrip_sector = if bcfg.enable_cleanstrip {
                cleanstrip_sector_u8
            } else {
                0
            };
            bcfg.enable_graph_tjoin &= bctx.graph_tjoin().is_some()
                && eff_b >= 4
                && state.sw >= 4
                && d4_gap.is_some_and(|g| g <= 4);
            bcfg.enable_coset_12 &=
                allow_coset && bctx.translation_bank.is_some() && (3..=16).contains(&wt);
            bcfg.enable_a2_full_live &= config.w6.w35_a2_ref && eff_b <= 8;
            bcfg.enable_cdcl_leaf &=
                eff_b <= bcfg.cdcl_max_budget && (d4_gap.is_some_and(|g| g <= 4) || eff_b <= 6);
            // Wave-12B (`W35BD512`): `<1 us` offline-mined 512-lane bank auto-active in PostS18 when loaded.
            bcfg.enable_box_dual512 = bctx.has_box_dual512() && state.sw >= 2;
            // Wave-12C (`W35ORB01`): Orbit-Parity runs strictly in PreS18.
            bcfg.enable_orbit_parity = false;
        }
    }

    if !(bcfg.enable_aut_ply
        || bcfg.enable_cg_bank
        || bcfg.enable_hypermoat
        || bcfg.enable_graph_tjoin
        || bcfg.enable_local_tile
        || bcfg.enable_coset_12
        || bcfg.enable_qmitm
        || bcfg.enable_pack_k_mitm
        || bcfg.enable_prefix_dom
        || bcfg.enable_a2_full_live
        || bcfg.enable_cdcl_leaf
        || bcfg.enable_cleanstrip
        || bcfg.enable_spd60
        || bcfg.enable_coker60
        || bcfg.enable_box_dual
        || bcfg.enable_rc_cascade
        || bcfg.enable_box_dual512
        || bcfg.enable_orbit_parity)
    {
        return PruneDecision::Continue;
    }

    bcfg.domain_fixed_anchor = domain_fixed_anchor;
    bcfg.isa_level = crate::simd::resolve_isa_level(config.force_isa)
        .unwrap_or(crate::simd::IsaLevel::Scalar);
    if let (Some(floor), Some(sec)) = (config.certified_exclusion_floor, w35_qmitm_sector) {
        if floor.matches_code_and_sector(&bctx.code_fingerprint().0, config.css_side)
            && domain_fixed_anchor.is_none()
            && !config.cleanstrip_sector.is_resolved()
            && config.shard_total.is_none()
            && config.shard_chain.is_empty()
            && config.resume_frontier_loaded.is_none()
            && config.resume_frontier_path.is_none()
        {
            bcfg.exclusion_floor = qmitm::ExclusionFloor::mint_certified(sec, floor.max_weight());
        }
    }

    let mut ksc = state.w35_kernel.take().unwrap_or_default();
    let mut bsc = ksc.bounds.take().unwrap_or_else(W35BoundsScratch::default);
    let before = bsc.stats();

    let raw_decision = match stage {
        W35BridgeStage::PreS18 => probe_w35_bounds_pre_s18(
            bctx,
            code,
            state,
            wt,
            budget,
            allow_coset,
            &bcfg,
            w35_qmitm_sector,
            &[],
            &mut bsc,
            "p0:w35_pre_s18",
        ),
        W35BridgeStage::PostS18 => probe_w35_bounds_post_s18(
            bctx,
            code,
            state,
            wt,
            budget,
            allow_coset,
            &bcfg,
            &[],
            &mut bsc,
            "p0:w35_post_s18",
        ),
    };

    let after = bsc.stats();
    let wb = state.stats.w35_bounds.get_or_insert_with(W35BridgeStats::default);
    wb.bridge_calls = wb.bridge_calls.saturating_add(1);
    wb.aut_ply_calls = wb
        .aut_ply_calls
        .saturating_add(after.aut_ply_calls.saturating_sub(before.aut_ply_calls));
    wb.aut_ply_prunes = wb
        .aut_ply_prunes
        .saturating_add(after.aut_ply_prunes.saturating_sub(before.aut_ply_prunes));
    wb.cg_calls = wb.cg_calls.saturating_add(after.cg_calls.saturating_sub(before.cg_calls));
    wb.cg_prunes = wb.cg_prunes.saturating_add(after.cg_prunes.saturating_sub(before.cg_prunes));
    wb.hypermoat_calls = wb
        .hypermoat_calls
        .saturating_add(after.hypermoat_calls.saturating_sub(before.hypermoat_calls));
    wb.hypermoat_prunes = wb
        .hypermoat_prunes
        .saturating_add(after.hypermoat_prunes.saturating_sub(before.hypermoat_prunes));
    wb.graph_tjoin_calls = wb
        .graph_tjoin_calls
        .saturating_add(after.graph_tjoin_calls.saturating_sub(before.graph_tjoin_calls));
    wb.graph_tjoin_prunes = wb
        .graph_tjoin_prunes
        .saturating_add(after.graph_tjoin_prunes.saturating_sub(before.graph_tjoin_prunes));
    wb.local_tile_calls = wb
        .local_tile_calls
        .saturating_add(after.local_tile_calls.saturating_sub(before.local_tile_calls));
    wb.local_tile_prunes = wb
        .local_tile_prunes
        .saturating_add(after.local_tile_prunes.saturating_sub(before.local_tile_prunes));
    wb.prefix_dom_calls = wb
        .prefix_dom_calls
        .saturating_add(after.prefix_dom_calls.saturating_sub(before.prefix_dom_calls));
    wb.prefix_dom_prunes = wb
        .prefix_dom_prunes
        .saturating_add(after.prefix_dom_prunes.saturating_sub(before.prefix_dom_prunes));
    wb.pack_k_calls = wb
        .pack_k_calls
        .saturating_add(after.pack_k_calls.saturating_sub(before.pack_k_calls));
    wb.pack_k_prunes = wb
        .pack_k_prunes
        .saturating_add(after.pack_k_prunes.saturating_sub(before.pack_k_prunes));
    wb.qmitm_calls = wb
        .qmitm_calls
        .saturating_add(after.qmitm_calls.saturating_sub(before.qmitm_calls));
    wb.qmitm_prunes = wb
        .qmitm_prunes
        .saturating_add(after.qmitm_prunes.saturating_sub(before.qmitm_prunes));
    wb.a2_calls = wb.a2_calls.saturating_add(after.a2_calls.saturating_sub(before.a2_calls));
    wb.a2_prunes = wb.a2_prunes.saturating_add(after.a2_prunes.saturating_sub(before.a2_prunes));
    wb.coset12_calls = wb
        .coset12_calls
        .saturating_add(after.coset12_calls.saturating_sub(before.coset12_calls));
    wb.coset12_prunes = wb
        .coset12_prunes
        .saturating_add(after.coset12_prunes.saturating_sub(before.coset12_prunes));
    wb.cdcl_calls = wb
        .cdcl_calls
        .saturating_add(after.cdcl_calls.saturating_sub(before.cdcl_calls));
    wb.cdcl_prunes = wb
        .cdcl_prunes
        .saturating_add(after.cdcl_prunes.saturating_sub(before.cdcl_prunes));
    wb.cleanstrip_calls = wb
        .cleanstrip_calls
        .saturating_add(after.cleanstrip_calls.saturating_sub(before.cleanstrip_calls));
    wb.cleanstrip_prunes = wb
        .cleanstrip_prunes
        .saturating_add(after.cleanstrip_prunes.saturating_sub(before.cleanstrip_prunes));
    wb.cleanstrip_locks = wb
        .cleanstrip_locks
        .saturating_add(after.cleanstrip_locks.saturating_sub(before.cleanstrip_locks));
    wb.spd60_calls = wb
        .spd60_calls
        .saturating_add(after.spd60_calls.saturating_sub(before.spd60_calls));
    wb.spd60_prunes = wb
        .spd60_prunes
        .saturating_add(after.spd60_prunes.saturating_sub(before.spd60_prunes));
    wb.spd60_locks = wb
        .spd60_locks
        .saturating_add(after.spd60_locks.saturating_sub(before.spd60_locks));
    wb.box_dual_calls = wb
        .box_dual_calls
        .saturating_add(after.box_dual_calls.saturating_sub(before.box_dual_calls));
    wb.box_dual_prunes = wb
        .box_dual_prunes
        .saturating_add(after.box_dual_prunes.saturating_sub(before.box_dual_prunes));
    wb.box_dual_locks = wb
        .box_dual_locks
        .saturating_add(after.box_dual_locks.saturating_sub(before.box_dual_locks));
    wb.coker60_calls = wb
        .coker60_calls
        .saturating_add(after.coker60_calls.saturating_sub(before.coker60_calls));
    wb.coker60_prunes = wb
        .coker60_prunes
        .saturating_add(after.coker60_prunes.saturating_sub(before.coker60_prunes));
    wb.coker60_s3_prunes = wb
        .coker60_s3_prunes
        .saturating_add(after.coker60_s3_prunes.saturating_sub(before.coker60_s3_prunes));
    wb.rc_wrref_calls = wb
        .rc_wrref_calls
        .saturating_add(after.rc_wrref_calls.saturating_sub(before.rc_wrref_calls));
    wb.rc_wrref_prunes = wb
        .rc_wrref_prunes
        .saturating_add(after.rc_wrref_prunes.saturating_sub(before.rc_wrref_prunes));
    wb.rc_wrref_locks = wb
        .rc_wrref_locks
        .saturating_add(after.rc_wrref_locks.saturating_sub(before.rc_wrref_locks));
    wb.q1024_bridge_calls = wb
        .q1024_bridge_calls
        .saturating_add(after.q1024_bridge_calls.saturating_sub(before.q1024_bridge_calls));
    wb.q1024_bridge_prunes = wb
        .q1024_bridge_prunes
        .saturating_add(after.q1024_bridge_prunes.saturating_sub(before.q1024_bridge_prunes));
    wb.box_dual512_calls = wb
        .box_dual512_calls
        .saturating_add(after.box_dual512_calls.saturating_sub(before.box_dual512_calls));
    wb.box_dual512_prunes = wb
        .box_dual512_prunes
        .saturating_add(after.box_dual512_prunes.saturating_sub(before.box_dual512_prunes));
    wb.box_dual512_locks = wb
        .box_dual512_locks
        .saturating_add(after.box_dual512_locks.saturating_sub(before.box_dual512_locks));
    wb.orbit_parity_calls = wb
        .orbit_parity_calls
        .saturating_add(after.orbit_parity_calls.saturating_sub(before.orbit_parity_calls));
    wb.orbit_parity_prunes = wb
        .orbit_parity_prunes
        .saturating_add(after.orbit_parity_prunes.saturating_sub(before.orbit_parity_prunes));
    wb.orbit_parity_d2slack_prunes = wb.orbit_parity_d2slack_prunes.saturating_add(
        after
            .orbit_parity_d2slack_prunes
            .saturating_sub(before.orbit_parity_d2slack_prunes),
    );
    wb.orbit_parity_locks = wb
        .orbit_parity_locks
        .saturating_add(after.orbit_parity_locks.saturating_sub(before.orbit_parity_locks));

    if stage == W35BridgeStage::PostS18
        && matches!(raw_decision, PruneDecision::Continue)
        && !state.stop_after_prepare
    {
        if let Some(rc_row) = bsc.last_rc_branch_row {
            state.w35_rc_branch_row = Some(rc_row);
            ksc.rc_branch_sites.clear();
            ksc.rc_branch_sites
                .extend_from_slice(&bsc.last_rc_branch_sites);
        }
        // Wave-11 `G7` (`#242` Guard #1 / `#243`): copy certified `rc_forced` (`x_j = 1`) sites
        // from `PostS18` `BoxDual` onto `SearchState` for immediate trail restart in `prepare_node`.
        if !bsc.last_rc_forced_ones.is_empty() {
            state.w35_forced_ones_buf.clear();
            state
                .w35_forced_ones_buf
                .extend(bsc.last_rc_forced_ones.iter().map(|&q| q as u32));
            state.w35_forced_ones_hom = bsc.last_rc_forced_hom;
            state.w35_forced_ones_pdep = bsc.last_rc_forced_pdep;
        }
    }

    ksc.bounds = Some(bsc);
    state.w35_kernel = Some(ksc);

    match raw_decision {
        PruneDecision::Witness(w) => {
            if let Some(verified) = verify_w35_witness(code, state, &w, root_effective_w) {
                PruneDecision::Witness(verified)
            } else {
                PruneDecision::Continue
            }
        }
        other => other,
    }
}

/// Outlined Wave-35 `A_elig`-Domain Lazy-Triangular RCEF `tau = 0` (`W7-D`, `--w35-lazy-rcef`).
/// Certified exactness (`#110` W7-D): restricts free columns to
/// `A_elig = free_mask (& u_alive when valid) ∩ {q : rc4(q) <= gap4}` (when `d4_valid && !s12_exact_wt`),
/// NEVER truncates when `|A_elig| > MAX_COLS`, and returns `true` ONLY when `LazyTriRcefScratch`
/// certifies that NO completion `z ⊆ A_elig` satisfies `H z = s` (and `L(selected ⊕ z) != 0`).
#[inline(never)]
fn try_w35_lazy_rcef_tau0(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_avx2: bool,
) -> bool {
    use crate::protocols::w35_kernel_rcef::{
        LazyTriRcefScratch, PackedColumns, MAX_COLS, MAX_K, MAX_M,
    };

    let nw = code.n_words;
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw && !state.s12_exact_wt;
    let has_d4 = state.d4_valid
        && state.d4_pure_row_h
        && state.d4_scratch.total >= 0
        && state.d4_scratch.b0.len() >= nw
        && state.d4_scratch.b1.len() >= nw
        && state.d4_scratch.b2.len() >= nw
        && !state.s12_exact_wt
        && (!state.d4_prefix_dep || use_u_alive);
    let gap4: i64 = if has_d4 {
        (4 * eff_b as i64) - state.d4_scratch.total
    } else {
        i64::MAX
    };
    if has_d4 && gap4 < 0 {
        if use_u_alive || state.d4_prefix_dep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        return true;
    }

    let mut ksc = state.w35_kernel.take().unwrap_or_default();
    ksc.rcef_live_buf.clear();
    for wi in 0..nw {
        let mut w = state.free_mask[wi];
        if use_u_alive {
            w &= state.u_alive[wi];
        }
        if has_d4 && gap4 <= 3 {
            let b0 = state.d4_scratch.b0[wi];
            let b1 = state.d4_scratch.b1[wi];
            let b2 = state.d4_scratch.b2[wi];
            let elig = match gap4 {
                0 => b2,
                1 => b2 | (b1 & b0),
                2 => b2 | b1,
                _ => b2 | b1 | b0,
            };
            w &= elig;
        }
        let base = wi << 6;
        while w != 0 {
            let b = w.trailing_zeros() as usize;
            w &= w - 1;
            let q = base + b;
            if q >= code.n {
                break;
            }
            if ksc.rcef_live_buf.len() >= MAX_COLS {
                state.w35_kernel = Some(ksc);
                return false;
            }
            ksc.rcef_live_buf.push(q as u32);
        }
    }
    let live_len = ksc.rcef_live_buf.len();
    if live_len == 0 {
        state.w35_kernel = Some(ksc);
        if state.sw > 0 {
            if use_u_alive || (has_d4 && state.d4_prefix_dep) {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            return true;
        }
        return false;
    }

    if ksc.rcef_row_map.len() < code.m {
        ksc.rcef_row_map.resize(code.m, u16::MAX);
    }
    let mut orig_rows = [0usize; MAX_M];
    let mut active_rows = 0usize;

    for (wi, &word0) in state.syndrome.iter().enumerate() {
        let mut w = word0;
        let base = wi << 6;
        while w != 0 {
            let b = w.trailing_zeros() as usize;
            w &= w - 1;
            let r = base + b;
            if r >= code.m {
                break;
            }
            if active_rows >= MAX_M {
                for &or in &orig_rows[..active_rows] {
                    ksc.rcef_row_map[or] = u16::MAX;
                }
                state.w35_kernel = Some(ksc);
                return false;
            }
            ksc.rcef_row_map[r] = active_rows as u16;
            orig_rows[active_rows] = r;
            active_rows += 1;
        }
    }

    for i in 0..live_len {
        let q = ksc.rcef_live_buf[i] as usize;
        for &r32 in code.vc(q) {
            let r = r32 as usize;
            if ksc.rcef_row_map[r] == u16::MAX {
                if active_rows >= MAX_M {
                    for &or in &orig_rows[..active_rows] {
                        ksc.rcef_row_map[or] = u16::MAX;
                    }
                    state.w35_kernel = Some(ksc);
                    return false;
                }
                ksc.rcef_row_map[r] = active_rows as u16;
                orig_rows[active_rows] = r;
                active_rows += 1;
            }
        }
    }

    let complete_logical = code.g > 0
        && code.dual_k > 0
        && code.dual_k <= MAX_K
        && ((code.dual_k <= 64 && code.dual_col_u64.len() == code.n)
            || (code.dual_k > 64 && code.dual_col_words.len() == code.n * code.dual_k_words));
    let logical_rows = if complete_logical { code.dual_k } else { 0 };
    let mw = (active_rows + 63) / 64;
    let kw = (logical_rows + 63) / 64;
    if mw + kw == 0 {
        for &or in &orig_rows[..active_rows] {
            ksc.rcef_row_map[or] = u16::MAX;
        }
        state.w35_kernel = Some(ksc);
        return false;
    }

    let need_h = live_len * mw;
    if ksc.rcef_h_buf.len() < need_h {
        ksc.rcef_h_buf.resize(need_h, 0);
    }
    ksc.rcef_h_buf[..need_h].fill(0);
    if complete_logical {
        if ksc.rcef_l_buf.len() < live_len {
            ksc.rcef_l_buf.resize(live_len, [0u64; 4]);
        }
        ksc.rcef_l_buf[..live_len].fill([0u64; 4]);
    }

    let mut dense_ids = [0u32; MAX_COLS];
    for ci in 0..live_len {
        dense_ids[ci] = ci as u32;
        let q = ksc.rcef_live_buf[ci] as usize;
        if mw > 0 {
            let col = &mut ksc.rcef_h_buf[ci * mw..(ci + 1) * mw];
            for &r32 in code.vc(q) {
                let ar = ksc.rcef_row_map[r32 as usize] as usize;
                col[ar >> 6] |= 1u64 << (ar & 63);
            }
        }
        if complete_logical {
            if code.dual_k <= 64 {
                ksc.rcef_l_buf[ci][0] = code.dual_col_u64[q];
            } else {
                let base = q * code.dual_k_words;
                for wi in 0..kw {
                    ksc.rcef_l_buf[ci][wi] = code.dual_col_words[base + wi];
                }
            }
        }
    }

    let mut syn_packed = [0u64; 32];
    for ar in 0..active_rows {
        if state.unsatisfied(orig_rows[ar]) {
            syn_packed[ar >> 6] |= 1u64 << (ar & 63);
        }
    }

    let mut offset = [0u64; 4];
    if complete_logical {
        if code.dual_k <= 64 {
            let mut acc = 0u64;
            for &s in &state.selected_list {
                acc ^= code.dual_col_u64[s as usize];
            }
            offset[0] = acc;
        } else {
            for &s in &state.selected_list {
                let base = (s as usize) * code.dual_k_words;
                for wi in 0..kw {
                    offset[wi] ^= code.dual_col_words[base + wi];
                }
            }
        }
    }

    for &or in &orig_rows[..active_rows] {
        ksc.rcef_row_map[or] = u16::MAX;
    }

    let scratch = ksc.rcef.get_or_insert_with(|| {
        LazyTriRcefScratch::new(
            active_rows.max(64).min(MAX_M),
            logical_rows.max(64).min(MAX_K),
            allow_avx2,
        )
        .expect("valid RCEF scratch dims")
    });
    let pruned = match scratch.reconfigure(active_rows, logical_rows) {
        Ok(()) => {
            let packed = PackedColumns {
                sites: live_len,
                h: &ksc.rcef_h_buf[..need_h],
                h_stride: mw,
                l: if complete_logical {
                    &ksc.rcef_l_buf[..live_len]
                } else {
                    &[]
                },
            };
            scratch
                .eval_tau0_full_live_ref(
                    packed,
                    &dense_ids[..live_len],
                    &syn_packed[..mw],
                    offset,
                    complete_logical,
                )
                .unwrap_or(false)
        }
        Err(_) => false,
    };
    state.w35_kernel = Some(ksc);
    if pruned {
        if use_u_alive || (has_d4 && state.d4_prefix_dep) {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        if complete_logical {
            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
        }
    }
    pruned
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum W35SbAction {
    Keep,
    Restart,
    Prune,
}

/// Outlined Wave-35 Top-Ply Strong Branching (`--w35-strong-branch`, plies `1..=6`,
/// `minavail >= 3` and `budget >= 12`), with worker-local rollback:
/// - Exact parent rollback on EVERY exit (`ids[..saved_unsat]`, exact `head`/`tail`/`next` via
///   `restore_unsat_degree_buckets`, `load_ge1`/`load_ge2`/`load_dirty`, `used_bitboard_d2`,
///   `completion_total`/`denom`, `d4_valid`, `probe_d2_mode`, `s12_exact_wt`) so child scratch
///   NEVER leaks into downstream `S76` (`s14.rs:8163`).
/// - Explicit protected-pivot precedence (`A1b` orbital depth, `wt == 1 && a8_root_active` `c_0`
///   pin, `a8_protect`, `w28_r2a_has_opts`) and separate global `minavail`.
/// - Unconditional `parent ∧ x[q] = 1` probes only (NO sibling-zero assumptions -> `111`-safe),
///   preserving `sw == 0 && bad == 0` potential witness leaves and bumping `prefix_dep_events`/
///   `hom_dep_events` when coset kills (`bad > 0`) contribute.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn try_w35_strong_branch(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    best: &mut usize,
    orig_minavail: usize,
    escalation_tier: u8,
    isa_level: IsaLevel,
    a8_protect: bool,
) -> W35SbAction {
    use crate::protocols::w35_kernel_sb::{
        CandidateCheck, ProbeOutcome, SbGate, SbSelection, SbTier, StrongBranchScratch,
        TraceHistory, TracePivotTracker,
    };

    const MAX_CANDS: usize = 6;
    const MAX_OPTS: usize = 12;

    if orig_minavail < 3 || orig_minavail > MAX_OPTS {
        return W35SbAction::Keep;
    }
    if (state.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
        || (wt == 1 && state.a8_root_active)
        || state.w28_r2a_has_opts
    {
        return W35SbAction::Keep;
    }

    let mut cand_ids = [0usize; MAX_CANDS];
    let mut cand_lens = [0usize; MAX_CANDS];
    let mut cand_opts = [[0usize; MAX_OPTS]; MAX_CANDS];
    let mut num_cands = 0usize;

    let collect_row = |row: usize,
                       cand_ids: &mut [usize; MAX_CANDS],
                       cand_lens: &mut [usize; MAX_CANDS],
                       cand_opts: &mut [[usize; MAX_OPTS]; MAX_CANDS],
                       num_cands: &mut usize| {
        if *num_cands >= MAX_CANDS {
            return;
        }
        let mut olen = 0usize;
        for &q32 in code.hr(row) {
            let q = q32 as usize;
            if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                if olen >= orig_minavail {
                    return;
                }
                cand_opts[*num_cands][olen] = q;
                olen += 1;
            }
        }
        if olen == orig_minavail {
            cand_ids[*num_cands] = row;
            cand_lens[*num_cands] = olen;
            *num_cands += 1;
        }
    };

    // Always place W6's chosen `*best` check first (candidate #0) and ONLY compare against
    // same-width (`d == orig_minavail`) unsatisfied checks scanned directly from `state.syndrome`.
    let orig_best = *best;
    if orig_best < code.m && state.unsatisfied(orig_best) {
        collect_row(
            orig_best,
            &mut cand_ids,
            &mut cand_lens,
            &mut cand_opts,
            &mut num_cands,
        );
    }
    let mut scan_row = |row: usize| -> bool {
        if row == orig_best || row >= code.m || num_cands >= MAX_CANDS {
            return num_cands >= MAX_CANDS;
        }
        let deg = if code.single_word_checks {
            state.avail_word(code, row).count_ones() as usize
        } else {
            let ws = code.avail_off[row] as usize;
            let we = code.avail_off[row + 1] as usize;
            let mut d = 0usize;
            for w in ws..we {
                d += state.available[w].count_ones() as usize;
            }
            d
        };
        if deg == orig_minavail {
            collect_row(
                row,
                &mut cand_ids,
                &mut cand_lens,
                &mut cand_opts,
                &mut num_cands,
            );
        }
        num_cands >= MAX_CANDS
    };
    if code.m_words <= 64 {
        let mut ne = state.syn_nonempty;
        'scan_ne: while ne != 0 {
            let wi = ne.trailing_zeros() as usize;
            ne &= ne - 1;
            let mut mask = state.syndrome[wi];
            let base = wi << 6;
            while mask != 0 {
                let r = base + (mask.trailing_zeros() as usize);
                mask &= mask - 1;
                if scan_row(r) {
                    break 'scan_ne;
                }
            }
        }
    } else if code.m_words <= 512 {
        let mut hi_mask = state.syn_ne_wide_hi;
        'scan_ne_w: while hi_mask != 0 {
            let hi = hi_mask.trailing_zeros() as usize;
            hi_mask &= hi_mask - 1;
            let mut lo = state.syn_ne_wide[hi];
            let w_base = hi << 6;
            while lo != 0 {
                let wi = w_base + (lo.trailing_zeros() as usize);
                lo &= lo - 1;
                let mut mask = state.syndrome[wi];
                let base = wi << 6;
                while mask != 0 {
                    let r = base + (mask.trailing_zeros() as usize);
                    mask &= mask - 1;
                    if scan_row(r) {
                        break 'scan_ne_w;
                    }
                }
            }
        }
    } else {
        'scan_all: for wi in 0..code.m_words {
            let mut mask = state.syndrome[wi];
            let base = wi << 6;
            while mask != 0 {
                let r = base + (mask.trailing_zeros() as usize);
                mask &= mask - 1;
                if scan_row(r) {
                    break 'scan_all;
                }
            }
        }
    }
    if num_cands == 0 {
        return W35SbAction::Keep;
    }

    let mut cands_buf: [CandidateCheck<'_>; MAX_CANDS] =
        [CandidateCheck { id: 0, options: &[] }; MAX_CANDS];
    for i in 0..num_cands {
        cands_buf[i] = CandidateCheck {
            id: cand_ids[i],
            options: &cand_opts[i][..cand_lens[i]],
        };
    }

    let mut ksc = state.w35_kernel.take().unwrap_or_default();
    let sb = ksc
        .sb
        .get_or_insert_with(|| StrongBranchScratch::new(code.n, MAX_OPTS, MAX_CANDS));
    let trace = ksc
        .sb_trace
        .get_or_insert_with(|| TracePivotTracker::new(code.m, 0));

    let use_coset = config.use_coset_pruning && code.g > 0;
    let rem_b = budget.saturating_sub(1);
    let tier = if escalation_tier >= 2 {
        SbTier::Two
    } else {
        SbTier::One
    };
    let parent_d2_gap: i32 = if state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0
    {
        (2 * (budget as i64) - state.completion_total).clamp(0, 256) as i32
    } else {
        (2 * (budget as i64)).clamp(0, 256) as i32
    };
    let parent_slack: i32 = parent_d2_gap * 2 + (orig_minavail.min(12) as i32);
    let gate = SbGate {
        enabled: true,
        tier,
        wt,
        budget: budget as i32,
        parent_slack,
        tier_two_s12_d4: false,
    };

    // Snapshot complete parent scratch before any trial probe (`ids`, `load_ge1`/`load_ge2`, scalars).
    let saved_unsat = state.unsat_count;
    let saved_minavail = state.minavail;
    let saved_best_check = state.best_check;
    let saved_comp_total = state.completion_total;
    let saved_comp_denom = state.completion_denom;
    let saved_used_bitboard_d2 = state.used_bitboard_d2;
    let saved_d4_valid = state.d4_valid;
    let saved_probe_d2_mode = state.probe_d2_mode;
    let saved_s12_exact_wt = state.s12_exact_wt;
    let saved_load_dirty = state.load_dirty;
    let nw = code.n_words;

    let mut saved_ids_stack = [0u32; 64];
    let saved_ids_heap: Vec<u32> = if saved_unsat <= 64 {
        saved_ids_stack[..saved_unsat].copy_from_slice(&state.ids[..saved_unsat]);
        Vec::new()
    } else {
        state.ids[..saved_unsat].to_vec()
    };
    let mut saved_ge1_stack = [0u64; 64];
    let mut saved_ge2_stack = [0u64; 64];
    let (saved_ge1_heap, saved_ge2_heap): (Vec<u64>, Vec<u64>) = if saved_used_bitboard_d2 {
        if nw <= 64 {
            saved_ge1_stack[..nw].copy_from_slice(&state.load_ge1[..nw]);
            saved_ge2_stack[..nw].copy_from_slice(&state.load_ge2[..nw]);
            (Vec::new(), Vec::new())
        } else {
            (state.load_ge1[..nw].to_vec(), state.load_ge2[..nw].to_vec())
        }
    } else {
        (Vec::new(), Vec::new())
    };
    // `Avx2`/`Avx512` run `prepare_node` with `DENSE_W = 40|48` (`track_dirty = false`), leaving
    // `used_bits`/`load_ge1`/`load_ge2` nonzero while `used_dirty`/`load_dirty` remain `[0, 0]`.
    // Because `probe_dual_prune_fast_inline::<false>` runs `DENSE_W = 0` (`track_dirty = true`) on
    // `dw == 40|48`, clear them up front so every ISA starts trial #0 from identical zero scratch!
    if matches!(code.dense_w, 40 | 48) {
        state.used_bits[..nw].fill(0);
        state.used_dirty = crate::state::DirtyMask::ZERO;
        state.load_ge1[..nw].fill(0);
        state.load_ge2[..nw].fill(0);
        state.load_dirty = crate::state::DirtyMask::ZERO;
    }

    let mut forced_zeros = [0usize; 64];
    let mut forced_len = 0usize;
    let mut any_coset_kill = false;
    let action = {
        let sel = sb.select(
            gate,
            &cands_buf[..num_cands],
            TraceHistory::default(),
            trace,
            |q, _kind, _facts| {
                if ((state.free_mask[q >> 6] >> (q & 63)) & 1) == 0 {
                    return ProbeOutcome::Impossible;
                }
                let blk_m = state.trail_mark();
                let sel_m = state.select_mark();
                let p_exact_wt = state.s12_exact_wt;
                let p_prefix_dep = state.prefix_dep_events;
                let p_coset_ev = state.w33_coset_events;
                let p_dag_snap: Option<(usize, Option<u16>)> = state
                    .w33_dagnogood
                    .as_ref()
                    .map(|ng| ng.snapshot_stab_log());
                state.block_site(code, q);
                state.flip_add(code, q, use_coset);

                let outcome = if state.bad > 0 {
                    any_coset_kill = true;
                    ProbeOutcome::Impossible
                } else if state.sw == 0 {
                    // Zero residual syndrome with `bad == 0` is a potential witness leaf -> NEVER Impossible!
                    ProbeOutcome::Open { child_slack: 0 }
                } else {
                    match probe_dual_prune_fast_inline::<false>(
                        code, config, state, rem_b, true, isa_level,
                    ) {
                        None => ProbeOutcome::Impossible,
                        Some((d2_gap, child_minavail, _)) => {
                            let child_slack_raw =
                                (d2_gap.clamp(0, 256) as i32) * 2 + (child_minavail.min(12) as i32);
                            let rel_slack =
                                (parent_slack - (parent_slack - child_slack_raw).clamp(-8, 24))
                                    .max(0);
                            ProbeOutcome::Open {
                                child_slack: rel_slack,
                            }
                        }
                    }
                };

                state.s1_unit_q.clear();
                state.s1_sat_q.clear();
                state.unselect_to(code, sel_m, use_coset);
                state.unblock_to(code, blk_m);
                state.s12_exact_wt = p_exact_wt;
                state.prefix_dep_events = p_prefix_dep;
                state.w33_coset_events = p_coset_ev;
                if let (Some(ng), Some(snap)) = (state.w33_dagnogood.as_mut(), p_dag_snap) {
                    ng.restore_stab_log(snap);
                }
                outcome
            },
        );
        if any_coset_kill && matches!(sel, SbSelection::Impossible | SbSelection::Forced(_)) {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            state.w33_coset_events = state.w33_coset_events.saturating_add(1);
        }
        match sel {
            SbSelection::Baseline => W35SbAction::Keep,
            SbSelection::Impossible => W35SbAction::Prune,
            SbSelection::Forced(facts) => {
                for (site, val) in facts.literals() {
                    if !val && forced_len < forced_zeros.len() {
                        forced_zeros[forced_len] = site;
                        forced_len += 1;
                    }
                }
                if forced_len > 0 {
                    W35SbAction::Restart
                } else {
                    W35SbAction::Keep
                }
            }
            SbSelection::Branch { check_id, visits } => {
                if !a8_protect || visits.len() < orig_minavail {
                    *best = check_id;
                }
                W35SbAction::Keep
            }
        }
    };

    // Unconditionally reconstruct exact parent `ids`, buckets, D2 loads, and scalars on EVERY exit!
    state.probe_d2_mode = saved_probe_d2_mode;
    state.s12_exact_wt = saved_s12_exact_wt;
    if saved_unsat <= 64 {
        state.ids[..saved_unsat].copy_from_slice(&saved_ids_stack[..saved_unsat]);
    } else {
        state.ids[..saved_unsat].copy_from_slice(&saved_ids_heap);
    }
    if code.single_word_checks {
        restore_unsat_degree_buckets::<true>(code, state, saved_unsat);
    } else {
        restore_unsat_degree_buckets::<false>(code, state, saved_unsat);
    }
    state.unsat_count = saved_unsat;
    state.minavail = saved_minavail;
    state.best_check = if *best != orig_best {
        *best
    } else {
        saved_best_check
    };
    state.completion_total = saved_comp_total;
    state.completion_denom = saved_comp_denom;
    state.d4_valid = saved_d4_valid;
    state.used_bitboard_d2 = saved_used_bitboard_d2;
    if saved_used_bitboard_d2 {
        if nw <= 64 {
            state.load_ge1[..nw].copy_from_slice(&saved_ge1_stack[..nw]);
            state.load_ge2[..nw].copy_from_slice(&saved_ge2_stack[..nw]);
        } else {
            state.load_ge1[..nw].copy_from_slice(&saved_ge1_heap);
            state.load_ge2[..nw].copy_from_slice(&saved_ge2_heap);
        }
        if code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS {
            if code.dense_w == 0 || !code.single_word_checks {
                state.load_dirty.union_assign(&saved_load_dirty);
            } else if matches!(code.dense_w, 40 | 48) {
                for w in 0..nw {
                    SearchState::mark_dirty(&mut state.load_dirty, w);
                }
            }
        }
    }

    state.w35_kernel = Some(ksc);

    {
        let wb = state
            .stats
            .w35_bounds
            .get_or_insert_with(crate::state::W35BridgeStats::default);
        wb.sb_calls = wb.sb_calls.saturating_add(1);
    }
    match action {
        W35SbAction::Prune => {
            if any_coset_kill {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                state.hom_dep_events = state.hom_dep_events.saturating_add(1);
            }
            if let Some(ref mut wb) = state.stats.w35_bounds {
                wb.sb_prunes = wb.sb_prunes.saturating_add(1);
            }
        }
        W35SbAction::Restart => {
            let mut blocked_any = false;
            for &site in &forced_zeros[..forced_len] {
                if ((state.free_mask[site >> 6] >> (site & 63)) & 1) != 0 {
                    state.block_site(code, site);
                    blocked_any = true;
                }
            }
            if blocked_any {
                if any_coset_kill {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                }
                if let Some(ref mut wb) = state.stats.w35_bounds {
                    wb.sb_forced = wb.sb_forced.saturating_add(forced_len as u64);
                }
                state.prep_restart = true;
                return W35SbAction::Restart;
            }
            return W35SbAction::Keep;
        }
        W35SbAction::Keep => {}
    }
    action
}

enum W35SibFwdAction {
    Keep,
    Prune,
    Restart,
    Order { sites: [u32; 16], len: usize },
}

/// Worker-local cover reduction and cross-sibling `dead_glob`
/// permanent zero-promotion + fixed-point implied-dead cascade + dependency-first sibling ordering.
///
/// Soundness invariants:
/// - Every `v in C` is probed unconditionally under `free_mask & !dead_glob` (NO sibling-zero
///   assumptions!) so any proved contradiction is unconditionally parent-valid (`x_v = 0`).
/// - `forced_ones(u)` records STRICTLY `1`-forced sites (`&state.selected_list[sel_m + 1..]`),
///   NEVER `block_trail` (`0`-forced sites!).
/// - `state.sw == 0 && state.bad == 0` is ALWAYS treated as `survived` (potential witness leaf).
/// - Any coset kill (`state.bad > 0`) bumps `state.prefix_dep_events` + `state.hom_dep_events`.
/// - Permanent `state.block_site(code, v)` writes BEFORE `post_blk_mark` so `QDFRNT02` & stolen
///   tasks persist all `dead_glob` bans natively with zero transient state.
#[inline(never)]
fn try_w35_sibling_fwd(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    best: usize,
    isa_level: IsaLevel,
) -> W35SibFwdAction {
    const MAX_SIB: usize = 10;
    const MAX_FORCED_ONES: usize = 32;

    let mut cands = [0usize; MAX_SIB];
    let mut n_cands = 0usize;
    for &q_u32 in code.hr(best) {
        let q = q_u32 as usize;
        if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
            if n_cands >= MAX_SIB {
                return W35SibFwdAction::Keep;
            }
            cands[n_cands] = q;
            n_cands += 1;
        }
    }
    if n_cands < 3 {
        return W35SibFwdAction::Keep;
    }

    let use_coset = config.use_coset_pruning && code.g > 0;
    let saved_unsat = state.unsat_count;
    let saved_minavail = state.minavail;
    let saved_best_check = state.best_check;
    let saved_comp_total = state.completion_total;
    let saved_d4_valid = state.d4_valid;

    let mut dead = [false; MAX_SIB];
    let mut d2_gap = [0i64; MAX_SIB];
    let mut forced_ones = [[0u32; MAX_FORCED_ONES]; MAX_SIB];
    let mut forced_lens = [0usize; MAX_SIB];
    let mut killed_by_coset = false;
    let mut blocked_any = false;

    for idx in 0..n_cands {
        let v = cands[idx];
        if ((state.free_mask[v >> 6] >> (v & 63)) & 1) == 0 {
            dead[idx] = true;
            continue;
        }
        let blk_m = state.trail_mark();
        let sel_m = state.selected_list.len();
        state.block_site(code, v);
        state.flip_add(code, v, use_coset);

        let mut cur_rem_b = budget.saturating_sub(1);
        let mut survived = true;
        let mut gap_v = 0i64;

        if state.bad > 0 {
            survived = false;
            killed_by_coset = true;
        } else if state.sw == 0 {
            // Potential witness leaf (`#210` Guard #4): NEVER prune or block!
            survived = true;
            gap_v = 0;
        } else {
            let mut steps = 0usize;
            while state.sw > 0 && steps < 16 {
                let mut found_unit: Option<usize> = None;
                let mut contradiction = false;
                for wi in 0..code.m_words {
                    let mut mask = state.syndrome[wi];
                    let base_row = wi << 6;
                    while mask != 0 {
                        let r = base_row + (mask.trailing_zeros() as usize);
                        mask &= mask - 1;
                        if r >= code.m {
                            break;
                        }
                        let mut cnt = 0usize;
                        let mut lone = 0usize;
                        for &q_u32 in code.hr(r) {
                            let q = q_u32 as usize;
                            if ((state.free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                                cnt += 1;
                                lone = q;
                                if cnt > 1 {
                                    break;
                                }
                            }
                        }
                        if cnt == 0 {
                            contradiction = true;
                            break;
                        }
                        if cnt == 1 && found_unit.is_none() {
                            found_unit = Some(lone);
                        }
                    }
                    if contradiction {
                        break;
                    }
                }
                if contradiction {
                    survived = false;
                    break;
                }
                let Some(w) = found_unit else {
                    break;
                };
                if cur_rem_b == 0 {
                    survived = false;
                    break;
                }
                state.block_site(code, w);
                state.flip_add(code, w, use_coset);
                cur_rem_b -= 1;
                steps += 1;
                if state.bad > 0 {
                    survived = false;
                    killed_by_coset = true;
                    break;
                }
                if state.sw == 0 {
                    // Potential witness leaf (`#210` Guard #4)!
                    survived = true;
                    gap_v = 0;
                    break;
                }
            }

            if survived && state.sw > 0 {
                if cur_rem_b == 0 {
                    survived = false;
                } else {
                    match probe_dual_prune_fast_inline::<false>(
                        code, config, state, cur_rem_b, true, isa_level,
                    ) {
                        None => survived = false,
                        Some((g, _, _)) => gap_v = g,
                    }
                }
            }
        }

        if survived {
            // `#210` Guard #4: record STRICTLY `1`-forced sites (`selected_list[sel_m + 1..]`),
            // NEVER `block_trail` (`0`-forced sites)!
            let mut flen = 0usize;
            for &s in &state.selected_list[sel_m + 1..] {
                if flen < MAX_FORCED_ONES {
                    forced_ones[idx][flen] = s;
                    flen += 1;
                }
            }
            forced_lens[idx] = flen;
            d2_gap[idx] = gap_v;
        }

        // Exact reverse rollback to parent state.
        while state.selected_list.len() > sel_m {
            let s = *state.selected_list.last().unwrap() as usize;
            state.flip_remove(code, s, use_coset);
        }
        state.unblock_to(code, blk_m);

        if !survived {
            dead[idx] = true;
            if ((state.free_mask[v >> 6] >> (v & 63)) & 1) != 0 {
                state.block_site(code, v);
                blocked_any = true;
            }
        }
    }

    // Restore parent scalar scratch fields and invalidate `used_bitboard_d2`.
    state.unsat_count = saved_unsat;
    state.minavail = saved_minavail;
    state.best_check = saved_best_check;
    state.completion_total = saved_comp_total;
    state.d4_valid = saved_d4_valid;
    state.used_bitboard_d2 = false;

    // Fixed-point implied-dead cascade: if any surviving `u` has a
    // `1`-forced site `w` now blocked in `free_mask` (`dead_glob`), `u` is unconditionally dead!
    loop {
        let mut changed = false;
        for idx in 0..n_cands {
            if dead[idx] {
                continue;
            }
            let mut implied_dead = false;
            for k in 0..forced_lens[idx] {
                let w = forced_ones[idx][k] as usize;
                if ((state.free_mask[w >> 6] >> (w & 63)) & 1) == 0 {
                    implied_dead = true;
                    break;
                }
            }
            if implied_dead {
                dead[idx] = true;
                let u = cands[idx];
                if ((state.free_mask[u >> 6] >> (u & 63)) & 1) != 0 {
                    state.block_site(code, u);
                    blocked_any = true;
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    if killed_by_coset {
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
    }

    let mut surv_idxs = [0usize; MAX_SIB];
    let mut surv_cnt = 0usize;
    for idx in 0..n_cands {
        if !dead[idx] {
            surv_idxs[surv_cnt] = idx;
            surv_cnt += 1;
        }
    }
    let kill_cnt = n_cands - surv_cnt;
    {
        let wb = state
            .stats
            .w35_bounds
            .get_or_insert_with(crate::state::W35BridgeStats::default);
        wb.sibfwd_calls = wb.sibfwd_calls.saturating_add(1);
        wb.sibfwd_kills = wb.sibfwd_kills.saturating_add(kill_cnt as u64);
    }

    if surv_cnt == 0 {
        return W35SibFwdAction::Prune;
    }
    if surv_cnt == 1 && blocked_any {
        if let Some(ref mut wb) = state.stats.w35_bounds {
            wb.sibfwd_restarts = wb.sibfwd_restarts.saturating_add(1);
        }
        state.prep_restart = true;
        return W35SibFwdAction::Restart;
    }

    // Dependency-first ordering: `(Reverse(dep_cnt[v]), d2_gap[v], v)`.
    let mut dep_cnt = [0usize; MAX_SIB];
    for &i in &surv_idxs[..surv_cnt] {
        let v_u32 = cands[i] as u32;
        let mut d = 0usize;
        for &u in &surv_idxs[..surv_cnt] {
            if u == i {
                continue;
            }
            if forced_ones[u][..forced_lens[u]].contains(&v_u32) {
                d += 1;
            }
        }
        dep_cnt[i] = d;
    }
    let slice = &mut surv_idxs[..surv_cnt];
    slice.sort_unstable_by_key(|&i| (std::cmp::Reverse(dep_cnt[i]), d2_gap[i], cands[i]));
    let mut sites = [0u32; 16];
    for (pos, &i) in slice.iter().enumerate() {
        sites[pos] = cands[i] as u32;
    }
    W35SibFwdAction::Order {
        sites,
        len: surv_cnt,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum W35ForcedOnesOutcome {
    None,
    Restart,
    Prune(PruneReason),
    Witness,
}

/// Wave-11 `G7` (`#242` Guard #1): apply certified `rc_forced` (`x_j = 1`) sites from Stage-2
/// `BoxDual` directly onto the DFS trail and restart `'prep_loop`.
///
/// Mandatory `#242` Guard #1 invariants:
/// - (a) ALWAYS calls `state.block_site(code, q)` STRICTLY BEFORE `state.flip_add(code, q, use_coset)`
///   with `use_coset = config.use_coset_pruning && code.g > 0`.
/// - (b) Explicitly handles `state.sw == 0` right after applying forced sites (storing verified
///   nontrivial witness or pruning trivial stabilizer before any `'prep_loop` restart).
/// - (c) Zero-alloc `mem::take` + guaranteed clear-and-restore of `state.w35_forced_ones_buf`
///   (no fixed-size truncation), bumping `prefix_dep_events` on `pdep` and BOTH `hom_dep_events` +
///   `prefix_dep_events` on `hom || state.bad > 0`.
#[inline(never)]
fn apply_w35_forced_ones_restart(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    limit: usize,
    wt: &mut usize,
    budget: &mut usize,
) -> W35ForcedOnesOutcome {
    let mut buf = std::mem::take(&mut state.w35_forced_ones_buf);
    let hom = state.w35_forced_ones_hom;
    let pdep = state.w35_forced_ones_pdep;
    state.w35_forced_ones_hom = false;
    state.w35_forced_ones_pdep = false;

    let outcome = {
        let use_coset = config.use_coset_pruning && code.g > 0;
        let mut applied_any = false;
        let mut early: Option<W35ForcedOnesOutcome> = None;

        for &q_u32 in &buf {
            let q = q_u32 as usize;
            if q >= code.n {
                continue;
            }
            if state.selected.get(q) {
                continue;
            }
            if ((state.free_mask[q >> 6] >> (q & 63)) & 1) == 0 {
                // Forced `x_q = 1` on an already-blocked site -> contradiction!
                if hom {
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                } else if pdep {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
                early = Some(W35ForcedOnesOutcome::Prune(PruneReason::Fractional));
                break;
            }
            if *budget == 0 {
                if hom {
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                } else if pdep {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
                early = Some(W35ForcedOnesOutcome::Prune(PruneReason::Fractional));
                break;
            }
            // `#242` Guard #1a: ALWAYS `block_site` STRICTLY BEFORE `flip_add`!
            state.block_site(code, q);
            state.flip_add(code, q, use_coset);
            *wt += 1;
            *budget -= 1;
            applied_any = true;
            if state.bad > 0 {
                state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                early = Some(W35ForcedOnesOutcome::Prune(PruneReason::Coset));
                break;
            }
        }

        if let Some(res) = early {
            res
        } else if !applied_any {
            W35ForcedOnesOutcome::None
        } else {
            if hom {
                state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            } else if pdep {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            {
                let wb = state
                    .stats
                    .w35_bounds
                    .get_or_insert_with(crate::state::W35BridgeStats::default);
                wb.box_dual_forced_restarts = wb.box_dual_forced_restarts.saturating_add(1);
            }
            // `#242` Guard #1b: explicit `sw == 0` leaf verification BEFORE `continue 'prep_loop`!
            if state.sw == 0 {
                if !state.selected_list.is_empty()
                    && state.selected_list.len() <= limit
                    && code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                    && code.stab_basis.is_nontrivial_words(state.selected.words())
                {
                    debug_assert!(code.in_kernel_words(state.selected.words()));
                    store_selected_witness(state);
                    W35ForcedOnesOutcome::Witness
                } else {
                    W35ForcedOnesOutcome::Prune(PruneReason::Coset)
                }
            } else if *budget == 0 {
                W35ForcedOnesOutcome::Prune(PruneReason::Fractional)
            } else {
                state.prep_restart = true;
                W35ForcedOnesOutcome::Restart
            }
        }
    };

    buf.clear();
    state.w35_forced_ones_buf = buf;
    outcome
}

/// Wave-12B (`W35SURV1`): cold outlined `PostS18` survivor reservoir hook (`#[inline(never)]`).
/// Only entered when `--dump-s18-survivors` is explicitly active (`None` => 0 overhead in search).
#[inline(never)]
fn observe_s18_survivor(code: &CsrCode, state: &mut SearchState, wt: usize, budget: usize) {
    if state.sw < 2 {
        return;
    }
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    let raw_d4_tot: Option<i64> = if state.d4_valid {
        Some(state.d4_scratch.total)
    } else if state.used_bitboard_d2 && state.completion_denom == 2 && state.completion_total >= 0 {
        Some(2i64.saturating_mul(state.completion_total))
    } else {
        None
    };
    if let Some(tot4) = raw_d4_tot {
        let g = 4i64.saturating_mul(eff_b as i64).saturating_sub(tot4);
        if g > 24 {
            return;
        }
    }
    let d4_total = raw_d4_tot.map_or(0, |t| t.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
    let nw = code.n.div_ceil(64);
    let mw = code.m.div_ceil(64);
    let mut live_words = vec![0u64; nw];
    if state.u_alive_valid {
        for w in 0..nw {
            live_words[w] = state.free_mask[w] & state.u_alive[w];
        }
    } else {
        live_words.copy_from_slice(&state.free_mask[..nw]);
    }
    let rem_bits = code.n & 63;
    if rem_bits != 0 && nw > 0 {
        live_words[nw - 1] &= (1u64 << rem_bits) - 1;
    }
    if let Some(ref mut res) = state.s18_survivor_reservoir {
        res.observe(
            wt,
            eff_b,
            d4_total,
            &state.selected_list,
            &live_words,
            &state.syndrome[..mw],
        );
    }
}

/// Wave W34+ clean-boundary per-subtree straggler escalation peel.
///
/// Transfers ownership of the exact un-prepared node `(selected_list, block_trail, root_effective_w)`
/// to a fresh `WorkTask` at `escalation_tier + 1` with strict atomic refcount ordering and
/// `was_split = true` on all ancestor frames so nogood caches (`A4`/`w31_nogood`/`w33_dagnogood`)
/// and post-child sibling tail pruners (`S24`/`w28_replay`/`w29_inh`) stay 100% sound.
#[cold]
#[inline(never)]
fn try_peel_straggler_subtree<P: SearchProtocol>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    wt: usize,
    budget: usize,
) -> bool {
    if ctx.straggler_node_threshold == 0
        || ctx.escalation_tier >= ctx.straggler_max_tier
        || budget < ctx.straggler_min_budget
        || state.stop_after_prepare
        || ctx.global_stop.load(Ordering::Relaxed)
    {
        return false;
    }
    if !P::ENABLE_W6 && P::HOOK_ON_SIBLING_ADVANCE {
        return false;
    }
    if ctx.config.w6.w29_lp_price_needed(ctx.code) {
        return false;
    }
    // Preserve `A1b` shallow orbital-branching invariant (mirrors `try_split_shallowest`).
    let defer_steal_shallow = if ctx.config.w6.w25b_cpu {
        state.a1b_root_has_nontrivial_stab
    } else {
        state.defer_work_stealing
    };
    if P::ENABLE_W6 && defer_steal_shallow && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH {
        return false;
    }
    let (Some(injector), Some(spawned), Some(active)) =
        (ctx.injector, ctx.spawned_counter, ctx.active_tasks)
    else {
        return false;
    };

    let next_tier = (ctx.escalation_tier + 1).min(ctx.straggler_max_tier);
    let fid = state.current_frontier_id;
    let default_budget = root_effective_w.min(ctx.code.n).saturating_sub(wt);
    let frame_budget = if budget != default_budget {
        Some(budget)
    } else {
        None
    };
    let task = WorkTask {
        selected: state.selected_list.clone(),
        blocked: state.block_trail.clone(),
        pending_options: None,
        sibling_scan_start: 0,
        root_effective_w,
        frame_budget,
        frontier_id: fid,
        lp_price_ckpt: None,
        escalation_tier: next_tier,
    };

    // CRITICAL ATOMIC ORDER: reserve frontier & active/spawned counters BEFORE `injector.push`!
    if fid != u32::MAX {
        if let Some(roots) = ctx.frontier_roots {
            roots[fid as usize].0.reserve_child();
        } else if let Some(inflight) = ctx.frontier_inflight {
            inflight[fid as usize].0.fetch_add(1, Ordering::AcqRel);
        }
        if let Some(ft) = ctx.frontier_tier {
            if let Some(slot) = ft.get(fid as usize) {
                slot.0.fetch_max(next_tier, Ordering::AcqRel);
            }
        }
    }
    spawned.fetch_add(1, Ordering::Release);
    active.fetch_add(1, Ordering::AcqRel);
    if let Some(budget) = ctx.node_budget {
        budget.remaining.fetch_add(1, Ordering::Relaxed);
    }
    injector.push(task);

    // Undo the entry `stats.nodes += 1` so the peeled node is counted exactly once by its receiver.
    state.stats.nodes = state.stats.nodes.saturating_sub(1);

    // Mark EVERY ancestor frame as split so no ancestor can claim `exhausted_clean`!
    for f in &mut state.frames {
        f.was_split = true;
    }
    if let Some(peels) = ctx.straggler_peels {
        peels.fetch_add(1, Ordering::Relaxed);
    }

    // Wake a parked worker if any (`Cond W7-HW-5` Dekker fence).
    std::sync::atomic::fence(Ordering::SeqCst);
    if ctx
        .parked_workers
        .map_or(true, |p| p.load(Ordering::Acquire) > 0)
    {
        if let Some((lock, cv)) = ctx.wake_pair {
            let _g = lock.lock().unwrap();
            cv.notify_one();
        }
    }

    // Reset task-local counter so remaining siblings only peel again if they themselves straggle.
    state.task_start_nodes = state.stats.nodes;
    state.task_escalated = false;
    true
}

/// Deterministic online Knuth tree-size probe on an already-constructed `CsrCode` + `SearchProtocol`.
/// Runs strictly read-only random root-to-leaf dives reusing `run_task_dispatched` with
/// `stop_after_prepare = true` (mirroring `expand_frontier_tasks` sibling/push/budget transitions).
pub(crate) fn knuth_probe_csr<P: SearchProtocol>(
    code: &CsrCode,
    config: &SolverConfig,
    protocol: &P,
    tier_cfg: &crate::tier_controller::TierConfig,
    probe_start: Instant,
) -> Result<crate::tier_controller::KnuthProbeReport, String> {
    let effective_w = if config.use_parity_cutoff && code.parity.even && (config.cutoff % 2 == 1) {
        config.cutoff.saturating_sub(1)
    } else {
        config.cutoff
    };
    if effective_w == 0
        || code.root_reps.is_empty()
        || crate::tier_controller::fast_tier0_bypass(code.n, effective_w)
    {
        return Ok(crate::tier_controller::KnuthProbeReport {
            fast_bypass: true,
            ..Default::default()
        });
    }

    let isa_level = resolve_isa_level(config.force_isa)?;
    let probe_secs = tier_cfg.probe_secs.clamp(0.0, 60.0).min(config.time_limit_secs);
    if probe_start.elapsed().as_secs_f64() >= probe_secs {
        return Ok(crate::tier_controller::KnuthProbeReport {
            probe_wall_s: probe_start.elapsed().as_secs_f64(),
            ..Default::default()
        });
    }
    let search_start = Instant::now();
    let max_dives = tier_cfg.probe_max_dives.clamp(8, 4096);
    let global_stop = AtomicBool::new(false);
    let mut probe_cfg = config.clone();
    probe_cfg.time_limit_secs = probe_secs;
    probe_cfg.node_cap = u64::MAX;
    probe_cfg.heartbeat_secs = 0;
    probe_cfg.checkpoint = None;
    probe_cfg.tier.straggler.enabled = false;

    let ctx = DfsContext {
        code,
        config: &probe_cfg,
        protocol,
        isa_level,
        start: probe_start,
        global_stop: &global_stop,
        node_budget: None,
        idle_workers: None,
        parked_workers: None,
        injector: None,
        spawned_counter: None,
        active_tasks: None,
        wake_pair: None,
        frontier_inflight: None,
        frontier_roots: None,
        completed_frontier_tasks: None,
        total_frontier_tasks: code.root_reps.len() as u64,
        next_heartbeat_sec: None,
        total_nodes_approx: None,
        escalation_tier: config.tier.resolved_tier.as_u8(),
        straggler_max_tier: 0,
        straggler_node_threshold: 0,
        straggler_min_budget: 0,
        frontier_tier: None,
        straggler_peels: None,
        frontier_ckpt_stop: None,
        drain_sink: None,
        w35_bounds_ctx: None,
        w35_qmitm_sector: None,
    };

    let use_coset = probe_cfg.use_coset_pruning && code.g > 0;
    let mut state = SearchState::new(code, effective_w.min(code.n));
    let num_roots = code.root_reps.len();

    // Deterministic SplitMix64 PRNG seeded strictly from immutable code dims + cutoff.
    let mut rng: u64 = (code.n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (code.m as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (effective_w as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (num_roots as u64);
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    let mut dive_estimates: Vec<f64> = Vec::with_capacity(max_dives.min(512));
    let mut early_witness_seen = false;
    let mut live_indices: Vec<usize> = Vec::with_capacity(64);

    for _dive in 0..max_dives {
        if probe_start.elapsed().as_secs_f64() >= probe_secs {
            break;
        }
        let root_idx = (next_u64() as usize) % num_roots;
        let root_v = code.root_reps[root_idx];
        state.reset(code);
        for site in code.anchor_site..=root_v {
            state.block_site(code, site);
        }
        let Some(root_w) = protocol.on_root_start(code, &mut state, root_idx, root_v, effective_w)
        else {
            dive_estimates.push(num_roots as f64);
            continue;
        };
        if root_w == 0 {
            dive_estimates.push(num_roots as f64);
            continue;
        }
        state.wdeg_min_depth = probe_cfg.w6.effective_wdeg_min_depth(
            code,
            root_w,
            state.a1b_root_has_nontrivial_stab,
        );
        state.flip_add(code, root_v, use_coset);
        if let Some(ref mut lp) = state.w29_lp_price {
            lp.clear();
        }

        let mut w_path = num_roots as f64;
        let mut dive_est = w_path;
        let mut cur_wt = 1usize;
        let mut cur_frame_budget: Option<usize> = None;
        let mut interrupted = false;

        for _ply in 0..effective_w.saturating_add(4) {
            if probe_start.elapsed().as_secs_f64() >= probe_secs {
                interrupted = true;
                break;
            }
            state.stop_after_prepare = true;
            run_task_dispatched(
                &ctx,
                &mut state,
                root_w,
                cur_wt,
                cur_frame_budget,
                None,
                u32::MAX,
            );
            state.stop_after_prepare = false;

            if state.found.take().is_some() {
                early_witness_seen = true;
                break;
            }
            if state.incomplete {
                interrupted = true;
                break;
            }
            if state.frames.is_empty() {
                break;
            }
            let f = state.frames[0];
            let opt_start = f.opt_start as usize;
            let opt_end = f.opt_end as usize;
            live_indices.clear();
            for i in opt_start..opt_end {
                if !state.option_arena[i].impossible {
                    live_indices.push(i);
                }
            }
            let b_k = live_indices.len();
            if b_k == 0 {
                break;
            }
            let pick = (next_u64() as usize) % b_k;
            let chosen_arena_idx = live_indices[pick];
            let opts_copy = state.option_arena[opt_start..=chosen_arena_idx].to_vec();
            let chosen_v = opts_copy.last().unwrap().site as usize;

            // Replay exact DFS sibling blocking + `on_sibling_advance` for prefix before `chosen_v`.
            for opt in &opts_copy[..opts_copy.len() - 1] {
                let v = opt.site as usize;
                state.block_site(code, v);
                if P::HOOK_ON_SIBLING_ADVANCE {
                    protocol.on_sibling_advance(code, &mut state, v, f.wt as usize, f.budget as usize);
                }
            }
            state.block_site(code, chosen_v);
            state.flip_add(code, chosen_v, use_coset);
            let next_wt = (f.wt as usize) + 1;
            let next_budget = (f.budget as usize).saturating_sub(1);
            let proceed = if P::HOOK_ON_PUSH_SITE {
                protocol.on_push_site(code, &mut state, chosen_v, next_wt, next_budget)
            } else {
                true
            };
            if !proceed {
                break;
            }
            w_path *= b_k as f64;
            dive_est += w_path;
            cur_wt = next_wt;
            cur_frame_budget = if (f.budget as usize) != root_w.saturating_sub(f.wt as usize) {
                Some(next_budget)
            } else {
                None
            };
            // Cap runaway single-dive estimates before f64 overflow.
            if dive_est > 1e30 {
                break;
            }
        }
        if !interrupted {
            dive_estimates.push(dive_est);
        }
    }

    let probe_wall_s = probe_start.elapsed().as_secs_f64().max(1e-6);
    let total_probe_nodes = state.stats.nodes;
    let us_per_node = if total_probe_nodes == 0 {
        0.0
    } else {
        ((search_start.elapsed().as_secs_f64() * 1e6) / total_probe_nodes as f64)
            .clamp(0.05, 50_000.0)
    };
    let estimated_nodes = crate::tier_controller::median_of_means(&dive_estimates);
    let estimated_cpu_h = (estimated_nodes * us_per_node * 1e-6) / 3600.0;

    Ok(crate::tier_controller::KnuthProbeReport {
        dives_completed: dive_estimates.len(),
        total_probe_nodes,
        probe_wall_s,
        us_per_node,
        estimated_nodes,
        estimated_cpu_h,
        fast_bypass: false,
        early_witness_seen,
    })
}

// The first frame of a replayed task already includes some excluded siblings in
// its restoration mark. Propagation must start where the donor began excluding them.
#[inline]
fn sibling_scan_start(frame: &DfsFrame, frame_idx: usize, replay_scan_start: Option<usize>) -> usize {
    if frame_idx == 0 {
        if let Some(mark) = replay_scan_start {
            return mark;
        }
    }
    frame.post_blk_mark as usize
}

#[cold]
#[inline(never)]
fn try_split_shallowest<P: SearchProtocol>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    replay_scan_start: Option<usize>,
) -> bool {
    // Legacy standalone `A1b` (`!P::ENABLE_W6 && P::HOOK_ON_SIBLING_ADVANCE`) disables stealing.
    // Under `W6Protocol` (`P::ENABLE_W6 == true`), `Cond A1b-Hybrid-6b` (`#262`/`#265`) skips ONLY
    // shallow frames `f.wt <= a1::MAX_ORBITAL_DEPTH` when `state.defer_work_stealing` is active!
    if !P::ENABLE_W6 && P::HOOK_ON_SIBLING_ADVANCE {
        return false;
    }
    let (Some(idle), Some(injector), Some(spawned), Some(active)) = (
        ctx.idle_workers,
        ctx.injector,
        ctx.spawned_counter,
        ctx.active_tasks,
    ) else {
        return false;
    };
    let idle_cnt = idle.load(Ordering::Relaxed);
    if idle_cnt == 0 || ctx.global_stop.load(Ordering::Relaxed) {
        return false;
    }

    // Choose the number of remaining sibling branches to offer to idle workers.
    let max_peels = super::w31_kernel_layout::adaptive_max_peels(
        ctx.config.w6.w31_soa_align,
        ctx.config.w6.w25_cpu,
        ctx.config.w6.w20_cpu_opt,
        ctx.config.threads,
        idle_cnt,
    );
    let mut peeled = 0usize;
    let fid = state.current_frontier_id;

    // Scan from shallowest active frame (index 0) downward!
    let num_frames = state.frames.len();
    // Wave 21 `W21-CPU-3` (`W21-CPU-NUMA96`, `#964`): micro-split floor `4` when saturated!
    let min_split_budget = if ctx.config.w6.w21_clean_cpu
        && active.load(Ordering::Relaxed) >= ctx.config.threads.max(1)
    {
        4usize
    } else {
        2usize
    };
    // `Cond W20-S85-MT` + Wave 25B `G11-2` + Wave 28/29 (`#607` Catch 1A, `#676`, `#905` §1):
    // cap split depth strictly below `state.wdeg_min_depth` ONLY when `wdeg` or stateful replay
    // is active (stateless cold `+ulp`/`+usb` split freely down to `W - min_split_budget`!).
    let max_split_wt = if ctx.config.w6.w20_s85_wdeg
        || ctx.config.w6.has_stateful_replay_depth(ctx.code)
    {
        let cap = (state.wdeg_min_depth as usize).saturating_sub(1);
        cap.min(root_effective_w.saturating_sub(min_split_budget))
    } else {
        root_effective_w.saturating_sub(min_split_budget)
    };
    let defer_steal_shallow = if ctx.config.w6.w25b_cpu {
        state.a1b_root_has_nontrivial_stab
    } else {
        state.defer_work_stealing
    };
    'frames: for fi in 0..num_frames {
        loop {
            if peeled >= max_peels {
                break 'frames;
            }
            let f = state.frames[fi];
            let f_wt = f.wt as usize;
            let f_opt_start = f.opt_start as usize;
            let f_opt_end = f.opt_end as usize;
            let f_next_opt = f.next_opt as usize;
            if P::ENABLE_W6
                && defer_steal_shallow
                && f_wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH
            {
                break;
            }
            if f_wt > max_split_wt {
                break 'frames;
            }
            let remaining = f_opt_end - f_next_opt;
            // Split if >= 2 unvisited options, OR >= 1 unvisited option while we're inside an active child!
            let can_split = remaining >= 2 || (remaining == 1 && f.child >= 0);
            if !can_split {
                break;
            }
            let mid = if remaining == 1 {
                f_next_opt
            } else {
                f_next_opt + remaining / 2
            };

            // Reconstruct exact (selected, blocked) right before option `mid` at frame `fi`!
            let child_selected = state.selected_list[..(f.post_sel_mark as usize)].to_vec();
            let mut child_blocked =
                Vec::with_capacity((f.post_blk_mark as usize) + (mid - f_opt_start));
            child_blocked.extend_from_slice(&state.block_trail[..(f.post_blk_mark as usize)]);
            for opt in &state.option_arena[f_opt_start..mid] {
                child_blocked.push(opt.site);
            }
            let stolen_opts = state.option_arena[mid..f_opt_end].to_vec();

            // CRITICAL ATOMIC ORDER: increment counters & publish BEFORE shrinking `frame.opt_end`!
            if fid != u32::MAX {
                if let Some(roots) = ctx.frontier_roots {
                    roots[fid as usize].0.reserve_child();
                } else if let Some(inflight) = ctx.frontier_inflight {
                    inflight[fid as usize].0.fetch_add(1, Ordering::AcqRel);
                }
            }
            spawned.fetch_add(1, Ordering::Release);
            active.fetch_add(1, Ordering::AcqRel);
            let lp_price_ckpt = state
                .w29_lp_price
                .as_ref()
                .and_then(|lp| lp.frame_ckpts.get(fi).cloned().flatten());
            let stolen_tier = ctx.escalation_tier;
            injector.push(WorkTask {
                selected: child_selected,
                blocked: child_blocked,
                pending_options: Some(stolen_opts),
                sibling_scan_start: sibling_scan_start(&f, fi, replay_scan_start),
                root_effective_w,
                frame_budget: Some(f.budget as usize),
                frontier_id: fid,
                lp_price_ckpt,
                escalation_tier: stolen_tier,
            });
            state.frames[fi].opt_end = mid as u32;
            // `Cond A4-6` (`#233`): mark donor frame `fi` and all ancestors `0..=fi` as partially explored
            // so `on_node_exhausted_w6` NEVER caches a split donor frame as a full nogood!
            for k in 0..=fi {
                state.frames[k].was_split = true;
            }
            peeled += 1;
            if !ctx.config.w6.w20_cpu_opt && !ctx.config.w6.w31_soa_align {
                break 'frames;
            }
        }
    }
    if peeled > 0 {
        // `Cond W7-HW-5`: `SeqCst` Dekker fence guarantees zero lost wakeups while eliminating
        // hot-path mutex acquisitions at 32–96 cores when no workers are parked!
        std::sync::atomic::fence(Ordering::SeqCst);
        if ctx
            .parked_workers
            .map_or(true, |p| p.load(Ordering::Acquire) > 0)
        {
            if let Some((lock, cv)) = ctx.wake_pair {
                let _g = lock.lock().unwrap();
                if ctx.config.w6.w21_clean_cpu || ctx.config.w6.w31_soa_align {
                    // Wave 21 `W21-CPU-3` (`#964`): eliminate `96c` thundering herd!
                    for _ in 0..peeled {
                        cv.notify_one();
                    }
                } else if peeled > 1 {
                    cv.notify_all();
                } else {
                    cv.notify_one();
                }
            }
        }
    }
    idle_cnt > 0
}

/// Fully **iterative** DFS loop (`W9-L1I`: SINGLE unified `prepare_node` call site -> -50% codegen!).
#[inline(always)]
fn dfs_iterative<
    P: SearchProtocol,
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    ctx: &DfsContext<'_, P>,
    state: &mut SearchState,
    root_effective_w: usize,
    init_wt: usize,
    frame_budget: Option<usize>,
    pending_options: Option<&[BranchOption]>,
) {
    let code = ctx.code;
    let config = ctx.config;
    // `Cond W7-HW-4`: classical stripes (`code.g == 0`) have empty stabilizer space -> skip `vg` loads!
    let use_coset = config.use_coset_pruning && code.g > 0;
    state.isa_level = ctx.isa_level;
    state.w31_kernel_flags = config.w6.w31_kernel_flags();
    state.w32_kernel_flags = config.w6.w32_kernel_flags();
    state.w33_kernel_flags = config.w6.w33_kernel_flags();
    state.frames.clear();
    state.option_arena.clear();
    if P::ENABLE_W6 && config.w6.w28_r2b_replay {
        state
            .w28_replay
            .get_or_insert_with(|| Box::new(crate::protocols::w28_replay::W28CertRing::default()))
            .clear();
    } else if let Some(ref mut r) = state.w28_replay {
        r.clear();
    }
    if let Some(ref mut pp1) = state.w28_pp1 {
        pp1.clear_warm();
    }
    if let Some(ref mut pp1) = state.w29_pp1 {
        pp1.clear_warm();
    }
    if let Some(ref mut inh) = state.w29_inh {
        inh.clear();
    }

    let mut need_prep = false;
    let mut prep_wt = init_wt;

    let replay_scan_start = pending_options.map(|_| state.parent_blk_mark);
    if let Some(opts) = pending_options {
        // Stolen frame: `prepare_node` was already executed & counted by the donor!
        // `Cond A8-5` + `Cond W5-HW-4`: conservatively reset incremental A8 cursor & `s1_need_full_scan`.
        state.a8_prev_m_off = 1;
        state.a8_prev_sel_len = 0;
        state.s1_need_full_scan = true;
        let opt_start = 0usize;
        state.option_arena.extend_from_slice(opts);
        let opt_end = state.option_arena.len();
        let limit = root_effective_w.min(code.n);
        let budget = frame_budget.unwrap_or_else(|| limit.saturating_sub(init_wt));
        let blk_mark = state.trail_mark();
        let sel_mark = state.select_mark();
        if let Some(ref mut lp) = state.w29_lp_price {
            let lp_skip_deep = P::ENABLE_W6 && config.w6.w29_lp_branch_only_active(code);
            lp.frame_marks.clear();
            lp.frame_ckpts.clear();
            let m0 = lp.mark();
            let ckpt = if lp.active && !(lp_skip_deep && init_wt > 12) {
                Some(std::sync::Arc::new(lp.checkpoint()))
            } else {
                None
            };
            lp.frame_marks.push((m0, m0));
            lp.frame_ckpts.push(ckpt);
        }
        state.frames.push(DfsFrame {
            opt_start: opt_start as u32,
            opt_end: opt_end as u32,
            next_opt: opt_start as u32,
            child: -1,
            pre_blk_mark: blk_mark as u32,
            post_blk_mark: blk_mark as u32,
            push_blk_mark: blk_mark as u32,
            pre_sel_mark: sel_mark as u16,
            post_sel_mark: sel_mark as u16,
            wt: init_wt as u16,
            budget: budget as u16,
            a8_prev_m_off: 1,
            a8_prev_sel_len: 0,
            was_split: true,
        });
    } else {
        need_prep = true;
    }

    let mut split_tick = 0u32;
    let mut last_saw_idle = false;

    loop {
        if let (Some(ckpt_stop), Some(sink)) = (ctx.frontier_ckpt_stop, ctx.drain_sink) {
            if ckpt_stop.load(Ordering::Acquire)
                && state.found.is_none()
                && !ctx.global_stop.load(Ordering::Relaxed)
            {
                let mut out = sink.lock().unwrap();
                if need_prep {
                    let cur_fb = if state.frames.is_empty() {
                        frame_budget
                    } else {
                        None
                    };
                    out.push(WorkTask {
                        selected: state.selected_list.clone(),
                        blocked: state.block_trail.clone(),
                        pending_options: None,
                        sibling_scan_start: 0,
                        root_effective_w,
                        frame_budget: cur_fb,
                        frontier_id: state.current_frontier_id,
                        lp_price_ckpt: None,
                        escalation_tier: ctx.escalation_tier,
                    });
                }
                for fi in 0..state.frames.len() {
                    let f = state.frames[fi];
                    let f_opt_start = f.opt_start as usize;
                    let f_opt_end = f.opt_end as usize;
                    let f_next_opt = f.next_opt as usize;
                    if f_next_opt < f_opt_end {
                        let child_selected =
                            state.selected_list[..(f.post_sel_mark as usize)].to_vec();
                        let mut child_blocked = Vec::with_capacity(
                            (f.post_blk_mark as usize) + (f_next_opt - f_opt_start),
                        );
                        child_blocked
                            .extend_from_slice(&state.block_trail[..(f.post_blk_mark as usize)]);
                        for opt in &state.option_arena[f_opt_start..f_next_opt] {
                            child_blocked.push(opt.site);
                        }
                        let rem_opts = state.option_arena[f_next_opt..f_opt_end].to_vec();
                        out.push(WorkTask {
                            selected: child_selected,
                            blocked: child_blocked,
                            pending_options: Some(rem_opts),
                            sibling_scan_start: sibling_scan_start(&f, fi, replay_scan_start),
                            root_effective_w,
                            frame_budget: Some(f.budget as usize),
                            frontier_id: state.current_frontier_id,
                            lp_price_ckpt: None,
                            escalation_tier: ctx.escalation_tier,
                        });
                    }
                }
                state.frames.clear();
                state.option_arena.clear();
                return;
            }
        }
        if need_prep {
            need_prep = false;
            #[cfg(feature = "profile_stats")]
            let prof_t0: u64 = {
                #[cfg(target_arch = "x86_64")]
                {
                    unsafe { core::arch::x86_64::_rdtsc() }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    0u64
                }
            };
            prepare_node::<P, SINGLE, DENSE_W, USE_CHUNKS>(ctx, state, root_effective_w, prep_wt);
            if state.stop_after_prepare {
                return;
            }
            #[cfg(feature = "profile_stats")]
            {
                #[cfg(target_arch = "x86_64")]
                let prof_t1 = unsafe { core::arch::x86_64::_rdtsc() };
                #[cfg(not(target_arch = "x86_64"))]
                let prof_t1 = 0u64;
                let b_idx = root_effective_w
                    .min(code.n)
                    .saturating_sub(prep_wt)
                    .min(63);
                state.stats.profile.cycles_by_budget[b_idx] += prof_t1.saturating_sub(prof_t0);
            }
        }
        let Some(frame_idx) = state.frames.len().checked_sub(1) else {
            break;
        };
        let mut frame = unsafe { *state.frames.get_unchecked(frame_idx) };

        // Undo previously explored child if returning from deeper frame.
        if frame.child >= 0 {
            let v = frame.child as usize;
            state.flip_remove(code, v, use_coset);
            if P::HOOK_ON_PUSH_SITE {
                state.unblock_to(code, frame.push_blk_mark as usize);
            }
            if let Some(mut lp) = state.w29_lp_price.take() {
                let lp_skip_deep =
                    P::ENABLE_W6 && config.w6.w29_lp_branch_only_active(code) && (frame.wt as usize) > 12;
                if let Some(&(_, sib_mark)) = lp.frame_marks.get(frame_idx) {
                    lp.rollback_to(
                        code,
                        sib_mark,
                        &state.selected_list,
                        &state.block_trail,
                        &state.free_mask,
                        &state.syndrome,
                    );
                    if lp.active && !lp_skip_deep {
                        let _ = lp.apply_forced_zero(code, v);
                        lp.blk_cursor = state.block_trail.len();
                        lp.sel_cursor = state.selected_list.len();
                    }
                    let new_sib = lp.mark();
                    lp.frame_marks[frame_idx].1 = new_sib;
                }
                state.w29_lp_price = Some(lp);
            }
            if P::HOOK_ON_SIBLING_ADVANCE {
                ctx.protocol.on_sibling_advance(
                    code,
                    state,
                    v,
                    frame.wt as usize,
                    frame.budget as usize,
                );
            }
            frame.child = -1;
            unsafe { state.frames.get_unchecked_mut(frame_idx).child = -1 };
            // Wave 25B `G11-2` + `#203`: isolate `wdeg` table across `frame.wt < state.wdeg_min_depth`
            // (covering BOTH `max_split_wt = 2 / wdeg_min_depth = 3` AND `max_split_wt = 4 / wdeg_min_depth = 5`!)
            // to keep the replay history within a single task.
            if P::ENABLE_W6
                && config.w6.w25b_cpu
                && config.w6.w20_s85_wdeg
                && (frame.wt as usize) < (state.wdeg_min_depth as usize)
                && state.wdeg_dirty
            {
                state.wdeg.fill(1);
                state.wdeg_dirty = false;
            }
            if P::ENABLE_W6
                && (config.w6.w28_r2b_replay
                    || config.w6.w28_r1_pp1
                    || config.w6.w29_pp1_active_for(code)
                    || config.w6.w29_upper_lp
                    || config.w6.w29_upper_sb
                    || config.w6.w29_bb_upper_sb
                    || config.w6.w29_mid_lp
                    || config.w6.w29_s18_inherit)
                && (frame.wt as usize) < (state.wdeg_min_depth as usize)
            {
                if let Some(ref mut r) = state.w28_replay {
                    r.clear();
                }
                if let Some(ref mut pp1) = state.w28_pp1 {
                    pp1.clear_warm();
                }
                if let Some(ref mut pp1) = state.w29_pp1 {
                    pp1.clear_warm();
                }
                if let Some(ref mut inh) = state.w29_inh {
                    inh.clear();
                }
            }
            // Wave 28 `W28-4` (`w28_r2b_replay`, `#563` #3): Eq.(1) `probe_split` parent closure +
            // monotonic sibling replay strictly below `wdeg_min_depth`.
            if P::ENABLE_W6
                && config.w6.w28_r2b_replay
                && (frame.wt as usize) >= (state.wdeg_min_depth as usize)
                && !frame.was_split
                && frame.next_opt < frame.opt_end
                && state.found.is_none()
                && !state.incomplete
                && !ctx.global_stop.load(Ordering::Relaxed)
            {
                if crate::protocols::w28_replay::probe_split_fresh(
                    code,
                    state,
                    frame.wt as usize,
                    frame.budget as usize,
                    frame.next_opt as usize,
                    frame.opt_end as usize,
                ) {
                    state.stats.fractional_prunes += 1;
                    frame.next_opt = frame.opt_end;
                    unsafe {
                        state.frames.get_unchecked_mut(frame_idx).next_opt = frame.opt_end;
                    }
                }
            }
            // `+s18inh` — `S33/S71a`-immune parent D4
            // `Top-b` closure + option-only `RC-0` + bounded `<= 4` `R2` singleton activation!
            // Strictly BEFORE `S24` `probe_sibling_tail`, and NEVER emits into `w28_replay`!
            if P::ENABLE_W6
                && config.w6.w29_s18_inherit
                && state.w29_inh.is_some()
                && (frame.wt as usize) >= (state.wdeg_min_depth as usize)
                && !frame.was_split
                && frame.next_opt < frame.opt_end
                && state.found.is_none()
                && !state.incomplete
                && !ctx.global_stop.load(Ordering::Relaxed)
            {
                if crate::protocols::s18_tightker::eval_parent_d4_tail(
                    code,
                    state,
                    frame_idx,
                    frame.wt as usize,
                    frame.budget as usize,
                    frame.next_opt as usize,
                    frame.opt_end as usize,
                ) {
                    record_prune(&mut state.stats, PruneReason::Fractional);
                    frame.next_opt = frame.opt_end;
                    unsafe {
                        state.frames.get_unchecked_mut(frame_idx).next_opt = frame.opt_end;
                    }
                }
            }
            // Wave 11 `W11-B2` (`S24` Sibling-Tail Dual Cut, `Cond S24-1..6c`, `W11-S24-2`):
            // Outlined `#[inline(never)]` probe strictly guarded on `!frame.was_split`, `budget >= 5`,
            // `>= 2` blocked siblings, and `>= 2` remaining siblings.
            let s24_ext_active = config.w6.w29_s24_modern
                || config.w6.w29_s24_paced
                || config.w6.w29_s24_trimmed;
            if P::ENABLE_W6
                && config.w6.w11_s24
                && (!config.w6.w18_adaptive
                    || code.max_row <= 6
                    || ((config.w6.w28_r2b_replay || s24_ext_active)
                        && (frame.wt as usize) >= (state.wdeg_min_depth as usize)))
                && !frame.was_split
                && (frame.budget as usize) >= 5
                && frame.next_opt >= frame.opt_start + 2
                && frame.opt_end >= frame.next_opt + 2
                && state.found.is_none()
                && !state.incomplete
                && !ctx.global_stop.load(Ordering::Relaxed)
            {
                let mut run_s24 = true;
                if s24_ext_active
                    && (frame.wt as usize) >= (state.wdeg_min_depth as usize)
                {
                    let mut live_rem = 0usize;
                    for k in (frame.next_opt as usize)..(frame.opt_end as usize) {
                        if !state.option_arena[k].impossible {
                            live_rem += 1;
                        }
                    }
                    if live_rem == 0 {
                        record_prune(&mut state.stats, PruneReason::Fractional);
                        frame.next_opt = frame.opt_end;
                        unsafe {
                            state.frames.get_unchecked_mut(frame_idx).next_opt = frame.opt_end;
                        }
                        run_s24 = false;
                    } else if live_rem <= 1 {
                        run_s24 = false;
                    } else if config.w6.w29_s24_paced
                        && !config.w6.w29_s24_modern
                        && code.max_row >= 7
                    {
                        let blocked_siblings = (frame.next_opt as usize) - (frame.opt_start as usize);
                        if (frame.budget as usize) < 10
                            || (blocked_siblings != 3 && live_rem != 2)
                        {
                            run_s24 = false;
                        }
                    } else if config.w6.w29_s24_trimmed
                        && !config.w6.w29_s24_modern
                        && !config.w6.w29_s24_paced
                        && code.max_row >= 7
                    {
                        let blocked_siblings = (frame.next_opt as usize) - (frame.opt_start as usize);
                        if (frame.budget as usize) < 14 || live_rem != 2 || blocked_siblings < 3 {
                            run_s24 = false;
                        }
                    }
                }
                if run_s24 {
                    match crate::protocols::s14::probe_sibling_tail(
                        code,
                        config,
                        state,
                        v,
                        frame.wt as usize,
                        frame.budget as usize,
                        frame.opt_start as usize,
                        frame.next_opt as usize,
                        frame.opt_end as usize,
                        ctx.isa_level,
                    ) {
                        PruneDecision::Continue => {}
                        PruneDecision::Prune(reason) => {
                            record_prune(&mut state.stats, reason);
                            frame.next_opt = frame.opt_end;
                            unsafe {
                                state.frames.get_unchecked_mut(frame_idx).next_opt = frame.opt_end;
                            }
                        }
                        PruneDecision::Witness(w) => {
                            state.found = Some(w);
                            ctx.global_stop.store(true, Ordering::Release);
                        }
                    }
                }
            }
        }

        // Check termination or frame exhaustion.
        if state.found.is_some()
            || state.incomplete
            || ctx.global_stop.load(Ordering::Relaxed)
            || frame.next_opt >= frame.opt_end
        {
            let exhausted_clean = frame.next_opt >= frame.opt_end
                && !frame.was_split
                && state.found.is_none()
                && !state.incomplete
                && !ctx.global_stop.load(Ordering::Relaxed);
            state.unblock_to(code, frame.pre_blk_mark as usize);
            if P::USES_FORCED_SELECT {
                state.unselect_to(code, frame.pre_sel_mark as usize, use_coset);
            }
            if P::ENABLE_W6 && exhausted_clean {
                ctx.protocol.on_node_exhausted_w6(
                    code,
                    config,
                    state,
                    frame.wt as usize,
                    frame.budget as usize,
                );
            }
            state.option_arena.truncate(frame.opt_start as usize);
            state.frames.pop();
            // Never leak a deep unpeeled `task_escalated` flag to unrelated siblings after unwind.
            state.task_escalated = false;
            if let Some(ref mut inh) = state.w29_inh {
                inh.invalidate_from(state.frames.len());
            }
            if let Some(mut lp) = state.w29_lp_price.take() {
                lp.frame_ckpts.pop();
                if let Some((pre_mark, _)) = lp.frame_marks.pop() {
                    lp.rollback_to(
                        code,
                        pre_mark,
                        &state.selected_list,
                        &state.block_trail,
                        &state.free_mask,
                        &state.syndrome,
                    );
                }
                state.w29_lp_price = Some(lp);
            }
            continue;
        }

        // Periodically check for idle workers to split shallowest active frame!
        // Check on tick 0 immediately so few-orbit codes saturate all cores in microseconds.
        if ctx.idle_workers.is_some() {
            let split_mask = super::w31_kernel_layout::adaptive_split_mask(
                config.w6.w31_soa_align,
                config.w6.w20_cpu_opt,
                last_saw_idle,
            );
            if (split_tick & split_mask) == 0 {
                last_saw_idle = try_split_shallowest::<P>(ctx, state, root_effective_w, replay_scan_start);
                frame = unsafe { *state.frames.get_unchecked(frame_idx) };
                if frame.next_opt >= frame.opt_end {
                    continue;
                }
            }
            split_tick = split_tick.wrapping_add(1);
        }

        let opt = unsafe { *state.option_arena.get_unchecked(frame.next_opt as usize) };
        unsafe { state.frames.get_unchecked_mut(frame_idx).next_opt = frame.next_opt + 1 };

        let v = opt.site as usize;
        state.block_site(code, v);
        if opt.impossible {
            state.stats.proposed_prunes += 1;
            if let Some(mut lp) = state.w29_lp_price.take() {
                let lp_skip_deep =
                    P::ENABLE_W6 && config.w6.w29_lp_branch_only_active(code) && (frame.wt as usize) > 12;
                if lp.active && !lp_skip_deep {
                    let _ = lp.apply_forced_zero(code, v);
                    lp.blk_cursor = state.block_trail.len();
                    lp.sel_cursor = state.selected_list.len();
                }
                let m = lp.mark();
                if let Some(slot) = lp.frame_marks.get_mut(frame_idx) {
                    slot.1 = m;
                }
                state.w29_lp_price = Some(lp);
            }
            if P::HOOK_ON_SIBLING_ADVANCE {
                ctx.protocol.on_sibling_advance(
                    code,
                    state,
                    v,
                    frame.wt as usize,
                    frame.budget as usize,
                );
            }
            continue;
        }

        let push_blk_mark = if P::HOOK_ON_PUSH_SITE {
            state.trail_mark()
        } else {
            0
        };
        state.flip_add(code, v, use_coset);
        unsafe {
            let f_mut = state.frames.get_unchecked_mut(frame_idx);
            f_mut.child = v as i32;
            f_mut.push_blk_mark = push_blk_mark as u32;
        }

        let proceed = if P::HOOK_ON_PUSH_SITE {
            ctx.protocol.on_push_site(
                code,
                state,
                v,
                (frame.wt as usize) + 1,
                (frame.budget as usize) - 1,
            )
        } else {
            true
        };
        if !proceed {
            state.stats.custom_prunes += 1;
            #[cfg(feature = "profile_stats")]
            {
                state.stats.profile.prune_on_push_site += 1;
            }
            continue;
        }

        // Descend into child node via the SINGLE unified `prepare_node` call site (`W9-L1I`)!
        state.parent_blk_mark = sibling_scan_start(&frame, frame_idx, replay_scan_start);
        state.a8_prev_m_off = frame.a8_prev_m_off;
        state.a8_prev_sel_len = frame.a8_prev_sel_len;
        prep_wt = (frame.wt as usize) + 1;
        need_prep = true;
    }
}

#[inline(always)]
fn rollback_pre<P: SearchProtocol>(
    code: &CsrCode,
    state: &mut SearchState,
    pre_blk_mark: usize,
    pre_sel_mark: usize,
    use_coset: bool,
) {
    if let Some(ref mut pp1) = state.w29_pp1 {
        pp1.invalidate_depth(state.frames.len());
    }
    if let Some(ref mut inh) = state.w29_inh {
        inh.invalidate_from(state.frames.len());
    }
    if let Some(ref mut lp) = state.w29_lp_price {
        lp.lp_d4_valid = false;
    }
    if P::HOOK_PRE_BOUND || P::HOOK_PRE_DUAL || P::HOOK_POST_BOUND || P::ENABLE_W6 {
        state.unblock_to(code, pre_blk_mark);
    }
    if P::USES_FORCED_SELECT {
        state.unselect_to(code, pre_sel_mark, use_coset && code.g > 0);
    }
    if let Some(mut lp) = state.w29_lp_price.take() {
        lp.rollback_to(
            code,
            state.lp_node_pre_mark,
            &state.selected_list,
            &state.block_trail,
            &state.free_mask,
            &state.syndrome,
        );
        state.w29_lp_price = Some(lp);
    }
}

/// Outlined reusable dual-pruning probe (`W6-D` `S14-LA` + `W11` `S23`/`S24`, `#183`/`#264`/`#455`):
/// returns `None` iff the current `(state.syndrome, state.free_mask, state.available)` with remaining
/// `budget` is provably infeasible by `bad > 0`, `A9a`, `sw > budget * max_deg`, `deg == 0`,
/// `packing`, `fractional=2`, or `even_bound_d2`; otherwise returns `Some((child_gap, child_minavail))`
/// (leaving `free_mask`/`available`/`syndrome`/`selected` untouched!).
/// Note: overwrites `state.head/tail/ids/next/minavail/unsat_count/completion_total/used_bits/load_ge1/load_ge2`
/// and clears `state.used_bitboard_d2` (`Cond S14-4`).
#[inline(never)]
pub fn probe_dual_prune(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    isa_level: IsaLevel,
) -> Option<(i64, usize)> {
    let res = if matches!(isa_level, IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2) {
        probe_dual_prune_inline::<true>(code, config, state, budget, isa_level)
    } else {
        probe_dual_prune_inline::<false>(code, config, state, budget, isa_level)
    };
    res.map(|(g, m, _)| (g, m))
}

/// Wave 11/14 `W11-S23-HW` / `W11-S24-HW` / `W14-CPU-1c`: Per-`DW` outlined dual probe (`#[inline(never)]`
/// 5-tier `#[target_feature]` per `(SINGLE, DENSE_W, USE_CHUNKS)`, shrinking `run_s23_avx512` &
/// `probe_sibling_tail_avx512` by `~200 KiB`!).
/// Populates `state.{ids, head, next, minavail, unsat_count, load_ge1, load_ge2, completion_total}`
/// so `s12_d4::probe_d4_gap_only` can warm-start directly when `ran_d2 == true`!
/// Returns `Some((d2_gap, minavail, ran_d2))` or `None` on prune.
#[inline(always)]
pub fn probe_dual_prune_inline<const ALLOW_DW40: bool>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    isa_level: IsaLevel,
) -> Option<(i64, usize, bool)> {
    probe_dual_prune_fast_inline::<ALLOW_DW40>(code, config, state, budget, false, isa_level)
}

/// Wave 19 `W19-S76-Fast2` (`Cond W19-S76-4a`, `#835`/`#839`):
/// When `fast_probe == true` (called ONLY from `run_s70_d2_lookahead_inner` under `w19_s76_fast2`),
/// skips redundant `packing` and gates `even_bound_d2_dispatch` on `(target - total) <= 4` with
/// `(passes = 1, max_attempts = 16)`. When `fast_probe == false`, `100%` W6..W18.2 bit-exact parity!
#[inline(always)]
pub fn probe_dual_prune_fast_inline<const ALLOW_DW40: bool>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
) -> Option<(i64, usize, bool)> {
    // Signal `prepare_node` that `load_ge1`/`load_ge2` scratch buffers may be overwritten.
    state.used_bitboard_d2 = false;
    if state.bad > 0 {
        return None;
    }
    if config.w6.a9_a1b_hybrid
        && code.a9_active
        && (state.blk_syn.count_ones() as usize) > budget
    {
        return None;
    }
    let sw = state.sw as usize;
    if sw == 0 {
        state.unsat_count = 0;
        state.minavail = 0;
        state.completion_total = 0;
        return Some((0, 0, false));
    }
    let eff_deg_prb = effective_max_deg(code, config, &state.free_mask);
    if budget == 0 || (sw as u64) > (budget as u64) * (eff_deg_prb as u64) {
        return None;
    }
    probe_dual_prune_dispatch::<ALLOW_DW40>(
        code, config, state, budget, fast_probe, isa_level, None,
    )
}

/// Wave BB-12 (`+bb620sb`): reporting variant of `probe_dual_prune_fast_inline` that sets
/// `*even_called = true` iff `even_bound_d2_dispatch` actually executed on this probe call.
#[inline(always)]
pub fn probe_dual_prune_fast_inline_report<const ALLOW_DW40: bool>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    even_called: &mut bool,
) -> Option<(i64, usize, bool)> {
    *even_called = false;
    state.used_bitboard_d2 = false;
    if state.bad > 0 {
        return None;
    }
    if config.w6.a9_a1b_hybrid
        && code.a9_active
        && (state.blk_syn.count_ones() as usize) > budget
    {
        return None;
    }
    let sw = state.sw as usize;
    if sw == 0 {
        state.unsat_count = 0;
        state.minavail = 0;
        state.completion_total = 0;
        return Some((0, 0, false));
    }
    let eff_deg_prb = effective_max_deg(code, config, &state.free_mask);
    if budget == 0 || (sw as u64) > (budget as u64) * (eff_deg_prb as u64) {
        return None;
    }
    probe_dual_prune_dispatch::<ALLOW_DW40>(
        code,
        config,
        state,
        budget,
        fast_probe,
        isa_level,
        Some(even_called),
    )
}

#[inline(always)]
fn probe_dual_prune_nw_dispatch<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    even_called: Option<&mut bool>,
) -> Option<(i64, usize, bool)> {
    #[cfg(target_arch = "x86_64")]
    {
        match isa_level {
            IsaLevel::Avx512Vpopcntdq => unsafe {
                return probe_dual_prune_nw_avx512::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code, config, state, budget, fast_probe, isa_level, even_called,
                );
            },
            IsaLevel::Avx2 => unsafe {
                return probe_dual_prune_nw_avx2::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code, config, state, budget, fast_probe, isa_level, even_called,
                );
            },
            IsaLevel::PopcntBmi2 => unsafe {
                return probe_dual_prune_nw_bmi2::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code, config, state, budget, fast_probe, isa_level, even_called,
                );
            },
            IsaLevel::Popcnt => unsafe {
                return probe_dual_prune_nw_popcnt::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code, config, state, budget, fast_probe, isa_level, even_called,
                );
            },
            IsaLevel::Scalar => {}
        }
    }
    probe_dual_prune_nw_scalar::<SINGLE, DENSE_W, USE_CHUNKS>(
        code, config, state, budget, fast_probe, isa_level, even_called,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
unsafe fn probe_dual_prune_nw_avx512<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    even_called: Option<&mut bool>,
) -> Option<(i64, usize, bool)> {
    probe_dual_prune_inner::<SINGLE, DENSE_W, USE_CHUNKS>(
        code, config, state, budget, fast_probe, isa_level, even_called,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
unsafe fn probe_dual_prune_nw_avx2<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    even_called: Option<&mut bool>,
) -> Option<(i64, usize, bool)> {
    probe_dual_prune_inner::<SINGLE, DENSE_W, USE_CHUNKS>(
        code, config, state, budget, fast_probe, isa_level, even_called,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt,bmi1,bmi2")]
#[inline(never)]
unsafe fn probe_dual_prune_nw_bmi2<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    even_called: Option<&mut bool>,
) -> Option<(i64, usize, bool)> {
    probe_dual_prune_inner::<SINGLE, DENSE_W, USE_CHUNKS>(
        code, config, state, budget, fast_probe, isa_level, even_called,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[inline(never)]
unsafe fn probe_dual_prune_nw_popcnt<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    even_called: Option<&mut bool>,
) -> Option<(i64, usize, bool)> {
    probe_dual_prune_inner::<SINGLE, DENSE_W, USE_CHUNKS>(
        code, config, state, budget, fast_probe, isa_level, even_called,
    )
}

#[inline(never)]
fn probe_dual_prune_nw_scalar<
    const SINGLE: bool,
    const DENSE_W: usize,
    const USE_CHUNKS: bool,
>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    even_called: Option<&mut bool>,
) -> Option<(i64, usize, bool)> {
    probe_dual_prune_inner::<SINGLE, DENSE_W, USE_CHUNKS>(
        code, config, state, budget, fast_probe, isa_level, even_called,
    )
}

#[inline(never)]
fn probe_dual_prune_dispatch<const ALLOW_DW40: bool>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    even_called: Option<&mut bool>,
) -> Option<(i64, usize, bool)> {
    let single = code.single_word_checks;
    let dw = code.dense_w;
    let chunks = code.use_chunks;
    match (single, dw, chunks) {
        (true, 4, _) => probe_dual_prune_nw_dispatch::<true, 4, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, 8, _) => probe_dual_prune_nw_dispatch::<true, 8, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, 12, _) => probe_dual_prune_nw_dispatch::<true, 12, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, 16, _) => probe_dual_prune_nw_dispatch::<true, 16, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, 24, _) => probe_dual_prune_nw_dispatch::<true, 24, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, 32, _) => probe_dual_prune_nw_dispatch::<true, 32, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, 40, _) if ALLOW_DW40 => probe_dual_prune_nw_dispatch::<true, 40, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, 48, _) if ALLOW_DW40 => probe_dual_prune_nw_dispatch::<true, 48, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, _, true) => probe_dual_prune_nw_dispatch::<true, 0, true>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (true, _, false) => probe_dual_prune_nw_dispatch::<true, 0, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
        (false, _, _) => probe_dual_prune_nw_dispatch::<false, 0, false>(
            code, config, state, budget, fast_probe, isa_level, even_called,
        ),
    }
}

#[inline(always)]
fn probe_dual_prune_inner<const SINGLE: bool, const DENSE_W: usize, const USE_CHUNKS: bool>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    fast_probe: bool,
    isa_level: IsaLevel,
    mut even_called: Option<&mut bool>,
) -> Option<(i64, usize, bool)> {
    let sw = state.sw as usize;
    let max_row = code.max_row;
    let m_base = code.m;
    let mut count = 0usize;
    let mut minavail = max_row + 1;
    let mode = state.probe_d2_mode;
    let run_frac2 = probe_runs_frac2(mode, sw, budget);

    if fast_probe && !run_frac2 {
        // `#801/#802` Win C Part 1 (`0` node drift): neither Step 1 (packing) nor Step 2 (`D=2`)
        // runs, and no `fast_probe` caller reads `state.head`/`tail`/`next`/`ids` when `ran_d2 == false`.
        macro_rules! probe_deg_only {
            ($wi:expr) => {{
                let mut mask = unsafe { *state.syndrome.get_unchecked($wi) };
                let base_row = $wi << 6;
                while mask != 0 {
                    let row = base_row + (mask.trailing_zeros() as usize);
                    mask &= mask - 1;
                    let deg = if SINGLE {
                        let av = state.avail_word(code, row);
                        if av == 0 {
                            return None;
                        }
                        av.count_ones() as usize
                    } else {
                        let ws = unsafe { *code.avail_off.get_unchecked(row) } as usize;
                        let we = unsafe { *code.avail_off.get_unchecked(row + 1) } as usize;
                        let mut d = 0usize;
                        for w in ws..we {
                            d += unsafe { *state.available.get_unchecked(w) }.count_ones() as usize;
                        }
                        if d == 0 {
                            return None;
                        }
                        d
                    };
                    count += 1;
                    if deg < minavail {
                        minavail = deg;
                    }
                }
            }};
        }
        if code.m_words <= 64 {
            let mut ne = state.syn_nonempty;
            while ne != 0 {
                let wi = ne.trailing_zeros() as usize;
                ne &= ne - 1;
                probe_deg_only!(wi);
            }
        } else if code.m_words <= 512 {
            let mut hi_mask = state.syn_ne_wide_hi;
            while hi_mask != 0 {
                let hi = hi_mask.trailing_zeros() as usize;
                hi_mask &= hi_mask - 1;
                let mut lo = state.syn_ne_wide[hi];
                let w_base = hi << 6;
                while lo != 0 {
                    let wi = w_base + (lo.trailing_zeros() as usize);
                    lo &= lo - 1;
                    probe_deg_only!(wi);
                }
            }
        } else {
            for wi in 0..code.m_words {
                probe_deg_only!(wi);
            }
        }
        let target = 2 * (budget as i64);
        state.minavail = minavail;
        state.unsat_count = count;
        state.completion_total = sw as i64;
        return Some(((target - (sw as i64)).max(0), minavail, false));
    }

    for d in 0..=max_row {
        let sent = (m_base + d) as i32;
        unsafe {
            *state.next.get_unchecked_mut(m_base + d) = -1;
            *state.tail.get_unchecked_mut(d) = sent;
        }
    }
    macro_rules! probe_bucket {
        ($wi:expr) => {{
            let mut mask = unsafe { *state.syndrome.get_unchecked($wi) };
            let base_row = $wi << 6;
            while mask != 0 {
                    let row = base_row + (mask.trailing_zeros() as usize);
                    mask &= mask - 1;
                    let deg = if SINGLE {
                        let av = state.avail_word(code, row);
                        if av == 0 {
                            return None;
                        }
                        av.count_ones() as usize
                    } else {
                        let ws = unsafe { *code.avail_off.get_unchecked(row) } as usize;
                        let we = unsafe { *code.avail_off.get_unchecked(row + 1) } as usize;
                        let mut d = 0usize;
                        for w in ws..we {
                            d += unsafe { *state.available.get_unchecked(w) }.count_ones() as usize;
                        }
                        if d == 0 {
                            return None;
                        }
                        d
                    };
                    unsafe {
                        *state.ids.get_unchecked_mut(count) = row as u32;
                        *state.next.get_unchecked_mut(count) = -1;
                        let t = *state.tail.get_unchecked(deg) as usize;
                        *state.next.get_unchecked_mut(t) = count as i32;
                        *state.tail.get_unchecked_mut(deg) = count as i32;
                    }
                    count += 1;
                    if deg < minavail {
                        minavail = deg;
                    }
                }
            }};
        }

        if code.m_words <= 64 {
            let mut ne = state.syn_nonempty;
            while ne != 0 {
                let wi = ne.trailing_zeros() as usize;
                ne &= ne - 1;
                probe_bucket!(wi);
            }
        } else if code.m_words <= 512 {
            let mut hi_mask = state.syn_ne_wide_hi;
            while hi_mask != 0 {
                let hi = hi_mask.trailing_zeros() as usize;
                hi_mask &= hi_mask - 1;
                let mut lo = state.syn_ne_wide[hi];
                let w_base = hi << 6;
                while lo != 0 {
                    let wi = w_base + (lo.trailing_zeros() as usize);
                    lo &= lo - 1;
                    probe_bucket!(wi);
                }
            }
        } else {
            for wi in 0..code.m_words {
                probe_bucket!(wi);
            }
        }
        for d in 0..=max_row {
            unsafe {
                *state.head.get_unchecked_mut(d) = *state.next.get_unchecked(m_base + d);
            }
        }

    let n_words = code.n_words;
    let track_dirty = DENSE_W == 0 && code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
    // Wave 16 `W16-CPU-2a` + Wave 22 `W22-L1-Hybrid`: L1d-hot `hr_fixed` hybrid rows.
    let use_hybrid = SINGLE
        && fixed_dense_rows(
            DENSE_W,
            code.n,
            code.m,
            code.hr_fixed_slot,
            config.w6.w22_l1_hybrid,
        );

    #[cfg(target_arch = "x86_64")]
    let use_bb11_zmm = (config.w6.w29_bb11_cpu_pack
        || config.w6.w29_s18_fast_cpu
        || (config.w6.w31_v4_d2d4 && crate::simd::HAS_NATIVE_V4))
        && matches!(isa_level, IsaLevel::Avx512Vpopcntdq)
        && use_hybrid
        && matches!(DENSE_W, 12 | 16)
        && matches!(code.hr_fixed_slot, 8 | 10)
        && (code.n >> 6) < DENSE_W;
    #[cfg(not(target_arch = "x86_64"))]
    let use_bb11_zmm = false;

    // 1. Greedy packing check (`sw > budget`; skipped when `fast_probe`, `Cond W19-S76-4a`).
    if !fast_probe && sw > budget {
        if DENSE_W > 0 {
            for w in 0..DENSE_W {
                unsafe { *state.used_bits.get_unchecked_mut(w) = 0 };
            }
        } else if track_dirty {
            clear_dirty_1(&mut state.used_bits, &mut state.used_dirty);
        } else {
            state.used_bits[..n_words].fill(0);
        }
        if use_bb11_zmm {
            #[cfg(target_arch = "x86_64")]
            {
                if DENSE_W == 12 {
                    unsafe {
                        bb11_probe_scan::<12, false>(code, state, minavail, max_row, budget as i64)?;
                    }
                } else {
                    unsafe {
                        bb11_probe_scan::<16, false>(code, state, minavail, max_row, budget as i64)?;
                    }
                }
            }
        } else {
        let mut packing = 0usize;
        for degree in minavail..=max_row {
            let mut k = unsafe { *state.head.get_unchecked(degree) };
            while k >= 0 {
                let row = unsafe { *state.ids.get_unchecked(k as usize) } as usize;
                k = unsafe { *state.next.get_unchecked(k as usize) };
                if DENSE_W > 0 {
                    let hit = if use_hybrid {
                        hybrid_fixed_any_hit(code, row, &state.used_bits)
                    } else {
                        unsafe {
                            dense_and2_any::<DENSE_W>(
                                as_arr::<DENSE_W>(code.dense_row(row)),
                                as_arr::<DENSE_W>(&state.used_bits),
                            )
                        }
                    };
                    if !hit {
                        packing += 1;
                        if packing > budget {
                            return None;
                        }
                        if use_hybrid {
                            hybrid_or_live::<DENSE_W>(
                                code,
                                state.avail_word(code, row),
                                row,
                                unsafe { as_arr_mut::<DENSE_W>(&mut state.used_bits) },
                            );
                        } else {
                            unsafe {
                                dense_or_and2::<DENSE_W>(
                                    as_arr_mut::<DENSE_W>(&mut state.used_bits),
                                    as_arr::<DENSE_W>(code.dense_row(row)),
                                    as_arr::<DENSE_W>(&state.free_mask),
                                );
                            }
                        }
                    }
                } else if USE_CHUNKS {
                    let cw = code.row_chunk_words_u16(row);
                    let cm = code.row_chunk_masks(row);
                    let mut hit = 0u64;
                    for ci in 0..cw.len() {
                        let w = unsafe { *cw.get_unchecked(ci) } as usize;
                        hit |= unsafe { *cm.get_unchecked(ci) }
                            & unsafe { *state.used_bits.get_unchecked(w) };
                    }
                    if hit == 0 {
                        packing += 1;
                        if packing > budget {
                            return None;
                        }
                        for ci in 0..cw.len() {
                            let w = unsafe { *cw.get_unchecked(ci) } as usize;
                            let a = unsafe { *cm.get_unchecked(ci) }
                                & unsafe { *state.free_mask.get_unchecked(w) };
                            if a != 0 {
                                unsafe { *state.used_bits.get_unchecked_mut(w) |= a };
                                if track_dirty {
                                    SearchState::mark_dirty(&mut state.used_dirty, w);
                                }
                            }
                        }
                    }
                } else {
                    let disjoint = if SINGLE && code.hr_fixed_slot == 8 {
                        !sparse_fixed_any_hit::<8>(code.hr_fixed8(row), &state.used_bits)
                    } else if SINGLE && code.hr_fixed_slot == 10 {
                        !sparse_fixed_any_hit::<10>(code.hr_fixed10(row), &state.used_bits)
                    } else if SINGLE && code.hr_fixed_slot == 12 {
                        !sparse_fixed_any_hit::<12>(code.hr_fixed12(row), &state.used_bits)
                    } else if SINGLE && code.has_u16_hr && code.max_row <= 16 {
                        !sparse_hr_any_hit(code.hr_u16(row), &state.used_bits)
                    } else {
                        p0_for_each_avail_site!(SINGLE,
                            code,
                            &state.available,
                            &state.available_u8,
                            &state.available_u16,
                            row,
                            |site| {
                                (unsafe { *state.used_bits.get_unchecked(site >> 6) }
                                    & (1u64 << (site & 63)))
                                    == 0
                            },
                        )
                    };
                    if disjoint {
                        packing += 1;
                        if packing > budget {
                            return None;
                        }
                        if SINGLE && code.hr_fixed_slot != 0 {
                            let mut m = state.avail_word(code, row);
                            let hr = hr_fixed_slice(code, row);
                            while m != 0 {
                                let i = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let u = unsafe { *hr.get_unchecked(i) } as usize;
                                let w = u >> 6;
                                unsafe {
                                    *state.used_bits.get_unchecked_mut(w) |= 1u64 << (u & 63);
                                }
                                if track_dirty {
                                    SearchState::mark_dirty(&mut state.used_dirty, w);
                                }
                            }
                        } else {
                            let avail = &state.available;
                            let avail8 = &state.available_u8;
                            let avail16 = &state.available_u16;
                            let used_mut = &mut state.used_bits;
                            let dirty_mut = &mut state.used_dirty;
                            p0_for_each_avail_site!(SINGLE,
                                code,
                                avail,
                                avail8,
                                avail16,
                                row,
                                |site| {
                                    let w = site >> 6;
                                    unsafe {
                                        *used_mut.get_unchecked_mut(w) |= 1u64 << (site & 63);
                                    }
                                    if track_dirty {
                                        SearchState::mark_dirty(dirty_mut, w);
                                    }
                                    true
                                },
                            );
                        }
                    }
                }
            }
        }
        }
    }

    // 2. Fractional=2 + `even_bound_d2` check (`2*sw > budget`, or `+upd2` `mode == 1`).
    let target = 2 * (budget as i64);
    let mut total: i64 = 0;
    if run_frac2 {
        if DENSE_W > 0 {
            for w in 0..DENSE_W {
                unsafe {
                    *state.load_ge1.get_unchecked_mut(w) = 0;
                    *state.load_ge2.get_unchecked_mut(w) = 0;
                }
            }
        } else if track_dirty {
            clear_dirty_2(
                &mut state.load_ge1,
                &mut state.load_ge2,
                &mut state.load_dirty,
            );
        } else {
            state.load_ge1[..n_words].fill(0);
            state.load_ge2[..n_words].fill(0);
        }
        if use_bb11_zmm {
            #[cfg(target_arch = "x86_64")]
            {
                total = if DENSE_W == 12 {
                    unsafe { bb11_probe_scan::<12, true>(code, state, minavail, max_row, target)? }
                } else {
                    unsafe { bb11_probe_scan::<16, true>(code, state, minavail, max_row, target)? }
                };
            }
        } else {
        for _pass in 0..2 {
            let mut changed = false;
            for degree in minavail..=max_row {
                let mut k = unsafe { *state.head.get_unchecked(degree) };
                while k >= 0 {
                    let slot = k as usize;
                    let row = unsafe { *state.ids.get_unchecked(slot) } as usize;
                    k = unsafe { *state.next.get_unchecked(slot) };
                    if DENSE_W > 0 {
                        let hit = if use_hybrid {
                            hybrid_fixed_any_hit(code, row, &state.load_ge2)
                        } else {
                            unsafe {
                                dense_and2_any::<DENSE_W>(
                                    as_arr::<DENSE_W>(code.dense_row(row)),
                                    as_arr::<DENSE_W>(&state.load_ge2),
                                )
                            }
                        };
                        if hit {
                            continue;
                        }
                        changed = true;
                        total += 1;
                        if total > target {
                            return None;
                        }
                        if use_hybrid {
                            hybrid_frac2_add_live::<DENSE_W>(
                                code,
                                state.avail_word(code, row),
                                row,
                                unsafe { as_arr_mut::<DENSE_W>(&mut state.load_ge1) },
                                unsafe { as_arr_mut::<DENSE_W>(&mut state.load_ge2) },
                            );
                        } else {
                            #[cfg(all(
                                target_arch = "x86_64",
                                target_feature = "avx512f",
                                target_feature = "avx512vl",
                                target_feature = "avx512bw",
                                target_feature = "avx512dq",
                                target_feature = "avx512vpopcntdq",
                            ))]
                            if config.w6.w33_v4_d2d4
                                && matches!(isa_level, IsaLevel::Avx512Vpopcntdq)
                            {
                                unsafe {
                                    super::w33_kernel_v4_d2d4::d2_add_w33(
                                        as_arr_mut::<DENSE_W>(&mut state.load_ge1),
                                        as_arr_mut::<DENSE_W>(&mut state.load_ge2),
                                        as_arr::<DENSE_W>(code.dense_row(row)),
                                        as_arr::<DENSE_W>(&state.free_mask),
                                        isa_level,
                                    );
                                }
                            } else if config.w6.w31_v4_d2d4
                                && matches!(isa_level, IsaLevel::Avx512Vpopcntdq)
                            {
                                unsafe {
                                    dense_frac2_add_v4::<DENSE_W>(
                                        as_arr_mut::<DENSE_W>(&mut state.load_ge1),
                                        as_arr_mut::<DENSE_W>(&mut state.load_ge2),
                                        as_arr::<DENSE_W>(code.dense_row(row)),
                                        as_arr::<DENSE_W>(&state.free_mask),
                                    );
                                }
                            } else {
                                unsafe {
                                    dense_frac2_add::<DENSE_W>(
                                        as_arr_mut::<DENSE_W>(&mut state.load_ge1),
                                        as_arr_mut::<DENSE_W>(&mut state.load_ge2),
                                        as_arr::<DENSE_W>(code.dense_row(row)),
                                        as_arr::<DENSE_W>(&state.free_mask),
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
                            unsafe {
                                dense_frac2_add::<DENSE_W>(
                                    as_arr_mut::<DENSE_W>(&mut state.load_ge1),
                                    as_arr_mut::<DENSE_W>(&mut state.load_ge2),
                                    as_arr::<DENSE_W>(code.dense_row(row)),
                                    as_arr::<DENSE_W>(&state.free_mask),
                                );
                            }
                        }
                    } else if USE_CHUNKS {
                        let cw = code.row_chunk_words_u16(row);
                        let cm = code.row_chunk_masks(row);
                        let mut hit = 0u64;
                        for ci in 0..cw.len() {
                            let w = unsafe { *cw.get_unchecked(ci) } as usize;
                            hit |= unsafe { *cm.get_unchecked(ci) }
                                & unsafe { *state.load_ge2.get_unchecked(w) };
                        }
                        if hit != 0 {
                            continue;
                        }
                        changed = true;
                        total += 1;
                        if total > target {
                            return None;
                        }
                        for ci in 0..cw.len() {
                            let w = unsafe { *cw.get_unchecked(ci) } as usize;
                            let a = unsafe { *cm.get_unchecked(ci) }
                                & unsafe { *state.free_mask.get_unchecked(w) };
                            if a != 0 {
                                unsafe {
                                    let p1 = state.load_ge1.get_unchecked_mut(w);
                                    let p2 = state.load_ge2.get_unchecked_mut(w);
                                    *p2 |= *p1 & a;
                                    *p1 |= a;
                                }
                                if track_dirty {
                                    SearchState::mark_dirty(&mut state.load_dirty, w);
                                }
                            }
                        }
                    } else {
                        let fits = if SINGLE && code.hr_fixed_slot == 8 {
                            !sparse_fixed_any_hit::<8>(code.hr_fixed8(row), &state.load_ge2)
                        } else if SINGLE && code.hr_fixed_slot == 10 {
                            !sparse_fixed_any_hit::<10>(code.hr_fixed10(row), &state.load_ge2)
                        } else if SINGLE && code.hr_fixed_slot == 12 {
                            !sparse_fixed_any_hit::<12>(code.hr_fixed12(row), &state.load_ge2)
                        } else if SINGLE && code.has_u16_hr && code.max_row <= 16 {
                            !sparse_hr_any_hit(code.hr_u16(row), &state.load_ge2)
                        } else {
                            p0_for_each_avail_site!(SINGLE,
                                code,
                                &state.available,
                                &state.available_u8,
                                &state.available_u16,
                                row,
                                |site| {
                                    (unsafe { *state.load_ge2.get_unchecked(site >> 6) }
                                        & (1u64 << (site & 63)))
                                        == 0
                                },
                            )
                        };
                        if !fits {
                            continue;
                        }
                        changed = true;
                        total += 1;
                        if total > target {
                            return None;
                        }
                        if SINGLE && code.hr_fixed_slot != 0 {
                            let mut m = state.avail_word(code, row);
                            let hr = hr_fixed_slice(code, row);
                            while m != 0 {
                                let i = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let u = unsafe { *hr.get_unchecked(i) } as usize;
                                let w = u >> 6;
                                let bit = 1u64 << (u & 63);
                                unsafe {
                                    let p1 = state.load_ge1.get_unchecked_mut(w);
                                    let p2 = state.load_ge2.get_unchecked_mut(w);
                                    *p2 |= *p1 & bit;
                                    *p1 |= bit;
                                }
                                if track_dirty {
                                    SearchState::mark_dirty(&mut state.load_dirty, w);
                                }
                            }
                        } else {
                            let avail = &state.available;
                            let avail8 = &state.available_u8;
                            let avail16 = &state.available_u16;
                            let g1_mut = &mut state.load_ge1;
                            let g2_mut = &mut state.load_ge2;
                            let dirty_mut = &mut state.load_dirty;
                            p0_for_each_avail_site!(SINGLE,
                                code,
                                avail,
                                avail8,
                                avail16,
                                row,
                                |site| {
                                    let w = site >> 6;
                                    let bit = 1u64 << (site & 63);
                                    unsafe {
                                        let p1 = g1_mut.get_unchecked_mut(w);
                                        let p2 = g2_mut.get_unchecked_mut(w);
                                        *p2 |= *p1 & bit;
                                        *p1 |= bit;
                                    }
                                    if track_dirty {
                                        SearchState::mark_dirty(dirty_mut, w);
                                    }
                                    true
                                },
                            );
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        }
        let (run_ev, ev_passes, ev_att, c1_gap, c1_att, c2_bridge) = if mode == 5 {
            bb12_even_args(target - total, config.even_repair_cap > 0)
        } else if mode == 4 {
            mid_pd2_even_args(target - total, config.even_repair_cap)
        } else {
            let pd2 = config.w6.w24a_probe_d2 && (!config.w6.w29_stage2_pace || code.n > 512);
            let paced_s76 = config.w6.w29_stage2_pace && pd2 && fast_probe;
            let (prb_gap_lim, fast_att, c1_gap, c1_att, c2_bridge) = if mode == 1 {
                (84i64, 32usize, 84u8, 32u16, u8::MAX)
            } else if mode == 2 {
                (24i64, 24usize, 24u8, 24u16, u8::MAX)
            } else if mode == 3 {
                let g = target - total;
                if code.n_words > 24 {
                    (12i64, 10usize, 12u8, 8u16, if g <= 8 { u8::MAX } else { 4u8 })
                } else {
                    (16i64, 16usize, 16u8, 12u16, if g <= 10 { u8::MAX } else { 6u8 })
                }
            } else if paced_s76 {
                if config.w6.w29_pp6_pd2 && crate::csr::is_girth6_pp_code(code) {
                    (22i64, 16usize, 22u8, 16u16, u8::MAX)
                } else {
                    (14i64, 16usize, 14, 16, u8::MAX)
                }
            } else if pd2 {
                (24i64, 24usize, 24, 24, u8::MAX)
            } else {
                let gap = if config.w6.w191_prb_gap6 && code.n > 512 {
                    6i64
                } else {
                    4i64
                };
                (gap, 16usize, 0, 0, 0)
            };
            let run_ev = config.even_repair_cap > 0
                && if mode == 3 {
                    (target - total) <= prb_gap_lim
                } else {
                    !fast_probe || mode == 1 || (target - total) <= prb_gap_lim
                };
            let (ev_passes, ev_att) = if mode == 3 {
                if code.n_words > 24 {
                    (1usize, if (target - total) <= 6 { 14usize } else { 10usize })
                } else if (target - total) <= 6 {
                    (2usize, 24usize)
                } else {
                    (1usize, 16usize)
                }
            } else if fast_probe && mode != 1 {
                (1usize, fast_att)
            } else {
                (2usize, 32usize)
            };
            (run_ev, ev_passes, ev_att, c1_gap, c1_att, c2_bridge)
        };
        if run_ev
            && record_even_call(
                &mut even_called,
                even_bound_d2_dispatch::<SINGLE, DENSE_W, USE_CHUNKS>(
                    code,
                    state,
                    budget as i64,
                    count as i64,
                    minavail,
                    config.even_repair_cap.max(8),
                    ev_passes,
                    ev_att,
                    true,
                    true,
                    false,
                    false,
                    false,
                    false,
                    // Wave 22B (#56 PMU): keep `hr_fixed` hybrid in `probe_dual_prune` (`-34.1%` win!),
                    // skip scalar undo-log `even_attempt_fixed` on `DW=12/16`!
                    config.w6.w22_l1_hybrid
                        && (!config.w6.w22b_cpu || DENSE_W == 0 || DENSE_W >= 24),
                    config.w6.w23_cpu,
                    (
                        c1_gap,
                        c1_att,
                        c2_bridge,
                        u8::from(config.w6.w25_cpu)
                            | (u8::from(config.w6.w25d_m4_zmm16) << 2)
                            | (u8::from(config.w6.w25d_m5_exact9) << 3)
                            | (u8::from(
                                config.w6.w29_d2_dw12_g2first || config.w6.w29_s18_fast_cpu,
                            ) << 7),
                    ),
                    &mut total,
                    isa_level,
                ),
            )
        {
            return None;
        }
        state.minavail = minavail;
        state.unsat_count = count;
        state.completion_total = total;
        return Some(((target - total).max(0), minavail, true));
    }
    state.minavail = minavail;
    state.unsat_count = count;
    state.completion_total = sw as i64;
    Some(((target - (sw as i64)).max(0), minavail, false))
}

#[inline(always)]
fn record_prune(stats: &mut crate::state::SolverStats, reason: PruneReason) {
    match reason {
        PruneReason::Coset => stats.coset_prunes += 1,
        PruneReason::Packing => stats.packing_prunes += 1,
        PruneReason::Fractional => stats.fractional_prunes += 1,
        PruneReason::Even => stats.even_prunes += 1,
        PruneReason::Proposed => stats.proposed_prunes += 1,
        PruneReason::Custom => stats.custom_prunes += 1,
    }
}

/// Wave 20 `W20-C1f` (`#924`/`#925`/`#932`): `~2`-cycle irregular column-degree ceiling!
/// Returns `code.second_max_deg` iff `w20_c1_opt && has_irregular_deg` and no free site has `deg == max_deg`.
#[inline(always)]
fn effective_max_deg(code: &CsrCode, config: &SolverConfig, free_mask: &[u64]) -> usize {
    if config.w6.w20_c1_opt && code.has_irregular_deg {
        let mut any_max = 0u64;
        for w in 0..code.n_words {
            any_max |=
                unsafe { *free_mask.get_unchecked(w) & *code.deg_max_mask.get_unchecked(w) };
        }
        if any_max == 0 {
            return code.second_max_deg;
        }
    }
    code.max_deg
}

/// Wave 20 Addendum 9: `#[cold]` flushed `stderr` progress heartbeat (`0` hot-path overhead!).
#[cold]
#[inline(never)]
fn maybe_emit_heartbeat<P: SearchProtocol>(ctx: &DfsContext<'_, P>, nodes: u64) {
    if let Some(tot) = ctx.total_nodes_approx {
        if nodes > 1 {
            tot.fetch_add(16384, Ordering::Relaxed);
        }
    }
    let Some(hb) = ctx.next_heartbeat_sec else {
        return;
    };
    let interval = ctx.config.heartbeat_secs;
    if interval == 0 {
        return;
    }
    let el = ctx.start.elapsed().as_secs();
    let next = hb.load(Ordering::Relaxed);
    if el >= next
        && hb
            .compare_exchange(next, el + interval, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    {
        let comp = ctx
            .completed_frontier_tasks
            .map(|a| a.load(Ordering::Relaxed))
            .unwrap_or(0);
        let tot_f = ctx.total_frontier_tasks;
        let pct = if tot_f == 0 {
            0.0
        } else {
            (comp as f64) * 100.0 / (tot_f as f64)
        };
        let approx_n = ctx
            .total_nodes_approx
            .map(|a| a.load(Ordering::Relaxed))
            .unwrap_or(nodes);
        let mps = if el == 0 {
            0.0
        } else {
            (approx_n as f64) / ((el as f64) * 1e6)
        };
        eprintln!(
            "[progress] elapsed={}s frontier={}/{} ({:.1}%) nodes={} M/s={:.2}",
            el, comp, tot_f, pct, approx_n, mps
        );
        let _ = std::io::Write::flush(&mut std::io::stderr());
    }
}

/// Wave 20 Addendum 9: Deterministic depth-2/3 frontier expander for `--shard i/M` and few-orbit
/// deep runs. Calls the existing `prepare_node::<P, SINGLE, 0, false>` instantiation (`0` new
/// monomorphizations), so each protocol hook runs normally.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn expand_frontier_tasks<P: SearchProtocol>(
    code: &CsrCode,
    config: &SolverConfig,
    protocol: &P,
    isa_level: IsaLevel,
    start: Instant,
    global_stop: &AtomicBool,
    node_budget: Option<&NodeBudget>,
    sharded: bool,
    tasks: &mut Vec<WorkTask>,
    out_stats: &mut SolverStats,
    out_witness: &mut Option<Witness>,
    out_incomplete: &mut bool,
    target_min_tasks: usize,
) {
    let use_coset = config.use_coset_pruning && code.g > 0;
    let ctx = DfsContext {
        code,
        config,
        protocol,
        isa_level,
        start,
        global_stop,
        node_budget,
        idle_workers: None,
        parked_workers: None,
        injector: None,
        spawned_counter: None,
        active_tasks: None,
        wake_pair: None,
        frontier_inflight: None,
        frontier_roots: None,
        completed_frontier_tasks: None,
        total_frontier_tasks: 0,
        next_heartbeat_sec: None,
        total_nodes_approx: None,
        escalation_tier: config.tier.resolved_tier.as_u8(),
        straggler_max_tier: 0,
        straggler_node_threshold: 0,
        straggler_min_budget: 0,
        frontier_tier: None,
        straggler_peels: None,
        frontier_ckpt_stop: None,
        drain_sink: None,
        w35_bounds_ctx: None,
        w35_qmitm_sector: None,
    };
    let mut state = SearchState::new(code, config.cutoff.min(code.n));
    state.isa_level = isa_level;
    state.w31_kernel_flags = config.w6.w31_kernel_flags();
    state.w32_kernel_flags = config.w6.w32_kernel_flags();
    state.w33_kernel_flags = config.w6.w33_kernel_flags();

    let expand_start = Instant::now();
    // `#218/#219/#220` (`D00-C`, `Cond W21-SHARD-1`): allow `max_levels = 4` for `--shard i/M` under
    // `w25b_cpu` with strictly deterministic `shard_task_cap` (ZERO wall-clock timer on sharded runs!).
    let max_levels = if config.w6.w25b_cpu {
        4usize
    } else {
        2usize
    };
    let shard_task_cap = target_min_tasks.max(2048);
    for _level in 0..max_levels {
        if tasks.len() >= target_min_tasks || tasks.is_empty() {
            break;
        }
        let prev = std::mem::take(tasks);
        let prev_len = prev.len();
        let mut next: Vec<WorkTask> = Vec::with_capacity(prev_len * 6);
        let mut hit_soft_cap = false;
        for (idx_prev, task) in prev.into_iter().enumerate() {
            if config.checkpoint.is_some() && crate::checkpoint::eviction::requested() {
                *out_incomplete = true;
                out_stats.merge(&state.stats);
                return;
            }
            if hit_soft_cap {
                next.push(task);
                continue;
            }
            if config.w6.w25b_cpu && _level >= 1 {
                if !sharded && config.checkpoint.is_none() {
                    if next.len() + (prev_len - idx_prev) >= target_min_tasks
                        && expand_start.elapsed().as_millis() >= 25
                    {
                        hit_soft_cap = true;
                        next.push(task);
                        continue;
                    }
                } else if next.len() + (prev_len - idx_prev) + code.max_row > shard_task_cap {
                    hit_soft_cap = true;
                    next.push(task);
                    continue;
                }
            }
            if task.pending_options.is_some()
                || (config.w6.w25b_cpu
                    && (task.selected.len() >= 4 || task.frame_budget.is_some()))
            {
                next.push(task);
                continue;
            }
            state.reset(code);
            for &b in &task.blocked {
                state.block_site(code, b as usize);
            }
            for &s in &task.selected {
                state.flip_add(code, s as usize, use_coset);
            }
            if let Some(&root_v) = task.selected.first() {
                protocol.on_task_start(code, &mut state, root_v as usize);
            }
            if P::ENABLE_W6 && state.defer_work_stealing && !config.w6.w25b_cpu {
                next.push(task);
                continue;
            }
            if config.w6.w25b_cpu
                && sharded
                && state.a1b_root_has_nontrivial_stab
            {
                next.push(task);
                continue;
            }
            let wt = task.selected.len();
            // Wave 28 (`#641` `W25-INT-09` fix): never split any frontier node at `wt >= min_wdeg`
            // (before or after `S1a` forced sites in `prepare_node`) when `w20_s85_wdeg ||
            // w28_r2b_replay || w28_r1_pp1`, matching `try_steal_work`'s `max_split_wt < min_wdeg`
            // so every `wt >= wdeg_min_depth` subtree runs unsplit,
            // including `+pd2` sibling pruning at `wt == 3`.
            let guard_replay_depth = config.w6.has_stateful_replay_depth(code);
            let min_wdeg = config.w6.effective_wdeg_min_depth(
                code,
                task.root_effective_w,
                state.a1b_root_has_nontrivial_stab,
            ) as usize;
            if guard_replay_depth && wt >= min_wdeg {
                next.push(task);
                continue;
            }
            if config.w6.w25b_cpu {
                // `G11-2`: strictly immutable `wdeg` during frontier expansion (`wt < 5`)!
                state.wdeg_min_depth = u8::MAX;
            }
            let stats_before = if guard_replay_depth {
                Some(state.stats.clone())
            } else {
                None
            };
            if config.w6.w29_lp_price_needed(code)
                && crate::protocols::w29_lp_price::supported(code)
            {
                let lp = state.w29_lp_price.get_or_insert_with(|| {
                    Box::new(crate::protocols::w29_lp_price::LpPriceState::new(
                        code.n, code.m,
                    ))
                });
                if let Some(ref ckpt) = task.lp_price_ckpt {
                    lp.restore_from_checkpoint(
                        code,
                        ckpt,
                        &state.selected_list,
                        &state.block_trail,
                        &state.free_mask,
                        &state.syndrome,
                    );
                } else {
                    lp.clear();
                }
            } else if let Some(ref mut lp) = state.w29_lp_price {
                lp.clear();
            }
            state.stop_after_prepare = true;
            run_task_dispatched(&ctx, &mut state, task.root_effective_w, wt, None, None, u32::MAX);
            state.stop_after_prepare = false;
            let pushed = !state.frames.is_empty();
            if let Some(w) = state.found.take() {
                *out_witness = Some(w);
                out_stats.merge(&state.stats);
                return;
            }
            if state.incomplete {
                *out_incomplete = true;
                out_stats.merge(&state.stats);
                return;
            }
            if !pushed {
                continue;
            }
            let f = state.frames[0];
            if guard_replay_depth && (f.wt as usize) >= min_wdeg {
                if let Some(prev_stats) = stats_before {
                    if let Some(budget) = ctx.node_budget {
                        budget.remaining.fetch_add(
                            state.stats.nodes - prev_stats.nodes, Ordering::Relaxed,
                        );
                    }
                    state.stats = prev_stats;
                }
                next.push(task);
                continue;
            }
            let f_opt_start = f.opt_start as usize;
            let f_opt_end = f.opt_end as usize;
            let opts_copy = state.option_arena[f_opt_start..f_opt_end].to_vec();
            let child_frame_budget = if config.w6.w25b_cpu
                && (f.budget as usize) != task.root_effective_w.saturating_sub(f.wt as usize)
            {
                Some((f.budget as usize).saturating_sub(1))
            } else {
                None
            };
            for opt in opts_copy {
                let v = opt.site as usize;
                state.block_site(code, v);
                if opt.impossible {
                    state.stats.proposed_prunes += 1;
                    if P::HOOK_ON_SIBLING_ADVANCE {
                        protocol.on_sibling_advance(
                            code,
                            &mut state,
                            v,
                            f.wt as usize,
                            f.budget as usize,
                        );
                    }
                    continue;
                }
                let push_blk_mark = if P::HOOK_ON_PUSH_SITE {
                    state.trail_mark()
                } else {
                    0
                };
                state.flip_add(code, v, use_coset);
                let proceed = if P::HOOK_ON_PUSH_SITE {
                    protocol.on_push_site(
                        code,
                        &mut state,
                        v,
                        (f.wt as usize) + 1,
                        (f.budget as usize).saturating_sub(1),
                    )
                } else {
                    true
                };
                if proceed {
                    let child_lp_ckpt = state
                        .w29_lp_price
                        .as_ref()
                        .and_then(|lp| lp.active.then(|| std::sync::Arc::new(lp.checkpoint())));
                    next.push(WorkTask {
                        selected: state.selected_list.clone(),
                        blocked: state.block_trail.clone(),
                        pending_options: None,
                        sibling_scan_start: 0,
                        root_effective_w: task.root_effective_w,
                        frame_budget: child_frame_budget,
                        frontier_id: u32::MAX,
                        lp_price_ckpt: child_lp_ckpt,
                        escalation_tier: task.escalation_tier,
                    });
                } else {
                    state.stats.custom_prunes += 1;
                }
                state.flip_remove(code, v, use_coset);
                if P::HOOK_ON_PUSH_SITE {
                    state.unblock_to(code, push_blk_mark);
                }
                if P::HOOK_ON_SIBLING_ADVANCE {
                    protocol.on_sibling_advance(
                        code,
                        &mut state,
                        v,
                        f.wt as usize,
                        f.budget as usize,
                    );
                }
            }
        }
        *tasks = next;
    }
    out_stats.merge(&state.stats);
}

/// Wave 20 Addendum 7 (`#897`/`#925`/`#927`): Read-only full-depth witness-preservation tracer
/// (`--trace-witness <indices>`). Walks the exact unmodified DFS path for a GF(2)-verified
/// nontrivial logical witness `w*` across all protocol hooks (`0` new `p0.rs` monomorphizations,
/// `0` hot-path branches!), reporting the exact depth/stage/reason if ANY pruner falsely rejects `w*`!
#[cold]
#[inline(never)]
pub fn trace_witness_problem<P: SearchProtocol>(
    code: &CsrCode,
    config: &SolverConfig,
    protocol: &P,
    witness_sites: &[usize],
) -> Result<WitnessTraceReport, String> {
    let isa_level = resolve_isa_level(config.force_isa)?;
    let n = code.n;
    let mut base_sup: Vec<usize> = witness_sites.to_vec();
    base_sup.sort_unstable();
    base_sup.dedup();
    if base_sup.is_empty() || base_sup.iter().any(|&q| q >= n) {
        return Err("trace_witness: empty or out-of-range witness support".to_string());
    }
    let mut words = vec![0u64; code.n_words];
    for &q in &base_sup {
        words[q >> 6] |= 1u64 << (q & 63);
    }
    if !code.in_kernel_words(&words) {
        return Err("trace_witness: witness is not in ker(H_check)".to_string());
    }
    if !code.stab_basis.is_nontrivial_words(&words) {
        return Err("trace_witness: witness is trivial in row(H_stab)".to_string());
    }

    // Canonicalize witness under `code.generators` to find the **lexicographically smallest**
    // orbit image whose `min_site >= anchor_site` lies in `code.root_reps` (`#936` Catch #3:
    // matches `A8`/`S2`/`A11` lex-minimum canonicalization!).
    let root_set: std::collections::HashSet<usize> = code.root_reps.iter().copied().collect();
    let mut canonical_sup = base_sup.clone();
    let has_valid_root = |sup: &[usize]| -> bool {
        sup.iter()
            .copied()
            .filter(|&q| q >= code.anchor_site)
            .min()
            .map(|m| root_set.contains(&m))
            .unwrap_or(false)
    };
    let shifted_key = |sup: &[usize]| -> Vec<u32> {
        let anch = code.anchor_site as u32;
        let mut k: Vec<u32> = sup
            .iter()
            .map(|&q| (q as u32).wrapping_sub(anch))
            .collect();
        k.sort_unstable();
        k
    };
    if !code.generators.is_empty() {
        let valid_gens: Vec<Vec<usize>> = code
            .generators
            .iter()
            .filter(|g| g.len() == n)
            .cloned()
            .collect();
        let mut step_gens = valid_gens.clone();
        for g in &valid_gens {
            let mut inv = vec![0usize; n];
            for (i, &img) in g.iter().enumerate() {
                inv[img] = i;
            }
            if inv != *g {
                step_gens.push(inv);
            }
        }
        let act_gens: Vec<Vec<usize>> = step_gens
            .iter()
            .filter(|g| code.anchor_site == 0 || (code.anchor_site..n).all(|q| g[q] >= code.anchor_site))
            .cloned()
            .collect();

        let mut best_valid: Option<(Vec<u32>, Vec<usize>)> = None;
        let consider = |best_valid: &mut Option<(Vec<u32>, Vec<usize>)>, cand: Vec<usize>| {
            if !has_valid_root(&cand) {
                return;
            }
            let key = shifted_key(&cand);
            if best_valid.as_ref().map_or(true, |(bk, _)| key < *bk) {
                *best_valid = Some((key, cand));
            }
        };

        let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
        let mut queue: std::collections::VecDeque<Vec<usize>> = std::collections::VecDeque::new();
        let enqueue = |mut s: Vec<usize>,
                       best_valid: &mut Option<(Vec<u32>, Vec<usize>)>,
                       seen: &mut std::collections::HashSet<Vec<usize>>,
                       queue: &mut std::collections::VecDeque<Vec<usize>>| {
            s.sort_unstable();
            consider(best_valid, s.clone());
            if seen.insert(s.clone()) {
                queue.push_back(s);
            }
        };
        enqueue(canonical_sup.clone(), &mut best_valid, &mut seen, &mut queue);

        // Polynomial point-orbit transporter seeding (`W27-BK.3`): guarantees >= 1 `root_reps`
        // image on Step 0 even when `|G| >> 32_768`!
        if !act_gens.is_empty() {
            let mut to_root_perm: Vec<Option<Vec<usize>>> = vec![None; n];
            let mut p_queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
            let id_perm: Vec<usize> = (0..n).collect();
            for &r in &code.root_reps {
                if r < n && to_root_perm[r].is_none() {
                    to_root_perm[r] = Some(id_perm.clone());
                    p_queue.push_back(r);
                }
            }
            while let Some(x) = p_queue.pop_front() {
                let u_x = to_root_perm[x].clone().unwrap();
                for g in &act_gens {
                    // `u_x(x) == r`; for `y = g(x)`, `g_inv(y) = x`, so `(u_x o g_inv)(y) = r`.
                    let y = g[x];
                    if to_root_perm[y].is_none() {
                        let mut g_inv = vec![0usize; n];
                        for (i, &img) in g.iter().enumerate() {
                            g_inv[img] = i;
                        }
                        let u_y: Vec<usize> = (0..n).map(|q| u_x[g_inv[q]]).collect();
                        to_root_perm[y] = Some(u_y);
                        p_queue.push_back(y);
                    }
                }
            }
            for &q in &base_sup {
                if q >= code.anchor_site {
                    if let Some(ref u_q) = to_root_perm[q] {
                        let mapped: Vec<usize> = base_sup.iter().map(|&s| u_q[s]).collect();
                        enqueue(mapped, &mut best_valid, &mut seen, &mut queue);
                    }
                }
            }
        }

        const SMALL_ORBIT_LIMIT: usize = 32_768;
        let mut truncated = false;
        while let Some(cur) = queue.pop_front() {
            for g in &step_gens {
                let mut nxt: Vec<usize> = cur.iter().map(|&q| g[q]).collect();
                nxt.sort_unstable();
                if seen.contains(&nxt) {
                    continue;
                }
                consider(&mut best_valid, nxt.clone());
                if seen.len() >= SMALL_ORBIT_LIMIT {
                    truncated = true;
                    break;
                }
                seen.insert(nxt.clone());
                queue.push_back(nxt);
            }
            if truncated {
                break;
            }
        }

        // If `|Orb_G(w*)| >= 32_768` (`A1b` large stabilizer group), polish depth `0..=MAX_ORBITAL_DEPTH`
        // using exact Schreier `point_stabilizer` point-orbit transporters in polynomial `O(n * |h|)` time!
        if truncated && !act_gens.is_empty() {
            if let Some((_, mut cur_best)) = best_valid.clone() {
                let mut h = act_gens;
                for depth in 0..=crate::protocols::a1::MAX_ORBITAL_DEPTH {
                    let mut elig: Vec<usize> = cur_best
                        .iter()
                        .copied()
                        .filter(|&q| q >= code.anchor_site)
                        .collect();
                    elig.sort_unstable();
                    if depth >= elig.len() {
                        break;
                    }
                    if depth > 0 {
                        h = crate::protocols::a1::point_stabilizer(n, &h, elig[depth - 1]);
                    }
                    if h.is_empty() {
                        break;
                    }
                    if depth == 0 {
                        // Already in `root_reps`; fix `elig[0]` on next iteration.
                        continue;
                    }
                    // Minimize `elig[depth]` over all images `{ u(elig[j]) : j >= depth, u in <h> }`.
                    let mut best_target: Option<(usize, Vec<usize>)> = None;
                    for &src in &elig[depth..] {
                        let mut reached: Vec<Option<Vec<usize>>> = vec![None; n];
                        let mut bq = std::collections::VecDeque::new();
                        reached[src] = Some((0..n).collect());
                        bq.push_back(src);
                        while let Some(x) = bq.pop_front() {
                            let ux = reached[x].clone().unwrap();
                            for g in &h {
                                let y = g[x];
                                if reached[y].is_none() {
                                    let uy: Vec<usize> = (0..n).map(|q| g[ux[q]]).collect();
                                    reached[y] = Some(uy);
                                    bq.push_back(y);
                                }
                            }
                        }
                        if let Some((min_y, Some(u_min))) = reached
                            .into_iter()
                            .enumerate()
                            .filter(|&(y, ref u)| y >= code.anchor_site && u.is_some())
                            .min_by_key(|&(y, _)| y)
                        {
                            if best_target.as_ref().map_or(true, |(by, _)| min_y < *by) {
                                best_target = Some((min_y, u_min));
                            }
                        }
                    }
                    if let Some((min_y, u_min)) = best_target {
                        if min_y < elig[depth] {
                            let mut mapped: Vec<usize> =
                                cur_best.iter().map(|&q| u_min[q]).collect();
                            mapped.sort_unstable();
                            consider(&mut best_valid, mapped.clone());
                            cur_best = mapped;
                        }
                    }
                }
            }
        }

        if let Some((_, best)) = best_valid {
            canonical_sup = best;
        }
    }

    let target_weight = canonical_sup.len();
    let root_v = canonical_sup
        .iter()
        .copied()
        .filter(|&q| q >= code.anchor_site)
        .min();
    let Some(rv) = root_v else {
        return Ok(WitnessTraceReport {
            preserved: false,
            max_depth_reached: 0,
            fail_depth: Some(0),
            fail_stage: Some("root_select".to_string()),
            fail_reason: Some("no witness site >= anchor_site".to_string()),
            root_rep: None,
            target_weight,
            canonical_support: canonical_sup,
        });
    };
    let Some(root_idx) = code.root_reps.iter().position(|&r| r == rv) else {
        return Ok(WitnessTraceReport {
            preserved: false,
            max_depth_reached: 0,
            fail_depth: Some(0),
            fail_stage: Some("root_reps".to_string()),
            fail_reason: Some(format!("canonical root {} not in code.root_reps", rv)),
            root_rep: Some(rv),
            target_weight,
            canonical_support: canonical_sup,
        });
    };

    let effective_w = if config.use_parity_cutoff && code.parity.even && (config.cutoff % 2 == 1) {
        config.cutoff.saturating_sub(1)
    } else {
        config.cutoff
    };
    let use_coset = config.use_coset_pruning && code.g > 0;
    let start = Instant::now();
    let global_stop = AtomicBool::new(false);
    let node_budget = NodeBudget::for_cap(config.node_cap);
    let ctx = DfsContext {
        code,
        config,
        protocol,
        isa_level,
        start,
        global_stop: &global_stop,
        node_budget: node_budget.as_ref(),
        idle_workers: None,
        parked_workers: None,
        injector: None,
        spawned_counter: None,
        active_tasks: None,
        wake_pair: None,
        frontier_inflight: None,
        frontier_roots: None,
        completed_frontier_tasks: None,
        total_frontier_tasks: 1,
        next_heartbeat_sec: None,
        total_nodes_approx: None,
        escalation_tier: config.tier.resolved_tier.as_u8(),
        straggler_max_tier: 0,
        straggler_node_threshold: 0,
        straggler_min_budget: 0,
        frontier_tier: None,
        straggler_peels: None,
        frontier_ckpt_stop: None,
        drain_sink: None,
        w35_bounds_ctx: None,
        w35_qmitm_sector: None,
    };

    let mut state = SearchState::new(code, effective_w.min(n).max(target_weight));
    state.isa_level = isa_level;
    state.w31_kernel_flags = config.w6.w31_kernel_flags();
    state.w32_kernel_flags = config.w6.w32_kernel_flags();
    state.w33_kernel_flags = config.w6.w33_kernel_flags();
    state.reset(code);
    for site in code.anchor_site..=rv {
        state.block_site(code, site);
    }
    let Some(root_w) = protocol.on_root_start(code, &mut state, root_idx, rv, effective_w) else {
        return Ok(WitnessTraceReport {
            preserved: false,
            max_depth_reached: 0,
            fail_depth: Some(0),
            fail_stage: Some("on_root_start".to_string()),
            fail_reason: Some("root rejected by on_root_start".to_string()),
            root_rep: Some(rv),
            target_weight,
            canonical_support: canonical_sup,
        });
    };
    if root_w < target_weight {
        return Ok(WitnessTraceReport {
            preserved: false,
            max_depth_reached: 0,
            fail_depth: Some(0),
            fail_stage: Some("on_root_start".to_string()),
            fail_reason: Some(format!(
                "root_w={} < target_weight={}",
                root_w, target_weight
            )),
            root_rep: Some(rv),
            target_weight,
            canonical_support: canonical_sup,
        });
    }
    state.flip_add(code, rv, use_coset);
    let in_wit: std::collections::HashSet<usize> = canonical_sup.iter().copied().collect();
    let mut max_depth = 1usize;

    for _step in 0..=target_weight + 4 {
        let wt = state.selected_list.len();
        max_depth = max_depth.max(wt);
        if state.sw == 0 {
            if code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                && code.stab_basis.is_nontrivial_words(state.selected.words())
            {
                return Ok(WitnessTraceReport {
                    preserved: true,
                    max_depth_reached: max_depth,
                    fail_depth: None,
                    fail_stage: None,
                    fail_reason: None,
                    root_rep: Some(rv),
                    target_weight,
                    canonical_support: canonical_sup,
                });
            }
        }
        state.frames.clear();
        state.option_arena.clear();
        state.trace_prune_tag = "";
        state.stop_after_prepare = true;
        run_task_dispatched(&ctx, &mut state, root_w, wt, None, None, u32::MAX);
        state.stop_after_prepare = false;
        let pushed = !state.frames.is_empty();
        if state.found.is_some() {
            return Ok(WitnessTraceReport {
                preserved: true,
                max_depth_reached: max_depth,
                fail_depth: None,
                fail_stage: None,
                fail_reason: None,
                root_rep: Some(rv),
                target_weight,
                canonical_support: canonical_sup,
            });
        }
        if !pushed {
            return Ok(WitnessTraceReport {
                preserved: false,
                max_depth_reached: max_depth,
                fail_depth: Some(wt),
                fail_stage: Some("prepare_node".to_string()),
                fail_reason: Some(format!(
                    "node falsely pruned during prepare_node (tag={} coset={} pack={} frac={} even={} prop={} cust={})",
                    state.trace_prune_tag,
                    state.stats.coset_prunes,
                    state.stats.packing_prunes,
                    state.stats.fractional_prunes,
                    state.stats.even_prunes,
                    state.stats.proposed_prunes,
                    state.stats.custom_prunes,
                )),
                root_rep: Some(rv),
                target_weight,
                canonical_support: canonical_sup,
            });
        }
        // Check that no non-witness site was falsely forced (`#936` Catch #4) and no unselected witness site was blocked!
        if let Some(&bad_q) = state
            .selected_list
            .iter()
            .find(|&&q| !in_wit.contains(&(q as usize)))
        {
            return Ok(WitnessTraceReport {
                preserved: false,
                max_depth_reached: max_depth,
                fail_depth: Some(wt),
                fail_stage: Some("non_witness_forced".to_string()),
                fail_reason: Some(format!("non-witness site {} falsely forced to 1", bad_q)),
                root_rep: Some(rv),
                target_weight,
                canonical_support: canonical_sup,
            });
        }
        for &q in &canonical_sup {
            if !state.selected.get(q) && state.is_forbidden(q) {
                return Ok(WitnessTraceReport {
                    preserved: false,
                    max_depth_reached: max_depth,
                    fail_depth: Some(wt),
                    fail_stage: Some("site_blocked".to_string()),
                    fail_reason: Some(format!("witness site {} falsely blocked", q)),
                    root_rep: Some(rv),
                    target_weight,
                    canonical_support: canonical_sup,
                });
            }
        }
        let f = state.frames[0];
        let opt_start = f.opt_start as usize;
        let opt_end = f.opt_end as usize;
        let mut chosen_idx: Option<usize> = None;
        for oi in opt_start..opt_end {
            let s = state.option_arena[oi].site as usize;
            if in_wit.contains(&s) && !state.selected.get(s) {
                chosen_idx = Some(oi);
                break;
            }
        }
        let Some(ci) = chosen_idx else {
            return Ok(WitnessTraceReport {
                preserved: false,
                max_depth_reached: max_depth,
                fail_depth: Some(wt),
                fail_stage: Some("option_select".to_string()),
                fail_reason: Some("no witness site present in branch options".to_string()),
                root_rep: Some(rv),
                target_weight,
                canonical_support: canonical_sup,
            });
        };
        for oi in opt_start..ci {
            let s = state.option_arena[oi].site as usize;
            state.block_site(code, s);
            if P::HOOK_ON_SIBLING_ADVANCE {
                protocol.on_sibling_advance(code, &mut state, s, f.wt as usize, f.budget as usize);
            }
        }
        let opt = state.option_arena[ci];
        let v = opt.site as usize;
        state.block_site(code, v);
        if opt.impossible {
            return Ok(WitnessTraceReport {
                preserved: false,
                max_depth_reached: max_depth,
                fail_depth: Some(wt),
                fail_stage: Some("opt_impossible".to_string()),
                fail_reason: Some(format!("witness site {} falsely marked impossible", v)),
                root_rep: Some(rv),
                target_weight,
                canonical_support: canonical_sup,
            });
        }
        state.flip_add(code, v, use_coset);
        if P::HOOK_ON_PUSH_SITE
            && !protocol.on_push_site(
                code,
                &mut state,
                v,
                (f.wt as usize) + 1,
                (f.budget as usize).saturating_sub(1),
            )
        {
            return Ok(WitnessTraceReport {
                preserved: false,
                max_depth_reached: max_depth,
                fail_depth: Some(wt + 1),
                fail_stage: Some("on_push_site".to_string()),
                fail_reason: Some(format!("witness site {} rejected by on_push_site", v)),
                root_rep: Some(rv),
                target_weight,
                canonical_support: canonical_sup,
            });
        }
    }

    Ok(WitnessTraceReport {
        preserved: false,
        max_depth_reached: max_depth,
        fail_depth: Some(max_depth),
        fail_stage: Some("step_limit".to_string()),
        fail_reason: Some("exceeded target_weight steps without reaching sw == 0".to_string()),
        root_rep: Some(rv),
        target_weight,
        canonical_support: canonical_sup,
    })
}

#[cfg(test)]
mod d2_dense_equivalence {
    use super::*;

    fn check<const Q: u8, const W: usize>(sites: &[usize]) {
        let mut a = [0u64; W];
        let mut b = [0u64; W];
        for &s in sites {
            a[s / 64] |= 1u64 << (s % 64);
            b[s / 64] |= 1u64 << (s % 64);
        }
        for i in 0..W {
            let free = !a[i];
            a[i] |= free & 0x5555_5555_5555_5555;
            b[i] |= free & 0xaaaa_aaaa_aaaa_aaaa;
        }
        let want = match sites {
            [] => -1,
            [s] => *s as i32,
            _ => -2,
        };
        unsafe {
            assert_eq!(d2_any::<Q, W>(&a, &b), !sites.is_empty());
            assert_eq!(d2_col::<Q, W>(&a, &b), want);
            for cap in [0usize, 1, 2, 15, 16, 17] {
                let mut out = [u16::MAX; 16];
                let n = d2_over::<Q, W>(&a, &b, cap, &mut out);
                if sites.len() > cap.min(16) {
                    assert_eq!(n, None);
                } else {
                    assert_eq!(n, Some(sites.len()));
                    for (i, &s) in sites.iter().enumerate() {
                        assert_eq!(out[i] as usize, s);
                    }
                }
            }
        }
    }

    fn run<const Q: u8, const W: usize>() {
        check::<Q, W>(&[]);
        for s in 0..64 * W {
            check::<Q, W>(&[s]);
            if s + 1 < 64 * W {
                check::<Q, W>(&[s, s + 1]);
            }
        }
        for i in 0..W {
            for j in i + 1..W {
                check::<Q, W>(&[64 * i + 17, 64 * j + 17]);
            }
        }
        let many: Vec<_> = (0..17).collect();
        check::<Q, W>(&many[..16]);
        check::<Q, W>(&many);
    }

    fn width<const W: usize>() {
        let supported = cpu18::test_tiers();
        run::<0, W>();
        if supported[3] {
            run::<1, W>();
        }
        if supported[4] {
            run::<2, W>();
        }
    }

    #[test]
    fn all_boundaries() {
        width::<4>();
        width::<8>();
        width::<12>();
        width::<16>();
    }
}

#[cfg(test)]
mod w29_upper_and_hints_tests {
    use super::*;
    use crate::protocols::w6::W6Protocol;
    use crate::state::S76OrderHints;
    use crate::w6_flags::W6Flags;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn make_full_rank_w7_circulant() -> CsrCode {
        // `n = 32` with 2 weight-7 circulant blocks (`Z_32` symmetry -> 1 root orbit).
        // Over `GF(2)[x]/(x^32 - 1) = GF(2)[x]/(x+1)^32`, any odd-weight polynomial has
        // `p(1) = 1 != 0`, hence is invertible -> `ker(H) = {0}` (100% Excluded at any cutoff!).
        let n = 32usize;
        let shifts_a = [0usize, 1, 2, 4, 7, 11, 16];
        let shifts_b = [0usize, 3, 6, 10, 15, 21, 26];
        let mut checks = Vec::with_capacity(2 * n);
        for base in 0..n {
            let sup_a: Vec<usize> = shifts_a.iter().map(|&s| (base + s) % n).collect();
            let sup_b: Vec<usize> = shifts_b.iter().map(|&s| (base + s) % n).collect();
            checks.push(BitVec::from_support(n, &sup_a).unwrap());
            checks.push(BitVec::from_support(n, &sup_b).unwrap());
        }
        let gen: Vec<usize> = (0..n).map(|q| (q + 1) % n).collect();
        let prob = SectorProblem {
            label: "w29_upper_lp_w7_circ32".to_string(),
            sector: Sector::X,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: vec![gen],
        };
        CsrCode::from_sector_problem(&prob).expect("csr")
    }

    #[test]
    fn s76_order_hints_preserve_w19_r1_a8_and_legacy_parity() {
        // 1. Verify `opts_sort_s76_hints` in Gap-first vs Load-first modes, unhinted fallback,
        //    and `live_mask` filtering.
        let mut hints = S76OrderHints::default();
        hints.row_id = 5;
        hints.site[0] = 10;
        hints.child_g2[0] = 600;
        hints.site[1] = 20;
        hints.child_g2[1] = 200;
        hints.site[2] = 30;
        hints.child_g2[2] = 400;
        hints.site[3] = 40;
        hints.child_g2[3] = 50; // masked off in `live_mask` -> must treat as `i32::MAX`!
        hints.live_mask = 0b0111;
        hints.len = 4;
        hints.valid = true;

        // D4 loads: site 10 -> lv=4 (b2=1), site 20 -> lv=1 (b0=1), site 30 -> lv=2 (b1=1), site 40 -> lv=4 (b2=1)
        let d4_b0 = [1u64 << 20];
        let d4_b1 = [1u64 << 30];
        let d4_b2 = [(1u64 << 10) | (1u64 << 40)];

        let base_opts = [
            BranchOption { site: 10, score: 3, impossible: false },
            BranchOption { site: 20, score: 1, impossible: false },
            BranchOption { site: 30, score: 2, impossible: false },
            BranchOption { site: 40, score: 9, impossible: false },
        ];

        // Gap-first (`tight_d4 == false`): 20 (g2=200) < 30 (g2=400) < 10 (g2=600) < 40 (masked -> MAX)
        let mut gap_opts = base_opts;
        opts_sort_s76_hints(&mut gap_opts, &hints, 0, true, false, &d4_b0, &d4_b1, &d4_b2);
        let gap_sites: Vec<u32> = gap_opts.iter().map(|o| o.site).collect();
        assert_eq!(gap_sites, vec![20, 30, 10, 40]);

        // Load-first (`tight_d4 == true`): lv=4 sites first (10 g2=600 < 40 g2=MAX), then lv=2 (30), then lv=1 (20)
        let mut load_opts = base_opts;
        opts_sort_s76_hints(&mut load_opts, &hints, 0, true, true, &d4_b0, &d4_b1, &d4_b2);
        let load_sites: Vec<u32> = load_opts.iter().map(|o| o.site).collect();
        assert_eq!(load_sites, vec![10, 40, 30, 20]);

        // 2. Verify `w29_upper_lp_at` / `w29_upper_sb_at` family-aware Option-B gates (`#905` §2.1)
        // and `effective_wdeg_min_depth` (`#905` §1) on `code_w7` (`max_row == 7` -> `max_ulp_wt == 5`).
        let code_w7 = make_full_rank_w7_circulant();
        let flags_usb = W6Flags::from_protocol_token("w25d-final+usb").expect("w25d-final+usb");
        assert!(flags_usb.w29_upper_lp && flags_usb.w29_upper_sb);
        assert!(!flags_usb.has_stateful_replay_depth(&code_w7));
        assert_eq!(flags_usb.effective_wdeg_min_depth(&code_w7, 28, false), 3);
        assert!(!flags_usb.w29_upper_lp_at(&code_w7, 1, 24)); // total 25 < 28 (Guardrail-20 off!)
        assert!(!flags_usb.w29_upper_lp_at(&code_w7, 1, 15)); // budget 15 < 16
        assert!(!flags_usb.w29_upper_lp_at(&code_w7, 6, 22)); // wt 6 > max_ulp_wt(5)
        assert!(flags_usb.w29_upper_lp_at(&code_w7, 1, 27)); // total 28 >= 28, b >= 16
        assert!(flags_usb.w29_upper_sb_at(&code_w7, 4, 24)); // wt <= 4 (max_ulp_wt - 1)
        assert!(!flags_usb.w29_upper_sb_at(&code_w7, 5, 23)); // wt = 5: +ulp only, no +usb
        assert!(flags_usb.w29_upper_lp_at(&code_w7, 5, 23));

        let flags_replay =
            W6Flags::from_protocol_token("w28-base+s2p+pd2+r2b").expect("w28-base+s2p+pd2+r2b");
        assert!(flags_replay.has_stateful_replay_depth(&code_w7));
        assert_eq!(flags_replay.effective_wdeg_min_depth(&code_w7, 22, false), 4);
        assert_eq!(flags_replay.effective_wdeg_min_depth(&code_w7, 28, false), 10);
        assert_eq!(flags_replay.effective_wdeg_min_depth(&code_w7, 36, false), 14);

        // 3. Verify 100% legacy parity (`w25d-final` defaults have all new flags `false`).
        let legacy = W6Flags::from_protocol_token("w25d-final").expect("w25d-final");
        assert!(!legacy.w29_upper_lp && !legacy.w29_upper_sb && !legacy.w29_s76_failfirst);
        assert!(!legacy.has_stateful_replay_depth(&code_w7));
        assert_eq!(legacy.effective_wdeg_min_depth(&code_w7, 36, false), 3);
    }

    #[test]
    fn test_opts_sort_exclusion_orders_by_dual_load_then_score_then_tie() {
        let mut opts = [
            BranchOption { site: 10, score: 50, impossible: false },
            BranchOption { site: 20, score: 80, impossible: false },
            BranchOption { site: 30, score: 80, impossible: false },
            BranchOption { site: 40, score: 10, impossible: false },
            BranchOption { site: 5, score: 90, impossible: false },
        ];
        // Loads: 40 -> 900, 30 -> 500, 20 -> 500, 10 -> 0, 5 -> -5 (clamped to 0).
        // Expected order: 40 (load 900), then load 500 score 80 tie (20 < 30), then load 0 (5 score 90 > 10 score 50).
        opts_sort_exclusion(&mut opts, 0, |s| match s {
            40 => 900,
            20 | 30 => 500,
            5 => -5,
            _ => 0,
        });
        let order: Vec<u32> = opts.iter().map(|o| o.site).collect();
        assert_eq!(order, vec![40, 20, 30, 5, 10]);

        // Also test > 16 path (sort_unstable_by_key).
        let mut many: Vec<BranchOption> = (0u32..20)
            .map(|s| BranchOption { site: s, score: (s % 5) as i16, impossible: false })
            .collect();
        opts_sort_exclusion(&mut many, 0, |s| if s == 17 { 1000 } else { (s / 5) as i64 * 10 });
        assert_eq!(many[0].site, 17);
        assert_eq!(many[1].site, 19); // load 30, score 4
    }

    #[test]
    fn upper_lp_stateless_below_wdeg_min_depth_preserves_w25_int_09() {
        let code = make_full_rank_w7_circulant();
        let upd2_flags = W6Flags::from_protocol_token("w28-base+s2p+upd2").expect("upd2");
        assert!(!upd2_flags.w29_upper_pd2_at(&code, 2, 21)); // W=23 Guardrail-20 off
        assert!(!upd2_flags.w29_upper_pd2_at(&code, 1, 27)); // wt=1 off
        assert_eq!(code.max_row, 7);
        assert!(upd2_flags.w29_upper_pd2_at(&code, 2, 26)); // W=28, wt=2 on
        assert!(upd2_flags.w29_upper_pd2_at(&code, 5, 23)); // W=28, wt=5 on (5*5 <= 29)
        assert!(!upd2_flags.w29_upper_pd2_at(&code, 6, 22)); // W=28, wt=6 off (5*6 > 29)
        assert!(!upd2_flags.w29_upper_pd2_at(&code, 7, 21)); // W=28, wt=7 off

        // Check that `+mlp` and `+pd2p` both use only node-local, stateless cold
        // (NOT in `has_stateful_replay_depth`, disjoint from `+ulp+usb`, active at `W >= 28`).
        let mlp_flags = W6Flags::from_protocol_token("w28-base+s2p+mlp").expect("mlp");
        let pd2p_flags = W6Flags::from_protocol_token("w28-base+s2p+pd2p").expect("pd2p");
        assert!(!mlp_flags.has_stateful_replay_depth(&code));
        assert!(!pd2p_flags.has_stateful_replay_depth(&code));
        let mut st_gate = SearchState::new(&code, 28);
        st_gate.used_bitboard_d2 = true;
        st_gate.completion_denom = 2;
        st_gate.completion_total = 40; // for b=22, 2*22 - 40 = 4 in 1..=8
        assert!(mlp_flags.w29_mid_lp_in_band(&code, &st_gate, 6, 22)); // max_ulp_wt(w=7)=5, wt=6, W=28 -> ON
        assert!(!mlp_flags.w29_mid_lp_in_band(&code, &st_gate, 5, 23)); // wt <= max_ulp_wt(5) -> OFF
        assert!(!mlp_flags.w29_mid_lp_in_band(&code, &st_gate, 6, 21)); // W=27 < 28 -> OFF
        st_gate.completion_total = 34; // gap=10 > 8 -> OFF
        assert!(!mlp_flags.w29_mid_lp_in_band(&code, &st_gate, 6, 22));
        st_gate.completion_total = 40;
        st_gate.d4_valid = true;
        assert!(!mlp_flags.w29_mid_lp_in_band(&code, &st_gate, 6, 22)); // d4_valid -> OFF
        assert!(!pd2p_flags.w29_pd2p_s23_at(&code, 2, 26)); // max_row=7 > 6 -> OFF
        let mut code_w6 = code.clone();
        code_w6.max_row = 6;
        assert!(pd2p_flags.w29_pd2p_s23_at(&code_w6, 2, 26)); // w=6, all depths wt=2, W=28 -> ON
        assert!(!pd2p_flags.w29_pd2p_s23_at(&code_w6, 2, 25)); // W=27 -> OFF

        // Check the `+s11b4` and `+s11b6` two-phase budget and `mid_pd2_even_args`.
        let mut r_wide = S11bRows::new(true, 2, 4, 16);
        assert_eq!(r_wide.enter_row(4), (true, true));
        r_wide.charge_attempt(4, true);
        assert_eq!(r_wide.wide_rows_left, 15);
        assert!(r_wide.reset_reachable(2)); // tight2 reset still reachable
        assert_eq!(r_wide.enter_row(2), (true, true));
        assert!(!r_wide.reset_reachable(2));
        let mut r_wide6 = S11bRows::new(true, 2, 6, 24);
        assert_eq!(r_wide6.enter_row(6), (true, true));
        r_wide6.charge_attempt(6, true);
        assert_eq!(r_wide6.wide_rows_left, 23);
        assert!(r_wide6.reset_reachable(2));
        assert_eq!(r_wide6.enter_row(2), (true, true));
        assert!(!r_wide6.reset_reachable(2));
        assert_eq!(mid_pd2_even_args(8, 12), (true, 1, 16, 14, 12, u8::MAX));
        assert_eq!(mid_pd2_even_args(12, 12), (true, 1, 16, 14, 12, 6));
        assert_eq!(mid_pd2_even_args(15, 12), (false, 1, 16, 14, 12, 6));
        let s14_flags =
            W6Flags::from_protocol_token("w28-base+s2p+c2b6+ck512+s11b4+s11b6+mpd2").expect("w29s16");
        assert!(!s14_flags.has_stateful_replay_depth(&code));

        for tok in [
            "w25d-final+ulp+usb+s76ff",
            "w25d-final+ulp+usb+s76ff+s18inh",
            "w28-base+s2p+s18fp",
            "w28-base+s2p+s24p",
            "w28-base+s2p+upd2+s18fp+s24p+p84",
            "w28-base+s2p+mlp+pd2p",
            "w28-base+s2p+c2b6+ck512+s11b4+mpd2",
            "w28-base+s2p+s11b6",
            "w28-base+s2p+s18ep",
            "w28-base+s2p+s18inh+s18fpl",
            "w28-base+s2p+sb2+d4p",
            "w28-base+s2p+s18hb",
            "w25d-final+w6wf",
            "w25d-final+lps18",
            "w25d-final+w6wf+lps18+ulp+usb+ulplp",
            "w25d-final+bbc",
            "w25d-final+bbc+w6wf",
            "w25d-final+bbc+bbc2",
            "w25d-final+lpprice+lpschur+lpbr+lpseed6",
            "w25d-final+pp2radar",
            "w25d-final+pp2s87",
            "w25d-final+pp2branch",
            "w25d-final+pp2",
            "w25d-final+bbcpu+bbs18",
            "w25d-final+bbc3",
            "w25d-final+bbbr",
            "w25d-final+bbck",
            "w25d-final+bbc3+bbc5",
            "w25d-final+bbschur",
            "w25d-final+bbs76fb",
            "w25d-final+bbs76full",
            "w25d-final+bbc6",
            "w25d-final+lpprice+lpcomp",
            "w28-base+lpck",
            "w28-base+s2p+bba3d2",
            "w28-base+lpbrw6",
            "w28-base+s18c24",
            "w28-base+s18fast",
            "w28-base+pp3",
            "w28-base+pp3+ppw28",
            "w28-base+bbvec",
            "w28-base+bb620a8",
            "w28-base+pw2k2",
            "w28-base+s2p+pp4cpu",
            "w28-base+s2p+pp4",
            "w28-base+lpbrwide",
            "w28-base+lpd4zmm",
            "w28-base+w6wfpace",
            "w28-base+d2zmm",
            "w28-base+bb11cpu",
            "w28-base+ppb2av",
            "w28-base+pportho",
            "w28-base+ppstall",
            "w28-base+s18cpu5",
            "w28-base+pp5",
            "w28-base+d2zmm+bb11cpu+pp5",
            "w28-base+lpbrwide+lpbrres",
            "w28-base+lpupd2",
            "w28-base+lpck+lpckk2",
            "w28-base+bb620sb",
            "w28-base+bbpd2p",
            "w28-base+bbs18g24",
            "w28-base+bb12",
            "w28-base+bb13cpu",
            "w28-base+bbd4zmm",
            "w28-base+lps18g20",
            "w28-base+lpck512",
            "w28-base+lps76w10",
            "w28-base+lp6",
            "w28-base+s18tr512",
            "w28-base+pw4k4",
            "w28-base+pppd2",
            "w28-base+pp6",
            "w30-auto",
            "w30-auto+w35sb",
            "w30-auto+w35sibfwd",
            "w30-auto+bb12",
            "w28-base+s2p+s512c+s18fp3+s24t+upd2",
            "w28-base+s2p+ulp+usb+p84+s18fp+s24p",
            "w28-base+s2p+a5hd+s18fp+s24p+p84+upd2+ulp+usb+mlp+pd2p+c2b6+ck512+s11b4+s11b6+mpd2",
        ] {
            let w6 = W6Flags::from_protocol_token(tok).expect(tok);

            let mut cfg1 = SolverConfig::default();
            cfg1.cutoff = 29;
            cfg1.threads = 1;
            cfg1.dual_sw_half_gate = true;
            cfg1.even_passes = 3;
            cfg1.even_max_attempts = 48;
            cfg1.enable_s11b_2hop = true;
            cfg1.enable_s11_w5 = true;
            cfg1.w6 = w6;

            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;

            let (wc1, proto1) = W6Protocol::build(&code, &cfg1);
            let r1 = crate::parallel::solve_problem(&wc1, &cfg1, proto1).expect("t1 solve");
            let (wc4, proto4) = W6Protocol::build(&code, &cfg4);
            let r4 = crate::parallel::solve_problem(&wc4, &cfg4, proto4).expect("t4 solve");

            assert_eq!(r1.status, crate::state::SearchStatus::Excluded, "{tok}");
            assert_eq!(r4.status, crate::state::SearchStatus::Excluded, "{tok}");
            assert_eq!(
                r1.stats.nodes, r4.stats.nodes,
                "W25-INT-09 violation under {tok}: t1={} vs t4={}",
                r1.stats.nodes, r4.stats.nodes
            );
            if tok == "w30-auto+w35sb" {
                let s1 = r1.stats.w35_bounds.as_ref().map_or(0, |w| w.sb_calls);
                let s4 = r4.stats.w35_bounds.as_ref().map_or(0, |w| w.sb_calls);
                assert!(s1 > 0, "w30-auto+w35sb must fire M5 SB at cutoff=29");
                assert_eq!(s1, s4, "w30-auto+w35sb must preserve exact sb_calls across T=1 vs T=4");
            }
            if tok == "w30-auto+w35sibfwd" {
                let s1 = r1.stats.w35_bounds.as_ref().map_or(0, |w| w.sibfwd_calls);
                let s4 = r4.stats.w35_bounds.as_ref().map_or(0, |w| w.sibfwd_calls);
                assert!(s1 > 0, "w30-auto+w35sibfwd must fire Pillar C SIBLING-FWD at cutoff=29");
                assert_eq!(s1, s4, "w30-auto+w35sibfwd must preserve exact sibfwd_calls across T=1 vs T=4");
            }
        }
    }

    #[test]
    fn replayed_siblings_propagate_the_donors_exclusions() {
        use crate::frontier_split::{FrontierCheckpointV2, FrontierRunBinding};
        use std::sync::Arc;

        let input = make_full_rank_w7_circulant();
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 29;
        cfg.threads = 1;
        cfg.dual_sw_half_gate = true;
        cfg.even_passes = 3;
        cfg.even_max_attempts = 48;
        cfg.enable_s11b_2hop = true;
        cfg.enable_s11_w5 = true;
        cfg.w6 = W6Flags::from_protocol_token("w28-base+s2p+sb2+d4p").unwrap();
        let (code, protocol) = W6Protocol::build(&input, &cfg);
        let binding = FrontierRunBinding::from_run(
            &code,
            &cfg.frontier_sector_key,
            &cfg.frontier_protocol_token,
            29,
            28,
            cfg.frontier_plan_sha256,
            &[],
        )
        .unwrap();

        // A real split in the 32-site circulant. When site 22 is excluded and
        // site 27 is selected, a satisfied check forces site 18 to stay absent.
        let prefix = [0, 1, 21, 20, 19, 29, 25, 7, 2, 4, 11, 16];
        let task = |skipped: &[u32], remaining: &[u32], mark| WorkTask {
            selected: vec![0, 1, 21, 20, 25, 7, 11],
            blocked: [prefix.as_slice(), skipped].concat(),
            sibling_scan_start: mark,
            pending_options: Some(
                remaining
                    .iter()
                    .map(|&site| BranchOption {
                        site,
                        score: 0,
                        impossible: false,
                    })
                    .collect(),
            ),
            root_effective_w: 28,
            frame_budget: Some(21),
            frontier_id: u32::MAX,
            lp_price_ckpt: None,
            escalation_tier: 0,
        };
        let run = |tasks| {
            let mut cfg = cfg.clone();
            cfg.resume_frontier_loaded = Some(Arc::new(FrontierCheckpointV2 {
                binding: binding.clone(),
                parent_nodes_done: 0,
                completed_stats: SolverStats::default(),
                remaining_tasks: tasks,
                artifact_sha256_hex: String::new(),
            }));
            let result = crate::parallel::solve_problem(&code, &cfg, protocol.clone()).unwrap();
            assert_eq!(result.status, crate::state::SearchStatus::Excluded);
            result.stats.nodes
        };
        let mark = prefix.len();
        let together = run(vec![task(&[], &[22, 27], mark)]);
        let left = run(vec![task(&[], &[22], mark)]);
        assert_eq!(together - left, 1, "the last child must prune at entry");
        // Exercise the live donor mark and the fallback for saved frontiers.
        for start in [mark, 0] {
            assert_eq!(run(vec![task(&[22], &[27], start)]), together - left);
        }
    }

    #[test]
    fn w29_lp1a_soundness_and_5tier_parity() {
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;
        use crate::simd::IsaLevel;
        use crate::state::SearchStatus;

        let mk_circ = |label: &str, n: usize, shifts: &[usize]| {
            let checks: Vec<qedist_core::algebra::BitVec> = (0..n)
                .map(|i| {
                    let mut r: Vec<usize> = shifts.iter().map(|&s| (i + s) % n).collect();
                    r.sort_unstable();
                    qedist_core::algebra::BitVec::from_support(n, &r).expect("bv")
                })
                .collect();
            let gen: Vec<usize> = (0..n).map(|q| (q + 1) % n).collect();
            let prob = SectorProblem {
                label: label.to_string(),
                sector: Sector::X,
                n,
                checks,
                stabilizers: Vec::new(),
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: vec![gen],
            };
            CsrCode::from_sector_problem(&prob).expect("csr")
        };

        let mut tiers = vec![IsaLevel::Scalar];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("popcnt") {
            tiers.push(IsaLevel::Popcnt);
            if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
                tiers.push(IsaLevel::PopcntBmi2);
                if std::is_x86_feature_detected!("avx2") {
                    tiers.push(IsaLevel::Avx2);
                    if std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512vpopcntdq")
                    {
                        tiers.push(IsaLevel::Avx512Vpopcntdq);
                    }
                }
            }
        }

        let code_w6 = mk_circ("lp1a_w6_n20", 20, &[0, 1, 2, 5, 7, 11]);
        let code_w10 = mk_circ("lp1a_w10_n24", 24, &[0, 1, 2, 3, 5, 7, 11, 13, 17, 19]);
        assert_eq!(code_w6.max_row, 6);
        assert_eq!(code_w10.max_row, 10);

        let cases: &[(&CsrCode, &str, usize, SearchStatus)] = &[
            (&code_w6, "w25d-final+w6wf", 3, SearchStatus::Excluded),
            (&code_w6, "w25d-final+w6wf", 4, SearchStatus::Witness),
            (&code_w10, "w25d-final+lps18", 7, SearchStatus::Excluded),
            (&code_w10, "w25d-final+lps18", 8, SearchStatus::Witness),
        ];

        for &(code, tok, cutoff, want_status) in cases {
            let mut base_cfg = SolverConfig::default();
            base_cfg.cutoff = cutoff;
            base_cfg.threads = 1;
            base_cfg.dual_sw_half_gate = true;
            base_cfg.even_passes = 3;
            base_cfg.even_max_attempts = 48;
            base_cfg.enable_s11b_2hop = true;
            base_cfg.enable_s11_w5 = true;
            base_cfg.w6 = W6Flags::from_protocol_token("w25d-final").expect("w25d-final");
            let (bwc, bproto) = W6Protocol::build(code, &base_cfg);
            let br = crate::parallel::solve_problem(&bwc, &base_cfg, bproto).expect("base");
            assert_eq!(br.status, want_status, "base {tok} cutoff={cutoff}");

            let mut cfg1 = base_cfg.clone();
            cfg1.w6 = W6Flags::from_protocol_token(tok).expect(tok);
            let mut ref_nodes = None;
            for &isa in &tiers {
                let mut c = cfg1.clone();
                c.force_isa = Some(isa);
                let (wc, proto) = W6Protocol::build(code, &c);
                let res = crate::parallel::solve_problem(&wc, &c, proto).expect("tier solve");
                assert_eq!(res.status, want_status, "{tok} cutoff={cutoff} isa={isa:?}");
                if let Some(rn) = ref_nodes {
                    assert_eq!(
                        res.stats.nodes, rn,
                        "5-tier node drift under {tok} cutoff={cutoff} isa={isa:?}"
                    );
                } else {
                    ref_nodes = Some(res.stats.nodes);
                }
            }

            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let (wc4, proto4) = W6Protocol::build(code, &cfg4);
            let r4 = crate::parallel::solve_problem(&wc4, &cfg4, proto4).expect("t4 solve");
            assert_eq!(r4.status, want_status, "t4 {tok} cutoff={cutoff}");
            if want_status == SearchStatus::Excluded {
                assert_eq!(
                    r4.stats.nodes,
                    ref_nodes.unwrap(),
                    "W25-INT-09 t1!=t4 under {tok} cutoff={cutoff}"
                );
            }
        }
    }

    #[test]
    fn w30c_bb2_and_lp1b_soundness_steal_and_5tier_parity() {
        use crate::simd::IsaLevel;
        use crate::state::SearchStatus;
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;

        let mk_circ = |label: &str, n: usize, shifts: &[usize]| {
            let checks: Vec<BitVec> = (0..n)
                .map(|i| {
                    let mut r: Vec<usize> = shifts.iter().map(|&s| (i + s) % n).collect();
                    r.sort_unstable();
                    BitVec::from_support(n, &r).expect("bv")
                })
                .collect();
            let gen: Vec<usize> = (0..n).map(|q| (q + 1) % n).collect();
            let prob = SectorProblem {
                label: label.to_string(),
                sector: Sector::X,
                n,
                checks,
                stabilizers: Vec::new(),
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: vec![gen],
            };
            CsrCode::from_sector_problem(&prob).expect("csr")
        };

        let mut tiers = vec![IsaLevel::Scalar];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("popcnt") {
            tiers.push(IsaLevel::Popcnt);
            if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
                tiers.push(IsaLevel::PopcntBmi2);
                if std::is_x86_feature_detected!("avx2") {
                    tiers.push(IsaLevel::Avx2);
                    if std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512vpopcntdq")
                    {
                        tiers.push(IsaLevel::Avx512Vpopcntdq);
                    }
                }
            }
        }

        let code_w6 = mk_circ("w30c_w6_n20", 20, &[0, 1, 2, 5, 7, 11]);
        let code_w10 = mk_circ("w30c_w10_n24", 24, &[0, 1, 2, 3, 5, 7, 11, 13, 17, 19]);
        let cases: &[(&CsrCode, &str, usize, SearchStatus)] = &[
            (&code_w6, "w25d-final+bbc+bbc2", 3, SearchStatus::Excluded),
            (&code_w6, "w25d-final+bbc+bbc2", 4, SearchStatus::Witness),
            (
                &code_w6,
                "w25d-final+lpprice+lpschur+lpbr+lpseed6",
                3,
                SearchStatus::Excluded,
            ),
            (
                &code_w6,
                "w25d-final+lpprice+lpschur+lpbr+lpseed6",
                4,
                SearchStatus::Witness,
            ),
            (
                &code_w10,
                "w25d-final+lpprice+lpschur+lpbr+lpseed6",
                7,
                SearchStatus::Excluded,
            ),
            (
                &code_w10,
                "w25d-final+lpprice+lpschur+lpbr+lpseed6",
                8,
                SearchStatus::Witness,
            ),
        ];

        for &(code, tok, cutoff, want_status) in cases {
            let mut base_cfg = SolverConfig::default();
            base_cfg.cutoff = cutoff;
            base_cfg.threads = 1;
            base_cfg.dual_sw_half_gate = true;
            base_cfg.even_passes = 3;
            base_cfg.even_max_attempts = 48;
            base_cfg.enable_s11b_2hop = true;
            base_cfg.enable_s11_w5 = true;
            base_cfg.w6 = W6Flags::from_protocol_token(tok).expect(tok);

            let mut ref_nodes: Option<u64> = None;
            for &tier in &tiers {
                let mut cfg = base_cfg.clone();
                cfg.force_isa = Some(tier);
                let (wc, proto) = W6Protocol::build(code, &cfg);
                let res = crate::parallel::solve_problem(&wc, &cfg, proto).expect("tier solve");
                assert_eq!(res.status, want_status, "{tok} tier={tier:?} cutoff={cutoff}");
                if let Some(rn) = ref_nodes {
                    if want_status == SearchStatus::Excluded {
                        assert_eq!(
                            res.stats.nodes, rn,
                            "5-tier node mismatch {tok} tier={tier:?} cutoff={cutoff}"
                        );
                    }
                } else {
                    ref_nodes = Some(res.stats.nodes);
                }
            }

            for threads in [4usize, 8] {
                let mut cfg_mt = base_cfg.clone();
                cfg_mt.threads = threads;
                let (wc_mt, proto_mt) = W6Protocol::build(code, &cfg_mt);
                let r_mt =
                    crate::parallel::solve_problem(&wc_mt, &cfg_mt, proto_mt).expect("mt solve");
                assert_eq!(r_mt.status, want_status, "t={threads} {tok} cutoff={cutoff}");
                if want_status == SearchStatus::Excluded {
                    assert_eq!(
                        r_mt.stats.nodes,
                        ref_nodes.unwrap(),
                        "W25-INT-09 t1!=t{threads} under {tok} cutoff={cutoff}"
                    );
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod d2_width12_queries {
    use super::*;

    fn next(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[inline(always)]
    fn fixed(hr: &[u16], bits: &[u64; 12]) -> (bool, i32, u32) {
        (
            fixed_any_hit_8_10(hr, bits),
            fixed_col_at_most_one_8_10(hr, bits),
            fixed_popcnt_8_10(hr, bits),
        )
    }

    macro_rules! fixed_tier {
        ($name:ident, $features:literal) => {
            #[target_feature(enable = $features)]
            unsafe fn $name(hr: &[u16], bits: &[u64; 12]) -> (bool, i32, u32) {
                fixed(hr, bits)
            }
        };
    }

    fixed_tier!(pop, "popcnt");
    fixed_tier!(bmi, "popcnt,bmi1,bmi2");
    fixed_tier!(avx, "avx2,popcnt,bmi1,bmi2");

    #[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    unsafe fn mask(hr: &[u16], len: usize, bits: &[u64; 12]) -> u16 {
        use core::arch::x86_64::_mm512_set1_epi64;
        unsafe {
            let (lo, hi) = zmm12_16_words(bits);
            zmm12_16_hit_mask_8_10(hr, len, bits, lo, hi, _mm512_set1_epi64(1), false)
        }
    }

    #[test]
    fn shuffled_rows_match_dense_intersections() {
        let has_pop = std::is_x86_feature_detected!("popcnt");
        let has_bmi = has_pop
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2");
        let has_avx = has_bmi && std::is_x86_feature_detected!("avx2");
        let has_z = has_avx
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vpopcntdq");

        let mut rng = 0x6ac1_4ef3_129b_708du64;
        for trial in 0..2048 {
            let n = match trial % 4 {
                0 => 12 * 64 - 1,
                1 => 11 * 64,
                _ => 8 * 64 + next(&mut rng) as usize % (4 * 64),
            };
            let slot = if trial % 2 == 0 { 8 } else { 10 };
            let len = 6 + next(&mut rng) as usize % (slot - 5);
            let mut hr = [n as u16; 10];
            let mut dense = [0u64; 12];
            for h in &mut hr[..len] {
                loop {
                    let u = next(&mut rng) as usize % n;
                    let bit = 1u64 << (u & 63);
                    if dense[u >> 6] & bit == 0 {
                        dense[u >> 6] |= bit;
                        *h = u as u16;
                        break;
                    }
                }
            }

            let mut bits = [0u64; 12];
            for word in &mut bits {
                *word = next(&mut rng) & next(&mut rng);
            }
            for u in n..12 * 64 {
                bits[u >> 6] &= !(1u64 << (u & 63));
            }

            let hits: Vec<_> = (0..n)
                .filter(|&u| dense[u >> 6] & bits[u >> 6] & (1u64 << (u & 63)) != 0)
                .collect();
            let col = match hits.as_slice() {
                [] => -1,
                [u] => *u as i32,
                _ => -2,
            };
            let expected = (!hits.is_empty(), col, hits.len() as u32);
            let scan_len = if slot == 10 && trial & 2 != 0 { len } else { slot };
            let queried = &hr[..scan_len];

            assert_eq!(fixed(queried, &bits), expected);
            if has_pop {
                assert_eq!(unsafe { pop(queried, &bits) }, expected);
            }
            if has_bmi {
                assert_eq!(unsafe { bmi(queried, &bits) }, expected);
            }
            if has_avx {
                assert_eq!(unsafe { avx(queried, &bits) }, expected);
            }
            if has_z {
                let mut expected_mask = 0u16;
                for (i, &u) in queried.iter().enumerate() {
                    if hits.contains(&(u as usize)) {
                        expected_mask |= 1u16 << i;
                    }
                }
                assert_eq!(unsafe { mask(&hr[..slot], scan_len, &bits) }, expected_mask);
            }
        }
    }
}

#[cfg(test)]
mod w30i_d2_bb10_bb11_pp5_tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn bb10_d2_collect_hits_exhaustive_8bit_and_lazy_planes() {
        // Exhaustive 256-mask test for `d2_collect_hits` vs scalar loop (incl. overflow & sort).
        let hr: [u16; 8] = [511, 12, 300, 12, 700, 64, 63, 0];
        for cap in [1usize, 2, 4, 8] {
            for order_as_dense in [false, true] {
                for mask in 0u16..256 {
                    let mut got = [0u16; 16];
                    let mut got_n = 0usize;
                    let got_tm = d2_collect_hits(&hr, mask, cap, order_as_dense, &mut got, &mut got_n);

                    let mut want = [0u16; 16];
                    let mut want_n = 0usize;
                    let mut want_tm = false;
                    for i in 0..8 {
                        if (mask >> i) & 1 != 0 {
                            if want_n >= cap {
                                want_tm = true;
                                break;
                            }
                            want[want_n] = hr[i];
                            want_n += 1;
                        }
                    }
                    if order_as_dense && !want_tm && want_n > 1 {
                        want[..want_n].sort_unstable();
                    }
                    assert_eq!((got_tm, got_n, &got[..got_n]), (want_tm, want_n, &want[..want_n]));
                }
            }
        }

        // Lazy `d2_trial_ge2` + `d2_ready_ge1` equivalence across 12 and 16 words.
        let mut base_g1_12 = [0u64; 12];
        let mut base_g2_12 = [0u64; 12];
        base_g1_12[0] = 0b1010_0101;
        base_g1_12[11] = 1u64 << 62;
        base_g2_12[0] = 0b0000_0100;
        let sites: [u16; 8] = [0, 2, 5, 7, 766, 767, 767, 767];
        let live = D2Live { sites: &sites, mask: 0b01_0111 }; // sites 0,2,5,766
        let t_g2 = d2_trial_ge2(&base_g1_12, &base_g2_12, live, D2_EMPTY);
        let mut slot = None;
        let t_g1 = *d2_ready_ge1(&mut slot, &base_g1_12, live);

        let mut ref_g1 = base_g1_12;
        let mut ref_g2 = base_g2_12;
        for &q in &[0usize, 2, 5, 766] {
            let bit = 1u64 << (q & 63);
            ref_g2[q >> 6] |= ref_g1[q >> 6] & bit;
            ref_g1[q >> 6] |= bit;
        }
        assert_eq!(t_g1, ref_g1);
        assert_eq!(t_g2, ref_g2);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bb11_hit_matches_scalar_at_word_and_slot_boundaries() {
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vpopcntdq")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("popcnt"))
        {
            return;
        }
        let mut bits12 = [0u64; 12];
        let mut bits16 = [0u64; 16];
        for &pos in &[0usize, 63, 64, 511, 512, 766] {
            bits12[pos >> 6] |= 1u64 << (pos & 63);
            bits16[pos >> 6] |= 1u64 << (pos & 63);
        }
        bits16[15] |= 1u64 << 62; // pos 1022
        let cases: [&[u16]; 5] = [
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[1, 2, 3, 4, 5, 6, 7, 63],
            &[1, 2, 3, 4, 5, 6, 7, 512, 9, 10],
            &[1, 2, 3, 4, 5, 6, 7, 8, 766, 10],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 766],
        ];
        unsafe {
            let (lo12, hi12) = zmm12_16_words(&bits12);
            let (lo16, hi16) = zmm12_16_words(&bits16);
            for sites in cases {
                let want12 = sites.iter().any(|&s| (bits12[s as usize >> 6] >> (s & 63)) & 1 != 0);
                let got12 = bb11_any_hit(sites, &bits12, lo12, hi12);
                assert_eq!(got12, want12);
                let want16 = sites.iter().any(|&s| (bits16[s as usize >> 6] >> (s & 63)) & 1 != 0);
                let got16 = bb11_any_hit(sites, &bits16, lo16, hi16);
                assert_eq!(got16, want16);
            }
            let s16 = [1u16, 2, 3, 4, 5, 6, 7, 8, 9, 1022];
            assert!(bb11_any_hit(&s16, &bits16, lo16, hi16));
        }
    }

    #[test]
    fn pp5_fifo_roundtrip_and_actual_bucket_restore_and_minc() {
        // 1. Synthetic FIFO roundtrip.
        let deg = [2usize, 1, 2, 3, 1];
        let ov = [0usize, 1, 1, 0, 1];
        let m = 6;
        let mut head = [-1i32; 4];
        let mut tail = [-1i32; 4];
        let mut next = [-77i32; 10];
        pp5_begin(&mut tail, &mut next, m);
        for (slot, &d) in deg.iter().enumerate() {
            pp5_push(&mut tail, &mut next, d, slot);
        }
        pp5_heads(&mut head, &next, m);
        let saved = (head, tail, next);
        // Re-link by ov.
        pp5_begin(&mut tail, &mut next, m);
        let mut first = 4usize;
        for d in 1..4 {
            let mut k = saved.0[d];
            while k >= 0 {
                let slot = k as usize;
                k = saved.2[slot];
                pp5_push(&mut tail, &mut next, ov[slot], slot);
                first = first.min(ov[slot]);
            }
        }
        pp5_heads(&mut head, &next, m);
        assert_eq!(first, 0);
        assert_eq!(head, [0, 1, -1, -1]);
        assert_eq!(&next[..5], &[3, 4, -1, -1, 2]);
        assert_eq!(next[5], -77);

        // 2. Real `CsrCode` + `SearchState` actual bucket roundtrip (SINGLE=true & false).
        let n = 16usize;
        let rows = vec![
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![0, 2, 4, 6, 8, 10, 12, 14],
            vec![1, 3, 5, 7, 9, 11, 13, 15],
            vec![0, 1, 8, 9, 10, 11, 12, 13],
            vec![2, 3, 4, 5, 14, 15],
        ];
        let checks = rows
            .iter()
            .map(|sup| BitVec::from_support(n, sup).unwrap())
            .collect();
        let prob = SectorProblem {
            label: "pp5_bkt".into(),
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
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 10);
        st.flip_add(&code, 0, false);
        st.block_site(&code, 1);
        // Build initial buckets identically to `prepare_node`.
        let nb = code.max_row + 1;
        pp5_begin(&mut st.tail[..nb], &mut st.next, code.m);
        let mut cnt = 0usize;
        let mut minavail = nb;
        let mut best = 0usize;
        for r in 0..code.m {
            if st.unsatisfied(r) {
                let d = st.avail_word(&code, r).count_ones() as usize;
                st.ids[cnt] = r as u32;
                pp5_push(&mut st.tail[..nb], &mut st.next, d, cnt);
                if d < minavail {
                    minavail = d;
                    best = r;
                }
                cnt += 1;
            }
        }
        pp5_heads(&mut st.head[..nb], &st.next, code.m);
        st.unsat_count = cnt;
        st.minavail = minavail;
        st.best_check = best;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = 0b0000_0000_0011_1100;
        let snap = (
            st.head[..nb].to_vec(),
            st.tail[..nb].to_vec(),
            st.next.clone(),
            st.ids[..cnt].to_vec(),
            st.minavail,
            st.best_check,
        );
        let first_ov = rebucket_unsat_avoid_b2(&code, &mut st, cnt, minavail);
        assert!(first_ov <= code.max_row);
        restore_unsat_degree_buckets::<true>(&code, &mut st, cnt);
        assert_eq!(st.head[..nb], snap.0[..]);
        assert_eq!(st.tail[..nb], snap.1[..]);
        assert_eq!(st.next, snap.2);
        assert_eq!(st.ids[..cnt], snap.3[..]);
        assert_eq!(st.minavail, snap.4);
        assert_eq!(st.best_check, snap.5);

        // 3. `best_minc_avoid_b2` prefers `(ov_b2 ASC, c1 ASC, input_order)`.
        let ge1 = [0b01101u64];
        let b2 = [0b00011u64];
        let free = [0b11111u64];
        let mc_rows = vec![vec![0, 1], vec![0, 2], vec![0, 3], vec![0, 4]];
        let mc_prob = SectorProblem {
            label: "pp5_minc".into(),
            sector: Sector::X,
            n: 8,
            checks: mc_rows
                .iter()
                .map(|s| BitVec::from_support(8, s).unwrap())
                .collect(),
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let mc_code = CsrCode::from_sector_problem(&mc_prob).unwrap();
        assert_eq!(best_minc_avoid_b2(&mc_code, &ge1, &b2, &free, &[0, 2, 1]), 2);
        assert_eq!(best_minc_avoid_b2(&mc_code, &ge1, &b2, &free, &[0, 1, 2]), 1);
        assert_eq!(best_minc_avoid_b2(&mc_code, &ge1, &b2, &free, &[0, 2, 1, 3]), 3);
    }

    #[test]
    fn d2zmm_and_ppb2av_compose_with_materialized_ge1() {
        // Compositional regression guard (`#1306` #1): simultaneously enabling `+d2zmm` (lazy `t_ge1`)
        // and `+ppb2av` (`best_minc_avoid_b2` reading `t_ge1`) must match non-`+d2zmm` `+ppb2av` bit-for-bit!
        let n = 640usize;
        let m = 256usize;
        let mut rng = 0x51a7_29c3_8f4d_102bu64;
        let mut next_u = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut checks = Vec::with_capacity(m);
        for r in 0..m {
            let mut sup = Vec::with_capacity(8);
            let mut x = (r * 7) % n;
            while sup.len() < 8 {
                if !sup.contains(&x) {
                    sup.push(x);
                }
                x = (x + 1 + (next_u() as usize % 37)) % n;
            }
            sup.sort_unstable();
            checks.push(BitVec::from_support(n, &sup).unwrap());
        }
        let prob = SectorProblem {
            label: "comp_d2zmm_ppb2av".into(),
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
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        assert_eq!(code.dense_w, 12);
        assert_eq!(code.hr_fixed_slot, 8);
        let mk_st = || {
            let mut st = SearchState::new(&code, 20);
            for q in [0usize, 13, 77, 199] {
                st.flip_add(&code, q, false);
            }
            let nb = code.max_row + 1;
            pp5_begin(&mut st.tail[..nb], &mut st.next, code.m);
            let mut cnt = 0usize;
            for r in 0..code.m {
                if st.unsatisfied(r) {
                    let d = st.avail_word(&code, r).count_ones() as usize;
                    st.ids[cnt] = r as u32;
                    pp5_push(&mut st.tail[..nb], &mut st.next, d, cnt);
                    cnt += 1;
                }
            }
            pp5_heads(&mut st.head[..nb], &st.next, code.m);
            st.unsat_count = cnt;
            st.d4_scratch.ensure_words(code.n_words);
            for w in 0..code.n_words {
                st.d4_scratch.b2[w] = 0x5555_5555_5555_5555u64;
            }
            st.s18_avoid_b2 = true;
            st
        };
        let mut st_ref = mk_st();
        let mut st_zmm = mk_st();
        let mut tot_ref = 0i64;
        let mut tot_zmm = 0i64;
        let isa = if cfg!(target_arch = "x86_64") {
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512vpopcntdq")
                    && std::is_x86_feature_detected!("avx2")
                {
                    IsaLevel::Avx512Vpopcntdq
                } else {
                    IsaLevel::Scalar
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                IsaLevel::Scalar
            }
        } else {
            IsaLevel::Scalar
        };
        let cnt_ref = st_ref.unsat_count as i64;
        let cnt_zmm = st_zmm.unsat_count as i64;
        let p_ref = even_bound_d2_dispatch::<true, 12, false>(
            &code, &mut st_ref, 16, cnt_ref, 1, 8, 2, 32, true, true, true, true,
            false, true, false, true, (30, 96, 12, 1 | 4 | 8), &mut tot_ref, isa,
        );
        let p_zmm = even_bound_d2_dispatch::<true, 12, false>(
            &code, &mut st_zmm, 16, cnt_zmm, 1, 8, 2, 32, true, true, true, true,
            false, true, false, true, (30, 96, 12, 1 | 4 | 8 | 128), &mut tot_zmm, isa,
        );
        assert_eq!(p_ref, p_zmm);
        assert_eq!(tot_ref, tot_zmm);
        assert_eq!(st_ref.load_ge1, st_zmm.load_ge1);
        assert_eq!(st_ref.load_ge2, st_zmm.load_ge2);
    }

    #[test]
    fn bb12_probe_mode5_policy_and_w30_auto_thread_shard_invariance() {
        // Overflow-safe `probe_runs_frac2` boundary & `bb12_even_args`.
        assert!(!probe_runs_frac2(0, 10, 20));
        assert!(probe_runs_frac2(0, 11, 20));
        assert!(probe_runs_frac2(1, 1, 20));
        assert!(probe_runs_frac2(5, 1, 20));
        assert!(!probe_runs_frac2(4, 1, 20));
        assert!(!probe_runs_frac2(0, usize::MAX / 2, usize::MAX));
        assert_eq!(bb12_even_args(42, true), (true, 1, 12, 24, 10, 4));
        assert_eq!(bb12_even_args(43, true), (false, 1, 12, 24, 10, 4));
        assert_eq!(bb12_even_args(10, false), (false, 1, 12, 24, 10, 4));
        let mut called = false;
        let mut opt = Some(&mut called);
        assert!(record_even_call(&mut opt, true));
        assert!(called);

        // `#1324`: `w30-auto` resolved flags are identical across thread counts & shard indices
        // (and `nodes(T=4) == nodes(T=1)` on `w30-auto`!).
        let checks = vec![
            BitVec::from_support(12, &[0, 1, 2, 3, 4, 5]).unwrap(),
            BitVec::from_support(12, &[2, 3, 6, 7, 8, 9]).unwrap(),
            BitVec::from_support(12, &[4, 5, 8, 9, 10, 11]).unwrap(),
            BitVec::from_support(12, &[0, 1, 6, 7, 10, 11]).unwrap(),
        ];
        let prob = SectorProblem {
            label: "w30_auto_det".into(),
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
        let facts = crate::w6_flags::W30AutoFacts::from_sector_problem(&prob);
        let f_t1 = crate::w6_flags::W6Flags::w30_auto_resolve("w30-auto", Some(facts), 0).unwrap();
        let f_t4 = crate::w6_flags::W6Flags::w30_auto_resolve("w30-auto", Some(facts), 0).unwrap();
        assert_eq!(f_t1, f_t4);
        assert!(f_t1.w30_auto && f_t1.w29_pp4_dscat && f_t1.w29_bb13_cpu);

        let mut cfg1 = SolverConfig::default();
        cfg1.threads = 1;
        cfg1.cutoff = 1;
        let mut cfg4 = cfg1.clone();
        cfg4.threads = 4;
        let mut cfg_s0 = cfg1.clone();
        cfg_s0.shard_total = Some(2);
        cfg_s0.shard_index = Some(0);
        let mut cfg_s1 = cfg1.clone();
        cfg_s1.shard_total = Some(2);
        cfg_s1.shard_index = Some(1);
        let r1 = crate::protocols::run_sector_problem_by_name("w30-auto", &prob, &cfg1).unwrap();
        let r4 = crate::protocols::run_sector_problem_by_name("w30-auto", &prob, &cfg4).unwrap();
        assert_eq!(r1.status, crate::state::SearchStatus::Excluded);
        assert_eq!(r4.status, crate::state::SearchStatus::Excluded);
        assert_eq!(r1.stats.nodes, r4.stats.nodes);
        let rs0 = crate::protocols::run_sector_problem_by_name("w30-auto", &prob, &cfg_s0).unwrap();
        let rs1 = crate::protocols::run_sector_problem_by_name("w30-auto", &prob, &cfg_s1).unwrap();
        assert_eq!(rs0.status, crate::state::SearchStatus::Excluded);
        assert_eq!(rs1.status, crate::state::SearchStatus::Excluded);

        cfg1.cutoff = 2;
        cfg_s0.cutoff = 2;
        cfg_s1.cutoff = 2;
        let rf = crate::protocols::run_sector_problem_by_name("w30-auto", &prob, &cfg1).unwrap();
        let rf0 = crate::protocols::run_sector_problem_by_name("w30-auto", &prob, &cfg_s0).unwrap();
        let rf1 = crate::protocols::run_sector_problem_by_name("w30-auto", &prob, &cfg_s1).unwrap();
        assert_eq!(rf.status, crate::state::SearchStatus::Witness);
        assert!(
            rf0.status == crate::state::SearchStatus::Witness
                || rf1.status == crate::state::SearchStatus::Witness
        );
    }

    #[test]
    fn test_w11_g7_rc_forced_restart_witness_prune_and_rollback() {
        // Wave-11 `G7` (`#242` Guard #1): verify all 4 mandatory invariants of
        // `apply_w35_forced_ones_restart`:
        // (1) `block_site` clears forced `q` from `free_mask` strictly BEFORE `flip_add` (#1a),
        // (2) explicit `sw == 0` nontrivial witness returns `Witness` & stores `state.found` (#1b),
        // (3) explicit `sw == 0` trivial stabilizer returns `Prune(Coset)` (#1b),
        // (4) blocked/budget/bad contradiction returns `Prune`, bumps `prefix_dep_events` +
        //     `hom_dep_events`, and preserves `w35_forced_ones_buf` capacity (0 realloc, #1c)!
        // 4-qubit code: 2 checks `{0,1}`, `{2,3}`; 1 stabilizer `{0,1}`; logical `{2,3}`!
        // Kernel = {0000, 1100 (trivial stab), 0011 (nontrivial logical), 1111 (nontrivial logical)}.
        let prob = SectorProblem {
            label: "w11_g7_forced_ut".into(),
            sector: Sector::X,
            n: 4,
            checks: vec![
                BitVec::from_support(4, &[0, 1]).unwrap(),
                BitVec::from_support(4, &[2, 3]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(4, &[0, 1]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 4;
        cfg.use_coset_pruning = true;

        // Case A: Start with q=2 selected (check {2,3} odd), force q=3 -> sw==0 nontrivial witness!
        let mut st = SearchState::new(&code, 4);
        st.reset(&code);
        st.w35_forced_ones_buf.reserve(8);
        let init_cap = st.w35_forced_ones_buf.capacity();
        st.block_site(&code, 2);
        st.flip_add(&code, 2, true);
        st.w35_forced_ones_buf.push(3);
        st.w35_forced_ones_hom = false;
        st.w35_forced_ones_pdep = true;
        let (mut wt, mut budget) = (1usize, 3usize);
        let out_a = apply_w35_forced_ones_restart(&code, &cfg, &mut st, 4, &mut wt, &mut budget);
        assert_eq!(out_a, W35ForcedOnesOutcome::Witness);
        assert!(st.found.is_some(), "#242 #1b: sw==0 nontrivial forced completion must store witness");
        assert_eq!(st.found.as_ref().unwrap().support, vec![2, 3]);
        assert_eq!((st.free_mask[0] >> 3) & 1, 0, "#242 #1a: forced site 3 must be cleared in free_mask");
        assert_eq!(st.prefix_dep_events, 1);
        assert_eq!(st.hom_dep_events, 0);
        assert!(st.w35_forced_ones_buf.is_empty());
        assert_eq!(st.w35_forced_ones_buf.capacity(), init_cap, "#242 #1c: zero-alloc buffer restore");

        // Case B: Start with q=0 selected (check {0,1} odd), force q=1 -> sw==0 trivial stabilizer -> Prune(Coset)!
        st.reset(&code);
        st.found = None;
        cfg.use_coset_pruning = false; // disable bad>0 so we reach the explicit sw==0 trivial branch!
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);
        st.w35_forced_ones_buf.push(1);
        st.w35_forced_ones_hom = true;
        st.w35_forced_ones_pdep = true;
        let (mut wt_b, mut bud_b) = (1usize, 3usize);
        let out_b = apply_w35_forced_ones_restart(&code, &cfg, &mut st, 4, &mut wt_b, &mut bud_b);
        assert_eq!(out_b, W35ForcedOnesOutcome::Prune(PruneReason::Coset));
        assert!(st.found.is_none());
        assert!(st.hom_dep_events >= 1 && st.prefix_dep_events >= 1);

        // Case C: Forced site already blocked -> Prune(Fractional) + pdep bump + buffer restored!
        st.reset(&code);
        st.block_site(&code, 3);
        st.w35_forced_ones_buf.push(3);
        st.w35_forced_ones_pdep = true;
        let (mut wt_c, mut bud_c) = (0usize, 2usize);
        let prev_pdep = st.prefix_dep_events;
        let out_c = apply_w35_forced_ones_restart(&code, &cfg, &mut st, 4, &mut wt_c, &mut bud_c);
        assert_eq!(out_c, W35ForcedOnesOutcome::Prune(PruneReason::Fractional));
        assert!(st.prefix_dep_events > prev_pdep);
        assert!(st.w35_forced_ones_buf.is_empty());
        assert_eq!(st.w35_forced_ones_buf.capacity(), init_cap);

        // Case D: Forced site leaves sw > 0 and budget > 0 -> Restart + prep_restart = true!
        st.reset(&code);
        st.w35_forced_ones_buf.push(2);
        let (mut wt_d, mut bud_d) = (0usize, 3usize);
        let out_d = apply_w35_forced_ones_restart(&code, &cfg, &mut st, 4, &mut wt_d, &mut bud_d);
        assert_eq!(out_d, W35ForcedOnesOutcome::Restart);
        assert!(st.prep_restart);
        assert_eq!(wt_d, 1);
        assert_eq!(bud_d, 2);
        assert_eq!((st.free_mask[0] >> 2) & 1, 0);
        assert!(st.selected.get(2));
    }

    #[test]
    fn w4_sb_rollback_isolation_preserves_parent_ids_and_finds_singleton() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;
        use crate::protocols::w6::W6Protocol;
        use crate::simd::IsaLevel;
        use crate::state::SearchStatus;
        use crate::W6Flags;

        // Rollback regression (`q^b^c=1, q^d=0`, with `d` blocked).
        let prob = SectorProblem {
            label: "blocked_site_rollback".to_string(),
            sector: Sector::X,
            n: 5,
            checks: vec![
                BitVec::from_support(5, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(5, &[1, 4]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 15;
        cfg.use_coset_pruning = false;
        cfg.w6 = W6Flags::from_protocol_token("w28-base+w35sb").unwrap();

        let mut st = SearchState::new(&code, 15);
        st.reset(&code);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);
        st.block_site(&code, 4);
        st.ids[0] = 0;
        st.unsat_count = 1;
        restore_unsat_degree_buckets::<true>(&code, &mut st, 1);
        st.used_bitboard_d2 = true;
        st.load_ge1[0] = 0b01110;
        st.load_ge2[0] = 0b00010;
        st.completion_total = 2;
        st.completion_denom = 2;
        st.d4_valid = true;
        st.probe_d2_mode = 0;

        let mut best = 0usize;
        let act = try_w35_strong_branch(
            &code,
            &cfg,
            &mut st,
            1,
            14,
            &mut best,
            3,
            1,
            IsaLevel::Scalar,
            false,
        );
        assert!(matches!(act, W35SbAction::Restart));
        assert_eq!(st.unsat_count, 1);
        assert_eq!(st.ids[0], 0, "parent ids[0] must remain row 0 (never child's row 1!)");
        assert_eq!(st.probe_d2_mode, 0);
        assert!(st.used_bitboard_d2);
        assert_eq!(st.load_ge1[0], 0b01110);
        assert_eq!(st.load_ge2[0], 0b00010);
        assert!(st.d4_valid);
        assert_eq!((st.free_mask[0] >> 1) & 1, 0);
        assert_eq!((st.free_mask[0] >> 2) & 1, 1);

        for tok in ["w28-base", "w28-base+w35sb"] {
            let mut c = SolverConfig::default();
            c.cutoff = 2;
            c.threads = 1;
            c.w6 = W6Flags::from_protocol_token(tok).unwrap();
            let (wc, proto) = W6Protocol::build(&code, &c);
            let res = crate::parallel::solve_problem(&wc, &c, proto).expect("solve");
            assert_eq!(res.status, SearchStatus::Witness, "{tok} must find weight-2 logical");
            assert_eq!(res.witness.as_ref().map(|w| w.weight), Some(2));
        }

        // The child trial runs D2 and overwrites
        // `state.ids[0..2]`, plus touches a tight stabilizer (slack 1 -> 0) and capped 4096 DAG log!
        // Verify exact parent `ids`, event counters, capped DAG log, and subsequent S76 on `Keep`!
        let prob2 = SectorProblem {
            label: "open_sibling_rollback".to_string(),
            sector: Sector::X,
            n: 9,
            checks: vec![
                BitVec::from_support(9, &[0, 1, 2, 3]).unwrap(), // row 0: parent unsat (`1,2,3` free)
                BitVec::from_support(9, &[1, 4, 5]).unwrap(),    // row 1: flips unsat on q=1
                BitVec::from_support(9, &[1, 6, 7]).unwrap(),    // row 2: flips unsat on q=1 -> 2 unsat rows -> D2 writes ids[0..2]!
                BitVec::from_support(9, &[2, 4, 8]).unwrap(),
                BitVec::from_support(9, &[3, 5, 8]).unwrap(),
            ],
            stabilizers: vec![
                // Weight-2 stabilizer `{1, 8}`: selecting `q=1` drops slack from 1 -> 0 without `bad > 0`!
                BitVec::from_support(9, &[1, 8]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let code2 = CsrCode::from_sector_problem(&prob2).unwrap();
        let mut cfg2 = SolverConfig::default();
        cfg2.cutoff = 15;
        cfg2.use_coset_pruning = true;
        cfg2.w6 = W6Flags::from_protocol_token("w28-base+w35sb").unwrap();
        let mut st2 = SearchState::new(&code2, 15);
        st2.reset(&code2);
        let mut ng = crate::protocols::w33_bounds_dagnogood::W33DagNogoodState::default();
        *ng.stab_log_mut() = vec![7u16; 4096];
        ng.stab_log_mut()[4095] = 42u16;
        st2.w33_dagnogood = Some(Box::new(ng));
        st2.block_site(&code2, 0);
        st2.flip_add(&code2, 0, true);
        st2.ids[0] = 0;
        st2.unsat_count = 1;
        restore_unsat_degree_buckets::<true>(&code2, &mut st2, 1);
        st2.used_bitboard_d2 = true;
        st2.load_ge1[0] = 0b0000_01110;
        st2.load_ge2[0] = 0;
        st2.completion_total = 2;
        st2.completion_denom = 2;
        st2.probe_d2_mode = 1;
        let pre_pref = st2.prefix_dep_events;
        let pre_cos = st2.w33_coset_events;
        let mut best2 = 0usize;
        let act2 = try_w35_strong_branch(
            &code2, &cfg2, &mut st2, 2, 13, &mut best2, 3, 1, IsaLevel::Scalar, false,
        );
        assert!(matches!(act2, W35SbAction::Keep), "open trial must return Keep");
        assert_eq!(st2.unsat_count, 1);
        assert_eq!(st2.ids[0], 0, "parent ids[0] must be restored after child D2 overwrite");
        assert_eq!(st2.prefix_dep_events, pre_pref, "open trial must not leak prefix_dep_events");
        assert_eq!(st2.w33_coset_events, pre_cos, "open trial must not leak w33_coset_events");
        let ng_after = st2.w33_dagnogood.as_ref().unwrap();
        assert_eq!(ng_after.snapshot_stab_log(), (4096, Some(42u16)), "capped DAG stab_log final entry must be restored");
        // Verify parent S76 runs cleanly on restored state without panicking or false-pruning!
        let mut wt2 = 2usize;
        let mut b2 = 13usize;
        let s76_dec = crate::protocols::s14::run_s76_d2_lookahead_with_pp(
            &code2, &cfg2, &mut st2, &mut wt2, &mut b2, &mut best2, 3, None, IsaLevel::Scalar,
        );
        assert!(matches!(s76_dec, crate::protocols::PruneDecision::Continue));
    }

    #[test]
    fn w4_sb_preserves_111_adversary() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;
        use crate::protocols::w35_kernel_sb::{
            CandidateCheck, ProbeOutcome, SbGate, SbSelection, SbTier, StrongBranchScratch,
            TraceHistory, TracePivotTracker,
        };
        use crate::protocols::w6::W6Protocol;
        use crate::state::SearchStatus;
        use crate::W6Flags;

        // Sibling ownership when `a^b^c=1, a^b=0, b^c=0` has the unique solution `111`.
        let prob = SectorProblem {
            label: "unique_sibling_owner".to_string(),
            sector: Sector::X,
            n: 4,
            checks: vec![
                BitVec::from_support(4, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(4, &[1, 2]).unwrap(),
                BitVec::from_support(4, &[2, 3]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();

        // Direct ordered-adapter check: under `a=0` (ordinal 1), `b=1` is Impossible (because `a^b=0`
        // forces `a=b`), but unconditionally `111` (`a=b=c=1`) IS valid — so the ordered adapter MUST
        // NOT publish `b=0` as an unconditional parent forced literal!
        let mut sb = StrongBranchScratch::new(code.n, 12, 6);
        let cands = [CandidateCheck { id: 0, options: &[1usize, 2, 3] }];
        let mut trace = TracePivotTracker::new(code.m, 0);
        let gate = SbGate {
            enabled: true,
            tier: SbTier::Two,
            wt: 1,
            budget: 14,
            parent_slack: 2,
            tier_two_s12_d4: false,
        };
        let sel = sb.select(gate, &cands, TraceHistory::default(), &mut trace, |q, _kind, facts| {
            // If `a=0` is assumed in `facts` (ordinal >= 1), probing `b=1` violates `a^b=0`!
            let a_is_zero = facts.literals().any(|(s, v)| s == 1 && !v);
            if q == 2 && a_is_zero {
                ProbeOutcome::Impossible
            } else {
                ProbeOutcome::Open { child_slack: 1 }
            }
        });
        assert!(
            !matches!(sel, SbSelection::Forced(_) | SbSelection::Impossible),
            "ordered SB adapter must NOT promote conditional (b=1 | a=0) failure to parent forced literal"
        );

        for tok in ["w28-base", "w28-base+w35sb"] {
            for cutoff in [4usize, 16usize] {
                let mut c = SolverConfig::default();
                c.cutoff = cutoff;
                c.threads = 1;
                c.w6 = W6Flags::from_protocol_token(tok).unwrap();
                let (wc, proto) = W6Protocol::build(&code, &c);
                let res = crate::parallel::solve_problem(&wc, &c, proto).expect("solve");
                assert_eq!(
                    res.status,
                    SearchStatus::Witness,
                    "{tok} cutoff={cutoff} must find unique 111 witness"
                );
                let w = res.witness.expect("witness");
                assert_eq!(w.weight, 4);
                assert_eq!(w.support, vec![0, 1, 2, 3]);
            }
        }
    }

    #[test]
    fn w6_seal0_owns_a8_check_and_sb_keep_restart_prune_restore() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;
        use crate::protocols::w6::W6Protocol;
        use crate::protocols::SearchProtocol;
        use crate::W6Flags;

        // 1. Verify `owns_a8_check` returns false when `a8_front_q` has NO unsatisfied min-arity
        //    incident row, and true ONLY when an unsatisfied min-arity row touches `a8_front_q`.
        let prob = SectorProblem {
            label: "a8_own_test".to_string(),
            sector: Sector::X,
            n: 8,
            checks: vec![
                BitVec::from_support(8, &[0, 1, 2, 3]).unwrap(), // touches 0 (wt 4 -> av 3 after sel 0)
                BitVec::from_support(8, &[0, 4, 5, 6, 7]).unwrap(), // touches 0 (av 4 after sel 0)
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 16;
        cfg.w6 = W6Flags::from_protocol_token("w28-base+w35sb").unwrap();
        cfg.w6.w9_a8_frontier = true;
        let (wc, proto) = W6Protocol::build(&code, &cfg);
        let mut st = SearchState::new(&wc, 16);
        st.block_site(&wc, 0);
        st.flip_add(&wc, 0, true);
        st.a8_root_active = true;
        st.a8_front_q = 4; // only touches row 1 (avail=4), NOT row 0 (avail=3=minavail)!
        assert!(
            !proto.owns_a8_check(&wc, &st, 1, 3),
            "owns_a8_check MUST be false when front_q has no unsatisfied minavail row"
        );
        st.a8_front_q = 1; // touches row 0 (unsat, avail=3 == minavail)
        assert!(
            proto.owns_a8_check(&wc, &st, 1, 3),
            "owns_a8_check MUST be true when front_q touches an unsatisfied minavail row"
        );

        // 2. Exercise live `try_w35_strong_branch` across Keep, Restart, and Prune exits and
        //    assert exact parent-state restoration (`ids`, `unsat_count`, `minavail`, `completion_total`)!
        let check_restore = |prob_case: &SectorProblem,
                             sel_site: usize,
                             block_sites: &[usize],
                             budget: usize,
                             expected_action: W35SbAction| {
            let c = CsrCode::from_sector_problem(prob_case).unwrap();
            let mut scfg = SolverConfig::default();
            scfg.cutoff = budget + 1;
            scfg.w6 = W6Flags::from_protocol_token("w28-base+w35sb").unwrap();
            scfg.use_coset_pruning = true;
            let mut s = SearchState::new(&c, budget + 1);
            for &b in block_sites {
                s.block_site(&c, b);
            }
            s.flip_add(&c, sel_site, true);
            let mut unsat_n = 0usize;
            let mut min_av = usize::MAX;
            let mut best_c = 0usize;
            for r in 0..c.m {
                if s.unsatisfied(r) {
                    s.ids[unsat_n] = r as u32;
                    unsat_n += 1;
                    let av = s.avail_word(&c, r).count_ones() as usize;
                    if av < min_av {
                        min_av = av;
                        best_c = r;
                    }
                }
            }
            s.unsat_count = unsat_n;
            s.minavail = min_av;
            s.best_check = best_c;
            s.completion_total = 4;
            s.completion_denom = 2;
            s.used_bitboard_d2 = false;
            let ids_before = s.ids[..unsat_n].to_vec();
            let mut best_mut = best_c;
            let act = try_w35_strong_branch(
                &c,
                &scfg,
                &mut s,
                1,
                budget,
                &mut best_mut,
                min_av,
                0,
                IsaLevel::Scalar,
                false,
            );
            assert_eq!(act, expected_action, "label={}", prob_case.label);
            assert_eq!(s.unsat_count, unsat_n);
            assert_eq!(s.minavail, min_av);
            assert_eq!(s.completion_total, 4);
            assert_eq!(s.ids[..unsat_n], ids_before[..]);
        };

        // 2a. Keep: open check {0,1,2,3} with budget=14 (all 3 options open -> Keep).
        let keep_prob = SectorProblem {
            label: "sb_keep".to_string(),
            sector: Sector::X,
            n: 4,
            checks: vec![BitVec::from_support(4, &[0, 1, 2, 3]).unwrap()],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        check_restore(&keep_prob, 0, &[], 14, W35SbAction::Keep);

        // 2b. Restart: check {0,1,2,3} plus coset stabilizer {0,1} (q=1 immediately dies -> Restart!).
        let restart_prob = SectorProblem {
            label: "sb_restart".to_string(),
            sector: Sector::X,
            n: 5,
            checks: vec![BitVec::from_support(5, &[0, 1, 2, 3]).unwrap()],
            stabilizers: vec![BitVec::from_support(5, &[0, 1]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        check_restore(&restart_prob, 0, &[], 14, W35SbAction::Restart);

        // 2c. Prune: check {0,1,2,3} where every option hits a weight-2 stabilizer {0,1},{0,2},{0,3}!
        let prune_prob = SectorProblem {
            label: "sb_prune".to_string(),
            sector: Sector::X,
            n: 5,
            checks: vec![BitVec::from_support(5, &[0, 1, 2, 3]).unwrap()],
            stabilizers: vec![
                BitVec::from_support(5, &[0, 1]).unwrap(),
                BitVec::from_support(5, &[0, 2]).unwrap(),
                BitVec::from_support(5, &[0, 3]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        check_restore(&prune_prob, 0, &[], 14, W35SbAction::Prune);
    }
}
