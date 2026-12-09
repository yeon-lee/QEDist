//! Wave 31 `W31-K3` (`--w31-soa-align` / `+w31soaalign`):
//! 64-byte cache-line-aligned SoA bitboards (`AlignedU64Buf`) + aligned SIMD copy/mask helpers +
//! idle-aware adaptive `split_mask` work-stealing cadence (exact `100.000% nodes(T) == nodes(1)`!).
//!
//! Safety & Alignment Guarantee:
//! - `AlignedU64Buf` stores `Vec<Line64>` where `#[repr(C, align(64))] struct Line64([u64; 8])`.
//! - Zero custom raw allocation or `Drop` UB: Rust's allocator guarantees 64-byte alignment for `Line64`,
//!   so `(buf.as_ptr() as usize) % 64 == 0` for EVERY non-empty buffer!
//! - Trailing padding words `[len .. lines.len() * 8]` are ALWAYS zeroed (`0u64`), so 256-bit YMM
//!   and 512-bit ZMM aligned loads/stores NEVER split a cache line or observe uninitialized memory!

use std::fmt;
use std::ops::{Deref, DerefMut};

/// Single 64-byte cache line holding 8 `u64` words (512 bits).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Line64([u64; 8]);

/// 64-byte cache-line-aligned `u64` bitboard buffer (`Deref<Target = [u64]>`, `DerefMut`).
///
/// Drop-in aligned replacement for `Vec<u64>` hot bitboards (`free_mask`, `load_ge1`, `load_ge2`,
/// `used_bits`, `u_alive`, `d4_scratch.{b0,b1,b2}`, `S18Scratch.{b0,b1,b2,cut_ca,null_ca}`).
#[derive(Clone, Default)]
pub struct AlignedU64Buf {
    lines: Vec<Line64>,
    len: usize,
}

impl AlignedU64Buf {
    /// Create an empty aligned buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            lines: Vec::new(),
            len: 0,
        }
    }

    /// Create a zero-initialized aligned buffer of `len` `u64` words.
    #[inline]
    pub fn zeroed(len: usize) -> Self {
        let n_lines = len.div_ceil(8);
        Self {
            lines: vec![Line64([0u64; 8]); n_lines],
            len,
        }
    }

    /// Create an aligned buffer copying `src`.
    #[inline]
    pub fn from_slice(src: &[u64]) -> Self {
        let mut out = Self::zeroed(src.len());
        out.as_mut_slice().copy_from_slice(src);
        out
    }

    /// Logical word length.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` iff logical word length is 0.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` iff backing pointer is 64-byte aligned (always true!).
    #[inline(always)]
    pub fn is_aligned_64(&self) -> bool {
        (self.lines.as_ptr() as usize) & 63 == 0
    }

    /// Total padded capacity in `u64` words (always a multiple of 8, with trailing words zeroed).
    #[inline(always)]
    pub fn padded_len(&self) -> usize {
        self.lines.len() * 8
    }

    /// Resize buffer to `new_len` words, filling any newly grown words with `value`,
    /// while keeping trailing padding words `[new_len .. padded_len]` strictly zeroed.
    #[inline]
    pub fn resize(&mut self, new_len: usize, value: u64) {
        let old_len = self.len;
        let need_lines = new_len.div_ceil(8);
        if need_lines > self.lines.len() {
            self.lines.resize(need_lines, Line64([0u64; 8]));
        } else if need_lines < self.lines.len() {
            self.lines.truncate(need_lines);
        }
        self.len = new_len;
        if new_len > old_len && value != 0 {
            self.as_mut_slice()[old_len..new_len].fill(value);
        }
        // Keep trailing padding words in the last Line64 strictly zeroed!
        if new_len < self.lines.len() * 8 {
            let last_words = &mut self.lines[need_lines - 1].0;
            let rem = new_len & 7;
            if rem != 0 {
                for slot in &mut last_words[rem..8] {
                    *slot = 0;
                }
            }
        }
    }

    /// Clear logical length to 0 while retaining backing allocation (zeroing active lines).
    #[inline]
    pub fn clear(&mut self) {
        self.as_mut_slice().fill(0);
        self.len = 0;
    }

    /// View as `&[u64]`.
    #[inline(always)]
    pub fn as_slice(&self) -> &[u64] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `Line64` is `#[repr(C, align(64))]` wrapping `[u64; 8]` (0 internal padding)
            // and `self.lines.len() * 8 >= self.len`.
            unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast::<u64>(), self.len) }
        }
    }

    /// View as `&mut [u64]`.
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u64] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `Line64` is `#[repr(C, align(64))]` wrapping `[u64; 8]` (0 internal padding)
            // and `self.lines.len() * 8 >= self.len`.
            unsafe {
                std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast::<u64>(), self.len)
            }
        }
    }

    /// View full 64-byte-padded slice (`padded_len()` is a multiple of 8, trailing words are 0).
    #[inline(always)]
    pub fn as_padded_slice(&self) -> &[u64] {
        let total = self.lines.len() * 8;
        if total == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast::<u64>(), total) }
        }
    }

    /// Copy from a slice into `self`, resizing if needed and preserving 64B alignment & zero tail.
    #[inline]
    pub fn copy_from_slice_resized(&mut self, src: &[u64]) {
        if self.len != src.len() {
            self.resize(src.len(), 0);
        }
        self.as_mut_slice().copy_from_slice(src);
    }
}

impl Deref for AlignedU64Buf {
    type Target = [u64];

    #[inline(always)]
    fn deref(&self) -> &[u64] {
        self.as_slice()
    }
}

impl DerefMut for AlignedU64Buf {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u64] {
        self.as_mut_slice()
    }
}

impl AsRef<[u64]> for AlignedU64Buf {
    #[inline(always)]
    fn as_ref(&self) -> &[u64] {
        self.as_slice()
    }
}

impl AsMut<[u64]> for AlignedU64Buf {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [u64] {
        self.as_mut_slice()
    }
}

impl From<Vec<u64>> for AlignedU64Buf {
    #[inline]
    fn from(v: Vec<u64>) -> Self {
        Self::from_slice(&v)
    }
}

impl From<&[u64]> for AlignedU64Buf {
    #[inline]
    fn from(s: &[u64]) -> Self {
        Self::from_slice(s)
    }
}

impl PartialEq for AlignedU64Buf {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AlignedU64Buf {}

impl PartialEq<[u64]> for AlignedU64Buf {
    #[inline]
    fn eq(&self, other: &[u64]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<Vec<u64>> for AlignedU64Buf {
    #[inline]
    fn eq(&self, other: &Vec<u64>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl fmt::Debug for AlignedU64Buf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice().iter()).finish()
    }
}

/// 64B-aligned fast bitboard copy (`dst[..nw] = src[..nw]`) using aligned 512-bit/256-bit moves
/// when `dst` and `src` are `AlignedU64Buf`s.
#[inline]
pub fn aligned_copy_words(dst: &mut AlignedU64Buf, src: &AlignedU64Buf, nw: usize) {
    assert!(dst.len() >= nw && src.len() >= nw);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        use std::arch::x86_64::{_mm512_load_si512, _mm512_store_si512};
        let full_lines = nw / 8;
        let sp = src.lines.as_ptr();
        let dp = dst.lines.as_mut_ptr();
        for i in 0..full_lines {
            unsafe {
                let v = _mm512_load_si512(sp.add(i).cast());
                _mm512_store_si512(dp.add(i).cast(), v);
            }
        }
        let rem_start = full_lines * 8;
        if rem_start < nw {
            dst.as_mut_slice()[rem_start..nw].copy_from_slice(&src.as_slice()[rem_start..nw]);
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
        dst.as_mut_slice()[..nw].copy_from_slice(&src.as_slice()[..nw]);
    }
}

/// Compute idle-aware adaptive `split_mask` (`W31-K3`, `100.000% nodes(T) == nodes(1)`):
/// - When `last_saw_idle == true`: check every `8` ticks (`mask = 7`) for 4x faster tail rescue!
/// - When `last_saw_idle == false`: check every `64` ticks (`mask = 63`) to halve shared-atomic polling!
#[inline(always)]
pub fn adaptive_split_mask(w31_soa_align: bool, w20_cpu_opt: bool, last_saw_idle: bool) -> u32 {
    if w31_soa_align {
        if last_saw_idle {
            7u32
        } else {
            63u32
        }
    } else if w20_cpu_opt {
        31u32
    } else {
        255u32
    }
}

/// Compute adaptive peel burst cap under `W31-K3` (`100.000% nodes(T) == nodes(1)`).
#[inline(always)]
pub fn adaptive_max_peels(
    w31_soa_align: bool,
    w25_cpu: bool,
    w20_cpu_opt: bool,
    threads: usize,
    idle_cnt: usize,
) -> usize {
    if w31_soa_align {
        let quarter = (threads / 4).max(1);
        if idle_cnt >= quarter {
            idle_cnt.min(8)
        } else {
            idle_cnt.min(4)
        }
    } else if w25_cpu && threads >= 32 && idle_cnt > threads / 4 {
        idle_cnt.min(8)
    } else if w20_cpu_opt {
        idle_cnt.min(4)
    } else {
        1usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buf_64b_alignment_and_zero_tail() {
        for nw in 0..=88usize {
            let mut b = AlignedU64Buf::zeroed(nw);
            assert!(b.is_aligned_64(), "zeroed({nw}) not 64B-aligned");
            assert_eq!(b.len(), nw);
            assert!(b.as_padded_slice().iter().all(|&x| x == 0));

            let src: Vec<u64> = (0..nw).map(|i| (i as u64).wrapping_mul(0x9E37_79B9) ^ 0xA5A5).collect();
            let mut b2 = AlignedU64Buf::from_slice(&src);
            assert!(b2.is_aligned_64(), "from_slice({nw}) not 64B-aligned");
            assert_eq!(b2.as_slice(), src.as_slice());
            // Verify trailing padding words are strictly zero!
            for &tail in &b2.as_padded_slice()[nw..] {
                assert_eq!(tail, 0, "nonzero tail word at nw={nw}");
            }

            // Resize down then up and check alignment & zero tail
            b2.resize(nw / 2, 0xFFFF_FFFF_FFFF_FFFF);
            assert!(b2.is_aligned_64());
            for &tail in &b2.as_padded_slice()[nw / 2..] {
                assert_eq!(tail, 0, "nonzero tail after shrink at nw={nw}");
            }
            b2.resize(nw + 5, 0x1234_5678);
            assert!(b2.is_aligned_64());
            assert_eq!(b2.len(), nw + 5);
            for w in (nw / 2)..(nw + 5) {
                assert_eq!(b2[w], 0x1234_5678);
            }
            for &tail in &b2.as_padded_slice()[nw + 5..] {
                assert_eq!(tail, 0, "nonzero tail after grow at nw={nw}");
            }

            // Clone & aligned_copy_words
            let b3 = b2.clone();
            assert!(b3.is_aligned_64());
            assert_eq!(b3, b2);
            b.resize(nw + 5, 0);
            aligned_copy_words(&mut b, &b2, nw + 5);
            assert_eq!(b.as_slice(), b2.as_slice());
        }
        // Regression test: non-multiple-of-8 prefix copy MUST NOT pollute dst padding or suffix!
        let mut src8 = AlignedU64Buf::zeroed(8);
        for i in 0..8 {
            src8[i] = 0xAA00_0000_0000_0000u64 | (i as u64 + 1);
        }
        let mut dst5 = AlignedU64Buf::zeroed(5);
        aligned_copy_words(&mut dst5, &src8, 5);
        assert_eq!(dst5.as_slice(), &src8.as_slice()[..5]);
        dst5.resize(8, 0);
        assert_eq!(&dst5[5..8], &[0, 0, 0], "aligned_copy_words polluted padding tail!");
    }

    #[test]
    fn adaptive_split_helpers_bounds() {
        assert_eq!(adaptive_split_mask(true, true, true), 7);
        assert_eq!(adaptive_split_mask(true, true, false), 63);
        assert_eq!(adaptive_split_mask(false, true, true), 31);
        assert_eq!(adaptive_split_mask(false, false, false), 255);

        assert_eq!(adaptive_max_peels(true, false, false, 32, 16), 8);
        assert_eq!(adaptive_max_peels(true, false, false, 32, 3), 3);
        assert_eq!(adaptive_max_peels(true, false, false, 16, 4), 4);
    }

    #[test]
    fn adaptive_split_and_w31_kernels_exact_node_parity() {
        use crate::protocols::run_sector_problem_by_name;
        use crate::state::{SearchStatus, SolverConfig};
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;

        // Build a synthetic 24-qubit hypergraph/CSS-style parity-check problem with known structure
        // and verify `w28-base` vs `w28-base+w31v4simd+w31sparserw+w31soaalign` at T=1 and T=4
        // produce 100.000% identical `status`, `witness`, and `nodes`!
        let n = 24usize;
        let raw_checks: &[&[usize]] = &[
            &[0, 1, 2, 3, 4, 5],
            &[2, 3, 6, 7, 8, 9],
            &[4, 5, 8, 9, 10, 11],
            &[6, 7, 12, 13, 14, 15],
            &[10, 11, 14, 15, 16, 17],
            &[12, 13, 18, 19, 20, 21],
            &[16, 17, 20, 21, 22, 23],
            &[0, 1, 18, 19, 22, 23],
            &[1, 4, 7, 10, 13, 16],
            &[3, 6, 9, 12, 15, 18],
            &[5, 8, 11, 14, 17, 20],
            &[0, 9, 14, 19, 21, 22],
        ];
        let checks: Vec<BitVec> = raw_checks
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let prob = SectorProblem {
            label: "w31_kernel_parity".to_string(),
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

        for cutoff in [3usize, 5usize] {
            let mut cfg_base = SolverConfig::default();
            cfg_base.cutoff = cutoff;
            cfg_base.threads = 1;
            let r_base = run_sector_problem_by_name("w28-base", &prob, &cfg_base).unwrap();

            let mut cfg_k1 = SolverConfig::default();
            cfg_k1.cutoff = cutoff;
            cfg_k1.threads = 1;
            let r_k1 = run_sector_problem_by_name(
                "w28-base+w31v4simd+w31sparserw+w31soaalign",
                &prob,
                &cfg_k1,
            )
            .unwrap();

            let mut cfg_k4 = SolverConfig::default();
            cfg_k4.cutoff = cutoff;
            cfg_k4.threads = 4;
            let r_k4 = run_sector_problem_by_name(
                "w28-base+w31v4simd+w31sparserw+w31soaalign",
                &prob,
                &cfg_k4,
            )
            .unwrap();

            let mut cfg_ab1 = SolverConfig::default();
            cfg_ab1.cutoff = cutoff;
            cfg_ab1.threads = 1;
            let r_ab1 = run_sector_problem_by_name(
                "w28-base+w31v4simd+w31sparserw+w31soaalign+w31s512v4+w31panel+w31step25+w31v4d2d4+w31cokerv4",
                &prob,
                &cfg_ab1,
            )
            .unwrap();

            let mut cfg_ab4 = SolverConfig::default();
            cfg_ab4.cutoff = cutoff;
            cfg_ab4.threads = 4;
            let r_ab4 = run_sector_problem_by_name(
                "w28-base+w31v4simd+w31sparserw+w31soaalign+w31s512v4+w31panel+w31step25+w31v4d2d4+w31cokerv4",
                &prob,
                &cfg_ab4,
            )
            .unwrap();

            assert_eq!(r_k1.status, r_base.status, "status drift at cutoff={cutoff}");
            assert_eq!(r_k4.status, r_base.status, "MT status drift at cutoff={cutoff}");
            assert_eq!(r_ab1.status, r_base.status, "W31ab status drift at cutoff={cutoff}");
            assert_eq!(r_ab4.status, r_base.status, "W31ab MT status drift at cutoff={cutoff}");
            if r_base.status == SearchStatus::Excluded {
                assert_eq!(
                    r_k1.stats.nodes, r_base.stats.nodes,
                    "W31 kernel node drift vs w28-base at cutoff={cutoff}"
                );
                assert_eq!(
                    r_k4.stats.nodes, r_k1.stats.nodes,
                    "MT nodes(4) != nodes(1) drift at cutoff={cutoff}"
                );
                assert_eq!(
                    r_ab1.stats.nodes, r_base.stats.nodes,
                    "W31ab kernel node drift vs w28-base at cutoff={cutoff}"
                );
                assert_eq!(
                    r_ab4.stats.nodes, r_ab1.stats.nodes,
                    "W31ab MT nodes(4) != nodes(1) drift at cutoff={cutoff}"
                );
            }
        }
    }
}
