//! Wave 27 `W27-P1` + `W27-P2b` + `W27-P2c` (`out_w27d`, `out_w27l`, `out_w27m`, `out_w27n`):
//! Zero-heap, zero-`NW`-generic, 100% portable 5-tier ISA Schur-Projected Residual `T-Join`
//! (`DialGraph16` + `TJoinBuilder`) and `O(1)` Rank-2 `F_2^2` Parity-Hyperplane DP (`W27Rank2`).
//!
//! **Theorem W27-D.1 (`out_w27d §1`, `out_w27n §1`)**:
//! Let `F` be the active free set and `D4` a certified load-4 dual lower bound with per-site
//! loads `ell_q in {0..=4}` and residual costs `rho_q = 4 - ell_q in {0..=4}` (`rho_q = 0` on
//! `B_2`). Let `r_0..r_{R-1}` (`R <= 16`) be exact `F_2`-linear combinations of check rows with
//! current-state RHS `t_u in {0, 1}` whose `F`-support is disjoint from `B_2` (`U H_{B_2} = 0`)
//! and such that every site `q in F` occurs in at most `2` admitted rows.
//! Then every valid completion `y <= F` induces a valid `T`-join on the degree-<=2 residual graph
//! (with common boundary vertex `16`) of cost `<= sum_{q in y} rho_q`, and contracting excess odd
//! row vertices into `BOUNDARY` preserves `tau(G/pi, T') <= tau(G, T)`.
//! Hence `4 * |y| = ell.y + rho.y >= D4 + tau`, so `Infeasible` or `D4 + tau > 4 * b` proves no
//! valid completion of weight `<= b` exists (100% unconditionally sound, ZERO heap allocations!).

use core::cmp::Reverse;
use core::mem::MaybeUninit;

use crate::csr::CsrCode;
use crate::protocols::s18_tightker::PivotRow;
use crate::simd::IsaLevel;
use crate::state::SearchState;

const BOUNDARY: usize = 16;
const VERTICES: usize = 17;
const MAX_ROWS: usize = 16;
const MAX_CANDIDATES: usize = 32;
const MAX_SUPPORT: usize = 12;
const MAX_EDGES: usize = 96;
const MAX_WORDS: usize = 88;
const W27_GLOBAL_ROWS: usize = 16;
const INF: u16 = u16::MAX;
const VACANT: u16 = u16::MAX;

static ZERO: [u64; MAX_WORDS] = [0; MAX_WORDS];

const _: [(); 64] = [(); core::mem::size_of::<PivotRow>()];
const _: [(); 64] = [(); core::mem::align_of::<PivotRow>()];

#[derive(Clone, Copy)]
pub(crate) struct W27Tier(u8);

impl W27Tier {
    /// Use ONLY on pre-validated `state.isa_level` in solver hot paths (`1` cycle).
    #[inline(always)]
    pub(crate) fn from_validated(isa: IsaLevel) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self(match isa {
                IsaLevel::Scalar => 0,
                IsaLevel::Popcnt => 1,
                IsaLevel::PopcntBmi2 => 2,
                IsaLevel::Avx2 => 3,
                IsaLevel::Avx512Vpopcntdq => 4,
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = isa;
            Self(0)
        }
    }

    /// Safe runtime-checked constructor for public APIs & unit tests.
    #[inline]
    pub(crate) fn checked(isa: IsaLevel) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::resolve_isa_level(Some(isa)) == Ok(isa) {
                return Self::from_validated(isa);
            }
        }
        let _ = isa;
        Self(0)
    }
}

macro_rules! w27_hw_fn {
    ($fn:ident, $tier:literal, $features:literal, $body:ident,
     ($($arg:ident : $ty:ty),*) -> $ret:ty) => {
        #[target_feature(enable = $features)]
        unsafe fn $fn($($arg: $ty),*) -> $ret {
            $body::<$tier>($($arg),*)
        }
    };
}

macro_rules! w27_entry {
    ($(#[$meta:meta])* $vis:vis fn $name:ident($($arg:ident : $ty:ty),* $(,)?)
     -> $ret:ty => $body:ident) => {
        $(#[$meta])*
        $vis fn $name(tier: W27Tier, $($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                w27_hw_fn!(
                    f4,
                    4,
                    "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt",
                    $body,
                    ($($arg: $ty),*) -> $ret
                );
                w27_hw_fn!(
                    f3,
                    3,
                    "avx2,bmi1,bmi2,popcnt",
                    $body,
                    ($($arg: $ty),*) -> $ret
                );
                w27_hw_fn!(
                    f2,
                    2,
                    "popcnt,bmi1,bmi2",
                    $body,
                    ($($arg: $ty),*) -> $ret
                );
                w27_hw_fn!(
                    f1,
                    1,
                    "popcnt",
                    $body,
                    ($($arg: $ty),*) -> $ret
                );
                // Every nonzero W27Tier originates in from_validated()/checked(),
                // or in a specialization reached from a validated entry.
                unsafe {
                    match tier.0 {
                        4 => return f4($($arg),*),
                        3 => return f3($($arg),*),
                        2 => return f2($($arg),*),
                        1 => return f1($($arg),*),
                        _ => {}
                    }
                }
            }
            let _ = tier;
            $body::<0>($($arg),*)
        }
    };
}

struct Words {
    data: [MaybeUninit<u64>; MAX_WORDS],
    len: usize,
}

impl Words {
    const fn new() -> Self {
        Self {
            data: [MaybeUninit::uninit(); MAX_WORDS],
            len: 0,
        }
    }

    #[inline(always)]
    fn copy(&mut self, src: &[u64]) -> &mut [u64] {
        assert!(src.len() <= MAX_WORDS);
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.data.as_mut_ptr().cast::<u64>(),
                src.len(),
            );
        }
        self.len = src.len();
        &mut self[..]
    }

    #[inline(always)]
    fn clear_prefix(&mut self, n: usize) -> &mut [u64] {
        assert!(n <= MAX_WORDS);
        unsafe {
            self.data.as_mut_ptr().write_bytes(0, n);
        }
        self.len = n;
        &mut self[..]
    }
}

impl core::ops::Deref for Words {
    type Target = [u64];

    #[inline(always)]
    fn deref(&self) -> &[u64] {
        unsafe { core::slice::from_raw_parts(self.data.as_ptr().cast(), self.len) }
    }
}

impl core::ops::DerefMut for Words {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u64] {
        unsafe { core::slice::from_raw_parts_mut(self.data.as_mut_ptr().cast(), self.len) }
    }
}

#[inline(always)]
fn xor_pivot<const L: u8>(dst: &mut PivotRow, src: &PivotRow) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;

        if L == 4 {
            let d = (dst as *mut PivotRow).cast::<__m512i>();
            let s = (src as *const PivotRow).cast::<__m512i>();
            _mm512_store_si512(
                d,
                _mm512_xor_si512(_mm512_load_si512(d), _mm512_load_si512(s)),
            );
            return;
        }
        if L == 3 {
            let d = (dst as *mut PivotRow).cast::<__m256i>();
            let s = (src as *const PivotRow).cast::<__m256i>();
            for j in 0..2 {
                _mm256_store_si256(
                    d.add(j),
                    _mm256_xor_si256(_mm256_load_si256(d.add(j)), _mm256_load_si256(s.add(j))),
                );
            }
            return;
        }
    }
    for j in 0..4 {
        dst.p[j] ^= src.p[j];
        dst.combo[j] ^= src.combo[j];
    }
}

#[inline(always)]
fn xor_dense_pair<const L: u8>(dst: &mut [u64], a: &[u64], b: &[u64]) {
    debug_assert_eq!(dst.len(), a.len());
    debug_assert_eq!(dst.len(), b.len());
    let mut i = 0;

    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        if L == 4 {
            while i + 8 <= dst.len() {
                let d = dst.as_mut_ptr().add(i).cast::<__m512i>();
                let x = _mm512_loadu_si512(d);
                let y = _mm512_loadu_si512(a.as_ptr().add(i).cast());
                let z = _mm512_loadu_si512(b.as_ptr().add(i).cast());
                _mm512_storeu_si512(d, _mm512_ternarylogic_epi64::<0x96>(x, y, z));
                i += 8;
            }
        }
        if L >= 3 {
            while i + 4 <= dst.len() {
                let d = dst.as_mut_ptr().add(i).cast::<__m256i>();
                let x = _mm256_loadu_si256(d);
                let y = _mm256_loadu_si256(a.as_ptr().add(i).cast());
                let z = _mm256_loadu_si256(b.as_ptr().add(i).cast());
                _mm256_storeu_si256(d, _mm256_xor_si256(x, _mm256_xor_si256(y, z)));
                i += 4;
            }
        }
    }
    for j in i..dst.len() {
        dst[j] ^= a[j] ^ b[j];
    }
}

#[inline(always)]
fn dense_check(code: &CsrCode, id: usize, nw: usize) -> &[u64] {
    let off = id * code.dense_w;
    &code.dense_row_bits[off..off + nw]
}

#[inline(always)]
fn apply_combo<const L: u8>(
    code: &CsrCode,
    state: Option<&SearchState>,
    ids: &[u16],
    combo: &[u64; 4],
    dst: &mut [u64],
) -> Option<bool> {
    let nw = dst.len();
    let dense = code.dense_w >= nw && !code.dense_row_bits.is_empty();
    let mut pending = None;
    let mut flip = false;

    for (wi, &word) in combo.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let j = (wi << 6) + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let id = ids.get(j).copied().map(usize::from);
            let Some(id) = id.filter(|&r| r < code.m) else {
                // Preserve exact prefix XORs in `dst` even on a reduction returning `None`.
                if let Some(r) = pending {
                    xor_check_row_slice(code, r, dst, nw);
                }
                return None;
            };
            if let Some(st) = state {
                flip ^= st.unsatisfied(id);
            }
            if dense {
                if let Some(r) = pending.take() {
                    xor_dense_pair::<L>(
                        dst,
                        dense_check(code, r, nw),
                        dense_check(code, id, nw),
                    );
                } else {
                    pending = Some(id);
                }
            } else {
                xor_check_row_slice(code, id, dst, nw);
            }
        }
    }
    if let Some(r) = pending {
        xor_check_row_slice(code, r, dst, nw);
    }
    Some(flip)
}

/// Wave 27 `W27-V` (`out_w27v`, `#361`) + Wave 29 `BB-Quotient32` (`+bbc2`):
/// Zero-heap global rowspace parity family (`S87` `K <= 32` or `A9a` disjoint check-orbit blocks).
const W27_MAX_GROUPS: usize = 32;

pub(crate) struct W27Family<'a> {
    group_of: &'a [u8],
    coeff: [u32; W27_GLOBAL_ROWS],
    users: [u16; W27_MAX_GROUPS],
    slot_of_group: [u8; 64],
    len: usize,
}

impl<'a> W27Family<'a> {
    fn identity_slots() -> [u8; 64] {
        let mut slots = [u8::MAX; 64];
        for (i, slot) in slots[..W27_MAX_GROUPS].iter_mut().enumerate() {
            *slot = i as u8;
        }
        slots
    }

    fn new(group_of: &'a [u8], coeff: [u32; W27_GLOBAL_ROWS], len: usize) -> Self {
        let mut users = [0u16; W27_MAX_GROUPS];
        for (i, &a) in coeff[..len].iter().enumerate() {
            let mut groups = a;
            while groups != 0 {
                let g = groups.trailing_zeros() as usize;
                groups &= groups - 1;
                users[g] |= 1u16 << i;
            }
        }
        Self {
            group_of,
            coeff,
            users,
            slot_of_group: Self::identity_slots(),
            len,
        }
    }

    fn diagonal_a9(group_of: &'a [u8], len: usize, slot_of_group: [u8; 64]) -> Self {
        let mut diagonal = [0u32; W27_GLOBAL_ROWS];
        let mut users = [0u16; W27_MAX_GROUPS];
        for i in 0..len {
            diagonal[i] = 1u32 << i;
            users[i] = 1u16 << i;
        }
        Self {
            group_of,
            coeff: diagonal,
            users,
            slot_of_group,
            len,
        }
    }

    pub(crate) fn from_s87_rows(group_of: &'a [u8], k: usize, rows: &[u32]) -> Option<Self> {
        if !(2..=W27_MAX_GROUPS).contains(&k) || rows.is_empty() || rows.len() > W27_GLOBAL_ROWS {
            return None;
        }
        let allowed = ((1u64 << k) - 1) as u32;
        if rows.iter().any(|&a| a == 0 || (a & !allowed) != 0) {
            return None;
        }
        let mut coeff = [0u32; W27_GLOBAL_ROWS];
        coeff[..rows.len()].copy_from_slice(rows);
        Some(Self::new(group_of, coeff, rows.len()))
    }

    pub(crate) fn s87(group_of: &'a [u8], k: usize, ker: &[u32]) -> Option<Self> {
        if !(2..=W27_GLOBAL_ROWS.min(16)).contains(&k)
            || !ker.len().is_power_of_two()
            || ker.len() > 256
        {
            return None;
        }
        let mut by_pivot = [0u32; W27_GLOBAL_ROWS];
        for (p, row) in by_pivot[..k].iter_mut().enumerate() {
            *row = 1u32 << p;
        }
        let mut index = 1usize;
        while index < ker.len() {
            let v = ker[index];
            if v == 0 || (u64::from(v) >> k) != 0 {
                return None;
            }
            let f = (u32::BITS - 1 - v.leading_zeros()) as usize;
            let free_bit = 1u32 << f;
            by_pivot[f] = 0;
            let mut pivots = v ^ free_bit;
            while pivots != 0 {
                let p = pivots.trailing_zeros() as usize;
                pivots &= pivots - 1;
                by_pivot[p] |= free_bit;
            }
            index <<= 1;
        }
        let mut coeff = [0u32; W27_GLOBAL_ROWS];
        let mut len = 0usize;
        for &row in &by_pivot[..k] {
            if row != 0 {
                coeff[len] = row;
                len += 1;
            }
        }
        if len == 0 {
            return None;
        }
        // Explicitly certify every recovered row is orthogonal to the entire kernel (`sol-review`).
        for &a in &coeff[..len] {
            for &kv in ker {
                if ((a & kv).count_ones() & 1) != 0 {
                    return None;
                }
            }
        }
        Some(Self::new(group_of, coeff, len))
    }

    pub(crate) fn a9(group_of: &'a [u8], blocks: usize) -> Option<Self> {
        let len = blocks.min(W27_GLOBAL_ROWS);
        if len == 0 {
            return None;
        }
        Some(Self::diagonal_a9(group_of, len, Self::identity_slots()))
    }

    pub(crate) fn from_code(code: &'a CsrCode) -> Option<(Self, bool)> {
        if code.s87_active && code.s87_group_of.len() >= code.n {
            let plen = code.s87_parity_len as usize;
            if plen > 0 && plen <= code.s87_parity_rows.len() {
                if let Some(fam) = Self::from_s87_rows(
                    &code.s87_group_of,
                    code.s87_k_groups as usize,
                    &code.s87_parity_rows[..plen],
                ) {
                    return Some((fam, true));
                }
            }
            let kl = code.s87_ker_len as usize;
            if kl > 0 && kl <= code.s87_ker_masks.len() {
                if let Some(fam) = Self::s87(
                    &code.s87_group_of,
                    code.s87_k_groups as usize,
                    &code.s87_ker_masks[..kl],
                ) {
                    return Some((fam, true));
                }
            }
        }
        if code.a9_active && code.a9_block_of.len() >= code.n {
            if let Some(fam) = Self::a9(&code.a9_block_of, code.a9_num_blocks as usize) {
                return Some((fam, false));
            }
        }
        None
    }

    fn remaps_a9(code: &CsrCode) -> bool {
        !code.s87_active
            && code.a9_active
            && (17..=64).contains(&(code.a9_num_blocks as usize))
            && code.a9_block_of.len() >= code.n
    }

    fn a9_for_state(
        group_of: &'a [u8],
        blocks: usize,
        blk_syn: u64,
        free: &[u64],
    ) -> Result<Option<(Self, u16)>, ()> {
        let nw = group_of.len().div_ceil(64);
        if !(17..=64).contains(&blocks) || nw > MAX_WORDS || free.len() < nw {
            return Ok(None);
        }

        if blocks < 64 && (blk_syn >> blocks) != 0 {
            return Err(());
        }

        let mut live_cnt = [0u16; 64];
        for (wi, &word) in free[..nw].iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let q = (wi << 6) + bit;
                if let Some(&label) = group_of.get(q) {
                    let g = usize::from(label);
                    if g < blocks {
                        live_cnt[g] += 1;
                    }
                }
            }
        }

        for (g, &count) in live_cnt[..blocks].iter().enumerate() {
            if count == 0 && ((blk_syn >> g) & 1) != 0 {
                return Err(());
            }
        }

        let mut slot_of_group = [u8::MAX; 64];
        let mut syndrome = 0u16;
        let mut len = 0usize;

        while len < W27_GLOBAL_ROWS {
            let next = (0..blocks)
                .filter(|&g| live_cnt[g] != 0)
                .min_by_key(|&g| (((blk_syn >> g) & 1) == 0, live_cnt[g], g));
            let Some(g) = next else {
                break;
            };

            slot_of_group[g] = len as u8;
            syndrome |= (((blk_syn >> g) & 1) as u16) << len;
            live_cnt[g] = 0;
            len += 1;
        }

        if len == 0 {
            return Ok(None);
        }
        Ok(Some((
            Self::diagonal_a9(group_of, len, slot_of_group),
            syndrome,
        )))
    }

    pub(crate) fn from_code_for_state(
        code: &'a CsrCode,
        s87_syn: u32,
        blk_syn: u64,
        free: &[u64],
    ) -> Result<Option<(Self, u32)>, ()> {
        if Self::remaps_a9(code) {
            return Self::a9_for_state(
                &code.a9_block_of[..code.n],
                code.a9_num_blocks as usize,
                blk_syn,
                free,
            )
            .map(|opt| opt.map(|(fam, syn)| (fam, u32::from(syn))));
        }

        Ok(Self::from_code(code).map(|(family, is_s87)| {
            let syndrome = if is_s87 {
                s87_syn
            } else {
                u32::from(blk_syn as u16)
            };
            (family, syndrome)
        }))
    }

    #[inline(always)]
    fn slot(&self, label: u8) -> usize {
        usize::from(
            self.slot_of_group
                .get(usize::from(label))
                .copied()
                .unwrap_or(u8::MAX),
        )
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Wave 27 `W27-W` (`out_w27w`, `#362`): Write the full unmasked support of certified row
    /// `ordinal` (`0..self.len`) into a cleared `dst`, including selected & blocked sites.
    pub(crate) fn write_unmasked_row(&self, n: usize, ordinal: usize, dst: &mut [u64]) -> bool {
        if ordinal >= self.len {
            return false;
        }
        let a = self.coeff[ordinal];
        let lim = n.min(self.group_of.len()).min(dst.len() * 64);
        for q in 0..lim {
            let slot = self.slot(self.group_of[q]);
            if slot < W27_MAX_GROUPS && ((a >> slot) & 1) != 0 {
                dst[q >> 6] |= 1u64 << (q & 63);
            }
        }
        true
    }
}

#[inline]
pub(crate) fn w29_wide_family_absent(code: &CsrCode) -> bool {
    !W27Family::remaps_a9(code) && W27Family::from_code(code).is_none()
}

const MAX_PW4_WORDS: usize = 48;

/// Reusable `14 KiB` Schur-reduced global rowspace cut workspace (lazily boxed in TLS by caller).
pub struct W27GlobalCuts {
    masks: [[u64; MAX_WORDS]; W27_GLOBAL_ROWS],
    odd: u16,
    pub(crate) pw4_quotient_n: usize,
    col_of_site: [u8; MAX_PW4_WORDS * 64],
}

impl W27GlobalCuts {
    pub fn new() -> Self {
        Self {
            masks: [[0u64; MAX_WORDS]; W27_GLOBAL_ROWS],
            odd: 0,
            pw4_quotient_n: 0,
            col_of_site: [0; MAX_PW4_WORDS * 64],
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn boxed() -> Box<Self> {
        Box::new(Self::new())
    }

    #[inline(always)]
    pub(crate) fn mask(&self, i: usize, nw: usize) -> &[u64] {
        &self.masks[i][..nw]
    }

    #[inline(always)]
    pub(crate) fn ids(&self, n: usize, odd: bool) -> impl Iterator<Item = usize> {
        let rhs = self.odd;
        (0..n).filter(move |&i| (((rhs >> i) & 1) != 0) == odd)
    }

    /// Selects up to two distinct nonzero `B_2`-free global cuts, odd first.
    /// The input collector supplies nonzero rows and audits the full input for contradictions.
    /// Returns `Err(())` on an opposite-RHS duplicate of a retained representative.
    pub(crate) fn rank2_rows(&self, n: usize, nw: usize) -> Result<[Option<(&[u64], bool)>; 2], ()> {
        let mut result: [Option<(&[u64], bool)>; 2] = [None, None];
        let mut len = 0usize;
        for odd in [true, false] {
            for i in self.ids(n, odd) {
                let mask = self.mask(i, nw);
                let mut dup = false;
                for slot in &result[..len] {
                    if let Some((prev, prev_odd)) = *slot {
                        if prev == mask {
                            if prev_odd != odd {
                                return Err(());
                            }
                            dup = true;
                            break;
                        }
                    }
                }
                if dup {
                    continue;
                }
                if len < 2 {
                    result[len] = Some((mask, odd));
                    len += 1;
                }
            }
        }
        Ok(result)
    }
}

#[inline(always)]
fn insert_free_equation(
    basis: &mut [u64; W27_MAX_GROUPS],
    normal: u32,
    odd: bool,
) -> Result<bool, ()> {
    let mut v = u64::from(normal) | (u64::from(odd) << 32);
    while (v as u32) != 0 {
        let p = (v as u32).trailing_zeros() as usize;
        if basis[p] == 0 {
            basis[p] = v;
            return Ok(true);
        }
        v ^= basis[p];
    }
    if v == 0 {
        Ok(false)
    } else {
        Err(())
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn w27_keep_reduced<R>(
    masks: &mut [R],
    rhs: &mut u16,
    widths: &mut [u32; W27_GLOBAL_ROWS],
    kept: &mut usize,
    fixed: usize,
    mask: &[u64],
    weight: u32,
    odd: bool,
    inside_b2: bool,
) -> Result<(), ()>
where
    R: AsRef<[u64]> + AsMut<[u64]> + Copy,
{
    if weight == 0 {
        return if odd { Err(()) } else { Ok(()) };
    }
    if inside_b2 {
        return Ok(());
    }

    for (i, old) in masks[..*kept].iter().enumerate() {
        if &old.as_ref()[..mask.len()] == mask {
            let old_odd = (*rhs & (1u16 << i)) != 0;
            return if old_odd == odd { Ok(()) } else { Err(()) };
        }
    }

    let mut pos = *kept;
    for i in fixed..*kept {
        if weight < widths[i] {
            pos = i;
            break;
        }
    }
    if pos == W27_GLOBAL_ROWS {
        return Ok(());
    }

    let end = (*kept + 1).min(W27_GLOBAL_ROWS);
    if pos + 1 < end {
        masks.copy_within(pos..end - 1, pos + 1);
        widths.copy_within(pos..end - 1, pos + 1);
    }
    masks[pos].as_mut()[..mask.len()].copy_from_slice(mask);
    widths[pos] = weight;

    let below = (1u16 << pos) - 1;
    *rhs = (*rhs & below) | ((*rhs & !below) << 1) | (u16::from(odd) << pos);
    *kept = end;
    Ok(())
}

#[allow(dead_code)]
#[inline(always)]
fn w27_stream_quotients<C, R>(
    cuts: &[C],
    scratch: &mut [u64],
    mut reduce: impl FnMut(&C, &mut [u64]) -> Option<(u32, bool, bool)>,
    masks: &mut [R],
    rhs: &mut u16,
    fixed: usize,
) -> Result<usize, ()>
where
    R: AsRef<[u64]> + AsMut<[u64]> + Copy,
{
    let mut widths = [0u32; W27_GLOBAL_ROWS];
    let mut kept = fixed;

    for cut in cuts {
        if let Some((weight, odd, inside_b2)) = reduce(cut, scratch) {
            w27_keep_reduced(
                masks,
                rhs,
                &mut widths,
                &mut kept,
                fixed,
                scratch,
                weight,
                odd,
                inside_b2,
            )?;
        }
    }
    Ok(kept)
}

#[inline(always)]
fn w27_s87_planes<'a>(
    code: &'a CsrCode,
    labels: &[u8],
    nw: usize,
) -> Option<(&'a [u64], usize, usize)> {
    let stride = code.n_words;
    let k = usize::from(code.s87_k_groups);

    if !code.s87_active
        || !core::ptr::eq(labels, code.s87_group_of.as_slice())
        || stride == 0
        || nw > stride
        || k > W27_MAX_GROUPS
        || code.s87_group_mask.len() / stride < k
    {
        return None;
    }

    Some((&code.s87_group_mask[..], stride, k))
}

#[inline(always)]
fn w27_skip_unrepresented(
    coeff: &[u32],
    planes: Option<(&[u64], usize, usize)>,
    direct_s87: bool,
) -> bool {
    if let Some((_, _, k)) = planes {
        if direct_s87 {
            let represented = if k >= 32 {
                u32::MAX
            } else {
                (1u32 << k) - 1
            };
            for &a in coeff {
                if (a & !represented) != 0 {
                    return false;
                }
            }
            return true;
        }
    }
    false
}

#[allow(dead_code)]
#[inline(always)]
fn w27_family_words<R: AsMut<[u64]>>(
    free: &[u64],
    labels: &[u8],
    slot: impl Fn(u8) -> usize,
    coeff: &[u32],
    planes: Option<(&[u64], usize, usize)>,
    direct_s87: bool,
    rows: &mut [R],
) -> u32 {
    let skip_unrepresented = w27_skip_unrepresented(coeff, planes, direct_s87);

    let mut present = 0u32;
    for (wi, &free_word) in free.iter().enumerate() {
        let mut words = [0u64; W27_MAX_GROUPS];
        let mut live = 0u32;
        let mut remaining = free_word;

        if let Some((table, stride, k)) = planes {
            for g in 0..k {
                let word = table[g * stride + wi] & free_word;
                if word != 0 {
                    remaining &= !word;
                    let s = slot(g as u8);
                    if s < W27_MAX_GROUPS {
                        words[s] |= word;
                        live |= 1u32 << s;
                    }
                }
            }
            if skip_unrepresented {
                remaining = 0;
            }
        }

        while remaining != 0 {
            let b = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            if let Some(&label) = labels.get((wi << 6) + b) {
                let s = slot(label);
                if s < W27_MAX_GROUPS {
                    words[s] |= 1u64 << b;
                    live |= 1u32 << s;
                }
            }
        }

        present |= live;
        for (dst, &a) in rows.iter_mut().zip(coeff) {
            let mut groups = a & live;
            let mut word = 0u64;
            while groups != 0 {
                let s = groups.trailing_zeros() as usize;
                groups &= groups - 1;
                word |= words[s];
            }
            dst.as_mut()[wi] = word;
        }
    }
    present
}

#[inline(always)]
fn w27_family_words_for_family<R: AsMut<[u64]>>(
    family: &W27Family<'_>,
    free: &[u64],
    planes: Option<(&[u64], usize, usize)>,
    direct_s87: bool,
    rows: &mut [R],
) -> u32 {
    let labels = family.group_of;
    let coeff = &family.coeff[..family.len];
    let skip_unrepresented = w27_skip_unrepresented(coeff, planes, direct_s87);

    let mut present = 0u32;
    for (wi, &free_word) in free.iter().enumerate() {
        let mut words = [0u64; W27_MAX_GROUPS];
        let mut live = 0u32;
        let mut remaining = free_word;

        if let Some((table, stride, k)) = planes {
            for g in 0..k {
                let word = table[g * stride + wi] & free_word;
                if word != 0 {
                    remaining &= !word;
                    let s = family.slot(g as u8);
                    if s < W27_MAX_GROUPS {
                        words[s] |= word;
                        live |= 1u32 << s;
                    }
                }
            }
            if skip_unrepresented {
                remaining = 0;
            }
        }

        while remaining != 0 {
            let b = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            if let Some(&label) = labels.get((wi << 6) + b) {
                let s = family.slot(label);
                if s < W27_MAX_GROUPS {
                    words[s] |= 1u64 << b;
                    live |= 1u32 << s;
                }
            }
        }

        present |= live;
        for (dst, &a) in rows.iter_mut().zip(coeff) {
            let mut groups = a & live;
            let mut word = 0u64;
            while groups != 0 {
                let s = groups.trailing_zeros() as usize;
                groups &= groups - 1;
                word |= words[s];
            }
            dst.as_mut()[wi] = word;
        }
    }
    present
}

struct W27CollectCtx<'a> {
    code: &'a CsrCode,
    state: &'a SearchState,
    cur_free: &'a [u64],
    b2: &'a [u64],
    tight_sites: &'a [u32],
    has_pivot: &'a [u64; 4],
    pivots: &'a [PivotRow],
    row_ids: &'a [u16],
    map: &'a [u8; MAX_PW4_WORDS * 64],
    nw: usize,
    repeated_site: bool,
}

impl<'a> W27CollectCtx<'a> {
    #[inline(always)]
    fn reduce_live<const L: u8>(&self, row: &mut [u64], mut odd: bool) -> Option<(u32, bool, bool)> {
        let nw = self.nw;
        let cur_free = self.cur_free;
        let b2 = self.b2;
        let mut ov_any = 0u64;
        for wi in 0..nw {
            ov_any |= row[wi] & cur_free[wi] & b2[wi];
        }
        if ov_any == 0 {
            let mut weight = 0u32;
            for wi in 0..nw {
                row[wi] &= cur_free[wi];
                weight += row[wi].count_ones();
            }
            return Some((weight, odd, false));
        }

        let mut v = PivotRow {
            p: [0; 4],
            combo: [0; 4],
        };
        if self.repeated_site {
            for (t, &site) in self.tight_sites.iter().enumerate() {
                let q = site as usize;
                let wi = q >> 6;
                if wi < nw && (row[wi] & cur_free[wi] & b2[wi] & (1u64 << (q & 63))) != 0 {
                    v.p[t >> 6] |= 1u64 << (t & 63);
                }
            }
        } else {
            for wi in 0..nw {
                let mut ov = row[wi] & cur_free[wi] & b2[wi];
                while ov != 0 {
                    let q = (wi << 6) + ov.trailing_zeros() as usize;
                    ov &= ov - 1;
                    let t = usize::from(self.map[q]);
                    if self.tight_sites.get(t).copied() == Some(q as u32) {
                        v.p[t >> 6] |= 1u64 << (t & 63);
                    }
                }
            }
        }

        for wi in 0..4 {
            let mut remaining = self.has_pivot[wi];
            loop {
                let active = v.p[wi] & remaining;
                if active == 0 {
                    break;
                }
                let b = active.trailing_zeros() as usize;
                let bit = 1u64 << b;
                let t = (wi << 6) + b;
                if t >= self.tight_sites.len() {
                    return None;
                }
                let pr = &self.pivots[t];
                if (pr.p[wi] & bit) == 0 {
                    return None;
                }
                remaining &= (!1u64) << b;
                xor_pivot::<L>(&mut v, pr);
            }
        }

        odd ^= apply_combo::<L>(self.code, Some(self.state), self.row_ids, &v.combo, row)?;

        let mut weight = 0u32;
        let mut inside_b2 = 0u64;
        for wi in 0..nw {
            row[wi] &= cur_free[wi];
            weight += row[wi].count_ones();
            inside_b2 |= row[wi] & b2[wi];
        }
        Some((weight, odd, inside_b2 != 0))
    }

    #[inline(always)]
    fn reduce_quotient<const L: u8>(
        &self,
        cut: &crate::protocols::w25b_w10_lp::QuotientCut,
        dst: &mut [u64],
    ) -> Option<(u32, bool, bool)> {
        if cut.support.len() < self.nw {
            return None;
        }
        let mut odd = false;
        for &id in cut.ids.iter() {
            let r = usize::from(id);
            if r >= self.code.m {
                return None;
            }
            odd ^= self.state.unsatisfied(r);
        }
        dst[..self.nw].copy_from_slice(&cut.support[..self.nw]);
        self.reduce_live::<L>(&mut dst[..self.nw], odd)
    }

    #[inline(always)]
    fn reduce_bb_cut<const L: u8>(
        &self,
        cut: &crate::protocols::w29_bb_fib64::BbCut,
        bb_odd: bool,
        dst: &mut [u64],
    ) -> Option<(u32, bool, bool)> {
        if cut.support.len() < self.nw {
            return None;
        }
        dst[..self.nw].copy_from_slice(&cut.support[..self.nw]);
        self.reduce_live::<L>(&mut dst[..self.nw], bb_odd)
    }
}

w27_entry! {
    #[inline]
    pub(crate) fn collect_at(
        code: &CsrCode,
        state: &SearchState,
        cur_free: &[u64],
        b2: &[u64],
        tight_sites: &[u32],
        has_pivot: &[u64; 4],
        pivots: &[PivotRow],
        row_ids: &[u16],
        allow_bb_bank: bool,
        out: &mut W27GlobalCuts,
    ) -> Result<usize, ()> => collect_body
}

/// Wave 27 `W27-V` + `W27-Y` + `W27-AR` + `W27-BO` (`out_w27ar`, `out_w27bo`) + Astra Max `#102`
/// 5-tier SIMD: Unified zero-heap Schur reduction of BOTH `S87`/`A9a` family rows AND
/// `W25bQuotientCuts` (+ optional `BbBank` on `!PROBE_1R`) modulo `pivots` (`PW = 4`, `nw <= 48`).
#[allow(dead_code)]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_w27_rowspace_globals_pw4(
    code: &CsrCode,
    state: &SearchState,
    cur_free: &[u64],
    b2: &[u64],
    tight_sites: &[u32],
    has_pivot: &[u64; 4],
    pivots: &[PivotRow],
    row_ids: &[u16],
    out: &mut W27GlobalCuts,
) -> Result<usize, ()> {
    collect_at(
        W27Tier::from_validated(state.isa_level),
        code,
        state,
        cur_free,
        b2,
        tight_sites,
        has_pivot,
        pivots,
        row_ids,
        true,
        out,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_w27_rowspace_globals_pw4_opts(
    code: &CsrCode,
    state: &SearchState,
    cur_free: &[u64],
    b2: &[u64],
    tight_sites: &[u32],
    has_pivot: &[u64; 4],
    pivots: &[PivotRow],
    row_ids: &[u16],
    allow_bb_bank: bool,
    out: &mut W27GlobalCuts,
) -> Result<usize, ()> {
    collect_at(
        W27Tier::from_validated(state.isa_level),
        code,
        state,
        cur_free,
        b2,
        tight_sites,
        has_pivot,
        pivots,
        row_ids,
        allow_bb_bank,
        out,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn collect_body<const L: u8>(
    code: &CsrCode,
    state: &SearchState,
    cur_free: &[u64],
    b2: &[u64],
    tight_sites: &[u32],
    has_pivot: &[u64; 4],
    pivots: &[PivotRow],
    row_ids: &[u16],
    allow_bb_bank: bool,
    out: &mut W27GlobalCuts,
) -> Result<usize, ()> {
    #[inline(always)]
    fn matching_rows<R: AsRef<[u64]>>(
        rows: &[R],
        mut valid: u16,
        rhs: u16,
        row: &[u64],
        odd: bool,
    ) -> Result<u16, ()> {
        let mut matches = 0u16;
        while valid != 0 {
            let i = valid.trailing_zeros() as usize;
            let bit = 1u16 << i;
            valid &= valid - 1;

            if &rows[i].as_ref()[..row.len()] == row {
                if ((rhs & bit) != 0) != odd {
                    return Err(());
                }
                matches |= bit;
            }
        }
        Ok(matches)
    }

    out.odd = 0;
    out.pw4_quotient_n = 0;
    let nw = cur_free.len();
    if nw == 0
        || nw > MAX_PW4_WORDS
        || b2.len() < nw
        || tight_sites.len() > 255
        || pivots.len() < tight_sites.len()
        || (nw < code.n.div_ceil(64) && W27Family::remaps_a9(code))
    {
        return Ok(0);
    }

    let mut repeated_site = false;
    {
        let map = &mut out.col_of_site;
        for (t, &site) in tight_sites.iter().enumerate() {
            let q = site as usize;
            if q >= nw * 64 {
                continue;
            }
            let old = usize::from(map[q]);
            if old < t && tight_sites[old] == site {
                repeated_site = true;
            }
            map[q] = t as u8;
        }
    }
    let ctx = W27CollectCtx {
        code,
        state,
        cur_free,
        b2,
        tight_sites,
        has_pivot,
        pivots,
        row_ids,
        map: &out.col_of_site,
        nw,
        repeated_site,
    };

    // Preserve original family slot indices until every cross-source
    // comparison is complete. Only family_keep is compacted for output.
    let mut family_valid = 0u16;
    let mut family_keep = 0u16;

    if let Some((family, syn)) =
        W27Family::from_code_for_state(code, state.s87_syn, state.blk_syn, cur_free)?
    {
        let planes = w27_s87_planes(code, family.group_of, nw);
        let live_groups = w27_family_words_for_family(
            &family,
            cur_free,
            planes,
            planes.is_some() && !W27Family::remaps_a9(code),
            &mut out.masks[..family.len],
        );

        let mut all_basis = [0u64; W27_MAX_GROUPS];
        let mut kept_basis = [0u64; W27_MAX_GROUPS];

        for i in 0..family.len {
            let a = family.coeff[i];
            let normal = a & live_groups;
            let base_odd = ((a & syn).count_ones() & 1) != 0;

            insert_free_equation(&mut all_basis, normal, base_odd)?;

            let Some((weight, odd, inside_b2)) =
                ctx.reduce_live::<L>(&mut out.masks[i][..nw], base_odd)
            else {
                continue;
            };

            if weight == 0 {
                if odd {
                    return Err(());
                }
                continue;
            }

            let same = matching_rows(
                &out.masks[..],
                family_valid,
                out.odd,
                &out.masks[i][..nw],
                odd,
            )?;

            let bit = 1u16 << i;
            family_valid |= bit;
            out.odd |= u16::from(odd) << i;

            if !inside_b2
                && (same & family_keep) == 0
                && insert_free_equation(&mut kept_basis, normal, base_odd)?
            {
                family_keep |= bit;
            }
        }
    }

    let family_rhs = out.odd;
    out.odd = 0;
    let mut fixed = 0usize;

    while family_keep != 0 {
        let i = family_keep.trailing_zeros() as usize;
        family_keep &= family_keep - 1;

        if i != fixed {
            out.masks.swap(fixed, i);
        }
        out.odd |= ((family_rhs >> i) & 1) << fixed;
        fixed += 1;
    }

    let cuts = if code.w25b_quotient.active {
        &code.w25b_quotient.cuts[..]
    } else {
        &[]
    };
    let mut scratch = [0u64; MAX_PW4_WORDS];
    let mut widths = [0u32; W27_GLOBAL_ROWS];
    let mut kept = fixed;

    for cut in cuts {
        if let Some((weight, odd, inside_b2)) = ctx.reduce_quotient::<L>(cut, &mut scratch[..nw]) {
            w27_keep_reduced(
                &mut out.masks[..],
                &mut out.odd,
                &mut widths,
                &mut kept,
                fixed,
                &scratch[..nw],
                weight,
                odd,
                inside_b2,
            )?;
        }
    }

    if allow_bb_bank && code.n.div_ceil(64) <= nw {
        if let Some(bank) = code.w29_bb_bank.as_deref() {
            if !bank.cuts.is_empty() {
                if let Some(bb_rhs) =
                    crate::protocols::w29_bb_fib64::bb_rhs_bits(&bank.by_check, &state.syndrome)
                {
                    for (i, cut) in bank.cuts.iter().enumerate() {
                        let bb_odd = ((bb_rhs >> i) & 1) != 0;
                        if let Some((weight, odd, inside_b2)) =
                            ctx.reduce_bb_cut::<L>(cut, bb_odd, &mut scratch[..nw])
                        {
                            w27_keep_reduced(
                                &mut out.masks[..],
                                &mut out.odd,
                                &mut widths,
                                &mut kept,
                                fixed,
                                &scratch[..nw],
                                weight,
                                odd,
                                inside_b2,
                            )?;
                        }
                    }
                }
            }
        }
    }

    out.pw4_quotient_n = kept - fixed;
    Ok(kept)
}

/// Wave 27 `W27-AP/AQ` (`out_w27aq`, `#419`): Zero-heap Schur-reduced global rowspace + quotient
/// collector for wide `nw in 49..=88` (`PW512`) codes! Detects `0 = 1` and opposite-RHS
/// contradictions across ALL family rows AND ALL `code.w25b_quotient.cuts` before any gap gate.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_w27_globals_wide(
    code: &CsrCode,
    free: &[u64],
    b2: &[u64],
    s87_syn: u32,
    blk_syn: u64,
    unsatisfied: impl Fn(usize) -> bool,
    mut reduce: impl FnMut(&mut [u64], &mut bool),
    out: &mut W27GlobalCuts,
) -> Result<usize, ()> {
    fn keep_reduced(
        out: &mut W27GlobalCuts,
        widths: &mut [u32; W27_GLOBAL_ROWS],
        kept: &mut usize,
        fixed: usize,
        mask: &[u64],
        odd: bool,
        b2: &[u64],
    ) -> Result<(), ()> {
        let weight = mask.iter().map(|word| word.count_ones()).sum::<u32>();
        let inside_b2 = mask.iter().zip(b2).any(|(&word, &sat)| (word & sat) != 0);
        w27_keep_reduced(
            &mut out.masks[..],
            &mut out.odd,
            widths,
            kept,
            fixed,
            mask,
            weight,
            odd,
            inside_b2,
        )
    }

    out.odd = 0;
    let nw = code.n_words;
    if nw == 0
        || nw > MAX_WORDS
        || code.n.div_ceil(64) != nw
        || free.len() < nw
        || b2.len() < nw
    {
        return Ok(0);
    }
    let free = &free[..nw];
    let b2 = &b2[..nw];
    let tail = code.n & 63;
    if tail != 0 && (free[nw - 1] >> tail) != 0 {
        return Ok(0);
    }

    let mut widths = [0u32; W27_GLOBAL_ROWS];
    let mut kept = 0usize;
    let mut row = [0u64; MAX_WORDS];

    if let Some((family, syndrome)) =
        W27Family::from_code_for_state(code, s87_syn, blk_syn, free)?
    {
        let planes = w27_s87_planes(code, family.group_of, nw);
        let present = w27_family_words_for_family(
            &family,
            free,
            planes,
            planes.is_some() && !W27Family::remaps_a9(code),
            &mut out.masks[..family.len],
        );

        let mut basis = [0u64; W27_MAX_GROUPS];
        for i in 0..family.len {
            let coeff = family.coeff[i];
            let mut odd = ((coeff & syndrome).count_ones() & 1) != 0;
            insert_free_equation(&mut basis, coeff & present, odd)?;

            row[..nw].copy_from_slice(&out.masks[i][..nw]);
            reduce(&mut row[..nw], &mut odd);
            let fixed = kept;
            keep_reduced(
                out,
                &mut widths,
                &mut kept,
                fixed,
                &row[..nw],
                odd,
                b2,
            )?;
        }
    }

    let fixed = kept;
    if code.w25b_quotient.active {
        'cuts: for cut in &code.w25b_quotient.cuts {
            if cut.support.len() < nw {
                continue;
            }
            let mut odd = false;
            for &id in cut.ids.iter() {
                let r = usize::from(id);
                if r >= code.m {
                    continue 'cuts;
                }
                odd ^= unsatisfied(r);
            }
            let mut hit_b2_pre = 0u64;
            for wi in 0..nw {
                let v = cut.support[wi] & free[wi];
                row[wi] = v;
                hit_b2_pre |= v & b2[wi];
            }
            if hit_b2_pre != 0 {
                reduce(&mut row[..nw], &mut odd);
            }
            keep_reduced(
                out,
                &mut widths,
                &mut kept,
                fixed,
                &row[..nw],
                odd,
                b2,
            )?;
        }
    }

    Ok(kept)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TJoinBound {
    Cost(u16),
    Infeasible,
}

/// Zero-heap `17 x 17` distance matrix (`~580 B` stack) + active-vertex Floyd-Warshall +
/// sound `14/16`-terminal contraction to `BOUNDARY` + zero-stack `t <= 4` fast paths!
pub struct DialGraph16 {
    odd_rows: u16,
    row_count: usize,
    distance: [[u16; VERTICES]; VERTICES],
}

impl DialGraph16 {
    #[inline]
    pub fn new(odd_rows: u16) -> Self {
        Self::with_row_count(odd_rows, MAX_ROWS)
    }

    #[inline]
    pub fn with_row_count(odd_rows: u16, row_count: usize) -> Self {
        let mut distance = [[INF; VERTICES]; VERTICES];
        let rc = row_count.min(MAX_ROWS);
        for i in 0..rc {
            distance[i][i] = 0;
        }
        distance[BOUNDARY][BOUNDARY] = 0;
        Self {
            odd_rows,
            row_count: rc,
            distance,
        }
    }

    #[inline]
    pub fn add_edge(&mut self, u: usize, v: usize, price: u8) {
        debug_assert!(u < VERTICES && v < VERTICES);
        if u < BOUNDARY && u >= self.row_count {
            for k in self.row_count..=u {
                self.distance[k][k] = 0;
            }
            self.row_count = u + 1;
        }
        if v < BOUNDARY && v >= self.row_count {
            for k in self.row_count..=v {
                self.distance[k][k] = 0;
            }
            self.row_count = v + 1;
        }
        let d = self.distance[u][v].min(u16::from(price));
        self.distance[u][v] = d;
        self.distance[v][u] = d;
    }

    pub fn solve(&self) -> TJoinBound {
        graph_at(W27Tier(0), self)
    }

    #[inline(always)]
    fn solve_body<const L: u8>(&self) -> TJoinBound {
        if self.odd_rows == 0 {
            return TJoinBound::Cost(0);
        }

        let mut d = self.distance;
        let mut keep = self.odd_rows;

        // Sound relaxation (`out_w27n §1`): when > 12 odd rows exist, contract the highest-indexed
        // odd row vertices into `BOUNDARY` at zero cost and transfer their parity by XOR.
        while keep.count_ones() > 12 {
            let u = (u16::BITS - 1 - keep.leading_zeros()) as usize;
            keep ^= 1u16 << u;
            d[u][BOUNDARY] = 0;
            d[BOUNDARY][u] = 0;
        }

        let mut terminals = [0usize; 12];
        let mut n = 0usize;
        let mut bits = keep;
        while bits != 0 {
            terminals[n] = bits.trailing_zeros() as usize;
            n += 1;
            bits &= bits - 1;
        }
        if (n & 1) != 0 {
            terminals[n] = BOUNDARY;
            n += 1;
        }

        // Active-vertex Floyd-Warshall (`#342` #2): iterate only `0..row_count` + `BOUNDARY`
        // (`(row_count+1)^3`: `27` vs `4,913` ops at `row_count == 2`!).
        let mut active = [0usize; VERTICES];
        let rc = self.row_count.min(MAX_ROWS);
        for i in 0..rc {
            active[i] = i;
        }
        active[rc] = BOUNDARY;
        let act = &active[..=rc];
        for &k in act {
            let via = d[k];
            for &i in act {
                let left = d[i][k];
                if left == INF {
                    continue;
                }
                for &j in act {
                    let cand = left.saturating_add(via[j]);
                    if cand < d[i][j] {
                        d[i][j] = cand;
                    }
                }
            }
        }

        // Zero-stack fast paths for `t == 2` and `t == 4` (`> 80%` of calls, `#342` #1)!
        match n {
            0 => TJoinBound::Cost(0),
            2 => match d[terminals[0]][terminals[1]] {
                cost if cost >= INF => TJoinBound::Infeasible,
                cost => TJoinBound::Cost(cost),
            },
            4 => {
                let (t0, t1, t2, t3) = (terminals[0], terminals[1], terminals[2], terminals[3]);
                let p0 = d[t0][t1].saturating_add(d[t2][t3]);
                let p1 = d[t0][t2].saturating_add(d[t1][t3]);
                let p2 = d[t0][t3].saturating_add(d[t1][t2]);
                match p0.min(p1).min(p2) {
                    cost if cost >= INF => TJoinBound::Infeasible,
                    cost => TJoinBound::Cost(cost),
                }
            }
            6 | 8 => small_at(W27Tier(L), &d, &terminals[..n]),
            _ => wide_at(W27Tier(L), &d, &terminals[..n]),
        }
    }
}

#[inline(always)]
fn graph_kernel<const L: u8>(g: &DialGraph16) -> TJoinBound {
    g.solve_body::<L>()
}

w27_entry! {
    #[inline]
    fn graph_at(g: &DialGraph16) -> TJoinBound => graph_kernel
}

w27_entry! {
    #[inline(never)]
    fn small_at(d: &[[u16; VERTICES]; VERTICES], t: &[usize]) -> TJoinBound => matching_cost_small
}

w27_entry! {
    #[inline(never)]
    fn wide_at(d: &[[u16; VERTICES]; VERTICES], t: &[usize]) -> TJoinBound => matching_cost_wide
}

#[inline(always)]
fn matching_cost_small<const L: u8>(d: &[[u16; VERTICES]; VERTICES], t: &[usize]) -> TJoinBound {
    let mut dp = [INF; 256];
    dp[0] = 0;
    let end = 1usize << t.len();

    for mask in 1usize..end {
        if (mask.count_ones() & 1) != 0 {
            continue;
        }
        let first = mask.trailing_zeros() as usize;
        let rest = mask & (mask - 1);
        let mut partners = rest;
        let mut best = INF;
        while partners != 0 {
            let next = partners.trailing_zeros() as usize;
            partners &= partners - 1;
            let tail = dp[rest ^ (1usize << next)];
            best = best.min(d[t[first]][t[next]].saturating_add(tail));
        }
        dp[mask] = best;
    }

    match dp[end - 1] {
        cost if cost >= INF => TJoinBound::Infeasible,
        cost => TJoinBound::Cost(cost),
    }
}

#[inline(always)]
fn matching_cost_wide<const L: u8>(d: &[[u16; VERTICES]; VERTICES], t: &[usize]) -> TJoinBound {
    let mut dp = [INF; 4096];
    dp[0] = 0;
    let end = 1usize << t.len();

    for mask in 1usize..end {
        if (mask.count_ones() & 1) != 0 {
            continue;
        }
        let first = mask.trailing_zeros() as usize;
        let rest = mask & (mask - 1);
        let mut partners = rest;
        let mut best = INF;
        while partners != 0 {
            let next = partners.trailing_zeros() as usize;
            partners &= partners - 1;
            let tail = dp[rest ^ (1usize << next)];
            best = best.min(d[t[first]][t[next]].saturating_add(tail));
        }
        dp[mask] = best;
    }

    match dp[end - 1] {
        cost if cost >= INF => TJoinBound::Infeasible,
        cost => TJoinBound::Cost(cost),
    }
}

pub type PriceFn = fn(usize, u64, u64, u64) -> u8;

/// Standard `PW4` residual price `rho_q = 4 - (b0_q + 2*b1_q)` for `B_2`-free sites (`b2_q == 0`).
#[inline(always)]
pub fn pw4_initial_price(q: usize, b0: u64, b1: u64, _b2: u64) -> u8 {
    let shift = q & 63;
    let lo = ((b0 >> shift) & 1) as u8;
    let hi = ((b1 >> shift) & 1) as u8;
    4 - (lo + 2 * hi)
}

#[derive(Clone, Copy)]
pub struct FrozenPw4<'a> {
    /// Active free mask (`free` must have zero padding bits in its last word).
    pub free: &'a [u64],
    pub b0: &'a [u64],
    pub b1: &'a [u64],
    pub b2: &'a [u64],
    pub price: PriceFn,
}

#[derive(Clone, Copy)]
struct Candidate {
    sites: [u16; MAX_SUPPORT],
    rho: [u8; MAX_SUPPORT],
    hash: u64,
    len: u8,
    min_rho: u8,
    odd: bool,
}

impl Candidate {
    const EMPTY: Self = Self {
        sites: [0; MAX_SUPPORT],
        rho: [0; MAX_SUPPORT],
        hash: 0xcbf2_9ce4_8422_2325,
        len: 0,
        min_rho: u8::MAX,
        odd: false,
    };

    #[inline(always)]
    fn rank(&self) -> (bool, u8, Reverse<u8>) {
        // Odd rows get strictly first access to both the candidate pool and the 16-row graph!
        (!self.odd, self.len, Reverse(self.min_rho))
    }
}

#[derive(Clone, Copy)]
struct Edge {
    site: u16,
    a: u8,
    b: u8,
    price: u8,
}

impl Edge {
    const EMPTY: Self = Self {
        site: 0,
        a: 0,
        b: BOUNDARY as u8,
        price: 0,
    };
}

#[inline(always)]
fn site_slot(table: &[u16; 256], edges: &[Edge; MAX_EDGES], site: u16) -> usize {
    let hash = u32::from(site).wrapping_mul(0x9e37_79b1);
    let mut slot = (hash >> 24) as usize;
    loop {
        let id = table[slot];
        if id == VACANT || edges[usize::from(id)].site == site {
            return slot;
        }
        slot = (slot + 1) & 255;
    }
}

/// 100% stack-resident zero-heap `T-Join` builder (`out_w27n §2` + Astra Max `#102` `MaybeUninit`
/// + 5-tier SIMD) shared by both child `W19R2Scratch::probe_transfer` (`s14.rs`) and parent `S18-Cut`.
pub struct TJoinBuilder<'a> {
    view: FrozenPw4<'a>,
    rows: [MaybeUninit<Candidate>; MAX_CANDIDATES],
    order: [u8; MAX_CANDIDATES],
    len: usize,
    inconsistent: bool,
    tier: W27Tier,
}

impl<'a> TJoinBuilder<'a> {
    #[inline]
    pub fn new(view: FrozenPw4<'a>) -> Self {
        Self::with_tier(view, W27Tier(0))
    }

    #[inline]
    pub(crate) fn with_tier(view: FrozenPw4<'a>, tier: W27Tier) -> Self {
        let nw = view.free.len();
        debug_assert!(view.b0.len() >= nw && view.b1.len() >= nw && view.b2.len() >= nw);
        Self {
            view,
            rows: [MaybeUninit::uninit(); MAX_CANDIDATES],
            order: [0; MAX_CANDIDATES],
            len: 0,
            inconsistent: false,
            tier,
        }
    }

    #[inline(always)]
    fn row(&self, id: usize) -> &Candidate {
        debug_assert!(id < self.len);
        unsafe { self.rows[id].assume_init_ref() }
    }

    /// Offer an exact residual equation (`rhs` already reflects all fixed-site substitutions).
    /// Rejects any equation touching `view.b2`, catches `0 = 1` and opposite-RHS duplicate
    /// contradictions, and inserts into the odd-first ranked fixed-size stack pool.
    #[inline]
    pub fn offer(&mut self, row: &[u64], rhs: bool) {
        offer_at(self.tier, self, row, rhs);
    }

    #[inline(always)]
    fn offer_body(&mut self, row: &[u64], rhs: bool) {
        if self.inconsistent {
            return;
        }
        let v = self.view;
        let nw = v.free.len();
        if row.len() < nw || v.b0.len() < nw || v.b1.len() < nw || v.b2.len() < nw {
            return;
        }
        let mut c = Candidate {
            odd: rhs,
            ..Candidate::EMPTY
        };

        for w in 0..nw {
            let mut bits = row[w] & v.free[w];
            if (bits & v.b2[w]) != 0 {
                return;
            }
            if bits != 0 && w > usize::from(u16::MAX) / 64 {
                return;
            }
            while bits != 0 {
                let i = usize::from(c.len);
                if i == MAX_SUPPORT {
                    return;
                }
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;

                let q = (w << 6) + bit;
                let price = (v.price)(q, v.b0[w], v.b1[w], v.b2[w]);
                c.sites[i] = q as u16;
                c.rho[i] = price;
                c.min_rho = c.min_rho.min(price);
                c.hash = (c.hash ^ (q as u64)).wrapping_mul(0x100_0000_01b3);
                c.len += 1;
            }
        }

        if c.len == 0 {
            self.inconsistent = rhs;
            return;
        }

        for id in 0..self.len {
            let old = self.row(id);
            if old.hash == c.hash && old.len == c.len && old.sites == c.sites {
                self.inconsistent = old.odd != c.odd;
                return;
            }
        }

        let rank = c.rank();
        let mut pos = 0usize;
        while pos < self.len && self.row(usize::from(self.order[pos])).rank() <= rank {
            pos += 1;
        }
        if pos == MAX_CANDIDATES {
            return;
        }

        let new_len = (self.len + 1).min(MAX_CANDIDATES);
        let id = if self.len < MAX_CANDIDATES {
            self.len as u8
        } else {
            self.order[MAX_CANDIDATES - 1]
        };
        self.rows[usize::from(id)].write(c);
        self.order.copy_within(pos..new_len - 1, pos + 1);
        self.order[pos] = id;
        self.len = new_len;
    }

    #[inline(always)]
    pub fn inconsistent(&self) -> bool {
        self.inconsistent
    }

    #[inline(always)]
    pub fn has_odd_row(&self) -> bool {
        self.len != 0 && self.row(usize::from(self.order[0])).odd
    }

    #[cold]
    #[inline(never)]
    pub fn solve(&self) -> TJoinBound {
        if self.inconsistent {
            return TJoinBound::Infeasible;
        }
        if !self.has_odd_row() {
            return TJoinBound::Cost(0);
        }

        let mut table = [VACANT; 256];
        let mut edges = [Edge::EMPTY; MAX_EDGES];
        let mut edge_count = 0usize;
        let mut row_count = 0usize;
        let mut odd_rows = 0u16;

        for &id in &self.order[..self.len] {
            if row_count == MAX_ROWS {
                break;
            }
            let c = self.row(usize::from(id));
            let n = usize::from(c.len);

            // Atomic preflight: reject entire row if any site would reach degree 3 or edges > 96.
            let mut fresh = 0usize;
            let mut fits = true;
            for &site in &c.sites[..n] {
                let slot = site_slot(&table, &edges, site);
                let eid = table[slot];
                if eid == VACANT {
                    fresh += 1;
                } else if edges[usize::from(eid)].b != BOUNDARY as u8 {
                    fits = false;
                    break;
                }
            }
            if !fits || edge_count + fresh > MAX_EDGES {
                continue;
            }

            for i in 0..n {
                let site = c.sites[i];
                let slot = site_slot(&table, &edges, site);
                let eid = table[slot];
                if eid == VACANT {
                    edges[edge_count] = Edge {
                        site,
                        a: row_count as u8,
                        b: BOUNDARY as u8,
                        price: c.rho[i],
                    };
                    table[slot] = edge_count as u16;
                    edge_count += 1;
                } else {
                    edges[usize::from(eid)].b = row_count as u8;
                }
            }

            if c.odd {
                odd_rows |= 1u16 << row_count;
            }
            row_count += 1;
        }

        let mut graph = DialGraph16::with_row_count(odd_rows, row_count);
        for e in &edges[..edge_count] {
            graph.add_edge(usize::from(e.a), usize::from(e.b), e.price);
        }
        graph_at(self.tier, &graph)
    }
}

#[inline(always)]
fn offer_kernel<const L: u8>(b: &mut TJoinBuilder<'_>, r: &[u64], rhs: bool) {
    b.offer_body(r, rhs);
}

w27_entry! {
    #[inline]
    fn offer_at(b: &mut TJoinBuilder<'_>, r: &[u64], rhs: bool) -> () => offer_kernel
}

#[inline(always)]
pub(crate) fn xor_check_row_slice(code: &CsrCode, row: usize, dst: &mut [u64], nw: usize) {
    if code.dense_w >= nw && !code.dense_row_bits.is_empty() {
        let base = row * code.dense_w;
        for w in 0..nw {
            unsafe {
                *dst.get_unchecked_mut(w) ^= *code.dense_row_bits.get_unchecked(base + w);
            }
        }
    } else if code.has_u16_hr {
        for &q_u16 in code.hr_u16(row) {
            let q = q_u16 as usize;
            let w = q >> 6;
            if w < nw {
                dst[w] ^= 1u64 << (q & 63);
            }
        }
    } else {
        for &q_u32 in code.hr(row) {
            let q = q_u32 as usize;
            let w = q >> 6;
            if w < nw {
                dst[w] ^= 1u64 << (q & 63);
            }
        }
    }
}

/// Wave 27 `W27-AD` (`out_w27ad`, `#380`): zero-bitboard scalar RHS classifier over
/// `null_src[..nsl]` (`nsl <= 48`). Returns `(null_valid_mask, null_odd_mask)` so newly-odd
/// cached Schur rows are promoted into Phase 1 of `T-Join` and odd-first into `Rank-2`!
#[inline(always)]
fn classify_null_src_rhs(
    code: &CsrCode,
    state: &SearchState,
    piv_row_id: &[u16],
    null_src_row: &[u16],
    null_src_combo: &[[u64; 4]],
    null_src_len: usize,
) -> (u64, u64) {
    let nsl = null_src_len
        .min(null_src_row.len())
        .min(null_src_combo.len())
        .min(48);
    let (mut valid_mask, mut odd_mask) = (0u64, 0u64);
    'rows: for si in 0..nsl {
        let c = null_src_row[si] as usize;
        if c >= code.m {
            continue;
        }
        let mut rhs = state.unsatisfied(c);
        let combo = null_src_combo[si];
        for wi in 0..4 {
            let mut cm = combo[wi];
            while cm != 0 {
                let j = (wi << 6) + (cm.trailing_zeros() as usize);
                cm &= cm - 1;
                let Some(&piv) = piv_row_id.get(j) else {
                    continue 'rows;
                };
                let r = piv as usize;
                if r >= code.m {
                    continue 'rows;
                }
                rhs ^= state.unsatisfied(r);
            }
        }
        let bit = 1u64 << si;
        valid_mask |= bit;
        if rhs {
            odd_mask |= bit;
        }
    }
    (valid_mask, odd_mask)
}

#[inline(always)]
fn reconstruct_null_src_row<const L: u8>(
    code: &CsrCode,
    piv_row_id: &[u16],
    c: usize,
    combo: [u64; 4],
    dst: &mut Words,
    nw: usize,
) {
    let words = if code.dense_w >= nw && !code.dense_row_bits.is_empty() {
        dst.copy(dense_check(code, c, nw))
    } else {
        let words = dst.clear_prefix(nw);
        xor_check_row_slice(code, c, words, nw);
        words
    };
    // `classify_null_src_rhs` has validated `c` and every set combo bit.
    let result = apply_combo::<L>(code, None, piv_row_id, &combo, words);
    debug_assert!(result.is_some());
}

#[derive(Clone, Copy)]
pub(crate) struct Parent<'a> {
    pub(crate) code: &'a CsrCode,
    pub(crate) state: &'a SearchState,
    pub(crate) cur_free: &'a [u64],
    pub(crate) b0: &'a [u64],
    pub(crate) b1: &'a [u64],
    pub(crate) b2: &'a [u64],
    pub(crate) wt: usize,
    pub(crate) budget: usize,
    pub(crate) total_d4: i64,
    pub(crate) target_d4: i64,
    pub(crate) last_k: usize,
    pub(crate) last_has_pivot: &'a [u64],
    pub(crate) pivots: &'a [PivotRow],
    pub(crate) piv_row_id: &'a [u16],
    pub(crate) null_src_row: &'a [u16],
    pub(crate) null_src_combo: &'a [[u64; 4]],
    pub(crate) null_src_len: usize,
}

pub(crate) struct ParentMemo {
    rem: Words,
    bias: Option<Option<bool>>,
    null: Option<(u64, u64)>,
    below: Option<bool>,
}

impl ParentMemo {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            rem: Words::new(),
            bias: None,
            null: None,
            below: None,
        }
    }
}

impl Parent<'_> {
    #[inline(always)]
    fn one<'m, const L: u8>(
        self,
        m: &'m mut ParentMemo,
        base: bool,
    ) -> Option<(&'m [u64], bool)> {
        let bias = match m.bias {
            Some(result) => result,
            None => {
                let result = reduce_1f_pw4::<L>(
                    self.code,
                    self.state,
                    self.cur_free,
                    self.last_k,
                    self.last_has_pivot,
                    self.pivots,
                    self.piv_row_id,
                    false,
                    &mut m.rem,
                );
                m.bias = Some(result);
                result
            }
        }?;
        Some((&m.rem[..], bias ^ base))
    }

    #[inline(always)]
    fn null_masks(self, m: &mut ParentMemo) -> (u64, u64) {
        *m.null.get_or_insert_with(|| {
            classify_null_src_rhs(
                self.code,
                self.state,
                self.piv_row_id,
                self.null_src_row,
                self.null_src_combo,
                self.null_src_len,
            )
        })
    }

    #[inline(always)]
    fn exact(self, m: &mut ParentMemo, rb: usize, gap: i64) -> bool {
        let even = self.code.parity.even;
        rank2_exact(even, rb, self.total_d4)
            || (!even
                && gap <= 4
                && *m.below.get_or_insert_with(|| {
                    top_k_below_demand(
                        self.cur_free,
                        self.b0,
                        self.b1,
                        self.b2,
                        rb.saturating_sub(1),
                        self.total_d4,
                    )
                }))
    }
}

w27_entry! {
    #[inline]
    pub(crate) fn parent_tjoin_at(
        p: Parent<'_>,
        memo: &mut ParentMemo,
        cut_ca: &[u64],
        cut_stride: usize,
        last_cut_cnt: usize,
        global_cuts: Option<(&W27GlobalCuts, usize)>,
    ) -> bool => parent_tjoin_body
}

w27_entry! {
    #[inline]
    pub(crate) fn parent_rank2_at(
        p: Parent<'_>,
        memo: &mut ParentMemo,
        global_rows: [Option<(&[u64], bool)>; 2],
    ) -> bool => parent_rank2_body
}

w27_entry! {
    #[inline]
    pub(crate) fn parent_rank4_at(
        p: Parent<'_>,
        memo: &mut ParentMemo,
        ca: &[u64],
        stride: usize,
        ncuts: usize,
        globals: Option<(&W27GlobalCuts, usize)>,
    ) -> bool => parent_rank4_body
}

/// Parent-node zero-heap, zero-`NW`-generic Schur-Projected Residual `T-Join` pruner (`W27-P1`).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn apply_w27_schur_tjoin_parent_pw4(
    code: &CsrCode,
    state: &SearchState,
    cur_free: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    wt: usize,
    budget: usize,
    total_d4: i64,
    target_d4: i64,
    cut_ca: &[u64],
    cut_stride: usize,
    last_cut_cnt: usize,
    last_k: usize,
    last_has_pivot: [u64; 4],
    pivots: &[PivotRow],
    piv_row_id: &[u16],
    null_src_row: &[u16],
    null_src_combo: &[[u64; 4]],
    null_src_len: usize,
    global_cuts: Option<(&W27GlobalCuts, usize)>,
) -> bool {
    let mut memo = ParentMemo::new();
    let p = Parent {
        code,
        state,
        cur_free,
        b0,
        b1,
        b2,
        wt,
        budget,
        total_d4,
        target_d4,
        last_k,
        last_has_pivot: &last_has_pivot,
        pivots,
        piv_row_id,
        null_src_row,
        null_src_combo,
        null_src_len,
    };
    parent_tjoin_at(
        W27Tier::from_validated(state.isa_level),
        p,
        &mut memo,
        cut_ca,
        cut_stride,
        last_cut_cnt,
        global_cuts,
    )
}

#[inline(always)]
fn parent_tjoin_body<const L: u8>(
    p: Parent<'_>,
    memo: &mut ParentMemo,
    cut_ca: &[u64],
    cut_stride: usize,
    last_cut_cnt: usize,
    global_cuts: Option<(&W27GlobalCuts, usize)>,
) -> bool {
    let Parent {
        code,
        cur_free,
        b0,
        b1,
        b2,
        wt,
        budget,
        total_d4,
        target_d4,
        last_k,
        piv_row_id,
        null_src_row,
        null_src_combo,
        ..
    } = p;
    let nw = cur_free.len();
    if nw == 0 || nw > MAX_WORDS || b0.len() < nw || b1.len() < nw || b2.len() < nw {
        return false;
    }
    let parity_mismatch = code.parity.even && ((wt ^ budget) & 1) != 0;
    let limit_d4 = if parity_mismatch {
        if budget == 0 {
            return true;
        }
        target_d4.min(4 * ((budget - 1) as i64))
    } else {
        target_d4
    };
    if total_d4 > limit_d4 {
        return true;
    }
    let Some(eff_gap) = limit_d4.checked_sub(total_d4) else {
        return false;
    };
    if eff_gap > 16 {
        return false;
    }
    let rem_gap = target_d4.saturating_sub(total_d4);

    let view = FrozenPw4 {
        free: cur_free,
        b0: &b0[..nw],
        b1: &b1[..nw],
        b2: &b2[..nw],
        price: pw4_initial_price,
    };
    let mut builder = TJoinBuilder::with_tier(view, W27Tier(L));

    // Odd Source 1: Stalled `cut_ca` rows (still exact odd equations on `cur_free`; `builder.offer`
    // rejects any row touching current `b2`).
    if last_cut_cnt > 0 && cut_stride >= nw {
        let max_c = last_cut_cnt.min(cut_ca.len() / cut_stride);
        for ci in 0..max_c {
            let off = ci * cut_stride;
            builder.offer(&cut_ca[off..off + nw], true);
            if builder.inconsistent() {
                return true;
            }
        }
    }

    // Odd Source 2: Schur-reduced `1_F` when exact cardinality `|x| == budget` is certified!
    let local_exact = if budget == 0 {
        true
    } else if total_d4 > 4 * ((budget - 1) as i64) {
        true
    } else if rem_gap <= 4 {
        let (mut p2, mut p1, mut p0, mut p10) = (0i64, 0i64, 0i64, 0i64);
        for w in 0..nw {
            let f = cur_free[w];
            let b2w = b2[w] & f;
            let b1w = b1[w] & f;
            let b0w = b0[w] & f;
            p2 += b2w.count_ones() as i64;
            p1 += b1w.count_ones() as i64;
            p0 += b0w.count_ones() as i64;
            p10 += (b1w & b0w).count_ones() as i64;
        }
        crate::protocols::s18_tightker::top_k_sum_d4(
            (budget - 1) as i64,
            p2,
            p10,
            p1 - p10,
            p0 - p10,
        ) < total_d4
    } else {
        false
    };

    if local_exact && code.parity.even && ((wt + budget) & 1) != 0 {
        return true;
    }

    if (local_exact || code.parity.even) && last_k <= 255 {
        let base_odd = if code.parity.even {
            (wt & 1) != 0
        } else {
            (budget & 1) != 0
        };
        if let Some((row, par_rhs)) = p.one::<L>(memo, base_odd) {
            builder.offer(row, par_rhs);
            if builder.inconsistent() {
                return true;
            }
        }
    }

    // Odd Source 3 (`W27-V`): Schur-reduced `S87`/`A9a` global rowspace odd cuts.
    if let Some((cuts, global_n)) = global_cuts {
        for i in cuts.ids(global_n, true) {
            builder.offer(cuts.mask(i, nw), true);
            if builder.inconsistent() {
                return true;
            }
        }
    }

    // Odd Source 4 (`W27-AD`): promote newly-odd `null_src` rows into Phase 1.
    let (null_valid_mask, null_odd_mask) = p.null_masks(memo);
    let mut row_tmp = Words::new();
    {
        let mut om = null_odd_mask;
        while om != 0 {
            let si = om.trailing_zeros() as usize;
            om &= om - 1;
            reconstruct_null_src_row::<L>(
                code,
                piv_row_id,
                null_src_row[si] as usize,
                null_src_combo[si],
                &mut row_tmp,
                nw,
            );
            builder.offer(&row_tmp[..], true);
            if builder.inconsistent() {
                return true;
            }
        }
    }

    // Immediate fast exit BEFORE reconstructing any even `null_src` rows (`out_w27n §3B`)!
    if builder.inconsistent() {
        return true;
    }
    if !builder.has_odd_row() {
        return false;
    }

    // Phase 2a (`W27-V`): Schur-reduced even global cuts bridge paths between odd vertices.
    if let Some((cuts, global_n)) = global_cuts {
        for i in cuts.ids(global_n, false) {
            builder.offer(cuts.mask(i, nw), false);
            if builder.inconsistent() {
                return true;
            }
        }
    }

    // Phase 2b: Reconstruct remaining even `null_src` Schur rows to bridge paths between odd vertices!
    {
        let mut em = null_valid_mask & !null_odd_mask;
        while em != 0 {
            let si = em.trailing_zeros() as usize;
            em &= em - 1;
            reconstruct_null_src_row::<L>(
                code,
                piv_row_id,
                null_src_row[si] as usize,
                null_src_combo[si],
                &mut row_tmp,
                nw,
            );
            builder.offer(&row_tmp[..], false);
            if builder.inconsistent() {
                return true;
            }
        }
    }

    match builder.solve() {
        TJoinBound::Infeasible => true,
        TJoinBound::Cost(tau) => i64::from(tau) > eff_gap,
    }
}

/// Wave 27 `W27-P2c` (`out_w27m §2-3`, `#336`): Exact `O(1)` (~30 ops, 40 B stack, 0 allocs,
/// 0 `<const NW>`) Rank-2 `F_2^2` Parity-Hyperplane + Load-4 Cardinality Relaxation!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W27Rank2 {
    Skip,
    Prune,
    Keep {
        force_zero_buckets: u32,
        force_one_buckets: u32,
    },
}

#[inline(always)]
fn split(m: u64, n: u8, yes: u64) -> [(u64, u8); 2] {
    let a = m & yes;
    let k = if a == 0 {
        0
    } else if a == m {
        n
    } else {
        a.count_ones() as u8
    };
    [(m ^ a, n - k), (a, k)]
}

#[inline(always)]
fn rank2_feasible(counts: &[[u8; 5]; 4], b: usize, exact_wt: bool, req: usize, need: i16) -> bool {
    const INF_R2: i16 = 1000;
    let mut low = [[INF_R2; 2]; 4];
    let mut high = [[-INF_R2; 2]; 4];
    let mut left = b;
    let mut top_load = 0i16;
    let mut top_sig = 0usize;

    for load in (0..5).rev() {
        let value = load as i16;
        for s in 0..4 {
            let mut n = usize::from(counts[s][load]);
            if !exact_wt && s == 0 && load == 0 {
                n += b;
            }
            let take = left.min(n);
            left -= take;
            if take != 0 {
                top_load += (take as i16) * value;
                if (take & 1) != 0 {
                    top_sig ^= s;
                }
                low[s][1] = if take >= 2 { value } else { low[s][0] };
                low[s][0] = value;
            }
            let spare = n - take;
            if spare != 0 {
                if high[s][0] == -INF_R2 {
                    high[s][0] = value;
                    if spare >= 2 {
                        high[s][1] = value;
                    }
                } else if high[s][1] == -INF_R2 {
                    high[s][1] = value;
                }
            }
        }
    }

    if left != 0 || top_load < need {
        return false;
    }
    let delta = top_sig ^ req;
    if delta == 0 {
        return true;
    }

    let margin = top_load - need;
    for s in 0..4 {
        if low[s][0] - high[s ^ delta][0] <= margin {
            return true;
        }
    }

    let mut remove_two = [INF_R2; 4];
    let mut add_two = [-INF_R2; 4];
    for s in 0..4 {
        for t in s..4 {
            let x = s ^ t;
            let second = usize::from(s == t);
            remove_two[x] = remove_two[x].min(low[s][0] + low[t][second]);
            add_two[x] = add_two[x].max(high[s][0] + high[t][second]);
        }
    }
    for x in 0..4 {
        if remove_two[x] - add_two[x ^ delta] <= margin {
            return true;
        }
    }
    false
}

w27_entry! {
    #[inline]
    pub(crate) fn rank2_at(
        pw: usize,
        free: &[u64],
        b0: &[u64],
        b1: &[u64],
        b2: &[u64],
        rows: [&[u64]; 2],
        rhs: [bool; 2],
        b: usize,
        exact_wt: bool,
        target_d4: i64,
        total_d4: i64,
        find_forced: bool,
    ) -> W27Rank2 => rank2_body
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn apply_w27_rank2_hyperplane(
    pw: usize,
    free: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    rows: [&[u64]; 2],
    rhs: [bool; 2],
    b: usize,
    exact_wt: bool,
    target_d4: i64,
    total_d4: i64,
    find_forced: bool,
) -> W27Rank2 {
    rank2_at(
        W27Tier(0),
        pw,
        free,
        b0,
        b1,
        b2,
        rows,
        rhs,
        b,
        exact_wt,
        target_d4,
        total_d4,
        find_forced,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rank2_body<const L: u8>(
    pw: usize,
    free: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    rows: [&[u64]; 2],
    rhs: [bool; 2],
    b: usize,
    exact_wt: bool,
    target_d4: i64,
    total_d4: i64,
    find_forced: bool,
) -> W27Rank2 {
    let nw = free.len();
    let gap = match target_d4.checked_sub(total_d4) {
        Some(g @ 0..=12) => g,
        _ => return W27Rank2::Skip,
    };
    if pw != 4
        || b > 48
        || b0.len() < nw
        || b1.len() < nw
        || b2.len() < nw
        || rows[0].len() < nw
        || rows[1].len() < nw
    {
        return W27Rank2::Skip;
    }

    let mut counts = [[0u8; 5]; 4];
    for i in 0..nw {
        let f = free[i];
        let four = f & b2[i];
        let a = rows[0][i] & f;
        let c = rows[1][i] & f;
        if (four & (a | c)) != 0 {
            return W27Rank2::Skip;
        }
        let [(rest, nr), (_, n4)] = split(f, f.count_ones() as u8, four);
        counts[0][4] = counts[0][4].saturating_add(n4);

        for (cb, (cm, cn)) in split(rest, nr, c).into_iter().enumerate() {
            if cn == 0 {
                continue;
            }
            for (ab, (sm, sn)) in split(cm, cn, a).into_iter().enumerate() {
                if sn == 0 {
                    continue;
                }
                let s = ab | (cb << 1);
                for (hi, (hm, hn)) in split(sm, sn, b1[i]).into_iter().enumerate() {
                    if hn == 0 {
                        continue;
                    }
                    for (lo, (_, n)) in split(hm, hn, b0[i]).into_iter().enumerate() {
                        let dst = &mut counts[s][lo | (hi << 1)];
                        *dst = dst.saturating_add(n);
                    }
                }
            }
        }
    }

    if total_d4 > (4 * b) as i64 {
        return W27Rank2::Prune;
    }
    let need = total_d4.max(0) as i16;
    let req = usize::from(rhs[0]) | (usize::from(rhs[1]) << 1);
    if !rank2_feasible(&counts, b, exact_wt, req, need) {
        return W27Rank2::Prune;
    }

    let mut force_zero_buckets = 0u32;
    let mut force_one_buckets = 0u32;
    if find_forced && gap <= 4 {
        for s in 0..4 {
            for load in 0..5 {
                if counts[s][load] == 0 {
                    continue;
                }
                counts[s][load] -= 1;
                let can_drop = rank2_feasible(&counts, b, exact_wt, req, need);
                let can_take = b != 0
                    && rank2_feasible(
                        &counts,
                        b - 1,
                        exact_wt,
                        req ^ s,
                        (need - load as i16).max(0),
                    );
                counts[s][load] += 1;

                let bit = 1u32 << (5 * s + load);
                if !can_drop {
                    force_one_buckets |= bit;
                }
                if !can_take {
                    force_zero_buckets |= bit;
                }
            }
        }
    }

    W27Rank2::Keep {
        force_zero_buckets,
        force_one_buckets,
    }
}

/// Wave 27 `W27-AE` (`out_w27ae`, `#383`): shared even-parity effective budget and exact-weight
/// certificate helpers for `apply_w27_rank2_hyperplane` across parent `PW4`, `wide88`, & child `R2`.
#[inline(always)]
pub(crate) fn rank2_budget(even: bool, wt: usize, b: usize) -> Option<usize> {
    b.checked_sub(usize::from(even && ((wt ^ b) & 1) != 0))
}

#[inline(always)]
pub(crate) fn rank2_exact(even: bool, b: usize, total: i64) -> bool {
    let step = if even { 2 } else { 1 };
    b < step || total > 4 * ((b - step) as i64)
}

#[inline(always)]
fn top_k_below_demand(
    cur_free: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    k: usize,
    demand: i64,
) -> bool {
    let mut at_least = [0usize; 4];
    for w in 0..cur_free.len() {
        let free = cur_free[w];
        let lo = b0[w];
        let mid = b1[w];
        let hi = b2[w];

        // A live binary load outside 0..=4 supplies no certificate here.
        if (free & hi & (lo | mid)) != 0 {
            return false;
        }

        at_least[0] += (free & (lo | mid | hi)).count_ones() as usize;
        at_least[1] += (free & (mid | hi)).count_ones() as usize;
        at_least[2] += (free & ((lo & mid) | hi)).count_ones() as usize;
        at_least[3] += (free & hi).count_ones() as usize;
    }

    let mut top_sum = 0i64;
    for n in at_least {
        top_sum += n.min(k) as i64;
    }
    top_sum < demand
}

/// Wave 27 `W27-AT` (`out_w27at`, `#428`) + Astra Max `#102` 5-tier SIMD: Shared Schur reduction
/// of `1_F` modulo `PW = 4` pivots (`last_k <= 255`, incl. `last_k == 0`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reduce_1f_pw4<const L: u8>(
    code: &CsrCode,
    state: &SearchState,
    cur_free: &[u64],
    last_k: usize,
    has_pivot: &[u64],
    pivots: &[PivotRow],
    piv_row_id: &[u16],
    base_odd: bool,
    out: &mut Words,
) -> Option<bool> {
    let nw = cur_free.len();
    if nw == 0
        || nw > MAX_WORDS
        || last_k > 255
        || has_pivot.len() < 4
        || pivots.len() < last_k
    {
        return None;
    }

    // Every enumerated tight site belongs to F.
    let mut v = PivotRow {
        p: [0; 4],
        combo: [0; 4],
    };
    for j in 0..last_k {
        v.p[j >> 6] |= 1u64 << (j & 63);
    }

    for wi in 0..4 {
        let mut available = has_pivot[wi];
        while available != 0 {
            let b = available.trailing_zeros() as usize;
            let bit = 1u64 << b;
            available &= available - 1;

            if (v.p[wi] & bit) == 0 {
                continue;
            }
            let t = (wi << 6) + b;
            if t >= last_k {
                return None;
            }
            let pr = &pivots[t];
            if (pr.p[wi] & bit) == 0 {
                return None;
            }
            xor_pivot::<L>(&mut v, pr);
        }
    }

    if v.p.iter().any(|&word| word != 0) {
        return None;
    }

    let rem_f = out.copy(cur_free);
    let par_rhs = base_odd ^ apply_combo::<L>(code, Some(state), piv_row_id, &v.combo, rem_f)?;

    for w in 0..nw {
        rem_f[w] &= cur_free[w];
    }
    Some(par_rhs)
}

/// Reconstruct up to 2 distinct, nonzero, `B_2`-free Schur rows (globals, wide Schur-reduced `1_F`,
/// and `null_src`) and run `apply_w27_rank2_hyperplane` (prune-only, `0` allocs, `0` `<const NW>`!).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w27_rank2_from_null_src_pw4(
    code: &CsrCode,
    state: &SearchState,
    cur_free: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    wt: usize,
    b: usize,
    total_d4: i64,
    target_d4: i64,
    last_k: usize,
    last_has_pivot: &[u64],
    pivots: &[PivotRow],
    piv_row_id: &[u16],
    null_src_row: &[u16],
    null_src_combo: &[[u64; 4]],
    null_src_len: usize,
    global_rows: [Option<(&[u64], bool)>; 2],
) -> bool {
    let mut memo = ParentMemo::new();
    let p = Parent {
        code,
        state,
        cur_free,
        b0,
        b1,
        b2,
        wt,
        budget: b,
        total_d4,
        target_d4,
        last_k,
        last_has_pivot,
        pivots,
        piv_row_id,
        null_src_row,
        null_src_combo,
        null_src_len,
    };
    parent_rank2_at(
        W27Tier::from_validated(state.isa_level),
        p,
        &mut memo,
        global_rows,
    )
}

#[inline(always)]
fn parent_rank2_body<const L: u8>(
    p: Parent<'_>,
    memo: &mut ParentMemo,
    global_rows: [Option<(&[u64], bool)>; 2],
) -> bool {
    #[inline(always)]
    fn offer_equation(
        picked: &mut [Words; 2],
        rhs: &mut [bool; 2],
        len: &mut usize,
        row: &[u64],
        odd: bool,
    ) -> bool {
        if row.iter().all(|&word| word == 0) {
            return odd;
        }

        // A full pair can still contradict the candidate.
        for i in 0..*len {
            if &picked[i][..] == row {
                return rhs[i] != odd;
            }
        }

        if *len < picked.len() {
            picked[*len].copy(row);
            rhs[*len] = odd;
            *len += 1;
        }
        false
    }

    let Parent {
        code,
        cur_free,
        b0,
        b1,
        b2,
        wt,
        budget: b,
        total_d4,
        target_d4,
        last_k,
        piv_row_id,
        null_src_row,
        null_src_combo,
        ..
    } = p;

    let even = code.parity.even;
    let Some(eff_b) = rank2_budget(even, wt, b) else {
        return true;
    };
    let target_d4 = if eff_b < b {
        target_d4.min(4 * (eff_b as i64))
    } else {
        target_d4
    };
    if total_d4 > target_d4 {
        return true;
    }

    let b = eff_b;
    let nw = cur_free.len();
    let Some(rem_gap) = target_d4.checked_sub(total_d4) else {
        return false;
    };
    if nw == 0
        || nw > MAX_WORDS
        || b > 48
        || !(0..=12).contains(&rem_gap)
        || b0.len() < nw
        || b1.len() < nw
        || b2.len() < nw
    {
        return false;
    }

    let exact_wt = p.exact(memo, b, rem_gap);

    let mut picked = [Words::new(), Words::new()];
    let mut picked_rhs = [false; 2];
    let mut picked_len = 0usize;
    let mut row_tmp = Words::new();

    for &(mask, odd) in global_rows.iter().flatten() {
        if mask.len() >= nw
            && offer_equation(
                &mut picked,
                &mut picked_rhs,
                &mut picked_len,
                &mask[..nw],
                odd,
            )
        {
            return true;
        }
    }

    if (even || exact_wt) && last_k <= 255 {
        let base_odd = if even { (wt & 1) != 0 } else { (b & 1) != 0 };
        if let Some((row, par_rhs)) = p.one::<L>(memo, base_odd) {
            let b2_free = (0..nw).all(|w| (row[w] & b2[w]) == 0);
            if b2_free
                && offer_equation(
                    &mut picked,
                    &mut picked_rhs,
                    &mut picked_len,
                    row,
                    par_rhs,
                )
            {
                return true;
            }
        }
    }

    if picked_len < 2 {
        let (null_valid_mask, null_odd_mask) = p.null_masks(memo);
        'groups: for (mut mask, r_rhs) in [
            (null_odd_mask, true),
            (null_valid_mask & !null_odd_mask, false),
        ] {
            while mask != 0 {
                let si = mask.trailing_zeros() as usize;
                mask &= mask - 1;

                reconstruct_null_src_row::<L>(
                    code,
                    piv_row_id,
                    null_src_row[si] as usize,
                    null_src_combo[si],
                    &mut row_tmp,
                    nw,
                );

                let mut b2_leak = false;
                for w in 0..nw {
                    row_tmp[w] &= cur_free[w];
                    if (row_tmp[w] & b2[w]) != 0 {
                        b2_leak = true;
                        break;
                    }
                }
                if b2_leak {
                    continue;
                }

                if offer_equation(
                    &mut picked,
                    &mut picked_rhs,
                    &mut picked_len,
                    &row_tmp[..],
                    r_rhs,
                ) {
                    return true;
                }
                if picked_len == 2 {
                    break 'groups;
                }
            }
        }
    }

    if picked_len == 0 {
        return false;
    }

    let row1 = if picked_len == 2 {
        &picked[1][..]
    } else {
        &ZERO[..nw]
    };
    matches!(
        rank2_at(
            W27Tier(L),
            4,
            cur_free,
            b0,
            b1,
            b2,
            [&picked[0][..], row1],
            picked_rhs,
            b,
            exact_wt,
            target_d4,
            total_d4,
            false,
        ),
        W27Rank2::Prune
    )
}

/// Astra Max `#102` (`+r4hp`): Exact `208 B` `F_2^4` Hyperplane × Cardinality × Load-4 Deficit DP
/// and pure-stack arbitrary-rank `PackedBasis` `0 = 1` contradiction audit!
#[derive(Clone, Copy)]
pub(crate) struct R4Input<'a> {
    pub(crate) view: FrozenPw4<'a>,
    pub(crate) wt: usize,
    pub(crate) b: usize,
    pub(crate) even: bool,
    pub(crate) exact_wt: bool,
    pub(crate) total: i64,
}

#[derive(Clone, Copy)]
pub(crate) struct R4Ready<'a> {
    input: R4Input<'a>,
    rb: usize,
    gap: u8,
}

impl<'a> R4Input<'a> {
    #[inline]
    pub(crate) fn prepare(self) -> Result<R4Ready<'a>, W27Rank2> {
        let v = self.view;
        let nw = v.free.len();
        if nw == 0 || nw > MAX_WORDS || v.b0.len() < nw || v.b1.len() < nw || v.b2.len() < nw {
            return Err(W27Rank2::Skip);
        }
        for w in 0..nw {
            if (v.free[w] & v.b2[w] & (v.b0[w] | v.b1[w])) != 0 {
                return Err(W27Rank2::Skip);
            }
        }
        let rb = rank2_budget(self.even, self.wt, self.b).ok_or(W27Rank2::Prune)?;
        if self.exact_wt && rb != self.b {
            return Err(W27Rank2::Prune);
        }
        let gap = 4 * (rb as i128) - i128::from(self.total);
        if gap < 0 {
            return Err(W27Rank2::Prune);
        }
        if gap > 12 {
            return Err(W27Rank2::Skip);
        }
        Ok(R4Ready {
            input: self,
            rb,
            gap: gap as u8,
        })
    }
}

const R4_PERM: [[u8; 16]; 16] = {
    let mut out = [[0; 16]; 16];
    let mut x = 0;
    while x < 16 {
        let mut s = 0;
        while s < 16 {
            out[x][s] = (x ^ s) as u8;
            s += 1;
        }
        x += 1;
    }
    out
};

#[inline(always)]
fn relax16<const L: u8>(dst: &mut [u8; 16], src: [u8; 16], x: usize, cost: u8, lanes: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        if L >= 3 {
            // VEX 128-bit byte shuffle (`avx2` implies `ssse3`) + SSE2 saturating add & unsigned min.
            let a = _mm_loadu_si128(src.as_ptr().cast());
            let p = _mm_loadu_si128(R4_PERM[x].as_ptr().cast());
            let shuffled = _mm_shuffle_epi8(a, p);
            let cand = _mm_adds_epu8(shuffled, _mm_set1_epi8(cost as i8));
            let d = dst.as_mut_ptr().cast::<__m128i>();
            _mm_storeu_si128(d, _mm_min_epu8(_mm_loadu_si128(d), cand));
            return;
        }
    }
    for s in 0..lanes {
        dst[s] = dst[s].min(src[s ^ x].saturating_add(cost));
    }
}

#[inline(always)]
fn count_dense<const L: u8>(
    counts: &mut [[u8; 4]; 16],
    sig: &[u64; 16],
    lanes: usize,
    lo: u64,
    hi: u64,
) {
    // Increasing deficit corresponds to loads 3, 2, 1, 0.
    let loads = [lo & hi, !lo & hi, lo & !hi, !(lo | hi)];
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        if L == 4 && lanes >= 8 {
            for first in (0..lanes).step_by(8) {
                let keys = _mm512_loadu_si512(sig.as_ptr().add(first).cast());
                for (d, &mask) in loads.iter().enumerate() {
                    let pc = _mm512_popcnt_epi64(_mm512_and_si512(
                        keys,
                        _mm512_set1_epi64(mask as i64),
                    ));
                    let mut n = [0u64; 8];
                    _mm512_storeu_si512(n.as_mut_ptr().cast(), pc);
                    for j in 0..8 {
                        let c = &mut counts[first + j][d];
                        *c = c.saturating_add(n[j] as u8);
                    }
                }
            }
            return;
        }
    }
    for s in 0..lanes {
        if sig[s] == 0 {
            continue;
        }
        for (d, &mask) in loads.iter().enumerate() {
            let c = &mut counts[s][d];
            *c = c.saturating_add((sig[s] & mask).count_ones() as u8);
        }
    }
}

#[inline(always)]
fn rank4_body<const L: u8>(a: R4Ready<'_>, rows: &[&[u64]], req: u8) -> W27Rank2 {
    let input = a.input;
    let v = input.view;
    let nw = v.free.len();
    let k = rows.len();
    if !(1..=4).contains(&k) || rows.iter().any(|r| r.len() < nw) {
        return W27Rank2::Skip;
    }
    let lanes = 1usize << k;
    if usize::from(req) >= lanes {
        return W27Rank2::Skip;
    }

    let mut cnt = [[0u8; 4]; 16];
    let mut p4 = 0usize;
    for w in 0..nw {
        let f = v.free[w];
        let four = f & v.b2[w];
        let rest = f ^ four;
        let mut planes = [0u64; 4];
        for j in 0..k {
            planes[j] = rows[j][w] & f;
            if (planes[j] & four) != 0 {
                return W27Rank2::Skip;
            }
        }
        p4 += four.count_ones() as usize;
        if rest == 0 {
            continue;
        }
        let lo = v.b0[w];
        let hi = v.b1[w];

        if rest.count_ones() <= 8 {
            let mut bits = rest;
            while bits != 0 {
                let bit = bits & bits.wrapping_neg();
                bits ^= bit;
                let mut s = 0;
                for j in 0..k {
                    s |= usize::from((planes[j] & bit) != 0) << j;
                }
                let load = usize::from((lo & bit) != 0) + 2 * usize::from((hi & bit) != 0);
                let c = &mut cnt[s][3 - load];
                *c = c.saturating_add(1);
            }
        } else {
            let mut sig = [0u64; 16];
            sig[0] = rest;
            for j in 0..k {
                let bit = 1usize << j;
                for s in 0..bit {
                    let yes = sig[s] & planes[j];
                    sig[s | bit] = yes;
                    sig[s] ^= yes;
                }
            }
            count_dense::<L>(&mut cnt, &sig, lanes, lo, hi);
        }
    }

    let gap = usize::from(a.gap);
    let tmax = a.rb.min(gap);
    let mut dp = [[u8::MAX; 16]; 13];
    dp[0][0] = 0;

    for s in 0..lanes {
        for rho in 1..=4 {
            let mut left = usize::from(cnt[s][rho - 1]).min(tmax).min(gap / rho);
            let mut next = 1;
            while left != 0 {
                let take = left.min(next);
                left -= take;
                next *= 2;
                let x = if (take & 1) == 0 { 0 } else { s };
                let cost = (rho * take) as u8;
                for t in (take..=tmax).rev() {
                    let src = dp[t - take];
                    relax16::<L>(&mut dp[t], src, x, cost, lanes);
                }
            }
        }
    }

    for t in 0..=tmax {
        let d = dp[t][usize::from(req)];
        if d > a.gap {
            continue;
        }
        let mut s4 = p4.min(a.rb - t);
        if input.even && ((input.wt ^ (t + s4)) & 1) != 0 {
            if s4 == 0 {
                continue;
            }
            s4 -= 1;
        }
        let n = t + s4;
        if input.exact_wt && n != input.b {
            continue;
        }
        // Equivalent to `4 * (rb - n) + d <= gap`, without multiplication overflow.
        if a.rb - n <= usize::from(a.gap - d) / 4 {
            return W27Rank2::Keep {
                force_zero_buckets: 0,
                force_one_buckets: 0,
            };
        }
    }
    W27Rank2::Prune
}

w27_entry! {
    #[inline]
    pub(crate) fn rank4_at(a: R4Ready<'_>, rows: &[&[u64]], req: u8) -> W27Rank2 => rank4_body
}

#[cfg(test)]
pub(crate) fn apply_w27_rank4_hyperplane(
    isa: IsaLevel,
    input: R4Input<'_>,
    rows: &[&[u64]],
    req: u8,
) -> W27Rank2 {
    match input.prepare() {
        Ok(a) => rank4_at(W27Tier::checked(isa), a, rows, req),
        Err(result) => result,
    }
}

struct PackedBasis<'a> {
    data: &'a mut [MaybeUninit<u64>],
    used: usize,
}

impl<'a> PackedBasis<'a> {
    #[inline(always)]
    fn new(data: &'a mut [MaybeUninit<u64>]) -> Self {
        Self { data, used: 0 }
    }

    // `row` is already restricted to `free` and checked to annihilate `B_2`.
    // Destructively reduces it; returns `Ok(true)` if independent, `Err(())` on `0 = 1`.
    #[inline(always)]
    fn insert(&mut self, row: &mut [u64], mut odd: bool) -> Result<bool, ()> {
        let nw = row.len();
        let mut off = 0;
        while off < self.used {
            let header = unsafe { self.data[off].assume_init() } as usize;
            off += 1;
            let p = header >> 1;
            let w = p >> 6;
            let tail = nw - w;
            if ((row[w] >> (p & 63)) & 1) != 0 {
                odd ^= (header & 1) != 0;
                for j in 0..tail {
                    row[w + j] ^= unsafe { self.data[off + j].assume_init() };
                }
            }
            off += tail;
        }

        let Some(w) = row.iter().position(|&v| v != 0) else {
            return if odd { Err(()) } else { Ok(false) };
        };
        let p = (w << 6) + row[w].trailing_zeros() as usize;
        let end = self.used + 1 + nw - w;
        // Pure-stack bounded capacity guard: sound relaxation (zero global Mutex / `.bss`).
        if end > self.data.len() {
            return Ok(false);
        }
        let dst = &mut self.data[self.used..end];
        dst[0].write(((p as u64) << 1) | u64::from(odd));
        for (slot, &v) in dst[1..].iter_mut().zip(&row[w..]) {
            slot.write(v);
        }
        self.used = end;
        Ok(true)
    }
}

pub(crate) struct R4Audit<'a> {
    all: PackedBasis<'a>,
    selected: PackedBasis<'a>,
    originals: [Words; 4],
    pub(crate) r4_keys: [u16; 4],
    pub(crate) k: usize,
    req: u8,
}

impl R4Audit<'_> {
    #[inline]
    pub(crate) fn offer(
        &mut self,
        a: R4Ready<'_>,
        row: &[u64],
        odd: bool,
        key: Option<u16>,
    ) -> Result<(), ()> {
        let v = a.input.view;
        let nw = v.free.len();
        if row.len() < nw {
            return Ok(());
        }

        let mut original = Words::new();
        let words = original.copy(&row[..nw]);
        for w in 0..nw {
            words[w] &= v.free[w];
            if (words[w] & v.b2[w]) != 0 {
                return Ok(());
            }
        }

        let mut work = Words::new();
        self.all.insert(work.copy(words), odd)?;
        if let Some(key) = key {
            if self.k < 4 && self.selected.insert(work.copy(words), odd)? {
                self.originals[self.k].copy(words);
                self.r4_keys[self.k] = key;
                self.req |= u8::from(odd) << self.k;
                self.k += 1;
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn decide(&self, tier: W27Tier, a: R4Ready<'_>) -> W27Rank2 {
        let rows: [&[u64]; 4] = core::array::from_fn(|i| &self.originals[i][..]);
        rank4_at(tier, a, &rows[..self.k], self.req)
    }
}

fn audit_in<R>(
    storage: &mut [MaybeUninit<u64>],
    run: impl FnOnce(&mut R4Audit<'_>) -> R,
) -> R {
    let mut sel = [MaybeUninit::uninit(); 4 * (MAX_WORDS + 1)];
    let mut audit = R4Audit {
        all: PackedBasis::new(storage),
        selected: PackedBasis::new(&mut sel),
        originals: [Words::new(), Words::new(), Words::new(), Words::new()],
        r4_keys: [u16::MAX; 4],
        k: 0,
        req: 0,
    };
    run(&mut audit)
}

#[inline(never)]
fn audit_stack<const N: usize, R>(run: impl FnOnce(&mut R4Audit<'_>) -> R) -> R {
    let mut buf = [MaybeUninit::uninit(); N];
    audit_in(&mut buf, run)
}

pub(crate) fn with_r4_audit<R>(
    nw: usize,
    candidates: usize,
    run: impl FnOnce(&mut R4Audit<'_>) -> R,
) -> R {
    assert!(nw <= MAX_WORDS);
    let triangle = 64 * nw + 32 * nw * (nw + 1);
    let bound = candidates.saturating_mul(1 + nw).min(triangle);
    match bound {
        0..=128 => audit_stack::<128, _>(run),
        129..=512 => audit_stack::<512, _>(run),
        513..=2048 => audit_stack::<2048, _>(run),
        _ => audit_stack::<4096, _>(run),
    }
}

#[inline(always)]
pub(crate) fn r4_key(kind: u16, index: usize, odd: bool) -> Option<u16> {
    if kind > 2 || index >= 8192 {
        return None;
    }
    Some((u16::from(!odd) << 15) | (kind << 13) | index as u16)
}

#[inline(always)]
fn parent_rank4_body<const L: u8>(
    p: Parent<'_>,
    memo: &mut ParentMemo,
    ca: &[u64],
    stride: usize,
    ncuts: usize,
    globals: Option<(&W27GlobalCuts, usize)>,
) -> bool {
    let nw = p.cur_free.len();
    let even = p.code.parity.even;
    let input = R4Input {
        view: FrozenPw4 {
            free: p.cur_free,
            b0: p.b0,
            b1: p.b1,
            b2: p.b2,
            price: pw4_initial_price,
        },
        wt: p.wt,
        b: p.budget,
        even,
        exact_wt: false,
        total: p.total_d4,
    };
    let mut a = match input.prepare() {
        Ok(a) => a,
        Err(r) => return r == W27Rank2::Prune,
    };
    let exact = p.exact(memo, a.rb, i64::from(a.gap));
    // The certificate is for the effective budget.
    a.input.b = a.rb;
    a.input.exact_wt = exact;

    let nc = if stride >= nw && stride != 0 {
        ncuts.min(ca.len() / stride)
    } else {
        0
    };
    let ng = globals.map_or(0, |(_, n)| n);
    let cap = nc.saturating_add(ng).saturating_add(49);
    with_r4_audit(nw, cap, |audit| {
        for i in 0..nc {
            let off = i * stride;
            if audit.offer(a, &ca[off..off + nw], true, Some(0)).is_err() {
                return true;
            }
        }
        if let Some((cuts, n)) = globals {
            for odd in [true, false] {
                for i in cuts.ids(n, odd) {
                    if audit.offer(a, cuts.mask(i, nw), odd, Some(0)).is_err() {
                        return true;
                    }
                }
            }
        }
        if (even || exact) && p.last_k <= 255 {
            let base = if even {
                (p.wt & 1) != 0
            } else {
                (a.rb & 1) != 0
            };
            if let Some((row, odd)) = p.one::<L>(memo, base) {
                if audit.offer(a, row, odd, Some(0)).is_err() {
                    return true;
                }
            }
        }
        let (valid, odd_bits) = p.null_masks(memo);
        let mut row = Words::new();
        for (mut bits, odd) in [(odd_bits, true), (valid & !odd_bits, false)] {
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                reconstruct_null_src_row::<L>(
                    p.code,
                    p.piv_row_id,
                    usize::from(p.null_src_row[i]),
                    p.null_src_combo[i],
                    &mut row,
                    nw,
                );
                if audit.offer(a, &row[..], odd, Some(0)).is_err() {
                    return true;
                }
            }
        }
        audit.decide(W27Tier(L), a) == W27Rank2::Prune
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle(rows: &[(u64, bool)], rho: &[u8], f: u64, ds: u64) -> TJoinBound {
        let best = (0..(1u64 << rho.len()))
            .filter(|&x| {
                (x & !f) == 0
                    && rows
                        .iter()
                        .all(|&(m, rhs)| (((m & (x | ds)).count_ones() & 1) != 0) == rhs)
            })
            .map(|x| {
                rho.iter()
                    .enumerate()
                    .map(|(j, &w)| (((x >> j) & 1) as u16) * u16::from(w))
                    .sum::<u16>()
            })
            .min();
        best.map_or(TJoinBound::Infeasible, TJoinBound::Cost)
    }

    #[test]
    fn odd_triangle_with_boundary_exact() {
        let rows = [
            (0b001_1101u64, false),
            (0b010_0011u64, false),
            (0b100_0110u64, false),
        ];
        let rho = [4u8; 7];
        for f in 0..16u64 {
            let mut g = DialGraph16::new(0b111);
            let edge_spec = [(0usize, 1usize), (1, 2), (0, 2), (0, BOUNDARY)];
            for (bit, &(u, v)) in edge_spec.iter().enumerate() {
                if ((f >> bit) & 1) != 0 {
                    g.add_edge(u, v, 4);
                }
            }
            let got = g.solve();
            assert_eq!(got, oracle(&rows, &rho, f, 112));
        }
    }

    #[test]
    fn zero_weight_live_pivot_vs_blocked() {
        let mut g_live = DialGraph16::new(1);
        g_live.add_edge(0, BOUNDARY, 0);
        g_live.add_edge(0, BOUNDARY, 4);
        assert_eq!(g_live.solve(), TJoinBound::Cost(0));

        let mut g_blocked = DialGraph16::new(1);
        g_blocked.add_edge(0, BOUNDARY, 4);
        assert_eq!(g_blocked.solve(), TJoinBound::Cost(4));

        let g_empty = DialGraph16::new(1);
        assert_eq!(g_empty.solve(), TJoinBound::Infeasible);
    }

    #[test]
    fn contraction_14_and_16_terminals_sound_lower_bound() {
        // 16 odd rows paired into 8 disjoint edges of weight 4 -> exact T-join cost = 32.
        // Contracting rows 12..16 into BOUNDARY yields 12 surviving terminals paired into 6 edges
        // (cost 24 <= 32, strictly sound lower bound and zero heap allocations!).
        let mut g = DialGraph16::new(0xFFFFu16);
        for i in 0..8 {
            g.add_edge(2 * i, 2 * i + 1, 4);
        }
        assert_eq!(g.solve(), TJoinBound::Cost(24));

        // 14 odd rows (0..14) with 7 disjoint edges of weight 4 -> exact = 28, contracted = 24 <= 28.
        let mut g14 = DialGraph16::new(0x3FFFu16);
        for i in 0..7 {
            g14.add_edge(2 * i, 2 * i + 1, 4);
        }
        assert_eq!(g14.solve(), TJoinBound::Cost(24));
    }

    #[test]
    fn builder_odd_first_and_opposite_rhs_contradiction() {
        let free = [0b1111u64];
        let b0 = [0u64];
        let b1 = [0u64];
        let b2 = [0u64];
        let mut b = TJoinBuilder::new(FrozenPw4 {
            free: &free,
            b0: &b0,
            b1: &b1,
            b2: &b2,
            price: pw4_initial_price,
        });
        b.offer(&[0b0011], false);
        assert!(!b.has_odd_row());
        b.offer(&[0b0011], true);
        assert!(b.inconsistent());
        assert_eq!(b.solve(), TJoinBound::Infeasible);
    }

    #[test]
    fn rank2_hyperplane_matches_bruteforce_oracle() {
        let free = [0b11_1111_1111u64];
        let b2 = [0b00_0000_0011u64];
        let b1 = [0b00_0011_1100u64];
        let b0 = [0b00_1100_1100u64];
        let r0 = [0b10_1010_0100u64];
        let r1 = [0b01_1001_1000u64];
        let loads = [4i64, 4, 3, 3, 2, 2, 1, 1, 0, 0];

        for b in 1..=5usize {
            let target_d4 = (4 * b) as i64;
            for total_d4 in (target_d4 - 12).max(1)..target_d4 {
                for exact_wt in [false, true] {
                    for rhs0 in [false, true] {
                        for rhs1 in [false, true] {
                            let mut oracle_feas = false;
                            for mask_x in 0u64..(1u64 << 10) {
                                let pop = mask_x.count_ones() as usize;
                                if exact_wt {
                                    if pop != b {
                                        continue;
                                    }
                                } else if pop > b {
                                    continue;
                                }
                                if (((mask_x & r0[0]).count_ones() & 1) != 0) != rhs0 {
                                    continue;
                                }
                                if (((mask_x & r1[0]).count_ones() & 1) != 0) != rhs1 {
                                    continue;
                                }
                                let mut ld = 0i64;
                                for q in 0..10 {
                                    if ((mask_x >> q) & 1) != 0 {
                                        ld += loads[q];
                                    }
                                }
                                if ld >= total_d4 {
                                    oracle_feas = true;
                                    break;
                                }
                            }
                            let got = apply_w27_rank2_hyperplane(
                                4,
                                &free,
                                &b0,
                                &b1,
                                &b2,
                                [&r0, &r1],
                                [rhs0, rhs1],
                                b,
                                exact_wt,
                                target_d4,
                                total_d4,
                                false,
                            );
                            let got_feas = !matches!(got, W27Rank2::Prune);
                            assert_eq!(got_feas, oracle_feas);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn w27v_s87_kernel_orthogonal_basis_recovery() {
        // K = 5 groups; ker basis: v3 = e3 + e0 + e1 (0b01011), v4 = e4 (0b10000, sig==0 group!).
        let group_of = [0u8, 1, 2, 3, 4];
        let ker = [0u32, 0b01011, 0b10000, 0b11011];
        let fam = W27Family::s87(&group_of, 5, &ker).expect("valid s87 family");
        assert_eq!(fam.len, 3);
        // Every recovered row must be orthogonal to every kernel mask and zero on sig==0 group 4!
        for &a in &fam.coeff[..fam.len] {
            assert_eq!(a & (1 << 4), 0, "sig==0 group 4 must have coeff 0");
            for &kv in &ker {
                assert_eq!((a & kv).count_ones() & 1, 0);
            }
        }
        assert_eq!(&fam.coeff[..3], &[0b01001, 0b01010, 0b00100]);
    }

    #[test]
    fn w27v_insert_free_equation_detects_inconsistency() {
        let mut basis = [0u64; W27_MAX_GROUPS];
        assert_eq!(insert_free_equation(&mut basis, 0b0011, true), Ok(true));
        assert_eq!(insert_free_equation(&mut basis, 0b0110, false), Ok(true));
        // 0b0101 = 0b0011 ^ 0b0110 requires RHS = true ^ false = true; offering false is 0 = 1!
        assert_eq!(insert_free_equation(&mut basis, 0b0101, true), Ok(false));
        assert_eq!(insert_free_equation(&mut basis, 0b0101, false), Err(()));
    }

    #[test]
    fn dial_graph16_four_odd_with_isolated_pair_is_infeasible() {
        let mut g = DialGraph16::new(0b1111);
        g.add_edge(0, 1, 1);
        assert_eq!(g.solve(), TJoinBound::Infeasible);
    }

    #[test]
    fn w27_a9_audits_empty_odd_and_promotes_high_live_blocks() {
        let labels: [u8; 64] = core::array::from_fn(|i| i as u8);

        for blocks in 17usize..=64 {
            let group_of = &labels[..blocks];
            let high = blocks - 1;
            let demand = 1u64 << high;
            let full = u64::MAX >> (64 - blocks);

            assert!(matches!(
                W27Family::a9_for_state(group_of, blocks, demand, &[full & !demand]),
                Err(())
            ));

            let (family, rhs) = W27Family::a9_for_state(group_of, blocks, demand, &[full])
                .unwrap()
                .unwrap();

            assert_eq!(family.len(), W27_GLOBAL_ROWS);
            assert_eq!(rhs, 1);

            let mut row = [0u64; 1];
            assert!(family.write_unmasked_row(blocks, 0, &mut row));
            assert_eq!(row, [demand]);

            for slot in 1..W27_GLOBAL_ROWS {
                row.fill(0);
                assert!(family.write_unmasked_row(blocks, slot, &mut row));
                assert_eq!(row, [1u64 << (slot - 1)]);
            }
        }

        let mut group_of = [3u8; 66];
        group_of[0] = 25;
        group_of[1] = 2;
        group_of[2] = 2;
        group_of[64] = 25;
        group_of[65] = 63;

        let free = [0b111u64, 0b10u64];
        let demand = (1u64 << 25) | (1u64 << 2);
        let (family, rhs) = W27Family::a9_for_state(&group_of, 64, demand, &free)
            .unwrap()
            .unwrap();

        assert_eq!(family.len(), 3);
        assert_eq!(rhs, 0b011);

        let mut row = [0u64; 2];
        assert!(family.write_unmasked_row(66, 0, &mut row));
        assert_eq!(row, [0b001, 0b01]);

        row.fill(0);
        assert!(family.write_unmasked_row(66, 1, &mut row));
        assert_eq!(row, [0b110, 0]);

        row.fill(0);
        assert!(family.write_unmasked_row(66, 2, &mut row));
        assert_eq!(row, [0, 0b10]);
    }
}

#[cfg(test)]
mod w27_bo_tests {
    use super::*;

    #[test]
    fn s87_word_planes_match_scalar_with_full_and_short_free_slices() {
        const K: usize = 16;
        const STRIDE: usize = 3;

        let mut labels = [u8::MAX; 145];
        let mut table = [0u64; K * STRIDE];

        for (q, label) in labels.iter_mut().enumerate() {
            if q % 7 != 0 {
                let g = (q * 5 + 3) % K;
                *label = g as u8;
                table[g * STRIDE + (q >> 6)] |= 1u64 << (q & 63);
            }
        }

        let free = [0xf708_8221_3f00_9ca1, 0x8001_0040_7010_4403, 0x1ffff];
        let coeff = [0, 1, 0x8000, 0x8081, 0x5555, 0xffff];

        for nw in 1..=STRIDE {
            let mut scalar = [[0u64; STRIDE]; 6];
            let expected = w27_family_words(
                &free[..nw],
                &labels,
                usize::from,
                &coeff,
                None,
                false,
                &mut scalar,
            );

            for direct in [false, true] {
                let mut packed = [[0u64; STRIDE]; 6];
                let actual = w27_family_words(
                    &free[..nw],
                    &labels,
                    usize::from,
                    &coeff,
                    Some((&table, STRIDE, K)),
                    direct,
                    &mut packed,
                );
                assert_eq!(actual, expected);
                assert_eq!(packed, scalar);
            }
        }
    }

    #[test]
    fn uncovered_labels_use_selected_slot_mapping() {
        let labels = [0, 1, 255, 1];
        let table = [0b0001, 0b1010];
        let slot = |g| match g {
            0 => 1,
            1 => 0,
            _ => 2,
        };
        let mut rows = [[0u64; 1]; 3];
        let present = w27_family_words(
            &[0b1111],
            &labels,
            slot,
            &[1, 2, 4],
            Some((&table, 1, 2)),
            false,
            &mut rows,
        );

        assert_eq!(present, 0b111);
        assert_eq!(rows, [[0b1010], [0b0001], [0b0100]]);
    }

    #[test]
    fn reduces_128_cuts_once_and_keeps_stable_shortest_suffix() {
        let cuts: [([u64; 2], bool); 128] = core::array::from_fn(|i| {
            if i < 16 {
                ([3, 1u64 << i], false)
            } else if i < 32 {
                ([0, 1u64 << (i - 16)], i % 2 == 0)
            } else {
                ([0, 1], true)
            }
        });

        let mut rows = [[0u64; 2]; W27_GLOBAL_ROWS];
        rows[0] = [0xff, 0];
        let mut rhs = 1u16;
        let mut visits = [0u8; 128];
        let ordinals: [usize; 128] = core::array::from_fn(|i| i);

        let kept = w27_stream_quotients(
            &ordinals,
            &mut [0u64; 2],
            |&i, dst| {
                visits[i] += 1;
                let (mask, odd) = cuts[i];
                dst.copy_from_slice(&mask);
                Some((mask[0].count_ones() + mask[1].count_ones(), odd, false))
            },
            &mut rows,
            &mut rhs,
            1,
        );

        assert_eq!(kept, Ok(16));
        assert_eq!(visits, [1; 128]);
        assert_eq!(rows[0], [0xff, 0]);
        assert_eq!(rhs & 1, 1);

        for j in 0..15 {
            assert_eq!(rows[j + 1], [0, 1u64 << j]);
            assert_eq!(((rhs >> (j + 1)) & 1) != 0, j % 2 == 0);
        }
    }

    #[test]
    fn checks_full_masks_and_zero_odd_even_when_all_slots_are_fixed() {
        let mut rows: [[u64; 2]; W27_GLOBAL_ROWS] = core::array::from_fn(|i| [1, 1u64 << i]);
        let mut rhs = 0u16;
        let mut widths = [0u32; W27_GLOBAL_ROWS];
        let mut kept = W27_GLOBAL_ROWS;

        let mut offer = |mask: &[u64], weight, odd, inside_b2| {
            w27_keep_reduced(
                &mut rows,
                &mut rhs,
                &mut widths,
                &mut kept,
                W27_GLOBAL_ROWS,
                mask,
                weight,
                odd,
                inside_b2,
            )
        };

        assert_eq!(offer(&[1, 1 << 31], 2, true, false), Ok(()));
        assert_eq!(offer(&[1, 1 << 15], 2, false, false), Ok(()));
        assert_eq!(offer(&[1, 1 << 15], 2, true, false), Err(()));
        assert_eq!(offer(&[0, 0], 0, false, false), Ok(()));
        assert_eq!(offer(&[0, 0], 0, true, false), Err(()));
    }
}

#[cfg(test)]
pub(crate) mod bt_fixture {
    use super::*;
    use crate::protocols::w25b_w10_lp::{QuotientCut, W25bQuotientCuts};
    use qedist_core::code::{CSSCode, Sector};
    use qedist_core::lp::SectorProblem;

    pub(crate) fn code(n: usize, hz: &[Vec<usize>], cut_ids: &[usize]) -> CsrCode {
        let css = CSSCode::from_sparse(
            Some("w27_bt".into()),
            n,
            &[],
            hz,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob = SectorProblem::whole(&css, Sector::X, false);
        let mut code = CsrCode::from_sector_problem(&prob).unwrap();
        code.s87_active = false;
        code.a9_active = false;
        let mut cuts = Vec::new();
        for &id in cut_ids {
            let mut support = vec![0u64; code.n_words];
            super::xor_check_row_slice(&code, id, &mut support, code.n_words);
            cuts.push(QuotientCut {
                ids: vec![id as u16].into_boxed_slice(),
                support: support.into_boxed_slice(),
            });
        }
        code.w25b_quotient = W25bQuotientCuts { active: true, cuts };
        code
    }
}

#[cfg(test)]
mod w27_bt_collector_tests {
    use super::*;
    use crate::protocols::s18_tightker::PivotRow;

    #[allow(clippy::too_many_arguments)]
    fn bt_scalar_collect_pw4(
        code: &CsrCode,
        state: &SearchState,
        cur_free: &[u64],
        b2: &[u64],
        tight_sites: &[u32],
        has_pivot: &[u64; 4],
        pivots: &[PivotRow],
        row_ids: &[u16],
        out: &mut W27GlobalCuts,
    ) -> Result<usize, ()> {
        fn matching_rows<R: AsRef<[u64]>>(
            rows: &[R],
            mut valid: u16,
            rhs: u16,
            row: &[u64],
            odd: bool,
        ) -> Result<u16, ()> {
            let mut matches = 0u16;
            while valid != 0 {
                let i = valid.trailing_zeros() as usize;
                let bit = 1u16 << i;
                valid &= valid - 1;
                if &rows[i].as_ref()[..row.len()] == row {
                    if ((rhs & bit) != 0) != odd {
                        return Err(());
                    }
                    matches |= bit;
                }
            }
            Ok(matches)
        }

        out.odd = 0;
        out.pw4_quotient_n = 0;
        let nw = cur_free.len();
        if nw == 0
            || nw > MAX_PW4_WORDS
            || b2.len() < nw
            || tight_sites.len() > 255
            || pivots.len() < tight_sites.len()
            || (nw < code.n.div_ceil(64) && W27Family::remaps_a9(code))
        {
            return Ok(0);
        }

        let reduce_live = |row: &mut [u64], mut odd: bool| -> Option<(u32, bool, bool)> {
            let mut ov_any = 0u64;
            for wi in 0..nw {
                ov_any |= row[wi] & cur_free[wi] & b2[wi];
            }
            if ov_any == 0 {
                let mut weight = 0u32;
                for wi in 0..nw {
                    row[wi] &= cur_free[wi];
                    weight += row[wi].count_ones();
                }
                return Some((weight, odd, false));
            }
            let mut p = [0u64; 4];
            for (t, &site) in tight_sites.iter().enumerate() {
                let q = site as usize;
                let wi = q >> 6;
                if wi < nw && (row[wi] & cur_free[wi] & b2[wi] & (1u64 << (q & 63))) != 0 {
                    p[t >> 6] |= 1u64 << (t & 63);
                }
            }
            let mut combo = [0u64; 4];
            for wi in 0..4 {
                let mut available = has_pivot[wi];
                while available != 0 {
                    let b = available.trailing_zeros() as usize;
                    let bit = 1u64 << b;
                    available &= available - 1;
                    if (p[wi] & bit) == 0 {
                        continue;
                    }
                    let t = (wi << 6) + b;
                    if t >= tight_sites.len() {
                        return None;
                    }
                    let pr = &pivots[t];
                    if (pr.p[wi] & bit) == 0 {
                        return None;
                    }
                    for j in 0..4 {
                        p[j] ^= pr.p[j];
                        combo[j] ^= pr.combo[j];
                    }
                }
            }
            for (wi, &word) in combo.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let j = (wi << 6) + b;
                    let id = usize::from(*row_ids.get(j)?);
                    if id >= code.m {
                        return None;
                    }
                    xor_check_row_slice(code, id, row, nw);
                    odd ^= state.unsatisfied(id);
                }
            }
            let mut weight = 0u32;
            let mut inside_b2 = 0u64;
            for wi in 0..nw {
                row[wi] &= cur_free[wi];
                weight += row[wi].count_ones();
                inside_b2 |= row[wi] & b2[wi];
            }
            Some((weight, odd, inside_b2 != 0))
        };

        let mut family_valid = 0u16;
        let mut family_keep = 0u16;
        if let Some((family, syn)) =
            W27Family::from_code_for_state(code, state.s87_syn, state.blk_syn, cur_free)?
        {
            let labels: &[u8] = family.group_of;
            let planes = w27_s87_planes(code, labels, nw);
            let live_groups = w27_family_words(
                cur_free,
                labels,
                |label| family.slot(label),
                &family.coeff[..family.len],
                planes,
                planes.is_some() && !W27Family::remaps_a9(code),
                &mut out.masks[..family.len],
            );
            let mut all_basis = [0u64; W27_MAX_GROUPS];
            let mut kept_basis = [0u64; W27_MAX_GROUPS];
            for i in 0..family.len {
                let a = family.coeff[i];
                let normal = a & live_groups;
                let base_odd = ((a & syn).count_ones() & 1) != 0;
                insert_free_equation(&mut all_basis, normal, base_odd)?;
                let Some((weight, odd, inside_b2)) =
                    reduce_live(&mut out.masks[i][..nw], base_odd)
                else {
                    continue;
                };
                if weight == 0 {
                    if odd {
                        return Err(());
                    }
                    continue;
                }
                let same = matching_rows(
                    &out.masks[..],
                    family_valid,
                    out.odd,
                    &out.masks[i][..nw],
                    odd,
                )?;
                let bit = 1u16 << i;
                family_valid |= bit;
                out.odd |= u16::from(odd) << i;
                if !inside_b2
                    && (same & family_keep) == 0
                    && insert_free_equation(&mut kept_basis, normal, base_odd)?
                {
                    family_keep |= bit;
                }
            }
        }
        let cuts = if code.w25b_quotient.active {
            &code.w25b_quotient.cuts[..]
        } else {
            &[]
        };
        let reduce_cut = |cut: &crate::protocols::w25b_w10_lp::QuotientCut,
                          dst: &mut [u64]|
         -> Option<(u32, bool, bool)> {
            if cut.support.len() < nw {
                return None;
            }
            let mut odd = false;
            for &id in cut.ids.iter() {
                let r = usize::from(id);
                if r >= code.m {
                    return None;
                }
                odd ^= state.unsatisfied(r);
            }
            dst[..nw].copy_from_slice(&cut.support[..nw]);
            reduce_live(&mut dst[..nw], odd)
        };
        let family_rhs = out.odd;
        out.odd = 0;
        let mut fixed = 0usize;
        while family_keep != 0 {
            let i = family_keep.trailing_zeros() as usize;
            family_keep &= family_keep - 1;
            if i != fixed {
                out.masks.swap(fixed, i);
            }
            out.odd |= ((family_rhs >> i) & 1) << fixed;
            fixed += 1;
        }
        let mut scratch = [0u64; MAX_PW4_WORDS];
        let kept = w27_stream_quotients(
            cuts,
            &mut scratch[..nw],
            reduce_cut,
            &mut out.masks[..],
            &mut out.odd,
            fixed,
        )?;
        out.pw4_quotient_n = kept - fixed;
        Ok(kept)
    }

    #[test]
    fn active_cross_word_chain_and_stale_site_match_scalar() {
        let hz = vec![
            vec![0, 65, 257],
            vec![65, 258],
            vec![0, 256],
            vec![66, 259],
        ];
        let code = bt_fixture::code(260, &hz, &[2, 3]);
        let state = SearchState::new(&code, 64);
        let free = &state.free_mask[..code.n_words];
        let mut b2 = vec![0u64; code.n_words];
        b2[0] = u64::MAX;
        b2[1] = 7;
        let has = [1, 2, 0, 0];
        let mut pivots = vec![PivotRow { p: [0; 4], combo: [0; 4] }; 67];
        pivots[0].p = [1, 2, 0, 0];
        pivots[0].combo[0] = 1;
        pivots[65].p[1] = 2;
        pivots[65].combo[1] = 2;
        let mut origins = vec![0u16; 67];
        origins[65] = 1;

        let mut old = W27GlobalCuts::boxed();
        let mut new = W27GlobalCuts::boxed();
        let lists = [
            (0u32..=66).collect::<Vec<_>>(),
            (0u32..=65).collect::<Vec<_>>(),
            (0u32..=65).chain(std::iter::once(65)).collect::<Vec<_>>(),
        ];
        for sites in &lists {
            let a = bt_scalar_collect_pw4(
                &code, &state, free, &b2, sites, &has, &pivots, &origins, &mut old,
            );
            let b = collect_w27_rowspace_globals_pw4(
                &code, &state, free, &b2, sites, &has, &pivots, &origins, &mut new,
            );
            assert_eq!(b, a);
            assert_eq!(new.odd, old.odd);
            assert_eq!(new.pw4_quotient_n, old.pw4_quotient_n);
            assert_eq!(new.masks, old.masks);
        }

        pivots[0].p[0] = 0;
        let sites = &lists[1];
        let a = bt_scalar_collect_pw4(
            &code, &state, free, &b2, sites, &has, &pivots, &origins, &mut old,
        );
        let b = collect_w27_rowspace_globals_pw4(
            &code, &state, free, &b2, sites, &has, &pivots, &origins, &mut new,
        );
        assert_eq!(b, a);
        assert_eq!(new.odd, old.odd);
        assert_eq!(new.masks, old.masks);
    }
}

#[cfg(test)]
mod w29_tests {
    use super::*;

    const TIERS: [IsaLevel; 5] = [
        IsaLevel::Scalar,
        IsaLevel::Popcnt,
        IsaLevel::PopcntBmi2,
        IsaLevel::Avx2,
        IsaLevel::Avx512Vpopcntdq,
    ];

    fn view<'a>(f: &'a [u64], lo: &'a [u64], hi: &'a [u64], four: &'a [u64]) -> FrozenPw4<'a> {
        FrozenPw4 {
            free: f,
            b0: lo,
            b1: hi,
            b2: four,
            price: pw4_initial_price,
        }
    }

    #[test]
    fn rank4_hyperplane_matches_bruteforce_oracle_and_catches_3row_contradiction() {
        const ALL: u64 = (1 << 12) - 1;
        for p4 in 0..=5 {
            let ordinary = 12 - p4;
            let four = ALL ^ ((1u64 << ordinary) - 1);
            let mut lo = 0u64;
            let mut hi = 0u64;
            let mut load = [4i16; 12];
            let mut masks = [[0u64; 1]; 4];

            for q in 0..ordinary {
                let l = (3 * q + 1) & 3;
                load[q] = l as i16;
                lo |= ((l & 1) as u64) << q;
                hi |= ((l >> 1) as u64) << q;
                let sig = match q {
                    0 => 15,
                    1..=4 => 1 << (q - 1),
                    _ => (5 * q + 3) & 15,
                };
                for j in 0..4 {
                    if (sig & (1 << j)) != 0 {
                        masks[j][0] |= 1u64 << q;
                    }
                }
            }

            let f = [ALL];
            let lows = [lo];
            let highs = [hi];
            let fours = [four];
            let v = view(&f, &lows, &highs, &fours);
            let rows: [&[u64]; 4] = core::array::from_fn(|j| &masks[j][..]);

            for k in 1..=4 {
                let mut best = [[i16::MIN; 16]; 13];
                for y in 0u64..=ALL {
                    let n = y.count_ones() as usize;
                    let mut syndrome = 0usize;
                    for j in 0..k {
                        syndrome |= (((y & masks[j][0]).count_ones() & 1) as usize) << j;
                    }
                    let mut sum = 0i16;
                    for (q, &l) in load.iter().enumerate() {
                        if ((y >> q) & 1) != 0 {
                            sum += l;
                        }
                    }
                    best[n][syndrome] = best[n][syndrome].max(sum);
                }

                for b in [0usize, 3, 6, 12] {
                    for wt in [0usize, 1] {
                        for even in [false, true] {
                            let max_n = (0..=b).rev().find(|&n| !even || (wt + n) % 2 == 0);
                            for gap in 0..=12i64 {
                                let demand = 4 * max_n.unwrap_or(0) as i64 - gap;
                                for exact_wt in [false, true] {
                                    let input = R4Input {
                                        view: v,
                                        wt,
                                        b,
                                        even,
                                        exact_wt,
                                        total: demand,
                                    };
                                    for req in 0..(1usize << k) {
                                        let feasible = (0..=b).any(|n| {
                                            (!exact_wt || n == b)
                                                && (!even || (wt + n) % 2 == 0)
                                                && i64::from(best[n][req]) >= demand
                                        });
                                        let actual = apply_w27_rank4_hyperplane(
                                            IsaLevel::Scalar,
                                            input,
                                            &rows[..k],
                                            req as u8,
                                        );
                                        let expected = if feasible {
                                            W27Rank2::Keep {
                                                force_zero_buckets: 0,
                                                force_one_buckets: 0,
                                            }
                                        } else {
                                            W27Rank2::Prune
                                        };
                                        assert_eq!(
                                            actual, expected,
                                            "k={k} p4={p4} b={b} wt={wt} even={even} \
                                             exact={exact_wt} gap={gap} req={req}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let f = [0xff];
        let z = [0];
        let v = view(&f, &z, &z, &z);
        let a = R4Input {
            view: v,
            wt: 0,
            b: 1,
            even: false,
            exact_wt: false,
            total: 0,
        }
        .prepare()
        .unwrap();

        // Dependencies of lengths 3, 4, and 5, plus a dependency entirely
        // outside the first four independent normals.
        for normals in [
            &[1u64, 2, 3][..],
            &[1, 2, 4, 7][..],
            &[1, 2, 4, 8, 15][..],
            &[1, 2, 4, 8, 16, 16][..],
        ] {
            with_r4_audit(1, normals.len(), |audit| {
                for &r in &normals[..normals.len() - 1] {
                    audit.offer(a, &[r], false, Some(0)).unwrap();
                }
                assert!(audit
                    .offer(a, &[*normals.last().unwrap()], true, Some(0))
                    .is_err());
            });
        }

        // One common site, four unique sites, all loads 3. Any first
        // pair of odd rows can use the common site. Its full signature
        // is 1111, while the requested signature is 0111.
        let f = [0b1_1111u64];
        let z = [0];
        let v = view(&f, &f, &f, &z);
        let masks = [[3u64], [5], [9], [17]];
        let rows: [&[u64]; 4] = core::array::from_fn(|i| &masks[i][..]);
        let mut tj = TJoinBuilder::new(v);
        for i in 0..4 {
            tj.offer(rows[i], i != 3);
        }
        assert_eq!(tj.solve(), TJoinBound::Cost(1));
        assert!(matches!(
            apply_w27_rank2_hyperplane(
                4,
                &f,
                &f,
                &f,
                &z,
                [rows[0], rows[1]],
                [true; 2],
                1,
                true,
                4,
                3,
                false,
            ),
            W27Rank2::Keep { .. }
        ));
        assert_eq!(
            apply_w27_rank4_hyperplane(
                IsaLevel::Scalar,
                R4Input {
                    view: v,
                    wt: 0,
                    b: 1,
                    even: false,
                    exact_wt: true,
                    total: 3,
                },
                &rows,
                7,
            ),
            W27Rank2::Prune
        );

        // Canonical-load guard and B2-leaking row guard.
        let four = [1];
        let bad = view(&f, &f, &z, &four);
        let input = R4Input {
            view: bad,
            wt: 0,
            b: 1,
            even: false,
            exact_wt: false,
            total: 3,
        };
        assert_eq!(
            apply_w27_rank4_hyperplane(IsaLevel::Scalar, input, &rows, 7),
            W27Rank2::Skip
        );
        let input = R4Input {
            view: view(&f, &z, &z, &four),
            ..input
        };
        assert_eq!(
            apply_w27_rank4_hyperplane(IsaLevel::Scalar, input, &rows, 7),
            W27Rank2::Skip
        );
    }

    fn compare_numeric_and_graph(isa: IsaLevel) {
        let tier = W27Tier::checked(isa);
        let f = [u64::MAX; 8];
        let lo = [0x5555_5555_5555_5555; 8];
        let hi = [0x3333_3333_3333_3333; 8];
        let four = [0; 8];
        let masks = [
            [0xffff_0000_ffff_0000; 8],
            [0x00ff_00ff_00ff_00ff; 8],
            [0x0f0f_0f0f_0f0f_0f0f; 8],
            [0xaaaa_aaaa_aaaa_aaaa; 8],
        ];
        let rows: [&[u64]; 4] = core::array::from_fn(|i| &masks[i][..]);
        let v = view(&f, &lo, &hi, &four);
        for gap in 0..=12 {
            for exact in [false, true] {
                for req in 0..16u8 {
                    let input = R4Input {
                        view: v,
                        wt: 1,
                        b: 5,
                        even: true,
                        exact_wt: exact,
                        total: 20 - gap,
                    };
                    assert_eq!(
                        apply_w27_rank4_hyperplane(isa, input, &rows, req),
                        apply_w27_rank4_hyperplane(IsaLevel::Scalar, input, &rows, req)
                    );
                    let args = [(req & 1) != 0, (req & 2) != 0];
                    for forced in [false, true] {
                        let run = |t| {
                            rank2_at(
                                t,
                                4,
                                &f,
                                &lo,
                                &hi,
                                &four,
                                [rows[0], rows[1]],
                                args,
                                5,
                                exact,
                                20,
                                20 - gap,
                                forced,
                            )
                        };
                        assert_eq!(run(tier), run(W27Tier(0)));
                    }
                }
            }
        }

        let mut a = TJoinBuilder::new(v);
        let mut b = TJoinBuilder::with_tier(v, tier);
        for i in 0..48 {
            let mut row = [0; 8];
            row[i / 8] = (1 << (i % 8)) | (1 << (8 + i % 7));
            a.offer(&row, i % 3 != 0);
            b.offer(&row, i % 3 != 0);
            assert_eq!(a.has_odd_row(), b.has_odd_row());
            assert_eq!(a.inconsistent(), b.inconsistent());
            assert_eq!(a.solve(), b.solve());
        }
        a.offer(&[0; 8], true);
        b.offer(&[0; 8], true);
        assert_eq!(a.solve(), TJoinBound::Infeasible);
        assert_eq!(a.solve(), b.solve());

        for n in [0usize, 1, 2, 4, 6, 8, 10, 12, 14, 16] {
            let odds = ((1u32 << n) - 1) as u16;
            let mut g = DialGraph16::with_row_count(odds, n);
            for i in 0..n {
                g.add_edge(i, BOUNDARY, (1 + i % 4) as u8);
                if i != 0 {
                    g.add_edge(i - 1, i, 1);
                }
            }
            assert_eq!(graph_at(tier, &g), graph_at(W27Tier(0), &g));
        }
    }

    #[test]
    fn w27_five_tier_equivalence() {
        for isa in TIERS {
            if crate::simd::resolve_isa_level(Some(isa)) == Ok(isa) {
                compare_numeric_and_graph(isa);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compare_collector(
        code: &CsrCode,
        state: &SearchState,
        f: &[u64],
        b2: &[u64],
        tight: &[u32],
        hp: &[u64; 4],
        pivots: &[PivotRow],
        ids: &[u16],
    ) {
        let mut reference = W27GlobalCuts::new();
        for (i, row) in reference.masks.iter_mut().enumerate() {
            row.fill(0x3141_5926_5358_9793 ^ i as u64);
        }
        let expected = collect_at(
            W27Tier(0),
            code,
            state,
            f,
            b2,
            tight,
            hp,
            pivots,
            ids,
            true,
            &mut reference,
        );
        for isa in TIERS {
            if crate::simd::resolve_isa_level(Some(isa)) != Ok(isa) {
                continue;
            }
            let mut got = W27GlobalCuts::new();
            for (i, row) in got.masks.iter_mut().enumerate() {
                row.fill(0x3141_5926_5358_9793 ^ i as u64);
            }
            let actual = collect_at(
                W27Tier::checked(isa),
                code,
                state,
                f,
                b2,
                tight,
                hp,
                pivots,
                ids,
                true,
                &mut got,
            );
            assert_eq!(actual, expected, "isa={isa:?}");
            assert_eq!(got.masks, reference.masks, "isa={isa:?}");
            assert_eq!(got.odd, reference.odd, "isa={isa:?}");
            assert_eq!(got.pw4_quotient_n, reference.pw4_quotient_n, "isa={isa:?}");
            assert_eq!(got.col_of_site, reference.col_of_site, "isa={isa:?}");
            if let (Ok(n), Ok(m)) = (actual, expected) {
                assert_eq!(n - got.pw4_quotient_n, m - reference.pw4_quotient_n);
            }
        }
    }

    #[test]
    fn w27_collector_five_tier_equivalence() {
        let hz = vec![
            vec![0, 65, 257],
            vec![65, 258],
            vec![0, 256],
            vec![66, 259],
        ];
        let code = bt_fixture::code(260, &hz, &[2, 3]);
        let state = SearchState::new(&code, 64);
        let free = &state.free_mask[..code.n_words];
        let mut b2 = vec![0u64; code.n_words];
        b2[0] = u64::MAX;
        b2[1] = 7;
        let has = [1, 2, 0, 0];
        let mut pivots = vec![
            PivotRow {
                p: [0; 4],
                combo: [0; 4],
            };
            67
        ];
        pivots[0].p = [1, 2, 0, 0];
        pivots[0].combo[0] = 1;
        pivots[65].p[1] = 2;
        pivots[65].combo[1] = 2;
        let mut origins = vec![0u16; 67];
        origins[65] = 1;

        let sites: Vec<u32> = (0u32..=66).collect();
        compare_collector(&code, &state, free, &b2, &sites, &has, &pivots, &origins);
    }
}
