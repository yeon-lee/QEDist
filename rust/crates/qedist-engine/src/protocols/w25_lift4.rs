//! Wave 25 `#04` (`out04_lift4_bg_sep.md` + `w25_alg_synthesis_carbon.md §2.1`):
//! Four-check `F_2^4` exact integer lifting & 4-exchange cardinality DP.
//! All scores and loads use quarter units.
//! CSR rows contain distinct site IDs. Packed column entries encode `row << 6 | pos`.

use crate::simd::IsaLevel;
use core::mem::MaybeUninit;
use core::ops::{Deref, DerefMut};

pub(super) struct Prefix<T: Copy, const N: usize> {
    slots: [MaybeUninit<T>; N],
    len: usize,
}

impl<T: Copy, const N: usize> Prefix<T, N> {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self {
            slots: [MaybeUninit::uninit(); N],
            len: 0,
        }
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub(super) fn push(&mut self, value: T) {
        self.slots[self.len].write(value);
        self.len += 1;
    }
}

impl<T: Copy, const N: usize> Deref for Prefix<T, N> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        // push initializes each slot before increasing len.
        unsafe { core::slice::from_raw_parts(self.slots.as_ptr().cast(), self.len) }
    }
}

impl<T: Copy, const N: usize> DerefMut for Prefix<T, N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // The initialized prefix is exclusively borrowed through self.
        unsafe { core::slice::from_raw_parts_mut(self.slots.as_mut_ptr().cast(), self.len) }
    }
}

// Each emitter expands to function items inside the corresponding module.
// The attribute tokens go directly on those items.
macro_rules! stage_tiers {
    ($($emit:ident),+ $(,)?) => {
        mod t0 {
            use super::*;
            $($emit!(0,);)+
        }
        #[cfg(target_arch = "x86_64")]
        mod t1 {
            use super::*;
            $($emit!(1, #[target_feature(enable = "popcnt")]);)+
        }
        #[cfg(target_arch = "x86_64")]
        mod t2 {
            use super::*;
            $($emit!(2, #[target_feature(enable = "bmi1,bmi2,popcnt")]);)+
        }
        #[cfg(target_arch = "x86_64")]
        mod t3 {
            use super::*;
            $($emit!(3, #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]);)+
        }
        #[cfg(target_arch = "x86_64")]
        mod t4 {
            use super::*;
            $($emit!(4, #[target_feature(
                enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt"
            )]);)+
        }
    };
}
pub(super) use stage_tiers;

// The caller supplies the unsafe block and owns the ISA precondition.
macro_rules! stage_call {
    ($isa:expr, $f:ident $(::<$($g:tt),+>)? ($($a:expr),* $(,)?)) => {{
        #[cfg(target_arch = "x86_64")]
        {
            match $isa {
                $crate::simd::IsaLevel::Scalar =>
                    t0::$f$(::<$($g),+>)?($($a),*),
                $crate::simd::IsaLevel::Popcnt =>
                    t1::$f$(::<$($g),+>)?($($a),*),
                $crate::simd::IsaLevel::PopcntBmi2 =>
                    t2::$f$(::<$($g),+>)?($($a),*),
                $crate::simd::IsaLevel::Avx2 =>
                    t3::$f$(::<$($g),+>)?($($a),*),
                $crate::simd::IsaLevel::Avx512Vpopcntdq =>
                    t4::$f$(::<$($g),+>)?($($a),*),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = $isa;
            t0::$f$(::<$($g),+>)?($($a),*)
        }
    }};
}
pub(super) use stage_call;

#[cfg(test)]
pub(super) fn checked_tiers() -> impl Iterator<Item = IsaLevel> {
    #[cfg(target_arch = "x86_64")]
    let levels = [
        IsaLevel::Scalar,
        IsaLevel::Popcnt,
        IsaLevel::PopcntBmi2,
        IsaLevel::Avx2,
        IsaLevel::Avx512Vpopcntdq,
    ];
    #[cfg(not(target_arch = "x86_64"))]
    let levels = [IsaLevel::Scalar];

    levels
        .into_iter()
        .filter(|&isa| crate::simd::resolve_isa_level(Some(isa)) == Ok(isa))
}

const NONE: u16 = u16::MAX;
const INF: u8 = 64;
const MAX_ROWS: usize = 1500;
const MAX_SITES: usize = 4096;
const MAX_MOTIFS: usize = 768;
const MAX_DEGREE: usize = 8;
const MAX_EXTERIOR: usize = 64;

#[derive(Clone, Copy)]
pub enum Loads<'a> {
    /// Exact ordinary binary bitplanes for loads 0 through 4 (`[b0, b1, b2]`).
    Binary([&'a [u64]; 3]),
    /// The supplied mask contains every load-four site.
    /// Use the sound upper load 3 on every other site.
    #[allow(dead_code)]
    Saturated(&'a [u64]),
}

impl Loads<'_> {
    #[inline(always)]
    fn covers(self, words: usize) -> bool {
        match self {
            Self::Binary(p) => p.iter().all(|v| v.len() >= words),
            Self::Saturated(p) => p.len() >= words,
        }
    }

    #[inline(always)]
    fn word(self, w: usize) -> [u64; 3] {
        match self {
            Self::Binary(p) => [p[0][w], p[1][w], p[2][w]],
            Self::Saturated(p) => [!p[w], !p[w], p[w]],
        }
    }

    #[inline(always)]
    fn site(self, v: usize) -> u8 {
        let [a, b, c] = self.word(v >> 6);
        let bit = 1u64 << (v & 63);
        if c & bit != 0 {
            4
        } else {
            u8::from(a & bit != 0) + 2 * u8::from(b & bit != 0)
        }
    }
}

#[repr(C)]
#[derive(Clone, Debug)]
struct Motif {
    rows: [u16; 4],
    // `site << 4 | signature`. Zero terminates a partially filled array (signature != 0 always!).
    sites: [u16; 32],
    blocked: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Index {
    n: usize,
    by_row: Box<[u16]>,
    motifs: Box<[Motif]>,
    exterior: Box<[u16]>,
}

#[inline(always)]
pub fn enabled(valid: bool, budget: usize, score: usize) -> bool {
    valid
        && budget
            .checked_mul(4)
            .and_then(|cap| cap.checked_sub(score))
            .map_or(false, |gap| gap <= 8)
}

fn keep_three(ids: &mut [u16; 3], id: u16) {
    if id < ids[2] && !ids.contains(&id) {
        ids[2] = id;
        ids.sort_unstable();
    }
}

impl Index {
    pub fn build<'a>(
        n: usize,
        m: usize,
        row: impl Fn(usize) -> &'a [u16],
        col: impl Fn(usize) -> &'a [u32],
    ) -> Self {
        if n > MAX_SITES || m > MAX_ROWS {
            return Self::default();
        }

        let good: Vec<bool> = (0..m)
            .map(|r| {
                let sites = row(r);
                !sites.is_empty()
                    && sites.len() <= 8
                    && sites.iter().all(|&v| (v as usize) < n)
            })
            .collect();

        // One lexicographic maximal matching, up to the fixed storage cap.
        let mut owner = vec![u8::MAX; n];
        let mut exterior = Vec::new();
        for r in 0..m {
            if exterior.len() == MAX_EXTERIOR {
                break;
            }
            if good[r] && row(r).iter().all(|&v| owner[v as usize] == u8::MAX) {
                let group = exterior.len() as u8;
                for &v in row(r) {
                    owner[v as usize] = group;
                }
                exterior.push(r as u16);
            }
        }

        let neighbors = |r: u16, omit: Option<u16>, visit: &mut dyn FnMut(u16)| {
            for &v in row(r as usize) {
                if Some(v) == omit {
                    continue;
                }
                let entries = col(v as usize);
                if entries.len() > MAX_DEGREE {
                    continue;
                }
                for &entry in entries {
                    let d = (entry >> 6) as usize;
                    if d < m && good[d] && d != r as usize {
                        visit(d as u16);
                    }
                }
            }
        };

        // One preferred candidate per row. Priority 0 is a three-row
        // intersection with a common fourth neighbor. Priority 1 is a star.
        let mut choices = vec![(2u8, [NONE; 4]); m];
        let mut record = |priority: u8, mut q: [u16; 4]| {
            q.sort_unstable();
            for &r in &q {
                let slot = &mut choices[r as usize];
                *slot = (*slot).min((priority, q));
            }
        };

        let mut mark_a = vec![NONE; m];
        let mut mark_b = vec![NONE; m];
        for v in 0..n {
            let entries = col(v);
            if !(3..=MAX_DEGREE).contains(&entries.len()) {
                continue;
            }
            let mut tri = [NONE; 3];
            for &entry in entries {
                let r = (entry >> 6) as usize;
                if r < m && good[r] {
                    keep_three(&mut tri, r as u16);
                }
            }
            if tri[2] == NONE {
                continue;
            }
            let stamp = v as u16;
            neighbors(tri[0], Some(stamp), &mut |r| mark_a[r as usize] = stamp);
            neighbors(tri[1], Some(stamp), &mut |r| mark_b[r as usize] = stamp);
            let mut fourth = NONE;
            neighbors(tri[2], Some(stamp), &mut |r| {
                if !tri.contains(&r)
                    && mark_a[r as usize] == stamp
                    && mark_b[r as usize] == stamp
                {
                    fourth = fourth.min(r);
                }
            });
            if fourth != NONE {
                record(0, [tri[0], tri[1], tri[2], fourth]);
            }
        }

        for r in 0..m {
            if good[r] {
                let mut adj = [NONE; 3];
                neighbors(r as u16, None, &mut |d| keep_three(&mut adj, d));
                if adj[2] != NONE {
                    record(1, [r as u16, adj[0], adj[1], adj[2]]);
                }
            }
        }

        choices.retain(|entry| entry.0 < 2);
        choices.sort_unstable();
        choices.dedup();
        let mut by_row = vec![NONE; m];
        let mut motifs = Vec::new();
        for (_, q) in choices {
            if motifs.len() == MAX_MOTIFS {
                break;
            }
            if q.iter().all(|&r| by_row[r as usize] != NONE) {
                continue;
            }
            let mut sites = [0u16; 32];
            let mut len = 0;
            let mut blocked = 0u64;
            for (i, &r) in q.iter().enumerate() {
                for &v in row(r as usize) {
                    let bit = 1u16 << i;
                    if let Some(j) = sites[..len].iter().position(|&s| s >> 4 == v) {
                        sites[j] |= bit;
                    } else {
                        sites[len] = (v << 4) | bit;
                        len += 1;
                    }
                    let group = owner[v as usize];
                    if group != u8::MAX {
                        blocked |= 1u64 << group;
                    }
                }
            }
            let id = motifs.len() as u16;
            for &r in &q {
                if by_row[r as usize] == NONE {
                    by_row[r as usize] = id;
                }
            }
            motifs.push(Motif { rows: q, sites, blocked });
        }

        Self {
            n,
            by_row: by_row.into_boxed_slice(),
            motifs: motifs.into_boxed_slice(),
            exterior: exterior.into_boxed_slice(),
        }
    }
}

/// Wave 27 `W27-S` (`out_w27s`): wide 4-check `F_2^4` motif supporting `w <= 10`, `n/m <= 5632`
/// without widening legacy `Motif` (100% bit-exact legacy `w25_lift4`!).
#[repr(C)]
#[derive(Clone, Debug)]
struct WideMotif {
    rows: [u16; 4],
    // `(site << 4) | signature`. Zero terminates a partially filled array (signature != 0 always!).
    sites: [u32; 40],
    blocked: u64,
}

#[derive(Clone, Debug, Default)]
pub struct WideIndex {
    n: usize,
    by_row: Box<[u16]>,
    motifs: Box<[WideMotif]>,
    exterior: Box<[u16]>,
}

impl WideIndex {
    #[cold]
    #[inline(never)]
    pub fn build_with_caps<'a>(
        max_row_wt: usize,
        max_col_deg: usize,
        max_sites: usize,
        max_rows: usize,
        n: usize,
        m: usize,
        row: impl Fn(usize) -> &'a [u16],
        col: impl Fn(usize) -> &'a [u32],
    ) -> Self {
        if n > max_sites
            || m > max_rows
            || max_sites > 5632
            || max_rows > 5632
            || max_row_wt > 10
            || max_col_deg > 10
        {
            return Self::default();
        }

        let row_slices: Vec<&'a [u16]> = (0..m).map(&row).collect();
        let good: Vec<bool> = (0..m)
            .map(|r| {
                let sites = row_slices[r];
                !sites.is_empty()
                    && sites.len() <= max_row_wt
                    && sites.iter().all(|&v| (v as usize) < n)
            })
            .collect();

        let mut owner = vec![u8::MAX; n];
        let mut exterior = Vec::new();
        for r in 0..m {
            if exterior.len() == MAX_EXTERIOR {
                break;
            }
            if good[r] && row_slices[r].iter().all(|&v| owner[v as usize] == u8::MAX) {
                let group = exterior.len() as u8;
                for &v in row_slices[r] {
                    owner[v as usize] = group;
                }
                exterior.push(r as u16);
            }
        }

        let neighbors = |r: u16, omit: Option<u16>, visit: &mut dyn FnMut(u16)| {
            for &v in row_slices[r as usize] {
                if Some(v) == omit {
                    continue;
                }
                let entries = col(v as usize);
                if entries.len() > max_col_deg {
                    continue;
                }
                for &entry in entries {
                    let d = (entry >> 6) as usize;
                    if d < m && good[d] && d != r as usize {
                        visit(d as u16);
                    }
                }
            }
        };

        let mut choices = vec![(2u8, [NONE; 4]); m];
        let mut record = |priority: u8, mut q: [u16; 4]| {
            q.sort_unstable();
            for &r in &q {
                let slot = &mut choices[r as usize];
                *slot = (*slot).min((priority, q));
            }
        };

        let mut mark_a = vec![NONE; m];
        let mut mark_b = vec![NONE; m];
        for v in 0..n {
            let entries = col(v);
            if !(3..=max_col_deg).contains(&entries.len()) {
                continue;
            }
            let mut tri = [NONE; 3];
            for &entry in entries {
                let r = (entry >> 6) as usize;
                if r < m && good[r] {
                    keep_three(&mut tri, r as u16);
                }
            }
            if tri[2] == NONE {
                continue;
            }
            let stamp = v as u16;
            neighbors(tri[0], Some(stamp), &mut |r| mark_a[r as usize] = stamp);
            neighbors(tri[1], Some(stamp), &mut |r| mark_b[r as usize] = stamp);
            let mut fourth = NONE;
            neighbors(tri[2], Some(stamp), &mut |r| {
                if !tri.contains(&r)
                    && mark_a[r as usize] == stamp
                    && mark_b[r as usize] == stamp
                {
                    fourth = fourth.min(r);
                }
            });
            if fourth != NONE {
                record(0, [tri[0], tri[1], tri[2], fourth]);
            }
        }

        for r in 0..m {
            if good[r] {
                let mut adj = [NONE; 3];
                neighbors(r as u16, None, &mut |d| keep_three(&mut adj, d));
                if adj[2] != NONE {
                    record(1, [r as u16, adj[0], adj[1], adj[2]]);
                }
            }
        }

        choices.retain(|entry| entry.0 < 2);
        choices.sort_unstable();
        choices.dedup();
        let mut by_row = vec![NONE; m];
        let mut motifs = Vec::new();
        for (_, q) in choices {
            if motifs.len() == MAX_MOTIFS {
                break;
            }
            if q.iter().all(|&r| by_row[r as usize] != NONE) {
                continue;
            }
            let mut sites = [0u32; 40];
            let mut len = 0usize;
            let mut blocked = 0u64;
            for (i, &r) in q.iter().enumerate() {
                for &v in row_slices[r as usize] {
                    let bit = 1u32 << i;
                    let vu = v as u32;
                    if let Some(j) = sites[..len].iter().position(|&s| (s >> 4) == vu) {
                        sites[j] |= bit;
                    } else if len < 40 {
                        sites[len] = (vu << 4) | bit;
                        len += 1;
                    }
                    let group = owner[v as usize];
                    if group != u8::MAX {
                        blocked |= 1u64 << group;
                    }
                }
            }
            let id = motifs.len() as u16;
            for &r in &q {
                if by_row[r as usize] == NONE {
                    by_row[r as usize] = id;
                }
            }
            motifs.push(WideMotif {
                rows: q,
                sites,
                blocked,
            });
        }

        Self {
            n,
            by_row: by_row.into_boxed_slice(),
            motifs: motifs.into_boxed_slice(),
            exterior: exterior.into_boxed_slice(),
        }
    }
}

#[inline(always)]
fn relax_pair(table: &mut [u8; 16], x: usize, y: usize, weight: u8) {
    let a = table[x];
    let b = table[y];
    table[x] = a.min(b + weight);
    table[y] = b.min(a + weight);
}

fn distances(cost: &[u8; 16], target: usize) -> (u8, u8) {
    let mut weighted = [INF; 16];
    let mut count = [INF; 16];
    weighted[0] = 0;
    count[0] = 0;
    for s in 1usize..16 {
        if cost[s] == INF {
            continue;
        }
        let pivot = 1usize << s.trailing_zeros();
        for x in 0usize..16 {
            if x & pivot == 0 {
                let y = x ^ s;
                relax_pair(&mut weighted, x, y, cost[s]);
                relax_pair(&mut count, x, y, 1);
            }
        }
    }
    (weighted[target], count[target])
}

type Table = [[i16; 16]; 5];
const UNREACHED: i16 = -100;

fn seed_neutrals(count: [usize; 5]) -> Table {
    let mut table = [[UNREACHED; 16]; 5];
    table[0][0] = 0;
    let mut j = 0;
    for value in (0..=4).rev() {
        let copies = count[value].min(4 - j);
        for _ in 0..copies {
            table[j + 1][0] = table[j][0] + value as i16;
            j += 1;
        }
    }
    table
}

fn add_item(table: &mut Table, sig: usize, value: i16) {
    for j in (1..=4).rev() {
        let prev = table[j - 1];
        for x in 0..16 {
            table[j][x] = table[j][x].max(prev[x ^ sig] + value);
        }
    }
}

#[allow(dead_code)]
fn cardinality_possible(
    items: &[(u8, u8)],
    neutral: [usize; 5],
    budget: usize,
    target: usize,
    score: usize,
) -> bool {
    cardinality_possible_with_mode(items, neutral, budget, target, score, false)
}

trait MotifView<const N: usize> {
    type Entry: Copy + Into<u32>;
    fn rows(&self) -> &[u16; 4];
    fn sites(&self) -> &[Self::Entry; N];
    fn blocked(&self) -> u64;
}

macro_rules! motif_view {
    ($m:ident, $e:ty, $n:literal) => {
        impl MotifView<$n> for $m {
            type Entry = $e;

            #[inline(always)]
            fn rows(&self) -> &[u16; 4] {
                &self.rows
            }

            #[inline(always)]
            fn sites(&self) -> &[Self::Entry; $n] {
                &self.sites
            }

            #[inline(always)]
            fn blocked(&self) -> u64 {
                self.blocked
            }
        }
    };
}
motif_view!(Motif, u16, 32);
motif_view!(WideMotif, u32, 40);

pub(super) struct WordBitIter<'a> {
    words: &'a [u64],
    next_word: usize,
    base: usize,
    bits: u64,
}

impl<'a> WordBitIter<'a> {
    #[inline(always)]
    pub(super) fn new(words: &'a [u64]) -> Self {
        Self {
            words,
            next_word: 0,
            base: 0,
            bits: 0,
        }
    }
}

impl Iterator for WordBitIter<'_> {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        while self.bits == 0 {
            self.bits = *self.words.get(self.next_word)?;
            self.base = self.next_word << 6;
            self.next_word += 1;
        }
        let bit = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        Some(self.base + bit)
    }
}

// During accumulation h[0] counts all live sites.
#[inline(always)]
fn hist_tail(n: usize, live: &[u64], loads: Loads<'_>, start: usize, h: &mut [usize; 5]) {
    let words = n.div_ceil(64);
    for w in start..words {
        let mut f = live[w];
        if w + 1 == words && n % 64 != 0 {
            f &= (1u64 << (n % 64)) - 1;
        }
        let [a, b, c] = loads.word(w);
        let low = f & !c;
        h[0] += f.count_ones() as usize;
        h[1] += (low & a & !b).count_ones() as usize;
        h[2] += (low & b & !a).count_ones() as usize;
        h[3] += (low & a & b).count_ones() as usize;
        h[4] += (f & c).count_ones() as usize;
    }
}

#[inline(always)]
fn finish_hist(mut h: [usize; 5]) -> [usize; 5] {
    h[0] -= h[1] + h[2] + h[3] + h[4];
    h
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unused_unsafe)]
pub(super) unsafe fn read8(words: &[u64], w: usize) -> __m512i {
    let block = &words[w..w + 8];
    unsafe { _mm512_loadu_si512(block.as_ptr().cast()) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unused_unsafe)]
pub(super) unsafe fn sum8(v: __m512i) -> u64 {
    let mut lanes = MaybeUninit::<[u64; 8]>::uninit();
    unsafe {
        _mm512_storeu_si512(lanes.as_mut_ptr().cast(), v);
        lanes.assume_init()
    }
    .into_iter()
    .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[allow(unused_unsafe)]
unsafe fn hist512(n: usize, live: &[u64], loads: Loads<'_>) -> [usize; 5] {
    // Only complete, unpadded words enter the vector loop.
    let end = (n / 64) & !7usize;
    let mut acc = [_mm512_setzero_si512(); 5];
    for w in (0..end).step_by(8) {
        let f = unsafe { read8(live, w) };
        let (a, b, c) = match loads {
            Loads::Binary(p) => unsafe { (read8(p[0], w), read8(p[1], w), read8(p[2], w)) },
            Loads::Saturated(p) => {
                let c = unsafe { read8(p, w) };
                let ab = _mm512_xor_si512(c, _mm512_set1_epi64(-1));
                (ab, ab, c)
            }
        };
        let low = _mm512_andnot_si512(c, f);
        let la = _mm512_and_si512(low, a);
        let lb = _mm512_and_si512(low, b);
        let bins = [
            f,
            _mm512_andnot_si512(b, la),
            _mm512_andnot_si512(a, lb),
            _mm512_and_si512(la, b),
            _mm512_and_si512(f, c),
        ];
        for i in 0..5 {
            acc[i] = _mm512_add_epi64(acc[i], _mm512_popcnt_epi64(bins[i]));
        }
    }
    let mut h = [0; 5];
    for i in 0..5 {
        h[i] = unsafe { sum8(acc[i]) } as usize;
    }
    hist_tail(n, live, loads, end, &mut h);
    finish_hist(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unused_unsafe)]
unsafe fn distances_simd(cost: &[u8; 16], target: usize) -> (u8, u8) {
    let indices = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let mut weighted = [INF; 16];
    weighted[0] = 0;
    let mut count = weighted;
    let mut wv = unsafe { _mm_loadu_si128(weighted.as_ptr().cast()) };
    let mut cv = wv;
    let one = _mm_set1_epi8(1);

    for s in 1..16 {
        let weight = cost[s];
        if weight == INF {
            continue;
        }
        let mask = _mm_xor_si128(indices, _mm_set1_epi8(s as i8));
        let wp = _mm_shuffle_epi8(wv, mask);
        let cp = _mm_shuffle_epi8(cv, mask);
        wv = _mm_min_epu8(wv, _mm_adds_epu8(wp, _mm_set1_epi8(weight as i8)));
        cv = _mm_min_epu8(cv, _mm_adds_epu8(cp, one));
    }

    unsafe {
        _mm_storeu_si128(weighted.as_mut_ptr().cast(), wv);
        _mm_storeu_si128(count.as_mut_ptr().cast(), cv);
    }
    (weighted[target], count[target])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[inline]
#[allow(unused_unsafe)]
unsafe fn add_item_simd(table: &mut Table, sig: usize, value: i16) {
    let indices = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    );
    let mask = _mm256_xor_si256(indices, _mm256_set1_epi8(((sig & 7) << 1) as i8));
    let increment = _mm256_set1_epi16(value);

    for j in (1..=4).rev() {
        let prev = unsafe { _mm256_loadu_si256(table[j - 1].as_ptr().cast()) };
        let mut p = _mm256_shuffle_epi8(prev, mask);
        if sig & 8 != 0 {
            p = _mm256_permute2x128_si256::<0x01>(p, p);
        }
        let dst = table[j].as_mut_ptr().cast::<__m256i>();
        let old = unsafe { _mm256_loadu_si256(dst) };
        let next = _mm256_max_epi16(old, _mm256_add_epi16(p, increment));
        unsafe { _mm256_storeu_si256(dst, next) };
    }
}

macro_rules! lift_kernels {
    ($tier:literal, $($tf:tt)*) => {
        $($tf)*
        #[inline]
        #[allow(unused_unsafe)]
        pub(super) unsafe fn hist(n: usize, live: &[u64], loads: Loads<'_>) -> [usize; 5] {
            #[cfg(target_arch = "x86_64")]
            if $tier == 4 {
                return unsafe { hist512(n, live, loads) };
            }
            let mut h = [0; 5];
            hist_tail(n, live, loads, 0, &mut h);
            finish_hist(h)
        }

        $($tf)*
        #[inline]
        #[allow(unused_unsafe)]
        pub(super) unsafe fn dist(cost: &[u8; 16], target: usize) -> (u8, u8) {
            #[cfg(target_arch = "x86_64")]
            if $tier >= 3 {
                return unsafe { distances_simd(cost, target) };
            }
            distances(cost, target)
        }

        $($tf)*
        #[inline]
        #[allow(unused_unsafe)]
        pub(super) unsafe fn add(table: &mut Table, sig: usize, value: i16) {
            #[cfg(target_arch = "x86_64")]
            if $tier >= 3 {
                return unsafe { add_item_simd(table, sig, value) };
            }
            add_item(table, sig, value)
        }

        $($tf)*
        #[inline]
        #[allow(unused_unsafe)]
        pub(super) unsafe fn possible(
            items: &[(u8, u8)],
            mut neutral: [usize; 5],
            budget: usize,
            target: usize,
            score: usize,
            exact: bool,
        ) -> bool {
            let real = items.len() + neutral.iter().sum::<usize>();
            if exact && budget > real {
                return false;
            }
            let size = budget.min(real);
            if !exact {
                neutral[0] += size;
            }
            let mut frequency = neutral;
            for &(_, w) in items {
                frequency[w as usize] += 1;
            }

            let mut take = [0; 5];
            let mut left = size;
            let mut base = 0;
            for w in (0..=4).rev() {
                take[w] = left.min(frequency[w]);
                base += w * take[w];
                left -= take[w];
            }
            if base < score {
                return false;
            }

            let mut drop_neutral = [0; 5];
            let mut add_neutral = [0; 5];
            for w in 0..5 {
                let inside = take[w].min(neutral[w]);
                take[w] -= inside;
                drop_neutral[4 - w] = inside;
                add_neutral[w] = neutral[w] - inside;
            }

            let mut drops = seed_neutrals(drop_neutral);
            let mut adds = seed_neutrals(add_neutral);
            let mut base_sig = 0usize;
            for &(sig, load) in items {
                let w = load as usize;
                if take[w] != 0 {
                    take[w] -= 1;
                    base_sig ^= sig as usize;
                    unsafe { add(&mut drops, sig as usize, 4 - i16::from(load)) };
                } else {
                    unsafe { add(&mut adds, sig as usize, i16::from(load)) };
                }
            }

            let wanted = target ^ base_sig;
            for j in 0..=4 {
                for x in 0..16 {
                    let d = drops[j][x];
                    let a = adds[j][x ^ wanted];
                    if d >= 0 && a >= 0 {
                        let result = base as i32 + i32::from(d) + i32::from(a) - 4 * j as i32;
                        if result >= score as i32 {
                            return true;
                        }
                    }
                }
            }
            false
        }

        $($tf)*
        #[inline(never)]
        #[allow(clippy::too_many_arguments, unused_unsafe)]
        pub(super) unsafe fn prune<const N: usize, M: MotifView<N>>(
            n: usize,
            by_row: &[u16],
            motifs: &[M],
            exterior: &[u16],
            valid: bool,
            budget: usize,
            score: usize,
            live: &[u64],
            loads: Loads<'_>,
            odd_ids: impl Iterator<Item = usize>,
            odd: impl Fn(usize) -> bool,
            exact: bool,
        ) -> bool {
            if !enabled(valid, budget, score) || motifs.is_empty() {
                return false;
            }
            let words = n.div_ceil(64);
            if live.len() < words || !loads.covers(words) {
                return false;
            }

            let mut mids = [NONE; 4];
            for r in odd_ids {
                if let Some(&id) = by_row.get(r) {
                    if id != NONE && id < mids[3] && !mids.contains(&id) {
                        mids[3] = id;
                        mids.sort_unstable();
                    }
                }
            }
            if mids[0] == NONE {
                return false;
            }

            let gap = 4 * budget - score;
            let mut cached = None;
            for id in mids {
                if id == NONE {
                    break;
                }
                let m = &motifs[usize::from(id)];
                let mut target = 0;
                for (i, &r) in m.rows().iter().enumerate() {
                    target |= usize::from(odd(usize::from(r))) << i;
                }
                if target == 0 {
                    continue;
                }

                let mut items = Prefix::<(u8, u8), N>::new();
                let mut local_count = [0usize; 5];
                let mut cost = [INF; 16];
                for &packed in m.sites() {
                    let entry: u32 = packed.into();
                    if entry == 0 {
                        break;
                    }
                    let v = (entry >> 4) as usize;
                    if live[v >> 6] & (1u64 << (v & 63)) == 0 {
                        continue;
                    }
                    let sig = (entry & 15) as u8;
                    let load = loads.site(v);
                    items.push((sig, load));
                    local_count[usize::from(load)] += 1;
                    let c = &mut cost[usize::from(sig)];
                    *c = (*c).min(4 - load);
                }

                let (delta, distance) = unsafe { dist(&cost, target) };
                if delta == INF || usize::from(delta) > gap {
                    return true;
                }
                let d = usize::from(distance);
                if d > budget {
                    return true;
                }
                if budget - d < exterior.len() {
                    let mut count = 0;
                    for (i, &r) in exterior.iter().enumerate() {
                        if m.blocked() & (1u64 << i) == 0 && odd(usize::from(r)) {
                            count += 1;
                            if count > budget - d {
                                return true;
                            }
                        }
                    }
                }

                let mut neutral = match cached {
                    Some(h) => h,
                    None => {
                        let h = unsafe { hist(n, live, loads) };
                        cached = Some(h);
                        h
                    }
                };
                for i in 0..5 {
                    neutral[i] -= local_count[i];
                }
                if budget >= 4 && neutral[4] >= budget {
                    continue;
                }
                if !unsafe { possible(&items, neutral, budget, target, score, exact) } {
                    return true;
                }
            }
            false
        }
    };
}
stage_tiers!(lift_kernels);

#[allow(dead_code)]
fn cardinality_possible_with_mode(
    items: &[(u8, u8)],
    neutral: [usize; 5],
    budget: usize,
    target: usize,
    score: usize,
    exact: bool,
) -> bool {
    unsafe { t0::possible(items, neutral, budget, target, score, exact) }
}

macro_rules! lift_api {
    ($index:ident, $n:literal) => {
        impl $index {
            #[allow(clippy::too_many_arguments, dead_code)]
            pub fn prunes(
                &self,
                valid: bool,
                budget: usize,
                score: usize,
                live: &[u64],
                loads: Loads<'_>,
                odd_ids: impl Iterator<Item = usize>,
                odd: impl Fn(usize) -> bool,
            ) -> bool {
                self.prunes_with_cardinality(valid, budget, score, live, loads, odd_ids, odd, false)
            }

            #[allow(clippy::too_many_arguments, dead_code)]
            pub fn prunes_with_cardinality(
                &self,
                valid: bool,
                budget: usize,
                score: usize,
                live: &[u64],
                loads: Loads<'_>,
                odd_ids: impl Iterator<Item = usize>,
                odd: impl Fn(usize) -> bool,
                exact: bool,
            ) -> bool {
                unsafe {
                    self.prunes_with_cardinality_at(
                        IsaLevel::Scalar,
                        valid,
                        budget,
                        score,
                        live,
                        loads,
                        odd_ids,
                        odd,
                        exact,
                    )
                }
            }

            /// # Safety
            /// `isa` must be supported by the executing CPU and OS.
            #[allow(clippy::too_many_arguments, dead_code, unused_unsafe)]
            pub unsafe fn prunes_at(
                &self,
                isa: IsaLevel,
                valid: bool,
                budget: usize,
                score: usize,
                live: &[u64],
                loads: Loads<'_>,
                odd_ids: impl Iterator<Item = usize>,
                odd: impl Fn(usize) -> bool,
            ) -> bool {
                unsafe {
                    self.prunes_with_cardinality_at(
                        isa, valid, budget, score, live, loads, odd_ids, odd, false,
                    )
                }
            }

            /// # Safety
            /// `isa` must be supported by the executing CPU and OS.
            #[allow(clippy::too_many_arguments, unused_unsafe)]
            pub unsafe fn prunes_with_cardinality_at(
                &self,
                isa: IsaLevel,
                valid: bool,
                budget: usize,
                score: usize,
                live: &[u64],
                loads: Loads<'_>,
                odd_ids: impl Iterator<Item = usize>,
                odd: impl Fn(usize) -> bool,
                exact: bool,
            ) -> bool {
                unsafe {
                    stage_call!(isa, prune::<$n, _>(
                        self.n,
                        &self.by_row,
                        &self.motifs,
                        &self.exterior,
                        valid,
                        budget,
                        score,
                        live,
                        loads,
                        odd_ids,
                        odd,
                        exact
                    ))
                }
            }
        }
    };
}
lift_api!(Index, 32);
lift_api!(WideIndex, 40);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cardinality_rejects_under_size_and_smaller_subset() {
        let items = [(1u8, 4u8), (2u8, 0u8), (4u8, 0u8)];
        let neutral = [0usize; 5];
        // At-most-3 admits the 1-item subset {(1,4)} with XOR 1 and score 4.
        assert!(cardinality_possible_with_mode(
            &items, neutral, 3, 1, 4, false
        ));
        // Exact-3 must pick all 3 items (XOR 7 != 1), so it rejects.
        assert!(!cardinality_possible_with_mode(
            &items, neutral, 3, 1, 4, true
        ));
        // Exact-4 with only 3 real items must reject before clamping size.
        assert!(!cardinality_possible_with_mode(
            &items, neutral, 4, 7, 4, true
        ));
    }

    #[test]
    fn wide_index_handles_w10_and_site_5631() {
        let n = 5632usize;
        let m = 4usize;
        // 4 rows of weight 10 sharing high site 5631 (exceeds u16 << 4!).
        let rows: [[u16; 10]; 4] = [
            [5631, 5600, 5601, 5602, 5603, 5604, 5605, 5606, 5607, 5608],
            [5631, 5600, 5610, 5611, 5612, 5613, 5614, 5615, 5616, 5617],
            [5631, 5601, 5610, 5618, 5619, 5620, 5621, 5622, 5623, 5624],
            [5602, 5611, 5618, 5625, 5626, 5627, 5628, 5629, 5630, 5599],
        ];
        let mut cols = vec![Vec::<u32>::new(); n];
        for (r, row) in rows.iter().enumerate() {
            for (pos, &v) in row.iter().enumerate() {
                cols[v as usize].push(((r as u32) << 6) | (pos as u32));
            }
        }
        let idx = WideIndex::build_with_caps(
            10,
            10,
            5632,
            5632,
            n,
            m,
            |r| &rows[r],
            |v| &cols[v],
        );
        assert_eq!(idx.motifs.len(), 1);
        let words = n / 64;
        let mut live = vec![0u64; words];
        // Make only site 5631 live (sig = 0b0111 = 7) with load 4.
        live[5631 >> 6] |= 1u64 << (5631 & 63);
        let b0 = vec![0u64; words];
        let b1 = vec![0u64; words];
        let mut b2 = vec![0u64; words];
        b2[5631 >> 6] |= 1u64 << (5631 & 63);
        let loads = Loads::Binary([&b0, &b1, &b2]);
        // Target = 0b0111 (rows 0,1,2 odd) is feasible with budget 1, score 4.
        assert!(!idx.prunes_with_cardinality(
            true,
            1,
            4,
            &live,
            loads,
            [0usize, 1, 2].into_iter(),
            |r| r < 3,
            true,
        ));
        // Target = 0b1111 (all 4 rows odd) is infeasible when only site 5631 is live.
        assert!(idx.prunes_with_cardinality(
            true,
            1,
            4,
            &live,
            loads,
            [0usize, 1, 2, 3].into_iter(),
            |_| true,
            true,
        ));
    }
}

#[cfg(test)]
mod stage2_tests {
    use super::*;

    #[test]
    fn word_bit_iter_matches_original_stream() {
        let words = [0, 1u64 << 63, 0, 0b10101, u64::MAX];
        for len in 0..=words.len() {
            for m in [0, 64, 128, 193, 258, 319, 320] {
                let mut expected = Vec::new();
                for (wi, &w) in words[..len].iter().enumerate() {
                    for b in 0..64 {
                        let r = wi * 64 + b;
                        if r < m && w >> b & 1 != 0 {
                            expected.push(r);
                        }
                    }
                }
                let got: Vec<_> = WordBitIter::new(&words[..len]).filter(|&r| r < m).collect();
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn histogram_and_both_dps_match() {
        let live = [0xfaff_9e35_2222_bdefu64; 18];
        let a = [0x1234_5678_abcd_ffff; 18];
        let b = [0xcc33_aa55_cc33_aa55; 18];
        let c = [0x8888_eeee_5555_ffff; 18];

        for isa in checked_tiers() {
            for n in [0, 1, 63, 64, 511, 512, 513, 575, 576, 1023, 1024, 1091] {
                for loads in [Loads::Binary([&a, &b, &c]), Loads::Saturated(&c)] {
                    let mut expected = [0usize; 5];
                    for v in 0..n {
                        if live[v / 64] >> (v % 64) & 1 != 0 {
                            expected[usize::from(loads.site(v))] += 1;
                        }
                    }
                    assert_eq!(unsafe { stage_call!(isa, hist(n, &live, loads)) }, expected);
                }
            }

            for seed in 0..32usize {
                let mut costs = [INF; 16];
                for s in 1..16 {
                    if (s * 7 + seed) % 4 != 0 {
                        costs[s] = ((s + seed) % 5) as u8;
                    }
                }
                for x in 0..16 {
                    assert_eq!(
                        unsafe { stage_call!(isa, dist(&costs, x)) },
                        distances(&costs, x)
                    );
                }

                let mut want = seed_neutrals([0, 1, 0, seed % 3, 1]);
                let mut got = want;
                for i in 0..40 {
                    let sig = 1 + (i * 7 + seed) % 15;
                    let value = ((i + seed) % 5) as i16;
                    add_item(&mut want, sig, value);
                    unsafe { stage_call!(isa, add(&mut got, sig, value)) };
                    assert_eq!(got, want);
                }
            }
        }
    }

    #[test]
    fn both_index_entry_points_match_scalar() {
        let mut small = [0u16; 32];
        small[..5].copy_from_slice(&[1, 18, 36, 56, (511 << 4) | 15]);
        let mut large = [0u32; 40];
        for (dst, &src) in large.iter_mut().zip(&small) {
            *dst = u32::from(src);
        }
        let rows = [0, 1, 2, 3];
        let narrow = Index {
            n: 513,
            by_row: vec![0; 4].into(),
            motifs: vec![Motif {
                rows,
                sites: small,
                blocked: 0,
            }]
            .into(),
            exterior: Vec::new().into(),
        };
        let wide = WideIndex {
            n: 513,
            by_row: vec![0; 4].into(),
            motifs: vec![WideMotif {
                rows,
                sites: large,
                blocked: 0,
            }]
            .into(),
            exterior: Vec::new().into(),
        };
        let live = [u64::MAX; 9];
        let a = [0x0123_4567_89ab_cdef; 9];
        let b = [0x0011_2233_4455_6677; 9];
        let c = [0x8000_0000_0000_0008; 9];

        for isa in checked_tiers() {
            for loads in [Loads::Binary([&a, &b, &c]), Loads::Saturated(&c)] {
                for mask in 1..16usize {
                    for budget in 0usize..=5 {
                        for gap in 0..=(budget * 4).min(8) {
                            let score = 4 * budget - gap;
                            for exact in [false, true] {
                                let ids = [3usize, 1, 17, 2, 0, 1];
                                let odd = |r: usize| mask >> r & 1 != 0;
                                let want = narrow.prunes_with_cardinality(
                                    true,
                                    budget,
                                    score,
                                    &live,
                                    loads,
                                    ids.into_iter(),
                                    odd,
                                    exact,
                                );
                                let n = unsafe {
                                    narrow.prunes_with_cardinality_at(
                                        isa,
                                        true,
                                        budget,
                                        score,
                                        &live,
                                        loads,
                                        ids.into_iter(),
                                        odd,
                                        exact,
                                    )
                                };
                                let w = unsafe {
                                    wide.prunes_with_cardinality_at(
                                        isa,
                                        true,
                                        budget,
                                        score,
                                        &live,
                                        loads,
                                        ids.into_iter(),
                                        odd,
                                        exact,
                                    )
                                };
                                assert_eq!((n, w), (want, want));
                            }
                        }
                    }
                }
            }
        }
    }
}
