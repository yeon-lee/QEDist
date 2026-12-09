//! Wave 29 Stage-2 (`Astra Max #98`, 0.000% node drift, 5-tier OSG portable ISA):
//! - Outlined 5-tier `S18` Step 5 sharpening + Step 6 header (`step5_sharpen_cuts_*`)
//! - Zero-`popcnt` YMM/ZMM `even_bound_d2` dense predicates (`any_*`, `col_*`, `over_*`)
//! - Strictly 0 `avx512vl`, 0 `avx512bw`, 0 `avx512dq`, 0 `kmovb`: 4-qword ZMM tails use
//!   VEX 256-bit `_mm512_zextsi256_si512(_mm256_loadu_si256(..))` / `_mm256_storeu_si256(..)`.

macro_rules! isa_items {
    ($features:literal; $($item:item)*) => {
        $(
            #[inline]
            #[target_feature(enable = $features)]
            $item
        )*
    };
}

mod word {
    pub(super) const L: usize = 1;

    #[inline(always)]
    pub(super) fn zero() -> u64 {
        0
    }
    #[inline(always)]
    pub(super) fn load(a: &[u64]) -> u64 {
        a[0]
    }
    #[inline(always)]
    pub(super) fn store(a: &mut [u64], x: u64) {
        a[0] = x;
    }
    #[inline(always)]
    pub(super) fn xor(a: u64, b: u64) -> u64 {
        a ^ b
    }
    #[inline(always)]
    pub(super) fn or(a: u64, b: u64) -> u64 {
        a | b
    }
    #[inline(always)]
    pub(super) fn and(a: u64, b: u64) -> u64 {
        a & b
    }
    #[inline(always)]
    pub(super) fn add(a: u64, b: u64) -> u64 {
        a + b
    }
    #[inline(always)]
    pub(super) fn nz(a: u64) -> bool {
        a != 0
    }
    #[inline(always)]
    pub(super) fn sum(a: u64) -> u32 {
        a as u32
    }
    #[inline(always)]
    pub(super) fn mask(a: u64, b: u64) -> u32 {
        u32::from(a & b != 0)
    }

    #[inline(always)]
    pub(super) fn weight(a: u64, b: u64, c: u64, top: u8) -> u64 {
        let p = a.count_ones();
        let score = match top {
            0 => p,
            1 => p + b.count_ones(),
            2 => p + 2 * b.count_ones(),
            _ => p + 2 * b.count_ones() + 4 * c.count_ones(),
        };
        u64::from(score)
    }
}

#[cfg(target_arch = "x86_64")]
mod y {
    use std::arch::x86_64::*;
    pub(super) use std::arch::x86_64::{
        _mm256_add_epi64 as add, _mm256_and_si256 as and, _mm256_or_si256 as or,
        _mm256_setzero_si256 as zero, _mm256_xor_si256 as xor,
    };

    pub(super) const L: usize = 4;

    isa_items!("avx2,bmi1,bmi2,popcnt";
        pub(super) unsafe fn load(a: &[u64]) -> __m256i {
            debug_assert!(a.len() >= L);
            unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
        }

        pub(super) unsafe fn store(a: &mut [u64], x: __m256i) {
            debug_assert!(a.len() >= L);
            unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), x) };
        }

        pub(super) unsafe fn nz(x: __m256i) -> bool {
            _mm256_testz_si256(x, x) == 0
        }

        pub(super) unsafe fn intersects(a: __m256i, b: __m256i) -> bool {
            _mm256_testz_si256(a, b) == 0
        }

        pub(super) unsafe fn mask(a: __m256i, b: __m256i) -> u32 {
            let x = _mm256_and_si256(a, b);
            if _mm256_testz_si256(x, x) != 0 {
                return 0;
            }
            let eq = _mm256_cmpeq_epi64(x, _mm256_setzero_si256());
            let zeros = _mm256_movemask_pd(_mm256_castsi256_pd(eq)) as u32;
            !zeros & 15
        }

        unsafe fn pc_bytes(x: __m256i) -> __m256i {
            let lut = _mm256_setr_epi8(
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            );
            let low4 = _mm256_set1_epi8(15);
            let lo = _mm256_and_si256(x, low4);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(x), low4);
            _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi))
        }

        pub(super) unsafe fn weight(
            a: __m256i,
            b: __m256i,
            c: __m256i,
            top: u8,
        ) -> __m256i {
            let mut v = unsafe { pc_bytes(a) };
            if top != 0 {
                let mut q = unsafe { pc_bytes(b) };
                if top >= 2 {
                    q = _mm256_add_epi8(q, q);
                }
                v = _mm256_add_epi8(v, q);
                if top == 3 {
                    let r = unsafe { pc_bytes(c) };
                    let twice = _mm256_add_epi8(r, r);
                    v = _mm256_add_epi8(v, _mm256_add_epi8(twice, twice));
                }
            }
            _mm256_sad_epu8(v, _mm256_setzero_si256())
        }

        pub(super) unsafe fn sum(x: __m256i) -> u32 {
            let mut lanes = [0u64; L];
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), x) };
            lanes.iter().sum::<u64>() as u32
        }
    );
}

#[cfg(target_arch = "x86_64")]
mod z {
    use std::arch::x86_64::*;
    pub(super) use std::arch::x86_64::{
        _mm512_add_epi64 as add, _mm512_and_si512 as and, _mm512_or_si512 as or,
        _mm512_setzero_si512 as zero, _mm512_xor_si512 as xor,
    };

    pub(super) const L: usize = 8;

    isa_items!("avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt";
        pub(super) unsafe fn load(a: &[u64]) -> __m512i {
            if a.len() >= L {
                unsafe { _mm512_loadu_si512(a.as_ptr().cast()) }
            } else {
                debug_assert_eq!(a.len(), 4);
                // Single VEX `vmovdqu ymm, [mem]` architecturally zero-extends into `zmm[511:256]`:
                // ZERO `kmovb`, ZERO `avx512dq`, ZERO `avx512vl`!
                unsafe { _mm512_zextsi256_si512(_mm256_loadu_si256(a.as_ptr().cast())) }
            }
        }

        pub(super) unsafe fn store(a: &mut [u64], x: __m512i) {
            if a.len() >= L {
                unsafe { _mm512_storeu_si512(a.as_mut_ptr().cast(), x) };
            } else {
                debug_assert_eq!(a.len(), 4);
                // Single VEX `vmovdqu [mem], ymm`: ZERO `kmovb`, ZERO `avx512dq`, ZERO `avx512vl`!
                unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), _mm512_castsi512_si256(x)) };
            }
        }

        pub(super) unsafe fn nz(x: __m512i) -> bool {
            _mm512_test_epi64_mask(x, x) != 0
        }

        pub(super) unsafe fn intersects(a: __m512i, b: __m512i) -> bool {
            _mm512_test_epi64_mask(a, b) != 0
        }

        pub(super) unsafe fn mask(a: __m512i, b: __m512i) -> u32 {
            u32::from(_mm512_test_epi64_mask(a, b))
        }

        pub(super) unsafe fn weight(
            a: __m512i,
            b: __m512i,
            c: __m512i,
            top: u8,
        ) -> __m512i {
            let mut v = _mm512_popcnt_epi64(a);
            if top != 0 {
                let mut q = _mm512_popcnt_epi64(b);
                if top >= 2 {
                    q = _mm512_add_epi64(q, q);
                }
                v = _mm512_add_epi64(v, q);
                if top == 3 {
                    let r = _mm512_popcnt_epi64(c);
                    let twice = _mm512_add_epi64(r, r);
                    v = _mm512_add_epi64(v, _mm512_add_epi64(twice, twice));
                }
            }
            v
        }

        pub(super) unsafe fn sum(x: __m512i) -> u32 {
            _mm512_reduce_add_epi64(x) as u32
        }
    );
}

/// Wave 31 `W31-K1` + CODE-W1-2: Runtime-dispatched YMM-EVEX (256-bit) `VPOPCNTDQ` + `VPTESTMQ` module.
/// Zero instructions emitted when built with `--features strict_v3`.
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[allow(unsafe_op_in_unsafe_fn)]
mod yv4 {
    use std::arch::x86_64::*;
    pub(super) use std::arch::x86_64::{
        _mm256_add_epi64 as add, _mm256_and_si256 as and, _mm256_or_si256 as or,
        _mm256_setzero_si256 as zero, _mm256_xor_si256 as xor,
    };

    pub(super) const L: usize = 4;

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn load(a: &[u64]) -> __m256i {
        debug_assert!(a.len() >= L);
        _mm256_loadu_si256(a.as_ptr().cast())
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn store(a: &mut [u64], x: __m256i) {
        debug_assert!(a.len() >= L);
        _mm256_storeu_si256(a.as_mut_ptr().cast(), x);
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn nz(x: __m256i) -> bool {
        _mm256_test_epi64_mask(x, x) != 0
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn weight(a: __m256i, b: __m256i, c: __m256i, top: u8) -> __m256i {
        let mut v = _mm256_popcnt_epi64(a);
        if top != 0 {
            let mut q = _mm256_popcnt_epi64(b);
            if top >= 2 {
                q = _mm256_add_epi64(q, q);
            }
            v = _mm256_add_epi64(v, q);
            if top == 3 {
                let r = _mm256_popcnt_epi64(c);
                let twice = _mm256_add_epi64(r, r);
                v = _mm256_add_epi64(v, _mm256_add_epi64(twice, twice));
            }
        }
        v
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    pub(super) unsafe fn sum(x: __m256i) -> u32 {
        let s = _mm_add_epi64(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
        _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_srli_si128::<8>(s))) as u32
    }
}

pub(super) type CutKey = (u8, u32, usize);

pub(super) struct Cuts<'a, const C: usize> {
    pub(super) b0: &'a [u64],
    pub(super) b1: &'a [u64],
    pub(super) b2: &'a [u64],
    pub(super) cut: &'a mut [u64],
    pub(super) null: &'a [u64],
    pub(super) ncut: usize,
    pub(super) nnull: usize,
    pub(super) order: &'a mut [CutKey; C],
}

struct Planes<const W: usize> {
    one: [u64; W],
    two: [u64; W],
    three: [u64; W],
    ge1: [u64; W],
}

impl<const W: usize> Planes<W> {
    #[inline]
    fn new(b0: &[u64], b1: &[u64]) -> Self {
        let mut p = Self {
            one: [0; W],
            two: [0; W],
            three: [0; W],
            ge1: [0; W],
        };
        for i in 0..W {
            p.one[i] = b0[i] & !b1[i];
            p.two[i] = b1[i] & !b0[i];
            p.three[i] = b0[i] & b1[i];
            p.ge1[i] = b0[i] | b1[i];
        }
        p
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline]
    unsafe fn new_w33(b0: &[u64], b1: &[u64]) -> Self {
        let mut p = Self {
            one: [0; W],
            two: [0; W],
            three: [0; W],
            ge1: [0; W],
        };
        super::w33_kernel_v4_s18::build_planes_w33_unchecked(
            b0,
            b1,
            &mut p.one,
            &mut p.two,
            &mut p.three,
            &mut p.ge1,
        );
        p
    }
}

macro_rules! rank_score {
    ($v:ident, $bits:expr, $planes:expr, $top:expr) => {{
        let bits: &[u64] = $bits;
        let p = $planes;
        let top: u8 = $top;
        let zero = $v::zero();
        let (mut h1, mut h2, mut h3, mut total) = (zero, zero, zero, zero);
        for i in (0..bits.len()).step_by($v::L) {
            let x = $v::load(&bits[i..]);
            let (mut a, mut b, mut c) = (x, zero, zero);
            if top >= 1 {
                let one = $v::and(x, $v::load(&p.one[i..]));
                h1 = $v::or(h1, one);
                b = one;
                if top >= 2 {
                    let two = $v::and(x, $v::load(&p.two[i..]));
                    h2 = $v::or(h2, two);
                    a = $v::xor(x, one); // x & !l1_m
                    b = $v::or(one, two); // x & p1_m
                    if top == 3 {
                        c = $v::and(x, $v::load(&p.three[i..]));
                        h3 = $v::or(h3, c);
                    }
                }
            }
            total = $v::add(total, $v::weight(a, b, c, top));
        }
        let level = if $v::nz(h3) {
            3u8
        } else if $v::nz(h2) {
            2
        } else if $v::nz(h1) {
            1
        } else {
            0
        };
        (level, $v::sum(total))
    }};
}

#[derive(Clone, Copy, Default)]
struct Header {
    level: u8,
    pop: u32,
    blocked: bool,
}

#[inline(always)]
fn header(
    c: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    known_level: Option<u8>,
) -> Header {
    let (mut h1, mut h2, mut h3, mut blocked) = (0u64, 0u64, 0u64, 0u64);
    let mut pop = 0u32;
    for (i, &x) in c.iter().enumerate() {
        pop += x.count_ones();
        blocked |= x & b2[i];
        if known_level.is_none() {
            let a = x & b0[i];
            let b = x & b1[i];
            h1 |= a;
            h2 |= b;
            h3 |= a & b;
        }
    }
    let level = known_level.unwrap_or_else(|| {
        if h3 != 0 {
            3
        } else if h2 != 0 {
            2
        } else if h1 != 0 {
            1
        } else {
            0
        }
    });
    Header {
        level,
        pop,
        blocked: blocked != 0,
    }
}

#[inline(always)]
fn emit(h: Header, ci: usize, order: &mut [CutKey], used: &mut usize) -> Option<()> {
    if h.pop == 0 {
        return None;
    }
    if !h.blocked {
        order[*used] = (h.level, h.pop, ci);
        *used += 1;
    }
    Some(())
}

macro_rules! sharpen {
    ($w:ident, $c:ident, $args:expr, $v:ident, $score:ident) => {{
        let Cuts {
            b0,
            b1,
            b2,
            cut,
            null,
            ncut,
            nnull,
            order,
        } = $args;
        let mut used = 0;
        if ncut == 0 {
            return Some(0);
        }
        let (b0, b1, b2) = (&b0[..$w], &b1[..$w], &b2[..$w]);
        if nnull == 0 {
            for ci in 0..ncut {
                let row = &cut[ci * $w..(ci + 1) * $w];
                emit(header(row, b0, b1, b2, None), ci, order, &mut used)?;
            }
            return Some(used);
        }

        let p = Planes::<$w>::new(b0, b1);
        let mut heads = [Header::default(); $c];
        for ci in 0..ncut {
            let dst = &mut cut[ci * $w..(ci + 1) * $w];
            let mut cur = [0u64; $w];
            let mut tw = [0u64; $w];
            cur.copy_from_slice(dst);
            let mut key = rank_score!($score, &cur, &p, 3);
            let mut dirty = false;

            for zi in 0..nnull {
                let n = &null[zi * $w..(zi + 1) * $w];
                let reject: Option<&[u64]> = match key.0 {
                    0 => Some(&p.ge1),
                    1 => Some(b1),
                    2 => Some(&p.three),
                    _ => None,
                };
                let zero = $v::zero();
                let (mut any, mut bad) = (zero, zero);
                let mut keep = [zero; 16 / $v::L];

                for i in (0..$w).step_by($v::L) {
                    let x = $v::xor($v::load(&cur[i..]), $v::load(&n[i..]));
                    any = $v::or(any, x);
                    if let Some(r) = reject {
                        bad = $v::or(bad, $v::and(x, $v::load(&r[i..])));
                    }
                    if $w <= 16 {
                        keep[i / $v::L] = x;
                    } else {
                        $v::store(&mut tw[i..], x);
                    }
                }
                if !$v::nz(any) {
                    return None;
                }
                if reject.is_some() && $v::nz(bad) {
                    continue;
                }
                if $w <= 16 {
                    for i in (0..$w).step_by($v::L) {
                        $v::store(&mut tw[i..], keep[i / $v::L]);
                    }
                }

                let trial = rank_score!($score, &tw, &p, key.0);
                if trial < key {
                    cur.copy_from_slice(&tw);
                    key = trial;
                    dirty = true;
                }
            }
            heads[ci] = header(&cur, b0, b1, b2, Some(key.0));
            if dirty {
                dst.copy_from_slice(&cur);
            }
        }
        for ci in 0..ncut {
            emit(heads[ci], ci, order, &mut used)?;
        }
        Some(used)
    }};
}

#[inline(never)]
pub(super) fn step5_sharpen_cuts_scalar<const W: usize, const C: usize>(
    a: Cuts<'_, C>,
) -> Option<usize> {
    sharpen!(W, C, a, word, word)
}

macro_rules! word_tier {
    ($name:ident, $features:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[inline(never)]
        #[target_feature(enable = $features)]
        pub(super) unsafe fn $name<const W: usize, const C: usize>(
            a: Cuts<'_, C>,
        ) -> Option<usize> {
            sharpen!(W, C, a, word, word)
        }
    };
}

word_tier!(step5_sharpen_cuts_popcnt, "popcnt");
word_tier!(step5_sharpen_cuts_bmi2, "popcnt,bmi1,bmi2");

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
pub(super) unsafe fn step5_sharpen_cuts_avx2<
    const W: usize,
    const C: usize,
    const LUT: bool,
>(
    a: Cuts<'_, C>,
) -> Option<usize> {
    unsafe {
        if LUT {
            sharpen!(W, C, a, y, y)
        } else {
            sharpen!(W, C, a, y, word)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
unsafe fn z_andnot(
    mask: std::arch::x86_64::__m512i,
    v: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    // `!mask & v` = `_mm512_andnot_si512(mask, v)` (single `vpandnq zmm`, AVX-512F!).
    std::arch::x86_64::_mm512_andnot_si512(mask, v)
}

/// Wave PP-3 (`+s18fast`, Astra Max PP-Track #3 §2.3): exact bitmask of null rows whose
/// max bit-level `L(Z_zi) <= k` (`k in 0..=3`). Any `Z_zi` with `L(Z_zi) > key.0` has a
/// strictly higher bit than `cur`, so `cur ^ Z_zi` can never be zero or improve `key`.
#[cfg(target_arch = "x86_64")]
#[inline]
fn sharpen_allowed(
    null: &[u64],
    b0: &[u64],
    b1: &[u64],
    stride: usize,
    nnull: usize,
) -> [u64; 4] {
    debug_assert!(nnull <= 64);
    let mut allowed = [0u64; 4];
    for zi in 0..nnull {
        let row = &null[zi * stride..(zi + 1) * stride];
        let mut high = 0u64;
        let mut two = 0u64;
        let mut one = 0u64;
        for w in 0..stride {
            let z = row[w];
            let b0w = b0[w];
            let b1w = b1[w];
            high |= z & b1w & b0w;
            two |= z & b1w;
            one |= z & b0w;
        }
        let level = if high != 0 {
            3
        } else if two != 0 {
            2
        } else if one != 0 {
            1
        } else {
            0
        };
        let bit = 1u64 << zi;
        for mask in &mut allowed[level..] {
            *mask |= bit;
        }
    }
    allowed
}

/// Wave 29 Stage-2 (`w29s19`, `neon_w29s19_step5_reg_and_nullflip_spec.md` Target 1):
/// All-ZMM register-resident zero-`tw` `step5_sharpen_cuts_avx512` for `W in {4, 8, 12, 16}`
/// (`<= 16` ZMMs, `0` stack STLF roundtrips, fused `match key.0`, `0` `avx512vl/bw/dq`, `0` `kmovb`,
/// `100.000%` bit-exact!).
#[cfg(target_arch = "x86_64")]
macro_rules! sharpen_zmm_le16 {
    ($w:ident, $c:ident, $args:expr) => {{
        use std::arch::x86_64::{__m512i, _mm512_popcnt_epi64};
        let Cuts {
            b0,
            b1,
            b2,
            cut,
            null,
            ncut,
            nnull,
            order,
        } = $args;
        let mut used = 0usize;
        if ncut == 0 {
            return Some(0);
        }
        let (b0, b1, b2) = (&b0[..$w], &b1[..$w], &b2[..$w]);
        if nnull == 0 {
            for ci in 0..ncut {
                let row = &cut[ci * $w..(ci + 1) * $w];
                emit(header(row, b0, b1, b2, None), ci, order, &mut used)?;
            }
            return Some(used);
        }
        let two_chunks = $w > 8;
        let zero = z::zero();
        let b0_0 = z::load(b0);
        let b1_0 = z::load(b1);
        let b2_0 = z::load(b2);
        let one_0 = z_andnot(b1_0, b0_0);
        let two_0 = z_andnot(b0_0, b1_0);
        let thr_0 = z::and(b0_0, b1_0);

        let (b2_1, one_1, two_1, thr_1) = if two_chunks {
            let b0_1 = z::load(&b0[8..]);
            let b1_1 = z::load(&b1[8..]);
            let b2_1 = z::load(&b2[8..]);
            (
                b2_1,
                z_andnot(b1_1, b0_1),
                z_andnot(b0_1, b1_1),
                z::and(b0_1, b1_1),
            )
        } else {
            (zero, zero, zero, zero)
        };

        macro_rules! score_lv3 {
            ($x0:expr, $x1:expr) => {{
                let o0 = z::and($x0, one_0);
                let t0 = z::and($x0, two_0);
                let c0 = z::and($x0, thr_0);
                let a0 = z::xor($x0, o0);
                let b0v = z::or(o0, t0);
                let mut h1 = o0;
                let mut h2 = t0;
                let mut h3 = c0;
                let mut tot = z::weight(a0, b0v, c0, 3);
                if two_chunks {
                    let o1 = z::and($x1, one_1);
                    let t1 = z::and($x1, two_1);
                    let c1 = z::and($x1, thr_1);
                    let a1 = z::xor($x1, o1);
                    let b1v = z::or(o1, t1);
                    h1 = z::or(h1, o1);
                    h2 = z::or(h2, t1);
                    h3 = z::or(h3, c1);
                    tot = z::add(tot, z::weight(a1, b1v, c1, 3));
                }
                let lv = if z::nz(h3) {
                    3u8
                } else if z::nz(h2) {
                    2
                } else if z::nz(h1) {
                    1
                } else {
                    0
                };
                (lv, z::sum(tot))
            }};
        }

        let allowed = sharpen_allowed(null, b0, b1, $w, nnull);
        let mut heads = [Header::default(); $c];
        for ci in 0..ncut {
            let dst = &mut cut[ci * $w..(ci + 1) * $w];
            let mut cur0: __m512i = z::load(dst);
            let mut cur1: __m512i = if two_chunks { z::load(&dst[8..]) } else { zero };
            let mut key = score_lv3!(cur0, cur1);
            let mut dirty = false;

            let mut todo = allowed[usize::from(key.0)];
            while todo != 0 {
                let zi = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                let n = &null[zi * $w..(zi + 1) * $w];
                let x0 = z::xor(cur0, z::load(n));
                let x1 = if two_chunks {
                    z::xor(cur1, z::load(&n[8..]))
                } else {
                    zero
                };
                let any = if two_chunks { z::or(x0, x1) } else { x0 };
                if !z::nz(any) {
                    return None;
                }
                let trial = match key.0 {
                    0 => {
                        let mut tot = _mm512_popcnt_epi64(x0);
                        if two_chunks {
                            tot = z::add(tot, _mm512_popcnt_epi64(x1));
                        }
                        (0u8, z::sum(tot))
                    }
                    1 => {
                        let o0 = z::and(x0, one_0);
                        let mut h1 = o0;
                        let mut tot = z::weight(x0, o0, zero, 1);
                        if two_chunks {
                            let o1 = z::and(x1, one_1);
                            h1 = z::or(h1, o1);
                            tot = z::add(tot, z::weight(x1, o1, zero, 1));
                        }
                        (u8::from(z::nz(h1)), z::sum(tot))
                    }
                    2 => {
                        let o0 = z::and(x0, one_0);
                        let t0 = z::and(x0, two_0);
                        let a0 = z::xor(x0, o0);
                        let b0v = z::or(o0, t0);
                        let mut h1 = o0;
                        let mut h2 = t0;
                        let mut tot = z::weight(a0, b0v, zero, 2);
                        if two_chunks {
                            let o1 = z::and(x1, one_1);
                            let t1 = z::and(x1, two_1);
                            let a1 = z::xor(x1, o1);
                            let b1v = z::or(o1, t1);
                            h1 = z::or(h1, o1);
                            h2 = z::or(h2, t1);
                            tot = z::add(tot, z::weight(a1, b1v, zero, 2));
                        }
                        let lv = if z::nz(h2) {
                            2u8
                        } else if z::nz(h1) {
                            1
                        } else {
                            0
                        };
                        (lv, z::sum(tot))
                    }
                    _ => score_lv3!(x0, x1),
                };
                if trial < key {
                    cur0 = x0;
                    cur1 = x1;
                    key = trial;
                    todo &= allowed[usize::from(key.0)];
                    dirty = true;
                }
            }
            let mut pop_v = _mm512_popcnt_epi64(cur0);
            let mut blk_v = z::and(cur0, b2_0);
            if two_chunks {
                pop_v = z::add(pop_v, _mm512_popcnt_epi64(cur1));
                blk_v = z::or(blk_v, z::and(cur1, b2_1));
            }
            heads[ci] = Header {
                level: key.0,
                pop: z::sum(pop_v),
                blocked: z::nz(blk_v),
            };
            if dirty {
                z::store(dst, cur0);
                if two_chunks {
                    z::store(&mut dst[8..], cur1);
                }
            }
        }
        for ci in 0..ncut {
            emit(heads[ci], ci, order, &mut used)?;
        }
        Some(used)
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
pub(super) unsafe fn step5_sharpen_cuts_avx512<const W: usize, const C: usize>(
    a: Cuts<'_, C>,
) -> Option<usize> {
    unsafe {
        if matches!(W, 4 | 8 | 12 | 16) && a.nnull <= 64 {
            sharpen_zmm_le16!(W, C, a)
        } else {
            sharpen!(W, C, a, z, z)
        }
    }
}

/// Wave BB-8 (`+bbvec`, Astra Max `#132`): zero-`kmov*` AVX-512F + AVX2 vector primitives shared
/// between `step5_sharpen_cuts_avx512_bb8` and `s18_tightker`'s `NW = 24..48` dense materializers.
#[cfg(target_arch = "x86_64")]
macro_rules! bb8v {
    (zero Z) => { _mm512_setzero_si512() };
    (zero Y) => { _mm256_setzero_si256() };

    (ld Z, $p:expr) => { _mm512_loadu_si512(($p).cast()) };
    (ld Y, $p:expr) => { _mm256_loadu_si256(($p).cast()) };
    (st Z, $p:expr, $x:expr) => { _mm512_storeu_si512(($p).cast(), $x) };
    (st Y, $p:expr, $x:expr) => { _mm256_storeu_si256(($p).cast(), $x) };

    (and Z, $a:expr, $b:expr) => { _mm512_and_si512($a, $b) };
    (and Y, $a:expr, $b:expr) => { _mm256_and_si256($a, $b) };
    (or Z, $a:expr, $b:expr) => { _mm512_or_si512($a, $b) };
    (or Y, $a:expr, $b:expr) => { _mm256_or_si256($a, $b) };
    (xor Z, $a:expr, $b:expr) => { _mm512_xor_si512($a, $b) };
    (xor Y, $a:expr, $b:expr) => { _mm256_xor_si256($a, $b) };

    (pair Z, $a:expr, $p:expr, $q:expr) => {
        _mm512_ternarylogic_epi64::<0x96>($a, $p, $q)
    };
    (pair Y, $a:expr, $p:expr, $q:expr) => {
        _mm256_xor_si256($a, _mm256_xor_si256($p, $q))
    };

    (wide Z, $v:expr) => { $v };
    (wide Y, $v:expr) => { _mm512_zextsi256_si512($v) };

    (nz Z, $v:expr) => {{
        let v = $v;
        let q = _mm256_or_si256(
            _mm512_castsi512_si256(v),
            _mm512_extracti64x4_epi64::<1>(v),
        );
        _mm256_testz_si256(q, q) == 0
    }};
    (nz Y, $v:expr) => {{
        let q = $v;
        _mm256_testz_si256(q, q) == 0
    }};
    (hit Z, $x:expr, $r:expr) => {
        bb8v!(nz Z, _mm512_and_si512($x, $r))
    };
    (hit Y, $x:expr, $r:expr) => {
        _mm256_testz_si256($x, $r) == 0
    };
}

#[cfg(target_arch = "x86_64")]
pub(super) use bb8v;

/// Wave BB-13 (`+bb13cpu`): zero-`kmov*` AVX-512F + AVX2 ZMM nonzero predicate.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx2")]
pub(super) unsafe fn zmm_nonzero_avx2(v: core::arch::x86_64::__m512i) -> bool {
    use core::arch::x86_64::{
        _mm256_or_si256, _mm256_testz_si256, _mm512_castsi512_si256, _mm512_extracti64x4_epi64,
    };
    unsafe { bb8v!(nz Z, v) }
}

#[cfg(target_arch = "x86_64")]
macro_rules! bb8_score {
    ($top:literal, $b0:ident, $b1:ident;
     $($v:ident $x:ident @ $off:literal),+) => {{
        let zero = z::zero();
        let (mut h1, mut h2, mut h3, mut total) = (zero, zero, zero, zero);

        $({
            let x = bb8v!(wide $v, $x);
            let (mut a, mut b, mut c) = (x, zero, zero);
            if $top >= 1 {
                let lo = bb8v!(and $v, $x, bb8v!(ld $v, $b0.as_ptr().add($off)));
                let lo = bb8v!(wide $v, lo);
                h1 = z::or(h1, lo);
                b = lo;
                if $top >= 2 {
                    let hi = bb8v!(and $v, $x, bb8v!(ld $v, $b1.as_ptr().add($off)));
                    let hi = bb8v!(wide $v, hi);
                    h2 = z::or(h2, hi);
                    if $top == 3 {
                        c = z::and(lo, hi);
                        h3 = z::or(h3, c);
                    }
                    a = z::xor(x, z::xor(lo, c));
                    b = z::xor(lo, hi);
                }
            }
            total = z::add(total, z::weight(a, b, c, $top));
        })+

        let level = if $top == 3 && bb8v!(nz Z, h3) {
            3
        } else if $top >= 2 && bb8v!(nz Z, h2) {
            2
        } else if $top >= 1 && bb8v!(nz Z, h1) {
            1
        } else {
            0
        };
        (level, z::sum(total))
    }};
}

/// Wave BB-8 (`+bbvec`) fused with Wave PP-3 `sharpen_allowed` (`nnull <= 64`):
/// register-resident `W in {12, 24, 32, 40, 48}` Step-5 sharpening with zero `tw` stack spill,
/// zero `kmov*`, `(0, 1)` global-minimum fast path, and exact null-level bitmask skip (`0` reject loads!).
#[cfg(target_arch = "x86_64")]
macro_rules! bb8_sharpen {
    ($w:ident, $c:ident, $args:expr;
     $($v:ident $cur:ident $x:ident @ $off:literal),+) => {{
        let Cuts { b0, b1, b2, cut, null, ncut, nnull, order } = $args;
        if ncut == 0 {
            return Some(0);
        }

        let (b0, b1, b2) = (&b0[..$w], &b1[..$w], &b2[..$w]);
        let mut used = 0;
        if nnull == 0 {
            for ci in 0..ncut {
                let row = &cut[ci * $w..(ci + 1) * $w];
                emit(header(row, b0, b1, b2, None), ci, order, &mut used)?;
            }
            return Some(used);
        }

        let allowed = sharpen_allowed(null, b0, b1, $w, nnull);
        let mut heads = [Header::default(); $c];
        for ci in 0..ncut {
            let dst = &mut cut[ci * $w..(ci + 1) * $w];
            $(let mut $cur = bb8v!(ld $v, dst.as_ptr().add($off));)+
            let mut key = bb8_score!(3, b0, b1; $($v $cur @ $off),+);
            let mut dirty = false;

            let mut todo = allowed[usize::from(key.0)];
            while todo != 0 {
                let zi = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                let n = &null[zi * $w..(zi + 1) * $w];
                $(let $x = bb8v!(xor $v, $cur, bb8v!(ld $v, n.as_ptr().add($off)));)+

                if key == (0, 1) {
                    if !(false $(|| bb8v!(nz $v, $x))+) {
                        return None;
                    }
                    continue;
                }

                let trial = match key.0 {
                    0 => bb8_score!(0, b0, b1; $($v $x @ $off),+),
                    1 => bb8_score!(1, b0, b1; $($v $x @ $off),+),
                    2 => bb8_score!(2, b0, b1; $($v $x @ $off),+),
                    _ => bb8_score!(3, b0, b1; $($v $x @ $off),+),
                };
                if trial.1 == 0 {
                    return None;
                }
                if trial < key {
                    $($cur = $x;)+
                    key = trial;
                    todo &= allowed[usize::from(key.0)];
                    dirty = true;
                }
            }

            let mut pop = z::zero();
            let mut blocked = false;
            $({
                pop = z::add(pop, _mm512_popcnt_epi64(bb8v!(wide $v, $cur)));
                blocked |= bb8v!(hit $v, $cur, bb8v!(ld $v, b2.as_ptr().add($off)));
            })+
            heads[ci] = Header { level: key.0, pop: z::sum(pop), blocked };
            if dirty {
                $(bb8v!(st $v, dst.as_mut_ptr().add($off), $cur);)+
            }
        }

        for ci in 0..ncut {
            emit(heads[ci], ci, order, &mut used)?;
        }
        Some(used)
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
pub(super) unsafe fn step5_sharpen_cuts_avx512_bb8<const W: usize, const C: usize>(
    a: Cuts<'_, C>,
) -> Option<usize> {
    use std::arch::x86_64::*;
    unsafe {
        if a.nnull > 64 {
            return step5_sharpen_cuts_avx512::<W, C>(a);
        }
        match W {
            12 => bb8_sharpen!(W, C, a; Y c1 x1 @ 8, Z c0 x0 @ 0),
            24 => bb8_sharpen!(W, C, a; Z c0 x0 @ 0, Z c1 x1 @ 8, Z c2 x2 @ 16),
            32 => bb8_sharpen!(W, C, a; Z c0 x0 @ 0, Z c1 x1 @ 8, Z c2 x2 @ 16,
                                         Z c3 x3 @ 24),
            40 => bb8_sharpen!(W, C, a; Z c0 x0 @ 0, Z c1 x1 @ 8, Z c2 x2 @ 16,
                                         Z c3 x3 @ 24, Z c4 x4 @ 32),
            48 => bb8_sharpen!(W, C, a; Z c0 x0 @ 0, Z c1 x1 @ 8, Z c2 x2 @ 16,
                                         Z c3 x3 @ 24, Z c4 x4 @ 32, Z c5 x5 @ 40),
            _ => step5_sharpen_cuts_avx512::<W, C>(a),
        }
    }
}

/// Wave BB-13 (`+bb13cpu`): hoisted `(b0, b1)` plane score macro (`0.000%` drift vs `bb8_score!`).
#[cfg(target_arch = "x86_64")]
macro_rules! bb13_score {
    ($top:literal; $($v:ident $x:ident $planes:ident),+) => {{
        let zero = z::zero();
        let (mut h1, mut h2, mut h3, mut total) = (zero, zero, zero, zero);

        $({
            let x = bb8v!(wide $v, $x);
            let (mut a, mut b, mut c) = (x, zero, zero);
            if $top >= 1 {
                let lo = bb8v!(and $v, $x, $planes.0);
                let lo = bb8v!(wide $v, lo);
                h1 = z::or(h1, lo);
                b = lo;
                if $top >= 2 {
                    let hi = bb8v!(and $v, $x, $planes.1);
                    let hi = bb8v!(wide $v, hi);
                    h2 = z::or(h2, hi);
                    if $top == 3 {
                        c = z::and(lo, hi);
                        h3 = z::or(h3, c);
                    }
                    a = z::xor(x, z::xor(lo, c));
                    b = z::xor(lo, hi);
                }
            }
            total = z::add(total, z::weight(a, b, c, $top));
        })+

        let level = if $top == 3 && bb8v!(nz Z, h3) {
            3
        } else if $top >= 2 && bb8v!(nz Z, h2) {
            2
        } else if $top >= 1 && bb8v!(nz Z, h1) {
            1
        } else {
            0
        };
        (level, z::sum(total))
    }};
}

/// Wave BB-13 (`+bb13cpu`): hoisted-plane + zero-`memset` `[MaybeUninit<Header>; C]` Step-5 sharpener
/// (`W in {8, 12, 16, 24, 32, 40, 48}`, `0` `kmov*`, `0.000%` drift vs scalar/AVX-512/BB-8!).
#[cfg(target_arch = "x86_64")]
macro_rules! bb13_sharpen {
    ($w:ident, $c:ident, $args:expr;
     $($v:ident $cur:ident $x:ident $planes:ident @ $off:literal),+) => {{
        let Cuts { b0, b1, b2, cut, null, ncut, nnull, order } = $args;
        if ncut == 0 {
            return Some(0);
        }

        let (b0, b1, b2) = (&b0[..$w], &b1[..$w], &b2[..$w]);
        let mut used = 0;
        if nnull == 0 {
            for ci in 0..ncut {
                let row = &cut[ci * $w..(ci + 1) * $w];
                emit(header(row, b0, b1, b2, None), ci, order, &mut used)?;
            }
            return Some(used);
        }

        let allowed = sharpen_allowed(null, b0, b1, $w, nnull);
        $(
            let $planes = (
                bb8v!(ld $v, b0.as_ptr().add($off)),
                bb8v!(ld $v, b1.as_ptr().add($off)),
            );
        )+
        let mut heads = [const { core::mem::MaybeUninit::<Header>::uninit() }; $c];
        for ci in 0..ncut {
            let dst = &mut cut[ci * $w..(ci + 1) * $w];
            $(let mut $cur = bb8v!(ld $v, dst.as_ptr().add($off));)+
            let mut key = bb13_score!(3; $($v $cur $planes),+);
            let mut dirty = false;

            let mut todo = allowed[usize::from(key.0)];
            while todo != 0 {
                let zi = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                let n = &null[zi * $w..(zi + 1) * $w];
                $(let $x = bb8v!(xor $v, $cur, bb8v!(ld $v, n.as_ptr().add($off)));)+

                if key == (0, 1) {
                    if !(false $(|| bb8v!(nz $v, $x))+) {
                        return None;
                    }
                    continue;
                }

                let trial = match key.0 {
                    0 => bb13_score!(0; $($v $x $planes),+),
                    1 => bb13_score!(1; $($v $x $planes),+),
                    2 => bb13_score!(2; $($v $x $planes),+),
                    _ => bb13_score!(3; $($v $x $planes),+),
                };
                if trial.1 == 0 {
                    return None;
                }
                if trial < key {
                    $($cur = $x;)+
                    key = trial;
                    todo &= allowed[usize::from(key.0)];
                    dirty = true;
                }
            }

            let mut pop = z::zero();
            let mut blocked = false;
            $({
                pop = z::add(pop, _mm512_popcnt_epi64(bb8v!(wide $v, $cur)));
                blocked |= bb8v!(hit $v, $cur, bb8v!(ld $v, b2.as_ptr().add($off)));
            })+
            heads[ci].write(Header { level: key.0, pop: z::sum(pop), blocked });
            if dirty {
                $(bb8v!(st $v, dst.as_mut_ptr().add($off), $cur);)+
            }
        }

        for ci in 0..ncut {
            // Reaching this loop means every entry in `0..ncut` was written above.
            let head = unsafe { heads[ci].assume_init_read() };
            emit(head, ci, order, &mut used)?;
        }
        Some(used)
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
pub(super) unsafe fn step5_sharpen_cuts_avx512_bb13<const W: usize, const C: usize>(
    a: Cuts<'_, C>,
) -> Option<usize> {
    use core::arch::x86_64::*;
    unsafe {
        if a.nnull > 64 {
            return step5_sharpen_cuts_avx512::<W, C>(a);
        }
        match W {
            8 => bb13_sharpen!(W, C, a; Z c0 x0 p0 @ 0),
            12 => bb13_sharpen!(W, C, a; Y c1 x1 p1 @ 8, Z c0 x0 p0 @ 0),
            16 => bb13_sharpen!(W, C, a; Z c0 x0 p0 @ 0, Z c1 x1 p1 @ 8),
            24 => bb13_sharpen!(W, C, a; Z c0 x0 p0 @ 0, Z c1 x1 p1 @ 8, Z c2 x2 p2 @ 16),
            32 => bb13_sharpen!(W, C, a; Z c0 x0 p0 @ 0, Z c1 x1 p1 @ 8, Z c2 x2 p2 @ 16,
                                          Z c3 x3 p3 @ 24),
            40 => bb13_sharpen!(W, C, a; Z c0 x0 p0 @ 0, Z c1 x1 p1 @ 8, Z c2 x2 p2 @ 16,
                                          Z c3 x3 p3 @ 24, Z c4 x4 p4 @ 32),
            48 => bb13_sharpen!(W, C, a; Z c0 x0 p0 @ 0, Z c1 x1 p1 @ 8, Z c2 x2 p2 @ 16,
                                          Z c3 x3 p3 @ 24, Z c4 x4 p4 @ 32, Z c5 x5 p5 @ 40),
            _ => step5_sharpen_cuts_avx512::<W, C>(a),
        }
    }
}

/// Wave 31b `W31b-K2` (`+w31step25`): Register-resident YMM Step-5 sharpener with
/// `sharpen_allowed` bitmask filtering (`0.000%` node drift!).
/// - Parameterized on `$v` = `y` (pure AVX2 `v3`, `0/0/0/0` forbidden ISA!) or `yv4` (`v4` YMM-EVEX).
/// - For `W <= 16`: keeps `cur` in `1..=4` YMM registers (ZERO stack `tw` roundtrips!) + fused single-pass XOR+score.
/// - For `W > 16`: skips all `L(Z_zi) > key.0` null rows via `sharpen_allowed` + single-pass fused XOR+score.
#[cfg(target_arch = "x86_64")]
macro_rules! sharpen_ymm_w31b {
    ($w:ident, $c:ident, $args:expr, $v:ident, $mk_planes:ident) => {{
        use std::arch::x86_64::__m256i;
        let Cuts {
            b0,
            b1,
            b2,
            cut,
            null,
            ncut,
            nnull,
            order,
        } = $args;
        let mut used = 0usize;
        if ncut == 0 {
            return Some(0);
        }
        let (b0, b1, b2) = (&b0[..$w], &b1[..$w], &b2[..$w]);
        if nnull == 0 {
            for ci in 0..ncut {
                let row = &cut[ci * $w..(ci + 1) * $w];
                emit(header(row, b0, b1, b2, None), ci, order, &mut used)?;
            }
            return Some(used);
        }
        if nnull > 64 || $w % 4 != 0 {
            return sharpen!($w, $c, Cuts { b0, b1, b2, cut, null, ncut, nnull, order }, $v, $v);
        }

        let p = Planes::<$w>::$mk_planes(b0, b1);
        let allowed = sharpen_allowed(null, b0, b1, $w, nnull);
        let mut heads = [Header::default(); $c];
        let zero = $v::zero();

        if $w <= 16 {
            let chunks = $w / 4;
            macro_rules! score_reg {
                ($arr:ident, $top:expr) => {{
                    let top: u8 = $top;
                    let (mut h1, mut h2, mut h3, mut tot) = (zero, zero, zero, zero);
                    for k in 0..chunks {
                        let i = k * 4;
                        let x = $arr[k];
                        let (mut a, mut b, mut c) = (x, zero, zero);
                        if top >= 1 {
                            let o = $v::and(x, $v::load(&p.one[i..]));
                            h1 = $v::or(h1, o);
                            b = o;
                            if top >= 2 {
                                let t = $v::and(x, $v::load(&p.two[i..]));
                                h2 = $v::or(h2, t);
                                a = $v::xor(x, o);
                                b = $v::or(o, t);
                                if top == 3 {
                                    c = $v::and(x, $v::load(&p.three[i..]));
                                    h3 = $v::or(h3, c);
                                }
                            }
                        }
                        tot = $v::add(tot, $v::weight(a, b, c, top));
                    }
                    let lv = if top == 3 && $v::nz(h3) {
                        3u8
                    } else if top >= 2 && $v::nz(h2) {
                        2
                    } else if top >= 1 && $v::nz(h1) {
                        1
                    } else {
                        0
                    };
                    (lv, $v::sum(tot))
                }};
            }

            for ci in 0..ncut {
                let dst = &mut cut[ci * $w..(ci + 1) * $w];
                let mut cur: [__m256i; 4] = [zero; 4];
                for k in 0..chunks {
                    cur[k] = $v::load(&dst[k * 4..]);
                }
                let mut key = score_reg!(cur, 3);
                let mut dirty = false;

                let mut todo = allowed[usize::from(key.0)];
                while todo != 0 {
                    let zi = todo.trailing_zeros() as usize;
                    todo &= todo - 1;
                    let n = &null[zi * $w..(zi + 1) * $w];
                    let mut xv: [__m256i; 4] = [zero; 4];
                    let mut any = zero;
                    for k in 0..chunks {
                        let x = $v::xor(cur[k], $v::load(&n[k * 4..]));
                        xv[k] = x;
                        any = $v::or(any, x);
                    }
                    if !$v::nz(any) {
                        return None;
                    }
                    let trial = match key.0 {
                        0 => score_reg!(xv, 0),
                        1 => score_reg!(xv, 1),
                        2 => score_reg!(xv, 2),
                        _ => score_reg!(xv, 3),
                    };
                    if trial < key {
                        cur = xv;
                        key = trial;
                        todo &= allowed[usize::from(key.0)];
                        dirty = true;
                    }
                }
                let mut pop_v = zero;
                let mut blk_v = zero;
                for k in 0..chunks {
                    pop_v = $v::add(pop_v, $v::weight(cur[k], zero, zero, 0));
                    blk_v = $v::or(blk_v, $v::and(cur[k], $v::load(&b2[k * 4..])));
                }
                heads[ci] = Header {
                    level: key.0,
                    pop: $v::sum(pop_v),
                    blocked: $v::nz(blk_v),
                };
                if dirty {
                    for k in 0..chunks {
                        $v::store(&mut dst[k * 4..], cur[k]);
                    }
                }
            }
        } else {
            for ci in 0..ncut {
                let dst = &mut cut[ci * $w..(ci + 1) * $w];
                let mut cur = [0u64; $w];
                let mut tw = [0u64; $w];
                cur.copy_from_slice(dst);
                let mut key = rank_score!($v, &cur, &p, 3);
                let mut dirty = false;

                let mut todo = allowed[usize::from(key.0)];
                while todo != 0 {
                    let zi = todo.trailing_zeros() as usize;
                    todo &= todo - 1;
                    let n = &null[zi * $w..(zi + 1) * $w];
                    let top = key.0;
                    let (mut any, mut h1, mut h2, mut h3, mut tot) =
                        (zero, zero, zero, zero, zero);
                    for i in (0..$w).step_by(4) {
                        let x = $v::xor($v::load(&cur[i..]), $v::load(&n[i..]));
                        $v::store(&mut tw[i..], x);
                        any = $v::or(any, x);
                        let (mut a, mut b, mut c) = (x, zero, zero);
                        if top >= 1 {
                            let o = $v::and(x, $v::load(&p.one[i..]));
                            h1 = $v::or(h1, o);
                            b = o;
                            if top >= 2 {
                                let t = $v::and(x, $v::load(&p.two[i..]));
                                h2 = $v::or(h2, t);
                                a = $v::xor(x, o);
                                b = $v::or(o, t);
                                if top == 3 {
                                    c = $v::and(x, $v::load(&p.three[i..]));
                                    h3 = $v::or(h3, c);
                                }
                            }
                        }
                        tot = $v::add(tot, $v::weight(a, b, c, top));
                    }
                    if !$v::nz(any) {
                        return None;
                    }
                    let lv = if top == 3 && $v::nz(h3) {
                        3u8
                    } else if top >= 2 && $v::nz(h2) {
                        2
                    } else if top >= 1 && $v::nz(h1) {
                        1
                    } else {
                        0
                    };
                    let trial = (lv, $v::sum(tot));
                    if trial < key {
                        cur.copy_from_slice(&tw);
                        key = trial;
                        todo &= allowed[usize::from(key.0)];
                        dirty = true;
                    }
                }
                heads[ci] = header(&cur, b0, b1, b2, Some(key.0));
                if dirty {
                    dst.copy_from_slice(&cur);
                }
            }
        }

        for ci in 0..ncut {
            emit(heads[ci], ci, order, &mut used)?;
        }
        Some(used)
    }};
}

/// Wave 31b `W31b-K2` (`+w31step25`): Pure-AVX2 (`0/0/0/0` forbidden ISA on `v3`!)
/// register-resident Step-5 sharpener with `sharpen_allowed` bitmask filtering.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(super) unsafe fn step5_sharpen_cuts_avx2_w31b<const W: usize, const C: usize>(
    a: Cuts<'_, C>,
) -> Option<usize> {
    sharpen_ymm_w31b!(W, C, a, y, new)
}

/// Wave 31 `W31-K1` + `W31b-K2`: Native `x86_64-v4` Step-5 sharpener:
/// - `W <= 8`: register-resident 256-bit YMM-EVEX `_mm256_popcnt_epi64` + `_mm256_test_epi64_mask`
///   + `sharpen_allowed` (zero ZMM downclocking, zero stack `tw` roundtrips!).
/// - `W >= 12`: hoisted-plane `step5_sharpen_cuts_avx512_bb13`.
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
pub(super) unsafe fn step5_sharpen_cuts_v4<const W: usize, const C: usize>(
    a: Cuts<'_, C>,
) -> Option<usize> {
    if W == 4 || W == 8 {
        sharpen_ymm_w31b!(W, C, a, yv4, new)
    } else {
        step5_sharpen_cuts_avx512_bb13::<W, C>(a)
    }
}

/// Wave 33 `W33-K2` + CODE-W1-2: Width-adaptive Step-5 sharpener obeying the Ice Lake L0 Law:
/// - `W <= 16` (`4, 8, 12, 16` = 13/15 Stage-3 codes): 100% EVEX-256 `yv4` (`ZERO __m512i` -> L0 full turbo!).
/// - `W > 16` (`24, 48` = `pk_b3_1270` & `bb_2880_w6`): full 512-bit ZMM `VPOPCNTDQ`!
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
pub(super) unsafe fn step5_sharpen_cuts_w33_v4<const W: usize, const C: usize>(
    a: Cuts<'_, C>,
) -> Option<usize> {
    debug_assert!(W % 4 == 0);
    if W <= 16 && W % 4 == 0 {
        sharpen_ymm_w31b!(W, C, a, yv4, new_w33)
    } else {
        step5_sharpen_cuts_avx512_bb13::<W, C>(a)
    }
}

macro_rules! any_body {
    ($v:ident, $a:ident, $b:ident) => {{
        for i in (0..$a.len()).step_by($v::L) {
            if $v::intersects($v::load(&$a[i..]), $v::load(&$b[i..])) {
                return true;
            }
        }
        false
    }};
}

macro_rules! col_body {
    ($v:ident, $a:ident, $b:ident) => {{
        let mut site = -1i32;
        for i in (0..$a.len()).step_by($v::L) {
            let m = $v::mask($v::load(&$a[i..]), $v::load(&$b[i..]));
            if m == 0 {
                continue;
            }
            if site >= 0 || m & (m - 1) != 0 {
                return -2;
            }

            let w = i + m.trailing_zeros() as usize;
            let x = $a[w] & $b[w];
            if x & (x - 1) != 0 {
                return -2;
            }
            site = (64 * w + x.trailing_zeros() as usize) as i32;
        }
        site
    }};
}

macro_rules! over_body {
    ($v:ident, $a:ident, $b:ident, $cap:ident, $out:ident) => {{
        let cap = $cap.min(16);
        let mut len = 0;
        for i in (0..$a.len()).step_by($v::L) {
            let mut m = $v::mask($v::load(&$a[i..]), $v::load(&$b[i..]));
            while m != 0 {
                let w = i + m.trailing_zeros() as usize;
                m &= m - 1;
                let mut x = $a[w] & $b[w];
                while x != 0 {
                    if len == cap {
                        return None;
                    }
                    $out[len] = (64 * w + x.trailing_zeros() as usize) as u16;
                    len += 1;
                    x &= x - 1;
                }
            }
        }
        Some(len)
    }};
}

#[inline(always)]
pub(super) fn over_word<const W: usize>(
    a: &[u64; W],
    b: &[u64; W],
    cap: usize,
    out: &mut [u16; 16],
) -> Option<usize> {
    over_body!(word, a, b, cap, out)
}

macro_rules! dense_tier {
    ($features:literal, $v:ident, $any:ident, $col:ident, $over:ident) => {
        #[cfg(target_arch = "x86_64")]
        isa_items!($features;
            pub(super) unsafe fn $any<const W: usize>(a: &[u64; W], b: &[u64; W]) -> bool {
                unsafe { any_body!($v, a, b) }
            }

            pub(super) unsafe fn $col<const W: usize>(a: &[u64; W], b: &[u64; W]) -> i32 {
                unsafe { col_body!($v, a, b) }
            }

            pub(super) unsafe fn $over<const W: usize>(
                a: &[u64; W],
                b: &[u64; W],
                cap: usize,
                out: &mut [u16; 16],
            ) -> Option<usize> {
                unsafe { over_body!($v, a, b, cap, out) }
            }
        );
    };
}

dense_tier!("avx2,bmi1,bmi2,popcnt", y, any_y, col_y, over_y);
dense_tier!(
    "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt",
    z,
    any_z,
    col_z,
    over_z
);

#[cfg(test)]
pub(super) fn test_tiers() -> [bool; 5] {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected;
        let p = is_x86_feature_detected!("popcnt");
        let b = p && is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2");
        let y = b && is_x86_feature_detected!("avx2");
        let z = y
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vpopcntdq");
        [true, p, b, y, z]
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        [true, false, false, false, false]
    }
}

#[cfg(test)]
mod sharpen_zmm_le16_tests {
    use super::*;

    fn next_u64(s: &mut u64) -> u64 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        x
    }

    #[cfg(target_arch = "x86_64")]
    fn check_width<const W: usize>() {
        const C: usize = 12;
        if !test_tiers()[4] {
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (W as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        for trial in 0..48usize {
            let ncut = trial % (C + 1);
            let nnull = (trial * 7 + 3) % (C + 1);
            let mut b0 = [0u64; W];
            let mut b1 = [0u64; W];
            let mut b2 = [0u64; W];
            for w in 0..W {
                let m0 = next_u64(&mut seed);
                let m1 = next_u64(&mut seed);
                let m2 = next_u64(&mut seed) & next_u64(&mut seed);
                b2[w] = m2;
                b1[w] = m1 & !m2;
                b0[w] = m0 & !m2;
            }
            let mut cut_base = vec![0u64; ncut * W];
            let mut null = vec![0u64; nnull * W];
            for v in &mut cut_base {
                *v = next_u64(&mut seed) & next_u64(&mut seed);
            }
            for v in &mut null {
                *v = next_u64(&mut seed) & next_u64(&mut seed);
            }
            // Also inject exact zero-cancellation cases (`trial % 11 == 0`) to test `None` early exit!
            if trial % 11 == 0 && ncut > 0 && nnull > 0 {
                let ci = trial % ncut;
                let zi = (trial / 11) % nnull;
                null[zi * W..(zi + 1) * W].copy_from_slice(&cut_base[ci * W..(ci + 1) * W]);
            }
            let mut cut_sc = cut_base.clone();
            let mut cut_z = cut_base;
            let mut ord_sc = [(0u8, 0u32, 0usize); C];
            let mut ord_z = [(0u8, 0u32, 0usize); C];

            let res_sc = step5_sharpen_cuts_scalar::<W, C>(Cuts {
                b0: &b0,
                b1: &b1,
                b2: &b2,
                cut: &mut cut_sc,
                null: &null,
                ncut,
                nnull,
                order: &mut ord_sc,
            });
            let res_z = unsafe {
                step5_sharpen_cuts_avx512::<W, C>(Cuts {
                    b0: &b0,
                    b1: &b1,
                    b2: &b2,
                    cut: &mut cut_z,
                    null: &null,
                    ncut,
                    nnull,
                    order: &mut ord_z,
                })
            };
            assert_eq!(res_z, res_sc, "W={W} trial={trial} ncut={ncut} nnull={nnull}");
            if let Some(u) = res_sc {
                assert_eq!(cut_z, cut_sc, "cut mismatch W={W} trial={trial}");
                assert_eq!(&ord_z[..u], &ord_sc[..u], "order mismatch W={W} trial={trial}");
            }
        }
    }

    #[test]
    fn zmm_le16_matches_scalar_across_widths() {
        #[cfg(target_arch = "x86_64")]
        {
            check_width::<4>();
            check_width::<8>();
            check_width::<12>();
            check_width::<16>();
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod bb8_sharpen_tests {
    use super::*;

    fn run<const W: usize, const C: usize>(
        tier: usize,
        b0: &[u64],
        b1: &[u64],
        b2: &[u64],
        original: &[u64],
        null: &[u64],
    ) -> (Option<usize>, Vec<u64>, [CutKey; C]) {
        let mut cut = original.to_vec();
        cut.extend_from_slice(&[0x5a5a_5a5a_5a5a_5a5a; 8]);
        let mut order = [(0xff, u32::MAX, usize::MAX); C];
        let a = Cuts {
            b0,
            b1,
            b2,
            cut: &mut cut,
            null,
            ncut: original.len() / W,
            nnull: null.len() / W,
            order: &mut order,
        };
        let result = unsafe {
            match tier {
                0 => step5_sharpen_cuts_scalar::<W, C>(a),
                1 => step5_sharpen_cuts_popcnt::<W, C>(a),
                2 => step5_sharpen_cuts_bmi2::<W, C>(a),
                3 => step5_sharpen_cuts_avx2::<W, C, false>(a),
                4 => step5_sharpen_cuts_avx2::<W, C, true>(a),
                5 => step5_sharpen_cuts_avx512::<W, C>(a),
                6 => step5_sharpen_cuts_avx512_bb8::<W, C>(a),
                7 => step5_sharpen_cuts_avx512_bb13::<W, C>(a),
                _ => unreachable!(),
            }
        };
        (result, cut, order)
    }

    fn supported_tiers() -> Vec<usize> {
        let mut tiers = vec![0];
        let has_pop = std::is_x86_feature_detected!("popcnt");
        let has_bmi = has_pop
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2");
        let has_avx2 = has_bmi && std::is_x86_feature_detected!("avx2");
        let has_avx512 = has_avx2
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vpopcntdq");
        if has_pop {
            tiers.push(1);
        }
        if has_bmi {
            tiers.push(2);
        }
        if has_avx2 {
            tiers.push(3);
            tiers.push(4);
        }
        if has_avx512 {
            tiers.push(5);
            tiers.push(6);
            tiers.push(7);
        }
        tiers
    }

    fn compare<const W: usize, const C: usize>(
        tiers: &[usize],
        b0: &[u64],
        b1: &[u64],
        b2: &[u64],
        cut: &[u64],
        null: &[u64],
    ) -> Option<usize> {
        let expected = run::<W, C>(0, b0, b1, b2, cut, null);
        for &tier in tiers {
            if tier == 0 {
                continue;
            }
            assert_eq!(
                run::<W, C>(tier, b0, b1, b2, cut, null),
                expected,
                "W={W} C={C} implementation={tier}"
            );
        }
        expected.0
    }

    fn next(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn cases<const W: usize, const C: usize>(tiers: &[usize]) {
        let zero = [0u64; W];
        assert_eq!(compare::<W, C>(tiers, &zero, &zero, &zero, &[], &[]), Some(0));

        // Reach the minimum in the last word, then encounter an equal null.
        let mut cut = [0u64; W];
        let mut null = vec![0u64; 2 * W];
        cut[0] = 4;
        cut[W - 1] = 1;
        null[0] = 4;
        null[2 * W - 1] = 1;
        assert_eq!(compare::<W, C>(tiers, &zero, &zero, &zero, &cut, &null), None);

        // Start at the minimum. The first null produces a tied singleton.
        cut[0] = 0;
        null.fill(0);
        null[0] = 2;
        null[W - 1] = 1;
        null[2 * W - 1] = 1;
        assert_eq!(compare::<W, C>(tiers, &zero, &zero, &zero, &cut, &null), None);

        // The no-null path writes an order prefix before the second cut fails.
        let mut two = vec![0u64; 2 * W];
        two[W - 1] = 1;
        assert_eq!(compare::<W, C>(tiers, &zero, &zero, &zero, &two, &[]), None);

        // The first cut commits an improvement. The second fails before order emission.
        two.fill(0);
        two[0] = 7;
        two[W] = 2;
        let mut one_null = [0u64; W];
        one_null[0] = 2;
        assert_eq!(compare::<W, C>(tiers, &zero, &zero, &zero, &two, &one_null), None);

        // BB-13 `(0, 1) -> None` regression case: first cut starts at `(0, 2)` and improves to
        // `(0, 1)`, second cut hits `(0, 1) ^ null == 0 -> None` (`order` must stay untouched!).
        let mut reg_cuts = vec![0u64; 2 * W];
        let mut reg_nulls = vec![0u64; 2 * W];
        reg_cuts[0] = 0b11;
        reg_cuts[W] = 0b01;
        reg_nulls[0] = 0b100;
        reg_nulls[W] = 0b001;
        assert_eq!(compare::<W, C>(tiers, &zero, &zero, &zero, &reg_cuts, &reg_nulls), None);

        let mut seed = 0x12e3_4a50_782b_96df;
        for mode in 0..16 {
            let mut b0 = [0u64; W];
            let mut b1 = [0u64; W];
            let mut b2 = [0u64; W];
            for w in 0..W {
                b0[w] = if mode & 1 != 0 { next(&mut seed) } else { 0 };
                b1[w] = if mode & 2 != 0 { next(&mut seed) } else { 0 };
                b2[w] = if mode & 4 != 0 { next(&mut seed) } else { 0 };
            }
            let mut cuts = vec![0u64; C * W];
            let mut ns = vec![0u64; 12 * W];
            for x in &mut cuts {
                *x = next(&mut seed);
            }
            for x in &mut ns {
                *x = next(&mut seed);
            }
            if mode & 8 != 0 {
                for w in 0..W {
                    ns[w] = cuts[w];
                }
                ns[W - 1] ^= 1;
            }
            compare::<W, C>(tiers, &b0, &b1, &b2, &cuts, &ns);
        }
    }

    #[test]
    fn all_tiers_bb8_sharpen() {
        let tiers = supported_tiers();
        cases::<8, 12>(&tiers);
        cases::<8, 24>(&tiers);
        cases::<12, 12>(&tiers);
        cases::<12, 24>(&tiers);
        cases::<16, 12>(&tiers);
        cases::<16, 24>(&tiers);
        cases::<24, 12>(&tiers);
        cases::<24, 24>(&tiers);
        cases::<32, 12>(&tiers);
        cases::<32, 24>(&tiers);
        cases::<40, 12>(&tiers);
        cases::<40, 24>(&tiers);
        cases::<48, 12>(&tiers);
        cases::<48, 24>(&tiers);
    }

    #[test]
    fn zmm_nonzero_checks_every_bit() {
        if !(std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2")) {
            return;
        }
        #[target_feature(enable = "avx512f,avx2")]
        unsafe fn check_all() {
            use core::arch::x86_64::_mm512_loadu_si512;
            let zero = [0u64; 8];
            assert!(!unsafe { zmm_nonzero_avx2(_mm512_loadu_si512(zero.as_ptr().cast())) });
            for lane in 0..8 {
                for bit in [0u32, 1, 31, 32, 62, 63] {
                    let mut words = [0u64; 8];
                    words[lane] = 1u64 << bit;
                    assert!(
                        unsafe { zmm_nonzero_avx2(_mm512_loadu_si512(words.as_ptr().cast())) },
                        "lane={lane} bit={bit}"
                    );
                }
            }
        }
        unsafe { check_all() };
    }

    #[test]
    fn step5_w31b_avx2_and_v4_exact_parity() {
        fn check_w<const W: usize>() {
            const C: usize = 24;
            let has_avx2 = test_tiers()[3];
            let mut seed = 0x5733_3162_5354_4550u64 ^ (W as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            for trial in 0..50usize {
                let ncut = trial % (C + 1);
                let nnull = match trial {
                    48 => 64,
                    49 => 65,
                    _ => (trial * 11 + 5) % 40,
                };
                let mut b0 = [0u64; W];
                let mut b1 = [0u64; W];
                let mut b2 = [0u64; W];
                for w in 0..W {
                    let m0 = next();
                    let m1 = next();
                    let m2 = next() & next();
                    b2[w] = m2;
                    b1[w] = m1 & !m2;
                    b0[w] = m0 & !m2;
                }
                let mut cut_base = vec![0u64; ncut * W];
                let mut null = vec![0u64; nnull * W];
                for v in &mut cut_base {
                    *v = next() & next();
                }
                for v in &mut null {
                    *v = next() & next();
                }
                if trial % 9 == 0 && ncut > 0 && nnull > 0 {
                    let ci = trial % ncut;
                    let zi = (trial / 9) % nnull;
                    null[zi * W..(zi + 1) * W].copy_from_slice(&cut_base[ci * W..(ci + 1) * W]);
                }
                let mut cut_sc = cut_base.clone();
                let mut ord_sc = [(0u8, 0u32, 0usize); C];
                let res_sc = step5_sharpen_cuts_scalar::<W, C>(Cuts {
                    b0: &b0,
                    b1: &b1,
                    b2: &b2,
                    cut: &mut cut_sc,
                    null: &null,
                    ncut,
                    nnull,
                    order: &mut ord_sc,
                });
                if has_avx2 {
                    let mut cut_y = cut_base.clone();
                    let mut ord_y = [(0u8, 0u32, 0usize); C];
                    let res_y = unsafe {
                        step5_sharpen_cuts_avx2_w31b::<W, C>(Cuts {
                            b0: &b0,
                            b1: &b1,
                            b2: &b2,
                            cut: &mut cut_y,
                            null: &null,
                            ncut,
                            nnull,
                            order: &mut ord_y,
                        })
                    };
                    assert_eq!(res_y, res_sc, "avx2_w31b W={W} trial={trial}");
                    if let Some(u) = res_sc {
                        assert_eq!(cut_y, cut_sc, "avx2_w31b cut W={W} trial={trial}");
                        assert_eq!(&ord_y[..u], &ord_sc[..u], "avx2_w31b ord W={W} trial={trial}");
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
                {
                    let mut cut_v4 = cut_base;
                    let mut ord_v4 = [(0u8, 0u32, 0usize); C];
                    let res_v4 = unsafe {
                        step5_sharpen_cuts_v4::<W, C>(Cuts {
                            b0: &b0,
                            b1: &b1,
                            b2: &b2,
                            cut: &mut cut_v4,
                            null: &null,
                            ncut,
                            nnull,
                            order: &mut ord_v4,
                        })
                    };
                    assert_eq!(res_v4, res_sc, "v4 W={W} trial={trial}");
                    if let Some(u) = res_sc {
                        assert_eq!(cut_v4, cut_sc, "v4 cut W={W} trial={trial}");
                        assert_eq!(&ord_v4[..u], &ord_sc[..u], "v4 ord W={W} trial={trial}");
                    }
                }
            }
        }
        check_w::<4>();
        check_w::<8>();
        check_w::<12>();
        check_w::<16>();
        check_w::<24>();
    }
}
