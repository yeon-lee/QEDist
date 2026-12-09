use crate::csr::CsrCode;
use crate::state::SearchState;
use std::convert::TryFrom;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

pub const WARM_SLOTS: usize = 64;
pub const MAX_CHILD_SIMPLEX_G2: i64 = 28;
pub const MAX_VARS: usize = 1024;
pub const MAX_ROWS: usize = 2048;
pub const MAX_PIVOTS_COLD: usize = 600;
pub const MAX_PIVOTS_CHILD: usize = 80;
pub const Q_CERT: i64 = 1 << 20;

const REFACTOR: usize = 48;
const NO: u16 = u16::MAX;
const NO_NEG: u8 = u8::MAX;
const ODD_BIT: u16 = 1 << 10;
const FEAS: f64 = 1.0e-8;
const DUAL: f64 = 1.0e-7;
const PIVOT: f64 = 1.0e-11;
const FP_SIGN: u64 = 1_u64 << 63;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum W29Pp1Outcome {
    Continue,
    Blocked,
    Prune,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct W29ChildProbeResult {
    pub outcome: W29Pp1Outcome,
    pub pp1_g2: i64,
    /// Q20 continuous lower bound on residual weight. DEAD uses i64::MAX.
    pub lb_q20: i64,
}

const DEAD: W29ChildProbeResult = W29ChildProbeResult {
    outcome: W29Pp1Outcome::Prune,
    pp1_g2: -1,
    lb_q20: i64::MAX,
};

/// Quantizes a positive finite binary64 to Q20, rounding ties up and capping at 64.
#[inline]
pub fn quantize_q20(value: f64) -> i64 {
    let bits = value.to_bits();
    let exponent_field = ((bits >> 52) & 0x7ff) as i32;
    if bits >> 63 != 0 || exponent_field == 0x7ff {
        return 0;
    }
    let exponent = exponent_field - 1023;
    if exponent < -21 {
        return 0;
    }
    if exponent >= 6 {
        return 64 * Q_CERT;
    }
    let significand = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let shift = (32 - exponent) as u32;
    ((significand + (1_u64 << (shift - 1))) >> shift) as i64
}

#[inline(always)]
fn add(a: i64, b: i64) -> i64 {
    a.checked_add(b).expect("bounded PP1 integer addition")
}

#[inline(always)]
fn sub(a: i64, b: i64) -> i64 {
    a.checked_sub(b).expect("bounded PP1 integer subtraction")
}

#[derive(Clone, Copy, Debug)]
struct Budget {
    b: i64,
    effective: i64,
    wt_parity: i64,
    even: bool,
}

impl Budget {
    fn new(wt: usize, b: usize, even: bool) -> Self {
        let b = i64::try_from(b).expect("search budget fits i64");
        let wt_parity = (wt & 1) as i64;
        let effective = if even && (b & 1) != wt_parity { sub(b, 1) } else { b };
        Self { b, effective, wt_parity, even }
    }

    #[inline(always)]
    fn result(self, k: usize) -> W29ChildProbeResult {
        self.result_with_lb(k, i64::try_from(k).expect("PP1 dimension fits i64") * Q_CERT)
    }

    #[inline(always)]
    fn result_with_lb(self, k: usize, lb_q20: i64) -> W29ChildProbeResult {
        let mut k = i64::try_from(k).expect("PP1 dimension fits i64");
        if self.even && (k & 1) != self.wt_parity {
            k = add(k, 1);
        }
        let left = sub(self.b, k);
        if left < 0 {
            DEAD
        } else {
            W29ChildProbeResult {
                outcome: W29Pp1Outcome::Continue,
                pp1_g2: add(left, left),
                lb_q20,
            }
        }
    }
}

// Worker clones retain the source's high-water reservation.
#[derive(Debug)]
struct Buffer<T>(Vec<T>);

impl<T: Copy> Buffer<T> {
    fn new(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    #[inline]
    fn copy_from(&mut self, src: &[T]) {
        self.0.clear();
        self.0.extend_from_slice(src);
    }
}

impl<T: Copy> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        let mut out = Self::new(self.0.capacity());
        out.copy_from(&self.0);
        out
    }
}

impl<T> Deref for Buffer<T> {
    type Target = Vec<T>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for Buffer<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Clone, Debug)]
struct Stamps {
    gen: u32,
    values: Vec<u32>,
}

impl Stamps {
    fn new(n: usize) -> Self {
        Self { gen: 0, values: vec![0; n] }
    }

    #[inline(always)]
    fn next(&mut self) {
        if self.gen == u32::MAX {
            self.values.fill(0);
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    #[inline(always)]
    fn has(&self, i: usize) -> bool {
        self.values[i] == self.gen
    }

    #[inline(always)]
    fn insert(&mut self, i: usize) -> bool {
        let fresh = !self.has(i);
        self.values[i] = self.gen;
        fresh
    }
}

macro_rules! pp1_dispatch {
    ($isa:expr, $func:ident($($arg:expr),* $(,)?)) => {{
        #[cfg(target_arch = "x86_64")]
        {
            use crate::simd::IsaLevel;
            let isa = ($isa).min(crate::simd::detect_isa_level());
            // Each accelerated arm requires a subset of the detected features.
            match isa {
                IsaLevel::Scalar => tier_scalar::$func($($arg),*),
                IsaLevel::Popcnt => unsafe { tier_popcnt::$func($($arg),*) },
                IsaLevel::PopcntBmi2 => unsafe { tier_bmi2::$func($($arg),*) },
                IsaLevel::Avx2 | IsaLevel::Avx512Vpopcntdq => unsafe {
                    tier_avx2::$func($($arg),*)
                },
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            tier_scalar::$func($($arg),*)
        }
    }};
}

trait View {
    fn n(&self) -> usize;
    fn m(&self) -> usize;
    fn words(&self) -> usize;
    fn nonempty_words(&self) -> Option<u64>;
    fn syndrome_word(&self, i: usize) -> u64;
    fn odd(&self, r: usize) -> bool;
    fn avail(&self, r: usize) -> u64;
    fn width(&self, r: usize) -> usize;
    fn site(&self, r: usize, bit: usize) -> usize;
    fn degree(&self, q: usize) -> usize;
    fn incident(&self, q: usize, j: usize) -> usize;
    fn free(&self, q: usize) -> bool;
    fn selected_len(&self) -> usize;
    fn selected(&self, i: usize) -> usize;

    fn pp1_free_word(&self, w: usize) -> u64 {
        let lo = w * 64;
        let mut bits = 0;
        for q in lo..self.n().min(lo + 64) {
            bits |= (self.free(q) as u64) << (q - lo);
        }
        bits
    }

    fn pp1_free_count(&self) -> usize {
        (0..self.n().div_ceil(64))
            .map(|w| self.pp1_free_word(w).count_ones() as usize)
            .sum()
    }
}

struct Live<'a> {
    code: &'a CsrCode,
    state: &'a SearchState,
}

impl View for Live<'_> {
    #[inline(always)]
    fn n(&self) -> usize { self.code.n }
    #[inline(always)]
    fn m(&self) -> usize { self.code.m }
    #[inline(always)]
    fn words(&self) -> usize { self.code.m_words }

    #[inline(always)]
    fn nonempty_words(&self) -> Option<u64> {
        (self.code.m_words <= 64).then_some(self.state.syn_nonempty as u64)
    }

    #[inline(always)]
    fn syndrome_word(&self, i: usize) -> u64 { self.state.syndrome[i] }
    #[inline(always)]
    fn odd(&self, r: usize) -> bool { self.state.unsatisfied(r) }
    #[inline(always)]
    fn avail(&self, r: usize) -> u64 { self.state.avail_word(self.code, r) }

    #[inline(always)]
    fn width(&self, r: usize) -> usize {
        if self.code.has_u16_hr { self.code.hr_u16(r).len() } else { self.code.hr(r).len() }
    }

    #[inline(always)]
    fn site(&self, r: usize, bit: usize) -> usize {
        if self.code.has_u16_hr {
            self.code.hr_u16(r)[bit] as usize
        } else {
            self.code.hr(r)[bit] as usize
        }
    }

    #[inline(always)]
    fn degree(&self, q: usize) -> usize { self.code.vc_packed(q).len() }

    #[inline(always)]
    fn incident(&self, q: usize, j: usize) -> usize {
        (self.code.vc_packed(q)[j] >> 6) as usize
    }

    #[inline(always)]
    fn free(&self, q: usize) -> bool {
        self.state.free_mask[q >> 6] & (1u64 << (q & 63)) != 0
    }

    #[inline(always)]
    fn selected_len(&self) -> usize { self.state.selected_list.len() }
    #[inline(always)]
    fn selected(&self, i: usize) -> usize { self.state.selected_list[i] as usize }

    #[inline(always)]
    fn pp1_free_word(&self, w: usize) -> u64 {
        let width = self.n().saturating_sub(w * 64).min(64);
        if width == 0 { 0 } else { self.state.free_mask[w] & (u64::MAX >> (64 - width)) }
    }

    #[inline]
    fn pp1_free_count(&self) -> usize {
        pp1_dispatch!(self.state.isa_level, free_count(&self.state.free_mask, self.code.n))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Bound {
    Free,
    Zero,
    One,
    ForcedZero,
}

impl Bound {
    #[inline(always)]
    fn value(self, upper: bool) -> f64 {
        if self == Self::One || (upper && self == Self::Free) { 1.0 } else { 0.0 }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(test, derive(Default))]
struct Row {
    sites: [u16; 10],
    len: u8,
    neg_pos: u8,
    rhs: i8,
    check_id: u16,
}

impl Row {
    #[inline(always)]
    fn sign(&self, p: usize) -> f64 {
        if self.neg_pos as usize == p { -1.0 } else { 1.0 }
    }

    #[inline(always)]
    fn coefficient(&self, q: u16) -> f64 {
        for p in 0..self.len as usize {
            if self.sites[p] == q {
                return self.sign(p);
            }
        }
        0.0
    }

    #[inline(always)]
    fn dot(&self, x: &[f64]) -> f64 {
        let mut sum = 0.0;
        for p in 0..self.len as usize {
            let v = x[self.sites[p] as usize];
            if self.neg_pos as usize == p {
                sum -= v;
            } else {
                sum += v;
            }
        }
        sum
    }

    #[inline(always)]
    fn project(&self, cpos: &[u16], scale: f64, out: &mut [f64]) {
        out.fill(0.0);
        for p in 0..self.len as usize {
            let j = cpos[self.sites[p] as usize];
            if j != NO {
                out[j as usize] = scale * self.sign(p);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Check {
    id: u16,
    avail: u16,
    odd: bool,
}

impl Check {
    #[inline(always)]
    fn read<V: View>(v: &V, r: usize) -> Self {
        Self { id: r as u16, avail: v.avail(r) as u16, odd: v.odd(r) }
    }

    #[inline(always)]
    fn extends<V: View>(self, v: &V, ones: &Stamps, added: bool) -> bool {
        let r = self.id as usize;
        if v.avail(r) & !u64::from(self.avail) != 0 {
            return false;
        }
        let mut parity = self.odd;
        if added {
            for p in 0..v.width(r) {
                if ones.has(v.site(r, p)) {
                    if self.avail & (1u16 << p) == 0 {
                        return false;
                    }
                    parity = !parity;
                }
            }
        }
        parity == v.odd(r)
    }
}

#[derive(Clone, Copy, Debug)]
struct Family {
    row: Row,
    installed: u16,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    i: u16,
    a: f64,
}

#[inline(always)]
fn zero_sensitive(v: f64) -> bool {
    let bits = v.to_bits();
    bits == FP_SIGN || (bits & !FP_SIGN) > f64::INFINITY.to_bits()
}

#[inline(always)]
fn pivot_div(num: f64, pivot: f64) -> f64 {
    if num == 0.0 {
        f64::from_bits(num.to_bits() ^ (pivot.to_bits() & FP_SIGN))
    } else {
        num / pivot
    }
}

#[inline(always)]
fn dot(entries: &[Entry], x: &[f64]) -> f64 {
    let mut v = 0.0;
    for e in entries {
        v += e.a * x[e.i as usize];
    }
    v
}

#[inline(always)]
fn scatter_record(entries: &[Entry], x: &mut [f64], v: f64) -> bool {
    let mut sensitive = false;
    for e in entries {
        let dst = &mut x[e.i as usize];
        *dst -= e.a * v;
        sensitive |= zero_sensitive(*dst);
    }
    sensitive
}

#[inline(always)]
fn scatter(entries: &[Entry], x: &mut [f64], v: f64) {
    let _ = scatter_record(entries, x, v);
}

#[inline(always)]
fn solve_scatter(entries: &[Entry], x: &mut [f64], v: f64, repair: &mut bool) {
    if v == 0.0 {
        if *repair {
            let v_bits = v.to_bits();
            for e in entries {
                let dst = &mut x[e.i as usize];
                if !e.a.is_finite() || dst.is_nan() {
                    *dst -= e.a * v;
                } else if dst.to_bits() == FP_SIGN
                    && ((e.a.to_bits() ^ v_bits) & FP_SIGN) != 0
                {
                    *dst = 0.0;
                }
            }
        }
        return;
    }
    if *repair {
        scatter(entries, x, v);
    } else {
        *repair = scatter_record(entries, x, v);
    }
}

#[derive(Clone, Copy)]
struct IndexSet<const W: usize> {
    bits: [MaybeUninit<u64>; W],
    used: u64,
}

impl<const W: usize> IndexSet<W> {
    const fn empty() -> Self {
        assert!(W <= 64);
        Self { bits: [MaybeUninit::uninit(); W], used: 0 }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.used = 0;
    }

    #[inline(always)]
    fn word(&self, w: usize) -> u64 {
        let slot = &self.bits[w];
        if self.used & (1u64 << w) != 0 {
            // SAFETY: A set summary bit is published only after writing a
            // nonzero word. Copying an IndexSet preserves that implication.
            unsafe { slot.assume_init() }
        } else {
            0
        }
    }

    #[inline(always)]
    fn has(&self, i: usize) -> bool {
        self.word(i >> 6) & (1u64 << (i & 63)) != 0
    }

    #[inline(always)]
    fn merge_word(&mut self, w: usize, mask: u64) {
        debug_assert_ne!(mask, 0);
        let value = self.word(w) | mask;
        self.bits[w].write(value);
        self.used |= 1u64 << w;
    }

    #[inline(always)]
    fn insert(&mut self, i: usize) {
        self.merge_word(i >> 6, 1u64 << (i & 63));
    }

    #[inline(always)]
    fn remove(&mut self, i: usize) {
        let w = i >> 6;
        let value = self.word(w) & !(1u64 << (i & 63));
        if value == 0 {
            self.used &= !(1u64 << w);
        } else {
            self.bits[w].write(value);
        }
    }

    #[inline(always)]
    fn include(&mut self, other: &Self) {
        let mut words = other.used;
        while words != 0 {
            let w = words.trailing_zeros() as usize;
            words &= words - 1;
            self.merge_word(w, other.word(w));
        }
    }

    #[inline(always)]
    fn pop_first(&mut self) -> Option<usize> {
        if self.used == 0 {
            return None;
        }
        let w = self.used.trailing_zeros() as usize;
        let value = self.word(w);
        let rest = value & (value - 1);
        if rest == 0 {
            self.used &= self.used - 1;
        } else {
            self.bits[w].write(rest);
        }
        Some((w << 6) + value.trailing_zeros() as usize)
    }

    #[inline(always)]
    fn iter(&self) -> IndexSetIter<'_, W> {
        IndexSetIter { set: self, words: self.used, bits: 0, base: 0, extra: None }
    }
}

impl<const W: usize> std::fmt::Debug for IndexSet<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

struct IndexSetIter<'a, const W: usize> {
    set: &'a IndexSet<W>,
    words: u64,
    bits: u64,
    base: usize,
    extra: Option<usize>,
}

impl<const W: usize> IndexSetIter<'_, W> {
    // Used before the first next() to visit one additional member in order.
    #[inline(always)]
    fn including(mut self, i: usize) -> Self {
        debug_assert!((i >> 6) < W);
        self.words |= 1u64 << (i >> 6);
        self.extra = Some(i);
        self
    }
}

impl<const W: usize> Iterator for IndexSetIter<'_, W> {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.bits == 0 {
            if self.words == 0 {
                return None;
            }
            let w = self.words.trailing_zeros() as usize;
            self.words &= self.words - 1;
            self.base = w << 6;
            self.bits = self.set.word(w);
            if let Some(i) = self.extra {
                if i >> 6 == w {
                    self.bits |= 1u64 << (i & 63);
                }
            }
        }
        let i = self.base + self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        Some(i)
    }
}

type VarSet = IndexSet<{ (MAX_VARS + 63) / 64 }>;
type PoolSet = IndexSet<{ (MAX_ROWS + 63) / 64 }>;
#[cfg(test)]
type GlobalWordSet = IndexSet<16>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PivotChoice {
    cost: usize,
    bits: u64,
    r: u16,
    c: u16,
}

impl PivotChoice {
    const NONE: Self = Self { cost: usize::MAX, bits: 0, r: NO, c: NO };

    #[inline(always)]
    fn key(self) -> (usize, std::cmp::Reverse<u64>, u16, u16) {
        (self.cost, std::cmp::Reverse(self.bits & !FP_SIGN), self.r, self.c)
    }
}

const MAX_BUCKET: usize = 16;
const P_SEARCH: usize = 3;

#[derive(Clone, Copy, Debug)]
struct LuCell {
    a: f64,
    c: u16,
    in_col: u16,
}

#[derive(Clone, Copy, Debug)]
struct LuInc {
    r: u16,
    in_row: u16,
}

#[derive(Clone, Debug)]
struct FactorWork {
    rows: Vec<Buffer<LuCell>>,
    inc: Vec<Buffer<LuInc>>,
    buckets: [VarSet; MAX_BUCKET + 1],
    col_deg1: VarSet,
    wait: Vec<(u16, u16)>,
    inv_r: Vec<u16>,
    inv_c: Vec<u16>,
    work_row: Vec<f64>,
    mark: Stamps,
    keys: Buffer<u16>,
    #[cfg(test)]
    calls: usize,
}

impl FactorWork {
    fn new(k: usize) -> Self {
        Self {
            rows: (0..k).map(|_| Buffer::new(0)).collect(),
            inc: (0..k).map(|_| Buffer::new(0)).collect(),
            buckets: [VarSet::empty(); MAX_BUCKET + 1],
            col_deg1: VarSet::empty(),
            wait: vec![(NO, 0); k],
            inv_r: vec![0; k],
            inv_c: vec![0; k],
            work_row: vec![0.0; k],
            mark: Stamps::new(k),
            keys: Buffer::new(k),
            #[cfg(test)]
            calls: 0,
        }
    }

    #[inline(always)]
    fn reset(&mut self, n: usize) {
        for bucket in &mut self.buckets {
            bucket.clear();
        }
        self.col_deg1.clear();
        self.wait[..n].fill((NO, 0));
        for r in 0..n {
            self.rows[r].clear();
            self.inc[r].clear();
        }
    }

    #[inline(always)]
    fn bucket(&mut self, r: usize, add: bool) {
        let b = self.rows[r].len().min(MAX_BUCKET);
        if b != 0 {
            if add { self.buckets[b].insert(r); } else { self.buckets[b].remove(r); }
        }
    }

    #[inline(always)]
    fn column_changed(&mut self, c: usize) {
        if self.inc[c].len() == 1 { self.col_deg1.insert(c); } else { self.col_deg1.remove(c); }
    }

    #[inline(always)]
    fn begin_row(&mut self) {
        self.keys.clear();
        self.mark.next();
    }

    #[inline(always)]
    fn touch(&mut self, c: usize) -> bool {
        let first = self.mark.insert(c);
        if first {
            self.keys.push(c as u16);
        }
        first
    }

    #[inline(always)]
    fn add(&mut self, c: usize, a: f64) {
        if self.touch(c) { self.work_row[c] = a; } else { self.work_row[c] += a; }
    }

    #[inline(always)]
    fn singleton(r: usize, x: LuCell) -> PivotChoice {
        PivotChoice { cost: 0, bits: x.a.to_bits(), r: r as u16, c: x.c }
    }
}

#[derive(Clone, Debug)]
struct SparseLu {
    rows: Buffer<u16>,
    cols: Buffer<u16>,
    diag: Buffer<f64>,
    lower: Buffer<Entry>,
    upper: Buffer<Entry>,
    lp: Buffer<u32>,
    up: Buffer<u32>,
}

impl SparseLu {
    fn new(_k: usize) -> Self {
        Self {
            rows: Buffer::new(0),
            cols: Buffer::new(0),
            diag: Buffer::new(0),
            lower: Buffer::new(0),
            upper: Buffer::new(0),
            lp: Buffer::new(0),
            up: Buffer::new(0),
        }
    }

    #[inline(always)]
    fn begin_factor(&mut self) {
        self.rows.clear();
        self.cols.clear();
        self.diag.clear();
        self.lower.clear();
        self.upper.clear();
        self.lp.clear();
        self.up.clear();
        self.lp.push(0);
        self.up.push(0);
    }

    #[inline(always)]
    fn l(&self, k: usize) -> &[Entry] {
        &self.lower[self.lp[k] as usize..self.lp[k + 1] as usize]
    }

    #[inline(always)]
    fn u(&self, k: usize) -> &[Entry] {
        &self.upper[self.up[k] as usize..self.up[k + 1] as usize]
    }

    #[cfg(test)]
    fn factor_ref(&mut self, e: &WorkEngine, cpos: &[u16], f: &mut FactorWork) -> bool {
        f.calls += 1;
        let n = e.basic.len();
        let mut lines: Vec<Vec<Entry>> = (0..n).map(|_| Vec::new()).collect();
        let mut count = vec![0usize; n];
        let mut largest = vec![0.0_f64; n];
        self.begin_factor();

        for (i, &rid) in e.active.iter().enumerate() {
            let row = &e.rows[rid as usize];
            let line = &mut lines[i];
            for p in 0..row.len as usize {
                let c = cpos[row.sites[p] as usize];
                if c != NO {
                    if let Some(x) = line.iter_mut().find(|x| x.i == c) {
                        x.a += row.sign(p);
                    } else {
                        line.push(Entry { i: c, a: row.sign(p) });
                    }
                }
            }
            line.retain(|x| x.a != 0.0);
        }

        for order in 0..n {
            count.fill(0);
            largest.fill(0.0);
            for line in &lines {
                for x in line {
                    let c = x.i as usize;
                    count[c] += 1;
                    largest[c] = largest[c].max(x.a.abs());
                }
            }
            let mut best_cost = usize::MAX;
            let mut best_abs = 0.0;
            let mut choice = (usize::MAX, usize::MAX);
            let mut pivot = 0.0;
            for (r, line) in lines.iter().enumerate() {
                for x in line {
                    let c = x.i as usize;
                    let a = x.a.abs();
                    if a <= PIVOT || a < 0.1 * largest[c] {
                        continue;
                    }
                    let cost = (line.len() - 1) * (count[c] - 1);
                    if cost < best_cost
                        || (cost == best_cost
                            && (a > best_abs || (a == best_abs && (r, c) < choice)))
                    {
                        choice = (r, c);
                        best_cost = cost;
                        best_abs = a;
                        pivot = x.a;
                    }
                }
            }
            let (r, c) = choice;
            if r == usize::MAX {
                return false;
            }
            f.inv_r[r] = order as u16;
            f.inv_c[c] = order as u16;
            self.rows.push(r as u16);
            self.cols.push(c as u16);
            self.diag.push(pivot);

            let start = self.upper.len();
            for &x in &lines[r] {
                if x.i as usize != c {
                    self.upper.push(x);
                }
            }
            lines[r].clear();
            for (i, line) in lines.iter_mut().enumerate() {
                let Some(x) = line.iter().find(|x| x.i as usize == c) else { continue };
                let mult = x.a / pivot;
                if !mult.is_finite() {
                    return false;
                }
                self.lower.push(Entry { i: i as u16, a: mult });
                f.mark.next();
                f.keys.clear();
                for x in line.iter() {
                    if x.i as usize != c {
                        f.mark.insert(x.i as usize);
                        f.work_row[x.i as usize] = x.a;
                        f.keys.push(x.i);
                    }
                }
                for u in &self.upper[start..] {
                    let j = u.i as usize;
                    if f.mark.insert(j) {
                        f.keys.push(u.i);
                        f.work_row[j] = 0.0;
                    }
                    let v = f.work_row[j] - mult * u.a;
                    if !v.is_finite() {
                        return false;
                    }
                    f.work_row[j] = v;
                }
                line.clear();
                for &j in f.keys.iter() {
                    let a = f.work_row[j as usize];
                    if a != 0.0 {
                        line.push(Entry { i: j, a });
                    }
                }
            }
            self.lp.push(self.lower.len() as u32);
            self.up.push(self.upper.len() as u32);
        }
        for x in self.lower.iter_mut() {
            x.i = f.inv_r[x.i as usize];
        }
        for x in self.upper.iter_mut() {
            x.i = f.inv_c[x.i as usize];
        }
        true
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Column,
    Row,
    Border,
    Shrink,
}

#[derive(Clone, Copy, Debug)]
struct Eta {
    kind: Kind,
    at: u16,
    aux: u16,
    pivot: f64,
    begin: u32,
    split: u32,
    end: u32,
}

#[derive(Clone, Debug)]
struct Core {
    bank: Option<usize>,
    steps: Buffer<Eta>,
    entries: Buffer<Entry>,
}

impl Core {
    fn empty() -> Self {
        Self { bank: None, steps: Buffer::new(0), entries: Buffer::new(0) }
    }

    fn new(k: usize) -> Self {
        Self {
            bank: None,
            steps: Buffer::new(REFACTOR),
            entries: Buffer::new((32 * REFACTOR).min(2 * REFACTOR * k)),
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.bank = None;
        self.steps.clear();
        self.entries.clear();
    }

    fn copy_from(&mut self, src: &Self) {
        self.bank = src.bank;
        self.steps.copy_from(&src.steps);
        self.entries.copy_from(&src.entries);
    }
}

#[derive(Clone, Debug)]
struct WorkEngine {
    prefix: Buffer<u16>,
    globals: Buffer<u16>,
    bounds: Buffer<Bound>,
    forced_by: Buffer<u16>,
    checks: Buffer<Check>,
    rows: Buffer<Row>,
    active: Buffer<u16>,
    basic: Buffer<u16>,
    upper: Buffer<bool>,
    x: Buffer<f64>,
    rc: Buffer<f64>,
    surplus: Buffer<f64>,
    w: Buffer<f64>,
    core: Core,
}

impl WorkEngine {
    fn empty() -> Self {
        Self {
            prefix: Buffer::new(0),
            globals: Buffer::new(0),
            bounds: Buffer::new(0),
            forced_by: Buffer::new(0),
            checks: Buffer::new(0),
            rows: Buffer::new(0),
            active: Buffer::new(0),
            basic: Buffer::new(0),
            upper: Buffer::new(0),
            x: Buffer::new(0),
            rc: Buffer::new(0),
            surplus: Buffer::new(0),
            w: Buffer::new(0),
            core: Core::empty(),
        }
    }

    fn new(n: usize, m: usize) -> Self {
        let k = n.min(MAX_VARS);
        Self {
            prefix: Buffer::new(n),
            globals: Buffer::new(k),
            bounds: Buffer::new(k),
            forced_by: Buffer::new(k),
            checks: Buffer::new(m.min(MAX_ROWS)),
            rows: Buffer::new(MAX_ROWS),
            active: Buffer::new(k),
            basic: Buffer::new(k),
            upper: Buffer::new(k),
            x: Buffer::new(k),
            rc: Buffer::new(k),
            surplus: Buffer::new(MAX_ROWS),
            w: Buffer::new(MAX_ROWS),
            core: Core::new(k),
        }
    }

    fn clear(&mut self) {
        self.prefix.clear();
        self.globals.clear();
        self.bounds.clear();
        self.forced_by.clear();
        self.checks.clear();
        self.rows.clear();
        self.active.clear();
        self.basic.clear();
        self.upper.clear();
        self.x.clear();
        self.rc.clear();
        self.surplus.clear();
        self.w.clear();
        self.core.clear();
    }

    fn copy_from(&mut self, s: &Self) {
        self.prefix.copy_from(&s.prefix);
        self.globals.copy_from(&s.globals);
        self.bounds.copy_from(&s.bounds);
        self.forced_by.copy_from(&s.forced_by);
        self.checks.copy_from(&s.checks);
        self.rows.copy_from(&s.rows);
        self.active.copy_from(&s.active);
        self.basic.copy_from(&s.basic);
        self.upper.copy_from(&s.upper);
        self.x.copy_from(&s.x);
        self.rc.copy_from(&s.rc);
        self.surplus.copy_from(&s.surplus);
        self.w.copy_from(&s.w);
        self.core.copy_from(&s.core);
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    theta: f64,
    id: usize,
    repair: f64,
}

#[cfg(test)]
#[derive(Clone, Debug)]
struct ScreenMask {
    bits: Vec<u64>,
    words: GlobalWordSet,
}

#[cfg(test)]
impl ScreenMask {
    fn new(n: usize) -> Self {
        let sites = n.min(u16::MAX as usize + 1);
        Self { bits: vec![0; sites.div_ceil(64)], words: GlobalWordSet::empty() }
    }

    fn clear(&mut self) {
        for w in self.words.iter() {
            self.bits[w] = 0;
        }
        self.words.clear();
    }

    fn insert(&mut self, q: usize) {
        let w = q >> 6;
        self.words.insert(w);
        self.bits[w] |= 1u64 << (q & 63);
    }

    fn list(&self, out: &mut Buffer<u16>) {
        out.clear();
        for w in self.words.iter() {
            let mut bits = self.bits[w];
            while bits != 0 {
                let q = (w << 6) + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push(q as u16);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Temp {
    local_mark: Stamps,
    local: Vec<u16>,
    local_words: Vec<u64>,
    mapped_local_words: Buffer<u16>,
    #[cfg(test)]
    mapped_generation: Option<u32>,
    bfs_sites: Stamps,
    seen_checks: Stamps,
    new_ones: Stamps,
    head_mark: Stamps,
    head: Vec<u16>,
    link: Vec<u16>,
    old_checks: Buffer<Check>,
    frontier: Buffer<u16>,
    next: Buffer<u16>,
    families: Buffer<Family>,
    cp: Vec<u16>,
    rp: Vec<u16>,
    a: Vec<f64>,
    b: Vec<f64>,
    permutation: Vec<f64>,
    direction: Vec<f64>,
    direction_rows: PoolSet,
    price: Vec<f64>,
    priced: VarSet,
    candidates: Buffer<Candidate>,
    positive: Buffer<i64>,
    blocked: Buffer<u16>,
    #[cfg(test)]
    screen_mask: ScreenMask,
    pp1_domain: Domain,
    col_cuts: Vec<PoolSet>,
    flip_delta: Vec<f64>,
    leave_tree: LeaveTree,
    factor: FactorWork,
}

impl Temp {
    fn new(n: usize, m: usize) -> Self {
        let k = n.min(MAX_VARS);
        let c = m.min(MAX_ROWS);
        let words = n.div_ceil(64);
        Self {
            local_mark: Stamps::new(n),
            local: vec![0; n],
            local_words: vec![0; words],
            mapped_local_words: Buffer::new(k.min(words)),
            #[cfg(test)]
            mapped_generation: None,
            bfs_sites: Stamps::new(n),
            seen_checks: Stamps::new(m),
            new_ones: Stamps::new(n),
            head_mark: Stamps::new(m),
            head: vec![NO; m],
            link: vec![NO; MAX_ROWS],
            old_checks: Buffer::new(c),
            frontier: Buffer::new(k),
            next: Buffer::new(k),
            families: Buffer::new(c),
            cp: vec![NO; k],
            rp: vec![NO; MAX_ROWS],
            a: vec![0.0; MAX_VARS],
            b: vec![0.0; k],
            permutation: vec![0.0; MAX_VARS],
            direction: vec![0.0; MAX_ROWS],
            direction_rows: PoolSet::empty(),
            price: vec![0.0; k],
            priced: VarSet::empty(),
            candidates: Buffer::new(k + MAX_ROWS),
            positive: Buffer::new(k),
            blocked: Buffer::new(n),
            #[cfg(test)]
            screen_mask: ScreenMask::new(n),
            pp1_domain: Domain::empty(),
            col_cuts: vec![PoolSet::empty(); k],
            flip_delta: vec![0.0; MAX_VARS],
            leave_tree: LeaveTree::new(k),
            factor: FactorWork::new(k),
        }
    }

    #[inline(always)]
    fn begin_locals(&mut self) {
        for &w in self.mapped_local_words.iter() {
            self.local_words[w as usize] = 0;
        }
        self.mapped_local_words.clear();
        self.local_mark.next();
        #[cfg(test)]
        {
            self.mapped_generation = Some(self.local_mark.gen);
        }
    }

    #[inline(always)]
    fn map_local(&mut self, q: usize, j: u16) {
        self.local_mark.insert(q);
        self.local[q] = j;
        let w = q >> 6;
        if self.local_words[w] == 0 {
            self.mapped_local_words.push(w as u16);
        }
        self.local_words[w] |= 1u64 << (q & 63);
    }

    #[inline(always)]
    fn local_word(&self, w: usize) -> u64 {
        // A standalone unit fixture can initialize the stamps directly.
        #[cfg(test)]
        if self.mapped_generation != Some(self.local_mark.gen) {
            let start = w << 6;
            let mut bits = 0;
            for q in start..self.local_mark.values.len().min(start + 64) {
                bits |= (self.local_mark.has(q) as u64) << (q - start);
            }
            return bits;
        }
        self.local_words.get(w).copied().unwrap_or(0)
    }

    #[inline(always)]
    fn maps(&mut self, e: &WorkEngine) {
        self.cp[..e.globals.len()].fill(NO);
        self.rp[..e.rows.len()].fill(NO);
        for (j, &q) in e.basic.iter().enumerate() {
            self.cp[q as usize] = j as u16;
        }
        for (j, &r) in e.active.iter().enumerate() {
            self.rp[r as usize] = j as u16;
        }
    }

    #[inline(always)]
    fn index_cuts(&mut self, e: &WorkEngine) {
        self.head_mark.next();
        for cuts in &mut self.col_cuts[..e.globals.len()] {
            cuts.clear();
        }
        for (i, row) in e.rows.iter().enumerate() {
            let r = row.check_id as usize;
            self.link[i] = if self.head_mark.insert(r) { NO } else { self.head[r] };
            self.head[r] = i as u16;
            index_pool_row(&mut self.col_cuts, e, i);
        }
    }

    #[inline(always)]
    fn put_direction(&mut self, i: usize, d: f64) {
        self.direction_rows.insert(i);
        self.direction[i] = d;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Failure {
    Cold,
    Dead,
}

#[inline(always)]
fn prefix_visit<V: View>(
    v: &V, e: &WorkEngine, ones: &mut Stamps, mut on_new: impl FnMut(usize),
) -> bool {
    let n = e.prefix.len();
    if v.selected_len() < n {
        return false;
    }
    for (i, &q) in e.prefix.iter().enumerate() {
        if v.selected(i) != q as usize {
            return false;
        }
    }
    ones.next();
    for i in n..v.selected_len() {
        let q = v.selected(i);
        ones.insert(q);
        on_new(q);
    }
    true
}

#[inline(always)]
fn prefix<V: View>(v: &V, e: &WorkEngine, ones: &mut Stamps) -> bool {
    prefix_visit(v, e, ones, |_| {})
}

#[inline(always)]
fn descendant(old: Bound, free: bool, new_one: bool) -> Result<Bound, Failure> {
    if new_one && free {
        return Err(Failure::Cold);
    }
    match old {
        Bound::Free => Ok(if new_one { Bound::One } else if free { Bound::Free } else { Bound::Zero }),
        Bound::ForcedZero if new_one => Err(Failure::Dead),
        Bound::ForcedZero => Ok(if free { Bound::ForcedZero } else { Bound::Zero }),
        Bound::Zero | Bound::One if free || new_one => Err(Failure::Cold),
        bound => Ok(bound),
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Frontier {
    Seed,
    Next,
    None,
}

#[derive(Clone, Copy, Debug)]
struct Leaving {
    id: usize,
    sign: f64,
    gap: f64,
}

#[inline(always)]
fn basic_score(e: &WorkEngine, q: usize) -> f64 {
    let low = e.bounds[q].value(false) - e.x[q];
    let high = e.x[q] - e.bounds[q].value(true);
    if low > high {
        if low > FEAS { low } else { 0.0 }
    } else if high > FEAS {
        -high
    } else {
        0.0
    }
}

#[inline(always)]
fn surplus_score(s: f64) -> f64 {
    let gap = -s;
    if gap > FEAS { gap } else { 0.0 }
}

#[derive(Clone, Debug)]
struct LeaveTree {
    active_base: usize,
    score: Vec<f64>,
    winner: Vec<u16>,
}

impl LeaveTree {
    fn new(_k: usize) -> Self {
        Self { active_base: 1, score: vec![0.0], winner: vec![0; 2] }
    }

    #[inline(always)]
    fn resize_base(&mut self, base: usize) {
        if base == self.active_base {
            return;
        }
        assert!(base.is_power_of_two() && base - 1 <= u16::MAX as usize);
        self.score.resize(base, 0.0);
        self.winner.resize(2 * base, 0);
        for (id, leaf) in self.winner[base..].iter_mut().enumerate() {
            *leaf = id as u16;
        }
        self.active_base = base;
    }

    #[inline(always)]
    fn best_child(&self, at: usize) -> u16 {
        let left = self.winner[2 * at];
        let right = self.winner[2 * at + 1];
        let l = self.score[left as usize].to_bits() & !FP_SIGN;
        let r = self.score[right as usize].to_bits() & !FP_SIGN;
        if r > l && r <= f64::INFINITY.to_bits() { right } else { left }
    }

    #[inline(always)]
    fn rebuild_winners(&mut self) {
        for at in (1..self.active_base).rev() {
            self.winner[at] = self.best_child(at);
        }
    }

    #[inline(always)]
    fn root(&self) -> Option<Leaving> {
        let id = self.winner[1] as usize;
        let value = self.score[id];
        let gap = value.abs();
        (gap > FEAS).then_some(Leaving {
            id,
            sign: if value < 0.0 { -1.0 } else { 1.0 },
            gap,
        })
    }
}

#[inline(always)]
fn leaving(_e: &WorkEngine, t: &Temp) -> Option<Leaving> {
    t.leave_tree.root()
}

#[inline(always)]
fn index_pool_row(col_cuts: &mut [PoolSet], e: &WorkEngine, i: usize) {
    let row = &e.rows[i];
    for p in 0..row.len as usize {
        col_cuts[row.sites[p] as usize].insert(i);
    }
}

#[cfg(test)]
fn leaving_scan(e: &WorkEngine, t: &Temp) -> Option<Leaving> {
    let mut best = Leaving { id: usize::MAX, sign: 1.0, gap: FEAS };
    for &q in e.basic.iter() {
        let q = q as usize;
        let low = e.bounds[q].value(false) - e.x[q];
        let high = e.x[q] - e.bounds[q].value(true);
        let (gap, sign) = if low > high { (low, 1.0) } else { (high, -1.0) };
        if gap > FEAS && (gap > best.gap || (gap == best.gap && q < best.id)) {
            best = Leaving { id: q, sign, gap };
        }
    }
    for (i, &s) in e.surplus.iter().enumerate() {
        let id = e.x.len() + i;
        let gap = -s;
        if t.rp[i] == NO && gap > FEAS
            && (gap > best.gap || (gap == best.gap && id < best.id))
        {
            best = Leaving { id, sign: 1.0, gap };
        }
    }
    (best.id != usize::MAX).then_some(best)
}

#[inline(always)]
fn candidate(out: &mut Buffer<Candidate>, id: usize, repair: f64, margin: f64) {
    if repair > PIVOT && repair.is_finite() && margin.is_finite() {
        let theta = margin.max(0.0) / repair;
        if theta.is_finite() {
            out.push(Candidate { theta, id, repair });
        }
    }
}

#[inline(always)]
fn candidate_cmp(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    a.theta.total_cmp(&b.theta).then_with(|| a.id.cmp(&b.id))
}

#[inline(always)]
fn put_x(x: &mut [f64], q: usize, value: f64, changed: &mut VarSet) -> bool {
    if !value.is_finite() {
        return false;
    }
    if value.to_bits() != x[q].to_bits() {
        x[q] = value;
        changed.insert(q);
    }
    true
}

#[derive(Clone, Debug)]
struct Q20Certificate {
    rhs: i64,
    load: Buffer<i64>,
    checks: Buffer<u16>,
    written: VarSet,
}

impl Q20Certificate {
    fn empty() -> Self {
        Self { rhs: 0, load: Buffer::new(0), checks: Buffer::new(0), written: VarSet::empty() }
    }

    fn new(k: usize) -> Self {
        Self {
            rhs: 0,
            load: Buffer::new(k),
            checks: Buffer::new(MAX_ROWS),
            written: VarSet::empty(),
        }
    }

    fn copy_from(&mut self, s: &Self) {
        self.rhs = s.rhs;
        self.load.copy_from(&s.load);
        self.checks.copy_from(&s.checks);
        self.written = s.written;
    }

    #[inline(always)]
    fn record_row(&mut self, row: &Row, a: i64) {
        self.checks.push(row.check_id);
        if row.rhs == 1 {
            self.rhs = add(self.rhs, a);
        }
        for p in 0..row.len as usize {
            let q = row.sites[p] as usize;
            self.written.insert(q);
            self.load[q] = if row.neg_pos as usize == p {
                sub(self.load[q], a)
            } else {
                add(self.load[q], a)
            };
        }
    }

    #[cfg(test)]
    fn build(&mut self, e: &WorkEngine, weights: &[f64]) {
        self.written.clear();
        self.rhs = 0;
        self.load.clear();
        self.load.resize(e.x.len(), 0);
        self.checks.clear();
        for (row, &w) in e.rows.iter().zip(weights) {
            let a = quantize_q20(w);
            if a != 0 {
                self.record_row(row, a);
            }
        }
    }
}

#[inline(always)]
fn rejects(b: usize, top: i64, cutoff: i64, a: i64, rhs: i64) -> bool {
    b == 0 || sub(top, sub(cutoff, a).max(0)) < rhs
}

#[inline(always)]
fn checked<V: View>(
    _v: &V, _budget: Budget, result: W29ChildProbeResult, _blocked: &[u16],
) -> W29ChildProbeResult {
    #[cfg(test)]
    tests::check_completions(_v, _budget, result, _blocked);
    result
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Deduction {
    Off,
    Any(usize),
    AnyLazy,
    List,
}

impl From<bool> for Deduction {
    #[inline(always)]
    fn from(deduce: bool) -> Self {
        if deduce { Self::List } else { Self::Off }
    }
}

#[derive(Clone, Debug)]
struct Domain {
    free: VarSet,
    forced: VarSet,
    bound_free: usize,
    view_free_local: usize,
    any_forced: bool,
}

impl Domain {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            free: VarSet::empty(),
            forced: VarSet::empty(),
            bound_free: 0,
            view_free_local: 0,
            any_forced: false,
        }
    }

    #[inline(always)]
    fn record(&mut self, j: usize, bound: Bound, view_free: bool) {
        self.view_free_local += view_free as usize;
        match bound {
            Bound::Free => {
                self.free.insert(j);
                self.bound_free += 1;
            }
            Bound::ForcedZero => {
                self.forced.insert(j);
                self.any_forced = true;
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn read(e: &WorkEngine, view_free: impl Fn(usize) -> bool) -> Self {
        let mut d = Self::empty();
        for (j, &q) in e.globals.iter().enumerate() {
            d.record(j, e.bounds[j], view_free(q as usize));
        }
        d
    }
}

#[derive(Clone, Debug)]
struct WarmSlot {
    depth: Option<usize>,
    code_tag: usize,
    e: WorkEngine,
    certificate: Q20Certificate,
    guards: Buffer<Check>,
    active_vars: VarSet,
    local_of: Buffer<u16>,
    active_words: Buffer<u64>,
    mapped_globals: Buffer<u16>,
    active_word_set: IndexSet<16>,
}

impl WarmSlot {
    fn new(_n: usize, _m: usize) -> Self {
        Self {
            depth: None,
            code_tag: 0,
            e: WorkEngine::empty(),
            certificate: Q20Certificate::empty(),
            guards: Buffer::new(0),
            active_vars: VarSet::empty(),
            local_of: Buffer::new(0),
            active_words: Buffer::new(0),
            mapped_globals: Buffer::new(0),
            active_word_set: IndexSet::empty(),
        }
    }

    #[inline(always)]
    fn matches(&self, depth: usize, tag: usize) -> bool {
        self.depth == Some(depth) && self.code_tag == tag
    }

    #[inline(always)]
    fn include_new(&self, js: &mut VarSet, q: usize) {
        if let Some(&j) = self.local_of.get(q) {
            if j != NO {
                js.insert(j as usize);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Screened {
    r: W29ChildProbeResult,
    local_hits: VarSet,
    zero_rest: bool,
}

impl Screened {
    #[inline(always)]
    fn plain(r: W29ChildProbeResult) -> Self {
        Self { r, local_hits: VarSet::empty(), zero_rest: false }
    }

    #[inline(always)]
    fn words(
        &self, s: &WarmSlot, free_word: impl Fn(usize) -> u64,
        mut emit: impl FnMut(usize, u64),
    ) {
        for j in self.local_hits.iter() {
            let q = s.e.globals[j] as usize;
            emit(q >> 6, 1u64 << (q & 63));
        }
        if self.zero_rest {
            for (w, &active) in s.active_words.iter().enumerate() {
                let bits = free_word(w) & !active;
                if bits != 0 {
                    emit(w, bits);
                }
            }
        }
    }

    #[inline(always)]
    fn apply(
        &self, s: &WarmSlot, free_word: impl Fn(usize) -> u64,
        dst: Option<&mut [u64]>,
    ) {
        if let Some(dst) = dst {
            self.words(s, free_word, |w, bits| {
                if let Some(d) = dst.get_mut(w) {
                    *d &= !bits;
                }
            });
        }
    }
}

/// Deferred pre-D2 zero-pivot screening result.
#[derive(Clone, Copy, Debug)]
pub struct W29PreScreen {
    pub result: W29ChildProbeResult,
    screened: Screened,
    slot: usize,
    tag: usize,
}

#[inline(always)]
fn child_pivot_budget(g2: i128, child_piv_pace: bool) -> usize {
    if child_piv_pace {
        match g2 {
            ..=6 => 64,
            7..=12 => 16,
            _ => 0,
        }
    } else if g2 <= MAX_CHILD_SIMPLEX_G2 as i128 {
        MAX_PIVOTS_CHILD
    } else {
        0
    }
}

#[derive(Clone, Copy)]
enum ChildLimit {
    Paced { zero: bool, pace: bool },
    Upper(usize),
}

impl ChildLimit {
    #[inline(always)]
    fn pivots(self, screened: Option<&Screened>) -> usize {
        match self {
            Self::Upper(n) => n,
            Self::Paced { zero: true, .. } => 0,
            Self::Paced { pace, .. } => match screened {
                Some(p) => child_pivot_budget(p.r.pp1_g2 as i128, pace),
                None => MAX_PIVOTS_CHILD,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct W29Pp1SimplexScratch {
    n: usize,
    m: usize,
    slots: Vec<WarmSlot>,
    banks: Vec<SparseLu>,
    work: WorkEngine,
    temp: Temp,
    certificate: Q20Certificate,
}

impl W29Pp1SimplexScratch {
    pub fn new(n: usize, m: usize) -> Self {
        let k = n.min(MAX_VARS);
        Self {
            n,
            m,
            slots: (0..WARM_SLOTS).map(|_| WarmSlot::new(n, m)).collect(),
            banks: (0..=WARM_SLOTS).map(|_| SparseLu::new(k)).collect(),
            work: WorkEngine::new(n, m),
            temp: Temp::new(n, m),
            certificate: Q20Certificate::new(k),
        }
    }

    pub fn clear_warm(&mut self) {
        for s in &mut self.slots {
            s.depth = None;
        }
    }

    pub fn invalidate_depth(&mut self, frame_depth: usize) {
        for s in &mut self.slots {
            if s.depth.is_some_and(|d| d >= frame_depth) {
                s.depth = None;
            }
        }
    }

    #[inline]
    pub fn has_warm_slot(&self, frame_depth: usize, code: &CsrCode) -> bool {
        self.slots[frame_depth % WARM_SLOTS].matches(frame_depth, tag(code))
    }

    #[inline]
    pub fn ordering_load(&self, frame_depth: usize, code: &CsrCode, site: u32) -> i64 {
        let slot = &self.slots[frame_depth % WARM_SLOTS];
        if !slot.matches(frame_depth, tag(code)) {
            return 0;
        }
        let Some(&local) = slot.local_of.get(site as usize) else {
            return 0;
        };
        if local == NO {
            return 0;
        }
        let j = local as usize;
        if !slot.certificate.written.has(j) {
            return 0;
        }
        slot.certificate.load.get(j).copied().unwrap_or(0).max(0)
    }

    pub fn max_y_unsat_row(&self, frame_depth: usize) -> Option<usize> {
        let s = &self.slots[frame_depth % WARM_SLOTS];
        if s.depth != Some(frame_depth) {
            return None;
        }
        let mut best = 1.0e-6;
        let mut id = usize::MAX;
        for (row, &w) in s.e.rows.iter().zip(s.e.w.iter()) {
            let r = row.check_id as usize;
            if row.rhs == 1 && w > 1.0e-6 && (w > best || (w == best && r < id)) {
                best = w;
                id = r;
            }
        }
        (id != usize::MAX).then_some(id)
    }

    /// Returns up to four distinct unsatisfied rows in descending weight order.
    pub fn top_y_unsat_rows(&self, frame_depth: usize, out: &mut [usize; 4]) -> usize {
        let s = &self.slots[frame_depth % WARM_SLOTS];
        if s.depth != Some(frame_depth) {
            return 0;
        }
        let mut best_w = [0.0f64; 4];
        let mut best_id = [usize::MAX; 4];
        let mut len = 0usize;
        for (row, &w) in s.e.rows.iter().zip(s.e.w.iter()) {
            let r = row.check_id as usize;
            if row.rhs != 1 || !w.is_finite() || w <= 1.0e-6 {
                continue;
            }
            if let Some(pos) = best_id[..len].iter().position(|&id| id == r) {
                if w > best_w[pos] {
                    best_w[pos] = w;
                    let mut k = pos;
                    while k > 0
                        && (best_w[k] > best_w[k - 1]
                            || (best_w[k] == best_w[k - 1] && best_id[k] < best_id[k - 1]))
                    {
                        best_w.swap(k, k - 1);
                        best_id.swap(k, k - 1);
                        k -= 1;
                    }
                }
                continue;
            }
            let mut pos = len;
            while pos > 0
                && (w > best_w[pos - 1] || (w == best_w[pos - 1] && r < best_id[pos - 1]))
            {
                if pos < 4 {
                    best_w[pos] = best_w[pos - 1];
                    best_id[pos] = best_id[pos - 1];
                }
                pos -= 1;
            }
            if pos < 4 {
                best_w[pos] = w;
                best_id[pos] = r;
                if len < 4 { len += 1; }
            }
        }
        out[..len].copy_from_slice(&best_id[..len]);
        len
    }

    #[inline(always)]
    fn private_bank(&self) -> usize {
        let mut used = [false; WARM_SLOTS + 1];
        for s in &self.slots {
            if s.depth.is_some() {
                if let Some(i) = s.e.core.bank {
                    used[i] = true;
                }
            }
        }
        used.iter().position(|&x| !x).expect("one private factor bank")
    }

    #[inline(always)]
    fn restore(&mut self, depth: usize, tag: usize) -> bool {
        let s = &self.slots[depth % WARM_SLOTS];
        if !s.matches(depth, tag) {
            return false;
        }
        self.work.copy_from(&s.e);
        true
    }
}

#[inline(always)]
fn supported(code: &CsrCode, state: &SearchState) -> bool {
    code.single_word_checks && code.max_row <= 10
        && code.n <= u16::MAX as usize && code.m <= u16::MAX as usize && state.sw > 0
}

#[inline(always)]
fn tag(code: &CsrCode) -> usize {
    code as *const CsrCode as usize
}

#[inline(always)]
fn changed_outcome(changed: bool) -> W29Pp1Outcome {
    if changed { W29Pp1Outcome::Blocked } else { W29Pp1Outcome::Continue }
}

// Every non-leaf numerical kernel gets its own function at the selected
// feature level. An out-of-line call within a module retains that level.
macro_rules! pp1_function {
    ([] fn $name:ident $(<$g:ident : $bound:ident>)?
        ($($arg:tt)*) $(-> $ret:ty)? $body:block) => {
        #[inline]
        pub(super) fn $name $(<$g: $bound>)? ($($arg)*) $(-> $ret)? $body
    };
    ([$feat:literal] fn $name:ident $(<$g:ident : $bound:ident>)?
        ($($arg:tt)*) $(-> $ret:ty)? $body:block) => {
        #[inline]
        #[target_feature(enable = $feat)]
        #[allow(unused_unsafe)]
        pub(super) unsafe fn $name $(<$g: $bound>)? ($($arg)*) $(-> $ret)? {
            // SAFETY: Calls to other unsafe kernels here stay in this module.
            // Every such callee has the same feature requirements as this fn.
            unsafe { $body }
        }
    };
}

macro_rules! pp1_functions {
    ($spec:tt; $(fn $name:ident $(<$g:ident : $bound:ident>)?
        ($($arg:tt)*) $(-> $ret:ty)? $body:block)*) => {
        $(pp1_function! {
            $spec fn $name $(<$g: $bound>)? ($($arg)*) $(-> $ret)? $body
        })*
    };
}

macro_rules! pp1_tier {
    ($module:ident, $spec:tt) => {
        #[allow(clippy::too_many_arguments)]
        mod $module {
            use super::*;

            pp1_functions! { $spec;

                fn free_count(mask: &[u64], n: usize) -> usize {
                    let whole = n >> 6;
                    let mut count = 0;
                    for &word in &mask[..whole] {
                        count += word.count_ones() as usize;
                    }
                    let tail = n & 63;
                    if tail != 0 {
                        count += (mask[whole] & (u64::MAX >> (64 - tail))).count_ones() as usize;
                    }
                    count
                }

                fn link(f: &mut FactorWork, r: usize, c: usize, a: f64) {
                    let (owner, _) = f.wait[c];
                    if owner != NO && f.rows[owner as usize][0].a.abs() < 0.1 * a.abs() {
                        f.wait[c].1 += 1;
                    }
                    let in_row = f.rows[r].len() as u16;
                    let in_col = f.inc[c].len() as u16;
                    f.rows[r].push(LuCell { a, c: c as u16, in_col });
                    f.inc[c].push(LuInc { r: r as u16, in_row });
                    f.column_changed(c);
                }

                fn unlink(f: &mut FactorWork, r: usize, slot: usize) {
                    let x = f.rows[r][slot];
                    let c = x.c as usize;
                    let (owner, _) = f.wait[c];
                    if owner != NO {
                        let w = owner as usize;
                        if w == r {
                            f.wait[c] = (NO, 0);
                        } else if f.rows[w][0].a.abs() < 0.1 * x.a.abs() {
                            f.wait[c].1 -= 1;
                            if f.wait[c].1 == 0 {
                                f.wait[c].0 = NO;
                                f.buckets[1].insert(w);
                            }
                        }
                    }
                    let pos = x.in_col as usize;
                    f.inc[c].swap_remove(pos);
                    if pos < f.inc[c].len() {
                        let moved = f.inc[c][pos];
                        f.rows[moved.r as usize][moved.in_row as usize].in_col = pos as u16;
                    }
                    f.rows[r].swap_remove(slot);
                    if slot < f.rows[r].len() {
                        let moved = f.rows[r][slot];
                        f.inc[moved.c as usize][moved.in_col as usize].in_row = slot as u16;
                    }
                    f.column_changed(c);
                }

                fn clear_line(f: &mut FactorWork, r: usize) {
                    while !f.rows[r].is_empty() {
                        let slot = f.rows[r].len() - 1;
                        unlink(f, r, slot);
                    }
                }

                fn install(f: &mut FactorWork, r: usize) -> bool {
                    for j in 0..f.keys.len() {
                        let c = f.keys[j] as usize;
                        let a = f.work_row[c];
                        if !a.is_finite() {
                            return false;
                        }
                        if a != 0.0 {
                            link(f, r, c, a);
                        }
                    }
                    f.bucket(r, true);
                    !f.rows[r].is_empty()
                }

                fn choose(f: &mut FactorWork) -> Option<PivotChoice> {
                    while let Some(c) = f.col_deg1.pop_first() {
                        let h = f.inc[c][0];
                        let r = h.r as usize;
                        let x = f.rows[r][h.in_row as usize];
                        if x.a.abs() > PIVOT {
                            return Some(FactorWork::singleton(r, x));
                        }
                    }
                    while let Some(r) = f.buckets[1].pop_first() {
                        let x = f.rows[r][0];
                        let c = x.c as usize;
                        let a = x.a.abs();
                        if a <= PIVOT {
                            continue;
                        }
                        if f.wait[c].0 != NO {
                            debug_assert_ne!(f.wait[c].0 as usize, r);
                            return None;
                        }
                        let mut blocked = 0u16;
                        for h in f.inc[c].iter() {
                            let value = f.rows[h.r as usize][h.in_row as usize].a;
                            if a < 0.1 * value.abs() {
                                blocked += 1;
                            }
                        }
                        if blocked == 0 {
                            return Some(FactorWork::singleton(r, x));
                        }
                        f.wait[c] = (r as u16, blocked);
                    }

                    let mut seen = 0;
                    let mut best = PivotChoice::NONE;
                    for b in 2..=MAX_BUCKET {
                        for r in f.buckets[b].iter() {
                            seen += 1;
                            let line = &f.rows[r];
                            let row_deg = line.len() - 1;
                            for x in line.iter() {
                                let a = x.a.abs();
                                if a <= PIVOT {
                                    continue;
                                }
                                let col = &f.inc[x.c as usize];
                                let cand = PivotChoice {
                                    cost: row_deg * (col.len() - 1),
                                    bits: x.a.to_bits(),
                                    r: r as u16,
                                    c: x.c,
                                };
                                if cand.key() < best.key()
                                    && col.iter().all(|h| {
                                        a >= 0.1 * f.rows[h.r as usize][h.in_row as usize].a.abs()
                                    })
                                {
                                    best = cand;
                                }
                            }
                            if seen >= P_SEARCH && best.r != NO {
                                return Some(best);
                            }
                        }
                    }
                    (best.r != NO).then_some(best)
                }

                fn factor(
                    lu: &mut SparseLu, e: &WorkEngine, cpos: &[u16], f: &mut FactorWork,
                ) -> bool {
                    let n = e.basic.len();
                    if e.active.len() != n {
                        return false;
                    }
                    factor_rows(lu, n, f, |r, work| {
                        let row = &e.rows[e.active[r] as usize];
                        for p in 0..row.len as usize {
                            let c = cpos[row.sites[p] as usize];
                            if c != NO {
                                work.add(c as usize, row.sign(p));
                            }
                        }
                    })
                }

                fn factor_rows(
                    lu: &mut SparseLu, n: usize, f: &mut FactorWork,
                    mut emit: impl FnMut(usize, &mut FactorWork),
                ) -> bool {
                    #[cfg(test)]
                    { f.calls += 1; }

                    if n > MAX_VARS || n > NO as usize || n > f.rows.len() {
                        return false;
                    }
                    lu.begin_factor();
                    f.reset(n);
                    for r in 0..n {
                        f.begin_row();
                        emit(r, f);
                        if !install(f, r) {
                            return false;
                        }
                    }
                    for order in 0..n {
                        let Some(choice) = choose(f) else { return false };
                        let r = choice.r as usize;
                        let c = choice.c as usize;
                        let pivot = f64::from_bits(choice.bits);
                        f.inv_r[r] = order as u16;
                        f.inv_c[c] = order as u16;
                        lu.rows.push(choice.r);
                        lu.cols.push(choice.c);
                        lu.diag.push(pivot);
                        let start = lu.upper.len();
                        for x in f.rows[r].iter() {
                            if x.c != choice.c {
                                lu.upper.push(Entry { i: x.c, a: x.a });
                            }
                        }
                        f.bucket(r, false);
                        clear_line(f, r);
                        let singleton = lu.upper.len() == start;

                        while let Some(h) = f.inc[c].last().copied() {
                            let i = h.r as usize;
                            let slot = h.in_row as usize;
                            let mult = f.rows[i][slot].a / pivot;
                            if !mult.is_finite() {
                                return false;
                            }
                            lu.lower.push(Entry { i: h.r, a: mult });
                            f.bucket(i, false);
                            if singleton {
                                unlink(f, i, slot);
                                if f.rows[i].is_empty() {
                                    return false;
                                }
                                f.bucket(i, true);
                                continue;
                            }
                            f.begin_row();
                            for j in 0..f.rows[i].len() {
                                let x = f.rows[i][j];
                                if x.c != choice.c {
                                    f.add(x.c as usize, x.a);
                                }
                            }
                            for u in &lu.upper[start..] {
                                let j = u.i as usize;
                                if f.touch(j) {
                                    f.work_row[j] = 0.0;
                                }
                                let value = f.work_row[j] - mult * u.a;
                                if !value.is_finite() {
                                    return false;
                                }
                                f.work_row[j] = value;
                            }
                            clear_line(f, i);
                            if !install(f, i) {
                                return false;
                            }
                        }
                        lu.lp.push(lu.lower.len() as u32);
                        lu.up.push(lu.upper.len() as u32);
                    }
                    for x in lu.lower.iter_mut() {
                        x.i = f.inv_r[x.i as usize];
                    }
                    for x in lu.upper.iter_mut() {
                        x.i = f.inv_c[x.i as usize];
                    }
                    true
                }

                fn lu_solve(lu: &SparseLu, rhs: &mut [f64], tr: bool, tmp: &mut [f64]) {
                    let n = lu.diag.len();
                    let x = &mut tmp[..n];
                    let mut repair = false;
                    if tr {
                        for k in 0..n {
                            let v = rhs[lu.cols[k] as usize];
                            x[k] = v;
                            repair |= zero_sensitive(v);
                        }
                        for k in 0..n {
                            let v = pivot_div(x[k], lu.diag[k]);
                            x[k] = v;
                            solve_scatter(lu.u(k), x, v, &mut repair);
                        }
                        for k in (0..n).rev() {
                            let correction = dot(lu.l(k), x);
                            x[k] -= correction;
                        }
                        for k in 0..n {
                            rhs[lu.rows[k] as usize] = x[k];
                        }
                    } else {
                        for k in 0..n {
                            let v = rhs[lu.rows[k] as usize];
                            x[k] = v;
                            repair |= zero_sensitive(v);
                        }
                        for k in 0..n {
                            let v = x[k];
                            solve_scatter(lu.l(k), x, v, &mut repair);
                        }
                        for k in (0..n).rev() {
                            let num = x[k] - dot(lu.u(k), x);
                            x[k] = pivot_div(num, lu.diag[k]);
                        }
                        for k in 0..n {
                            rhs[lu.cols[k] as usize] = x[k];
                        }
                    }
                }

                fn core_push(
                    core: &mut Core, kind: Kind, at: usize, pivot: f64, a: &[f64], b: &[f64],
                ) -> bool {
                    core_push_at(core, kind, at, at, pivot, a, b)
                }

                fn core_push_at(
                    core: &mut Core, kind: Kind, at: usize, aux: usize,
                    pivot: f64, a: &[f64], b: &[f64],
                ) -> bool {
                    let before = a.len();
                    if before > MAX_VARS || core.steps.len() >= REFACTOR {
                        return false;
                    }
                    let shape_ok = match kind {
                        Kind::Border => at == before && before < MAX_VARS && b.len() == before,
                        Kind::Shrink => at < before && aux < before && b.is_empty(),
                        Kind::Column | Kind::Row => at < before && b.is_empty(),
                    };
                    if !shape_ok || !pivot.is_finite() || pivot.abs() <= PIVOT {
                        return false;
                    }
                    let begin = core.entries.len();
                    for (i, &v) in a.iter().enumerate() {
                        if !v.is_finite() {
                            core.entries.truncate(begin);
                            return false;
                        }
                        if v != 0.0 && (kind == Kind::Border || i != at) {
                            core.entries.push(Entry { i: i as u16, a: v });
                        }
                    }
                    let split = core.entries.len() as u32;
                    for (i, &v) in b.iter().enumerate() {
                        if !v.is_finite() {
                            core.entries.truncate(begin);
                            return false;
                        }
                        if v != 0.0 {
                            core.entries.push(Entry { i: i as u16, a: v });
                        }
                    }
                    core.steps.push(Eta {
                        kind,
                        at: at as u16,
                        aux: aux as u16,
                        pivot,
                        begin: begin as u32,
                        split,
                        end: core.entries.len() as u32,
                    });
                    true
                }

                fn core_solve(
                    core: &Core, x: &mut [f64], dim: usize, tr: bool,
                    banks: &[SparseLu], tmp: &mut [f64],
                ) {
                    debug_assert!(dim <= MAX_VARS);
                    debug_assert!(x.len() >= MAX_VARS && tmp.len() >= MAX_VARS);
                    #[cfg(test)]
                    if let Some(i) = core.bank {
                        if tmp.first().is_some_and(|v| v.is_nan()) {
                            w29_stage2_tests::check_lu_fixture(&banks[i]);
                        }
                    }
                    if core.steps.is_empty() {
                        if let Some(i) = core.bank {
                            debug_assert_eq!(banks[i].diag.len(), dim);
                            lu_solve(&banks[i], &mut x[..dim], tr, tmp);
                        }
                        return;
                    }
                    solve_steps(core, x, dim, tr, banks, tmp);
                }

                fn solve_steps(
                    core: &Core, x: &mut [f64], dim: usize, tr: bool,
                    banks: &[SparseLu], tmp: &mut [f64],
                ) {
                    let mut border_value = [0.0; REFACTOR];
                    let mut d = dim;
                    for j in (0..core.steps.len()).rev() {
                        let e = core.steps[j];
                        let at = e.at as usize;
                        let a = &core.entries[e.begin as usize..e.split as usize];
                        let b = &core.entries[e.split as usize..e.end as usize];
                        match (e.kind, tr) {
                            (Kind::Shrink, _) => {
                                let insert = if tr { at } else { e.aux as usize };
                                debug_assert!(d < MAX_VARS && insert <= d);
                                x[d] = 0.0;
                                x.swap(insert, d);
                                d += 1;
                                if tr {
                                    x[at] = pivot_div(x[at] - dot(a, &x[..d]), e.pivot);
                                }
                            }
                            (Kind::Border, _) => {
                                d -= 1;
                                debug_assert_eq!(at, d);
                                let gather = if tr { a } else { b };
                                border_value[j] = pivot_div(x[d] - dot(gather, &x[..d]), e.pivot);
                            }
                            (Kind::Column, true) | (Kind::Row, false) => {
                                x[at] = pivot_div(x[at] - dot(a, &x[..d]), e.pivot);
                            }
                            _ => {}
                        }
                    }
                    if let Some(i) = core.bank {
                        debug_assert_eq!(banks[i].diag.len(), d);
                        lu_solve(&banks[i], &mut x[..d], tr, tmp);
                    }
                    let mut repair = x[..d].iter().copied().any(zero_sensitive);
                    for (j, e) in core.steps.iter().enumerate() {
                        let at = e.at as usize;
                        let a = &core.entries[e.begin as usize..e.split as usize];
                        let b = &core.entries[e.split as usize..e.end as usize];
                        match (e.kind, tr) {
                            (Kind::Shrink, _) => {
                                if !tr {
                                    let v = pivot_div(x[at], e.pivot);
                                    x[at] = v;
                                    repair |= zero_sensitive(v);
                                    solve_scatter(a, &mut x[..d], v, &mut repair);
                                }
                                d -= 1;
                                x.swap(if tr { e.aux as usize } else { at }, d);
                            }
                            (Kind::Border, _) => {
                                debug_assert_eq!(at, d);
                                let v = border_value[j];
                                solve_scatter(if tr { b } else { a }, &mut x[..d], v, &mut repair);
                                x[d] = v;
                                repair |= zero_sensitive(v);
                                d += 1;
                            }
                            (Kind::Column, false) | (Kind::Row, true) => {
                                let v = pivot_div(x[at], e.pivot);
                                x[at] = v;
                                repair |= zero_sensitive(v);
                                solve_scatter(a, &mut x[..d], v, &mut repair);
                            }
                            _ => {}
                        }
                    }
                    debug_assert_eq!(d, dim);
                }

                fn leave_set(tree: &mut LeaveTree, id: usize, value: f64) {
                    if id >= tree.active_base {
                        tree.resize_base((id + 1).next_power_of_two());
                        tree.score[id] = value;
                        tree.rebuild_winners();
                        return;
                    }
                    if tree.score[id] == value {
                        return;
                    }
                    tree.score[id] = value;
                    let mut at = (tree.active_base + id) >> 1;
                    while at != 0 {
                        let old = tree.winner[at];
                        let new = tree.best_child(at);
                        tree.winner[at] = new;
                        if old == new && new as usize != id {
                            break;
                        }
                        at >>= 1;
                    }
                }

                fn leave_rebuild(tree: &mut LeaveTree, e: &WorkEngine, rp: &[u16]) {
                    let n = e.x.len();
                    tree.resize_base((n + e.rows.len()).max(1).next_power_of_two());
                    tree.score.fill(0.0);
                    for &q in e.basic.iter() {
                        let q = q as usize;
                        tree.score[q] = basic_score(e, q);
                    }
                    for (i, &s) in e.surplus.iter().enumerate() {
                        if rp[i] == NO {
                            tree.score[n + i] = surplus_score(s);
                        }
                    }
                    tree.rebuild_winners();
                }

                fn intern(q: usize, e: &mut WorkEngine, t: &mut Temp) -> Result<u16, Failure> {
                    if t.local_mark.has(q) {
                        return Ok(t.local[q]);
                    }
                    let j = e.globals.len();
                    if j == MAX_VARS {
                        return Err(Failure::Cold);
                    }
                    t.map_local(q, j as u16);
                    t.col_cuts[j].clear();
                    e.globals.push(q as u16);
                    e.bounds.push(Bound::Free);
                    e.forced_by.push(NO);
                    e.upper.push(false);
                    e.x.push(0.0);
                    e.rc.push(1.0);
                    Ok(j as u16)
                }

                fn visit<V: View>(
                    v: &V, r: usize, frontier: Frontier, e: &mut WorkEngine, t: &mut Temp,
                ) -> Result<(), Failure> {
                    if !t.seen_checks.insert(r) {
                        return Ok(());
                    }
                    let check = Check::read(v, r);
                    let mut av = check.avail;
                    if av == 0 && check.odd {
                        return Err(Failure::Dead);
                    }
                    if e.checks.len() == MAX_ROWS {
                        return Err(Failure::Cold);
                    }
                    e.checks.push(check);
                    if av == 0 {
                        return Ok(());
                    }
                    let mut row = Row {
                        sites: [0; 10],
                        len: 0,
                        neg_pos: NO_NEG,
                        rhs: i8::from(check.odd),
                        check_id: check.id,
                    };
                    while av != 0 {
                        let bit = av.trailing_zeros() as usize;
                        av &= av - 1;
                        let q = v.site(r, bit);
                        if row.len == 10 {
                            return Err(Failure::Cold);
                        }
                        let j = intern(q, e, t)?;
                        row.sites[row.len as usize] = j;
                        row.len += 1;
                        if frontier != Frontier::None && t.bfs_sites.insert(q) {
                            if frontier == Frontier::Seed {
                                t.frontier.push(q as u16);
                            } else {
                                t.next.push(q as u16);
                            }
                        }
                    }
                    if !check.odd && row.len == 1 {
                        let j = row.sites[0] as usize;
                        e.bounds[j] = Bound::ForcedZero;
                        e.forced_by[j] = e.forced_by[j].min(check.id);
                        return Ok(());
                    }
                    let mut installed = 0;
                    let mut p = if t.head_mark.has(r) { t.head[r] } else { NO };
                    while p != NO {
                        let old = &e.rows[p as usize];
                        if old.rhs == row.rhs && old.len == row.len
                            && old.sites[..old.len as usize] == row.sites[..row.len as usize]
                        {
                            installed |= if old.rhs == 1 { ODD_BIT } else { 1u16 << old.neg_pos };
                        }
                        p = t.link[p as usize];
                    }
                    t.families.push(Family { row, installed });
                    Ok(())
                }

                fn visit_word<V: View>(
                    v: &V, wi: usize, e: &mut WorkEngine, t: &mut Temp,
                ) -> Result<(), Failure> {
                    let mut bits = v.syndrome_word(wi);
                    while bits != 0 {
                        let r = (wi << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        visit(v, r, Frontier::Seed, e, t)?;
                    }
                    Ok(())
                }

                fn separate(e: &mut WorkEngine, t: &mut Temp) -> usize {
                    let before = e.rows.len();
                    #[cfg(test)]
                    let mut tree_grew = false;
                    for family in t.families.iter_mut() {
                        if e.rows.len() == MAX_ROWS {
                            break;
                        }
                        let mut row = family.row;
                        if row.rhs == 1 && family.installed & ODD_BIT != 0 {
                            continue;
                        }
                        let mut sum = 0.0;
                        let mut maximum = f64::NEG_INFINITY;
                        let mut at = 0;
                        for p in 0..row.len as usize {
                            let x = e.x[row.sites[p] as usize];
                            sum += x;
                            if x > maximum {
                                maximum = x;
                                at = p;
                            }
                        }
                        if row.rhs == 1 {
                            if sum >= 1.0 - FEAS {
                                continue;
                            }
                            family.installed |= ODD_BIT;
                        } else {
                            let bit = 1u16 << at;
                            if 2.0 * maximum - sum <= FEAS || family.installed & bit != 0 {
                                continue;
                            }
                            row.neg_pos = at as u8;
                            family.installed |= bit;
                        }
                        let i = e.rows.len();
                        t.rp[i] = NO;
                        e.surplus.push(row.dot(&e.x) - f64::from(row.rhs));
                        e.w.push(0.0);
                        e.rows.push(row);
                        index_pool_row(&mut t.col_cuts, e, i);
                        #[cfg(test)]
                        {
                            tree_grew |= e.x.len() + i >= t.leave_tree.active_base;
                        }
                        leave_set(&mut t.leave_tree, e.x.len() + i, surplus_score(e.surplus[i]));
                    }
                    #[cfg(test)]
                    if tree_grew {
                        w29_stage2_tests::check_separate_rebuild(e, t);
                    }
                    e.rows.len() - before
                }

                fn primal(e: &mut WorkEngine, t: &mut Temp, banks: &[SparseLu]) -> bool {
                    for q in 0..e.x.len() {
                        e.x[q] = if t.cp[q] == NO { e.bounds[q].value(e.upper[q]) } else { 0.0 };
                    }
                    let k = e.basic.len();
                    for (j, &r) in e.active.iter().enumerate() {
                        let row = &e.rows[r as usize];
                        t.a[j] = f64::from(row.rhs) - row.dot(&e.x);
                    }
                    core_solve(&e.core, &mut t.a, k, false, banks, &mut t.permutation);
                    for (j, &q) in e.basic.iter().enumerate() {
                        if !t.a[j].is_finite() {
                            return false;
                        }
                        e.x[q as usize] = t.a[j];
                    }
                    for (i, row) in e.rows.iter().enumerate() {
                        let s = row.dot(&e.x) - f64::from(row.rhs);
                        if !s.is_finite() || (t.rp[i] != NO && s.abs() > DUAL) {
                            return false;
                        }
                        e.surplus[i] = if t.rp[i] == NO { s } else { 0.0 };
                    }
                    leave_rebuild(&mut t.leave_tree, e, &t.rp);
                    true
                }

                fn tighten(e: &mut WorkEngine, t: &mut Temp, banks: &[SparseLu]) -> bool {
                    for q in 0..e.x.len() {
                        if t.cp[q] == NO && e.x[q] != e.bounds[q].value(e.upper[q]) {
                            return primal(e, t, banks);
                        }
                    }
                    leave_rebuild(&mut t.leave_tree, e, &t.rp);
                    true
                }

                fn refresh(e: &mut WorkEngine, t: &mut Temp, banks: &[SparseLu]) -> bool {
                    if !primal(e, t, banks) {
                        return false;
                    }
                    let k = e.basic.len();
                    t.a[..k].fill(1.0);
                    core_solve(&e.core, &mut t.a, k, true, banks, &mut t.permutation);
                    e.w.fill(0.0);
                    e.rc.fill(1.0);
                    for (j, &r) in e.active.iter().enumerate() {
                        let w = t.a[j];
                        if !w.is_finite() || w < -DUAL {
                            return false;
                        }
                        e.w[r as usize] = w;
                        let row = &e.rows[r as usize];
                        for p in 0..row.len as usize {
                            e.rc[row.sites[p] as usize] -= row.sign(p) * w;
                        }
                    }
                    for (q, &rc) in e.rc.iter().enumerate() {
                        if !rc.is_finite() {
                            return false;
                        }
                        if t.cp[q] != NO {
                            if rc.abs() > DUAL {
                                return false;
                            }
                        } else if e.bounds[q] == Bound::Free
                            && ((!e.upper[q] && rc < -DUAL) || (e.upper[q] && rc > DUAL))
                        {
                            return false;
                        }
                    }
                    true
                }

                fn prepare<V: View>(
                    v: &V, e: &mut WorkEngine, t: &mut Temp, banks: &[SparseLu],
                    warm: bool, max_hops: usize,
                ) -> Result<(), Failure> {
                    let suffix;
                    if warm {
                        if !prefix(v, e, &mut t.new_ones) {
                            return Err(Failure::Cold);
                        }
                        suffix = e.prefix.len();
                        let added = suffix != v.selected_len();
                        for &c in e.checks.iter() {
                            if !c.extends(v, &t.new_ones, added) {
                                return Err(Failure::Cold);
                            }
                        }
                        for (j, &q) in e.globals.iter().enumerate() {
                            let q = q as usize;
                            e.bounds[j] = descendant(e.bounds[j], v.free(q), t.new_ones.has(q))?;
                            if e.bounds[j] != Bound::ForcedZero {
                                e.forced_by[j] = NO;
                            }
                        }
                    } else {
                        e.clear();
                        suffix = v.selected_len();
                    }
                    t.old_checks.copy_from(&e.checks);
                    e.checks.clear();
                    t.begin_locals();
                    for (j, &q) in e.globals.iter().enumerate() {
                        t.map_local(q as usize, j as u16);
                    }
                    let indexed_rows = e.rows.len();
                    t.index_cuts(e);
                    t.bfs_sites.next();
                    t.seen_checks.next();
                    t.frontier.clear();
                    t.next.clear();
                    t.families.clear();

                    if let Some(mut words) = v.nonempty_words() {
                        while words != 0 {
                            let wi = words.trailing_zeros() as usize;
                            words &= words - 1;
                            visit_word(v, wi, e, t)?;
                        }
                    } else {
                        for wi in 0..v.words() {
                            visit_word(v, wi, e, t)?;
                        }
                    }
                    let hops = max_hops.clamp(1, 2);
                    for hop in 0..hops {
                        t.next.clear();
                        let frontier = if hop + 1 < hops { Frontier::Next } else { Frontier::None };
                        for i in 0..t.frontier.len() {
                            let q = t.frontier[i] as usize;
                            for j in 0..v.degree(q) {
                                let r = v.incident(q, j);
                                if !v.odd(r) {
                                    visit(v, r, frontier, e, t)?;
                                }
                            }
                        }
                        std::mem::swap(&mut t.frontier, &mut t.next);
                    }
                    for i in 0..t.old_checks.len() {
                        let r = t.old_checks[i].id as usize;
                        visit(v, r, Frontier::None, e, t)?;
                    }
                    for i in suffix..v.selected_len() {
                        let q = v.selected(i);
                        for j in 0..v.degree(q) {
                            visit(v, v.incident(q, j), Frontier::None, e, t)?;
                        }
                    }
                    t.families.sort_unstable_by_key(|f| f.row.check_id);
                    for i in indexed_rows..e.rows.len() {
                        index_pool_row(&mut t.col_cuts, e, i);
                    }
                    t.maps(e);
                    if !tighten(e, t, banks) {
                        return Err(Failure::Cold);
                    }
                    separate(e, t);
                    e.prefix.clear();
                    for i in 0..v.selected_len() {
                        e.prefix.push(v.selected(i) as u16);
                    }
                    Ok(())
                }

                fn direction(e: &WorkEngine, t: &mut Temp, banks: &[SparseLu], l: Leaving) -> bool {
                    let n = e.x.len();
                    let k = e.basic.len();
                    for i in t.direction_rows.iter() {
                        t.direction[i] = 0.0;
                    }
                    t.direction_rows.clear();
                    if l.id < n {
                        t.a[..k].fill(0.0);
                        t.a[t.cp[l.id] as usize] = -l.sign;
                    } else {
                        let i = l.id - n;
                        t.put_direction(i, 1.0);
                        e.rows[i].project(&t.cp, -1.0, &mut t.a[..k]);
                    }
                    core_solve(&e.core, &mut t.a, k, true, banks, &mut t.permutation);
                    for (j, &r) in e.active.iter().enumerate() {
                        let d = t.a[j];
                        if !d.is_finite() {
                            return false;
                        }
                        t.put_direction(r as usize, d);
                    }
                    true
                }

                fn bfrt_select(
                    v: &mut [Candidate], n: usize, mut gap: f64,
                ) -> Option<(usize, usize)> {
                    if v.is_empty() {
                        return None;
                    }
                    let mut best = 0;
                    for j in 1..v.len() {
                        if candidate_cmp(&v[j], &v[best]).is_lt() {
                            best = j;
                        }
                    }
                    if v[best].id >= n || v[best].repair >= gap {
                        v.swap(0, best);
                        return Some((v[0].id, 0));
                    }
                    let mut done = 0;
                    for window in [8usize, 32, 128, usize::MAX] {
                        let width = window.min(v.len() - done);
                        let end = done + width;
                        if end < v.len() {
                            v[done..].select_nth_unstable_by(width - 1, candidate_cmp);
                        }
                        v[done..end].sort_unstable_by(candidate_cmp);
                        for (i, c) in v[done..end].iter().enumerate() {
                            if c.id >= n || c.repair >= gap {
                                return Some((c.id, done + i));
                            }
                            gap -= c.repair;
                        }
                        if end == v.len() {
                            break;
                        }
                        done = end;
                    }
                    None
                }

                fn bfrt(e: &WorkEngine, t: &mut Temp, gap: f64) -> Option<(usize, usize)> {
                    let n = e.x.len();
                    t.candidates.clear();
                    for q in t.priced.iter() {
                        t.price[q] = 0.0;
                    }
                    t.priced.clear();
                    for i in t.direction_rows.iter() {
                        let d = t.direction[i];
                        if d != 0.0 {
                            let row = &e.rows[i];
                            for p in 0..row.len as usize {
                                let q = row.sites[p] as usize;
                                t.priced.insert(q);
                                t.price[q] += row.sign(p) * d;
                            }
                        }
                    }
                    for q in t.priced.iter() {
                        if t.cp[q] == NO && e.bounds[q] == Bound::Free {
                            let sign = if e.upper[q] { -1.0 } else { 1.0 };
                            candidate(&mut t.candidates, q, sign * t.price[q], sign * e.rc[q]);
                        }
                    }
                    for &r in e.active.iter() {
                        let i = r as usize;
                        candidate(&mut t.candidates, n + i, -t.direction[i], e.w[i]);
                    }
                    bfrt_select(&mut t.candidates[..], n, gap)
                }

                fn fill_eta_column(
                    rows: &[Row], rp: &[u16], cuts: &PoolSet, q: u16, out: &mut [f64],
                ) {
                    out.fill(0.0);
                    for i in cuts.iter() {
                        if i >= rows.len() {
                            break;
                        }
                        let h = rp[i];
                        if h != NO {
                            out[h as usize] = rows[i].coefficient(q);
                        }
                    }
                }

                fn eta_projected_product(row: &Row, cp: &[u16], a: &[f64]) -> f64 {
                    let mut terms = [(0_u16, 0_u8); 10];
                    let mut len = 0;
                    for p in 0..row.len as usize {
                        let h = cp[row.sites[p] as usize];
                        if h != NO {
                            terms[len] = (h, p as u8);
                            len += 1;
                        }
                    }
                    let terms = &mut terms[..len];
                    terms.sort_unstable();
                    let mut product = 0.0;
                    for (i, &(h, p)) in terms.iter().enumerate() {
                        if i + 1 < terms.len() && terms[i + 1].0 == h {
                            continue;
                        }
                        product += a[h as usize] * row.sign(p as usize);
                    }
                    product
                }

                fn eta_image(
                    e: &mut WorkEngine, t: &mut Temp, banks: &[SparseLu],
                    leave: usize, enter: usize,
                ) -> Option<f64> {
                    let n = e.x.len();
                    let k = e.basic.len();
                    if enter < n {
                        fill_eta_column(
                            &e.rows, &t.rp, &t.col_cuts[enter], enter as u16, &mut t.a[..k],
                        );
                    } else {
                        t.a[..k].fill(0.0);
                        t.a[t.rp[enter - n] as usize] = -1.0;
                    }
                    core_solve(&e.core, &mut t.a, k, false, banks, &mut t.permutation);
                    for &a in &t.a[..k] {
                        if !a.is_finite() {
                            return None;
                        }
                    }
                    if leave < n {
                        let h = t.cp[leave] as usize;
                        let p = t.a[h];
                        if !p.is_finite() || p.abs() <= PIVOT {
                            return None;
                        }
                        let ok = if enter < n {
                            core_push(&mut e.core, Kind::Column, h, p, &t.a[..k], &[])
                        } else {
                            let rpos = t.rp[enter - n] as usize;
                            core_push_at(&mut e.core, Kind::Shrink, h, rpos, p, &t.a[..k], &[])
                        };
                        return ok.then_some(p);
                    }
                    let i = leave - n;
                    let p = if enter < n {
                        let row = &e.rows[i];
                        let product = eta_projected_product(row, &t.cp, &t.a[..k]);
                        row.coefficient(enter as u16) - product
                    } else {
                        -t.direction[enter - n]
                    };
                    if !p.is_finite() || p.abs() <= PIVOT {
                        if enter < n {
                            e.rows[i].project(&t.cp, 1.0, &mut t.b[..k]);
                        }
                        return None;
                    }
                    for (j, &r) in e.active.iter().enumerate() {
                        t.b[j] = -t.direction[r as usize];
                    }
                    let ok = if enter < n {
                        core_push(&mut e.core, Kind::Border, k, p, &t.a[..k], &t.b[..k])
                    } else {
                        let h = t.rp[enter - n] as usize;
                        core_push(&mut e.core, Kind::Row, h, p, &t.b[..k], &[])
                    };
                    ok.then_some(p)
                }

                fn primal_step(
                    e: &mut WorkEngine, t: &mut Temp, banks: &[SparseLu],
                    l: Leaving, enter: usize, flips: usize, changed: &mut VarSet,
                ) -> bool {
                    let n = e.x.len();
                    let k = e.basic.len();
                    t.flip_delta[..k].fill(0.0);
                    for j in 0..flips {
                        let q = t.candidates[j].id;
                        let value = e.bounds[q].value(!e.upper[q]);
                        let dx = value - e.x[q];
                        for i in t.col_cuts[q].iter() {
                            let h = t.rp[i];
                            if h != NO {
                                let row = &e.rows[i];
                                for p in 0..row.len as usize {
                                    if row.sites[p] as usize == q {
                                        t.flip_delta[h as usize] -= row.sign(p) * dx;
                                    }
                                }
                            }
                        }
                        if !put_x(&mut e.x[..], q, value, changed) {
                            return false;
                        }
                    }
                    if flips != 0 {
                        core_solve(&e.core, &mut t.flip_delta, k, false, banks, &mut t.permutation);
                    }
                    let Some(pivot) = eta_image(e, t, banks, l.id, enter) else { return false };
                    let target = if l.id < n { e.bounds[l.id].value(l.sign < 0.0) } else { 0.0 };
                    let step = if l.id < n {
                        let h = t.cp[l.id] as usize;
                        ((e.x[l.id] - target) + t.flip_delta[h]) / pivot
                    } else {
                        let row = &e.rows[l.id - n];
                        let mut s = row.dot(&e.x) - f64::from(row.rhs);
                        if flips != 0 {
                            for p in 0..row.len as usize {
                                let h = t.cp[row.sites[p] as usize];
                                if h != NO {
                                    s += row.sign(p) * t.flip_delta[h as usize];
                                }
                            }
                        }
                        -s / pivot
                    };
                    if !step.is_finite() {
                        return false;
                    }
                    for j in 0..k {
                        let q = e.basic[j] as usize;
                        let trial = e.x[q] + (t.flip_delta[j] - t.a[j] * step);
                        let value = if q == l.id {
                            if !trial.is_finite() || (trial - target).abs() > DUAL {
                                return false;
                            }
                            target
                        } else {
                            trial
                        };
                        if !put_x(&mut e.x[..], q, value, changed) {
                            return false;
                        }
                    }
                    if enter < n {
                        let value = e.x[enter] + step;
                        if !put_x(&mut e.x[..], enter, value, changed) {
                            return false;
                        }
                    }
                    true
                }

                fn exchange_members(e: &mut WorkEngine, t: &mut Temp, leave: usize, enter: usize) {
                    let n = e.x.len();
                    match (leave < n, enter < n) {
                        (false, true) => {
                            let i = leave - n;
                            t.rp[i] = e.active.len() as u16;
                            t.cp[enter] = e.basic.len() as u16;
                            e.active.push(i as u16);
                            e.basic.push(enter as u16);
                        }
                        (false, false) => {
                            let i = leave - n;
                            let r = enter - n;
                            let h = t.rp[r];
                            e.active[h as usize] = i as u16;
                            t.rp[r] = NO;
                            t.rp[i] = h;
                        }
                        (true, true) => {
                            let h = t.cp[leave];
                            e.basic[h as usize] = enter as u16;
                            t.cp[leave] = NO;
                            t.cp[enter] = h;
                        }
                        (true, false) => {
                            let r = enter - n;
                            let cpos = t.cp[leave] as usize;
                            let rpos = t.rp[r] as usize;
                            e.basic.swap_remove(cpos);
                            e.active.swap_remove(rpos);
                            t.cp[leave] = NO;
                            t.rp[r] = NO;
                            if cpos < e.basic.len() {
                                t.cp[e.basic[cpos] as usize] = cpos as u16;
                            }
                            if rpos < e.active.len() {
                                t.rp[e.active[rpos] as usize] = rpos as u16;
                            }
                        }
                    }
                }

                fn finish_primal(
                    e: &mut WorkEngine, t: &mut Temp, leave: usize, enter: usize,
                    mut changed: VarSet,
                ) -> bool {
                    let n = e.x.len();
                    let mut rows = PoolSet::empty();
                    for q in changed.iter() {
                        rows.include(&t.col_cuts[q]);
                    }
                    if leave < n { changed.insert(leave); } else { rows.insert(leave - n); }
                    if enter < n { changed.insert(enter); } else { rows.insert(enter - n); }
                    for q in changed.iter() {
                        if !e.x[q].is_finite() {
                            return false;
                        }
                        let score = if t.cp[q] == NO {
                            if e.x[q] != e.bounds[q].value(e.upper[q]) {
                                return false;
                            }
                            0.0
                        } else {
                            basic_score(e, q)
                        };
                        leave_set(&mut t.leave_tree, q, score);
                    }
                    for i in rows.iter() {
                        let row = &e.rows[i];
                        let s = row.dot(&e.x) - f64::from(row.rhs);
                        if !s.is_finite() || (t.rp[i] != NO && s.abs() > DUAL) {
                            return false;
                        }
                        if t.rp[i] == NO {
                            e.surplus[i] = s;
                            leave_set(&mut t.leave_tree, n + i, surplus_score(s));
                        } else {
                            e.surplus[i] = 0.0;
                            leave_set(&mut t.leave_tree, n + i, 0.0);
                        }
                    }
                    true
                }

                fn dual_step(e: &mut WorkEngine, t: &Temp, leave: usize, enter: usize) -> bool {
                    let n = e.x.len();
                    let (numerator, denominator) = if enter < n {
                        (e.rc[enter], t.price[enter])
                    } else {
                        let i = enter - n;
                        (-e.w[i], t.direction[i])
                    };
                    if !denominator.is_finite() || denominator.abs() <= PIVOT {
                        return false;
                    }
                    let theta = numerator / denominator;
                    if !theta.is_finite() {
                        return false;
                    }
                    for i in t.direction_rows.iter() {
                        let w = e.w[i] + theta * t.direction[i];
                        if !w.is_finite() || w < -DUAL {
                            return false;
                        }
                        if t.rp[i] == NO {
                            if w.abs() > DUAL {
                                return false;
                            }
                            e.w[i] = 0.0;
                        } else {
                            e.w[i] = w;
                        }
                    }
                    let mut columns = t.priced.iter();
                    if leave < n {
                        columns = columns.including(leave);
                    }
                    for q in columns {
                        let rc = if t.priced.has(q) {
                            e.rc[q] - theta * t.price[q]
                        } else {
                            e.rc[q]
                        };
                        if !rc.is_finite() {
                            return false;
                        }
                        if t.cp[q] != NO {
                            if rc.abs() > DUAL {
                                return false;
                            }
                        } else if e.bounds[q] == Bound::Free
                            && ((!e.upper[q] && rc < -DUAL) || (e.upper[q] && rc > DUAL))
                        {
                            return false;
                        }
                        e.rc[q] = rc;
                    }
                    true
                }

                fn refactor(
                    e: &mut WorkEngine, t: &mut Temp, banks: &mut [SparseLu], private: usize,
                ) -> bool {
                    if e.basic.is_empty() {
                        e.core.clear();
                    } else {
                        if !factor(&mut banks[private], e, &t.cp, &mut t.factor) {
                            return false;
                        }
                        e.core.clear();
                        e.core.bank = Some(private);
                    }
                    refresh(e, t, banks)
                }

                fn exchange(
                    e: &mut WorkEngine, t: &mut Temp, banks: &mut [SparseLu], private: usize,
                    l: Leaving, enter: usize, flips: usize,
                ) -> bool {
                    let n = e.x.len();
                    let mut changed = VarSet::empty();
                    let incremental = e.core.steps.len() + 1 < REFACTOR
                        && primal_step(e, t, banks, l, enter, flips, &mut changed);
                    for c in &t.candidates[..flips] {
                        e.upper[c.id] = !e.upper[c.id];
                    }
                    if l.id < n {
                        e.upper[l.id] = l.sign < 0.0;
                    }
                    exchange_members(e, t, l.id, enter);
                    if incremental && finish_primal(e, t, l.id, enter, changed)
                        && dual_step(e, t, l.id, enter)
                    {
                        return true;
                    }
                    refactor(e, t, banks, private)
                }

                fn reset_basis(e: &mut WorkEngine, t: &mut Temp) {
                    e.active.clear();
                    e.basic.clear();
                    e.core.clear();
                    e.upper.fill(false);
                    e.w.fill(0.0);
                    e.rc.fill(1.0);
                    for q in 0..e.x.len() {
                        e.x[q] = e.bounds[q].value(false);
                    }
                    for (i, row) in e.rows.iter().enumerate() {
                        e.surplus[i] = row.dot(&e.x) - f64::from(row.rhs);
                    }
                    t.maps(e);
                    leave_rebuild(&mut t.leave_tree, e, &t.rp);
                }

                fn build_rows(
                    cert: &mut Q20Certificate, e: &WorkEngine, weights: &[f64], rows: &PoolSet,
                ) {
                    for q in cert.written.iter() {
                        if q < cert.load.len() {
                            cert.load[q] = 0;
                        }
                    }
                    cert.written.clear();
                    cert.load.resize(e.x.len(), 0);
                    cert.rhs = 0;
                    cert.checks.clear();
                    for i in rows.iter() {
                        let w = weights[i];
                        if !w.is_finite() || w <= 0.0 {
                            continue;
                        }
                        let a = quantize_q20(w);
                        if a > 0 {
                            cert.record_row(&e.rows[i], a);
                        }
                    }
                }

                fn build_active(cert: &mut Q20Certificate, e: &WorkEngine) {
                    let mut rows = PoolSet::empty();
                    for &r in e.active.iter() {
                        rows.insert(r as usize);
                    }
                    build_rows(cert, e, &e.w, &rows);
                }

                fn build_direction(cert: &mut Q20Certificate, e: &WorkEngine, t: &Temp) {
                    build_rows(cert, e, &t.direction, &t.direction_rows);
                }

                fn rank_positive(xs: &mut [i64], b: usize, rhs: i64) -> (i64, usize, i64, i64) {
                    let take = b.min(xs.len());
                    if take != 0 && take < xs.len() {
                        xs.select_nth_unstable_by(take - 1, |a, b| b.cmp(a));
                    }
                    let largest = &mut xs[..take];
                    largest.sort_unstable_by(|a, b| b.cmp(a));
                    let mut top = 0;
                    let mut k_min = 0;
                    let mut prev_sum = 0;
                    let mut last_a = 0;
                    for &a in largest.iter() {
                        if top < rhs {
                            prev_sum = top;
                            last_a = a;
                            k_min += 1;
                        }
                        top = add(top, a);
                    }
                    let cutoff = if b != 0 && b == take { largest[b - 1] } else { 0 };
                    let lb_q20 = if top < rhs {
                        i64::MAX
                    } else if rhs <= 0 || k_min == 0 || last_a <= 0 {
                        0
                    } else {
                        let frac = (((rhs - prev_sum) as i128 * Q_CERT as i128) / last_a as i128) as i64;
                        (k_min - 1) as i64 * Q_CERT + frac.clamp(0, Q_CERT)
                    };
                    (top, k_min, cutoff, lb_q20)
                }

                fn weights_mode(
                    e: &WorkEngine, cert: &Q20Certificate, t: &mut Temp, budget: Budget,
                    mode: Deduction, append_outside: impl FnOnce(&mut Temp),
                    free_count: impl FnOnce() -> usize,
                ) -> W29ChildProbeResult {
                    t.blocked.clear();
                    t.positive.clear();
                    if budget.effective < 0 {
                        return DEAD;
                    }
                    let any = matches!(mode, Deduction::Any(_) | Deduction::AnyLazy);
                    let mut rhs = cert.rhs;
                    let mut written_free = 0;
                    let mut least: Option<i64> = None;
                    for j in cert.written.iter() {
                        if j >= cert.load.len() {
                            break;
                        }
                        let a = cert.load[j];
                        match e.bounds[j] {
                            Bound::One => rhs = sub(rhs, a),
                            Bound::Free => {
                                if a > 0 {
                                    t.positive.push(a);
                                }
                                if any {
                                    written_free += 1;
                                    least = Some(least.map_or(a, |m| m.min(a)));
                                }
                            }
                            _ => {}
                        }
                    }
                    let b = budget.effective as usize;
                    let (top, k_min, cutoff, lb_q20) = rank_positive(&mut t.positive[..], b, rhs);
                    if top < rhs {
                        return DEAD;
                    }
                    let mut r = budget.result_with_lb(k_min, lb_q20);
                    if mode == Deduction::Off || r.outcome == W29Pp1Outcome::Prune {
                        return r;
                    }
                    let rejected = |a| rejects(b, top, cutoff, a, rhs);
                    let d = &t.pp1_domain;
                    if any {
                        if d.any_forced || least.is_some_and(rejected)
                            || (rejected(0) && (written_free < d.bound_free || match mode {
                                Deduction::Any(total) => d.view_free_local < total,
                                Deduction::AnyLazy => {
                                    written_free == d.bound_free && d.view_free_local < free_count()
                                }
                                _ => unreachable!(),
                            }))
                        {
                            r.outcome = W29Pp1Outcome::Blocked;
                        }
                        return r;
                    }

                    for j in d.forced.iter() {
                        t.blocked.push(e.globals[j]);
                    }
                    let zero = rejected(0);
                    let candidates = if zero { &d.free } else { &cert.written };
                    for j in candidates.iter() {
                        if j >= cert.load.len() {
                            break;
                        }
                        if e.bounds[j] == Bound::Free && rejected(cert.load[j]) {
                            t.blocked.push(e.globals[j]);
                        }
                    }
                    if zero {
                        append_outside(t);
                    }
                    if !t.blocked.is_empty() {
                        t.blocked.sort_unstable();
                        r.outcome = W29Pp1Outcome::Blocked;
                    }
                    r
                }

                fn evaluate<V: View>(
                    v: &V, e: &WorkEngine, cert: &Q20Certificate, t: &mut Temp,
                    budget: Budget, deduce: impl Into<Deduction>,
                ) -> W29ChildProbeResult {
                    let r = weights_mode(e, cert, t, budget, deduce.into(), |t| {
                        let n = v.n();
                        let words = n.div_ceil(64);
                        for w in 0..words {
                            let mut outside = v.pp1_free_word(w) & !t.local_word(w);
                            if w + 1 == words && n & 63 != 0 {
                                outside &= u64::MAX >> (64 - (n & 63));
                            }
                            while outside != 0 {
                                let q = (w << 6) + outside.trailing_zeros() as usize;
                                outside &= outside - 1;
                                t.blocked.push(q as u16);
                            }
                        }
                    }, || v.pp1_free_count());
                    checked(v, budget, r, &t.blocked)
                }

                fn index_certificate(s: &mut WarmSlot, n: usize) {
                    debug_assert!(n <= u16::MAX as usize + 1);
                    for &q in s.mapped_globals.iter() {
                        s.local_of[q as usize] = NO;
                    }
                    s.mapped_globals.clear();
                    for w in s.active_word_set.iter() {
                        s.active_words[w] = 0;
                    }
                    s.active_word_set.clear();
                    s.local_of.resize(n, NO);
                    s.active_words.resize(n.div_ceil(64), 0);
                    s.active_vars = s.certificate.written;
                    for (j, &q) in s.e.globals.iter().enumerate() {
                        s.local_of[q as usize] = j as u16;
                        s.mapped_globals.push(q);
                        if s.e.bounds[j] != Bound::Free {
                            s.active_vars.insert(j);
                        }
                    }
                    for j in s.active_vars.iter() {
                        if j >= s.e.globals.len() {
                            break;
                        }
                        let q = s.e.globals[j] as usize;
                        let w = q >> 6;
                        if s.active_words[w] == 0 {
                            s.active_word_set.insert(w);
                        }
                        s.active_words[w] |= 1u64 << (q & 63);
                    }
                }

                fn screen_bounds(
                    s: &WarmSlot, t: &mut Temp, budget: Budget, js: VarSet, full: bool,
                    free_at: impl Fn(usize) -> bool,
                    new_at: impl Fn(&Temp, usize) -> bool,
                    free_count: impl FnOnce() -> usize,
                ) -> Option<Screened> {
                    t.positive.clear();
                    let mut rhs = s.certificate.rhs;
                    let mut covered = 0;
                    let mut least: Option<i64> = None;
                    let mut free = VarSet::empty();
                    let mut forced = VarSet::empty();
                    let mut any_forced = false;
                    for j in js.iter() {
                        if j >= s.e.globals.len() {
                            break;
                        }
                        let q = s.e.globals[j] as usize;
                        let f = free_at(q);
                        covered += f as usize;
                        let a = s.certificate.load[j];
                        match descendant(s.e.bounds[j], f, new_at(t, q)) {
                            Err(Failure::Cold) => return None,
                            Err(Failure::Dead) => return Some(Screened::plain(DEAD)),
                            Ok(Bound::One) => rhs = sub(rhs, a),
                            Ok(Bound::Zero) => {}
                            Ok(Bound::ForcedZero) => {
                                any_forced = true;
                                if full { forced.insert(j); }
                            }
                            Ok(Bound::Free) => {
                                least = Some(least.map_or(a, |m| m.min(a)));
                                if a > 0 { t.positive.push(a); }
                                if full { free.insert(j); }
                            }
                        }
                    }
                    if budget.effective < 0 {
                        return Some(Screened::plain(DEAD));
                    }
                    let b = budget.effective as usize;
                    let (top, k_min, cutoff, lb_q20) = rank_positive(&mut t.positive[..], b, rhs);
                    if top < rhs {
                        return Some(Screened::plain(DEAD));
                    }
                    let mut p = Screened::plain(budget.result_with_lb(k_min, lb_q20));
                    if p.r.outcome == W29Pp1Outcome::Prune {
                        return Some(p);
                    }
                    let rejected = |a| rejects(b, top, cutoff, a, rhs);
                    let local_hit = any_forced || least.is_some_and(rejected);
                    if !full && local_hit {
                        p.r.outcome = W29Pp1Outcome::Blocked;
                        return Some(p);
                    }
                    let rest = rejected(0) && free_count() > covered;
                    if local_hit || rest {
                        p.r.outcome = W29Pp1Outcome::Blocked;
                    }
                    if full {
                        p.local_hits = forced;
                        p.zero_rest = rest;
                        for j in free.iter() {
                            if rejected(s.certificate.load[j]) {
                                p.local_hits.insert(j);
                            }
                        }
                    }
                    Some(p)
                }

                fn screen_report<V: View>(
                    v: &V, s: &WarmSlot, t: &mut Temp, budget: Budget, full: bool,
                ) -> Option<Screened> {
                    #[cfg(test)]
                    t.screen_mask.clear();
                    let mut visit = s.active_vars;
                    if !prefix_visit(v, &s.e, &mut t.new_ones, |q| s.include_new(&mut visit, q)) {
                        return None;
                    }
                    let added = s.e.prefix.len() != v.selected_len();
                    for &g in s.guards.iter() {
                        if !g.extends(v, &t.new_ones, added) {
                            return None;
                        }
                    }
                    let p = screen_bounds(
                        s, t, budget, visit, full,
                        |q| v.free(q), |t, q| t.new_ones.has(q), || v.pp1_free_count(),
                    )?;
                    #[cfg(test)]
                    if full {
                        p.words(s, |w| v.pp1_free_word(w), |w, mut bits| {
                            while bits != 0 {
                                let k = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                t.screen_mask.insert(w * 64 + k);
                            }
                        });
                        t.screen_mask.list(&mut t.blocked);
                        checked(v, budget, p.r, &t.blocked);
                    }
                    Some(p)
                }

                fn start<V: View>(
                    sc: &mut W29Pp1SimplexScratch, v: &V, warm: bool, max_hops: usize,
                ) -> Result<bool, Failure> {
                    if warm {
                        match prepare(v, &mut sc.work, &mut sc.temp, &sc.banks, true, max_hops) {
                            Ok(()) => {
                                sc.temp.pp1_domain = Domain::read(&sc.work, |q| v.free(q));
                                return Ok(true);
                            }
                            Err(Failure::Dead) => return Err(Failure::Dead),
                            Err(Failure::Cold) => {}
                        }
                    }
                    prepare(v, &mut sc.work, &mut sc.temp, &sc.banks, false, max_hops)?;
                    sc.temp.pp1_domain = Domain::read(&sc.work, |q| v.free(q));
                    Ok(false)
                }

                fn save<V: View>(
                    sc: &mut W29Pp1SimplexScratch, v: &V, depth: usize, tag: usize,
                ) {
                    let s = &mut sc.slots[depth % WARM_SLOTS];
                    s.e.copy_from(&sc.work);
                    s.certificate.copy_from(&sc.certificate);
                    index_certificate(s, v.n());
                    s.guards.clear();
                    for &r in s.certificate.checks.iter() {
                        s.guards.push(Check::read(v, r as usize));
                    }
                    for (j, &bound) in s.e.bounds.iter().enumerate() {
                        if bound == Bound::ForcedZero {
                            s.guards.push(Check::read(v, s.e.forced_by[j] as usize));
                        }
                    }
                    s.code_tag = tag;
                    s.depth = Some(depth);
                }

                fn solve<V: View>(
                    sc: &mut W29Pp1SimplexScratch, v: &V, budget: Budget,
                    left: &mut usize, private: usize, deduce: impl Into<Deduction>,
                ) -> W29ChildProbeResult {
                    let deduce = deduce.into();
                    let e = &mut sc.work;
                    let t = &mut sc.temp;
                    let cert = &mut sc.certificate;
                    let mut pivots = 0;
                    loop {
                        if pivots % 16 == 0 {
                            build_active(cert, e);
                            let skip = pivots == 0 && e.active.is_empty()
                                && budget.result(0).outcome != W29Pp1Outcome::Prune;
                            if !skip {
                                let r = evaluate(v, e, cert, t, budget, false);
                                if r.outcome == W29Pp1Outcome::Prune {
                                    return r;
                                }
                            }
                        }
                        let Some(l) = leaving(e, t) else {
                            if separate(e, t) != 0 {
                                continue;
                            }
                            break;
                        };
                        if *left == 0 || !direction(e, t, &sc.banks, l) {
                            break;
                        }
                        let Some((enter, flips)) = bfrt(e, t, l.gap) else {
                            build_direction(cert, e, t);
                            let ray = evaluate(v, e, cert, t, budget, deduce);
                            if ray.outcome != W29Pp1Outcome::Continue {
                                return ray;
                            }
                            build_active(cert, e);
                            let base = evaluate(v, e, cert, t, budget, deduce);
                            if base.outcome != W29Pp1Outcome::Continue || base.pp1_g2 <= ray.pp1_g2 {
                                return base;
                            }
                            build_direction(cert, e, t);
                            return evaluate(v, e, cert, t, budget, deduce);
                        };
                        *left -= 1;
                        pivots += 1;
                        if !exchange(e, t, &mut sc.banks, private, l, enter, flips) {
                            reset_basis(e, t);
                            return evaluate(v, e, cert, t, budget, deduce);
                        }
                    }
                    build_active(cert, e);
                    evaluate(v, e, cert, t, budget, deduce)
                }

                fn node_with_opts(
                    code: &CsrCode, state: &mut SearchState, sc: &mut W29Pp1SimplexScratch,
                    depth: usize, budget: Budget, rc_block: bool, max_hops: usize,
                    allow_parent_warm: bool, max_pivots: usize,
                ) -> (W29Pp1Outcome, i64) {
                    let tag = tag(code);
                    let private = sc.private_bank();
                    let mut warm = allow_parent_warm
                        && depth.checked_sub(1).is_some_and(|d| sc.restore(d, tag));
                    let mut remaining = max_pivots;
                    let mut changed = false;
                    let mut best_lb_q20 = 0i64;
                    for round in 0..2 {
                        let v = Live { code, state };
                        match start(sc, &v, warm, max_hops) {
                            Ok(_) => {}
                            Err(Failure::Dead) => return (checked(&v, budget, DEAD, &[]).outcome, i64::MAX),
                            Err(Failure::Cold) => return (changed_outcome(changed), best_lb_q20),
                        }
                        let report = solve(sc, &v, budget, &mut remaining, private, rc_block);
                        best_lb_q20 = best_lb_q20.max(report.lb_q20);
                        if report.outcome == W29Pp1Outcome::Prune {
                            return (report.outcome, i64::MAX);
                        }
                        if !rc_block || report.outcome == W29Pp1Outcome::Continue {
                            save(sc, &v, depth, tag);
                            return (changed_outcome(changed), best_lb_q20);
                        }
                        for &q in sc.temp.blocked.iter() {
                            let index = q as usize;
                            if state.free_mask[index >> 6] & (1u64 << (index & 63)) != 0 {
                                changed = true;
                                if !state.block_site_check_dead(code, index) {
                                    return (W29Pp1Outcome::Prune, i64::MAX);
                                }
                            }
                        }
                        warm = true;
                        if round == 1 {
                            let v = Live { code, state };
                            match start(sc, &v, true, max_hops) {
                                Err(Failure::Dead) => return (checked(&v, budget, DEAD, &[]).outcome, i64::MAX),
                                Err(Failure::Cold) => return (changed_outcome(changed), best_lb_q20),
                                Ok(true) => sc.certificate.load.resize(sc.work.x.len(), 0),
                                Ok(false) => build_active(&mut sc.certificate, &sc.work),
                            }
                            let r = evaluate(&v, &sc.work, &sc.certificate, &mut sc.temp, budget, false);
                            best_lb_q20 = best_lb_q20.max(r.lb_q20);
                            if r.outcome == W29Pp1Outcome::Prune {
                                return (r.outcome, i64::MAX);
                            }
                            save(sc, &v, depth, tag);
                        }
                    }
                    (changed_outcome(changed), best_lb_q20)
                }

                fn child_probe<V: View>(
                    v: &V, sc: &mut W29Pp1SimplexScratch, parent_depth: usize, tag: usize,
                    budget: Budget, mut mask: Option<&mut [u64]>, max_hops: usize,
                    limit: ChildLimit, pre_screen: Option<W29PreScreen>,
                ) -> W29ChildProbeResult {
                    let slot = parent_depth % WARM_SLOTS;
                    let s = &sc.slots[slot];
                    let full = mask.is_some() || cfg!(test);
                    let screened = if let Some(pre) = pre_screen.filter(|p| p.slot == slot && p.tag == tag) {
                        Some(pre.screened)
                    } else if s.matches(parent_depth, tag) {
                        screen_report(v, s, &mut sc.temp, budget, full)
                    } else {
                        None
                    };
                    if let Some(p) = screened.as_ref() {
                        if p.r.outcome == W29Pp1Outcome::Prune {
                            return p.r;
                        }
                    }
                    let mut left = limit.pivots(screened.as_ref());
                    if left == 0 {
                        if let Some(p) = screened {
                            p.apply(s, |w| v.pp1_free_word(w), mask);
                            return p.r;
                        }
                        return budget.result(0);
                    }

                    let private = sc.private_bank();
                    let warm = sc.restore(parent_depth, tag);
                    let mut result = match start(sc, v, warm, max_hops) {
                        Err(Failure::Dead) => return checked(v, budget, DEAD, &[]),
                        Err(Failure::Cold) => checked(v, budget, budget.result(0), &[]),
                        Ok(_) => {
                            let mode = if full { Deduction::List } else { Deduction::AnyLazy };
                            solve(sc, v, budget, &mut left, private, mode)
                        }
                    };
                    if result.outcome == W29Pp1Outcome::Prune {
                        return result;
                    }
                    if result.outcome == W29Pp1Outcome::Blocked {
                        if let Some(dst) = mask.as_deref_mut() {
                            for &q in sc.temp.blocked.iter() {
                                let q = q as usize;
                                if let Some(word) = dst.get_mut(q >> 6) {
                                    *word &= !(1u64 << (q & 63));
                                }
                            }
                        }
                    }
                    if let Some(p) = screened {
                        result.pp1_g2 = result.pp1_g2.min(p.r.pp1_g2);
                        result.lb_q20 = result.lb_q20.max(p.r.lb_q20);
                        if p.r.outcome == W29Pp1Outcome::Blocked {
                            p.apply(&sc.slots[slot], |w| v.pp1_free_word(w), mask);
                            result.outcome = W29Pp1Outcome::Blocked;
                        }
                    }
                    result
                }

                fn probe_paced<V: View>(
                    v: &V, sc: &mut W29Pp1SimplexScratch, parent_depth: usize, tag: usize,
                    budget: Budget, mask: Option<&mut [u64]>, max_hops: usize,
                    zero_child_pivots: bool, child_piv_pace: bool, pre_screen: Option<W29PreScreen>,
                ) -> W29ChildProbeResult {
                    child_probe(v, sc, parent_depth, tag, budget, mask, max_hops,
                        ChildLimit::Paced { zero: zero_child_pivots, pace: child_piv_pace }, pre_screen)
                }

                fn probe_upper<V: View>(
                    v: &V, sc: &mut W29Pp1SimplexScratch, parent_depth: usize, tag: usize,
                    budget: Budget, mask: Option<&mut [u64]>, max_hops: usize, max_child_pivots: usize,
                ) -> W29ChildProbeResult {
                    child_probe(v, sc, parent_depth, tag, budget, mask, max_hops,
                        ChildLimit::Upper(max_child_pivots), None)
                }
            }
        }
    };
}

pp1_tier!(tier_scalar, []);
#[cfg(target_arch = "x86_64")]
pp1_tier!(tier_popcnt, ["popcnt"]);
#[cfg(target_arch = "x86_64")]
pp1_tier!(tier_bmi2, ["popcnt,bmi1,bmi2"]);
#[cfg(target_arch = "x86_64")]
pp1_tier!(tier_avx2, ["avx2,bmi1,bmi2,popcnt"]);

#[allow(unused_imports)]
use tier_scalar::{
    bfrt, bfrt_select, direction, dual_step, eta_image, eta_projected_product, evaluate,
    exchange, exchange_members, finish_primal, intern, prepare, primal, primal_step,
    probe_paced, probe_upper, rank_positive, refactor, refresh, reset_basis, screen_bounds,
    screen_report, separate, tighten, visit, visit_word,
};

#[allow(dead_code)]
impl FactorWork {
    #[inline]
    fn link(&mut self, r: usize, c: usize, a: f64) {
        tier_scalar::link(self, r, c, a)
    }

    #[inline]
    fn unlink(&mut self, r: usize, slot: usize) {
        tier_scalar::unlink(self, r, slot)
    }

    #[inline]
    fn clear_line(&mut self, r: usize) {
        tier_scalar::clear_line(self, r)
    }

    #[inline]
    fn install(&mut self, r: usize) -> bool {
        tier_scalar::install(self, r)
    }

    #[inline]
    fn choose(&mut self) -> Option<PivotChoice> {
        tier_scalar::choose(self)
    }
}

#[allow(dead_code)]
impl SparseLu {
    #[inline]
    fn factor(&mut self, e: &WorkEngine, cpos: &[u16], f: &mut FactorWork) -> bool {
        tier_scalar::factor(self, e, cpos, f)
    }

    #[inline]
    fn factor_rows(
        &mut self, n: usize, f: &mut FactorWork, emit: impl FnMut(usize, &mut FactorWork),
    ) -> bool {
        tier_scalar::factor_rows(self, n, f, emit)
    }

    #[inline]
    fn solve(&self, rhs: &mut [f64], tr: bool, tmp: &mut [f64]) {
        tier_scalar::lu_solve(self, rhs, tr, tmp)
    }
}

#[allow(dead_code)]
impl Core {
    #[inline]
    fn push(&mut self, kind: Kind, at: usize, pivot: f64, a: &[f64], b: &[f64]) -> bool {
        tier_scalar::core_push(self, kind, at, pivot, a, b)
    }

    #[inline]
    fn push_at(
        &mut self, kind: Kind, at: usize, aux: usize, pivot: f64, a: &[f64], b: &[f64],
    ) -> bool {
        tier_scalar::core_push_at(self, kind, at, aux, pivot, a, b)
    }

    #[inline]
    fn solve(
        &self, x: &mut [f64], dim: usize, tr: bool, banks: &[SparseLu], tmp: &mut [f64],
    ) {
        tier_scalar::core_solve(self, x, dim, tr, banks, tmp)
    }

    #[inline]
    fn solve_steps(
        &self, x: &mut [f64], dim: usize, tr: bool, banks: &[SparseLu], tmp: &mut [f64],
    ) {
        tier_scalar::solve_steps(self, x, dim, tr, banks, tmp)
    }
}

#[allow(dead_code)]
impl LeaveTree {
    #[inline]
    fn set(&mut self, id: usize, value: f64) {
        tier_scalar::leave_set(self, id, value)
    }

    #[inline]
    fn rebuild(&mut self, e: &WorkEngine, rp: &[u16]) {
        tier_scalar::leave_rebuild(self, e, rp)
    }
}

#[allow(dead_code)]
impl Q20Certificate {
    #[inline]
    fn build_rows(&mut self, e: &WorkEngine, weights: &[f64], rows: PoolSet) {
        tier_scalar::build_rows(self, e, weights, &rows)
    }

    #[inline]
    fn build_active(&mut self, e: &WorkEngine) {
        tier_scalar::build_active(self, e)
    }

    #[inline]
    fn build_direction(&mut self, e: &WorkEngine, t: &Temp) {
        tier_scalar::build_direction(self, e, t)
    }
}

#[allow(dead_code)]
impl WarmSlot {
    #[inline]
    fn index_certificate(&mut self, n: usize) {
        tier_scalar::index_certificate(self, n)
    }
}

#[allow(dead_code)]
impl W29Pp1SimplexScratch {
    #[inline]
    fn start<V: View>(&mut self, v: &V, warm: bool, max_hops: usize) -> Result<bool, Failure> {
        tier_scalar::start(self, v, warm, max_hops)
    }

    #[inline]
    fn save<V: View>(&mut self, v: &V, depth: usize, tag: usize) {
        tier_scalar::save(self, v, depth, tag)
    }

    #[inline]
    fn solve<V: View>(
        &mut self, v: &V, budget: Budget, left: &mut usize, private: usize,
        deduce: impl Into<Deduction>,
    ) -> W29ChildProbeResult {
        tier_scalar::solve(self, v, budget, left, private, deduce)
    }
}

#[allow(dead_code)]
#[inline]
fn fill_eta_column(rows: &[Row], rp: &[u16], cuts: PoolSet, q: u16, out: &mut [f64]) {
    tier_scalar::fill_eta_column(rows, rp, &cuts, q, out)
}

#[allow(dead_code)]
#[inline]
fn weights_mode(
    e: &WorkEngine, cert: &Q20Certificate, t: &mut Temp, budget: Budget,
    mode: Deduction, append_outside: impl FnOnce(&mut Temp),
) -> W29ChildProbeResult {
    tier_scalar::weights_mode(e, cert, t, budget, mode, append_outside, || {
        unreachable!("AnyLazy needs the view's free-count callback")
    })
}

#[cfg(test)]
fn direction_ref(e: &WorkEngine, t: &mut Temp, banks: &[SparseLu], l: Leaving) -> bool {
    let n = e.x.len();
    let k = e.basic.len();
    t.direction[..e.rows.len()].fill(0.0);
    if l.id < n {
        t.a[..k].fill(0.0);
        t.a[t.cp[l.id] as usize] = -l.sign;
    } else {
        let i = l.id - n;
        t.direction[i] = 1.0;
        e.rows[i].project(&t.cp, -1.0, &mut t.a[..k]);
    }
    e.core.solve(&mut t.a, k, true, banks, &mut t.permutation);
    for (j, &r) in e.active.iter().enumerate() {
        if !t.a[j].is_finite() {
            return false;
        }
        t.direction[r as usize] = t.a[j];
    }
    true
}

#[cfg(test)]
fn bfrt_ref(e: &WorkEngine, t: &mut Temp, mut gap: f64) -> Option<(usize, usize)> {
    let n = e.x.len();
    t.candidates.clear();
    t.price[..n].fill(0.0);
    for (i, row) in e.rows.iter().enumerate() {
        let d = t.direction[i];
        if d != 0.0 {
            for p in 0..row.len as usize {
                t.price[row.sites[p] as usize] += row.sign(p) * d;
            }
        }
    }
    for q in 0..n {
        if t.cp[q] == NO && e.bounds[q] == Bound::Free {
            let sign = if e.upper[q] { -1.0 } else { 1.0 };
            candidate(&mut t.candidates, q, sign * t.price[q], sign * e.rc[q]);
        }
    }
    for &r in e.active.iter() {
        let i = r as usize;
        candidate(&mut t.candidates, n + i, -t.direction[i], e.w[i]);
    }
    t.candidates.sort_unstable_by(candidate_cmp);
    for (j, c) in t.candidates.iter().enumerate() {
        if c.id >= n || c.repair >= gap {
            return Some((c.id, j));
        }
        gap -= c.repair;
    }
    None
}

#[cfg(test)]
fn dense_evaluate_weights(
    e: &WorkEngine, cert: &Q20Certificate, t: &mut Temp, budget: Budget,
    deduce: bool, append_outside: impl FnOnce(&mut Temp),
) -> W29ChildProbeResult {
    t.blocked.clear();
    t.positive.clear();
    if budget.effective < 0 {
        return DEAD;
    }
    let mut rhs = cert.rhs;
    for (j, &a) in cert.load.iter().enumerate() {
        match e.bounds[j] {
            Bound::One => rhs = sub(rhs, a),
            Bound::Free if a > 0 => t.positive.push(a),
            _ => {}
        }
    }
    t.positive.sort_unstable_by(|a, b| b.cmp(a));
    let b = budget.effective as usize;
    let mut top = 0;
    let mut k_min = 0;
    let mut prev_sum = 0;
    let mut last_a = 0;
    for &a in t.positive.iter().take(b) {
        if top < rhs {
            prev_sum = top;
            last_a = a;
            k_min += 1;
        }
        top = add(top, a);
    }
    if top < rhs {
        return DEAD;
    }
    let lb_q20 = if rhs <= 0 || k_min == 0 || last_a <= 0 {
        0
    } else {
        let frac = (((rhs - prev_sum) as i128 * Q_CERT as i128) / last_a as i128) as i64;
        (k_min - 1) as i64 * Q_CERT + frac.clamp(0, Q_CERT)
    };
    let mut result = budget.result_with_lb(k_min, lb_q20);
    if !deduce || result.outcome == W29Pp1Outcome::Prune {
        return result;
    }
    let cutoff = b.checked_sub(1).and_then(|i| t.positive.get(i)).copied().unwrap_or(0);
    for (j, &q) in e.globals.iter().enumerate() {
        if e.bounds[j] == Bound::ForcedZero
            || (e.bounds[j] == Bound::Free && rejects(b, top, cutoff, cert.load[j], rhs))
        {
            t.blocked.push(q);
        }
    }
    if rejects(b, top, cutoff, 0, rhs) {
        append_outside(t);
    }
    if !t.blocked.is_empty() {
        t.blocked.sort_unstable();
        result.outcome = W29Pp1Outcome::Blocked;
    }
    result
}

#[cfg(test)]
fn evaluate_weights(
    e: &WorkEngine, cert: &Q20Certificate, t: &mut Temp, budget: Budget,
    deduce: bool, append_outside: impl FnOnce(&mut Temp),
) -> W29ChildProbeResult {
    if deduce {
        t.pp1_domain = Domain::read(e, |_| false);
    }
    weights_mode(e, cert, t, budget, deduce.into(), append_outside)
}

#[cfg(test)]
fn screen_child<V: View>(
    v: &V, s: &WarmSlot, t: &mut Temp, budget: Budget, u_br: Option<&mut [u64]>,
) -> Option<W29ChildProbeResult> {
    let p = screen_report(v, s, t, budget, true)?;
    p.apply(s, |w| v.pp1_free_word(w), u_br);
    Some(p.r)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn probe<V: View>(
    v: &V, sc: &mut W29Pp1SimplexScratch, parent_depth: usize, tag: usize,
    budget: Budget, mask: Option<&mut [u64]>, max_hops: usize, zero_child_pivots: bool,
) -> W29ChildProbeResult {
    probe_paced(v, sc, parent_depth, tag, budget, mask, max_hops, zero_child_pivots, false, None)
}

pub fn has_warm_slot(code: &CsrCode, state: &SearchState, parent_depth: usize) -> bool {
    state.w29_pp1.as_deref().is_some_and(|sc| {
        (sc.n, sc.m) == (code.n, code.m)
            && sc.slots[parent_depth % WARM_SLOTS].matches(parent_depth, tag(code))
    })
}

#[allow(clippy::too_many_arguments)]
fn node_with_opts(
    code: &CsrCode, state: &mut SearchState, sc: &mut W29Pp1SimplexScratch,
    depth: usize, budget: Budget, rc_block: bool, max_hops: usize,
    allow_parent_warm: bool, max_pivots: usize,
) -> (W29Pp1Outcome, i64) {
    pp1_dispatch!(state.isa_level, node_with_opts(
        code, state, sc, depth, budget, rc_block, max_hops, allow_parent_warm, max_pivots,
    ))
}

pub fn check_pp1_simplex(
    code: &CsrCode, state: &mut SearchState, cur_wt: usize, cur_b: usize,
    rc_block: bool, hop1: bool,
) -> W29Pp1Outcome {
    check_pp1_simplex_upper(code, state, cur_wt, cur_b, rc_block, hop1, true, MAX_PIVOTS_COLD).0
}

/// Upper-tree node solve with explicit parent-warm and pivot controls.
#[allow(clippy::too_many_arguments)]
pub fn check_pp1_simplex_upper(
    code: &CsrCode, state: &mut SearchState, cur_wt: usize, cur_b: usize,
    rc_block: bool, hop1: bool, allow_parent_warm: bool, max_pivots: usize,
) -> (W29Pp1Outcome, i64) {
    let depth = state.frames.len();
    if let Some(sc) = state.w29_pp1.as_deref_mut() {
        sc.invalidate_depth(depth);
    }
    if !supported(code, state) {
        return (W29Pp1Outcome::Continue, 0);
    }
    let budget = Budget::new(cur_wt, cur_b, code.parity.even);
    if budget.effective <= 0 {
        return (checked(&Live { code, state }, budget, DEAD, &[]).outcome, i64::MAX);
    }
    let mut sc = state.w29_pp1.take()
        .unwrap_or_else(|| Box::new(W29Pp1SimplexScratch::new(code.n, code.m)));
    if (sc.n, sc.m) != (code.n, code.m) {
        *sc = W29Pp1SimplexScratch::new(code.n, code.m);
    }
    let max_hops = if hop1 { 1 } else { 2 };
    let result = node_with_opts(
        code, state, &mut sc, depth, budget, rc_block, max_hops, allow_parent_warm, max_pivots,
    );
    state.w29_pp1 = Some(sc);
    result
}

/// Wave LP-1B (`+lpprice`): export exact `Q20` physical signed-price rows from a freshly solved
/// `WorkEngine` into `state.w29_lp_price` (zero `#[target_feature]`, pure scalar integer Rust).
fn export_lp_price_seed(
    code: &CsrCode,
    state: &mut SearchState,
    e: &WorkEngine,
) -> super::w29_lp_price::SeedOutcome {
    use super::w29_lp_price::{LpPriceRow, LpPriceState, SeedOutcome, P_MAX};
    if !super::w29_lp_price::supported(code) || e.active.is_empty() {
        return SeedOutcome::Kept;
    }
    let m = code.m;
    let mut touched: Vec<u16> = Vec::new();
    let mut total: Vec<i128> = vec![0i128; m];
    let mut pivot: Vec<[i128; 10]> = vec![[0i128; 10]; m];
    let mut seen: Vec<bool> = vec![false; m];

    for &ri in e.active.iter() {
        let ru = ri as usize;
        if ru >= e.w.len() || ru >= e.rows.len() {
            continue;
        }
        let a = quantize_q20(e.w[ru]);
        if a <= 0 {
            continue;
        }
        let row = &e.rows[ru];
        let c = row.check_id as usize;
        if c >= m {
            return SeedOutcome::Kept;
        }
        if !seen[c] {
            seen[c] = true;
            touched.push(c as u16);
        }
        total[c] += a as i128;
        if row.neg_pos != NO_NEG {
            let np = row.neg_pos as usize;
            if np < row.len as usize {
                let lv = row.sites[np] as usize;
                if lv < e.globals.len() {
                    let v = e.globals[lv];
                    let hr = code.hr_u16(c);
                    if let Some(pv) = hr.iter().position(|&q| q == v) {
                        if pv < 10 {
                            pivot[c][pv] += a as i128;
                        }
                    }
                }
            }
        }
    }

    let mut cand: Vec<LpPriceRow> = Vec::with_capacity(touched.len());
    for &c16 in &touched {
        let c = c16 as usize;
        let hr = code.hr_u16(c);
        let len = hr.len().min(10);
        let mut p = [0i32; 10];
        let mut any_nz = false;
        let mut free_cnt = 0usize;
        for j in 0..len {
            let q = hr[j] as usize;
            if !state.is_forbidden(q) {
                free_cnt += 1;
                let v = (total[c] - 2 * pivot[c][j]).clamp(-P_MAX as i128, P_MAX as i128) as i32;
                p[j] = v;
                if v != 0 {
                    any_nz = true;
                }
            }
        }
        if free_cnt == 0 && state.unsatisfied(c) {
            return SeedOutcome::Prune;
        }
        if any_nz {
            cand.push(LpPriceRow {
                p,
                check: c16,
                len: len as u8,
                pad: 0,
            });
        }
    }

    let mut lp = state
        .w29_lp_price
        .take()
        .unwrap_or_else(|| Box::new(LpPriceState::new(code.n, code.m)));
    let out = lp.adopt_candidate_rows(
        code,
        &state.selected_list,
        &state.block_trail,
        &state.free_mask,
        &state.syndrome,
        cand,
    );
    state.w29_lp_price = Some(lp);
    out
}

/// Upper-tree node solve with Wave LP-1B (`+lpprice`) signed-price certificate export.
#[allow(clippy::too_many_arguments)]
pub fn check_pp1_simplex_upper_export(
    code: &CsrCode,
    state: &mut SearchState,
    cur_wt: usize,
    cur_b: usize,
    rc_block: bool,
    hop1: bool,
    allow_parent_warm: bool,
    max_pivots: usize,
) -> (W29Pp1Outcome, i64, super::w29_lp_price::SeedOutcome) {
    use super::w29_lp_price::SeedOutcome;
    let depth = state.frames.len();
    if let Some(sc) = state.w29_pp1.as_deref_mut() {
        sc.invalidate_depth(depth);
    }
    if !supported(code, state) {
        return (W29Pp1Outcome::Continue, 0, SeedOutcome::Kept);
    }
    let budget = Budget::new(cur_wt, cur_b, code.parity.even);
    if budget.effective <= 0 {
        return (
            checked(&Live { code, state }, budget, DEAD, &[]).outcome,
            i64::MAX,
            SeedOutcome::Kept,
        );
    }
    let mut sc = state
        .w29_pp1
        .take()
        .unwrap_or_else(|| Box::new(W29Pp1SimplexScratch::new(code.n, code.m)));
    if (sc.n, sc.m) != (code.n, code.m) {
        *sc = W29Pp1SimplexScratch::new(code.n, code.m);
    }
    let max_hops = if hop1 { 1 } else { 2 };
    let (outcome, lb_q20) = node_with_opts(
        code,
        state,
        &mut sc,
        depth,
        budget,
        rc_block,
        max_hops,
        allow_parent_warm,
        max_pivots,
    );
    let seed_out = if outcome != W29Pp1Outcome::Prune {
        export_lp_price_seed(code, state, &sc.work)
    } else {
        SeedOutcome::Kept
    };
    state.w29_pp1 = Some(sc);
    if seed_out == SeedOutcome::Prune {
        return (W29Pp1Outcome::Prune, i64::MAX, SeedOutcome::Prune);
    }
    (outcome, lb_q20, seed_out)
}

pub fn screen_child_pp1_pre_d2(
    code: &CsrCode, state: &mut SearchState, parent_depth: usize,
    cur_wt: usize, cur_b: usize, full: bool,
) -> Option<W29PreScreen> {
    let budget = Budget::new(cur_wt, cur_b, code.parity.even);
    if !supported(code, state) {
        return None;
    }
    let code_tag = tag(code);
    let slot = parent_depth % WARM_SLOTS;
    if budget.effective <= 0 {
        let r = checked(&Live { code, state }, budget, DEAD, &[]);
        return Some(W29PreScreen {
            result: r, screened: Screened::plain(r), slot, tag: code_tag,
        });
    }
    let mut sc = state.w29_pp1.take()?;
    let out = if (sc.n, sc.m) == (code.n, code.m) && sc.slots[slot].matches(parent_depth, code_tag) {
        let v = Live { code, state };
        pp1_dispatch!(state.isa_level, screen_report(
            &v, &sc.slots[slot], &mut sc.temp, budget, full || cfg!(test),
        )).map(|screened| W29PreScreen { result: screened.r, screened, slot, tag: code_tag })
    } else {
        None
    };
    state.w29_pp1 = Some(sc);
    out
}

#[allow(clippy::too_many_arguments)]
pub fn probe_child_pp1_simplex_paced(
    code: &CsrCode, state: &mut SearchState, parent_depth: usize,
    cur_wt: usize, cur_b: usize, u_br: Option<&mut [u64]>, hop1: bool,
    zero_child_pivots: bool, child_piv_pace: bool, pre_screen: Option<W29PreScreen>,
) -> W29ChildProbeResult {
    let budget = Budget::new(cur_wt, cur_b, code.parity.even);
    if !supported(code, state) {
        return budget.result(0);
    }
    if budget.effective <= 0 {
        return checked(&Live { code, state }, budget, DEAD, &[]);
    }
    let Some(mut sc) = state.w29_pp1.take() else { return budget.result(0) };
    let result = if (sc.n, sc.m) == (code.n, code.m) {
        let v = Live { code, state };
        pp1_dispatch!(state.isa_level, probe_paced(
            &v, &mut sc, parent_depth, tag(code), budget, u_br, if hop1 { 1 } else { 2 },
            zero_child_pivots, child_piv_pace, pre_screen,
        ))
    } else {
        budget.result(0)
    };
    state.w29_pp1 = Some(sc);
    result
}

#[allow(clippy::too_many_arguments)]
pub fn probe_child_pp1_simplex(
    code: &CsrCode, state: &mut SearchState, parent_depth: usize,
    cur_wt: usize, cur_b: usize, u_br: Option<&mut [u64]>, hop1: bool,
    zero_child_pivots: bool,
) -> W29ChildProbeResult {
    probe_child_pp1_simplex_paced(
        code, state, parent_depth, cur_wt, cur_b, u_br, hop1, zero_child_pivots, false, None,
    )
}

/// Child warm solve with an explicit pivot budget. Zero requests screening only.
#[allow(clippy::too_many_arguments)]
pub fn probe_child_pp1_upper(
    code: &CsrCode, state: &mut SearchState, parent_depth: usize,
    cur_wt: usize, cur_b: usize, u_br: Option<&mut [u64]>, hop1: bool,
    max_child_pivots: usize,
) -> W29ChildProbeResult {
    let budget = Budget::new(cur_wt, cur_b, code.parity.even);
    if !supported(code, state) {
        return budget.result(0);
    }
    if budget.effective <= 0 {
        return checked(&Live { code, state }, budget, DEAD, &[]);
    }
    let Some(mut sc) = state.w29_pp1.take() else { return budget.result(0) };
    let result = if (sc.n, sc.m) == (code.n, code.m) {
        let v = Live { code, state };
        pp1_dispatch!(state.isa_level, probe_upper(
            &v, &mut sc, parent_depth, tag(code), budget, u_br, if hop1 { 1 } else { 2 },
            max_child_pivots,
        ))
    } else {
        budget.result(0)
    };
    state.w29_pp1 = Some(sc);
    result
}

#[cfg(test)]
mod w29_5tier_tests {
    use super::*;
    use crate::simd::{detect_isa_level, IsaLevel};
    use qedist_core::code::{CSSCode, Sector};
    use qedist_core::lp::SectorProblem;
    use std::cell::Cell;

    #[test]
    fn index_set_maybe_uninit_sparse_ops_and_iter() {
        let mut set = IndexSet::<64>::empty();
        assert_eq!(set.iter().next(), None);
        assert_eq!(set.pop_first(), None);
        set.remove(4095);
        assert!(!set.has(4095));

        for i in [4095, 0, 64, 63, 4094, 65, 65] {
            set.insert(i);
        }
        assert_eq!(set.iter().collect::<Vec<_>>(), [0, 63, 64, 65, 4094, 4095]);
        let snapshot = set;
        set.clear();
        assert_eq!(set.used, 0);
        for i in snapshot.iter() {
            assert!(!set.has(i));
        }

        set.insert(68);
        set.insert(4090);
        set.remove(4090);
        set.insert(4091);
        assert_eq!(set.iter().collect::<Vec<_>>(), [68, 4091]);
        let mut other = IndexSet::<64>::empty();
        other.insert(123);
        other.clear();
        for i in [4, 68, 4095] {
            other.insert(i);
        }
        set.include(&other);
        assert_eq!(set.iter().collect::<Vec<_>>(), [4, 68, 4091, 4095]);
        assert_eq!(other.iter().collect::<Vec<_>>(), [4, 68, 4095]);
        assert_eq!(set.iter().including(64).collect::<Vec<_>>(), [4, 64, 68, 4091, 4095]);
        assert_eq!(set.iter().including(68).collect::<Vec<_>>(), [4, 68, 4091, 4095]);
        for i in [4, 68, 4091, 4095] {
            assert_eq!(set.pop_first(), Some(i));
        }
        assert_eq!(set.pop_first(), None);
        assert_eq!(snapshot.iter().count(), 6);
    }

    #[test]
    fn deduction_any_lazy_skips_eager_free_count() {
        use W29Pp1Outcome::{Blocked, Continue};

        // Column zero has load Q_CERT. Column one, when written, has zero load.
        // With budget one and rhs Q_CERT only the first column can repair the row.
        let cases = [
            (0, Bound::Zero, false, 2, 0, Continue),
            (Q_CERT, Bound::ForcedZero, false, 2, 0, Blocked),
            (Q_CERT, Bound::Free, false, 2, 0, Blocked),
            (Q_CERT, Bound::Free, true, 2, 0, Blocked),
            (Q_CERT, Bound::Zero, false, 1, 1, Continue),
            (Q_CERT, Bound::Zero, false, 2, 1, Blocked),
        ];
        for (rhs, second, write_second, total_free, expected_calls, outcome) in cases {
            let mut e = WorkEngine::empty();
            e.globals.copy_from(&[0, 1]);
            e.bounds.copy_from(&[Bound::Free, second]);
            e.x.copy_from(&[0.0, 0.0]);
            let mut cert = Q20Certificate::empty();
            cert.rhs = rhs;
            cert.load.copy_from(&[Q_CERT, 0]);
            cert.written.insert(0);
            if write_second {
                cert.written.insert(1);
            }
            let mut t = Temp::new(3, 0);
            t.pp1_domain = Domain::read(&e, |q| q == 0 || second != Bound::Zero);
            let budget = Budget::new(0, 1, false);
            let expected = weights_mode(&e, &cert, &mut t, budget, Deduction::Any(total_free),
                |_| panic!("Any requested the outside list"));
            let calls = Cell::new(0usize);
            let actual = tier_scalar::weights_mode(
                &e, &cert, &mut t, budget, Deduction::AnyLazy,
                |_| panic!("AnyLazy requested the outside list"),
                || {
                    calls.set(calls.get() + 1);
                    total_free
                },
            );
            assert_eq!(calls.get(), expected_calls);
            assert_eq!(actual, expected);
            assert_eq!(actual.outcome, outcome);
            assert!(t.blocked.is_empty());
        }
    }

    struct Snapshot {
        free_mask: Vec<u64>,
        blocked: Vec<u16>,
        active: Vec<u16>,
        basic: Vec<u16>,
        floats: Vec<Vec<f64>>,
    }

    fn snapshot(state: &SearchState) -> Snapshot {
        let sc = state.w29_pp1.as_deref().expect("live simplex scratch");
        let mut floats = vec![
            sc.work.x.to_vec(), sc.work.w.to_vec(), sc.work.rc.to_vec(), sc.work.surplus.to_vec(),
        ];
        for lu in &sc.banks {
            floats.push(lu.diag.to_vec());
            floats.push(lu.lower.iter().map(|x| x.a).collect());
            floats.push(lu.upper.iter().map(|x| x.a).collect());
        }
        Snapshot {
            free_mask: state.free_mask.to_vec(),
            blocked: sc.temp.blocked.to_vec(),
            active: sc.work.active.to_vec(),
            basic: sc.work.basic.to_vec(),
            floats,
        }
    }

    fn compare_snapshot(actual: &Snapshot, expected: &Snapshot, isa: IsaLevel, stage: usize) {
        assert_eq!(actual.free_mask, expected.free_mask, "{isa:?} stage {stage}");
        assert_eq!(actual.blocked, expected.blocked, "{isa:?} stage {stage}");
        assert_eq!(actual.active, expected.active, "{isa:?} stage {stage}");
        assert_eq!(actual.basic, expected.basic, "{isa:?} stage {stage}");
        assert_eq!(actual.floats.len(), expected.floats.len());
        for (field, (a, b)) in actual.floats.iter().zip(&expected.floats).enumerate() {
            assert_eq!(a.len(), b.len(), "{isa:?} stage {stage} field {field}");
            for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
                if b.is_nan() {
                    assert!(a.is_nan(), "{isa:?} stage {stage} field {field} index {i}");
                } else {
                    assert_eq!(a.to_bits(), b.to_bits(), "{isa:?} stage {stage} field {field} index {i}");
                }
            }
        }
    }

    #[test]
    fn five_tier_pp1_cold_warm_probe_upper_bit_exact() {
        let rows = vec![
            vec![0, 1, 2], vec![1, 2, 3], vec![2, 3, 4, 5], vec![0, 4, 6, 7],
        ];
        let css = CSSCode::from_sparse(
            Some("pp1_live_5tier".into()), 16, &[], &rows, 1,
            vec![], None, &[], &[], None,
        ).unwrap();
        let problem = SectorProblem::whole(&css, Sector::X, false);
        let code = CsrCode::from_sector_problem(&problem).unwrap();

        let run = |isa: IsaLevel| {
            let mut state = SearchState::new(&code, 64);
            state.isa_level = isa;
            state.flip_add(&code, 0, false);
            state.block_site(&code, 0);
            assert!(supported(&code, &state));
            let cold = check_pp1_simplex(&code, &mut state, 1, 4, true, false);
            assert!(has_warm_slot(&code, &state, 0));
            let mut stages = vec![snapshot(&state)];

            let upper = check_pp1_simplex_upper(
                &code, &mut state, 1, 4, true, false, false, MAX_PIVOTS_COLD,
            );
            assert!(has_warm_slot(&code, &state, 0));
            stages.push(snapshot(&state));

            state.flip_add(&code, 1, false);
            state.block_site(&code, 1);
            let pre = screen_child_pp1_pre_d2(&code, &mut state, 0, 2, 3, true)
                .expect("compatible parent certificate");
            stages.push(snapshot(&state));
            let mut paced_mask = state.free_mask.to_vec();
            let mut upper_mask = paced_mask.clone();
            let paced = probe_child_pp1_simplex_paced(
                &code, &mut state, 0, 2, 3, Some(&mut paced_mask), false, false, true, Some(pre),
            );
            stages.push(snapshot(&state));
            let child_upper = probe_child_pp1_upper(
                &code, &mut state, 0, 2, 3, Some(&mut upper_mask), false, 16,
            );
            stages.push(snapshot(&state));
            ((cold, upper, pre.result, paced, child_upper, paced_mask, upper_mask), stages)
        };

        let (expected, expected_stages) = run(IsaLevel::Scalar);
        let host = detect_isa_level();
        for isa in [
            IsaLevel::Popcnt, IsaLevel::PopcntBmi2, IsaLevel::Avx2, IsaLevel::Avx512Vpopcntdq,
        ] {
            if isa > host {
                continue;
            }
            let (actual, stages) = run(isa);
            assert_eq!(actual, expected, "{isa:?}");
            assert_eq!(stages.len(), expected_stages.len());
            for (stage, (a, b)) in stages.iter().zip(&expected_stages).enumerate() {
                compare_snapshot(a, b, isa, stage);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // This assertion also runs on real Live views in cargo test builds.
    // All parity-compatible check completions include every CSS logical
    // witness consistent with the supplied state.
    pub(super) fn check_completions<V: View>(
        v: &V, budget: Budget, result: W29ChildProbeResult, blocked: &[u16],
    ) {
        if v.n() > 8 {
            return;
        }
        let mut free = 0u64;
        for q in 0..v.n() {
            if v.free(q) {
                free |= 1u64 << q;
            }
        }
        let mut choice = free;
        loop {
            let k = i64::from(choice.count_ones());
            if k <= budget.b && (!budget.even || k & 1 == budget.wt_parity) {
                let mut valid = true;
                for r in 0..v.m() {
                    let mut av = v.avail(r);
                    let mut odd = false;
                    while av != 0 {
                        let p = av.trailing_zeros() as usize;
                        av &= av - 1;
                        odd ^= choice & (1u64 << v.site(r, p)) != 0;
                    }
                    if odd != v.odd(r) {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    assert_ne!(result.outcome, W29Pp1Outcome::Prune);
                    let slack = sub(budget.b, k);
                    assert!(result.pp1_g2 >= add(slack, slack));
                    for &q in blocked {
                        assert_eq!(choice & (1u64 << q), 0);
                    }
                }
            }
            if choice == 0 {
                break;
            }
            choice = (choice - 1) & free;
        }
    }

    struct Tiny {
        n: usize,
        rows: Vec<Vec<usize>>,
        cols: Vec<Vec<usize>>,
        selected: Vec<usize>,
        blocked: u64,
    }

    impl Tiny {
        fn new(n: usize, rows: &[&[usize]]) -> Self {
            let mut cols = vec![Vec::new(); n];
            for (r, row) in rows.iter().enumerate() {
                for &q in *row {
                    cols[q].push(r);
                }
            }
            Self {
                n,
                rows: rows.iter().map(|r| r.to_vec()).collect(),
                cols,
                selected: Vec::new(),
                blocked: 0,
            }
        }
    }

    impl View for Tiny {
        fn n(&self) -> usize { self.n }
        fn m(&self) -> usize { self.rows.len() }
        fn words(&self) -> usize { 1 }
        fn nonempty_words(&self) -> Option<u64> {
            Some(u64::from(self.syndrome_word(0) != 0))
        }
        fn syndrome_word(&self, _: usize) -> u64 {
            let mut word = 0;
            for r in 0..self.m() {
                if self.odd(r) {
                    word |= 1u64 << r;
                }
            }
            word
        }
        fn odd(&self, r: usize) -> bool {
            self.rows[r].iter().filter(|q| self.selected.contains(q)).count() & 1 != 0
        }
        fn avail(&self, r: usize) -> u64 {
            let mut av = 0;
            for (i, &q) in self.rows[r].iter().enumerate() {
                if self.free(q) {
                    av |= 1u64 << i;
                }
            }
            av
        }
        fn width(&self, r: usize) -> usize { self.rows[r].len() }
        fn site(&self, r: usize, i: usize) -> usize { self.rows[r][i] }
        fn degree(&self, q: usize) -> usize { self.cols[q].len() }
        fn incident(&self, q: usize, j: usize) -> usize { self.cols[q][j] }
        fn free(&self, q: usize) -> bool {
            self.blocked & (1u64 << q) == 0 && !self.selected.contains(&q)
        }
        fn selected_len(&self) -> usize { self.selected.len() }
        fn selected(&self, i: usize) -> usize { self.selected[i] }
    }

    fn cold(
        v: &Tiny, sc: &mut W29Pp1SimplexScratch, b: usize, even: bool,
    ) -> W29ChildProbeResult {
        let budget = Budget::new(v.selected_len(), b, even);
        match sc.start(v, false, 2) {
            Err(Failure::Dead) => checked(v, budget, DEAD, &[]),
            Err(Failure::Cold) => panic!("tiny fixture exceeded capacity"),
            Ok(_) => {
                let private = sc.private_bank();
                let mut left = MAX_PIVOTS_COLD;
                sc.solve(v, budget, &mut left, private, true)
            }
        }
    }

    #[test]
    fn q20_bits() {
        let half = (1002u64) << 52; // 2^-21
        assert_eq!(quantize_q20(f64::from_bits(half - 1)), 0);
        assert_eq!(quantize_q20(f64::from_bits(half)), 1);
        assert_eq!(quantize_q20(f64::from_bits(1)), 0);
        assert_eq!(quantize_q20(-0.0), 0);
        assert_eq!(quantize_q20(-1.0), 0);
        assert_eq!(quantize_q20(f64::NAN), 0);
        assert_eq!(quantize_q20(f64::INFINITY), 0);
        assert_eq!(quantize_q20(3.0), 3 * Q_CERT);
        assert_eq!(quantize_q20(64.0), 64 * Q_CERT);
        assert_eq!(quantize_q20(f64::MAX), 64 * Q_CERT);
    }

    #[test]
    fn depth_two_dispersion() {
        let mut v = Tiny::new(4, &[&[0, 1], &[1, 2], &[2, 3]]);
        v.selected.push(0);
        let mut sc = W29Pp1SimplexScratch::new(v.n(), v.m());
        let result = cold(&v, &mut sc, 4, true);
        assert_eq!(result.pp1_g2, 2);
        let i = sc.work.rows.iter().position(|r| r.check_id == 0 && r.rhs == 1).unwrap();
        assert_eq!(sc.work.w[i], 3.0);
        sc.save(&v, 5, 17);
        assert_eq!(sc.max_y_unsat_row(5), Some(0));
        sc.invalidate_depth(6);
        assert_eq!(sc.max_y_unsat_row(5), Some(0));
        sc.invalidate_depth(5);
        assert_eq!(sc.max_y_unsat_row(5), None);
    }

    #[test]
    fn four_checks_keep_fixed_column_and_factor() {
        let mut v = Tiny::new(5, &[&[0, 1], &[1, 2], &[2, 3], &[3, 4]]);
        v.selected.push(0);
        let mut sc = W29Pp1SimplexScratch::new(v.n(), v.m());
        assert_ne!(cold(&v, &mut sc, 4, false).outcome, W29Pp1Outcome::Prune);
        let bank = sc.private_bank();
        assert!(refactor(&mut sc.work, &mut sc.temp, &mut sc.banks, bank));
        sc.save(&v, 1, 19);
        let calls = sc.temp.factor.calls;
        let old_n = sc.work.x.len();
        let old_rows = sc.work.rows.len();
        let q = sc.temp.local[1] as usize;

        v.selected.push(1);
        assert!(sc.restore(1, 19));
        assert_eq!(sc.start(&v, true, 2), Ok(true));
        assert_eq!(sc.temp.factor.calls, calls);
        assert_eq!(sc.work.core.bank, Some(bank));
        assert_eq!(sc.work.bounds[q], Bound::One);
        assert_eq!(sc.work.x[q], 1.0);
        assert!(sc.work.x.len() > old_n);
        assert!(sc.work.rows.len() >= old_rows);
        let added = sc.temp.local[4] as usize;
        assert_eq!(sc.temp.cp[added], NO);
        assert_eq!(sc.work.x[added], 0.0);
        assert_eq!(sc.work.rc[added], 1.0);

        // Deleting column 1 while keeping this old RHS yields 0 >= 1.
        let old = sc.work.rows.iter().find(|r| r.check_id == 0 && r.rhs == 1).unwrap();
        assert_eq!(&old.sites[..old.len as usize], &[q as u16]);
        assert_eq!(old.dot(&sc.work.x), 1.0);

        let result = probe(&v, &mut sc, 1, 19, Budget::new(2, 3, false), None, 2, false);
        assert_ne!(result.outcome, W29Pp1Outcome::Prune);
        assert_eq!(sc.slots[1].e.core.bank, Some(bank));
        assert_eq!(sc.slots[1].e.bounds[q], Bound::Free);
        assert_eq!(sc.slots[1].e.globals.len(), old_n);
    }

    #[test]
    fn flipped_even_cut_is_bordered() {
        let mut v = Tiny::new(4, &[&[0, 1, 2, 3], &[0, 2]]);
        v.selected.push(0);
        let mut sc = W29Pp1SimplexScratch::new(v.n(), v.m());
        assert_ne!(cold(&v, &mut sc, 3, false).outcome, W29Pp1Outcome::Prune);
        let old = sc.work.rows.len();
        v.selected.push(1);
        assert_eq!(sc.start(&v, true, 2), Ok(true));
        let i = sc.work.rows[old..].iter()
            .position(|r| r.check_id == 0 && r.rhs == 0)
            .map(|j| old + j)
            .unwrap();
        let row = sc.work.rows[i];
        assert_eq!(sc.work.globals[row.sites[row.neg_pos as usize] as usize], 2);
        assert_eq!(sc.temp.rp[i], NO);
        assert_eq!(sc.work.w[i], 0.0);
    }

    #[test]
    fn screen_detects_reopened_site_outside_parent_columns() {
        let mut v = Tiny::new(3, &[&[0, 1, 2]]);
        v.selected.push(0);
        v.blocked = 1 << 2;
        let mut sc = W29Pp1SimplexScratch::new(v.n(), v.m());
        cold(&v, &mut sc, 1, false);
        sc.save(&v, 1, 23);
        assert!(!sc.temp.local_mark.has(2));

        // This is a sibling-like state with the same selected prefix.
        // Site 2 can satisfy the odd row after site 1 is blocked.
        v.blocked = 1 << 1;
        let budget = Budget::new(1, 1, false);
        assert_eq!(screen_child(&v, &sc.slots[1], &mut sc.temp, budget, None), None);
        let result = probe(&v, &mut sc, 1, 23, budget, None, 2, false);
        assert_ne!(result.outcome, W29Pp1Outcome::Prune);
    }

    #[test]
    fn singleton_narrows_probe_mask_and_selected_singleton_prunes() {
        let mut v = Tiny::new(4, &[&[0, 1, 2], &[1, 3]]);
        v.selected.push(0);
        v.blocked = 1 << 3;
        let mut sc = W29Pp1SimplexScratch::new(v.n(), v.m());
        let r = cold(&v, &mut sc, 2, false);
        assert_eq!(r.outcome, W29Pp1Outcome::Blocked);
        sc.save(&v, 1, 29);
        let mut bits = [u64::MAX];
        let r = probe(&v, &mut sc, 1, 29, Budget::new(1, 2, false), Some(&mut bits), 2, false);
        assert_eq!(r.outcome, W29Pp1Outcome::Blocked);
        assert_eq!(bits[0] & (1 << 1), 0);
        assert_ne!(bits[0] & (1 << 2), 0);

        v.selected.push(1);
        let calls = sc.temp.factor.calls;
        assert_eq!(probe(&v, &mut sc, 1, 29, Budget::new(2, 1, false), None, 2, false), DEAD);
        assert_eq!(sc.temp.factor.calls, calls);
    }

    #[test]
    fn max_y_tie_threshold_and_depth_tag() {
        let mut sc = W29Pp1SimplexScratch::new(2, 3);
        let s = &mut sc.slots[2];
        s.depth = Some(2);
        for (id, rhs, w) in [(2, 1, 3.0), (0, 0, 4.0), (1, 1, 3.0)] {
            s.e.rows.push(Row {
                sites: [0; 10], len: 0, neg_pos: NO_NEG, rhs, check_id: id,
            });
            s.e.w.push(w);
        }
        assert_eq!(sc.max_y_unsat_row(2), Some(1));
        assert_eq!(sc.max_y_unsat_row(2 + WARM_SLOTS), None);
        sc.slots[2].e.w.fill(1.0e-6);
        assert_eq!(sc.max_y_unsat_row(2), None);
        sc.clear_warm();
        assert_eq!(sc.slots[2].depth, None);
    }

    #[test]
    fn gap_rounds_minimum_up_to_total_weight_parity() {
        assert_eq!(Budget::new(0, 3, true).result(1).pp1_g2, 2);
        assert_eq!(Budget::new(0, 1, true).result(1), DEAD);
        assert_eq!(Budget::new(1, 3, true).result(1).pp1_g2, 4);
        assert_eq!(Budget::new(1, 0, true).result(0), DEAD);
    }

    #[test]
    fn exhaustive_css_completions_and_child_masks() {
        // H_chk has these two rows. The opposite stabilizer is 1111,
        // orthogonal to both. The first check enforces even total weight.
        let mut v = Tiny::new(4, &[&[0, 1, 2, 3], &[0, 1]]);
        let mut sc = W29Pp1SimplexScratch::new(v.n(), v.m());
        for mut ternary in 0..3usize.pow(v.n() as u32) {
            v.selected.clear();
            v.blocked = 0;
            for q in 0..v.n() {
                match ternary % 3 {
                    1 => v.selected.push(q),
                    2 => v.blocked |= 1u64 << q,
                    _ => {}
                }
                ternary /= 3;
            }
            for b in 0..=v.n() {
                sc.clear_warm();
                let parent = cold(&v, &mut sc, b, true);
                if parent.outcome == W29Pp1Outcome::Prune || b == 0 {
                    continue;
                }
                sc.save(&v, 0, 31);
                for q in 0..v.n() {
                    if !v.free(q) {
                        continue;
                    }
                    v.selected.push(q);
                    let mut mask = [u64::MAX];
                    let budget = Budget::new(v.selected.len(), b - 1, true);
                    let result = probe(&v, &mut sc, 0, 31, budget, Some(&mut mask), 2, false);
                    let removed: Vec<_> = (0..v.n())
                        .filter(|&j| mask[0] & (1u64 << j) == 0)
                        .map(|j| j as u16)
                        .collect();
                    check_completions(&v, budget, result, &removed);
                    v.selected.pop();
                }
            }
        }
    }

    #[test]
    fn hop1_and_zero_child_pivots_soundness() {
        // Chain of 3 checks: odd check 0 = {0,1}, hop-1 even check 1 = {1,2}, hop-2 even check 2 = {2,3}.
        let mut v = Tiny::new(4, &[&[0, 1], &[1, 2], &[2, 3]]);
        v.selected.push(0);
        let mut sc = W29Pp1SimplexScratch::new(v.n(), v.m());
        assert_eq!(sc.start(&v, false, 1), Ok(false));
        assert!(sc.work.checks.iter().any(|c| c.id == 0));
        assert!(sc.work.checks.iter().any(|c| c.id == 1));
        assert!(!sc.work.checks.iter().any(|c| c.id == 2));
        let budget = Budget::new(1, 4, true);
        let private = sc.private_bank();
        let mut left = MAX_PIVOTS_COLD;
        let res = sc.solve(&v, budget, &mut left, private, true);
        assert_eq!(res.outcome, W29Pp1Outcome::Continue);
        sc.save(&v, 2, 41);

        // With `zero_child_pivots = true`, child probe applies `screen_child` with 0 simplex work.
        sc.work.prefix.push(99);
        let calls = sc.temp.factor.calls;
        let mut mask = [u64::MAX];
        let child = probe(&v, &mut sc, 2, 41, Budget::new(1, 3, true), Some(&mut mask), 1, true);
        assert_eq!(child.outcome, W29Pp1Outcome::Continue);
        assert_eq!(&sc.work.prefix[..], &[0, 99]);
        assert_eq!(sc.temp.factor.calls, calls);
    }

    #[test]
    fn sparse_weights_and_child_screen_match_dense() {
        const N: usize = 9;
        const Q: [u16; 4] = [5, 1, 6, 2];
        const OUT: usize = 8;
        let bounds = [Bound::Free, Bound::Zero, Bound::One, Bound::ForcedZero];

        let mut s = WarmSlot::new(N, 1);
        s.e = WorkEngine::new(N, 1);
        s.certificate = Q20Certificate::new(Q.len());
        let mut child = WorkEngine::new(N, 1);
        for &q in &Q {
            s.e.globals.push(q);
            s.e.bounds.push(Bound::Free);
            child.globals.push(q);
            child.bounds.push(Bound::Free);
        }
        s.certificate.load.resize(Q.len(), 0);
        let mut actual = Temp::new(N, 1);
        let mut oracle = Temp::new(N, 1);
        let key = |r: W29ChildProbeResult| (r.outcome, r.pp1_g2);

        for &b0 in &bounds {
            for &b1 in &bounds {
                s.e.bounds[0] = b0;
                s.e.bounds[1] = b1;
                for &(a, b, rhs) in &[
                    (0, 1, 5), (-2, 1, 5), (5, 2, 9),
                    (0, 0, 0), (2, 6, 12), (0, 1, 12),
                ] {
                    let budget = Budget::new(0, b, false);
                    s.certificate.rhs = rhs;
                    s.certificate.written = VarSet::empty();
                    for (j, x) in [0, a, 5, 5].into_iter().enumerate() {
                        s.certificate.load[j] = x;
                        if j != 0 {
                            s.certificate.written.insert(j);
                        }
                    }
                    s.index_certificate(N);

                    for free_flags in 0u64..4 {
                        for new_flags in 0u64..4 {
                            for outside in [false, true] {
                                let mut fw = (1u64 << Q[2]) | (1u64 << Q[3]);
                                let mut nw = 0u64;
                                let mut visit = s.active_vars;
                                for (j, &q) in Q[..2].iter().enumerate() {
                                    if free_flags & (1 << j) != 0 {
                                        fw |= 1u64 << q;
                                    }
                                    if new_flags & (1 << j) != 0 {
                                        nw |= 1u64 << q;
                                        s.include_new(&mut visit, q as usize);
                                    }
                                }
                                if outside {
                                    fw |= 1u64 << OUT;
                                }
                                let free_at = |q: usize| fw & (1u64 << q) != 0;
                                let new_at = |q: usize| nw & (1u64 << q) != 0;
                                let append = |t: &mut Temp| {
                                    if outside {
                                        t.blocked.push(OUT as u16);
                                    }
                                };

                                let mut failure = None;
                                for (j, &q) in Q.iter().enumerate() {
                                    let q = q as usize;
                                    match descendant(s.e.bounds[j], free_at(q), new_at(q)) {
                                        Ok(bound) => child.bounds[j] = bound,
                                        Err(err) => {
                                            failure = Some(err);
                                            break;
                                        }
                                    }
                                }

                                let mut expected_mask = u64::MAX;
                                let expected = match failure {
                                    Some(Failure::Cold) => None,
                                    Some(Failure::Dead) => Some(DEAD),
                                    None => {
                                        let r = dense_evaluate_weights(
                                            &child, &s.certificate, &mut oracle,
                                            budget, true, append,
                                        );
                                        for &q in oracle.blocked.iter() {
                                            expected_mask &= !(1u64 << q);
                                        }

                                        let list = evaluate_weights(
                                            &child, &s.certificate, &mut actual,
                                            budget, true, append,
                                        );
                                        assert_eq!(key(list), key(r));
                                        assert_eq!(&actual.blocked[..], &oracle.blocked[..]);

                                        actual.pp1_domain = Domain::read(&child, free_at);
                                        let any = weights_mode(
                                            &child, &s.certificate, &mut actual, budget,
                                            Deduction::Any(fw.count_ones() as usize),
                                            |_| panic!("existence query materialized outside sites"),
                                        );
                                        assert_eq!(key(any), key(r));
                                        assert!(actual.blocked.is_empty());

                                        let off = evaluate_weights(
                                            &child, &s.certificate, &mut actual,
                                            budget, false, append,
                                        );
                                        let dense_off = dense_evaluate_weights(
                                            &child, &s.certificate, &mut oracle,
                                            budget, false, append,
                                        );
                                        assert_eq!(key(off), key(dense_off));
                                        Some(r)
                                    }
                                };

                                for full in [false, true] {
                                    let got = screen_bounds(
                                        &s, &mut actual, budget, visit, full,
                                        free_at, |_, q| new_at(q),
                                        || fw.count_ones() as usize,
                                    );
                                    assert_eq!(
                                        got.as_ref().map(|p| key(p.r)),
                                        expected.map(key),
                                    );
                                    let mut dst = [u64::MAX];
                                    if let Some(p) = got {
                                        let mask = if full { Some(&mut dst[..]) } else { None };
                                        p.apply(&s, |_| fw, mask);
                                    }
                                    assert_eq!(dst[0], if full { expected_mask } else { u64::MAX });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod accel_tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn index(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }

        fn shuffle<T>(&mut self, values: &mut [T]) {
            for i in (1..values.len()).rev() {
                let j = self.index(i + 1);
                values.swap(i, j);
            }
        }
    }

    fn row(cols: &[u16], neg: u8, rhs: i8, id: usize) -> Row {
        let mut sites = [0; 10];
        sites[..cols.len()].copy_from_slice(cols);
        Row {
            sites,
            len: cols.len() as u8,
            neg_pos: neg,
            rhs,
            check_id: id as u16,
        }
    }

    #[inline(never)]
    fn engine(k: usize, mode: usize, rng: &mut Rng) -> WorkEngine {
        let n = k + 3;
        let mut e = WorkEngine::new(n, k + 1);
        for q in 0..n {
            e.globals.push(q as u16);
            e.x.push(0.0);
            e.bounds.push(Bound::Free);
            e.upper.push(rng.index(2) != 0);
            e.rc.push([0.0, 0.25, -0.25, 1.0][rng.index(4)]);
        }
        e.basic.extend((0..k).map(|i| i as u16));
        e.active.extend((0..k).map(|i| i as u16));
        rng.shuffle(&mut e.basic[..]);
        rng.shuffle(&mut e.active[..]);

        for i in 0..=k {
            let mut ids = Vec::new();
            match mode {
                0 => {
                    // Triangular with arbitrary permutations of both axes.
                    if i < k {
                        ids.push(i as u16);
                        if i != 0 {
                            ids.push((i - 1) as u16);
                        }
                    }
                }
                1 => {
                    // No structural entry in the last column.
                    if i < k && k > 1 {
                        ids.push((i % (k - 1)) as u16);
                    }
                }
                2 => {
                    let mut all: Vec<_> = (0..k).map(|q| q as u16).collect();
                    rng.shuffle(&mut all);
                    let take = k.min(1 + rng.index(8));
                    ids.extend_from_slice(&all[..take]);
                }
                3 | 4 => {
                    if i < k {
                        ids.push(i as u16);
                        if k > 1 {
                            ids.push(((i + 1) % k) as u16);
                        }
                        if mode == 4 {
                            ids.push(i as u16);
                        }
                    }
                }
                _ => unreachable!(),
            }
            ids.push((k + i % 3) as u16);
            rng.shuffle(&mut ids);
            let neg = if rng.index(3) == 0 {
                rng.index(ids.len()) as u8
            } else {
                NO_NEG
            };
            e.rows.push(row(&ids, neg, 0, i));
            e.w.push([0.0, 0.25, 1.0][rng.index(3)]);
            e.surplus.push(0.0);
        }
        e
    }

    fn same_floats(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[inline(never)]
    fn compare_bfrt(
        e: &WorkEngine, fast: &mut Temp, reference: &mut Temp, gap: f64,
    ) -> Option<(usize, usize)> {
        let actual = bfrt(e, fast, gap);
        let expected = bfrt_ref(e, reference, gap);
        assert_eq!(actual, expected);
        same_floats(&fast.price[..e.x.len()], &reference.price[..e.x.len()]);
        stage2_tests::same_prefix(&fast.candidates[..], &reference.candidates[..], actual);
        actual
    }

    #[test]
    #[inline(never)]
    fn factor_and_bfrt_match_reference_across_reused_bases() {
        let mut rng = Rng(0x6c91_72be_83af_159d);
        let mut fast = Temp::new(75, 74);
        let mut reference = Temp::new(75, 74);
        let mut a = [SparseLu::new(72)];
        let mut b = [SparseLu::new(72)];

        for trial in 0..180 {
            let k = match trial % 9 {
                0 => 0,
                1 => 1,
                2 => 65,
                3 => 72,
                _ => 2 + rng.index(39),
            };
            let mut e = engine(k, trial % 5, &mut rng);
            fast.maps(&e);
            reference.maps(&e);
            let ok = a[0].factor(&e, &fast.cp, &mut fast.factor);
            let expected = b[0].factor_ref(&e, &reference.cp, &mut reference.factor);
            assert_eq!(ok, expected, "factor status, trial {trial}");
            if !ok {
                continue;
            }
            stage2_tests::check_engine_factor(&a[0], &e, &fast.cp);
            stage2_tests::check_engine_factor(&b[0], &e, &reference.cp);

            e.core.bank = Some(0);
            for which in 0..3 {
                let structural = k != 0 && which != 1;
                let l = Leaving {
                    id: if structural {
                        e.basic[k / 2] as usize
                    } else {
                        e.x.len() + k
                    },
                    sign: if structural && which == 2 { -1.0 } else { 1.0 },
                    gap: [0.25, 1.0, 3.5][which],
                };
                let got = direction(&e, &mut fast, &a, l);
                assert_eq!(got, direction_ref(&e, &mut reference, &a, l));
                if got {
                    same_floats(
                        &fast.direction[..e.rows.len()],
                        &reference.direction[..e.rows.len()],
                    );
                    compare_bfrt(&e, &mut fast, &mut reference, l.gap);
                }
            }
        }
    }

    #[test]
    #[inline(never)]
    fn bfrt_row_order_cancellation_and_tied_flips() {
        let mut e = WorkEngine::new(6, 3);
        e.globals.extend_from_slice(&[0, 1, 2, 3, 4, 5]);
        e.x.resize(6, 0.0);
        e.bounds.resize(6, Bound::Free);
        e.upper.resize(6, false);
        e.rc.resize(6, 0.0);
        e.w.resize(3, 1.0);
        e.basic.extend_from_slice(&[4, 5]);
        e.active.extend_from_slice(&[2, 0]);
        e.rows.push(row(&[0, 4], NO_NEG, 0, 0));
        e.rows.push(row(&[0, 1, 2, 3], NO_NEG, 0, 1));
        e.rows.push(row(&[0, 5], NO_NEG, 0, 2));

        let mut fast = Temp::new(6, 3);
        let mut reference = Temp::new(6, 3);
        fast.maps(&e);
        reference.maps(&e);
        let big = (1u64 << 54) as f64;
        for (i, d) in [(2, -big), (0, big), (1, 1.0)] {
            fast.put_direction(i, d);
            reference.direction[i] = d;
        }

        // Pool order gives (big + 1) - big == 0. Accumulating the two
        // active rows first would give a spurious candidate at q = 0.
        assert_eq!(compare_bfrt(&e, &mut fast, &mut reference, 2.5), Some((3, 2)));
        assert_eq!(fast.price[0].to_bits(), 0.0f64.to_bits());
        assert_eq!(fast.candidates[0].id, 1);
        assert_eq!(fast.candidates[1].id, 2);

        // Reuse with disappearing support and values on either side of PIVOT.
        let just_above = f64::from_bits(PIVOT.to_bits() + 1);
        for d in [PIVOT, just_above, -0.0] {
            while let Some(i) = fast.direction_rows.pop_first() {
                fast.direction[i] = 0.0;
            }
            reference.direction.fill(0.0);
            fast.put_direction(0, d);
            reference.direction[0] = d;
            compare_bfrt(&e, &mut fast, &mut reference, 1.0);
        }
    }

    // A parity-check fixture. Site 5 is in the parent prefix. Site 4
    // is free and exterior to every saved row.
    const HR: [&[usize]; 3] = [&[5, 0, 1], &[1, 2], &[3]];

    struct Small {
        free_bits: u64,
        selected_sites: Vec<usize>,
    }

    impl View for Small {
        fn n(&self) -> usize { 6 }
        fn m(&self) -> usize { HR.len() }
        fn words(&self) -> usize { 1 }

        fn nonempty_words(&self) -> Option<u64> {
            Some(u64::from(self.syndrome_word(0) != 0))
        }

        fn syndrome_word(&self, _: usize) -> u64 {
            (0..self.m()).fold(0, |w, r| w | (u64::from(self.odd(r)) << r))
        }

        fn odd(&self, r: usize) -> bool {
            HR[r].iter().filter(|q| self.selected_sites.contains(q)).count() & 1 != 0
        }

        fn avail(&self, r: usize) -> u64 {
            let mut bits = 0;
            for (p, &q) in HR[r].iter().enumerate() {
                if self.free(q) {
                    bits |= 1u64 << p;
                }
            }
            bits
        }

        fn width(&self, r: usize) -> usize { HR[r].len() }
        fn site(&self, r: usize, bit: usize) -> usize { HR[r][bit] }

        fn degree(&self, q: usize) -> usize {
            HR.iter().filter(|line| line.contains(&q)).count()
        }

        fn incident(&self, q: usize, j: usize) -> usize {
            (0..self.m()).filter(|&r| HR[r].contains(&q)).nth(j).unwrap()
        }

        fn free(&self, q: usize) -> bool { self.free_bits & (1u64 << q) != 0 }
        fn selected_len(&self) -> usize { self.selected_sites.len() }
        fn selected(&self, i: usize) -> usize { self.selected_sites[i] }
    }

    fn parent() -> Small {
        Small { free_bits: 0b1_1111, selected_sites: vec![5] }
    }

    fn slot(v: &Small) -> WarmSlot {
        let mut s = WarmSlot::new(v.n(), v.m());
        s.depth = Some(0);
        s.code_tag = 17;
        s.e.prefix.push(5);
        s.e.globals.extend_from_slice(&[1, 0, 2, 3]);
        s.e.bounds.extend_from_slice(&[
            Bound::Free, Bound::Free, Bound::Free, Bound::ForcedZero,
        ]);
        s.e.forced_by.extend_from_slice(&[NO, NO, NO, 2]);
        s.e.x.resize(4, 0.0);
        // x0 + x1 >= 1 and x1 - x2 >= 0, in local coordinates.
        s.e.rows.push(row(&[1, 0], NO_NEG, 1, 0));
        s.e.rows.push(row(&[0, 2], 1, 0, 1));
        s.certificate.build(&s.e, &[3.0, 1.0]);
        s.index_certificate(v.n());
        for r in 0..v.m() {
            s.guards.push(Check::read(v, r));
        }
        s
    }

    pub(super) fn check_completions<V: View>(
        v: &V, budget: Budget, result: W29ChildProbeResult, blocked: &[u16],
    ) {
        if v.n() > 12 {
            return;
        }
        let mut free = 0u64;
        for q in 0..v.n() {
            if v.free(q) {
                free |= 1u64 << q;
            }
        }

        let mut chosen = free;
        loop {
            let k = i64::from(chosen.count_ones());
            if k <= budget.b && (!budget.even || (k & 1) == budget.wt_parity) {
                let feasible = (0..v.m()).all(|r| {
                    let mut odd = v.odd(r);
                    for p in 0..v.width(r) {
                        if chosen & (1u64 << v.site(r, p)) != 0 {
                            odd = !odd;
                        }
                    }
                    !odd
                });
                if feasible {
                    assert_ne!(result.outcome, W29Pp1Outcome::Prune);
                    assert!(result.pp1_g2 >= 2 * (budget.b - k));
                    for &q in blocked {
                        assert_eq!(chosen & (1u64 << q), 0);
                    }
                }
            }
            if chosen == 0 {
                break;
            }
            chosen = (chosen - 1) & free;
        }
    }

    #[test]
    fn exhaustive_css_completions_and_child_masks() {
        let root = parent();
        let s = slot(&root);
        let mut fast = Temp::new(6, HR.len());
        let mut reference = Temp::new(6, HR.len());
        let mut projected = s.e.clone();
        reference.local_mark.next();
        for &q in s.e.globals.iter() {
            reference.local_mark.insert(q as usize);
        }

        // Every site outside the fixed prefix is free, fixed zero, or fixed one.
        for encoding in 0..3usize.pow(5) {
            let mut digits = encoding;
            let mut v = Small { free_bits: 0, selected_sites: vec![5] };
            for q in 0..5 {
                match digits % 3 {
                    0 => v.free_bits |= 1u64 << q,
                    1 => {}
                    2 => v.selected_sites.push(q),
                    _ => unreachable!(),
                }
                digits /= 3;
            }

            let mut dead = false;
            for (j, &q) in s.e.globals.iter().enumerate() {
                let q = q as usize;
                let one = v.selected_sites[1..].contains(&q);
                match descendant(s.e.bounds[j], v.free(q), one) {
                    Ok(bound) => projected.bounds[j] = bound,
                    Err(Failure::Dead) => dead = true,
                    Err(Failure::Cold) => panic!("fixture must extend the parent"),
                }
            }
            reference.pp1_domain = Domain::read(&projected, |q| v.free(q));

            for b in 0..=5 {
                for even in [false, true] {
                    let budget = Budget::new(v.selected_len(), b, even);
                    let expected = if dead {
                        DEAD
                    } else {
                        evaluate(&v, &projected, &s.certificate, &mut reference, budget, true)
                    };
                    let mut blocked = 0u64;
                    if expected.outcome == W29Pp1Outcome::Blocked {
                        for &q in reference.blocked.iter() {
                            blocked |= 1u64 << q;
                        }
                    }

                    let mut subset = v.free_bits;
                    loop {
                        let initial = subset | (1u64 << 63);
                        let mut mask = [initial];
                        // Stale scratch membership must never hide the exterior site.
                        fast.local_mark.next();
                        fast.local_mark.insert(4);
                        let actual = screen_child(&v, &s, &mut fast, budget, Some(&mut mask));
                        assert_eq!(actual, Some(expected));
                        assert_eq!(mask[0], initial & !blocked);
                        let removed = initial & !mask[0];
                        let ids: Vec<_> = (0..v.n())
                            .filter(|&q| removed & (1u64 << q) != 0)
                            .map(|q| q as u16)
                            .collect();
                        check_completions(&v, budget, actual.unwrap(), &ids);
                        if subset == 0 {
                            break;
                        }
                        subset = (subset - 1) & v.free_bits;
                    }
                }
            }
        }
    }

    #[test]
    fn screen_exterior_wide_skip_and_guard_failure() {
        let v = parent();
        let mut sc = W29Pp1SimplexScratch::new(v.n(), v.m());
        sc.slots[0] = slot(&v);

        let mut mask = [v.free_bits];
        let r = screen_child(
            &v, &sc.slots[0], &mut sc.temp, Budget::new(1, 1, false), Some(&mut mask),
        ).unwrap();
        assert_eq!(r.outcome, W29Pp1Outcome::Blocked);
        assert_eq!(r.pp1_g2, 0);
        assert_eq!(mask, [0b11]); // Negative, forced-zero, and exterior sites cleared.

        sc.work.prefix.push(4);
        let mut mask = [v.free_bits];
        let r = probe(&v, &mut sc, 0, 17, Budget::new(1, 16, false), Some(&mut mask), 2, false);
        assert_eq!(r.outcome, W29Pp1Outcome::Blocked);
        assert_eq!(r.pp1_g2, 30);
        assert_eq!(mask, [v.free_bits & !(1u64 << 3)]);
        assert_eq!(&sc.work.prefix[..], &[4]); // restore/copy did not run.
        assert_eq!(sc.temp.factor.calls, 0);

        // Make the saved guard describe a narrower available set.
        sc.slots[0].guards[0].avail = 0;
        let mut mask = [v.free_bits];
        assert_eq!(
            screen_child(
                &v, &sc.slots[0], &mut sc.temp, Budget::new(1, 1, false),
                Some(&mut mask),
            ),
            None,
        );
        assert_eq!(mask, [v.free_bits]);
    }
}

#[cfg(test)]
mod incremental_tests {
    use super::*;

    #[inline(never)]
    fn engine(n: usize, m: usize) -> WorkEngine {
        let mut e = WorkEngine::new(n, m);
        e.clear();
        for q in 0..n {
            e.globals.push(q as u16);
            e.bounds.push(Bound::Free);
            e.forced_by.push(NO);
            e.upper.push(false);
            e.x.push(0.0);
            e.rc.push(1.0);
        }
        e
    }

    #[inline(never)]
    fn cut(e: &mut WorkEngine, check: u16, sites: &[u16], odd: bool, neg: u8) {
        let i = e.rows.len();
        e.rows.push(Default::default());
        let r = &mut e.rows[i];
        r.check_id = check;
        r.len = sites.len() as _;
        r.sites[..sites.len()].copy_from_slice(sites);
        r.rhs = if odd { 1 } else { 0 };
        r.neg_pos = neg;
        e.surplus.push(r.dot(&e.x) - f64::from(r.rhs));
        e.w.push(0.0);
    }

    #[inline(never)]
    fn key(l: Option<Leaving>) -> Option<(usize, u64, u64)> {
        l.map(|l| (l.id, l.sign.to_bits(), l.gap.to_bits()))
    }

    #[inline(never)]
    fn check_tree(e: &WorkEngine, t: &Temp) {
        assert_eq!(key(leaving(e, t)), key(leaving_scan(e, t)));
    }

    #[inline(never)]
    fn check_fresh(e: &WorkEngine) {
        let mut fresh = e.clone();
        let mut t = Temp::new(e.x.len(), e.rows.len());
        let mut banks = [SparseLu::new(e.x.len())];
        t.maps(&fresh);
        assert!(refactor(&mut fresh, &mut t, &mut banks, 0));
        // These particular trajectories have integral, exactly representable values.
        assert_eq!(&e.x[..], &fresh.x[..]);
        assert_eq!(&e.surplus[..], &fresh.surplus[..]);
        assert_eq!(&e.w[..], &fresh.w[..]);
        assert_eq!(&e.rc[..], &fresh.rc[..]);
    }

    #[inline(never)]
    fn take_pivot(
        e: &mut WorkEngine, t: &mut Temp, banks: &mut [SparseLu],
        expected_leave: usize, expected_enter: usize, expected_flips: usize,
    ) {
        check_tree(e, t);
        let l = leaving(e, t).unwrap();
        assert_eq!(l.id, expected_leave);
        assert!(direction(e, t, banks, l));
        let (enter, flips) = bfrt(e, t, l.gap).unwrap();
        assert_eq!((enter, flips), (expected_enter, expected_flips));

        let before = t.factor.calls;
        let needs_factor = e.core.steps.len() + 1 >= REFACTOR;
        assert!(exchange(e, t, banks, 0, l, enter, flips));
        let extra = if needs_factor && !e.basic.is_empty() { 1 } else { 0 };
        assert_eq!(t.factor.calls, before + extra);
        check_tree(e, t);
        check_fresh(e);
    }

    #[test]
    #[inline(never)]
    fn column_flip_then_row_then_border() {
        let mut e = engine(5, 3);
        cut(&mut e, 0, &[0, 1, 2, 3], true, u8::MAX);
        cut(&mut e, 1, &[2], true, u8::MAX);
        cut(&mut e, 2, &[4], true, u8::MAX);
        e.active.push(0);
        e.basic.push(0);
        e.upper[1] = true;
        e.upper[2] = true;
        e.bounds[3] = Bound::One;

        let mut t = Temp::new(5, 3);
        let mut banks = [SparseLu::new(5)];
        t.index_cuts(&e);
        t.maps(&e);
        assert!(refactor(&mut e, &mut t, &mut banks, 0));
        assert_eq!(e.x[0], -2.0);

        take_pivot(&mut e, &mut t, &mut banks, 0, 2, 1);
        assert!(!e.upper[1]);
        assert_eq!(&e.x[..], &[0.0, 0.0, 0.0, 1.0, 0.0]);
        take_pivot(&mut e, &mut t, &mut banks, 6, 5, 0);
        take_pivot(&mut e, &mut t, &mut banks, 7, 4, 0);
        assert_eq!(&e.x[..], &[0.0, 0.0, 1.0, 1.0, 1.0]);
        assert!(leaving(&e, &t).is_none());
    }

    #[test]
    #[inline(never)]
    fn row_forward_image_differs_from_transpose_image() {
        let mut e = engine(2, 3);
        cut(&mut e, 0, &[0, 1], true, u8::MAX);
        cut(&mut e, 1, &[1], true, u8::MAX);
        cut(&mut e, 2, &[0], true, u8::MAX);
        e.basic.push(0);
        e.basic.push(1);
        e.active.push(0);
        e.active.push(1);

        let mut t = Temp::new(2, 3);
        let mut banks = [SparseLu::new(2)];
        t.index_cuts(&e);
        t.maps(&e);
        assert!(refactor(&mut e, &mut t, &mut banks, 0));
        // C = [[1,1],[0,1]], C^-1 e0 = [1,0], C^-T [1,0] = [1,-1].
        take_pivot(&mut e, &mut t, &mut banks, 4, 2, 0);
        assert_eq!(&e.x[..], &[1.0, 1.0]);
        assert_eq!(e.surplus[0], 1.0);
    }

    #[test]
    #[inline(never)]
    fn structural_leave_and_surplus_enter_shrinks_basis() {
        let mut e = engine(3, 1);
        cut(&mut e, 0, &[0, 1, 2], true, u8::MAX);
        e.bounds[1] = Bound::One;
        e.bounds[2] = Bound::One;
        e.basic.push(0);
        e.active.push(0);
        let mut t = Temp::new(3, 1);
        let mut banks = [SparseLu::new(3)];
        t.index_cuts(&e);
        t.maps(&e);
        assert!(refactor(&mut e, &mut t, &mut banks, 0));
        let calls_before = t.factor.calls;
        let steps_before = e.core.steps.len();
        take_pivot(&mut e, &mut t, &mut banks, 0, 3, 0);
        assert_eq!(t.factor.calls, calls_before);
        assert_eq!(e.core.steps.len(), steps_before + 1);
        assert_eq!(e.core.steps[steps_before].kind, Kind::Shrink);
        assert!(e.basic.is_empty());
        assert_eq!(t.cp[0], NO);
        assert_eq!(t.rp[0], NO);
    }

    #[test]
    #[inline(never)]
    fn warm_tighten_and_separate_update_tree() {
        let mut e = engine(3, 2);
        cut(&mut e, 0, &[0, 1], true, u8::MAX);
        e.basic.push(0);
        e.active.push(0);
        let mut t = Temp::new(3, 2);
        let mut banks = [SparseLu::new(3)];
        t.index_cuts(&e);
        t.maps(&e);
        assert!(refactor(&mut e, &mut t, &mut banks, 0));
        assert!(leaving(&e, &t).is_none());

        // Only a basic bound changes. tighten takes its no-solve path.
        e.bounds[0] = Bound::ForcedZero;
        assert!(tighten(&mut e, &mut t, &banks));
        check_tree(&e, &t);
        let l = leaving(&e, &t).unwrap();
        assert_eq!((l.id, l.sign, l.gap), (0, -1.0, 1.0));

        // A nonbasic value now changes, which takes the primal solve path.
        e.bounds[1] = Bound::One;
        assert!(tighten(&mut e, &mut t, &banks));
        check_tree(&e, &t);
        assert!(leaving(&e, &t).is_none());

        let mut row = e.rows[0];
        row.check_id = 1;
        row.len = 1;
        row.sites[0] = 2;
        t.families.push(Family { row, installed: 0 });
        assert_eq!(separate(&mut e, &mut t), 1);
        assert!(t.col_cuts[2].has(1));
        check_tree(&e, &t);
        assert_eq!(leaving(&e, &t).unwrap().id, 4);
        assert_eq!(separate(&mut e, &mut t), 0);
        check_tree(&e, &t);
    }

    fn syndrome(z: u32) -> u32 {
        ((z & 0b0011).count_ones() & 1)
            | (((z & 0b1111).count_ones() & 1) << 1)
    }

    fn check_certificate(
        e: &WorkEngine, t: &mut Temp, cert: &Q20Certificate,
        dense: &Q20Certificate, syn: u32, ones: u32, zeros: u32,
    ) {
        assert_eq!(cert.rhs, dense.rhs);
        assert_eq!(&cert.load[..], &dense.load[..]);
        assert_eq!(&cert.checks[..], &dense.checks[..]);

        let mut completions = 0u32;
        for z in 0u32..16 {
            if z & ones != ones || z & zeros != 0 || syndrome(z) != syn {
                continue;
            }
            completions |= 1u32 << z;
            let mut lhs = 0i128;
            for (q, &a) in cert.load.iter().enumerate() {
                if z & (1u32 << q) != 0 {
                    lhs += i128::from(a);
                }
            }
            assert!(lhs >= i128::from(cert.rhs));
        }

        for b in 0..=6 {
            let budget = Budget::new(ones.count_ones() as usize, b, false);
            let report = evaluate_weights(e, cert, t, budget, true, |_| {});
            let mut live = completions;
            while live != 0 {
                let z = live.trailing_zeros();
                live &= live - 1;
                let extra = (z & !ones).count_ones() as usize;
                if budget.effective < 0 || extra > budget.effective as usize
                    || budget.result(extra).outcome == W29Pp1Outcome::Prune
                {
                    continue;
                }
                assert!(report.outcome != W29Pp1Outcome::Prune);
                for &q in t.blocked.iter() {
                    assert_eq!(z & (1u32 << q), 0);
                }
            }
        }
    }

    #[test]
    #[inline(never)]
    fn all_ternary_assignments_and_syndromes_of_four_site_css_code() {
        // HX has supports {0,1} and {0,1,2,3}. HZ has support {2,3}.
        // The X/Z intersections have even sizes 0 and 2.
        let supports: [&[u16]; 2] = [&[0, 1], &[0, 1, 2, 3]];
        for syn in 0u32..4 {
            let mut e = engine(4, 2);
            for (j, sites) in supports.iter().enumerate() {
                if syn & (1 << j) != 0 {
                    cut(&mut e, j as u16, sites, true, u8::MAX);
                } else {
                    for p in 0..sites.len() {
                        cut(&mut e, j as u16, sites, false, p as u8);
                    }
                }
            }
            let mut t = Temp::new(4, 2);
            let mut banks = [SparseLu::new(4)];
            let mut cert = Q20Certificate::new(4);
            let mut dense = Q20Certificate::new(4);
            t.index_cuts(&e);

            for ternary in 0..3usize.pow(4) {
                let mut digits = ternary;
                let mut ones = 0u32;
                let mut zeros = 0u32;
                for q in 0..4 {
                    e.bounds[q] = match digits % 3 {
                        0 => Bound::Free,
                        1 => {
                            ones |= 1 << q;
                            Bound::One
                        }
                        _ => {
                            zeros |= 1 << q;
                            Bound::ForcedZero
                        }
                    };
                    digits /= 3;
                }
                reset_basis(&mut e, &mut t);
                for pivot in 0..=MAX_PIVOTS_CHILD {
                    check_tree(&e, &t);
                    cert.build_active(&e);
                    dense.build(&e, &e.w);
                    check_certificate(&e, &mut t, &cert, &dense, syn, ones, zeros);

                    let Some(l) = leaving(&e, &t) else { break };
                    if pivot == MAX_PIVOTS_CHILD {
                        break;
                    }
                    assert!(direction(&e, &mut t, &banks, l));
                    cert.build_direction(&e, &t);
                    dense.build(&e, &t.direction[..e.rows.len()]);
                    check_certificate(&e, &mut t, &cert, &dense, syn, ones, zeros);

                    let Some((enter, flips)) = bfrt(&e, &mut t, l.gap) else {
                        break;
                    };
                    assert!(exchange(&mut e, &mut t, &mut banks, 0, l, enter, flips));
                }
            }
        }
    }

    #[inline(never)]
    fn check_exchange_flip_chain(t: &mut Temp, pair: Row, seed: Leaving) {
        assert_eq!(pair.len, 2);
        assert_eq!(pair.sign(0), 1.0);
        assert_eq!(pair.sign(1), 1.0);

        let mut e = WorkEngine::empty();
        let n = 8;
        for _ in 0..n {
            e.bounds.push(Bound::Free);
            e.x.push(0.0);
            e.rc.push(0.0);
            e.upper.push(false);
        }

        // Row 0: x0 + x1 >= -1. Row 1: x2 + x3 >= -1.
        // Row 2: x4 + x5 >= 1. Variables 6 and 7 have no incidences.
        for (i, (q, rhs)) in [(0u16, -1), (2, -1), (4, 1)].into_iter().enumerate() {
            let mut row = pair;
            row.sites[0] = q;
            row.sites[1] = q + 1;
            row.rhs = rhs;
            e.rows.push(row);
            e.surplus.push(0.0);
            e.w.push(0.0);
            if i < 2 {
                e.basic.push(q);
                e.active.push(i as u16);
            }
        }
        e.upper[1] = true;

        t.cp[..n].fill(NO);
        t.rp[..3].fill(NO);
        t.cp[0] = 0;
        t.cp[2] = 1;
        t.rp[0] = 0;
        t.rp[1] = 1;
        t.col_cuts[..n].fill(PoolSet::empty());
        for i in 0..3 {
            t.col_cuts[2 * i].insert(i);
            t.col_cuts[2 * i + 1].insert(i);
        }
        t.direction_rows = PoolSet::empty();
        t.priced = VarSet::empty();
        t.direction[..3].fill(0.0);
        t.price[..n].fill(0.0);

        let mut banks = [SparseLu::new(n)];
        assert!(refactor(&mut e, t, &mut banks, 0));
        let mut expected_steps = 0;

        // The final shrink is run with x3 at its upper bound. Its initial
        // lower status also checks the independent fresh-state comparison.
        for (leave, gap, enter, flips, kind) in [
            (0usize, 2.0, n,     1usize, Kind::Shrink),
            (n + 2,  1.0, 4,     0,      Kind::Border),
            (2,      2.0, n + 1, 1,      Kind::Shrink),
        ] {
            if leave == 2 {
                // rc[3] == 0, so either nonbasic bound is dual feasible.
                e.upper[3] = true;
                assert!(primal(&mut e, t, &banks));
            }

            let l = Leaving { id: leave, sign: 1.0, ..seed };
            assert!(direction(&e, t, &banks, l));
            assert_eq!(bfrt(&e, t, gap), Some((enter, flips)));
            if flips != 0 {
                assert_eq!(t.candidates[0].id, leave + 1);
            }

            let before = t.factor.calls;
            assert!(exchange(&mut e, t, &mut banks, 0, l, enter, flips));
            expected_steps += 1;
            assert_eq!(t.factor.calls, before);
            assert_eq!(e.core.steps.len(), expected_steps);
            assert_eq!(e.core.steps[expected_steps - 1].kind, kind);

            let mut fresh = e.clone();
            let mut fresh_banks = [SparseLu::new(n)];
            assert!(refactor(&mut fresh, t, &mut fresh_banks, 0));
            for (lhs, rhs) in [
                (&e.x[..], &fresh.x[..]),
                (&e.rc[..], &fresh.rc[..]),
                (&e.w[..], &fresh.w[..]),
                (&e.surplus[..], &fresh.surplus[..]),
            ] {
                for (&x, &y) in lhs.iter().zip(rhs) {
                    assert!((x - y).abs() < 1e-12);
                }
            }
            let k = e.basic.len();
            for tr in [false, true] {
                for j in 0..k {
                    let mut x = vec![0.0; MAX_VARS];
                    x[j] = 1.0;
                    let mut y = x.clone();
                    e.core.solve(&mut x, k, tr, &banks, &mut t.permutation);
                    fresh.core.solve(&mut y, k, tr, &fresh_banks, &mut t.permutation);
                    for h in 0..k {
                        assert!((x[h] - y[h]).abs() < 1e-12);
                    }
                }
            }
            t.leave_tree.rebuild(&e, &t.rp);
        }
    }

    #[test]
    #[inline(never)]
    fn shrink_border_shrink_flip_chain() {
        let mut t = Temp::new(8, 3);
        let pair = Row {
            sites: [0; 10],
            len: 2,
            neg_pos: NO_NEG,
            rhs: 0,
            check_id: 0,
        };
        let seed = Leaving { id: 0, sign: 1.0, gap: 1.0 };
        check_exchange_flip_chain(&mut t, pair, seed);
    }
}

#[cfg(test)]
mod stage2_tests {
    use super::*;

    type Matrix = Vec<Vec<f64>>;

    #[inline(never)]
    fn dense_lu(a: &Matrix) -> SparseLu {
        let n = a.len();
        let mut lu = SparseLu::new(n);
        let mut f = FactorWork::new(n);
        assert!(lu.factor_rows(n, &mut f, |r, f| {
            for (c, &v) in a[r].iter().enumerate() {
                if v != 0.0 {
                    f.add(c, v);
                }
            }
        }));
        lu
    }

    #[inline(never)]
    fn check_residual(lu: &SparseLu, a: &Matrix) {
        let n = a.len();
        for tr in [false, true] {
            for rhs in 0..=n {
                let b: Vec<f64> = (0..n).map(|i| {
                    if rhs == n {
                        (i as f64 - 3.0) / 7.0
                    } else if rhs == i {
                        1.0
                    } else {
                        0.0
                    }
                }).collect();

                let mut x = b.clone();
                lu.solve(&mut x, tr, &mut vec![0.0; n]);
                for i in 0..n {
                    let mut v = 0.0;
                    let mut scale = b[i].abs().max(1.0);
                    for j in 0..n {
                        let aij = if tr { a[j][i] } else { a[i][j] };
                        v += aij * x[j];
                        scale += aij.abs() * x[j].abs();
                    }
                    assert!(
                        (v - b[i]).abs() <= 1e-10 * scale,
                        "n={n}, tr={tr}, rhs={rhs}, i={i}, got={v}, scale={scale}"
                    );
                }
            }
        }
    }

    // Call from the existing reused-bases test on each successful factor.
    #[inline(never)]
    pub(super) fn check_engine_factor(lu: &SparseLu, e: &WorkEngine, cp: &[u16]) {
        let n = e.basic.len();
        let mut a = vec![vec![0.0; n]; n];
        for (r, &rid) in e.active.iter().enumerate() {
            let row = &e.rows[rid as usize];
            for p in 0..row.len as usize {
                let c = cp[row.sites[p] as usize];
                if c != NO {
                    a[r][c as usize] += row.sign(p);
                }
            }
        }
        check_residual(lu, &a);
    }

    // Fraction-free elimination. Inputs here are small integers.
    #[inline(never)]
    fn full_rank(a: &Matrix) -> bool {
        let n = a.len();
        let mut m: Vec<Vec<i128>> = a.iter()
            .map(|row| row.iter().map(|&v| v as i128).collect())
            .collect();
        let mut prev = 1i128;
        for k in 0..n {
            let Some(r) = (k..n).find(|&r| m[r][k] != 0) else { return false };
            m.swap(k, r);
            let p = m[k][k];
            for i in k + 1..n {
                for j in k + 1..n {
                    let v = m[i][j] * p - m[i][k] * m[k][j];
                    assert_eq!(v % prev, 0);
                    m[i][j] = v / prev;
                }
                m[i][k] = 0;
            }
            prev = p;
        }
        true
    }

    fn random(s: &mut u32) -> u32 {
        *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *s >> 8
    }

    #[test]
    #[inline(never)]
    fn reused_factors_have_small_residuals_and_expected_rank() {
        let mut seed = 19u32;
        let mut lu = SparseLu::new(12);
        let mut f = FactorWork::new(12);

        for trial in 0..252 {
            let n = 3 + (random(&mut seed) as usize % 10);
            let mode = trial % 7;
            let mut raw = vec![Vec::<(usize, f64)>::new(); n];

            for (r, line) in raw.iter_mut().enumerate() {
                if mode == 1 || mode == 2 {
                    // Signed incidence chain with one anchoring unit row.
                    line.push((r, 1.0));
                    if r != 0 {
                        line.push((r - 1, -1.0));
                    }
                    if mode == 2 && r > 2 {
                        line.push((r - 3, 1.0));
                    }
                } else {
                    for c in 0..n {
                        let v = random(&mut seed);
                        if v % 4 == 0 || r == c {
                            line.push((c, if v & 16 == 0 { -1.0 } else { 1.0 }));
                        }
                    }
                }
            }

            match mode {
                2 => raw.reverse(),
                3 => raw[n - 1] = raw[0].clone(),
                4 => {
                    raw[0].push((1, 1.0));
                    raw[0].push((1, -1.0));
                    raw[1].push((0, 1.0));
                    raw[1].push((0, 1.0));
                }
                5 => {
                    for line in &mut raw {
                        line.retain(|&(c, _)| c != n - 1);
                    }
                }
                6 => {
                    for line in &mut raw {
                        for (c, _) in line {
                            *c = n - 1 - *c;
                        }
                    }
                }
                _ => {}
            }

            let mut a = vec![vec![0.0; n]; n];
            for r in 0..n {
                for &(c, v) in &raw[r] {
                    a[r][c] += v;
                }
            }
            let ok = lu.factor_rows(n, &mut f, |r, f| {
                for &(c, v) in &raw[r] {
                    f.add(c, v);
                }
            });
            assert_eq!(ok, full_rank(&a), "trial={trial}, n={n}");
            if ok {
                check_residual(&lu, &a);
            }
        }

        let weak = vec![
            vec![1.0, 0.0, 0.0],
            vec![32.0, 1.0, 1.0],
            vec![16.0, 1.0, -1.0],
        ];
        check_residual(&dense_lu(&weak), &weak);
        assert!(lu.factor_rows(0, &mut f, |_, _| unreachable!()));
        assert!(lu.diag.is_empty());
    }

    #[inline(never)]
    fn core_answer(core: &Core, banks: &[SparseLu], b: &[f64], tr: bool) -> Vec<f64> {
        let mut x = vec![f64::NAN; MAX_VARS];
        x[..b.len()].copy_from_slice(b);
        let mut tmp = vec![f64::NAN; MAX_VARS];
        core.solve(&mut x, b.len(), tr, banks, &mut tmp);
        x.truncate(b.len());
        x
    }

    #[inline(never)]
    fn check_core(core: &Core, banks: &[SparseLu], a: &Matrix) {
        let n = a.len();
        let fresh = dense_lu(a);
        for tr in [false, true] {
            for j in 0..=n {
                let mut b = vec![0.0; n];
                if j < n {
                    b[j] = 1.0;
                } else {
                    for (i, x) in b.iter_mut().enumerate() {
                        *x = (i as f64 + 0.25) / 3.0;
                    }
                }
                let got = core_answer(core, banks, &b, tr);
                fresh.solve(&mut b, tr, &mut vec![0.0; n]);
                for i in 0..n {
                    assert!((got[i] - b[i]).abs() < 1e-12,
                            "n={n}, tr={tr}, rhs={j}, i={i}");
                }
            }
        }
    }

    #[inline(never)]
    fn border(core: &mut Core, banks: &[SparseLu], a: &mut Matrix) {
        let n = a.len();
        let u: Vec<_> = (0..n).map(|r| a[r][0]).collect();
        let v = if n == 0 { vec![] } else { a[n - 1].clone() };
        let left = core_answer(core, banks, &u, false);
        let right = core_answer(core, banks, &v, true);
        let z = if n == 0 { 1.0 } else { 1.0 + a[n - 1][0] };
        let mut product = 0.0;
        for j in 0..n {
            product += v[j] * left[j];
        }
        assert!(core.push(Kind::Border, n, z - product, &left, &right));
        for r in 0..n {
            a[r].push(u[r]);
        }
        let mut bottom = v;
        bottom.push(z);
        a.push(bottom);
    }

    #[inline(never)]
    fn shrink(core: &mut Core, banks: &[SparseLu], a: &mut Matrix, r: usize, c: usize) {
        let mut rhs = vec![0.0; a.len()];
        rhs[r] = -1.0;
        let image = core_answer(core, banks, &rhs, false);
        assert!(core.push_at(Kind::Shrink, c, r, image[c], &image, &[]));
        a.swap_remove(r);
        for row in a {
            row.swap_remove(c);
        }
    }

    #[test]
    #[inline(never)]
    fn mixed_etas_reuse_coordinates_in_both_directions() {
        // cpos=1 and rpos=0 exercise different swap_remove permutations.
        let mut a = vec![vec![0.0, 1.0], vec![1.0, 1.0]];
        let banks = [dense_lu(&a)];
        let mut core = Core::new(MAX_VARS);
        core.bank = Some(0);

        shrink(&mut core, &banks, &mut a, 0, 1);
        check_core(&core, &banks, &a);
        border(&mut core, &banks, &mut a);
        check_core(&core, &banks, &a);

        let col = vec![2.0, 3.0];
        let image = core_answer(&core, &banks, &col, false);
        assert!(core.push(Kind::Column, 0, image[0], &image, &[]));
        a[0][0] = col[0];
        a[1][0] = col[1];
        check_core(&core, &banks, &a);

        let row = vec![1.0, -1.0];
        let image = core_answer(&core, &banks, &row, true);
        assert!(core.push(Kind::Row, 1, image[1], &image, &[]));
        a[1] = row;
        check_core(&core, &banks, &a);

        shrink(&mut core, &banks, &mut a, 1, 0);
        check_core(&core, &banks, &a);
        shrink(&mut core, &banks, &mut a, 0, 0);
        check_core(&core, &banks, &a);

        for _ in 0..3 {
            border(&mut core, &banks, &mut a);
            check_core(&core, &banks, &a);
        }
        for _ in 0..3 {
            let last = a.len() - 1;
            shrink(&mut core, &banks, &mut a, last, last);
            check_core(&core, &banks, &a);
        }
    }

    #[inline(never)]
    fn full_sort(v: &mut [Candidate], n: usize, mut gap: f64) -> Option<(usize, usize)> {
        v.sort_unstable_by(|a, b| {
            a.theta.total_cmp(&b.theta).then_with(|| a.id.cmp(&b.id))
        });
        for (j, c) in v.iter().enumerate() {
            if c.id >= n || c.repair >= gap {
                return Some((c.id, j));
            }
            gap -= c.repair;
        }
        None
    }

    #[inline(never)]
    pub(super) fn same_prefix(
        a: &[Candidate], b: &[Candidate], result: Option<(usize, usize)>,
    ) {
        assert_eq!(a.len(), b.len());
        let used = result.map_or(a.len(), |(_, j)| j);
        for i in 0..used {
            assert_eq!(a[i].id, b[i].id);
            assert_eq!(a[i].theta.to_bits(), b[i].theta.to_bits());
            assert_eq!(a[i].repair.to_bits(), b[i].repair.to_bits());
        }
    }

    #[test]
    #[inline(never)]
    fn window_boundaries_ties_surpluses_and_exhaustion() {
        for len in [0usize, 1, 8, 9, 40, 41, 168, 169, 350] {
            for n in [0, len / 2, len] {
                for flips in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33,
                              39, 40, 41, 127, 128, 167, 168, 169, 300, 351] {
                    for fractional in [false, true] {
                        let make = || -> Vec<Candidate> {
                            (0..len).rev().map(|id| Candidate {
                                id,
                                theta: (id / 5) as f64,
                                repair: if fractional { 0.1 + (id % 7) as f64 } else { 1.0 },
                            }).collect()
                        };
                        let mut v = make();
                        let mut reference = make();
                        let gap = flips as f64 + 1.0;
                        let expected = full_sort(&mut reference, n, gap);
                        let got = bfrt_select(&mut v, n, gap);
                        assert_eq!(got, expected);
                        same_prefix(&v, &reference, got);
                        if !fractional && n == len && flips < len {
                            assert_eq!(got, Some((flips, flips)));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod w29_stage2_tests {
    use super::*;

    const POISON: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

    fn key(l: Option<Leaving>) -> Option<(usize, u64, u64)> {
        l.map(|v| (v.id, v.sign.to_bits(), v.gap.to_bits()))
    }

    fn assert_live(actual: f64, expected: f64) {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    // Called with real factors by poison-scratch core fixtures.
    #[inline(never)]
    pub(super) fn check_lu_fixture(lu: &SparseLu) {
        let n = lu.diag.len();
        for tr in [false, true] {
            for case in 0..4 {
                let mut rhs = vec![POISON; n + 2];
                rhs[..n].fill(0.0);
                match case {
                    1 => {
                        for v in rhs[..n].iter_mut().step_by(2) {
                            *v = -0.0;
                        }
                    }
                    2 if n != 0 => rhs[n - 1] = 1.0,
                    3 if n != 0 => rhs[0] = POISON,
                    _ => {}
                }

                let mut expected = rhs.clone();
                let mut x = vec![POISON; n];
                for k in 0..n {
                    let src = if tr { lu.cols[k] } else { lu.rows[k] };
                    x[k] = expected[src as usize];
                }

                // Original arithmetic, including every zero division and scatter.
                for k in 0..n {
                    let v = if tr {
                        x[k] /= lu.diag[k];
                        x[k]
                    } else {
                        x[k]
                    };
                    let entries = if tr { lu.u(k) } else { lu.l(k) };
                    for e in entries {
                        assert!((e.i as usize) > k);
                        x[e.i as usize] -= e.a * v;
                    }
                }
                for k in (0..n).rev() {
                    let entries = if tr { lu.l(k) } else { lu.u(k) };
                    let mut correction = 0.0;
                    for e in entries {
                        correction += e.a * x[e.i as usize];
                    }
                    x[k] -= correction;
                    if !tr {
                        x[k] /= lu.diag[k];
                    }
                }
                for k in 0..n {
                    let dst = if tr { lu.rows[k] } else { lu.cols[k] };
                    expected[dst as usize] = x[k];
                }

                let mut tmp = vec![POISON; n + 2];
                lu.solve(&mut rhs, tr, &mut tmp);
                for k in 0..n {
                    assert_live(rhs[k], expected[k]);
                    assert_live(tmp[k], x[k]);
                }
                for k in n..n + 2 {
                    assert_eq!(rhs[k].to_bits(), POISON.to_bits());
                    assert_eq!(tmp[k].to_bits(), POISON.to_bits());
                }
            }
        }
    }

    #[test]
    #[inline(never)]
    fn zero_division_and_exceptional_scatter() {
        for z in [0.0_f64, -0.0] {
            for p in [2.0_f64, -2.0] {
                assert_eq!(pivot_div(z, p).to_bits(), (z / p).to_bits());
            }
        }
        assert_eq!(pivot_div(f64::from_bits(1), -2.0).to_bits(), FP_SIGN);

        let entries = [
            Entry { i: 0, a: 1.0 },
            Entry { i: 1, a: -1.0 },
            Entry { i: 2, a: f64::INFINITY },
        ];
        let mut x = [-0.0, -0.0, 1.0];
        let mut repair = true;
        solve_scatter(&entries, &mut x, -0.0, &mut repair);
        assert_eq!(x[0].to_bits(), 0);
        assert_eq!(x[1].to_bits(), FP_SIGN);
        assert!(x[2].is_nan());

        // A nonzero scatter can create a live NaN in an initially clean vector.
        let mut x = [f64::INFINITY];
        let mut repair = false;
        solve_scatter(&entries[..1], &mut x, f64::INFINITY, &mut repair);
        assert!(repair && x[0].is_nan());
    }

    fn one_eta(kind: Kind, aux: u16, pivot: f64) -> Core {
        let mut steps = Buffer::new(1);
        steps.push(Eta {
            kind, at: 0, aux, pivot, begin: 0, split: 1, end: 1,
        });
        let mut entries = Buffer::new(1);
        entries.push(Entry { i: 1, a: 1.0 });
        Core { bank: None, steps, entries }
    }

    #[test]
    #[inline(never)]
    fn core_zero_signs_and_poisoned_dimension_changes() {
        let mut core = one_eta(Kind::Column, 0, -1.0);
        let mut x = vec![POISON; MAX_VARS];
        let mut tmp = vec![POISON; MAX_VARS];
        x[0] = 0.0;
        x[1] = -0.0;
        core.solve(&mut x, 2, false, &[], &mut tmp);
        assert_eq!(x[0].to_bits(), FP_SIGN);
        assert_eq!(x[1].to_bits(), 0);

        core.steps.clear();
        core.solve(&mut x, 2, true, &[], &mut tmp);
        assert_eq!(x[0].to_bits(), FP_SIGN);
        assert_eq!(x[1].to_bits(), 0);
        assert!(x[2..].iter().all(|v| v.to_bits() == POISON.to_bits()));

        let shrink = one_eta(Kind::Shrink, 1, -2.0);
        for tr in [false, true] {
            x.fill(POISON);
            x[0] = 4.0;
            shrink.solve(&mut x, 1, tr, &[], &mut tmp);
            assert_eq!(x[0].to_bits(), 2.0_f64.to_bits());
            // x[1] was live at intermediate dimension two.
            assert!(x[2..].iter().all(|v| v.to_bits() == POISON.to_bits()));
            assert!(tmp.iter().all(|v| v.to_bits() == POISON.to_bits()));
        }
    }

    pub(super) fn check_separate_rebuild(e: &WorkEngine, t: &Temp) {
        let mut rebuilt = LeaveTree::new(0);
        rebuilt.rebuild(e, &t.rp);
        assert_eq!(key(t.leave_tree.root()), key(rebuilt.root()));
    }

    #[test]
    #[inline(never)]
    fn leave_tree_grows_from_one_and_rebuilds_with_ties() {
        let mut e = WorkEngine::empty();
        e.x.push(0.0);
        e.bounds.push(Bound::Free);
        let mut rp = Vec::new();
        let mut tree = LeaveTree::new(0);
        tree.rebuild(&e, &rp);
        assert_eq!(tree.active_base, 1);

        let mut expected = None;
        let mut best = 0.0;
        for s in [0.0_f64, -2.0, -4.0, -4.0, 0.0, -1.0, -4.0, -5.0, -5.0] {
            let i = e.rows.len();
            rp.push(NO);
            e.rows.push(Row::default());
            e.surplus.push(s);
            e.w.push(0.0);
            let id = e.x.len() + i;
            tree.set(id, surplus_score(s));

            if -s > best {
                best = -s;
                expected = Some((id, 1.0_f64.to_bits(), best.to_bits()));
            }
            assert_eq!(tree.active_base, (id + 1).next_power_of_two());
            assert_eq!(key(tree.root()), expected);
            tree.rebuild(&e, &rp);
            assert_eq!(key(tree.root()), expected);
        }

        tree.rebuild(&WorkEngine::empty(), &[]);
        assert_eq!(tree.active_base, 1);
        assert_eq!(key(tree.root()), None);
        tree.set(32, 0.0);
        assert_eq!(tree.active_base, 64);
        assert_eq!(key(tree.root()), None);

        tree.set(32, -3.0);
        tree.set(2, 3.0);
        assert_eq!(key(tree.root()), Some((2, 1.0_f64.to_bits(), 3.0_f64.to_bits())));
        tree.set(2, 0.0);
        assert_eq!(key(tree.root()), Some((32, (-1.0_f64).to_bits(), 3.0_f64.to_bits())));
    }

    fn row(sites: &[u16], neg_pos: u8) -> Row {
        let mut r = Row::default();
        r.len = sites.len() as u8;
        r.neg_pos = neg_pos;
        r.sites[..sites.len()].copy_from_slice(sites);
        r
    }

    #[test]
    #[inline(never)]
    fn eta_column_and_projected_product_match_dense_bits() {
        let rows = [
            row(&[2, 1], 0),
            row(&[2], u8::MAX),
            row(&[0], u8::MAX),
            row(&[2], u8::MAX),
        ];
        let rp = [1, NO, 0, 2];
        let active = [2_usize, 0, 3];
        let mut cuts = PoolSet::empty();
        for i in [0, 1, 3] {
            cuts.insert(i);
        }
        let mut col = [POISON; 3];
        fill_eta_column(&rows, &rp, cuts, 2, &mut col);
        for (h, &i) in active.iter().enumerate() {
            assert_eq!(col[h].to_bits(), rows[i].coefficient(2).to_bits());
        }

        let big = 18_014_398_509_481_984.0_f64;
        let a = [big, 1.0, -big, -0.0];
        let cp = [0, 1, 2, 3, NO];
        for r in [
            row(&[0, 2, 1, 4], u8::MAX),
            row(&[1, 0, 2, 1], 0),
            row(&[3, 4], 0),
            row(&[4], u8::MAX),
        ] {
            let mut b = [POISON; 4];
            r.project(&cp, 1.0, &mut b);
            let mut dense = 0.0;
            for j in 0..a.len() {
                dense += a[j] * b[j];
            }
            assert_eq!(eta_projected_product(&r, &cp, &a).to_bits(), dense.to_bits());
        }
    }

    #[test]
    fn warm_index_direct_reuse_matches_dense_across_sizes() {
        let mut slot = WarmSlot::new(0, 0);

        let mut check = |n: usize, vars: &[(u16, Bound)], written: &[usize]| {
            slot.e.globals.clear();
            slot.e.bounds.clear();
            slot.certificate.written = VarSet::empty();
            for &(q, bound) in vars {
                slot.e.globals.push(q);
                slot.e.bounds.push(bound);
            }
            for &j in written {
                slot.certificate.written.insert(j);
            }
            slot.index_certificate(n);

            let mut map = vec![u16::MAX; n];
            let mut words = vec![0_u64; n.div_ceil(64)];
            for (j, &(q, bound)) in vars.iter().enumerate() {
                let q = q as usize;
                map[q] = j as u16;
                let active = bound != Bound::Free || written.contains(&j);
                assert_eq!(slot.active_vars.has(j), active);
                if active {
                    words[q >> 6] |= 1_u64 << (q & 63);
                }
            }
            assert_eq!(&slot.local_of[..], map.as_slice());
            assert_eq!(&slot.active_words[..], words.as_slice());
        };

        check(65_536, &[(65_535, Bound::Free), (64, Bound::ForcedZero),
                        (0, Bound::Free)], &[0]);
        check(65_536, &[(7, Bound::Free), (8, Bound::Free)], &[1]);
        check(1, &[(0, Bound::ForcedZero)], &[]);
        check(0, &[], &[]);
        check(65, &[(64, Bound::Free)], &[]);
        check(65_536, &[(65_535, Bound::ForcedZero)], &[]);
        check(65_536, &[], &[]);
    }

    #[test]
    fn upper_lp_lb_q20_monotone_and_exact_parity() {
        // Monotonicity & exact fractional interpolation of `rank_positive` -> `lb_q20` across
        // rhs sweeps and parity-constrained budgets (no wrong-parity +Q_CERT inversion!).
        let base_pos = [4 * Q_CERT, 3 * Q_CERT, 2 * Q_CERT, Q_CERT];
        let mut prev_lb = -1i64;
        for step in 0..=40 {
            let rhs = (step as i64) * (Q_CERT / 4);
            let mut pos = base_pos;
            let (top, k_min, _cutoff, lb_q20) = rank_positive(&mut pos, 4, rhs);
            assert_eq!(top, 10 * Q_CERT);
            assert!(lb_q20 >= prev_lb, "lb_q20 must be monotone in rhs: step={step}");
            if rhs == 0 {
                assert_eq!(k_min, 0);
                assert_eq!(lb_q20, 0);
            } else {
                assert!(k_min >= 1 && k_min <= 4);
                let lo = ((k_min - 1) as i64) * Q_CERT;
                let hi = (k_min as i64) * Q_CERT;
                assert!(lb_q20 >= lo && lb_q20 <= hi);
            }
            // Verify `Budget::result_with_lb` preserves exact `pp1_g2` parity and `DEAD` (`i64::MAX`)
            // while never adding `+Q_CERT` to `lb_q20` on wrong-parity `k_min`!
            let b_even = Budget::new(0, 4, true);
            let r_even = b_even.result_with_lb(k_min, lb_q20);
            let r_legacy = b_even.result(k_min);
            assert_eq!(r_even.outcome, r_legacy.outcome);
            assert_eq!(r_even.pp1_g2, r_legacy.pp1_g2);
            if r_even.outcome == W29Pp1Outcome::Prune {
                assert_eq!(r_even.lb_q20, i64::MAX);
            } else {
                assert_eq!(r_even.lb_q20, lb_q20);
            }
            prev_lb = lb_q20;
        }
        // Specific exact check: rhs = 5.5 Q_CERT with pos = [4, 3, 2, 1] -> k_min = 2,
        // prev_sum = 4, last_a = 3, frac = 1.5/3 = 0.5 -> lb_q20 = 1.5 * Q_CERT!
        let mut pos = base_pos;
        let (_top, k_min, _cutoff, lb_q20) = rank_positive(&mut pos, 4, (11 * Q_CERT) / 2);
        assert_eq!(k_min, 2);
        assert_eq!(lb_q20, (3 * Q_CERT) / 2);
        // Exceeding `top` -> `DEAD` (`lb_q20 == i64::MAX`).
        let mut pos2 = base_pos;
        let (top2, _, _, _) = rank_positive(&mut pos2, 4, 11 * Q_CERT);
        assert!(top2 < 11 * Q_CERT);
    }
}
