//! Wave 17 and Wave 18 cokernel cascade, projected BZ, and exact kernel MITM.

#![allow(clippy::too_many_arguments)]

use std::cell::RefCell;
use std::mem::MaybeUninit;

use crate::csr::CsrCode;
use crate::simd::IsaLevel;
use crate::state::SearchState;

const MAX_COLS: usize = 255;
const MAX_COLS_512: usize = 511;
const MAX_N_SITES: usize = 48 * 64;
const MAX_BZ_NU: usize = 36;
const MAX_BZ_BLOCKS: usize = 12;
const MAX_MITM_NU: usize = 16;
const MAX_PROJ_NU: usize = 128;
const MAX_S1_VERIFY: usize = 16;
const MAX_S2_VERIFY: usize = 32;
const NONE: u16 = u16::MAX;

type Words<const W: usize> = [u64; W];
type Sig = [u64; 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17BzOutcome {
    Prune,
    ForceZero([u64; 8]),
    Continue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17CokerOutcome {
    Prune,
    Lifted,
    Continue,
}

macro_rules! word_bits {
    ($word:expr, $bit:ident, $body:block) => {{
        let mut remaining = $word;
        while remaining != 0 {
            let $bit = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            $body
        }
    }};
}

macro_rules! columns {
    ($words:expr, $col:ident, $body:block) => {{
        let board = &$words;
        for wi in 0..board.len() {
            word_bits!(board[wi], bit_index, {
                let $col = 64 * wi + bit_index;
                $body
            });
        }
    }};
}

macro_rules! column_rows {
    ($code:expr, $site:expr, $r:ident, $body:block) => {{
        let code = $code;
        let site = $site;
        if code.single_word_checks {
            for &entry in code.vc_packed(site) {
                let $r = (entry >> 6) as usize;
                $body
            }
        } else {
            for &entry in code.vc(site) {
                let $r = entry as usize;
                $body
            }
        }
    }};
}

#[inline(always)]
fn low_bits(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

#[inline(always)]
fn active<const W: usize>(cols: usize) -> Words<W> {
    let mut result = [0; W];
    for w in 0..W {
        result[w] = low_bits(cols.saturating_sub(64 * w));
    }
    result
}

#[inline(always)]
fn weight<const W: usize>(v: &Words<W>) -> usize {
    let mut n = 0u32;
    for &word in v {
        n += word.count_ones();
    }
    n as usize
}

#[inline(always)]
fn parity<const W: usize>(a: &Words<W>, b: &Words<W>) -> u64 {
    let mut folded = 0;
    for w in 0..W {
        folded ^= a[w] & b[w];
    }
    u64::from(folded.count_ones() & 1)
}

#[inline(always)]
fn xor<const W: usize>(a: &Words<W>, b: &Words<W>) -> Words<W> {
    let mut result = *a;
    for w in 0..W {
        result[w] ^= b[w];
    }
    result
}

#[inline(always)]
fn xor_tag(dst: &mut Sig, src: &Sig, kw: usize) {
    if kw == 1 {
        dst[0] ^= src[0];
    } else {
        for w in 0..kw {
            dst[w] ^= src[w];
        }
    }
}

#[inline(always)]
fn zero_tag(h: &Sig, kw: usize) -> bool {
    let mut bits = 0;
    for w in 0..kw {
        bits |= h[w];
    }
    bits == 0
}

#[inline(always)]
fn dual_kw(code: &CsrCode) -> usize {
    if code.g == 0 {
        0
    } else if !code.dual_col_u64.is_empty() {
        1
    } else if !code.dual_col_words.is_empty() && (1..=8).contains(&code.dual_k_words) {
        code.dual_k_words
    } else {
        0
    }
}

#[inline(always)]
fn dual_one(code: &CsrCode, q: usize) -> u64 {
    if code.dual_col_u64.is_empty() {
        code.dual_col_words[q]
    } else {
        code.dual_col_u64[q]
    }
}

#[inline(always)]
fn add_dual(code: &CsrCode, q: usize, h: &mut Sig, kw: usize) {
    if kw == 1 {
        h[0] ^= dual_one(code, q);
    } else {
        let base = q * kw;
        for w in 0..kw {
            h[w] ^= code.dual_col_words[base + w];
        }
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn hash_bucket(sig: u64, mask: usize) -> usize {
    let h = (sig ^ (sig >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    ((h ^ (h >> 33)) as usize) & mask
}

#[inline(always)]
fn forced<const W: usize>(mask: &Words<W>) -> W17BzOutcome {
    if *mask == [0; W] {
        W17BzOutcome::Continue
    } else {
        let mut result = [0; 8];
        result[..W].copy_from_slice(mask);
        W17BzOutcome::ForceZero(result)
    }
}

#[derive(Clone, Copy, Default)]
struct Flags {
    cascade: bool,
    bz: bool,
    cap256: bool,
    mitm: bool,
    wide: bool,
    proj: bool,
    lean: bool,
    w29_coker_512: bool,
    w29_bb_coker_fast: bool,
    w29_lp_coker_fast: bool,
    w29_lp_coker_k2: bool,
    w29_lp_coker_512: bool,
}

#[derive(Clone, Copy)]
struct Limit {
    budget: usize,
    wt: usize,
    f0: bool,
}

impl Limit {
    #[inline(always)]
    fn target(self) -> usize {
        self.budget.saturating_add(usize::from(!self.f0))
    }
}

#[derive(Clone, Copy)]
struct Space<'a, const W: usize> {
    cols: usize,
    x: &'a Words<W>,
    basis: &'a [Words<W>],
    h: &'a Sig,
    tags: &'a [Sig],
    kw: usize,
}

impl<'a, const W: usize> Space<'a, W> {
    #[inline(always)]
    fn new(
        cols: usize, x: &'a Words<W>, basis: &'a [Words<W>], h: &'a Sig,
        tags: &'a [Sig], kw: usize,
    ) -> Self {
        let kw = if tags.len() >= basis.len() { kw } else { 0 };
        Self { cols, x, basis, h, tags, kw }
    }
}

#[derive(Clone, Copy)]
struct TierPlanes<const W: usize> {
    tc0: Words<W>,
    tc1: Words<W>,
    tc2: Words<W>,
    non_b2: Words<W>,
}

impl<const W: usize> TierPlanes<W> {
    const ZERO: Self = Self {
        tc0: [0; W], tc1: [0; W], tc2: [0; W], non_b2: [0; W],
    };

    #[inline(always)]
    fn insert(&mut self, col: usize, cost: u8) {
        debug_assert!(cost <= 4);
        let w = col >> 6;
        let bit = 1u64 << (col & 63);
        if cost != 0 {
            self.non_b2[w] |= bit;
        }
        if cost & 4 != 0 {
            self.tc2[w] |= bit;
        } else {
            if cost & 2 != 0 { self.tc1[w] |= bit; }
            if cost & 1 != 0 { self.tc0[w] |= bit; }
        }
    }

    #[inline(always)]
    fn tier(&self, w: usize, t: usize) -> u64 {
        match t {
            4 => self.tc2[w],
            3 => self.tc1[w] & self.tc0[w],
            2 => self.tc1[w] & !self.tc0[w],
            _ => self.tc0[w] & !self.tc1[w],
        }
    }

    #[inline(always)]
    fn forbidden(&self, cols: &Words<W>, gap: i64) -> Words<W> {
        let mut f = [0; W];
        if gap < 4 {
            for w in 0..W {
                f[w] = cols[w] & match gap {
                    3 => self.tc2[w],
                    2 => self.tc2[w] | (self.tc1[w] & self.tc0[w]),
                    1 => self.tc2[w] | self.tc1[w],
                    0 => self.non_b2[w],
                    _ => u64::MAX,
                };
            }
        }
        f
    }

    #[inline(always)]
    fn cost(&self, x: &Words<W>) -> usize {
        let mut c0 = 0u32;
        let mut c1 = 0u32;
        let mut c2 = 0u32;
        for w in 0..W {
            c0 += (x[w] & self.tc0[w]).count_ones();
            c1 += (x[w] & self.tc1[w]).count_ones();
            c2 += (x[w] & self.tc2[w]).count_ones();
        }
        (c0 + 2 * c1 + 4 * c2) as usize
    }

    #[inline(always)]
    fn max_remaining(&self, available: &Words<W>) -> usize {
        for t in (1..=4).rev() {
            for w in 0..W {
                if available[w] & self.tier(w, t) != 0 {
                    return t;
                }
            }
        }
        0
    }
}

#[derive(Clone, Copy)]
struct Deficit<'a, const W: usize> {
    tp: &'a TierPlanes<W>,
    bound: usize,
}

struct Coverage<const W: usize> {
    active: Words<W>,
    union: Words<W>,
    any: bool,
}

impl<const W: usize> Coverage<W> {
    #[inline(always)]
    fn new(cols: usize) -> Self {
        Self { active: active(cols), union: [0; W], any: false }
    }

    #[inline(always)]
    fn record(&mut self, x: &Words<W>) -> bool {
        self.any = true;
        let mut missing = 0;
        for w in 0..W {
            self.union[w] |= x[w];
            missing |= self.active[w] & !self.union[w];
        }
        missing == 0
    }

    #[inline(always)]
    fn finish(self) -> W17BzOutcome {
        if !self.any {
            return W17BzOutcome::Prune;
        }
        let mut f = self.active;
        for w in 0..W {
            f[w] &= !self.union[w];
        }
        forced(&f)
    }
}

/// Implementors must admit an all-zero byte representation, including all fields.
unsafe trait ZeroScratch: Sized {
    fn zeroed_box() -> Box<Self> {
        let mut slot = Box::<Self>::new_uninit();
        // Initialize the allocation directly, including for debug-build test threads.
        unsafe {
            slot.as_mut_ptr().write_bytes(0, 1);
            slot.assume_init()
        }
    }
}

struct Basis<const W: usize, const N: usize> {
    v: [Words<W>; N],
    h: [Sig; N],
}

impl<const W: usize, const N: usize> Basis<W, N> {
    const ZERO: Self = Self { v: [[0; W]; N], h: [[0; 8]; N] };
}

unsafe impl<const W: usize, const N: usize> ZeroScratch for Basis<W, N> {}

struct Bank<const W: usize, const N: usize> {
    v: [Words<W>; N],
    one: [u64; N],
    many: [Sig; N],
}

impl<const W: usize, const N: usize> Bank<W, N> {
    const ZERO: Self = Self { v: [[0; W]; N], one: [0; N], many: [[0; 8]; N] };

    #[inline(always)]
    fn add_tag(&self, idx: usize, h: &mut Sig, kw: usize) {
        if kw == 1 {
            h[0] ^= self.one[idx];
        } else if kw > 1 {
            xor_tag(h, &self.many[idx], kw);
        }
    }

    #[inline(always)]
    fn combine_tags(&mut self, dst: usize, src: usize, kw: usize) {
        if kw == 1 {
            self.one[dst] ^= self.one[src];
        } else if kw > 1 {
            let h = self.many[src];
            xor_tag(&mut self.many[dst], &h, kw);
        }
    }

    #[inline(always)]
    fn load(&mut self, s: Space<'_, W>) {
        let n = s.basis.len();
        self.v[..n].copy_from_slice(s.basis);
        if s.kw == 1 {
            for i in 0..n {
                self.one[i] = s.tags[i][0];
            }
        } else if s.kw > 1 {
            self.many[..n].copy_from_slice(&s.tags[..n]);
        }
    }
}

struct BzBlock<const W: usize> {
    rank: usize,
    dim: usize,
    delta: usize,
    info: Words<W>,
    pc: [u16; MAX_BZ_NU],
    rows: Bank<W, MAX_BZ_NU>,
    outside: Words<W>,
    residual_h_zero: bool,
}

struct BzBlockCache<const W: usize> {
    built: usize,
    avail: Words<W>,
    work: Bank<W, MAX_BZ_NU>,
    blocks: [BzBlock<W>; MAX_BZ_BLOCKS],
}

unsafe impl<const W: usize> ZeroScratch for BzBlockCache<W> {}

struct ProjWork<const W: usize> {
    work: Basis<W, MAX_PROJ_NU>,
    out: Basis<W, MAX_PROJ_NU>,
    piv: Basis<W, MAX_PROJ_NU>,
    piv_bit: [u64; MAX_PROJ_NU],
    piv_word: [u8; MAX_PROJ_NU],
    cache_forb: Words<W>,
    cache_basis_ptr: usize,
    cache_in_len: usize,
    cache_kw: usize,
    cache_out_len: usize,
    piv_len: usize,
    cache_all_zero: bool,
    cache_valid: bool,
}

unsafe impl<const W: usize> ZeroScratch for ProjWork<W> {}

#[repr(C, align(64))]
struct KerMitmBuf<const W: usize> {
    xl_sh_w: [[u64; 256]; W],
    left_out: [[u64; 256]; W],
    left_sh: [[u64; 256]; W],
    right_only: [[u64; 256]; W],
    right_sh: [[u64; 256]; W],
    tmp_wt: [u64; 256],
    l_w1_u64: [u64; 256],
    dl_out_u64: [u64; 256],
    hl1: [u64; 256],
    hl: [Sig; 256],
    xl_full: [Words<W>; 256],
    left: Bank<W, 256>,
    right: Bank<W, 256>,
    m_sh: Words<W>,
    m_r_only: Words<W>,
    m_out_r: Words<W>,
    l_steps: usize,
    r_steps: usize,
    out_len: usize,
    ro_len: usize,
    sh_len: usize,
    out_words: [u8; W],
    ro_words: [u8; W],
    sh_words: [u8; W],
    count: [u16; 513],
    boff: [u16; 514],
    entry_weight: [u16; 256],
    entry_def: [u16; 256],
    cache_key: i8,
}

unsafe impl<const W: usize> ZeroScratch for KerMitmBuf<W> {}

impl<const W: usize> KerMitmBuf<W> {
    fn new_boxed() -> Box<Self> {
        let mut result = Self::zeroed_box();
        result.cache_key = -2;
        result
    }
}

struct Kernels<const W: usize> {
    bz: Option<Box<BzBlockCache<W>>>,
    bz_key: i8,
    mitm: Option<Box<KerMitmBuf<W>>>,
}

struct Work<const W: usize> {
    kernels: Kernels<W>,
    projection: Option<Box<ProjWork<W>>>,
}

impl<const W: usize> Work<W> {
    fn new() -> Self {
        Self {
            kernels: Kernels { bz: None, bz_key: -1, mitm: None },
            projection: None,
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.kernels.bz_key = -1;
        if let Some(buf) = self.kernels.mitm.as_mut() {
            buf.cache_key = -2;
        }
        if let Some(p) = self.projection.as_mut() {
            p.cache_valid = false;
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PivotRow<const W: usize> {
    p: Words<W>,
    combo: Words<W>,
}

/// 6-round Hacker's Delight SWAR `64x64` bit-matrix transpose (`dst[c]` bit `r` == `src[r]` bit `c`).
#[inline(always)]
fn transpose_64x64(src: &[u64; 64], dst: &mut [u64; 64]) {
    *dst = *src;
    let mut j = 32usize;
    let mut m = 0x0000_0000_FFFF_FFFFu64;
    while j != 0 {
        let mut k = 0usize;
        while k < 64 {
            for i in k..(k + j) {
                let a = dst[i];
                let b = dst[i + j];
                let t = ((a >> j) ^ b) & m;
                dst[i + j] = b ^ t;
                dst[i] = a ^ (t << j);
            }
            k += 2 * j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

struct CokerTable<const W: usize, const C: usize> {
    pivots: Vec<PivotRow<W>>,
    piv_row_id: [u16; C],
    p_sites: [u32; C],
    y_base_bits: Words<W>,
    cand_p: Vec<Words<W>>,
    coker_rows: Vec<(u16, Words<W>, u8)>,
    ker: Basis<W, MAX_BZ_NU>,
    full: Option<Box<Basis<W, MAX_PROJ_NU>>>,
    eff_one: [u64; C],
    eff_many: Vec<Sig>,
    // Wave LP-3 (`+lpck` L2): lazily populated eager `M = U^{-1} L` + `<= 128`-row coker bitplane.
    vc_hits: u16,
    vc_ready: bool,
    vc_h_valid: Words<W>,
    vc_x_base: Words<W>,
    vc_h_base: Sig,
    vc_m_row: Vec<Words<W>>,
    vc_col_x: Vec<Words<W>>,
    vc_col_h1: Vec<u64>,
    vc_col_hm: Vec<Sig>,
    coker_bp_ready: bool,
    coker_bp_ok: bool,
    coker_rhs_bits: [u64; 2],
    coker_col: Vec<[u64; 2]>,
}

impl<const W: usize, const C: usize> CokerTable<W, C> {
    fn new() -> Self {
        Self {
            pivots: vec![PivotRow { p: [0; W], combo: [0; W] }; C],
            piv_row_id: [0; C],
            p_sites: [0; C],
            y_base_bits: [0; W],
            cand_p: Vec::new(),
            coker_rows: Vec::new(),
            ker: Basis::ZERO,
            full: None,
            eff_one: [0; C],
            eff_many: Vec::new(),
            vc_hits: 0,
            vc_ready: false,
            vc_h_valid: [0; W],
            vc_x_base: [0; W],
            vc_h_base: [0; 8],
            vc_m_row: Vec::new(),
            vc_col_x: Vec::new(),
            vc_col_h1: Vec::new(),
            vc_col_hm: Vec::new(),
            coker_bp_ready: false,
            coker_bp_ok: false,
            coker_rhs_bits: [0; 2],
            coker_col: Vec::new(),
        }
    }

    fn new_boxed() -> Box<Self> { Box::new(Self::new()) }
}

struct CokerShared {
    row_to_piv: Vec<u16>,
    row_to_coker: Vec<u8>,
    row_epoch: Vec<u16>,
    cur_epoch: u16,
    cand_rows: Vec<u32>,
    chk_flip: Vec<u8>,
    touched_chks: Vec<u32>,
    sig_q: [u64; MAX_N_SITES],
    q_sites: [u16; MAX_N_SITES],
    q_def: [u8; MAX_N_SITES],
    q_active: [u16; MAX_N_SITES],
    head: [u16; 4096],
    next: [u16; MAX_N_SITES],
    q1_surv_mask: [u64; 48],
    #[cfg(test)]
    reference_checks: usize,
}

impl CokerShared {
    fn new() -> Self {
        Self {
            row_to_piv: Vec::new(), row_to_coker: Vec::new(), row_epoch: Vec::new(), cur_epoch: 0,
            cand_rows: Vec::new(), chk_flip: Vec::new(), touched_chks: Vec::new(),
            sig_q: [0; MAX_N_SITES], q_sites: [0; MAX_N_SITES],
            q_def: [0; MAX_N_SITES], q_active: [0; MAX_N_SITES],
            head: [NONE; 4096], next: [NONE; MAX_N_SITES], q1_surv_mask: [0; 48],
            #[cfg(test)]
            reference_checks: 0,
        }
    }

    fn ensure_m(&mut self, m: usize) {
        if self.row_epoch.len() < m {
            self.row_epoch.resize(m, 0);
            self.row_to_piv.resize(m, NONE);
            self.row_to_coker.resize(m, u8::MAX);
            self.chk_flip.resize(m, 0);
        }
        self.cand_rows.clear();
        if self.cand_rows.capacity() < m {
            self.cand_rows.reserve(m);
        }
    }

    #[inline(always)]
    fn next_epoch(&mut self, _m: usize) -> u16 {
        self.cur_epoch = self.cur_epoch.wrapping_add(1);
        if self.cur_epoch == 0 {
            self.row_epoch.fill(0);
            self.cur_epoch = 1;
        }
        self.cur_epoch
    }
}

struct CokerScratch {
    shared: CokerShared,
    t4: CokerTable<4, MAX_COLS>,
    t8: Option<Box<CokerTable<8, MAX_COLS_512>>>,
    w4: Work<4>,
    w8: Work<8>,
}

impl CokerScratch {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            shared: CokerShared::new(),
            t4: CokerTable::new(), t8: None,
            w4: Work::new(), w8: Work::new(),
        })
    }
}

thread_local! {
    static COKER_SCRATCH: RefCell<Option<Box<CokerScratch>>> = const { RefCell::new(None) };
}

#[inline(always)]
fn with_coker_scratch<R>(f: impl FnOnce(&mut CokerScratch) -> R) -> R {
    COKER_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        f(guard.get_or_insert_with(CokerScratch::new_boxed))
    })
}

struct Probe<'a, const W: usize> {
    end: usize,
    right: usize,
    yr_sh: Words<W>,
    rem: usize,
    right_w: usize,
    right_def: usize,
    def: Option<Deficit<'a, W>>,
    kw: usize,
    need_nz: bool,
    f0: bool,
}

#[inline(always)]
fn accept_lane<const W: usize>(
    buf: &KerMitmBuf<W>, p: &Probe<'_, W>, i: usize, coverage: &mut Coverage<W>,
) -> bool {
    if p.kw > 1 && buf.hl[i][..p.kw] == buf.right.many[p.right][..p.kw] {
        return false;
    }
    if !p.f0 {
        return true;
    }
    coverage.record(&xor(&buf.xl_full[i], &buf.right.v[p.right]))
}

macro_rules! vector_scan {
    ($feat:literal, $lanes:literal, $v:ty, $load:ident, $splat:ident,
     $xor:ident, $and:ident, $add:ident, $shift:ident) => {
        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn scan_prefix<const W: usize>(
            buf: &KerMitmBuf<W>, probe: &Probe<'_, W>, coverage: &mut Coverage<W>,
        ) -> bool {
            let zero = $splat(0);
            let sh_len = buf.sh_len;
            let mut yr = [zero; W];
            let mut tc0 = [zero; W];
            let mut tc1 = [zero; W];
            let mut tc2 = [zero; W];
            for k in 0..sh_len {
                let w = buf.sh_words[k] as usize;
                yr[k] = $splat(probe.yr_sh[w] as i64);
            }
            let mut max_def = 0;
            if let Some(d) = probe.def {
                max_def = d.bound.min(4 * W * 64);
                for k in 0..sh_len {
                    let w = buf.sh_words[k] as usize;
                    tc0[k] = $splat(d.tp.tc0[w] as i64);
                    tc1[k] = $splat(d.tp.tc1[w] as i64);
                    tc2[k] = $splat(d.tp.tc2[w] as i64);
                }
            }
            let weight_limit = _mm256_set1_epi64x(1 + probe.rem.min(W * 64) as i64);
            let def_limit = _mm256_set1_epi64x(1 + max_def as i64);
            let one = _mm256_set1_epi64x(1);
            let hr = _mm256_set1_epi64x(buf.right.one[probe.right] as i64);
            let right_def = $splat(probe.right_def as i64);
            let mut pos = 0;
            while pos < probe.end {
                // Each row has 256 initialized lanes. pos is a multiple of LANES.
                let mut wt = $load(buf.l_w1_u64.as_ptr().add(pos).cast::<$v>());
                let mut shared = [zero; W];
                for k in 0..sh_len {
                    let w = buf.sh_words[k] as usize;
                    let xl = $load(buf.xl_sh_w[w].as_ptr().add(pos).cast::<$v>());
                    shared[k] = $xor(xl, yr[k]);
                    wt = $add(wt, lane_popcount(shared[k]));
                }
                let used = (probe.end - pos).min($lanes);
                let mut hits = less_mask(wt, weight_limit) & ((1u32 << used) - 1);
                if hits != 0 && probe.def.is_some() {
                    let dl = $load(buf.dl_out_u64.as_ptr().add(pos).cast::<$v>());
                    let mut d0 = $add(dl, right_def);
                    let mut d1 = zero;
                    let mut d2 = zero;
                    for k in 0..sh_len {
                        d0 = $add(d0, lane_popcount($and(shared[k], tc0[k])));
                        d1 = $add(d1, lane_popcount($and(shared[k], tc1[k])));
                        d2 = $add(d2, lane_popcount($and(shared[k], tc2[k])));
                    }
                    let total = $add(d0, $add($shift::<1>(d1), $shift::<2>(d2)));
                    hits &= less_mask(total, def_limit);
                }
                if hits != 0 && probe.kw == 1 {
                    let hl = $load(buf.hl1.as_ptr().add(pos).cast::<$v>());
                    hits &= !equal_mask(hl, hr);
                }
                if hits != 0 && probe.need_nz && probe.right_w == 0 {
                    hits &= !less_mask(wt, one);
                }
                if hits != 0 && !probe.f0 && probe.kw <= 1 {
                    return true;
                }
                while hits != 0 {
                    let i = pos + hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    if accept_lane(buf, probe, i, coverage) {
                        return true;
                    }
                }
                pos += $lanes;
            }
            false
        }
    };
}

macro_rules! backend {
    (scalar $(, $feat:literal)?) => {
        $(#[target_feature(enable = $feat)])?
        #[inline]
        unsafe fn xor_pivot<const W: usize>(dst: &mut PivotRow<W>, src: &PivotRow<W>) {
            for w in 0..W {
                dst.p[w] ^= src.p[w];
                dst.combo[w] ^= src.combo[w];
            }
        }

        $(#[target_feature(enable = $feat)])?
        #[inline]
        unsafe fn batch_xor_weights<const W: usize>(
            src: &[[u64; 256]; W], words: &[u8; W], wlen: usize,
            base: &Words<W>, n: usize, out: &mut [u64; 256],
        ) {
            for i in 0..n {
                let mut wt = 0u64;
                for k in 0..wlen {
                    let w = words[k] as usize;
                    wt += u64::from((src[w][i] ^ base[w]).count_ones());
                }
                out[i] = wt;
            }
        }

        $(#[target_feature(enable = $feat)])?
        #[inline]
        unsafe fn scan_prefix<const W: usize>(
            buf: &KerMitmBuf<W>, p: &Probe<'_, W>, coverage: &mut Coverage<W>,
        ) -> bool {
            let sh_len = buf.sh_len;
            for i in 0..p.end {
                let mut x = [0; W];
                for k in 0..sh_len {
                    let w = buf.sh_words[k] as usize;
                    x[w] = buf.xl_sh_w[w][i] ^ p.yr_sh[w];
                }
                let wt = buf.l_w1_u64[i] as usize + weight(&x);
                if wt > p.rem || (p.need_nz && wt + p.right_w == 0) {
                    continue;
                }
                if let Some(d) = p.def {
                    if buf.dl_out_u64[i] as usize + p.right_def + d.tp.cost(&x) > d.bound {
                        continue;
                    }
                }
                if p.kw == 1 && buf.hl1[i] == buf.right.one[p.right] {
                    continue;
                }
                if accept_lane(buf, p, i, coverage) {
                    return true;
                }
            }
            false
        }
    };
    (ymm, $feat:literal) => {
        use std::arch::x86_64::*;

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn xor_pivot<const W: usize>(dst: &mut PivotRow<W>, src: &PivotRow<W>) {
            let d = (dst as *mut PivotRow<W>).cast::<__m256i>();
            let s = (src as *const PivotRow<W>).cast::<__m256i>();
            for i in 0..2 * W / 4 {
                _mm256_store_si256(d.add(i), _mm256_xor_si256(
                    _mm256_load_si256(d.add(i)), _mm256_load_si256(s.add(i)),
                ));
            }
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn lane_popcount(x: __m256i) -> __m256i {
            let lut = _mm256_setr_epi8(
                0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
                0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
            );
            let nibble = _mm256_set1_epi8(15);
            let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(x, nibble));
            let hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(x), nibble));
            _mm256_sad_epu8(_mm256_add_epi8(lo, hi), _mm256_setzero_si256())
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn less_mask(x: __m256i, limit: __m256i) -> u32 {
            _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(limit, x))) as u32
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn equal_mask(x: __m256i, tag: __m256i) -> u32 {
            _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(tag, x))) as u32
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn batch_xor_weights<const W: usize>(
            src: &[[u64; 256]; W], words: &[u8; W], wlen: usize,
            base: &Words<W>, n: usize, out: &mut [u64; 256],
        ) {
            let zero = _mm256_setzero_si256();
            let mut bv = [zero; W];
            for k in 0..wlen {
                let w = words[k] as usize;
                bv[k] = _mm256_set1_epi64x(base[w] as i64);
            }
            let mut pos = 0usize;
            while pos < n {
                let mut acc = zero;
                for k in 0..wlen {
                    let w = words[k] as usize;
                    let v = _mm256_load_si256(src[w].as_ptr().add(pos).cast::<__m256i>());
                    acc = _mm256_add_epi64(acc, lane_popcount(_mm256_xor_si256(v, bv[k])));
                }
                _mm256_store_si256(out.as_mut_ptr().add(pos).cast::<__m256i>(), acc);
                pos += 4;
            }
        }

        vector_scan!($feat, 4, __m256i, _mm256_load_si256, _mm256_set1_epi64x,
                     _mm256_xor_si256, _mm256_and_si256, _mm256_add_epi64, _mm256_slli_epi64);
    };
    (zmm, $feat:literal) => {
        use std::arch::x86_64::*;

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn xor_pivot<const W: usize>(dst: &mut PivotRow<W>, src: &PivotRow<W>) {
            let d = (dst as *mut PivotRow<W>).cast::<__m512i>();
            let s = (src as *const PivotRow<W>).cast::<__m512i>();
            for i in 0..2 * W / 8 {
                _mm512_store_si512(d.add(i), _mm512_xor_si512(
                    _mm512_load_si512(d.add(i)), _mm512_load_si512(s.add(i)),
                ));
            }
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn lane_popcount(x: __m512i) -> __m512i {
            _mm512_popcnt_epi64(x)
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn less_mask(x: __m512i, limit: __m256i) -> u32 {
            let lo = _mm512_castsi512_si256(x);
            let hi = _mm512_extracti64x4_epi64::<1>(x);
            let a = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(limit, lo)));
            let b = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(limit, hi)));
            (a | (b << 4)) as u32
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn equal_mask(x: __m512i, tag: __m256i) -> u32 {
            let lo = _mm512_castsi512_si256(x);
            let hi = _mm512_extracti64x4_epi64::<1>(x);
            let a = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(tag, lo)));
            let b = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(tag, hi)));
            (a | (b << 4)) as u32
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn batch_xor_weights<const W: usize>(
            src: &[[u64; 256]; W], words: &[u8; W], wlen: usize,
            base: &Words<W>, n: usize, out: &mut [u64; 256],
        ) {
            let zero = _mm512_setzero_si512();
            let mut bv = [zero; W];
            for k in 0..wlen {
                let w = words[k] as usize;
                bv[k] = _mm512_set1_epi64(base[w] as i64);
            }
            let mut pos = 0usize;
            while pos < n {
                let mut acc = zero;
                for k in 0..wlen {
                    let w = words[k] as usize;
                    let v = _mm512_load_si512(src[w].as_ptr().add(pos).cast::<__m512i>());
                    acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(v, bv[k])));
                }
                _mm512_store_si512(out.as_mut_ptr().add(pos).cast::<__m512i>(), acc);
                pos += 8;
            }
        }

        vector_scan!($feat, 8, __m512i, _mm512_load_si512, _mm512_set1_epi64,
                     _mm512_xor_si512, _mm512_and_si512, _mm512_add_epi64, _mm512_slli_epi64);
    };
    (zmm_v4, $feat:literal) => {
        use std::arch::x86_64::*;

        #[inline(always)]
        fn weight<const W: usize>(v: &Words<W>) -> usize {
            if W == 8 {
                unsafe {
                    let x = _mm512_loadu_si512(v.as_ptr().cast());
                    _mm512_reduce_add_epi64(_mm512_popcnt_epi64(x)) as usize
                }
            } else if W == 4 {
                unsafe {
                    let pc = _mm256_popcnt_epi64(_mm256_loadu_si256(v.as_ptr().cast()));
                    let mut lanes = [0u64; 4];
                    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), pc);
                    (lanes[0] + lanes[1] + lanes[2] + lanes[3]) as usize
                }
            } else {
                super::weight(v)
            }
        }

        #[inline(always)]
        fn xor<const W: usize>(a: &Words<W>, b: &Words<W>) -> Words<W> {
            let mut result = [0u64; W];
            if W == 8 {
                unsafe {
                    let va = _mm512_loadu_si512(a.as_ptr().cast());
                    let vb = _mm512_loadu_si512(b.as_ptr().cast());
                    _mm512_storeu_si512(result.as_mut_ptr().cast(), _mm512_xor_si512(va, vb));
                }
                result
            } else if W == 4 {
                unsafe {
                    let va = _mm256_loadu_si256(a.as_ptr().cast());
                    let vb = _mm256_loadu_si256(b.as_ptr().cast());
                    _mm256_storeu_si256(result.as_mut_ptr().cast(), _mm256_xor_si256(va, vb));
                }
                result
            } else {
                super::xor(a, b)
            }
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn xor_pivot<const W: usize>(dst: &mut PivotRow<W>, src: &PivotRow<W>) {
            let d = (dst as *mut PivotRow<W>).cast::<__m512i>();
            let s = (src as *const PivotRow<W>).cast::<__m512i>();
            for i in 0..2 * W / 8 {
                _mm512_store_si512(d.add(i), _mm512_xor_si512(
                    _mm512_load_si512(d.add(i)), _mm512_load_si512(s.add(i)),
                ));
            }
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn lane_popcount(x: __m512i) -> __m512i {
            _mm512_popcnt_epi64(x)
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn less_mask(x: __m512i, limit: __m256i) -> u32 {
            let lim512 = _mm512_set1_epi64(_mm_cvtsi128_si64(_mm256_castsi256_si128(limit)));
            u32::from(_mm512_cmpgt_epi64_mask(lim512, x))
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn equal_mask(x: __m512i, tag: __m256i) -> u32 {
            let tag512 = _mm512_set1_epi64(_mm_cvtsi128_si64(_mm256_castsi256_si128(tag)));
            u32::from(_mm512_cmpeq_epi64_mask(tag512, x))
        }

        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn batch_xor_weights<const W: usize>(
            src: &[[u64; 256]; W], words: &[u8; W], wlen: usize,
            base: &Words<W>, n: usize, out: &mut [u64; 256],
        ) {
            let zero = _mm512_setzero_si512();
            let mut bv = [zero; W];
            for k in 0..wlen {
                let w = words[k] as usize;
                bv[k] = _mm512_set1_epi64(base[w] as i64);
            }
            let mut pos = 0usize;
            while pos < n {
                let mut acc = zero;
                for k in 0..wlen {
                    let w = words[k] as usize;
                    let v = _mm512_load_si512(src[w].as_ptr().add(pos).cast::<__m512i>());
                    acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(v, bv[k])));
                }
                _mm512_store_si512(out.as_mut_ptr().add(pos).cast::<__m512i>(), acc);
                pos += 8;
            }
        }

        vector_scan!($feat, 8, __m512i, _mm512_load_si512, _mm512_set1_epi64,
                     _mm512_xor_si512, _mm512_and_si512, _mm512_add_epi64, _mm512_slli_epi64);
    };
}

macro_rules! mitm_functions {
    ($(#[$a:meta])*) => {
        $(#[$a])*
        #[inline]
        unsafe fn expand_gray<const W: usize>(
            dst: &mut Bank<W, 256>, g: &Bank<W, MAX_MITM_NU>, order: &[usize], kw: usize,
        ) {
            dst.v[0] = [0; W];
            dst.one[0] = 0;
            dst.many[0] = [0; 8];
            for step in 1..(1usize << order.len()) {
                let j = order[step.trailing_zeros() as usize];
                dst.v[step] = xor(&dst.v[step - 1], &g.v[j]);
                if kw == 1 {
                    dst.one[step] = dst.one[step - 1] ^ g.one[j];
                } else if kw > 1 {
                    let mut h = dst.many[step - 1];
                    xor_tag(&mut h, &g.many[j], kw);
                    dst.many[step] = h;
                }
            }
        }

        $(#[$a])*
        unsafe fn prepare_mitm<const W: usize>(
            buf: &mut KerMitmBuf<W>, s: Space<'_, W>, key: i8,
        ) {
            let n = s.basis.len();
            let valid = active::<W>(s.cols);
            let mut g = Bank::<W, MAX_MITM_NU>::ZERO;
            g.load(s);
            let mut weights = [0; MAX_MITM_NU];
            let mut order = [0; MAX_MITM_NU];
            for i in 0..n {
                for w in 0..W {
                    g.v[i][w] &= valid[w];
                }
                weights[i] = weight(&g.v[i]);
                order[i] = i;
            }
            for i in 0..n {
                for j in i + 1..n {
                    let v = xor(&g.v[i], &g.v[j]);
                    let pop = weight(&v);
                    let (dst, src) = if pop < weights[i] {
                        (i, j)
                    } else if pop < weights[j] {
                        (j, i)
                    } else {
                        continue;
                    };
                    g.v[dst] = v;
                    weights[dst] = pop;
                    g.combine_tags(dst, src, s.kw);
                }
            }
            for i in 1..n {
                let idx = order[i];
                let mut j = i;
                while j > 0 && weights[order[j - 1]] < weights[idx] {
                    order[j] = order[j - 1];
                    j -= 1;
                }
                order[j] = idx;
            }

            let mut left = [0; 8];
            let mut right = [0; 8];
            let (mut nl, mut nr) = (0, 0);
            let (mut ul, mut ur) = ([0u64; W], [0u64; W]);
            for &j in &order[..n] {
                let take_left = if nl == n / 2 {
                    false
                } else if nr == n - n / 2 {
                    true
                } else {
                    let (mut a, mut b) = (0u32, 0u32);
                    for w in 0..W {
                        a += ((ul[w] | g.v[j][w]) & ur[w]).count_ones();
                        b += ((ur[w] | g.v[j][w]) & ul[w]).count_ones();
                    }
                    a < b || (a == b && nl <= nr)
                };
                if take_left {
                    left[nl] = j;
                    nl += 1;
                    for w in 0..W { ul[w] |= g.v[j][w]; }
                } else {
                    right[nr] = j;
                    nr += 1;
                    for w in 0..W { ur[w] |= g.v[j][w]; }
                }
            }
            let (mut out_len, mut ro_len, mut sh_len) = (0usize, 0usize, 0usize);
            for w in 0..W {
                buf.m_sh[w] = ul[w] & ur[w];
                buf.m_r_only[w] = ur[w] & !ul[w];
                buf.m_out_r[w] = valid[w] & !ur[w];
                if buf.m_out_r[w] != 0 {
                    buf.out_words[out_len] = w as u8;
                    out_len += 1;
                }
                if buf.m_r_only[w] != 0 {
                    buf.ro_words[ro_len] = w as u8;
                    ro_len += 1;
                }
                if buf.m_sh[w] != 0 {
                    buf.sh_words[sh_len] = w as u8;
                    sh_len += 1;
                }
            }
            buf.out_len = out_len;
            buf.ro_len = ro_len;
            buf.sh_len = sh_len;
            expand_gray(&mut buf.left, &g, &left[..nl], s.kw);
            expand_gray(&mut buf.right, &g, &right[..nr], s.kw);
            buf.l_steps = 1 << nl;
            buf.r_steps = 1 << nr;
            for k in 0..out_len {
                let w = buf.out_words[k] as usize;
                let mask = buf.m_out_r[w];
                for i in 0..buf.l_steps {
                    buf.left_out[w][i] = buf.left.v[i][w] & mask;
                }
            }
            for k in 0..sh_len {
                let w = buf.sh_words[k] as usize;
                let mask = buf.m_sh[w];
                for i in 0..buf.l_steps {
                    buf.left_sh[w][i] = buf.left.v[i][w] & mask;
                }
                for i in 0..buf.r_steps {
                    buf.right_sh[w][i] = buf.right.v[i][w] & mask;
                }
            }
            for k in 0..ro_len {
                let w = buf.ro_words[k] as usize;
                let mask = buf.m_r_only[w];
                for i in 0..buf.r_steps {
                    buf.right_only[w][i] = buf.right.v[i][w] & mask;
                }
            }
            buf.cache_key = key;
        }

        $(#[$a])*
        pub(super) unsafe fn exact_kernel_mitm<const W: usize>(
            buf: &mut KerMitmBuf<W>, s: Space<'_, W>, lim: Limit,
            def: Option<Deficit<'_, W>>, key: i8, fast: bool,
        ) -> W17BzOutcome {
            if !(9..=MAX_MITM_NU).contains(&s.basis.len()) {
                return W17BzOutcome::Continue;
            }
            let mut coverage = Coverage::<W>::new(s.cols);
            let mut x0 = *s.x;
            for w in 0..W { x0[w] &= coverage.active[w]; }
            if fast && !lim.f0 && valid(&x0, s.h, s.kw, lim, def) {
                return W17BzOutcome::Continue;
            }
            if buf.cache_key != key {
                prepare_mitm(buf, s, key);
            }

            let cap = lim.budget.min(s.cols).min(W * 64);
            buf.count[..=cap].fill(0);
            let mut min_w1 = usize::MAX;
            let mut max_w1 = 0;
            if fast {
                let mut xo = [0u64; W];
                let mut xs = [0u64; W];
                let mut xr = [0u64; W];
                for k in 0..buf.out_len {
                    let w = buf.out_words[k] as usize;
                    xo[w] = x0[w] & buf.m_out_r[w];
                }
                for k in 0..buf.sh_len {
                    let w = buf.sh_words[k] as usize;
                    xs[w] = x0[w] & buf.m_sh[w];
                }
                for k in 0..buf.ro_len {
                    let w = buf.ro_words[k] as usize;
                    xr[w] = x0[w] & buf.m_r_only[w];
                }
                batch_xor_weights(
                    &buf.left_out, &buf.out_words, buf.out_len, &xo, buf.l_steps, &mut buf.tmp_wt,
                );
                for i in 0..buf.l_steps {
                    let w1 = buf.tmp_wt[i] as usize;
                    buf.entry_weight[i] = NONE;
                    if w1 > cap { continue; }
                    if let Some(d) = def {
                        let mut outside = [0u64; W];
                        for k in 0..buf.out_len {
                            let w = buf.out_words[k] as usize;
                            outside[w] = xo[w] ^ buf.left_out[w][i];
                        }
                        let cost = d.tp.cost(&outside);
                        if cost > d.bound { continue; }
                        buf.entry_def[i] = cost as u16;
                    }
                    buf.entry_weight[i] = w1 as u16;
                    buf.count[w1] += 1;
                    min_w1 = min_w1.min(w1);
                    max_w1 = max_w1.max(w1);
                }
                if min_w1 == usize::MAX { return W17BzOutcome::Prune; }

                let mut offset = 0u16;
                for w1 in 0..=max_w1 {
                    let n = buf.count[w1];
                    buf.boff[w1] = offset;
                    buf.count[w1] = offset;
                    offset += n;
                }
                buf.boff[max_w1 + 1] = offset;

                for i in 0..buf.l_steps {
                    let bucket = buf.entry_weight[i];
                    if bucket == NONE { continue; }
                    let cursor = &mut buf.count[bucket as usize];
                    let pos = *cursor as usize;
                    *cursor += 1;
                    buf.l_w1_u64[pos] = u64::from(bucket);
                    for k in 0..buf.sh_len {
                        let w = buf.sh_words[k] as usize;
                        buf.xl_sh_w[w][pos] = xs[w] ^ buf.left_sh[w][i];
                    }
                    if lim.f0 { buf.xl_full[pos] = xor(&x0, &buf.left.v[i]); }
                    if def.is_some() { buf.dl_out_u64[pos] = u64::from(buf.entry_def[i]); }
                    if s.kw == 1 {
                        buf.hl1[pos] = s.h[0] ^ buf.left.one[i];
                    } else if s.kw > 1 {
                        let mut tag = *s.h;
                        xor_tag(&mut tag, &buf.left.many[i], s.kw);
                        buf.hl[pos] = tag;
                    }
                }

                batch_xor_weights(
                    &buf.right_only, &buf.ro_words, buf.ro_len, &xr, buf.r_steps, &mut buf.tmp_wt,
                );
                for i in 0..buf.r_steps {
                    let right_w = buf.tmp_wt[i] as usize;
                    if right_w > lim.budget { continue; }
                    let rem = lim.budget - right_w;
                    if rem < min_w1 { continue; }
                    let mut right_def = 0;
                    if let Some(d) = def {
                        let mut right_only = [0u64; W];
                        for k in 0..buf.ro_len {
                            let w = buf.ro_words[k] as usize;
                            right_only[w] = xr[w] ^ buf.right_only[w][i];
                        }
                        right_def = d.tp.cost(&right_only);
                        if right_def > d.bound { continue; }
                    }
                    let mut yr_sh = [0u64; W];
                    for k in 0..buf.sh_len {
                        let w = buf.sh_words[k] as usize;
                        yr_sh[w] = buf.right_sh[w][i];
                    }
                    let probe = Probe {
                        end: buf.boff[rem.min(max_w1) + 1] as usize,
                        right: i, yr_sh, rem, right_w, right_def, def, kw: s.kw,
                        need_nz: s.kw == 0 && lim.wt == 0, f0: lim.f0,
                    };
                    if scan_prefix(buf, &probe, &mut coverage) {
                        return W17BzOutcome::Continue;
                    }
                }
                return coverage.finish();
            }

            for i in 0..buf.l_steps {
                let mut outside = [0; W];
                for w in 0..W {
                    outside[w] = (x0[w] ^ buf.left.v[i][w]) & buf.m_out_r[w];
                }
                let w1 = weight(&outside);
                buf.entry_weight[i] = NONE;
                if w1 > cap { continue; }
                if let Some(d) = def {
                    let cost = d.tp.cost(&outside);
                    if cost > d.bound { continue; }
                    buf.entry_def[i] = cost as u16;
                }
                buf.entry_weight[i] = w1 as u16;
                buf.count[w1] += 1;
                min_w1 = min_w1.min(w1);
                max_w1 = max_w1.max(w1);
            }
            if min_w1 == usize::MAX { return W17BzOutcome::Prune; }

            let mut offset = 0u16;
            for w1 in 0..=max_w1 {
                let n = buf.count[w1];
                buf.boff[w1] = offset;
                buf.count[w1] = offset;
                offset += n;
            }
            buf.boff[max_w1 + 1] = offset;

            for i in 0..buf.l_steps {
                let bucket = buf.entry_weight[i];
                if bucket == NONE { continue; }
                let cursor = &mut buf.count[bucket as usize];
                let pos = *cursor as usize;
                *cursor += 1;
                buf.l_w1_u64[pos] = u64::from(bucket);
                let full = xor(&x0, &buf.left.v[i]);
                for w in 0..W { buf.xl_sh_w[w][pos] = full[w] & buf.m_sh[w]; }
                if lim.f0 { buf.xl_full[pos] = full; }
                if def.is_some() { buf.dl_out_u64[pos] = u64::from(buf.entry_def[i]); }
                if s.kw == 1 {
                    buf.hl1[pos] = s.h[0] ^ buf.left.one[i];
                } else if s.kw > 1 {
                    let mut tag = *s.h;
                    xor_tag(&mut tag, &buf.left.many[i], s.kw);
                    buf.hl[pos] = tag;
                }
            }

            for i in 0..buf.r_steps {
                let mut right_only = [0; W];
                let mut yr_sh = [0; W];
                for w in 0..W {
                    let yr = buf.right.v[i][w];
                    right_only[w] = (x0[w] ^ yr) & buf.m_r_only[w];
                    yr_sh[w] = yr & buf.m_sh[w];
                }
                let right_w = weight(&right_only);
                if right_w > lim.budget { continue; }
                let rem = lim.budget - right_w;
                if rem < min_w1 { continue; }
                let mut right_def = 0;
                if let Some(d) = def {
                    right_def = d.tp.cost(&right_only);
                    if right_def > d.bound { continue; }
                }
                let probe = Probe {
                    end: buf.boff[rem.min(max_w1) + 1] as usize,
                    right: i, yr_sh, rem, right_w, right_def, def, kw: s.kw,
                    need_nz: s.kw == 0 && lim.wt == 0, f0: lim.f0,
                };
                if scan_prefix(buf, &probe, &mut coverage) {
                    return W17BzOutcome::Continue;
                }
            }
            coverage.finish()
        }
    };
}

macro_rules! bz_functions {
    ($(#[$a:meta])*) => {
        $(#[$a])*
        #[inline]
        unsafe fn valid<const W: usize>(
            x: &Words<W>, h: &Sig, kw: usize, lim: Limit, def: Option<Deficit<'_, W>>,
        ) -> bool {
            let wt = weight(x);
            if wt > lim.budget { return false; }
            if let Some(d) = def {
                if d.tp.cost(x) > d.bound { return false; }
            }
            if kw == 0 { lim.wt != 0 || wt != 0 } else { !zero_tag(h, kw) }
        }

        $(#[$a])*
        #[inline]
        unsafe fn block_valid<const W: usize>(
            block: &BzBlock<W>, mut x: Words<W>, mut h: Sig, kw: usize,
            lim: Limit, def: Option<Deficit<'_, W>>,
        ) -> bool {
            if block.dim <= 3 {
                for step in 0..(1usize << block.dim) {
                    if step != 0 {
                        let j = block.rank + step.trailing_zeros() as usize;
                        x = xor(&x, &block.rows.v[j]);
                        block.rows.add_tag(j, &mut h, kw);
                    }
                    if valid(&x, &h, kw, lim, def) { return true; }
                }
                return false;
            }
            if kw != 0 && block.residual_h_zero && zero_tag(&h, kw) { return false; }
            for w in 0..W { x[w] &= block.outside[w]; }
            if weight(&x) > lim.budget { return false; }
            if let Some(d) = def { return d.tp.cost(&x) <= d.bound; }
            true
        }

        $(#[$a])*
        unsafe fn build_block<const W: usize>(
            cache: &mut BzBlockCache<W>, n: usize, kw: usize,
            def: Option<Deficit<'_, W>>, fallback: bool,
        ) -> bool {
            if cache.built == MAX_BZ_BLOCKS || cache.avail == [0; W] { return false; }
            let mut rem = cache.avail;
            let mut info = [0; W];
            let mut rank = 0usize;
            let mut ranked = def.is_some();
            let mut delta = if ranked { 4 } else { 1 };
            let block = &mut cache.blocks[cache.built];
            let work = &mut cache.work;

            'rows: while rank < n {
                let mut tier = if ranked { 4 } else { 0 };
                let (chosen, mask) = loop {
                    if tier == 0 && ranked {
                        if rank != 0 || !fallback { break 'rows; }
                        ranked = false;
                        delta = 0;
                    }
                    let mut mask = rem;
                    if tier != 0 {
                        let tp = def.unwrap().tp;
                        for w in 0..W { mask[w] &= tp.tier(w, tier); }
                    }
                    let mut best = n;
                    let mut cost = u32::MAX;
                    for i in rank..n {
                        let mut p = 0u32;
                        for w in 0..W { p += (work.v[i][w] & mask[w]).count_ones(); }
                        if p != 0 && p < cost {
                            best = i;
                            cost = p;
                            if p == 1 { break; }
                        }
                    }
                    if best != n { break (best, mask); }
                    if tier == 0 { break 'rows; }
                    tier -= 1;
                };
                if ranked { delta = delta.min(tier); }
                work.v.swap(rank, chosen);
                if kw == 1 { work.one.swap(rank, chosen); }
                if kw > 1 { work.many.swap(rank, chosen); }

                let row = work.v[rank];
                let mut pw = 0;
                while row[pw] & mask[pw] == 0 { pw += 1; }
                let bit = (row[pw] & mask[pw]).trailing_zeros();
                let m = 1u64 << bit;
                for i in 0..n {
                    if i != rank && work.v[i][pw] & m != 0 {
                        work.v[i] = xor(&work.v[i], &row);
                        work.combine_tags(i, rank, kw);
                    }
                }
                block.pc[rank] = (64 * pw + bit as usize) as u16;
                info[pw] |= m;
                rem[pw] &= !m;
                rank += 1;
            }

            if rank == 0 {
                cache.avail = [0; W];
                return false;
            }
            cache.avail = rem;
            block.rank = rank;
            block.dim = n - rank;
            block.info = info;
            block.delta = delta;
            let keep = if n - rank <= 3 { n } else { rank };
            block.rows.v[..keep].copy_from_slice(&work.v[..keep]);
            if kw == 1 {
                block.rows.one[..keep].copy_from_slice(&work.one[..keep]);
            } else if kw > 1 {
                block.rows.many[..keep].copy_from_slice(&work.many[..keep]);
            }
            if n - rank > 3 {
                block.outside = [u64::MAX; W];
                block.residual_h_zero = true;
                for j in rank..n {
                    for w in 0..W { block.outside[w] &= !work.v[j][w]; }
                    if (kw == 1 && work.one[j] != 0)
                        || (kw > 1 && !zero_tag(&work.many[j], kw))
                    {
                        block.residual_h_zero = false;
                    }
                }
            }
            cache.built += 1;
            true
        }

        $(#[$a])*
        unsafe fn bz_query<const W: usize>(
            k: &mut Kernels<W>, s: Space<'_, W>, lim: Limit, def: Option<Deficit<'_, W>>,
            fallback: bool, key: i8, forb: &Words<W>,
        ) -> W17BzOutcome {
            let active = active::<W>(s.cols);
            let mut f0 = if lim.f0 { *forb } else { [0; W] };
            let mut avail = active;
            for w in 0..W {
                avail[w] &= !forb[w];
                if let Some(d) = def {
                    if !fallback { avail[w] &= d.tp.non_b2[w]; }
                }
            }
            if def.is_some() && avail == [0; W] { return forced(&f0); }
            let cache = k.bz.get_or_insert_with(BzBlockCache::<W>::zeroed_box);
            if k.bz_key != key {
                cache.work.load(s);
                cache.avail = avail;
                cache.built = 0;
                k.bz_key = key;
            }

            let mut lb = 0usize;
            let mut cost = 0usize;
            let mut used = [0u64; W];
            let mut paid = [0u64; W];
            for bi in 0..MAX_BZ_BLOCKS {
                let rem = MAX_BZ_BLOCKS - bi;
                let weight_short = lb + 2 * rem < lim.target();
                if let Some(d) = def {
                    let target = d.bound.saturating_add(usize::from(!lim.f0));
                    if bi < cache.built {
                        if cache.blocks[bi].delta == 0 {
                            if !fallback || weight_short { break; }
                        } else if cost + 8 * rem < target && weight_short {
                            break;
                        }
                    } else {
                        let high = d.tp.max_remaining(&cache.avail);
                        if (!fallback && high == 0)
                            || (cost + 2 * high * rem < target && (!fallback || weight_short))
                        {
                            break;
                        }
                    }
                } else if weight_short {
                    break;
                }
                if bi == cache.built && !build_block(cache, s.basis.len(), s.kw, def, fallback) {
                    break;
                }
                let block = &cache.blocks[bi];
                let mut x = *s.x;
                let mut h = *s.h;
                for j in 0..block.rank {
                    let p = block.pc[j] as usize;
                    if s.x[p >> 6] & (1u64 << (p & 63)) != 0 {
                        x = xor(&x, &block.rows.v[j]);
                        block.rows.add_tag(j, &mut h, s.kw);
                    }
                }
                if block_valid(block, x, h, s.kw, lim, def) {
                    if block.dim > 0 && (def.is_none() || !fallback || block.delta == 0) {
                        break;
                    }
                    continue;
                }

                let mut gain = 2;
                for j in 0..block.rank {
                    let mut hj = h;
                    block.rows.add_tag(j, &mut hj, s.kw);
                    if block_valid(block, xor(&x, &block.rows.v[j]), hj, s.kw, lim, def) {
                        gain = 1;
                        break;
                    }
                }
                lb += gain;
                cost += gain * block.delta;
                for w in 0..W {
                    used[w] |= block.info[w];
                    if block.delta != 0 { paid[w] |= block.info[w]; }
                }
                if lb > lim.budget { return W17BzOutcome::Prune; }
                if let Some(d) = def {
                    if cost > d.bound { return W17BzOutcome::Prune; }
                }
            }

            if lim.f0 {
                if lb == lim.budget && used != [0; W] {
                    for w in 0..W { f0[w] |= active[w] & !used[w]; }
                }
                if let Some(d) = def {
                    if cost == d.bound && paid != [0; W] {
                        for w in 0..W { f0[w] |= active[w] & d.tp.non_b2[w] & !paid[w]; }
                    }
                }
            }
            forced(&f0)
        }
    };
}

macro_rules! affine_functions {
    ($(#[$a:meta])*) => {
        $(#[$a])*
        #[inline]
        unsafe fn gray<const W: usize>(
            s: Space<'_, W>, lim: Limit, def: Option<Deficit<'_, W>>,
        ) -> W17BzOutcome {
            let mut x = *s.x;
            let mut h = *s.h;
            let mut coverage = Coverage::new(s.cols);
            for step in 0..(1usize << s.basis.len()) {
                if step != 0 {
                    let j = step.trailing_zeros() as usize;
                    x = xor(&x, &s.basis[j]);
                    if s.kw != 0 { xor_tag(&mut h, &s.tags[j], s.kw); }
                }
                if valid(&x, &h, s.kw, lim, def) && (!lim.f0 || coverage.record(&x)) {
                    return W17BzOutcome::Continue;
                }
            }
            coverage.finish()
        }

        $(#[$a])*
        unsafe fn project<const W: usize>(
            p: &mut ProjWork<W>, s: Space<'_, W>, forb: &Words<W>,
        ) -> Option<(Words<W>, Sig, usize, bool)> {
            let n = s.basis.len();
            p.work.v[..n].copy_from_slice(s.basis);
            if s.kw != 0 { p.work.h[..n].copy_from_slice(&s.tags[..n]); }
            let mut x = *s.x;
            let mut h = *s.h;
            let mut count = 0;
            let mut all_zero = true;
            for i in 0..n {
                let v = p.work.v[i];
                let mut w = 0;
                while w < W && v[w] & forb[w] == 0 { w += 1; }
                if w == W {
                    p.out.v[count] = v;
                    if s.kw != 0 {
                        p.out.h[count] = p.work.h[i];
                        all_zero &= zero_tag(&p.work.h[i], s.kw);
                    }
                    count += 1;
                    continue;
                }
                let bit = 1u64 << (v[w] & forb[w]).trailing_zeros();
                let tag = p.work.h[i];
                for j in i + 1..n {
                    if p.work.v[j][w] & bit != 0 {
                        p.work.v[j] = xor(&p.work.v[j], &v);
                        xor_tag(&mut p.work.h[j], &tag, s.kw);
                    }
                }
                if x[w] & bit != 0 {
                    x = xor(&x, &v);
                    xor_tag(&mut h, &tag, s.kw);
                }
            }
            for w in 0..W {
                if x[w] & forb[w] != 0 { return None; }
            }
            Some((x, h, count, all_zero))
        }

        $(#[$a])*
        unsafe fn project_cached<const W: usize>(
            p: &mut ProjWork<W>, s: Space<'_, W>, forb: &Words<W>,
        ) -> Option<(Words<W>, Sig, usize, bool)> {
            let n = s.basis.len();
            let bptr = s.basis.as_ptr() as usize;
            if p.cache_valid
                && p.cache_forb == *forb
                && p.cache_in_len == n
                && p.cache_kw == s.kw
                && p.cache_basis_ptr == bptr
            {
                let mut x = *s.x;
                let mut h = *s.h;
                for k in 0..p.piv_len {
                    let w = p.piv_word[k] as usize;
                    if x[w] & p.piv_bit[k] != 0 {
                        x = xor(&x, &p.piv.v[k]);
                        xor_tag(&mut h, &p.piv.h[k], s.kw);
                    }
                }
                for w in 0..W {
                    if x[w] & forb[w] != 0 { return None; }
                }
                return Some((x, h, p.cache_out_len, p.cache_all_zero));
            }
            p.work.v[..n].copy_from_slice(s.basis);
            if s.kw != 0 { p.work.h[..n].copy_from_slice(&s.tags[..n]); }
            let mut x = *s.x;
            let mut h = *s.h;
            let mut count = 0;
            let mut piv_len = 0;
            let mut all_zero = true;
            for i in 0..n {
                let v = p.work.v[i];
                let mut w = 0;
                while w < W && v[w] & forb[w] == 0 { w += 1; }
                if w == W {
                    p.out.v[count] = v;
                    if s.kw != 0 {
                        p.out.h[count] = p.work.h[i];
                        all_zero &= zero_tag(&p.work.h[i], s.kw);
                    }
                    count += 1;
                    continue;
                }
                let bit = 1u64 << (v[w] & forb[w]).trailing_zeros();
                let tag = p.work.h[i];
                p.piv.v[piv_len] = v;
                p.piv.h[piv_len] = tag;
                p.piv_word[piv_len] = w as u8;
                p.piv_bit[piv_len] = bit;
                piv_len += 1;
                for j in i + 1..n {
                    if p.work.v[j][w] & bit != 0 {
                        p.work.v[j] = xor(&p.work.v[j], &v);
                        xor_tag(&mut p.work.h[j], &tag, s.kw);
                    }
                }
                if x[w] & bit != 0 {
                    x = xor(&x, &v);
                    xor_tag(&mut h, &tag, s.kw);
                }
            }
            p.cache_forb = *forb;
            p.cache_basis_ptr = bptr;
            p.cache_in_len = n;
            p.cache_kw = s.kw;
            p.cache_out_len = count;
            p.cache_all_zero = all_zero;
            p.piv_len = piv_len;
            p.cache_valid = true;
            for w in 0..W {
                if x[w] & forb[w] != 0 { return None; }
            }
            Some((x, h, count, all_zero))
        }

        $(#[$a])*
        unsafe fn eval_proj<const W: usize>(
            work: &mut Work<W>, s: Space<'_, W>, lim: Limit, flags: Flags,
            tp: &TierPlanes<W>, gap: i64,
        ) -> W17BzOutcome {
            if gap < 0 { return W17BzOutcome::Prune; }
            let forb = tp.forbidden(&active(s.cols), gap);
            let has_forb = forb != [0; W];
            let key = if has_forb { gap.min(3) as i8 } else { -1 };
            let mut x = *s.x;
            let mut h = *s.h;
            let mut basis = s.basis;
            let mut tags = s.tags;
            if has_forb && !basis.is_empty() && basis.len() <= MAX_PROJ_NU {
                let p = work.projection.get_or_insert_with(ProjWork::<W>::zeroed_box);
                let proj_res = if flags.w29_lp_coker_fast {
                    project_cached(p, s, &forb)
                } else {
                    project(p, s, &forb)
                };
                let Some((xp, hp, n, all_zero)) = proj_res else {
                    return W17BzOutcome::Prune;
                };
                x = xp;
                h = hp;
                if s.kw != 0 && all_zero && zero_tag(&h, s.kw) {
                    return W17BzOutcome::Prune;
                }
                basis = &p.out.v[..n];
                tags = &p.out.h[..n];
            } else if has_forb && basis.is_empty() {
                for w in 0..W {
                    if x[w] & forb[w] != 0 { return W17BzOutcome::Prune; }
                }
            }
            let eff = Space::new(s.cols, &x, basis, &h, tags, s.kw);
            let n = basis.len();
            let has_cost = !flags.w29_lp_coker_fast || tp.non_b2 != [0; W];
            let def_opt = if has_cost {
                Some(Deficit { tp, bound: gap as usize })
            } else {
                None
            };
            if n <= 8 { return gray(eff, lim, def_opt); }
            if n <= MAX_MITM_NU && (flags.mitm || gap <= 15) {
                let buf = work.kernels.mitm.get_or_insert_with(KerMitmBuf::<W>::new_boxed);
                let filter = if gap <= 15 { def_opt } else { None };
                return exact_kernel_mitm(buf, eff, lim, filter, key, flags.w29_lp_coker_fast);
            }
            if n <= MAX_BZ_NU {
                if gap <= 15 && has_cost {
                    return bz_query(
                        &mut work.kernels, eff, lim, def_opt, flags.bz, gap.min(4) as i8, &forb,
                    );
                }
                if flags.bz && lim.target() <= 2 * MAX_BZ_BLOCKS {
                    return bz_query(&mut work.kernels, eff, lim, None, false, 5, &forb);
                }
            }
            if lim.f0 { forced(&forb) } else { W17BzOutcome::Continue }
        }

        $(#[$a])*
        pub(super) unsafe fn standalone<const W: usize>(
            work: &mut Work<W>, s: Space<'_, W>, lim: Limit, flags: Flags,
            projection: Option<(&[u8], i64)>,
        ) -> W17BzOutcome {
            work.reset();
            if let Some((costs, gap)) = projection {
                let mut tp = TierPlanes::ZERO;
                for c in 0..s.cols.min(costs.len()).min(64 * W) {
                    tp.insert(c, costs[c]);
                }
                return eval_proj(work, s, lim, flags, &tp, gap);
            }
            let n = s.basis.len();
            if n == 0 || n > MAX_BZ_NU { return W17BzOutcome::Continue; }
            if flags.mitm && (9..=MAX_MITM_NU).contains(&n) {
                let buf = work.kernels.mitm.get_or_insert_with(KerMitmBuf::<W>::new_boxed);
                return exact_kernel_mitm(buf, s, lim, None, -1, flags.w29_lp_coker_fast);
            }
            if !flags.bz || lim.target() > 2 * MAX_BZ_BLOCKS {
                return W17BzOutcome::Continue;
            }
            bz_query(&mut work.kernels, s, lim, None, false, 5, &[0; W])
        }

        $(#[$a])*
        #[inline]
        unsafe fn backsub_u_descending<const W: usize>(
            rows: &[PivotRow<W>], piv: &[u16], y: &Words<W>,
            mut x: Words<W>, upper: usize,
        ) -> Words<W> {
            for &p in piv.iter().rev() {
                let p = p as usize;
                if p > upper { continue; }
                let b = p & 63;
                let value = ((y[p >> 6] >> b) & 1) ^ parity(&rows[p].p, &x);
                x[p >> 6] |= value << b;
            }
            x
        }

        $(#[$a])*
        unsafe fn fill_basis<const W: usize, const N: usize>(
            code: &CsrCode, rows: &[PivotRow<W>], sites: &[u32], piv: &[u16],
            free: &[u16], kw: usize, dst: &mut Basis<W, N>,
        ) {
            for (i, &f) in free.iter().enumerate() {
                let f = f as usize;
                let mut v = [0; W];
                v[f >> 6] = 1u64 << (f & 63);
                v = backsub_u_descending(rows, piv, &[0; W], v, f);
                dst.v[i] = v;
                if kw != 0 {
                    let mut h = [0; 8];
                    columns!(v, c, { add_dual(code, sites[c] as usize, &mut h, kw); });
                    dst.h[i] = h;
                }
            }
        }

        $(#[$a])*
        unsafe fn prepare_homology<const W: usize, const C: usize>(
            code: &CsrCode, ctx: &mut HitContext<'_, W, C>,
        ) {
            let t = &mut *ctx.table;
            let n = ctx.free.len();
            let kw = ctx.kw;
            let cols = ctx.piv.len() + n;
            ctx.basis_ready = true;
            ctx.all_zero = true;
            if n <= MAX_BZ_NU {
                fill_basis(code, &t.pivots, &t.p_sites, ctx.piv, ctx.free, kw, &mut t.ker);
                if kw != 0 {
                    for h in &t.ker.h[..n] {
                        if !zero_tag(h, kw) { ctx.all_zero = false; break; }
                    }
                }
                return;
            }
            if kw == 0 {
                ctx.all_zero = false;
                return;
            }
            if kw == 1 {
                for c in 0..cols { t.eff_one[c] = dual_one(code, t.p_sites[c] as usize); }
            } else {
                if t.eff_many.len() < cols { t.eff_many.resize(cols, [0; 8]); }
                for c in 0..cols {
                    let start = t.p_sites[c] as usize * kw;
                    t.eff_many[c][..kw].copy_from_slice(&code.dual_col_words[start..start + kw]);
                }
            }
            // This is the transpose pass. Its pivot order is ascending.
            for &pc in ctx.piv {
                let p = pc as usize;
                let mut row = t.pivots[p].p;
                row[p >> 6] ^= 1u64 << (p & 63);
                if kw == 1 {
                    let ep = t.eff_one[p];
                    if ep != 0 {
                        columns!(row, c, { t.eff_one[c] ^= ep; });
                    }
                } else {
                    let ep = t.eff_many[p];
                    if !zero_tag(&ep, kw) {
                        columns!(row, c, { xor_tag(&mut t.eff_many[c], &ep, kw); });
                    }
                }
            }
            for &f in ctx.free {
                let f = f as usize;
                if (kw == 1 && t.eff_one[f] != 0) || (kw > 1 && !zero_tag(&t.eff_many[f], kw)) {
                    ctx.all_zero = false;
                    break;
                }
            }
        }

        $(#[$a])*
        unsafe fn affine_core<const W: usize, const C: usize>(
            code: &CsrCode, ctx: &mut HitContext<'_, W, C>, x: &Words<W>,
            h: Sig, lim: Limit, gap: i64,
        ) -> bool {
            let flags = ctx.flags;
            if flags.proj && gap < 0 { return false; }
            let n = ctx.free.len();
            let cols = n + ctx.piv.len();
            let kw = ctx.kw;
            if n == 0 {
                let has_cost = !flags.w29_lp_coker_fast || ctx.tp.non_b2 != [0; W];
                let def = if flags.proj && gap <= 15 && has_cost {
                    Some(Deficit { tp: &ctx.tp, bound: gap as usize })
                } else {
                    None
                };
                return valid(x, &h, kw, lim, def);
            }
            if !ctx.basis_ready { prepare_homology(code, ctx); }
            if kw != 0 && ctx.all_zero && zero_tag(&h, kw) { return false; }
            let t = &mut *ctx.table;
            if flags.proj && gap <= 15 {
                if n <= MAX_BZ_NU {
                    let s = Space::new(cols, x, &t.ker.v[..n], &h, &t.ker.h[..n], kw);
                    return eval_proj(ctx.work, s, lim, flags, &ctx.tp, gap) != W17BzOutcome::Prune;
                }
                if n <= MAX_PROJ_NU && gap <= 3
                    && ctx.tp.forbidden(&active(cols), gap) != [0; W]
                {
                    let full = t.full.get_or_insert_with(Basis::<W, MAX_PROJ_NU>::zeroed_box);
                    if !ctx.full_ready {
                        fill_basis(code, &t.pivots, &t.p_sites, ctx.piv, ctx.free, kw, full);
                        ctx.full_ready = true;
                    }
                    let s = Space::new(cols, x, &full.v[..n], &h, &full.h[..n], kw);
                    return eval_proj(ctx.work, s, lim, flags, &ctx.tp, gap) != W17BzOutcome::Prune;
                }
                return true;
            }
            if n > MAX_BZ_NU { return true; }
            let s = Space::new(cols, x, &t.ker.v[..n], &h, &t.ker.h[..n], kw);
            let out = if n <= 8 {
                gray(s, lim, None)
            } else if flags.mitm && n <= MAX_MITM_NU {
                let buf = ctx.work.kernels.mitm.get_or_insert_with(KerMitmBuf::<W>::new_boxed);
                exact_kernel_mitm(buf, s, lim, None, -1, flags.w29_lp_coker_fast)
            } else if flags.bz {
                bz_query(&mut ctx.work.kernels, s, lim, None, false, 5, &[0; W])
            } else {
                W17BzOutcome::Continue
            };
            out != W17BzOutcome::Prune
        }

        $(#[$a])*
        unsafe fn affine<const W: usize, const C: usize>(
            code: &CsrCode, ctx: &mut HitContext<'_, W, C>, x: &Words<W>,
            mut h: Sig, lim: Limit, gap: i64,
        ) -> bool {
            let flags = ctx.flags;
            if flags.proj && gap < 0 { return false; }
            let kw = ctx.kw;
            if kw != 0 {
                columns!(x, c, { add_dual(code, ctx.table.p_sites[c] as usize, &mut h, kw); });
            }
            affine_core(code, ctx, x, h, lim, gap)
        }
    };
}

struct Job<'a> {
    code: &'a CsrCode,
    state: &'a SearchState,
    free: &'a [u64],
    b0: &'a mut [u64],
    b1: &'a mut [u64],
    b2: &'a mut [u64],
    total: &'a mut i64,
    wt: usize,
    budget: usize,
    gap: i64,
    flags: Flags,
}

struct Level<'a> {
    p: &'a [u64; 48],
    q: &'a [u64; 48],
    cols: usize,
    delta: i64,
    three: bool,
    q_empty: bool,
    base: Sig,
    kw: usize,
}

#[inline(always)]
fn row_hits_words(code: &CsrCode, r: usize, mask: &[u64]) -> bool {
    if code.has_u16_hr {
        for &q_u16 in code.hr_u16(r) {
            let q = q_u16 as usize;
            if (mask[q >> 6] >> (q & 63)) & 1 != 0 {
                return true;
            }
        }
    } else {
        for &q_u32 in code.hr(r) {
            let q = q_u32 as usize;
            if (mask[q >> 6] >> (q & 63)) & 1 != 0 {
                return true;
            }
        }
    }
    false
}

struct HitContext<'a, const W: usize, const C: usize> {
    table: &'a mut CokerTable<W, C>,
    work: &'a mut Work<W>,
    tp: TierPlanes<W>,
    piv_mask: Words<W>,
    piv: &'a [u16],
    free: &'a [u16],
    flags: Flags,
    kw: usize,
    epoch: u16,
    outside_unsat: i32,
    basis_ready: bool,
    full_ready: bool,
    all_zero: bool,
}

#[inline(always)]
fn column_list<'a>(words: &[u64], dst: &'a mut [MaybeUninit<u16>]) -> &'a [u16] {
    let mut n = 0;
    columns!(words, c, {
        dst[n].write(c as u16);
        n += 1;
    });
    // Exactly the prefix 0..n was written, and MaybeUninit<u16> has u16 layout.
    unsafe { std::slice::from_raw_parts(dst.as_ptr().cast::<u16>(), n) }
}

#[inline(always)]
fn site_cost(b0: u64, b1: u64, b2: u64, b: usize) -> u8 {
    (4 - (((b0 >> b) & 1) | (((b1 >> b) & 1) << 1) | (((b2 >> b) & 1) << 2))) as u8
}

#[inline(always)]
fn d4_add_delta_word(b0: &mut u64, b1: &mut u64, b2: &mut u64, c: u64, delta: i64) {
    match delta {
        4 => {
            debug_assert_eq!(c & (*b0 | *b1 | *b2), 0);
            *b2 |= c;
        }
        3 => {
            debug_assert_eq!(c & (*b1 | *b2), 0);
            let carry = *b0 & c;
            *b2 |= carry;
            *b1 |= c & !carry;
            *b0 ^= c;
        }
        2 => {
            debug_assert_eq!(c & (*b2 | (*b1 & *b0)), 0);
            *b2 |= *b1 & c;
            *b1 ^= c;
        }
        _ => {
            debug_assert_eq!(c & *b2, 0);
            let carry = *b0 & c;
            *b0 ^= c;
            *b2 |= *b1 & carry;
            *b1 ^= carry;
        }
    }
}

/// Wave LP-5 (`+lpckk2`): `0.000%`-drift register-resident `Ordered-Commit K=2` Gauss reducer
/// (`AVX2/YMM` for `W=4`, `AVX-512F/ZMM` for `W=8`; zero `kmov*`, zero forbidden ISA, zero closures).
#[cfg(target_arch = "x86_64")]
struct K2Lane<V> {
    id: usize,
    p: V,
    combo: V,
    rhs: u8,
    word: usize,
    head: u64,
    stop: usize,
}

#[cfg(target_arch = "x86_64")]
macro_rules! lp5_ymm {
    (width) => { 4usize };
    (zero) => { _mm256_setzero_si256() };
    (load, $a:expr) => {
        unsafe { _mm256_loadu_si256(($a).as_ptr().cast()) }
    };
    (store, $a:expr, $v:expr) => {
        unsafe { _mm256_storeu_si256(($a).as_mut_ptr().cast(), $v) }
    };
    (xor, $a:expr, $b:expr) => { _mm256_xor_si256($a, $b) };
    (word, $v:expr, $w:expr) => {{
        let x = match $w {
            0 => $v,
            1 => _mm256_permute4x64_epi64::<0x55>($v),
            2 => _mm256_permute4x64_epi64::<0xaa>($v),
            _ => _mm256_permute4x64_epi64::<0xff>($v),
        };
        _mm_cvtsi128_si64(_mm256_castsi256_si128(x)) as u64
    }};
    (mark, $v:expr, $p:expr) => {{
        let offsets = _mm256_setr_epi64x(0, 64, 128, 192);
        let shifts = _mm256_sub_epi64(_mm256_set1_epi64x(($p) as i64), offsets);
        _mm256_or_si256($v, _mm256_sllv_epi64(_mm256_set1_epi64x(1), shifts))
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! lp5_zmm {
    (width) => { 8usize };
    (zero) => { _mm512_setzero_si512() };
    (load, $a:expr) => {
        unsafe { _mm512_loadu_si512(($a).as_ptr().cast()) }
    };
    (store, $a:expr, $v:expr) => {
        unsafe { _mm512_storeu_si512(($a).as_mut_ptr().cast(), $v) }
    };
    (xor, $a:expr, $b:expr) => { _mm512_xor_si512($a, $b) };
    (word, $v:expr, $w:expr) => {{
        let x = _mm512_permutexvar_epi64(_mm512_set1_epi64(($w) as i64), $v);
        _mm_cvtsi128_si64(_mm512_castsi512_si128(x)) as u64
    }};
    (mark, $v:expr, $p:expr) => {{
        let offsets = _mm512_set_epi64(448, 384, 320, 256, 192, 128, 64, 0);
        let shifts = _mm512_sub_epi64(_mm512_set1_epi64(($p) as i64), offsets);
        _mm512_or_si512($v, _mm512_sllv_epi64(_mm512_set1_epi64(1), shifts))
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! lp5_lane {
    ($op:ident, $t:ident, $job:ident, $check:expr) => {{
        let id = ($check) as usize;
        let src = &$t.cand_p[id];
        K2Lane {
            id,
            p: $op!(load, src),
            combo: $op!(zero),
            rhs: u8::from($job.state.unsatisfied(id)),
            word: 0,
            head: src[0],
            stop: usize::MAX,
        }
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! lp5_step {
    ($op:ident, $w:ident, $x:ident, $t:ident, $occ:ident, $rb:ident) => {{
        if $x.stop == usize::MAX {
            while $x.head == 0 && $x.word + 1 < $w {
                $x.word += 1;
                $x.head = $op!(word, $x.p, $x.word);
            }
            if $x.head == 0 {
                $x.stop = 64 * $w;
            } else {
                let j = $x.word;
                let bit = $x.head.trailing_zeros();
                let pos = 64 * j + bit as usize;
                if $occ[j] & (1u64 << bit) == 0 {
                    $x.stop = pos;
                } else {
                    let pivot = &$t.pivots[pos];
                    $x.head ^= pivot.p[j];
                    $x.p = $op!(xor, $x.p, $op!(load, pivot.p));
                    $x.combo = $op!(xor, $x.combo, $op!(load, pivot.combo));
                    $x.rhs ^= (($rb[j] >> bit) & 1) as u8;
                }
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! lp5_publish {
    ($op:ident, $w:ident, $x:ident, $t:ident, $sh:ident,
     $occ:ident, $rb:ident, $bad:ident) => {{
        let pos = $x.stop;
        if pos == 64 * $w {
            let mut combo = [0u64; $w];
            $op!(store, combo, $x.combo);
            $bad |= $x.rhs != 0;
            $t.coker_rows.push(($x.id as u16, combo, $x.rhs));
        } else {
            let j = pos >> 6;
            let bit = pos & 63;
            let pivot = &mut $t.pivots[pos];
            $op!(store, pivot.p, $x.p);
            $op!(store, pivot.combo, $op!(mark, $x.combo, pos));
            $t.piv_row_id[pos] = $x.id as u16;
            $sh.row_to_piv[$x.id] = pos as u16;
            $occ[j] |= 1u64 << bit;
            $rb[j] |= u64::from($x.rhs) << bit;
        }
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! lp5_pairs {
    ($op:ident, $w:ident, $t:ident, $sh:ident, $job:ident,
     $occ:ident, $rb:ident, $bad:ident) => {{
        use core::arch::x86_64::*;
        assert_eq!($w, $op!(width));
        let end = $sh.cand_rows.len() & !1usize;
        let mut i = 0usize;
        while i < end {
            let mut a = lp5_lane!($op, $t, $job, $sh.cand_rows[i]);
            let mut b = lp5_lane!($op, $t, $job, $sh.cand_rows[i + 1]);
            while a.stop == usize::MAX || b.stop == usize::MAX {
                lp5_step!($op, $w, a, $t, $occ, $rb);
                lp5_step!($op, $w, b, $t, $occ, $rb);
            }
            lp5_publish!($op, $w, a, $t, $sh, $occ, $rb, $bad);
            if a.stop < 64 * $w && b.stop == a.stop {
                b.stop = usize::MAX;
                while b.stop == usize::MAX {
                    lp5_step!($op, $w, b, $t, $occ, $rb);
                }
            }
            lp5_publish!($op, $w, b, $t, $sh, $occ, $rb, $bad);
            i += 2;
        }
        end
    }};
}

macro_rules! lp5_dispatch_pairs {
    (zmm, $w:ident, $($arg:ident),+) => {{
        #[cfg(target_arch = "x86_64")]
        {
            match $w {
                4 => lp5_pairs!(lp5_ymm, $w, $($arg),+),
                8 => lp5_pairs!(lp5_zmm, $w, $($arg),+),
                _ => 0usize,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0usize
        }
    }};
    (ymm, $w:ident, $($arg:ident),+) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if $w == 4 {
                lp5_pairs!(lp5_ymm, $w, $($arg),+)
            } else {
                0usize
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0usize
        }
    }};
    ($other:ident, $w:ident, $($arg:ident),+) => { 0usize };
}

macro_rules! coker_functions {
    ($backend:ident $(, #[$a:meta])*) => {
        #[cfg(any(debug_assertions, test))]
        $(#[$a])*
        unsafe fn verify_exact_syndrome_vc_debug_ref<const W: usize>(
            code: &CsrCode, state: &SearchState, sites: &[u32], x: &Words<W>, qs: &[usize],
        ) -> bool {
            let mut residual = state.syndrome.clone();
            for &q in qs {
                column_rows!(code, q, r, { residual[r >> 6] ^= 1u64 << (r & 63); });
            }
            columns!(x, c, {
                column_rows!(code, sites[c] as usize, r, {
                    residual[r >> 6] ^= 1u64 << (r & 63);
                });
            });
            for &v in &residual {
                if v != 0 { return false; }
            }
            true
        }

        $(#[$a])*
        unsafe fn verify_hit<const W: usize, const C: usize>(
            job: &Job<'_>, sh: &mut CokerShared, ctx: &mut HitContext<'_, W, C>,
            base: &Sig, qs: &[usize], gap: i64,
        ) -> bool {
            let mut flip_mask = [0; W];
            let mut rem = ctx.outside_unsat;
            let mut local = [0u32; 32];
            let mut used = 0;
            debug_assert!(sh.touched_chks.is_empty());
            for &q in qs {
                column_rows!(job.code, q, r, {
                    let new = sh.chk_flip[r] ^ 1;
                    sh.chk_flip[r] = new;
                    if new != 0 {
                        if used < local.len() {
                            local[used] = r as u32;
                            used += 1;
                        } else {
                            sh.touched_chks.push(r as u32);
                        }
                    }
                    let p = sh.row_to_piv[r];
                    if p != NONE {
                        let p = p as usize;
                        flip_mask[p >> 6] ^= 1u64 << (p & 63);
                    }
                    if sh.row_epoch[r] != ctx.epoch {
                        rem += if (new != 0) ^ job.state.unsatisfied(r) { 1 } else { -1 };
                    }
                });
            }
            let mut ok = rem == 0;
            let mut cleared = false;
            if ok {
                if ctx.flags.w29_lp_coker_fast {
                    if !ctx.table.coker_bp_ready {
                        ctx.table.coker_bp_ready = true;
                        let clen = ctx.table.coker_rows.len();
                        if (1..=128).contains(&clen) {
                            ctx.table.coker_bp_ok = true;
                            ctx.table.coker_rhs_bits = [0; 2];
                            if ctx.table.coker_col.len() < C {
                                ctx.table.coker_col.resize(C, [0; 2]);
                            }
                            for &pc in ctx.piv {
                                ctx.table.coker_col[pc as usize] = [0; 2];
                            }
                            for (j, &(r, ref combo, rhs)) in ctx.table.coker_rows.iter().enumerate() {
                                sh.row_to_coker[r as usize] = j as u8;
                                let jw = j >> 6;
                                let jbit = 1u64 << (j & 63);
                                if rhs != 0 {
                                    ctx.table.coker_rhs_bits[jw] |= jbit;
                                }
                                columns!(combo, p, {
                                    ctx.table.coker_col[p][jw] |= jbit;
                                });
                            }
                        } else {
                            ctx.table.coker_bp_ok = false;
                        }
                    }
                    if ctx.table.coker_bp_ok {
                        let mut res = ctx.table.coker_rhs_bits;
                        columns!(flip_mask, p, {
                            res[0] ^= ctx.table.coker_col[p][0];
                            res[1] ^= ctx.table.coker_col[p][1];
                        });
                        for &r in &local[..used] {
                            let ru = r as usize;
                            if sh.chk_flip[ru] != 0 {
                                sh.chk_flip[ru] = 0;
                                let cj = sh.row_to_coker[ru];
                                if cj != u8::MAX {
                                    let cj = cj as usize;
                                    res[cj >> 6] ^= 1u64 << (cj & 63);
                                }
                            }
                        }
                        for &r in &sh.touched_chks {
                            let ru = r as usize;
                            if sh.chk_flip[ru] != 0 {
                                sh.chk_flip[ru] = 0;
                                let cj = sh.row_to_coker[ru];
                                if cj != u8::MAX {
                                    let cj = cj as usize;
                                    res[cj >> 6] ^= 1u64 << (cj & 63);
                                }
                            }
                        }
                        sh.touched_chks.clear();
                        cleared = true;
                        ok = (res[0] | res[1]) == 0;
                    } else {
                        for &(r, ref combo, rhs) in &ctx.table.coker_rows {
                            if u64::from(sh.chk_flip[r as usize] ^ rhs) ^ parity(combo, &flip_mask) != 0 {
                                ok = false;
                                break;
                            }
                        }
                    }
                } else {
                    for &(r, ref combo, rhs) in &ctx.table.coker_rows {
                        if u64::from(sh.chk_flip[r as usize] ^ rhs) ^ parity(combo, &flip_mask) != 0 {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if !cleared {
                for &r in &local[..used] { sh.chk_flip[r as usize] = 0; }
                for &r in &sh.touched_chks { sh.chk_flip[r as usize] = 0; }
                sh.touched_chks.clear();
            }

            #[cfg(not(any(debug_assertions, test)))]
            if !ok { return false; }

            let use_fast_vc = if ok && ctx.flags.w29_lp_coker_fast {
                ctx.table.vc_hits = ctx.table.vc_hits.saturating_add(1);
                ctx.table.vc_hits >= 2
            } else {
                false
            };

            if use_fast_vc {
                if !ctx.table.vc_ready {
                    let t = &mut *ctx.table;
                    let total_cols = 64 * W;
                    if t.vc_m_row.len() < total_cols {
                        t.vc_m_row.resize(total_cols, [0; W]);
                        t.vc_col_x.resize(total_cols, [0; W]);
                    }
                    t.vc_m_row[..total_cols].fill([0; W]);
                    for &pc in ctx.piv.iter().rev() {
                        let p = pc as usize;
                        let mut row = t.pivots[p].combo;
                        let mut upper = t.pivots[p].p;
                        upper[p >> 6] ^= 1u64 << (p & 63);
                        for w in 0..W {
                            upper[w] &= ctx.piv_mask[w];
                        }
                        columns!(upper, c, {
                            let mr = t.vc_m_row[c];
                            for w in 0..W {
                                row[w] ^= mr[w];
                            }
                        });
                        t.vc_m_row[p] = row;
                    }
                    let mut src = [0u64; 64];
                    let mut dst = [0u64; 64];
                    for rw in 0..W {
                        for cw in 0..W {
                            for i in 0..64 {
                                src[i] = t.vc_m_row[64 * rw + i][cw];
                            }
                            transpose_64x64(&src, &mut dst);
                            for j in 0..64 {
                                t.vc_col_x[64 * cw + j][rw] = dst[j];
                            }
                        }
                    }
                    t.vc_x_base = backsub_u_descending(
                        &t.pivots, ctx.piv, &t.y_base_bits, [0; W], usize::MAX,
                    );
                    let mut hb = [0u64; 8];
                    if ctx.kw != 0 {
                        columns!(t.vc_x_base, c, {
                            add_dual(job.code, t.p_sites[c] as usize, &mut hb, ctx.kw);
                        });
                    }
                    t.vc_h_base = hb;
                    if ctx.kw == 1 && t.vc_col_h1.len() < C {
                        t.vc_col_h1.resize(C, 0);
                    } else if ctx.kw > 1 && t.vc_col_hm.len() < C {
                        t.vc_col_hm.resize(C, [0; 8]);
                    }
                    t.vc_h_valid = [0; W];
                    t.vc_ready = true;
                }
                let kw = ctx.kw;
                let (x, dx) = {
                    let t = &mut *ctx.table;
                    let mut x = t.vc_x_base;
                    let mut dx = t.vc_h_base;
                    if flip_mask != [0; W] {
                        columns!(flip_mask, r, {
                            let col = t.vc_col_x[r];
                            for w in 0..W {
                                x[w] ^= col[w];
                            }
                            if kw != 0 {
                                let rw = r >> 6;
                                let rbit = 1u64 << (r & 63);
                                if (t.vc_h_valid[rw] & rbit) == 0 {
                                    let mut hr = [0u64; 8];
                                    columns!(col, c, {
                                        add_dual(job.code, t.p_sites[c] as usize, &mut hr, kw);
                                    });
                                    if kw == 1 {
                                        t.vc_col_h1[r] = hr[0];
                                    } else {
                                        t.vc_col_hm[r] = hr;
                                    }
                                    t.vc_h_valid[rw] |= rbit;
                                }
                                if kw == 1 {
                                    dx[0] ^= t.vc_col_h1[r];
                                } else {
                                    xor_tag(&mut dx, &t.vc_col_hm[r], kw);
                                }
                            }
                        });
                    }
                    (x, dx)
                };
                let mut h = *base;
                if kw != 0 {
                    for &q in qs { add_dual(job.code, q, &mut h, kw); }
                    xor_tag(&mut h, &dx, kw);
                }
                #[cfg(any(debug_assertions, test))]
                {
                    let t = &*ctx.table;
                    let mut y = t.y_base_bits;
                    if flip_mask != [0; W] {
                        for &pc in ctx.piv {
                            let p = pc as usize;
                            y[p >> 6] ^= parity(&t.pivots[p].combo, &flip_mask) << (p & 63);
                        }
                    }
                    let legacy_x = backsub_u_descending(&t.pivots, ctx.piv, &y, [0; W], usize::MAX);
                    assert_eq!(x, legacy_x);
                    let mut legacy_h = *base;
                    if kw != 0 {
                        for &q in qs { add_dual(job.code, q, &mut legacy_h, kw); }
                        columns!(legacy_x, c, {
                            add_dual(job.code, t.p_sites[c] as usize, &mut legacy_h, kw);
                        });
                    }
                    assert_eq!(h[..kw], legacy_h[..kw]);
                    let reference = verify_exact_syndrome_vc_debug_ref(
                        job.code, job.state, &t.p_sites, &x, qs,
                    );
                    debug_assert!(reference);
                    #[cfg(all(test, not(debug_assertions)))]
                    assert!(reference);
                    #[cfg(test)]
                    { sh.reference_checks += 1; }
                }
                let lim = Limit { budget: job.budget - qs.len(), wt: job.wt + qs.len(), f0: false };
                return affine_core(job.code, ctx, &x, h, lim, gap);
            }

            let t = &*ctx.table;
            let mut y = t.y_base_bits;
            if flip_mask != [0; W] {
                for &pc in ctx.piv {
                    let p = pc as usize;
                    y[p >> 6] ^= parity(&t.pivots[p].combo, &flip_mask) << (p & 63);
                }
            }
            let x = backsub_u_descending(&t.pivots, ctx.piv, &y, [0; W], usize::MAX);
            #[cfg(any(debug_assertions, test))]
            {
                let reference = verify_exact_syndrome_vc_debug_ref(
                    job.code, job.state, &t.p_sites, &x, qs,
                );
                debug_assert_eq!(ok, reference);
                #[cfg(all(test, not(debug_assertions)))]
                assert_eq!(ok, reference);
                #[cfg(test)]
                { sh.reference_checks += 1; }
                if !ok { return false; }
            }
            let mut h = *base;
            if ctx.kw != 0 {
                for &q in qs { add_dual(job.code, q, &mut h, ctx.kw); }
            }
            let lim = Limit { budget: job.budget - qs.len(), wt: job.wt + qs.len(), f0: false };
            affine(job.code, ctx, &x, h, lim, gap)
        }

        $(#[$a])*
        #[inline]
        unsafe fn add_check(
            code: &CsrCode, r: usize, nw: usize, dense: bool, dst: &mut [u64; 48],
        ) {
            if dense {
                let row = code.dense_row(r);
                for w in 0..nw { dst[w] ^= row[w]; }
            } else if code.has_u16_hr {
                for &q in code.hr_u16(r) {
                    let q = q as usize;
                    dst[q >> 6] ^= 1u64 << (q & 63);
                }
            } else {
                for &q in code.hr(r) {
                    let q = q as usize;
                    dst[q >> 6] ^= 1u64 << (q & 63);
                }
            }
        }

        $(#[$a])*
        unsafe fn hash_equations<const W: usize, const C: usize>(
            job: &Job<'_>, sh: &mut CokerShared, ctx: &HitContext<'_, W, C>,
            qmask: &[u64; 48],
        ) -> Option<u64> {
            let code = job.code;
            let nw = code.n_words;
            let sparse_first = nw >= 16 && code.has_u16_hr && code.max_row <= 10;
            let dense = !sparse_first && code.dense_w > 0 && code.dense_w >= nw;
            let mut seed = 0x517C_C1B7_2722_0A95u64;
            let mut target = 0;
            let mut ca = [0u64; 48];
            for &(r, ref combo, rhs) in &ctx.table.coker_rows {
                ca[..nw].fill(0);
                add_check(code, r as usize, nw, dense, &mut ca);
                columns!(combo, p, {
                    add_check(code, ctx.table.piv_row_id[p] as usize, nw, dense, &mut ca);
                });
                let mut any = 0;
                for w in 0..nw {
                    ca[w] &= qmask[w];
                    any |= ca[w];
                }
                if any == 0 {
                    if rhs != 0 { return None; }
                    continue;
                }
                seed = seed.wrapping_add(1);
                let tag = splitmix64(seed);
                if rhs != 0 { target ^= tag; }
                columns!(ca[..nw], q, { sh.sig_q[q] ^= tag; });
            }

            for r in 0..code.m {
                if sh.row_epoch[r] == ctx.epoch { continue; }
                seed = seed.wrapping_add(1);
                let tag = splitmix64(seed);
                let mut any = false;
                if code.single_word_checks && code.has_u16_hr {
                    let av = job.state.avail_word(code, r);
                    if av != 0 {
                        let row = code.hr_u16(r);
                        word_bits!(av, b, {
                            let q = row[b] as usize;
                            if qmask[q >> 6] & (1u64 << (q & 63)) != 0 {
                                sh.sig_q[q] ^= tag;
                                any = true;
                            }
                        });
                    }
                } else if code.has_u16_hr {
                    for &site in code.hr_u16(r) {
                        let q = site as usize;
                        if qmask[q >> 6] & (1u64 << (q & 63)) != 0 {
                            sh.sig_q[q] ^= tag;
                            any = true;
                        }
                    }
                } else {
                    for &site in code.hr(r) {
                        let q = site as usize;
                        if qmask[q >> 6] & (1u64 << (q & 63)) != 0 {
                            sh.sig_q[q] ^= tag;
                            any = true;
                        }
                    }
                }
                if job.state.unsatisfied(r) {
                    if !any { return None; }
                    target ^= tag;
                }
            }
            Some(target)
        }

        $(#[$a])*
        #[inline]
        unsafe fn lift(job: &mut Job<'_>, lv: &Level<'_>, multiplicity: i64) -> W17CokerOutcome {
            for w in 0..job.code.n_words {
                if lv.q[w] != 0 {
                    d4_add_delta_word(&mut job.b0[w], &mut job.b1[w], &mut job.b2[w],
                                      lv.q[w], lv.delta);
                }
            }
            *job.total += multiplicity * lv.delta;
            W17CokerOutcome::Lifted
        }

        $(#[$a])*
        unsafe fn solve_level<const W: usize, const C: usize>(
            job: &mut Job<'_>, sh: &mut CokerShared, ctx: &mut HitContext<'_, W, C>,
            lv: &Level<'_>, s0_inconsistent: bool,
        ) -> W17CokerOutcome {
            use W17CokerOutcome::{Continue, Lifted, Prune};
            let nw = job.code.n_words;
            if !s0_inconsistent {
                let t = &*ctx.table;
                let x = backsub_u_descending(&t.pivots, ctx.piv, &t.y_base_bits, [0; W], usize::MAX);
                let lim = Limit { budget: job.budget, wt: job.wt, f0: false };
                if affine(job.code, ctx, &x, lv.base, lim, job.gap) { return Continue; }
            }
            if job.gap < lv.delta || job.budget < 1 { return Prune; }
            let mut q_len = 0;
            for w in 0..nw {
                word_bits!(lv.q[w], b, {
                    let q = 64 * w + b;
                    sh.q_sites[q_len] = q as u16;
                    sh.q_def[q_len] = site_cost(job.b0[w], job.b1[w], job.b2[w], b);
                    sh.sig_q[q] = 0;
                    q_len += 1;
                });
            }
            if q_len == 0 { return Prune; }
            let Some(target) = hash_equations(job, sh, ctx, lv.q) else { return Prune; };
            let cap = (q_len * 2).next_power_of_two().clamp(64, 4096);
            let hmask = cap - 1;
            sh.head[..cap].fill(NONE);
            let mut q1_cnt = 0;
            for i in 0..q_len {
                if i64::from(sh.q_def[i]) <= job.gap {
                    let q = sh.q_sites[i] as usize;
                    let h = hash_bucket(sh.sig_q[q], hmask);
                    sh.next[i] = sh.head[h];
                    sh.head[h] = i as u16;
                    sh.q_active[q1_cnt] = i as u16;
                    q1_cnt += 1;
                }
            }
            if q1_cnt == 0 { return Prune; }

            let nu = ctx.free.len();
            let s2_cap = if nu == 0 { 128 } else if nu <= 8 { 64 } else { MAX_S2_VERIFY };
            let s1_cap = if job.flags.cap256 {
                256
            } else if nu == 0 {
                64
            } else if nu <= 8 {
                32
            } else {
                MAX_S1_VERIFY
            };
            if lv.delta == 4 { sh.q1_surv_mask[..nw].fill(0); }
            let mut s1_verifies = 0;
            let mut s1_surv_cnt = 0;
            let mut aborted = false;
            let mut cur = sh.head[hash_bucket(target, hmask)];
            while cur != NONE {
                let i = cur as usize;
                cur = sh.next[i];
                let q = sh.q_sites[i] as usize;
                if sh.sig_q[q] != target { continue; }
                if s1_verifies >= s1_cap
                    || (job.flags.cap256 && s1_surv_cnt > 0 && s1_verifies >= 24)
                {
                    aborted = true;
                    break;
                }
                s1_verifies += 1;
                let gap = job.gap - i64::from(sh.q_def[i]);
                if verify_hit(job, sh, ctx, &lv.base, &[q], gap) {
                    s1_surv_cnt += 1;
                    if lv.delta != 4 { break; }
                    sh.q1_surv_mask[q >> 6] |= 1u64 << (q & 63);
                }
            }
            if aborted || s1_surv_cnt > 0 {
                if lv.delta == 4 && !aborted {
                    for w in 0..nw {
                        let survivors = sh.q1_surv_mask[w];
                        job.b2[w] |= survivors;
                        job.b1[w] |= lv.q[w] & !survivors;
                    }
                    *job.total += 4;
                    return Lifted;
                }
                return lift(job, lv, 1);
            }
            if job.gap < 2 * lv.delta || job.budget < 2 || q1_cnt < 2 { return Prune; }

            let mut verifies = 0;
            for ai in 0..q1_cnt {
                let i = sh.q_active[ai] as usize;
                let d1 = i64::from(sh.q_def[i]);
                if d1 >= job.gap { continue; }
                let q1 = sh.q_sites[i] as usize;
                let need = target ^ sh.sig_q[q1];
                let mut cur = sh.head[hash_bucket(need, hmask)];
                while cur != NONE {
                    let j = cur as usize;
                    cur = sh.next[j];
                    if j <= i { continue; }
                    let d = d1 + i64::from(sh.q_def[j]);
                    if d > job.gap { continue; }
                    let q2 = sh.q_sites[j] as usize;
                    if sh.sig_q[q2] != need { continue; }
                    if verifies >= s2_cap { return lift(job, lv, 2); }
                    verifies += 1;
                    if verify_hit(job, sh, ctx, &lv.base, &[q1, q2], job.gap - d) {
                        return lift(job, lv, 2);
                    }
                }
            }
            if job.gap < 3 * lv.delta || job.budget < 3 || q1_cnt < 3 { return Prune; }
            debug_assert!(lv.three);
            lift(job, lv, 3)
        }

        $(#[$a])*
        unsafe fn run_single_coker_level<const W: usize, const C: usize>(
            job: &mut Job<'_>, sh: &mut CokerShared, t: &mut CokerTable<W, C>,
            work: &mut Work<W>, lv: &Level<'_>,
        ) -> W17CokerOutcome {
            work.reset();
            t.vc_hits = 0;
            t.vc_ready = false;
            t.vc_h_valid = [0; W];
            t.coker_bp_ready = false;
            t.coker_bp_ok = false;
            let code = job.code;
            let m = code.m;
            if t.cand_p.len() < m { t.cand_p.resize(m, [0; W]); }
            if t.coker_rows.capacity() < m {
                t.coker_rows.reserve(m - t.coker_rows.len());
            }
            let epoch = sh.next_epoch(m);
            sh.cand_rows.clear();
            let mut tp = TierPlanes::<W>::ZERO;
            let mut col = 0;
            for w in 0..code.n_words {
                word_bits!(lv.p[w], b, {
                    let q = 64 * w + b;
                    t.p_sites[col] = q as u32;
                    if job.flags.proj {
                        tp.insert(col, site_cost(job.b0[w], job.b1[w], job.b2[w], b));
                    }
                    let cw = col >> 6;
                    let cbit = 1u64 << (col & 63);
                    column_rows!(code, q, r, {
                        if sh.row_epoch[r] != epoch {
                            sh.row_epoch[r] = epoch;
                            sh.cand_rows.push(r as u32);
                            t.cand_p[r] = [0; W];
                        }
                        t.cand_p[r][cw] |= cbit;
                    });
                    col += 1;
                });
            }
            debug_assert_eq!(col, lv.cols);

            let mut outside_unsat = 0i32;
            for i in 0..job.state.unsat_count {
                let r = job.state.ids[i] as usize;
                outside_unsat += i32::from(sh.row_epoch[r] != epoch);
            }
            let mut inconsistent = outside_unsat != 0;
            if job.flags.w29_bb_coker_fast
                && inconsistent
                && (job.gap < lv.delta || job.budget < 1 || lv.q_empty)
            {
                return W17CokerOutcome::Prune;
            }
            let mut occupied = [0u64; W];
            let mut rhs_bits = [0u64; W];
            t.coker_rows.clear();
            let first_serial = if job.flags.w29_lp_coker_k2 {
                lp5_dispatch_pairs!($backend, W, t, sh, job, occupied, rhs_bits, inconsistent)
            } else {
                0
            };
            for &check in &sh.cand_rows[first_serial..] {
                let r = check as usize;
                let mut row = PivotRow { p: t.cand_p[r], combo: [0; W] };
                let mut rhs = u8::from(job.state.unsatisfied(r));
                let mut w = 0;
                loop {
                    while w < W && row.p[w] == 0 { w += 1; }
                    if w == W {
                        inconsistent |= rhs != 0;
                        t.coker_rows.push((r as u16, row.combo, rhs));
                        break;
                    }
                    let bit = row.p[w].trailing_zeros();
                    let mask = 1u64 << bit;
                    let p = 64 * w + bit as usize;
                    if occupied[w] & mask != 0 {
                        xor_pivot(&mut row, &t.pivots[p]);
                        rhs ^= ((rhs_bits[w] >> bit) & 1) as u8;
                    } else {
                        row.combo[w] |= mask;
                        t.pivots[p] = row;
                        t.piv_row_id[p] = r as u16;
                        sh.row_to_piv[r] = p as u16;
                        occupied[w] |= mask;
                        rhs_bits[w] |= u64::from(rhs) << bit;
                        break;
                    }
                }
            }
            t.y_base_bits = rhs_bits;
            let mut free_bits = active::<W>(lv.cols);
            for w in 0..W { free_bits[w] &= !occupied[w]; }
            let mut piv_store = [MaybeUninit::<u16>::uninit(); C];
            let mut free_store = [MaybeUninit::<u16>::uninit(); C];
            let piv = column_list(&occupied, &mut piv_store);
            let free = column_list(&free_bits, &mut free_store);
            let out = {
                let mut ctx = HitContext {
                    table: t, work, tp, piv_mask: occupied, piv, free, flags: job.flags, kw: lv.kw,
                    epoch, outside_unsat, basis_ready: false, full_ready: false, all_zero: false,
                };
                solve_level(job, sh, &mut ctx, lv, inconsistent)
            };
            if t.coker_bp_ready && t.coker_bp_ok {
                for &(r, _, _) in &t.coker_rows {
                    sh.row_to_coker[r as usize] = u8::MAX;
                }
            }
            for &p in piv { sh.row_to_piv[t.piv_row_id[p as usize] as usize] = NONE; }
            out
        }

        $(#[$a])*
        #[inline(never)]
        unsafe fn run_coker_512_level(
            job: &mut Job<'_>, sc: &mut CokerScratch, lv: &Level<'_>,
        ) -> W17CokerOutcome {
            let t = sc.t8.get_or_insert_with(CokerTable::<8, MAX_COLS_512>::new_boxed);
            run_single_coker_level(job, &mut sc.shared, t, &mut sc.w8, lv)
        }

        $(#[$a])*
        pub(super) unsafe fn run_coker_mitm(
            job: &mut Job<'_>, sc: &mut CokerScratch,
        ) -> W17CokerOutcome {
            let code = job.code;
            let nw = code.n_words;
            let flags = job.flags;
            sc.shared.ensure_m(code.m);
            let kw = dual_kw(code);
            let mut base = [0; 8];
            if kw != 0 {
                for &q in &job.state.selected_list { add_dual(code, q as usize, &mut base, kw); }
            }
            let defcasc_max = if flags.proj { 15 } else { 11 };
            let levels: &[u8] = if flags.w29_coker_512 {
                &[1, 2, 3, 4]
            } else if flags.lean {
                if code.max_row <= 6 && flags.cascade { &[1, 2, 3, 4] } else { &[1, 4] }
            } else if job.gap > defcasc_max {
                &[1]
            } else if flags.cascade {
                &[1, 2, 3, 4]
            } else {
                &[1, 4]
            };
            let mut previous = [0; 48];
            let mut have_prev = false;
            for &minimum in levels {
                let mut p = [0; 48];
                let mut q = [0; 48];
                let mut cols = 0;
                let (mut q_any, mut l4, mut l3, mut l2, mut l1) = (0, 0, 0, 0, 0);
                for w in 0..nw {
                    let cf = job.free[w];
                    let a = job.b0[w] & cf;
                    let b = job.b1[w] & cf;
                    let c = job.b2[w] & cf;
                    p[w] = match minimum {
                        4 => c,
                        3 => c | (a & b),
                        2 => c | b,
                        _ => c | b | a,
                    };
                    q[w] = cf & !p[w];
                    cols += p[w].count_ones() as usize;
                    q_any |= q[w];
                    l4 |= q[w] & c;
                    l3 |= q[w] & b & a;
                    l2 |= q[w] & b & !a;
                    l1 |= q[w] & !b & a;
                }
                if have_prev && p[..nw] == previous[..nw] { continue; }
                previous[..nw].copy_from_slice(&p[..nw]);
                have_prev = true;
                let wide = flags.w29_coker_512
                    || (flags.w29_lp_coker_512 && flags.lean)
                    || if flags.lean {
                        flags.proj && job.gap <= 3
                    } else {
                        (flags.wide && minimum == 1) || (flags.proj && job.gap <= 15)
                    };
                let max_cols = if wide { MAX_COLS_512 } else { MAX_COLS };
                if cols == 0 || cols > max_cols { continue; }
                let delta = if q_any == 0 { 4 } else if l4 != 0 { 0 } else if l3 != 0 {
                    1
                } else if l2 != 0 { 2 } else if l1 != 0 { 3 } else { 4 };
                let three = !flags.lean && (
                    (flags.wide && minimum == 1 && delta == 4 && (12..=23).contains(&job.gap))
                    || (flags.proj && delta >= 3 && (3 * delta..=15).contains(&job.gap))
                );
                if delta == 0 || (!three && job.gap >= 3 * delta) { break; }
                if flags.w29_bb_coker_fast && job.state.unsat_count != 0 {
                    let must_prune_outside = q_any == 0 || job.gap < delta || job.budget < 1;
                    let cover_mask: &[u64] = if must_prune_outside {
                        &p[..nw]
                    } else {
                        &job.free[..nw]
                    };
                    for i in 0..job.state.unsat_count {
                        let r = job.state.ids[i] as usize;
                        if !row_hits_words(code, r, cover_mask) {
                            return W17CokerOutcome::Prune;
                        }
                    }
                }
                let lv = Level {
                    p: &p,
                    q: &q,
                    cols,
                    delta,
                    three,
                    q_empty: q_any == 0,
                    base,
                    kw,
                };
                let result = if cols <= MAX_COLS {
                    run_single_coker_level(job, &mut sc.shared, &mut sc.t4, &mut sc.w4, &lv)
                } else {
                    run_coker_512_level(job, sc, &lv)
                };
                if result != W17CokerOutcome::Continue { return result; }
            }
            W17CokerOutcome::Continue
        }

        #[cfg(test)]
        $(#[$a])*
        pub(super) unsafe fn bb5_diff_level<const W: usize, const C: usize>(
            job: &mut Job<'_>,
            lv: &Level<'_>,
            sh0: &mut CokerShared,
            t0: &mut CokerTable<W, C>,
            w0: &mut Work<W>,
            sh1: &mut CokerShared,
            t1: &mut CokerTable<W, C>,
            w1: &mut Work<W>,
        ) -> W17CokerOutcome {
            let nw = job.code.n_words;
            let mut input = [[0u64; 48]; 3];
            let mut reference = [[0u64; 48]; 3];
            input[0][..nw].copy_from_slice(&job.b0[..nw]);
            input[1][..nw].copy_from_slice(&job.b1[..nw]);
            input[2][..nw].copy_from_slice(&job.b2[..nw]);
            let input_total = *job.total;
            let saved_flag = job.flags.w29_bb_coker_fast;

            job.flags.w29_bb_coker_fast = false;
            let old = run_single_coker_level(job, sh0, t0, w0, lv);
            reference[0][..nw].copy_from_slice(&job.b0[..nw]);
            reference[1][..nw].copy_from_slice(&job.b1[..nw]);
            reference[2][..nw].copy_from_slice(&job.b2[..nw]);
            let reference_total = *job.total;

            job.b0[..nw].copy_from_slice(&input[0][..nw]);
            job.b1[..nw].copy_from_slice(&input[1][..nw]);
            job.b2[..nw].copy_from_slice(&input[2][..nw]);
            *job.total = input_total;
            job.flags.w29_bb_coker_fast = true;

            let new = run_single_coker_level(job, sh1, t1, w1, lv);
            job.flags.w29_bb_coker_fast = saved_flag;
            assert!(old == new);
            assert_eq!(reference_total, *job.total);
            assert_eq!(&reference[0][..nw], &job.b0[..nw]);
            assert_eq!(&reference[1][..nw], &job.b1[..nw]);
            assert_eq!(&reference[2][..nw], &job.b2[..nw]);
            new
        }
    };
}

macro_rules! coker_isa_tier {
    ($name:ident, $backend:ident $(, $feat:literal)?) => {
        mod $name {
            #![allow(unsafe_op_in_unsafe_fn)]
            use super::*;
            backend!($backend $(, $feat)?);
            mitm_functions!($(#[target_feature(enable = $feat)])?);
            bz_functions!($(#[target_feature(enable = $feat)])?);
            affine_functions!($(#[target_feature(enable = $feat)])?);
            coker_functions!($backend $(, #[target_feature(enable = $feat)])?);
        }
    };
}

coker_isa_tier!(tier_scalar, scalar);
#[cfg(target_arch = "x86_64")]
coker_isa_tier!(tier_popcnt, scalar, "popcnt");
#[cfg(target_arch = "x86_64")]
coker_isa_tier!(tier_bmi2, scalar, "popcnt,bmi1,bmi2");
#[cfg(target_arch = "x86_64")]
coker_isa_tier!(tier_avx2, ymm, "avx2,bmi1,bmi2,popcnt");
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
coker_isa_tier!(tier_avx512, zmm, "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt");

/// Wave 31b `W31b-K3` (`+w31cokerv4`): Native `x86_64-v4` tier using single-insn
/// `_mm512_cmpgt_epi64_mask`/`_mm512_cmpeq_epi64_mask` + `VPOPCNTDQ` `weight` & ZMM/YMM `xor`.
/// Strictly compile-time gated on native `v4` features -> 0 bytes / 0 EVEX in `v3` musl!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[allow(dead_code)]
mod tier_v4 {
    #![allow(unsafe_op_in_unsafe_fn)]
    use super::*;
    backend!(
        zmm_v4,
        "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt"
    );
    mitm_functions!(#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]);
    bz_functions!(#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]);
    affine_functions!(#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]);
    coker_functions!(zmm, #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]);
}

macro_rules! dispatch {
    ($isa:expr, $f:ident($($arg:expr),* $(,)?)) => {{
        #[cfg(target_arch = "x86_64")]
        {
            let isa_level = ($isa).min(crate::simd::detect_isa_level());
            // Each selectable tier is covered by the host feature check.
            unsafe {
                match isa_level {
                    IsaLevel::Scalar => tier_scalar::$f($($arg),*),
                    IsaLevel::Popcnt => tier_popcnt::$f($($arg),*),
                    IsaLevel::PopcntBmi2 => tier_bmi2::$f($($arg),*),
                    IsaLevel::Avx2 => tier_avx2::$f($($arg),*),
                    #[cfg(not(feature = "strict_v3"))]
                    IsaLevel::Avx512Vpopcntdq => tier_avx512::$f($($arg),*),
                    #[cfg(feature = "strict_v3")]
                    IsaLevel::Avx512Vpopcntdq => tier_avx2::$f($($arg),*),
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = $isa;
            unsafe { tier_scalar::$f($($arg),*) }
        }
    }};
}

macro_rules! public_bz {
    ($w:literal, $work:ident, $proj:ident, $plain:ident, $old:ident) => {
        #[inline(never)]
        pub fn $proj(
            k_cols: usize, x0: &[u64; $w], basis: &[[u64; $w]], h0: &[u64; 8],
            h_basis: &[[u64; 8]], tier_cost: &[u8], g_rem4: i64, hom_kw: usize,
            wt: usize, budget: usize, allow_f0: bool, enable_bz: bool,
            enable_kernel_mitm: bool, isa_level: IsaLevel,
        ) -> W17BzOutcome {
            let s = Space::new(k_cols, x0, basis, h0, h_basis, hom_kw);
            let lim = Limit { wt, budget, f0: allow_f0 };
            let flags = Flags { bz: enable_bz, mitm: enable_kernel_mitm, ..Flags::default() };
            with_coker_scratch(|sc| dispatch!(
                isa_level, standalone(&mut sc.$work, s, lim, flags, Some((tier_cost, g_rem4)))
            ))
        }

        #[inline(never)]
        pub fn $plain(
            k_cols: usize, x0: &[u64; $w], basis: &[[u64; $w]], h0: &[u64; 8],
            h_basis: &[[u64; 8]], hom_kw: usize, wt: usize, budget: usize,
            allow_f0: bool, enable_bz: bool, enable_kernel_mitm: bool, isa_level: IsaLevel,
        ) -> W17BzOutcome {
            let s = Space::new(k_cols, x0, basis, h0, h_basis, hom_kw);
            let lim = Limit { wt, budget, f0: allow_f0 };
            let flags = Flags { bz: enable_bz, mitm: enable_kernel_mitm, ..Flags::default() };
            with_coker_scratch(|sc| dispatch!(
                isa_level, standalone(&mut sc.$work, s, lim, flags, None)
            ))
        }

        #[inline(never)]
        pub fn $old(
            k_cols: usize, x0: &[u64; $w], basis: &[[u64; $w]], h0: &[u64; 8],
            h_basis: &[[u64; 8]], hom_kw: usize, wt: usize, budget: usize,
            allow_f0: bool, isa_level: IsaLevel,
        ) -> W17BzOutcome {
            $plain(k_cols, x0, basis, h0, h_basis, hom_kw, wt, budget,
                   allow_f0, true, false, isa_level)
        }
    };
}

public_bz!(4, w4, run_w181_proj_bz_or_mitm_255, run_w18_bz_or_mitm_255, run_w17_bz_coset_255);
public_bz!(8, w8, run_w181_proj_bz_or_mitm_512, run_w18_bz_or_mitm_512, run_w17_bz_coset_512);

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w29_cokernel_mitm_fast4(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, enable_w18_a1_mitm: bool,
    enable_w18_a2: bool, enable_w18_r2_projbz: bool, enable_w18_2_lean_coker: bool,
    enable_w29_coker_512: bool, enable_w29_bb_coker_fast: bool,
    enable_w29_lp_coker_fast: bool, enable_w29_lp_coker_k2: bool,
    enable_w29_lp_coker_512: bool, isa_level: IsaLevel,
) -> W17CokerOutcome {
    let gap = 4 * (budget as i64) - *total_d4;
    let max_gap4 = if enable_w29_coker_512 {
        11
    } else if enable_w18_2_lean_coker {
        if code.max_row <= 6 { 11 } else { 7 }
    } else if enable_w18_a2 {
        23
    } else if enable_w18_r2_projbz {
        15
    } else {
        11
    };
    if gap <= 0 || gap > max_gap4 || budget == 0 || code.n_words == 0
        || code.n_words > 48 || code.n > MAX_N_SITES || code.m > u16::MAX as usize
    {
        return W17CokerOutcome::Continue;
    }
    let flags = Flags {
        cascade: enable_defcasc, bz: enable_bz, cap256: enable_s68_s1cap,
        mitm: enable_w18_a1_mitm, wide: enable_w18_a2, proj: enable_w18_r2_projbz,
        lean: enable_w18_2_lean_coker, w29_coker_512: enable_w29_coker_512,
        w29_bb_coker_fast: enable_w29_bb_coker_fast,
        w29_lp_coker_fast: enable_w29_lp_coker_fast,
        w29_lp_coker_k2: enable_w29_lp_coker_k2,
        w29_lp_coker_512: enable_w29_lp_coker_512,
    };
    let mut job = Job {
        code, state, free: cur_free, b0, b1, b2, total: total_d4, wt, budget, gap, flags,
    };
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    if ((state.w31_kernel_flags & crate::state::W31K_COKER_V4) != 0
        || ((state.w33_kernel_flags & crate::state::W33K_V4_S18FULL) != 0 && code.n_words > 16))
        && matches!(isa_level.min(crate::simd::detect_isa_level()), IsaLevel::Avx512Vpopcntdq)
    {
        return with_coker_scratch(|sc| unsafe { tier_v4::run_coker_mitm(&mut job, sc) });
    }
    with_coker_scratch(|sc| dispatch!(isa_level, run_coker_mitm(&mut job, sc)))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w29_cokernel_mitm_fast3(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, enable_w18_a1_mitm: bool,
    enable_w18_a2: bool, enable_w18_r2_projbz: bool, enable_w18_2_lean_coker: bool,
    enable_w29_coker_512: bool, enable_w29_bb_coker_fast: bool,
    enable_w29_lp_coker_fast: bool, enable_w29_lp_coker_k2: bool, isa_level: IsaLevel,
) -> W17CokerOutcome {
    run_w29_cokernel_mitm_fast4(
        code, state, cur_free, b0, b1, b2, total_d4, wt, budget, enable_defcasc, enable_bz,
        enable_s68_s1cap, enable_w18_a1_mitm, enable_w18_a2, enable_w18_r2_projbz,
        enable_w18_2_lean_coker, enable_w29_coker_512, enable_w29_bb_coker_fast,
        enable_w29_lp_coker_fast, enable_w29_lp_coker_k2, false, isa_level,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w29_cokernel_mitm_fast2(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, enable_w18_a1_mitm: bool,
    enable_w18_a2: bool, enable_w18_r2_projbz: bool, enable_w18_2_lean_coker: bool,
    enable_w29_coker_512: bool, enable_w29_bb_coker_fast: bool,
    enable_w29_lp_coker_fast: bool, isa_level: IsaLevel,
) -> W17CokerOutcome {
    run_w29_cokernel_mitm_fast3(
        code, state, cur_free, b0, b1, b2, total_d4, wt, budget, enable_defcasc, enable_bz,
        enable_s68_s1cap, enable_w18_a1_mitm, enable_w18_a2, enable_w18_r2_projbz,
        enable_w18_2_lean_coker, enable_w29_coker_512, enable_w29_bb_coker_fast,
        enable_w29_lp_coker_fast, false, isa_level,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w29_cokernel_mitm_fast(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, enable_w18_a1_mitm: bool,
    enable_w18_a2: bool, enable_w18_r2_projbz: bool, enable_w18_2_lean_coker: bool,
    enable_w29_coker_512: bool, enable_w29_bb_coker_fast: bool, isa_level: IsaLevel,
) -> W17CokerOutcome {
    run_w29_cokernel_mitm_fast2(
        code, state, cur_free, b0, b1, b2, total_d4, wt, budget, enable_defcasc, enable_bz,
        enable_s68_s1cap, enable_w18_a1_mitm, enable_w18_a2, enable_w18_r2_projbz,
        enable_w18_2_lean_coker, enable_w29_coker_512, enable_w29_bb_coker_fast, false, isa_level,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w29_cokernel_mitm(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, enable_w18_a1_mitm: bool,
    enable_w18_a2: bool, enable_w18_r2_projbz: bool, enable_w18_2_lean_coker: bool,
    enable_w29_coker_512: bool, isa_level: IsaLevel,
) -> W17CokerOutcome {
    run_w29_cokernel_mitm_fast(
        code, state, cur_free, b0, b1, b2, total_d4, wt, budget, enable_defcasc, enable_bz,
        enable_s68_s1cap, enable_w18_a1_mitm, enable_w18_a2, enable_w18_r2_projbz,
        enable_w18_2_lean_coker, enable_w29_coker_512, false, isa_level,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w182_cokernel_mitm(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, enable_w18_a1_mitm: bool,
    enable_w18_a2: bool, enable_w18_r2_projbz: bool, enable_w18_2_lean_coker: bool,
    isa_level: IsaLevel,
) -> W17CokerOutcome {
    run_w29_cokernel_mitm(
        code, state, cur_free, b0, b1, b2, total_d4, wt, budget, enable_defcasc, enable_bz,
        enable_s68_s1cap, enable_w18_a1_mitm, enable_w18_a2, enable_w18_r2_projbz,
        enable_w18_2_lean_coker, false, isa_level,
    )
}

#[inline(never)]
pub fn run_w181_cokernel_mitm(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, enable_w18_a1_mitm: bool,
    enable_w18_a2: bool, enable_w18_r2_projbz: bool, isa_level: IsaLevel,
) -> W17CokerOutcome {
    run_w182_cokernel_mitm(
        code, state, cur_free, b0, b1, b2, total_d4, wt, budget, enable_defcasc, enable_bz,
        enable_s68_s1cap, enable_w18_a1_mitm, enable_w18_a2, enable_w18_r2_projbz, false, isa_level,
    )
}

#[inline(never)]
pub fn run_w18_cokernel_mitm(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, enable_w18_a1_mitm: bool,
    enable_w18_a2: bool, isa_level: IsaLevel,
) -> W17CokerOutcome {
    run_w181_cokernel_mitm(
        code, state, cur_free, b0, b1, b2, total_d4, wt, budget, enable_defcasc, enable_bz,
        enable_s68_s1cap, enable_w18_a1_mitm, enable_w18_a2, false, isa_level,
    )
}

#[inline(never)]
pub fn run_w17_cokernel_mitm(
    code: &CsrCode, state: &SearchState, cur_free: &[u64], b0: &mut [u64],
    b1: &mut [u64], b2: &mut [u64], total_d4: &mut i64, wt: usize, budget: usize,
    enable_defcasc: bool, enable_bz: bool, enable_s68_s1cap: bool, isa_level: IsaLevel,
) -> W17CokerOutcome {
    run_w181_cokernel_mitm(
        code, state, cur_free, b0, b1, b2, total_d4, wt, budget, enable_defcasc,
        enable_bz, enable_s68_s1cap, false, false, false, isa_level,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::code::{CSSCode, Sector};
    use qedist_core::lp::SectorProblem;

    fn tiers() -> impl Iterator<Item = IsaLevel> {
        let host = crate::simd::detect_isa_level();
        IntoIterator::into_iter([
            IsaLevel::Scalar, IsaLevel::Popcnt, IsaLevel::PopcntBmi2,
            IsaLevel::Avx2, IsaLevel::Avx512Vpopcntdq,
        ]).filter(move |&isa| isa <= host)
    }

    #[test]
    fn test_epoch_wrap_stale_tail_soundness() {
        let mut sh = CokerShared::new();
        sh.ensure_m(2);
        sh.cur_epoch = 1;
        let old = sh.next_epoch(2);
        sh.row_epoch[1] = old;
        sh.cur_epoch = u16::MAX;
        sh.ensure_m(1);
        assert_eq!(sh.next_epoch(1), 1);
        sh.row_epoch[0] = 1;
        sh.ensure_m(2);
        assert_eq!(sh.next_epoch(2), old);
        assert_ne!(sh.row_epoch[1], sh.cur_epoch);
        assert_eq!(sh.row_epoch[1], 0);
    }

    // Enumerate in the original basis. Compute the deficit directly from site costs.
    fn oracle<const W: usize>(
        s: Space<'_, W>, wt: usize, budget: usize, costs: &[u8], bound: Option<usize>,
    ) -> [W17BzOutcome; 2] {
        let mut x = *s.x;
        let mut h = *s.h;
        let mut union = [0u64; W];
        let mut any = false;
        for i in 0..(1usize << s.basis.len()) {
            if i != 0 {
                let j = i.trailing_zeros() as usize;
                for w in 0..W { x[w] ^= s.basis[j][w]; }
                for k in 0..s.kw { h[k] ^= s.tags[j][k]; }
            }
            let mut pop = 0usize;
            for w in 0..W { pop += x[w].count_ones() as usize; }
            if pop > budget { continue; }
            if s.kw == 0 {
                if wt == 0 && pop == 0 { continue; }
            } else if h[..s.kw].iter().all(|&word| word == 0) {
                continue;
            }
            if let Some(max_cost) = bound {
                let mut cost = 0;
                for w in 0..W {
                    let mut bits = x[w];
                    while bits != 0 {
                        cost += costs[64 * w + bits.trailing_zeros() as usize] as usize;
                        bits &= bits - 1;
                    }
                }
                if cost > max_cost { continue; }
            }
            any = true;
            for w in 0..W { union[w] |= x[w]; }
        }
        if !any { return [W17BzOutcome::Prune; 2]; }
        let mut mask = [0; 8];
        for c in 0..s.cols {
            let bit = 1u64 << (c & 63);
            if union[c >> 6] & bit == 0 { mask[c >> 6] |= bit; }
        }
        [
            W17BzOutcome::Continue,
            if mask == [0; 8] { W17BzOutcome::Continue } else { W17BzOutcome::ForceZero(mask) },
        ]
    }

    fn check_mitm<const W: usize>() {
        let cols = 64 * W - 1;
        let costs: Vec<u8> = (0..cols).map(|c| ((7 * c + c / 64) % 5) as u8).collect();
        let mut tp = TierPlanes::<W>::ZERO;
        for c in 0..cols { tp.insert(c, costs[c]); }
        let mut buf = KerMitmBuf::<W>::new_boxed();
        for nu in 9..=16 {
            let mut basis = vec![[0u64; W]; nu];
            let mut tags = vec![[0u64; 8]; nu];
            for j in 0..nu {
                basis[j][j % W] |= 1u64 << (j / W);
                basis[j][(j + 1) % W] |= 1u64 << (24 + j % 3);
                basis[j][W - 1] |= 1u64 << (40 + j % 5);
                tags[j][0] = if j % 4 == 0 { 0 } else { 1 << (j % 3) };
                tags[j][1] = 1 << (j % 7);
            }
            for kw in [0, 1, 2] {
                buf.cache_key = -2;
                for (case, wt, budget, gap) in [
                    (0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 5, 7), (2, 1, usize::MAX, 15),
                ] {
                    let mut x = [0; W];
                    let mut h = [0; 8];
                    if case == 1 {
                        x = basis[nu - 1];
                        h = tags[nu - 1];
                    } else if case == 2 {
                        x[W - 1] = 1u64 << 62;
                        h[1] = 1u64 << 58;
                    }
                    let s = Space::new(cols, &x, &basis, &h, &tags, kw);
                    for use_def in [false, true] {
                        let bound = use_def.then_some(gap);
                        let def = bound.map(|bound| Deficit { tp: &tp, bound });
                        let expected = oracle(s, wt, budget, &costs, bound);
                        for f0 in [false, true] {
                            let lim = Limit { wt, budget, f0 };
                            for isa in tiers() {
                                for lp_fast in [false, true] {
                                    let got = dispatch!(
                                        isa,
                                        exact_kernel_mitm(&mut buf, s, lim, def, -1, lp_fast)
                                    );
                                    assert_eq!(
                                        got,
                                        expected[usize::from(f0)],
                                        "W={W} nu={nu} kw={kw} case={case} wt={wt} def={use_def} f0={f0} isa={isa:?} lp_fast={lp_fast}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_exact_kernel_mitm_5tier_vs_bruteforce_oracle() {
        check_mitm::<4>();
        check_mitm::<8>();
    }

    macro_rules! check_projection {
        ($w:literal, $entry:ident) => {{
            let cols = 64 * $w - 1;
            let tags = [[0u64; 8]; 10];
            for shift in [0, 7, 0] {
                let mut basis = [[0u64; $w]; 10];
                for j in 0..10 { basis[j][j % $w] = 1u64 << (shift + j / $w); }
                let mut costs = vec![0u8; cols];
                costs[shift] = 4;
                let mut expected = [0u64; 8];
                for c in 0..cols { expected[c >> 6] |= 1u64 << (c & 63); }
                for row in &basis[1..] {
                    for w in 0..$w { expected[w] &= !row[w]; }
                }
                for isa in tiers() {
                    let got = $entry(cols, &basis[0], &basis, &[0; 8], &tags, &costs, 0,
                                     0, 1, 2, true, true, true, isa);
                    assert_eq!(got, W17BzOutcome::ForceZero(expected));
                }
            }

            // Exercise weighted BZ above the MITM cap with a fixed positive-cost site.
            let mut basis = [[0u64; $w]; 17];
            for j in 0..17 { basis[j][0] = 1u64 << j; }
            let mut x = [0u64; $w];
            x[$w - 1] = 1u64 << 40;
            let mut costs = vec![1u8; cols];
            costs[64 * ($w - 1) + 40] = 4;
            let mut scalar = None;
            for isa in tiers() {
                let got = $entry(cols, &x, &basis, &[0; 8], &[], &costs, 4,
                                 0, 0, 1, true, true, true, isa);
                assert_eq!(got, *scalar.get_or_insert(got));
            }
        }};
    }

    #[test]
    fn test_proj_bz_and_coker_5tier_bit_exact() {
        check_projection!(4, run_w181_proj_bz_or_mitm_255);
        check_projection!(8, run_w181_proj_bz_or_mitm_512);

        let rows = vec![vec![0, 2], vec![0, 4, 6], vec![2, 4], vec![3, 5]];
        let css = CSSCode::from_sparse(
            Some("w17_coker_verify".into()), 16, &[], &rows, 1,
            vec![], None, &[], &[], None,
        ).unwrap();
        let problem = SectorProblem::whole(&css, Sector::X, false);
        let mut code = CsrCode::from_sector_problem(&problem).unwrap();
        code.g = 0;
        for pair in [false, true] {
            let mut state = SearchState::new(&code, 64);
            state.flip_add(&code, 4, false);
            if pair { state.flip_add(&code, 5, false); }
            let mut used = 0;
            for r in 0..code.m {
                if state.unsatisfied(r) {
                    state.ids[used] = r as u32;
                    used += 1;
                }
            }
            state.unsat_count = used;
            for q in 0..code.n {
                if q != 0 && q != 2 && q != 3 { state.block_site(&code, q); }
            }
            let free = [0b1101u64];
            let (wt, budget) = if pair { (2, 3) } else { (1, 2) };
            for isa in tiers() {
                let before = with_coker_scratch(|sc| sc.shared.reference_checks);
                let (mut b0, mut b1, mut b2, mut total) = ([0], [0], [1], 4);
                let out = run_w182_cokernel_mitm(
                    &code, &state, &free, &mut b0, &mut b1, &mut b2, &mut total,
                    wt, budget, true, true, true, true, true, true, false, isa,
                );
                assert_eq!(out, W17CokerOutcome::Lifted);
                if pair {
                    assert_eq!((b0, b1, b2, total), ([0], [0], [0b1101], 12));
                } else {
                    assert_eq!((b0, b1, b2, total), ([0], [0b1000], [0b0101], 8));
                }
                with_coker_scratch(|sc| {
                    assert!(sc.shared.reference_checks > before);
                    assert!(sc.shared.row_to_piv.iter().all(|&p| p == NONE));
                    assert!(sc.shared.chk_flip.iter().all(|&v| v == 0));
                });
            }
        }
    }

    #[test]
    fn bb5_coker_fast_matches_legacy_across_all_tiers() {
        let rows = vec![vec![0, 1], vec![2, 3], vec![0, 4], vec![2, 5], vec![6, 7]];
        let css = CSSCode::from_sparse(
            Some("bb5_coker_diff".into()),
            16,
            &[],
            &rows,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let problem = SectorProblem::whole(&css, Sector::X, false);
        let mut code = CsrCode::from_sector_problem(&problem).unwrap();
        code.g = 0;

        for (flip_site, free_mask, b2_mask, total_in, budget) in [
            (7usize, 0b0011_1111u64, 0b0000_1111u64, 15i64, 4usize), // outside row, gap=1 < delta=4
            (7usize, 0b0000_1111u64, 0b0000_1111u64, 8i64, 4usize),  // outside row, empty Q
            (4usize, 0b0000_1101u64, 0b0000_0001u64, 4i64, 2usize),  // covered lift path
            (5usize, 0b0011_1111u64, 0b0000_1111u64, 12i64, 4usize), // normal continue/lift
        ] {
            let mut state = SearchState::new(&code, 64);
            state.flip_add(&code, flip_site, false);
            let mut used = 0;
            for r in 0..code.m {
                if state.unsatisfied(r) {
                    state.ids[used] = r as u32;
                    used += 1;
                }
            }
            state.unsat_count = used;
            let free = [free_mask];
            for isa in tiers() {
                let (mut b0a, mut b1a, mut b2a, mut ta) = ([0], [0], [b2_mask], total_in);
                let out_old = run_w29_cokernel_mitm_fast(
                    &code, &state, &free, &mut b0a, &mut b1a, &mut b2a, &mut ta, 1, budget, true,
                    true, true, true, true, true, false, false, false, isa,
                );
                let (mut b0b, mut b1b, mut b2b, mut tb) = ([0], [0], [b2_mask], total_in);
                let out_new = run_w29_cokernel_mitm_fast(
                    &code, &state, &free, &mut b0b, &mut b1b, &mut b2b, &mut tb, 1, budget, true,
                    true, true, true, true, true, false, false, true, isa,
                );
                assert_eq!(out_old, out_new);
                assert_eq!((b0a, b1a, b2a, ta), (b0b, b1b, b2b, tb));
            }
        }
    }

    #[test]
    fn lp3_transpose_64x64_is_exact() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..8 {
            let mut src = [0u64; 64];
            for r in 0..64 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                src[r] = rng;
            }
            let mut dst = [0u64; 64];
            transpose_64x64(&src, &mut dst);
            for r in 0..64 {
                for c in 0..64 {
                    assert_eq!((dst[c] >> r) & 1, (src[r] >> c) & 1);
                }
            }
        }
    }

    #[test]
    fn lp3_coker_fast_matches_legacy_all_tiers() {
        // Build a synthetic CSS code with n=320 (exercises W=4 & W=8), multiple stabilizers (kw=0,1,2),
        // duplicate-column outside sites with distinct dual tags, and lv4 + lv1..3 repeated forb.
        let mut rng = 0x243f_6a88_85a3_08d3u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for (n_sites, n_rows, n_z, use_wide) in [
            (36usize, 26usize, 0usize, false),
            (44usize, 30usize, 12usize, false),
            (48usize, 32usize, 70usize, false),
            (280usize, 160usize, 40usize, true),
        ] {
            let mut hx: Vec<Vec<usize>> = Vec::new();
            for _ in 0..n_rows {
                let mut row = Vec::new();
                for _ in 0..4 {
                    let q = (next() as usize) % (n_sites - 4);
                    if !row.contains(&q) {
                        row.push(q);
                    }
                }
                if row.len() >= 2 {
                    row.sort_unstable();
                    hx.push(row);
                }
            }
            // Add two outside sites + two aux sites with identical check incidence in first 2 rows
            // so `hz` commutes with 100% of `hx` while giving `q_dup_a` and `q_dup_b` distinct dual tags!
            let q_aux_a = n_sites - 4;
            let q_aux_b = n_sites - 3;
            let q_dup_a = n_sites - 2;
            let q_dup_b = n_sites - 1;
            hx[0].extend_from_slice(&[q_aux_a, q_aux_b, q_dup_a, q_dup_b]);
            hx[1].extend_from_slice(&[q_aux_a, q_aux_b, q_dup_a, q_dup_b]);

            let mut hz: Vec<Vec<usize>> = Vec::new();
            for zi in 0..n_z {
                if zi == 0 {
                    hz.push(vec![q_aux_a, q_dup_a]);
                } else if zi == 1 {
                    hz.push(vec![q_aux_b, q_dup_b]);
                } else {
                    hz.push(vec![q_aux_a, q_aux_b, q_dup_a, q_dup_b]);
                }
            }
            let css = CSSCode::from_sparse(
                Some("lp3_coker_diff".into()),
                n_sites,
                &hz,
                &hx,
                1,
                vec![],
                None,
                &[],
                &[],
                None,
            )
            .unwrap();
            let problem = SectorProblem::whole(&css, Sector::X, false);
            let mut code = CsrCode::from_sector_problem(&problem).unwrap();
            if n_z == 0 {
                code.g = 0;
            }
            let nw = code.n_words;

            let mut state = SearchState::new(&code, 64);
            state.flip_add(&code, 0, false);
            state.flip_add(&code, 1, false);
            let mut used = 0;
            for r in 0..code.m {
                if state.unsatisfied(r) {
                    state.ids[used] = r as u32;
                    used += 1;
                }
            }
            state.unsat_count = used;

            let mut free = vec![0u64; nw];
            for q in 2..n_sites {
                free[q >> 6] |= 1u64 << (q & 63);
            }
            // Split free into lv4 (B2), lv2 (b1), and Q (load 0).
            let mut b0_init = vec![0u64; nw];
            let mut b1_init = vec![0u64; nw];
            let mut b2_init = vec![0u64; nw];
            for q in 2..n_sites - 4 {
                if q % 5 == 0 {
                    b1_init[q >> 6] |= 1u64 << (q & 63);
                } else if q % 7 == 0 {
                    b0_init[q >> 6] |= 1u64 << (q & 63);
                } else {
                    b2_init[q >> 6] |= 1u64 << (q & 63);
                }
            }

            for (budget, total_in) in [(6usize, 18i64), (7usize, 21i64), (8usize, 28i64)] {
                for isa in tiers() {
                    let (mut b0a, mut b1a, mut b2a, mut ta) =
                        (b0_init.clone(), b1_init.clone(), b2_init.clone(), total_in);
                    let out_old = run_w29_cokernel_mitm_fast2(
                        &code, &state, &free, &mut b0a, &mut b1a, &mut b2a, &mut ta, 2, budget,
                        true, true, true, true, true, true, false, use_wide, false, false, isa,
                    );
                    let (mut b0b, mut b1b, mut b2b, mut tb) =
                        (b0_init.clone(), b1_init.clone(), b2_init.clone(), total_in);
                    let out_new = run_w29_cokernel_mitm_fast2(
                        &code, &state, &free, &mut b0b, &mut b1b, &mut b2b, &mut tb, 2, budget,
                        true, true, true, true, true, true, false, use_wide, false, true, isa,
                    );
                    assert_eq!(out_old, out_new, "n={n_sites} nz={n_z} b={budget} isa={isa:?}");
                    assert_eq!(
                        (b0a, b1a, b2a, ta),
                        (b0b, b1b, b2b, tb),
                        "planes n={n_sites} nz={n_z} b={budget} isa={isa:?}"
                    );
                    with_coker_scratch(|sc| {
                        assert!(sc.shared.row_to_coker.iter().all(|&v| v == u8::MAX));
                        assert!(sc.shared.row_to_piv.iter().all(|&p| p == NONE));
                        assert!(sc.shared.chk_flip.iter().all(|&v| v == 0));
                    });
                }
            }
        }
    }

    #[test]
    fn lp5_coker_k2_bit_exact_vs_serial() {
        use qedist_core::algebra::BitVec;
        let mut seed = 0x5c3e_819a_2f41_70bdu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // 1. Direct differential Gauss check on both W=4 (<=255) and W=8 (<=511) across all host tiers,
        // including forced same-pivot collisions, dependent chains, odd/even cand_rows, and rhs=1 inconsistency!
        for &(n_sites, m_rows, use_wide) in &[(180usize, 96usize, false), (384usize, 140usize, true)] {
            let mut checks = Vec::with_capacity(m_rows);
            for r in 0..m_rows {
                let mut sup = Vec::with_capacity(8);
                // Force repeated leading columns across adjacent rows to hammer same-pivot collisions!
                let base_q = (r / 3) * 2 % n_sites;
                sup.push(base_q);
                while sup.len() < 8 {
                    let q = next() as usize % n_sites;
                    if !sup.contains(&q) {
                        sup.push(q);
                    }
                }
                sup.sort_unstable();
                checks.push(BitVec::from_support(n_sites, &sup).unwrap());
            }
            let prob = SectorProblem {
                label: format!("lp5_k2_{n_sites}"),
                sector: Sector::X,
                n: n_sites,
                checks,
                stabilizers: Vec::new(),
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: Vec::new(),
            };
            let code = CsrCode::from_sector_problem(&prob).unwrap();
            let nw = code.n_words;
            let mut state = SearchState::new(&code, 16);
            state.flip_add(&code, 0, false);
            state.flip_add(&code, 3, false);
            let free = state.free_mask[..nw].to_vec();
            let mut b0_init = vec![0u64; nw];
            let mut b1_init = vec![0u64; nw];
            let mut b2_init = vec![0u64; nw];
            for q in 1..n_sites - 4 {
                if q % 6 == 0 {
                    b1_init[q >> 6] |= 1u64 << (q & 63);
                } else if q % 7 == 0 {
                    b0_init[q >> 6] |= 1u64 << (q & 63);
                } else {
                    b2_init[q >> 6] |= 1u64 << (q & 63);
                }
            }
            for (budget, total_in) in [(6usize, 18i64), (7usize, 21i64), (8usize, 28i64)] {
                for isa in tiers() {
                    let (mut b0a, mut b1a, mut b2a, mut ta) =
                        (b0_init.clone(), b1_init.clone(), b2_init.clone(), total_in);
                    let out_ser = run_w29_cokernel_mitm_fast3(
                        &code, &state, &free, &mut b0a, &mut b1a, &mut b2a, &mut ta, 2, budget,
                        true, true, true, true, true, true, false, use_wide, false, true, false, isa,
                    );
                    let (mut b0b, mut b1b, mut b2b, mut tb) =
                        (b0_init.clone(), b1_init.clone(), b2_init.clone(), total_in);
                    let out_k2 = run_w29_cokernel_mitm_fast3(
                        &code, &state, &free, &mut b0b, &mut b1b, &mut b2b, &mut tb, 2, budget,
                        true, true, true, true, true, true, false, use_wide, false, true, true, isa,
                    );
                    assert_eq!(out_ser, out_k2, "n={n_sites} b={budget} isa={isa:?}");
                    assert_eq!((b0a, b1a, b2a, ta), (b0b, b1b, b2b, tb));
                }
            }
        }
    }

    #[test]
    fn lp6_coker_512_lean_wide_gate_and_gap8_rejection() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;
        let n_sites = 520usize;
        let mut checks = Vec::new();
        for r in 0..160usize {
            let mut sup = Vec::with_capacity(10);
            for k in 0..10usize {
                sup.push((r * 3 + k * 29) % n_sites);
            }
            sup.sort_unstable();
            sup.dedup();
            checks.push(BitVec::from_support(n_sites, &sup).unwrap());
        }
        let prob = SectorProblem {
            label: "lp6_ck512_t".into(),
            sector: Sector::X,
            n: n_sites,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let nw = code.n_words;
        let mut state = SearchState::new(&code, 20);
        state.flip_add(&code, 0, false);
        let free = state.free_mask[..nw].to_vec();
        let (mut b0, mut b1, mut b2) = (vec![0u64; nw], vec![0u64; nw], vec![0u64; nw]);
        // Place 300 sites in P (256..=511): lean without lpck512 skips cols > 255 at gap=7;
        // lean with lpck512 runs wide at gap <= 7 and still rejects gap = 8!
        for q in 1..301usize {
            b2[q >> 6] |= 1u64 << (q & 63);
        }
        let mut t8 = 24i64; // budget=8 => gap=8 > 7 (rejected)
        assert_eq!(
            run_w29_cokernel_mitm_fast4(
                &code, &state, &free, &mut b0, &mut b1, &mut b2, &mut t8, 2, 8,
                true, true, true, true, false, true, true, false, false, true, true, true,
                IsaLevel::Scalar,
            ),
            W17CokerOutcome::Continue
        );
        // Verify fast4 with enable_w29_lp_coker_512=true matches across all supported ISA tiers at gap=7!
        let mut ref_res = None;
        for isa in tiers() {
            let (mut x0, mut x1, mut x2, mut tot) = (b0.clone(), b1.clone(), b2.clone(), 25i64);
            let out = run_w29_cokernel_mitm_fast4(
                &code, &state, &free, &mut x0, &mut x1, &mut x2, &mut tot, 2, 8,
                true, true, true, true, false, true, true, false, false, true, true, true, isa,
            );
            if let Some(prev) = ref_res {
                assert_eq!(out, prev, "isa={isa:?}");
            } else {
                ref_res = Some(out);
            }
        }
    }
}
