//! Wave 28 `W28-4` (`w28_r2b_replay`, `out_w28_4 §A1-A2`, `#563` #3, Astra Max `#79`):
//! Exact Eq.(1) Transferable Dual Certificate Replay (`probe_split` parent closure + monotonic
//! `u64`-POPCNT sibling skip) and 32-entry L1-resident per-frontier-task certificate ring,
//! supporting `denom = 1` (packing), `denom = 2` (frac2 / even_d2), and `denom = 4` (S12-D4).
//!
//! Soundness invariants (`#563` #3 & `#79 §2`):
//! - Cuts are stored as up to 4 explicit original check row IDs (`W28CutRef([u16; 4])`).
//! - Column loads `L_q` are computed over ALL `0..code.n` (including currently blocked & selected sites!).
//! - Every emitted certificate self-verifies Eq.(1) before insertion.
//! - The 32-entry ring is strictly per-frontier-task (`None` when `w28_r2b_replay == false`, cleared on
//!   task entry and whenever `frame.wt < wdeg_min_depth` => exact `nodes(T) == nodes(1)`!).

use crate::csr::CsrCode;
use crate::state::SearchState;
use core::mem::MaybeUninit;

pub const W28_MAX_CUTS: usize = 128;
pub const W28_LEGACY_MAX_CUTS: usize = 64;
pub const W28_MAX_OV: usize = 32;
pub const W28_RING_CAP: usize = 16;
const SITE_LIMIT: usize = 5632;
const FULL_WORDS: usize = SITE_LIMIT / 64;
const DENSE_MAX_W: usize = 48;
const END: u16 = u16::MAX;
const OV: usize = if W28_MAX_OV < 40 { W28_MAX_OV } else { 40 };
const MAX_REFS: usize = 4 * W28_MAX_CUTS;

macro_rules! replay_call {
    ($state:expr, $f:ident($($arg:expr),* $(,)?)) => {{
        #[cfg(target_arch = "x86_64")]
        {
            use crate::simd::IsaLevel;

            match ($state).isa_level {
                IsaLevel::Scalar => unsafe { replay_scalar::$f($($arg),*) },
                IsaLevel::Popcnt => unsafe { replay_popcnt::$f($($arg),*) },
                IsaLevel::PopcntBmi2 => unsafe { replay_bmi::$f($($arg),*) },
                IsaLevel::Avx2 => unsafe { replay_avx2::$f($($arg),*) },
                IsaLevel::Avx512Vpopcntdq => unsafe { replay_avx512::$f($($arg),*) },
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            unsafe { replay_scalar::$f($($arg),*) }
        }
    }};
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W28CutRef(pub [u16; 4]);

impl W28CutRef {
    pub const EMPTY: Self = Self([END; 4]);

    #[inline(always)]
    pub fn one(row: usize) -> Self {
        Self([row as u16, END, END, END])
    }

    #[inline(always)]
    fn ids(&self) -> impl Iterator<Item = u16> + '_ {
        self.0.iter().copied().take_while(|&r| r != END)
    }

    #[inline(always)]
    fn odd(&self, state: &SearchState) -> bool {
        let r0 = self.0[0];
        if r0 == END {
            return false;
        }
        let mut p = state.unsatisfied(r0 as usize);
        let r1 = self.0[1];
        if r1 == END {
            return p;
        }
        p ^= state.unsatisfied(r1 as usize);
        let r2 = self.0[2];
        if r2 == END {
            return p;
        }
        p ^= state.unsatisfied(r2 as usize);
        let r3 = self.0[3];
        if r3 != END {
            p ^= state.unsatisfied(r3 as usize);
        }
        p
    }
}

impl Default for W28CutRef {
    fn default() -> Self {
        Self::EMPTY
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W28DualCert {
    pub cuts: [W28CutRef; W28_MAX_CUTS],
    pub ov_site: [u16; OV],
    pub ov_val: [u8; OV],
    pub denom: u8,
    pub num_cuts: u8,
    pub num_ov: u8,
}

impl Default for W28DualCert {
    fn default() -> Self {
        Self {
            cuts: [W28CutRef::EMPTY; W28_MAX_CUTS],
            ov_site: [0u16; OV],
            ov_val: [0u8; OV],
            denom: 2,
            num_cuts: 0,
            num_ov: 0,
        }
    }
}

const _: () = {
    assert!(W28_MAX_CUTS == 128 && W28_RING_CAP == 16);
    assert!(core::mem::size_of::<W28DualCert>() <= 1152);
    assert!(core::mem::size_of::<W28CertRing>() <= 19 * 1024);
};

impl W28DualCert {
    /// Effective weight cap accounting for exact even-weight parity when `code.parity.even`.
    #[inline(always)]
    pub fn eff_cap(code: &CsrCode, wt: usize, budget: usize) -> usize {
        if code.parity.even && ((wt ^ budget) & 1) != 0 {
            budget.saturating_sub(1)
        } else {
            budget
        }
    }

    #[inline(always)]
    fn odd_mask(&self, state: &SearchState) -> [u64; 2] {
        let mut result = [0; 2];
        let cuts = &self.cuts[..self.num_cuts as usize];
        for (dst, word_cuts) in result.iter_mut().zip(cuts.chunks(64)) {
            let mut word = 0;
            for (bit, cut) in word_cuts.iter().enumerate() {
                word |= u64::from(cut.odd(state)) << bit;
            }
            *dst = word;
        }
        result
    }

    /// Evaluate Eq.(1) on ANY state `(state.syndrome, state.free_mask)` with cap `cap`:
    /// returns `true` iff `T(s) > D * cap + sum_{q in F} (L_q - D)_+` (EXACT SOUND EXCLUSION!).
    #[inline]
    pub fn proves_excluded(&self, state: &SearchState, cap: usize) -> bool {
        replay_call!(state, proves(self, state, cap))
    }
}

#[derive(Clone, Debug)]
struct W28ReplayScratch {
    load: [u8; SITE_LIMIT],
    touched: [u16; SITE_LIMIT],
    full_mask: [u64; FULL_WORDS],
}

impl Default for W28ReplayScratch {
    fn default() -> Self {
        Self {
            load: [0u8; SITE_LIMIT],
            touched: [0u16; SITE_LIMIT],
            full_mask: [0u64; FULL_WORDS],
        }
    }
}

#[derive(Clone, Debug)]
pub struct W28CertRing {
    pub certs: [W28DualCert; W28_RING_CAP],
    pub head: u8,
    pub len: u8,
    pub has_fresh: bool,
    pub fresh_idx: u8,
    /// `#676`: Heap-boxed touched-cleared load scratch (eliminates 2× `5.6 KiB` stack memsets
    /// per prune while keeping `size_of::<W28CertRing>() <= 21 * 1024` L1-resident!).
    scratch: Box<W28ReplayScratch>,
}

impl Default for W28CertRing {
    fn default() -> Self {
        Self {
            certs: [W28DualCert::default(); W28_RING_CAP],
            head: 0,
            len: 0,
            has_fresh: false,
            fresh_idx: 0,
            scratch: Box::new(W28ReplayScratch::default()),
        }
    }
}

impl W28CertRing {
    #[inline(always)]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.has_fresh = false;
        self.fresh_idx = 0;
    }

    #[inline(always)]
    pub fn push(&mut self, cert: W28DualCert) {
        let idx = self.head as usize;
        self.certs[idx] = cert;
        self.fresh_idx = self.head;
        self.has_fresh = true;
        self.head = ((idx + 1) % W28_RING_CAP) as u8;
        if (self.len as usize) < W28_RING_CAP {
            self.len += 1;
        }
    }
}

/// Visit each column of the symmetric difference of up to 4 sorted CSR rows exactly once, in order.
fn visit_support(
    code: &CsrCode,
    cut: W28CutRef,
    mut visit: impl FnMut(usize) -> bool,
) -> bool {
    if cut.0[1] == END {
        if code.has_u16_hr {
            return code.hr_u16(cut.0[0] as usize).iter().all(|&q| visit(q as usize));
        }
        return code.hr(cut.0[0] as usize).iter().all(|&q| visit(q as usize));
    }
    let mut rows: [&[u32]; 4] = [&[]; 4];
    let mut k = 0usize;
    for r in cut.ids() {
        rows[k] = code.hr(r as usize);
        k += 1;
    }
    loop {
        let mut q = u32::MAX;
        for row in &rows[..k] {
            if let Some(&head) = row.first() {
                q = q.min(head);
            }
        }
        if q == u32::MAX {
            return true;
        }
        let mut odd = false;
        for row in &mut rows[..k] {
            if row.first() == Some(&q) {
                *row = &row[1..];
                odd = !odd;
            }
        }
        if odd && !visit(q as usize) {
            return false;
        }
    }
}

/// Build a self-verified Eq.(1) `W28DualCert` from a list of `W28CutRef` cuts (`denom` in `{1, 2, 4}`).
/// Computes exact column loads `L_q` over ALL `0..code.n` (including blocked & selected sites!).
#[cfg(test)]
fn finalize_cert(
    code: &CsrCode,
    state: &SearchState,
    denom: u8,
    cuts: &[W28CutRef],
    cap: usize,
) -> Option<W28DualCert> {
    let mut loads = [0u8; SITE_LIMIT];
    let mut touched = [0u16; SITE_LIMIT];
    finalize_cert_with_buf(code, state, denom, cuts, cap, &mut loads, &mut touched)
}

#[inline(always)]
fn can_use_dense(code: &CsrCode) -> bool {
    let nw = code.n_words;
    nw > 0 && code.dense_w > 0 && nw <= DENSE_MAX_W && nw <= code.dense_w
}

type WordBuf = [MaybeUninit<u64>; DENSE_MAX_W];

#[inline(always)]
fn init_words(
    buf: &mut WordBuf,
    nw: usize,
    mut value: impl FnMut(usize) -> u64,
) -> &mut [u64] {
    let words = &mut buf[..nw];
    for (i, word) in words.iter_mut().enumerate() {
        word.write(value(i));
    }
    // MaybeUninit<u64> has the size and alignment of u64. The entire
    // returned prefix was initialized above and is exclusively borrowed.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u64>(), nw) }
}

#[inline(always)]
fn vc_ids(code: &CsrCode, site: usize) -> impl Iterator<Item = u32> + '_ {
    let (entries, shift) = if code.single_word_checks {
        (code.vc_packed(site), 6)
    } else {
        (code.vc(site), 0)
    };
    entries.iter().map(move |&entry| entry >> shift)
}

#[inline(always)]
fn add_word<const D: u8>(sites: u64, lo: &mut u64, hi: &mut u64, full: &mut u64) -> u64 {
    let old_full = *full;
    let excess = sites & old_full;
    let inc = sites & !old_full;

    match D {
        1 => *full |= inc,
        2 => {
            *full |= *lo & inc;
            *lo ^= inc;
        }
        4 => {
            let carry = *lo & inc;
            *full |= *hi & carry;
            *hi ^= carry;
            *lo ^= inc;
        }
        _ => unreachable!(),
    }
    excess
}

#[inline(always)]
fn add_free_cut<const D: u8>(
    cut: &[u64],
    free: &[u64],
    lo: &mut [u64],
    hi: &mut [u64],
    full: &mut [u64],
) {
    for w in 0..full.len() {
        add_word::<D>(cut[w] & free[w], &mut lo[w], &mut hi[w], &mut full[w]);
    }
}

#[inline(always)]
fn dense_cut_words<'a>(
    code: &'a CsrCode,
    cut: W28CutRef,
    nw: usize,
    buf: &'a mut WordBuf,
) -> &'a [u64] {
    let first = &code.dense_row(cut.0[0] as usize)[..nw];
    if cut.0[1] == END {
        return first;
    }

    let out = init_words(buf, nw, |w| first[w]);
    for r in cut.ids().skip(1) {
        let row = &code.dense_row(r as usize)[..nw];
        for (value, &other) in out.iter_mut().zip(row) {
            *value ^= other;
        }
    }
    out
}

/// Record total load for overloaded sites across ALL `0..code.n` (never masked by `free_mask`).
#[inline(always)]
fn dense_overloads<const D: u8>(
    code: &CsrCode,
    cuts: &[W28CutRef],
    loads: &mut [u8; SITE_LIMIT],
    touched: &mut [u16; SITE_LIMIT],
) -> usize {
    let nw = code.n_words;
    let mut lo_buf = [MaybeUninit::uninit(); DENSE_MAX_W];
    let mut hi_buf = [MaybeUninit::uninit(); DENSE_MAX_W];
    let mut full_buf = [MaybeUninit::uninit(); DENSE_MAX_W];
    let mut cut_buf = [MaybeUninit::uninit(); DENSE_MAX_W];
    let lo = init_words(&mut lo_buf, nw, |_| 0);
    let hi = init_words(&mut hi_buf, nw, |_| 0);
    let full = init_words(&mut full_buf, nw, |_| 0);

    let tail_bits = code.n & 63;
    let tail = if tail_bits == 0 {
        u64::MAX
    } else {
        (1u64 << tail_bits) - 1
    };

    let mut n = 0;
    for &cut in cuts {
        let mask = dense_cut_words(code, cut, nw, &mut cut_buf);
        for w in 0..nw {
            let sites = if w + 1 == nw { mask[w] & tail } else { mask[w] };
            let mut excess = add_word::<D>(sites, &mut lo[w], &mut hi[w], &mut full[w]);
            while excess != 0 {
                let q = (w << 6) + excess.trailing_zeros() as usize;
                excess &= excess - 1;
                if loads[q] == 0 {
                    touched[n] = q as u16;
                    n += 1;
                    loads[q] = D;
                }
                loads[q] += 1;
            }
        }
    }
    n
}

#[inline(always)]
fn first_full_xor(cur: &[u64], row: &[u64], full: &[u64], nw: usize) -> Option<usize> {
    let hit = |w: usize| (cur[w] ^ row[w]) & full[w];
    let mut w = 0;
    while w + 4 <= nw {
        let h = [hit(w), hit(w + 1), hit(w + 2), hit(w + 3)];
        if h[0] | h[1] | h[2] | h[3] != 0 {
            for (i, &bits) in h.iter().enumerate() {
                if bits != 0 {
                    return Some(((w + i) << 6) + bits.trailing_zeros() as usize);
                }
            }
        }
        w += 4;
    }
    while w < nw {
        let bits = hit(w);
        if bits != 0 {
            return Some((w << 6) + bits.trailing_zeros() as usize);
        }
        w += 1;
    }
    None
}

#[inline(always)]
fn intersects_full(row: &[u64], full: &[u64]) -> bool {
    let mut w = 0;
    while w + 4 <= full.len() {
        let any = (row[w] & full[w])
            | (row[w + 1] & full[w + 1])
            | (row[w + 2] & full[w + 2])
            | (row[w + 3] & full[w + 3]);
        if any != 0 {
            return true;
        }
        w += 4;
    }
    (w..full.len()).any(|i| (row[i] & full[i]) != 0)
}

#[inline(always)]
fn full_mask_has(full_mask: &[u64], q: usize) -> bool {
    ((full_mask[q >> 6] >> (q & 63)) & 1) != 0
}

fn first_full(code: &CsrCode, full_mask: &[u64], cut: W28CutRef) -> Option<usize> {
    let mut hit = None;
    visit_support(code, cut, |q| {
        if full_mask_has(full_mask, q) {
            hit = Some(q);
            false
        } else {
            true
        }
    });
    hit
}

#[allow(clippy::too_many_arguments)]
fn extend_cut(
    code: &CsrCode,
    state: &SearchState,
    full_mask: &[u64],
    d: u8,
    cut: W28CutRef,
    used: usize,
    full_site: usize,
    trials: &mut usize,
) -> Option<W28CutRef> {
    let last = used + 1 == d as usize;
    for r in vc_ids(code, full_site) {
        if *trials == 0 {
            break;
        }
        *trials -= 1;
        let r = r as u16;
        if cut.0[..used].contains(&r) {
            continue;
        }
        let mut next = cut;
        next.0[used] = r;
        let odd = next.odd(state);
        if last && !odd {
            continue;
        }
        match first_full(code, full_mask, next) {
            None if odd => return Some(next),
            Some(q) if !last => {
                if let Some(c) = extend_cut(code, state, full_mask, d, next, used + 1, q, trials) {
                    return Some(c);
                }
            }
            _ => {}
        }
    }
    None
}

struct RowMasks {
    head: [u16; 256],
    links: [MaybeUninit<(u16, u16)>; MAX_REFS],
    bits: [MaybeUninit<[u64; 2]>; MAX_REFS],
    len: usize,
}

impl RowMasks {
    #[inline(always)]
    fn bucket(row: u16) -> usize {
        (u32::from(row).wrapping_mul(0x9e37_79b9) >> 24) as usize
    }

    #[inline(always)]
    fn find(&self, row: u16, bucket: usize) -> Option<usize> {
        let mut slot = self.head[bucket];
        while slot != END {
            let i = slot as usize;
            // Every link is published only after both records are initialized.
            let (key, next) = unsafe { *self.links[i].assume_init_ref() };
            if key == row {
                return Some(i);
            }
            slot = next;
        }
        None
    }

    #[inline(always)]
    fn new(cert: &W28DualCert) -> Self {
        let mut out = Self {
            head: [END; 256],
            links: [MaybeUninit::uninit(); MAX_REFS],
            bits: [MaybeUninit::uninit(); MAX_REFS],
            len: 0,
        };
        for (j, cut) in cert.cuts[..cert.num_cuts as usize].iter().enumerate() {
            for row in cut.ids() {
                let bucket = Self::bucket(row);
                let i = match out.find(row, bucket) {
                    Some(i) => i,
                    None => {
                        let i = out.len;
                        out.links[i].write((row, out.head[bucket]));
                        out.bits[i].write([0, 0]);
                        out.head[bucket] = i as u16;
                        out.len += 1;
                        i
                    }
                };
                let mask = unsafe { out.bits[i].assume_init_mut() };
                mask[j >> 6] ^= 1u64 << (j & 63);
            }
        }
        out
    }

    #[inline(always)]
    fn at(&self, row: u32) -> [u64; 2] {
        let row = row as u16;
        match self.find(row, Self::bucket(row)) {
            Some(i) => unsafe { *self.bits[i].assume_init_ref() },
            None => [0, 0],
        }
    }
}

macro_rules! replay_module {
    ($module:ident $(, $features:literal)?) => {
        #[allow(unused_unsafe)]
        mod $module {
            use super::*;

            $(#[target_feature(enable = $features)])?
            pub(super) unsafe fn proves(cert: &W28DualCert, state: &SearchState, cap: usize) -> bool {
                let rhs = cap.saturating_mul(cert.denom as usize);
                if (cert.num_cuts as usize) <= rhs {
                    return false;
                }
                let [a, b] = cert.odd_mask(state);
                let t = (a.count_ones() + b.count_ones()) as usize;
                if t <= rhs {
                    return false;
                }
                let mut margin = t - rhs;
                for i in 0..(cert.num_ov as usize) {
                    if !state.is_forbidden(cert.ov_site[i] as usize) {
                        let excess = cert.ov_val[i] as usize;
                        if excess >= margin {
                            return false;
                        }
                        margin -= excess;
                    }
                }
                true
            }

            $(#[target_feature(enable = $features)])?
            pub(super) unsafe fn finish(
                code: &CsrCode,
                state: &SearchState,
                denom: u8,
                cuts: &[W28CutRef],
                cap: usize,
                loads: &mut [u8; SITE_LIMIT],
                touched: &mut [u16; SITE_LIMIT],
            ) -> Option<W28DualCert> {
                if !matches!(denom, 1 | 2 | 4)
                    || code.n > SITE_LIMIT
                    || code.m > END as usize
                    || cuts.len() > W28_MAX_CUTS
                    || cuts.len() <= cap.saturating_mul(denom as usize)
                    || cuts
                        .iter()
                        .any(|c| c.0[0] == END || c.ids().any(|r| r as usize >= code.m))
                {
                    return None;
                }

                let t_len = if can_use_dense(code) {
                    match denom {
                        1 => dense_overloads::<1>(code, cuts, loads, touched),
                        2 => dense_overloads::<2>(code, cuts, loads, touched),
                        4 => dense_overloads::<4>(code, cuts, loads, touched),
                        _ => unreachable!(),
                    }
                } else {
                    let mut n = 0;
                    for &cut in cuts {
                        visit_support(code, cut, |q| {
                            if loads[q] == 0 {
                                touched[n] = q as u16;
                                n += 1;
                            }
                            loads[q] += 1;
                            true
                        });
                    }
                    n
                };

                let mut pairs = [(0u16, 0u8); OV];
                let mut count = 0usize;
                for &q in &touched[..t_len] {
                    let load = core::mem::take(&mut loads[q as usize]);
                    if load > denom {
                        if count < OV {
                            pairs[count] = (q, load - denom);
                        }
                        count += 1;
                    }
                }
                if count > OV {
                    return None;
                }

                let mut cert = W28DualCert {
                    denom,
                    num_cuts: cuts.len() as u8,
                    num_ov: count as u8,
                    ..W28DualCert::default()
                };
                cert.cuts[..cuts.len()].copy_from_slice(cuts);
                pairs[..count].sort_unstable_by_key(|&(q, _)| q);
                for (i, &(q, excess)) in pairs[..count].iter().enumerate() {
                    cert.ov_site[i] = q;
                    cert.ov_val[i] = excess;
                }
                unsafe { proves(&cert, state, cap) }.then_some(cert)
            }

            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $features)])?
            unsafe fn extend_cut_dense(
                code: &CsrCode,
                state: &SearchState,
                full: &[u64],
                nw: usize,
                d: u8,
                cut: W28CutRef,
                cur: &[u64],
                cur_odd: bool,
                used: usize,
                full_site: usize,
                trials: &mut usize,
                out: &mut [u64],
            ) -> Option<W28CutRef> {
                let last = used + 1 == d as usize;
                for r in vc_ids(code, full_site) {
                    if *trials == 0 {
                        break;
                    }
                    *trials -= 1;
                    let id = r as u16;
                    if cut.0[..used].contains(&id) {
                        continue;
                    }
                    let mut next = cut;
                    next.0[used] = id;
                    let odd = cur_odd ^ state.unsatisfied(r as usize);
                    if last && !odd {
                        continue;
                    }

                    let row = &code.dense_row(r as usize)[..nw];
                    match first_full_xor(cur, row, full, nw) {
                        None if odd => {
                            for w in 0..nw {
                                out[w] = cur[w] ^ row[w];
                            }
                            return Some(next);
                        }
                        Some(q) if !last => {
                            let mut buf = [MaybeUninit::uninit(); DENSE_MAX_W];
                            let mask = init_words(&mut buf, nw, |w| cur[w] ^ row[w]);
                            if let Some(found) = unsafe {
                                extend_cut_dense(
                                    code,
                                    state,
                                    full,
                                    nw,
                                    d,
                                    next,
                                    mask,
                                    odd,
                                    used + 1,
                                    q,
                                    trials,
                                    out,
                                )
                            } {
                                return Some(found);
                            }
                        }
                        _ => {}
                    }
                }
                None
            }

            #[cold]
            #[inline(never)]
            $(#[target_feature(enable = $features)])?
            pub(super) unsafe fn emit(
                code: &CsrCode,
                state: &mut SearchState,
                wt: usize,
                budget: usize,
                d: u8,
                allow_128: bool,
            ) {
                if code.n > SITE_LIMIT || code.m > END as usize {
                    return;
                }
                // `#677`: Zero-node-drift dead-tree guard — if no active ancestor at `wt >= wdeg_min_depth`
                // has any remaining siblings, any emitted cert would be wiped by `r.clear()` or task exit
                // before anything could read it!
                let min_wt = state.wdeg_min_depth as usize;
                if !state
                    .frames
                    .iter()
                    .any(|f| (f.wt as usize) >= min_wt && f.next_opt < f.opt_end)
                {
                    return;
                }
                let cap = W28DualCert::eff_cap(code, wt, budget);
                let target = cap.saturating_mul(d as usize);
                let max_cuts = if allow_128 {
                    W28_MAX_CUTS
                } else {
                    W28_LEGACY_MAX_CUTS
                };
                if target >= max_cuts {
                    return;
                }

                let mut ring = state
                    .w28_replay
                    .take()
                    .unwrap_or_else(|| Box::new(W28CertRing::default()));
                let nw = code.n_words;
                let use_dense = can_use_dense(code);
                let mut t_len = 0usize;
                let mut cuts = [W28CutRef::EMPTY; W28_MAX_CUTS];
                let mut n = 0usize;
                let plain_passes = d as usize;
                let last_pass = if d == 1 { 0 } else { plain_passes };
                let mut seeds = if d == 2 { 48usize } else { 64usize };
                let mut trials = if d == 4 { 256usize } else { usize::MAX };
                let mut pass = 0usize;

                let dense_n = if use_dense { nw } else { 0 };
                let mut lo_buf = [MaybeUninit::uninit(); DENSE_MAX_W];
                let mut hi_buf = [MaybeUninit::uninit(); DENSE_MAX_W];
                let mut full_buf = [MaybeUninit::uninit(); DENSE_MAX_W];
                let mut cut_buf = [MaybeUninit::uninit(); DENSE_MAX_W];
                let lo = init_words(&mut lo_buf, dense_n, |_| 0);
                let hi = init_words(&mut hi_buf, dense_n, |_| 0);
                let full = init_words(&mut full_buf, dense_n, |_| 0);
                let cut_mask = init_words(&mut cut_buf, dense_n, |_| 0);

                'build: while pass <= last_pass {
                    let repair = pass == plain_passes;
                    let before = n;
                    for deg in state.minavail..=code.max_row {
                        let mut k = state.head[deg];
                        while k >= 0 {
                            let index = k as usize;
                            let row = state.ids[index] as usize;
                            k = state.next[index];
                            let one = W28CutRef::one(row);
                            let cut = if use_dense {
                                let rb = &code.dense_row(row)[..nw];
                                if repair {
                                    if seeds == 0 || trials == 0 {
                                        break 'build;
                                    }
                                    seeds -= 1;
                                    let mut first_q: Option<usize> = None;
                                    let mut full_cnt = 0u32;
                                    for w in 0..nw {
                                        let hit = rb[w] & full[w];
                                        if hit != 0 {
                                            if first_q.is_none() {
                                                first_q = Some(
                                                    (w << 6) + hit.trailing_zeros() as usize,
                                                );
                                                if d != 2 {
                                                    break;
                                                }
                                            }
                                            full_cnt += hit.count_ones();
                                            if full_cnt >= 5 {
                                                break;
                                            }
                                        }
                                    }
                                    let Some(q) = first_q else { continue };
                                    if d == 2 && full_cnt >= 5 {
                                        continue;
                                    }
                                    let Some(c) = (unsafe {
                                        extend_cut_dense(
                                            code,
                                            state,
                                            full,
                                            nw,
                                            d,
                                            one,
                                            rb,
                                            state.unsatisfied(row),
                                            1,
                                            q,
                                            &mut trials,
                                            cut_mask,
                                        )
                                    }) else {
                                        continue;
                                    };
                                    c
                                } else {
                                    if intersects_full(rb, full) {
                                        continue;
                                    }
                                    cut_mask[..nw].copy_from_slice(rb);
                                    one
                                }
                            } else if repair {
                                if seeds == 0 || trials == 0 {
                                    break 'build;
                                }
                                seeds -= 1;
                                let mut full_iter = code
                                    .hr(row)
                                    .iter()
                                    .map(|&q| q as usize)
                                    .filter(|&q| full_mask_has(&ring.scratch.full_mask, q));
                                let Some(q) = full_iter.next() else { continue };
                                if d == 2 && full_iter.take(4).count() == 4 {
                                    continue;
                                }
                                let Some(c) = extend_cut(
                                    code,
                                    state,
                                    &ring.scratch.full_mask,
                                    d,
                                    one,
                                    1,
                                    q,
                                    &mut trials,
                                ) else {
                                    continue;
                                };
                                c
                            } else {
                                if first_full(code, &ring.scratch.full_mask, one).is_some() {
                                    continue;
                                }
                                one
                            };

                            if use_dense {
                                match d {
                                    1 => add_free_cut::<1>(
                                        cut_mask,
                                        &state.free_mask,
                                        lo,
                                        hi,
                                        full,
                                    ),
                                    2 => add_free_cut::<2>(
                                        cut_mask,
                                        &state.free_mask,
                                        lo,
                                        hi,
                                        full,
                                    ),
                                    4 => add_free_cut::<4>(
                                        cut_mask,
                                        &state.free_mask,
                                        lo,
                                        hi,
                                        full,
                                    ),
                                    _ => unreachable!(),
                                }
                            } else {
                                visit_support(code, cut, |q| {
                                    if !state.is_forbidden(q) {
                                        let ld = &mut ring.scratch.load[q];
                                        if *ld == 0 {
                                            ring.scratch.touched[t_len] = q as u16;
                                            t_len += 1;
                                        }
                                        *ld += 1;
                                        if *ld == d {
                                            ring.scratch.full_mask[q >> 6] |= 1u64 << (q & 63);
                                        }
                                    }
                                    true
                                });
                            }
                            cuts[n] = cut;
                            n += 1;
                            if n > target {
                                break 'build;
                            }
                        }
                    }
                    if !repair && n == before {
                        pass = plain_passes;
                    } else {
                        pass += 1;
                    }
                }

                if !use_dense {
                    for &q_u16 in &ring.scratch.touched[..t_len] {
                        ring.scratch.load[q_u16 as usize] = 0;
                    }
                    ring.scratch.full_mask[..nw].fill(0);
                }

                if n > target {
                    let r = &mut *ring;
                    let sc = &mut *r.scratch;
                    if let Some(cert) = unsafe {
                        finish(
                            code,
                            state,
                            d,
                            &cuts[..n],
                            cap,
                            &mut sc.load,
                            &mut sc.touched,
                        )
                    } {
                        r.push(cert);
                    }
                }
                state.w28_replay = Some(ring);
            }

            #[inline]
            $(#[target_feature(enable = $features)])?
            pub(super) unsafe fn ring_probe(
                code: &CsrCode,
                state: &SearchState,
                wt: usize,
                budget: usize,
            ) -> bool {
                let Some(ref ring) = state.w28_replay else {
                    return false;
                };
                let len = ring.len as usize;
                if len == 0 {
                    return false;
                }
                let cap = W28DualCert::eff_cap(code, wt, budget);
                let check_n = len.min(W28_RING_CAP);
                let mut idx = ring.head as usize;
                for _ in 0..check_n {
                    idx = if idx == 0 { W28_RING_CAP - 1 } else { idx - 1 };
                    if unsafe { proves(&ring.certs[idx], state, cap) } {
                        return true;
                    }
                }
                false
            }

            #[inline(never)]
            $(#[target_feature(enable = $features)])?
            pub(super) unsafe fn split_probe(
                code: &CsrCode,
                state: &mut SearchState,
                parent_wt: usize,
                parent_budget: usize,
                opt_slice_start: usize,
                opt_slice_end: usize,
            ) -> bool {
                let idx = {
                    let Some(ring) = state.w28_replay.as_mut() else {
                        return false;
                    };
                    if !ring.has_fresh {
                        return false;
                    }
                    ring.has_fresh = false;
                    ring.fresh_idx as usize
                };
                let cert = state.w28_replay.as_ref().unwrap().certs[idx];
                let nc = cert.num_cuts as usize;
                let d = cert.denom as usize;
                let cap = W28DualCert::eff_cap(code, parent_wt, parent_budget);
                let child_rhs = cap.saturating_sub(1).saturating_mul(d);
                if nc == 0 || (cap != 0 && nc <= child_rhs) {
                    return false;
                }

                let base = cert.odd_mask(state);
                let nov = cert.num_ov as usize;
                let mut active = 0u64;
                let mut pen = 0usize;
                for i in 0..nov {
                    if !state.is_forbidden(cert.ov_site[i] as usize) {
                        active |= 1u64 << i;
                        pen += cert.ov_val[i] as usize;
                    }
                }

                if ((base[0].count_ones() + base[1].count_ones()) as usize)
                    > cap.saturating_mul(d).saturating_add(pen)
                {
                    state.w28_replay.as_mut().unwrap().has_fresh = true;
                    return true;
                }

                let opts = &mut state.option_arena[opt_slice_start..opt_slice_end];
                if cap == 0 {
                    for opt in opts {
                        opt.impossible = true;
                    }
                    return false;
                }
                if opts.iter().all(|opt| opt.impossible) {
                    return false;
                }

                let rows = RowMasks::new(&cert);
                for opt in opts {
                    let q = opt.site as usize;
                    if active != 0 {
                        if let Ok(i) = cert.ov_site[..nov].binary_search(&(q as u16)) {
                            let bit = 1u64 << i;
                            if active & bit != 0 {
                                active ^= bit;
                                pen -= cert.ov_val[i] as usize;
                            }
                        }
                    }
                    if opt.impossible || nc <= child_rhs + pen {
                        continue;
                    }
                    let mut f0 = 0u64;
                    let mut f1 = 0u64;
                    for r in vc_ids(code, q) {
                        let [b0, b1] = rows.at(r);
                        f0 ^= b0;
                        f1 ^= b1;
                    }
                    if (((base[0] ^ f0).count_ones() + (base[1] ^ f1).count_ones()) as usize)
                        > child_rhs + pen
                    {
                        opt.impossible = true;
                    }
                }
                false
            }
        }
    };
}

replay_module!(replay_scalar);
#[cfg(target_arch = "x86_64")]
replay_module!(replay_popcnt, "popcnt");
#[cfg(target_arch = "x86_64")]
replay_module!(replay_bmi, "popcnt,bmi1,bmi2");
#[cfg(target_arch = "x86_64")]
replay_module!(replay_avx2, "avx2,bmi1,bmi2,popcnt");
#[cfg(target_arch = "x86_64")]
replay_module!(
    replay_avx512,
    "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt"
);

#[cfg(test)]
fn finalize_cert_with_buf(
    code: &CsrCode,
    state: &SearchState,
    denom: u8,
    cuts: &[W28CutRef],
    cap: usize,
    loads: &mut [u8; SITE_LIMIT],
    touched: &mut [u16; SITE_LIMIT],
) -> Option<W28DualCert> {
    replay_call!(state, finish(code, state, denom, cuts, cap, loads, touched))
}

#[cold]
#[inline(never)]
fn emit_with_d(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    d: u8,
    allow_128: bool,
) {
    replay_call!(state, emit(code, state, wt, budget, d, allow_128))
}

/// Cold emitter on `packing` (`denom = 1`) or `frac2`/`even_bound_d2` (`denom = 2`) prune.
#[cold]
#[inline(never)]
pub fn emit_cert_on_dual_prune(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    count: usize,
    from_packing: bool,
    allow_128: bool,
) {
    if count != 0 {
        emit_with_d(
            code,
            state,
            wt,
            budget,
            if from_packing { 1 } else { 2 },
            allow_128,
        );
    }
}

/// Cold emitter on `S12-D4` / `S18-Cut` (`denom = 4`, `cap < 16` or `< 32` under `+r128`) prune.
#[cold]
#[inline(never)]
pub fn emit_cert_on_s12_d4_prune(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_128: bool,
) {
    if state.unsat_count != 0 {
        emit_with_d(code, state, wt, budget, 4, allow_128);
    }
}

/// Probe up to the 16 most recent certificates in the per-frontier-task L1 ring (`A2`).
#[inline]
pub fn probe_ring(code: &CsrCode, state: &SearchState, wt: usize, budget: usize) -> bool {
    replay_call!(state, ring_probe(code, state, wt, budget))
}

/// Exact Eq.(1) `[u64; 2]`-POPCNT `probe_split` on the parent state after a child unwinds (`A1`, `#79 §3`).
#[inline(never)]
pub fn probe_split_fresh(
    code: &CsrCode,
    state: &mut SearchState,
    parent_wt: usize,
    parent_budget: usize,
    opt_slice_start: usize,
    opt_slice_end: usize,
) -> bool {
    replay_call!(
        state,
        split_probe(
            code,
            state,
            parent_wt,
            parent_budget,
            opt_slice_start,
            opt_slice_end
        )
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::BranchOption;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_prob(n: usize, checks: Vec<BitVec>) -> SectorProblem {
        SectorProblem {
            label: "w28_replay_test".into(),
            sector: Sector::X,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        }
    }

    #[test]
    fn eq1_counts_overload_over_all_sites_including_blocked_and_selected() {
        let n = 4;
        let checks = vec![
            BitVec::from_support(n, &[0, 1]).unwrap(),
            BitVec::from_support(n, &[0, 2]).unwrap(),
            BitVec::from_support(n, &[0, 3]).unwrap(),
        ];
        let prob = mk_prob(n, checks);
        let code = CsrCode::from_sector_problem(&prob).expect("csr");
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);

        let cuts = [W28CutRef::one(0), W28CutRef::one(1), W28CutRef::one(2)];
        let cert = finalize_cert(&code, &st, 1, &cuts, 2).expect("self-verified cert");
        assert_eq!(cert.num_ov, 1);
        assert_eq!(cert.ov_site[0], 0);
        assert_eq!(cert.ov_val[0], 2);
        assert!(cert.proves_excluded(&st, 2));

        st.unblock_to(&code, 0);
        assert!(!cert.proves_excluded(&st, 2));
    }

    #[test]
    fn probe_split_marks_siblings_and_closes_parent_soundly() {
        let n = 9;
        let checks = vec![
            BitVec::from_support(n, &[0, 1]).unwrap(),
            BitVec::from_support(n, &[2, 3]).unwrap(),
            BitVec::from_support(n, &[4, 5]).unwrap(),
            BitVec::from_support(n, &[6, 7]).unwrap(),
        ];
        let prob = mk_prob(n, checks);
        let code = CsrCode::from_sector_problem(&prob).expect("csr");
        let mut st = SearchState::new(&code, 8);
        for &q in &[0usize, 2, 4, 6] {
            st.block_site(&code, q);
            st.flip_add(&code, q, false);
        }
        let cuts = [
            W28CutRef::one(0),
            W28CutRef::one(1),
            W28CutRef::one(2),
            W28CutRef::one(3),
        ];
        let cert = finalize_cert(&code, &st, 1, &cuts, 3).expect("cert");
        st.w28_replay
            .get_or_insert_with(|| Box::new(W28CertRing::default()))
            .push(cert);

        st.option_arena.push(BranchOption {
            site: 8,
            score: 0,
            impossible: false,
        });
        assert!(probe_split_fresh(&code, &mut st, 4, 3, 0, 1));

        st.option_arena.clear();
        st.option_arena.push(BranchOption {
            site: 8,
            score: 0,
            impossible: false,
        });
        st.option_arena.push(BranchOption {
            site: 1,
            score: 0,
            impossible: false,
        });
        assert!(!probe_split_fresh(&code, &mut st, 4, 4, 0, 2));
        assert!(st.option_arena[0].impossible);
        assert!(!st.option_arena[1].impossible);
    }

    #[test]
    fn dense_bitboard_emit_matches_sparse_reference_bit_for_bit() {
        use crate::state::DfsFrame;

        fn dummy_frame() -> DfsFrame {
            DfsFrame {
                opt_start: 0,
                opt_end: 2,
                next_opt: 1,
                child: -1,
                pre_blk_mark: 0,
                post_blk_mark: 0,
                push_blk_mark: 0,
                pre_sel_mark: 0,
                post_sel_mark: 0,
                wt: 1,
                budget: 8,
                a8_prev_m_off: 0,
                a8_prev_sel_len: 0,
                was_split: false,
            }
        }

        fn collect_unsat(code: &CsrCode, st: &mut SearchState) {
            st.head.fill(-1);
            st.minavail = code.max_row + 1;
            let mut u = 0usize;
            for r in 0..code.m {
                if st.unsatisfied(r) {
                    let deg = code
                        .hr(r)
                        .iter()
                        .filter(|&&q| !st.is_forbidden(q as usize))
                        .count();
                    st.ids[u] = r as u32;
                    st.next[u] = st.head[deg];
                    st.head[deg] = u as i32;
                    if deg < st.minavail {
                        st.minavail = deg;
                    }
                    u += 1;
                }
            }
            st.unsat_count = u;
        }

        fn first_full_ref(
            code: &CsrCode,
            state: &SearchState,
            load: &[u8],
            d: u8,
            cut: W28CutRef,
        ) -> Option<usize> {
            let mut hit = None;
            visit_support(code, cut, |q| {
                if !state.is_forbidden(q) && load[q] >= d {
                    hit = Some(q);
                    false
                } else {
                    true
                }
            });
            hit
        }

        fn extend_ref(
            code: &CsrCode,
            state: &SearchState,
            load: &[u8],
            d: u8,
            cut: W28CutRef,
            used: usize,
            full_site: usize,
            trials: &mut usize,
        ) -> Option<W28CutRef> {
            let last = used + 1 == d as usize;
            for &r in code.vc(full_site) {
                if *trials == 0 {
                    break;
                }
                *trials -= 1;
                let r = r as u16;
                if cut.0[..used].contains(&r) {
                    continue;
                }
                let mut next = cut;
                next.0[used] = r;
                let odd = next.odd(state);
                if last && !odd {
                    continue;
                }
                match first_full_ref(code, state, load, d, next) {
                    None if odd => return Some(next),
                    Some(q) if !last => {
                        if let Some(c) =
                            extend_ref(code, state, load, d, next, used + 1, q, trials)
                        {
                            return Some(c);
                        }
                    }
                    _ => {}
                }
            }
            None
        }

        fn emit_sparse_ref(
            code: &CsrCode,
            state: &SearchState,
            wt: usize,
            budget: usize,
            d: u8,
        ) -> Option<W28DualCert> {
            let cap = W28DualCert::eff_cap(code, wt, budget);
            let target = cap.saturating_mul(d as usize);
            if target >= W28_MAX_CUTS {
                return None;
            }
            let mut load = [0u8; SITE_LIMIT];
            let mut cuts = [W28CutRef::EMPTY; W28_MAX_CUTS];
            let mut n = 0usize;
            let plain_passes = d as usize;
            let last_pass = if d == 1 { 0 } else { plain_passes };
            let mut seeds = if d == 2 { 48usize } else { 64usize };
            let mut trials = if d == 4 { 256usize } else { usize::MAX };
            let mut pass = 0usize;
            'build: while pass <= last_pass {
                let repair = pass == plain_passes;
                let before = n;
                for deg in state.minavail..=code.max_row {
                    let mut k = state.head[deg];
                    while k >= 0 {
                        let index = k as usize;
                        let row = state.ids[index] as usize;
                        k = state.next[index];
                        let one = W28CutRef::one(row);
                        let cut = if repair {
                            if seeds == 0 || trials == 0 {
                                break 'build;
                            }
                            seeds -= 1;
                            let mut full = code
                                .hr(row)
                                .iter()
                                .map(|&q| q as usize)
                                .filter(|&q| !state.is_forbidden(q) && load[q] >= d);
                            let Some(q) = full.next() else { continue };
                            if d == 2 && full.take(4).count() == 4 {
                                continue;
                            }
                            let Some(c) =
                                extend_ref(code, state, &load, d, one, 1, q, &mut trials)
                            else {
                                continue;
                            };
                            c
                        } else {
                            if first_full_ref(code, state, &load, d, one).is_some() {
                                continue;
                            }
                            one
                        };
                        visit_support(code, cut, |q| {
                            if !state.is_forbidden(q) {
                                load[q] += 1;
                            }
                            true
                        });
                        cuts[n] = cut;
                        n += 1;
                        if n > target {
                            break 'build;
                        }
                    }
                }
                if !repair && n == before {
                    pass = plain_passes;
                } else {
                    pass += 1;
                }
            }
            if n <= target {
                return None;
            }
            let mut loads = [0u8; SITE_LIMIT];
            let mut touched = [0u16; SITE_LIMIT];
            let mut t_len = 0usize;
            for &cut in &cuts[..n] {
                visit_support(code, cut, |q| {
                    if loads[q] == 0 {
                        touched[t_len] = q as u16;
                        t_len += 1;
                    }
                    loads[q] += 1;
                    true
                });
            }
            let mut cert = W28DualCert {
                denom: d,
                num_cuts: n as u8,
                ..W28DualCert::default()
            };
            cert.cuts[..n].copy_from_slice(&cuts[..n]);
            let mut ov_pairs = [(0u16, 0u8); OV];
            let mut ov_len = 0usize;
            for &q_u16 in &touched[..t_len] {
                let l = loads[q_u16 as usize];
                if l > d {
                    if ov_len == OV {
                        return None;
                    }
                    ov_pairs[ov_len] = (q_u16, l - d);
                    ov_len += 1;
                }
            }
            ov_pairs[..ov_len].sort_unstable_by_key(|&(q, _)| q);
            for (i, &(q, v)) in ov_pairs[..ov_len].iter().enumerate() {
                cert.ov_site[i] = q;
                cert.ov_val[i] = v;
            }
            cert.num_ov = ov_len as u8;
            cert.proves_excluded(state, cap).then_some(cert)
        }

        let mut seed = 0x51a7_9f3c_d201_8841u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut matched_certs = 0usize;
        let mut saw_multi_cut = false;

        // Deterministic d=2 repair fixture: rows 0={0,1}, 1={0,2}, 2={0,3} odd (via flip site 5
        // in {0,1,5},{0,2,5},{0,3,5}) and row 3={0,4} even -> plain takes rows 0 & 1 (load[0]=2),
        // repair extends row 2 with row 3 -> multi-row cut [2, 3] = {3, 4, 5}!
        {
            let n = 6usize;
            let checks = vec![
                BitVec::from_support(n, &[0, 1, 5]).unwrap(),
                BitVec::from_support(n, &[0, 2, 5]).unwrap(),
                BitVec::from_support(n, &[0, 3, 5]).unwrap(),
                BitVec::from_support(n, &[0, 4]).unwrap(),
            ];
            let prob = mk_prob(n, checks);
            let code = CsrCode::from_sector_problem(&prob).expect("csr");
            let mut st = SearchState::new(&code, 8);
            st.wdeg_min_depth = 0;
            st.frames.push(dummy_frame());
            st.block_site(&code, 5);
            st.flip_add(&code, 5, false);
            collect_unsat(&code, &mut st);
            let expected = emit_sparse_ref(&code, &st, 1, 1, 2);
            emit_with_d(&code, &mut st, 1, 1, 2, false);
            let got = st
                .w28_replay
                .as_ref()
                .filter(|r| r.len > 0)
                .map(|r| r.certs[r.fresh_idx as usize]);
            let (g, e) = (got.expect("dense repair cert"), expected.expect("ref repair cert"));
            assert_eq!(g.denom, e.denom);
            assert_eq!(g.num_cuts, e.num_cuts);
            assert_eq!(&g.cuts[..g.num_cuts as usize], &e.cuts[..e.num_cuts as usize]);
            assert_eq!(g.num_ov, e.num_ov);
            assert_eq!(&g.ov_site[..g.num_ov as usize], &e.ov_site[..e.num_ov as usize]);
            assert_eq!(&g.ov_val[..g.num_ov as usize], &e.ov_val[..e.num_ov as usize]);
            assert!(g.cuts[..g.num_cuts as usize].iter().any(|c| c.0[1] != END));
            matched_certs += 1;
            saw_multi_cut = true;
        }

        for &(n, m) in &[(36usize, 44usize), (70, 72), (140, 96)] {
            let mut checks = Vec::with_capacity(m);
            for _ in 0..m {
                let mut sup = Vec::new();
                let w = 4 + (next_u64() as usize % 4);
                while sup.len() < w {
                    let q = next_u64() as usize % n;
                    if !sup.contains(&q) {
                        sup.push(q);
                    }
                }
                sup.sort_unstable();
                checks.push(BitVec::from_support(n, &sup).unwrap());
            }
            let prob = mk_prob(n, checks);
            let code = CsrCode::from_sector_problem(&prob).expect("csr");
            assert!(can_use_dense(&code));

            for trial in 0..6 {
                let mut st = SearchState::new(&code, 16);
                st.wdeg_min_depth = 0;
                st.frames.push(dummy_frame());
                let flips = 2 + (trial % 4);
                for _ in 0..flips {
                    let q = next_u64() as usize % n;
                    if !st.is_forbidden(q) {
                        st.block_site(&code, q);
                        st.flip_add(&code, q, false);
                    }
                }
                for _ in 0..(n / 5) {
                    let q = next_u64() as usize % n;
                    if !st.is_forbidden(q) {
                        st.block_site(&code, q);
                    }
                }
                collect_unsat(&code, &mut st);

                for &d in &[1u8, 2, 4] {
                    for budget in 1..=6 {
                        let expected = emit_sparse_ref(&code, &st, 1, budget, d);
                        st.w28_replay = None;
                        emit_with_d(&code, &mut st, 1, budget, d, false);
                        let got = st
                            .w28_replay
                            .as_ref()
                            .filter(|r| r.len > 0)
                            .map(|r| r.certs[r.fresh_idx as usize]);
                        assert_eq!(got.is_some(), expected.is_some(), "n={n} d={d} b={budget}");
                        if let (Some(g), Some(e)) = (got, expected) {
                            matched_certs += 1;
                            assert_eq!(g.denom, e.denom);
                            assert_eq!(g.num_cuts, e.num_cuts);
                            assert_eq!(
                                &g.cuts[..g.num_cuts as usize],
                                &e.cuts[..e.num_cuts as usize]
                            );
                            assert_eq!(g.num_ov, e.num_ov);
                            assert_eq!(
                                &g.ov_site[..g.num_ov as usize],
                                &e.ov_site[..e.num_ov as usize]
                            );
                            assert_eq!(
                                &g.ov_val[..g.num_ov as usize],
                                &e.ov_val[..e.num_ov as usize]
                            );
                            if g.cuts[..g.num_cuts as usize].iter().any(|c| c.0[1] != END) {
                                saw_multi_cut = true;
                            }
                        }
                        if let Some(ref r) = st.w28_replay {
                            assert!(r.scratch.full_mask[..code.n_words].iter().all(|&w| w == 0));
                            assert!(r.scratch.load[..n].iter().all(|&l| l == 0));
                        }
                    }
                }
            }
        }
        assert!(matched_certs > 0, "must exercise at least one emitted certificate");
        assert!(saw_multi_cut, "must exercise multi-row repair cuts");
    }

    #[test]
    fn replay_128_unlocks_cap_above_15_and_probe_split() {
        use crate::state::DfsFrame;

        // 81 disjoint checks on sites 0..81 (each also incident to selected site 81) ->
        // at cap=20, d=4, target=80 >= 64: legacy allow_128=false bails, allow_128=true
        // emits an 81-cut [u64; 2] cert and probe_split_fresh marks high-word siblings!
        let n = 83usize;
        let mut checks = Vec::with_capacity(81);
        for i in 0..81 {
            checks.push(BitVec::from_support(n, &[i, 81]).unwrap());
        }
        let prob = mk_prob(n, checks);
        let code = CsrCode::from_sector_problem(&prob).expect("csr");
        let mut st = SearchState::new(&code, 24);
        st.wdeg_min_depth = 0;
        st.frames.push(DfsFrame {
            opt_start: 0,
            opt_end: 2,
            next_opt: 1,
            child: -1,
            pre_blk_mark: 0,
            post_blk_mark: 0,
            push_blk_mark: 0,
            pre_sel_mark: 0,
            post_sel_mark: 0,
            wt: 1,
            budget: 20,
            a8_prev_m_off: 0,
            a8_prev_sel_len: 0,
            was_split: false,
        });
        st.block_site(&code, 81);
        st.flip_add(&code, 81, false);
        st.head.fill(-1);
        st.minavail = 1;
        for r in 0..code.m {
            st.ids[r] = r as u32;
            st.next[r] = st.head[1];
            st.head[1] = r as i32;
        }
        st.unsat_count = code.m;

        // Legacy `allow_128 = false`: target = 80 >= 64 -> must NOT emit.
        emit_cert_on_s12_d4_prune(&code, &mut st, 1, 20, false);
        assert!(st.w28_replay.is_none());

        // `+r128` (`allow_128 = true`): target = 80 < 128 -> emits 81-cut [u64; 2] cert!
        emit_cert_on_s12_d4_prune(&code, &mut st, 1, 20, true);
        let ring = st.w28_replay.as_ref().expect("ring");
        assert_eq!(ring.len, 1);
        let cert = ring.certs[ring.fresh_idx as usize];
        assert_eq!(cert.denom, 4);
        assert_eq!(cert.num_cuts, 81);
        assert!(cert.proves_excluded(&st, 20));
        assert!(!cert.proves_excluded(&st, 21));

        // Verify `probe_split_fresh` handles high-word cut indices (`64..81`) cleanly:
        // at parent cap=21, child_rhs = 80; site 82 touches 0 cuts (81 > 80 -> impossible!),
        // site 80 flips cut 80 in word 1 (80 <= 80 -> survives!).
        st.option_arena.clear();
        st.option_arena.push(BranchOption {
            site: 82,
            score: 0,
            impossible: false,
        });
        st.option_arena.push(BranchOption {
            site: 80,
            score: 0,
            impossible: false,
        });
        assert!(!probe_split_fresh(&code, &mut st, 1, 21, 0, 2));
        assert!(st.option_arena[0].impossible);
        assert!(!st.option_arena[1].impossible);
    }

    #[test]
    fn five_tier_cert_and_split_equivalence() {
        use crate::simd::{resolve_isa_level, IsaLevel};
        use crate::state::DfsFrame;

        // 65 checks `{0, 1, r + 2}` over `n = 70`: block site 0, select site 1, push an open
        // frame, and verify all runtime-supported ISA tiers emit bit-identical 65-cut certs with
        // `ov_site[..2] == [0, 1]` and `ov_val[..2] == [65 - d, 65 - d]`, plus identical
        // `proves_excluded`, `probe_ring`, and `probe_split_fresh` results.
        let n = 70usize;
        let mut checks = Vec::with_capacity(65);
        for r in 0..65 {
            checks.push(BitVec::from_support(n, &[0, 1, r + 2]).unwrap());
        }
        let prob = mk_prob(n, checks);
        let code = CsrCode::from_sector_problem(&prob).expect("csr");
        assert!(can_use_dense(&code));

        let tiers: Vec<IsaLevel> = [
            IsaLevel::Scalar,
            IsaLevel::Popcnt,
            IsaLevel::PopcntBmi2,
            IsaLevel::Avx2,
            IsaLevel::Avx512Vpopcntdq,
        ]
        .into_iter()
        .filter(|&isa| resolve_isa_level(Some(isa)).ok() == Some(isa))
        .collect();
        assert!(!tiers.is_empty());

        for &d in &[1u8, 2, 4] {
            let cap = 64usize / (d as usize);
            let mut baseline_cert: Option<W28DualCert> = None;
            let mut baseline_split: Option<(bool, Vec<bool>)> = None;

            for &isa in &tiers {
                let mut st = SearchState::new(&code, 70);
                st.isa_level = isa;
                st.wdeg_min_depth = 0;
                st.frames.push(DfsFrame {
                    opt_start: 0,
                    opt_end: 2,
                    next_opt: 1,
                    child: -1,
                    pre_blk_mark: 0,
                    post_blk_mark: 0,
                    push_blk_mark: 0,
                    pre_sel_mark: 0,
                    post_sel_mark: 0,
                    wt: 1,
                    budget: cap as u16,
                    a8_prev_m_off: 0,
                    a8_prev_sel_len: 0,
                    was_split: false,
                });
                st.block_site(&code, 0);
                st.block_site(&code, 1);
                st.flip_add(&code, 1, false);
                st.head.fill(-1);
                st.minavail = 1;
                for r in 0..code.m {
                    st.ids[r] = r as u32;
                    st.next[r] = st.head[1];
                    st.head[1] = r as i32;
                }
                st.unsat_count = code.m;

                match d {
                    1 => emit_cert_on_dual_prune(&code, &mut st, 1, cap, 65, true, true),
                    2 => emit_cert_on_dual_prune(&code, &mut st, 1, cap, 65, false, true),
                    4 => emit_cert_on_s12_d4_prune(&code, &mut st, 1, cap, true),
                    _ => unreachable!(),
                }

                let ring = st.w28_replay.as_ref().expect("emitted ring");
                assert_eq!(ring.len, 1);
                let cert = ring.certs[ring.fresh_idx as usize];
                assert_eq!(cert.denom, d);
                assert_eq!(cert.num_cuts, 65);
                assert_eq!(cert.num_ov, 2);
                assert_eq!(&cert.ov_site[..2], &[0, 1]);
                assert_eq!(&cert.ov_val[..2], &[65 - d, 65 - d]);
                assert!(cert.proves_excluded(&st, cap));
                assert!(!cert.proves_excluded(&st, cap + 1));
                assert!(probe_ring(&code, &st, 1, cap));
                assert!(!probe_ring(&code, &st, 1, cap + 1));

                st.option_arena.clear();
                st.option_arena.push(BranchOption {
                    site: 69,
                    score: 0,
                    impossible: false,
                });
                st.option_arena.push(BranchOption {
                    site: 2,
                    score: 0,
                    impossible: false,
                });
                let closed = probe_split_fresh(&code, &mut st, 1, cap + 1, 0, 2);
                let imp: Vec<bool> = st.option_arena.iter().map(|o| o.impossible).collect();
                assert!(!closed);
                assert_eq!(imp, vec![true, false]);

                if let Some(ref base) = baseline_cert {
                    assert_eq!(&cert, base, "cert mismatch at d={d} isa={isa:?}");
                    assert_eq!(
                        &(closed, imp),
                        baseline_split.as_ref().unwrap(),
                        "split mismatch at d={d} isa={isa:?}"
                    );
                } else {
                    baseline_cert = Some(cert);
                    baseline_split = Some((closed, imp));
                }
            }
        }
    }
}

#[cfg(test)]
mod replay_kernel_tests {
    use super::*;

    fn check_planes<const D: u8>() {
        let mut lo = 0;
        let mut hi = 0;
        let mut full = 0;
        let mut total = [0u8; 64];
        let mut excess = [0u8; 64];

        for j in 0u32..128 {
            let x = 3 | 0xd180_0201_8170_4400u64.rotate_left(j % 64);
            let mut overflow = add_word::<D>(x, &mut lo, &mut hi, &mut full);
            while overflow != 0 {
                let q = overflow.trailing_zeros() as usize;
                overflow &= overflow - 1;
                excess[q] += 1;
            }

            for q in 0..64 {
                total[q] += ((x >> q) & 1) as u8;
                assert_eq!((full >> q) & 1, u64::from(total[q] >= D));
                assert_eq!(excess[q], total[q].saturating_sub(D));
            }
        }
    }

    #[test]
    fn bitplanes_and_row_masks_match_scalar_counts() {
        check_planes::<1>();
        check_planes::<2>();
        check_planes::<4>();

        let mut cert = W28DualCert {
            num_cuts: 128,
            ..W28DualCert::default()
        };
        for (j, cut) in cert.cuts.iter_mut().enumerate() {
            *cut = W28CutRef([j as u16, 450, 450, 700]);
        }
        let by_row = RowMasks::new(&cert);
        for row in 0u32..=701 {
            let mut expected = [0u64; 2];
            for (j, cut) in cert.cuts.iter().enumerate() {
                for r in cut.ids() {
                    if u32::from(r) == row {
                        expected[j >> 6] ^= 1u64 << (j & 63);
                    }
                }
            }
            assert_eq!(by_row.at(row), expected);
        }
    }
}
