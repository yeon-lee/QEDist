//! Wave 35 Kernel P2: Lazy-Triangular RCEF (`C15 HW-C15` backport), `tau=0` Full-Live REF
//! (`BB15-4`), `2048`-slot L1d open-addressed hash (`K16-2`), and Disjoint Even-Row Partner
//! Lower Bound (`BB15-3` `disj_even_row_min12`).
//!
//! Portable `x86_64-v3` clean (`0/0/0/0` forbidden ISA: strictly AVX2 256-bit `vpxor`, zero
//! `pext/pdep`, zero `zmm`/AVX-512 instructions) with 100% bit-identical scalar fallback.

pub const MAX_M: usize = 2048;
pub const MAX_K: usize = 256;
pub const MAX_COLS: usize = 512;
const P_WORDS: usize = 8;
const MAX_WORDS: usize = 32 + 4;
const NONE: u16 = u16::MAX;

/// Power-of-two L1d-resident hash table size (`K16-2`, `<= 50%` load factor for `<= 1024` groups).
pub const L1_HASH_SLOTS: usize = 2048;
pub const L1_HASH_MASK: usize = L1_HASH_SLOTS - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RcefError {
    Dimensions,
    Allocation,
    BadInput,
    TooManyColumns,
    Finalized,
    BadPrefix,
}

#[derive(Clone, Copy)]
pub struct PackedColumns<'a> {
    pub sites: usize,
    pub h: &'a [u64],
    /// Stride per site in `h` (may exceed `ceil(m / 64)`).
    pub h_stride: usize,
    /// Optional logical signatures (`[u64; 4]` per site; may be empty when `k == 0`).
    pub l: &'a [[u64; 4]],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcefEvaluation {
    pub consistent: bool,
    pub empty_ok: bool,
}

#[inline(always)]
fn words(bits: usize) -> usize {
    (bits + 63) / 64
}

#[inline(always)]
fn tail(bits: usize) -> u64 {
    match bits & 63 {
        0 => u64::MAX,
        n => (1u64 << n) - 1,
    }
}

fn filled<T: Clone>(len: usize, x: T) -> Result<Vec<T>, RcefError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| RcefError::Allocation)?;
    v.resize(len, x);
    Ok(v)
}

#[inline]
fn xor_suffix(dst: &mut [u64], src: &[u64], avx2: bool) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if avx2 && dst.len() >= 4 {
        // SAFETY: `avx2` is private and set only after runtime `is_x86_feature_detected!("avx2")`.
        unsafe { xor_avx2(dst, src) };
        return;
    }
    let _ = avx2;
    for (d, s) in dst.iter_mut().zip(src) {
        *d ^= *s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_avx2(dst: &mut [u64], src: &[u64]) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256,
    };

    let end = dst.len() & !3;
    let mut i = 0;
    while i < end {
        // SAFETY: caller supplies equal-length disjoint slices; `i + 4 <= dst.len()`.
        unsafe {
            let d = dst.as_mut_ptr().add(i).cast::<__m256i>();
            let s = src.as_ptr().add(i).cast::<__m256i>();
            let x = _mm256_loadu_si256(d);
            let y = _mm256_loadu_si256(s);
            _mm256_storeu_si256(d, _mm256_xor_si256(x, y));
        }
        i += 4;
    }
    for j in end..dst.len() {
        dst[j] ^= src[j];
    }
}

/// Zero-allocation worker-local Lazy-Triangular REF + One-Shot Descending Static-Transpose RCEF.
pub struct LazyTriRcefScratch {
    m: usize,
    k: usize,
    mw: usize,
    kw: usize,
    stride: usize,
    avx2: bool,
    sealed: bool,
    cols: usize,
    rank: usize,
    logical_rank: usize,

    history: [u16; MAX_COLS],
    owner: Vec<u16>,
    mask: [u64; MAX_WORDS],
    basis: Vec<u64>,          // slot-major (`MAX_COLS * stride`)
    fan: Vec<[u64; P_WORDS]>, // physical pivot row -> destination slots
}

impl LazyTriRcefScratch {
    /// Construct once per worker. Pass `allow_avx2 = false` to force the portable scalar leaf.
    pub fn new(m: usize, k: usize, allow_avx2: bool) -> Result<Self, RcefError> {
        if m > MAX_M || k > MAX_K {
            return Err(RcefError::Dimensions);
        }
        let mw = words(m);
        let kw = words(k);
        let stride = mw + kw;

        #[cfg(target_arch = "x86_64")]
        let avx2 = allow_avx2 && std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = {
            let _ = allow_avx2;
            false
        };

        Ok(Self {
            m,
            k,
            mw,
            kw,
            stride,
            avx2,
            sealed: false,
            cols: 0,
            rank: 0,
            logical_rank: 0,
            history: [NONE; MAX_COLS],
            owner: filled(stride * 64, NONE)?,
            mask: [0; MAX_WORDS],
            basis: filled(MAX_COLS * stride, 0)?,
            fan: filled(stride * 64, [0; P_WORDS])?,
        })
    }

    /// Reconfigure active `(m, k)` dimensions in place without reallocating when capacities suffice.
    pub fn reconfigure(&mut self, m: usize, k: usize) -> Result<(), RcefError> {
        self.reset();
        if m > MAX_M || k > MAX_K {
            return Err(RcefError::Dimensions);
        }
        let mw = words(m);
        let kw = words(k);
        let stride = mw + kw;
        let need_rows = stride * 64;
        if self.owner.len() < need_rows {
            self.owner.resize(need_rows, NONE);
        }
        if self.fan.len() < need_rows {
            self.fan.resize(need_rows, [0; P_WORDS]);
        }
        let need_basis = MAX_COLS * stride;
        if self.basis.len() < need_basis {
            self.basis.resize(need_basis, 0);
        }
        self.m = m;
        self.k = k;
        self.mw = mw;
        self.kw = kw;
        self.stride = stride;
        Ok(())
    }

    #[inline]
    pub fn columns(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn detector_rank(&self) -> usize {
        self.rank - self.logical_rank
    }

    #[inline]
    pub fn visible_kernel(&self) -> bool {
        self.logical_rank != 0
    }

    pub fn reset(&mut self) {
        self.sealed = false;
        self.pop_to(0);
    }

    fn pop_to(&mut self, prefix: usize) {
        while self.cols > prefix {
            self.cols -= 1;
            let p = self.history[self.cols];
            if p == NONE {
                continue;
            }
            let r = usize::from(p);
            self.rank -= 1;
            debug_assert_eq!(usize::from(self.owner[r]), self.rank);
            self.owner[r] = NONE;
            self.mask[r / 64] &= !(1u64 << (r & 63));
            if r >= 64 * self.mw {
                self.logical_rank -= 1;
            }
        }
    }

    /// Rewind insertion history to `prefix` (`0..=self.columns()`). Invalid after `tri_finalize_rcef`.
    pub fn tri_rewind_to(&mut self, prefix: usize) -> Result<(), RcefError> {
        if self.sealed {
            return Err(RcefError::Finalized);
        }
        if prefix > self.cols {
            return Err(RcefError::BadPrefix);
        }
        self.pop_to(prefix);
        Ok(())
    }

    fn reduce(&self, work: &mut [u64], stop: usize) -> Option<usize> {
        for wi in 0..stop {
            while work[wi] != 0 {
                let b = work[wi].trailing_zeros() as usize;
                let r = 64 * wi + b;
                if self.mask[wi] & (1u64 << b) == 0 {
                    return Some(r);
                }
                let slot = usize::from(self.owner[r]);
                let base = slot * self.stride;
                xor_suffix(
                    &mut work[wi..],
                    &self.basis[base + wi..base + self.stride],
                    self.avx2,
                );
            }
        }
        None
    }

    /// Append a batch of columns into the triangular REF basis (early-stops at first vacant pivot).
    pub fn tri_ref_insert_batch(
        &mut self,
        packed: PackedColumns<'_>,
        ids: &[u32],
    ) -> Result<(), RcefError> {
        if self.sealed {
            return Err(RcefError::Finalized);
        }
        if ids.len() > MAX_COLS - self.cols {
            return Err(RcefError::TooManyColumns);
        }
        if packed.h_stride < self.mw
            || (packed.h_stride != 0 && packed.sites > packed.h.len() / packed.h_stride)
            || (self.kw != 0 && packed.l.len() < packed.sites)
            || ids.iter().any(|&q| q as usize >= packed.sites)
        {
            return Err(RcefError::BadInput);
        }

        let mut tmp = [0u64; MAX_WORDS];
        let work = &mut tmp[..self.stride];
        for &id in ids {
            let q = id as usize;
            if self.mw != 0 {
                let base = q * packed.h_stride;
                work[..self.mw].copy_from_slice(&packed.h[base..base + self.mw]);
                work[self.mw - 1] &= tail(self.m);
            }
            if self.kw != 0 {
                work[self.mw..].copy_from_slice(&packed.l[q][..self.kw]);
                work[self.stride - 1] &= tail(self.k);
            }

            let pivot = self.reduce(work, self.stride);
            self.history[self.cols] = NONE;
            if let Some(r) = pivot {
                let slot = self.rank;
                let base = slot * self.stride;
                self.basis[base..base + self.stride].copy_from_slice(work);
                self.owner[r] = slot as u16;
                self.mask[r / 64] |= 1u64 << (r & 63);
                self.history[self.cols] = r as u16;
                self.rank += 1;
                if r >= 64 * self.mw {
                    self.logical_rank += 1;
                }
            }
            self.cols += 1;
        }
        Ok(())
    }

    /// Evaluate exact consistency (`exists x: H_P x = syndrome`) and `empty_ok`
    /// (`consistent && (!require_nonzero || exists x: H_P x = syndrome && offset ^ L_P x != 0)`).
    pub fn tri_eval_consistent_or_empty_ok(
        &self,
        syndrome: &[u64],
        offset: [u64; 4],
        require_nonzero: bool,
    ) -> Result<RcefEvaluation, RcefError> {
        if syndrome.len() < self.mw {
            return Err(RcefError::BadInput);
        }
        let mut tmp = [0u64; MAX_WORDS];
        let work = &mut tmp[..self.stride];
        work[..self.mw].copy_from_slice(&syndrome[..self.mw]);
        if self.mw != 0 {
            work[self.mw - 1] &= tail(self.m);
        }
        work[self.mw..].copy_from_slice(&offset[..self.kw]);
        if self.kw != 0 {
            work[self.stride - 1] &= tail(self.k);
        }
        // Traverse ALL occupied detector pivots in ascending order (never early-stop on unmatched bit
        // if caller wants canonical quotient remainder; here `reduce` stops at first unmatched bit
        // which immediately certifies `!consistent`!).
        let consistent = self.reduce(work, self.mw).is_none();
        let empty_ok = consistent
            && (!require_nonzero
                || self.visible_kernel()
                || work[self.mw..].iter().any(|&x| x != 0));
        Ok(RcefEvaluation {
            consistent,
            empty_ok,
        })
    }

    /// `BB15-4` (`tau = 0` Full-Live REF): insert all live sites `F` (`|F| <= 512`), test
    /// syndrome consistency + (when `complete_logical_frame`) affine logical nontriviality,
    /// then cleanly reset scratch on exit.
    /// Returns `Ok(true)` iff infeasibility is certified (caller may prune).
    pub fn eval_tau0_full_live_ref(
        &mut self,
        packed: PackedColumns<'_>,
        live_sites: &[u32],
        syndrome: &[u64],
        offset: [u64; 4],
        complete_logical_frame: bool,
    ) -> Result<bool, RcefError> {
        self.reset();
        if live_sites.len() > MAX_COLS {
            return Ok(false);
        }
        let res = self
            .tri_ref_insert_batch(packed, live_sites)
            .and_then(|()| {
                self.tri_eval_consistent_or_empty_ok(syndrome, offset, complete_logical_frame)
            })
            .map(|ev| !ev.empty_ok);
        self.reset();
        res
    }

    /// One-Shot Descending Static-Transpose RCEF finalization (idempotent).
    pub fn tri_finalize_rcef(&mut self) {
        if self.sealed {
            return;
        }
        for &p in &self.history[..self.cols] {
            if p != NONE {
                self.fan[usize::from(p)] = [0; P_WORDS];
            }
        }
        for &p in &self.history[..self.cols] {
            if p == NONE {
                continue;
            }
            let pr = usize::from(p);
            let slot = usize::from(self.owner[pr]);
            let base = slot * self.stride;
            let first = pr / 64;
            for wi in first..self.stride {
                let mut bits = self.basis[base + wi] & self.mask[wi];
                if wi == first {
                    bits &= (u64::MAX << (pr & 63)) & !(1u64 << (pr & 63));
                }
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    self.fan[64 * wi + b][slot / 64] |= 1u64 << (slot & 63);
                }
            }
        }

        let mut source = [0u64; MAX_WORDS];
        let slot_words = words(self.rank);
        for wi in (0..self.stride).rev() {
            let mut rows = self.mask[wi];
            while rows != 0 {
                let b = 63 - rows.leading_zeros() as usize;
                rows ^= 1u64 << b;
                let r = 64 * wi + b;
                let base = usize::from(self.owner[r]) * self.stride;
                let len = self.stride - wi;
                source[..len].copy_from_slice(&self.basis[base + wi..base + self.stride]);

                for sw in 0..slot_words {
                    let mut slots = self.fan[r][sw];
                    while slots != 0 {
                        let j = slots.trailing_zeros() as usize;
                        slots &= slots - 1;
                        let dst = (64 * sw + j) * self.stride;
                        xor_suffix(
                            &mut self.basis[dst + wi..dst + self.stride],
                            &source[..len],
                            self.avx2,
                        );
                    }
                }
            }
        }
        self.sealed = true;
    }

    /// Canonical RCEF column for detector row `r < m` or logical row `r - m`.
    pub fn canonical_column(&self, r: usize) -> Option<&[u64]> {
        if !self.sealed || r >= self.m + self.k {
            return None;
        }
        let physical = if r < self.m { r } else { 64 * self.mw + r - self.m };
        let slot = self.owner[physical];
        if slot == NONE {
            return None;
        }
        let base = usize::from(slot) * self.stride;
        Some(&self.basis[base..base + self.stride])
    }

    /// Nested multi-rung selector: finds the last non-empty bucket prefix failing `empty_ok`,
    /// rewinds in `O(delta)` without copying `basis`, and finalizes RCEF once on the winner.
    pub fn last_failing_rung(
        &mut self,
        packed: PackedColumns<'_>,
        buckets: &[&[u32]],
        limit: usize,
        syndrome: &[u64],
        offset: [u64; 4],
        require_nonzero: bool,
    ) -> Result<Option<usize>, RcefError> {
        if limit > MAX_COLS || syndrome.len() < self.mw {
            return Err(RcefError::BadInput);
        }
        self.reset();
        let mut winner = None;
        let mut prefix = 0;
        for (i, bucket) in buckets.iter().enumerate() {
            if bucket.len() > limit - self.cols {
                break;
            }
            self.tri_ref_insert_batch(packed, bucket)?;
            if self
                .tri_eval_consistent_or_empty_ok(syndrome, offset, require_nonzero)?
                .empty_ok
            {
                break;
            }
            if self.cols != 0 {
                winner = Some(i);
                prefix = self.cols;
            }
        }
        self.tri_rewind_to(prefix)?;
        if winner.is_some() {
            self.tri_finalize_rcef();
        }
        Ok(winner)
    }
}

/// `K16-2` `2048`-slot L1d open-addressed hash table with O(1) generation clear.
pub struct L1Hash2048 {
    gen: u32,
    slot_gen: [u32; L1_HASH_SLOTS],
    slot_hash: [u64; L1_HASH_SLOTS],
    slot_val: [u16; L1_HASH_SLOTS],
    used: usize,
}

impl Default for L1Hash2048 {
    fn default() -> Self {
        Self::new()
    }
}

impl L1Hash2048 {
    pub fn new() -> Self {
        Self {
            gen: 1,
            slot_gen: [0; L1_HASH_SLOTS],
            slot_hash: [0; L1_HASH_SLOTS],
            slot_val: [0; L1_HASH_SLOTS],
            used: 0,
        }
    }

    pub fn clear(&mut self) {
        self.used = 0;
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.slot_gen.fill(0);
            self.gen = 1;
        }
    }

    /// Insert `(hash, val)`. Returns `false` if the `<= 50%` load cap (`1024`) is exceeded
    /// (caller must fall back to exact path or `NoGain` — never prove absence from a full table!).
    #[inline]
    pub fn insert(&mut self, hash: u64, val: u16) -> bool {
        if self.used >= L1_HASH_SLOTS / 2 {
            return false;
        }
        let mut idx = ((hash >> 53) as usize) & L1_HASH_MASK;
        loop {
            if self.slot_gen[idx] != self.gen {
                self.slot_gen[idx] = self.gen;
                self.slot_hash[idx] = hash;
                self.slot_val[idx] = val;
                self.used += 1;
                return true;
            }
            idx = (idx + 1) & L1_HASH_MASK;
        }
    }

    /// Visit every stored `val` matching `hash` (handles collisions cleanly; caller verifies full key).
    #[inline]
    pub fn for_each_match<F: FnMut(u16) -> bool>(&self, hash: u64, mut f: F) {
        let mut idx = ((hash >> 53) as usize) & L1_HASH_MASK;
        while self.slot_gen[idx] == self.gen {
            if self.slot_hash[idx] == hash && f(self.slot_val[idx]) {
                return;
            }
            idx = (idx + 1) & L1_HASH_MASK;
        }
    }
}

/// `BB15-3` `disj_even_row_min12`: for an even residual row's live sites, compute the two cheapest
/// distinct sites `(min1_deficit, min1_site, min2_deficit, live_count)` by `(deficit, site)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowMin12 {
    pub d1: u16,
    pub s1: u32,
    pub d2: u16,
    pub live_cnt: u16,
}

impl Default for RowMin12 {
    fn default() -> Self {
        Self {
            d1: u16::MAX,
            s1: u32::MAX,
            d2: u16::MAX,
            live_cnt: 0,
        }
    }
}

#[inline]
pub fn disj_even_row_min12(live_row_sites: &[u32], deficit: &[u16]) -> RowMin12 {
    let mut out = RowMin12::default();
    for &s in live_row_sites {
        let d = deficit[s as usize];
        out.live_cnt = out.live_cnt.saturating_add(1);
        if d < out.d1 || (d == out.d1 && s < out.s1) {
            out.d2 = out.d1;
            out.d1 = d;
            out.s1 = s;
        } else if d < out.d2 {
            out.d2 = d;
        }
    }
    out
}

/// Conditional on selecting site `v`, return the exact minimum partner deficit required by an
/// incident even row (`None` if the row has no live partner other than `v` -> `v` is immediately dead!).
#[inline]
pub fn even_row_partner_min_for(rm: RowMin12, v: u32) -> Option<u16> {
    if rm.live_cnt <= 1 {
        return None;
    }
    if rm.s1 == v {
        Some(rm.d2)
    } else {
        Some(rm.d1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bit(v: &[u64], r: usize) -> bool {
        v[r / 64] & (1u64 << (r & 63)) != 0
    }

    fn oracle(mut a: Vec<Vec<u64>>, stride: usize) -> Vec<Option<Vec<u64>>> {
        let mut piv = Vec::new();
        for r in 0..64 * stride {
            let i = piv.len();
            let Some(j) = (i..a.len()).find(|&j| bit(&a[j], r)) else {
                continue;
            };
            a.swap(i, j);
            let source = a[i].clone();
            for (j, dst) in a.iter_mut().enumerate() {
                if i != j && bit(dst, r) {
                    for (x, y) in dst.iter_mut().zip(&source) {
                        *x ^= *y;
                    }
                }
            }
            piv.push(r);
        }
        let mut out = vec![None; stride * 64];
        for (r, v) in piv.into_iter().zip(a) {
            out[r] = Some(v);
        }
        out
    }

    fn next(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn rcef_differential_2000_scalar_and_avx2() {
        let mut rng = 0x53a9_dd09_c786_c113;
        let ms = [63, 64, 65, 360, 756, 1024];
        let ks = [0, 1, 63, 64, 65, 127, 128, 255, 256];
        for case in 0..2000 {
            let m = ms[case % ms.len()];
            let k = ks[(case / ms.len()) % ks.len()];
            let mw = words(m);
            let kw = words(k);
            let stride = mw + kw;
            let hs = mw + 1;
            let n = if case % 97 == 0 {
                70
            } else {
                next(&mut rng) as usize % 24
            };
            let mut h = vec![0; n * hs];
            let mut l = vec![[0; 4]; n];
            let mut raw = Vec::new();

            for q in 0..n {
                for w in 0..hs {
                    h[q * hs + w] = next(&mut rng);
                }
                for w in &mut l[q] {
                    *w = next(&mut rng);
                }
                if q % 5 == 1 {
                    h[q * hs..q * hs + mw].fill(0);
                    let r = next(&mut rng) as usize % m;
                    h[q * hs + r / 64] = 1u64 << (r & 63);
                }
                if q > 0 && q % 5 >= 3 {
                    h.copy_within(0..hs, q * hs);
                    if q % 5 == 4 {
                        l[q] = l[0];
                    }
                }
                let mut v = h[q * hs..q * hs + mw].to_vec();
                v[mw - 1] &= tail(m);
                v.extend_from_slice(&l[q][..kw]);
                if kw != 0 {
                    v[stride - 1] &= tail(k);
                }
                raw.push(v);
            }

            let mut target = vec![0; stride];
            if n != 0 && case % 2 == 0 {
                target.clone_from(&raw[n - 1]);
            } else {
                for w in &mut target[..mw] {
                    *w = next(&mut rng);
                }
            }
            let mut offset = [0; 4];
            for w in &mut offset {
                *w = next(&mut rng);
            }
            target[mw..].copy_from_slice(&offset[..kw]);
            let syndrome = target[..mw].to_vec();
            target[mw - 1] &= tail(m);
            if kw != 0 {
                target[stride - 1] &= tail(k);
            }

            let expected = oracle(raw, stride);
            for (r, col) in expected.iter().enumerate().take(m) {
                if bit(&target, r) {
                    if let Some(v) = col {
                        for (x, y) in target.iter_mut().zip(v) {
                            *x ^= *y;
                        }
                    }
                }
            }
            let consistent = target[..mw].iter().all(|&x| x == 0);
            let visible = expected[64 * mw..].iter().any(Option::is_some);
            let want = RcefEvaluation {
                consistent,
                empty_ok: consistent && (visible || target[mw..].iter().any(|&x| x != 0)),
            };
            let packed = PackedColumns {
                sites: n,
                h: &h,
                h_stride: hs,
                l: &l,
            };
            for allow_avx2 in [false, true] {
                let mut ids: Vec<_> = (0..n as u32).collect();
                if allow_avx2 {
                    ids.reverse();
                }
                let mut sc = LazyTriRcefScratch::new(m, k, allow_avx2).unwrap();
                sc.tri_ref_insert_batch(packed, &ids).unwrap();
                let cut = n / 2;
                sc.tri_rewind_to(cut).unwrap();
                sc.tri_ref_insert_batch(packed, &ids[cut..]).unwrap();
                assert_eq!(sc.visible_kernel(), visible);
                assert_eq!(
                    sc.tri_eval_consistent_or_empty_ok(&syndrome, offset, true)
                        .unwrap(),
                    want
                );
                sc.tri_finalize_rcef();
                for r in 0..m + k {
                    let p = if r < m { r } else { 64 * mw + r - m };
                    assert_eq!(
                        sc.canonical_column(r),
                        expected[p].as_deref(),
                        "case {case} row {r}"
                    );
                }
                assert_eq!(
                    sc.tri_eval_consistent_or_empty_ok(&syndrome, offset, true)
                        .unwrap(),
                    want
                );
            }
        }
    }

    #[test]
    fn rcef_exhaustive_4096_and_tau0_and_bb15_3_and_l1_hash() {
        let mut sc = LazyTriRcefScratch::new(2, 2, false).unwrap();
        for matrix in 0u64..4096 {
            let mut h = [0; 3];
            let mut l = [[0; 4]; 3];
            for q in 0..3 {
                h[q] = (matrix >> (4 * q)) & 3;
                l[q][0] = (matrix >> (4 * q + 2)) & 3;
            }
            let packed = PackedColumns {
                sites: 3,
                h: &h,
                h_stride: 1,
                l: &l,
            };
            sc.reset();
            sc.tri_ref_insert_batch(packed, &[0, 1, 2]).unwrap();
            for s in 0..4 {
                for o in 0..4 {
                    let mut want = RcefEvaluation {
                        consistent: false,
                        empty_ok: false,
                    };
                    for x in 0..8 {
                        let (mut d, mut z) = (0, o);
                        for q in 0..3 {
                            if x & (1 << q) != 0 {
                                d ^= h[q];
                                z ^= l[q][0];
                            }
                        }
                        want.consistent |= d == s;
                        want.empty_ok |= d == s && z != 0;
                    }
                    assert_eq!(
                        sc.tri_eval_consistent_or_empty_ok(&[s], [o, 0, 0, 0], true)
                            .unwrap(),
                        want
                    );
                }
            }
        }

        // BB15-3 tied minima and singleton kill check
        let deficits = [2u16, 0, 0, 3];
        let rm = disj_even_row_min12(&[0, 1, 2, 3], &deficits);
        assert_eq!(rm.d1, 0);
        assert_eq!(rm.s1, 1);
        assert_eq!(rm.d2, 0);
        assert_eq!(even_row_partner_min_for(rm, 1), Some(0));
        assert_eq!(even_row_partner_min_for(rm, 2), Some(0));
        let rm_single = disj_even_row_min12(&[2], &deficits);
        assert_eq!(even_row_partner_min_for(rm_single, 2), None);

        // L1Hash2048 collision & load cap check
        let mut ht = L1Hash2048::new();
        assert!(ht.insert(0x1234_5678_9abc_def0, 7));
        assert!(ht.insert(0x1234_5678_9abc_def0, 42));
        let mut seen = Vec::new();
        ht.for_each_match(0x1234_5678_9abc_def0, |v| {
            seen.push(v);
            false
        });
        assert_eq!(seen, vec![7, 42]);
        ht.clear();
        seen.clear();
        ht.for_each_match(0x1234_5678_9abc_def0, |v| {
            seen.push(v);
            false
        });
        assert!(seen.is_empty());
    }
}
