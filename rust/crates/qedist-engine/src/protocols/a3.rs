//! Protocol `A3`: Bottom-of-Tree Exact Weight-1/2/3 Syndrome Completion & Local MITM.
//!
//! Strictly implements `docs/proposals/algebra_protocols.md §5`, `verify/soundness_audit.md`
//! (`Cond A3-1..3`), and Wave 3E `#61` §3.4:
//! - 1-cycle O(1) incremental `state.syn_hash` / `code.col_syn_hash`.
//! - `A3-1` (`budget == 1`) & `A3-2a` (`budget == 2`) in `pre_bound` (~15 ns).
//! - `A3-3b` (`budget == 3`) in `post_bound`: reuses `state.best_check` / `state.minavail`,
//!   tightened to effective alive `d1 <= 4` (`#61` §3.4), `vc_packed`, and zero heap allocs!

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason, SearchProtocol};
use crate::state::{SearchState, Witness};
use core::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};

const W28_COL2_N_CAP: usize = 2048;

/// Wave 28 `W28-3` (`w28_r3a_col2`): flat CSR pair-syndrome hash index for `n <= 2048`.
/// Stores all `M = n*(n-1)/2` pairs `(u < v)` packed as `((u as u32) << 16) | (v as u32)`
/// bucketed by deterministic mix of linear `col_syn_hash[u] ^ col_syn_hash[v]`.
#[derive(Clone, Debug)]
struct Col2Map {
    offsets: Vec<u32>,
    pairs: Vec<u32>,
    bucket_mask: usize,
}

impl Col2Map {
    #[inline(always)]
    fn bucket_of(h: u64, mask: usize) -> usize {
        let z = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((z ^ (z >> 27)) as usize) & mask
    }

    fn build(col_hash: &[u64]) -> Option<Self> {
        let n = col_hash.len();
        if n < 2 || n > W28_COL2_N_CAP {
            return None;
        }
        let m = n * (n - 1) / 2;
        if m > (u32::MAX as usize) {
            return None;
        }
        let num_buckets = m.div_ceil(4).max(1).next_power_of_two();
        let bucket_mask = num_buckets - 1;
        let mut offsets = vec![0u32; num_buckets + 1];
        for u in 0..n {
            let hu = col_hash[u];
            for v in (u + 1)..n {
                let b = Self::bucket_of(hu ^ col_hash[v], bucket_mask);
                offsets[b] += 1;
            }
        }
        let mut acc = 0u32;
        for b in 0..num_buckets {
            acc += offsets[b];
            offsets[b] = acc;
        }
        offsets[num_buckets] = m as u32;
        let mut pairs = vec![0u32; m];
        for u in (0..n).rev() {
            let hu = col_hash[u];
            let hi = (u as u32) << 16;
            for v in ((u + 1)..n).rev() {
                let b = Self::bucket_of(hu ^ col_hash[v], bucket_mask);
                let pos = offsets[b] - 1;
                offsets[b] = pos;
                pairs[pos as usize] = hi | (v as u32);
            }
        }
        Some(Self {
            offsets,
            pairs,
            bucket_mask,
        })
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, h: u64) -> &[u32] {
        let b = Self::bucket_of(h, self.bucket_mask);
        let s = unsafe { *self.offsets.get_unchecked(b) } as usize;
        let e = unsafe { *self.offsets.get_unchecked(b + 1) } as usize;
        unsafe { self.pairs.get_unchecked(s..e) }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Col1Map {
    /// Wave 6 (`Cond W6-HW-1`): compact 8B/slot open-addressed table `(h as u32, start as u16, len as u16)`
    /// when `n <= u16::MAX` (2x L1/L2 shrink: `ls_p75` `256 KiB -> 128 KiB`!).
    slots_u32: Vec<(u32, u16, u16)>,
    /// Fallback 16B/slot table when `n > u16::MAX`.
    slots_u64: Vec<(u64, u32, u32)>,
    mask: usize,
    sites: Vec<u32>,
}

impl Col1Map {
    pub(crate) fn build(col_hash: &[u64]) -> Self {
        let n = col_hash.len();
        let cap = (n.max(1) * 2).next_power_of_two().max(8);
        let mask = cap - 1;
        let use_compact = n <= u16::MAX as usize;

        if use_compact {
            let mut pairs: Vec<(u32, u32)> = col_hash
                .iter()
                .enumerate()
                .map(|(q, &h)| (h as u32, q as u32))
                .collect();
            pairs.sort_unstable();

            let mut slots_u32 = vec![(0u32, 0u16, 0u16); cap];
            let mut sites = Vec::with_capacity(n);

            let mut i = 0usize;
            while i < pairs.len() {
                let h = pairs[i].0;
                let start = sites.len() as u16;
                while i < pairs.len() && pairs[i].0 == h {
                    sites.push(pairs[i].1);
                    i += 1;
                }
                let len = (sites.len() as u16) - start;
                let mut slot = (h as usize) & mask;
                while slots_u32[slot].2 != 0 {
                    slot = (slot + 1) & mask;
                }
                slots_u32[slot] = (h, start, len);
            }
            Self {
                slots_u32,
                slots_u64: Vec::new(),
                mask,
                sites,
            }
        } else {
            let mut pairs: Vec<(u64, u32)> = col_hash
                .iter()
                .enumerate()
                .map(|(q, &h)| (h, q as u32))
                .collect();
            pairs.sort_unstable();

            let mut slots_u64 = vec![(0u64, 0u32, 0u32); cap];
            let mut sites = Vec::with_capacity(n);

            let mut i = 0usize;
            while i < pairs.len() {
                let h = pairs[i].0;
                let start = sites.len() as u32;
                while i < pairs.len() && pairs[i].0 == h {
                    sites.push(pairs[i].1);
                    i += 1;
                }
                let len = (sites.len() as u32) - start;
                let mut slot = (h as usize) & mask;
                while slots_u64[slot].2 != 0 {
                    slot = (slot + 1) & mask;
                }
                slots_u64[slot] = (h, start, len);
            }
            Self {
                slots_u32: Vec::new(),
                slots_u64,
                mask,
                sites,
            }
        }
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, h: u64) -> &[u32] {
        if !self.slots_u32.is_empty() {
            let h32 = h as u32;
            let mut slot = (h32 as usize) & self.mask;
            loop {
                let (sh, start, len) = unsafe { *self.slots_u32.get_unchecked(slot) };
                if len == 0 {
                    return &[];
                }
                if sh == h32 {
                    let s = start as usize;
                    return unsafe { self.sites.get_unchecked(s..s + (len as usize)) };
                }
                slot = (slot + 1) & self.mask;
            }
        } else {
            let mut slot = (h as usize) & self.mask;
            loop {
                let (sh, start, len) = unsafe { *self.slots_u64.get_unchecked(slot) };
                if len == 0 {
                    return &[];
                }
                if sh == h {
                    let s = start as usize;
                    return unsafe { self.sites.get_unchecked(s..s + (len as usize)) };
                }
                slot = (slot + 1) & self.mask;
            }
        }
    }
}

/// Exact check: `H_X[*, q] == state.syndrome`.
#[inline(always)]
fn exact_syndrome_eq_col(code: &CsrCode, state: &SearchState, q: usize) -> bool {
    let vc = code.vc(q);
    if (state.sw as usize) != vc.len() {
        return false;
    }
    for &r in vc {
        if !state.unsatisfied(r as usize) {
            return false;
        }
    }
    true
}

/// Exact check: `(H_X[*, u] ^ H_X[*, v]) == state.syndrome`.
#[inline(always)]
fn exact_syndrome_eq_pair(code: &CsrCode, state: &SearchState, u: usize, v: usize) -> bool {
    let a = code.vc(u);
    let b = code.vc(v);
    let mut i = 0usize;
    let mut j = 0usize;
    let mut sym_diff_cnt = 0usize;
    while i < a.len() && j < b.len() {
        let ra = a[i];
        let rb = b[j];
        if ra == rb {
            i += 1;
            j += 1;
        } else if ra < rb {
            if !state.unsatisfied(ra as usize) {
                return false;
            }
            sym_diff_cnt += 1;
            i += 1;
        } else {
            if !state.unsatisfied(rb as usize) {
                return false;
            }
            sym_diff_cnt += 1;
            j += 1;
        }
    }
    while i < a.len() {
        if !state.unsatisfied(a[i] as usize) {
            return false;
        }
        sym_diff_cnt += 1;
        i += 1;
    }
    while j < b.len() {
        if !state.unsatisfied(b[j] as usize) {
            return false;
        }
        sym_diff_cnt += 1;
        j += 1;
    }
    sym_diff_cnt == (state.sw as usize)
}

/// Compute `(best_unsat_check, min_avail_deg)` quickly over `state.syndrome` (`syn_nonempty` 2-level!).
#[inline(always)]
fn min_avail_unsat_check(code: &CsrCode, state: &SearchState) -> (usize, usize) {
    let mut best = usize::MAX;
    let mut min_deg = usize::MAX;
    if code.m_words <= 64 {
        let mut ne = state.syn_nonempty;
        while ne != 0 {
            let wi = ne.trailing_zeros() as usize;
            ne &= ne - 1;
            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
            let base = wi << 6;
            while bits != 0 {
                let row = base + (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                let deg = if code.single_word_checks {
                    state.avail_word(code, row).count_ones() as usize
                } else {
                    let mut d = 0usize;
                    for aw in code.avail_range(row) {
                        d += unsafe { *state.available.get_unchecked(aw) }.count_ones() as usize;
                    }
                    d
                };
                if deg < min_deg {
                    min_deg = deg;
                    best = row;
                    if deg == 0 {
                        return (best, 0);
                    }
                }
            }
        }
    } else {
        for wi in 0..code.m_words {
            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
            let base = wi << 6;
            while bits != 0 {
                let row = base + (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                let deg = if code.single_word_checks {
                    state.avail_word(code, row).count_ones() as usize
                } else {
                    let mut d = 0usize;
                    for aw in code.avail_range(row) {
                        d += unsafe { *state.available.get_unchecked(aw) }.count_ones() as usize;
                    }
                    d
                };
                if deg < min_deg {
                    min_deg = deg;
                    best = row;
                    if deg == 0 {
                        return (best, 0);
                    }
                }
            }
        }
    }
    (best, min_deg)
}

/// Temporarily flip only `state.syndrome`, `state.syn_nonempty` (`Cond W5-HW-1b`), and `state.sw`!
#[inline(always)]
pub(crate) fn flip_syndrome_only(code: &CsrCode, state: &mut SearchState, u: usize) {
    let mut sw = state.sw;
    let mut ne = state.syn_nonempty;
    let track_ne = code.m_words <= 64;
    let track_ne_wide = !track_ne && code.m_words <= 512;
    let mut ne_w = state.syn_ne_wide;
    let mut ne_hi = state.syn_ne_wide_hi;
    macro_rules! update_ne {
        ($w:expr, $next:expr) => {{
            if track_ne {
                let wm = 1u64 << $w;
                if $next == 0 {
                    ne &= !wm;
                } else {
                    ne |= wm;
                }
            } else if track_ne_wide {
                let hi = $w >> 6;
                let wm = 1u64 << ($w & 63);
                let slot = unsafe { ne_w.get_unchecked_mut(hi) };
                let ns = if $next == 0 { *slot & !wm } else { *slot | wm };
                *slot = ns;
                let hb = 1u8 << hi;
                ne_hi = if ns == 0 { ne_hi & !hb } else { ne_hi | hb };
            }
        }};
    }
    if code.single_word_checks {
        for &packed in code.vc_packed(u) {
            let row = (packed >> 6) as usize;
            let w = row >> 6;
            let bit = 1u64 << (row & 63);
            let word = unsafe { state.syndrome.get_unchecked_mut(w) };
            let was_set = (*word & bit) != 0;
            let next = *word ^ bit;
            *word = next;
            sw += if was_set { -1 } else { 1 };
            update_ne!(w, next);
        }
    } else {
        for &row_u32 in code.vc(u) {
            let row = row_u32 as usize;
            let w = row >> 6;
            let bit = 1u64 << (row & 63);
            let word = unsafe { state.syndrome.get_unchecked_mut(w) };
            let was_set = (*word & bit) != 0;
            let next = *word ^ bit;
            *word = next;
            sw += if was_set { -1 } else { 1 };
            update_ne!(w, next);
        }
    }
    state.sw = sw;
    state.syn_nonempty = ne;
    if track_ne_wide {
        state.syn_ne_wide = ne_w;
        state.syn_ne_wide_hi = ne_hi;
    }
}

/// Build a verified `Witness` for `state.selected ^ extra_sites` if nontrivial (zero heap alloc!).
/// Wave 5 Pillar 3 (`Cond W5-HW-3`): fast-reject via transposed `dual_col*` (~10 ns), and ALWAYS
/// cross-verify `sig != 0` hits via `code.stab_basis.is_nontrivial_words(scratch)`!
#[inline(always)]
pub(crate) fn try_nontrivial_witness(
    code: &CsrCode,
    state: &mut SearchState,
    extra: &[usize],
) -> Option<Witness> {
    // Fast exact dual-column reject when 1 <= dual_k <= 256!
    if !code.dual_col_u64.is_empty() {
        let mut sig = 0u64;
        for &q_u32 in &state.selected_list {
            sig ^= unsafe { *code.dual_col_u64.get_unchecked(q_u32 as usize) };
        }
        for &q in extra {
            sig ^= unsafe { *code.dual_col_u64.get_unchecked(q) };
        }
        if sig == 0 {
            return None;
        }
    } else if !code.dual_col_words.is_empty() && code.dual_k_words <= 8 {
        let kw = code.dual_k_words;
        let mut acc = [0u64; 8];
        for &q_u32 in &state.selected_list {
            let base = (q_u32 as usize) * kw;
            for j in 0..kw {
                acc[j] ^= unsafe { *code.dual_col_words.get_unchecked(base + j) };
            }
        }
        for &q in extra {
            let base = q * kw;
            for j in 0..kw {
                acc[j] ^= unsafe { *code.dual_col_words.get_unchecked(base + j) };
            }
        }
        let mut any = 0u64;
        for j in 0..kw {
            any |= acc[j];
        }
        if any == 0 {
            return None;
        }
    }

    let nw = code.n_words;
    let scratch = &mut state.s5_scratch_words[..nw];
    scratch.copy_from_slice(state.selected.words());
    for &q in extra {
        scratch[q >> 6] ^= 1u64 << (q & 63);
    }
    if code.stab_basis.is_nontrivial_words(scratch) {
        let mut sup = Vec::new();
        for (wi, &w) in scratch.iter().enumerate() {
            let mut bw = w;
            let base = wi << 6;
            while bw != 0 {
                sup.push(base + (bw.trailing_zeros() as usize));
                bw &= bw - 1;
            }
        }
        return Some(Witness {
            weight: sup.len(),
            support: sup,
        });
    }
    None
}

#[derive(Clone, Debug)]
pub struct A3Protocol<const MAX_B: usize, const RUN_PRE: bool = true> {
    col1: Col1Map,
    col2: Arc<OnceLock<Option<Col2Map>>>,
    zero_pairs: Option<Arc<ZeroPairs>>,
}

impl<const MAX_B: usize, const RUN_PRE: bool> A3Protocol<MAX_B, RUN_PRE> {
    pub fn build(code: &CsrCode) -> Self {
        Self::build_with_bb(code, false)
    }

    pub fn build_with_bb(code: &CsrCode, enable_bb_a3_d2: bool) -> Self {
        let col1 = Col1Map::build(&code.col_syn_hash);
        let zero_pairs = if enable_bb_a3_d2 && code.n > W28_COL2_N_CAP {
            Some(Arc::new(ZeroPairs::build(&col1, &code.col_syn_hash)))
        } else {
            None
        };
        Self {
            col1,
            col2: Arc::new(OnceLock::new()),
            zero_pairs,
        }
    }

    #[inline(always)]
    pub(crate) fn col1(&self) -> &Col1Map {
        &self.col1
    }

    #[inline(always)]
    fn solve_b1(&self, code: &CsrCode, state: &mut SearchState, syn_hash: u64) -> Option<Witness> {
        if (state.sw as usize) > code.max_deg {
            return None;
        }
        for &q_u32 in self.col1.lookup(syn_hash) {
            let q = q_u32 as usize;
            if !state.is_forbidden(q) && exact_syndrome_eq_col(code, state, q) {
                if let Some(w) = try_nontrivial_witness(code, state, &[q]) {
                    return Some(w);
                }
            }
        }
        None
    }

    #[inline(always)]
    fn solve_b2(&self, code: &CsrCode, state: &mut SearchState, syn_hash: u64) -> Option<Witness> {
        if (state.sw as usize) > 2 * code.max_deg {
            return None;
        }
        let (c_star, d_min) = min_avail_unsat_check(code, state);
        if d_min == 0 || c_star == usize::MAX {
            return None;
        }
        if code.single_word_checks && code.has_u16_hr {
            let mut av = state.avail_word(code, c_star);
            let hr = code.hr_u16(c_star);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                let target = syn_hash ^ unsafe { *code.col_syn_hash.get_unchecked(u) };
                for &v_u32 in self.col1.lookup(target) {
                    let v = v_u32 as usize;
                    if v != u
                        && !state.is_forbidden(v)
                        && exact_syndrome_eq_pair(code, state, u, v)
                    {
                        if let Some(w) = try_nontrivial_witness(code, state, &[u, v]) {
                            return Some(w);
                        }
                    }
                }
            }
        } else {
            for &u_u32 in code.hr(c_star) {
                let u = u_u32 as usize;
                if state.is_forbidden(u) {
                    continue;
                }
                let target = syn_hash ^ unsafe { *code.col_syn_hash.get_unchecked(u) };
                for &v_u32 in self.col1.lookup(target) {
                    let v = v_u32 as usize;
                    if v != u
                        && !state.is_forbidden(v)
                        && exact_syndrome_eq_pair(code, state, u, v)
                    {
                        if let Some(w) = try_nontrivial_witness(code, state, &[u, v]) {
                            return Some(w);
                        }
                    }
                }
            }
        }
        None
    }

    /// Shared exact `budget == 3` solver used by BOTH `pre_dual` (`use_alive = false`, Cond W5-HW-2, Cond W5.5-4)
    /// and `post_bound` (`use_alive = state.u_alive_valid`, Cond W6-HW-2 `max_d1 <= 32`).
    #[cold]
    #[inline(never)]
    fn solve_b3_core(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        c1: usize,
        max_d1: usize,
        use_alive: bool,
    ) -> PruneDecision {
        debug_assert!(max_d1 <= 32);
        let mut c1_sites = [0u32; 32];
        let mut c1_len = 0usize;
        if code.single_word_checks {
            let mut av = state.avail_word(code, c1);
            if code.has_u16_hr {
                let hr = code.hr_u16(c1);
                while av != 0 {
                    let idx = av.trailing_zeros() as usize;
                    av &= av - 1;
                    let u = unsafe { *hr.get_unchecked(idx) } as usize;
                    if use_alive
                        && ((unsafe { *state.u_alive.get_unchecked(u >> 6) } >> (u & 63)) & 1) == 0
                    {
                        continue;
                    }
                    if c1_len == max_d1 {
                        return PruneDecision::Continue;
                    }
                    c1_sites[c1_len] = u as u32;
                    c1_len += 1;
                }
            } else {
                let hr = code.hr(c1);
                while av != 0 {
                    let idx = av.trailing_zeros() as usize;
                    av &= av - 1;
                    let u_u32 = unsafe { *hr.get_unchecked(idx) };
                    let u = u_u32 as usize;
                    if use_alive
                        && ((unsafe { *state.u_alive.get_unchecked(u >> 6) } >> (u & 63)) & 1) == 0
                    {
                        continue;
                    }
                    if c1_len == max_d1 {
                        return PruneDecision::Continue;
                    }
                    c1_sites[c1_len] = u_u32;
                    c1_len += 1;
                }
            }
        } else {
            for &u_u32 in code.hr(c1) {
                let u = u_u32 as usize;
                if state.is_forbidden(u) {
                    continue;
                }
                if use_alive
                    && ((unsafe { *state.u_alive.get_unchecked(u >> 6) } >> (u & 63)) & 1) == 0
                {
                    continue;
                }
                if c1_len == max_d1 {
                    return PruneDecision::Continue;
                }
                c1_sites[c1_len] = u_u32;
                c1_len += 1;
            }
        }
        if c1_len == 0 {
            return PruneDecision::Prune(PruneReason::Custom);
        }

        let syn_hash = state.syn_hash;
        if !(code.parity.even && (wt % 2 == 0)) {
            if let Some(w) = self.solve_b1(code, state, syn_hash) {
                return PruneDecision::Witness(w);
            }
        }
        if !(code.parity.even && (wt % 2 == 1)) {
            if let Some(w) = self.solve_b2(code, state, syn_hash) {
                return PruneDecision::Witness(w);
            }
        }
        if (state.sw as usize) > 3 * code.max_deg {
            return PruneDecision::Prune(PruneReason::Custom);
        }

        for &u_u32 in &c1_sites[..c1_len] {
            let u = u_u32 as usize;
            let h_after_u = syn_hash ^ unsafe { *code.col_syn_hash.get_unchecked(u) };
            flip_syndrome_only(code, state, u);
            if state.sw > 0 && (state.sw as usize) <= 2 * code.max_deg {
                let (c2, d2) = min_avail_unsat_check(code, state);
                if d2 > 0 && c2 != usize::MAX {
                    if code.single_word_checks && code.has_u16_hr {
                        let mut av2 = state.avail_word(code, c2);
                        let hr2 = code.hr_u16(c2);
                        while av2 != 0 {
                            let idx2 = av2.trailing_zeros() as usize;
                            av2 &= av2 - 1;
                            let v = unsafe { *hr2.get_unchecked(idx2) } as usize;
                            if v == u {
                                continue;
                            }
                            if use_alive
                                && ((unsafe { *state.u_alive.get_unchecked(v >> 6) } >> (v & 63))
                                    & 1)
                                    == 0
                            {
                                continue;
                            }
                            let target = h_after_u ^ unsafe { *code.col_syn_hash.get_unchecked(v) };
                            for &w_u32 in self.col1.lookup(target) {
                                let w = w_u32 as usize;
                                if w != u
                                    && w != v
                                    && !state.is_forbidden(w)
                                    && (!use_alive
                                        || ((unsafe { *state.u_alive.get_unchecked(w >> 6) }
                                            >> (w & 63))
                                            & 1)
                                            != 0)
                                    && exact_syndrome_eq_pair(code, state, v, w)
                                {
                                    if let Some(wit) =
                                        try_nontrivial_witness(code, state, &[u, v, w])
                                    {
                                        flip_syndrome_only(code, state, u);
                                        return PruneDecision::Witness(wit);
                                    }
                                }
                            }
                        }
                    } else {
                        for &v_u32 in code.hr(c2) {
                            let v = v_u32 as usize;
                            if v == u || state.is_forbidden(v) {
                                continue;
                            }
                            if use_alive
                                && ((unsafe { *state.u_alive.get_unchecked(v >> 6) } >> (v & 63))
                                    & 1)
                                    == 0
                            {
                                continue;
                            }
                            let target = h_after_u ^ unsafe { *code.col_syn_hash.get_unchecked(v) };
                            for &w_u32 in self.col1.lookup(target) {
                                let w = w_u32 as usize;
                                if w != u
                                    && w != v
                                    && !state.is_forbidden(w)
                                    && (!use_alive
                                        || ((unsafe { *state.u_alive.get_unchecked(w >> 6) }
                                            >> (w & 63))
                                            & 1)
                                            != 0)
                                    && exact_syndrome_eq_pair(code, state, v, w)
                                {
                                    if let Some(wit) =
                                        try_nontrivial_witness(code, state, &[u, v, w])
                                    {
                                        flip_syndrome_only(code, state, u);
                                        return PruneDecision::Witness(wit);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            flip_syndrome_only(code, state, u);
        }
        PruneDecision::Prune(PruneReason::Custom)
    }

    /// Wave 25B `G04a` (`out_g04 §G04a`, `Cond W25G-04`): zero-allocation, parity-exact,
    /// `dual_k > 64`-safe local MITM for `budget == 4` (`d1 <= 6, d2 <= 6, credits = 512`) and
    /// optional `budget == 5` (`mode >= 2`, `d1 <= 2, d2 <= 3, credits = 1024`).
    /// Unconditionally unwinds `flip_syndrome_only` on every exit (`Witness`, `Prune`, `Continue`),
    /// and scans the FULL `Col1Map` bucket even after stabilizer collisions!
    #[cold]
    #[inline(never)]
    pub fn solve_b4_b5_mitm(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
        use_alive: bool,
        mode: u8,
    ) -> PruneDecision {
        if state.sw <= 0 || !matches!(budget, 4 | 5) || (budget == 5 && mode < 2) {
            return PruneDecision::Continue;
        }
        if (state.sw as usize) > budget * code.max_deg {
            return PruneDecision::Prune(PruneReason::Custom);
        }
        let c1 = state.best_check;
        if c1 == usize::MAX || !state.unsatisfied(c1) {
            return PruneDecision::Continue;
        }
        let (cap1, cap2, mut credits): (usize, usize, u32) = if budget == 4 {
            (6, 6, 512)
        } else {
            (2, 3, 1024)
        };

        // Collect ALL alive sites of `c1` without truncation; clean bailout if `live_d1 > cap1`.
        let mut c1_sites = [0usize; 6];
        let mut c1_len = 0usize;
        if code.single_word_checks && code.has_u16_hr {
            let mut av = state.avail_word(code, c1);
            let hr = code.hr_u16(c1);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                if use_alive
                    && ((unsafe { *state.u_alive.get_unchecked(u >> 6) } >> (u & 63)) & 1) == 0
                {
                    continue;
                }
                if c1_len == cap1 {
                    return PruneDecision::Continue;
                }
                c1_sites[c1_len] = u;
                c1_len += 1;
            }
        } else {
            for &u_u32 in code.hr(c1) {
                let u = u_u32 as usize;
                if state.is_forbidden(u) {
                    continue;
                }
                if use_alive
                    && ((unsafe { *state.u_alive.get_unchecked(u >> 6) } >> (u & 63)) & 1) == 0
                {
                    continue;
                }
                if c1_len == cap1 {
                    return PruneDecision::Continue;
                }
                c1_sites[c1_len] = u;
                c1_len += 1;
            }
        }
        if c1_len == 0 {
            return PruneDecision::Prune(PruneReason::Custom);
        }

        let odd_prefix = wt & 1;
        let even = code.parity.even;
        let drop_top = even && ((odd_prefix ^ (budget & 1)) != 0);
        let limit = budget - usize::from(drop_top);
        let mut picked = [0usize; 5];
        let syn_hash = state.syn_hash;

        enum LeafMitmOut {
            Hit(Witness),
            Exhausted,
            Defer,
        }

        #[allow(clippy::too_many_arguments)]
        fn visit_leaf(
            col1: &Col1Map,
            code: &CsrCode,
            state: &mut SearchState,
            cur_hash: u64,
            odd_prefix: usize,
            even: bool,
            use_alive: bool,
            c1_sites: &[usize],
            cap2: usize,
            left: usize,
            picked: &mut [usize; 5],
            n: usize,
            credits: &mut u32,
        ) -> LeafMitmOut {
            if *credits == 0 {
                return LeafMitmOut::Defer;
            }
            *credits -= 1;
            let parity_ok = |j: usize| !even || (j & 1) == odd_prefix;

            if state.sw == 0 {
                if parity_ok(n) {
                    if let Some(wit) = try_nontrivial_witness(code, state, &picked[..n]) {
                        return LeafMitmOut::Hit(wit);
                    }
                }
                if left == 0 {
                    return LeafMitmOut::Exhausted;
                }
                if left == 1 {
                    if !parity_ok(n + 1) {
                        return LeafMitmOut::Exhausted;
                    }
                    // Zero-syndrome 1-site extension: check all zero-column sites in `col1.lookup(0)`.
                    for &s_u32 in col1.lookup(0) {
                        if *credits == 0 {
                            return LeafMitmOut::Defer;
                        }
                        *credits -= 1;
                        let s = s_u32 as usize;
                        if picked[..n].contains(&s) || state.is_forbidden(s) {
                            continue;
                        }
                        if use_alive
                            && ((unsafe { *state.u_alive.get_unchecked(s >> 6) } >> (s & 63)) & 1)
                                == 0
                        {
                            continue;
                        }
                        if exact_syndrome_eq_col(code, state, s) {
                            picked[n] = s;
                            if let Some(wit) = try_nontrivial_witness(code, state, &picked[..=n]) {
                                return LeafMitmOut::Hit(wit);
                            }
                        }
                    }
                    return LeafMitmOut::Exhausted;
                }
                // Stabilizer prefix with `left >= 2`: iterate all live free sites to allow longer logical!
                for w in 0..code.n_words {
                    let mut mask = unsafe { *state.free_mask.get_unchecked(w) };
                    if use_alive {
                        mask &= unsafe { *state.u_alive.get_unchecked(w) };
                    }
                    let base = w << 6;
                    while mask != 0 {
                        let s = base + (mask.trailing_zeros() as usize);
                        mask &= mask - 1;
                        if *credits == 0 {
                            return LeafMitmOut::Defer;
                        }
                        *credits -= 1;
                        if picked[..n].contains(&s) {
                            continue;
                        }
                        picked[n] = s;
                        let next_h = cur_hash ^ unsafe { *code.col_syn_hash.get_unchecked(s) };
                        flip_syndrome_only(code, state, s);
                        let res = visit_leaf(
                            col1,
                            code,
                            state,
                            next_h,
                            odd_prefix,
                            even,
                            use_alive,
                            c1_sites,
                            cap2,
                            left - 1,
                            picked,
                            n + 1,
                            credits,
                        );
                        flip_syndrome_only(code, state, s);
                        match res {
                            LeafMitmOut::Exhausted => {}
                            other => return other,
                        }
                    }
                }
                return LeafMitmOut::Exhausted;
            }

            if left == 0 || (state.sw as usize) > left * code.max_deg {
                return LeafMitmOut::Exhausted;
            }

            if left == 1 {
                if !parity_ok(n + 1) {
                    return LeafMitmOut::Exhausted;
                }
                // Scan FULL bucket (`Fixture 2`: continue past stabilizer hits & hash collisions!).
                for &s_u32 in col1.lookup(cur_hash) {
                    if *credits == 0 {
                        return LeafMitmOut::Defer;
                    }
                    *credits -= 1;
                    let s = s_u32 as usize;
                    if picked[..n].contains(&s) || state.is_forbidden(s) {
                        continue;
                    }
                    if use_alive
                        && ((unsafe { *state.u_alive.get_unchecked(s >> 6) } >> (s & 63)) & 1) == 0
                    {
                        continue;
                    }
                    if exact_syndrome_eq_col(code, state, s) {
                        picked[n] = s;
                        if let Some(wit) = try_nontrivial_witness(code, state, &picked[..=n]) {
                            return LeafMitmOut::Hit(wit);
                        }
                    }
                }
                return LeafMitmOut::Exhausted;
            }

            if n == 0 {
                for &s in c1_sites {
                    if *credits == 0 {
                        return LeafMitmOut::Defer;
                    }
                    *credits -= 1;
                    picked[0] = s;
                    let next_h = cur_hash ^ unsafe { *code.col_syn_hash.get_unchecked(s) };
                    flip_syndrome_only(code, state, s);
                    let res = visit_leaf(
                        col1,
                        code,
                        state,
                        next_h,
                        odd_prefix,
                        even,
                        use_alive,
                        c1_sites,
                        cap2,
                        left - 1,
                        picked,
                        1,
                        credits,
                    );
                    flip_syndrome_only(code, state, s);
                    match res {
                        LeafMitmOut::Exhausted => {}
                        other => return other,
                    }
                }
                return LeafMitmOut::Exhausted;
            }

            let (c_next, d_next) = min_avail_unsat_check(code, state);
            if d_next == 0 || c_next == usize::MAX {
                return LeafMitmOut::Exhausted;
            }
            let mut local_sites = [0usize; 64];
            let mut local_len = 0usize;
            let lim_here = if n == 1 { cap2 } else { 64 };
            if code.single_word_checks && code.has_u16_hr {
                let mut av = state.avail_word(code, c_next);
                let hr = code.hr_u16(c_next);
                while av != 0 {
                    let idx = av.trailing_zeros() as usize;
                    av &= av - 1;
                    let s = unsafe { *hr.get_unchecked(idx) } as usize;
                    if picked[..n].contains(&s) {
                        continue;
                    }
                    if use_alive
                        && ((unsafe { *state.u_alive.get_unchecked(s >> 6) } >> (s & 63)) & 1) == 0
                    {
                        continue;
                    }
                    if local_len == lim_here {
                        return LeafMitmOut::Defer;
                    }
                    local_sites[local_len] = s;
                    local_len += 1;
                }
            } else {
                for &s_u32 in code.hr(c_next) {
                    let s = s_u32 as usize;
                    if state.is_forbidden(s) || picked[..n].contains(&s) {
                        continue;
                    }
                    if use_alive
                        && ((unsafe { *state.u_alive.get_unchecked(s >> 6) } >> (s & 63)) & 1) == 0
                    {
                        continue;
                    }
                    if local_len == lim_here {
                        return LeafMitmOut::Defer;
                    }
                    local_sites[local_len] = s;
                    local_len += 1;
                }
            }
            for &s in &local_sites[..local_len] {
                if *credits == 0 {
                    return LeafMitmOut::Defer;
                }
                *credits -= 1;
                picked[n] = s;
                let next_h = cur_hash ^ unsafe { *code.col_syn_hash.get_unchecked(s) };
                flip_syndrome_only(code, state, s);
                let res = visit_leaf(
                    col1,
                    code,
                    state,
                    next_h,
                    odd_prefix,
                    even,
                    use_alive,
                    c1_sites,
                    cap2,
                    left - 1,
                    picked,
                    n + 1,
                    credits,
                );
                flip_syndrome_only(code, state, s);
                match res {
                    LeafMitmOut::Exhausted => {}
                    other => return other,
                }
            }
            LeafMitmOut::Exhausted
        }

        match visit_leaf(
            &self.col1,
            code,
            state,
            syn_hash,
            odd_prefix,
            even,
            use_alive,
            &c1_sites[..c1_len],
            cap2,
            limit,
            &mut picked,
            0,
            &mut credits,
        ) {
            LeafMitmOut::Hit(wit) => PruneDecision::Witness(wit),
            LeafMitmOut::Exhausted => PruneDecision::Prune(PruneReason::Custom),
            LeafMitmOut::Defer => PruneDecision::Continue,
        }
    }

    /// Wave 6 (`W6-F`, Theorem `A3.4`, `Cond A3-4-1..5`): bounded in-place weight-4 local MITM at
    /// `budget == 4 && live_d1 <= 3` (`d2 <= 6` all-or-nothing clean bailout, zero truncation on `c3`!).
    #[cold]
    #[inline(never)]
    pub fn solve_b4(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        use_alive: bool,
    ) -> PruneDecision {
        if state.sw <= 0 {
            return PruneDecision::Continue;
        }
        let c1 = state.best_check;
        if c1 == usize::MAX || !state.unsatisfied(c1) {
            return PruneDecision::Continue;
        }

        // Collect ALL alive sites of `c1`; bail cleanly if `live_d1 > 3`.
        let mut c1_sites = [0u32; 3];
        let mut c1_len = 0usize;
        if code.single_word_checks && code.has_u16_hr {
            let mut av = state.avail_word(code, c1);
            let hr = code.hr_u16(c1);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let u = unsafe { *hr.get_unchecked(idx) } as usize;
                if use_alive
                    && ((unsafe { *state.u_alive.get_unchecked(u >> 6) } >> (u & 63)) & 1) == 0
                {
                    continue;
                }
                if c1_len == 3 {
                    return PruneDecision::Continue;
                }
                c1_sites[c1_len] = u as u32;
                c1_len += 1;
            }
        } else {
            for &u_u32 in code.hr(c1) {
                let u = u_u32 as usize;
                if state.is_forbidden(u) {
                    continue;
                }
                if use_alive
                    && ((unsafe { *state.u_alive.get_unchecked(u >> 6) } >> (u & 63)) & 1) == 0
                {
                    continue;
                }
                if c1_len == 3 {
                    return PruneDecision::Continue;
                }
                c1_sites[c1_len] = u_u32;
                c1_len += 1;
            }
        }
        if c1_len == 0 {
            return PruneDecision::Prune(PruneReason::Custom);
        }

        // Cond A3-4-1: check weight-1, weight-2, and weight-3 completions first!
        match self.solve_b3_core(code, state, wt, c1, 3, use_alive) {
            PruneDecision::Witness(w) => return PruneDecision::Witness(w),
            PruneDecision::Prune(_) | PruneDecision::Continue => {}
        }
        if code.parity.even && (wt % 2 == 1) {
            return PruneDecision::Prune(PruneReason::Even);
        }
        if (state.sw as usize) > 4 * code.max_deg {
            return PruneDecision::Prune(PruneReason::Custom);
        }

        let syn_hash = state.syn_hash;
        for &u_u32 in &c1_sites[..c1_len] {
            let u = u_u32 as usize;
            let h_after_u = syn_hash ^ unsafe { *code.col_syn_hash.get_unchecked(u) };
            flip_syndrome_only(code, state, u);
            if state.sw > 0 && (state.sw as usize) <= 3 * code.max_deg {
                let (c2, d2) = min_avail_unsat_check(code, state);
                if d2 > 0 && c2 != usize::MAX {
                    // Collect ALL alive sites of `c2` (excluding `u`); clean bailout if > 6 (`Cond A3-4-2`)!
                    let mut c2_sites = [0u32; 6];
                    let mut c2_len = 0usize;
                    let mut overflow = false;
                    if code.single_word_checks && code.has_u16_hr {
                        let mut av2 = state.avail_word(code, c2);
                        let hr2 = code.hr_u16(c2);
                        while av2 != 0 {
                            let idx2 = av2.trailing_zeros() as usize;
                            av2 &= av2 - 1;
                            let v = unsafe { *hr2.get_unchecked(idx2) } as usize;
                            if v == u {
                                continue;
                            }
                            if use_alive
                                && ((unsafe { *state.u_alive.get_unchecked(v >> 6) } >> (v & 63))
                                    & 1)
                                    == 0
                            {
                                continue;
                            }
                            if c2_len == 6 {
                                overflow = true;
                                break;
                            }
                            c2_sites[c2_len] = v as u32;
                            c2_len += 1;
                        }
                    } else {
                        for &v_u32 in code.hr(c2) {
                            let v = v_u32 as usize;
                            if v == u || state.is_forbidden(v) {
                                continue;
                            }
                            if use_alive
                                && ((unsafe { *state.u_alive.get_unchecked(v >> 6) } >> (v & 63))
                                    & 1)
                                    == 0
                            {
                                continue;
                            }
                            if c2_len == 6 {
                                overflow = true;
                                break;
                            }
                            c2_sites[c2_len] = v_u32;
                            c2_len += 1;
                        }
                    }
                    if overflow {
                        flip_syndrome_only(code, state, u);
                        return PruneDecision::Continue;
                    }

                    for &v_u32 in &c2_sites[..c2_len] {
                        let v = v_u32 as usize;
                        let h_after_uv = h_after_u ^ unsafe { *code.col_syn_hash.get_unchecked(v) };
                        flip_syndrome_only(code, state, v);
                        if state.sw > 0 && (state.sw as usize) <= 2 * code.max_deg {
                            let (c3, d3) = min_avail_unsat_check(code, state);
                            if d3 > 0 && c3 != usize::MAX {
                                // Cond A3-4-5: iterate ALL alive sites of `c3` with ZERO truncation!
                                if code.single_word_checks && code.has_u16_hr {
                                    let mut av3 = state.avail_word(code, c3);
                                    let hr3 = code.hr_u16(c3);
                                    while av3 != 0 {
                                        let idx3 = av3.trailing_zeros() as usize;
                                        av3 &= av3 - 1;
                                        let w1 = unsafe { *hr3.get_unchecked(idx3) } as usize;
                                        if w1 == u || w1 == v {
                                            continue;
                                        }
                                        if use_alive
                                            && ((unsafe { *state.u_alive.get_unchecked(w1 >> 6) }
                                                >> (w1 & 63))
                                                & 1)
                                                == 0
                                        {
                                            continue;
                                        }
                                        let target = h_after_uv
                                            ^ unsafe { *code.col_syn_hash.get_unchecked(w1) };
                                        for &w2_u32 in self.col1.lookup(target) {
                                            let w2 = w2_u32 as usize;
                                            if w2 != u
                                                && w2 != v
                                                && w2 != w1
                                                && !state.is_forbidden(w2)
                                                && (!use_alive
                                                    || ((unsafe {
                                                        *state.u_alive.get_unchecked(w2 >> 6)
                                                    } >> (w2 & 63))
                                                        & 1)
                                                        != 0)
                                                && exact_syndrome_eq_pair(code, state, w1, w2)
                                            {
                                                if let Some(wit) = try_nontrivial_witness(
                                                    code,
                                                    state,
                                                    &[u, v, w1, w2],
                                                ) {
                                                    flip_syndrome_only(code, state, v);
                                                    flip_syndrome_only(code, state, u);
                                                    return PruneDecision::Witness(wit);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    for &w1_u32 in code.hr(c3) {
                                        let w1 = w1_u32 as usize;
                                        if w1 == u || w1 == v || state.is_forbidden(w1) {
                                            continue;
                                        }
                                        if use_alive
                                            && ((unsafe { *state.u_alive.get_unchecked(w1 >> 6) }
                                                >> (w1 & 63))
                                                & 1)
                                                == 0
                                        {
                                            continue;
                                        }
                                        let target = h_after_uv
                                            ^ unsafe { *code.col_syn_hash.get_unchecked(w1) };
                                        for &w2_u32 in self.col1.lookup(target) {
                                            let w2 = w2_u32 as usize;
                                            if w2 != u
                                                && w2 != v
                                                && w2 != w1
                                                && !state.is_forbidden(w2)
                                                && (!use_alive
                                                    || ((unsafe {
                                                        *state.u_alive.get_unchecked(w2 >> 6)
                                                    } >> (w2 & 63))
                                                        & 1)
                                                        != 0)
                                                && exact_syndrome_eq_pair(code, state, w1, w2)
                                            {
                                                if let Some(wit) = try_nontrivial_witness(
                                                    code,
                                                    state,
                                                    &[u, v, w1, w2],
                                                ) {
                                                    flip_syndrome_only(code, state, v);
                                                    flip_syndrome_only(code, state, u);
                                                    return PruneDecision::Witness(wit);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        flip_syndrome_only(code, state, v);
                    }
                }
            }
            flip_syndrome_only(code, state, u);
        }
        PruneDecision::Prune(PruneReason::Custom)
    }

    /// Wave 28 `W28-3` (`w28_r3a_col2`, `out_w28_3 §1-§3`, `#563` #4) + Astra Max `#101`
    /// 5-tier `state.isa_level` dispatch & opt-in `+a3pm` (`pack_mitm`) Tight-Pack MITM closer:
    /// First-site duplicate-free `BiCheck-Col2-MITM` closer for `budget = 4..=9` (`pre_dual` & `post_bound`).
    /// Uses `OnceLock<Option<Col2Map>>` for `n <= 2048` and exact anchored `Col1Map` fallback for `n > 2048`,
    /// authoritative `state.free_mask` domain, exact CSR syndrome equality, exact `H_Z` row-space check,
    /// and strict `#563` #4 `sw == 0` (`Col1Map(0)` + `Col2Map(0)` at `left <= 2`, `Defer` at `left >= 3 && |D| > 8`).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_w28_bicheck_col2_mitm(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
        is_post: bool,
        fast_stage2: bool,
        pack_mitm: bool,
    ) -> PruneDecision {
        #[cfg(target_arch = "x86_64")]
        {
            use crate::simd::IsaLevel;
            match state.isa_level {
                IsaLevel::Scalar => unsafe {
                    a3_w28_scalar::entry(
                        &self.col1,
                        &self.col2,
                        code,
                        state,
                        wt,
                        budget,
                        is_post,
                        fast_stage2,
                        pack_mitm,
                    )
                },
                IsaLevel::Popcnt => unsafe {
                    a3_w28_popcnt::entry(
                        &self.col1,
                        &self.col2,
                        code,
                        state,
                        wt,
                        budget,
                        is_post,
                        fast_stage2,
                        pack_mitm,
                    )
                },
                IsaLevel::PopcntBmi2 => unsafe {
                    a3_w28_bmi::entry(
                        &self.col1,
                        &self.col2,
                        code,
                        state,
                        wt,
                        budget,
                        is_post,
                        fast_stage2,
                        pack_mitm,
                    )
                },
                IsaLevel::Avx2 => unsafe {
                    a3_w28_avx2::entry(
                        &self.col1,
                        &self.col2,
                        code,
                        state,
                        wt,
                        budget,
                        is_post,
                        fast_stage2,
                        pack_mitm,
                    )
                },
                IsaLevel::Avx512Vpopcntdq => unsafe {
                    a3_w28_avx512::entry(
                        &self.col1,
                        &self.col2,
                        code,
                        state,
                        wt,
                        budget,
                        is_post,
                        fast_stage2,
                        pack_mitm,
                    )
                },
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            unsafe {
                a3_w28_scalar::entry(
                    &self.col1,
                    &self.col2,
                    code,
                    state,
                    wt,
                    budget,
                    is_post,
                    fast_stage2,
                    pack_mitm,
                )
            }
        }
    }

    /// Wave 29 BB-Track #7 (`+bba3d2`, `Theorem BB-A3Dual.1` & `BB-ZeroPairs.1`):
    /// Opt-in post-bound dual-slack-guided `BiCheck-Col2-MITM` + `O(n)` `ZeroPairs`.
    /// Delegates to legacy `solve_w28_bicheck_col2_mitm` when `!bb_a3_d2 || !is_post`.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_w28_bicheck_col2_mitm_bb(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
        is_post: bool,
        fast_stage2: bool,
        pack_mitm: bool,
        bb_a3_d2: bool,
    ) -> PruneDecision {
        if !bb_a3_d2 || !is_post {
            return self.solve_w28_bicheck_col2_mitm(
                code,
                state,
                wt,
                budget,
                is_post,
                fast_stage2,
                pack_mitm,
            );
        }
        let pure = CurrentPure { d2: true, d4: true };
        let zero = self.zero_pairs.as_deref();
        #[cfg(target_arch = "x86_64")]
        {
            use crate::simd::IsaLevel;
            match state.isa_level {
                IsaLevel::Scalar => unsafe {
                    a3_w28_scalar::entry_bb(
                        &self.col1, &self.col2, code, state, wt, budget, true,
                        fast_stage2, pack_mitm, pure, zero,
                    )
                },
                IsaLevel::Popcnt => unsafe {
                    a3_w28_popcnt::entry_bb(
                        &self.col1, &self.col2, code, state, wt, budget, true,
                        fast_stage2, pack_mitm, pure, zero,
                    )
                },
                IsaLevel::PopcntBmi2 => unsafe {
                    a3_w28_bmi::entry_bb(
                        &self.col1, &self.col2, code, state, wt, budget, true,
                        fast_stage2, pack_mitm, pure, zero,
                    )
                },
                IsaLevel::Avx2 => unsafe {
                    a3_w28_avx2::entry_bb(
                        &self.col1, &self.col2, code, state, wt, budget, true,
                        fast_stage2, pack_mitm, pure, zero,
                    )
                },
                IsaLevel::Avx512Vpopcntdq => unsafe {
                    a3_w28_avx512::entry_bb(
                        &self.col1, &self.col2, code, state, wt, budget, true,
                        fast_stage2, pack_mitm, pure, zero,
                    )
                },
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            unsafe {
                a3_w28_scalar::entry_bb(
                    &self.col1, &self.col2, code, state, wt, budget, true,
                    fast_stage2, pack_mitm, pure, zero,
                )
            }
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn solve_w28_core(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        dom: &mut [u64],
        col2_opt: Option<&Col2Map>,
        odd_prefix: usize,
        even: bool,
        limit: usize,
        d_cap: usize,
        q_cap: u32,
        root: Option<(usize, usize)>,
    ) -> PruneDecision {
        unsafe {
            a3_w28_scalar::core(
                &self.col1,
                col2_opt,
                code,
                state,
                dom,
                odd_prefix,
                even,
                limit,
                d_cap,
                q_cap,
                root,
                false,
            )
        }
    }
}

const PACK_WORDS: usize = 88;
const PACK_DEG: usize = 10;
const PACK_ROWS: usize = 9;
const LEFT_MAX: usize = 1_000;
const RIGHT_MAX: usize = 2_048;
const BUCKETS: usize = 2_048;

#[derive(Debug, PartialEq, Eq)]
enum PackResult<W> {
    Loose,
    Empty,
    Hit(W),
    Defer,
}

#[derive(Clone, Copy)]
struct PackRow {
    sites: [u16; PACK_DEG],
    len: usize,
}

impl PackRow {
    const EMPTY: Self = Self {
        sites: [0; PACK_DEG],
        len: 0,
    };
}

struct Packing {
    used: [u64; PACK_WORDS],
    rows: [PackRow; PACK_ROWS],
    len: usize,
}

impl Packing {
    #[inline(always)]
    fn new() -> Self {
        Self {
            used: [0; PACK_WORDS],
            rows: [PackRow::EMPTY; PACK_ROWS],
            len: 0,
        }
    }

    /// Reference slice-based row addition (used by `tight_pack_tests`).
    /// Returns `true` ONLY for an exact proof of infeasibility (`live_len == 0` or `len == left`).
    #[cfg(test)]
    #[inline(always)]
    fn add_row(&mut self, support: &[u32], dom: &[u64], left: usize) -> bool {
        let mut row = PackRow::EMPTY;
        for &site in support {
            let q = site as usize;
            let word = q >> 6;
            let bit = 1u64 << (q & 63);
            if (dom[word] & bit) == 0 {
                continue;
            }
            if (self.used[word] & bit) != 0 || row.len == PACK_DEG {
                return false;
            }
            row.sites[row.len] = q as u16;
            row.len += 1;
        }

        if row.len == 0 || self.len == left {
            return true;
        }

        for &site in &row.sites[..row.len] {
            let q = site as usize;
            self.used[q >> 6] |= 1u64 << (q & 63);
        }
        if self.len < PACK_ROWS {
            self.rows[self.len] = row;
        }
        self.len += 1;
        false
    }

    /// Fast `avail_word` + `hr_u16` bounded-degree row insertion for 2-pass small-degree-first
    /// disjoint packing. Returns `true` ONLY for an exact proof of infeasibility
    /// (`live_len == 0` or `self.len == left`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn try_add_row_bounded(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        dom: &[u64],
        row: usize,
        left: usize,
        min_deg: usize,
        max_deg: usize,
    ) -> bool {
        let mut pr = PackRow::EMPTY;
        if code.single_word_checks {
            let mut av = state.avail_word(code, row);
            let live_len = av.count_ones() as usize;
            if live_len == 0 {
                return true;
            }
            if live_len < min_deg || live_len > max_deg {
                return false;
            }
            if code.has_u16_hr {
                let hr = code.hr_u16(row);
                while av != 0 {
                    let idx = av.trailing_zeros() as usize;
                    av &= av - 1;
                    let q = unsafe { *hr.get_unchecked(idx) } as usize;
                    if (unsafe { *self.used.get_unchecked(q >> 6) } & (1u64 << (q & 63))) != 0 {
                        return false;
                    }
                    pr.sites[pr.len] = q as u16;
                    pr.len += 1;
                }
            } else {
                let hr = code.hr(row);
                while av != 0 {
                    let idx = av.trailing_zeros() as usize;
                    av &= av - 1;
                    let q = unsafe { *hr.get_unchecked(idx) } as usize;
                    if (unsafe { *self.used.get_unchecked(q >> 6) } & (1u64 << (q & 63))) != 0 {
                        return false;
                    }
                    pr.sites[pr.len] = q as u16;
                    pr.len += 1;
                }
            }
        } else {
            let mut live_len = 0usize;
            let mut skip = false;
            for &site in code.hr(row) {
                let q = site as usize;
                let word = q >> 6;
                let bit = 1u64 << (q & 63);
                if (unsafe { *dom.get_unchecked(word) } & bit) == 0 {
                    continue;
                }
                live_len += 1;
                if (unsafe { *self.used.get_unchecked(word) } & bit) != 0 || live_len > max_deg {
                    skip = true;
                    break;
                }
                pr.sites[pr.len] = q as u16;
                pr.len += 1;
            }
            if live_len == 0 {
                return true;
            }
            if skip || live_len < min_deg {
                return false;
            }
        }

        if self.len == left {
            return true;
        }
        for &site in &pr.sites[..pr.len] {
            let q = site as usize;
            unsafe {
                *self.used.get_unchecked_mut(q >> 6) |= 1u64 << (q & 63);
            }
        }
        if self.len < PACK_ROWS {
            self.rows[self.len] = pr;
        }
        self.len += 1;
        false
    }
}

struct Half {
    digit: [usize; 5],
    sites: [u16; 5],
    hash: u64,
}

impl Half {
    #[inline(always)]
    fn first(rows: &[PackRow], hashes: &[u64]) -> Self {
        let mut out = Self {
            digit: [0; 5],
            sites: [0; 5],
            hash: 0,
        };
        for (i, row) in rows.iter().enumerate() {
            let q = row.sites[0];
            out.sites[i] = q;
            out.hash ^= unsafe { *hashes.get_unchecked(q as usize) };
        }
        out
    }

    #[inline(always)]
    fn advance(&mut self, rows: &[PackRow], hashes: &[u64]) -> bool {
        for i in (0..rows.len()).rev() {
            self.hash ^= unsafe { *hashes.get_unchecked(self.sites[i] as usize) };
            let next = self.digit[i] + 1;
            let carried = next == rows[i].len;
            self.digit[i] = if carried { 0 } else { next };
            let q = rows[i].sites[self.digit[i]];
            self.sites[i] = q;
            self.hash ^= unsafe { *hashes.get_unchecked(q as usize) };
            if !carried {
                return true;
            }
        }
        false
    }
}

#[derive(Clone, Copy)]
struct LeftRecord {
    hash: u64,
    sites: [u16; 4],
    next: u16,
}

#[inline(always)]
fn find_bucket(
    hash: u64,
    heads: &[u16; BUCKETS],
    records: &[MaybeUninit<LeftRecord>; LEFT_MAX],
    debit: &mut impl FnMut() -> bool,
) -> Option<usize> {
    let mixed = (hash ^ (hash >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut slot = (mixed >> (64 - BUCKETS.trailing_zeros())) as usize;
    for _ in 0..BUCKETS {
        if !debit() {
            return None;
        }
        let head = heads[slot];
        if head == 0 {
            return Some(slot);
        }
        // heads and next contain one-based indices of initialized records.
        let first = unsafe { records[head as usize - 1].assume_init_ref() };
        if first.hash == hash {
            return Some(slot);
        }
        slot = (slot + 1) & (BUCKETS - 1);
    }
    None
}

// The prefix has already been flipped by visit. Only the suffix is new.
#[inline(always)]
fn verify_suffix<S, W>(
    state: &mut S,
    path: &[usize],
    k: usize,
    flip: impl Fn(&mut S, usize),
    witness: impl FnOnce(&mut S, &[usize]) -> Option<W>,
) -> Option<W> {
    for &q in &path[k..] {
        flip(state, q);
    }
    let result = witness(state, path);
    for &q in path[k..].iter().rev() {
        flip(state, q);
    }
    result
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct DualSlack {
    d2: u8,
    d4: u8,
}

#[derive(Clone, Copy, Default)]
pub(super) struct CurrentPure {
    pub(super) d2: bool,
    pub(super) d4: bool,
}

impl DualSlack {
    const ZERO: Self = Self { d2: 0, d4: 0 };

    fn root(s: &SearchState, limit: usize, pure: CurrentPure) -> Option<Self> {
        let mut r = Self::ZERO;

        if pure.d2
            && s.used_bitboard_d2
            && s.completion_denom == 2
            && s.completion_total > 0
        {
            if s.completion_total as i128 > (2 * limit) as i128 {
                return None;
            }
            r.d2 = s.completion_total as u8;
        }

        if pure.d4
            && s.d4_valid
            && s.d4_pure_row_h
            && !s.s12_exact_wt
            && s.d4_scratch.total > 0
        {
            if s.d4_scratch.total as i128 > (4 * limit) as i128 {
                return None;
            }
            r.d4 = s.d4_scratch.total as u8;
        }

        Some(r)
    }

    #[inline(always)]
    fn fits(self, left: usize) -> bool {
        usize::from(self.d2) <= 2 * left && usize::from(self.d4) <= 4 * left
    }

    #[inline(always)]
    fn take_load(self, load: Self) -> Self {
        Self {
            d2: self.d2.saturating_sub(load.d2),
            d4: self.d4.saturating_sub(load.d4),
        }
    }

    #[inline(always)]
    fn after(self, s: &SearchState, q: usize) -> Self {
        let w = q >> 6;
        let bit = 1u64 << (q & 63);

        let d2 = if self.d2 == 0 {
            0
        } else {
            u8::from(s.load_ge1[w] & bit != 0) + u8::from(s.load_ge2[w] & bit != 0)
        };

        let d4 = if self.d4 == 0 {
            0
        } else if s.d4_scratch.b2[w] & bit != 0 {
            4
        } else {
            u8::from(s.d4_scratch.b0[w] & bit != 0) + 2 * u8::from(s.d4_scratch.b1[w] & bit != 0)
        };

        self.take_load(Self { d2, d4 })
    }

    #[inline(always)]
    fn threshold(self, left: usize) -> Self {
        debug_assert!((1..=9).contains(&left));
        self.take_load(Self {
            d2: (2 * (left - 1)) as u8,
            d4: (4 * (left - 1)) as u8,
        })
    }

    #[inline(always)]
    fn eligible_word(self, s: &SearchState, w: usize) -> u64 {
        let a = match self.d2 {
            0 => u64::MAX,
            1 => s.load_ge1[w] | s.load_ge2[w],
            2 => s.load_ge1[w] & s.load_ge2[w],
            _ => 0,
        };

        let b = match self.d4 {
            0 => u64::MAX,
            1 => s.d4_scratch.b2[w] | s.d4_scratch.b1[w] | s.d4_scratch.b0[w],
            2 => s.d4_scratch.b2[w] | s.d4_scratch.b1[w],
            3 => s.d4_scratch.b2[w] | (s.d4_scratch.b1[w] & s.d4_scratch.b0[w]),
            4 => s.d4_scratch.b2[w],
            _ => 0,
        };

        a & b
    }
}

const ZERO_PAIR_CAP: usize = 4096;

#[derive(Debug)]
pub(super) enum ZeroPairs {
    Complete {
        singles: Box<[u32]>,
        pairs: Box<[(u32, u32)]>,
    },
    Stream,
}

impl ZeroPairs {
    fn build(col1: &Col1Map, h: &[u64]) -> Self {
        let sites = &col1.sites;
        let mut reorder = false;

        if !col1.slots_u32.is_empty() {
            for pair in sites.windows(2) {
                let a = h[pair[0] as usize];
                let b = h[pair[1] as usize];
                if a as u32 == b as u32 && a > b {
                    reorder = true;
                    break;
                }
            }
        }

        if !reorder {
            return Self::from_runs(sites, h);
        }

        let mut order = sites.clone();
        let mut tmp = vec![0u32; order.len()];
        for shift in [32u32, 40, 48, 56] {
            let mut pos = [0usize; 256];
            for &q in &order {
                let b = ((h[q as usize] >> shift) & 255) as usize;
                pos[b] += 1;
            }
            let mut sum = 0;
            for p in &mut pos {
                let count = *p;
                *p = sum;
                sum += count;
            }
            for &q in &order {
                let b = ((h[q as usize] >> shift) & 255) as usize;
                tmp[pos[b]] = q;
                pos[b] += 1;
            }
            std::mem::swap(&mut order, &mut tmp);
        }
        Self::from_runs(&order, h)
    }

    fn from_runs(order: &[u32], h: &[u64]) -> Self {
        let mut singles = Vec::new();
        let mut pairs = Vec::new();
        let mut i = 0;

        while i < order.len() {
            let key = h[order[i] as usize];
            let mut end = i + 1;
            while end < order.len() && h[order[end] as usize] == key {
                end += 1;
            }

            let n = end - i;
            if n > ZERO_PAIR_CAP + 1
                || n * (n - 1) / 2 > ZERO_PAIR_CAP - pairs.len()
            {
                return Self::Stream;
            }

            let run = &order[i..end];
            if key == 0 {
                singles.extend_from_slice(run);
            }
            for j in 0..n {
                for &v in &run[j + 1..] {
                    let u = run[j];
                    pairs.push((u.min(v), u.max(v)));
                }
            }
            i = end;
        }

        Self::Complete {
            singles: singles.into_boxed_slice(),
            pairs: pairs.into_boxed_slice(),
        }
    }
}

#[cold]
#[inline(never)]
fn w28_col2<'a>(cell: &'a OnceLock<Option<Col2Map>>, code: &CsrCode) -> Option<&'a Col2Map> {
    cell.get_or_init(|| Col2Map::build(&code.col_syn_hash)).as_ref()
}

macro_rules! a3_w28_tier {
    ($module:ident $(, $feat:literal)?) => {
        #[allow(unused_unsafe)]
        mod $module {
            use super::*;

            enum W28Out {
                Hit(Witness),
                Empty,
                Defer,
            }

            struct Ctx<'a> {
                col1: &'a Col1Map,
                col2: Option<&'a Col2Map>,
                code: &'a CsrCode,
                odd_prefix: usize,
                even: bool,
                d_cap: usize,
                probes: u32,
                credits: u32,
                pack_enabled: bool,
            }

            impl<'a> Ctx<'a> {
                #[inline(always)]
                fn parity_ok(&self, total_added: usize) -> bool {
                    !self.even || (total_added & 1) == self.odd_prefix
                }

                #[inline(always)]
                fn charge(&mut self, n: u32) -> bool {
                    if self.credits < n {
                        self.credits = 0;
                        false
                    } else {
                        self.credits -= n;
                        true
                    }
                }

                #[inline(always)]
                fn charge_probe(&mut self) -> bool {
                    if self.probes == 0 || self.credits == 0 {
                        self.probes = 0;
                        self.credits = 0;
                        false
                    } else {
                        self.probes -= 1;
                        self.credits -= 1;
                        true
                    }
                }
            }

            #[inline(always)]
            fn mask_has(mask: &[u64], q: usize) -> bool {
                ((unsafe { *mask.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0
            }

            #[inline(always)]
            fn min_unsat_free(code: &CsrCode, state: &SearchState) -> (usize, usize) {
                let mut best = usize::MAX;
                let mut min_deg = usize::MAX;
                let row_deg = |row: usize| -> usize {
                    if code.single_word_checks {
                        state.avail_word(code, row).count_ones() as usize
                    } else {
                        let mut d = 0usize;
                        for &u_u32 in code.hr(row) {
                            if mask_has(&state.free_mask, u_u32 as usize) {
                                d += 1;
                            }
                        }
                        d
                    }
                };
                if code.m_words <= 64 {
                    let mut ne = state.syn_nonempty;
                    while ne != 0 {
                        let wi = ne.trailing_zeros() as usize;
                        ne &= ne - 1;
                        let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                        let base = wi << 6;
                        while bits != 0 {
                            let row = base + (bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                            let d = row_deg(row);
                            if d < min_deg {
                                min_deg = d;
                                best = row;
                                if d == 0 {
                                    return (best, 0);
                                }
                            }
                        }
                    }
                } else {
                    for wi in 0..code.m_words {
                        let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                        let base = wi << 6;
                        while bits != 0 {
                            let row = base + (bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                            let d = row_deg(row);
                            if d < min_deg {
                                min_deg = d;
                                best = row;
                                if d == 0 {
                                    return (best, 0);
                                }
                            }
                        }
                    }
                }
                (best, min_deg)
            }

            #[inline(always)]
            fn dom_has(dom: &[u64], q: usize) -> bool {
                ((unsafe { *dom.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0
            }

            /// `#692/#696`: Zero-alloc lockstep maintenance of `state.available_{u8,u16,u64}` with `dom`
            /// so `min_unsat_row` is `1 POPCNT` and `collect_row_sites` walks only live `av` bits!
            /// Every `dom_clear` is undone by `dom_set` on ALL `Hit`/`Empty`/`Defer` exits.
            #[inline(always)]
            fn dom_write(
                code: &CsrCode,
                state: &mut SearchState,
                dom: &mut [u64],
                q: usize,
                live: bool,
            ) {
                let bit = 1u64 << (q & 63);
                let w = unsafe { dom.get_unchecked_mut(q >> 6) };
                if ((*w & bit) != 0) == live {
                    return;
                }
                *w ^= bit;
                if code.single_word_checks {
                    if code.has_avail_u8 {
                        let avail8 = &mut state.available_u8;
                        for &packed in code.vc_packed(q) {
                            unsafe {
                                *avail8.get_unchecked_mut((packed >> 6) as usize) ^=
                                    1u8 << (packed & 63);
                            }
                        }
                    } else if code.has_avail_u16 {
                        let avail16 = &mut state.available_u16;
                        for &packed in code.vc_packed(q) {
                            unsafe {
                                *avail16.get_unchecked_mut((packed >> 6) as usize) ^=
                                    1u16 << (packed & 63);
                            }
                        }
                    } else {
                        let avail = &mut state.available;
                        for &packed in code.vc_packed(q) {
                            unsafe {
                                *avail.get_unchecked_mut((packed >> 6) as usize) ^=
                                    1u64 << (packed & 63);
                            }
                        }
                    }
                }
            }

            #[inline(always)]
            fn dom_clear(code: &CsrCode, state: &mut SearchState, dom: &mut [u64], q: usize) {
                dom_write(code, state, dom, q, false);
            }

            #[inline(always)]
            fn dom_set(code: &CsrCode, state: &mut SearchState, dom: &mut [u64], q: usize) {
                dom_write(code, state, dom, q, true);
            }

            #[inline(always)]
            fn row_deg_dom(code: &CsrCode, state: &SearchState, dom: &[u64], row: usize) -> usize {
                if code.single_word_checks {
                    state.avail_word(code, row).count_ones() as usize
                } else {
                    let mut d = 0usize;
                    for &u_u32 in code.hr(row) {
                        if dom_has(dom, u_u32 as usize) {
                            d += 1;
                        }
                    }
                    d
                }
            }

            #[inline(always)]
            fn min_unsat_row(code: &CsrCode, state: &SearchState, dom: &[u64]) -> (usize, usize) {
                let mut best = usize::MAX;
                let mut min_deg = usize::MAX;
                if code.m_words <= 64 {
                    let mut ne = state.syn_nonempty;
                    while ne != 0 {
                        let wi = ne.trailing_zeros() as usize;
                        ne &= ne - 1;
                        let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                        let base = wi << 6;
                        while bits != 0 {
                            let row = base + (bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                            let d = row_deg_dom(code, state, dom, row);
                            if d < min_deg {
                                min_deg = d;
                                best = row;
                                if d == 0 {
                                    return (best, 0);
                                }
                            }
                        }
                    }
                } else {
                    for wi in 0..code.m_words {
                        let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                        let base = wi << 6;
                        while bits != 0 {
                            let row = base + (bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                            let d = row_deg_dom(code, state, dom, row);
                            if d < min_deg {
                                min_deg = d;
                                best = row;
                                if d == 0 {
                                    return (best, 0);
                                }
                            }
                        }
                    }
                }
                (best, min_deg)
            }

            #[inline(always)]
            fn collect_row_sites(
                code: &CsrCode,
                state: &SearchState,
                row: usize,
                dom: &[u64],
                out: &mut [usize],
                cap: usize,
            ) -> Option<usize> {
                if code.single_word_checks {
                    let mut av = state.avail_word(code, row);
                    let len = av.count_ones() as usize;
                    if len > cap {
                        return None;
                    }
                    if code.has_u16_hr {
                        let hr = code.hr_u16(row);
                        for slot in &mut out[..len] {
                            let idx = av.trailing_zeros() as usize;
                            av &= av - 1;
                            *slot = unsafe { *hr.get_unchecked(idx) } as usize;
                        }
                    } else {
                        let hr = code.hr(row);
                        for slot in &mut out[..len] {
                            let idx = av.trailing_zeros() as usize;
                            av &= av - 1;
                            *slot = unsafe { *hr.get_unchecked(idx) } as usize;
                        }
                    }
                    Some(len)
                } else {
                    let mut len = 0usize;
                    for &u_u32 in code.hr(row) {
                        let u = u_u32 as usize;
                        if dom_has(dom, u) {
                            if len == cap {
                                return None;
                            }
                            out[len] = u;
                            len += 1;
                        }
                    }
                    Some(len)
                }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn split_pack<W>(
                rows: &mut [PackRow],
                hashes: &[u64],
                cur_hash: u64,
                mut debit: impl FnMut() -> bool,
                mut verify: impl FnMut(&[usize]) -> Option<W>,
            ) -> PackResult<W> {
                let n = rows.len();
                debug_assert!((3..=PACK_ROWS).contains(&n));

                // Stable on ties. At most `PACK_ROWS = 9` rows.
                for i in 1..n {
                    let mut j = i;
                    while j != 0 && rows[j].len < rows[j - 1].len {
                        rows.swap(j - 1, j);
                        j -= 1;
                    }
                }
                let p = n / 2;
                let (left, right) = rows.split_at(p);
                let mut heads = [0u16; BUCKETS];
                let mut records = [MaybeUninit::<LeftRecord>::uninit(); LEFT_MAX];
                let mut count = 0usize;
                let mut a = Half::first(left, hashes);

                loop {
                    if count == LEFT_MAX {
                        return PackResult::Defer;
                    }
                    let Some(slot) = find_bucket(a.hash, &heads, &records, &mut debit) else {
                        return PackResult::Defer;
                    };
                    let mut ls = [0u16; 4];
                    ls[..p].copy_from_slice(&a.sites[..p]);
                    records[count].write(LeftRecord {
                        hash: a.hash,
                        sites: ls,
                        next: heads[slot],
                    });
                    count += 1;
                    heads[slot] = count as u16;
                    if !a.advance(left, hashes) {
                        break;
                    }
                }

                let mut b = Half::first(right, hashes);
                let mut tuple = [0usize; PACK_ROWS];
                loop {
                    let Some(slot) =
                        find_bucket(cur_hash ^ b.hash, &heads, &records, &mut debit)
                    else {
                        return PackResult::Defer;
                    };
                    let mut link = heads[slot];
                    if link != 0 {
                        for (dst, &q) in tuple[p..n].iter_mut().zip(&b.sites[..n - p]) {
                            *dst = q as usize;
                        }
                    }
                    while link != 0 {
                        if !debit() {
                            return PackResult::Defer;
                        }
                        let record = unsafe { records[link as usize - 1].assume_init_ref() };
                        for (dst, &q) in tuple[..p].iter_mut().zip(&record.sites[..p]) {
                            *dst = q as usize;
                        }
                        if let Some(witness) = verify(&tuple[..n]) {
                            return PackResult::Hit(witness);
                        }
                        link = record.next;
                    }
                    if !b.advance(right, hashes) {
                        return PackResult::Empty;
                    }
                }
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn try_tight_pack(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &[u64],
                picked: &mut [usize; 11],
                k: usize,
                left: usize,
                cur_hash: u64,
                c_star: usize,
                d_min: usize,
            ) -> PackResult<Witness> {
                let code = ctx.code;
                if !(3..=PACK_ROWS).contains(&left)
                    || d_min > PACK_DEG
                    || code.n > 64 * PACK_WORDS
                    || code.n_words > PACK_WORDS
                    || dom.len() < code.n_words
                    || state.sw <= 0
                    || (state.sw as usize) < left
                {
                    return PackResult::Loose;
                }

                let mut pack = Packing::new();
                if c_star != usize::MAX
                    && pack.try_add_row_bounded(code, state, dom, c_star, left, 1, PACK_DEG)
                {
                    return PackResult::Empty;
                }

                // 2-pass small-degree-first greedy scan (`c_star` -> `deg <= 5` -> `deg 6..=10`).
                for &(min_d, max_d) in &[(1usize, 5usize), (6usize, PACK_DEG)] {
                    if code.m_words <= 64 {
                        let mut ne = state.syn_nonempty;
                        while ne != 0 {
                            let wi = ne.trailing_zeros() as usize;
                            ne &= ne - 1;
                            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                            let base = wi << 6;
                            while bits != 0 {
                                let row = base + (bits.trailing_zeros() as usize);
                                bits &= bits - 1;
                                if row == c_star {
                                    continue;
                                }
                                if pack.try_add_row_bounded(
                                    code, state, dom, row, left, min_d, max_d,
                                ) {
                                    return PackResult::Empty;
                                }
                            }
                        }
                    } else {
                        for wi in 0..code.m_words {
                            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                            let base = wi << 6;
                            while bits != 0 {
                                let row = base + (bits.trailing_zeros() as usize);
                                bits &= bits - 1;
                                if row == c_star {
                                    continue;
                                }
                                if pack.try_add_row_bounded(
                                    code, state, dom, row, left, min_d, max_d,
                                ) {
                                    return PackResult::Empty;
                                }
                            }
                        }
                    }
                }

                if pack.len != left {
                    return PackResult::Loose;
                }
                if !ctx.parity_ok(k + left) {
                    // Exact packing proves NO completion of weight `< left` exists.
                    return PackResult::Empty;
                }
                if k + left > picked.len() {
                    return PackResult::Loose;
                }

                // Stable sort `pack.rows[..left]` by `.len` ascending & zero-credit size pre-check.
                let rows = &mut pack.rows[..left];
                for i in 1..left {
                    let mut j = i;
                    while j != 0 && rows[j].len < rows[j - 1].len {
                        rows.swap(j - 1, j);
                        j -= 1;
                    }
                }
                let p = left / 2;
                let left_prod = rows[..p]
                    .iter()
                    .fold(1usize, |acc, r| acc.saturating_mul(r.len));
                let right_prod = rows[p..left]
                    .iter()
                    .fold(1usize, |acc, r| acc.saturating_mul(r.len));
                if left_prod > LEFT_MAX || right_prod > RIGHT_MAX {
                    return PackResult::Loose;
                }

                unsafe {
                    split_pack(
                        rows,
                        &code.col_syn_hash,
                        cur_hash,
                        || ctx.charge(1),
                        |tuple| {
                            picked[k..k + left].copy_from_slice(tuple);
                            verify_suffix(
                                state,
                                &picked[..k + left],
                                k,
                                |s, q| flip_syndrome_only(code, s, q),
                                |s, all| {
                                    if s.sw == 0 {
                                        try_nontrivial_witness(code, s, all)
                                    } else {
                                        None
                                    }
                                },
                            )
                        },
                    )
                }
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn probe_tail_le2(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &[u64],
                cur_hash: u64,
                picked: &mut [usize; 11],
                k: usize,
                left: usize,
                root: Option<(usize, usize)>,
            ) -> W28Out {
                let code = ctx.code;
                let col1 = ctx.col1;
                let sw = state.sw as usize;
                // Tail size 1: query `Col1Map(cur_hash)` (`cur_hash == 0` when `sw == 0`).
                if left >= 1 && ctx.parity_ok(k + 1) && sw <= code.max_deg {
                    if !ctx.charge_probe() {
                        return W28Out::Defer;
                    }
                    for &u_u32 in col1.lookup(cur_hash) {
                        if !ctx.charge(1) {
                            return W28Out::Defer;
                        }
                        let u = u_u32 as usize;
                        if dom_has(dom, u) && exact_syndrome_eq_col(code, state, u) {
                            picked[k] = u;
                            if let Some(wit) = try_nontrivial_witness(code, state, &picked[..=k]) {
                                return W28Out::Hit(wit);
                            }
                        }
                    }
                }

                // Tail size 2: query `Col2Map(cur_hash)` when `n <= 2048`, else Large-n `Col1Map`.
                if left >= 2 && ctx.parity_ok(k + 2) && sw <= 2 * code.max_deg {
                    if let Some(col2) = ctx.col2 {
                        if !ctx.charge_probe() {
                            return W28Out::Defer;
                        }
                        for &packed in col2.lookup(cur_hash) {
                            if !ctx.charge(1) {
                                return W28Out::Defer;
                            }
                            let u = (packed >> 16) as usize;
                            let v = (packed & 0xFFFF) as usize;
                            if u == v || !dom_has(dom, u) || !dom_has(dom, v) {
                                continue;
                            }
                            let ph = unsafe {
                                *code.col_syn_hash.get_unchecked(u)
                                    ^ *code.col_syn_hash.get_unchecked(v)
                            };
                            if ph == cur_hash && exact_syndrome_eq_pair(code, state, u, v) {
                                picked[k] = u;
                                picked[k + 1] = v;
                                if let Some(wit) =
                                    try_nontrivial_witness(code, state, &picked[..k + 2])
                                {
                                    return W28Out::Hit(wit);
                                }
                            }
                        }
                    } else if sw > 0 {
                        // Large-n nonzero residual: anchor on min-deg unsat row, probe `Col1Map`.
                        let (c_star, d_min) =
                            root.unwrap_or_else(|| min_unsat_row(code, state, dom));
                        if d_min == 0 || c_star == usize::MAX {
                            return W28Out::Empty;
                        }
                        let mut anchor_sites = [0usize; 64];
                        let Some(a_len) =
                            collect_row_sites(code, state, c_star, dom, &mut anchor_sites, 64)
                        else {
                            return W28Out::Defer;
                        };
                        for &u in &anchor_sites[..a_len] {
                            if !ctx.charge_probe() {
                                return W28Out::Defer;
                            }
                            let target =
                                cur_hash ^ unsafe { *code.col_syn_hash.get_unchecked(u) };
                            for &v_u32 in col1.lookup(target) {
                                if !ctx.charge(1) {
                                    return W28Out::Defer;
                                }
                                let v = v_u32 as usize;
                                if v != u
                                    && dom_has(dom, v)
                                    && exact_syndrome_eq_pair(code, state, u, v)
                                {
                                    picked[k] = u;
                                    picked[k + 1] = v;
                                    if let Some(wit) =
                                        try_nontrivial_witness(code, state, &picked[..k + 2])
                                    {
                                        return W28Out::Hit(wit);
                                    }
                                }
                            }
                        }
                    } else {
                        // Large-n zero residual (`sw == 0`): stream `u in dom`, query equal-column `v > u`.
                        for (wi, &word) in dom.iter().enumerate() {
                            let mut m = word;
                            let base = wi << 6;
                            while m != 0 {
                                let u = base + (m.trailing_zeros() as usize);
                                m &= m - 1;
                                if !ctx.charge_probe() {
                                    return W28Out::Defer;
                                }
                                let hu = unsafe { *code.col_syn_hash.get_unchecked(u) };
                                for &v_u32 in col1.lookup(hu) {
                                    if !ctx.charge(1) {
                                        return W28Out::Defer;
                                    }
                                    let v = v_u32 as usize;
                                    if v > u
                                        && dom_has(dom, v)
                                        && exact_syndrome_eq_pair(code, state, u, v)
                                    {
                                        picked[k] = u;
                                        picked[k + 1] = v;
                                        if let Some(wit) =
                                            try_nontrivial_witness(code, state, &picked[..k + 2])
                                        {
                                            return W28Out::Hit(wit);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                W28Out::Empty
            }

            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn pack_jump_dfs(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &mut [u64],
                cur_hash: u64,
                picked: &mut [usize; 11],
                k: usize,
                left: usize,
                pack_sites: &[[usize; 6]; 6],
                pack_degs: &[usize; 6],
                pack_len: usize,
                ri: usize,
            ) -> W28Out {
                if ri == pack_len {
                    return unsafe { visit(ctx, state, dom, cur_hash, picked, k, left, None) };
                }
                let deg = pack_degs[ri];
                let sites = &pack_sites[ri][..deg];
                for idx in 0..deg {
                    if !ctx.charge(1) {
                        for &prev in &sites[..idx] {
                            dom_set(ctx.code, state, dom, prev);
                        }
                        return W28Out::Defer;
                    }
                    let s = sites[idx];
                    // First-site rule: clear `s` and keep earlier `sites[..idx]` cleared;
                    // later sites `sites[idx + 1..]` stay LIVE in `dom` (`#563` #4)!
                    dom_clear(ctx.code, state, dom, s);
                    picked[k] = s;
                    let next_h = cur_hash ^ unsafe { *ctx.code.col_syn_hash.get_unchecked(s) };
                    flip_syndrome_only(ctx.code, state, s);
                    let out = unsafe {
                        pack_jump_dfs(
                            ctx,
                            state,
                            dom,
                            next_h,
                            picked,
                            k + 1,
                            left - 1,
                            pack_sites,
                            pack_degs,
                            pack_len,
                            ri + 1,
                        )
                    };
                    flip_syndrome_only(ctx.code, state, s);
                    match out {
                        W28Out::Empty => {}
                        other => {
                            for &prev in &sites[..=idx] {
                                dom_set(ctx.code, state, dom, prev);
                            }
                            return other;
                        }
                    }
                }
                for &prev in sites {
                    dom_set(ctx.code, state, dom, prev);
                }
                W28Out::Empty
            }

            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn visit(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &mut [u64],
                cur_hash: u64,
                picked: &mut [usize; 11],
                k: usize,
                left: usize,
                root: Option<(usize, usize)>,
            ) -> W28Out {
                if !ctx.charge(1) {
                    return W28Out::Defer;
                }
                let code = ctx.code;
                if (state.sw as usize) > left * code.max_deg {
                    return W28Out::Empty;
                }

                if state.sw == 0 {
                    if ctx.parity_ok(k) {
                        if let Some(wit) = try_nontrivial_witness(code, state, &picked[..k]) {
                            return W28Out::Hit(wit);
                        }
                    }
                    if left == 0 {
                        return W28Out::Empty;
                    }
                    if left <= 2 {
                        return probe_tail_le2(ctx, state, dom, 0, picked, k, left, None);
                    }
                    // `#563` #4 (`sw == 0` & `left >= 3`): count eligible sites up to 9.
                    let mut elig = [0usize; 8];
                    let mut elig_len = 0usize;
                    let mut over_cap = false;
                    'scan_dom: for (wi, &word) in dom.iter().enumerate() {
                        let mut m = word;
                        let base = wi << 6;
                        while m != 0 {
                            let q = base + (m.trailing_zeros() as usize);
                            m &= m - 1;
                            if elig_len == 8 {
                                over_cap = true;
                                break 'scan_dom;
                            }
                            elig[elig_len] = q;
                            elig_len += 1;
                        }
                    }
                    if elig_len == 0 {
                        return W28Out::Empty;
                    }
                    if over_cap {
                        // Check fast tail <= 2 for a witness hit, then MUST return `Defer` (NEVER `Empty`)!
                        if let W28Out::Hit(wit) =
                            probe_tail_le2(ctx, state, dom, 0, picked, k, 2, None)
                        {
                            return W28Out::Hit(wit);
                        }
                        return W28Out::Defer;
                    }
                    for idx in 0..elig_len {
                        let s = elig[idx];
                        dom_clear(code, state, dom, s);
                        picked[k] = s;
                        let next_h = unsafe { *code.col_syn_hash.get_unchecked(s) };
                        flip_syndrome_only(code, state, s);
                        let out =
                            unsafe { visit(ctx, state, dom, next_h, picked, k + 1, left - 1, None) };
                        flip_syndrome_only(code, state, s);
                        match out {
                            W28Out::Empty => {}
                            other => {
                                for &prev in &elig[..=idx] {
                                    dom_set(code, state, dom, prev);
                                }
                                return other;
                            }
                        }
                    }
                    for &prev in &elig[..elig_len] {
                        dom_set(code, state, dom, prev);
                    }
                    return W28Out::Empty;
                }

                if left == 0 {
                    return W28Out::Empty;
                }
                if left <= 2 {
                    return probe_tail_le2(ctx, state, dom, cur_hash, picked, k, left, root);
                }

                let (c_star, d_min) = root.unwrap_or_else(|| min_unsat_row(code, state, dom));
                if d_min == 0 || c_star == usize::MAX {
                    return W28Out::Empty;
                }

                // Astra Max `#101` opt-in `+a3pm` Tight-Pack MITM closer (`0.000%` drift when off).
                if ctx.pack_enabled {
                    match try_tight_pack(
                        ctx, state, dom, picked, k, left, cur_hash, c_star, d_min,
                    ) {
                        PackResult::Hit(wit) => return W28Out::Hit(wit),
                        PackResult::Empty => return W28Out::Empty,
                        PackResult::Defer => return W28Out::Defer,
                        PackResult::Loose => {}
                    }
                }

                // Opportunistic exact disjoint-packing lower bound & jump (`out_w28_3 §1`).
                if code.single_word_checks && code.m_words <= 64 && d_min <= ctx.d_cap.min(6) {
                    let mut pack_sites = [[0usize; 6]; 6];
                    let mut pack_degs = [0usize; 6];
                    let mut pack_len = 0usize;
                    let mut used_sites = [0usize; 64];
                    let mut used_cnt = 0usize;
                    let mut prod_deg = 1usize;

                    let mut try_add_row = |row: usize,
                                           pack_sites: &mut [[usize; 6]; 6],
                                           pack_degs: &mut [usize; 6],
                                           pack_len: &mut usize,
                                           used_sites: &mut [usize; 64],
                                           used_cnt: &mut usize,
                                           prod_deg: &mut usize|
                     -> bool {
                        let mut tmp = [0usize; 6];
                        let Some(len) = collect_row_sites(code, state, row, dom, &mut tmp, 6)
                        else {
                            return false;
                        };
                        if len == 0 || len > ctx.d_cap.min(6) {
                            return false;
                        }
                        for &u in &tmp[..len] {
                            if used_sites[..*used_cnt].contains(&u) {
                                return false;
                            }
                        }
                        if *used_cnt + len > 64 {
                            return false;
                        }
                        for &u in &tmp[..len] {
                            used_sites[*used_cnt] = u;
                            *used_cnt += 1;
                        }
                        if *pack_len < 6 {
                            pack_sites[*pack_len][..len].copy_from_slice(&tmp[..len]);
                            pack_degs[*pack_len] = len;
                        }
                        *pack_len += 1;
                        *prod_deg = prod_deg.saturating_mul(len);
                        true
                    };

                    if try_add_row(
                        c_star,
                        &mut pack_sites,
                        &mut pack_degs,
                        &mut pack_len,
                        &mut used_sites,
                        &mut used_cnt,
                        &mut prod_deg,
                    ) {
                        let mut ne = state.syn_nonempty;
                        'pack_scan: while ne != 0 {
                            let wi = ne.trailing_zeros() as usize;
                            ne &= ne - 1;
                            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                            let base = wi << 6;
                            while bits != 0 {
                                let row = base + (bits.trailing_zeros() as usize);
                                bits &= bits - 1;
                                if row == c_star {
                                    continue;
                                }
                                if try_add_row(
                                    row,
                                    &mut pack_sites,
                                    &mut pack_degs,
                                    &mut pack_len,
                                    &mut used_sites,
                                    &mut used_cnt,
                                    &mut prod_deg,
                                ) {
                                    if pack_len > left {
                                        return W28Out::Empty;
                                    }
                                    if pack_len == 6 {
                                        break 'pack_scan;
                                    }
                                }
                            }
                        }
                        if pack_len > left {
                            return W28Out::Empty;
                        }
                        if pack_len >= 2 && left - pack_len <= 2 && prod_deg <= 32 {
                            return unsafe {
                                pack_jump_dfs(
                                    ctx,
                                    state,
                                    dom,
                                    cur_hash,
                                    picked,
                                    k,
                                    left,
                                    &pack_sites,
                                    &pack_degs,
                                    pack_len,
                                    0,
                                )
                            };
                        }
                    }
                }

                if d_min > ctx.d_cap {
                    return W28Out::Defer;
                }
                let mut sites = [0usize; 8];
                let Some(s_len) =
                    collect_row_sites(code, state, c_star, dom, &mut sites, ctx.d_cap.min(8))
                else {
                    return W28Out::Defer;
                };
                for idx in 0..s_len {
                    let s = sites[idx];
                    dom_clear(code, state, dom, s);
                    picked[k] = s;
                    let next_h = cur_hash ^ unsafe { *code.col_syn_hash.get_unchecked(s) };
                    flip_syndrome_only(code, state, s);
                    let out =
                        unsafe { visit(ctx, state, dom, next_h, picked, k + 1, left - 1, None) };
                    flip_syndrome_only(code, state, s);
                    match out {
                        W28Out::Empty => {}
                        other => {
                            for &prev in &sites[..=idx] {
                                dom_set(code, state, dom, prev);
                            }
                            return other;
                        }
                    }
                }
                for &prev in &sites[..s_len] {
                    dom_set(code, state, dom, prev);
                }
                W28Out::Empty
            }

            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn core(
                col1: &Col1Map,
                col2_opt: Option<&Col2Map>,
                code: &CsrCode,
                state: &mut SearchState,
                dom: &mut [u64],
                odd_prefix: usize,
                even: bool,
                limit: usize,
                d_cap: usize,
                q_cap: u32,
                root: Option<(usize, usize)>,
                pack_enabled: bool,
            ) -> PruneDecision {
                let mut ctx = Ctx {
                    col1,
                    col2: col2_opt,
                    code,
                    odd_prefix,
                    even,
                    d_cap,
                    probes: q_cap,
                    credits: q_cap.saturating_mul(64),
                    pack_enabled,
                };
                let mut picked = [0usize; 11];
                let syn_hash = state.syn_hash;
                let out = unsafe { visit(&mut ctx, state, dom, syn_hash, &mut picked, 0, limit, root) };
                debug_assert_eq!(&dom[..code.n_words], &state.free_mask[..code.n_words]);
                match out {
                    W28Out::Hit(wit) => PruneDecision::Witness(wit),
                    W28Out::Empty => PruneDecision::Prune(PruneReason::Custom),
                    W28Out::Defer => PruneDecision::Continue,
                }
            }

            #[cold]
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn entry(
                col1: &Col1Map,
                col2_cell: &OnceLock<Option<Col2Map>>,
                code: &CsrCode,
                state: &mut SearchState,
                wt: usize,
                budget: usize,
                is_post: bool,
                fast_stage2: bool,
                pack_mitm: bool,
            ) -> PruneDecision {
                if state.sw <= 0 || !(4..=9).contains(&budget) {
                    return PruneDecision::Continue;
                }
                let odd_prefix = wt & 1;
                let even = code.parity.even;
                let drop_top = even && ((odd_prefix ^ (budget & 1)) != 0);
                let limit = budget - usize::from(drop_top);
                if limit == 0 || (state.sw as usize) > limit * code.max_deg {
                    return PruneDecision::Prune(PruneReason::Custom);
                }

                let (d_cap, q_cap): (usize, u32) = if fast_stage2 && budget >= 6 {
                    if !is_post {
                        return PruneDecision::Continue;
                    }
                    match budget {
                        6 => (4, 256),
                        7 => (3, 512),
                        8 => (3, 768),
                        _ => (2, 1024),
                    }
                } else if !is_post {
                    match budget {
                        4 => (4, 32),
                        5 => (4, 128),
                        6 => (4, 512),
                        7 => (3, 512),
                        8 => (3, 1536),
                        _ => (2, 256),
                    }
                } else {
                    match budget {
                        4 => (6, 128),
                        5 => (6, 512),
                        6 => (5, 2048),
                        7 => (5, 8192),
                        8 => (4, 8192),
                        _ => (4, 32768),
                    }
                };

                let nw = code.n_words;
                let root = min_unsat_free(code, state);
                let d0 = root.1;
                if d0 == 0 {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                let pack_enabled = pack_mitm && is_post;
                let sw = state.sw as usize;
                let check_high_degree_pack = pack_enabled
                    && code.n <= 64 * PACK_WORDS
                    && code.n_words <= PACK_WORDS
                    && d0 <= PACK_DEG
                    && (3..=PACK_ROWS).contains(&limit)
                    && sw >= limit;
                if limit >= 3 && d0 > d_cap && !check_high_degree_pack {
                    return PruneDecision::Continue;
                }
                if !is_post && !(d0 <= d_cap && (sw <= 2 * code.max_deg || d0 <= 2)) {
                    return PruneDecision::Continue;
                }

                let mut dom = std::mem::take(&mut state.w28_a3_dom);
                if dom.len() < nw {
                    dom.resize(nw, 0);
                }
                dom[..nw].copy_from_slice(&state.free_mask[..nw]);

                let col2_opt = col2_cell
                    .get_or_init(|| Col2Map::build(&code.col_syn_hash))
                    .as_ref();
                let dec = unsafe {
                    core(
                        col1,
                        col2_opt,
                        code,
                        state,
                        &mut dom[..nw],
                        odd_prefix,
                        even,
                        limit,
                        d_cap,
                        q_cap,
                        Some(root),
                        pack_enabled,
                    )
                };
                state.w28_a3_dom = dom;
                dec
            }

            // ================================================================
            // Wave 29 BB-Track #7 (`+bba3d2`, `Theorem BB-A3Dual.1` & `BB-ZeroPairs.1`)
            // 100% closure-free inside `#[target_feature]` tier module!
            // ================================================================

            #[inline(always)]
            fn bb_root_write(
                code: &CsrCode,
                s: &mut SearchState,
                dom: &mut [u64],
                threshold: DualSlack,
                restore: bool,
            ) {
                if threshold == DualSlack::ZERO {
                    return;
                }
                for w in 0..code.n_words {
                    let mut bits = s.free_mask[w] & !threshold.eligible_word(s, w);
                    while bits != 0 {
                        let q = (w << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        dom_write(code, s, dom, q, restore);
                    }
                }
            }

            #[inline(always)]
            fn bb_verify_tuple(
                code: &CsrCode,
                state: &mut SearchState,
                picked: &mut [usize; 11],
                k: usize,
                tuple: &[usize],
            ) -> Option<Witness> {
                picked[k..k + tuple.len()].copy_from_slice(tuple);
                for &q in tuple {
                    flip_syndrome_only(code, state, q);
                }
                let result = if state.sw == 0 {
                    try_nontrivial_witness(code, state, &picked[..k + tuple.len()])
                } else {
                    None
                };
                for &q in tuple.iter().rev() {
                    flip_syndrome_only(code, state, q);
                }
                result
            }

            #[inline(always)]
            fn find_bucket_bb(
                hash: u64,
                heads: &[u16; BUCKETS],
                records: &[MaybeUninit<LeftRecord>; LEFT_MAX],
                ctx: &mut Ctx<'_>,
            ) -> Option<usize> {
                let mixed = (hash ^ (hash >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let mut slot = (mixed >> (64 - BUCKETS.trailing_zeros())) as usize;
                for _ in 0..BUCKETS {
                    if !ctx.charge(1) {
                        return None;
                    }
                    let head = heads[slot];
                    if head == 0 {
                        return Some(slot);
                    }
                    let first = unsafe { records[head as usize - 1].assume_init_ref() };
                    if first.hash == hash {
                        return Some(slot);
                    }
                    slot = (slot + 1) & (BUCKETS - 1);
                }
                None
            }

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn split_pack_bb(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                picked: &mut [usize; 11],
                k: usize,
                rows: &mut [PackRow],
                hashes: &[u64],
                cur_hash: u64,
            ) -> PackResult<Witness> {
                let n = rows.len();
                debug_assert!((3..=PACK_ROWS).contains(&n));

                for i in 1..n {
                    let mut j = i;
                    while j != 0 && rows[j].len < rows[j - 1].len {
                        rows.swap(j - 1, j);
                        j -= 1;
                    }
                }
                let p = n / 2;
                let (left, right) = rows.split_at(p);
                let mut heads = [0u16; BUCKETS];
                let mut records = [MaybeUninit::<LeftRecord>::uninit(); LEFT_MAX];
                let mut count = 0usize;
                let mut a = Half::first(left, hashes);

                loop {
                    if count == LEFT_MAX {
                        return PackResult::Defer;
                    }
                    let Some(slot) = find_bucket_bb(a.hash, &heads, &records, ctx) else {
                        return PackResult::Defer;
                    };
                    let mut ls = [0u16; 4];
                    ls[..p].copy_from_slice(&a.sites[..p]);
                    records[count].write(LeftRecord {
                        hash: a.hash,
                        sites: ls,
                        next: heads[slot],
                    });
                    count += 1;
                    heads[slot] = count as u16;
                    if !a.advance(left, hashes) {
                        break;
                    }
                }

                let mut b = Half::first(right, hashes);
                let mut tuple = [0usize; PACK_ROWS];
                loop {
                    let Some(slot) = find_bucket_bb(cur_hash ^ b.hash, &heads, &records, ctx)
                    else {
                        return PackResult::Defer;
                    };
                    let mut link = heads[slot];
                    if link != 0 {
                        for idx in 0..(n - p) {
                            tuple[p + idx] = b.sites[idx] as usize;
                        }
                    }
                    while link != 0 {
                        if !ctx.charge(1) {
                            return PackResult::Defer;
                        }
                        let record = unsafe { records[link as usize - 1].assume_init_ref() };
                        for idx in 0..p {
                            tuple[idx] = record.sites[idx] as usize;
                        }
                        if let Some(witness) =
                            bb_verify_tuple(ctx.code, state, picked, k, &tuple[..n])
                        {
                            return PackResult::Hit(witness);
                        }
                        link = record.next;
                    }
                    if !b.advance(right, hashes) {
                        return PackResult::Empty;
                    }
                }
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn try_tight_pack_bb(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &[u64],
                picked: &mut [usize; 11],
                k: usize,
                left: usize,
                cur_hash: u64,
                c_star: usize,
                d_min: usize,
                rem: DualSlack,
            ) -> PackResult<Witness> {
                let code = ctx.code;
                if !(3..=PACK_ROWS).contains(&left)
                    || d_min > PACK_DEG
                    || code.n > 64 * PACK_WORDS
                    || code.n_words > PACK_WORDS
                    || dom.len() < code.n_words
                    || state.sw <= 0
                    || (state.sw as usize) < left
                {
                    return PackResult::Loose;
                }

                let mut pack = Packing::new();
                if c_star != usize::MAX
                    && pack.try_add_row_bounded(code, state, dom, c_star, left, 1, PACK_DEG)
                {
                    return PackResult::Empty;
                }

                for &(min_d, max_d) in &[(1usize, 5usize), (6usize, PACK_DEG)] {
                    if code.m_words <= 64 {
                        let mut ne = state.syn_nonempty;
                        while ne != 0 {
                            let wi = ne.trailing_zeros() as usize;
                            ne &= ne - 1;
                            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                            let base = wi << 6;
                            while bits != 0 {
                                let row = base + (bits.trailing_zeros() as usize);
                                bits &= bits - 1;
                                if row == c_star {
                                    continue;
                                }
                                if pack.try_add_row_bounded(
                                    code, state, dom, row, left, min_d, max_d,
                                ) {
                                    return PackResult::Empty;
                                }
                            }
                        }
                    } else {
                        for wi in 0..code.m_words {
                            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                            let base = wi << 6;
                            while bits != 0 {
                                let row = base + (bits.trailing_zeros() as usize);
                                bits &= bits - 1;
                                if row == c_star {
                                    continue;
                                }
                                if pack.try_add_row_bounded(
                                    code, state, dom, row, left, min_d, max_d,
                                ) {
                                    return PackResult::Empty;
                                }
                            }
                        }
                    }
                }

                if pack.len != left {
                    return PackResult::Loose;
                }
                if !ctx.parity_ok(k + left) {
                    return PackResult::Empty;
                }
                if k + left > picked.len() {
                    return PackResult::Loose;
                }

                if rem.threshold(left) != DualSlack::ZERO {
                    for row in &mut pack.rows[..left] {
                        let mut n = 0;
                        for i in 0..row.len {
                            let q = row.sites[i];
                            if rem.after(state, q as usize).fits(left - 1) {
                                row.sites[n] = q;
                                n += 1;
                            }
                        }
                        if n == 0 {
                            return PackResult::Empty;
                        }
                        row.len = n;
                    }
                }

                let rows = &mut pack.rows[..left];
                for i in 1..left {
                    let mut j = i;
                    while j != 0 && rows[j].len < rows[j - 1].len {
                        rows.swap(j - 1, j);
                        j -= 1;
                    }
                }
                let p = left / 2;
                let mut left_prod = 1usize;
                for r in &rows[..p] {
                    left_prod = left_prod.saturating_mul(r.len);
                }
                let mut right_prod = 1usize;
                for r in &rows[p..left] {
                    right_prod = right_prod.saturating_mul(r.len);
                }
                if left_prod > LEFT_MAX || right_prod > RIGHT_MAX {
                    return PackResult::Loose;
                }

                unsafe {
                    split_pack_bb(ctx, state, picked, k, rows, &code.col_syn_hash, cur_hash)
                }
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn bb_pair(
                code: &CsrCode,
                state: &mut SearchState,
                dom: &[u64],
                hash: u64,
                picked: &mut [usize; 11],
                k: usize,
                rem: DualSlack,
                u: usize,
                v: usize,
            ) -> Option<Witness> {
                if u == v || !dom_has(dom, u) || !dom_has(dom, v) {
                    return None;
                }
                if code.col_syn_hash[u] ^ code.col_syn_hash[v] != hash {
                    return None;
                }
                if rem.after(state, u).after(state, v) != DualSlack::ZERO {
                    return None;
                }
                if !exact_syndrome_eq_pair(code, state, u, v) {
                    return None;
                }
                picked[k] = u;
                picked[k + 1] = v;
                try_nontrivial_witness(code, state, &picked[..k + 2])
            }

            #[inline(always)]
            fn bb_anchors(
                code: &CsrCode,
                state: &SearchState,
                dom: &[u64],
                root: Option<(usize, usize)>,
                rem: DualSlack,
                out: &mut [usize; 64],
            ) -> Option<usize> {
                let (row, d) = match root {
                    Some(value) => value,
                    None => min_unsat_row(code, state, dom),
                };
                if row == usize::MAX || d == 0 {
                    return Some(0);
                }
                let n = collect_row_sites(code, state, row, dom, out, 64)?;
                let mut count = 0;
                for i in 0..n {
                    let q = out[i];
                    if rem.after(state, q).fits(1) {
                        out[count] = q;
                        count += 1;
                    }
                }
                Some(count)
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn bb_anchor_pairs(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &[u64],
                hash: u64,
                picked: &mut [usize; 11],
                k: usize,
                rem: DualSlack,
                anchors: &[usize],
            ) -> W28Out {
                let code = ctx.code;
                let col1 = ctx.col1;
                for &u in anchors {
                    if !ctx.charge_probe() {
                        return W28Out::Defer;
                    }
                    for &v in col1.lookup(hash ^ code.col_syn_hash[u]) {
                        if !ctx.charge(1) {
                            return W28Out::Defer;
                        }
                        if let Some(w) =
                            bb_pair(code, state, dom, hash, picked, k, rem, u, v as usize)
                        {
                            return W28Out::Hit(w);
                        }
                    }
                }
                W28Out::Empty
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn probe_tail_bb(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &[u64],
                hash: u64,
                picked: &mut [usize; 11],
                k: usize,
                left: usize,
                root: Option<(usize, usize)>,
                rem: DualSlack,
                zero: Option<&ZeroPairs>,
            ) -> W28Out {
                let code = ctx.code;
                let col1 = ctx.col1;
                let sw = state.sw as usize;

                let indexed = match zero {
                    Some(ZeroPairs::Complete { singles, pairs })
                        if sw == 0 && ctx.col2.is_none() =>
                    {
                        debug_assert_eq!(hash, 0);
                        Some((singles.as_ref(), pairs.as_ref()))
                    }
                    _ => None,
                };

                if left >= 1 && ctx.parity_ok(k + 1) && sw <= code.max_deg && rem.fits(1) {
                    let candidates = match indexed {
                        Some((singles, _)) => {
                            if !singles.is_empty() && !ctx.charge_probe() {
                                return W28Out::Defer;
                            }
                            singles
                        }
                        None => {
                            if !ctx.charge_probe() {
                                return W28Out::Defer;
                            }
                            col1.lookup(hash)
                        }
                    };
                    for &u in candidates {
                        if !ctx.charge(1) {
                            return W28Out::Defer;
                        }
                        let u = u as usize;
                        if dom_has(dom, u)
                            && code.col_syn_hash[u] == hash
                            && rem.after(state, u) == DualSlack::ZERO
                            && exact_syndrome_eq_col(code, state, u)
                        {
                            picked[k] = u;
                            if let Some(w) = try_nontrivial_witness(code, state, &picked[..=k]) {
                                return W28Out::Hit(w);
                            }
                        }
                    }
                }

                if left < 2 || !ctx.parity_ok(k + 2) || sw > 2 * code.max_deg || !rem.fits(2) {
                    return W28Out::Empty;
                }

                if let Some((_, pairs)) = indexed {
                    if !pairs.is_empty() && !ctx.charge_probe() {
                        return W28Out::Defer;
                    }
                    for &(u, v) in pairs {
                        if !ctx.charge(1) {
                            return W28Out::Defer;
                        }
                        if let Some(w) = bb_pair(
                            code, state, dom, hash, picked, k, rem, u as usize, v as usize,
                        ) {
                            return W28Out::Hit(w);
                        }
                    }
                    return W28Out::Empty;
                }

                if let Some(col2) = ctx.col2 {
                    if !ctx.charge_probe() {
                        return W28Out::Defer;
                    }
                    let bucket = col2.lookup(hash);
                    for &p in bucket {
                        if !ctx.charge(1) {
                            return W28Out::Defer;
                        }
                        let u = (p >> 16) as usize;
                        let v = (p & 0xffff) as usize;
                        if let Some(w) = bb_pair(code, state, dom, hash, picked, k, rem, u, v) {
                            return W28Out::Hit(w);
                        }
                    }
                    return W28Out::Empty;
                }

                if sw != 0 {
                    let mut anchors = [0usize; 64];
                    let Some(n) = bb_anchors(code, state, dom, root, rem, &mut anchors) else {
                        return W28Out::Defer;
                    };
                    return bb_anchor_pairs(ctx, state, dom, hash, picked, k, rem, &anchors[..n]);
                }

                for (w, &word) in dom.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let u = (w << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if !ctx.charge_probe() {
                            return W28Out::Defer;
                        }
                        for &v in col1.lookup(code.col_syn_hash[u]) {
                            if !ctx.charge(1) {
                                return W28Out::Defer;
                            }
                            let v = v as usize;
                            if v > u {
                                if let Some(wit) =
                                    bb_pair(code, state, dom, hash, picked, k, rem, u, v)
                                {
                                    return W28Out::Hit(wit);
                                }
                            }
                        }
                    }
                }
                W28Out::Empty
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn try_add_jump_row_bb(
                code: &CsrCode,
                state: &SearchState,
                dom: &[u64],
                max_deg_cap: usize,
                row: usize,
                pack_sites: &mut [[usize; 6]; 6],
                pack_degs: &mut [usize; 6],
                pack_len: &mut usize,
                used_sites: &mut [usize; 64],
                used_cnt: &mut usize,
                prod_deg: &mut usize,
            ) -> bool {
                let mut tmp = [0usize; 6];
                let Some(len) = collect_row_sites(code, state, row, dom, &mut tmp, 6) else {
                    return false;
                };
                if len == 0 || len > max_deg_cap {
                    return false;
                }
                for &u in &tmp[..len] {
                    if used_sites[..*used_cnt].contains(&u) {
                        return false;
                    }
                }
                if *used_cnt + len > 64 {
                    return false;
                }
                for &u in &tmp[..len] {
                    used_sites[*used_cnt] = u;
                    *used_cnt += 1;
                }
                if *pack_len < 6 {
                    pack_sites[*pack_len][..len].copy_from_slice(&tmp[..len]);
                    pack_degs[*pack_len] = len;
                }
                *pack_len += 1;
                *prod_deg = prod_deg.saturating_mul(len);
                true
            }

            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn pack_jump_dfs_bb(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &mut [u64],
                cur_hash: u64,
                picked: &mut [usize; 11],
                k: usize,
                left: usize,
                pack_sites: &[[usize; 6]; 6],
                pack_degs: &[usize; 6],
                pack_len: usize,
                ri: usize,
                rem: DualSlack,
                zero: Option<&ZeroPairs>,
            ) -> W28Out {
                if ri == pack_len {
                    return unsafe {
                        visit_bb(ctx, state, dom, cur_hash, picked, k, left, None, rem, zero)
                    };
                }
                let deg = pack_degs[ri];
                let sites = &pack_sites[ri][..deg];
                for idx in 0..deg {
                    if !ctx.charge(1) {
                        for &prev in &sites[..idx] {
                            dom_set(ctx.code, state, dom, prev);
                        }
                        return W28Out::Defer;
                    }
                    let s = sites[idx];
                    let next = rem.after(state, s);
                    dom_clear(ctx.code, state, dom, s);
                    if !next.fits(left - 1) {
                        continue;
                    }
                    picked[k] = s;
                    let next_h = cur_hash ^ unsafe { *ctx.code.col_syn_hash.get_unchecked(s) };
                    flip_syndrome_only(ctx.code, state, s);
                    let out = unsafe {
                        pack_jump_dfs_bb(
                            ctx,
                            state,
                            dom,
                            next_h,
                            picked,
                            k + 1,
                            left - 1,
                            pack_sites,
                            pack_degs,
                            pack_len,
                            ri + 1,
                            next,
                            zero,
                        )
                    };
                    flip_syndrome_only(ctx.code, state, s);
                    match out {
                        W28Out::Empty => {}
                        other => {
                            for &prev in &sites[..=idx] {
                                dom_set(ctx.code, state, dom, prev);
                            }
                            return other;
                        }
                    }
                }
                for &prev in sites {
                    dom_set(ctx.code, state, dom, prev);
                }
                W28Out::Empty
            }

            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn visit_bb(
                ctx: &mut Ctx<'_>,
                state: &mut SearchState,
                dom: &mut [u64],
                cur_hash: u64,
                picked: &mut [usize; 11],
                k: usize,
                left: usize,
                root: Option<(usize, usize)>,
                rem: DualSlack,
                zero: Option<&ZeroPairs>,
            ) -> W28Out {
                if !rem.fits(left) {
                    return W28Out::Empty;
                }
                debug_assert!(state.sw != 0 || rem == DualSlack::ZERO);
                if !ctx.charge(1) {
                    return W28Out::Defer;
                }
                let code = ctx.code;
                if (state.sw as usize) > left * code.max_deg {
                    return W28Out::Empty;
                }

                if state.sw == 0 {
                    if ctx.parity_ok(k) {
                        if let Some(wit) = try_nontrivial_witness(code, state, &picked[..k]) {
                            return W28Out::Hit(wit);
                        }
                    }
                    if left == 0 {
                        return W28Out::Empty;
                    }
                    if left <= 2 {
                        return probe_tail_bb(
                            ctx, state, dom, 0, picked, k, left, None, DualSlack::ZERO, zero,
                        );
                    }
                    let mut elig = [0usize; 8];
                    let mut elig_len = 0usize;
                    let mut over_cap = false;
                    'scan_dom: for (wi, &word) in dom.iter().enumerate() {
                        let mut m = word;
                        let base = wi << 6;
                        while m != 0 {
                            let q = base + (m.trailing_zeros() as usize);
                            m &= m - 1;
                            if elig_len == 8 {
                                over_cap = true;
                                break 'scan_dom;
                            }
                            elig[elig_len] = q;
                            elig_len += 1;
                        }
                    }
                    if elig_len == 0 {
                        return W28Out::Empty;
                    }
                    if over_cap {
                        if let W28Out::Hit(wit) = probe_tail_bb(
                            ctx, state, dom, 0, picked, k, 2, None, DualSlack::ZERO, zero,
                        ) {
                            return W28Out::Hit(wit);
                        }
                        return W28Out::Defer;
                    }
                    for idx in 0..elig_len {
                        let s = elig[idx];
                        dom_clear(code, state, dom, s);
                        picked[k] = s;
                        let next_h = unsafe { *code.col_syn_hash.get_unchecked(s) };
                        flip_syndrome_only(code, state, s);
                        let out = unsafe {
                            visit_bb(
                                ctx, state, dom, next_h, picked, k + 1, left - 1, None,
                                DualSlack::ZERO, zero,
                            )
                        };
                        flip_syndrome_only(code, state, s);
                        match out {
                            W28Out::Empty => {}
                            other => {
                                for &prev in &elig[..=idx] {
                                    dom_set(code, state, dom, prev);
                                }
                                return other;
                            }
                        }
                    }
                    for &prev in &elig[..elig_len] {
                        dom_set(code, state, dom, prev);
                    }
                    return W28Out::Empty;
                }

                if left == 0 {
                    return W28Out::Empty;
                }
                if left <= 2 {
                    return probe_tail_bb(
                        ctx, state, dom, cur_hash, picked, k, left, root, rem, zero,
                    );
                }

                let (c_star, d_min) = match root {
                    Some(value) => value,
                    None => min_unsat_row(code, state, dom),
                };
                if d_min == 0 || c_star == usize::MAX {
                    return W28Out::Empty;
                }

                if ctx.pack_enabled {
                    match try_tight_pack_bb(
                        ctx, state, dom, picked, k, left, cur_hash, c_star, d_min, rem,
                    ) {
                        PackResult::Hit(wit) => return W28Out::Hit(wit),
                        PackResult::Empty => return W28Out::Empty,
                        PackResult::Defer => return W28Out::Defer,
                        PackResult::Loose => {}
                    }
                }

                if code.single_word_checks && code.m_words <= 64 && d_min <= ctx.d_cap.min(6) {
                    let mut pack_sites = [[0usize; 6]; 6];
                    let mut pack_degs = [0usize; 6];
                    let mut pack_len = 0usize;
                    let mut used_sites = [0usize; 64];
                    let mut used_cnt = 0usize;
                    let mut prod_deg = 1usize;
                    let max_deg_cap = ctx.d_cap.min(6);

                    if try_add_jump_row_bb(
                        code,
                        state,
                        dom,
                        max_deg_cap,
                        c_star,
                        &mut pack_sites,
                        &mut pack_degs,
                        &mut pack_len,
                        &mut used_sites,
                        &mut used_cnt,
                        &mut prod_deg,
                    ) {
                        let mut ne = state.syn_nonempty;
                        'pack_scan: while ne != 0 {
                            let wi = ne.trailing_zeros() as usize;
                            ne &= ne - 1;
                            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                            let base = wi << 6;
                            while bits != 0 {
                                let row = base + (bits.trailing_zeros() as usize);
                                bits &= bits - 1;
                                if row == c_star {
                                    continue;
                                }
                                if try_add_jump_row_bb(
                                    code,
                                    state,
                                    dom,
                                    max_deg_cap,
                                    row,
                                    &mut pack_sites,
                                    &mut pack_degs,
                                    &mut pack_len,
                                    &mut used_sites,
                                    &mut used_cnt,
                                    &mut prod_deg,
                                ) {
                                    if pack_len > left {
                                        return W28Out::Empty;
                                    }
                                    if pack_len == 6 {
                                        break 'pack_scan;
                                    }
                                }
                            }
                        }
                        if pack_len > left {
                            return W28Out::Empty;
                        }
                        if pack_len >= 2 && left - pack_len <= 2 && prod_deg <= 32 {
                            return unsafe {
                                pack_jump_dfs_bb(
                                    ctx,
                                    state,
                                    dom,
                                    cur_hash,
                                    picked,
                                    k,
                                    left,
                                    &pack_sites,
                                    &pack_degs,
                                    pack_len,
                                    0,
                                    rem,
                                    zero,
                                )
                            };
                        }
                    }
                }

                let mut sites = [0usize; 8];
                let cap = ctx.d_cap.min(sites.len());
                let threshold = rem.threshold(left);
                let s_len = if threshold == DualSlack::ZERO {
                    if d_min > cap {
                        return W28Out::Defer;
                    }
                    match collect_row_sites(code, state, c_star, dom, &mut sites, cap) {
                        Some(n) => n,
                        None => return W28Out::Defer,
                    }
                } else {
                    let mut n = 0;
                    for &site in code.hr(c_star) {
                        let q = site as usize;
                        let bit = 1u64 << (q & 63);
                        if dom[q >> 6] & bit == 0
                            || threshold.eligible_word(state, q >> 6) & bit == 0
                        {
                            continue;
                        }
                        if n == cap {
                            return W28Out::Defer;
                        }
                        sites[n] = q;
                        n += 1;
                    }
                    n
                };
                for idx in 0..s_len {
                    let s = sites[idx];
                    let next = rem.after(state, s);
                    dom_clear(code, state, dom, s);
                    if !next.fits(left - 1) {
                        continue;
                    }
                    picked[k] = s;
                    let next_h = cur_hash ^ unsafe { *code.col_syn_hash.get_unchecked(s) };
                    flip_syndrome_only(code, state, s);
                    let out = unsafe {
                        visit_bb(ctx, state, dom, next_h, picked, k + 1, left - 1, None, next, zero)
                    };
                    flip_syndrome_only(code, state, s);
                    match out {
                        W28Out::Empty => {}
                        other => {
                            for &prev in &sites[..=idx] {
                                dom_set(code, state, dom, prev);
                            }
                            return other;
                        }
                    }
                }
                for &prev in &sites[..s_len] {
                    dom_set(code, state, dom, prev);
                }
                W28Out::Empty
            }

            #[cold]
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn entry_bb(
                col1: &Col1Map,
                col2_cell: &OnceLock<Option<Col2Map>>,
                code: &CsrCode,
                state: &mut SearchState,
                wt: usize,
                budget: usize,
                is_post: bool,
                fast_stage2: bool,
                pack_mitm: bool,
                pure: CurrentPure,
                zero: Option<&ZeroPairs>,
            ) -> PruneDecision {
                if !is_post {
                    return unsafe {
                        entry(
                            col1, col2_cell, code, state, wt, budget, false, fast_stage2, pack_mitm,
                        )
                    };
                }
                if state.sw <= 0 || !(4..=9).contains(&budget) {
                    return PruneDecision::Continue;
                }

                let odd_prefix = wt & 1;
                let even = code.parity.even;
                let drop_top = even && odd_prefix != (budget & 1);
                let limit = budget - usize::from(drop_top);
                let sw = state.sw as usize;

                if limit == 0 || sw > limit * code.max_deg {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                let Some(rem) = DualSlack::root(state, limit, pure) else {
                    return PruneDecision::Prune(PruneReason::Custom);
                };

                let (d_cap, q_cap): (usize, u32) = match (fast_stage2, budget) {
                    (true, 6) => (4, 256),
                    (true, 7) => (3, 512),
                    (true, 8) => (3, 768),
                    (true, 9) => (2, 1024),
                    (_, 4) => (6, 128),
                    (_, 5) => (6, 512),
                    (_, 6) => (5, 2048),
                    (_, 7) => (5, 8192),
                    (_, 8) => (4, 8192),
                    _ => (4, 32768),
                };

                let nw = code.n_words;
                let mut buf = std::mem::take(&mut state.w28_a3_dom);
                if buf.len() < nw {
                    buf.resize(nw, 0);
                }
                let dom = &mut buf[..nw];
                dom.copy_from_slice(&state.free_mask[..nw]);

                let threshold = rem.threshold(limit);
                bb_root_write(code, state, dom, threshold, false);

                let root = min_unsat_row(code, state, dom);
                let d0 = root.1;
                let high_pack = pack_mitm
                    && code.n <= 64 * PACK_WORDS
                    && nw <= PACK_WORDS
                    && d0 <= PACK_DEG
                    && (3..=PACK_ROWS).contains(&limit)
                    && sw >= limit;

                let out = if d0 == 0 {
                    W28Out::Empty
                } else if limit >= 3 && d0 > d_cap && !high_pack {
                    W28Out::Defer
                } else {
                    let col2 = if code.n > W28_COL2_N_CAP {
                        None
                    } else {
                        w28_col2(col2_cell, code)
                    };
                    let mut ctx = Ctx {
                        col1,
                        col2,
                        code,
                        odd_prefix,
                        even,
                        d_cap,
                        probes: q_cap,
                        credits: q_cap.saturating_mul(64),
                        pack_enabled: pack_mitm,
                    };
                    let mut picked = [0usize; 11];
                    let hash = state.syn_hash;
                    unsafe {
                        visit_bb(
                            &mut ctx, state, dom, hash, &mut picked, 0, limit, Some(root), rem,
                            zero,
                        )
                    }
                };

                #[cfg(debug_assertions)]
                for w in 0..nw {
                    debug_assert_eq!(dom[w], state.free_mask[w] & threshold.eligible_word(state, w));
                }
                bb_root_write(code, state, dom, threshold, true);
                debug_assert_eq!(dom, &state.free_mask[..nw]);
                state.w28_a3_dom = buf;

                match out {
                    W28Out::Hit(w) => PruneDecision::Witness(w),
                    W28Out::Empty => PruneDecision::Prune(PruneReason::Custom),
                    W28Out::Defer => PruneDecision::Continue,
                }
            }

            #[cfg(test)]
            #[allow(clippy::too_many_arguments)]
            pub(super) unsafe fn test_probe_zero_tail_bb(
                col1: &Col1Map,
                code: &CsrCode,
                state: &mut SearchState,
                dom: &mut [u64],
                left: usize,
                zero: Option<&ZeroPairs>,
            ) -> (u8, u32) {
                let mut ctx = Ctx {
                    col1,
                    col2: None,
                    code,
                    odd_prefix: 0,
                    even: code.parity.even,
                    d_cap: 4,
                    probes: 64,
                    credits: 4096,
                    pack_enabled: false,
                };
                let mut picked = [0usize; 11];
                let out = unsafe {
                    visit_bb(&mut ctx, state, dom, 0, &mut picked, 0, left, None, DualSlack::ZERO, zero)
                };
                let tag = match out {
                    W28Out::Hit(_) => 1,
                    W28Out::Empty => 2,
                    W28Out::Defer => 3,
                };
                (tag, 64 - ctx.probes)
            }
        }
    };
}

a3_w28_tier!(a3_w28_scalar);
#[cfg(target_arch = "x86_64")]
a3_w28_tier!(a3_w28_popcnt, "popcnt");
#[cfg(target_arch = "x86_64")]
a3_w28_tier!(a3_w28_bmi, "popcnt,bmi1,bmi2");
#[cfg(target_arch = "x86_64")]
a3_w28_tier!(a3_w28_avx2, "avx2,bmi1,bmi2,popcnt");
#[cfg(target_arch = "x86_64")]
a3_w28_tier!(
    a3_w28_avx512,
    "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt"
);

impl<const MAX_B: usize, const RUN_PRE: bool> SearchProtocol for A3Protocol<MAX_B, RUN_PRE> {
    const HOOK_PRE_BOUND: bool = RUN_PRE;
    const HOOK_PRE_DUAL: bool = MAX_B >= 3;
    const HOOK_POST_BOUND: bool = MAX_B >= 3;

    #[inline(always)]
    fn name(&self) -> &'static str {
        if MAX_B >= 3 {
            "A3-3"
        } else {
            "A3-2"
        }
    }

    #[inline(always)]
    fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        if !RUN_PRE {
            return PruneDecision::Continue;
        }
        let b = *budget;
        if b == 0 || b > 2 || b > MAX_B || state.sw <= 0 {
            return PruneDecision::Continue;
        }

        let syn_hash = state.syn_hash;

        if b == 1 {
            if !(code.parity.even && (*wt % 2 == 0)) {
                if let Some(w) = self.solve_b1(code, state, syn_hash) {
                    return PruneDecision::Witness(w);
                }
            }
            return PruneDecision::Prune(PruneReason::Custom);
        }

        if !(code.parity.even && (*wt % 2 == 0)) {
            if let Some(w) = self.solve_b1(code, state, syn_hash) {
                return PruneDecision::Witness(w);
            }
        }
        if !(code.parity.even && (*wt % 2 == 1)) {
            if let Some(w) = self.solve_b2(code, state, syn_hash) {
                return PruneDecision::Witness(w);
            }
        }
        PruneDecision::Prune(PruneReason::Custom)
    }

    /// Wave 5.5 (`#138` #4, Cond W5-HW-2, Cond W5.5-4): early `budget == 3` short-circuit right
    /// after check bucketing (`minavail <= 5`) — solves in `~150 ns` instead of `3,500–6,000 ns`!
    #[inline(always)]
    fn pre_dual(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        if MAX_B < 3 || *budget != 3 || state.sw <= 0 {
            return PruneDecision::Continue;
        }
        let c1 = state.best_check;
        if c1 == usize::MAX || !state.unsatisfied(c1) || state.minavail > 5 {
            return PruneDecision::Continue;
        }
        self.solve_b3_core(code, state, *wt, c1, 5, false)
    }

    #[inline(always)]
    fn post_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        _unsat_count: usize,
    ) -> PruneDecision {
        // Wave 6 (`Cond W6-HW-2`): solve surviving `budget == 3` nodes in-place up to `max_d1 = 32`
        // (eliminates `budget == 3` branching, DfsFrame push, option sort, and child flip_add!).
        if MAX_B < 3 || *budget != 3 || state.sw <= 0 {
            return PruneDecision::Continue;
        }
        let c1 = state.best_check;
        if c1 == usize::MAX || !state.unsatisfied(c1) {
            return PruneDecision::Continue;
        }
        self.solve_b3_core(code, state, *wt, c1, 32, state.u_alive_valid)
    }
}

#[cfg(test)]
mod w28_col2_tests {
    use super::*;
    use crate::state::SearchState;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_prob(n: usize, checks: Vec<BitVec>, stabilizers: Vec<BitVec>) -> SectorProblem {
        SectorProblem {
            label: "w28_col2_test".into(),
            sector: Sector::X,
            n,
            checks,
            stabilizers,
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        }
    }

    #[test]
    fn w28_col2_stabilizer_prefix_and_large_dom_defer() {
        let n = 4;
        let checks = vec![
            BitVec::from_support(n, &[0, 1]).unwrap(),
            BitVec::from_support(n, &[2, 3]).unwrap(),
        ];
        let stabs = vec![BitVec::from_support(n, &[0, 1]).unwrap()];
        let prob = mk_prob(n, checks, stabs);
        let code = CsrCode::from_sector_problem(&prob).expect("csr");
        let a3 = A3Protocol::<3, false>::build(&code);
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);

        let dec = a3.solve_w28_bicheck_col2_mitm(&code, &mut st, 1, 4, true, false, false);
        match dec {
            PruneDecision::Witness(w) => {
                assert_eq!(w.weight, 4);
                assert_eq!(w.support, vec![0, 1, 2, 3]);
            }
            other => panic!("expected Witness {{0,1,2,3}}, got {other:?}"),
        }
        assert_eq!(st.sw, 1);

        let mut dom = st.free_mask[..code.n_words].to_vec();
        let dec2 = a3.solve_w28_core(&code, &mut st, &mut dom, None, 1, false, 4, 6, 128, None);
        assert!(matches!(dec2, PruneDecision::Witness(_)));

        let n2 = 14;
        let checks2 = vec![
            BitVec::from_support(n2, &[0, 1]).unwrap(),
            BitVec::from_support(n2, &[2, 3, 4]).unwrap(),
            BitVec::from_support(n2, &[3, 4, 5]).unwrap(),
            BitVec::from_support(n2, &[2, 5]).unwrap(),
        ];
        let stabs2 = vec![BitVec::from_support(n2, &[0, 1]).unwrap()];
        let prob2 = mk_prob(n2, checks2, stabs2);
        let code2 = CsrCode::from_sector_problem(&prob2).expect("csr2");
        let a3_2 = A3Protocol::<3, false>::build(&code2);
        let mut st2 = SearchState::new(&code2, 8);
        st2.block_site(&code2, 0);
        st2.flip_add(&code2, 0, false);
        let dec3 = a3_2.solve_w28_bicheck_col2_mitm(&code2, &mut st2, 1, 5, true, false, false);
        assert!(
            !matches!(dec3, PruneDecision::Prune(_)),
            "must never Prune when sw==0 with left>=3 and |D|>8"
        );
    }

    #[test]
    fn w28_col2_disjoint_packing_keeps_later_sites_live() {
        // Unique completion of S={6} with weight <= 4 is y={0,1,2,5} (uses 3 sites of r0!),
        // while the only other completion {3,4,7,8,9} has weight 5 > 4.
        let n = 10;
        let checks = vec![
            BitVec::from_support(n, &[0, 1, 2, 3, 6]).unwrap(),
            BitVec::from_support(n, &[4, 5, 6]).unwrap(),
            BitVec::from_support(n, &[0, 2]).unwrap(),
            BitVec::from_support(n, &[1, 2]).unwrap(),
            BitVec::from_support(n, &[0, 5]).unwrap(),
            BitVec::from_support(n, &[3, 4]).unwrap(),
            BitVec::from_support(n, &[3, 7]).unwrap(),
            BitVec::from_support(n, &[3, 8]).unwrap(),
            BitVec::from_support(n, &[3, 9]).unwrap(),
        ];
        let prob = mk_prob(n, checks, Vec::new());
        let code = CsrCode::from_sector_problem(&prob).expect("csr");
        let a3 = A3Protocol::<3, false>::build(&code);
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 6);
        st.flip_add(&code, 6, false);

        let dec = a3.solve_w28_bicheck_col2_mitm(&code, &mut st, 1, 4, true, false, false);
        match dec {
            PruneDecision::Witness(w) => {
                assert_eq!(w.support, vec![0, 1, 2, 5, 6]);
            }
            other => panic!("expected Witness {{0,1,2,5,6}}, got {other:?}"),
        }
        assert_eq!(st.sw, 2);
    }

    #[test]
    fn w28_col2_avail_lockstep_u8_u16_u64_and_fast_stage2() {
        // Exercise `has_avail_u8` (`w<=8`), `has_avail_u16` (`w=10`), and `available` (`w=18`),
        // asserting bit-exact restoration of `available*`, `syndrome`, and `free_mask` on ALL exits.
        for &(n, wide_row) in &[
            (10usize, &[0, 1, 2, 3, 6][..]),
            (12usize, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9][..]),
            (
                20usize,
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17][..],
            ),
        ] {
            let checks = vec![
                BitVec::from_support(n, wide_row).unwrap(),
                BitVec::from_support(n, &[0, 1, 2]).unwrap(),
                BitVec::from_support(n, &[1, 3, 4]).unwrap(),
                BitVec::from_support(n, &[2, 4, 5]).unwrap(),
            ];
            let prob = mk_prob(n, checks, Vec::new());
            let code = CsrCode::from_sector_problem(&prob).expect("csr");
            let a3 = A3Protocol::<3, false>::build(&code);
            let mut st = SearchState::new(&code, 10);
            st.block_site(&code, 0);
            st.flip_add(&code, 0, false);

            let saved_u8 = st.available_u8.clone();
            let saved_u16 = st.available_u16.clone();
            let saved_u64 = st.available.clone();
            let saved_syn = st.syndrome.clone();
            let saved_free = st.free_mask.clone();

            for &is_post in &[false, true] {
                for &fast_stage2 in &[false, true] {
                    for budget in 4..=9 {
                        let dec = a3.solve_w28_bicheck_col2_mitm(
                            &code,
                            &mut st,
                            1,
                            budget,
                            is_post,
                            fast_stage2,
                            false,
                        );
                        if fast_stage2 && !is_post && budget >= 6 {
                            assert!(matches!(dec, PruneDecision::Continue));
                        }
                        assert_eq!(st.available_u8, saved_u8);
                        assert_eq!(st.available_u16, saved_u16);
                        assert_eq!(st.available, saved_u64);
                        assert_eq!(st.syndrome, saved_syn);
                        assert_eq!(st.free_mask, saved_free);
                    }
                }
            }
        }
    }

    #[test]
    fn solve_w28_pack_mitm_end_to_end_and_state_restore() {
        use crate::simd::{resolve_isa_level, IsaLevel};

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

        // Fixture 1: 7 disjoint degree-6 unsatisfied checks at budget=6 (`d0=6 > d_cap=4` under fast_stage2):
        // `pack_mitm = false` -> Continue; `pack_mitm = true` -> Prune across all supported ISA tiers.
        {
            let n = 43usize;
            let prefix = 42usize;
            let mut checks = Vec::new();
            for r in 0..7 {
                let mut sup: Vec<usize> = (0..6).map(|j| r * 6 + j).collect();
                sup.push(prefix);
                checks.push(BitVec::from_support(n, &sup).unwrap());
            }
            let prob = mk_prob(n, checks, Vec::new());
            let code = CsrCode::from_sector_problem(&prob).expect("csr");
            let a3 = A3Protocol::<3, false>::build(&code);

            for &isa in &tiers {
                let mut st = SearchState::new(&code, 10);
                st.isa_level = isa;
                st.block_site(&code, prefix);
                st.flip_add(&code, prefix, false);

                let saved_u8 = st.available_u8.clone();
                let saved_u16 = st.available_u16.clone();
                let saved_u64 = st.available.clone();
                let saved_syn = st.syndrome.clone();
                let saved_sw = st.sw;
                let saved_ne = st.syn_nonempty;
                let saved_free = st.free_mask.clone();

                let dec_off = a3.solve_w28_bicheck_col2_mitm(&code, &mut st, 1, 6, true, true, false);
                assert!(matches!(dec_off, PruneDecision::Continue));
                let dec_on = a3.solve_w28_bicheck_col2_mitm(&code, &mut st, 1, 6, true, true, true);
                assert!(
                    matches!(dec_on, PruneDecision::Prune(_)),
                    "pack_len=7 > limit=6 must Prune on isa={isa:?}"
                );

                assert_eq!(st.available_u8, saved_u8);
                assert_eq!(st.available_u16, saved_u16);
                assert_eq!(st.available, saved_u64);
                assert_eq!(st.syndrome, saved_syn);
                assert_eq!(st.sw, saved_sw);
                assert_eq!(st.syn_nonempty, saved_ne);
                assert_eq!(st.free_mask, saved_free);
            }
        }

        // Fixture 2: 6 disjoint degree-5 unsatisfied checks at budget=6 (`d0=5 > d_cap=4` under fast_stage2):
        // Two completions `{0,5,10,15,20,25,30}` (`ordinary`) and `{1,5,10,15,20,25,30}` (`alternate`).
        // With `alternate` as a trivial H_Z stabilizer, `+a3pm` MUST skip it and return `Witness(ordinary)`;
        // with both as stabilizers, `+a3pm` MUST return `Prune`; and restore all state bit-identically!
        for &both_trivial in &[false, true] {
            let n = 31usize;
            let prefix = 30usize;
            let mut checks = Vec::new();
            for r in 0..6 {
                let mut sup: Vec<usize> = (0..5).map(|j| r * 5 + j).collect();
                sup.push(prefix);
                checks.push(BitVec::from_support(n, &sup).unwrap());
            }
            // Add private weight-1 checks for every non-ordinary site so only `ordinary` & `alternate` cancel!
            for r in 0..6 {
                for j in 0..5 {
                    let is_ord = j == 0 || (r == 0 && j == 1);
                    if !is_ord {
                        checks.push(BitVec::from_support(n, &[r * 5 + j]).unwrap());
                    }
                }
            }
            let ordinary_sup = vec![0, 5, 10, 15, 20, 25, prefix];
            let alternate_sup = vec![1, 5, 10, 15, 20, 25, prefix];
            let mut stabs = vec![BitVec::from_support(n, &alternate_sup).unwrap()];
            if both_trivial {
                stabs.push(BitVec::from_support(n, &ordinary_sup).unwrap());
            }
            let prob = mk_prob(n, checks, stabs);
            let code = CsrCode::from_sector_problem(&prob).expect("csr");
            let a3 = A3Protocol::<3, false>::build(&code);

            for &isa in &tiers {
                let mut st = SearchState::new(&code, 10);
                st.isa_level = isa;
                st.block_site(&code, prefix);
                st.flip_add(&code, prefix, false);

                let saved_u8 = st.available_u8.clone();
                let saved_u16 = st.available_u16.clone();
                let saved_u64 = st.available.clone();
                let saved_syn = st.syndrome.clone();
                let saved_sw = st.sw;
                let saved_ne = st.syn_nonempty;
                let saved_free = st.free_mask.clone();

                let dec_off = a3.solve_w28_bicheck_col2_mitm(&code, &mut st, 1, 6, true, true, false);
                assert!(matches!(dec_off, PruneDecision::Continue));

                let dec_on = a3.solve_w28_bicheck_col2_mitm(&code, &mut st, 1, 6, true, true, true);
                if both_trivial {
                    assert!(
                        matches!(dec_on, PruneDecision::Prune(_)),
                        "both trivial must Prune on isa={isa:?}"
                    );
                } else {
                    match dec_on {
                        PruneDecision::Witness(w) => {
                            assert_eq!(w.support, ordinary_sup, "isa={isa:?}");
                        }
                        other => panic!("expected Witness(ordinary) on isa={isa:?}, got {other:?}"),
                    }
                }

                assert_eq!(st.available_u8, saved_u8);
                assert_eq!(st.available_u16, saved_u16);
                assert_eq!(st.available, saved_u64);
                assert_eq!(st.syndrome, saved_syn);
                assert_eq!(st.sw, saved_sw);
                assert_eq!(st.syn_nonempty, saved_ne);
                assert_eq!(st.free_mask, saved_free);
            }
        }
    }
}

#[cfg(test)]
mod tight_pack_tests {
    use super::*;

    fn enumerate(
        cols: &[u64],
        first: usize,
        left: usize,
        syndrome: u64,
        support: u64,
        solutions: &mut Vec<u64>,
    ) {
        if syndrome == 0 {
            solutions.push(support);
        }
        if left != 0 {
            for q in first..cols.len() {
                enumerate(
                    cols,
                    q + 1,
                    left - 1,
                    syndrome ^ cols[q],
                    support | (1u64 << q),
                    solutions,
                );
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct SmallState {
        syndrome: u64,
        sw: u32,
        syn_nonempty: u64,
    }

    impl SmallState {
        fn new(syndrome: u64) -> Self {
            Self {
                syndrome,
                sw: syndrome.count_ones(),
                syn_nonempty: u64::from(syndrome != 0),
            }
        }
    }

    #[test]
    fn pack_mitm_completeness_and_trivial_stabilizer_safety() {
        for (left, degree, cap) in [
            (4usize, 7usize, 6usize),
            (5, 7, 6),
            (6, 5, 4),
            (7, 3, 2),
        ] {
            assert!(degree > cap);
            let n = left * degree;
            let syndrome = (1u64 << left) - 1;
            let domain = [(1u64 << n) - 1];
            let mut columns = Vec::new();
            let mut supports = Vec::new();

            // Each group has one ordinary column. Group zero has a second
            // ordinary column. Every other choice introduces a private check.
            for r in 0..left {
                let mut sites = Vec::new();
                for j in 0..degree {
                    let q = r * degree + j;
                    sites.push(q as u32);
                    let private = j != 0 && !(r == 0 && j == 1);
                    let extra = if private { 1u64 << (left + r) } else { 0 };
                    columns.push((1u64 << r) | extra);
                }
                supports.push(sites);
            }

            // Site n is the already-flipped prefix and is outside dom.
            let prefix_bit = 1u64 << n;
            let ordinary = (0..left).fold(prefix_bit, |s, r| s | (1u64 << (r * degree)));
            let alternate = ordinary ^ 3;
            let mut oracle = Vec::new();
            enumerate(&columns, 0, left, syndrome, prefix_bit, &mut oracle);
            oracle.sort_unstable();
            let mut expected = vec![ordinary, alternate];
            expected.sort_unstable();
            assert_eq!(oracle, expected);

            let mut too_many = Packing::new();
            for row in &supports[..left - 1] {
                assert!(!too_many.add_row(row, &domain, left - 1));
            }
            assert!(too_many.add_row(&supports[left - 1], &domain, left - 1));
            assert!(oracle
                .iter()
                .all(|s| (s ^ prefix_bit).count_ones() as usize == left));

            let hashes = vec![0u64; n];
            let run = |both_trivial: bool, credits: usize| {
                let mut pack = Packing::new();
                for row in &supports {
                    assert!(!pack.add_row(row, &domain, left));
                }
                assert_eq!(pack.len, left);

                let original = SmallState::new(syndrome);
                let mut state = original.clone();
                let mut spent = 0;
                let mut trivial_seen = 0;
                let mut false_matches = 0;
                let mut path = [0usize; 11];
                path[0] = n;
                let result = unsafe {
                    a3_w28_scalar::split_pack(
                        &mut pack.rows[..left],
                        &hashes,
                        0,
                        || {
                            if spent == credits {
                                return false;
                            }
                            spent += 1;
                            true
                        },
                        |tuple| {
                            path[1..=left].copy_from_slice(tuple);
                            let result = verify_suffix(
                                &mut state,
                                &path[..=left],
                                1,
                                |s, q| *s = SmallState::new(s.syndrome ^ columns[q]),
                                |s, all| {
                                    if s.sw != 0 {
                                        false_matches += 1;
                                        return None;
                                    }
                                    let support =
                                        all.iter().fold(0u64, |v, &q| v | (1u64 << q));
                                    // Z stabilizer generators are {alternate}, or
                                    // {alternate, ordinary}. Both have Hx*z == 0.
                                    let trivial = support == alternate
                                        || (both_trivial
                                            && (support == ordinary
                                                || support == (ordinary ^ alternate)))
                                        || support == 0;
                                    if trivial {
                                        trivial_seen += 1;
                                        None
                                    } else {
                                        Some(support)
                                    }
                                },
                            );
                            assert_eq!(state, original);
                            result
                        },
                    )
                };
                assert_eq!(state, original);
                (result, spent, trivial_seen, false_matches)
            };

            let (hit, _, trivial_before_hit, false_before_hit) = run(false, usize::MAX);
            assert_eq!(hit, PackResult::Hit(ordinary));
            assert!(trivial_before_hit >= 1);
            assert!(false_before_hit >= 1);

            let (empty, spent, trivial, _) = run(true, usize::MAX);
            assert_eq!(empty, PackResult::Empty);
            assert_eq!(trivial, 2);

            let (defer, _, _, checked) = run(true, spent - 1);
            assert_eq!(defer, PackResult::Defer);
            assert!(checked > 0);
            assert_eq!(run(false, 0).0, PackResult::Defer);
        }
    }
}

#[cfg(test)]
mod bb_zero_tests {
    use super::*;

    fn index(h: &[u64]) -> ZeroPairs {
        ZeroPairs::build(&Col1Map::build(h), h)
    }

    #[test]
    fn compact_key_interleaves_two_equal_full_hashes() {
        let a = (9u64 << 32) | 5;
        let b = (1u64 << 32) | 5;
        let h = [a, b, a, 0, 1u64 << 32];
        let ZeroPairs::Complete { singles, pairs } = index(&h) else {
            panic!("small table overflowed");
        };
        assert_eq!(&*singles, &[3]);
        assert_eq!(&*pairs, &[(0, 2)]);
    }

    #[test]
    fn giant_distinct_full_hashes_with_one_shared_low_key() {
        let h: Vec<u64> = (1..=2880u64).rev().map(|q| (q << 32) | 7).collect();
        let ZeroPairs::Complete { singles, pairs } = index(&h) else {
            panic!("low-key collisions consumed the full-pair cap");
        };
        assert!(singles.is_empty());
        assert!(pairs.is_empty());
    }

    #[test]
    fn pair_cap_is_applied_before_emitting_an_oversize_run() {
        let ZeroPairs::Complete { pairs, .. } = index(&[7; 91]) else {
            panic!("4095 pairs fit");
        };
        assert_eq!(pairs.len(), 4095);
        assert!(matches!(index(&[7; 92]), ZeroPairs::Stream));
    }

    #[test]
    fn wide_map_preserves_site_ids_above_u16_max() {
        let mut h: Vec<u64> = (1..=65_538u64).collect();
        h[65_537] = h[1];
        let ZeroPairs::Complete { pairs, .. } = index(&h) else {
            panic!("one pair fits");
        };
        assert_eq!(&*pairs, &[(1, 65_537)]);
    }
}

#[cfg(test)]
mod bb_dual_tests {
    use super::*;
    use crate::simd::IsaLevel;
    use qedist_core::code::{CSSCode, Sector};
    use qedist_core::lp::SectorProblem;

    const N: usize = 12;
    const ALL: u16 = (1 << N) - 1;

    fn next(seed: &mut u64) -> u16 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*seed >> 32) as u16
    }

    fn syndrome(rows: &[u16], x: u16) -> u16 {
        let mut value = 0;
        for (i, &r) in rows.iter().enumerate() {
            value |= (((r & x).count_ones() & 1) as u16) << i;
        }
        value
    }

    fn witnesses(
        rows: &[u16], z: u16, prefix: u16, free: u16, limit: usize, even: bool,
    ) -> Vec<u16> {
        let mut result = Vec::new();
        let mut x = free;
        loop {
            let v = prefix ^ x;
            if x.count_ones() as usize <= limit
                && syndrome(rows, v) == 0
                && (!even || v.count_ones() & 1 == 0)
                && v != 0
                && v != z
            {
                result.push(x);
            }
            if x == 0 {
                return result;
            }
            x = (x - 1) & free;
        }
    }

    fn certificate(
        rows: &[u16; 3], rhs: u16, free: u16, cap: u8, offset: usize,
    ) -> (u8, [u8; N]) {
        let mut total = 0;
        let mut load = [0u8; N];
        for i in 0..7 {
            let combination = 1 + ((i + offset) % 7) as u16;
            if (rhs & combination).count_ones() & 1 == 0 {
                continue;
            }
            let mut support = 0;
            for (j, &row) in rows.iter().enumerate() {
                if combination & (1 << j) != 0 {
                    support ^= row;
                }
            }
            support &= free;
            if support == 0 {
                continue;
            }
            let mut add = cap;
            for (q, &used) in load.iter().enumerate() {
                if support & (1 << q) != 0 {
                    add = add.min(cap - used);
                }
            }
            total += add;
            for (q, used) in load.iter_mut().enumerate() {
                if support & (1 << q) != 0 {
                    *used += add;
                }
            }
        }
        (total, load)
    }

    #[test]
    fn every_partial_subset_of_every_short_solution_respects_both_bounds() {
        let mut seed = 0x853c_49e6_748f_ea9bu64;
        for case in 0..96 {
            let mut rows = [0u16; 3];
            for (i, row) in rows.iter_mut().enumerate() {
                *row = next(&mut seed) & ALL & !(3 << (2 * i));
            }
            let prefix = next(&mut seed) & ALL & 0x249;
            let free = next(&mut seed) & ALL & !prefix;
            let rhs = syndrome(&rows, prefix);
            let (t2, a) = certificate(&rows, rhs, free, 2, case);
            let (t4, b) = certificate(&rows, rhs, free, 4, case + 3);
            let root = DualSlack { d2: t2, d4: t4 };
            let limit = 3 + case % 5;

            let z = if case % 2 == 0 {
                0
            } else {
                (1..=ALL)
                    .find(|&v| v.count_ones() <= 10 && syndrome(&rows, v) == 0)
                    .unwrap()
            };
            let oracle = witnesses(&rows, z, prefix, free, limit, false);
            let mut survived = Vec::new();

            let mut x = free;
            loop {
                if x.count_ones() as usize <= limit && syndrome(&rows, x) == rhs {
                    let mut p = x;
                    loop {
                        let mut r = root;
                        for q in 0..N {
                            if p & (1 << q) != 0 {
                                r = r.take_load(DualSlack { d2: a[q], d4: b[q] });
                            }
                        }
                        let remaining = x ^ p;
                        assert!(r.fits(remaining.count_ones() as usize));
                        if syndrome(&rows, p) == rhs {
                            assert_eq!(r, DualSlack::ZERO);
                        }
                        for q in 0..N {
                            if remaining & (1 << q) != 0 {
                                let child = r.take_load(DualSlack { d2: a[q], d4: b[q] });
                                assert!(child.fits(limit - p.count_ones() as usize - 1));
                            }
                        }
                        if p == 0 {
                            break;
                        }
                        p = (p - 1) & x;
                    }
                    let v = prefix ^ x;
                    if v != 0 && v != z {
                        survived.push(x);
                    }
                }
                if x == 0 {
                    break;
                }
                x = (x - 1) & free;
            }
            assert_eq!(survived, oracle);
        }
    }

    #[test]
    fn root_degree_wakeup_and_state_restoration_all_tiers() {
        // Six pairs of odd rows: pair i shares free site x_i (0..6) and selected p_i (6..12),
        // plus 4 private free sites per row (12..60). Raw min degree = 5 > d_cap = 4.
        let mut hx = Vec::new();
        for i in 0..6usize {
            let b = 12 + 8 * i;
            hx.push(vec![i, 6 + i, b, b + 1, b + 2, b + 3]);
            hx.push(vec![i, 6 + i, b + 4, b + 5, b + 6, b + 7]);
        }
        let hz_triv: Vec<Vec<usize>> = (0..6).map(|i| vec![i, 6 + i]).collect();
        for (with_z, expect_prune) in [(false, false), (true, true)] {
            let hz = if with_z { hz_triv.as_slice() } else { &[] };
            let css = CSSCode::from_sparse(
                Some("bb7_wakeup".into()), 60, hz, &hx, 1, vec![], None, &[], &[], None,
            )
            .unwrap();
            let prob = SectorProblem::whole(&css, Sector::X, false);
            let code = CsrCode::from_sector_problem(&prob).unwrap();
            let a3 = A3Protocol::<3, false>::build_with_bb(&code, true);
            for isa in [
                IsaLevel::Scalar,
                IsaLevel::Popcnt,
                IsaLevel::PopcntBmi2,
                IsaLevel::Avx2,
                IsaLevel::Avx512Vpopcntdq,
            ] {
                if crate::simd::resolve_isa_level(Some(isa)) != Ok(isa) {
                    continue;
                }
                let mut st = SearchState::new(&code, 16);
                st.isa_level = isa;
                for i in 0..6 {
                    st.flip_add(&code, 6 + i, false);
                }
                st.used_bitboard_d2 = true;
                st.completion_denom = 2;
                st.completion_total = 12;
                st.load_ge1[0] = (1u64 << 60) - 1;
                st.load_ge2[0] = 0b11_1111; // only x_0..x_5 have load 2!

                let snap_av8 = st.available_u8.clone();
                let snap_av16 = st.available_u16.clone();
                let snap_av64 = st.available.clone();
                let snap_syn = st.syndrome.clone();
                let snap_sw = st.sw;
                let snap_hash = st.syn_hash;
                let snap_fm = st.free_mask.clone();

                // Legacy returns Continue at d0=5 > d_cap=4.
                let leg = a3.solve_w28_bicheck_col2_mitm(&code, &mut st, 6, 6, true, true, false);
                assert!(matches!(leg, PruneDecision::Continue));

                // Enabled BB-7 shrinks d0=5 -> d0=1 <= d_cap=4 and closes!
                let dec = a3.solve_w28_bicheck_col2_mitm_bb(
                    &code, &mut st, 6, 6, true, true, false, true,
                );
                if expect_prune {
                    assert!(matches!(dec, PruneDecision::Prune(_)), "isa={isa:?}");
                } else {
                    assert!(matches!(dec, PruneDecision::Witness(_)), "isa={isa:?}");
                }
                assert_eq!(st.available_u8, snap_av8);
                assert_eq!(st.available_u16, snap_av16);
                assert_eq!(st.available, snap_av64);
                assert_eq!(st.syndrome, snap_syn);
                assert_eq!(st.sw, snap_sw);
                assert_eq!(st.syn_hash, snap_hash);
                assert_eq!(st.free_mask, snap_fm);
            }
        }
    }

    #[test]
    fn giant_zero_tail_2880_uses_zero_probes_at_left2_and_defers_at_left3() {
        // 960 disjoint triangles => 2880 sites (> W28_COL2_N_CAP), 0 equal-hash pairs.
        let mut hx = Vec::with_capacity(2880);
        for t in 0..960usize {
            let e = 3 * t;
            hx.push(vec![e, e + 1]);
            hx.push(vec![e + 1, e + 2]);
            hx.push(vec![e + 2, e]);
        }
        let css = CSSCode::from_sparse(
            Some("bb7_2880".into()), 2880, &[], &hx, 1, vec![], None, &[], &[], None,
        )
        .unwrap();
        let prob = SectorProblem::whole(&css, Sector::X, false);
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let a3 = A3Protocol::<3, false>::build_with_bb(&code, true);
        let zero = a3.zero_pairs.as_deref();
        assert!(matches!(zero, Some(ZeroPairs::Complete { singles, pairs }) if singles.is_empty() && pairs.is_empty()));

        let mut st = SearchState::new(&code, 16);
        let mut dom = st.free_mask.clone();
        let (tag2, probes2) = unsafe {
            a3_w28_scalar::test_probe_zero_tail_bb(&a3.col1, &code, &mut st, &mut dom, 2, zero)
        };
        assert_eq!(tag2, 2); // W28Out::Empty
        assert_eq!(probes2, 0);

        let (tag3, probes3) = unsafe {
            a3_w28_scalar::test_probe_zero_tail_bb(&a3.col1, &code, &mut st, &mut dom, 3, zero)
        };
        assert_eq!(tag3, 3); // W28Out::Defer (triangles are weight-3 kernel vectors!)
        assert_eq!(probes3, 0);
    }
}
