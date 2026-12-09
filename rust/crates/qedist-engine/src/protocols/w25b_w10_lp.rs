//! Wave 25B `G02a/c` & `G03b` (`w25b_alg_synthesis_carbon.md §2.4`):
//! - **`W25DerivedHxPairs` (`G02a`)**: Zero-`m`-change static top-`K` short pair-XOR miner for
//!   `max_row in 9..=10` (`|h_r ^ h_s| <= (max_row - 2).min(8)`). Evaluates `unsat(r) ^ unsat(s)`
//!   dynamically on the fly (`0` stale-RHS risk across pushes/restarts/rollbacks, `Fixture 4`!),
//!   performing `odd_action` (0-live conflict / 1-live forced pick) and native `D = 2` `insert_odd2`
//!   witness augmentation without altering `code.m` or `hr_fixed10`!
//! - **`tight_degree3_cut` (`G03b`)**: `O(6 * sw)` exact prefilter for uniform `col_deg == 3 &&
//!   max_row == 6` giant BB codes when `delta = 3 * r - s in {0, 2}`, verifying defect coverage
//!   and `delta == 0` connected-component size divisibility by 3 on the full `free_mask` domain!

use std::collections::{BTreeMap, BinaryHeap};

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{SearchState, Witness};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DerivedPair {
    pub r: u16,
    pub s: u16,
    pub t: u16,
    pub len: u8,
    pub sites: [u16; 16],
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct W25DerivedHxPairs {
    pub active: bool,
    pub pairs: Vec<DerivedPair>,
    pub chk_off: Vec<u32>,
    pub chk_pairs: Vec<u16>,
}

impl W25DerivedHxPairs {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Mine top `K = (2 * m).min(1024)` short pair-XORs strictly on `max_row in 9..=10 && m <= 4096`.
    /// Returns `Self::empty()` (`0 B` heap!) whenever no pairs satisfy `1 <= |h_r ^ h_s| <= cutoff`.
    pub fn mine(code: &CsrCode) -> Self {
        Self::mine_with_limit(code, 4096)
    }

    /// Wave 27 `W27-Z` (`out_w27z §1`): parameterized `max_m` (`<= 5632`) for `w27_p1_wide` wide LP codes!
    pub fn mine_with_limit(code: &CsrCode, max_m: usize) -> Self {
        if !(9..=10).contains(&code.max_row)
            || code.m < 2
            || code.m > max_m.min(5632)
            || code.n > (u16::MAX as usize)
        {
            return Self::empty();
        }
        let cutoff = (code.max_row - 2).min(8);
        let k = (code.m * 2).min(1024);
        let mut heap: BinaryHeap<(u8, u16, u16, [u16; 8])> = BinaryHeap::new();
        let mut tmp = [0u16; 8];

        for r in 0..code.m {
            let a = code.hr(r);
            for s in (r + 1)..code.m {
                let b = code.hr(s);
                if a.len().abs_diff(b.len()) > cutoff {
                    continue;
                }
                let (mut i, mut j, mut d) = (0usize, 0usize, 0usize);
                let mut overflow = false;
                while i < a.len() && j < b.len() {
                    let av = a[i];
                    let bv = b[j];
                    if av < bv {
                        if d >= cutoff {
                            overflow = true;
                            break;
                        }
                        tmp[d] = av as u16;
                        d += 1;
                        i += 1;
                    } else if bv < av {
                        if d >= cutoff {
                            overflow = true;
                            break;
                        }
                        tmp[d] = bv as u16;
                        d += 1;
                        j += 1;
                    } else {
                        i += 1;
                        j += 1;
                    }
                }
                if overflow {
                    continue;
                }
                while i < a.len() {
                    if d >= cutoff {
                        overflow = true;
                        break;
                    }
                    tmp[d] = a[i] as u16;
                    d += 1;
                    i += 1;
                }
                if overflow {
                    continue;
                }
                while j < b.len() {
                    if d >= cutoff {
                        overflow = true;
                        break;
                    }
                    tmp[d] = b[j] as u16;
                    d += 1;
                    j += 1;
                }
                if overflow || d == 0 {
                    continue;
                }
                for slot in &mut tmp[d..8] {
                    *slot = 0;
                }
                let key = (d as u8, r as u16, s as u16, tmp);
                if heap.len() < k {
                    heap.push(key);
                } else if let Some(top) = heap.peek() {
                    if (key.0, key.1, key.2) < (top.0, top.1, top.2) {
                        heap.pop();
                        heap.push(key);
                    }
                }
            }
        }
        if heap.is_empty() {
            return Self::empty();
        }
        let sorted = heap.into_sorted_vec();
        let mut pairs = Vec::with_capacity(sorted.len());
        let mut deg = vec![0u32; code.m];
        for (len, r, s, sites) in sorted {
            deg[r as usize] += 1;
            deg[s as usize] += 1;
            let mut padded = [0u16; 16];
            padded[..8].copy_from_slice(&sites);
            pairs.push(DerivedPair {
                r,
                s,
                t: u16::MAX,
                len,
                sites: padded,
            });
        }
        let mut chk_off = Vec::with_capacity(code.m + 1);
        let mut total = 0u32;
        for &d in &deg {
            chk_off.push(total);
            total += d;
        }
        chk_off.push(total);
        let mut chk_pairs = vec![0u16; total as usize];
        let mut cur = chk_off[..code.m].to_vec();
        for (pi, p) in pairs.iter().enumerate() {
            let pr = cur[p.r as usize] as usize;
            chk_pairs[pr] = pi as u16;
            cur[p.r as usize] += 1;
            let ps = cur[p.s as usize] as usize;
            chk_pairs[ps] = pi as u16;
            cur[p.s as usize] += 1;
        }
        Self {
            active: true,
            pairs,
            chk_off,
            chk_pairs,
        }
    }

    #[inline(always)]
    pub fn pairs_of_check(&self, row: usize) -> &[u16] {
        if !self.active || row + 1 >= self.chk_off.len() {
            return &[];
        }
        let s = self.chk_off[row] as usize;
        let e = self.chk_off[row + 1] as usize;
        &self.chk_pairs[s..e]
    }

    /// Wave 27 `W27-BQ.1` (`out_w27bq §2`): CSR-incidence 2-row (`1..=16`, `ov >= 2`) & 3-row
    /// (`1..=12`, `len3 + 2 <= len2`) derived check miner for `max_row in 8..=10` when legacy
    /// `cutoff = 8` yields `< 64` pairs (preserving `>= 64` LP indices 100% unchanged!).
    pub fn mine_w27(code: &CsrCode, max_m: usize) -> Self {
        if (9..=10).contains(&code.max_row) {
            let base = Self::mine_with_limit(code, max_m);
            if base.pairs.len() >= 64 {
                return base;
            }
        }
        if !(8..=10).contains(&code.max_row)
            || code.m < 2
            || code.m > max_m.min(5632)
            || code.n > usize::from(u16::MAX)
        {
            return Self::empty();
        }

        let mut off = vec![0usize; code.n + 1];
        for r in 0..code.m {
            for &q in code.hr(r) {
                off[q as usize + 1] += 1;
            }
        }
        for q in 0..code.n {
            let prev = off[q];
            off[q + 1] += prev;
        }

        let mut cursor = off[..code.n].to_vec();
        let mut rows = vec![0u16; off[code.n]];
        for r in 0..code.m {
            for &q in code.hr(r) {
                let next = &mut cursor[q as usize];
                rows[*next] = r as u16;
                *next += 1;
            }
        }

        let mut best = W27Best::new((code.m * 2).min(1024));
        let mut seeds: BinaryHeap<(u8, u16, u16, [u16; 16])> = BinaryHeap::new();
        let mut hits = vec![0u8; code.m];
        let mut touched = Vec::with_capacity(code.m);

        for r in 0..code.m {
            let a = code.hr(r);
            w27_hits(
                a.iter().map(|&q| q as usize),
                r as u16,
                &off,
                &rows,
                &mut hits,
                &mut touched,
            );
            for &s in &touched {
                let ov = usize::from(std::mem::take(&mut hits[usize::from(s)]));
                if ov < 2 {
                    continue;
                }
                let b = code.hr(usize::from(s));
                let sum = a.len() + b.len();
                let len = sum - 2 * ov;
                if !(1..=16).contains(&len) || len + 4 > sum {
                    continue;
                }
                let sites = w27_xor_sites(
                    a.iter().map(|&q| q as u16),
                    b.iter().map(|&q| q as u16),
                );
                let seed = (len as u8, r as u16, s, sites);
                if seeds.len() < 256 {
                    seeds.push(seed);
                } else if seed < *seeds.peek().unwrap() {
                    *seeds.peek_mut().unwrap() = seed;
                }
                best.insert(DerivedPair {
                    r: r as u16,
                    s,
                    t: u16::MAX,
                    len: len as u8,
                    sites,
                });
            }
        }

        for (len2, r, s, sites2) in seeds.into_sorted_vec() {
            let pair = &sites2[..usize::from(len2)];
            w27_hits(
                pair.iter().map(|&q| usize::from(q)),
                s,
                &off,
                &rows,
                &mut hits,
                &mut touched,
            );
            for &t in &touched {
                let ov = usize::from(std::mem::take(&mut hits[usize::from(t)]));
                if ov < 2 {
                    continue;
                }
                let c = code.hr(usize::from(t));
                let len3 = pair.len() + c.len() - 2 * ov;
                if !(1..=12).contains(&len3) || len3 + 2 > pair.len() {
                    continue;
                }
                let sites = w27_xor_sites(
                    pair.iter().copied(),
                    c.iter().map(|&q| q as u16),
                );
                best.insert(DerivedPair {
                    r,
                    s,
                    t,
                    len: len3 as u8,
                    sites,
                });
            }
        }
        w27_index(code.m, best)
    }
}

type W27Rank = (u8, u8, u16, u16, u16);
type W27Support = (u8, [u16; 16]);

struct W27Best {
    cap: usize,
    by_support: BTreeMap<W27Support, W27Rank>,
    by_rank: BTreeMap<W27Rank, [u16; 16]>,
}

impl W27Best {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            by_support: BTreeMap::new(),
            by_rank: BTreeMap::new(),
        }
    }

    fn insert(&mut self, p: DerivedPair) {
        let key = (p.len, u8::from(p.t != u16::MAX), p.r, p.s, p.t);
        let support = (p.len, p.sites);

        if let Some(&old) = self.by_support.get(&support) {
            if old <= key {
                return;
            }
            self.by_rank.remove(&old);
        } else if self.by_rank.len() == self.cap {
            let (&worst, &sites) = self.by_rank.iter().next_back().unwrap();
            if worst <= key {
                return;
            }
            self.by_rank.remove(&worst);
            self.by_support.remove(&(worst.0, sites));
        }

        self.by_support.insert(support, key);
        self.by_rank.insert(key, p.sites);
    }
}

fn w27_xor_sites(
    a: impl Iterator<Item = u16>,
    b: impl Iterator<Item = u16>,
) -> [u16; 16] {
    let mut a = a.peekable();
    let mut b = b.peekable();
    let mut out = [0u16; 16];
    let mut len = 0usize;

    loop {
        let q = match (a.peek().copied(), b.peek().copied()) {
            (Some(x), Some(y)) if x == y => {
                a.next();
                b.next();
                continue;
            }
            (Some(x), Some(y)) if x < y => a.next(),
            (_, Some(_)) => b.next(),
            (_, None) => a.next(),
        };
        let Some(q) = q else { break };
        out[len] = q;
        len += 1;
    }
    out
}

fn w27_hits(
    columns: impl Iterator<Item = usize>,
    after: u16,
    off: &[usize],
    rows: &[u16],
    hits: &mut [u8],
    touched: &mut Vec<u16>,
) {
    touched.clear();
    for q in columns {
        for &row in &rows[off[q]..off[q + 1]] {
            if row <= after {
                continue;
            }
            let count = &mut hits[usize::from(row)];
            if *count == 0 {
                touched.push(row);
            }
            *count += 1;
        }
    }
}

fn w27_index(m: usize, best: W27Best) -> W25DerivedHxPairs {
    if best.by_rank.is_empty() {
        return W25DerivedHxPairs::empty();
    }

    let mut pairs = Vec::with_capacity(best.by_rank.len());
    let mut chk_off = vec![0u32; m + 1];
    for ((len, _, r, s, t), sites) in best.by_rank {
        for row in [r, s, t] {
            if row != u16::MAX {
                chk_off[usize::from(row) + 1] += 1;
            }
        }
        pairs.push(DerivedPair { r, s, t, len, sites });
    }
    for row in 0..m {
        let prev = chk_off[row];
        chk_off[row + 1] += prev;
    }

    let mut cur = chk_off[..m].to_vec();
    let mut chk_pairs = vec![0u16; chk_off[m] as usize];
    for (pi, p) in pairs.iter().enumerate() {
        for row in [p.r, p.s, p.t] {
            if row != u16::MAX {
                let next = &mut cur[usize::from(row)];
                chk_pairs[*next as usize] = pi as u16;
                *next += 1;
            }
        }
    }
    W25DerivedHxPairs {
        active: true,
        pairs,
        chk_off,
        chk_pairs,
    }
}

#[inline(always)]
fn derived_odd(state: &SearchState, p: &DerivedPair) -> bool {
    let mut odd = state.unsatisfied(p.r as usize) ^ state.unsatisfied(p.s as usize);
    if p.t != u16::MAX {
        odd ^= state.unsatisfied(p.t as usize);
    }
    odd
}

/// Wave 25B `G02a`: Bounded on-demand propagation (`odd_action`) + native `D = 2` augmentation
/// (`insert_odd2`) over up to `8` currently odd `W25DerivedHxPairs` touching unsatisfied checks!
#[inline]
pub fn run_derived_hx_pairs(
    code: &CsrCode,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    use_coset: bool,
) -> PruneDecision {
    run_derived_hx_pairs_with_tjoin(code, state, wt, budget, use_coset, false)
}

#[inline]
pub fn run_derived_hx_pairs_with_tjoin(
    code: &CsrCode,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    use_coset: bool,
    w27_p1_tjoin: bool,
) -> PruneDecision {
    let idx = &code.w25b_hx_pairs;
    if !idx.active || state.sw <= 0 || state.unsat_count == 0 {
        return PruneDecision::Continue;
    }
    let can_d2_aug = state.used_bitboard_d2
        && state.completion_denom == 2
        && *budget > 0
        && state.load_ge1.len() >= code.n_words
        && state.load_ge2.len() >= code.n_words;
    let original_b = *budget;
    let eff_b = if w27_p1_tjoin {
        match crate::protocols::w27_tjoin::rank2_budget(code.parity.even, *wt, original_b) {
            Some(b) if b > 0 => b,
            _ => return PruneDecision::Prune(PruneReason::Even),
        }
    } else {
        original_b
    };
    let target2 = 2 * (eff_b as i64);
    let bound_reason = |total: i64, denom: i64| {
        if total > denom * (original_b as i64) {
            PruneReason::Fractional
        } else {
            PruneReason::Even
        }
    };
    if w27_p1_tjoin && can_d2_aug && state.completion_total > target2 {
        return PruneDecision::Prune(bound_reason(state.completion_total, 2));
    }

    let mut seen = [u16::MAX; 8];
    let mut seen_len = 0usize;
    let scan_rows = state.unsat_count.min(32);

    'rows: for ui in 0..scan_rows {
        let row = unsafe { *state.ids.get_unchecked(ui) } as usize;
        for &pi_u16 in idx.pairs_of_check(row) {
            let mut dup = false;
            for si in 0..seen_len {
                if seen[si] == pi_u16 {
                    dup = true;
                    break;
                }
            }
            if dup {
                continue;
            }
            let p = unsafe { idx.pairs.get_unchecked(pi_u16 as usize) };
            // Live residual parity: `unsat(r) ^ unsat(s) [^ unsat(t)]` (`Fixture 4` immune!).
            if !derived_odd(state, p) {
                continue;
            }
            // `#232` (`D00-D §1`): guard BEFORE writing `seen[seen_len]` so `continue;` on `sw == 0` unwind never OOBs!
            if seen_len >= seen.len() {
                break 'rows;
            }
            seen[seen_len] = pi_u16;
            seen_len += 1;

            let mut live_sites = [0usize; 16];
            let mut live_len = 0usize;
            for i in 0..(p.len as usize) {
                let q = unsafe { *p.sites.get_unchecked(i) } as usize;
                if !state.is_forbidden(q) {
                    live_sites[live_len] = q;
                    live_len += 1;
                }
            }
            if live_len == 0 {
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            if live_len == 1 {
                if *budget == 0 {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                let u = live_sites[0];
                let blk_mark = state.trail_mark();
                state.block_site(code, u);
                state.flip_add(code, u, use_coset);
                *wt += 1;
                *budget -= 1;
                if state.bad > 0 {
                    return PruneDecision::Prune(PruneReason::Coset);
                }
                if state.sw == 0 {
                    if code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                        && code.stab_basis.is_nontrivial_words(state.selected.words())
                    {
                        let sup = state.selected.support();
                        return PruneDecision::Witness(Witness {
                            weight: sup.len(),
                            support: sup,
                        });
                    }
                    // `#232` (`out_d00d:13`): prune strictly when `*budget == 0` (preserves non-minimal
                    // `stab + logical` witnesses for `--trace-witness` too; otherwise unwind cleanly!).
                    if *budget == 0 {
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                    if w27_p1_tjoin && code.parity.even && *budget == 1 && (*wt & 1) == 0 {
                        return PruneDecision::Prune(PruneReason::Even);
                    }
                    state.flip_remove(code, u, use_coset);
                    state.unblock_to(code, blk_mark);
                    *wt -= 1;
                    *budget += 1;
                    continue;
                }
                state.prep_restart = true;
                return PruneDecision::Continue;
            }

            if can_d2_aug && live_len <= 8 {
                // Native `D = 2` `insert_odd2` (`out_g02:173-200`): load cap = 2 on `free_mask`.
                let mut blocked = false;
                let mut coeff: i64 = 2;
                for &q in &live_sites[..live_len] {
                    let w = q >> 6;
                    let bit = 1u64 << (q & 63);
                    if (unsafe { *state.load_ge2.get_unchecked(w) } & bit) != 0 {
                        blocked = true;
                        break;
                    }
                    if (unsafe { *state.load_ge1.get_unchecked(w) } & bit) != 0 {
                        coeff = 1;
                    }
                }
                if !blocked {
                    for &q in &live_sites[..live_len] {
                        let w = q >> 6;
                        let bit = 1u64 << (q & 63);
                        unsafe {
                            let p1 = state.load_ge1.get_unchecked_mut(w);
                            let p2 = state.load_ge2.get_unchecked_mut(w);
                            if coeff == 2 {
                                *p2 |= bit;
                            } else {
                                *p2 |= *p1 & bit;
                            }
                            *p1 |= bit;
                        }
                        // `#226` / `CODE-W5-N2b`: MUST mark `load_dirty` for `DENSE_W == 0 && bitboard_words <= DIRTY_MASK_MAX_WORDS`!
                        if code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS {
                            SearchState::mark_dirty(&mut state.load_dirty, w);
                        }
                    }
                    state.completion_total += coeff;
                    if state.completion_total > target2 {
                        return PruneDecision::Prune(bound_reason(state.completion_total, 2));
                    }
                }
            }

            if seen_len >= 8 {
                break 'rows;
            }
        }
    }

    // Wave 27 `W27-BH.3` (`out_w27bh:338-405`): Zero-state-mutation 64-slot stack-local `D4`
    // odd-pair packer on `state.d4_valid == true` nodes (`0` `R2` / `u_alive` / `w27_lift4` side effects!).
    if w27_p1_tjoin
        && state.d4_valid
        && state.d4_scratch.total >= 0
        && state.d4_scratch.b0.len() >= code.n_words
        && state.d4_scratch.b1.len() >= code.n_words
        && state.d4_scratch.b2.len() >= code.n_words
        && code.n <= usize::from(u16::MAX) + 1
        && code.m <= usize::from(u16::MAX) + 1
    {
        let sc = &state.d4_scratch;
        let mut total = sc.total;
        let target4 = 4 * (eff_b as i64);
        let mut levels = [(0usize, 0u8); 128];
        let mut nlevels = 0usize;

        for &pi in &seen[..seen_len] {
            let p = &idx.pairs[usize::from(pi)];
            let sites = &p.sites[..usize::from(p.len)];
            if !derived_odd(state, p)
                || !sites.windows(2).all(|pair| pair[0] < pair[1])
            {
                continue;
            }

            let mut slots = [0usize; 16];
            let mut count = 0usize;
            let mut max_level = 0u8;
            for &site in sites {
                let q = usize::from(site);
                if state.is_forbidden(q) {
                    continue;
                }
                let slot = match levels[..nlevels].iter().position(|&(v, _)| v == q) {
                    Some(slot) => slot,
                    None => {
                        let w = q >> 6;
                        let shift = q & 63;
                        let level = if ((sc.b2[w] >> shift) & 1) != 0 {
                            4
                        } else {
                            (((sc.b0[w] >> shift) & 1) | (((sc.b1[w] >> shift) & 1) << 1)) as u8
                        };
                        let slot = nlevels;
                        levels[slot] = (q, level);
                        nlevels += 1;
                        slot
                    }
                };
                slots[count] = slot;
                count += 1;
                max_level = max_level.max(levels[slot].1);
            }

            if !(2..=8).contains(&count) || max_level == 4 {
                continue;
            }
            let delta = 4 - max_level;
            for &slot in &slots[..count] {
                levels[slot].1 += delta;
            }
            total += i64::from(delta);
            if total > target4 {
                return PruneDecision::Prune(bound_reason(total, 4));
            }
        }
    }
    PruneDecision::Continue
}

#[inline(always)]
fn d3_root(parent: &mut [u16], mut x: usize) -> usize {
    while usize::from(unsafe { *parent.get_unchecked(x) }) != x {
        let p = usize::from(unsafe { *parent.get_unchecked(x) });
        unsafe {
            *parent.get_unchecked_mut(x) = *parent.get_unchecked(p);
        }
        x = usize::from(unsafe { *parent.get_unchecked(x) });
    }
    x
}

#[inline(always)]
fn d3_join(parent: &mut [u16], size: &mut [u16], a: usize, b: usize) {
    let mut ra = d3_root(parent, a);
    let mut rb = d3_root(parent, b);
    if ra == rb {
        return;
    }
    if unsafe { *size.get_unchecked(ra) < *size.get_unchecked(rb) } {
        std::mem::swap(&mut ra, &mut rb);
    }
    unsafe {
        let moved = *size.get_unchecked(rb);
        *parent.get_unchecked_mut(rb) = ra as u16;
        *size.get_unchecked_mut(ra) += moved;
    }
}

/// Wave 25B `G03b` (`out_g03:266-329`): `O(6 * sw)` exact prefilter for uniform `col_deg == 3 &&
/// max_row == 6` BB codes when `delta = 3 * r - s in {0, 2}`. Returns `true` iff infeasible!
/// Uses full `free_mask` (`!state.is_forbidden(v)`), ZERO heap allocations!
#[inline]
pub fn tight_degree3_cut(code: &CsrCode, state: &mut SearchState, remaining: usize) -> bool {
    if !code.is_uniform_deg3_w6 || state.unsat_count == 0 {
        return false;
    }
    let s = state.unsat_count;
    let Some(r) = remaining.checked_sub((remaining ^ s) & 1) else {
        return true;
    };
    let Some(delta) = (3 * r).checked_sub(s) else {
        return true;
    };
    if delta > 2 {
        return false;
    }
    if delta == 0 {
        for idx in 0..s {
            let c = unsafe { *state.ids.get_unchecked(idx) } as usize;
            unsafe {
                *state.cold.d3_parent.get_unchecked_mut(c) = c as u16;
                *state.cold.d3_size.get_unchecked_mut(c) = 1;
            }
        }
    }
    let need = 3 - (delta >> 1);
    for idx in 0..s {
        let c = unsafe { *state.ids.get_unchecked(idx) } as usize;
        let mut covered = false;
        let mut av = state.avail_word(code, c);
        if code.has_u16_hr {
            let hr = code.hr_u16(c);
            while av != 0 {
                let bi = av.trailing_zeros() as usize;
                av &= av - 1;
                let v = unsafe { *hr.get_unchecked(bi) } as usize;
                let vc = code.vc_packed(v);
                let c0 = (unsafe { *vc.get_unchecked(0) } >> 6) as usize;
                let c1 = (unsafe { *vc.get_unchecked(1) } >> 6) as usize;
                let c2 = (unsafe { *vc.get_unchecked(2) } >> 6) as usize;
                let hits = usize::from(state.unsatisfied(c0))
                    + usize::from(state.unsatisfied(c1))
                    + usize::from(state.unsatisfied(c2));
                if hits < need {
                    continue;
                }
                covered = true;
                if delta == 2 {
                    break;
                }
                if c0 == c {
                    let cold = &mut *state.cold;
                    d3_join(&mut cold.d3_parent, &mut cold.d3_size, c0, c1);
                    d3_join(&mut cold.d3_parent, &mut cold.d3_size, c0, c2);
                }
            }
        } else {
            for &v_u32 in code.hr(c) {
                let v = v_u32 as usize;
                if state.is_forbidden(v) {
                    continue;
                }
                let vc = code.vc(v);
                let c0 = unsafe { *vc.get_unchecked(0) } as usize;
                let c1 = unsafe { *vc.get_unchecked(1) } as usize;
                let c2 = unsafe { *vc.get_unchecked(2) } as usize;
                let hits = usize::from(state.unsatisfied(c0))
                    + usize::from(state.unsatisfied(c1))
                    + usize::from(state.unsatisfied(c2));
                if hits < need {
                    continue;
                }
                covered = true;
                if delta == 2 {
                    break;
                }
                if c0 == c {
                    let cold = &mut *state.cold;
                    d3_join(&mut cold.d3_parent, &mut cold.d3_size, c0, c1);
                    d3_join(&mut cold.d3_parent, &mut cold.d3_size, c0, c2);
                }
            }
        }
        if !covered {
            return true;
        }
    }
    if delta == 0 {
        for idx in 0..s {
            let c = unsafe { *state.ids.get_unchecked(idx) } as usize;
            if usize::from(unsafe { *state.cold.d3_parent.get_unchecked(c) }) == c
                && (unsafe { *state.cold.d3_size.get_unchecked(c) } % 3) != 0
            {
                return true;
            }
        }
    }
    false
}

/// Wave 25B `G05b` (`out_g05 §W25G-G05b`): single verified `B = 2` subgroup-coset parity cut.
/// Every `support` is literally the XOR of original checks `code.hr(id)` for `id in ids` ->
/// 100% zero-trust provenance!
#[derive(Clone, Debug)]
pub struct QuotientCut {
    pub ids: Box<[u16]>,
    pub support: Box<[u64]>,
}

#[derive(Clone, Debug, Default)]
pub struct W25bQuotientCuts {
    pub active: bool,
    pub cuts: Vec<QuotientCut>,
}

type BmEntry = (usize, usize, Vec<u64>, Vec<u16>);

const BM_ALG: usize = 96;
const BM_TOTAL: usize = 128;
const BM_SEEDS: usize = 256;
const BM_PAIR_REPS: usize = 256;

fn bm_insert(best: &mut Vec<BmEntry>, cap: usize, entry: BmEntry) {
    if best.len() == cap && entry >= best[cap - 1] {
        return;
    }
    if let Some(i) = best.iter().position(|old| old.2 == entry.2) {
        if best[i] <= entry {
            return;
        }
        best.remove(i);
    }
    let at = best.binary_search(&entry).unwrap_err();
    best.insert(at, entry);
    if best.len() > cap {
        best.pop();
    }
}

fn bm_merge(mut alg: Vec<BmEntry>, local: Vec<BmEntry>) -> Vec<BmEntry> {
    for entry in local {
        if alg.len() == BM_TOTAL {
            break;
        }
        if !alg.iter().any(|old| old.2 == entry.2) {
            alg.push(entry);
        }
    }
    alg.sort_unstable();
    alg
}

fn bm_hits<I: Iterator<Item = usize>>(
    mask: &[u64],
    vc: &impl Fn(usize) -> I,
    hits: &mut [usize],
    touched: &mut Vec<usize>,
) {
    touched.clear();
    for (w, &word) in mask.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let q = 64 * w + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            for r in vc(q) {
                if hits[r] == 0 {
                    touched.push(r);
                }
                hits[r] += 1;
            }
        }
    }
}

fn bm_local_offer(best: &mut Vec<BmEntry>, h: &[Vec<u64>], ids: &[u16], wt: usize) {
    if best.len() == BM_TOTAL {
        let last = &best[BM_TOTAL - 1];
        if (wt, ids.len()) > (last.0, last.1) {
            return;
        }
    }
    let mut cert = ids.to_vec();
    cert.sort_unstable();
    let mut sup = h[usize::from(cert[0])].clone();
    for &r in &cert[1..] {
        for (w, &v) in sup.iter_mut().zip(&h[usize::from(r)]) {
            *w ^= v;
        }
    }
    let exact_wt: usize = sup.iter().map(|v| v.count_ones() as usize).sum();
    if exact_wt == 0 || exact_wt != wt {
        return;
    }
    bm_insert(best, BM_TOTAL, (exact_wt, cert.len(), sup, cert));
}

fn bm_local<I: Iterator<Item = usize>>(
    h: &[Vec<u64>],
    vc: impl Fn(usize) -> I,
) -> Vec<BmEntry> {
    use std::collections::BinaryHeap;

    let mut best = Vec::with_capacity(BM_TOTAL + 1);
    if h.is_empty() {
        return best;
    }
    let weights: Vec<usize> = h
        .iter()
        .map(|row| row.iter().map(|v| v.count_ones() as usize).sum())
        .collect();
    let mut hits = vec![0usize; h.len()];
    let mut touched = Vec::with_capacity(h.len());
    let mut seeds = BinaryHeap::with_capacity(BM_SEEDS + 1);

    for (r, row) in h.iter().enumerate() {
        bm_hits(row, &vc, &mut hits, &mut touched);
        for &s in &touched {
            let overlap = std::mem::take(&mut hits[s]);
            if s >= r {
                continue;
            }
            let Some(wt) = (weights[s] + weights[r]).checked_sub(2 * overlap) else {
                continue;
            };
            if wt == 0 {
                continue;
            }
            let seed = (wt, s as u16, r as u16);
            if seeds.len() < BM_SEEDS {
                seeds.push(seed);
            } else if seed < *seeds.peek().unwrap() {
                *seeds.peek_mut().unwrap() = seed;
            }
            if wt <= 16 {
                bm_local_offer(&mut best, h, &[seed.1, seed.2], wt);
            }
        }
    }

    let mut pair = vec![0u64; h[0].len()];
    for (pair_wt, a, b) in seeds.into_sorted_vec() {
        for (w, v) in pair.iter_mut().enumerate() {
            *v = h[usize::from(a)][w] ^ h[usize::from(b)][w];
        }
        bm_hits(&pair, &vc, &mut hits, &mut touched);
        for &r in &touched {
            let overlap = std::mem::take(&mut hits[r]);
            if r == usize::from(a) || r == usize::from(b) {
                continue;
            }
            let Some(wt) = (pair_wt + weights[r]).checked_sub(2 * overlap) else {
                continue;
            };
            if (1..=12).contains(&wt) {
                bm_local_offer(&mut best, h, &[a, b, r as u16], wt);
            }
        }
    }
    best
}

fn bm_close(
    x: usize,
    y: usize,
    mul: &impl Fn(usize, usize) -> usize,
    marked: &mut [bool],
    queue: &mut [usize; 32],
) -> usize {
    queue[0] = 0;
    marked[0] = true;
    let mut count = 1;
    let mut head = 0;
    let mut overflow = false;
    'bfs: while head < count {
        let u = queue[head];
        head += 1;
        for a in [x, y] {
            let v = mul(a, u);
            if marked[v] {
                continue;
            }
            if count == queue.len() {
                overflow = true;
                break 'bfs;
            }
            marked[v] = true;
            queue[count] = v;
            count += 1;
        }
    }
    for &u in &queue[..count] {
        marked[u] = false;
    }
    if overflow { 0 } else { count }
}

fn bm_subgroups(
    g: usize,
    mul: impl Fn(usize, usize) -> usize,
    mut emit: impl FnMut(&[usize]),
) {
    if g < 2 {
        return;
    }
    let mut order = vec![0usize; g];
    for x in 1..g {
        let mut u = 0;
        for d in 1..=32 {
            u = mul(x, u);
            if u == 0 {
                order[x] = d;
                break;
            }
        }
    }

    let mut reps = Vec::new();
    let mut sub = [0usize; 32];
    for x in 1..g {
        let d = order[x];
        if d < 2 {
            continue;
        }
        let mut u = 0;
        let mut earlier = false;
        for slot in &mut sub[..d] {
            *slot = u;
            earlier |= u < x && order[u] == d;
            u = mul(x, u);
        }
        if !earlier {
            reps.push(x);
            if d < g {
                sub[..d].sort_unstable();
                emit(&sub[..d]);
            }
        }
    }

    let pair_reps = &reps[..reps.len().min(BM_PAIR_REPS)];
    let mut is_pair_rep = vec![false; g];
    for &r in pair_reps {
        is_pair_rep[r] = true;
    }

    let mut marked = vec![false; g];
    let mut trial = [0usize; 32];
    for (i, &x) in pair_reps.iter().enumerate() {
        for &y in &pair_reps[i + 1..] {
            let d = bm_close(x, y, &mul, &mut marked, &mut sub);
            if d == 0 || d >= g || sub[..d].iter().any(|&v| order[v] == d) {
                continue;
            }

            sub[..d].sort_unstable();
            let mut earlier = false;
            'canonical: for (j, &a) in sub[..d].iter().enumerate() {
                if a > x {
                    break;
                }
                if !is_pair_rep[a] {
                    continue;
                }
                for &b in &sub[j + 1..d] {
                    if (a, b) >= (x, y) {
                        break;
                    }
                    if is_pair_rep[b] && bm_close(a, b, &mul, &mut marked, &mut trial) == d {
                        earlier = true;
                        break 'canonical;
                    }
                }
            }
            if !earlier {
                emit(&sub[..d]);
            }
        }
    }
}

fn bm_left_cosets(
    sub: &[usize],
    mul: &impl Fn(usize, usize) -> usize,
    used: &mut [bool],
    mut emit: impl FnMut(&[usize]),
) {
    used.fill(false);
    let mut coset = [0usize; 32];
    for s in 0..used.len() {
        if used[s] {
            continue;
        }
        for (&h, slot) in sub.iter().zip(&mut coset) {
            *slot = mul(s, h);
            used[*slot] = true;
        }
        emit(&coset[..sub.len()]);
    }
}

impl W25bQuotientCuts {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn build(code: &CsrCode) -> Self {
        use std::collections::{HashMap, HashSet};
        use qedist_core::symmetry::SymmetryOrbits;

        let n = code.n;
        let m = code.m;
        if n < 4
            || (n & 1) != 0
            || n > 4096
            || m == 0
            || m > 4096
            || code.anchor_site != 0
            || code.is_anchor_subproblem
            || code.generators.is_empty()
        {
            return Self::empty();
        }
        let g = n / 2;
        let orbits = match SymmetryOrbits::compute(n, &code.generators, 1) {
            Ok(o) => o,
            Err(_) => return Self::empty(),
        };
        // Require exactly 2 equal-size contiguous orbits `O_0 = [0, g)` and `O_1 = [g, 2g)`.
        let rep0 = orbits.site_rep[0];
        let rep1 = orbits.site_rep[g];
        if rep0 == rep1
            || !(0..g).all(|q| orbits.site_rep[q] == rep0)
            || !(g..n).all(|q| orbits.site_rep[q] == rep1)
        {
            return Self::empty();
        }

        // Collect generators preserving `O_0 = [0, g)`.
        let mut o0_gens: Vec<&[usize]> = Vec::new();
        for gen in &code.generators {
            if gen.len() == n && (0..g).all(|q| gen[q] < g) {
                o0_gens.push(gen.as_slice());
            }
        }
        if o0_gens.is_empty() {
            return Self::empty();
        }

        let ord_on_0 = |perm: &[usize]| -> usize {
            let mut cur = 0usize;
            for step in 1..=g {
                cur = perm[cur];
                if cur == 0 {
                    return step;
                }
            }
            0
        };

        // Find regular Abelian translation action `(tx, ty, nx, ny)` with `nx * ny == g`.
        let mut found_action: Option<(Vec<usize>, Vec<usize>, usize, usize)> = None;
        for &gx in &o0_gens {
            if ord_on_0(gx) == g {
                let id: Vec<usize> = (0..n).collect();
                found_action = Some((gx.to_vec(), id, g, 1));
                break;
            }
        }
        if found_action.is_none() {
            'pair: for i in 0..o0_gens.len() {
                let gx = o0_gens[i];
                let nx = ord_on_0(gx);
                if nx <= 1 || g % nx != 0 {
                    continue;
                }
                for j in (i + 1)..o0_gens.len() {
                    let gy = o0_gens[j];
                    let ny = ord_on_0(gy);
                    if ny <= 1 || nx * ny != g {
                        continue;
                    }
                    if !(0..n).all(|q| gx[gy[q]] == gy[gx[q]]) {
                        continue;
                    }
                    // Verify `(x, y) -> gx^x(gy^y(0))` visits all `g` sites of `O_0`.
                    let mut seen_o0 = vec![false; g];
                    let mut y_base = 0usize;
                    let mut ok = true;
                    for _y in 0..ny {
                        let mut cur = y_base;
                        for _x in 0..nx {
                            if cur >= g || seen_o0[cur] {
                                ok = false;
                                break;
                            }
                            seen_o0[cur] = true;
                            cur = gx[cur];
                        }
                        if !ok {
                            break;
                        }
                        y_base = gy[y_base];
                    }
                    if ok {
                        found_action = Some((gx.to_vec(), gy.to_vec(), nx, ny));
                        break 'pair;
                    }
                }
            }
        }
        let Some((tx, ty, nx, ny)) = found_action else {
            return Self::empty();
        };

        // Map sorted physical support -> check row index for zero-trust check-orbit indexing.
        let mut row_map: HashMap<Vec<u16>, usize> = HashMap::with_capacity(m);
        let nw = code.n_words;
        let mut h_dense: Vec<Vec<u64>> = Vec::with_capacity(m);
        for r in 0..m {
            let mut key: Vec<u16> = code.hr(r).iter().map(|&q| q as u16).collect();
            key.sort_unstable();
            row_map.insert(key, r);
            let mut bits = vec![0u64; nw];
            for &q_u32 in code.hr(r) {
                let q = q_u32 as usize;
                bits[q >> 6] |= 1u64 << (q & 63);
            }
            h_dense.push(bits);
        }

        // Precompute powers `tx^x` and `ty^y` on `0..n`.
        let mut tx_pow: Vec<Vec<usize>> = Vec::with_capacity(nx);
        tx_pow.push((0..n).collect());
        for _ in 1..nx {
            let prev = tx_pow.last().unwrap();
            let next: Vec<usize> = prev.iter().map(|&q| tx[q]).collect();
            tx_pow.push(next);
        }
        let mut ty_pow: Vec<Vec<usize>> = Vec::with_capacity(ny);
        ty_pow.push((0..n).collect());
        for _ in 1..ny {
            let prev = ty_pow.last().unwrap();
            let next: Vec<usize> = prev.iter().map(|&q| ty[q]).collect();
            ty_pow.push(next);
        }

        let mut visited_row = vec![false; m];
        let mut types: Vec<Vec<usize>> = Vec::new();
        let mut img_buf: Vec<u16> = Vec::with_capacity(code.max_row);
        for r0 in 0..m {
            if visited_row[r0] {
                continue;
            }
            let base_hr = code.hr(r0);
            let mut t = vec![usize::MAX; g];
            let mut seen_t: HashSet<usize> = HashSet::with_capacity(g);
            let mut ok = true;
            'orb: for y in 0..ny {
                let py = &ty_pow[y];
                for x in 0..nx {
                    let px = &tx_pow[x];
                    img_buf.clear();
                    for &q_u32 in base_hr {
                        img_buf.push(px[py[q_u32 as usize]] as u16);
                    }
                    img_buf.sort_unstable();
                    let Some(&rid) = row_map.get(&img_buf) else {
                        ok = false;
                        break 'orb;
                    };
                    if !seen_t.insert(rid) {
                        ok = false;
                        break 'orb;
                    }
                    t[y * nx + x] = rid;
                }
            }
            if ok {
                for &rid in &t {
                    visited_row[rid] = true;
                }
                types.push(t);
            }
        }
        if types.is_empty() {
            return Self::empty();
        }

        let mut o0_mask = vec![0u64; nw];
        for q in 0..g {
            o0_mask[q >> 6] |= 1u64 << (q & 63);
        }

        // `out_g05::quotient_catalogue` (`small = 2, limit = 128`, deduplicated by support).
        const SMALL: usize = 2;
        const LIMIT: usize = 128;
        let mut cuts: Vec<QuotientCut> = Vec::new();
        let mut seen_sup: HashSet<Vec<u64>> = HashSet::new();

        'enum_sub: for a in 1..=nx {
            if nx % a != 0 {
                continue;
            }
            for b in 1..=ny {
                if ny % b != 0 {
                    continue;
                }
                let order = g / (a * b);
                if order <= 1 {
                    continue;
                }
                for c in 0..a {
                    if (((ny / b) as u64) * (c as u64)) % (a as u64) != 0 {
                        continue;
                    }
                    for t in &types {
                        let mut cosets: Vec<Vec<u16>> = vec![Vec::new(); a * b];
                        for (p, &id) in t.iter().enumerate() {
                            let (x, y) = (p % nx, p / nx);
                            let dx = ((((y / b) as u64) * (c as u64)) % (a as u64)) as usize;
                            let qx = (x % a + a - dx) % a;
                            cosets[(y % b) * a + qx].push(id as u16);
                        }
                        for ids in cosets {
                            if ids.len() <= 1 {
                                continue;
                            }
                            let mut support = vec![0u64; nw];
                            for &id in &ids {
                                let row = &h_dense[id as usize];
                                for w in 0..nw {
                                    support[w] ^= row[w];
                                }
                            }
                            let wt: usize = support.iter().map(|x| x.count_ones() as usize).sum();
                            let w0: usize = support
                                .iter()
                                .zip(&o0_mask)
                                .map(|(&x, &y)| (x & y).count_ones() as usize)
                                .sum();
                            if w0 == 0 || w0 == wt || wt <= order.saturating_mul(SMALL) {
                                if seen_sup.insert(support.clone()) {
                                    cuts.push(QuotientCut {
                                        ids: ids.into_boxed_slice(),
                                        support: support.into_boxed_slice(),
                                    });
                                    if cuts.len() >= LIMIT {
                                        break 'enum_sub;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if cuts.is_empty() {
            Self::empty()
        } else {
            Self { active: true, cuts }
        }
    }

    /// Wave 26 `W26-R1` (`wave26_routes_carbon_astra.md` v2 + `out_w27h:19-92`):
    /// Generalized regular-action BFS (full `n`-site collision verification, covering cyclic,
    /// 2-gen Abelian, and non-Abelian `SmallGroup(186, 3)`) + `short_pairs26` (`wt <= 16`
    /// overlapping 2-row checks including prime-`g` `514-32-38` / `406-8-35`), merged via `offer26`
    /// (`wt > 0`, mod-2 row-ID toggle, top-128 sorted ascending by `(wt, ids.len())`, NO early
    /// `break 'enum_sub` truncation, NO anchor-subproblem rejection).
    pub fn build_w26(code: &CsrCode) -> Self {
        use std::collections::{HashMap, HashSet, VecDeque};

        let n = code.n;
        let m = code.m;
        if n == 0 || n > 5632 || m == 0 || m > 5632 {
            return Self::empty();
        }
        let nw = code.n_words;
        let mut h_dense: Vec<Vec<u64>> = Vec::with_capacity(m);
        let mut row_map: HashMap<Vec<u16>, usize> = HashMap::with_capacity(m);
        for r in 0..m {
            let mut key: Vec<u16> = code.hr(r).iter().map(|&q| q as u16).collect();
            key.sort_unstable();
            row_map.insert(key, r);
            let mut bits = vec![0u64; nw];
            for &q_u32 in code.hr(r) {
                let q = q_u32 as usize;
                bits[q >> 6] |= 1u64 << (q & 63);
            }
            h_dense.push(bits);
        }

        type Ranked26 = BmEntry;

        fn xor26(x: &mut [u64], y: &[u64]) {
            for (a, &b) in x.iter_mut().zip(y) {
                *a ^= b;
            }
        }

        fn offer26(
            best: &mut Vec<Ranked26>,
            h: &[Vec<u64>],
            raw_ids: &[u16],
            accept: impl FnOnce(&[u64], usize) -> bool,
        ) {
            let mut sorted = raw_ids.to_vec();
            sorted.sort_unstable();
            let mut ids = Vec::with_capacity(sorted.len());
            for r in sorted {
                if ids.last() == Some(&r) {
                    ids.pop();
                } else {
                    ids.push(r);
                }
            }
            if ids.is_empty() {
                return;
            }
            let mut sup = vec![0u64; h[0].len()];
            for &r in &ids {
                xor26(&mut sup, &h[r as usize]);
            }
            let wt: usize = sup.iter().map(|w| w.count_ones() as usize).sum();
            if wt != 0 && wt <= 32 && accept(&sup, wt) {
                bm_insert(best, BM_ALG, (wt, ids.len(), sup, ids));
            }
        }

        let mut best = Vec::<Ranked26>::with_capacity(BM_ALG + 1);
        let local_best = bm_local(&h_dense, |q| code.vc(q).iter().map(|&r| r as usize));

        // Miner B: Regular half-orbit group action on `n = 2 * g` (cyclic, 2-gen Abelian, and non-Abelian).
        let mut b2_matched = false;
        if n >= 4 && (n & 1) == 0 && !code.generators.is_empty() {
            let g = n / 2;
            let mut o0_gens: Vec<&[usize]> = Vec::new();
            let mut seen_site = vec![false; n];
            for gen in &code.generators {
                if gen.len() != n {
                    continue;
                }
                seen_site.fill(false);
                let valid = gen.iter().enumerate().all(|(q, &v)| {
                    if v >= n || (q < g) != (v < g) || seen_site[v] {
                        return false;
                    }
                    seen_site[v] = true;
                    true
                });
                if valid {
                    o0_gens.push(gen.as_slice());
                }
            }
            if !o0_gens.is_empty() {
                let mut o0_mask = vec![0u64; nw];
                for q in 0..g {
                    o0_mask[q >> 6] |= 1u64 << (q & 63);
                }
                let w0_of = |sup: &[u64]| -> usize {
                    sup.iter()
                        .zip(&o0_mask)
                        .map(|(&x, &y)| (x & y).count_ones() as usize)
                        .sum()
                };

                // Regular-action BFS on `[0, g)` storing full `n`-site permutations & verifying
                // exact equality on all `n` sites at every BFS collision (`out_w27h:13`).
                let mut perm_of: Vec<Option<Vec<u16>>> = vec![None; g];
                perm_of[0] = Some((0..n as u16).collect());
                let mut queue: VecDeque<usize> = VecDeque::with_capacity(g);
                queue.push_back(0);
                let mut reached = 1usize;
                let mut regular_ok = true;
                let mut cand = vec![0u16; n];
                'bfs: while let Some(u) = queue.pop_front() {
                    let pu = perm_of[u].as_ref().unwrap().clone();
                    for &gen in &o0_gens {
                        let v = gen[u];
                        if v >= g {
                            regular_ok = false;
                            break 'bfs;
                        }
                        for q in 0..n {
                            cand[q] = gen[pu[q] as usize] as u16;
                        }
                        if let Some(ref existing) = perm_of[v] {
                            if existing.as_slice() != cand.as_slice() {
                                regular_ok = false;
                                break 'bfs;
                            }
                        } else {
                            perm_of[v] = Some(cand.clone());
                            reached += 1;
                            queue.push_back(v);
                        }
                    }
                }

                if regular_ok && reached == g {
                    b2_matched = true;
                    let perms: Vec<Vec<u16>> = perm_of.into_iter().map(Option::unwrap).collect();
                    // Build check orbits under the verified regular group `G = {perms[u]}`.
                    let mut visited_row = vec![false; m];
                    let mut types: Vec<Vec<usize>> = Vec::new();
                    let mut img_buf: Vec<u16> = Vec::with_capacity(code.max_row);
                    for r0 in 0..m {
                        if visited_row[r0] {
                            continue;
                        }
                        let base_hr = code.hr(r0);
                        let mut t = vec![usize::MAX; g];
                        let mut seen_t: HashSet<usize> = HashSet::with_capacity(g);
                        let mut ok = true;
                        for u in 0..g {
                            let pu = &perms[u];
                            img_buf.clear();
                            for &q_u32 in base_hr {
                                img_buf.push(pu[q_u32 as usize]);
                            }
                            img_buf.sort_unstable();
                            let Some(&rid) = row_map.get(&img_buf) else {
                                ok = false;
                                break;
                            };
                            if !seen_t.insert(rid) {
                                ok = false;
                                break;
                            }
                            t[u] = rid;
                        }
                        if ok {
                            for &rid in &t {
                                visited_row[rid] = true;
                            }
                            types.push(t);
                        }
                    }

                    if !types.is_empty() {
                        const SMALL: usize = 2;
                        let mul = |s: usize, h: usize| usize::from(perms[s][h]);
                        let mut used = vec![false; g];
                        let mut ids = [0u16; 32];

                        bm_subgroups(g, mul, |sub| {
                            bm_left_cosets(sub, &mul, &mut used, |coset| {
                                for t in &types {
                                    for (dst, &u) in ids.iter_mut().zip(coset) {
                                        *dst = t[u] as u16;
                                    }
                                    offer26(&mut best, &h_dense, &ids[..sub.len()], |sup, wt| {
                                        let w0 = w0_of(sup);
                                        w0 == 0 || w0 == wt || wt <= SMALL * sub.len()
                                    });
                                }
                            });
                        });
                    }
                }
            }
        }

        // Miner C (`W27-AV`, `out_w27av`, `#437`): Self-certifying `B in 3..=64` multi-orbit
        // subgroup coset cuts (`order in 2..=32`, `wt <= 32`) + coupled-orbit RREF parity cuts
        // (`!s87_active && !a9_active && g <= 64`, `ids.len() <= 64`, top 8 sparsest rows).
        if !b2_matched && n >= 8 && !code.generators.is_empty() {
            const SMALL: usize = 2;

            fn image_id(
                row_map: &HashMap<Vec<u16>, usize>,
                row: &[u32],
                buf: &mut Vec<u16>,
                image: impl Fn(usize) -> u16,
            ) -> Option<usize> {
                buf.clear();
                buf.extend(row.iter().map(|&q| image(q as usize)));
                buf.sort_unstable();
                row_map.get(buf.as_slice()).copied()
            }

            fn xor_ids(a: &[u16], b: &[u16]) -> Vec<u16> {
                use std::cmp::Ordering;

                let mut out = Vec::with_capacity(a.len() + b.len());
                let (mut i, mut j) = (0, 0);
                while i < a.len() && j < b.len() {
                    match a[i].cmp(&b[j]) {
                        Ordering::Less => {
                            out.push(a[i]);
                            i += 1;
                        }
                        Ordering::Greater => {
                            out.push(b[j]);
                            j += 1;
                        }
                        Ordering::Equal => {
                            i += 1;
                            j += 1;
                        }
                    }
                }
                out.extend_from_slice(&a[i..]);
                out.extend_from_slice(&b[j..]);
                out
            }

            // row_map supplies one representative per support. Preserve every
            // physical row by matching equal-support copies in row-ID order.
            let mut copies = vec![Vec::<u16>::new(); m];
            let mut key = Vec::with_capacity(code.max_row);
            for r in 0..m {
                key.clear();
                key.extend(code.hr(r).iter().map(|&q| q as u16));
                key.sort_unstable();
                let rep = row_map[&key];
                copies[rep].push(r as u16);
            }
            let reps: Vec<usize> = (0..m).filter(|&r| !copies[r].is_empty()).collect();

            let mut valid = Vec::<&[usize]>::new();
            'generator: for p in &code.generators {
                if p.len() != n {
                    continue;
                }
                let mut seen = vec![false; n];
                for &q in p.iter() {
                    if q >= n || seen[q] {
                        continue 'generator;
                    }
                    seen[q] = true;
                }
                for &r in &reps {
                    let Some(s) = image_id(&row_map, code.hr(r), &mut key, |q| p[q] as u16)
                    else {
                        continue 'generator;
                    };
                    if copies[s].len() != copies[r].len() {
                        continue 'generator;
                    }
                }
                valid.push(p.as_slice());
            }

            let mut tried = Vec::<Vec<usize>>::new();
            let mut mine = |selection: Vec<usize>| {
                if selection.is_empty() || tried.contains(&selection) {
                    return;
                }
                let gens: Vec<&[usize]> = selection.iter().map(|&i| valid[i]).collect();
                tried.push(selection);

                let mut orbit = vec![usize::MAX; n];
                let mut components = Vec::<Vec<usize>>::new();
                for seed in 0..n {
                    if orbit[seed] != usize::MAX {
                        continue;
                    }
                    let id = components.len();
                    if id == 64 {
                        return;
                    }
                    let mut sites = vec![seed];
                    orbit[seed] = id;
                    let mut next = 0;
                    while next < sites.len() {
                        let q = sites[next];
                        next += 1;
                        for &p in &gens {
                            let v = p[q];
                            if orbit[v] == usize::MAX {
                                orbit[v] = id;
                                sites.push(v);
                            }
                        }
                    }
                    if sites.len() < 4 || (id != 0 && sites.len() != components[0].len()) {
                        return;
                    }
                    components.push(sites);
                }

                let nb = components.len();
                if nb < 2 {
                    return;
                }
                let o0 = &components[0];
                let g = o0.len();
                let mut local = vec![usize::MAX; n];
                for (u, &q) in o0.iter().enumerate() {
                    local[q] = u;
                }

                // Index permutations by the local index of their image of 0.
                // On every revisit compare the action on all physical sites.
                let mut perms = vec![Vec::<u16>::new(); g];
                perms[0] = (0..n).map(|q| q as u16).collect();
                let mut queue = VecDeque::new();
                queue.push_back(0usize);
                while let Some(u) = queue.pop_front() {
                    for &p in &gens {
                        let v = local[p[o0[u]]];
                        if perms[v].is_empty() {
                            let next: Vec<u16> = perms[u]
                                .iter()
                                .map(|&q| p[usize::from(q)] as u16)
                                .collect();
                            perms[v] = next;
                            queue.push_back(v);
                        } else if perms[u]
                            .iter()
                            .zip(&perms[v])
                            .any(|(&q, &want)| p[usize::from(q)] != usize::from(want))
                        {
                            return;
                        }
                    }
                }
                if perms.iter().any(Vec::is_empty) {
                    return;
                }

                let mut types = Vec::<(Vec<u16>, u64)>::new();
                let mut visited = vec![false; m];
                let mut image_buf = Vec::with_capacity(code.max_row);
                for &r in &reps {
                    if visited[r] {
                        continue;
                    }
                    let mut images = Vec::with_capacity(g);
                    let mut regular = true;
                    for p in &perms {
                        let Some(s) = image_id(&row_map, code.hr(r), &mut image_buf, |q| p[q])
                        else {
                            return;
                        };
                        if visited[s] {
                            regular = false;
                        }
                        visited[s] = true;
                        images.push(s);
                    }
                    if !regular {
                        continue;
                    }
                    let mut touched = 0u64;
                    for &q in code.hr(r) {
                        touched |= 1u64 << orbit[q as usize];
                    }
                    for k in 0..copies[r].len() {
                        let t = images.iter().map(|&s| copies[s][k]).collect();
                        types.push((t, touched));
                    }
                }
                if types.is_empty() {
                    return;
                }

                if !code.s87_active && !code.a9_active && g <= 64 {
                    let mut basis = vec![None::<(u64, Vec<u16>)>; nb];
                    let mut sup = vec![0u64; nw];

                    'check_type: for (t, _) in &types {
                        sup.fill(0);
                        for &r in t {
                            xor26(&mut sup, &h_dense[usize::from(r)]);
                        }

                        let mut mask = 0u64;
                        for (b, sites) in components.iter().enumerate() {
                            let q0 = sites[0];
                            let bit = (sup[q0 >> 6] >> (q0 & 63)) & 1;
                            if sites.iter().any(|&q| {
                                ((sup[q >> 6] >> (q & 63)) & 1) != bit
                            }) {
                                continue 'check_type;
                            }
                            mask |= bit << b;
                        }

                        let mut ids = t.clone();
                        ids.sort_unstable();
                        while mask != 0 {
                            let p = mask.trailing_zeros() as usize;
                            if let Some((row, cert)) = &basis[p] {
                                mask ^= *row;
                                ids = xor_ids(&ids, cert);
                            } else {
                                basis[p] = Some((mask, ids));
                                break;
                            }
                        }
                    }

                    for p in (0..nb).rev() {
                        let (above, from_p) = basis.split_at_mut(p);
                        let Some((pivot, cert)) = from_p[0].as_ref() else {
                            continue;
                        };
                        for (row, ids) in above.iter_mut().flatten() {
                            if (*row & (1u64 << p)) != 0 {
                                *row ^= *pivot;
                                *ids = xor_ids(ids, cert);
                            }
                        }
                    }
                    let mut rref_rows: Vec<(u32, usize, &[u16])> = basis
                        .iter()
                        .flatten()
                        .filter(|(_, ids)| !ids.is_empty() && ids.len() <= 64)
                        .map(|(row, ids)| (row.count_ones(), ids.len(), ids.as_slice()))
                        .collect();
                    rref_rows.sort_unstable_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
                    for (_, _, ids) in rref_rows.into_iter().take(8) {
                        offer26(&mut best, &h_dense, ids, |_, _| true);
                    }
                }

                let mul = |h: usize, u: usize| local[usize::from(perms[h][o0[u]])];
                let mut used = vec![false; g];
                let mut ids = [0u16; 32];

                bm_subgroups(g, mul, |sub| {
                    bm_left_cosets(sub, &mul, &mut used, |coset| {
                        for (t, touched) in &types {
                            for (dst, &u) in ids.iter_mut().zip(coset) {
                                *dst = t[u];
                            }
                            offer26(&mut best, &h_dense, &ids[..sub.len()], |sup, wt| {
                                if wt <= SMALL * sub.len() {
                                    return true;
                                }
                                let mut present = 0u64;
                                for (w, &word) in sup.iter().enumerate() {
                                    let mut bits = word;
                                    while bits != 0 {
                                        let q = 64 * w + bits.trailing_zeros() as usize;
                                        bits &= bits - 1;
                                        present |= 1u64 << orbit[q];
                                    }
                                }
                                (nb == 2 && present.count_ones() == 1) || (*touched & !present) != 0
                            });
                        }
                    });
                });
            };

            mine((0..valid.len()).collect());
            for nb in 2..=64usize.min(n / 4) {
                if n % nb != 0 {
                    continue;
                }
                let width = n / nb;
                let selection = (0..valid.len())
                    .filter(|&i| {
                        valid[i]
                            .iter()
                            .enumerate()
                            .all(|(q, &v)| q / width == v / width)
                    })
                    .collect();
                mine(selection);
            }
            CsrCode::w26_seed_selections(n, &valid, true, mine);
        }

        let best = bm_merge(best, local_best);
        if best.is_empty() {
            Self::empty()
        } else {
            let cuts = best
                .into_iter()
                .map(|(_, _, support, ids)| QuotientCut {
                    ids: ids.into_boxed_slice(),
                    support: support.into_boxed_slice(),
                })
                .collect();
            Self { active: true, cuts }
        }
    }
}

#[cfg(test)]
mod w27_bm_miner_tests {
    use super::*;

    #[test]
    fn local_pairs_cannot_evict_an_algebraic_cut() {
        let mut local = Vec::new();
        for i in 0..128usize {
            let mut sup = vec![0u64; 3];
            sup[i >> 6] = 1u64 << (i & 63);
            sup[2] = 1;
            bm_insert(&mut local, BM_TOTAL, (2, 2, sup, vec![0, i as u16 + 1]));
        }
        let alg = (17, 3, vec![0x1ffff, 0, 0], vec![130, 131, 132]);
        let selected = bm_merge(vec![alg.clone()], local.clone());
        assert_eq!(selected.len(), 128);
        assert!(selected.contains(&alg));
        assert_eq!(bm_merge(Vec::new(), local).len(), 128);
    }

    #[test]
    fn two_generator_subgroups_and_left_translates() {
        // D8, with rotations 0..4 and reflections 4..8.
        let d8 = |x: usize, y: usize| {
            let a = x % 4;
            let b = y % 4;
            (a + if x < 4 { b } else { (4 - b) % 4 }) % 4 + 4 * ((x / 4) ^ (y / 4))
        };
        let mut found = Vec::new();
        bm_subgroups(8, d8, |h| found.push(h.to_vec()));
        assert!(found.iter().any(|h| h == &[0, 2, 4, 6]));
        assert!(found.iter().all(|h| h.len() < 8));

        let h = [0, 4];
        let mut used = [false; 8];
        let mut cosets = Vec::new();
        bm_left_cosets(&h, &d8, &mut used, |c| cosets.push(c.to_vec()));
        assert!(cosets.contains(&vec![1, 5]));
        assert_eq!([d8(0, 1), d8(4, 1)], [1, 7]);

        // Z_40 \rtimes_{13} Z_8 (`640-16-40`, g = 320): a^i b^j has ID i + 40*j, with b a b^-1 = a^13.
        let action = [1usize, 13, 9, 37, 1, 13, 9, 37];
        let mul = |x: usize, y: usize| {
            (x % 40 + action[x / 40] * (y % 40)) % 40 + 40 * ((x / 40 + y / 40) % 8)
        };
        let want: Vec<_> = (0..320)
            .filter(|u| (u % 40) % 8 == 0 && (u / 40) % 2 == 0)
            .collect();
        assert_eq!(want.len(), 20);
        assert_ne!(mul(8, 80), mul(80, 8));
        let mut matches = 0;
        bm_subgroups(320, mul, |h| {
            if h == want.as_slice() {
                matches += 1;
            }
        });
        assert_eq!(matches, 1);
    }

    #[test]
    fn three_row_cancellation_has_the_exact_certificate() {
        let h = vec![vec![0b0011u64], vec![0b0110], vec![0b1100]];
        let vc = [vec![0usize], vec![0, 1], vec![1, 2], vec![2]];
        let best = bm_local(&h, |q| vc[q].iter().copied());
        let entry = best.iter().find(|e| e.3 == [0, 1, 2]).unwrap();
        assert_eq!(entry.0, 2);
        assert_eq!(entry.2, [0b1001]);
        for e in &best {
            let certified = e.3.iter().fold(0u64, |v, &r| v ^ h[usize::from(r)][0]);
            assert_eq!(e.2, [certified]);
            assert_eq!(e.0, certified.count_ones() as usize);
        }
    }
}

#[cfg(test)]
mod w27_bq_derived_tests {
    use super::*;
    use qedist_core::code::{CSSCode, Sector};
    use qedist_core::lp::SectorProblem;

    fn make_x_code(n: usize, hx: &[Vec<usize>], hz: &[Vec<usize>]) -> CsrCode {
        let css = CSSCode::from_sparse(
            Some("w27_bq_test".into()),
            n,
            hx,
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
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    fn prep_state(c: &CsrCode, selected: &[usize], blocked: &[usize]) -> SearchState {
        let mut s = SearchState::new(c, 16);
        for &q in selected {
            s.block_site(c, q);
            s.flip_add(c, q, false);
        }
        for &q in blocked {
            s.block_site(c, q);
        }
        let mut u = 0usize;
        for r in 0..c.m {
            if s.unsatisfied(r) {
                s.ids[u] = r as u32;
                u += 1;
            }
        }
        s.unsat_count = u;
        s
    }

    #[test]
    fn legacy_threshold_preserves_dense_lp_and_expands_sparse_pairs() {
        let hz: Vec<Vec<usize>> = (0..32usize)
            .map(|r| {
                let start = 6 + 4 * r;
                (0..6).chain(start..start + 4).collect()
            })
            .collect();
        let dense = make_x_code(6 + 4 * 32, &[], &hz);
        let base = W25DerivedHxPairs::mine_with_limit(&dense, 4096);
        assert!(base.pairs.len() >= 64);
        assert_eq!(W25DerivedHxPairs::mine(&dense), base);
        assert_eq!(W25DerivedHxPairs::mine_w27(&dense, 4096), base);
        assert!(base
            .pairs
            .iter()
            .all(|p| p.t == u16::MAX && p.len == 8 && p.sites[8..] == [0; 8]));

        let a: Vec<usize> = (0..10).collect();
        let b: Vec<usize> = (0..6).chain(10..14).collect();
        let c: Vec<usize> = (0..2).chain(14..22).collect();
        let expanded = make_x_code(22, &[], &[a, b, c]);
        let old = W25DerivedHxPairs::mine_with_limit(&expanded, 4096);
        let new = W25DerivedHxPairs::mine_w27(&expanded, 4096);
        assert_eq!(old.pairs.len(), 1);
        assert_eq!(new.pairs[0], old.pairs[0]);
        assert_eq!(
            new.pairs.iter().map(|p| p.len).collect::<Vec<_>>(),
            vec![8, 16, 16]
        );
    }

    #[test]
    fn uniform_w10_and_w8_mine_triples_and_pairs() {
        let hz = vec![
            vec![0, 1, 2, 3, 4, 5, 9, 10, 11, 12],
            vec![0, 1, 2, 6, 7, 8, 13, 14, 15, 16],
            vec![3, 4, 5, 6, 7, 8, 17, 18, 19, 20],
        ];
        let c = make_x_code(21, &[], &hz);
        assert_eq!(W25DerivedHxPairs::mine_with_limit(&c, 5632), W25DerivedHxPairs::empty());
        let idx = W25DerivedHxPairs::mine_w27(&c, 5632);
        let keys: Vec<_> = idx.pairs.iter().map(|p| (p.len, p.r, p.s, p.t)).collect();
        assert_eq!(
            keys,
            vec![
                (12, 0, 1, 2),
                (14, 0, 1, u16::MAX),
                (14, 0, 2, u16::MAX),
                (14, 1, 2, u16::MAX),
            ]
        );
        assert_eq!(idx.pairs_of_check(0), &[0, 1, 2]);
        assert_eq!(idx.pairs_of_check(1), &[0, 1, 3]);
        assert_eq!(idx.pairs_of_check(2), &[0, 2, 3]);

        let w8 = make_x_code(14, &[], &[(0..8).collect(), (0..2).chain(8..14).collect()]);
        assert!(!W25DerivedHxPairs::mine(&w8).active);
        assert_eq!(W25DerivedHxPairs::mine_w27(&w8, 4096).pairs[0].len, 12);
    }

    #[test]
    fn triple_conflict_unit_witness_and_stabilizer_unwind() {
        let hz = vec![
            vec![0, 1, 2, 3, 4],
            vec![0, 1, 2, 3, 5],
            vec![0, 1, 2, 3, 4, 5],
            vec![6, 7],
            (8..18).collect(),
        ];
        let hx = vec![vec![0, 1]];
        let mut c = make_x_code(18, &hx, &hz);
        assert!(c.parity.even);
        let mut sites = [0u16; 16];
        sites[..4].copy_from_slice(&[0, 1, 2, 3]);
        c.w25b_hx_pairs = W25DerivedHxPairs {
            active: true,
            pairs: vec![DerivedPair {
                r: 0,
                s: 1,
                t: 2,
                len: 4,
                sites,
            }],
            chk_off: vec![0, 1, 2, 3, 3, 3],
            chk_pairs: vec![0, 0, 0],
        };

        let mut conflict = prep_state(&c, &[0], &[1, 2, 3]);
        let (mut wt, mut b) = (1usize, 3usize);
        assert!(matches!(
            run_derived_hx_pairs_with_tjoin(&c, &mut conflict, &mut wt, &mut b, false, true),
            PruneDecision::Prune(PruneReason::Fractional)
        ));

        let mut logical = prep_state(&c, &[2], &[0, 3]);
        let (mut wt, mut b) = (1usize, 3usize);
        match run_derived_hx_pairs_with_tjoin(&c, &mut logical, &mut wt, &mut b, false, true) {
            PruneDecision::Witness(w) => {
                assert_eq!(w.weight, 2);
                assert_eq!(w.support, vec![1, 2]);
            }
            other => panic!("expected Witness {{1, 2}}, got {other:?}"),
        }

        // `#232` unwind on trivial stabilizer `{0, 1}` when `budget >= 2` preserves `{0, 1, 6, 7}`!
        let mut unwind = prep_state(&c, &[0], &[2, 3]);
        let (mut wt, mut b) = (1usize, 3usize);
        assert!(matches!(
            run_derived_hx_pairs_with_tjoin(&c, &mut unwind, &mut wt, &mut b, false, true),
            PruneDecision::Continue
        ));
        assert_eq!((wt, b), (1, 3));
        assert_eq!(unwind.selected.support(), vec![0]);

        let mut one_left = prep_state(&c, &[0], &[2, 3]);
        let (mut wt, mut b) = (1usize, 2usize);
        assert!(matches!(
            run_derived_hx_pairs_with_tjoin(&c, &mut one_left, &mut wt, &mut b, false, true),
            PruneDecision::Prune(PruneReason::Even)
        ));
    }

    #[test]
    fn triple_packs_short_live_supports_and_skips_long_ones() {
        let hz = vec![
            vec![0, 1, 2, 3, 4],
            vec![0, 1, 2, 3, 5],
            vec![0, 1, 2, 3, 4, 5],
            vec![6, 7],
            (8..18).collect(),
        ];
        let mut c = make_x_code(18, &[vec![0, 1]], &hz);
        let mut sites = [0u16; 16];
        sites[..4].copy_from_slice(&[0, 1, 2, 3]);
        c.w25b_hx_pairs = W25DerivedHxPairs {
            active: true,
            pairs: vec![DerivedPair {
                r: 0,
                s: 1,
                t: 2,
                len: 4,
                sites,
            }],
            chk_off: vec![0, 1, 2, 3, 3, 3],
            chk_pairs: vec![0, 0, 0],
        };

        let mut d2 = prep_state(&c, &[0, 6, 8], &[]);
        d2.used_bitboard_d2 = true;
        d2.completion_denom = 2;
        let (mut wt, mut b) = (3usize, 3usize);
        assert!(matches!(
            run_derived_hx_pairs_with_tjoin(&c, &mut d2, &mut wt, &mut b, false, true),
            PruneDecision::Continue
        ));
        assert_eq!((d2.completion_total, d2.load_ge1[0], d2.load_ge2[0]), (2, 14, 14));

        // 11-live static triple (`> 8` live) skips D2/D4 capacity consumption before `S18-Cut`.
        let mut rows = vec![
            vec![0, 1, 2, 3, 4, 5, 9, 10, 11, 12],
            vec![0, 1, 2, 6, 7, 8, 13, 14, 15, 16],
            vec![3, 4, 5, 6, 7, 8, 17, 18, 19, 20],
            vec![21, 22],
        ];
        let mut wide = make_x_code(23, &[], &rows);
        rows.clear();
        wide.w25b_hx_pairs = W25DerivedHxPairs::mine_w27(&wide, 4096);
        let mut long = prep_state(&wide, &[9, 21], &[]);
        long.used_bitboard_d2 = true;
        long.completion_denom = 2;
        let (mut wt, mut b) = (2usize, 2usize);
        assert!(matches!(
            run_derived_hx_pairs_with_tjoin(&wide, &mut long, &mut wt, &mut b, false, true),
            PruneDecision::Continue
        ));
        assert_eq!((long.completion_total, long.load_ge1[0], long.load_ge2[0]), (0, 0, 0));
    }
}
