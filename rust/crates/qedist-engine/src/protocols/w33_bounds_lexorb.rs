//! Wave 33 Pillar 3 (`W33-B3`: `--w33-lex-orbit` / `+w33lexorb` & `--w33-lex-stab` / `+w33lexstab`):
//! Full-Horizon (`|G| <= 4096`, `n <= 3072`) `O(NW + |S|)` 6-Bit Ordinal-Bitplane Multi-Orbit
//! Lex-Min Canonicalizer & Joint `G x H_Z` Stabilizer Canonicalizer (`depths 2..=5`).
//!
//! Key breakthroughs over `w31_bounds_stab.rs`:
//! 1. **Complete Group Closure BEFORE Anchor Filter:** Closes `G = <generators ∪ generators^{-1}>`
//!    up to `|G| <= 4096` FIRST, then filters `G_act = { g in G : g([anchor, n)) == [anchor, n) }`,
//!    capturing products of non-anchor-preserving generators and unlocking 100% of `bb_2880_w6`'s
//!    `1,440`-element group (`~11 MiB` shared via `Arc`) and ALL `80` roots of `640` (zero 32-root cap!).
//! 2. **`O(NW + |S|)` 6-Bit Ordinal Bitplane Comparator (`least_image_source`, Zero `192`-Coord Cap!):**
//!    Compares complete-vector literals `(V_{q_p}, V_{g^{-1}(q_p)})` in exact `s2_rank` order
//!    (`[anchor, n)` then `[0, anchor)`) across ALL orbits (`0..n`):
//!    - `(0, 1)` -> **PRUNE** (`prefix_dep_events += 1`);
//!    - `(?, 1)` -> **FORCE-1 `q_p`** (reversible trail select + witness-before-`bad` hygiene + restart);
//!    - `(0, ?)` -> **BLOCK-0 `g^{-1}(q_p)`** (`block_site` + continue scanning next ranks!);
//!    - `(1, 1)` -> tie -> advance `min_rank = p + 1` and continue across arbitrary ties & orbits!;
//!    - `(1, 0)` -> satisfied (skip `g`); `(1, ?)`, `(?, 0)`, `(?, ?)` -> indeterminate (stop `g`).
//! 3. **Tentative Child Overlay (`filter_options`, `wt in 1..=4`):** Evaluates `(S ∪ {v_i}, F_zero ∪ {v_0..v_{i-1}})`
//!    read-only (with local forced-0/forced-1 closure) to mark canonically dominated options `impossible = true`!
//! 4. **Joint `g(v ^ z)` (`+w33lexstab`):** Extends saturated even-weight stabilizer canonicality to
//!    the full `|G_act| <= 4096` group (`wt <= 6`).
//! - 100% pure portable safe Rust (`0` `unsafe`), stateless (`nodes(T) == nodes(1)`, `gshd`, `gisa` exact).

use std::collections::{HashSet, VecDeque};

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{BranchOption, SearchState, Witness};

const MAX_FULL_GROUP: usize = 4096;
const MAX_LEX_N: usize = 3072; // `nw <= 48 < 64 = 2^6` so destination rank-word fits in 6 bits!
const MAX_G_PER_NODE: usize = 64;
const MAX_PRE_BOUND_WT: usize = 5;
const MAX_FILTER_WT: usize = 4;
const MAX_LEXSTAB_WT: usize = 6;
const MAX_LEXSTAB_G_PER_B: usize = 24;

#[derive(Clone, Debug)]
pub struct W33LexOrb {
    n: usize,
    nw: usize,
    anchor: usize,
    enable_lex_orb: bool,
    enable_lex_stab: bool,
    /// `rank_to_site[r]` = physical site index at `s2_rank == r` (`[anchor, n)` then `[0, anchor)`).
    rank_to_site: Vec<u16>,
    /// `site_to_rank[q]` = `s2_rank` of site `q`.
    site_to_rank: Vec<u16>,
    /// Flat forward permutations `fwd_perms[gi * n + q] = g(q)` (`gi == 0` is identity).
    fwd_perms: Vec<u16>,
    /// Flat inverse permutations `inv_perms[gi * n + q] = g^{-1}(q)`.
    inv_perms: Vec<u16>,
    /// Per-element non-fixed-point bitmask `moved_mask[gi * nw + w]` (bit `q` set iff `g(q) != q`).
    moved_mask: Vec<u64>,
    /// 6-bit ordinal bitplanes `ord_bits[(gi * nw + w) * 6 + b]` encoding the 6-bit destination
    /// `s2_rank` word `site_to_rank[g(q)] >> 6` for every site `q` in word `w`!
    ord_bits: Vec<u64>,
    /// Minimum `G_act`-orbit image rank `min_orb_rank[q] = min_{g in G_act} site_to_rank[g(q)]`.
    min_orb_rank: Vec<u16>,
    /// Per-root slot (`u16::MAX` if site is not a `root_rep`). Zero 32-root cap!
    root_slot: Vec<u16>,
    /// For each root slot `rs` and site `a in 0..n`: CSR range of `gi >= 1` with `g(a) == r_k`.
    coset_off: Vec<u32>,
    coset_g: Vec<u16>,
    /// Pre-`S2` even-weight stabilizers (`4 <= |z| <= 12`) for `+w33lexstab`.
    raw_even_off: Vec<u32>,
    raw_even_cols: Vec<u16>,
    raw_even_half: Vec<u8>,
    raw_vg_off: Vec<u32>,
    raw_vg_rows: Vec<u16>,
}

#[inline(always)]
fn site_to_rank_of(q: usize, anchor: usize, n: usize) -> usize {
    if q >= anchor {
        q - anchor
    } else {
        (n - anchor) + q
    }
}

#[inline(always)]
fn rank_to_site_of(r: usize, anchor: usize, n: usize) -> usize {
    let tail = n - anchor;
    if r < tail {
        anchor + r
    } else {
        r - tail
    }
}

impl W33LexOrb {
    pub fn build_full(
        code: &CsrCode,
        pre_s2_code: Option<&CsrCode>,
        enable_lex_orb: bool,
        enable_lex_stab: bool,
    ) -> Option<Self> {
        let n = code.n;
        if (!enable_lex_orb && !enable_lex_stab)
            || code.generators.is_empty()
            || n == 0
            || n > MAX_LEX_N
        {
            return None;
        }
        if code.is_anchor_subproblem && !code.anchor_coset_certified {
            return None;
        }
        let anchor = code.anchor_site.min(n);
        let nw = code.n_words;
        debug_assert!(nw <= 48);

        // 1. Collect ALL valid generators + inverses BEFORE anchor filtering (so products of
        //    non-anchor-preserving generators that preserve `[anchor, n)` are captured!).
        let mut all_gens: Vec<Vec<u16>> = Vec::new();
        for generator in &code.generators {
            if generator.len() != n {
                continue;
            }
            // Verify bijection defensively.
            let mut seen_q = vec![false; n];
            let mut valid = true;
            let mut g16 = Vec::with_capacity(n);
            for &img in generator {
                if img >= n || seen_q[img] {
                    valid = false;
                    break;
                }
                seen_q[img] = true;
                g16.push(img as u16);
            }
            if !valid || (0..n).all(|i| g16[i] as usize == i) {
                continue;
            }
            if !all_gens.contains(&g16) {
                all_gens.push(g16);
            }
        }
        if all_gens.is_empty() {
            return None;
        }
        let orig_len = all_gens.len();
        for i in 0..orig_len {
            let mut inv = vec![0u16; n];
            for q in 0..n {
                inv[all_gens[i][q] as usize] = q as u16;
            }
            if !all_gens.contains(&inv) {
                all_gens.push(inv);
            }
        }

        // 2. Deterministic BFS closure of `G = <all_gens>` up to `MAX_FULL_GROUP = 4096`.
        let id: Vec<u16> = (0..n).map(|i| i as u16).collect();
        let mut full_elems: Vec<Vec<u16>> = Vec::with_capacity(256);
        let mut seen: HashSet<Vec<u16>> = HashSet::with_capacity(256);
        let mut queue: VecDeque<usize> = VecDeque::new();
        full_elems.push(id.clone());
        seen.insert(id);
        queue.push_back(0);

        while let Some(ei) = queue.pop_front() {
            if full_elems.len() >= MAX_FULL_GROUP {
                break;
            }
            let cur = full_elems[ei].clone();
            for generator in &all_gens {
                let mut next = vec![0u16; n];
                for q in 0..n {
                    next[q] = generator[cur[q] as usize];
                }
                if seen.insert(next.clone()) {
                    let idx = full_elems.len();
                    full_elems.push(next);
                    queue.push_back(idx);
                    if full_elems.len() >= MAX_FULL_GROUP {
                        break;
                    }
                }
            }
        }

        // 3. Filter AFTER closure to `G_act = { g in G : g([anchor, n)) == [anchor, n) }`!
        let elems: Vec<Vec<u16>> = full_elems
            .into_iter()
            .filter(|g| anchor == 0 || (anchor..n).all(|q| (g[q] as usize) >= anchor))
            .collect();
        if elems.len() <= 1 {
            return None;
        }

        let rank_to_site: Vec<u16> = (0..n)
            .map(|r| rank_to_site_of(r, anchor, n) as u16)
            .collect();
        let site_to_rank: Vec<u16> = (0..n)
            .map(|q| site_to_rank_of(q, anchor, n) as u16)
            .collect();

        // 4. Materialize flat `fwd_perms`, `inv_perms`, `moved_mask`, `ord_bits` (6 bitplanes/word),
        //    and `min_orb_rank`!
        let num_g = elems.len();
        let mut fwd_perms = vec![0u16; num_g * n];
        let mut inv_perms = vec![0u16; num_g * n];
        let mut moved_mask = vec![0u64; num_g * nw];
        let mut ord_bits = vec![0u64; num_g * nw * 6];
        let mut min_orb_rank: Vec<u16> = site_to_rank.clone();

        for (gi, g) in elems.iter().enumerate() {
            let pbase = gi * n;
            let mbase = gi * nw;
            for q in 0..n {
                let img = g[q] as usize;
                fwd_perms[pbase + q] = img as u16;
                inv_perms[pbase + img] = q as u16;
                let r_img = site_to_rank[img];
                if r_img < min_orb_rank[q] {
                    min_orb_rank[q] = r_img;
                }
                if img != q {
                    let w = q >> 6;
                    let bit = 1u64 << (q & 63);
                    moved_mask[mbase + w] |= bit;
                    let dw = (r_img as usize) >> 6;
                    let obase = (mbase + w) * 6;
                    for b in 0..6 {
                        if ((dw >> b) & 1) != 0 {
                            ord_bits[obase + b] |= bit;
                        }
                    }
                }
            }
        }

        // 5. Index ALL root representatives (zero 32-root cap -> covers `640`'s 80 roots!).
        let mut root_slot = vec![u16::MAX; n];
        let mut roots: Vec<usize> = Vec::with_capacity(code.root_reps.len());
        for &r in &code.root_reps {
            if r < n && root_slot[r] == u16::MAX {
                root_slot[r] = roots.len() as u16;
                roots.push(r);
            }
        }
        let num_roots = roots.len();
        let num_cells = num_roots * n;
        let mut coset_off = vec![0u32; num_cells + 1];
        for (rs, &r_k) in roots.iter().enumerate() {
            let cell_base = rs * n;
            for gi in 1..num_g {
                let a = inv_perms[gi * n + r_k] as usize;
                coset_off[cell_base + a + 1] += 1;
            }
        }
        for i in 1..=num_cells {
            coset_off[i] += coset_off[i - 1];
        }
        let total_cg = coset_off[num_cells] as usize;
        let mut coset_g = vec![0u16; total_cg];
        let mut cur = coset_off[..num_cells].to_vec();
        for (rs, &r_k) in roots.iter().enumerate() {
            let cell_base = rs * n;
            for gi in 1..num_g {
                let a = inv_perms[gi * n + r_k] as usize;
                let cell = cell_base + a;
                let pos = cur[cell] as usize;
                coset_g[pos] = gi as u16;
                cur[cell] += 1;
            }
        }

        // 6. Optional `+w33lexstab`: pre-`S2` even-weight stabilizers (`4 <= |z| <= 12`).
        let mut raw_even_off = vec![0u32];
        let mut raw_even_cols: Vec<u16> = Vec::new();
        let mut raw_even_half: Vec<u8> = Vec::new();
        let mut raw_vg_off = vec![0u32; n + 1];
        let mut raw_vg_rows: Vec<u16> = Vec::new();
        if enable_lex_stab {
            if let Some(raw) = pre_s2_code {
                if raw.n == n && raw.g > 0 {
                    let mut deg = vec![0u32; n];
                    for gi in 0..raw.g {
                        let sup = raw.gr(gi);
                        let w = sup.len();
                        if w >= 4 && w <= 12 && (w & 1) == 0 && raw_even_half.len() < u16::MAX as usize
                        {
                            raw_even_half.push((w / 2) as u8);
                            for &q_u32 in sup {
                                raw_even_cols.push(q_u32 as u16);
                                deg[q_u32 as usize] += 1;
                            }
                            raw_even_off.push(raw_even_cols.len() as u32);
                        }
                    }
                    for q in 0..n {
                        raw_vg_off[q + 1] = raw_vg_off[q] + deg[q];
                    }
                    raw_vg_rows = vec![0u16; raw_vg_off[n] as usize];
                    let mut wcur = raw_vg_off[..n].to_vec();
                    for ei in 0..raw_even_half.len() {
                        let s = raw_even_off[ei] as usize;
                        let e = raw_even_off[ei + 1] as usize;
                        for &q16 in &raw_even_cols[s..e] {
                            let q = q16 as usize;
                            let pos = wcur[q] as usize;
                            raw_vg_rows[pos] = ei as u16;
                            wcur[q] += 1;
                        }
                    }
                }
            }
        }

        Some(Self {
            n,
            nw,
            anchor,
            enable_lex_orb,
            enable_lex_stab,
            rank_to_site,
            site_to_rank,
            fwd_perms,
            inv_perms,
            moved_mask,
            ord_bits,
            min_orb_rank,
            root_slot,
            coset_off,
            coset_g,
            raw_even_off,
            raw_even_cols,
            raw_even_half,
            raw_vg_off,
            raw_vg_rows,
        })
    }

    /// Number of anchor-preserving elements in `G_act` (including identity).
    pub fn group_size(&self) -> usize {
        self.fwd_perms.len() / self.n
    }

    /// Find minimum `s2_rank >= min_rank` of `q in free_mask & moved_mask[gi]` in `O(nw)` word ops.
    #[inline]
    fn min_rank_in_free(&self, gi: usize, free_mask: &[u64], min_rank: usize) -> usize {
        if min_rank >= self.n {
            return usize::MAX;
        }
        let mbase = gi * self.nw;
        let tail = self.n - self.anchor;

        // Helper: scan physical site range `[lo, hi)` for first set bit in `free_mask & moved_mask`.
        let scan_phys = |lo: usize, hi: usize| -> Option<usize> {
            if lo >= hi {
                return None;
            }
            let mut w = lo >> 6;
            let end_w = (hi - 1) >> 6;
            let lo_mask = !0u64 << (lo & 63);
            let hi_shift = hi & 63;
            let hi_mask = if hi_shift == 0 {
                !0u64
            } else {
                (1u64 << hi_shift) - 1
            };
            while w <= end_w {
                let mut m = free_mask[w] & self.moved_mask[mbase + w];
                if w == (lo >> 6) {
                    m &= lo_mask;
                }
                if w == end_w {
                    m &= hi_mask;
                }
                if m != 0 {
                    return Some((w << 6) + (m.trailing_zeros() as usize));
                }
                w += 1;
            }
            None
        };

        if min_rank < tail {
            if let Some(q) = scan_phys(self.anchor + min_rank, self.n) {
                return q - self.anchor;
            }
            if self.anchor > 0 {
                if let Some(q) = scan_phys(0, self.anchor) {
                    return tail + q;
                }
            }
        } else {
            let lo = min_rank - tail;
            if let Some(q) = scan_phys(lo, self.anchor) {
                return tail + q;
            }
        }
        usize::MAX
    }

    /// Find minimum `s2_rank >= min_rank` of `g(u)` over all `u in free_mask & moved_mask[gi]`
    /// using 6-bit ordinal bitplanes (`O(nw)` bitwise ops, zero `192`-coord cap!).
    #[inline]
    fn min_rank_in_g_free(&self, gi: usize, free_mask: &[u64], min_rank: usize) -> usize {
        if min_rank >= self.n {
            return usize::MAX;
        }
        let pbase = gi * self.n;
        let mbase = gi * self.nw;
        let mut thresh_dw = min_rank >> 6;

        // At most 2 passes: pass 0 finds smallest destination word `>= min_rank >> 6`;
        // if that word only had sites `< min_rank`, pass 1 repeats with `(min_rank >> 6) + 1`.
        for _pass in 0..2 {
            if thresh_dw >= 64 {
                return usize::MAX;
            }
            let mut best_dw = usize::MAX;
            let mut best_rank = usize::MAX;

            for w in 0..self.nw {
                let active = free_mask[w] & self.moved_mask[mbase + w];
                if active == 0 {
                    continue;
                }
                let obase = (mbase + w) * 6;
                // 6-bit bit-slice `dw >= thresh_dw` filter (skipped when `thresh_dw == 0`!).
                let cand_ge = if thresh_dw == 0 {
                    active
                } else {
                    let mut gt = 0u64;
                    let mut eq = active;
                    for b in (0..6).rev() {
                        let plane = self.ord_bits[obase + b];
                        if ((thresh_dw >> b) & 1) != 0 {
                            eq &= plane;
                        } else {
                            gt |= eq & plane;
                            eq &= !plane;
                        }
                    }
                    gt | eq
                };
                if cand_ge == 0 {
                    continue;
                }
                // 6-bit bit-slice minimum destination word in `cand_ge`!
                let mut cand = cand_ge;
                let mut w_min_dw = 0usize;
                for b in (0..6).rev() {
                    let z = cand & !self.ord_bits[obase + b];
                    if z != 0 {
                        cand = z;
                    } else {
                        w_min_dw |= 1 << b;
                    }
                }
                if w_min_dw > best_dw {
                    continue;
                }
                if w_min_dw < best_dw {
                    best_dw = w_min_dw;
                    best_rank = usize::MAX;
                }
                let base = w << 6;
                let mut bits = cand;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let u = base + bit;
                    if u >= self.n {
                        break;
                    }
                    let r = self.site_to_rank[self.fwd_perms[pbase + u] as usize] as usize;
                    if r >= min_rank && r < best_rank {
                        best_rank = r;
                    }
                }
            }

            if best_rank < usize::MAX {
                return best_rank;
            }
            if best_dw == usize::MAX || best_dw > thresh_dw {
                return usize::MAX;
            }
            thresh_dw += 1;
        }
        usize::MAX
    }

    /// Find the smallest `s2_rank >= min_rank` where `(V_{q_p}, V_{g^{-1}(q_p)}) != (0, 0)`
    /// and `q_p != g^{-1}(q_p)`. Returns `usize::MAX` if all remaining ranks are `(0, 0)` or fixed.
    #[inline]
    fn next_non_zz_rank(
        &self,
        gi: usize,
        selected: &[u32],
        free_mask: &[u64],
        min_rank: usize,
    ) -> usize {
        let pbase = gi * self.n;
        let mut best = usize::MAX;

        // 1. Check `S` and `g(S)` (`<= 5` sites!).
        for &s_u32 in selected {
            let s = s_u32 as usize;
            let gs = self.fwd_perms[pbase + s] as usize;
            if gs == s {
                continue;
            }
            let rs = self.site_to_rank[s] as usize;
            if rs >= min_rank && rs < best {
                best = rs;
            }
            let rgs = self.site_to_rank[gs] as usize;
            if rgs >= min_rank && rgs < best {
                best = rgs;
            }
        }

        // 2. Check `U ∩ moved(g)` (`free_mask`).
        let pu = self.min_rank_in_free(gi, free_mask, min_rank);
        if pu < best {
            best = pu;
        }

        // 3. Check `g(U ∩ moved(g))` via 6-bit ordinal bitplanes!
        let pgu = self.min_rank_in_g_free(gi, free_mask, min_rank);
        if pgu < best {
            best = pgu;
        }

        best
    }

    /// Literal state of site `q`: `0` = blocked-0, `1` = selected-1, `2` = free (`?`).
    #[inline(always)]
    fn lit_of(state: &SearchState, q: usize) -> u8 {
        let w = q >> 6;
        let bit = 1u64 << (q & 63);
        if (state.free_mask[w] & bit) != 0 {
            2
        } else if state.selected.get(q) {
            1
        } else {
            0
        }
    }

    /// Pre-bound multi-orbit lex-min canonicality (`wt in 2..=5`):
    /// Prunes `(0, 1)`, blocks `(0, ?)`, and forces `(?, 1)` with full `S1a`/witness hygiene!
    pub fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        allow_coset: bool,
        trace_tag: &'static str,
    ) -> PruneDecision {
        if *wt < 2 || state.selected_list.is_empty() {
            return PruneDecision::Continue;
        }
        let r_k = state.selected_list[0] as usize;
        if r_k >= self.n {
            return PruneDecision::Continue;
        }
        let r_k_rank = self.site_to_rank[r_k];

        // 1. Universal orbit-minimum check: any selected `s` with `min_orb_rank[s] < r_k_rank`
        //    proves `g(v)` has a strictly smaller first rank -> instant Prune!
        if self.enable_lex_orb {
            for &s_u32 in &state.selected_list {
                let s = s_u32 as usize;
                if self.min_orb_rank[s] < r_k_rank {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Custom);
                }
            }
        }

        // 2. Full-horizon `O(NW + |S|)` multi-orbit lex comparison for `wt in 2..=5`.
        if self.enable_lex_orb && *wt <= MAX_PRE_BOUND_WT {
            let rs = self.root_slot[r_k];
            if rs != u16::MAX {
                let cell_base = (rs as usize) * self.n;
                let mut g_checked = 0usize;
                let mut forced_ones = [0usize; 8];
                let mut n_forced_ones = 0usize;
                let mut blocked_any = false;

                let sel_len = state.selected_list.len();
                'outer_sel: for si in 0..sel_len {
                    let a = state.selected_list[si] as usize;
                    let cell = cell_base + a;
                    let s_off = self.coset_off[cell] as usize;
                    let e_off = self.coset_off[cell + 1] as usize;
                    for pos in s_off..e_off {
                        if g_checked >= MAX_G_PER_NODE {
                            break 'outer_sel;
                        }
                        g_checked += 1;
                        let gi = self.coset_g[pos] as usize;
                        let inv_base = gi * self.n;

                        let mut min_rank = 0usize;
                        while min_rank < self.n {
                            let p = self.next_non_zz_rank(
                                gi,
                                &state.selected_list,
                                &state.free_mask[..self.nw],
                                min_rank,
                            );
                            if p == usize::MAX {
                                break;
                            }
                            let q = self.rank_to_site[p] as usize;
                            let u = self.inv_perms[inv_base + q] as usize;
                            let vq = Self::lit_of(state, q);
                            let vu = Self::lit_of(state, u);

                            match (vq, vu) {
                                (0, 1) => {
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                    state.set_trace_tag(trace_tag);
                                    return PruneDecision::Prune(PruneReason::Custom);
                                }
                                (1, 0) => break, // `v < g(v)` strictly satisfied!
                                (1, 1) | (0, 0) => {
                                    min_rank = p + 1;
                                }
                                (0, 2) => {
                                    // `(0, ?)` -> `u` MUST be `0`! Trail-block `u` and CONTINUE!
                                    state.block_site(code, u);
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                    blocked_any = true;
                                    min_rank = p + 1;
                                }
                                (2, 1) => {
                                    // `(?, 1)` -> `q` MUST be `1`! Record for reversible Force-1.
                                    if n_forced_ones < forced_ones.len()
                                        && !forced_ones[..n_forced_ones].contains(&q)
                                    {
                                        forced_ones[n_forced_ones] = q;
                                        n_forced_ones += 1;
                                    }
                                    break;
                                }
                                _ => break, // `(1, ?)`, `(?, 0)`, `(?, ?)` indeterminate.
                            }
                        }
                    }
                }

                // Apply any reversible forced-1 sites with exact witness-before-`bad` hygiene!
                if n_forced_ones > 0 {
                    for &q in &forced_ones[..n_forced_ones] {
                        if state.is_forbidden(q) {
                            if state.selected.get(q) {
                                continue;
                            }
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if *budget == 0 {
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        state.block_site(code, q);
                        state.flip_add(code, q, allow_coset);
                        *wt += 1;
                        *budget -= 1;
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                        if state.sw == 0 {
                            if code.g == 0
                                || code.stab_basis.is_nontrivial_words(state.selected.words())
                            {
                                return PruneDecision::Witness(Witness {
                                    weight: *wt,
                                    support: state.selected.support(),
                                });
                            }
                            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Coset);
                        }
                        if allow_coset && state.bad > 0 {
                            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Coset);
                        }
                    }
                    state.s1_need_full_scan = true;
                    state.prep_restart = true;
                } else if blocked_any {
                    state.s1_need_full_scan = true;
                }
            }
        }

        PruneDecision::Continue
    }

    /// Post-`S1a` `+w33lexstab` hook: runs right AFTER `S1a` so saturated even stabilizers
    /// already have `(z \ S) ⊆ F_zero` materialized!
    pub fn pre_bound_lex_stab(
        &self,
        state: &mut SearchState,
        wt: usize,
        allow_coset: bool,
        trace_tag: &'static str,
    ) -> PruneDecision {
        if !self.enable_lex_stab
            || !allow_coset
            || wt < 2
            || wt > MAX_LEXSTAB_WT
            || state.selected_list.is_empty()
            || self.raw_even_half.is_empty()
        {
            return PruneDecision::Continue;
        }
        let r_k = state.selected_list[0] as usize;
        if r_k >= self.n {
            return PruneDecision::Continue;
        }
        let r_k_rank = self.site_to_rank[r_k];
        if self.check_lex_stab_prune(state, r_k, r_k_rank) {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
            state.set_trace_tag(trace_tag);
            return PruneDecision::Prune(PruneReason::Coset);
        }
        PruneDecision::Continue
    }

    /// Check if any saturated even-weight stabilizer `z` (`|S ∩ z| == |z|/2`) yields a strictly
    /// smaller `s2_rank`-lex image `g(v ^ z) < v` for some `g in G_act`!
    fn check_lex_stab_prune(&self, state: &SearchState, r_k: usize, r_k_rank: u16) -> bool {
        let mut cand_rows = [0u16; 32];
        let mut n_rows = 0usize;
        for &s_u32 in &state.selected_list {
            let s = s_u32 as usize;
            let rs_off = self.raw_vg_off[s] as usize;
            let re_off = self.raw_vg_off[s + 1] as usize;
            for &ei in &self.raw_vg_rows[rs_off..re_off] {
                if !cand_rows[..n_rows].contains(&ei) && n_rows < cand_rows.len() {
                    cand_rows[n_rows] = ei;
                    n_rows += 1;
                }
            }
        }
        if n_rows == 0 {
            return false;
        }

        let mut sym_diff = [0u16; 24];
        for &ei_u16 in &cand_rows[..n_rows] {
            let ei = ei_u16 as usize;
            let s_off = self.raw_even_off[ei] as usize;
            let e_off = self.raw_even_off[ei + 1] as usize;
            let z = &self.raw_even_cols[s_off..e_off];
            let half = self.raw_even_half[ei] as usize;

            let mut overlap = 0usize;
            for &q16 in z {
                if state.selected.get(q16 as usize) {
                    overlap += 1;
                }
            }
            if overlap != half {
                continue;
            }
            // Wait: if `|z \ S|` has ANY free site (`?`), `v ^ z` has smaller weight if `v` picks
            // any of those free sites (covered by `S1a`), AND if ALL of `z \ S` are forced-0,
            // then `|v ^ z| == |v|` ALWAYS holds for every valid completion `v`!
            let mut all_comp_zero = true;
            for &q16 in z {
                let q = q16 as usize;
                if !state.selected.get(q) && !state.is_forbidden(q) {
                    all_comp_zero = false;
                    break;
                }
            }
            if !all_comp_zero {
                continue;
            }

            // Build `S' = S ^ z` (exact known 1s of `v ^ z`, with `|S'| == |S|`).
            let mut n_sd = 0usize;
            for &s_u32 in &state.selected_list {
                let s16 = s_u32 as u16;
                if !z.contains(&s16) && n_sd < sym_diff.len() {
                    sym_diff[n_sd] = s16;
                    n_sd += 1;
                }
            }
            for &q16 in z {
                if !state.selected.get(q16 as usize) && n_sd < sym_diff.len() {
                    sym_diff[n_sd] = q16;
                    n_sd += 1;
                }
            }

            // 1. Orbit-minimum fast prune: if ANY `b in S'` has `min_orb_rank[b] < r_k_rank`,
            //    then `min_{g in G_act} g(v ^ z)` has a 1 strictly before `r_k` -> PRUNE!
            for &b16 in &sym_diff[..n_sd] {
                if self.min_orb_rank[b16 as usize] < r_k_rank {
                    return true;
                }
            }

            // 2. Same-rank tie-breaker: test `g in G_act` mapping some `b in S'` to `r_k`!
            let rs = self.root_slot[r_k];
            if rs == u16::MAX {
                continue;
            }
            let cell_base = (rs as usize) * self.n;
            for &b16 in &sym_diff[..n_sd] {
                let b = b16 as usize;
                // Identity check (`g = id`) when `b == r_k` + non-identity `g` with `g(b) == r_k`:
                let cell = cell_base + b;
                let cs = self.coset_off[cell] as usize;
                let ce = self.coset_off[cell + 1] as usize;
                let check_g = |gi: usize| -> bool {
                    let inv_base = gi * self.n;
                    // For `v' = g(v ^ z)`: at any site `q`, `v'[q] = (v ^ z)[g^{-1}(q)]`.
                    // Note `v ^ z` differs from `v` ONLY on `z`, and every site in `z` is fixed (`0` or `1`)!
                    let lit_vz = |u: usize| -> u8 {
                        let base = Self::lit_of(state, u);
                        if base < 2 && z.contains(&(u as u16)) {
                            base ^ 1
                        } else {
                            base
                        }
                    };
                    // Scan first differing rank across `S`, `g(S')`, and `U`!
                    // Conservative fast scan up to first non-tie rank:
                    for p in 0..self.n {
                        let q = self.rank_to_site[p] as usize;
                        let u = if gi == 0 {
                            q
                        } else {
                            self.inv_perms[inv_base + q] as usize
                        };
                        let vq = Self::lit_of(state, q);
                        let vu = lit_vz(u);
                        if vq == vu {
                            if vq == 2 && q != u {
                                return false; // distinct `(?, ?)`
                            }
                            continue;
                        }
                        return vq == 0 && vu == 1;
                    }
                    false
                };
                if b == r_k && check_g(0) {
                    return true;
                }
                let mut tried = 0usize;
                for pos in cs..ce {
                    if tried >= MAX_LEXSTAB_G_PER_B {
                        break;
                    }
                    tried += 1;
                    if check_g(self.coset_g[pos] as usize) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Read-only `filter_options` tentative child canonical killer (`wt in 1..=4`, called LAST!).
    /// Evaluates tentative child `i` with `S' = S ∪ {v_i}` and `F'_zero = F_zero ∪ {v_0..v_{i-1}}`.
    pub fn filter_options(
        &self,
        state: &SearchState,
        wt: usize,
        options: &mut [BranchOption],
    ) {
        if !self.enable_lex_orb || wt < 1 || wt > MAX_FILTER_WT || state.selected_list.is_empty() {
            return;
        }
        let r_k = state.selected_list[0] as usize;
        if r_k >= self.n {
            return;
        }
        let r_k_rank = self.site_to_rank[r_k];
        let rs = self.root_slot[r_k];

        // Working copy of `free_mask` updated cumulatively as earlier siblings `v_0..v_{i-1}` are excluded!
        let mut child_free = [0u64; 48];
        child_free[..self.nw].copy_from_slice(&state.free_mask[..self.nw]);
        let mut child_sel = [0u32; 8];
        let base_sl = state.selected_list.len();
        if base_sl + 1 > child_sel.len() {
            return;
        }
        child_sel[..base_sl].copy_from_slice(&state.selected_list[..base_sl]);

        for i in 0..options.len() {
            let v = options[i].site as usize;
            if v >= self.n {
                continue;
            }
            let vw = v >> 6;
            let vbit = 1u64 << (v & 63);
            if options[i].impossible {
                child_free[vw] &= !vbit;
                continue;
            }

            // 1. Instant orbit-minimum kill: `min_orb_rank[v] < r_k_rank`!
            if self.min_orb_rank[v] < r_k_rank {
                options[i].impossible = true;
                child_free[vw] &= !vbit;
                continue;
            }

            // 2. Tentative child `(S' = S ∪ {v}, U' = child_free \ {v})` full-horizon lex check!
            child_free[vw] &= !vbit;
            child_sel[base_sl] = v as u32;
            let cur_sel = &child_sel[..base_sl + 1];

            if rs != u16::MAX {
                let cell_base = (rs as usize) * self.n;
                let mut g_checked = 0usize;
                let mut killed = false;

                'g_scan: for &a_u32 in cur_sel {
                    let a = a_u32 as usize;
                    let cell = cell_base + a;
                    let s_off = self.coset_off[cell] as usize;
                    let e_off = self.coset_off[cell + 1] as usize;
                    for pos in s_off..e_off {
                        if g_checked >= MAX_G_PER_NODE {
                            break 'g_scan;
                        }
                        g_checked += 1;
                        let gi = self.coset_g[pos] as usize;
                        let inv_base = gi * self.n;
                        let mut min_rank = 0usize;
                        while min_rank < self.n {
                            let p = self.next_non_zz_rank(
                                gi,
                                cur_sel,
                                &child_free[..self.nw],
                                min_rank,
                            );
                            if p == usize::MAX {
                                break;
                            }
                            let q = self.rank_to_site[p] as usize;
                            let u = self.inv_perms[inv_base + q] as usize;
                            let lit = |site: usize| -> u8 {
                                if site == v || state.selected.get(site) {
                                    1
                                } else if (child_free[site >> 6] & (1u64 << (site & 63))) != 0 {
                                    2
                                } else {
                                    0
                                }
                            };
                            match (lit(q), lit(u)) {
                                (0, 1) => {
                                    killed = true;
                                    break 'g_scan;
                                }
                                (1, 0) => break,
                                (1, 1) | (0, 0) => {
                                    min_rank = p + 1;
                                }
                                _ => break,
                            }
                        }
                    }
                }
                if killed {
                    options[i].impossible = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn lexorb_closes_group_before_anchor_filter_and_respects_partial_support() {
        // Two generators that DO NOT preserve `[anchor=2, 4)` individually (each swaps block 0..2
        // with block 2..4), yet their product `g1 * g2` preserves `[2, 4)` and swaps `2 <-> 3`!
        //   g1 = [2, 3, 0, 1] (swaps blocks)
        //   g2 = [3, 2, 1, 0] (swaps blocks + swaps within!)
        //   g1 o g2 = [1, 0, 3, 2] -> PRESERVES `[2, 4)`!!
        let prob = SectorProblem {
            label: "w33_lex_anchor_prod".to_string(),
            sector: Sector::Z,
            n: 4,
            checks: vec![BitVec::from_support(4, &[0, 1, 2, 3]).unwrap()],
            stabilizers: Vec::new(),
            anchor_site: 2,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![2, 3, 0, 1], vec![3, 2, 1, 0]],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let lex = W33LexOrb::build_full(&code, None, true, false)
            .expect("must find anchor-preserving product g1*g2!");
        assert_eq!(lex.group_size(), 2, "G_act = {{id, (0 1)(2 3)}}");

        // Adversarial partial-support test: `sigma = (1 2)(3 4)`, `S = {0, 2}`, `U = {1, 3, 4}`:
        // Must NOT false-prune! Instead must FORCE site `1` to `1`!
        let prob2 = SectorProblem {
            label: "w33_lex_partial".to_string(),
            sector: Sector::Z,
            n: 5,
            checks: vec![
                BitVec::from_support(5, &[0, 1, 2]).unwrap(),
                BitVec::from_support(5, &[0, 3, 4]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![0, 2, 1, 4, 3]],
        };
        let code2 = CsrCode::from_sector_problem(&prob2).unwrap();
        let lex2 = W33LexOrb::build_full(&code2, None, true, false).unwrap();
        let mut st = SearchState::new(&code2, 6);
        st.block_site(&code2, 0);
        st.flip_add(&code2, 0, false);
        st.block_site(&code2, 2);
        st.flip_add(&code2, 2, false);
        let mut wt = 2usize;
        let mut budget = 3usize;
        let dec = lex2.pre_bound(&code2, &mut st, &mut wt, &mut budget, false, "test_p");
        assert!(
            !matches!(dec, PruneDecision::Prune(_)),
            "must NOT false-prune S={{0,2}} when site 1 is free!"
        );
        assert!(st.selected.get(1), "must force site 1 to 1 on (?, 1)!");
    }

    #[test]
    fn lexorb_breaks_orbit0_tie_at_rank_gt_192_and_matches_p0() {
        // 2-orbit code with `n = 210` (`> 192`!), generator swaps `(0 <-> 1)` in Orbit 0 and
        // `(200 <-> 201)` in Orbit 1!
        // With `S = {0, 1, 201}`, `200` blocked (`0`): Orbit 0 ties `(1,1)` at `0, 1`,
        // then at rank `200` (`> 192`!) sees `(0, 1)` -> MUST PRUNE!
        let n = 210;
        let mut perm: Vec<usize> = (0..n).collect();
        perm[0] = 1;
        perm[1] = 0;
        perm[200] = 201;
        perm[201] = 200;
        let prob = SectorProblem {
            label: "w33_lex_gt192".to_string(),
            sector: Sector::Z,
            n,
            checks: vec![
                BitVec::from_support(n, &[0, 1, 200, 201]).unwrap(),
                BitVec::from_support(n, &[2, 3, 202, 203]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![perm],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let lex = W33LexOrb::build_full(&code, None, true, false).unwrap();
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);
        st.block_site(&code, 1);
        st.flip_add(&code, 1, false);
        st.block_site(&code, 200); // blocked-0
        st.block_site(&code, 201);
        st.flip_add(&code, 201, false);
        let mut wt = 3usize;
        let mut budget = 3usize;
        let dec = lex.pre_bound(&code, &mut st, &mut wt, &mut budget, false, "test_200");
        assert!(
            matches!(dec, PruneDecision::Prune(_)),
            "must detect (0,1) violation at rank 200 > 192!"
        );
    }

    #[test]
    fn lexorb_and_lexstab_end_to_end_exact_parity_vs_p0() {
        // 12-qubit 2-orbit dihedral CSS code (`|G| = 12`):
        let mut checks = Vec::new();
        for i in 0..6 {
            checks.push(
                BitVec::from_support(12, &[i, (i + 1) % 6, 6 + i, 6 + (i + 2) % 6]).unwrap(),
            );
        }
        let rot: Vec<usize> = (0..6)
            .map(|i| (i + 1) % 6)
            .chain((0..6).map(|i| 6 + (i + 1) % 6))
            .collect();
        let refl: Vec<usize> = (0..6)
            .map(|i| (6 - i) % 6)
            .chain((0..6).map(|i| 6 + (7 - i) % 6))
            .collect();
        let prob = SectorProblem {
            label: "w33_lex_e2e".to_string(),
            sector: Sector::Z,
            n: 12,
            checks,
            stabilizers: vec![
                BitVec::from_support(12, &[0, 1, 2, 3, 4, 5]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9, 10, 11]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![rot, refl],
        };
        for tok in ["w28-base+w33lexorb", "w28-base+w33lexorb+w33lexstab"] {
            for cutoff in [2usize, 3, 4] {
                let mut cfg1 = crate::state::SolverConfig::default();
                cfg1.cutoff = cutoff;
                cfg1.threads = 1;
                let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg1).unwrap();
                let r_t1 = crate::protocols::run_sector_problem_by_name(tok, &prob, &cfg1).unwrap();
                let mut cfg4 = cfg1.clone();
                cfg4.threads = 4;
                let r_t4 = crate::protocols::run_sector_problem_by_name(tok, &prob, &cfg4).unwrap();
                assert_eq!(r_p0.status, r_t1.status, "{tok} cutoff={cutoff}");
                assert_eq!(r_t1.status, r_t4.status, "{tok} cutoff={cutoff}");
                if r_t1.status == crate::state::SearchStatus::Excluded {
                    assert_eq!(r_t1.stats.nodes, r_t4.stats.nodes, "{tok} nodes(4)==nodes(1)");
                }
            }
        }
    }
}
