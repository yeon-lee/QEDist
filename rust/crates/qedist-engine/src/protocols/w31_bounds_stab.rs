//! Wave 31 `W31-B2` (`--w31-deep-stab` / `+w31deepstab`):
//! Multi-Tie Depth-2/3 `(1, 1)`-Crossing Lex-Stabilizer Canonicalizer & `filter_options` Twin Killer.
//!
//! Fixes the `a8.rs` depth-1 halt (where `a8_next_off` scans `free | selected` and stops at the
//! first selected site):
//! - Targets the EXACT same `S2`-compatible global canonical representative:
//!   `v* = argmin_{v in M} (|v|, lex_s2_rank(v))`, where `lex_s2_rank(u) < lex_s2_rank(v)` iff at
//!   the smallest `s2_rank` coordinate `q` where `u[q] != v[q]`, `u[q] = 1` and `v[q] = 0`.
//! - Uses `G_act = <{ g in code.generators : g([anchor, n)) == [anchor, n) }>` (so BB/LP anchor
//!   sectors retain all diagonal shifts!).
//! - Scans in exact `s2_rank` order:
//!   1. Phase 1: `p in [anchor, r_k)` (all `alpha_p = 0`; O(1) via precomputed `inv[p] >= r_k` list!)
//!   2. Phase 2: `p == r_k` (guaranteed `(1, 1)` tie since `g(a) = r_k` for `a in S`)
//!   3. Phase 3: `p in (r_k + 1)..n` (crosses ANY number of `(1, 1)` selected ties!)
//!   4. Phase 4 (`anchor > 0` only): `p in 0..anchor` if ties persist through `n - 1`!
//! - Handles `(0, 1)` Prune, `(0, ?)` forced-0 trail-blocking (continuing scan!), and `(?, 1)`
//!   forced-1 selection with mandatory `budget == 0` / `bad > 0` / `sw == 0` nontrivial witness hygiene.
//! - Runs read-only `filter_options` canonical twin killer STRICTLY LAST in `w6.rs::filter_options`,
//!   treating `S' = S ∪ {opts[i].site}` and `F'_zero = (F \ S) ∪ {opts[0..i].site}`.
//! - 100% stateless (`nodes(T) == nodes(1)`, 5-ISA `gisa` exact); O(1) `None` skip on `|Aut| == 1`!

use std::collections::{HashSet, VecDeque};

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{BranchOption, SearchState, Witness};

const MAX_GROUP_ELEMS: usize = 4096;
const MAX_GROUP_CELLS: usize = 2_500_000;
const MAX_G_PER_NODE: usize = 32;
const MAX_PRE_BOUND_WT: usize = 5;
const MAX_FILTER_WT: usize = 4;
const MAX_CCANON_WT: usize = 6;
const MAX_CCANON_G_PER_B: usize = 16;

#[derive(Clone, Debug)]
pub struct W31DeepStab {
    n: usize,
    anchor: usize,
    enable_deep_stab: bool,
    enable_coset_canon: bool,
    /// Flat inverse permutations `inv_perms[gi * n + q] = g^{-1}(q)` (`gi == 0` is identity).
    inv_perms: Vec<u16>,
    /// Minimum `G_act`-orbit image `min_orb[q] = min_{g in G_act} g(q)` for `q in 0..n`.
    min_orb: Vec<u16>,
    /// Per-root slot (`u16::MAX` if site is not a root_rep).
    root_slot: Vec<u16>,
    /// For each root slot `rs` and site `a in 0..n`: CSR range of group element indices `gi >= 1`
    /// satisfying `g(a) == r_k` (equivalently `inv_perms[gi * n + r_k] == a`).
    coset_off: Vec<u32>,
    coset_g: Vec<u16>,
    /// Precomputed Phase-1 cross-boundary inverse sites `inv[p] >= r_k` for `p in anchor..r_k`
    /// indexed by the same CSR position as `coset_g[pos]`!
    pre_off: Vec<u32>,
    pre_sites: Vec<u16>,
    /// Wave 31b `W31b-CosetCanon` (`+w31ccanon`): pre-`S2` even-weight stabilizers (`4 <= |z| <= 12`).
    raw_even_off: Vec<u32>,
    raw_even_cols: Vec<u16>,
    raw_even_half: Vec<u8>,
    raw_vg_off: Vec<u32>,
    raw_vg_rows: Vec<u16>,
}

impl W31DeepStab {
    /// Build `W31DeepStab` for `code` (`+w31deepstab` only).
    pub fn build(code: &CsrCode) -> Option<Self> {
        Self::build_full(code, None, true, false)
    }

    /// Build `W31DeepStab` + optional `W31b-CosetCanon` (`+w31ccanon`) from post-`S2` `code` and
    /// pre-`S2` `pre_s2_code`. Returns `None` on `|Aut| == 1` or ineligible anchor subproblem.
    pub fn build_full(
        code: &CsrCode,
        pre_s2_code: Option<&CsrCode>,
        enable_deep_stab: bool,
        enable_coset_canon: bool,
    ) -> Option<Self> {
        let n = code.n;
        if (!enable_deep_stab && !enable_coset_canon)
            || code.generators.is_empty()
            || n == 0
            || n > u16::MAX as usize
        {
            return None;
        }
        if code.is_anchor_subproblem && !code.anchor_coset_certified {
            return None;
        }
        let anchor = code.anchor_site.min(n);

        // Filter generators preserving `[anchor, n)` setwise.
        let mut act_gens: Vec<Vec<u16>> = Vec::new();
        for g in &code.generators {
            if g.len() != n {
                continue;
            }
            if anchor > 0 && !(anchor..n).all(|q| g[q] >= anchor) {
                continue;
            }
            let g16: Vec<u16> = g.iter().map(|&x| x as u16).collect();
            if !(0..n).all(|i| g16[i] as usize == i) {
                act_gens.push(g16);
            }
        }
        if act_gens.is_empty() {
            return None;
        }

        // Also include inverses of generators so bounded BFS explores symmetrically.
        let orig_len = act_gens.len();
        for i in 0..orig_len {
            let mut inv = vec![0u16; n];
            for q in 0..n {
                inv[act_gens[i][q] as usize] = q as u16;
            }
            if !act_gens.contains(&inv) {
                act_gens.push(inv);
            }
        }

        // Enumerate verified elements of `G_act` via deterministic BFS up to cap.
        let elem_cap = MAX_GROUP_ELEMS.min((MAX_GROUP_CELLS / n).max(2));
        let id: Vec<u16> = (0..n).map(|i| i as u16).collect();
        let mut elems: Vec<Vec<u16>> = Vec::with_capacity(elem_cap.min(256));
        let mut seen: HashSet<Vec<u16>> = HashSet::with_capacity(elem_cap.min(256));
        let mut queue: VecDeque<usize> = VecDeque::new();
        elems.push(id.clone());
        seen.insert(id);
        queue.push_back(0);

        while let Some(ei) = queue.pop_front() {
            if elems.len() >= elem_cap {
                break;
            }
            let cur = elems[ei].clone();
            for gen in &act_gens {
                let mut next = vec![0u16; n];
                for q in 0..n {
                    next[q] = gen[cur[q] as usize];
                }
                if seen.insert(next.clone()) {
                    let idx = elems.len();
                    elems.push(next);
                    queue.push_back(idx);
                    if elems.len() >= elem_cap {
                        break;
                    }
                }
            }
        }
        if elems.len() <= 1 {
            return None;
        }

        // Materialize flat `inv_perms[gi * n + q] = g^{-1}(q)` and `min_orb[q] = min_g g(q)`.
        let num_g = elems.len();
        let mut inv_perms = vec![0u16; num_g * n];
        let mut min_orb: Vec<u16> = (0..n).map(|q| q as u16).collect();
        for (gi, g) in elems.iter().enumerate() {
            let base = gi * n;
            for q in 0..n {
                let img = g[q];
                inv_perms[base + (img as usize)] = q as u16;
                if img < min_orb[q] {
                    min_orb[q] = img;
                }
            }
        }

        // Build per-root coset CSR index for `code.root_reps`.
        let mut root_slot = vec![u16::MAX; n];
        let mut roots: Vec<usize> = Vec::new();
        for &r in &code.root_reps {
            if r >= anchor && r < n && root_slot[r] == u16::MAX {
                root_slot[r] = roots.len() as u16;
                roots.push(r);
            }
        }
        if roots.is_empty() {
            return None;
        }
        let num_roots = roots.len();
        const MAX_ROOT_CELLS: usize = 16_000_000;
        const MAX_PRE_SITES: usize = 4_000_000;
        let Some(total_buckets) = num_roots.checked_mul(n) else {
            return None;
        };
        if total_buckets > MAX_ROOT_CELLS {
            return None;
        }
        let mut counts = vec![0u32; total_buckets];
        for (rs, &r_k) in roots.iter().enumerate() {
            let r_base = rs * n;
            for gi in 1..num_g {
                let a = inv_perms[gi * n + r_k] as usize;
                counts[r_base + a] += 1;
            }
        }
        let mut coset_off = vec![0u32; total_buckets + 1];
        let mut acc = 0u32;
        for b in 0..total_buckets {
            coset_off[b] = acc;
            acc += counts[b];
        }
        coset_off[total_buckets] = acc;
        if acc == 0 {
            return None;
        }
        let mut coset_g = vec![0u16; acc as usize];
        let mut cursor = coset_off[..total_buckets].to_vec();
        for (rs, &r_k) in roots.iter().enumerate() {
            let r_base = rs * n;
            for gi in 1..num_g {
                let a = inv_perms[gi * n + r_k] as usize;
                let pos = cursor[r_base + a] as usize;
                cursor[r_base + a] += 1;
                coset_g[pos] = gi as u16;
            }
        }

        // Precompute Phase-1 cross-boundary inverse sites `inv[p] >= r_k` for `p in anchor..r_k`.
        let mut pre_off = Vec::with_capacity(coset_g.len() + 1);
        let mut pre_sites = Vec::new();
        for (rs, &r_k) in roots.iter().enumerate() {
            let r_base = rs * n;
            for a in 0..n {
                let s = coset_off[r_base + a] as usize;
                let e = coset_off[r_base + a + 1] as usize;
                for pos in s..e {
                    pre_off.push(pre_sites.len() as u32);
                    if r_k > anchor {
                        let gi = coset_g[pos] as usize;
                        let inv = &inv_perms[gi * n..(gi + 1) * n];
                        for p in anchor..r_k {
                            let u = inv[p] as usize;
                            if u >= r_k {
                                if pre_sites.len() >= MAX_PRE_SITES {
                                    return None;
                                }
                                pre_sites.push(u as u16);
                            }
                        }
                    }
                }
            }
        }
        pre_off.push(pre_sites.len() as u32);

        // Optional `W31b-CosetCanon`: index pre-`S2` even-weight stabilizers (`4 <= |z| <= 12`).
        let mut raw_even_off = Vec::new();
        let mut raw_even_cols = Vec::new();
        let mut raw_even_half = Vec::new();
        let mut raw_vg_off = Vec::new();
        let mut raw_vg_rows = Vec::new();
        let mut ccanon_active = false;
        if enable_coset_canon {
            if let Some(raw_c) = pre_s2_code {
                if raw_c.n == n && raw_c.g > 0 {
                    let mut vg_deg = vec![0u32; n];
                    for gi in 0..raw_c.g {
                        let cols = raw_c.gr(gi);
                        let w = cols.len();
                        if w >= 4 && w <= 12 && (w & 1) == 0 && raw_even_half.len() < u16::MAX as usize {
                            raw_even_off.push(raw_even_cols.len() as u32);
                            raw_even_half.push((w >> 1) as u8);
                            for &q_u32 in cols {
                                let q = q_u32 as usize;
                                raw_even_cols.push(q as u16);
                                vg_deg[q] += 1;
                            }
                        }
                    }
                    raw_even_off.push(raw_even_cols.len() as u32);
                    let num_ez = raw_even_half.len();
                    if num_ez > 0 {
                        raw_vg_off.resize(n + 1, 0);
                        let mut tot = 0u32;
                        for q in 0..n {
                            raw_vg_off[q] = tot;
                            tot += vg_deg[q];
                        }
                        raw_vg_off[n] = tot;
                        raw_vg_rows.resize(tot as usize, 0);
                        let mut cur = raw_vg_off[..n].to_vec();
                        for zi in 0..num_ez {
                            let s = raw_even_off[zi] as usize;
                            let e = raw_even_off[zi + 1] as usize;
                            for &q_u16 in &raw_even_cols[s..e] {
                                let q = q_u16 as usize;
                                let p = cur[q] as usize;
                                cur[q] += 1;
                                raw_vg_rows[p] = zi as u16;
                            }
                        }
                        ccanon_active = true;
                    }
                }
            }
        }
        if !enable_deep_stab && !ccanon_active {
            return None;
        }

        Some(Self {
            n,
            anchor,
            enable_deep_stab,
            enable_coset_canon: ccanon_active,
            inv_perms,
            min_orb,
            root_slot,
            coset_off,
            coset_g,
            pre_off,
            pre_sites,
            raw_even_off,
            raw_even_cols,
            raw_even_half,
            raw_vg_off,
            raw_vg_rows,
        })
    }

    #[inline(always)]
    fn status_live(state: &SearchState, q: usize) -> u8 {
        if state.selected.get(q) {
            1
        } else if state.is_forbidden(q) {
            0
        } else {
            2 // free `?`
        }
    }

    /// Theorem B2.1 in-node multi-tie `(1, 1)`-crossing lex canonicalizer (`wt in 2..=5`).
    pub fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        use_coset: bool,
    ) -> PruneDecision {
        if !self.enable_deep_stab
            || *wt < 2
            || *wt > MAX_PRE_BOUND_WT
            || state.selected_list.is_empty()
        {
            return PruneDecision::Continue;
        }
        let r_k = state.selected_list[0] as usize;
        if r_k < self.anchor || r_k >= self.n {
            return PruneDecision::Continue;
        }
        let rs = self.root_slot[r_k];
        if rs == u16::MAX {
            return PruneDecision::Continue;
        }
        let r_base = (rs as usize) * self.n;

        // Collect up to `MAX_G_PER_NODE` distinct `(pos, gi)` entries from `coset_to_root[r_k][a]`
        // across `a in selected_list` (starting with `a == r_k`, i.e., `Stab(r_k)`!).
        let mut g_list = [(0usize, 0usize); MAX_G_PER_NODE];
        let mut g_len = 0usize;
        for &a_u32 in &state.selected_list {
            let a = a_u32 as usize;
            if a >= self.n {
                continue;
            }
            let s = self.coset_off[r_base + a] as usize;
            let e = self.coset_off[r_base + a + 1] as usize;
            for pos in s..e {
                let gi = self.coset_g[pos] as usize;
                // Deduplicate tiny list (`<= 32`).
                if g_list[..g_len].iter().any(|&(_, prev)| prev == gi) {
                    continue;
                }
                g_list[g_len] = (pos, gi);
                g_len += 1;
                if g_len >= MAX_G_PER_NODE {
                    break;
                }
            }
            if g_len >= MAX_G_PER_NODE {
                break;
            }
        }
        if g_len == 0 {
            return PruneDecision::Continue;
        }

        let n = self.n;
        let anchor = self.anchor;
        let blk_start = state.trail_mark();

        for idx in 0..g_len {
            let (pos, gi) = g_list[idx];
            let inv = &self.inv_perms[gi * n..(gi + 1) * n];

            // Phase 1: `p in [anchor, r_k)` (`alpha_p == 0` always!).
            let ps = self.pre_off[pos] as usize;
            let pe = self.pre_off[pos + 1] as usize;
            for &u_u16 in &self.pre_sites[ps..pe] {
                let u = u_u16 as usize;
                if state.selected.get(u) {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                if !state.is_forbidden(u) {
                    state.block_site(code, u);
                }
            }

            // Phase 3 (`r_k + 1 .. n`) then Phase 4 (`0 .. anchor` if `anchor > 0`):
            // exact `s2_rank` order!
            let phase_ranges = [(r_k + 1, n), (0, anchor)];
            let num_phases = if anchor > 0 { 2 } else { 1 };
            'scan: for ph in 0..num_phases {
                let (lo, hi) = phase_ranges[ph];
                for q in lo..hi {
                    let u = unsafe { *inv.get_unchecked(q) } as usize;
                    if u == q {
                        continue;
                    }
                    let alpha = Self::status_live(state, q);
                    let beta = Self::status_live(state, u);
                    match (alpha, beta) {
                        (0, 0) | (1, 1) => continue,
                        (0, 1) => {
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        (0, 2) => {
                            // `(0, ?)` -> force `u = g^{-1}(q)` to `0` and CONTINUE scanning!
                            state.block_site(code, u);
                        }
                        (2, 1) => {
                            // `(?, 1)` -> force `q` to `1` (Mandatory Hygiene!).
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            if *budget == 0 {
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                            state.block_site(code, q);
                            state.flip_add(code, q, use_coset);
                            *wt += 1;
                            *budget -= 1;
                            if use_coset && state.bad > 0 {
                                return PruneDecision::Prune(PruneReason::Coset);
                            }
                            if state.sw == 0 {
                                if code.stab_basis.is_nontrivial_words(state.selected.words()) {
                                    let sup = state.selected.support();
                                    return PruneDecision::Witness(Witness {
                                        weight: sup.len(),
                                        support: sup,
                                    });
                                } else {
                                    state.hom_dep_events = state.hom_dep_events.wrapping_add(1);
                                    return PruneDecision::Prune(PruneReason::Custom);
                                }
                            }
                            state.s1_need_full_scan = true;
                            state.prep_restart = true;
                            return PruneDecision::Continue;
                        }
                        // `(1, 0)` satisfied; `(1, ?)`, `(?, 0)`, `(?, ?)` undetermined.
                        _ => break 'scan,
                    }
                }
            }
        }

        if state.trail_mark() > blk_start {
            state.s1_need_full_scan = true;
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        PruneDecision::Continue
    }

    /// Wave 31b `W31b-CosetCanon` (`--w31-coset-canon` / `+w31ccanon`, Theorem W31b-3):
    /// Joint `G x H_Z` saturated-stabilizer lex-canonicality `v* <=_{s2_rank} g(v* ^ z)`.
    /// Called right after `S1a` in `w6.rs::pre_bound_inner` so `(z \ S) ⊆ F_zero` is materialized!
    pub fn pre_bound_coset_canon(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        use_coset: bool,
    ) -> PruneDecision {
        if !self.enable_coset_canon
            || !use_coset
            || *wt < 2
            || *wt > MAX_CCANON_WT
            || state.selected_list.is_empty()
        {
            return PruneDecision::Continue;
        }
        let r_k = state.selected_list[0] as usize;
        if r_k < self.anchor || r_k >= self.n {
            return PruneDecision::Continue;
        }
        let rs = self.root_slot[r_k];
        if rs == u16::MAX {
            return PruneDecision::Continue;
        }
        let r_base = (rs as usize) * self.n;
        let n = self.n;
        let anchor = self.anchor;
        let blk_start = state.trail_mark();

        // Collect up to 32 distinct candidate raw even stabilizers incident to `selected_list`.
        let mut seen_z = [0u16; 32];
        let mut seen_len = 0usize;
        for &sel_u32 in &state.selected_list {
            let sel = sel_u32 as usize;
            if sel >= n {
                continue;
            }
            let vs = self.raw_vg_off[sel] as usize;
            let ve = self.raw_vg_off[sel + 1] as usize;
            for &zi in &self.raw_vg_rows[vs..ve] {
                if seen_z[..seen_len].contains(&zi) {
                    continue;
                }
                seen_z[seen_len] = zi;
                seen_len += 1;
                if seen_len >= seen_z.len() {
                    break;
                }
            }
            if seen_len >= seen_z.len() {
                break;
            }
        }

        for idx_z in 0..seen_len {
            let zi = seen_z[idx_z] as usize;
            let zs = self.raw_even_off[zi] as usize;
            let ze = self.raw_even_off[zi + 1] as usize;
            let z_cols = &self.raw_even_cols[zs..ze];
            let half = self.raw_even_half[zi] as usize;

            let mut ov = 0usize;
            let mut free_unsel = 0usize;
            let mut b_list = [0u16; 6];
            let mut b_len = 0usize;
            for &q_u16 in z_cols {
                let q = q_u16 as usize;
                if state.selected.get(q) {
                    ov += 1;
                } else {
                    if !state.is_forbidden(q) {
                        free_unsel += 1;
                        break;
                    }
                    if q >= anchor && b_len < b_list.len() {
                        b_list[b_len] = q_u16;
                        b_len += 1;
                    }
                }
            }
            if ov != half || free_unsel != 0 || b_len == 0 {
                continue;
            }

            // Theorem W31b-3.1: if ANY `b in (z \ S) cap [anchor, n)` has `min_orb[b] < r_k`,
            // some `g in G_act` maps `b` into `[anchor, r_k)`, so `g(v* ^ z) <_{s2_rank} v*` -> PRUNE!
            for &b_u16 in &b_list[..b_len] {
                let b = b_u16 as usize;
                let mo = self.min_orb[b] as usize;
                if mo >= anchor && mo < r_k {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    return PruneDecision::Prune(PruneReason::Custom);
                }
            }

            // Theorem W31b-3.2: virtual-root multi-tie scan for `g(b) == r_k` (`b in z \ S`).
            let status_vp = |st: &SearchState, u: usize| -> u8 {
                if z_cols.contains(&(u as u16)) {
                    if st.selected.get(u) {
                        0
                    } else {
                        1
                    }
                } else {
                    Self::status_live(st, u)
                }
            };

            for &b_u16 in &b_list[..b_len] {
                let b = b_u16 as usize;
                let s = self.coset_off[r_base + b] as usize;
                let e = (self.coset_off[r_base + b + 1] as usize).min(s + MAX_CCANON_G_PER_B);
                for pos in s..e {
                    let gi = self.coset_g[pos] as usize;
                    let inv = &self.inv_perms[gi * n..(gi + 1) * n];

                    // Phase 1: `p in [anchor, r_k)`.
                    let ps = self.pre_off[pos] as usize;
                    let pe = self.pre_off[pos + 1] as usize;
                    for &u_u16 in &self.pre_sites[ps..pe] {
                        let u = u_u16 as usize;
                        let beta = status_vp(state, u);
                        if beta == 1 {
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if beta == 2 {
                            state.block_site(code, u);
                        }
                    }

                    // Phase 3 + Phase 4 in exact `s2_rank` order.
                    let phase_ranges = [(r_k + 1, n), (0, anchor)];
                    let num_phases = if anchor > 0 { 2 } else { 1 };
                    'scan_cc: for ph in 0..num_phases {
                        let (lo, hi) = phase_ranges[ph];
                        for q in lo..hi {
                            let u = unsafe { *inv.get_unchecked(q) } as usize;
                            if u == q && !z_cols.contains(&(q as u16)) {
                                // Fixed point outside `z`: `v*[q] == g(v')[q]` unconditionally!
                                continue;
                            }
                            let alpha = Self::status_live(state, q);
                            let beta = status_vp(state, u);
                            match (alpha, beta) {
                                (0, 0) | (1, 1) => continue,
                                (0, 1) => {
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                    return PruneDecision::Prune(PruneReason::Custom);
                                }
                                (0, 2) => {
                                    // `u ∉ z` and free -> force `u = 0` and CONTINUE scanning!
                                    state.block_site(code, u);
                                }
                                (2, 1) => {
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                    if *budget == 0 {
                                        return PruneDecision::Prune(PruneReason::Custom);
                                    }
                                    state.block_site(code, q);
                                    state.flip_add(code, q, use_coset);
                                    *wt += 1;
                                    *budget -= 1;
                                    if state.bad > 0 {
                                        return PruneDecision::Prune(PruneReason::Coset);
                                    }
                                    if state.sw == 0 {
                                        if code
                                            .stab_basis
                                            .is_nontrivial_words(state.selected.words())
                                        {
                                            let sup = state.selected.support();
                                            return PruneDecision::Witness(Witness {
                                                weight: sup.len(),
                                                support: sup,
                                            });
                                        } else {
                                            state.hom_dep_events =
                                                state.hom_dep_events.wrapping_add(1);
                                            return PruneDecision::Prune(PruneReason::Custom);
                                        }
                                    }
                                    state.s1_need_full_scan = true;
                                    state.prep_restart = true;
                                    return PruneDecision::Continue;
                                }
                                _ => break 'scan_cc,
                            }
                        }
                    }
                }
            }
        }

        if state.trail_mark() > blk_start {
            state.s1_need_full_scan = true;
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        PruneDecision::Continue
    }

    /// Read-only `filter_options` canonical twin killer (`wt in 1..=4`, called STRICTLY LAST in
    /// `w6.rs::filter_options`!).
    /// For `options[i]`, treats `S' = S ∪ {options[i].site}` and `F'_zero = (F \ S) ∪ {options[0..i].site}`.
    pub fn filter_options(
        &self,
        state: &SearchState,
        wt: usize,
        options: &mut [BranchOption],
    ) {
        if !self.enable_deep_stab
            || wt == 0
            || wt > MAX_FILTER_WT
            || options.is_empty()
            || state.selected_list.is_empty()
        {
            return;
        }
        let r_k = state.selected_list[0] as usize;
        if r_k < self.anchor || r_k >= self.n {
            return;
        }
        let rs = self.root_slot[r_k];
        if rs == u16::MAX {
            return;
        }
        let r_base = (rs as usize) * self.n;
        let n = self.n;
        let anchor = self.anchor;

        // Pre-collect base `g` list from current `selected_list` (`Stab(r_k)` + earlier selected).
        let mut base_g = [(0usize, 0usize); MAX_G_PER_NODE];
        let mut base_len = 0usize;
        for &a_u32 in &state.selected_list {
            let a = a_u32 as usize;
            if a >= n {
                continue;
            }
            let s = self.coset_off[r_base + a] as usize;
            let e = self.coset_off[r_base + a + 1] as usize;
            for pos in s..e {
                let gi = self.coset_g[pos] as usize;
                if base_g[..base_len].iter().any(|&(_, prev)| prev == gi) {
                    continue;
                }
                base_g[base_len] = (pos, gi);
                base_len += 1;
                if base_len >= MAX_G_PER_NODE {
                    break;
                }
            }
            if base_len >= MAX_G_PER_NODE {
                break;
            }
        }

        for i in 0..options.len() {
            if options[i].impossible {
                continue;
            }
            let v = options[i].site as usize;
            if v >= n {
                continue;
            }

            // Append coset elements mapping `v -> r_k` (e.g. pair involutions `g(r_k)=v, g(v)=r_k`!).
            let mut g_list = base_g;
            let mut g_len = base_len;
            if g_len < MAX_G_PER_NODE {
                let s = self.coset_off[r_base + v] as usize;
                let e = self.coset_off[r_base + v + 1] as usize;
                for pos in s..e {
                    let gi = self.coset_g[pos] as usize;
                    if g_list[..g_len].iter().any(|&(_, prev)| prev == gi) {
                        continue;
                    }
                    g_list[g_len] = (pos, gi);
                    g_len += 1;
                    if g_len >= MAX_G_PER_NODE {
                        break;
                    }
                }
            }
            if g_len == 0 {
                continue;
            }

            // Read-only helper computing tentative status under `(S', F'_zero, tent_zero)`.
            let status_tent = |q: usize, tent_zero: &[u16], tent_len: usize| -> u8 {
                if q == v || state.selected.get(q) {
                    return 1;
                }
                if state.is_forbidden(q) {
                    return 0;
                }
                let q32 = q as u32;
                for prev in &options[..i] {
                    if prev.site == q32 {
                        return 0;
                    }
                }
                let q16 = q as u16;
                for &tz in &tent_zero[..tent_len] {
                    if tz == q16 {
                        return 0;
                    }
                }
                2
            };

            let mut killed = false;
            for idx in 0..g_len {
                let (pos, gi) = g_list[idx];
                let inv = &self.inv_perms[gi * n..(gi + 1) * n];
                let mut tent_zero = [0u16; 8];
                let mut tent_len = 0usize;
                let mut phase1_ok = true;

                // Phase 1: `p in [anchor, r_k)`.
                let ps = self.pre_off[pos] as usize;
                let pe = self.pre_off[pos + 1] as usize;
                for &u_u16 in &self.pre_sites[ps..pe] {
                    let u = u_u16 as usize;
                    let st = status_tent(u, &tent_zero, tent_len);
                    if st == 1 {
                        killed = true;
                        break;
                    }
                    if st == 2 {
                        if tent_len < 8 {
                            tent_zero[tent_len] = u_u16;
                            tent_len += 1;
                        } else {
                            phase1_ok = false;
                            break;
                        }
                    }
                }
                if killed {
                    break;
                }
                if !phase1_ok {
                    continue;
                }

                // Phase 3 + Phase 4 in exact `s2_rank` order.
                let phase_ranges = [(r_k + 1, n), (0, anchor)];
                let num_phases = if anchor > 0 { 2 } else { 1 };
                'scan_opt: for ph in 0..num_phases {
                    let (lo, hi) = phase_ranges[ph];
                    for q in lo..hi {
                        let u = unsafe { *inv.get_unchecked(q) } as usize;
                        if u == q {
                            continue;
                        }
                        let alpha = status_tent(q, &tent_zero, tent_len);
                        let beta = status_tent(u, &tent_zero, tent_len);
                        match (alpha, beta) {
                            (0, 0) | (1, 1) => continue,
                            (0, 1) => {
                                killed = true;
                                break 'scan_opt;
                            }
                            (0, 2) => {
                                if tent_len < 8 {
                                    tent_zero[tent_len] = u as u16;
                                    tent_len += 1;
                                } else {
                                    break 'scan_opt;
                                }
                            }
                            _ => break 'scan_opt,
                        }
                    }
                }
                if killed {
                    break;
                }
            }
            if killed {
                options[i].impossible = true;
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

    fn mk_sym_prob(
        n: usize,
        rows: &[&[usize]],
        stabs: &[&[usize]],
        gens: Vec<Vec<usize>>,
        anchor: usize,
    ) -> SectorProblem {
        SectorProblem {
            label: "w31_stab_test".to_string(),
            sector: Sector::Z,
            n,
            checks: rows.iter().map(|r| BitVec::from_support(n, r).unwrap()).collect(),
            stabilizers: stabs
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            anchor_site: anchor,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: gens,
        }
    }

    #[test]
    fn deep_stab_crosses_1_1_ties_prunes_blocks_and_forces_1() {
        // 6-qubit code with involution `g` fixing 0 & 1 and swapping (2 <-> 3), (4 <-> 5):
        // g = [0, 1, 3, 2, 5, 4] (so `g in Stab(0)` AND `g(1) == 1`!).
        // Checks symmetric under g: [0, 2, 3], [1, 4, 5], [2, 4], [3, 5].
        let prob = mk_sym_prob(
            6,
            &[&[0, 2, 3], &[1, 4, 5], &[2, 4], &[3, 5]],
            &[],
            vec![vec![0, 1, 3, 2, 5, 4]],
            0,
        );
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let stab = W31DeepStab::build(&code).expect("must build for nontrivial group");

        // Test 1: Crosses `(1, 1)` tie at site 1, sees `(0, 1)` at site 2 (site 2 forbidden, site 3 selected!) -> PRUNE!
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);
        st.block_site(&code, 1);
        st.flip_add(&code, 1, false);
        st.block_site(&code, 2); // site 2 = 0
        st.block_site(&code, 3);
        st.flip_add(&code, 3, false); // site 3 = 1 -> g({0,1,3}) = {0,1,2} < {0,1,3}!
        let (mut wt, mut bud) = (3usize, 2usize);
        let dec = stab.pre_bound(&code, &mut st, &mut wt, &mut bud, false);
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Custom)));

        // Test 2: Crosses `(1, 1)` tie at site 1, sees `(0, ?)` at site 2 (site 2 forbidden, site 3 free) -> BLOCKS site 3!
        let mut st2 = SearchState::new(&code, 6);
        st2.block_site(&code, 0);
        st2.flip_add(&code, 0, false);
        st2.block_site(&code, 1);
        st2.flip_add(&code, 1, false);
        st2.block_site(&code, 2);
        let (mut wt2, mut bud2) = (2usize, 3usize);
        let dec2 = stab.pre_bound(&code, &mut st2, &mut wt2, &mut bud2, false);
        assert!(matches!(dec2, PruneDecision::Continue));
        assert!(
            st2.is_forbidden(3),
            "site 3 must be forced-0 after crossing (1,1) tie at site 1"
        );

        // Test 3: Crosses `(1, 1)` tie at site 1, sees `(?, 1)` at site 2 (site 2 free, site 3 selected) -> FORCES site 2 = 1!
        let mut st3 = SearchState::new(&code, 6);
        st3.block_site(&code, 0);
        st3.flip_add(&code, 0, false);
        st3.block_site(&code, 1);
        st3.flip_add(&code, 1, false);
        st3.block_site(&code, 3);
        st3.flip_add(&code, 3, false);
        let (mut wt3, mut bud3) = (3usize, 2usize);
        let dec3 = stab.pre_bound(&code, &mut st3, &mut wt3, &mut bud3, false);
        assert!(matches!(dec3, PruneDecision::Continue));
        assert!(st3.selected.get(2), "site 2 must be forced-1 via (?, 1)!");
        assert_eq!(wt3, 4);
        assert_eq!(bud3, 1);

        // Test 4: `filter_options` twin killer kills symmetric twin `site 3` after `site 2`!
        let mut st4 = SearchState::new(&code, 6);
        st4.block_site(&code, 0);
        st4.flip_add(&code, 0, false);
        let mut opts = [
            BranchOption { site: 2, score: 0, impossible: false },
            BranchOption { site: 3, score: 0, impossible: false },
        ];
        stab.filter_options(&st4, 1, &mut opts);
        assert!(!opts[0].impossible);
        assert!(
            opts[1].impossible,
            "symmetric twin option site 3 must be marked impossible after site 2"
        );
    }

    #[test]
    fn deep_stab_zero_cost_on_aut1_and_sound_under_s2_and_anchor() {
        // |Aut| == 1 -> `build` returns `None`.
        let prob_aut1 = mk_sym_prob(6, &[&[0, 1, 2], &[2, 3, 4], &[4, 5]], &[], Vec::new(), 0);
        let code_aut1 = CsrCode::from_sector_problem(&prob_aut1).unwrap();
        assert!(W31DeepStab::build(&code_aut1).is_none());

        // Symmetric dihedral CSS code (n=8, C_4 rotation + reflection, even stabilizers -> S2 active!)
        // Checks: cyclic [i, (i+1)%4, 4+i, 4+(i+1)%4] (4 checks, weight 4).
        // Stabilizers: [0,1,2,3], [4,5,6,7] (both even weight 4, orthogonal to all checks!).
        let rot = vec![1, 2, 3, 0, 5, 6, 7, 4];
        let refl = vec![0, 3, 2, 1, 4, 7, 6, 5];
        let css_sym = mk_sym_prob(
            8,
            &[&[0, 1, 4, 5], &[1, 2, 5, 6], &[2, 3, 6, 7], &[3, 0, 7, 4]],
            &[&[0, 1, 2, 3], &[4, 5, 6, 7]],
            vec![rot.clone(), refl.clone()],
            0,
        );
        for cutoff in [2usize, 3, 4] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &css_sym, &cfg).unwrap();
            let r_ds = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31deepstab",
                &css_sym,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_ds.status, "anchor=0 cutoff={cutoff}");
            assert_eq!(
                r_p0.witness.as_ref().map(|w| w.weight),
                r_ds.witness.as_ref().map(|w| w.weight),
                "anchor=0 cutoff={cutoff}"
            );
        }

        // Same symmetric code with `anchor_site = 4` (diagonal generators preserve `[4, 8)` setwise!).
        let css_anchor = mk_sym_prob(
            8,
            &[&[0, 1, 4, 5], &[1, 2, 5, 6], &[2, 3, 6, 7], &[3, 0, 7, 4]],
            &[&[0, 1, 2, 3], &[4, 5, 6, 7]],
            vec![rot, refl],
            4,
        );
        let mut cfg = crate::state::SolverConfig::default();
        cfg.cutoff = 4;
        cfg.threads = 1;
        let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &css_anchor, &cfg).unwrap();
        let r_ds = crate::protocols::run_sector_problem_by_name(
            "w28-base+w31deepstab",
            &css_anchor,
            &cfg,
        )
        .unwrap();
        assert_eq!(r_p0.status, r_ds.status, "anchor=4");
        assert_eq!(
            r_p0.witness.as_ref().map(|w| w.weight),
            r_ds.witness.as_ref().map(|w| w.weight),
            "anchor=4"
        );
    }

    #[test]
    fn coset_canon_prunes_shifted_stabilizer_equivalent_and_matches_p0() {
        // Symmetric C4 dihedral CSS code with even stabilizers `[0,1,2,3]` and `[4,5,6,7]`.
        // Verify `W31b-CosetCanon` (`+w31ccanon`) directly prunes a saturated even-stabilizer
        // branch where `q_min(z) = 0 in S` (so S2 allows it!) and `g(v* ^ z) < v*`, AND matches P0
        // end-to-end on both `anchor = 0` and `anchor = 4`!
        let rot = vec![1, 2, 3, 0, 5, 6, 7, 4];
        let refl = vec![0, 3, 2, 1, 4, 7, 6, 5];
        let css_sym = mk_sym_prob(
            8,
            &[&[0, 1, 4, 5], &[1, 2, 5, 6], &[2, 3, 6, 7], &[3, 0, 7, 4]],
            &[&[0, 1, 2, 3], &[4, 5, 6, 7]],
            vec![rot.clone(), refl.clone()],
            0,
        );
        let raw_code = CsrCode::from_sector_problem(&css_sym).unwrap();
        let (s2_code, _) = crate::protocols::s2::build_s2(&raw_code, true);
        let stab = W31DeepStab::build_full(&s2_code, Some(&raw_code), false, true)
            .expect("must build coset canon");

        // Select S = {0, 2} (half of z = {0,1,2,3}, with q_min = 0 in S so S2 slack == 0!),
        // block {1, 3} (z \ S = {1, 3} ⊆ F_zero), AND block 4, select 5 (so S = {0, 2, 5}):
        // v' = v* ^ z = {1, 3, 5}; apply rot^{-1} (rot^3: 1->0, 3->2, 5->4):
        // g(v') = {0, 2, 4} < {0, 2, 5} (at site 4: alpha=0, beta=1) -> MUST PRUNE!
        let mut st = SearchState::new(&s2_code, 8);
        for q in [0usize, 1, 2, 3, 4, 5] {
            st.block_site(&s2_code, q);
        }
        st.flip_add(&s2_code, 0, true);
        st.flip_add(&s2_code, 2, true);
        st.flip_add(&s2_code, 5, true);
        let (mut wt, mut bud) = (3usize, 2usize);
        let dec = stab.pre_bound_coset_canon(&s2_code, &mut st, &mut wt, &mut bud, true);
        assert!(
            matches!(dec, PruneDecision::Prune(PruneReason::Custom)),
            "coset canon must prune g(v* ^ z) = {{0,2,4}} < {{0,2,5}}, got {dec:?}"
        );
        assert!(st.prefix_dep_events >= 1);

        // End-to-end exact parity vs P0 for both anchor=0 and anchor=4!
        for anchor in [0usize, 4] {
            let p = mk_sym_prob(
                8,
                &[&[0, 1, 4, 5], &[1, 2, 5, 6], &[2, 3, 6, 7], &[3, 0, 7, 4]],
                &[&[0, 1, 2, 3], &[4, 5, 6, 7]],
                vec![rot.clone(), refl.clone()],
                anchor,
            );
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = 4;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &p, &cfg).unwrap();
            let r_cc = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31ccanon",
                &p,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_cc.status, "anchor={anchor}");
            assert_eq!(
                r_p0.witness.as_ref().map(|w| w.weight),
                r_cc.witness.as_ref().map(|w| w.weight),
                "anchor={anchor}"
            );
        }
    }
}
