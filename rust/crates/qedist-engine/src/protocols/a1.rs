//! Protocol `A1`: Orbit-Blocked Roots (`A1a`) & Dynamic Point-Stabilizer Orbital Branching (`A1b`).
//!
//! Strictly implements `docs/proposals/algebra_protocols.md §3` and `verify/soundness_audit.md`
//! (`Cond A1-1`, `Cond A1-2`, `Cond A1-3`, `Cond C1`, `Cond C2`):
//! - **`A1a` (`A1aProtocol` + `apply_a1a_orbit_order`)**:
//!   - Blocks FULL earlier orbits `F_0(r_k) = (union_{i < k} O_i) U {r_k}` (Theorem `A1.1`),
//!     restricted to `G_block = {g in G : g([anchor, n)) == [anchor, n)}` in LP/anchor mode (`Cond A1-3`).
//!   - `apply_a1a_orbit_order` physically orders coordinates by whole orbits so `A1a` + `S2`
//!     share a single unified orbit-consistent ranking (`Cond C1 / Cond S2-3`).
//! - **`A1b` (`A1bProtocol`)**:
//!   - Precomputes exact root point-stabilizer subgroups `H_0 = Stab_{G_act}(r_k)` via
//!     Schreier's Lemma + Jerrum generator cap (`MAX_GENS = 16`, Theorem `A1.2`).
//!   - Zero overhead (`O(1)` instant return) on roots where `|H_0| == 1`!
//!   - On nodes where `|H| > 1` (depth `wt <= MAX_ORBITAL_DEPTH`), verifies `(INV-A1)`
//!     (`h(S) == S` and `h(F) == F`) directly on active generators (`Cond A1-2`), partitions
//!     `options` into full `H`-orbits `U_1, ..., U_m`, merges `impossible` flags across `U_i`
//!     (Theorem `A1.3(1)`), and blocks the ENTIRE orbit `U_i \ {a_i}` in `on_sibling_advance`!
//!   - **Compatibility Guard (`Cond C2 / Cond S2-5`)**: NEVER compose `A1b` with equal-weight
//!     `S2` while `has_nontrivial_stabilizer()` is true!

use std::collections::VecDeque;

use qedist_core::algebra::BitVec;
use qedist_core::lp::SectorProblem;
use qedist_core::symmetry::SymmetryOrbits;

use crate::csr::CsrCode;
use crate::protocols::SearchProtocol;
use crate::state::{BranchOption, SearchState};

const MAX_SCHREIER_GENS: usize = 16;
pub const MAX_ORBITAL_DEPTH: usize = 3;

/// Compose permutations `(a o b)(x) = a[b[x]]`.
#[inline]
fn perm_compose(a: &[usize], b: &[usize]) -> Vec<usize> {
    b.iter().map(|&x| a[x]).collect()
}

/// Invert a permutation `inv[p[x]] = x`.
#[inline]
fn perm_invert(p: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; p.len()];
    for (i, &v) in p.iter().enumerate() {
        inv[v] = i;
    }
    inv
}

#[inline]
fn perm_is_identity(p: &[usize]) -> bool {
    p.iter().enumerate().all(|(i, &v)| i == v)
}

/// Filter generators to those preserving `[anchor_site, n)` setwise (`Cond A1-3`).
fn filter_anchor_preserving(gens: &[Vec<usize>], anchor_site: usize) -> Vec<Vec<usize>> {
    if anchor_site == 0 {
        return gens.to_vec();
    }
    gens.iter()
        .filter(|g| (anchor_site..g.len()).all(|q| g[q] >= anchor_site))
        .cloned()
        .collect()
}

/// Exact Schreier's Lemma point stabilizer `Stab_H(point)` with Jerrum generator cap (`<= 16`).
/// Always returns a verified subgroup `H' <= Stab_H(point)` (Theorem `A1.2`).
pub fn point_stabilizer(n: usize, h_gens: &[Vec<usize>], point: usize) -> Vec<Vec<usize>> {
    if h_gens.is_empty() {
        return Vec::new();
    }
    // Fast path: if every generator already fixes `point`, return `h_gens` in O(|h_gens|)!
    if h_gens.iter().all(|g| g[point] == point) {
        return h_gens.to_vec();
    }

    // BFS Schreier tree rooted at `point`.
    let mut parent = vec![usize::MAX; n];
    let mut gen_used = vec![usize::MAX; n];
    let mut delta = Vec::new();
    let mut q = VecDeque::new();
    parent[point] = point;
    delta.push(point);
    q.push_back(point);

    while let Some(x) = q.pop_front() {
        for (gi, g) in h_gens.iter().enumerate() {
            let y = g[x];
            if parent[y] == usize::MAX {
                parent[y] = x;
                gen_used[y] = gi;
                delta.push(y);
                q.push_back(y);
            }
        }
    }

    if delta.len() <= 1 {
        return h_gens.to_vec();
    }

    // Materialize transversals u_x in H with u_x(point) = x.
    let mut trans: Vec<Option<Vec<usize>>> = vec![None; n];
    trans[point] = Some((0..n).collect());
    for &x in &delta[1..] {
        let p = parent[x];
        let gi = gen_used[x];
        let u_p = trans[p].as_ref().unwrap();
        trans[x] = Some(perm_compose(&h_gens[gi], u_p));
    }

    // Collect deduplicated Schreier generators `s = u_y^{-1} o g o u_x` (capped at MAX_SCHREIER_GENS).
    let mut out: Vec<Vec<usize>> = Vec::new();
    'outer: for &x in &delta {
        let u_x = trans[x].as_ref().unwrap();
        for g in h_gens {
            let y = g[x];
            let u_y = trans[y].as_ref().unwrap();
            // Fast 0-alloc identity guard (`#262` #1): skip `perm_invert` + 2x `perm_compose`
            // whenever `g o u_x == u_y` (eliminates `+30ms` / 12k allocs on `tt_1029_k18`!).
            if (0..n).all(|q| g[u_x[q]] == u_y[q]) {
                continue;
            }
            let u_y_inv = perm_invert(u_y);
            let g_ux = perm_compose(g, u_x);
            let s = perm_compose(&u_y_inv, &g_ux);
            debug_assert_eq!(s[point], point);
            if perm_is_identity(&s) {
                continue;
            }
            if !out.iter().any(|prev| prev == &s) {
                out.push(s);
                if out.len() >= MAX_SCHREIER_GENS {
                    break 'outer;
                }
            }
        }
    }
    out
}

/// Compute the full orbit `H . start` via BFS.
fn compute_orbit(n: usize, gens: &[Vec<usize>], start: usize) -> Vec<usize> {
    let mut seen = vec![false; n];
    let mut orb = Vec::new();
    let mut q = VecDeque::new();
    seen[start] = true;
    orb.push(start);
    q.push_back(start);
    while let Some(x) = q.pop_front() {
        for g in gens {
            let y = g[x];
            if !seen[y] {
                seen[y] = true;
                orb.push(y);
                q.push_back(y);
            }
        }
    }
    orb
}

/// Check if permutation `h` preserves `F` (all forbidden sites, optionally excluding `ignore_site`).
#[inline]
fn preserves_forbidden(h: &[usize], state: &SearchState, ignore_site: Option<usize>) -> bool {
    for &q_u32 in &state.block_trail {
        let q = q_u32 as usize;
        if Some(q) == ignore_site {
            continue;
        }
        let hq = h[q];
        if Some(hq) == ignore_site || !state.is_forbidden(hq) {
            return false;
        }
    }
    true
}

/// `A1a` Preprocessing: Physically reorder coordinates by contiguous whole orbits so
/// `A1a` full-earlier-orbit blocking and `S2` share a unified orbit-consistent ranking (`Cond C1 / Cond S2-3`).
pub fn apply_a1a_orbit_order(prob: &SectorProblem) -> (SectorProblem, Option<Vec<usize>>) {
    let n = prob.n;
    let anchor = prob.anchor_site;
    let mut gens = prob.generators.clone();
    if prob.period > 1 && n % prob.period == 0 {
        let p = prob.period;
        let cyc: Vec<usize> = (0..n).map(|q| (q / p) * p + (q + 1) % p).collect();
        gens.push(cyc);
    }
    let act_gens = filter_anchor_preserving(&gens, anchor);
    if act_gens.is_empty() {
        return (prob.clone(), None);
    }

    let orbits_info = match SymmetryOrbits::compute(n, &act_gens, 1) {
        Ok(o) => o,
        Err(_) => return (prob.clone(), None),
    };

    // Group [anchor, n) by orbit representative (preserving order of min(O_k)).
    let mut orbit_map: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for q in anchor..n {
        orbit_map.entry(orbits_info.site_rep[q]).or_default().push(q);
    }

    let mut inv_perm = Vec::with_capacity(n);
    for q in 0..anchor {
        inv_perm.push(q);
    }
    for (_, sites) in orbit_map {
        inv_perm.extend_from_slice(&sites);
    }
    if inv_perm.iter().enumerate().all(|(i, &v)| i == v) {
        return (prob.clone(), None);
    }

    let mut perm = vec![0usize; n];
    for (new_q, &old_q) in inv_perm.iter().enumerate() {
        perm[old_q] = new_q;
    }

    let new_checks: Vec<BitVec> = prob.checks.iter().map(|r| r.permute(&perm)).collect();
    let new_stabs: Vec<BitVec> = prob.stabilizers.iter().map(|r| r.permute(&perm)).collect();
    let new_gens: Vec<Vec<usize>> = act_gens
        .iter()
        .map(|g| (0..n).map(|new_q| perm[g[inv_perm[new_q]]]).collect())
        .collect();

    let mut transformed = prob.clone();
    transformed.checks = new_checks;
    transformed.stabilizers = new_stabs;
    transformed.generators = new_gens;
    transformed.period = 1;
    (transformed, Some(inv_perm))
}

/// Protocol `A1a`: Full-Earlier-Orbit Root Blocking (zero per-node overhead, 100% compatible with `S2` under `C1`).
#[derive(Clone, Debug)]
pub struct A1aProtocol {
    /// For each root `v`, the full list of earlier-orbit sites `union_{i < k} O_i`.
    pub earlier_orbit_sites: Vec<Vec<u32>>,
}

impl A1aProtocol {
    pub fn build(code: &CsrCode) -> Self {
        let anchor = code.anchor_site;
        let act_gens = filter_anchor_preserving(&code.generators, anchor);
        if act_gens.is_empty() || (anchor > 0 && act_gens.len() != code.generators.len()) {
            return Self {
                earlier_orbit_sites: vec![Vec::new(); code.n],
            };
        }
        let orbits = SymmetryOrbits::compute(code.n, &act_gens, 1).ok();
        let mut earlier = vec![Vec::new(); code.n];
        if let Some(orbs) = orbits {
            for &r in &code.root_reps {
                let mut sites = Vec::new();
                for q in anchor..code.n {
                    if orbs.site_rep[q] < r {
                        sites.push(q as u32);
                    }
                }
                earlier[r] = sites;
            }
        }
        Self {
            earlier_orbit_sites: earlier,
        }
    }
}

impl SearchProtocol for A1aProtocol {
    #[inline(always)]
    fn name(&self) -> &'static str {
        "A1a"
    }

    #[inline(always)]
    fn on_root_start(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        _root_idx: usize,
        v: usize,
        effective_w: usize,
    ) -> Option<usize> {
        for &q in &self.earlier_orbit_sites[v] {
            state.block_site(code, q as usize);
        }
        Some(effective_w)
    }
}

/// Protocol `A1b`: Orbit-Blocked Roots (`A1a`) + In-Tree Dynamic Point-Stabilizer Orbital Branching.
///
/// **CRITICAL (`Cond C2 / Cond S2-5`)**: Must NOT be composed with equal-weight `S2` while
/// `self.has_nontrivial_stabilizer()` is `true`!
#[derive(Clone, Debug)]
pub struct A1bProtocol {
    pub a1a: A1aProtocol,
    /// Precomputed point-stabilizer generators `H_0 = Stab_{G_act}(r)` indexed by root `r`.
    pub root_stabs: Vec<Vec<Vec<usize>>>,
    pub any_nontrivial: bool,
    /// Maximum orbit size of any root point-stabilizer `H_0` (`Cond A1b-Hybrid-1`: `>= 4`).
    pub max_stab_orb: usize,
}

impl A1bProtocol {
    #[inline]
    pub fn has_nontrivial_stabilizer(&self) -> bool {
        self.any_nontrivial
    }

    #[inline]
    pub fn has_large_stabilizer(&self, min_orb: usize) -> bool {
        self.max_stab_orb >= min_orb
    }

    /// Wave 25B `G11-1`: exact per-root point-stabilizer check (`!root_stabs[root_v].is_empty()`).
    #[inline(always)]
    pub fn root_has_nontrivial_stab(&self, root_v: usize) -> bool {
        root_v < self.root_stabs.len() && !self.root_stabs[root_v].is_empty()
    }

    pub fn build(code: &CsrCode) -> Self {
        let a1a = A1aProtocol::build(code);
        let act_gens = filter_anchor_preserving(&code.generators, code.anchor_site);
        let mut root_stabs = vec![Vec::new(); code.n];
        let mut any_nontrivial = false;
        let mut max_stab_orb = 1usize;
        if !act_gens.is_empty() {
            let mut seen = vec![false; code.n];
            for &r in &code.root_reps {
                let h0 = point_stabilizer(code.n, &act_gens, r);
                if !h0.is_empty() {
                    any_nontrivial = true;
                    seen.fill(false);
                    for q in 0..code.n {
                        if !seen[q] {
                            let orb = compute_orbit(code.n, &h0, q);
                            if orb.len() > max_stab_orb {
                                max_stab_orb = orb.len();
                            }
                            for &v in &orb {
                                seen[v] = true;
                            }
                        }
                    }
                    root_stabs[r] = h0;
                }
            }
        }
        Self {
            a1a,
            root_stabs,
            any_nontrivial,
            max_stab_orb,
        }
    }

    /// Compute active verified subgroup `H <= Stab_{G_act}(S)` preserving `F` (optionally
    /// ignoring `ignore_site`, which is the sibling `v` just blocked before `on_sibling_advance`).
    fn active_stabilizer(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        ignore_site: Option<usize>,
    ) -> Vec<Vec<usize>> {
        if !self.any_nontrivial || wt == 0 || wt > MAX_ORBITAL_DEPTH {
            return Vec::new();
        }
        let Some(&root_v) = state.selected_list.first() else {
            return Vec::new();
        };
        let h0 = &self.root_stabs[root_v as usize];
        if h0.is_empty() {
            return Vec::new();
        }
        let mut h = h0.clone();
        for &s_u32 in &state.selected_list[1..] {
            h = point_stabilizer(code.n, &h, s_u32 as usize);
            if h.is_empty() {
                return Vec::new();
            }
        }
        // Cond A1-2: filter to generators preserving current `F` (guarantees (INV-A1) inductively
        // even when S1a/S4a/work-stealing modified F!).
        h.retain(|g| preserves_forbidden(g, state, ignore_site));
        h
    }
}

impl SearchProtocol for A1bProtocol {
    const HOOK_FILTER_OPTIONS: bool = true;
    const HOOK_ON_SIBLING_ADVANCE: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        "A1b"
    }

    #[inline(always)]
    fn on_root_start(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        root_idx: usize,
        v: usize,
        effective_w: usize,
    ) -> Option<usize> {
        self.a1a
            .on_root_start(code, state, root_idx, v, effective_w)
    }

    #[cold]
    #[inline(never)]
    fn filter_options(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        _budget: usize,
        options: &mut [BranchOption],
    ) {
        if options.len() <= 1 {
            return;
        }
        let h = self.active_stabilizer(code, state, wt, None);
        if h.is_empty() {
            return;
        }

        // Partition `options` into distinct H-orbits; keep ONLY the first (best-scored)
        // representative per orbit (Cond A1b-4: do NOT copy `options[j].impossible` onto
        // `options[i]` so A1b is unconditionally sound under any prior dominance filter!).
        let mut visited = vec![false; options.len()];
        for i in 0..options.len() {
            if visited[i] || options[i].impossible {
                continue;
            }
            visited[i] = true;
            let orb = compute_orbit(code.n, &h, options[i].site as usize);
            for j in (i + 1)..options.len() {
                if !visited[j] && orb.contains(&(options[j].site as usize)) {
                    visited[j] = true;
                    // Mark redundant orbit mates impossible so only representative `i` is branched!
                    options[j].impossible = true;
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn on_sibling_advance(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        v: usize,
        wt: usize,
        _budget: usize,
    ) {
        // Compute active H preserving F \ {v} (since p0.rs blocked `v` right before descending).
        let h = self.active_stabilizer(code, state, wt, Some(v));
        if h.is_empty() {
            return;
        }
        // Theorem A1.2: block the ENTIRE orbit `H . v` for all subsequent siblings!
        let orb = compute_orbit(code.n, &h, v);
        for u in orb {
            if u != v && !state.is_forbidden(u) {
                state.block_site(code, u);
            }
        }
    }
}
