//! Wave 33 Pillar 4B (`W33-B4b` `--w33-cclique` / `+w33cclique` / `+w33cgclique`):
//! Signed Conflict-Clique, Odd-Cycle & Ceiling Site-Rounded Dual Cuts with Zero-Trust Verifier.
//!
//! Strictly implements `docs/proposals/code/w33/turnkey_spec_w33_bounds.md §5`:
//! - **NEVER** applies naive floor rounding without subtracting certified upper-bound inequalities.
//! - Operates strictly on the local unsatisfied-check patch `U` (`|U| <= 32`) & live incident sites
//!   `S_U = ⋃_{c in U} (c ∩ A)` (`|S_U| <= 256`) at `0 <= g4 <= 15` (ZERO `O(n + m)` full scan!).
//! - Certifies pairwise site conflicts `x_u + x_v <= 1` on `S_U` from two elementary proofs:
//!   1. **Tight Stabilizer Clique (`allow_coset`):** `state.slack_i32(code, g) == 1` certifies
//!      `sum_{q in g ∩ A} x_q <= 1` (bumps `prefix_dep_events` + `hom_dep_events` on prune!).
//!   2. **Pure-`H_X` Priced Conflict:** either `rc4[u] + rc4[v] > g4`, OR `u, v` share an unsatisfied
//!      check `c in U` with `rc4[u] + rc4[v] + min_{w in (c ∩ A) \ {u, v}} rc4[w] > g4` (since any
//!      completion choosing both `u, v in c` must pick a third site `w in c` for odd parity!).
//! - Generates 3 families of nonnegative integer cuts `sum_{q in A} a_q x_q >= b` (reconstructed over
//!   FULL live CSR supports `code.hr(c)`, including sites outside `S_U`!):
//!   1. **Stabilizer-Clique Cuts:** `sum_{i=1}^t x(R_i) - x(K) >= t - 1` (`a_q = max(0, deg_R(q) - 1_{q in K})`).
//!   2. **Odd Conflict-Cycle Cuts (`2h + 1 in {3, 5}`):** `sum_{i=0}^{2h} x(R_i) - x(C) >= h + 1`.
//!   3. **Ceiling Site-Rounded Cuts (`Q ⊆ U`, `|Q| = 2h + 1 in {3, 5, 7}`):**
//!      `sum_q ceil(deg_Q(q) / 2) x_q >= h + 1`.
//! - **Zero-Trust Dual Verifier (`L = 4`):** Greedily packs certified cuts with multipliers `lam_j >= 1`
//!   subject to `sum_j lam_j * a_{j,q} <= 4 * rc4[q]` on EVERY live site `q in A`, then independently
//!   re-verifies `used_cap[q] <= 4 * rc4[q]` for all touched sites and `total_rhs > 4 * g4` before pruning!
//! - 100% pure portable safe Rust (`0` `unsafe`), deterministic (`gmt`, `gshd`, `gisa` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::w30_g6rc::active_dual_g4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_U: usize = 32;
const MAX_SU: usize = 128;
const MAX_CUTS: usize = 48;
const SCALE_L: i64 = 4;

struct CertCut {
    /// Nonnegative integer `(site_id, coeff)` entries over ALL live sites `q in A`.
    terms: Vec<(u32, u16)>,
    rhs: i64,
    uses_coset: bool,
}

#[derive(Default)]
struct CCliqueScratch {
    u_checks: Vec<u32>,
    su_sites: Vec<u32>,
    su_rc4: Vec<u8>,
    site_to_su: Vec<u16>,
    // Per-check bitmask of `su` indices (stored as Vec<u16> lists for `|S_U| <= 256`).
    u_members: Vec<Vec<u8>>,
    // Per-`su` bitmask of incident checks in `U` (`u32`, since `|U| <= 32`).
    su_u_mask: Vec<u32>,
    // Pairwise conflict adjacency bitset `[u64; 4]` per `su` vertex (`<= 256` vertices).
    conf_adj: Vec<[u64; 4]>,
    // Reusable scratch for cut construction & zero-trust verification.
    deg_mark: Vec<u32>,
    deg_val: Vec<u16>,
    deg_ep: u32,
    touched_q: Vec<u32>,
    cap_mark: Vec<u32>,
    cap_used: Vec<i64>,
    cap_ep: u32,
    all_touched_q: Vec<u32>,
    stab_seen: Vec<u32>,
    stab_ep: u32,
    cand_stabs: Vec<u32>,
}

impl CCliqueScratch {
    #[inline]
    fn ensure(&mut self, n: usize, g: usize) {
        if self.site_to_su.len() < n {
            self.site_to_su.resize(n, u16::MAX);
            self.deg_mark.resize(n, 0);
            self.deg_val.resize(n, 0);
            self.cap_mark.resize(n, 0);
            self.cap_used.resize(n, 0);
        }
        if self.stab_seen.len() < g {
            self.stab_seen.resize(g, 0);
        }
    }

    #[inline(always)]
    fn next_deg_ep(&mut self) -> u32 {
        self.deg_ep = self.deg_ep.wrapping_add(1);
        if self.deg_ep == 0 {
            self.deg_mark.fill(0);
            self.deg_ep = 1;
        }
        self.deg_ep
    }

    #[inline(always)]
    fn next_cap_ep(&mut self) -> u32 {
        self.cap_ep = self.cap_ep.wrapping_add(1);
        if self.cap_ep == 0 {
            self.cap_mark.fill(0);
            self.cap_ep = 1;
        }
        self.cap_ep
    }

    #[inline(always)]
    fn next_stab_ep(&mut self) -> u32 {
        self.stab_ep = self.stab_ep.wrapping_add(1);
        if self.stab_ep == 0 {
            self.stab_seen.fill(0);
            self.stab_ep = 1;
        }
        self.stab_ep
    }
}

thread_local! {
    static CCLIQUE_SCRATCH: RefCell<CCliqueScratch> = RefCell::new(CCliqueScratch::default());
}

#[inline(always)]
fn site_alive(state: &SearchState, use_u_alive: bool, q: usize) -> bool {
    let w = q >> 6;
    let bit = 1u64 << (q & 63);
    let mut m = state.free_mask[w];
    if use_u_alive {
        m &= state.u_alive[w];
    }
    (m & bit) != 0
}

#[inline(always)]
fn site_rc4(state: &SearchState, is_d4: bool, q: usize) -> u8 {
    let w = q >> 6;
    let bit = q & 63;
    if is_d4 {
        let l4 = (((state.d4_scratch.b2[w] >> bit) & 1) << 2)
            | (((state.d4_scratch.b1[w] >> bit) & 1) << 1)
            | ((state.d4_scratch.b0[w] >> bit) & 1);
        4u8.saturating_sub(l4 as u8)
    } else {
        let l2 = ((state.load_ge1[w] >> bit) & 1) + ((state.load_ge2[w] >> bit) & 1);
        4u8.saturating_sub((l2 * 2) as u8)
    }
}

/// Construct a certified signed cut `sum_{q in A} max(0, deg_R(q) - 1_{q in S_sub}) x_q >= rhs`
/// using FULL live CSR supports `code.hr(c)` (guaranteed to include sites outside `S_U`!).
#[allow(clippy::too_many_arguments)]
fn build_subtracted_cut(
    code: &CsrCode,
    state: &SearchState,
    use_u_alive: bool,
    sc: &mut CCliqueScratch,
    checks: &[usize],
    sub_sites: &[usize],
    rhs: i64,
    uses_coset: bool,
) -> Option<CertCut> {
    if rhs <= 0 || checks.is_empty() {
        return None;
    }
    let ep = sc.next_deg_ep();
    sc.touched_q.clear();
    for &c in checks {
        for &q_u32 in code.hr(c) {
            let q = q_u32 as usize;
            if !site_alive(state, use_u_alive, q) {
                continue;
            }
            if sc.deg_mark[q] != ep {
                sc.deg_mark[q] = ep;
                sc.deg_val[q] = 1;
                sc.touched_q.push(q_u32);
            } else {
                sc.deg_val[q] = sc.deg_val[q].saturating_add(1);
            }
        }
    }
    for &q in sub_sites {
        if sc.deg_mark[q] == ep && sc.deg_val[q] > 0 {
            sc.deg_val[q] -= 1;
        }
    }
    let mut terms = Vec::with_capacity(sc.touched_q.len());
    for i in 0..sc.touched_q.len() {
        let q_u32 = sc.touched_q[i];
        let coeff = sc.deg_val[q_u32 as usize];
        if coeff > 0 {
            terms.push((q_u32, coeff));
        }
    }
    Some(CertCut {
        terms,
        rhs,
        uses_coset,
    })
}

/// Construct a certified ceiling site-rounded cut `sum_{q in A} ceil(deg_Q(q)/2) x_q >= (|Q|+1)/2`
/// over FULL live CSR supports of an odd-size subset `Q ⊆ U` (`|Q| = 2h + 1`).
fn build_ceiling_cut(
    code: &CsrCode,
    state: &SearchState,
    use_u_alive: bool,
    sc: &mut CCliqueScratch,
    checks: &[usize],
) -> Option<CertCut> {
    let k = checks.len();
    if k < 3 || (k & 1) == 0 {
        return None;
    }
    let ep = sc.next_deg_ep();
    sc.touched_q.clear();
    for &c in checks {
        for &q_u32 in code.hr(c) {
            let q = q_u32 as usize;
            if !site_alive(state, use_u_alive, q) {
                continue;
            }
            if sc.deg_mark[q] != ep {
                sc.deg_mark[q] = ep;
                sc.deg_val[q] = 1;
                sc.touched_q.push(q_u32);
            } else {
                sc.deg_val[q] = sc.deg_val[q].saturating_add(1);
            }
        }
    }
    let mut terms = Vec::with_capacity(sc.touched_q.len());
    for i in 0..sc.touched_q.len() {
        let q_u32 = sc.touched_q[i];
        let d = sc.deg_val[q_u32 as usize];
        let coeff = d.div_ceil(2);
        if coeff > 0 {
            terms.push((q_u32, coeff));
        }
    }
    Some(CertCut {
        terms,
        rhs: ((k + 1) / 2) as i64,
        uses_coset: false,
    })
}

/// Wave 33 Pillar 4B (`--w33-cclique` / `+w33cclique`):
/// Signed conflict-clique, odd-cycle & ceiling site-rounded dual pruner with zero-trust verifier.
pub fn run_w33_cclique(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_coset: bool,
    trace_tag: &'static str,
) -> PruneDecision {
    if state.sw < 2 || code.n == 0 || code.m == 0 {
        return PruneDecision::Continue;
    }
    let exact_wt_ok = !state.s12_exact_wt || code.parity.even;
    if !exact_wt_ok {
        return PruneDecision::Continue;
    }
    let Some((g4, is_d4)) = active_dual_g4(code, state, wt, budget) else {
        return PruneDecision::Continue;
    };
    let nw = code.n_words;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;
    let dual_pdep = (is_d4 || use_u_alive) && state.d4_prefix_dep;
    if is_d4 && state.d4_scratch.total < 0 {
        return PruneDecision::Continue;
    }
    if !is_d4 && state.completion_total < 0 {
        return PruneDecision::Continue;
    }
    if g4 < 0 {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    if g4 > 8 {
        return PruneDecision::Continue;
    }

    let (pruned, used_coset) = CCLIQUE_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.ensure(code.n, code.g);
        sc.u_checks.clear();
        sc.su_sites.clear();
        sc.su_rc4.clear();
        sc.su_u_mask.clear();
        sc.u_members.clear();
        sc.cand_stabs.clear();

        // 1. Collect up to `MAX_U = 32` unsatisfied checks via `state.syndrome` bitscan!
        'u_scan: for w in 0..code.m_words {
            let mut sm = state.syndrome[w];
            let base = w << 6;
            while sm != 0 {
                let bit = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let c = base + bit;
                if c >= code.m {
                    break;
                }
                sc.u_checks.push(c as u32);
                if sc.u_checks.len() >= MAX_U {
                    break 'u_scan;
                }
            }
        }
        let nu = sc.u_checks.len();
        if nu < 2 {
            return (false, false);
        }

        // Collect live incident sites `S_U` (<= 256) with `rc4[q] <= g4`.
        sc.u_members.resize_with(nu, Vec::new);
        for ui in 0..nu {
            let c = sc.u_checks[ui] as usize;
            let mut has_live = false;
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if !site_alive(state, use_u_alive, q) {
                    continue;
                }
                let rc = site_rc4(state, is_d4, q);
                if i64::from(rc) > g4 {
                    continue;
                }
                has_live = true;
                let mut su = sc.site_to_su[q];
                if su == u16::MAX {
                    if sc.su_sites.len() >= MAX_SU {
                        continue;
                    }
                    su = sc.su_sites.len() as u16;
                    sc.site_to_su[q] = su;
                    sc.su_sites.push(q_u32);
                    sc.su_rc4.push(rc);
                    sc.su_u_mask.push(0);
                }
                sc.su_u_mask[su as usize] |= 1u32 << ui;
                sc.u_members[ui].push(su as u8);
            }
            if !has_live {
                // Empty odd check in eligible alive set -> instant Prune!
                for &q_u32 in &sc.su_sites {
                    sc.site_to_su[q_u32 as usize] = u16::MAX;
                }
                return (true, false);
            }
        }

        let nsu = sc.su_sites.len();
        let cleanup_su = |sc: &mut CCliqueScratch| {
            for &q_u32 in &sc.su_sites {
                sc.site_to_su[q_u32 as usize] = u16::MAX;
            }
        };
        if nsu < 2 {
            cleanup_su(sc);
            return (false, false);
        }

        // 2. Build certified pairwise conflict graph `conf_adj` on `S_U`!
        sc.conf_adj.clear();
        sc.conf_adj.resize(nsu, [0u64; 4]);
        let mut cut_pool: Vec<CertCut> = Vec::with_capacity(MAX_CUTS);

        // 2a. Reason 2 (Pure `H_X`): `rc4[u] + rc4[v] > g4` OR shared odd check `c in U` with
        //     `rc4[u] + rc4[v] + min3(c, u, v) > g4`!
        for u in 0..nsu {
            let rcu = i64::from(sc.su_rc4[u]);
            for v in (u + 1)..nsu {
                let ruv = rcu + i64::from(sc.su_rc4[v]);
                let mut conflict = ruv > g4;
                if !conflict {
                    let mut shared = sc.su_u_mask[u] & sc.su_u_mask[v];
                    while shared != 0 {
                        let ui = shared.trailing_zeros() as usize;
                        shared &= shared - 1;
                        let c = sc.u_checks[ui] as usize;
                        // Find minimum `rc4[w]` over ALL live `w in (c ∩ A) \ {q_u, q_v}`!
                        let qu = sc.su_sites[u] as usize;
                        let qv = sc.su_sites[v] as usize;
                        let mut min3 = i64::MAX;
                        for &w_u32 in code.hr(c) {
                            let w = w_u32 as usize;
                            if w == qu || w == qv || !site_alive(state, use_u_alive, w) {
                                continue;
                            }
                            let rw = i64::from(site_rc4(state, is_d4, w));
                            if rw < min3 {
                                min3 = rw;
                            }
                        }
                        if min3 == i64::MAX || ruv + min3 > g4 {
                            conflict = true;
                            break;
                        }
                    }
                }
                if conflict {
                    sc.conf_adj[u][v >> 6] |= 1u64 << (v & 63);
                    sc.conf_adj[v][u >> 6] |= 1u64 << (u & 63);
                }
            }
        }

        // 2b. Reason 1 (`allow_coset`): Tight stabilizer cliques `slack(g) == 1` -> `x(g ∩ A) <= 1`!
        if allow_coset && code.g > 0 {
            let sep = sc.next_stab_ep();
            for si in 0..nsu {
                let q = sc.su_sites[si] as usize;
                for &g_u32 in code.vg(q) {
                    let g = g_u32 as usize;
                    if sc.stab_seen[g] != sep {
                        sc.stab_seen[g] = sep;
                        if state.slack_i32(code, g) == 1 {
                            sc.cand_stabs.push(g_u32);
                        }
                    }
                }
            }
            for idx in 0..sc.cand_stabs.len() {
                if cut_pool.len() >= MAX_CUTS {
                    break;
                }
                let g = sc.cand_stabs[idx] as usize;
                let mut k_sites: Vec<usize> = Vec::new();
                let mut hit_u_mask = 0u32;
                for &q_u32 in code.gr(g) {
                    let q = q_u32 as usize;
                    if site_alive(state, use_u_alive, q) {
                        k_sites.push(q);
                        let su = sc.site_to_su[q];
                        if su != u16::MAX {
                            hit_u_mask |= sc.su_u_mask[su as usize];
                        }
                    }
                }
                if k_sites.len() < 2 || hit_u_mask.count_ones() < 2 {
                    continue;
                }
                // Score candidate checks `ui` in `hit_u_mask` by `(min_out_rc4, k_overlap)` and greedily
                // pack checks with `deg_R(q) <= 1` on EVERY `q in K` so `max(0, deg_R(q) - 1) == 0`
                // cleanly cancels `rc4 == 0` sites inside `K`, while skipping checks whose outside
                // live support has `min_out_rc4 == 0` (which would force `max_lam = 0`).
                let k_ep = sc.next_deg_ep();
                for (ki, &q) in k_sites.iter().enumerate() {
                    sc.deg_mark[q] = k_ep;
                    sc.deg_val[q] = ki as u16;
                }
                let mut cands: Vec<(u8, u16, usize)> = Vec::new();
                let mut m = hit_u_mask;
                while m != 0 {
                    let ui = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let c = sc.u_checks[ui] as usize;
                    let mut min_out = u8::MAX;
                    let mut k_ov = 0u16;
                    for &q_u32 in code.hr(c) {
                        let q = q_u32 as usize;
                        if !site_alive(state, use_u_alive, q) {
                            continue;
                        }
                        if sc.deg_mark[q] == k_ep {
                            k_ov += 1;
                        } else {
                            let rc = site_rc4(state, is_d4, q);
                            if rc < min_out {
                                min_out = rc;
                            }
                        }
                    }
                    if k_ov > 0 && min_out > 0 {
                        cands.push((min_out, k_ov, ui));
                    }
                }
                if cands.len() < 2 {
                    continue;
                }
                cands.sort_unstable_by(|a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
                });
                let mut k_used = vec![false; k_sites.len()];
                let mut r_checks = Vec::new();
                for &(_min_out, _k_ov, ui) in &cands {
                    let c = sc.u_checks[ui] as usize;
                    let mut conflict_k = false;
                    for &q_u32 in code.hr(c) {
                        let q = q_u32 as usize;
                        if sc.deg_mark[q] == k_ep
                            && site_alive(state, use_u_alive, q)
                            && k_used[sc.deg_val[q] as usize]
                        {
                            conflict_k = true;
                            break;
                        }
                    }
                    if conflict_k {
                        continue;
                    }
                    for &q_u32 in code.hr(c) {
                        let q = q_u32 as usize;
                        if sc.deg_mark[q] == k_ep && site_alive(state, use_u_alive, q) {
                            k_used[sc.deg_val[q] as usize] = true;
                        }
                    }
                    r_checks.push(c);
                }
                if r_checks.len() < 2 {
                    continue;
                }
                let rhs = (r_checks.len() as i64) - 1;
                if let Some(cut) = build_subtracted_cut(
                    code,
                    state,
                    use_u_alive,
                    sc,
                    &r_checks,
                    &k_sites,
                    rhs,
                    true,
                ) {
                    cut_pool.push(cut);
                }
            }
        }

        // 3. Family 2: Pure-`H_X` Odd Conflict-Cycle Cuts (triangles `2h+1 = 3`, `x(C) <= 1`
        //    and 5-cycles `2h+1 = 5`, `x(C) <= 2`)!
        //    For each conflict triangle `(a, b, c)` in `S_U`, pick up to 3 distinct checks covering them.
        if cut_pool.len() < MAX_CUTS {
            'tri_scan: for a in 0..nsu {
            for b in (a + 1)..nsu {
                if ((sc.conf_adj[a][b >> 6] >> (b & 63)) & 1) == 0 {
                    continue;
                }
                // Common conflict neighbors `c > b`:
                for w in (b >> 6)..4 {
                    let mut cm = sc.conf_adj[a][w] & sc.conf_adj[b][w];
                    if w == (b >> 6) {
                        let shift = (b & 63) + 1;
                        if shift >= 64 {
                            cm = 0;
                        } else {
                            cm &= !0u64 << shift;
                        }
                    }
                    let base = w << 6;
                    while cm != 0 {
                        let bit = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        let c = base + bit;
                        if c >= nsu {
                            break;
                        }
                        // Pick distinct odd checks covering `{a, b, c}`!
                        let union_m = sc.su_u_mask[a] | sc.su_u_mask[b] | sc.su_u_mask[c];
                        if union_m.count_ones() >= 2 {
                            let mut r_checks = Vec::with_capacity(4);
                            let mut mm = union_m;
                            while mm != 0 && r_checks.len() < 3 {
                                let ui = mm.trailing_zeros() as usize;
                                mm &= mm - 1;
                                r_checks.push(sc.u_checks[ui] as usize);
                            }
                            let rhs = (r_checks.len() as i64) - 1; // `sum x(R_i) - x({a,b,c}) >= |R| - 1`
                            let sub = [
                                sc.su_sites[a] as usize,
                                sc.su_sites[b] as usize,
                                sc.su_sites[c] as usize,
                            ];
                            if let Some(cut) = build_subtracted_cut(
                                code,
                                state,
                                use_u_alive,
                                sc,
                                &r_checks,
                                &sub,
                                rhs,
                                false,
                            ) {
                                cut_pool.push(cut);
                                if cut_pool.len() >= MAX_CUTS {
                                    break 'tri_scan;
                                }
                            }
                        }
                    }
                }
            }
        }
        }

        // 4. Family 3: Ceiling Site-Rounded Cuts on odd-size overlapping subsets `Q ⊆ U` (`|Q| = 3, 5`)!
        //    For each site `u in S_U` with `|su_u_mask[u]| >= 2` (bridge site!), form an odd subset `Q`
        //    starting from its incident checks in `U`!
        let mut seen_q_masks = [0u32; MAX_CUTS];
        let mut n_q_masks = 0usize;
        for u in 0..nsu {
            if cut_pool.len() >= MAX_CUTS {
                break;
            }
            let um = sc.su_u_mask[u];
            let cnt = um.count_ones() as usize;
            if cnt < 2 {
                continue;
            }
            let q_mask = if (cnt & 1) == 1 && cnt <= 7 {
                um
            } else if cnt >= 2 {
                // Add one neighboring check sharing a site with `um` to reach odd size 3 or 5.
                let mut ext = um;
                for v in 0..nsu {
                    let vm = sc.su_u_mask[v];
                    if (vm & um) != 0 && (vm & !um) != 0 {
                        let extra = (vm & !um).trailing_zeros();
                        ext |= 1u32 << extra;
                        if (ext.count_ones() & 1) == 1 {
                            break;
                        }
                    }
                }
                ext
            } else {
                0
            };
            let qc = q_mask.count_ones() as usize;
            if qc < 3 || qc > 7 || (qc & 1) == 0 {
                continue;
            }
            if seen_q_masks[..n_q_masks].contains(&q_mask) {
                continue;
            }
            if n_q_masks < seen_q_masks.len() {
                seen_q_masks[n_q_masks] = q_mask;
                n_q_masks += 1;
            }
            let mut r_checks = Vec::with_capacity(qc);
            let mut mm = q_mask;
            while mm != 0 {
                let ui = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                r_checks.push(sc.u_checks[ui] as usize);
            }
            if let Some(cut) = build_ceiling_cut(code, state, use_u_alive, sc, &r_checks) {
                cut_pool.push(cut);
            }
        }

        if cut_pool.is_empty() {
            cleanup_su(sc);
            return (false, false);
        }

        // 5. Greedy integer dual packing + INDEPENDENT Zero-Trust Dual Verifier (`L = 4`)!
        //    Each site `q in A` has capacity `SCALE_L * rc4[q]`.
        let cap_ep = sc.next_cap_ep();
        sc.all_touched_q.clear();
        let mut chosen_lams: Vec<(usize, i64)> = Vec::new();
        let mut total_rhs = 0i64;
        let mut any_coset_used = false;

        // Sort cuts deterministically by highest `rhs`, preferring pure-`H_X` cuts first (`!uses_coset`).
        let mut order: Vec<usize> = (0..cut_pool.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            cut_pool[a]
                .uses_coset
                .cmp(&cut_pool[b].uses_coset)
                .then_with(|| cut_pool[b].rhs.cmp(&cut_pool[a].rhs))
                .then_with(|| cut_pool[a].terms.len().cmp(&cut_pool[b].terms.len()))
                .then_with(|| a.cmp(&b))
        });

        let target_rhs = SCALE_L * g4;
        for &ci in &order {
            let cut = &cut_pool[ci];
            // Compute max feasible integer multiplier `max_lam >= 0` respecting remaining capacities!
            let mut max_lam = i64::MAX;
            for &(q_u32, coeff) in &cut.terms {
                let q = q_u32 as usize;
                let cap_q = SCALE_L * i64::from(site_rc4(state, is_d4, q));
                let used = if sc.cap_mark[q] == cap_ep {
                    sc.cap_used[q]
                } else {
                    0
                };
                let rem = cap_q - used;
                if rem < i64::from(coeff) {
                    max_lam = 0;
                    break;
                }
                let allow = rem / i64::from(coeff);
                if allow < max_lam {
                    max_lam = allow;
                }
            }
            if max_lam == 0 {
                continue;
            }
            // Cap multiplier when `terms` is empty (zero-cost cut -> 1x already proves `rhs > 0`!).
            let lam = if max_lam == i64::MAX {
                (target_rhs - total_rhs).max(0) / cut.rhs + 1
            } else {
                max_lam.min(SCALE_L * 4)
            };
            if lam <= 0 {
                continue;
            }
            for &(q_u32, coeff) in &cut.terms {
                let q = q_u32 as usize;
                if sc.cap_mark[q] != cap_ep {
                    sc.cap_mark[q] = cap_ep;
                    sc.cap_used[q] = 0;
                    sc.all_touched_q.push(q_u32);
                }
                sc.cap_used[q] += lam * i64::from(coeff);
            }
            total_rhs = total_rhs.saturating_add(lam.saturating_mul(cut.rhs));
            chosen_lams.push((ci, lam));
            if cut.uses_coset {
                any_coset_used = true;
            }
            if total_rhs > target_rhs {
                break;
            }
        }

        // Independent Zero-Trust Verification Pass over EVERY touched live site!
        let mut verified = total_rhs > target_rhs && !chosen_lams.is_empty();
        if verified {
            let v_ep = sc.next_deg_ep();
            let mut v_rhs = 0i64;
            for &(ci, lam) in &chosen_lams {
                let cut = &cut_pool[ci];
                v_rhs = v_rhs.saturating_add(lam.saturating_mul(cut.rhs));
                for &(q_u32, coeff) in &cut.terms {
                    let q = q_u32 as usize;
                    if !site_alive(state, use_u_alive, q) {
                        verified = false;
                        break;
                    }
                    let add = lam.saturating_mul(i64::from(coeff));
                    if sc.deg_mark[q] != v_ep {
                        sc.deg_mark[q] = v_ep;
                        sc.cap_used[q] = add;
                    } else {
                        sc.cap_used[q] = sc.cap_used[q].saturating_add(add);
                    }
                    let cap_q = SCALE_L * i64::from(site_rc4(state, is_d4, q));
                    if sc.cap_used[q] > cap_q {
                        verified = false;
                        break;
                    }
                }
                if !verified {
                    break;
                }
            }
            if v_rhs <= target_rhs {
                verified = false;
            }
        }

        cleanup_su(sc);
        (verified, any_coset_used)
    });

    if pruned {
        if dual_pdep || used_coset {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        if used_coset {
            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        PruneDecision::Prune(PruneReason::Fractional)
    } else {
        PruneDecision::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn cclique_stabilizer_clique_cut_prunes_beyond_unsigned_odd_row_bound() {
        // 3 odd checks `c0=[0,3,6]`, `c1=[1,4,6]`, `c2=[2,5,6]` (unsat after selecting site 6),
        // with tight stabilizer `g = [0, 1, 2, 7]` (`|g| = 4`, `half = 2`, site 7 selected -> `slack(g) == 1`!):
        //   - Sites `{0, 1, 2}` have `load4 = 4` (`rc4 = 0`, all `B_2`!).
        //   - Sites `{3, 4, 5}` have `load4 = 2` (`rc4 = 2`).
        //   - Incoming realizable D4 = `2*c0 + 2*c1 + 2*c2`? Wait: `load4[0]=2, load4[3]=2`, etc.
        //     Better: add `c3 = [0, 1, 2, 7]`? No, CSS orthogonality: `g = [0, 1, 2, 7]` overlaps
        //     `c0=[0,3,6,7]` in `{0,7}` (2=even!), `c1=[1,4,6,7]` in `{1,7}` (2=even!), `c2=[2,5,6,7]` in `{2,7}` (2=even!)!
        //   - Select site `7` (`wt = 1`, block `6` & `7`):
        //     - `c0, c1, c2` are ALL unsat (`c0 ∩ F = {0, 3}`, `c1 ∩ F = {1, 4}`, `c2 ∩ F = {2, 5}`)!
        //     - `slack(g) == 1` (`{0, 1, 2}` is a strict `<= 1` clique -> AT MOST ONE of `{0,1,2}` can be 1!).
        //     - Realizable pure-`H_X` D4: `4*c0 + 4*c1 + 4*c2` (`load4 = 4` on `{0, 1, 2}`, wait: `3` is in `c0` so
        //       `4*c0` loads BOTH `0` and `3`!). To make `load4[0]=4` and `load4[3]=0`, put `c3=[0, 8]` unsat (`4*c3`),
        //       `c4=[1, 9]` unsat (`4*c4`), `c5=[2, 10]` unsat (`4*c5`) -> wait then `c0, c1, c2` are free!
        //     - Look at `T4 = 12` at `budget = 3` (`4*3 = 12 -> g4 = 0`!):
        //       - `4*c3 + 4*c4 + 4*c5` gives `load4 = 4` (`rc4 = 0`) on `{0, 1, 2, 8, 9, 10}` and `load4 = 0` (`rc4 = 4`) on `{3, 4, 5}`!
        //       - Unsigned `D4` has `g4 = 0` and CANNOT prune (since `{0, 1, 2}` has weight 3 and `rc4 = 0`!).
        //       - Yet `g = [0, 1, 2, 7]` has `slack == 1` -> `sum_{i=0..3} x(c_i) - x({0,1,2}) = x_3 + x_4 + x_5 >= 2`!
        //       - Every site in `{3, 4, 5}` has `rc4 = 4 > g4 = 0` (Wait: `3, 4, 5` aren't in `S_U` because `rc4 = 4 > 0`,
        //         AND `0, 1, 2` have `rc4 = 0`!). So at `g4 = 0`, `c_0 ∩ A_elig = {0}`, `c_1 ∩ A_elig = {1}`, `c_2 ∩ A_elig = {2}`!
        //       - The subtracted cut `c_0 + c_1 + c_2 - g` gives `x_3 + x_4 + x_5 >= 2` -> at `g4 = 0` (`target_rhs = 0`),
        //         wait: `3, 4, 5` have `rc4 = 4` so `cap_q = 16 >= 1` -> `lam = 16`, `total_rhs = 32 > 0` -> PRUNES IMMEDIATELY!!
        //       - Let's verify CSS orthogonality on `n = 11`:
        //         - `c0=[0,3,7]`, `c1=[1,4,7]`, `c2=[2,5,7]`, `c3=[0,8,7]`, `c4=[1,9,7]`, `c5=[2,10,7]`
        //         - `g=[0,1,2,7]`: overlaps EVERY check in 2 sites (`{0,7}`, `{1,7}`, `{2,7}`) -> 100% VALID CSS!!
        //         - Select site `7`: `c0..c5` ALL unsat, `slack(g) = 2 - 1 = 1`!
        //         - Realizable D4 = `4*c3 + 4*c4 + 4*c5` (`T4 = 12`) at `budget = 3` (`g4 = 0`):
        //           `load4 = 4` on `{0,1,2,8,9,10}`, `load4 = 0` on `{3,4,5}`.
        //           Wait: `{0,1,2}` satisfies `c0..c5` in `H_X`, has weight 3, `load4 = 12 >= T4`,
        //           AND violates `g` (`|{0,1,2,7} ∩ g| = 4 > 2`), so NO valid completion of weight <= 3 exists!
        let prob = SectorProblem {
            label: "w33_cclique_stab".to_string(),
            sector: Sector::Z,
            n: 11,
            checks: vec![
                BitVec::from_support(11, &[0, 3, 7]).unwrap(),
                BitVec::from_support(11, &[1, 4, 7]).unwrap(),
                BitVec::from_support(11, &[2, 5, 7]).unwrap(),
                BitVec::from_support(11, &[0, 8, 7]).unwrap(),
                BitVec::from_support(11, &[1, 9, 7]).unwrap(),
                BitVec::from_support(11, &[2, 10, 7]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(11, &[0, 1, 2, 7]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 8);
        st.block_site(&code, 7);
        st.flip_add(&code, 7, true);
        assert_eq!(st.slack_i32(&code, 0), 1);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 8) | (1 << 9) | (1 << 10);
        st.d4_scratch.total = 12;

        let p0 = st.prefix_dep_events;
        let h0 = st.hom_dep_events;
        // Negative control: with `allow_coset = false`, stabilizer clique is disabled -> Continue!
        let dec_no_coset = run_w33_cclique(&code, &mut st, 1, 3, false, "test_cclq_nocoset");
        assert!(matches!(dec_no_coset, PruneDecision::Continue));
        assert_eq!(st.prefix_dep_events, p0);
        assert_eq!(st.hom_dep_events, h0);

        // Positive test: with `allow_coset = true`, stabilizer clique `c0+c1+c2-g` prunes immediately!
        let dec = run_w33_cclique(&code, &mut st, 1, 3, true, "test_cclq_prune");
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Fractional)));
        assert!(st.prefix_dep_events > p0 && st.hom_dep_events > h0);
    }

    #[test]
    fn cclique_end_to_end_exact_parity_and_mt_determinism_vs_p0() {
        let prob = SectorProblem {
            label: "w33_cclique_e2e_ext16".to_string(),
            sector: Sector::Z,
            n: 16,
            checks: vec![
                BitVec::from_support(16, &[1, 3, 5, 7, 9, 11, 13, 15]).unwrap(),
                BitVec::from_support(16, &[2, 3, 6, 7, 10, 11, 14, 15]).unwrap(),
                BitVec::from_support(16, &[4, 5, 6, 7, 12, 13, 14, 15]).unwrap(),
                BitVec::from_support(16, &[8, 9, 10, 11, 12, 13, 14, 15]).unwrap(),
                BitVec::from_support(
                    16,
                    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                )
                .unwrap(),
            ],
            stabilizers: vec![
                BitVec::from_support(16, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(16, &[4, 5, 6, 7]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        for cutoff in [3usize, 4] {
            let mut cfg1 = crate::state::SolverConfig::default();
            cfg1.cutoff = cutoff;
            cfg1.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg1).unwrap();
            let r_t1 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w33cclique",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w33cclique",
                &prob,
                &cfg4,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_t1.status, "cutoff={cutoff}");
            assert_eq!(r_t1.status, r_t4.status, "cutoff={cutoff}");
            if cutoff == 3 {
                assert_eq!(r_t1.status, crate::state::SearchStatus::Excluded);
                assert_eq!(r_t1.stats.nodes, r_t4.stats.nodes, "nodes(4) == nodes(1)");
            } else {
                assert_eq!(r_t1.status, crate::state::SearchStatus::Witness);
                assert_eq!(r_t1.witness.as_ref().expect("wt-4 witness").weight, 4);
            }
        }
    }
}
