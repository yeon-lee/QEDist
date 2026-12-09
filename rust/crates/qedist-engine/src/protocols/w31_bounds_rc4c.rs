//! Wave 31 `W31-RC-4C` (`--w31-rc4c` / `+w31rc4c`):
//! Exact 4-Cycle Overlap-Aware Partner-Cover Reduced-Cost Fixpoint Lock.
//!
//! Generalizes Addendum 18o (`w30_g6rc.rs`) to ALL codes with 4-cycles (LP, HGP, irregular LDPC)
//! without dropping overlapping incident checks:
//! - Let `A ⊆ free_mask` be the current alive site set, `y` a valid `D4` (or `2*D2`) dual with
//!   `load4(q) <= 4`, `rc4[q] = 4 - load4(q) in 0..=4`, and `g4 = 4 * eff_b - total_q4`.
//!   Every feasible completion `x ⊆ A` satisfies `sum_{q in x} rc4[q] <= g4`.
//! - If `q in x`, every satisfied incident check `c in vc(q)` (`!state.unsatisfied(c)`) must
//!   contain at least one partner `u in S_c = (c ∩ A) \ {q}` with `u in x`.
//! - Partitioning the satisfied incident checks `C_sat(q)` (up to `MAX_K = 8`) into connected
//!   components under dynamic alive overlap `S_{c1} ∩ S_{c2} != ∅`:
//!   - Distinct components have pairwise-disjoint alive partner sets (and disjoint from `{q}`),
//!     so minimum hitting-set costs sum EXACTLY across components!
//!   - Singleton component `{c}`: `min_{u in S_c} rc4[u]` (`O(1)` via `min1`/`min2`).
//!   - 2-check component `{c1, c2}`: `min(min_{u in S_{c1} ∩ S_{c2}} rc4[u], min_{S_{c1}} rc4 + min_{S_{c2}} rc4)`.
//!   - Component of size `3..=8`: exact `0/1` subset hitting-set DP over `2^sz <= 256` states.
//! - Dynamically recovers full additivity the instant shared 4-cycle sites become dead/locked!
//! - 100% pure portable Rust, scalar, deterministic (`nodes(T) == nodes(1)`, 5-ISA `gisa` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::w30_g6rc::active_dual_g4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const DEAD_RC: u8 = u8::MAX;
const INF_PLUS: u16 = u16::MAX;
const MAX_K: usize = 8;
const MAX_S2_STABS: usize = 4;
const CAP_BNB_STEP_LIMIT: usize = 128;
const MAX_CASCADE_PROBES: usize = 256;

#[derive(Clone, Copy)]
struct CapCand {
    cmask: u8,
    s2: u8,
    rc: u8,
}

#[derive(Default)]
struct Rc4cScratch {
    rc4: Vec<u8>,
    min1: Vec<u8>,
    min2: Vec<u8>,
    arg1: Vec<u32>,
    rc_plus: Vec<u16>,
    alive_sites: Vec<u32>,
    locked: Vec<u32>,
    dirty_c: Vec<u32>,
    dirty_q: Vec<u32>,
    mark_c: Vec<u32>,
    mark_q: Vec<u32>,
    epoch: u32,
    // Per-site overlap scratch (O(1) epoch bump, zero clear per site).
    site_mark: Vec<u32>,
    site_idx: Vec<u32>,
    site_epoch: u32,
    uniq_site: Vec<u32>,
    uniq_rc: Vec<u8>,
    uniq_mask: Vec<u8>,
    // Wave 31b `+w31capcover` scratch (O(1) epoch bumps).
    forbid_mark: Vec<u32>,
    forbid_epoch: u32,
    s2_mark: Vec<u32>,
    s2_bits: Vec<u8>,
    s2_epoch: u32,
    cap_cands: Vec<CapCand>,
    // Wave 31b `+w31rccasc` 2-ply check parity scratch (O(1) epoch bump).
    casc_c_mark: Vec<u32>,
    casc_c_hit: Vec<u8>,
    casc_c_epoch: u32,
}

impl Rc4cScratch {
    #[inline]
    fn prepare(&mut self, n: usize, m: usize) {
        if self.rc4.len() < n {
            self.rc4.resize(n, DEAD_RC);
            self.rc_plus.resize(n, INF_PLUS);
            self.mark_q.resize(n, 0);
            self.site_mark.resize(n, 0);
            self.site_idx.resize(n, 0);
            self.forbid_mark.resize(n, 0);
            self.s2_mark.resize(n, 0);
            self.s2_bits.resize(n, 0);
        }
        if self.min1.len() < m {
            self.min1.resize(m, DEAD_RC);
            self.min2.resize(m, DEAD_RC);
            self.arg1.resize(m, u32::MAX);
            self.mark_c.resize(m, 0);
            self.casc_c_mark.resize(m, 0);
            self.casc_c_hit.resize(m, 0);
        }
        self.rc4[..n].fill(DEAD_RC);
        self.rc_plus[..n].fill(INF_PLUS);
        self.alive_sites.clear();
        self.locked.clear();
        self.dirty_c.clear();
        self.dirty_q.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark_c.fill(0);
            self.mark_q.fill(0);
            self.epoch = 1;
        }
    }

    #[inline(always)]
    fn next_site_epoch(&mut self, _n: usize) -> u32 {
        self.site_epoch = self.site_epoch.wrapping_add(1);
        if self.site_epoch == 0 {
            self.site_mark.fill(0);
            self.site_epoch = 1;
        }
        self.site_epoch
    }

    #[inline(always)]
    fn next_forbid_epoch(&mut self, _n: usize) -> u32 {
        self.forbid_epoch = self.forbid_epoch.wrapping_add(1);
        if self.forbid_epoch == 0 {
            self.forbid_mark.fill(0);
            self.forbid_epoch = 1;
        }
        self.forbid_epoch
    }

    #[inline(always)]
    fn next_s2_epoch(&mut self, _n: usize) -> u32 {
        self.s2_epoch = self.s2_epoch.wrapping_add(1);
        if self.s2_epoch == 0 {
            self.s2_mark.fill(0);
            self.s2_epoch = 1;
        }
        self.s2_epoch
    }

    #[inline(always)]
    fn next_casc_c_epoch(&mut self, _m: usize) -> u32 {
        self.casc_c_epoch = self.casc_c_epoch.wrapping_add(1);
        if self.casc_c_epoch == 0 {
            self.casc_c_mark.fill(0);
            self.casc_c_epoch = 1;
        }
        self.casc_c_epoch
    }

    #[inline(always)]
    fn push_dirty_c(&mut self, c: usize) {
        if self.mark_c[c] != self.epoch {
            self.mark_c[c] = self.epoch;
            self.dirty_c.push(c as u32);
        }
    }

    #[inline(always)]
    fn push_dirty_q(&mut self, q: usize) {
        if self.mark_q[q] != self.epoch {
            self.mark_q[q] = self.epoch;
            self.dirty_q.push(q as u32);
        }
    }
}

thread_local! {
    static RC4C_SCRATCH: RefCell<Rc4cScratch> = RefCell::new(Rc4cScratch::default());
}

#[inline(always)]
fn compute_check_mins(code: &CsrCode, rc4: &[u8], c: usize) -> (u8, u32, u8) {
    let mut m1 = DEAD_RC;
    let mut a1 = u32::MAX;
    let mut m2 = DEAD_RC;
    for &q_u32 in code.hr(c) {
        let q = q_u32 as usize;
        let r = rc4[q];
        if r == DEAD_RC {
            continue;
        }
        if r < m1 {
            m2 = m1;
            m1 = r;
            a1 = q_u32;
        } else if r < m2 {
            m2 = r;
        }
    }
    (m1, a1, m2)
}

#[inline(always)]
fn check_has_alive(code: &CsrCode, rc4: &[u8], c: usize) -> bool {
    for &q_u32 in code.hr(c) {
        if rc4[q_u32 as usize] != DEAD_RC {
            return true;
        }
    }
    false
}

#[inline(always)]
fn partner_min(arg1: &[u32], min1: &[u8], min2: &[u8], c: usize, q_u32: u32) -> u8 {
    if arg1[c] == q_u32 {
        min2[c]
    } else {
        min1[c]
    }
}

/// Exact bounded branch-and-bound for `slack == 2` capacitated partner cover (`|Y ∩ g| <= 1`).
/// Returns `true` iff the search completed within `CAP_BNB_STEP_LIMIT` (so `*best_cost` is exact
/// for all valid covers with cost `< initial *best_cost`). Returns `false` if step cap was hit.
fn cap_cover_bnb(
    cands: &[CapCand],
    rem_checks: u8,
    used_s2: u8,
    cur_cost: u16,
    best_cost: &mut u16,
    steps: &mut usize,
) -> bool {
    if rem_checks == 0 {
        if cur_cost < *best_cost {
            *best_cost = cur_cost;
        }
        return true;
    }
    *steps += 1;
    if *steps > CAP_BNB_STEP_LIMIT {
        return false;
    }
    // Choose the uncovered check bit with the fewest feasible candidates (MRV).
    let mut pick_bit = 0u8;
    let mut best_cnt = usize::MAX;
    let mut rem = rem_checks;
    while rem != 0 {
        let i = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let bit = 1u8 << i;
        let mut cnt = 0usize;
        for c in cands {
            if (c.cmask & bit) != 0
                && (c.s2 & used_s2) == 0
                && cur_cost.saturating_add(u16::from(c.rc)) < *best_cost
            {
                cnt += 1;
            }
        }
        if cnt == 0 {
            return true;
        }
        if cnt < best_cnt {
            best_cnt = cnt;
            pick_bit = bit;
            if cnt == 1 {
                break;
            }
        }
    }
    for c in cands {
        if (c.cmask & pick_bit) == 0 || (c.s2 & used_s2) != 0 {
            continue;
        }
        let nc = cur_cost.saturating_add(u16::from(c.rc));
        if nc >= *best_cost {
            continue;
        }
        if !cap_cover_bnb(
            cands,
            rem_checks & !c.cmask,
            used_s2 | c.s2,
            nc,
            best_cost,
            steps,
        ) {
            return false;
        }
    }
    true
}

/// Exact connected-component hitting-set lower bound over `k` checks (`1 <= k <= MAX_K`) given
/// deduplicated partner costs/masks (`uniq_rc`, `uniq_mask`) and per-check minimum `sat_min[0..k]`.
#[inline]
fn solve_connected_cover(
    k: usize,
    sat_min: &[u8; MAX_K],
    uniq_rc: &[u8],
    uniq_mask: &[u8],
) -> u16 {
    let mut adj = [0u8; MAX_K];
    for i in 0..k {
        adj[i] = 1u8 << i;
    }
    let mut any_overlap = false;
    for &m in uniq_mask {
        if (m & (m - 1)) != 0 {
            any_overlap = true;
            let mut bits = m;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                adj[i] |= m;
            }
        }
    }
    if !any_overlap {
        let mut acc = 0u16;
        for i in 0..k {
            let p = sat_min[i];
            if p == DEAD_RC {
                return INF_PLUS;
            }
            acc = acc.saturating_add(u16::from(p));
        }
        return acc;
    }

    let mut acc = 0u16;
    let mut visited = 0u8;
    for start in 0..k {
        let sbit = 1u8 << start;
        if (visited & sbit) != 0 {
            continue;
        }
        let mut comp = sbit;
        let mut frontier = sbit;
        while frontier != 0 {
            let i = frontier.trailing_zeros() as usize;
            frontier &= frontier - 1;
            let add = adj[i] & !comp;
            comp |= add;
            frontier |= add;
        }
        visited |= comp;
        let sz = comp.count_ones() as usize;

        if sz == 1 {
            let i = comp.trailing_zeros() as usize;
            let p = sat_min[i];
            if p == DEAD_RC {
                return INF_PLUS;
            }
            acc = acc.saturating_add(u16::from(p));
        } else if sz == 2 {
            let i = comp.trailing_zeros() as usize;
            let j = (comp & (comp - 1)).trailing_zeros() as usize;
            let p_i = sat_min[i];
            let p_j = sat_min[j];
            if p_i == DEAD_RC || p_j == DEAD_RC {
                return INF_PLUS;
            }
            let mut best = u16::from(p_i).saturating_add(u16::from(p_j));
            for t in 0..uniq_mask.len() {
                if (uniq_mask[t] & comp) == comp {
                    let r16 = u16::from(uniq_rc[t]);
                    if r16 < best {
                        best = r16;
                    }
                }
            }
            acc = acc.saturating_add(best);
        } else {
            let mut bit_pos = [0u8; MAX_K];
            let mut tmp = comp;
            let mut bi = 0usize;
            while tmp != 0 {
                bit_pos[bi] = tmp.trailing_zeros() as u8;
                tmp &= tmp - 1;
                bi += 1;
            }
            let states = 1usize << sz;
            let mut best_for_mask = [DEAD_RC; 256];
            for t in 0..uniq_mask.len() {
                let raw = uniq_mask[t] & comp;
                if raw == 0 {
                    continue;
                }
                let mut lmask = 0usize;
                for idx in 0..sz {
                    if (raw & (1u8 << bit_pos[idx])) != 0 {
                        lmask |= 1usize << idx;
                    }
                }
                let rc = uniq_rc[t];
                if rc < best_for_mask[lmask] {
                    best_for_mask[lmask] = rc;
                }
            }
            let mut dp = [INF_PLUS; 256];
            dp[0] = 0;
            for lmask in 1..states {
                let rc = best_for_mask[lmask];
                if rc == DEAD_RC {
                    continue;
                }
                let rc16 = u16::from(rc);
                for s in (0..states).rev() {
                    let cur = dp[s];
                    if cur == INF_PLUS {
                        continue;
                    }
                    let ns = s | lmask;
                    let cand = cur.saturating_add(rc16);
                    if cand < dp[ns] {
                        dp[ns] = cand;
                    }
                }
            }
            let comp_cost = dp[states - 1];
            if comp_cost == INF_PLUS {
                return INF_PLUS;
            }
            acc = acc.saturating_add(comp_cost);
        }
    }
    acc
}

/// Exact overlap-aware (and optionally stabilizer-capacitated) lower bound `(rc_plus[q], used_coset)`
/// for site `q in A`.
#[inline]
fn compute_rc_plus_4c(
    code: &CsrCode,
    state: &SearchState,
    sc: &mut Rc4cScratch,
    q: usize,
    cap_active: bool,
    g4_u16: u16,
    lock_gate: bool,
) -> (u16, bool) {
    let base = sc.rc4[q];
    if base == DEAD_RC {
        return (INF_PLUS, false);
    }
    let q_u32 = q as u32;
    let vc = code.vc(q);

    // Wave 31b `+w31capcover`: zero-state `slack_pre(g) == 1` partner exclusion + `slack_pre(g) == 2` capture.
    let mut has_forbid = false;
    let mut forb_ep = 0u32;
    let mut s2_stabs = [0usize; MAX_S2_STABS];
    let mut n_s2 = 0usize;
    if cap_active {
        for &g_u32 in code.vg(q) {
            let g = g_u32 as usize;
            let sl = state.slack_i32(code, g);
            if sl <= 0 {
                return (INF_PLUS, true);
            }
            if sl == 1 {
                if !has_forbid {
                    forb_ep = sc.next_forbid_epoch(code.n);
                    has_forbid = true;
                }
                for &u_u32 in code.gr(g) {
                    let u = u_u32 as usize;
                    if u != q {
                        sc.forbid_mark[u] = forb_ep;
                    }
                }
            } else if sl == 2 && n_s2 < MAX_S2_STABS {
                s2_stabs[n_s2] = g;
                n_s2 += 1;
            }
        }
    }

    // O(deg(q)) girth-6 fast path when no incident stabilizer capacity constraint is active.
    if !has_forbid && n_s2 == 0 && code.g6rc_disjoint_checks(q).len() == vc.len() {
        let mut acc = u16::from(base);
        for &c_u32 in vc {
            let c = c_u32 as usize;
            if state.unsatisfied(c) {
                continue;
            }
            let p = partner_min(&sc.arg1, &sc.min1, &sc.min2, c, q_u32);
            if p == DEAD_RC {
                return (INF_PLUS, false);
            }
            acc = acc.saturating_add(u16::from(p));
        }
        return (acc, false);
    }

    // Collect up to `MAX_K = 8` satisfied incident checks of `q`.
    // Dropping extra checks if `> 8` only relaxes the lower bound (100% sound).
    let mut sat_c = [0usize; MAX_K];
    let mut k = 0usize;
    for &c_u32 in vc {
        let c = c_u32 as usize;
        if state.unsatisfied(c) {
            continue;
        }
        if k < MAX_K {
            sat_c[k] = c;
            k += 1;
        }
    }
    if k == 0 {
        return (u16::from(base), false);
    }
    if k == 1 && !has_forbid {
        // With a single check, 1 partner suffices so `slack == 2` (`|Y ∩ g| <= 1`) is automatic.
        let p = partner_min(&sc.arg1, &sc.min1, &sc.min2, sat_c[0], q_u32);
        return if p == DEAD_RC {
            (INF_PLUS, false)
        } else {
            (u16::from(base).saturating_add(u16::from(p)), false)
        };
    }

    // Build deduplicated alive non-forbidden partner table `(uniq_site, uniq_rc, uniq_mask)`.
    let ep = sc.next_site_epoch(code.n);
    sc.uniq_site.clear();
    sc.uniq_rc.clear();
    sc.uniq_mask.clear();
    let mut sat_min = [DEAD_RC; MAX_K];
    let mut forbid_hit = false;
    for i in 0..k {
        let c = sat_c[i];
        let bit = 1u8 << i;
        let mut best_i = DEAD_RC;
        for &u_u32 in code.hr(c) {
            let u = u_u32 as usize;
            if u == q {
                continue;
            }
            let r = sc.rc4[u];
            if r == DEAD_RC {
                continue;
            }
            if has_forbid && sc.forbid_mark[u] == forb_ep {
                forbid_hit = true;
                continue;
            }
            if r < best_i {
                best_i = r;
            }
            if sc.site_mark[u] != ep {
                let idx = sc.uniq_rc.len();
                sc.site_mark[u] = ep;
                sc.site_idx[u] = idx as u32;
                sc.uniq_site.push(u_u32);
                sc.uniq_rc.push(r);
                sc.uniq_mask.push(bit);
            } else {
                let idx = sc.site_idx[u] as usize;
                sc.uniq_mask[idx] |= bit;
            }
        }
        if best_i == DEAD_RC {
            return (INF_PLUS, forbid_hit);
        }
        sat_min[i] = best_i;
    }

    let cover = solve_connected_cover(k, &sat_min, &sc.uniq_rc, &sc.uniq_mask);
    if cover == INF_PLUS {
        return (INF_PLUS, forbid_hit);
    }
    let acc = u16::from(base).saturating_add(cover);

    // Wave 31b `+w31capcover`: optimistic `slack_pre(g) == 2` (`|Y ∩ g| <= 1`) exact cover check.
    if cap_active && lock_gate && n_s2 > 0 && k >= 2 && acc <= g4_u16 {
        let s2_ep = sc.next_s2_epoch(code.n);
        for bi in 0..n_s2 {
            let g = s2_stabs[bi];
            let sbit = 1u8 << bi;
            for &u_u32 in code.gr(g) {
                let u = u_u32 as usize;
                if u == q {
                    continue;
                }
                if sc.s2_mark[u] != s2_ep {
                    sc.s2_mark[u] = s2_ep;
                    sc.s2_bits[u] = sbit;
                } else {
                    sc.s2_bits[u] |= sbit;
                }
            }
        }
        let mut s2_cnt = [0usize; MAX_S2_STABS];
        for &u_u32 in &sc.uniq_site {
            let u = u_u32 as usize;
            if sc.s2_mark[u] == s2_ep {
                let mut m = sc.s2_bits[u];
                while m != 0 {
                    let bi = m.trailing_zeros() as usize;
                    m &= m - 1;
                    s2_cnt[bi] += 1;
                }
            }
        }
        let mut active_s2_mask = 0u8;
        for bi in 0..n_s2 {
            if s2_cnt[bi] >= 2 {
                active_s2_mask |= 1u8 << bi;
            }
        }
        if active_s2_mask != 0 {
            // Deduplicate `(check_mask, s2_mask)` keeping ONLY minimum `rc4` (100% exact:
            // two sites with identical nonzero `s2_mask` can never co-occur, and for `s2_mask == 0`
            // the cheaper site strictly dominates).
            sc.cap_cands.clear();
            for t in 0..sc.uniq_site.len() {
                let u = sc.uniq_site[t] as usize;
                let s2 = if sc.s2_mark[u] == s2_ep {
                    sc.s2_bits[u] & active_s2_mask
                } else {
                    0
                };
                let cmask = sc.uniq_mask[t];
                let rc = sc.uniq_rc[t];
                let mut merged = false;
                for existing in sc.cap_cands.iter_mut() {
                    if existing.cmask == cmask && existing.s2 == s2 {
                        if rc < existing.rc {
                            existing.rc = rc;
                        }
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    sc.cap_cands.push(CapCand { cmask, s2, rc });
                }
            }
            sc.cap_cands.sort_unstable_by_key(|c| {
                (c.rc, u8::MAX - c.cmask.count_ones() as u8, c.cmask, c.s2)
            });

            let all_checks = ((1u16 << k) - 1) as u8;
            let budget_rem = g4_u16.saturating_sub(u16::from(base));
            let mut best = budget_rem.saturating_add(1);
            let mut steps = 0usize;
            if cap_cover_bnb(&sc.cap_cands, all_checks, 0, 0, &mut best, &mut steps) {
                if best > budget_rem {
                    return (g4_u16.saturating_add(1), true);
                }
                let cap_rp = u16::from(base).saturating_add(best);
                if cap_rp > acc {
                    return (cap_rp, true);
                }
            }
        }
    }

    (acc, forbid_hit)
}

/// Wave 31b `+w31rccasc`: 2-ply forced-partner implication cascade for a single alive site `q`.
/// Proves `q in x => p in x` (via unique alive partner OR singleton-component `min2` gap `> g4`),
/// forms `I = {q, p_1[, p_2]}`, toggles incident checks `vc(I)` and checks capacitated stabilizers,
/// then computes exact connected-component cover over newly-odd checks in `A \ I`.
/// Returns `(lock_q, used_coset)`.
fn run_2ply_cascade_probe(
    code: &CsrCode,
    state: &SearchState,
    sc: &mut Rc4cScratch,
    q: usize,
    cap_active: bool,
    g4_u16: u16,
) -> (bool, bool) {
    let base_q = sc.rc4[q];
    if base_q == DEAD_RC {
        return (false, false);
    }
    let rp_q = sc.rc_plus[q];
    if rp_q > g4_u16 {
        return (false, false);
    }

    // Step 1: Collect `q`'s `slack == 1` forbidden sites (if `cap_active`) and satisfied checks.
    let mut has_forbid_q = false;
    let mut forb_ep_q = 0u32;
    if cap_active {
        for &g_u32 in code.vg(q) {
            let g = g_u32 as usize;
            let sl = state.slack_i32(code, g);
            if sl <= 0 {
                return (true, true);
            }
            if sl == 1 {
                if !has_forbid_q {
                    forb_ep_q = sc.next_forbid_epoch(code.n);
                    has_forbid_q = true;
                }
                for &u_u32 in code.gr(g) {
                    let u = u_u32 as usize;
                    if u != q {
                        sc.forbid_mark[u] = forb_ep_q;
                    }
                }
            }
        }
    }

    let mut sat_c = [0usize; MAX_K];
    let mut k = 0usize;
    for &c_u32 in code.vc(q) {
        let c = c_u32 as usize;
        if !state.unsatisfied(c) && k < MAX_K {
            sat_c[k] = c;
            k += 1;
        }
    }
    if k == 0 {
        return (false, false);
    }

    // Scan each satisfied check `sat_c[i]` for `(m1, p1, m2)` and overlap bitmasks.
    let ep = sc.next_site_epoch(code.n);
    sc.uniq_rc.clear();
    sc.uniq_mask.clear();
    let mut c_m1 = [DEAD_RC; MAX_K];
    let mut c_m2 = [DEAD_RC; MAX_K];
    let mut c_p1 = [usize::MAX; MAX_K];
    let mut forbid_hit = false;
    for i in 0..k {
        let c = sat_c[i];
        let bit = 1u8 << i;
        let mut m1 = DEAD_RC;
        let mut m2 = DEAD_RC;
        let mut p1 = usize::MAX;
        for &u_u32 in code.hr(c) {
            let u = u_u32 as usize;
            if u == q {
                continue;
            }
            let r = sc.rc4[u];
            if r == DEAD_RC {
                continue;
            }
            if has_forbid_q && sc.forbid_mark[u] == forb_ep_q {
                forbid_hit = true;
                continue;
            }
            if r < m1 {
                m2 = m1;
                m1 = r;
                p1 = u;
            } else if r < m2 {
                m2 = r;
            }
            if sc.site_mark[u] != ep {
                let idx = sc.uniq_rc.len();
                sc.site_mark[u] = ep;
                sc.site_idx[u] = idx as u32;
                sc.uniq_rc.push(r);
                sc.uniq_mask.push(bit);
            } else {
                let idx = sc.site_idx[u] as usize;
                sc.uniq_mask[idx] |= bit;
            }
        }
        if p1 == usize::MAX {
            return (true, forbid_hit);
        }
        c_m1[i] = m1;
        c_m2[i] = m2;
        c_p1[i] = p1;
    }

    // Identify singleton checks (no overlap with any other `sat_c[j]`).
    let mut shared_mask = 0u8;
    for &m in &sc.uniq_mask {
        if (m & (m - 1)) != 0 {
            shared_mask |= m;
        }
    }
    let cover_q = solve_connected_cover(k, &c_m1, &sc.uniq_rc, &sc.uniq_mask);
    if cover_q == INF_PLUS {
        return (true, forbid_hit);
    }
    let exact_rp_q = u16::from(base_q).saturating_add(cover_q);
    if exact_rp_q > g4_u16 {
        return (true, forbid_hit);
    }

    // Collect up to 2 provably forced partners `p != q` (`q in x => p in x`).
    let mut forced = [0usize; 3];
    forced[0] = q;
    let mut f_len = 1usize;
    for i in 0..k {
        let p = c_p1[i];
        let is_unique = c_m2[i] == DEAD_RC;
        let is_singleton_forced = (shared_mask & (1u8 << i)) == 0
            && exact_rp_q
                .saturating_sub(u16::from(c_m1[i]))
                .saturating_add(u16::from(c_m2[i]))
                > g4_u16;
        if is_unique || is_singleton_forced {
            let mut dup = false;
            for j in 0..f_len {
                if forced[j] == p {
                    dup = true;
                    break;
                }
            }
            if !dup && f_len < 3 {
                forced[f_len] = p;
                f_len += 1;
            }
        }
    }
    if f_len <= 1 {
        return (false, false);
    }

    // Step 2: Evaluate forced set `I = forced[0..f_len]`.
    let mut base_i = 0u16;
    for j in 0..f_len {
        let r = sc.rc4[forced[j]];
        if r == DEAD_RC {
            return (true, forbid_hit);
        }
        base_i = base_i.saturating_add(u16::from(r));
    }
    if base_i > g4_u16 {
        return (true, forbid_hit);
    }

    // Check stabilizer capacity violations & saturated-stabilizer partner bans under `I`.
    let mut used_coset = forbid_hit;
    let mut has_forbid_i = false;
    let mut forb_ep_i = 0u32;
    if cap_active {
        for j in 0..f_len {
            let u = forced[j];
            for &g_u32 in code.vg(u) {
                let g = g_u32 as usize;
                let sl = state.slack_i32(code, g);
                let mut hits = 0i32;
                for &s_u32 in code.gr(g) {
                    let s = s_u32 as usize;
                    for t in 0..f_len {
                        if forced[t] == s {
                            hits += 1;
                            break;
                        }
                    }
                }
                if hits > sl {
                    return (true, true);
                }
                if hits == sl {
                    if !has_forbid_i {
                        forb_ep_i = sc.next_forbid_epoch(code.n);
                        has_forbid_i = true;
                    }
                    for &s_u32 in code.gr(g) {
                        let s = s_u32 as usize;
                        let mut in_i = false;
                        for t in 0..f_len {
                            if forced[t] == s {
                                in_i = true;
                                break;
                            }
                        }
                        if !in_i {
                            sc.forbid_mark[s] = forb_ep_i;
                        }
                    }
                }
            }
        }
    }

    // Toggle parity on all checks incident to `I`, keeping up to `MAX_K` newly-unsatisfied checks.
    let cep = sc.next_casc_c_epoch(code.m);
    let mut touched_c = [0usize; 32];
    let mut n_touched = 0usize;
    for j in 0..f_len {
        let u = forced[j];
        for &c_u32 in code.vc(u) {
            let c = c_u32 as usize;
            if sc.casc_c_mark[c] != cep {
                sc.casc_c_mark[c] = cep;
                sc.casc_c_hit[c] = 1;
                if n_touched < 32 {
                    touched_c[n_touched] = c;
                    n_touched += 1;
                }
            } else {
                sc.casc_c_hit[c] ^= 1;
            }
        }
    }

    let mut odd_c = [0usize; MAX_K];
    let mut ok = 0usize;
    for ti in 0..n_touched {
        let c = touched_c[ti];
        let toggled_odd = state.unsatisfied(c) ^ (sc.casc_c_hit[c] == 1);
        if toggled_odd && ok < MAX_K {
            odd_c[ok] = c;
            ok += 1;
        }
    }
    if ok == 0 {
        return (false, false);
    }

    // Exact connected-component hitting-set lower bound over `odd_c[0..ok]` in `A \ I`.
    let ep2 = sc.next_site_epoch(code.n);
    sc.uniq_rc.clear();
    sc.uniq_mask.clear();
    let mut odd_min = [DEAD_RC; MAX_K];
    for i in 0..ok {
        let c = odd_c[i];
        let bit = 1u8 << i;
        let mut best_i = DEAD_RC;
        for &u_u32 in code.hr(c) {
            let u = u_u32 as usize;
            let mut in_i = false;
            for t in 0..f_len {
                if forced[t] == u {
                    in_i = true;
                    break;
                }
            }
            if in_i {
                continue;
            }
            let r = sc.rc4[u];
            if r == DEAD_RC {
                continue;
            }
            if has_forbid_i && sc.forbid_mark[u] == forb_ep_i {
                used_coset = true;
                continue;
            }
            if r < best_i {
                best_i = r;
            }
            if sc.site_mark[u] != ep2 {
                let idx = sc.uniq_rc.len();
                sc.site_mark[u] = ep2;
                sc.site_idx[u] = idx as u32;
                sc.uniq_rc.push(r);
                sc.uniq_mask.push(bit);
            } else {
                let idx = sc.site_idx[u] as usize;
                sc.uniq_mask[idx] |= bit;
            }
        }
        if best_i == DEAD_RC {
            return (true, used_coset);
        }
        odd_min[i] = best_i;
    }

    let cover_i = solve_connected_cover(ok, &odd_min, &sc.uniq_rc, &sc.uniq_mask);
    if cover_i == INF_PLUS || base_i.saturating_add(cover_i) > g4_u16 {
        return (true, used_coset);
    }
    (false, false)
}

/// Core `W31-RC-4C` fixpoint lock & certified `rc_plus` evaluator (base mode).
/// Returns `(PruneDecision, Option<g4>)`.
pub fn run_rc4c(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_lock: bool,
    save_scores: bool,
    trace_tag: &'static str,
) -> (PruneDecision, Option<i64>) {
    run_rc4c_ext(
        code,
        state,
        wt,
        budget,
        allow_lock,
        save_scores,
        false,
        false,
        false,
        trace_tag,
    )
}

/// Extended `W31-RC-4C` + Wave 31b `+w31capcover` + `+w31rccasc` fixpoint lock & evaluator.
/// Returns `(PruneDecision, Option<g4>)`.
#[allow(clippy::too_many_arguments)]
pub fn run_rc4c_ext(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_lock: bool,
    save_scores: bool,
    use_coset_pruning: bool,
    use_cap_cover: bool,
    use_rc_cascade: bool,
    trace_tag: &'static str,
) -> (PruneDecision, Option<i64>) {
    let Some((g4, is_d4)) = active_dual_g4(code, state, wt, budget) else {
        return (PruneDecision::Continue, None);
    };
    if is_d4 && state.d4_scratch.total < 0 {
        return (PruneDecision::Continue, None);
    }
    if !is_d4 && state.completion_total < 0 {
        return (PruneDecision::Continue, None);
    }
    if g4 < 0 {
        state.set_trace_tag(trace_tag);
        return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
    }
    let max_g4 = if save_scores { 48 } else { 12 };
    if g4 < 1 || g4 > max_g4 || code.n == 0 || code.m == 0 {
        return (PruneDecision::Continue, Some(g4));
    }
    let g4_u16 = g4 as u16;
    let lock_gate = g4 <= 12;
    let has_4cyc = code.g6rc_checks.len() < code.vc_rows.len();
    let cap_active = lock_gate && use_cap_cover && use_coset_pruning && code.g > 0;

    let (pruned, locked_sites, used_coset) = RC4C_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.prepare(code.n, code.m);
        let mut any_coset = false;

        let nw = code.n_words;
        let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;
        for w in 0..nw {
            let free_w = state.free_mask[w];
            let mut alive_w = if use_u_alive {
                free_w & state.u_alive[w]
            } else {
                free_w
            };
            if alive_w == 0 {
                continue;
            }
            let base = w << 6;
            if is_d4 {
                let b0 = state.d4_scratch.b0[w];
                let b1 = state.d4_scratch.b1[w];
                let b2 = state.d4_scratch.b2[w];
                while alive_w != 0 {
                    let bit = alive_w.trailing_zeros() as usize;
                    alive_w &= alive_w - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l4 = (((b2 >> bit) & 1) << 2)
                        | (((b1 >> bit) & 1) << 1)
                        | ((b0 >> bit) & 1);
                    sc.rc4[q] = 4u8.saturating_sub(l4 as u8);
                    sc.alive_sites.push(q as u32);
                }
            } else {
                let g1 = state.load_ge1[w];
                let g2 = state.load_ge2[w];
                while alive_w != 0 {
                    let bit = alive_w.trailing_zeros() as usize;
                    alive_w &= alive_w - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l2 = ((g1 >> bit) & 1) + ((g2 >> bit) & 1);
                    sc.rc4[q] = 4u8.saturating_sub((l2 * 2) as u8);
                    sc.alive_sites.push(q as u32);
                }
            }
        }

        // Initial check scan using ground-truth `state.syndrome`.
        for c in 0..code.m {
            if state.unsatisfied(c) {
                if !check_has_alive(code, &sc.rc4, c) {
                    return (true, Vec::new(), false);
                }
            } else {
                let (m1, a1, m2) = compute_check_mins(code, &sc.rc4, c);
                sc.min1[c] = m1;
                sc.arg1[c] = a1;
                sc.min2[c] = m2;
            }
        }

        // Initial `rc_plus` pass over alive sites only.
        for idx in 0..sc.alive_sites.len() {
            let q = sc.alive_sites[idx] as usize;
            if sc.rc4[q] == DEAD_RC {
                continue;
            }
            let (rp, c_used) =
                compute_rc_plus_4c(code, state, sc, q, cap_active, g4_u16, lock_gate);
            sc.rc_plus[q] = rp;
            if lock_gate && rp > g4_u16 {
                if c_used {
                    any_coset = true;
                }
                sc.rc4[q] = DEAD_RC;
                sc.rc_plus[q] = INF_PLUS;
                sc.locked.push(q as u32);
                for &c_u32 in code.vc(q) {
                    sc.push_dirty_c(c_u32 as usize);
                }
            }
        }

        // Helper closure-style fixpoint drain (reused after optional 2-ply cascade locks).
        let drain_fixpoint = |sc: &mut Rc4cScratch, any_coset: &mut bool| -> bool {
            while !sc.dirty_c.is_empty() {
                let mut c_idx = 0usize;
                while c_idx < sc.dirty_c.len() {
                    let c = sc.dirty_c[c_idx] as usize;
                    sc.mark_c[c] = 0;
                    c_idx += 1;
                    if state.unsatisfied(c) {
                        if !check_has_alive(code, &sc.rc4, c) {
                            return true;
                        }
                    } else {
                        let (m1, a1, m2) = compute_check_mins(code, &sc.rc4, c);
                        let changed = m1 != sc.min1[c] || a1 != sc.arg1[c] || m2 != sc.min2[c];
                        if changed {
                            sc.min1[c] = m1;
                            sc.arg1[c] = a1;
                            sc.min2[c] = m2;
                        }
                        if changed || has_4cyc || cap_active {
                            for &u_u32 in code.hr(c) {
                                let u = u_u32 as usize;
                                if sc.rc4[u] != DEAD_RC {
                                    sc.push_dirty_q(u);
                                }
                            }
                        }
                    }
                }
                sc.dirty_c.clear();

                let mut q_idx = 0usize;
                while q_idx < sc.dirty_q.len() {
                    let q = sc.dirty_q[q_idx] as usize;
                    sc.mark_q[q] = 0;
                    q_idx += 1;
                    if sc.rc4[q] == DEAD_RC {
                        continue;
                    }
                    let (rp, c_used) =
                        compute_rc_plus_4c(code, state, sc, q, cap_active, g4_u16, lock_gate);
                    sc.rc_plus[q] = rp;
                    if rp > g4_u16 {
                        if c_used {
                            *any_coset = true;
                        }
                        sc.rc4[q] = DEAD_RC;
                        sc.rc_plus[q] = INF_PLUS;
                        sc.locked.push(q as u32);
                        for &c_u32 in code.vc(q) {
                            sc.push_dirty_c(c_u32 as usize);
                        }
                    }
                }
                sc.dirty_q.clear();
            }
            false
        };

        if drain_fixpoint(sc, &mut any_coset) {
            return (true, Vec::new(), any_coset);
        }

        // Wave 31b `+w31rccasc`: bounded 2-ply forced-partner implication cascade.
        if use_rc_cascade && lock_gate {
            let mut probes = 0usize;
            for idx in 0..sc.alive_sites.len() {
                if probes >= MAX_CASCADE_PROBES {
                    break;
                }
                let q = sc.alive_sites[idx] as usize;
                if sc.rc4[q] == DEAD_RC {
                    continue;
                }
                probes += 1;
                let (lock_q, c_used) =
                    run_2ply_cascade_probe(code, state, sc, q, cap_active, g4_u16);
                if lock_q {
                    if c_used {
                        any_coset = true;
                    }
                    sc.rc4[q] = DEAD_RC;
                    sc.rc_plus[q] = INF_PLUS;
                    sc.locked.push(q as u32);
                    for &c_u32 in code.vc(q) {
                        sc.push_dirty_c(c_u32 as usize);
                    }
                    if drain_fixpoint(sc, &mut any_coset) {
                        return (true, Vec::new(), any_coset);
                    }
                }
            }
        }

        if save_scores {
            if state.g6rc_plus.len() < code.n {
                state.g6rc_plus.resize(code.n, INF_PLUS);
            }
            state.g6rc_plus[..code.n].copy_from_slice(&sc.rc_plus[..code.n]);
            state.g6rc_g4 = g4;
            state.g6rc_valid = true;
        }

        if sc.locked.is_empty() {
            (false, Vec::new(), any_coset)
        } else {
            sc.locked.sort_unstable();
            (false, sc.locked.clone(), any_coset)
        }
    });

    if used_coset && (pruned || !locked_sites.is_empty() || save_scores) {
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
    }

    if pruned {
        state.set_trace_tag(trace_tag);
        return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
    }

    if !locked_sites.is_empty() {
        if allow_lock {
            state.s1_unit_q.clear();
            state.s1_sat_q.clear();
            let mut blocked = 0usize;
            let mut zero_avail = false;
            let mut mutated_d4 = false;
            for q_u32 in locked_sites {
                let q = q_u32 as usize;
                let w = q >> 6;
                let bit = 1u64 << (q & 63);
                if (state.free_mask[w] & bit) == 0 {
                    continue;
                }
                if !state.block_site_and_queue_unit(code, q) {
                    zero_avail = true;
                    break;
                }
                if state.u_alive_valid && w < state.u_alive.len() && (state.u_alive[w] & bit) != 0 {
                    state.u_alive[w] &= !bit;
                    state.u_alive_count -= 1;
                }
                if state.d4_valid && w < state.d4_scratch.b0.len() {
                    state.d4_scratch.b0[w] &= !bit;
                    state.d4_scratch.b1[w] &= !bit;
                    state.d4_scratch.b2[w] &= !bit;
                    mutated_d4 = true;
                }
                if state.used_bitboard_d2 && w < state.load_ge1.len() {
                    state.load_ge1[w] &= !bit;
                    state.load_ge2[w] &= !bit;
                }
                blocked += 1;
            }
            if used_coset && mutated_d4 {
                state.d4_pure_row_h = false;
                state.d4_prefix_dep = true;
            }
            let created_unit = !state.s1_unit_q.is_empty();
            state.s1_unit_q.clear();
            state.s1_sat_q.clear();
            if created_unit {
                state.s1_need_full_scan = true;
            }
            if zero_avail || (state.u_alive_valid && state.u_alive_count == 0) {
                state.set_trace_tag(trace_tag);
                return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
            }
            if blocked > 0 && (created_unit || blocked >= 4) && state.g6rc_restarts < 2 {
                state.s1_need_full_scan = true;
                state.g6rc_restarts += 1;
                state.s18_rearm = true;
                state.prep_restart = true;
            }
        } else if state.u_alive_valid {
            let mut mutated_d4 = false;
            for q_u32 in locked_sites {
                let q = q_u32 as usize;
                let w = q >> 6;
                let bit = 1u64 << (q & 63);
                if w < state.u_alive.len() && (state.u_alive[w] & bit) != 0 {
                    state.u_alive[w] &= !bit;
                    state.u_alive_count -= 1;
                }
                if state.d4_valid && w < state.d4_scratch.b0.len() {
                    state.d4_scratch.b0[w] &= !bit;
                    state.d4_scratch.b1[w] &= !bit;
                    state.d4_scratch.b2[w] &= !bit;
                    mutated_d4 = true;
                }
                if state.used_bitboard_d2 && w < state.load_ge1.len() {
                    state.load_ge1[w] &= !bit;
                    state.load_ge2[w] &= !bit;
                }
            }
            if used_coset && mutated_d4 {
                state.d4_pure_row_h = false;
                state.d4_prefix_dep = true;
            }
            if state.u_alive_count == 0 {
                state.set_trace_tag(trace_tag);
                return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
            }
        }
    }

    (PruneDecision::Continue, Some(g4))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_code(n: usize, rows: &[&[usize]]) -> CsrCode {
        let checks: Vec<BitVec> = rows
            .iter()
            .map(|r| BitVec::from_support(n, r).expect("bv"))
            .collect();
        let prob = SectorProblem {
            label: "w31_rc4c_test".to_string(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn rc4c_2check_overlap_beats_g6rc_when_shared_site_is_expensive() {
        // 4-cycle: c0=[0,1,2] and c1=[0,1,3] BOTH satisfied, sharing site 1!
        // Unsatisfied check c2=[0].
        // Reduced costs: rc4[0]=0, rc4[1]=4 (shared!), rc4[2]=2, rc4[3]=2; g4 = 3.
        // - Legacy `g6rc` drops c1 -> rc_plus(0) = 0 + min(4,2) = 2 <= 3 (CANNOT lock 0!).
        // - `W31-RC-4C` computes exact 2-check cover: min(rc4[1]=4, rc4[2]+rc4[3]=2+2=4) = 4 > 3!
        //   -> locks site 0 -> c2=[0] becomes empty -> PRUNES immediately!
        let code = mk_code(4, &[&[0, 1, 2], &[0, 1, 3], &[0]]);
        let mk_st = || {
            let mut st = SearchState::new(&code, 6);
            st.syndrome[0] = 0b100; // c2 unsat; c0, c1 sat
            st.sw = 1;
            st.d4_valid = true;
            st.d4_scratch.ensure_words(code.n_words);
            st.d4_scratch.b0[0] = 0;
            st.d4_scratch.b1[0] = 0b1100; // sites 2, 3: load4 = 2 -> rc4 = 2
            st.d4_scratch.b2[0] = 0b0001; // site 0: load4 = 4 -> rc4 = 0; site 1: load4 = 0 -> rc4 = 4
            st.d4_scratch.total = 9; // budget=3 -> g4 = 12 - 9 = 3
            st
        };
        let mut st_g6 = mk_st();
        let mut st_4c = mk_st();
        let (dec_g6, _) = crate::protocols::w30_g6rc::run_g6rc(
            &code,
            &mut st_g6,
            1,
            3,
            true,
            true,
            "test_g6",
        );
        assert!(matches!(dec_g6, PruneDecision::Continue));

        let (dec_4c, _) = run_rc4c(&code, &mut st_4c, 1, 3, true, true, "test_4c");
        assert!(matches!(dec_4c, PruneDecision::Prune(PruneReason::Fractional)));
    }

    #[test]
    fn rc4c_2check_overlap_preserves_valid_shared_witness() {
        // Same 4-cycle c0=[0,1,2], c1=[0,1,3] sat, c2=[0,4] unsat.
        // Valid completion x = {0, 1} uses shared site 1 (rc4[0]=0, rc4[1]=2, rc4[2]=4, rc4[3]=4, g4=2).
        // Exact 2-check cover: min(rc4[1]=2, 4+4=8) = 2 <= g4 -> site 0 MUST be preserved!
        let code = mk_code(5, &[&[0, 1, 2], &[0, 1, 3], &[0, 4]]);
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b100;
        st.sw = 1;
        st.d4_valid = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b0[0] = 0;
        st.d4_scratch.b1[0] = 0b00010; // site 1: rc4 = 2
        st.d4_scratch.b2[0] = 0b00001; // site 0: rc4 = 0
        st.d4_scratch.total = 6; // budget=2 -> g4 = 2

        let (dec, _) = run_rc4c(&code, &mut st, 1, 2, true, true, "test_4c_keep");
        assert!(matches!(dec, PruneDecision::Continue));
        assert!(!st.is_forbidden(0), "valid 4-cycle witness site 0 falsely locked!");
        assert!(!st.is_forbidden(1), "valid 4-cycle witness site 1 falsely locked!");
        assert_eq!(st.g6rc_plus[0], 2);
    }

    #[test]
    fn rc4c_3check_cluster_exact_dp_and_bruteforce_oracle() {
        // 3 overlapping satisfied checks on site 0:
        // c0=[0, 1, 2], c1=[0, 2, 3], c2=[0, 3, 1] (triangle of shared pairs!), c3=[0, 4] unsat.
        // Sites 1,2,3 each cover 2 of the 3 checks; no single site covers all 3!
        // Minimum hitting set of {c0,c1,c2} requires >= 2 sites from {1,2,3}.
        // With rc4[0]=0, rc4[1]=2, rc4[2]=2, rc4[3]=2, rc4[4]=0:
        // Exact min hitting set cost = 2 + 2 = 4!
        // - If g4 = 3 -> site 0 MUST be locked!
        // - If g4 = 4 -> site 0 MUST be preserved (exact witness {0, 1, 2} has cost 4 <= 4)!
        let code = mk_code(5, &[&[0, 1, 2], &[0, 2, 3], &[0, 3, 1], &[0, 4]]);
        for &(total, expect_locked) in &[(9i64, true), (8i64, false)] {
            // budget = 3 -> g4 = 12 - total (3 or 4).
            let mut st = SearchState::new(&code, 6);
            st.syndrome[0] = 0b1000; // c3 unsat
            st.sw = 1;
            st.d4_valid = true;
            st.d4_scratch.ensure_words(code.n_words);
            st.d4_scratch.b0[0] = 0;
            st.d4_scratch.b1[0] = 0b01110; // sites 1,2,3: load4 = 2 -> rc4 = 2
            st.d4_scratch.b2[0] = 0b10001; // sites 0,4: load4 = 4 -> rc4 = 0
            st.d4_scratch.total = total;

            let (dec, _) = run_rc4c(&code, &mut st, 1, 3, true, true, "test_3cyc");
            assert!(matches!(dec, PruneDecision::Continue));
            assert_eq!(st.is_forbidden(0), expect_locked, "total={total}");
            if !expect_locked {
                assert_eq!(st.g6rc_plus[0], 4);
            }
        }
    }

    fn mk_css_code(n: usize, hx_rows: &[&[usize]], hz_rows: &[&[usize]]) -> CsrCode {
        let checks: Vec<BitVec> = hx_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).expect("hx"))
            .collect();
        let stabilizers: Vec<BitVec> = hz_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).expect("hz"))
            .collect();
        let prob = SectorProblem {
            label: "w31_cap_test".to_string(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers,
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn capcover_slack1_forbids_stab_partner_and_bumps_prefix_dep() {
        // Sites 0..6. Stabilizer g0 = [0, 1, 2, 5] (weight 4 -> tau = 2).
        // Already selected site 5 -> ov[g0] = 1 -> slack(g0) = 1!
        // Satisfied check c0 = [0, 1, 3] (even overlap {0,1} with g0).
        // Unsatisfied check c1 = [0, 4] (even overlap {0} Wait: make CSS orthogonal: c1 = [0, 2, 4]).
        // Free sites: 0, 1, 2, 3, 4 (5 selected).
        // Costs: rc4[0]=0, rc4[1]=0 (cheap partner in g0!), rc4[3]=4 (expensive outside g0), rc4[2]=0, rc4[4]=0; g4=2.
        // - Without capcover: c0 partner is site 1 (rc4=0) -> rc_plus[0] = 0 <= 2 (NOT locked).
        // - With capcover: slack(g0) == 1 -> selecting 0 forbids partner 1 (in g0) -> c0 must use site 3 (rc4=4) > 2 -> locks site 0 & bumps prefix_dep_events!
        let code = mk_css_code(6, &[&[0, 1, 3], &[0, 2, 4]], &[&[0, 1, 2, 5]]);
        let mk_st = || {
            let mut st = SearchState::new(&code, 6);
            st.block_site(&code, 5);
            st.flip_add(&code, 5, true);
            st.syndrome[0] = 0b10; // c1 unsat, c0 sat
            st.sw = 1;
            st.d4_valid = true;
            st.d4_scratch.ensure_words(code.n_words);
            st.d4_scratch.b0[0] = 0;
            st.d4_scratch.b1[0] = 0;
            // sites 0, 1, 2, 4 have load4=4 (rc4=0); site 3 has load4=0 (rc4=4)
            st.d4_scratch.b2[0] = 0b010111;
            st.d4_scratch.total = 10; // budget=3 -> g4 = 12 - 10 = 2
            st
        };
        let mut st_base = mk_st();
        let (dec_b, _) = run_rc4c(&code, &mut st_base, 1, 3, true, false, "base");
        assert!(matches!(dec_b, PruneDecision::Continue));
        assert!(!st_base.is_forbidden(0));

        let mut st_cap = mk_st();
        let ev0 = st_cap.prefix_dep_events;
        let (dec_c, _) = run_rc4c_ext(&code, &mut st_cap, 1, 3, true, false, true, true, false, "cap1");
        assert!(matches!(dec_c, PruneDecision::Continue));
        assert!(st_cap.is_forbidden(0), "capcover slack==1 must lock site 0");
        assert!(st_cap.prefix_dep_events > ev0, "must bump prefix_dep_events");
    }

    #[test]
    fn capcover_slack2_prevents_double_use_of_stabilizer() {
        // Stabilizer g0 = [0, 1, 2, 3] (weight 4 -> tau = 2; no sites selected yet -> slack(g0) = 2!).
        // Satisfied checks on site 0:
        //   c0 = [0, 1, 4] (overlap {0,1} with g0)
        //   c1 = [0, 2, 5] (overlap {0,2} with g0)
        // Unsatisfied check: c2 = [0, 3, 6] (overlap {0,3} with g0).
        // Costs: rc4[0]=0, rc4[1]=0, rc4[2]=0, rc4[4]=3, rc4[5]=3, rc4[3]=0, rc4[6]=0.
        // Selecting 0 leaves slack 1 on g0 -> partner set Y cannot pick BOTH 1 and 2 (both in g0)!
        // Must pay >= 3 (either {1,5} or {2,4} or {4,5}).
        // - If g4 = 2: capcover MUST lock site 0!
        // - If g4 = 3: valid cover {1, 5} costs 3 <= 3 -> site 0 MUST be preserved!
        let code = mk_css_code(7, &[&[0, 1, 4], &[0, 2, 5], &[0, 3, 6]], &[&[0, 1, 2, 3]]);
        for &(total, expect_locked) in &[(10i64, true), (9i64, false)] {
            // budget = 3 -> g4 = 12 - total (2 or 3).
            let mut st = SearchState::new(&code, 6);
            st.syndrome[0] = 0b100; // c2 unsat; c0, c1 sat
            st.sw = 1;
            st.d4_valid = true;
            st.d4_scratch.ensure_words(code.n_words);
            // sites 4,5: load4=1 -> rc4=3; sites 0,1,2,3,6: load4=4 -> rc4=0
            st.d4_scratch.b0[0] = (1 << 4) | (1 << 5);
            st.d4_scratch.b1[0] = 0;
            st.d4_scratch.b2[0] = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6);
            st.d4_scratch.total = total;

            let (dec, _) = run_rc4c_ext(&code, &mut st, 1, 3, true, false, true, true, false, "cap2");
            assert!(matches!(dec, PruneDecision::Continue));
            assert_eq!(st.is_forbidden(0), expect_locked, "total={total}");
        }
    }

    #[test]
    fn rccasc_2ply_forced_partner_cascade_locks_and_preserves_oracle() {
        // Sites 0..5:
        //   c0 = [0, 1] (sat), c1 = [1, 2] (sat), c3 = [0, 4] (sat), c2 = [0, 3] (unsat).
        // Costs: rc4[0]=0, rc4[1]=0, rc4[2]=2, rc4[3]=0, rc4[4]=1.
        // At g4 = 2:
        // - Base RC-4C:
        //   rc_plus[0] = 0 + 0 + 1 = 1 <= 2, rc_plus[1] = 0 + 0 + 2 = 2 <= 2,
        //   rc_plus[2] = 2 + 0 = 2 <= 2, rc_plus[4] = 1 + 0 = 1 <= 2 -> NO site locked!
        // - `+w31rccasc`: deduces 0 => {1, 4} (unique partners in c0, c3) -> I = {0, 1, 4}
        //   has base_i = 0 + 0 + 1 = 1 and toggles c1 = [1, 2] to odd (partner 2, rc4=2)
        //   -> total 1 + 2 = 3 > 2 -> LOCKS site 0!
        // At g4 = 3: exact completion {0, 1, 2, 4} has rc4 sum = 3 <= 3 -> PRESERVES site 0!
        let code = mk_code(5, &[&[0, 1], &[1, 2], &[0, 3], &[0, 4]]);
        for &(total, expect_locked) in &[(10i64, true), (9i64, false)] {
            // budget = 3 -> g4 = 12 - total (2 or 3).
            let mut st = SearchState::new(&code, 6);
            st.syndrome[0] = 0b0100; // c2 unsat; c0, c1, c3 sat
            st.sw = 1;
            st.d4_valid = true;
            st.d4_scratch.ensure_words(code.n_words);
            // site 0,1,3: load4=4 (rc4=0); site 2: load4=2 (rc4=2); site 4: load4=3 (rc4=1)
            st.d4_scratch.b0[0] = 1 << 4;
            st.d4_scratch.b1[0] = (1 << 2) | (1 << 4);
            st.d4_scratch.b2[0] = (1 << 0) | (1 << 1) | (1 << 3);
            st.d4_scratch.total = total;

            let (dec_b, _) = run_rc4c(&code, &mut st, 1, 3, true, false, "base_casc");
            assert!(matches!(dec_b, PruneDecision::Continue));
            assert!(!st.is_forbidden(0));

            let (dec_c, _) = run_rc4c_ext(&code, &mut st, 1, 3, true, false, false, false, true, "casc");
            assert!(matches!(dec_c, PruneDecision::Continue));
            assert_eq!(st.is_forbidden(0), expect_locked, "total={total}");
        }
    }
}
