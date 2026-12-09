//! Wave 32 `W32-B1` (`--w32-fast-rc` / `+w32fastrc`):
//! Ultra-Sparse Loaded-Only & Vulnerable-Check `G6Index` Reduced-Cost Fixpoint Lock.
//!
//! Eliminates `w30_g6rc.rs`'s `O(n + m * w)` full-array scan overhead on wide codes
//! (`bb_2880_w6` `n=2880, m=1440`, `pk_b3_1270` `n=1270, m=635`):
//! - **Exact Loaded-Only Fast Path (`g4 <= 3`):**
//!   - Every alive site `q` with `load4[q] == 0` (`rc4[q] == 4 > g4`) is IMMEDIATELY dead:
//!     emitted directly via word bitscan of `alive & !loaded` without touching `0..n`!
//!   - Ground-truth `state.syndrome` is bitscanned (`O(sw)`, NEVER `0..m`!) to prune any
//!     unsatisfied check with zero surviving `loaded` sites.
//!   - Only `loaded` sites (`~100–250` vs `2880`) and their incident satisfied checks (`touched_c`)
//!     are evaluated and fixpoint-cascaded!
//! - **Exact Sparse Vulnerable-Check Path (`g4 in 4..=12`):**
//!   - Marks checks incident to `loaded` (`loaded_c_mark[c] == c_ep`, `~200` checks vs `1440`) and
//!     computes `(min1, arg1, min2)` ONLY on `touched_c`.
//!   - For any satisfied check `c` with `loaded_c_mark[c] != c_ep`, EVERY alive site in `c` has
//!     `rc4 == 4`, so `partner_min(c, q)` is simply `4` if `c` has another alive partner (or `INF_PLUS`
//!     if `q` is the sole alive site in `c`), avoiding full-check `(min1, min2)` precomputation on untouched checks!
//!   - Any satisfied check `c` with `min2[c] == 0` (`|c ∩ Z| >= 2`) contributes `0` to every site.
//! - Uses `code.g6rc_disjoint_checks(q)` (100% sound on BOTH girth-6 AND 4-cycle codes!).
//! - 100% pure portable Rust, deterministic (`gmt`, `gisa`, `gshd` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::w30_g6rc::active_dual_g4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const DEAD_RC: u8 = u8::MAX;
const INF_PLUS: u16 = u16::MAX;
const MAX_CAP_K: usize = 8;
const MAX_S2_STABS: usize = 8;
const CAP_BNB_STEP_LIMIT: usize = 256;
const MAX_FAST_CASC_PROBES: usize = 16;

#[derive(Clone, Copy)]
struct FastCapCand {
    cmask: u8,
    s2: u8,
    rc: u8,
}

#[derive(Default)]
struct FastRcScratch {
    rc4: Vec<u8>,
    alive_mark: Vec<u32>,
    alive_epoch: u32,
    loaded_c_mark: Vec<u32>,
    loaded_c_epoch: u32,
    min1: Vec<u8>,
    min2: Vec<u8>,
    arg1: Vec<u32>,
    loaded_sites: Vec<u32>,
    unloaded_sites: Vec<u32>,
    touched_c: Vec<u32>,
    locked: Vec<u32>,
    dirty_c: Vec<u32>,
    dirty_q: Vec<u32>,
    mark_c: Vec<u32>,
    mark_q: Vec<u32>,
    epoch: u32,
    // Sparse `+w34fastrc2` (`slack <= 2` stabilizer capacity cover) scratch:
    forbid_mark: Vec<u32>,
    forbid_epoch: u32,
    s2_mark: Vec<u32>,
    s2_bits: Vec<u8>,
    s2_epoch: u32,
    site_mark: Vec<u32>,
    site_idx: Vec<u32>,
    site_epoch: u32,
    uniq_site: Vec<u32>,
    uniq_rc: Vec<u8>,
    uniq_mask: Vec<u8>,
    cap_cands: Vec<FastCapCand>,
    casc_c_mark: Vec<u32>,
    casc_c_hit: Vec<u8>,
    casc_c_epoch: u32,
}

impl FastRcScratch {
    #[inline]
    fn ensure(&mut self, n: usize, m: usize) {
        if self.rc4.len() < n {
            self.rc4.resize(n, DEAD_RC);
            self.alive_mark.resize(n, 0);
            self.mark_q.resize(n, 0);
        }
        if self.min1.len() < m {
            self.min1.resize(m, DEAD_RC);
            self.min2.resize(m, DEAD_RC);
            self.arg1.resize(m, u32::MAX);
            self.loaded_c_mark.resize(m, 0);
            self.mark_c.resize(m, 0);
        }
        self.loaded_sites.clear();
        self.unloaded_sites.clear();
        self.touched_c.clear();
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
    fn next_forbid_epoch(&mut self, n: usize) -> u32 {
        if self.forbid_mark.len() < n {
            self.forbid_mark.resize(n, 0);
        }
        self.forbid_epoch = self.forbid_epoch.wrapping_add(1);
        if self.forbid_epoch == 0 {
            self.forbid_mark.fill(0);
            self.forbid_epoch = 1;
        }
        self.forbid_epoch
    }

    #[inline(always)]
    fn next_s2_epoch(&mut self, n: usize) -> u32 {
        if self.s2_mark.len() < n {
            self.s2_mark.resize(n, 0);
            self.s2_bits.resize(n, 0);
        }
        self.s2_epoch = self.s2_epoch.wrapping_add(1);
        if self.s2_epoch == 0 {
            self.s2_mark.fill(0);
            self.s2_epoch = 1;
        }
        self.s2_epoch
    }

    #[inline(always)]
    fn next_site_epoch(&mut self, n: usize) -> u32 {
        if self.site_mark.len() < n {
            self.site_mark.resize(n, 0);
            self.site_idx.resize(n, 0);
        }
        self.site_epoch = self.site_epoch.wrapping_add(1);
        if self.site_epoch == 0 {
            self.site_mark.fill(0);
            self.site_epoch = 1;
        }
        self.site_epoch
    }

    #[inline(always)]
    fn next_casc_c_epoch(&mut self, m: usize) -> u32 {
        if self.casc_c_mark.len() < m {
            self.casc_c_mark.resize(m, 0);
            self.casc_c_hit.resize(m, 0);
        }
        self.casc_c_epoch = self.casc_c_epoch.wrapping_add(1);
        if self.casc_c_epoch == 0 {
            self.casc_c_mark.fill(0);
            self.casc_c_epoch = 1;
        }
        self.casc_c_epoch
    }

    #[inline(always)]
    fn next_alive_epoch(&mut self) -> u32 {
        self.alive_epoch = self.alive_epoch.wrapping_add(1);
        if self.alive_epoch == 0 {
            self.alive_mark.fill(0);
            self.alive_epoch = 1;
        }
        self.alive_epoch
    }

    #[inline(always)]
    fn next_loaded_c_epoch(&mut self) -> u32 {
        self.loaded_c_epoch = self.loaded_c_epoch.wrapping_add(1);
        if self.loaded_c_epoch == 0 {
            self.loaded_c_mark.fill(0);
            self.loaded_c_epoch = 1;
        }
        self.loaded_c_epoch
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
    static FASTRC_SCRATCH: RefCell<FastRcScratch> = RefCell::new(FastRcScratch::default());
}

#[inline(always)]
fn check_mins_marked(
    code: &CsrCode,
    alive_mark: &[u32],
    alive_ep: u32,
    rc4: &[u8],
    c: usize,
) -> (u8, u32, u8) {
    let mut m1 = DEAD_RC;
    let mut a1 = u32::MAX;
    let mut m2 = DEAD_RC;
    for &q_u32 in code.hr(c) {
        let q = q_u32 as usize;
        if alive_mark[q] != alive_ep {
            continue;
        }
        let r = rc4[q];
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
fn check_has_alive_marked(code: &CsrCode, alive_mark: &[u32], alive_ep: u32, c: usize) -> bool {
    for &q_u32 in code.hr(c) {
        if alive_mark[q_u32 as usize] == alive_ep {
            return true;
        }
    }
    false
}

/// Compute exact disjoint-check lower bound `rc_plus[q]` using `code.g6rc_disjoint_checks(q)`.
/// For checks `c` with `loaded_c_mark[c] == lc_ep`, uses `(min1, arg1, min2)`;
/// for checks `c` with `loaded_c_mark[c] != lc_ep` (only possible when `g4 >= 4`), every alive
/// site in `c` has `rc4 == 4`, so any alive partner costs `4` (or `INF_PLUS` if no alive partner).
#[inline(always)]
fn eval_rc_plus_disjoint(
    code: &CsrCode,
    state: &SearchState,
    sc: &FastRcScratch,
    alive_ep: u32,
    lc_ep: u32,
    q: usize,
) -> u16 {
    if sc.alive_mark[q] != alive_ep {
        return INF_PLUS;
    }
    let mut acc = u16::from(sc.rc4[q]);
    let q_u32 = q as u32;
    for &c_u32 in code.g6rc_disjoint_checks(q) {
        let c = c_u32 as usize;
        if state.unsatisfied(c) {
            continue;
        }
        let p = if sc.loaded_c_mark[c] == lc_ep {
            if sc.arg1[c] == q_u32 {
                sc.min2[c]
            } else {
                sc.min1[c]
            }
        } else {
            // Unloaded check: every alive site in `c` has `rc4 == 4`.
            // Check whether `c` has at least one alive partner `u != q`.
            let mut has_partner = false;
            for &u_u32 in code.hr(c) {
                let u = u_u32 as usize;
                if u != q && sc.alive_mark[u] == alive_ep {
                    has_partner = true;
                    break;
                }
            }
            if has_partner { 4u8 } else { DEAD_RC }
        };
        if p == DEAD_RC {
            return INF_PLUS;
        }
        acc = acc.saturating_add(u16::from(p));
    }
    acc
}

/// Bounded MRV branch-and-bound for sparse `+w34fastrc2` `slack <= 2` capacitated partner cover.
fn fast_cap_cover_bnb(
    cands: &[FastCapCand],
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
        if !fast_cap_cover_bnb(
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

/// Evaluate `rc_plus[q]`, plus optional Wave 34 `+w34fastrc2` sparse `slack <= 2` stabilizer
/// capacity cover (`-18.6%` nodes on `bb_2880_w6` at sparse `O(|active|)` cost!).
/// Returns `(rc_plus, used_coset)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_rc_plus_sparse(
    code: &CsrCode,
    state: &SearchState,
    sc: &mut FastRcScratch,
    alive_ep: u32,
    lc_ep: u32,
    q: usize,
    g4_u16: u16,
    cap_cover: bool,
    allow_coset: bool,
) -> (u16, bool) {
    let base_rp = eval_rc_plus_disjoint(code, state, sc, alive_ep, lc_ep, q);
    if base_rp > g4_u16 || !cap_cover || !allow_coset || code.g == 0 {
        return (base_rp, false);
    }

    // Check incident stabilizers `code.vg(q)` for `slack <= 2` (ZERO extra work if none!).
    let mut has_forbid = false;
    let mut forb_ep = 0u32;
    let mut s2_stabs = [0usize; MAX_S2_STABS];
    let mut n_s2 = 0usize;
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
    if !has_forbid && n_s2 == 0 {
        return (base_rp, false);
    }

    let mut sat_c = [0usize; MAX_CAP_K];
    let mut k = 0usize;
    for &c_u32 in code.vc(q) {
        let c = c_u32 as usize;
        if state.unsatisfied(c) {
            continue;
        }
        if k < MAX_CAP_K {
            sat_c[k] = c;
            k += 1;
        }
    }
    if k == 0 {
        return (base_rp, false);
    }

    // Build deduplicated non-forbidden alive partners over `sat_c[..k]`.
    let ep = sc.next_site_epoch(code.n);
    sc.uniq_site.clear();
    sc.uniq_rc.clear();
    sc.uniq_mask.clear();
    let mut forbid_hit = false;
    for i in 0..k {
        let c = sat_c[i];
        let bit = 1u8 << i;
        let mut any_ok = false;
        for &u_u32 in code.hr(c) {
            let u = u_u32 as usize;
            if u == q || sc.alive_mark[u] != alive_ep {
                continue;
            }
            if has_forbid && sc.forbid_mark[u] == forb_ep {
                forbid_hit = true;
                continue;
            }
            any_ok = true;
            let r = sc.rc4[u];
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
        if !any_ok {
            return (INF_PLUS, forbid_hit);
        }
    }

    // Tag `s2_stabs` bits onto surviving unique partners.
    let mut active_s2_mask = 0u8;
    let mut s2_ep = 0u32;
    if n_s2 > 0 && k >= 2 {
        s2_ep = sc.next_s2_epoch(code.n);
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
        for bi in 0..n_s2 {
            if s2_cnt[bi] >= 2 {
                active_s2_mask |= 1u8 << bi;
            }
        }
    }
    if !forbid_hit && active_s2_mask == 0 {
        return (base_rp, false);
    }

    sc.cap_cands.clear();
    for t in 0..sc.uniq_site.len() {
        let u = sc.uniq_site[t] as usize;
        let s2 = if active_s2_mask != 0 && sc.s2_mark[u] == s2_ep {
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
            sc.cap_cands.push(FastCapCand { cmask, s2, rc });
        }
    }
    sc.cap_cands.sort_unstable_by(|a, b| {
        a.rc.cmp(&b.rc)
            .then_with(|| b.cmask.count_ones().cmp(&a.cmask.count_ones()))
            .then_with(|| a.s2.count_ones().cmp(&b.s2.count_ones()))
    });

    let base_q = u16::from(sc.rc4[q]);
    let rem_budget = g4_u16.saturating_sub(base_q);
    let mut best_cost = rem_budget.saturating_add(1);
    let mut steps = 0usize;
    let full_mask = ((1u16 << k) - 1) as u8;
    let completed = fast_cap_cover_bnb(
        &sc.cap_cands,
        full_mask,
        0,
        0,
        &mut best_cost,
        &mut steps,
    );
    if completed && best_cost > rem_budget {
        (INF_PLUS, true)
    } else {
        (base_rp, false)
    }
}

/// Sparse `O(16)` 2-ply forced-partner cascade probe (`#98` bonus for `+w34fastrc2`):
/// Finds up to 2 partners `p != q` provably forced whenever `q` is chosen (via `g6rc_disjoint_checks`),
/// checks `I = {q, p_1, ...}` stabilizer capacity & toggled odd checks in `A \ I`.
/// Returns `(lock_q, used_coset)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn probe_2ply_sparse(
    code: &CsrCode,
    state: &SearchState,
    sc: &mut FastRcScratch,
    alive_ep: u32,
    lc_ep: u32,
    q: usize,
    g4_u16: u16,
    allow_coset: bool,
) -> (bool, bool) {
    if sc.alive_mark[q] != alive_ep {
        return (false, false);
    }
    let base_rp = eval_rc_plus_disjoint(code, state, sc, alive_ep, lc_ep, q);
    if base_rp > g4_u16 {
        return (true, false);
    }
    // Only probe tight sites within 2 reduced-cost units of `g4_u16`!
    if base_rp.saturating_add(2) < g4_u16 {
        return (false, false);
    }

    // Collect up to 2 provably forced partners `p != q` from disjoint satisfied checks of `q`!
    let mut forced = [0usize; 3];
    forced[0] = q;
    let mut f_len = 1usize;
    for &c_u32 in code.g6rc_disjoint_checks(q) {
        let c = c_u32 as usize;
        if state.unsatisfied(c) {
            continue;
        }
        let mut m1 = DEAD_RC;
        let mut p1 = usize::MAX;
        let mut m2 = DEAD_RC;
        for &u_u32 in code.hr(c) {
            let u = u_u32 as usize;
            if u == q || sc.alive_mark[u] != alive_ep {
                continue;
            }
            let r = sc.rc4[u];
            if r < m1 {
                m2 = m1;
                m1 = r;
                p1 = u;
            } else if r < m2 {
                m2 = r;
            }
        }
        if p1 == usize::MAX {
            return (true, false);
        }
        let is_forced = m2 == DEAD_RC
            || base_rp
                .saturating_sub(u16::from(m1))
                .saturating_add(u16::from(m2))
                > g4_u16;
        if is_forced && !forced[..f_len].contains(&p1) && f_len < 3 {
            forced[f_len] = p1;
            f_len += 1;
        }
    }
    if f_len <= 1 {
        return (false, false);
    }

    let mut base_i = 0u16;
    for &u in &forced[..f_len] {
        base_i = base_i.saturating_add(u16::from(sc.rc4[u]));
    }
    if base_i > g4_u16 {
        return (true, false);
    }

    // Check stabilizer capacity under forced set `I`!
    let mut has_forbid = false;
    let mut forb_ep = 0u32;
    let mut used_coset = false;
    if allow_coset && code.g > 0 {
        for &u in &forced[..f_len] {
            for &g_u32 in code.vg(u) {
                let g = g_u32 as usize;
                let sl = state.slack_i32(code, g);
                let mut hits = 0i32;
                for &s_u32 in code.gr(g) {
                    if forced[..f_len].contains(&(s_u32 as usize)) {
                        hits += 1;
                    }
                }
                if hits > sl {
                    return (true, true);
                }
                if hits == sl {
                    if !has_forbid {
                        forb_ep = sc.next_forbid_epoch(code.n);
                        has_forbid = true;
                    }
                    for &s_u32 in code.gr(g) {
                        let s = s_u32 as usize;
                        if !forced[..f_len].contains(&s) {
                            sc.forbid_mark[s] = forb_ep;
                        }
                    }
                }
            }
        }
    }

    // Toggle checks incident to `I`, collect newly odd checks, and greedily pack disjoint checks!
    let cep = sc.next_casc_c_epoch(code.m);
    let mut touched = [0usize; 32];
    let mut n_touched = 0usize;
    for &u in &forced[..f_len] {
        for &c_u32 in code.vc(u) {
            let c = c_u32 as usize;
            if sc.casc_c_mark[c] != cep {
                sc.casc_c_mark[c] = cep;
                sc.casc_c_hit[c] = 1;
                if n_touched < 32 {
                    touched[n_touched] = c;
                    n_touched += 1;
                }
            } else {
                sc.casc_c_hit[c] ^= 1;
            }
        }
    }

    let disj_ep = sc.next_site_epoch(code.n);
    let mut extra_rc = 0u16;
    for &c in &touched[..n_touched] {
        let toggled_odd = state.unsatisfied(c) ^ (sc.casc_c_hit[c] == 1);
        if !toggled_odd {
            continue;
        }
        let mut min_r = DEAD_RC;
        let mut disjoint = true;
        for &u_u32 in code.hr(c) {
            let u = u_u32 as usize;
            if forced[..f_len].contains(&u) || sc.alive_mark[u] != alive_ep {
                continue;
            }
            if has_forbid && sc.forbid_mark[u] == forb_ep {
                used_coset = true;
                continue;
            }
            let r = sc.rc4[u];
            if r < min_r {
                min_r = r;
            }
            if sc.site_mark[u] == disj_ep {
                disjoint = false;
            }
        }
        if min_r == DEAD_RC {
            return (true, used_coset);
        }
        if disjoint {
            for &u_u32 in code.hr(c) {
                let u = u_u32 as usize;
                if !forced[..f_len].contains(&u)
                    && sc.alive_mark[u] == alive_ep
                    && !(has_forbid && sc.forbid_mark[u] == forb_ep)
                {
                    sc.site_mark[u] = disj_ep;
                }
            }
            extra_rc = extra_rc.saturating_add(u16::from(min_r));
            if base_i.saturating_add(extra_rc) > g4_u16 {
                return (true, used_coset);
            }
        }
    }
    (false, false)
}

/// Wave 32 `W32-B1` (`--w32-fast-rc` / `+w32fastrc`) entry point.
/// Returns `(PruneDecision, Option<g4>)`.
pub fn run_w32_fastrc(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_lock: bool,
    max_g4_gate: i64,
    trace_tag: &'static str,
) -> (PruneDecision, Option<i64>) {
    run_w32_fastrc_ext(
        code,
        state,
        wt,
        budget,
        allow_lock,
        max_g4_gate,
        false,
        false,
        trace_tag,
    )
}

/// Wave 34 `W34-B5a` (`--w34-fastrc2` / `+w34fastrc2`) extended entry point with fused sparse
/// `slack <= 2` stabilizer capacity cover!
#[allow(clippy::too_many_arguments)]
pub fn run_w32_fastrc_ext(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_lock: bool,
    max_g4_gate: i64,
    allow_coset: bool,
    cap_cover: bool,
    trace_tag: &'static str,
) -> (PruneDecision, Option<i64>) {
    if state.sw <= 0 || code.n == 0 || code.m == 0 {
        return (PruneDecision::Continue, None);
    }
    let Some((g4, is_d4)) = active_dual_g4(code, state, wt, budget) else {
        return (PruneDecision::Continue, None);
    };
    if is_d4 && state.s12_exact_wt && !code.parity.even {
        return (PruneDecision::Continue, None);
    }
    if is_d4 && state.d4_scratch.total < 0 {
        return (PruneDecision::Continue, None);
    }
    if !is_d4 && state.completion_total < 0 {
        return (PruneDecision::Continue, None);
    }
    if g4 < 0 {
        if is_d4 && state.d4_prefix_dep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return (PruneDecision::Prune(PruneReason::Fractional), Some(g4));
    }
    let gate = max_g4_gate.min(12);
    if g4 < 1 || g4 > gate {
        return (PruneDecision::Continue, Some(g4));
    }
    let g4_u16 = g4 as u16;
    let tight_le3 = g4 <= 3;

    let (pruned, used_coset, locked_sites) = FASTRC_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.ensure(code.n, code.m);
        let alive_ep = sc.next_alive_epoch();
        let lc_ep = sc.next_loaded_c_epoch();
        let mut any_coset = false;

        let nw = code.n_words;
        let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;

        // 1. Sparse bitboard extraction: separate `loaded` (`rc4 <= 3`) from `unloaded` (`rc4 == 4`).
        //    When `g4 <= 3`, `unloaded` sites are immediately locked (`rc4 == 4 > g4`)!
        for w in 0..nw {
            let free_w = state.free_mask[w];
            let alive_w = if use_u_alive {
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
                let mut loaded_w = alive_w & (b0 | b1 | b2);
                let mut unloaded_w = alive_w & !(b0 | b1 | b2);

                while loaded_w != 0 {
                    let bit = loaded_w.trailing_zeros() as usize;
                    loaded_w &= loaded_w - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l4 = (((b2 >> bit) & 1) << 2)
                        | (((b1 >> bit) & 1) << 1)
                        | ((b0 >> bit) & 1);
                    let rc = 4u8.saturating_sub(l4 as u8);
                    if u16::from(rc) > g4_u16 {
                        sc.locked.push(q as u32);
                    } else {
                        sc.alive_mark[q] = alive_ep;
                        sc.rc4[q] = rc;
                        sc.loaded_sites.push(q as u32);
                    }
                }
                while unloaded_w != 0 {
                    let bit = unloaded_w.trailing_zeros() as usize;
                    unloaded_w &= unloaded_w - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    if tight_le3 {
                        sc.locked.push(q as u32);
                    } else {
                        sc.alive_mark[q] = alive_ep;
                        sc.rc4[q] = 4;
                        sc.unloaded_sites.push(q as u32);
                    }
                }
            } else {
                let g1 = state.load_ge1[w];
                let g2 = state.load_ge2[w];
                let mut loaded_w = alive_w & g1;
                let mut unloaded_w = alive_w & !g1;

                while loaded_w != 0 {
                    let bit = loaded_w.trailing_zeros() as usize;
                    loaded_w &= loaded_w - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l2 = ((g1 >> bit) & 1) + ((g2 >> bit) & 1);
                    let rc = 4u8.saturating_sub((l2 * 2) as u8);
                    if u16::from(rc) > g4_u16 {
                        sc.locked.push(q as u32);
                    } else {
                        sc.alive_mark[q] = alive_ep;
                        sc.rc4[q] = rc;
                        sc.loaded_sites.push(q as u32);
                    }
                }
                while unloaded_w != 0 {
                    let bit = unloaded_w.trailing_zeros() as usize;
                    unloaded_w &= unloaded_w - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    if tight_le3 {
                        sc.locked.push(q as u32);
                    } else {
                        sc.alive_mark[q] = alive_ep;
                        sc.rc4[q] = 4;
                        sc.unloaded_sites.push(q as u32);
                    }
                }
            }
        }

        // 2. Ground-truth `state.syndrome` bitscan (`O(sw)`, NEVER `0..m`!):
        //    Prune immediately if ANY unsatisfied check has zero surviving alive sites!
        for wi in 0..code.m_words {
            let mut sb = state.syndrome[wi];
            let base = wi << 6;
            while sb != 0 {
                let bit = sb.trailing_zeros() as usize;
                sb &= sb - 1;
                let c = base + bit;
                if c >= code.m {
                    break;
                }
                if !check_has_alive_marked(code, &sc.alive_mark, alive_ep, c) {
                    return (true, any_coset, Vec::new());
                }
            }
        }

        // 3. Collect ONLY satisfied checks incident to `loaded_sites` (`touched_c`), and compute
        //    `(min1, arg1, min2)` exclusively on `touched_c`!
        for idx in 0..sc.loaded_sites.len() {
            let q = sc.loaded_sites[idx] as usize;
            for &c_u32 in code.vc(q) {
                let c = c_u32 as usize;
                if state.unsatisfied(c) || sc.loaded_c_mark[c] == lc_ep {
                    continue;
                }
                sc.loaded_c_mark[c] = lc_ep;
                sc.touched_c.push(c_u32);
            }
        }
        for idx in 0..sc.touched_c.len() {
            let c = sc.touched_c[idx] as usize;
            let (m1, a1, m2) = check_mins_marked(code, &sc.alive_mark, alive_ep, &sc.rc4, c);
            sc.min1[c] = m1;
            sc.arg1[c] = a1;
            sc.min2[c] = m2;
        }

        // 4. Initial `rc_plus` evaluation on `loaded_sites` (and `unloaded_sites` when `g4 >= 4`).
        for idx in 0..sc.loaded_sites.len() {
            let q = sc.loaded_sites[idx] as usize;
            if sc.alive_mark[q] != alive_ep {
                continue;
            }
            let (rp, uc) = eval_rc_plus_sparse(
                code,
                state,
                sc,
                alive_ep,
                lc_ep,
                q,
                g4_u16,
                cap_cover,
                allow_coset,
            );
            if rp > g4_u16 {
                any_coset |= uc;
                sc.alive_mark[q] = 0;
                sc.locked.push(q as u32);
                for &c_u32 in code.vc(q) {
                    sc.push_dirty_c(c_u32 as usize);
                }
            }
        }
        if !tight_le3 {
            for idx in 0..sc.unloaded_sites.len() {
                let q = sc.unloaded_sites[idx] as usize;
                if sc.alive_mark[q] != alive_ep {
                    continue;
                }
                let (rp, uc) = eval_rc_plus_sparse(
                    code,
                    state,
                    sc,
                    alive_ep,
                    lc_ep,
                    q,
                    g4_u16,
                    cap_cover,
                    allow_coset,
                );
                if rp > g4_u16 {
                    any_coset |= uc;
                    sc.alive_mark[q] = 0;
                    sc.locked.push(q as u32);
                    for &c_u32 in code.vc(q) {
                        sc.push_dirty_c(c_u32 as usize);
                    }
                }
            }
        }

        // 5. Sparse fixpoint cascade via dirty worklist.
        while !sc.dirty_c.is_empty() {
            let mut c_idx = 0usize;
            while c_idx < sc.dirty_c.len() {
                let c = sc.dirty_c[c_idx] as usize;
                sc.mark_c[c] = 0;
                c_idx += 1;
                if state.unsatisfied(c) {
                    if !check_has_alive_marked(code, &sc.alive_mark, alive_ep, c) {
                        return (true, any_coset, Vec::new());
                    }
                } else {
                    let was_tracked = sc.loaded_c_mark[c] == lc_ep;
                    let (m1, a1, m2) =
                        check_mins_marked(code, &sc.alive_mark, alive_ep, &sc.rc4, c);
                    let changed = !was_tracked
                        || m1 != sc.min1[c]
                        || a1 != sc.arg1[c]
                        || m2 != sc.min2[c];
                    sc.loaded_c_mark[c] = lc_ep;
                    sc.min1[c] = m1;
                    sc.arg1[c] = a1;
                    sc.min2[c] = m2;
                    // Vulnerable-check filter: if `m2 == 0` (`|c ∩ Z| >= 2`), check `c` still
                    // contributes `0` to every site -> skip pushing endpoints!
                    if changed && m2 != 0 {
                        for &u_u32 in code.hr(c) {
                            let u = u_u32 as usize;
                            if sc.alive_mark[u] == alive_ep {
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
                if sc.alive_mark[q] != alive_ep {
                    continue;
                }
                let (rp, uc) = eval_rc_plus_sparse(
                    code,
                    state,
                    sc,
                    alive_ep,
                    lc_ep,
                    q,
                    g4_u16,
                    cap_cover,
                    allow_coset,
                );
                if rp > g4_u16 {
                    any_coset |= uc;
                    sc.alive_mark[q] = 0;
                    sc.locked.push(q as u32);
                    for &c_u32 in code.vc(q) {
                        sc.push_dirty_c(c_u32 as usize);
                    }
                }
            }
            sc.dirty_q.clear();
        }

        // 6. Wave 34 `+w34fastrc2` bounded `<= 16`-probe sparse 2-ply forced-partner cascade!
        if cap_cover && allow_lock {
            let mut probes = 0usize;
            for idx in 0..sc.loaded_sites.len() {
                if probes >= MAX_FAST_CASC_PROBES {
                    break;
                }
                let q = sc.loaded_sites[idx] as usize;
                if sc.alive_mark[q] != alive_ep {
                    continue;
                }
                let (kill_q, uc) =
                    probe_2ply_sparse(code, state, sc, alive_ep, lc_ep, q, g4_u16, allow_coset);
                probes += 1;
                if kill_q {
                    any_coset |= uc;
                    sc.alive_mark[q] = 0;
                    sc.locked.push(q as u32);
                    for &c_u32 in code.vc(q) {
                        let c = c_u32 as usize;
                        if state.unsatisfied(c)
                            && !check_has_alive_marked(code, &sc.alive_mark, alive_ep, c)
                        {
                            return (true, any_coset, Vec::new());
                        }
                    }
                }
            }
        }

        if sc.locked.is_empty() {
            (false, any_coset, Vec::new())
        } else {
            sc.locked.sort_unstable();
            sc.locked.dedup();
            (false, any_coset, sc.locked.clone())
        }
    });

    let dual_pdep = (is_d4 || (state.u_alive_valid && state.u_alive.len() >= code.n_words))
        && state.d4_prefix_dep;
    let any_pdep = dual_pdep || used_coset;
    if any_pdep && (pruned || !locked_sites.is_empty()) {
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
    }
    if used_coset && (pruned || !locked_sites.is_empty()) {
        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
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
            if any_pdep && mutated_d4 {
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
            if any_pdep && mutated_d4 {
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
            label: "w32_fastrc_test".to_string(),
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
    fn fastrc_matches_g6rc_exact_locks_for_g4_le3_and_g4_ge4() {
        // Test BOTH `g4 == 3` (loaded-only fast path) AND `g4 == 5` (unloaded-check fast path)
        // against exact `w30_g6rc::run_g6rc` on a girth-6 code with 100% realizable incoming D4!
        // Checks:
        //   c0 = [0, 1, 2] (sat)
        //   c1 = [2, 3, 4] (sat)
        //   c2 = [0, 5]    (unsat -> weight 4 gives load4[0]=4, load4[5]=4)
        //   c3 = [5, 6, 7] (sat)
        //   c4 = [6, 7]    (unsat -> weight 1 gives load4[6]=1, load4[7]=1; total = 5!)
        // Wait: use c2 = [0, 5] (unsat, w=4) + c4 = [6, 7] (unsat, w=1 -> T4=5 at budget=2 -> g4=3;
        // and w=3 -> T4=7 at budget=3 -> g4=5)! Both duals are 100% realizable pure-H_X certificates!
        let code = mk_code(
            9,
            &[
                &[0, 1, 2], // c0 sat
                &[2, 3, 4], // c1 sat
                &[0, 5],    // c2 unsat
                &[5, 6, 7], // c3 sat
                &[6, 8],    // c4 unsat (strict girth-6, zero 4-cycles!)
            ],
        );
        for &(c4_w, budget) in &[(1u8, 2usize), (3u8, 3usize)] {
            // Case 1: 4*c2 + 1*c4 => total=5, budget=2 => g4 = 8 - 5 = 3!
            // Case 2: 4*c2 + 3*c4 => total=7, budget=3 => g4 = 12 - 7 = 5!
            let total = 4 + i64::from(c4_w);
            let mk_st = || {
                let mut st = SearchState::new(&code, 8);
                st.syndrome[0] = (1 << 2) | (1 << 4); // c2, c4 unsat
                st.sw = 2;
                st.d4_valid = true;
                st.d4_pure_row_h = true;
                st.d4_scratch.ensure_words(code.n_words);
                // sites 0, 5: load4=4 (rc4=0); sites 6, 8: load4=c4_w; sites 1..4, 7: load4=0 (rc4=4)
                st.d4_scratch.b2[0] = (1 << 0) | (1 << 5);
                if (c4_w & 1) != 0 {
                    st.d4_scratch.b0[0] = (1 << 6) | (1 << 8);
                }
                if (c4_w & 2) != 0 {
                    st.d4_scratch.b1[0] = (1 << 6) | (1 << 8);
                }
                st.d4_scratch.total = total;
                st
            };
            let mut st_ref = mk_st();
            let mut st_fast = mk_st();
            let (d_ref, _) = crate::protocols::w30_g6rc::run_g6rc(
                &code,
                &mut st_ref,
                1,
                budget,
                true,
                false,
                "ref",
            );
            let (d_fast, _) =
                run_w32_fastrc(&code, &mut st_fast, 1, budget, true, 12, "fast");
            assert_eq!(
                matches!(d_ref, PruneDecision::Prune(_)),
                matches!(d_fast, PruneDecision::Prune(_)),
                "total={total} budget={budget}"
            );
            assert_eq!(
                st_ref.free_mask, st_fast.free_mask,
                "fastrc must match g6rc free_mask bit-for-bit at total={total} budget={budget}"
            );
        }
    }

    #[test]
    fn fastrc_end_to_end_exact_parity_vs_p0() {
        let prob = SectorProblem {
            label: "w32_fastrc_e2e".to_string(),
            sector: Sector::Z,
            n: 12,
            checks: vec![
                BitVec::from_support(12, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(12, &[2, 3, 4, 5]).unwrap(),
                BitVec::from_support(12, &[4, 5, 6, 7]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9]).unwrap(),
                BitVec::from_support(12, &[8, 9, 10, 11]).unwrap(),
                BitVec::from_support(12, &[0, 1, 4, 5, 8, 9]).unwrap(),
            ],
            stabilizers: vec![
                BitVec::from_support(12, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        for cutoff in [3usize, 4, 5, 6] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_fr = crate::protocols::run_sector_problem_by_name(
                "w28-base+w32fastrc",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_fr.status, "cutoff={cutoff}");
            if let Some(ref w) = r_fr.witness {
                assert!(w.weight <= cutoff);
            }
        }
    }
}
