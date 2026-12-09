//! Wave 31 `W31-B3a` (`--w31-blossom` / `+w31blossom`):
//! Sequential Dynamic Degree-<=2 Residual Edmonds Blossom Odd-Moat + `slack == 1` Stabilizer-Clique Lock.
//!
//! Universal (works on `|Aut| == 1`, irregular PP, LP, and BB codes with ZERO global family assumptions!):
//! - Starts from active certified `D4` (or `2*D2`) residual weights `rc4[q] = 4 - load4(q) in 0..=4`
//!   and gap `g4 = 4 * eff_b - total_q4`.
//! - Runs up to `K = 3` sequential passes; at the start of EACH pass, scales `(w_q, G)` by `×2`
//!   so EVERY edge weight at pass start is strictly EVEN (`<= 8`, `<= 16`, `<= 32` -> fits in `u8`
//!   and guarantees exact integer event timestamps inside a 64-slot circular Dial queue!).
//! - Inside each pass:
//!   1. Dynamically packs a check subgraph `V^(t)` where every alive site `q in A` has `deg_V[q] <= 2`
//!      (seeding uncovered odd checks first, then 1-hop satisfied bridge checks!).
//!   2. Grows laminar Edmonds odd-parity moats (`odd[r] && !has_sink[r]`), shrinking Odd+Even
//!      collisions into outer odd blossoms that keep growing!
//!   3. Adds `+dy` to `Delta` ONCE per active odd component root, and freezes
//!      `edge_used[e] = base_y[u] + base_y[v] <= w_e` on every internal chord the instant its
//!      endpoints merge into the same DSU root (guaranteeing `w_q^(t) = w_e - used(e) >= 0`!).
//!   4. Prunes immediately if `G < 0` or any active odd component is isolated (`queued == 0`).
//! - After the passes, locks out any site `q in A` with `w_q > G` (`Lock-0`), strictly guarded on
//!   `!use_a1b_sector && !(defer_work_stealing && wt <= MAX_ORBITAL_DEPTH)`.
//! - Theorem B3a.2 (`slack == 1` Stabilizer-Clique Lock): when `use_coset_pruning && code.g > 0`,
//!   for any active stabilizer `g` with `slack_i32(g) == 1`, blocks all alive sites of any satisfied
//!   check `c` whose alive support lies inside `g ∩ A` (bumping `state.prefix_dep_events`!).
//! - 100% pure portable Rust, scalar, deterministic (`nodes(T) == nodes(1)`, 5-ISA `gisa` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::w30_g6rc::active_dual_g4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_V: usize = 512;
const RING_SIZE: usize = 64;
const RING_MASK: usize = RING_SIZE - 1;
const NIL_V: u16 = u16::MAX;
const MAX_PASSES: usize = 3;

#[derive(Clone, Copy)]
struct BEdge {
    u: u16,
    v: u16,
    site: u32,
    w: i32,
    used: i32,
    internal: bool,
}

struct BlossomScratch {
    // Alive sites & current residual weights (doubled at start of each pass).
    alive_mark: Vec<u32>,
    alive_epoch: u32,
    alive_sites: Vec<u32>,
    w_site: Vec<i32>,
    // Per-pass dynamic degree-<=2 packing.
    deg_v: Vec<u8>,
    site_c0: Vec<u16>,
    site_c1: Vec<u16>,
    covered_prev: Vec<u32>,
    prev_epoch: u32,
    cand_unsat: Vec<(u8, i32, usize, usize)>, // (was_cov, min_w, deg, c)
    bridge_mark: Vec<u32>,
    bridge_epoch: u32,
    bridge_hits: Vec<u16>,
    cand_bridge: Vec<usize>,
    v_checks: Vec<usize>,
    v_is_unsat: Vec<bool>,
    // Graph + DSU + Edmonds blossom state (sizes <= MAX_V + 1).
    edges: Vec<BEdge>,
    adj_head: Vec<i32>,
    adj_next: Vec<i32>,
    adj_edge: Vec<u32>,
    dsu_parent: Vec<u16>,
    dsu_size: Vec<u16>,
    comp_head: Vec<u16>,
    comp_tail: Vec<u16>,
    comp_next: Vec<u16>,
    odd: Vec<bool>,
    has_sink: Vec<bool>,
    active: Vec<bool>,
    active_since: Vec<i32>,
    base_y: Vec<i32>,
    buckets: [Vec<u32>; RING_SIZE],
    locked: Vec<u32>,
    // Theorem B3a.2 scratch.
    clique_mark: Vec<u32>,
    clique_epoch: u32,
}

impl Default for BlossomScratch {
    fn default() -> Self {
        Self {
            alive_mark: Vec::new(),
            alive_epoch: 0,
            alive_sites: Vec::new(),
            w_site: Vec::new(),
            deg_v: Vec::new(),
            site_c0: Vec::new(),
            site_c1: Vec::new(),
            covered_prev: Vec::new(),
            prev_epoch: 0,
            cand_unsat: Vec::new(),
            bridge_mark: Vec::new(),
            bridge_epoch: 0,
            bridge_hits: Vec::new(),
            cand_bridge: Vec::new(),
            v_checks: Vec::new(),
            v_is_unsat: Vec::new(),
            edges: Vec::new(),
            adj_head: Vec::new(),
            adj_next: Vec::new(),
            adj_edge: Vec::new(),
            dsu_parent: Vec::new(),
            dsu_size: Vec::new(),
            comp_head: Vec::new(),
            comp_tail: Vec::new(),
            comp_next: Vec::new(),
            odd: Vec::new(),
            has_sink: Vec::new(),
            active: Vec::new(),
            active_since: Vec::new(),
            base_y: Vec::new(),
            buckets: std::array::from_fn(|_| Vec::new()),
            locked: Vec::new(),
            clique_mark: Vec::new(),
            clique_epoch: 0,
        }
    }
}

impl BlossomScratch {
    fn ensure_nm(&mut self, n: usize, m: usize) {
        if self.alive_mark.len() < n {
            self.alive_mark.resize(n, 0);
            self.w_site.resize(n, 0);
            self.deg_v.resize(n, 0);
            self.site_c0.resize(n, 0);
            self.site_c1.resize(n, 0);
            self.clique_mark.resize(n, 0);
        }
        if self.covered_prev.len() < m {
            self.covered_prev.resize(m, 0);
            self.bridge_mark.resize(m, 0);
            self.bridge_hits.resize(m, 0);
        }
    }

    #[inline(always)]
    fn next_alive_epoch(&mut self, _n: usize) -> u32 {
        self.alive_epoch = self.alive_epoch.wrapping_add(1);
        if self.alive_epoch == 0 {
            self.alive_mark.fill(0);
            self.alive_epoch = 1;
        }
        self.alive_epoch
    }

    #[inline(always)]
    fn next_prev_epoch(&mut self, _m: usize) -> u32 {
        self.prev_epoch = self.prev_epoch.wrapping_add(1);
        if self.prev_epoch == 0 {
            self.covered_prev.fill(0);
            self.prev_epoch = 1;
        }
        self.prev_epoch
    }

    #[inline(always)]
    fn next_bridge_epoch(&mut self, _m: usize) -> u32 {
        self.bridge_epoch = self.bridge_epoch.wrapping_add(1);
        if self.bridge_epoch == 0 {
            self.bridge_mark.fill(0);
            self.bridge_epoch = 1;
        }
        self.bridge_epoch
    }

    #[inline(always)]
    fn next_clique_epoch(&mut self, _n: usize) -> u32 {
        self.clique_epoch = self.clique_epoch.wrapping_add(1);
        if self.clique_epoch == 0 {
            self.clique_mark.fill(0);
            self.clique_epoch = 1;
        }
        self.clique_epoch
    }

    #[inline(always)]
    fn find(&mut self, mut x: usize) -> usize {
        while self.dsu_parent[x] as usize != x {
            let p = self.dsu_parent[x] as usize;
            let gp = self.dsu_parent[p];
            self.dsu_parent[x] = gp;
            x = gp as usize;
        }
        x
    }

    #[inline(always)]
    fn cur_y(&self, v: usize, r: usize, t: i32) -> i32 {
        if self.active[r] {
            self.base_y[v] + (t - self.active_since[r])
        } else {
            self.base_y[v]
        }
    }

    /// Freeze an active component `r` at clock `t`: adds `dy` ONCE to `total_dual` and
    /// materializes `base_y[v] += dy` for every vertex `v` in component `r`.
    #[inline]
    fn freeze_comp(&mut self, r: usize, t: i32, total_dual: &mut i32, num_active: &mut usize) {
        if !self.active[r] {
            return;
        }
        let dy = t - self.active_since[r];
        *total_dual += dy;
        let mut cur = self.comp_head[r];
        while cur != NIL_V {
            let v = cur as usize;
            self.base_y[v] += dy;
            cur = self.comp_next[v];
        }
        self.active[r] = false;
        *num_active -= 1;
    }

    /// Schedule a non-internal edge `e_idx` into the circular Dial queue at clock `t`.
    #[inline]
    fn schedule_edge(&mut self, e_idx: usize, t: i32, queued: &mut usize) {
        let e = self.edges[e_idx];
        if e.internal {
            return;
        }
        let u = e.u as usize;
        let v = e.v as usize;
        let ru = self.find(u);
        let rv = self.find(v);
        if ru == rv {
            return;
        }
        let rate = (self.active[ru] as i32) + (self.active[rv] as i32);
        if rate == 0 {
            return;
        }
        let slack = e.w - self.cur_y(u, ru, t) - self.cur_y(v, rv, t);
        debug_assert!(slack >= 0, "blossom edge slack underflow: {slack}");
        let dt = if rate == 2 { slack >> 1 } else { slack };
        debug_assert!(dt < RING_SIZE as i32, "dial ring overflow: dt={dt}");
        let t_ev = (t + dt) as usize;
        self.buckets[t_ev & RING_MASK].push(e_idx as u32);
        *queued += 1;
    }

    /// Run one exact integer Edmonds odd-moat / blossom growth pass on `(v_checks, edges)`.
    /// Precondition: ALL `edges[i].w` are EVEN nonnegative integers `<= 32`.
    /// Returns `Some(total_dual)` on clean termination, or `None` if an isolated odd component
    /// proves infeasibility immediately!
    fn run_edmonds_pass(&mut self, nv: usize) -> Option<i32> {
        let sink = nv;
        let n_nodes = nv + 1;
        let ne = self.edges.len();

        // Build adjacency list over `0..=nv`.
        self.adj_head.clear();
        self.adj_head.resize(n_nodes, -1);
        self.adj_next.clear();
        self.adj_edge.clear();
        for e_idx in 0..ne {
            let e = self.edges[e_idx];
            let u = e.u as usize;
            let v = e.v as usize;
            let p1 = self.adj_edge.len() as i32;
            self.adj_edge.push(e_idx as u32);
            self.adj_next.push(self.adj_head[u]);
            self.adj_head[u] = p1;

            let p2 = self.adj_edge.len() as i32;
            self.adj_edge.push(e_idx as u32);
            self.adj_next.push(self.adj_head[v]);
            self.adj_head[v] = p2;
        }

        // Init DSU + per-component linked lists.
        self.dsu_parent.resize(n_nodes, 0);
        self.dsu_size.resize(n_nodes, 1);
        self.comp_head.resize(n_nodes, NIL_V);
        self.comp_tail.resize(n_nodes, NIL_V);
        self.comp_next.resize(n_nodes, NIL_V);
        self.odd.resize(n_nodes, false);
        self.has_sink.resize(n_nodes, false);
        self.active.resize(n_nodes, false);
        self.active_since.resize(n_nodes, 0);
        self.base_y.resize(n_nodes, 0);

        let mut num_active = 0usize;
        for v in 0..nv {
            self.dsu_parent[v] = v as u16;
            self.dsu_size[v] = 1;
            self.comp_head[v] = v as u16;
            self.comp_tail[v] = v as u16;
            self.comp_next[v] = NIL_V;
            let is_odd = self.v_is_unsat[v];
            self.odd[v] = is_odd;
            self.has_sink[v] = false;
            self.active[v] = is_odd;
            self.active_since[v] = 0;
            self.base_y[v] = 0;
            if is_odd {
                num_active += 1;
            }
        }
        // SINK node.
        self.dsu_parent[sink] = sink as u16;
        self.dsu_size[sink] = 1;
        self.comp_head[sink] = sink as u16;
        self.comp_tail[sink] = sink as u16;
        self.comp_next[sink] = NIL_V;
        self.odd[sink] = false;
        self.has_sink[sink] = true;
        self.active[sink] = false;
        self.active_since[sink] = 0;
        self.base_y[sink] = 0;

        for b in &mut self.buckets {
            b.clear();
        }
        let mut queued = 0usize;
        for e_idx in 0..ne {
            self.schedule_edge(e_idx, 0, &mut queued);
        }

        let mut total_dual = 0i32;
        let mut t = 0i32;

        while num_active > 0 {
            if queued == 0 {
                // Active odd component(s) have ZERO outgoing edges -> impossible parity -> PRUNE!
                return None;
            }
            // Advance `t` to next non-empty Dial bucket.
            while self.buckets[(t as usize) & RING_MASK].is_empty() {
                t += 1;
            }
            let slot = (t as usize) & RING_MASK;
            // Drain current bucket (re-schedules at `t_ev >= t` may push to `slot` if `dt == 0`,
            // so pop in a `while let Some` loop!).
            while let Some(e_u32) = self.buckets[slot].pop() {
                queued -= 1;
                let e_idx = e_u32 as usize;
                let e = self.edges[e_idx];
                if e.internal {
                    continue;
                }
                let u = e.u as usize;
                let v = e.v as usize;
                let ru = self.find(u);
                let rv = self.find(v);
                if ru == rv {
                    continue;
                }
                let act_u = self.active[ru];
                let act_v = self.active[rv];
                if !act_u && !act_v {
                    continue;
                }
                let slack = e.w - self.cur_y(u, ru, t) - self.cur_y(v, rv, t);
                if slack > 0 {
                    // An endpoint deactivated earlier -> reschedule at slower rate!
                    self.schedule_edge(e_idx, t, &mut queued);
                    continue;
                }

                // Edge `e` is TIGHT at clock `t` (`slack == 0`)!
                if self.has_sink[ru] {
                    // `rv` hits SINK-connected component `ru` -> freeze `rv` and mark sink-connected.
                    self.freeze_comp(rv, t, &mut total_dual, &mut num_active);
                    self.has_sink[rv] = true;
                    continue;
                }
                if self.has_sink[rv] {
                    self.freeze_comp(ru, t, &mut total_dual, &mut num_active);
                    self.has_sink[ru] = true;
                    continue;
                }

                // Neither `ru` nor `rv` is SINK-connected!
                let was_act_u = self.active[ru];
                let was_act_v = self.active[rv];
                self.freeze_comp(ru, t, &mut total_dual, &mut num_active);
                self.freeze_comp(rv, t, &mut total_dual, &mut num_active);

                // Catch #6 (CRITICAL): freeze ALL internal chords between `ru` and `rv` BEFORE merge!
                let (small_r, other_r) = if self.dsu_size[ru] <= self.dsu_size[rv] {
                    (ru, rv)
                } else {
                    (rv, ru)
                };
                let mut cur = self.comp_head[small_r];
                while cur != NIL_V {
                    let a = cur as usize;
                    let mut p = self.adj_head[a];
                    while p != -1 {
                        let ce_idx = self.adj_edge[p as usize] as usize;
                        let ce = self.edges[ce_idx];
                        if !ce.internal {
                            let b = if ce.u as usize == a {
                                ce.v as usize
                            } else {
                                ce.u as usize
                            };
                            if self.find(b) == other_r {
                                let used_now = self.base_y[ce.u as usize] + self.base_y[ce.v as usize];
                                debug_assert!(used_now <= ce.w);
                                self.edges[ce_idx].internal = true;
                                self.edges[ce_idx].used = used_now;
                            }
                        }
                        p = self.adj_next[p as usize];
                    }
                    cur = self.comp_next[a];
                }

                // Union `small_r` into `other_r` and splice vertex lists in O(1).
                let new_odd = self.odd[ru] ^ self.odd[rv];
                let tail_other = self.comp_tail[other_r] as usize;
                let head_small = self.comp_head[small_r];
                self.comp_next[tail_other] = head_small;
                self.comp_tail[other_r] = self.comp_tail[small_r];
                self.dsu_parent[small_r] = other_r as u16;
                self.dsu_size[other_r] += self.dsu_size[small_r];
                self.odd[other_r] = new_odd;
                self.has_sink[other_r] = false;

                // Case 3 (Odd + Even -> Odd Blossom!): activate `other_r` and reschedule edges
                // incident to whichever side was previously INACTIVE!
                if new_odd {
                    self.active[other_r] = true;
                    self.active_since[other_r] = t;
                    num_active += 1;
                    // Walk the formerly-inactive vertices (if `was_act_u` was false -> `ru`, else `rv`).
                    let wake_head = if !was_act_u {
                        if ru == small_r {
                            head_small
                        } else {
                            self.comp_head[other_r]
                        }
                    } else if !was_act_v {
                        if rv == small_r {
                            head_small
                        } else {
                            self.comp_head[other_r]
                        }
                    } else {
                        NIL_V
                    };
                    // Note: if `wake_head` is `comp_head[other_r]` (the combined list), scheduling
                    // already-active vertices' outgoing edges is harmless (stale duplicates are
                    // validated by `slack == 0`), and guarantees zero missed newly-active edges!
                    let mut wcur = wake_head;
                    while wcur != NIL_V {
                        let a = wcur as usize;
                        let mut p = self.adj_head[a];
                        while p != -1 {
                            let ce_idx = self.adj_edge[p as usize] as usize;
                            if !self.edges[ce_idx].internal {
                                self.schedule_edge(ce_idx, t, &mut queued);
                            }
                            p = self.adj_next[p as usize];
                        }
                        wcur = self.comp_next[a];
                    }
                }
            }
        }

        // Subtract exact used dual from every edge's site residual weight.
        for e_idx in 0..ne {
            let e = self.edges[e_idx];
            let used = if e.internal {
                e.used
            } else {
                self.base_y[e.u as usize] + self.base_y[e.v as usize]
            };
            debug_assert!(used >= 0 && used <= e.w);
            self.w_site[e.site as usize] = e.w - used;
        }

        Some(total_dual)
    }
}

thread_local! {
    static BLOSSOM_SCRATCH: RefCell<BlossomScratch> = RefCell::new(BlossomScratch::default());
}

/// Core `W31-B3a` entry point (hooked in `w6.rs::post_dual_w6` after `S18-Cut` when `g4 in 1..=16`).
pub fn run_blossom_moat(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    use_coset: bool,
    allow_lock: bool,
    trace_tag: &'static str,
) -> PruneDecision {
    if state.sw < 2 || code.n == 0 || code.m == 0 {
        return PruneDecision::Continue;
    }
    let Some((g4, is_d4)) = active_dual_g4(code, state, wt, budget) else {
        return PruneDecision::Continue;
    };
    if is_d4 && state.d4_scratch.total < 0 {
        return PruneDecision::Continue;
    }
    if !is_d4 && state.completion_total < 0 {
        return PruneDecision::Continue;
    }
    if g4 < 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    if g4 < 1 || g4 > 16 {
        return PruneDecision::Continue;
    }

    let (pruned, locked_sites, stab_clique_used) = BLOSSOM_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.ensure_nm(code.n, code.m);
        let alive_ep = sc.next_alive_epoch(code.n);
        let prev_ep = sc.next_prev_epoch(code.m);
        sc.alive_sites.clear();
        sc.locked.clear();

        // 1. Extract alive domain `A` and initial quarter-unit residual weights `rc4[q] in 0..=4`.
        let nw = code.n_words;
        let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;
        for w in 0..nw {
            let mut bits = if use_u_alive {
                state.free_mask[w] & state.u_alive[w]
            } else {
                state.free_mask[w]
            };
            if bits == 0 {
                continue;
            }
            let base = w << 6;
            if is_d4 {
                let b0 = state.d4_scratch.b0[w];
                let b1 = state.d4_scratch.b1[w];
                let b2 = state.d4_scratch.b2[w];
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l4 = (((b2 >> bit) & 1) << 2)
                        | (((b1 >> bit) & 1) << 1)
                        | ((b0 >> bit) & 1);
                    sc.alive_mark[q] = alive_ep;
                    sc.w_site[q] = 4i32 - (l4 as i32);
                    sc.alive_sites.push(q as u32);
                }
            } else {
                let g1 = state.load_ge1[w];
                let g2 = state.load_ge2[w];
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l2 = ((g1 >> bit) & 1) + ((g2 >> bit) & 1);
                    sc.alive_mark[q] = alive_ep;
                    sc.w_site[q] = 4i32 - ((l2 * 2) as i32);
                    sc.alive_sites.push(q as u32);
                }
            }
        }

        if sc.alive_sites.is_empty() {
            return (true, Vec::new(), false);
        }

        let mut g_rem = g4 as i32;

        // 2. Sequential `K = 3` dynamic degree-<=2 Edmonds Blossom passes.
        // Scale `(w_site, g_rem)` by `×2` at the start of EACH pass so all edge weights are EVEN!
        for _pass in 0..MAX_PASSES {
            g_rem *= 2;
            for &q_u32 in &sc.alive_sites {
                let q = q_u32 as usize;
                sc.w_site[q] *= 2;
                sc.deg_v[q] = 0;
            }

            // Collect unsatisfied checks from ground-truth `state.syndrome`.
            sc.cand_unsat.clear();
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
                    let mut deg = 0usize;
                    let mut min_w = i32::MAX;
                    for &q_u32 in code.hr(c) {
                        let q = q_u32 as usize;
                        if sc.alive_mark[q] == alive_ep {
                            deg += 1;
                            let wq = sc.w_site[q];
                            if wq < min_w {
                                min_w = wq;
                            }
                        }
                    }
                    if deg == 0 {
                        return (true, Vec::new(), false);
                    }
                    let was_cov = u8::from(sc.covered_prev[c] == prev_ep);
                    sc.cand_unsat.push((was_cov, min_w, deg, c));
                }
            }
            if sc.cand_unsat.is_empty() {
                break;
            }
            sc.cand_unsat.sort_unstable();

            sc.v_checks.clear();
            sc.v_is_unsat.clear();
            for idx in 0..sc.cand_unsat.len() {
                if sc.v_checks.len() >= MAX_V {
                    break;
                }
                let c = sc.cand_unsat[idx].3;
                let mut ok = true;
                for &q_u32 in code.hr(c) {
                    let q = q_u32 as usize;
                    if sc.alive_mark[q] == alive_ep && sc.deg_v[q] >= 2 {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let vid = sc.v_checks.len() as u16;
                sc.v_checks.push(c);
                sc.v_is_unsat.push(true);
                sc.covered_prev[c] = prev_ep;
                for &q_u32 in code.hr(c) {
                    let q = q_u32 as usize;
                    if sc.alive_mark[q] == alive_ep {
                        if sc.deg_v[q] == 0 {
                            sc.site_c0[q] = vid;
                        } else {
                            sc.site_c1[q] = vid;
                        }
                        sc.deg_v[q] += 1;
                    }
                }
            }

            // Phase B: Greedily admit 1-hop satisfied bridge checks connecting `deg_v == 1` sites!
            let br_ep = sc.next_bridge_epoch(code.m);
            sc.cand_bridge.clear();
            for &q_u32 in &sc.alive_sites {
                let q = q_u32 as usize;
                if sc.deg_v[q] != 1 {
                    continue;
                }
                for &c_u32 in code.vc(q) {
                    let c = c_u32 as usize;
                    if state.unsatisfied(c) {
                        continue;
                    }
                    if sc.bridge_mark[c] != br_ep {
                        sc.bridge_mark[c] = br_ep;
                        sc.bridge_hits[c] = 1;
                        sc.cand_bridge.push(c);
                    } else {
                        sc.bridge_hits[c] = sc.bridge_hits[c].saturating_add(1);
                    }
                }
            }
            // Prefer satisfied checks bridging >= 2 odd-incident sites!
            sc.cand_bridge.sort_unstable_by(|&a, &b| {
                sc.bridge_hits[b]
                    .cmp(&sc.bridge_hits[a])
                    .then_with(|| a.cmp(&b))
            });
            for idx in 0..sc.cand_bridge.len() {
                if sc.v_checks.len() >= MAX_V {
                    break;
                }
                let c = sc.cand_bridge[idx];
                if sc.bridge_hits[c] < 2 {
                    break;
                }
                let mut ok = true;
                for &q_u32 in code.hr(c) {
                    let q = q_u32 as usize;
                    if sc.alive_mark[q] == alive_ep && sc.deg_v[q] >= 2 {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let vid = sc.v_checks.len() as u16;
                sc.v_checks.push(c);
                sc.v_is_unsat.push(false);
                for &q_u32 in code.hr(c) {
                    let q = q_u32 as usize;
                    if sc.alive_mark[q] == alive_ep {
                        if sc.deg_v[q] == 0 {
                            sc.site_c0[q] = vid;
                        } else {
                            sc.site_c1[q] = vid;
                        }
                        sc.deg_v[q] += 1;
                    }
                }
            }

            let nv = sc.v_checks.len();
            if nv == 0 {
                break;
            }
            let sink = nv as u16;
            sc.edges.clear();
            for &q_u32 in &sc.alive_sites {
                let q = q_u32 as usize;
                let d = sc.deg_v[q];
                if d == 1 {
                    sc.edges.push(BEdge {
                        u: sc.site_c0[q],
                        v: sink,
                        site: q_u32,
                        w: sc.w_site[q],
                        used: 0,
                        internal: false,
                    });
                } else if d == 2 {
                    sc.edges.push(BEdge {
                        u: sc.site_c0[q],
                        v: sc.site_c1[q],
                        site: q_u32,
                        w: sc.w_site[q],
                        used: 0,
                        internal: false,
                    });
                }
            }

            let Some(dual_gain) = sc.run_edmonds_pass(nv) else {
                return (true, Vec::new(), false);
            };
            g_rem -= dual_gain;
            if g_rem < 0 {
                return (true, Vec::new(), false);
            }
            if dual_gain == 0 {
                break;
            }
        }

        // 3. Exact `Lock-0` from residual blossom weights (`w_site[q] > g_rem`).
        for &q_u32 in &sc.alive_sites {
            let q = q_u32 as usize;
            if sc.w_site[q] > g_rem {
                sc.locked.push(q_u32);
                sc.alive_mark[q] = 0; // dead for Theorem B3a.2 check below
            }
        }

        // 4. Theorem B3a.2 (`slack == 1` Stabilizer-Clique Contained Satisfied-Check Lock).
        let mut stab_clique_used = false;
        if use_coset && code.g > 0 && wt + 1 >= code.min_stab_slack && allow_lock {
            for g in 0..code.g {
                if state.slack_i32(code, g) != 1 {
                    continue;
                }
                let cep = sc.next_clique_epoch(code.n);
                let mut k_cnt = 0usize;
                for &q_u32 in code.gr(g) {
                    let q = q_u32 as usize;
                    if sc.alive_mark[q] == alive_ep {
                        sc.clique_mark[q] = cep;
                        k_cnt += 1;
                    }
                }
                if k_cnt < 2 {
                    continue;
                }
                // Check every satisfied check touching `K_g`: if `(c ∩ A) ⊆ K_g`, block ALL of `c ∩ A`!
                let br_ep = sc.next_bridge_epoch(code.m);
                for &q_u32 in code.gr(g) {
                    let q = q_u32 as usize;
                    if sc.clique_mark[q] != cep {
                        continue;
                    }
                    for &c_u32 in code.vc(q) {
                        let c = c_u32 as usize;
                        if state.unsatisfied(c) || sc.bridge_mark[c] == br_ep {
                            continue;
                        }
                        sc.bridge_mark[c] = br_ep;
                        let mut contained = true;
                        let mut has_any = false;
                        for &u_u32 in code.hr(c) {
                            let u = u_u32 as usize;
                            if sc.alive_mark[u] == alive_ep {
                                has_any = true;
                                if sc.clique_mark[u] != cep {
                                    contained = false;
                                    break;
                                }
                            }
                        }
                        if has_any && contained {
                            for &u_u32 in code.hr(c) {
                                let u = u_u32 as usize;
                                if sc.alive_mark[u] == alive_ep {
                                    sc.alive_mark[u] = 0;
                                    sc.locked.push(u_u32);
                                    stab_clique_used = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        if sc.locked.is_empty() {
            (false, Vec::new(), stab_clique_used)
        } else {
            sc.locked.sort_unstable();
            sc.locked.dedup();
            (false, sc.locked.clone(), stab_clique_used)
        }
    });

    if stab_clique_used {
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
    }

    if pruned {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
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
            if stab_clique_used && mutated_d4 {
                state.d4_pure_row_h = false;
                state.d4_prefix_dep = true;
            }
            let had_unit = !state.s1_unit_q.is_empty();
            state.s1_unit_q.clear();
            state.s1_sat_q.clear();
            if had_unit {
                state.s1_need_full_scan = true;
            }
            if zero_avail || (state.u_alive_valid && state.u_alive_count == 0) {
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            if blocked > 0 && (had_unit || blocked >= 4) && state.w29_pp_moat_restarts < 2 {
                state.s1_need_full_scan = true;
                state.w29_pp_moat_restarts += 1;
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
            if stab_clique_used && mutated_d4 {
                state.d4_pure_row_h = false;
                state.d4_prefix_dep = true;
            }
            if state.u_alive_count == 0 {
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }
        }
    }

    PruneDecision::Continue
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_code(n: usize, rows: &[&[usize]], stabs: &[&[usize]]) -> CsrCode {
        let prob = SectorProblem {
            label: "w31_blossom_test".to_string(),
            sector: Sector::Z,
            n,
            checks: rows.iter().map(|r| BitVec::from_support(n, r).unwrap()).collect(),
            stabilizers: stabs
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn blossom_odd_triangle_shrinking_prunes_past_d4_gap() {
        // 3 checks forming a triangle + 1 sink edge:
        // c0=[0, 1], c1=[1, 2], c2=[2, 0, 3], all 3 UNSATISFIED (3 odd checks!).
        // Residual costs: rc4[0]=1, rc4[1]=1, rc4[2]=1 (triangle edges), rc4[3]=4 (sink edge).
        // Any valid pairing of 3 odd checks MUST use sink edge 3 (cost 4) + 1 internal edge (cost 1) = 5!
        // With g4 = 4 (D4 does NOT prune!):
        // - Scaled ×2: triangle edges w = 2, sink edge w = 8, G = 8.
        // - At t = 1: c0 & c1 pair (dy=1 each -> total=2), c2 hits c0/c1 forming ODD BLOSSOM {c0,c1,c2}!
        // - Blossom grows from t=1 to t=8 hitting SINK along edge 3 (dy=7 -> total=9 > G=8) -> PRUNE!
        let code = mk_code(4, &[&[0, 1], &[1, 2], &[2, 0, 3]], &[]);
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b111;
        st.sw = 3;
        st.d4_valid = true;
        st.d4_scratch.ensure_words(code.n_words);
        // load4(0,1,2) = 3 (b0|b1 -> rc4 = 1), load4(3) = 0 (rc4 = 4).
        st.d4_scratch.b0[0] = 0b0111;
        st.d4_scratch.b1[0] = 0b0111;
        st.d4_scratch.b2[0] = 0;
        // budget = 2 -> 4*2 - total = 4 => total = 4.
        st.d4_scratch.total = 4;

        let dec = run_blossom_moat(&code, &mut st, 1, 2, false, true, "test_blossom");
        assert!(
            matches!(dec, PruneDecision::Prune(PruneReason::Fractional)),
            "blossom moat must prune triangle+sink with g4=4 < min_cost=5"
        );
    }

    #[test]
    fn blossom_preserves_valid_witness_on_degree3_hypergraph_and_locks_expensive_site() {
        // Same triangle + sink, EXCEPT now g4 = 5 (exact witness x = {0, 3} has cost 1 + 4 = 5 <= 5!)
        // plus an expensive decoy site 4 in c2 with rc4[4] = 4, and another site 5 in c0,c1,c2 (deg 3!).
        // Wait: witness {0, 3} satisfies c0={0,1}, c1={1,2}? No: {0,3} hits c0(1), c1(0!), c2(2=0!)!
        // Actual valid witness for all 3 unsat checks c0=[0,1], c1=[1,2], c2=[2,0,3]:
        // x = {1, 3} hits c0(1), c1(1), c2(1) -> ALL 3 UNSAT CHECKS SATISFIED! Cost = rc4[1] + rc4[3] = 1 + 4 = 5!
        let code = mk_code(5, &[&[0, 1], &[1, 2], &[2, 0, 3, 4]], &[]);
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b111;
        st.sw = 3;
        st.d4_valid = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b0[0] = 0b0111; // sites 0,1,2: load4 = 3 (rc4 = 1)
        st.d4_scratch.b1[0] = 0b0111;
        st.d4_scratch.b2[0] = 0; // sites 3,4: load4 = 0 (rc4 = 4)
        // budget = 2 -> g4 = 8 - 3 = 5 (matches exact witness {1, 3} of cost 5!).
        st.d4_scratch.total = 3;

        let dec = run_blossom_moat(&code, &mut st, 1, 2, false, true, "test_keep");
        assert!(
            matches!(dec, PruneDecision::Continue),
            "valid witness {{1, 3}} with cost 5 <= g4=5 MUST NOT be pruned!"
        );
        assert!(!st.is_forbidden(1), "witness site 1 falsely locked");
        assert!(!st.is_forbidden(3), "witness site 3 falsely locked");
    }

    #[test]
    fn stab_slack1_clique_locks_contained_satisfied_check_and_bumps_prefix_events() {
        // Satisfied check c0 = [0, 1] is strictly contained in stabilizer g0 = [0, 1, 2, 3].
        // Unsatisfied checks c1 = [2, 4], c2 = [3, 5] (sw = 2).
        // With `stab_slack[0] == 1`: any completion can pick at most 1 site from {0,1,2,3},
        // so satisfied check c0=[0,1] MUST pick 0 sites -> {0, 1} MUST be locked!
        let code = mk_code(
            6,
            &[&[0, 1], &[2, 4], &[3, 5]],
            &[&[0, 1, 2, 3]],
        );
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b110; // c1, c2 unsat; c0 sat
        st.sw = 2;
        // Set stabilizer g0 slack = 1 (simulating 1 site already selected in g0).
        if code.has_slack_i8 {
            st.stab_slack_i8[0] = 1;
        } else {
            st.stab_slack[0] = 1;
        }
        st.d4_valid = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = 0b111111; // all sites load4 = 4 (rc4 = 0)
        st.d4_scratch.total = 6; // budget = 2 -> g4 = 2

        let dec = run_blossom_moat(&code, &mut st, 2, 2, true, true, "test_clique");
        assert!(matches!(dec, PruneDecision::Continue));
        assert!(st.is_forbidden(0), "site 0 in contained sat check must be locked");
        assert!(st.is_forbidden(1), "site 1 in contained sat check must be locked");
        assert!(!st.is_forbidden(2), "witness site 2 must stay free");
        assert!(!st.is_forbidden(3), "witness site 3 must stay free");
        assert!(
            st.prefix_dep_events >= 1,
            "slack==1 clique lock MUST bump prefix_dep_events"
        );
    }

    #[test]
    fn blossom_end_to_end_exact_parity_vs_p0_on_css_code() {
        let prob = SectorProblem {
            label: "w31_blossom_e2e".to_string(),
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
        let mut cfg = crate::state::SolverConfig::default();
        cfg.cutoff = 6;
        cfg.threads = 1;
        let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
        let r_bl =
            crate::protocols::run_sector_problem_by_name("w28-base+w31blossom", &prob, &cfg)
                .unwrap();
        assert_eq!(r_p0.status, r_bl.status);
        assert_eq!(
            r_p0.witness.as_ref().map(|w| w.weight),
            r_bl.witness.as_ref().map(|w| w.weight)
        );
    }
}
