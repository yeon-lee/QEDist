//! Wave 34 Pillar `W34-B2` (`--w34-pre-s18` / `+w34pres18`, with independent ablation toggles
//! `--w34-anc-d4` / `+w34ancd4` and `--w34-cut-replay` / `+w34cutreplay`):
//! Two `~25 ns` Strictly Read-Only, Zero-Poisoning Pre-`D2` / Pre-`S18` Pruners!
//!
//! Strictly implements `docs/proposals/code/w34/w34_turnkey_spec.md §2 (W34-B2)` + `#90` guard #3:
//! - **ZERO mutation of `state.d4_scratch`:** avoids `+w31d4inh`'s `0.537x` node blowup completely!
//!   On a miss, `D2`, `S12-D4`, and `S18-Cut` run completely pristine.
//! - **Stage 1 (`+w34ancd4`, post-`S1a` / pre-`D2`):**
//!   - Maintains a DFS-synchronized stack of ancestor `D4` snapshots (probing the last `K = 4`
//!     strict ancestors, `~6 KB` L1-hot).
//!   - At child (`free_child ⊆ free_a` AND `Delta_S ⊆ free_a`):
//!     `need_a = total_a - sum_{q in Delta_S} load4_a[q]`.
//!     If `Top_{B_eff}(load4_a|_{free_child}) < need_a` -> **EXACT PRUNE (`~25 ns`)**, skipping
//!     `D2`, `S12-D4`, and `S18-Cut` entirely!
//!   - If `g4_a = 4 * B_eff - need_a in 0..=3` and `allow_lock`, instantly blocks every site
//!     `q in free_child` with `4 - load4_a[q] > g4_a` (`RC-0` bitmask lock!).
//!   - Bumps `state.prefix_dep_events` whenever `anc.prefix_dep == true`.
//! - **Stage 2 (`+w34cutreplay`, post-`D4` / pre-`run_s18_cut`):**
//!   - At surviving parent `P`, greedily packs `m <= 16` verified parent-odd `row(H_X)` cuts
//!     (`H_{c1} ^ H_{c2}` cancelling `B_2` saturated sites!) that are **pairwise disjoint on
//!     `free_P`** into a single union bitmask `U: [u64; NW]`.
//!   - At child `C` (`free_C ⊆ free_P` and `Delta_S ⊆ free_P`):
//!     At least `m_rem = m.saturating_sub(|Delta_S ∩ U|)` cuts remain odd and pairwise disjoint
//!     on `free_C`. In ONE bitwise scan over `0..nw`, finds the highest `t in 0..=4` such that
//!     `(U & free_C & below_price_t) == 0` (`t=1 -> b2`, `t=2 -> b2|(b1&b0)`, `t=3 -> b2|b1`,
//!     `t=4 -> b2|b1|b0`). If `(U & free_C) == 0 && m_rem > 0` OR `t * m_rem > 4 * B_eff - L_c`,
//!     **EXACT PRUNE (`~15 ns`)** before `run_s18_cut` ever runs!
//! - 100% pure portable safe Rust (`0` `unsafe`), deterministic (`gmt`, `gshd`, `gisa` exact).

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_WORDS: usize = 48;
const MAX_SEL_PREFIX: usize = 64;
const MAX_STACK_DEPTH: usize = 64;
const PROBE_K_ANCESTORS: usize = 4;
const MAX_REPLAY_CUTS: usize = 16;

#[derive(Clone, Debug)]
struct AncD4Snap {
    frame_depth: u16,
    sel_len: u8,
    nw: u8,
    prefix_dep: bool,
    total: i64,
    sel_sites: [u32; MAX_SEL_PREFIX],
    free: [u64; MAX_WORDS],
    b0: [u64; MAX_WORDS],
    b1: [u64; MAX_WORDS],
    b2: [u64; MAX_WORDS],
}

#[derive(Clone, Debug)]
struct CutReplaySnap {
    frame_depth: u16,
    sel_len: u8,
    nw: u8,
    cut_count: u8,
    sel_sites: [u32; MAX_SEL_PREFIX],
    parent_free: [u64; MAX_WORDS],
    union_mask: [u64; MAX_WORDS],
}

/// Lazily allocated per-worker W34-B2 pre-`S18` state (`0 B` when OFF).
#[derive(Clone, Debug, Default)]
pub struct W34PreS18State {
    anc_d4: Vec<AncD4Snap>,
    cut_replay: Vec<CutReplaySnap>,
}

impl W34PreS18State {
    #[inline(always)]
    pub fn clear(&mut self) {
        self.anc_d4.clear();
        self.cut_replay.clear();
    }
}

#[inline(always)]
pub fn clear_stack(state: &mut SearchState) {
    if let Some(ref mut st) = state.w34_pres18 {
        st.clear();
    }
}

#[inline(always)]
fn prefix_matches(frame_depth: u16, sel_len: u8, sel_sites: &[u32; MAX_SEL_PREFIX], cur_depth: usize, selected: &[u32]) -> bool {
    let sl = sel_len as usize;
    (frame_depth as usize) <= cur_depth
        && sl <= selected.len()
        && sel_sites[..sl] == selected[..sl]
}

#[inline(always)]
fn is_valid_strict_ancestor(
    frame_depth: u16,
    sel_len: u8,
    sel_sites: &[u32; MAX_SEL_PREFIX],
    parent_free: &[u64; MAX_WORDS],
    nw: usize,
    cur_depth: usize,
    selected: &[u32],
    cur_free: &[u64],
) -> bool {
    let sl = sel_len as usize;
    if (frame_depth as usize) >= cur_depth
        || sl > selected.len()
        || sel_sites[..sl] != selected[..sl]
        || cur_free.len() < nw
    {
        return false;
    }
    // Verify `free_child ⊆ free_parent`!
    for w in 0..nw {
        if (cur_free[w] & !parent_free[w]) != 0 {
            return false;
        }
    }
    // Verify every newly selected site `Delta_S = selected[sl..]` belonged to `free_parent`!
    for &q_u32 in &selected[sl..] {
        let q = q_u32 as usize;
        let w = q >> 6;
        if w >= nw || ((parent_free[w] >> (q & 63)) & 1) == 0 {
            return false;
        }
    }
    true
}

#[inline(always)]
fn load4_at(b0: &[u64; MAX_WORDS], b1: &[u64; MAX_WORDS], b2: &[u64; MAX_WORDS], q: usize) -> i64 {
    let w = q >> 6;
    let bit = q & 63;
    ((((b2[w] >> bit) & 1) << 2) | (((b1[w] >> bit) & 1) << 1) | ((b0[w] >> bit) & 1)) as i64
}

/// Snapshot parent `D4` dual and/or disjoint `row(H_X)` cut-union mask after `S18`/`D4` survives.
pub fn snapshot_parent_pres18(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    enable_anc_d4: bool,
    enable_cut_replay: bool,
) {
    let nw = code.n_words;
    if nw == 0
        || nw > MAX_WORDS
        || !state.d4_valid
        || state.d4_scratch.total <= 0
        || (state.s12_exact_wt && !code.parity.even)
        || state.selected_list.len() > MAX_SEL_PREFIX
    {
        return;
    }
    let wdeg_min = state.wdeg_min_depth as usize;
    if wdeg_min == u8::MAX as usize || wt < wdeg_min {
        clear_stack(state);
        return;
    }
    let cur_depth = state.frames.len();
    let sl = state.selected_list.len();
    let mut sel_sites = [0u32; MAX_SEL_PREFIX];
    sel_sites[..sl].copy_from_slice(&state.selected_list[..sl]);

    // 1. Build AncD4Snap if enabled (`d4_pure_row_h || u_alive_valid`).
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;
    let anc_snap = if enable_anc_d4 && (state.d4_pure_row_h || use_u_alive) {
        let mut free = [0u64; MAX_WORDS];
        let mut b0 = [0u64; MAX_WORDS];
        let mut b1 = [0u64; MAX_WORDS];
        let mut b2 = [0u64; MAX_WORDS];
        for w in 0..nw {
            let fm = if use_u_alive {
                state.free_mask[w] & state.u_alive[w]
            } else {
                state.free_mask[w]
            };
            free[w] = fm;
            b0[w] = state.d4_scratch.b0[w] & fm;
            b1[w] = state.d4_scratch.b1[w] & fm;
            b2[w] = state.d4_scratch.b2[w] & fm;
        }
        Some(AncD4Snap {
            frame_depth: cur_depth as u16,
            sel_len: sl as u8,
            nw: nw as u8,
            // `#102` #1: `s18_tightker` clears `d4_pure_row_h` on S20/coset/W13-A1/A9 cuts
            // without always setting `d4_prefix_dep`; mark `prefix_dep` whenever non-pure or `u_alive`!
            prefix_dep: state.d4_prefix_dep || !state.d4_pure_row_h || use_u_alive,
            total: state.d4_scratch.total,
            sel_sites,
            free,
            b0,
            b1,
            b2,
        })
    } else {
        None
    };

    // 2. Build CutReplaySnap (`<= 16` pairwise-disjoint parent-odd pure `row(H_X)` cuts on `free_P`)!
    //    Harvests 2-check odd `row(H_X)` cuts `H_{c1} ^ H_{c2}` (c1 unsat, c2 sat) cancelling
    //    saturated `B_2` sites (pure `H_X`, ZERO prefix dependence!).
    let replay_snap = if enable_cut_replay && state.sw > 0 && state.d4_pure_row_h {
        let mut parent_free = [0u64; MAX_WORDS];
        for w in 0..nw {
            parent_free[w] = state.free_mask[w];
        }
        let mut union_mask = [0u64; MAX_WORDS];
        let mut cut_count = 0u8;
        let mut tmp_cut = [0u64; MAX_WORDS];

        // Scan up to 24 unsatisfied checks; for each `c1`, try pairing with a satisfied check `c2`
        // sharing a `B_2` site so `u = (H_{c1} ^ H_{c2}) & free_P` cancels saturated sites and is
        // disjoint from `union_mask`!
        let mut u_scanned = 0usize;
        'u_loop: for wi in 0..code.m_words {
            let mut sb = state.syndrome[wi];
            let base = wi << 6;
            while sb != 0 {
                let bit = sb.trailing_zeros() as usize;
                sb &= sb - 1;
                let c1 = base + bit;
                if c1 >= code.m {
                    break;
                }
                u_scanned += 1;
                if u_scanned > 24 || cut_count as usize >= MAX_REPLAY_CUTS {
                    break 'u_loop;
                }
                // Find a `B_2` free site `q in c1` to cancel via a satisfied check `c2 in vc(q)`.
                let mut pivot_q = None;
                for &q_u32 in code.hr(c1) {
                    let q = q_u32 as usize;
                    let qw = q >> 6;
                    let qbit = 1u64 << (q & 63);
                    if (parent_free[qw] & state.d4_scratch.b2[qw] & qbit) != 0 {
                        pivot_q = Some(q);
                        break;
                    }
                }
                let Some(pq) = pivot_q else {
                    continue;
                };
                // Try up to 4 satisfied checks incident to `pq`.
                let mut tried_c2 = 0usize;
                for &c2_u32 in code.vc(pq) {
                    let c2 = c2_u32 as usize;
                    if c2 == c1 || state.unsatisfied(c2) {
                        continue;
                    }
                    tried_c2 += 1;
                    if tried_c2 > 4 {
                        break;
                    }
                    for w in 0..nw {
                        tmp_cut[w] = 0;
                    }
                    for &q_u32 in code.hr(c1) {
                        let q = q_u32 as usize;
                        tmp_cut[q >> 6] ^= 1u64 << (q & 63);
                    }
                    for &q_u32 in code.hr(c2) {
                        let q = q_u32 as usize;
                        tmp_cut[q >> 6] ^= 1u64 << (q & 63);
                    }
                    // Restrict to `parent_free` and verify non-empty + disjoint from `union_mask`!
                    let mut disjoint = true;
                    let mut non_empty = false;
                    for w in 0..nw {
                        let cw = tmp_cut[w] & parent_free[w];
                        tmp_cut[w] = cw;
                        if (cw & union_mask[w]) != 0 {
                            disjoint = false;
                            break;
                        }
                        if cw != 0 {
                            non_empty = true;
                        }
                    }
                    if disjoint && non_empty {
                        for w in 0..nw {
                            union_mask[w] |= tmp_cut[w];
                        }
                        cut_count += 1;
                        break;
                    }
                }
            }
        }

        if cut_count >= 2 {
            Some(CutReplaySnap {
                frame_depth: cur_depth as u16,
                sel_len: sl as u8,
                nw: nw as u8,
                cut_count,
                sel_sites,
                parent_free,
                union_mask,
            })
        } else {
            None
        }
    } else {
        None
    };

    if anc_snap.is_none() && replay_snap.is_none() {
        return;
    }

    let st = state
        .w34_pres18
        .get_or_insert_with(|| Box::new(W34PreS18State::default()));

    if let Some(snap) = anc_snap {
        while let Some(top) = st.anc_d4.last() {
            if !prefix_matches(top.frame_depth, top.sel_len, &top.sel_sites, cur_depth, &state.selected_list)
                || (top.frame_depth as usize) >= cur_depth
            {
                st.anc_d4.pop();
            } else {
                break;
            }
        }
        if st.anc_d4.len() < MAX_STACK_DEPTH {
            st.anc_d4.push(snap);
        }
    }

    if let Some(snap) = replay_snap {
        while let Some(top) = st.cut_replay.last() {
            if !prefix_matches(top.frame_depth, top.sel_len, &top.sel_sites, cur_depth, &state.selected_list)
                || (top.frame_depth as usize) >= cur_depth
            {
                st.cut_replay.pop();
            } else {
                break;
            }
        }
        if st.cut_replay.len() < MAX_STACK_DEPTH {
            st.cut_replay.push(snap);
        }
    }
}

/// Stage 1 (`+w34ancd4`): Strictly read-only `K = 4` Multi-Ancestor `D4` `Top-B` + `RC-0`
/// Pre-`D2` Pruner! Called right AFTER `S1a` and BEFORE `even_bound_d2` / `S12-D4` / `S18-Cut`.
/// NEVER mutates `state.d4_scratch`!
pub fn eval_anc_d4_pre_d2(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_lock: bool,
    trace_tag: &'static str,
) -> PruneDecision {
    let nw = code.n_words;
    if state.sw <= 0
        || nw == 0
        || nw > MAX_WORDS
        || (state.s12_exact_wt && !code.parity.even)
    {
        return PruneDecision::Continue;
    }
    let wdeg_min = state.wdeg_min_depth as usize;
    if wdeg_min == u8::MAX as usize || wt < wdeg_min {
        clear_stack(state);
        return PruneDecision::Continue;
    }
    let b_cap = budget.min(code.n);
    let eff_b =
        b_cap.saturating_sub(usize::from(code.parity.even && ((wt ^ b_cap) & 1) != 0));
    if eff_b == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let cur_depth = state.frames.len();
    // Synchronize stack and probe the top `K = 4` strict ancestors without holding borrow during lock!
    let mut pruned = false;
    let mut used_pdep = false;
    let mut rc0_mask = [0u64; MAX_WORDS];
    let mut has_rc0 = false;

    if let Some(ref mut st) = state.w34_pres18 {
        while let Some(top) = st.anc_d4.last() {
            if !prefix_matches(top.frame_depth, top.sel_len, &top.sel_sites, cur_depth, &state.selected_list) {
                st.anc_d4.pop();
            } else {
                break;
            }
        }
        let mut probed = 0usize;
        for anc in st.anc_d4.iter().rev() {
            if probed >= PROBE_K_ANCESTORS {
                break;
            }
            if anc.nw as usize != nw
                || !is_valid_strict_ancestor(
                    anc.frame_depth,
                    anc.sel_len,
                    &anc.sel_sites,
                    &anc.free,
                    nw,
                    cur_depth,
                    &state.selected_list,
                    &state.free_mask,
                )
            {
                continue;
            }
            probed += 1;

            // Compute `need = anc.total - sum_{q in Delta_S} load4_anc[q]`!
            let sl = anc.sel_len as usize;
            let mut delta_load = 0i64;
            for &q_u32 in &state.selected_list[sl..] {
                delta_load += load4_at(&anc.b0, &anc.b1, &anc.b2, q_u32 as usize);
            }
            let need = anc.total - delta_load;
            if need <= 0 {
                continue;
            }

            // Single bitwise pass over `0..nw`: exact bucket counts `(c4, c3, c2, c1)`!
            let mut c4 = 0usize;
            let mut c3 = 0usize;
            let mut c2 = 0usize;
            let mut c1 = 0usize;
            for w in 0..nw {
                let fm = state.free_mask[w];
                if fm == 0 {
                    continue;
                }
                let b2 = anc.b2[w];
                let b1 = anc.b1[w];
                let b0 = anc.b0[w];
                let nb2 = !b2 & fm;
                c4 += (b2 & fm).count_ones() as usize;
                c3 += (nb2 & b1 & b0).count_ones() as usize;
                c2 += (nb2 & b1 & !b0).count_ones() as usize;
                c1 += (nb2 & !b1 & b0).count_ones() as usize;
            }

            let mut rem = eff_b;
            let t4 = rem.min(c4);
            rem -= t4;
            let t3 = rem.min(c3);
            rem -= t3;
            let t2 = rem.min(c2);
            rem -= t2;
            let t1 = rem.min(c1);
            let top_b = (4 * t4 + 3 * t3 + 2 * t2 + t1) as i64;

            if top_b < need {
                pruned = true;
                used_pdep = anc.prefix_dep;
                break;
            }

            // Instant `RC-0` bitmask blocking when `g4 = 4 * eff_b - need in 0..=3`!
            let g4 = 4i64 * (eff_b as i64) - need;
            if allow_lock && (0..=3).contains(&g4) {
                let mut any_word = false;
                for w in 0..nw {
                    let fm = state.free_mask[w];
                    if fm == 0 {
                        continue;
                    }
                    let b2 = anc.b2[w];
                    let b1 = anc.b1[w];
                    let b0 = anc.b0[w];
                    let dead = match g4 {
                        0 => fm & !b2,                    // load4 < 4
                        1 => fm & !b2 & !(b1 & b0),       // load4 < 3
                        2 => fm & !b2 & !b1,              // load4 < 2
                        _ => fm & !b2 & !b1 & !b0,        // load4 < 1
                    };
                    if dead != 0 {
                        rc0_mask[w] |= dead;
                        any_word = true;
                    }
                }
                if any_word {
                    has_rc0 = true;
                    used_pdep |= anc.prefix_dep;
                }
            }
        }
    }

    if pruned {
        if used_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    if has_rc0 && allow_lock {
        if used_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
        }
        state.s1_unit_q.clear();
        state.s1_sat_q.clear();
        let mut zero_avail = false;
        let mut blocked = 0usize;
        for w in 0..nw {
            let mut m = rc0_mask[w] & state.free_mask[w];
            let base = w << 6;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let q = base + bit;
                if q >= code.n {
                    break;
                }
                if !state.block_site_and_queue_unit(code, q) {
                    zero_avail = true;
                    break;
                }
                blocked += 1;
            }
            if zero_avail {
                break;
            }
        }
        let created_unit = !state.s1_unit_q.is_empty();
        state.s1_unit_q.clear();
        state.s1_sat_q.clear();
        if zero_avail {
            state.set_trace_tag(trace_tag);
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        if created_unit && state.g6rc_restarts < 2 {
            state.g6rc_restarts = state.g6rc_restarts.saturating_add(1);
            state.s1_need_full_scan = true;
            state.s18_rearm = true;
            state.prep_restart = true;
        } else if blocked > 0 {
            state.s1_need_full_scan = true;
        }
    }

    PruneDecision::Continue
}

/// Stage 2 (`+w34cutreplay`): `~15 ns` Single-Mask Disjoint `S18` `row(H_X)` Cut-Union Replay
/// BEFORE `run_s18_cut`! Strictly read-only on `state.d4_scratch` (`#90` guard #3 verified!).
pub fn eval_cut_replay_pre_s18(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    trace_tag: &'static str,
) -> PruneDecision {
    let nw = code.n_words;
    if state.sw <= 0
        || nw == 0
        || nw > MAX_WORDS
        || (state.s12_exact_wt && !code.parity.even)
    {
        return PruneDecision::Continue;
    }
    let is_d4 = state.d4_valid && state.d4_scratch.total >= 0;
    let is_d2 = !is_d4
        && state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0;
    if !is_d4 && !is_d2 {
        return PruneDecision::Continue;
    }
    let wdeg_min = state.wdeg_min_depth as usize;
    if wdeg_min == u8::MAX as usize || wt < wdeg_min {
        clear_stack(state);
        return PruneDecision::Continue;
    }
    let b_cap = budget.min(code.n);
    let eff_b =
        b_cap.saturating_sub(usize::from(code.parity.even && ((wt ^ b_cap) & 1) != 0));
    if eff_b == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    let l_c = if is_d4 {
        state.d4_scratch.total
    } else {
        2i64.saturating_mul(state.completion_total)
    };
    let dual_pdep =
        (is_d4 && (state.d4_prefix_dep || !state.d4_pure_row_h)) || state.u_alive_valid;
    let gap4 = 4i64 * (eff_b as i64) - l_c;
    if gap4 < 0 {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let cur_depth = state.frames.len();
    let mut pruned = false;

    if let Some(ref mut st) = state.w34_pres18 {
        while let Some(top) = st.cut_replay.last() {
            if !prefix_matches(top.frame_depth, top.sel_len, &top.sel_sites, cur_depth, &state.selected_list) {
                st.cut_replay.pop();
            } else {
                break;
            }
        }
        let mut probed = 0usize;
        for snap in st.cut_replay.iter().rev() {
            if probed >= PROBE_K_ANCESTORS {
                break;
            }
            if snap.nw as usize != nw
                || !is_valid_strict_ancestor(
                    snap.frame_depth,
                    snap.sel_len,
                    &snap.sel_sites,
                    &snap.parent_free,
                    nw,
                    cur_depth,
                    &state.selected_list,
                    &state.free_mask,
                )
            {
                continue;
            }
            probed += 1;

            // Count `|Delta_S ∩ U|`: each newly selected site in `U` hits at most 1 disjoint cut!
            let sl = snap.sel_len as usize;
            let mut hits = 0usize;
            for &q_u32 in &state.selected_list[sl..] {
                let q = q_u32 as usize;
                if ((snap.union_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                    hits += 1;
                }
            }
            let m_rem = (snap.cut_count as usize).saturating_sub(hits);
            if m_rem == 0 {
                continue;
            }

            // Single bitwise scan over `0..nw` implementing `#90` guard #3 exact `below_price_t`!
            let mut any_live = 0u64;
            let mut hit_ge1 = 0u64; // load4 >= 1 (`b2 | b1 | b0`) -> blocks t=4
            let mut hit_ge2 = 0u64; // load4 >= 2 (`b2 | b1`)      -> blocks t=3
            let mut hit_ge3 = 0u64; // load4 >= 3 (`b2 | (b1&b0)`) -> blocks t=2
            let mut hit_ge4 = 0u64; // load4 >= 4 (`b2`)           -> blocks t=1

            if is_d4 {
                for w in 0..nw {
                    let u_free = snap.union_mask[w] & state.free_mask[w];
                    if u_free == 0 {
                        continue;
                    }
                    any_live |= u_free;
                    let b2 = state.d4_scratch.b2[w];
                    let b1 = state.d4_scratch.b1[w];
                    let b0 = state.d4_scratch.b0[w];
                    hit_ge4 |= u_free & b2;
                    hit_ge3 |= u_free & (b2 | (b1 & b0));
                    hit_ge2 |= u_free & (b2 | b1);
                    hit_ge1 |= u_free & (b2 | b1 | b0);
                }
            } else {
                for w in 0..nw {
                    let u_free = snap.union_mask[w] & state.free_mask[w];
                    if u_free == 0 {
                        continue;
                    }
                    any_live |= u_free;
                    let g2 = state.load_ge2[w]; // load4 == 4
                    let g1 = state.load_ge1[w]; // load4 >= 2
                    hit_ge4 |= u_free & g2;
                    hit_ge3 |= u_free & g2;
                    hit_ge2 |= u_free & g1;
                    hit_ge1 |= u_free & g1;
                }
            }

            if any_live == 0 {
                // At least 1 odd `row(H_X)` cut has ZERO live sites -> instant exact prune!
                pruned = true;
                break;
            }
            let max_t: i64 = if hit_ge1 == 0 {
                4
            } else if hit_ge2 == 0 {
                3
            } else if hit_ge3 == 0 {
                2
            } else if hit_ge4 == 0 {
                1
            } else {
                0
            };
            if max_t * (m_rem as i64) > gap4 {
                pruned = true;
                break;
            }
        }
    }

    if pruned {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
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
    fn pres18_anc_d4_prunes_readonly_without_touching_d4_scratch() {
        let prob = SectorProblem {
            label: "w34_pres18_anc".to_string(),
            sector: Sector::Z,
            n: 8,
            checks: vec![
                BitVec::from_support(8, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(8, &[4, 5, 6, 7]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 10);
        st.wdeg_min_depth = 1;
        // Parent frame (depth 0): site 0 selected -> c0 unsat; realizable parent D4 `4 * c0`
        // loads `{1, 2, 3}` with 4 (`T4 = 4`; `{1}` completes parent with load `4 >= 4`).
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = (1 << 1) | (1 << 2) | (1 << 3);
        st.d4_scratch.total = 4;
        snapshot_parent_pres18(&code, &mut st, 1, true, false);

        // Descend to child (depth 1): block `{1, 2, 3}` and select `4` (`load4_anc[4] = 0`).
        // Remaining `free_mask = {5, 6, 7}` all have `load4_anc = 0` -> `Top_2 = 0 < need = 8` -> PRUNE!
        st.frames.push(crate::state::DfsFrame {
            opt_start: 0,
            opt_end: 0,
            next_opt: 0,
            child: 4,
            pre_blk_mark: 0,
            post_blk_mark: 0,
            push_blk_mark: 0,
            pre_sel_mark: 0,
            post_sel_mark: 0,
            wt: 1,
            budget: 3,
            a8_prev_m_off: 0,
            a8_prev_sel_len: 0,
            was_split: false,
        });
        st.block_site(&code, 1);
        st.block_site(&code, 2);
        st.block_site(&code, 3);
        st.block_site(&code, 4);
        st.flip_add(&code, 4, false);
        st.d4_valid = false; // Child has NOT run D2/S18 yet!
        let b2_before = st.d4_scratch.b2[0];

        let dec = eval_anc_d4_pre_d2(&code, &mut st, 2, 2, true, "test_ancd4");
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Fractional)));
        assert_eq!(st.d4_scratch.b2[0], b2_before, "strictly read-only on d4_scratch!");
    }

    #[test]
    fn pres18_end_to_end_exact_parity_and_mt_determinism_vs_p0() {
        let prob = SectorProblem {
            label: "w34_pres18_e2e_ext16".to_string(),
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
                "w28-base+w34pres18",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w34pres18",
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
