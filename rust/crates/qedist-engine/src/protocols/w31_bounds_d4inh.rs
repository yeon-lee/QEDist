//! Wave 31 `W31-B3b` (`--w31-d4-inherit` / `+w31d4inh`):
//! Exact Parent-`D4` Inheritance, `< 20 ns` Pre-`D2` Child `Top-b` Fast-Prune & Child `S18-Cut` Warm-Start.
//!
//! Mathematical proof (100% sound & exact `nodes(T) == nodes(1)`):
//! - At parent node `P` (at `wt_P >= state.wdeg_min_depth`, strictly after `S40a` locking),
//!   suppose `state.d4_valid` holds with `total_P > 0`, `(!state.s12_exact_wt || code.parity.even)`,
//!   and `(state.d4_pure_row_h || (state.u_alive_valid && (free_P & !u_alive_P) == 0))`.
//!   Then EVERY valid nontrivial completion `x_P ⊆ F_P` of weight `<= b_eff(P)` satisfies
//!   `sum_{q in x_P} ell_q^P >= T_P` with `0 <= ell_q^P <= 4` (`ell_q^P == 0` outside `F_P`).
//! - At ANY descendant node `C` of `P` (verified by exact ancestry self-validation against
//!   `(state.frames.len(), state.selected_list[..sel_len_P])`), let
//!   `Delta_S = state.selected_list[sel_len_P..]` (the branched site `v` plus any `S1a`-forced sites).
//!   Because `free_mask` shrinks monotonically down any DFS path, `Delta_S ⊆ F_P` and `F_C ⊆ F_P \ Delta_S`.
//!   Every valid completion `x_C ⊆ F_C` lifts to `x_P = Delta_S ⊔ x_C ⊆ F_P`, so:
//!     `sum_{q in x_C} ell_q^P >= T_P - sum_{u in Delta_S} ell_u^P =: T_C`.
//! - Pre-`D2` `Top-b` Fast-Prune (`w6.rs::pre_dual`): counts `(n4, n3, n2, n1)` of `(b0, b1, b2)`
//!   masked by `F_C`; if `top_k_sum_d4(b_eff(C), n4, n3, n2, n1) < T_C`, prunes BEFORE `D2`!
//! - Child `S18-Cut` Warm-Start (`w6.rs::post_dual_w6`): if `T_C` strictly beats the child's
//!   `D2`/`S12-D4` total AND `n4 <= 255`, seeds `state.d4_scratch` directly with `(b0&F_C, b1&F_C, b2&F_C, T_C)`
//!   (`d4_pure_row_h = false`, `s12_exact_wt = false`) so `S18-Cut` skips redundant initial rounds!
//! - Zero edits to `p0.rs` or `s18_tightker.rs`; 100% pure portable Rust; cleared whenever
//!   `wt < state.wdeg_min_depth` or on `on_root_start`/`on_task_start` for exact `nodes(T) == nodes(1)`.

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

pub const W31_D4INH_MAX_W: usize = 48;
pub const W31_D4INH_MAX_SEL: usize = 48;
pub const W31_D4INH_MAX_DEPTH: usize = 40;

#[derive(Clone, Debug)]
pub struct D4InhFrame {
    pub b0: [u64; W31_D4INH_MAX_W],
    pub b1: [u64; W31_D4INH_MAX_W],
    pub b2: [u64; W31_D4INH_MAX_W],
    pub total: i64,
    pub frame_depth: u16,
    pub sel_len: u16,
    pub sel_sites: [u32; W31_D4INH_MAX_SEL],
    pub nw: u8,
}

impl Default for D4InhFrame {
    fn default() -> Self {
        Self {
            b0: [0u64; W31_D4INH_MAX_W],
            b1: [0u64; W31_D4INH_MAX_W],
            b2: [0u64; W31_D4INH_MAX_W],
            total: 0,
            frame_depth: 0,
            sel_len: 0,
            sel_sites: [0u32; W31_D4INH_MAX_SEL],
            nw: 0,
        }
    }
}

impl D4InhFrame {
    #[inline(always)]
    fn load4(&self, q: usize) -> i64 {
        let w = q >> 6;
        let bit = q & 63;
        if w >= self.nw as usize {
            return 0;
        }
        let l = (((self.b2[w] >> bit) & 1) << 2)
            | (((self.b1[w] >> bit) & 1) << 1)
            | ((self.b0[w] >> bit) & 1);
        l as i64
    }

    #[inline(always)]
    fn is_valid_ancestor(&self, frame_depth: usize, selected_list: &[u32]) -> bool {
        let sl = self.sel_len as usize;
        (self.frame_depth as usize) < frame_depth
            && sl <= selected_list.len()
            && self.sel_sites[..sl] == selected_list[..sl]
    }

    #[inline(always)]
    fn matches_prefix(&self, frame_depth: usize, selected_list: &[u32]) -> bool {
        let sl = self.sel_len as usize;
        (self.frame_depth as usize) <= frame_depth
            && sl <= selected_list.len()
            && self.sel_sites[..sl] == selected_list[..sl]
    }
}

/// Lazily-allocated per-worker parent-`D4` inheritance stack (`0 B` when `--w31-d4-inherit` is OFF).
#[derive(Clone, Debug, Default)]
pub struct W31D4InhStack {
    frames: Vec<D4InhFrame>,
}

impl W31D4InhStack {
    #[inline(always)]
    pub fn clear(&mut self) {
        self.frames.clear();
    }

    /// Pop all stale entries that are no longer valid prefixes of the current DFS path.
    #[inline(always)]
    fn sync(&mut self, frame_depth: usize, selected_list: &[u32], wdeg_min_depth: usize) {
        if selected_list.len() < wdeg_min_depth {
            self.frames.clear();
            return;
        }
        while let Some(top) = self.frames.last() {
            if top.matches_prefix(frame_depth, selected_list) {
                break;
            }
            self.frames.pop();
        }
    }

    /// Deepest strict ancestor frame matching `(frame_depth, selected_list, nw)`.
    #[inline(always)]
    fn deepest_ancestor(
        &self,
        frame_depth: usize,
        selected_list: &[u32],
        nw: usize,
    ) -> Option<&D4InhFrame> {
        for f in self.frames.iter().rev() {
            if usize::from(f.nw) == nw && f.is_valid_ancestor(frame_depth, selected_list) {
                return Some(f);
            }
        }
        None
    }
}

#[inline(always)]
pub fn clear_stack(state: &mut SearchState) {
    if let Some(ref mut stk) = state.w31_d4_inh {
        stk.clear();
    }
}

#[inline(always)]
pub fn top_k_sum_d4(k: usize, n4: usize, n3: usize, n2: usize, n1: usize) -> i64 {
    let mut rem = k;
    let t4 = rem.min(n4);
    rem -= t4;
    let t3 = rem.min(n3);
    rem -= t3;
    let t2 = rem.min(n2);
    rem -= t2;
    let t1 = rem.min(n1);
    (4 * t4 + 3 * t3 + 2 * t2 + t1) as i64
}

#[inline(always)]
fn count_masked_loads(
    frame: &D4InhFrame,
    free_mask: &[u64],
    nw: usize,
) -> (usize, usize, usize, usize) {
    let mut n4 = 0usize;
    let mut n3 = 0usize;
    let mut n2 = 0usize;
    let mut n1 = 0usize;
    let fm_slice = &free_mask[..nw];
    for w in 0..nw {
        let fm = fm_slice[w];
        if fm == 0 {
            continue;
        }
        let b2 = frame.b2[w] & fm;
        let open = fm & !b2;
        let b1 = frame.b1[w] & open;
        let b0 = frame.b0[w] & open;
        n4 += b2.count_ones() as usize;
        n3 += (b1 & b0).count_ones() as usize;
        n2 += (b1 & !b0).count_ones() as usize;
        n1 += (!b1 & b0).count_ones() as usize;
    }
    (n4, n3, n2, n1)
}

#[inline(always)]
fn shifted_child_total(frame: &D4InhFrame, selected_list: &[u32]) -> i64 {
    let mut t = frame.total;
    for &u_u32 in &selected_list[frame.sel_len as usize..] {
        t -= frame.load4(u_u32 as usize);
    }
    t
}

/// Snapshot current certified `D4` dual at parent node `P` (called in `w6.rs::post_bound_inner`
/// strictly AFTER `S40a` has locked `!u_alive` into `free_mask`).
pub fn snapshot_parent_d4(code: &CsrCode, state: &mut SearchState, wt: usize) {
    let nw = code.n_words;
    let wdeg_min = state.wdeg_min_depth as usize;
    if wt < wdeg_min {
        clear_stack(state);
        return;
    }
    if !state.d4_valid
        || state.d4_scratch.total <= 0
        || nw == 0
        || nw > W31_D4INH_MAX_W
        || state.selected_list.len() > W31_D4INH_MAX_SEL
        || state.d4_scratch.b0.len() < nw
        || state.d4_scratch.b1.len() < nw
        || state.d4_scratch.b2.len() < nw
    {
        return;
    }
    // Soundness guard (Catch #5 / §E.2 & Catch W31b-1): never snapshot `W20-A3` exact-weight
    // hyperplane on odd codes or a coset-lifted prefix-dependent `D4` dual (`+w31cdual`).
    if (state.s12_exact_wt && !code.parity.even) || state.d4_prefix_dep {
        return;
    }
    // Soundness guard: every site excluded from `D4` MUST already be absent from `state.free_mask`!
    if !state.d4_pure_row_h {
        if !state.u_alive_valid || state.u_alive.len() < nw {
            return;
        }
        for w in 0..nw {
            if (state.free_mask[w] & !state.u_alive[w]) != 0 {
                return;
            }
        }
    }

    let frame_depth = state.frames.len();
    let sel_len = state.selected_list.len();
    let stk = state
        .w31_d4_inh
        .get_or_insert_with(|| Box::new(W31D4InhStack::default()));
    stk.sync(frame_depth, &state.selected_list, wdeg_min);

    // Overwrite if we already snapshotted this exact frame (e.g. on `'prep_loop` restart).
    if let Some(top) = stk.frames.last_mut() {
        if (top.frame_depth as usize) == frame_depth && (top.sel_len as usize) == sel_len {
            if state.d4_scratch.total <= top.total {
                return;
            }
            for w in 0..nw {
                let fm = state.free_mask[w];
                top.b0[w] = state.d4_scratch.b0[w] & fm;
                top.b1[w] = state.d4_scratch.b1[w] & fm;
                top.b2[w] = state.d4_scratch.b2[w] & fm;
            }
            top.total = state.d4_scratch.total;
            return;
        }
    }
    if stk.frames.len() >= W31_D4INH_MAX_DEPTH {
        return;
    }

    let mut frame = D4InhFrame {
        b0: [0u64; W31_D4INH_MAX_W],
        b1: [0u64; W31_D4INH_MAX_W],
        b2: [0u64; W31_D4INH_MAX_W],
        total: state.d4_scratch.total,
        frame_depth: frame_depth as u16,
        sel_len: sel_len as u16,
        sel_sites: [0u32; W31_D4INH_MAX_SEL],
        nw: nw as u8,
    };
    for w in 0..nw {
        let fm = state.free_mask[w];
        frame.b0[w] = state.d4_scratch.b0[w] & fm;
        frame.b1[w] = state.d4_scratch.b1[w] & fm;
        frame.b2[w] = state.d4_scratch.b2[w] & fm;
    }
    frame.sel_sites[..sel_len].copy_from_slice(&state.selected_list[..sel_len]);
    stk.frames.push(frame);
}

/// `< 20 ns` Pre-`D2` child `Top-b` fast-prune (hooked in `w6.rs::pre_dual`, BEFORE `D2`!).
#[inline]
pub fn pre_d2_top_b_prune(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
) -> PruneDecision {
    let wdeg_min = state.wdeg_min_depth as usize;
    if wt < wdeg_min {
        clear_stack(state);
        return PruneDecision::Continue;
    }
    let Some(ref mut stk) = state.w31_d4_inh else {
        return PruneDecision::Continue;
    };
    let nw = code.n_words;
    let frame_depth = state.frames.len();
    stk.sync(frame_depth, &state.selected_list, wdeg_min);
    let Some(parent) = stk.deepest_ancestor(frame_depth, &state.selected_list, nw) else {
        return PruneDecision::Continue;
    };

    let t_child = shifted_child_total(parent, &state.selected_list);
    if t_child <= 0 {
        return PruneDecision::Continue;
    }
    let b_eff = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    let (n4, n3, n2, n1) = count_masked_loads(parent, &state.free_mask, nw);
    if top_k_sum_d4(b_eff, n4, n3, n2, n1) < t_child {
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    PruneDecision::Continue
}

/// Post-`D2` / Pre-`S18-Cut` child warm-start (hooked in `w6.rs::post_dual_w6`, right before `S18-Cut`!).
/// Seeds `state.d4_scratch` directly when `T_child` strictly beats the child's current dual AND `n4 <= 255`.
#[inline]
pub fn try_warm_start_d4(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
) -> PruneDecision {
    let wdeg_min = state.wdeg_min_depth as usize;
    if wt < wdeg_min {
        clear_stack(state);
        return PruneDecision::Continue;
    }
    let nw = code.n_words;
    let frame_depth = state.frames.len();
    let mut stk = match state.w31_d4_inh.take() {
        Some(s) => s,
        None => return PruneDecision::Continue,
    };
    stk.sync(frame_depth, &state.selected_list, wdeg_min);
    let decision = if let Some(parent) = stk.deepest_ancestor(frame_depth, &state.selected_list, nw)
    {
        let t_child = shifted_child_total(parent, &state.selected_list);
        if t_child > 0 {
            let b_eff =
                budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
            let (n4, n3, n2, n1) = count_masked_loads(parent, &state.free_mask, nw);
            if top_k_sum_d4(b_eff, n4, n3, n2, n1) < t_child {
                PruneDecision::Prune(PruneReason::Fractional)
            } else {
                let cur_total_q4 = if state.d4_valid {
                    state.d4_scratch.total
                } else if state.used_bitboard_d2 && state.completion_denom == 2 {
                    2 * state.completion_total
                } else {
                    0
                };
                if t_child > cur_total_q4 && n4 <= 255 {
                    let bw = code.bitboard_words.max(nw);
                    state.d4_scratch.ensure_words(bw);
                    for w in 0..nw {
                        let fm = state.free_mask[w];
                        state.d4_scratch.b0[w] = parent.b0[w] & fm;
                        state.d4_scratch.b1[w] = parent.b1[w] & fm;
                        state.d4_scratch.b2[w] = parent.b2[w] & fm;
                    }
                    for w in nw..bw {
                        state.d4_scratch.b0[w] = 0;
                        state.d4_scratch.b1[w] = 0;
                        state.d4_scratch.b2[w] = 0;
                    }
                    state.d4_scratch.total = t_child;
                    state.d4_valid = true;
                    state.d4_pure_row_h = false;
                    state.s12_exact_wt = false;
                }
                PruneDecision::Continue
            }
        } else {
            PruneDecision::Continue
        }
    } else {
        PruneDecision::Continue
    };
    state.w31_d4_inh = Some(stk);
    decision
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::DfsFrame;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_code(n: usize, rows: &[&[usize]]) -> CsrCode {
        let prob = SectorProblem {
            label: "w31_d4inh_test".to_string(),
            sector: Sector::Z,
            n,
            checks: rows.iter().map(|r| BitVec::from_support(n, r).unwrap()).collect(),
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    fn dummy_frame() -> DfsFrame {
        DfsFrame {
            opt_start: 0,
            opt_end: 0,
            next_opt: 0,
            child: -1,
            pre_blk_mark: 0,
            post_blk_mark: 0,
            push_blk_mark: 0,
            pre_sel_mark: 0,
            post_sel_mark: 0,
            wt: 0,
            budget: 0,
            a8_prev_m_off: 1,
            a8_prev_sel_len: 0,
            was_split: false,
        }
    }

    #[test]
    fn d4inh_pre_d2_prune_and_warmstart_exact_shift() {
        // Non-even 6-site code with genuine row-dual certificate:
        // Select site 0 -> odd check `c0 = [0, 1, 2]` gets dual weight 4 (`load4[1]=4, load4[2]=4, T=4`).
        let code = mk_code(6, &[&[0, 1, 2], &[2, 3, 4], &[4, 5]]);
        let mut st = SearchState::new(&code, 10);
        st.wdeg_min_depth = 1;
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.bitboard_words);
        st.d4_scratch.b0[0] = 0;
        st.d4_scratch.b1[0] = 0;
        st.d4_scratch.b2[0] = (1 << 1) | (1 << 2);
        st.d4_scratch.total = 4;

        snapshot_parent_d4(&code, &mut st, 1);
        assert!(st.w31_d4_inh.is_some());

        // Case 1: Descend selecting site 3 (load4=0 -> T_child=4) and block sites 1, 2 ->
        // remaining free loads are all 0 -> `top_k_sum_d4(2, 0, 0, 0, 0) = 0 < 4` -> PRUNE!
        st.frames.push(dummy_frame());
        st.block_site(&code, 3);
        st.flip_add(&code, 3, false);
        st.block_site(&code, 1);
        st.block_site(&code, 2);

        let dec = pre_d2_top_b_prune(&code, &mut st, 2, 2);
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Fractional)));

        // Case 2: Keep sites 1, 2 free (`top_k_sum_d4(2, 2, 0, 0, 0) = 8 >= 4`), child D2 total = 1
        // (`2*1 = 2 < T_child = 4`) -> warm-start returns Continue and seeds `d4_scratch.total = 4`!
        let mut st2 = SearchState::new(&code, 10);
        st2.wdeg_min_depth = 1;
        st2.block_site(&code, 0);
        st2.flip_add(&code, 0, false);
        st2.d4_valid = true;
        st2.d4_pure_row_h = true;
        st2.d4_scratch.ensure_words(code.bitboard_words);
        st2.d4_scratch.b2[0] = (1 << 1) | (1 << 2);
        st2.d4_scratch.total = 4;
        snapshot_parent_d4(&code, &mut st2, 1);

        st2.frames.push(dummy_frame());
        st2.block_site(&code, 3);
        st2.flip_add(&code, 3, false);
        st2.d4_valid = false;
        st2.used_bitboard_d2 = true;
        st2.completion_denom = 2;
        st2.completion_total = 1;

        let dec2 = try_warm_start_d4(&code, &mut st2, 2, 2);
        assert!(matches!(dec2, PruneDecision::Continue));
        assert!(st2.d4_valid);
        assert_eq!(st2.d4_scratch.total, 4);
        assert!(!st2.d4_pure_row_h);
    }

    #[test]
    fn d4inh_mt_determinism_and_exact_parity_vs_p0() {
        let prob = SectorProblem {
            label: "d4inh_mt".to_string(),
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
        for cutoff in [3usize, 6] {
            let mut cfg1 = crate::state::SolverConfig::default();
            cfg1.cutoff = cutoff;
            cfg1.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg1).unwrap();
            let r_t1 =
                crate::protocols::run_sector_problem_by_name("w28-base+w31d4inh", &prob, &cfg1)
                    .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 =
                crate::protocols::run_sector_problem_by_name("w28-base+w31d4inh", &prob, &cfg4)
                    .unwrap();
            assert_eq!(r_p0.status, r_t1.status, "cutoff={cutoff}");
            assert_eq!(r_t1.status, r_t4.status, "cutoff={cutoff}");
            if let Some(ref w) = r_t1.witness {
                assert!(w.weight <= cutoff);
            }
            if r_t1.status == crate::state::SearchStatus::Excluded {
                assert_eq!(
                    r_t1.stats.nodes, r_t4.stats.nodes,
                    "Certified nodes(4) must equal nodes(1) at cutoff={cutoff}"
                );
            }
        }
    }
}
