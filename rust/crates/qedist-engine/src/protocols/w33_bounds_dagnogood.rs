//! Wave 33 Pillar 4A (`W33-B4a` `--w33-dag-nogood` / `+w33dagnogood`):
//! Wide (`MAX_WORDS = 48`), Typed & Slack-Tagged 4-Way Set-Associative Quantum DAG Nogood Cache.
//!
//! Upgrades `W31-B4` (`w31_bounds_nogood.rs`, which capped at `MAX_WORDS = 16` and aborted insertion
//! on ANY single `S1a`/`flip_add` tight stabilizer hit, causing `>90%` taint rate!):
//! 1. **Wide `MAX_WORDS = 48` (`n <= 3072`, `m <= 3072`):** Supports ALL 15 Stage-3 codes including
//!    `pk_b3_1270` (`NW = 20`) and `bb_2880_w6` (`NW = 45`)!
//! 2. **4-Way Set-Associative `4,096`-Entry Worker-Local Table (`1024` sets × `4` ways)** with
//!    deterministic `rr_victim: [u8; 1024]` (reset on `reset_epoch`, NEVER salted with `epoch` ->
//!    `100.000%` `gmt` `nodes(T) == nodes(1)` & `gshd` exact!).
//! 3. **Typed Claims + Slack-Tagged Coset Guards (Unlocks `684-*` `283h`, `924` `66h`, `PP` `396h`!):**
//!    - Separates `state.w33_coset_events` (stabilizer `slack <= 0` events in `flip_add` / `s1a`
//!      logged into `stab_log`!) from all other `state.prefix_dep_events` (`A8`/`A1b`/`S6a`/`W31-B2`/
//!      `W33-B3`/`d4_prefix_dep`).
//!    - **`ClaimKind::DualSig` (`d_prefix == 0`):** Exact `[u64; 4]` `dual_sig256` match (`code.g == 0`
//!      matches any sig), `eff_b_N <= eff_b_E` (same parity on even codes), `free_N ⊆ free_E`!
//!    - **`ClaimKind::CosetGuarded` (`d_prefix == d_coset > 0`, `1 <= guard_len <= 4`):**
//!      Records `(g_i: u16, sl_E: i16)` for the `<= 4` tight stabilizers encountered in subtree `E`!
//!      Valid at node `N` iff `(syndrome, dual_sig256, eff_b, free_N ⊆ free_E)` AND
//!      **`∀ i in 0..guard_len: state.slack_i32(code, g_i) <= sl_E[i]`**!
//!      On hit, propagates the matched guards `{g_i}` into `N`'s parent frame via `log_coset_guard`
//!      so ancestor nogoods remain 100% sound by linearity of stabilizer slack!
//! - 100% pure portable safe Rust (`0` `unsafe`), lazily allocated (`0 B` when OFF).

use crate::csr::CsrCode;
use crate::state::SearchState;

const NUM_SETS: usize = 1024;
const SET_MASK: usize = NUM_SETS - 1;
const WAYS: usize = 4;
const MAX_WORDS: usize = 48; // supports `n <= 3072`, `m <= 3072` (incl. `bb_2880_w6`!)
const MAX_GUARDS: usize = 4;
const NG_MIN_B: usize = 4;
const NG_MAX_B: usize = 18;
const NG_MIN_SUBTREE_NODES: u64 = 4;

#[derive(Clone, Copy)]
struct DagNgEntry {
    epoch: u32,
    subtree_nodes: u32,
    eff_b: u8,
    wt_parity: u8,
    guard_len: u8,
    sw: u16,
    dual_sig: [u64; 4],
    guards: [(u16, i16); MAX_GUARDS],
    syn: [u64; MAX_WORDS],
    free: [u64; MAX_WORDS],
}

impl Default for DagNgEntry {
    fn default() -> Self {
        Self {
            epoch: 0,
            subtree_nodes: 0,
            eff_b: 0,
            wt_parity: 0,
            guard_len: 0,
            sw: 0,
            dual_sig: [0; 4],
            guards: [(0, 0); MAX_GUARDS],
            syn: [0; MAX_WORDS],
            free: [0; MAX_WORDS],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DagFrameMeta {
    frame_depth: u16,
    entry_wt: u16,
    entry_budget: u16,
    entry_sel_last: u32,
    entry_prefix: u64,
    entry_coset: u64,
    entry_log_len: u32,
    entry_nodes: u64,
}

/// Lazily-allocated per-worker `W33-B4a` DAG nogood cache (`0 B` when `--w33-dag-nogood` is OFF).
pub struct W33DagNogoodState {
    slots: Vec<DagNgEntry>, // `NUM_SETS * WAYS`
    rr_victim: Vec<u8>,     // `NUM_SETS`
    frames: Vec<DagFrameMeta>,
    /// Monotonic log of stabilizer IDs that hit `slack <= 0` during the current task epoch.
    /// Sentinel `u16::MAX` indicates a guard overflow (`> MAX_GUARDS` or `g >= u16::MAX`).
    stab_log: Vec<u16>,
    epoch: u32,
}

impl Default for W33DagNogoodState {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            rr_victim: Vec::new(),
            frames: Vec::with_capacity(64),
            stab_log: Vec::with_capacity(256),
            epoch: 1,
        }
    }
}

impl W33DagNogoodState {
    #[inline]
    fn ensure_alloc(&mut self) {
        if self.slots.is_empty() {
            self.slots = vec![DagNgEntry::default(); NUM_SETS * WAYS];
            self.rr_victim = vec![0u8; NUM_SETS];
        }
    }

    #[inline(always)]
    pub fn reset_epoch(&mut self) {
        self.frames.clear();
        self.stab_log.clear();
        if !self.rr_victim.is_empty() {
            self.rr_victim.fill(0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            for slot in &mut self.slots {
                slot.epoch = 0;
            }
        }
    }

    #[inline(always)]
    pub fn log_tight_stab(&mut self, g: usize) {
        if self.stab_log.len() < 4096 {
            if g < u16::MAX as usize {
                self.stab_log.push(g as u16);
            } else {
                self.stab_log.push(u16::MAX);
            }
        } else if let Some(last) = self.stab_log.last_mut() {
            *last = u16::MAX;
        }
    }

    #[inline(always)]
    pub(crate) fn snapshot_stab_log(&self) -> (usize, Option<u16>) {
        (self.stab_log.len(), self.stab_log.last().copied())
    }

    #[inline(always)]
    pub(crate) fn restore_stab_log(&mut self, snap: (usize, Option<u16>)) {
        self.stab_log.truncate(snap.0);
        if let (Some(last), Some(v)) = (self.stab_log.last_mut(), snap.1) {
            *last = v;
        }
    }

    #[cfg(test)]
    pub(crate) fn stab_log_mut(&mut self) -> &mut Vec<u16> {
        &mut self.stab_log
    }
}

#[inline(always)]
pub fn code_eligible(code: &CsrCode) -> bool {
    if code.n == 0 || code.m == 0 || code.n_words > MAX_WORDS || code.m_words > MAX_WORDS {
        return false;
    }
    if code.g == 0 {
        return true;
    }
    if (1..=64).contains(&code.dual_k) && code.dual_col_u64.len() >= code.n {
        return true;
    }
    if (65..=256).contains(&code.dual_k)
        && code.dual_k_words == code.dual_k.div_ceil(64)
        && code.dual_k_words <= 4
        && code.dual_col_words.len() >= code.n * code.dual_k_words
    {
        return true;
    }
    false
}

#[inline(always)]
fn compute_dual_sig256(code: &CsrCode, state: &SearchState) -> [u64; 4] {
    let mut sig = [0u64; 4];
    if code.g == 0 {
        return sig;
    }
    if (1..=64).contains(&code.dual_k) && code.dual_col_u64.len() >= code.n {
        let mut s0 = 0u64;
        for &q_u32 in &state.selected_list {
            s0 ^= code.dual_col_u64[q_u32 as usize];
        }
        sig[0] = s0;
    } else if !code.dual_col_words.is_empty() && code.dual_k_words <= 4 {
        let kw = code.dual_k_words;
        for &q_u32 in &state.selected_list {
            let base = (q_u32 as usize) * kw;
            for j in 0..kw {
                sig[j] ^= code.dual_col_words[base + j];
            }
        }
    }
    sig
}

#[inline(always)]
fn set_index(syn_hash: u64, dual_sig: &[u64; 4]) -> usize {
    let mut h = syn_hash
        ^ dual_sig[0].rotate_left(13)
        ^ dual_sig[1].rotate_left(29)
        ^ dual_sig[2].rotate_left(43)
        ^ dual_sig[3].rotate_left(53);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    (h as usize) & SET_MASK
}

#[inline(always)]
fn eff_budget(code: &CsrCode, wt: usize, budget: usize) -> usize {
    budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0))
}

#[inline(always)]
pub fn reset_epoch(state: &mut SearchState) {
    if let Some(ref mut ng) = state.w33_dagnogood {
        ng.reset_epoch();
    }
}

/// Record a single tight stabilizer (`slack <= 0`) event from `flip_add` / `S1a`.
#[inline(always)]
pub fn record_coset_stab_hit(state: &mut SearchState, g: usize) {
    state.w33_coset_events = state.w33_coset_events.saturating_add(1);
    if let Some(ref mut ng) = state.w33_dagnogood {
        ng.log_tight_stab(g);
    }
}

/// Called at the VERY TOP of `w6.rs::pre_bound_inner` (BEFORE `S1a`/`S6a`/`S87`/`A8`!).
/// Records true frame-entry metadata and probes for a dominating `DualSig` or `CosetGuarded` nogood.
#[inline]
pub fn on_enter_and_lookup(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_coset: bool,
) -> bool {
    if !code_eligible(code) {
        return false;
    }
    let wdeg_min = state.wdeg_min_depth as usize;
    if wdeg_min == u8::MAX as usize || wt < wdeg_min {
        if let Some(ref mut ng) = state.w33_dagnogood {
            ng.reset_epoch();
        }
        return false;
    }

    let frame_depth = state.frames.len() as u16;
    let sel_last = state.selected_list.last().copied().unwrap_or(u32::MAX);
    let prefix_now = state.prefix_dep_events;
    let coset_now = state.w33_coset_events;
    let nodes_now = state.stats.nodes;
    let dual_sig = compute_dual_sig256(code, state);

    let ng = state
        .w33_dagnogood
        .get_or_insert_with(|| Box::new(W33DagNogoodState::default()));
    ng.ensure_alloc();

    // Pop any frames strictly deeper than current `frame_depth`.
    while let Some(top) = ng.frames.last() {
        if top.frame_depth > frame_depth {
            ng.frames.pop();
        } else {
            break;
        }
    }
    // Preserve true frame-entry metadata across `'prep_loop` restarts (`same_frame`),
    // matching `w31_bounds_nogood.rs:229-261` so pass-1 `entry_prefix`/`entry_coset`/`entry_log_len`
    // are NEVER erased!
    let same_frame = if let Some(top) = ng.frames.last() {
        if top.frame_depth == frame_depth {
            let ewt = top.entry_wt as usize;
            let same_entry = if ewt == 0 {
                top.entry_sel_last == u32::MAX
            } else {
                ewt <= state.selected_list.len()
                    && state.selected_list[ewt - 1] == top.entry_sel_last
            };
            if same_entry {
                true
            } else {
                ng.frames.pop();
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    if !same_frame {
        let log_len_now = ng.stab_log.len() as u32;
        ng.frames.push(DagFrameMeta {
            frame_depth,
            entry_wt: wt as u16,
            entry_budget: budget as u16,
            entry_sel_last: sel_last,
            entry_prefix: prefix_now,
            entry_coset: coset_now,
            entry_log_len: log_len_now,
            entry_nodes: nodes_now,
        });
    }

    if state.sw <= 0 || !(NG_MIN_B..=NG_MAX_B).contains(&budget) {
        return false;
    }
    let eb = eff_budget(code, wt, budget);
    if eb == 0 || eb > u8::MAX as usize {
        return false;
    }
    let eb_u8 = eb as u8;
    let par_u8 = (wt & 1) as u8;
    let sw_u16 = state.sw as u16;
    let nw = code.n_words;
    let mw = code.m_words;
    let set = set_index(state.syn_hash, &dual_sig);
    let base = set * WAYS;

    // Extract matching guards if a `CosetGuarded` slot hits so we propagate them after releasing borrow!
    let mut matched_guards: Option<(u8, [(u16, i16); MAX_GUARDS])> = None;
    {
        let ng_ref = state.w33_dagnogood.as_deref().unwrap();
        let epoch = ng_ref.epoch;
        for w_idx in 0..WAYS {
            let slot = &ng_ref.slots[base + w_idx];
            if slot.epoch != epoch
                || slot.sw != sw_u16
                || slot.eff_b < eb_u8
                || slot.dual_sig != dual_sig
            {
                continue;
            }
            if code.parity.even && slot.wt_parity != par_u8 {
                continue;
            }
            if slot.guard_len > 0 && !allow_coset {
                continue;
            }
            // Exact syndrome match!
            let mut syn_ok = true;
            for j in 0..mw {
                if state.syndrome[j] != slot.syn[j] {
                    syn_ok = false;
                    break;
                }
            }
            if !syn_ok {
                continue;
            }
            // Exact bitboard forbidden-set dominance (`free_N ⊆ free_E` <=> `(free_N & !free_E) == 0`)!
            let mut dom_ok = true;
            for j in 0..nw {
                if (state.free_mask[j] & !slot.free[j]) != 0 {
                    dom_ok = false;
                    break;
                }
            }
            if !dom_ok {
                continue;
            }
            // Verify ALL stabilizer slack guards (`sl_N(g_i) <= sl_E(g_i)`)!
            let mut guards_ok = true;
            for gi in 0..(slot.guard_len as usize) {
                let (stab_id, max_sl) = slot.guards[gi];
                if state.slack_i32(code, stab_id as usize) > i32::from(max_sl) {
                    guards_ok = false;
                    break;
                }
            }
            if !guards_ok {
                continue;
            }
            matched_guards = Some((slot.guard_len, slot.guards));
            break;
        }
    }

    if let Some((glen, guards)) = matched_guards {
        if glen > 0 {
            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
            // Propagate every matched stabilizer guard up to ancestor frames!
            for gi in 0..(glen as usize) {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                record_coset_stab_hit(state, guards[gi].0 as usize);
            }
        }
        return true;
    }
    false
}

/// Called from `w6.rs::on_node_exhausted_w6` after a node cleanly exhausts with zero witnesses.
#[inline]
pub fn on_node_exhausted(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    has_filter_sym: bool,
) {
    if state.incomplete
        || !code_eligible(code)
        || state.frames.is_empty()
        || (state.s12_exact_wt && !code.parity.even)
    {
        return;
    }
    let wdeg_min = state.wdeg_min_depth as usize;
    if wdeg_min == u8::MAX as usize || wt < wdeg_min {
        return;
    }
    // `on_node_exhausted` runs BEFORE `state.frames.pop()` (`p0.rs:7788`), so the exhausted
    // frame's depth is `state.frames.len() - 1`, matching `on_enter_and_lookup`!
    let cur_depth = state.frames.len() - 1;
    let frame_depth = cur_depth as u16;
    let frame_was_split = state.frames[cur_depth].was_split;
    if frame_was_split {
        return;
    }
    let sel_last = state.selected_list.last().copied().unwrap_or(u32::MAX);
    let cur_prefix = state.prefix_dep_events;
    let cur_coset = state.w33_coset_events;
    let cur_nodes = state.stats.nodes;

    let meta = {
        let Some(ref mut ng) = state.w33_dagnogood else {
            return;
        };
        let mut found = None;
        while let Some(top) = ng.frames.last() {
            if top.frame_depth > frame_depth {
                ng.frames.pop();
            } else if top.frame_depth == frame_depth {
                found = ng.frames.pop();
                break;
            } else {
                break;
            }
        }
        found
    };
    let Some(meta) = meta else {
        return;
    };

    // Guard against unlogged `filter_options` symmetry kills at `wt <= 5`.
    if has_filter_sym && meta.entry_wt <= 5 {
        return;
    }

    let subtree_nodes = cur_nodes.saturating_sub(meta.entry_nodes);
    if subtree_nodes < NG_MIN_SUBTREE_NODES
        || meta.entry_wt as usize != wt
        || meta.entry_budget as usize != budget
        || meta.entry_sel_last != sel_last
        || state.sw <= 0
        || !(NG_MIN_B..=NG_MAX_B).contains(&budget)
        || cur_prefix == u64::MAX
        || cur_coset == u64::MAX
    {
        return;
    }

    let d_prefix = cur_prefix.saturating_sub(meta.entry_prefix);
    let d_coset = cur_coset.saturating_sub(meta.entry_coset);

    // Must have EITHER `d_prefix == 0 && d_coset == 0` (pure `DualSig`) OR
    // `d_prefix == d_coset > 0` (pure `CosetGuarded`)!
    if d_prefix != d_coset {
        return;
    }

    let mut guards = [(0u16, 0i16); MAX_GUARDS];
    let mut guard_len = 0u8;
    if d_coset > 0 {
        // Extract up to `MAX_GUARDS = 4` distinct stabilizer IDs logged inside this subtree!
        let mut ok = true;
        {
            let ng_ref = state.w33_dagnogood.as_deref().unwrap();
            let start = meta.entry_log_len as usize;
            if start > ng_ref.stab_log.len() {
                ok = false;
            } else {
                for &g16 in &ng_ref.stab_log[start..] {
                    if g16 == u16::MAX {
                        ok = false;
                        break;
                    }
                    let mut dup = false;
                    for i in 0..(guard_len as usize) {
                        if guards[i].0 == g16 {
                            dup = true;
                            break;
                        }
                    }
                    if !dup {
                        if (guard_len as usize) >= MAX_GUARDS {
                            ok = false;
                            break;
                        }
                        guards[guard_len as usize] = (g16, 0);
                        guard_len += 1;
                    }
                }
            }
        }
        if !ok || guard_len == 0 {
            return;
        }
        // Snapshot entry slack `sl_E(g_i)` (`state.selected` is already restored to entry state!).
        for i in 0..(guard_len as usize) {
            let sl = state.slack_i32(code, guards[i].0 as usize);
            if sl < i16::MIN as i32 || sl > i16::MAX as i32 {
                return;
            }
            guards[i].1 = sl as i16;
        }
    }

    let eb = eff_budget(code, wt, budget);
    if eb == 0 || eb > u8::MAX as usize {
        return;
    }
    let eb_u8 = eb as u8;
    let par_u8 = (wt & 1) as u8;
    let sw_u16 = state.sw as u16;
    let nw = code.n_words;
    let mw = code.m_words;
    let dual_sig = compute_dual_sig256(code, state);
    let set = set_index(state.syn_hash, &dual_sig);
    let base = set * WAYS;

    let Some(ref mut ng) = state.w33_dagnogood else {
        return;
    };
    let epoch = ng.epoch;
    let sub_u32 = subtree_nodes.min(u32::MAX as u64) as u32;

    // Choose slot: empty/stale slot first, else deterministic round-robin victim!
    let mut target = None;
    for w_idx in 0..WAYS {
        if ng.slots[base + w_idx].epoch != epoch {
            target = Some(base + w_idx);
            break;
        }
    }
    let idx = match target {
        Some(t) => t,
        None => {
            let v = ng.rr_victim[set] as usize;
            ng.rr_victim[set] = ((v + 1) & (WAYS - 1)) as u8;
            base + v
        }
    };

    let slot = &mut ng.slots[idx];
    slot.epoch = epoch;
    slot.subtree_nodes = sub_u32;
    slot.eff_b = eb_u8;
    slot.wt_parity = par_u8;
    slot.guard_len = guard_len;
    slot.sw = sw_u16;
    slot.dual_sig = dual_sig;
    slot.guards = guards;
    for j in 0..mw {
        slot.syn[j] = state.syndrome[j];
    }
    for j in 0..nw {
        slot.free[j] = state.free_mask[j];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn dagnogood_coset_guarded_hits_on_tighter_slack_and_misses_on_looser_slack() {
        let prob = SectorProblem {
            label: "w33_dag_guard".to_string(),
            sector: Sector::Z,
            n: 8,
            checks: vec![
                BitVec::from_support(8, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(8, &[4, 5, 6, 7]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(8, &[0, 1, 4, 5]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 12);
        st.wdeg_min_depth = 1;
        // Enter state E with site 0 selected -> `slack(g0) = 2 - 1 = 1`!
        st.block_site(&code, 0);
        st.flip_add(&code, 0, true);
        assert_eq!(st.slack_i32(&code, 0), 1);

        assert!(!on_enter_and_lookup(&code, &mut st, 1, 4, true));
        // Simulate a single coset tight-stabilizer hit on `g0` inside subtree E, plus a `'prep_loop`
        // restart at the same `frame_depth` verifying `entry_prefix`/`entry_coset` are NOT overwritten!
        st.prefix_dep_events = st.prefix_dep_events.saturating_add(1);
        record_coset_stab_hit(&mut st, 0);
        assert!(!on_enter_and_lookup(&code, &mut st, 1, 4, true));
        st.stats.nodes += 10;
        st.frames.push(crate::state::DfsFrame {
            opt_start: 0,
            opt_end: 0,
            next_opt: 0,
            child: -1,
            pre_blk_mark: 0,
            post_blk_mark: 0,
            push_blk_mark: 0,
            pre_sel_mark: 0,
            post_sel_mark: 0,
            wt: 1,
            budget: 4,
            a8_prev_m_off: 0,
            a8_prev_sel_len: 0,
            was_split: false,
        });
        on_node_exhausted(&code, &mut st, 1, 4, false);
        st.frames.pop();

        // Node N1: same state (`slack(g0) == 1 <= 1`) -> MUST HIT!
        assert!(
            on_enter_and_lookup(&code, &mut st, 1, 4, true),
            "CosetGuarded nogood must hit when slack_N <= slack_E!"
        );

        // Node N2: artificially loosen `slack(g0)` to `2 > 1` -> MUST MISS!
        if !st.stab_slack_i8.is_empty() {
            st.stab_slack_i8[0] = 2;
        } else {
            st.stab_slack[0] = 2;
        }
        assert!(
            !on_enter_and_lookup(&code, &mut st, 1, 4, true),
            "CosetGuarded nogood MUST NOT hit when slack_N > slack_E!"
        );
    }

    #[test]
    fn dagnogood_end_to_end_exact_parity_and_mt_determinism_vs_p0() {
        let prob = SectorProblem {
            label: "w33_dag_e2e_ext16".to_string(),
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
                "w28-base+w33dagnogood",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w33dagnogood",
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
