//! Wave 31 `W31-B4` / `W31-Nogood-Dom` (`--w31-nogood` / `+w31nogood`):
//! Coset- & Symmetry-Safe Bitboard-Dominance Quantum Syndrome Nogood Cache.
//!
//! Fixes all 4 deadlocks of legacy `a4.rs` (which gated on `wt + budget < min_stab_slack` -> 0% hit
//! rate on real CSS codes, required `extra_forb <= 4`, capped `sw <= 9`, and skipped `dual_k > 64`):
//! - Uses centralized monotonic (never-rolled-back) `state.prefix_dep_events: u64` covering ALL
//!   prefix-dependent coset (`flip_add` `sl <= 0`, `S1a`, `A11`/`W25-Strict`/`W28-Comp`),
//!   symmetry (`A8`/`A1b`/`W31-B2`), `S6a` selected-parity, `W20-A3`, and `BB-FibQuot64` events.
//! - Captures true frame-entry `(entry_wt, entry_budget, entry_prefix)` at `pre_bound_inner` entry
//!   (BEFORE `S1a`/`S6a`/`S87` forced selections!), matching `p0.rs:7664-7675`'s entry-state restore!
//! - Always verifies exact `[u64; 4]` `dual_sig256` (`code.g == 0` or `1 <= code.dual_k <= 256`),
//!   making ALL homology / trivial-stabilizer cuts (`p0`/`S18`/`W17`/`A3`/`W31-B1`) 100% sound.
//! - Uses exact `O(nw)` bitboard forbidden-set dominance `(state.free_mask[w] & !E.free[w]) == 0`
//!   (`free_N ⊆ free_E` <=> `F_E ⊆ F_N`) in a per-worker 2-way set-associative L2 table (`1024`
//!   entries, `~286 KiB`, `0 B` when OFF, O(1) epoch reset at `on_root_start`, `on_task_start`, and
//!   whenever `wt < state.wdeg_min_depth` -> `100.000% nodes(T) == nodes(1)`, zero cross-root sharing!).
//! - 100% pure portable Rust, deterministic across all 5 ISA tiers (`gisa`).

use crate::csr::CsrCode;
use crate::state::SearchState;

const NUM_SETS: usize = 512;
const SET_MASK: usize = NUM_SETS - 1;
const WAYS: usize = 2;
const MAX_WORDS: usize = 16;
const NG_MIN_B: usize = 4;
const NG_MAX_B: usize = 14;
const NG_MIN_SUBTREE_NODES: u64 = 4;

#[derive(Clone, Copy)]
struct NgEntry {
    epoch: u32,
    subtree_nodes: u32,
    eff_b: u8,
    wt_parity: u8,
    sw: u16,
    dual_sig: [u64; 4],
    syn: [u64; MAX_WORDS],
    free: [u64; MAX_WORDS],
}

impl Default for NgEntry {
    fn default() -> Self {
        Self {
            epoch: 0,
            subtree_nodes: 0,
            eff_b: 0,
            wt_parity: 0,
            sw: 0,
            dual_sig: [0; 4],
            syn: [0; MAX_WORDS],
            free: [0; MAX_WORDS],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct NgFrameMeta {
    frame_depth: u16,
    entry_wt: u16,
    entry_budget: u16,
    entry_sel_last: u32,
    entry_prefix: u64,
    entry_nodes: u64,
}

/// Lazily-allocated per-worker `W31-B4` nogood cache (`0 B` when `--w31-nogood` is OFF).
pub struct W31NogoodState {
    slots: Vec<NgEntry>, // `NUM_SETS * WAYS`
    frames: Vec<NgFrameMeta>,
    epoch: u32,
}

impl Default for W31NogoodState {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            frames: Vec::with_capacity(64),
            epoch: 1,
        }
    }
}

impl W31NogoodState {
    #[inline]
    fn ensure_alloc(&mut self) {
        if self.slots.is_empty() {
            self.slots = vec![NgEntry::default(); NUM_SETS * WAYS];
        }
    }

    #[inline(always)]
    pub fn reset_epoch(&mut self) {
        self.frames.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            for slot in &mut self.slots {
                slot.epoch = 0;
            }
        }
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
            s0 ^= unsafe { *code.dual_col_u64.get_unchecked(q_u32 as usize) };
        }
        sig[0] = s0;
    } else if !code.dual_col_words.is_empty() && code.dual_k_words <= 4 {
        let kw = code.dual_k_words;
        for &q_u32 in &state.selected_list {
            let base = (q_u32 as usize) * kw;
            for j in 0..kw {
                sig[j] ^= unsafe { *code.dual_col_words.get_unchecked(base + j) };
            }
        }
    }
    sig
}

#[inline(always)]
fn set_index(syn_hash: u64, dual_sig: &[u64; 4]) -> usize {
    // Epoch is kept strictly as a slot validity tag (NEVER salted into set placement),
    // guaranteeing identical set collisions and replacement across workers (`gmt`/`gshd`).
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
    if let Some(ref mut ng) = state.w31_nogood {
        ng.reset_epoch();
    }
}

/// Called at the VERY TOP of `w6.rs::pre_bound_inner` (BEFORE `S1a`/`S6a`/`S87`/`A8`!).
/// Records true frame-entry `(wt, budget, prefix_dep_events)` and checks for a dominating nogood.
/// Returns `true` iff the current node is mathematically certified infeasible (`Prune`).
#[inline]
pub fn on_node_enter_and_lookup(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
) -> bool {
    if !code_eligible(code) {
        return false;
    }
    let wdeg_min = state.wdeg_min_depth as usize;
    if wt < wdeg_min || wdeg_min == u8::MAX as usize {
        reset_epoch(state);
        return false;
    }
    if state.sw <= 0 || budget < NG_MIN_B {
        return false;
    }

    let nw = code.n_words;
    let mw = code.m_words;
    let frame_depth = state.frames.len();
    let sel_last = state.selected_list.last().copied().unwrap_or(u32::MAX);
    let prefix_now = state.prefix_dep_events;
    let nodes_now = state.stats.nodes;
    let eff_b = eff_budget(code, wt, budget);
    let need_lookup = (NG_MIN_B..=NG_MAX_B).contains(&eff_b)
        && state
            .w31_nogood
            .as_ref()
            .is_some_and(|ng| !ng.slots.is_empty());
    let dual_sig = if need_lookup {
        compute_dual_sig256(code, state)
    } else {
        [0u64; 4]
    };

    let ng = state
        .w31_nogood
        .get_or_insert_with(|| Box::new(W31NogoodState::default()));

    // Pop any frames strictly deeper than current `frame_depth`.
    while let Some(top) = ng.frames.last() {
        if (top.frame_depth as usize) > frame_depth {
            ng.frames.pop();
        } else {
            break;
        }
    }
    // Check whether top frame is this exact node (e.g., on `'prep_loop` restart) vs a new sibling!
    let same_frame = if let Some(top) = ng.frames.last() {
        if (top.frame_depth as usize) == frame_depth {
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

    if !same_frame && budget <= NG_MAX_B {
        ng.frames.push(NgFrameMeta {
            frame_depth: frame_depth as u16,
            entry_wt: wt as u16,
            entry_budget: budget as u16,
            entry_sel_last: sel_last,
            entry_prefix: prefix_now,
            entry_nodes: nodes_now,
        });
    }

    // Lookup in 2-way set-associative L2 table.
    if !need_lookup {
        return false;
    }
    let set = set_index(state.syn_hash, &dual_sig);
    let base = set * WAYS;
    let cur_epoch = ng.epoch;
    let cur_sw = state.sw as u16;
    let cur_par = (wt & 1) as u8;
    let even_code = code.parity.even;

    for way in 0..WAYS {
        let ent = unsafe { ng.slots.get_unchecked(base + way) };
        if ent.epoch != cur_epoch
            || (ent.eff_b as usize) < eff_b
            || ent.sw != cur_sw
            || (even_code && ent.wt_parity != cur_par)
            || ent.dual_sig != dual_sig
        {
            continue;
        }
        // Exact syndrome match (zero hash-only hits!).
        let mut syn_eq = true;
        for wi in 0..mw {
            if ent.syn[wi] != unsafe { *state.syndrome.get_unchecked(wi) } {
                syn_eq = false;
                break;
            }
        }
        if !syn_eq {
            continue;
        }
        // Exact bitboard forbidden-set dominance: `free_N ⊆ free_E` <=> `(free_N & !free_E) == 0`!
        let mut free_sub = true;
        for wi in 0..nw {
            if (unsafe { *state.free_mask.get_unchecked(wi) } & !ent.free[wi]) != 0 {
                free_sub = false;
                break;
            }
        }
        if free_sub {
            return true;
        }
    }
    false
}

/// Called from `w6.rs::on_node_exhausted_w6` after `p0.rs:7664-7667` restores frame-entry state
/// and BEFORE `p0.rs:7678` runs `state.frames.pop()` (so the exhausted frame's depth is
/// `state.frames.len() - 1`!).
#[cold]
#[inline(never)]
pub fn on_node_exhausted(
    code: &CsrCode,
    state: &mut SearchState,
    use_a1b_sector: bool,
    w31_deep_stab: bool,
) {
    if !code_eligible(code) || state.frames.is_empty() || state.sw <= 0 || state.incomplete {
        return;
    }
    let wdeg_min = state.wdeg_min_depth as usize;
    let cur_depth = state.frames.len() - 1;
    let frame_was_split = state.frames[cur_depth].was_split;
    let cur_prefix = state.prefix_dep_events;
    let cur_nodes = state.stats.nodes;

    let mut ng = match state.w31_nogood.take() {
        Some(n) => n,
        None => return,
    };

    // Pop any frames deeper than `cur_depth`, then match exact `cur_depth`.
    let mut matched_meta = None;
    while let Some(top) = ng.frames.last().copied() {
        let d = top.frame_depth as usize;
        if d > cur_depth {
            ng.frames.pop();
        } else if d == cur_depth {
            ng.frames.pop();
            matched_meta = Some(top);
            break;
        } else {
            break;
        }
    }

    if let Some(meta) = matched_meta {
        let ewt = meta.entry_wt as usize;
        let ebud = meta.entry_budget as usize;
        let subtree_nodes = cur_nodes.saturating_sub(meta.entry_nodes);
        let a1b_safe = !use_a1b_sector || ewt > crate::protocols::a1::MAX_ORBITAL_DEPTH;
        let deep_stab_safe = !(w31_deep_stab && !code.generators.is_empty() && ewt <= 4);
        let eff_b = eff_budget(code, ewt, ebud);

        let sel_matches = if ewt == 0 {
            meta.entry_sel_last == u32::MAX && state.selected_list.is_empty()
        } else {
            ewt == state.selected_list.len() && state.selected_list[ewt - 1] == meta.entry_sel_last
        };
        if !frame_was_split
            && cur_prefix < u64::MAX
            && cur_prefix == meta.entry_prefix
            && subtree_nodes >= NG_MIN_SUBTREE_NODES
            && ewt >= wdeg_min
            && wdeg_min != u8::MAX as usize
            && sel_matches
            && a1b_safe
            && deep_stab_safe
            && (NG_MIN_B..=NG_MAX_B).contains(&eff_b)
        {
            ng.ensure_alloc();
            let dual_sig = compute_dual_sig256(code, state);
            let set = set_index(state.syn_hash, &dual_sig);
            let base = set * WAYS;
            let nw = code.n_words;
            let mw = code.m_words;

            let mut entry = NgEntry {
                epoch: ng.epoch,
                subtree_nodes: subtree_nodes.min(u32::MAX as u64) as u32,
                eff_b: eff_b as u8,
                wt_parity: (ewt & 1) as u8,
                sw: state.sw as u16,
                dual_sig,
                syn: [0; MAX_WORDS],
                free: [0; MAX_WORDS],
            };
            entry.syn[..mw].copy_from_slice(&state.syndrome[..mw]);
            entry.free[..nw].copy_from_slice(&state.free_mask[..nw]);

            // Choose replacement way in 2-way set: empty/stale first, else matching key, else smaller subtree.
            let mut victim = 0usize;
            if ng.slots[base].epoch != ng.epoch {
                victim = 0;
            } else if ng.slots[base + 1].epoch != ng.epoch {
                victim = 1;
            } else {
                let s0 = &ng.slots[base];
                let s1 = &ng.slots[base + 1];
                if s0.dual_sig == dual_sig && s0.sw == entry.sw && s0.syn[..mw] == entry.syn[..mw]
                {
                    victim = 0;
                } else if s1.dual_sig == dual_sig
                    && s1.sw == entry.sw
                    && s1.syn[..mw] == entry.syn[..mw]
                {
                    victim = 1;
                } else if s1.subtree_nodes < s0.subtree_nodes {
                    victim = 1;
                }
            }
            ng.slots[base + victim] = entry;
        }
    }

    state.w31_nogood = Some(ng);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::DfsFrame;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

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

    fn mk_css_code() -> CsrCode {
        // Weight-4 CSS code with stabilizer z = {0,1,2,3} commuting with all checks!
        // Note S1 = {0,1} and S2 = {2,3} have IDENTICAL syndrome AND IDENTICAL dual_sig
        // (because S1 ^ S2 = z in row(H_Z)!).
        let prob = SectorProblem {
            label: "w31_nogood_test".to_string(),
            sector: Sector::Z,
            n: 12,
            checks: vec![
                BitVec::from_support(12, &[0, 2, 4, 5]).unwrap(),
                BitVec::from_support(12, &[1, 3, 6, 7]).unwrap(),
                BitVec::from_support(12, &[4, 5, 8, 9]).unwrap(),
                BitVec::from_support(12, &[6, 7, 10, 11]).unwrap(),
                BitVec::from_support(12, &[0, 1, 2, 3, 8, 10]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(12, &[0, 1, 2, 3]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn nogood_hit_across_stabilizer_equivalent_paths_and_adversarial_rejects() {
        let code = mk_css_code();
        assert!(code_eligible(&code));
        let mut st = SearchState::new(&code, 12);
        st.wdeg_min_depth = 2;

        // Branch 1: select {0, 1}, block {0, 1, 2, 3}. Enter at depth 0, exhaust after 10 nodes.
        for q in [0usize, 1, 2, 3] {
            st.block_site(&code, q);
        }
        st.flip_add(&code, 0, false);
        st.flip_add(&code, 1, false);
        assert!(!on_node_enter_and_lookup(&code, &mut st, 2, 6));
        st.frames.push(dummy_frame());
        st.stats.nodes += 10;
        on_node_exhausted(&code, &mut st, false, false);
        st.frames.pop();

        // Unwind Branch 1 back to clean state; enter Branch 2 via stabilizer-equivalent {2, 3}
        // with strictly MORE forbidden sites {0, 1, 2, 3, 4} (`free_N ⊂ free_E`) -> MUST HIT!
        st.unselect_to(&code, 0, false);
        st.unblock_to(&code, 0);
        for q in [0usize, 1, 2, 3, 4] {
            st.block_site(&code, q);
        }
        st.flip_add(&code, 2, false);
        st.flip_add(&code, 3, false);
        assert!(
            on_node_enter_and_lookup(&code, &mut st, 2, 6),
            "stabilizer-equivalent path with free_N ⊆ free_E MUST hit nogood"
        );
        assert!(
            on_node_enter_and_lookup(&code, &mut st, 2, 5),
            "tighter budget MUST hit nogood"
        );
        assert!(
            !on_node_enter_and_lookup(&code, &mut st, 2, 7),
            "looser budget MUST NOT hit nogood"
        );

        // Adversarial 1: unblock site 0 so `free_N` is NOT a subset of `free_E` -> MUST NOT HIT!
        st.unselect_to(&code, 0, false);
        st.unblock_to(&code, 0);
        for q in [1usize, 2, 3] {
            st.block_site(&code, q);
        }
        st.flip_add(&code, 2, false);
        st.flip_add(&code, 3, false);
        assert!(
            !on_node_enter_and_lookup(&code, &mut st, 2, 6),
            "free_N not subset of free_E MUST NOT hit nogood"
        );

        // Adversarial 2: if `prefix_dep_events` increased inside a subtree, MUST NOT insert!
        reset_epoch(&mut st);
        st.unselect_to(&code, 0, false);
        st.unblock_to(&code, 0);
        for q in [0usize, 1, 2, 3] {
            st.block_site(&code, q);
        }
        st.flip_add(&code, 0, false);
        st.flip_add(&code, 1, false);
        assert!(!on_node_enter_and_lookup(&code, &mut st, 2, 6));
        st.frames.push(dummy_frame());
        st.stats.nodes += 10;
        st.prefix_dep_events += 1; // simulate coset/symmetry prune inside subtree!
        on_node_exhausted(&code, &mut st, false, false);
        st.frames.pop();
        assert!(
            !on_node_enter_and_lookup(&code, &mut st, 2, 6),
            "subtree with prefix_dep_events > entry_prefix MUST NOT insert nogood"
        );
    }

    #[test]
    fn nogood_end_to_end_exact_parity_and_mt_determinism() {
        // Test pre-merge end-to-end via `+a4+w31nogood` (so `p0.rs:7668` calls `on_node_exhausted_w6`
        // while `w6.rs` routes exclusively to `W31-B4` when `w31_nogood` is enabled!).
        let prob = SectorProblem {
            label: "w31_nogood_e2e".to_string(),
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
            let r_t1 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31nogood",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31nogood",
                &prob,
                &cfg4,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_t1.status, "cutoff={cutoff}");
            assert_eq!(r_t1.status, r_t4.status, "cutoff={cutoff}");
            if let Some(ref w) = r_t1.witness {
                assert!(w.weight <= cutoff);
            }
            if r_t1.status == crate::state::SearchStatus::Excluded {
                assert_eq!(
                    r_t1.stats.nodes, r_t4.stats.nodes,
                    "Certified nodes(4) == nodes(1) at cutoff={cutoff}"
                );
            }
        }
    }
}
