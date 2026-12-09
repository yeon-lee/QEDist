//! Wave 32 `W32-B2` (`--w32-cut-bank` / `+w32bank`):
//! Explicit Ancestor `CutBank` (`<= 24` Full-Ambient `row(H_X)` Equations) + `u32` Bitmask
//! Child Water-Fill & 1-Flip Odd Repair (runs BEFORE `S18-Cut`!).
//!
//! Mathematical proof (100% pure `H_X`, `0` prefix/coset dependence, `gmt`/`gisa`/`gshd` exact):
//! - At a surviving parent node `P` (`wt >= wdeg_min_depth`, `d4_valid`), harvests up to `24`
//!   full-ambient `row(H_X)` equations `u_i = H_{c1} ^ H_{c2}` (cancelling saturated `B_2` sites
//!   from `P`'s `D4` dual!), recording `tag[q]: u32` (`bit i = 1` iff `q in u_i`) and up to `4`
//!   pairwise-disjoint-on-`free_P` families `independent[0..4]`.
//! - At any descendant `C` (`free_C ⊆ free_P`):
//!   1. Exact child parity across ALL selections since `P` (branched AND forced!):
//!      `odd = parent_odd ^ XOR_{q in selected_list[parent_sel_len..]} tag[q]`.
//!      Captures parent-EVEN cuts that flipped ODD at child!
//!   2. Over `active_sites = {q in free_P : tag[q] != 0}` filtered by `!state.is_forbidden(q)`:
//!      form `G_0 = OR_{q in F_C} tag[q]`, `G_2 = OR_{load4 >= 2} tag[q]`, `G_4 = OR_{load4 == 4} tag[q]`.
//!      - `(odd & !G_0) != 0` => an odd `row(H_X)` cut has ZERO free sites -> instant `Prune`!
//!      - For each disjoint family `f`, `active = independent[f] & odd`:
//!        `gain_f = 2 * ((active & !G_4).count_ones() + (active & !G_2).count_ones())`.
//!        Since `active` cuts are pairwise disjoint on `F_C ⊆ F_P`, adding `+4` on `!G_2` and `+2`
//!        on `G_2 & !G_4` preserves `load4[q] <= 4` everywhere!
//!   3. 1-Flip Odd Repair (`r = u_i ^ H_c` for an even-flipped cut `u_i` hitting last selected `v`
//!      and odd check `c in vc(v)`): excludes `J = OR_{q in r ∩ F_C} tag[q]` from `independent[f]`
//!      so `r` never shares a free site with retained cuts (`r ∩ F_C == ∅` -> instant `Prune`)!
//! - 100% pure portable Rust, lazily allocated (`0 B` when OFF).

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_CUTS: usize = 24;
const MAX_FAMS: usize = 4;
const MAX_BANK_DEPTH: usize = 64;
const MAX_BANK_N: usize = 4096;
const MAX_SEL_PREFIX: usize = 64;

#[derive(Clone, Debug)]
struct CutBankFrame {
    frame_depth: u16,
    sel_len: u8,
    sel_sites: [u32; MAX_SEL_PREFIX],
    parent_odd: u32,
    independent: [u32; MAX_FAMS],
    /// Parent `free_mask` snapshot to verify `free_C ⊆ free_P` at runtime!
    parent_free: Vec<u64>,
    /// Full-ambient `tag[q]` (`len == code.n`): bit `i` set iff qubit `q` is in `u_i`.
    tag: Vec<u32>,
    /// Compact list of `q in free_P` with `tag[q] != 0` (typically `~40..120` sites!).
    active_sites: Vec<u16>,
    /// Full-ambient support CSR of each harvested cut `u_i` (for exact 1-flip odd repair).
    cut_off: [u16; MAX_CUTS + 1],
    cut_sites: Vec<u16>,
}

impl CutBankFrame {
    #[inline(always)]
    fn is_valid_ancestor(&self, frame_depth: usize, selected_list: &[u32], cur_free: &[u64]) -> bool {
        let sl = self.sel_len as usize;
        if (self.frame_depth as usize) >= frame_depth
            || sl > selected_list.len()
            || self.sel_sites[..sl] != selected_list[..sl]
            || self.parent_free.len() != cur_free.len()
        {
            return false;
        }
        for w in 0..cur_free.len() {
            if (cur_free[w] & !self.parent_free[w]) != 0 {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    fn matches_prefix(&self, frame_depth: usize, selected_list: &[u32]) -> bool {
        let sl = self.sel_len as usize;
        (self.frame_depth as usize) <= frame_depth
            && sl <= selected_list.len()
            && self.sel_sites[..sl] == selected_list[..sl]
    }
}

/// Lazily-allocated per-worker ancestor `CutBank` stack (`0 B` when `--w32-cut-bank` is OFF).
#[derive(Clone, Debug, Default)]
pub struct W32CutBankStack {
    frames: Vec<CutBankFrame>,
}

impl W32CutBankStack {
    #[inline(always)]
    pub fn clear(&mut self) {
        self.frames.clear();
    }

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

    #[inline(always)]
    fn deepest_ancestor(
        &self,
        frame_depth: usize,
        selected_list: &[u32],
        cur_free: &[u64],
    ) -> Option<&CutBankFrame> {
        for f in self.frames.iter().rev() {
            if f.is_valid_ancestor(frame_depth, selected_list, cur_free) {
                return Some(f);
            }
        }
        None
    }
}

#[inline(always)]
pub fn clear_stack(state: &mut SearchState) {
    if let Some(ref mut stk) = state.w32_cutbank {
        stk.clear();
    }
}

#[inline(always)]
fn eff_budget(code: &CsrCode, wt: usize, budget: usize) -> usize {
    budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0))
}

/// Harvest up to `MAX_CUTS = 24` full-ambient `row(H_X)` 2-check XOR equations cancelling `B_2`
/// sites at a surviving parent node (`post_bound_inner` when `state.d4_valid`).
#[inline]
pub fn snapshot_parent_cutbank(code: &CsrCode, state: &mut SearchState, wt: usize) {
    let wdeg_min = state.wdeg_min_depth as usize;
    if wdeg_min == u8::MAX as usize
        || wt < wdeg_min
        || !state.d4_valid
        || state.sw <= 0
        || code.n == 0
        || code.n > MAX_BANK_N
        || state.selected_list.len() > MAX_SEL_PREFIX
    {
        return;
    }
    let frame_depth = state.frames.len();
    let nw = code.n_words;
    let n = code.n;

    // Collect up to 24 `B_2` sites (`free_mask & b2`) that drive `S18` bottlenecks.
    let mut b2_sites = [0usize; 32];
    let mut nb2 = 0usize;
    'b2_scan: for w in 0..nw {
        let mut m = state.free_mask[w] & state.d4_scratch.b2[w];
        let base = w << 6;
        while m != 0 {
            let q = base + (m.trailing_zeros() as usize);
            m &= m - 1;
            if q >= n {
                break;
            }
            b2_sites[nb2] = q;
            nb2 += 1;
            if nb2 >= 32 {
                break 'b2_scan;
            }
        }
    }
    if nb2 == 0 {
        return;
    }

    // Build up to `MAX_CUTS` distinct 2-check XOR equations `(c1, c2)` sharing a `B_2` site.
    // Include BOTH odd-XOR pairs (1 unsat + 1 sat) AND even-XOR pairs (2 sat or 2 unsat)
    // so parent-EVEN cuts that flip ODD at child are captured!
    let mut pairs = [(0usize, 0usize); MAX_CUTS];
    let mut npairs = 0usize;
    'pair_scan: for i in 0..nb2 {
        let q = b2_sites[i];
        let vc = code.vc(q);
        if vc.len() < 2 {
            continue;
        }
        // Prefer pairing an unsatisfied check with a satisfied check first, then sat+sat.
        let mut unsat_c = usize::MAX;
        for &c_u32 in vc {
            let c = c_u32 as usize;
            if state.unsatisfied(c) {
                unsat_c = c;
                break;
            }
        }
        if unsat_c != usize::MAX {
            for &c2_u32 in vc {
                let c2 = c2_u32 as usize;
                if c2 == unsat_c {
                    continue;
                }
                let p = if unsat_c < c2 { (unsat_c, c2) } else { (c2, unsat_c) };
                if pairs[..npairs].contains(&p) {
                    continue;
                }
                pairs[npairs] = p;
                npairs += 1;
                if npairs >= MAX_CUTS {
                    break 'pair_scan;
                }
                break; // at most 1 odd-pair per `B_2` site first to spread coverage
            }
        }
        // Also harvest 1 sat+sat pair per `B_2` site (parent-EVEN cut that flips ODD at child!).
        if npairs < MAX_CUTS {
            let mut s1 = usize::MAX;
            let mut s2 = usize::MAX;
            for &c_u32 in vc {
                let c = c_u32 as usize;
                if !state.unsatisfied(c) {
                    if s1 == usize::MAX {
                        s1 = c;
                    } else {
                        s2 = c;
                        break;
                    }
                }
            }
            if s2 != usize::MAX {
                let p = if s1 < s2 { (s1, s2) } else { (s2, s1) };
                if !pairs[..npairs].contains(&p) {
                    pairs[npairs] = p;
                    npairs += 1;
                    if npairs >= MAX_CUTS {
                        break 'pair_scan;
                    }
                }
            }
        }
    }
    if npairs == 0 {
        return;
    }

    // Materialize full-ambient XOR supports `u_i = H_{c1} ^ H_{c2}`, `tag[q]`, `parent_odd`,
    // and compact `active_sites` (`q in free_P` with `tag[q] != 0`).
    let mut tag = vec![0u32; n];
    let mut parent_odd = 0u32;
    let mut cut_off = [0u16; MAX_CUTS + 1];
    let mut cut_sites: Vec<u16> = Vec::with_capacity(npairs * 16);
    let mut tmp_sup: Vec<u16> = Vec::with_capacity(32);
    let mut num_cuts = 0usize;

    for idx in 0..npairs {
        let (c1, c2) = pairs[idx];
        let r1 = code.hr(c1);
        let r2 = code.hr(c2);
        // Symmetric difference of two sorted `u32` slices `r1` and `r2`.
        tmp_sup.clear();
        let (mut a, mut b) = (0usize, 0usize);
        while a < r1.len() && b < r2.len() {
            let qa = r1[a];
            let qb = r2[b];
            if qa < qb {
                tmp_sup.push(qa as u16);
                a += 1;
            } else if qb < qa {
                tmp_sup.push(qb as u16);
                b += 1;
            } else {
                a += 1;
                b += 1;
            }
        }
        while a < r1.len() {
            tmp_sup.push(r1[a] as u16);
            a += 1;
        }
        while b < r2.len() {
            tmp_sup.push(r2[b] as u16);
            b += 1;
        }
        if tmp_sup.is_empty() || cut_sites.len() + tmp_sup.len() > u16::MAX as usize {
            continue;
        }
        let bit = 1u32 << num_cuts;
        if state.unsatisfied(c1) ^ state.unsatisfied(c2) {
            parent_odd |= bit;
        }
        cut_off[num_cuts] = cut_sites.len() as u16;
        for &q_u16 in &tmp_sup {
            tag[q_u16 as usize] |= bit;
            cut_sites.push(q_u16);
        }
        num_cuts += 1;
    }
    cut_off[num_cuts] = cut_sites.len() as u16;
    if num_cuts == 0 {
        return;
    }

    // Collect `active_sites` (`q in free_P` with `tag[q] != 0`) and conflict graph `adj[i]: u32`
    // (`bit j` set iff cuts `i` and `j` share at least one site in `free_P`!).
    let mut active_sites: Vec<u16> = Vec::with_capacity(num_cuts * 8);
    let mut adj = [0u32; MAX_CUTS];
    for w in 0..nw {
        let mut fm = state.free_mask[w];
        let base = w << 6;
        while fm != 0 {
            let q = base + (fm.trailing_zeros() as usize);
            fm &= fm - 1;
            if q >= n {
                break;
            }
            let t = tag[q];
            if t != 0 {
                active_sites.push(q as u16);
                let mut m = t;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    adj[i] |= t;
                }
            }
        }
    }

    // Partition/pack up to `MAX_FAMS = 4` greedy maximal independent (pairwise-disjoint on `free_P`)
    // families, rotating the start index across families so every cut appears in at least one family.
    let mut independent = [0u32; MAX_FAMS];
    let mut covered = 0u32;
    for f in 0..MAX_FAMS {
        let mut fam = 0u32;
        let mut blocked = 0u32;
        // First pass: prefer cuts not yet covered by earlier families.
        for pass in 0..2 {
            for off in 0..num_cuts {
                let i = (off + f * 3) % num_cuts;
                let bit = 1u32 << i;
                if (blocked & bit) != 0 {
                    continue;
                }
                if pass == 0 && (covered & bit) != 0 {
                    continue;
                }
                fam |= bit;
                blocked |= adj[i];
            }
        }
        independent[f] = fam;
        covered |= fam;
    }

    let mut sel_sites = [0u32; MAX_SEL_PREFIX];
    let sl = state.selected_list.len();
    sel_sites[..sl].copy_from_slice(&state.selected_list[..sl]);

    let frame = CutBankFrame {
        frame_depth: frame_depth as u16,
        sel_len: sl as u8,
        sel_sites,
        parent_odd,
        independent,
        parent_free: state.free_mask[..nw].to_vec(),
        tag,
        active_sites,
        cut_off,
        cut_sites,
    };

    let stk = state
        .w32_cutbank
        .get_or_insert_with(|| Box::new(W32CutBankStack::default()));
    stk.sync(frame_depth, &state.selected_list, wdeg_min);
    if let Some(top) = stk.frames.last() {
        if top.frame_depth as usize == frame_depth && top.sel_len as usize == sl {
            stk.frames.pop();
        }
    }
    // Never evict an older live ancestor frame (preserves strict path-owned determinism!).
    if stk.frames.len() < MAX_BANK_DEPTH {
        stk.frames.push(frame);
    }
}

/// Evaluate ancestor `CutBank` on child `C` right AFTER `D2` and BEFORE `S18-Cut` (`post_dual_w6`).
/// Returns `PruneDecision::Prune(PruneReason::Fractional)` if either:
/// 1. Any odd `row(H_X)` cut in `CutBank` has zero free sites (`(odd & !G_0) != 0`), OR
/// 2. Disjoint-family `D2` water-fill (or 1-flip odd repair) proves `2*T_d2 + gain > 4*B_eff`!
#[inline]
pub fn eval_child_cutbank_pre_s18(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
) -> PruneDecision {
    let wdeg_min = state.wdeg_min_depth as usize;
    if wdeg_min == u8::MAX as usize
        || wt < wdeg_min
        || state.selected_list.len() < wdeg_min
        || !state.used_bitboard_d2
        || state.completion_denom != 2
        || state.completion_total < 0
        || state.sw <= 0
    {
        return PruneDecision::Continue;
    }
    let frame_depth = state.frames.len();
    {
        let Some(ref mut stk) = state.w32_cutbank else {
            return PruneDecision::Continue;
        };
        stk.sync(frame_depth, &state.selected_list, wdeg_min);
    }
    let Some(stk) = state.w32_cutbank.as_deref() else {
        return PruneDecision::Continue;
    };
    let nw = code.n_words;
    let Some(bank) = stk.deepest_ancestor(frame_depth, &state.selected_list, &state.free_mask[..nw])
    else {
        return PruneDecision::Continue;
    };

    // 1. Exact child parity across ALL selections since `bank` (branched AND forced!).
    let mut odd = bank.parent_odd;
    for &q_u32 in &state.selected_list[bank.sel_len as usize..] {
        let q = q_u32 as usize;
        if q < bank.tag.len() {
            odd ^= bank.tag[q];
        }
    }

    // 2. Build `G_0`, `G_2`, `G_4` over `bank.active_sites` that are still free in child `C`.
    let mut g0 = 0u32;
    let mut g2 = 0u32;
    let mut g4 = 0u32;
    for &q_u16 in &bank.active_sites {
        let q = q_u16 as usize;
        let w = q >> 6;
        let bit = 1u64 << (q & 63);
        if (state.free_mask[w] & bit) == 0 {
            continue;
        }
        let t = bank.tag[q];
        g0 |= t;
        if (state.load_ge1[w] & bit) != 0 {
            g2 |= t;
            if (state.load_ge2[w] & bit) != 0 {
                g4 |= t;
            }
        }
    }

    // Catch `#56` #5b: any odd `row(H_X)` cut with zero free sites -> instant `Prune`!
    if (odd & !g0) != 0 {
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let eff_b = eff_budget(code, wt, budget).min(code.n) as i64;
    let base_q4 = 2i64.saturating_mul(state.completion_total);
    let target_q4 = 4i64 * eff_b;

    let mut best_gain = 0i64;
    for &fam in &bank.independent {
        let active = fam & odd;
        if active == 0 {
            continue;
        }
        let g = 2i64 * (((active & !g4).count_ones() + (active & !g2).count_ones()) as i64);
        if g > best_gain {
            best_gain = g;
        }
    }
    if base_q4 + best_gain > target_q4 {
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    // 3. 1-Flip Odd Repair (`r = u_i ^ H_c`) when within 1 cut (`+4`) of pruning!
    if base_q4 + best_gain + 4 > target_q4 && state.selected_list.len() > bank.sel_len as usize {
        let v = *state.selected_list.last().unwrap() as usize;
        if v < bank.tag.len() {
            // Cuts that hit `v` and are currently EVEN (`!odd`).
            let mut even_hitting_v = bank.tag[v] & !odd;
            let mut tried_u = 0usize;
            while even_hitting_v != 0 && tried_u < 2 {
                let ci = even_hitting_v.trailing_zeros() as usize;
                even_hitting_v &= even_hitting_v - 1;
                tried_u += 1;
                let u_sup = &bank.cut_sites[bank.cut_off[ci] as usize..bank.cut_off[ci + 1] as usize];

                // Pair with up to 2 unsatisfied checks `c in vc(v)` so `r = u_i ^ H_c` is ODD!
                let mut tried_c = 0usize;
                for &c_u32 in code.vc(v) {
                    let c = c_u32 as usize;
                    if !state.unsatisfied(c) {
                        continue;
                    }
                    tried_c += 1;
                    let hc = code.hr(c);
                    // Stream symmetric difference `r = u_sup ^ hc` restricted to `free_mask`,
                    // tracking `r_has_free`, `max_l4`, and conflict mask `j_conf = OR_{q in r ∩ F} tag[q]`.
                    let mut r_has_free = false;
                    let mut max_l4 = 0i64;
                    let mut j_conf = 0u32;
                    let (mut a, mut b) = (0usize, 0usize);
                    while a < u_sup.len() || b < hc.len() {
                        let q = if a < u_sup.len() && b < hc.len() {
                            let qa = u_sup[a] as usize;
                            let qb = hc[b] as usize;
                            if qa < qb {
                                a += 1;
                                qa
                            } else if qb < qa {
                                b += 1;
                                qb
                            } else {
                                a += 1;
                                b += 1;
                                continue;
                            }
                        } else if a < u_sup.len() {
                            let qa = u_sup[a] as usize;
                            a += 1;
                            qa
                        } else {
                            let qb = hc[b] as usize;
                            b += 1;
                            qb
                        };
                        let w = q >> 6;
                        let bit = 1u64 << (q & 63);
                        if (state.free_mask[w] & bit) == 0 {
                            continue;
                        }
                        r_has_free = true;
                        j_conf |= bank.tag[q];
                        let l4 = if (state.load_ge2[w] & bit) != 0 {
                            4i64
                        } else if (state.load_ge1[w] & bit) != 0 {
                            2i64
                        } else {
                            0i64
                        };
                        if l4 > max_l4 {
                            max_l4 = l4;
                        }
                    }
                    if !r_has_free {
                        // Repaired odd `row(H_X)` cut has ZERO free sites -> instant `Prune`!
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    let r_gain = 4 - max_l4;
                    if r_gain > 0 {
                        for &fam in &bank.independent {
                            let active = (fam & odd) & !j_conf;
                            let g = r_gain
                                + 2i64
                                    * (((active & !g4).count_ones() + (active & !g2).count_ones())
                                        as i64);
                            if base_q4 + g > target_q4 {
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                        }
                    }
                    if tried_c >= 2 {
                        break;
                    }
                }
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
    use crate::state::DfsFrame;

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
    fn cutbank_captures_parent_even_cut_flipping_odd_at_child_and_prunes() {
        // Non-even 6-site code:
        // c0 = [0, 1, 2], c1 = [1, 3, 4], c2 = [0, 5].
        // At parent P (`selected = [5]`): c2 is unsat, c0 and c1 are BOTH satisfied!
        // Site 1 is `B_2` (`load4 = 4`), so CutBank harvests parent-EVEN cut `u_0 = c0 ^ c1 = {0, 2, 3, 4}`!
        // Descend to child C selecting `0` (`u_0` flips from EVEN -> ODD!) and blocking `{2, 3, 4}` ->
        // `u_0` is ODD with ZERO free sites (`odd & !G_0 != 0`) -> instant `Prune(Fractional)`!
        let prob = SectorProblem {
            label: "w32_bank_test".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: vec![
                BitVec::from_support(6, &[0, 1, 2]).unwrap(),
                BitVec::from_support(6, &[1, 3, 4]).unwrap(),
                BitVec::from_support(6, &[0, 5]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 6);
        st.wdeg_min_depth = 1;
        st.block_site(&code, 5);
        st.flip_add(&code, 5, false);
        st.d4_valid = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = 1 << 1; // site 1 is B_2
        st.d4_scratch.total = 2;

        snapshot_parent_cutbank(&code, &mut st, 1);
        assert!(st.w32_cutbank.is_some());

        // Descend to child C selecting 0 and blocking 2, 3, 4:
        st.frames.push(dummy_frame());
        st.block_site(&code, 0);
        st.flip_add(&code, 0, false);
        st.block_site(&code, 2);
        st.block_site(&code, 3);
        st.block_site(&code, 4);
        st.used_bitboard_d2 = true;
        st.completion_denom = 2;
        st.completion_total = 0;

        let dec = eval_child_cutbank_pre_s18(&code, &mut st, 2, 2);
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Fractional)));
    }

    #[test]
    fn cutbank_mt_determinism_and_exact_parity_vs_p0() {
        // Extended Hamming `[16, 11, 4]` CSS code (`d_exact == 4`):
        // guaranteed `SearchStatus::Excluded` at `cutoff = 3` and `Witness(w=4)` at `cutoff = 4`!
        let prob = SectorProblem {
            label: "w32_bank_mt_ext16".to_string(),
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
                "w28-base+w32bank",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w32bank",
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
