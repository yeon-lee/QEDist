//! Protocol `S1b`: 2-XOR Equivalence & Bipartition Component Propagation.
//!
//! Strictly implements `docs/proposals/search_protocols.md §4.2 (Rule S1.4)` and
//! `verify/soundness_audit.md` (`Cond S1b-1`):
//! - Collects all checks with `avail_deg == 2` (`A_i = {u_i, v_i}`, parity `s_i in {0, 1}`).
//! - Runs 2-coloring BFS on the active 2-XOR graph:
//!   - Odd-parity cycle => instant `Prune(Custom)`!
//!   - Computes disjoint component minimum weight `M_2 = sum_k min(|L_k|, |R_k|)` -> if `M_2 > b`, PRUNE!
//!   - Checks side feasibility (`M_2 - m_k + |X| > b`, or stabilizer slack violation `|X ∩ g_red| > slack[g]`).
//!   - **`Cond S1b-1` (Mandatory Audit Guard)**: Immediately `break`s out of the component loop
//!     upon forcing ANY component side (so stale `M_2` is NEVER used against `C_{k+1}`!), and
//!     checks `bad > 0` and `sw == 0` after every forced-1!

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason, SearchProtocol};
use crate::state::{SearchState, Witness};

#[inline(always)]
fn check_deg2_pair(code: &CsrCode, state: &SearchState, row: usize) -> Option<(u32, u32)> {
    if code.single_word_checks {
        let m = state.avail_word(code, row);
        if m.count_ones() != 2 {
            return None;
        }
        let start = unsafe { *code.hr_off.get_unchecked(row) } as usize;
        let p1 = m.trailing_zeros() as usize;
        let m2 = m & (m - 1);
        let p2 = m2.trailing_zeros() as usize;
        let u = unsafe { *code.hr_cols.get_unchecked(start + p1) };
        let v = unsafe { *code.hr_cols.get_unchecked(start + p2) };
        Some((u, v))
    } else {
        let mut found = [0u32; 2];
        let mut cnt = 0usize;
        for &s_u32 in code.hr(row) {
            if !state.is_forbidden(s_u32 as usize) {
                if cnt == 2 {
                    return None;
                }
                found[cnt] = s_u32;
                cnt += 1;
            }
        }
        if cnt == 2 {
            Some((found[0], found[1]))
        } else {
            None
        }
    }
}

/// Check if selecting all sites in `side` violates any stabilizer slack.
#[inline]
fn side_violates_coset(code: &CsrCode, state: &SearchState, side: &[u32]) -> bool {
    if side.is_empty() {
        return false;
    }
    // Small stack counter for stabilizers touched by `side`.
    let mut touched: Vec<(u32, i32)> = Vec::new();
    for &u_u32 in side {
        for &g_u32 in code.vg(u_u32 as usize) {
            let sl = state.slack_i32(code, g_u32 as usize);
            if sl <= 0 {
                return true;
            }
            if let Some(entry) = touched.iter_mut().find(|e| e.0 == g_u32) {
                entry.1 += 1;
                if entry.1 > sl {
                    return true;
                }
            } else {
                touched.push((g_u32, 1));
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug)]
pub struct S1bProtocol {
    pub use_coset: bool,
}

impl S1bProtocol {
    pub fn new(use_coset: bool) -> Self {
        Self { use_coset }
    }
}

impl SearchProtocol for S1bProtocol {
    const USES_FORCED_SELECT: bool = true;
    const HOOK_PRE_BOUND: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        "S1b"
    }

    #[inline(always)]
    fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        // Trigger cheaply: only collect deg-2 checks from `state.syndrome` (odd deg-2 checks)
        // plus satisfied deg-2 checks touching those vertices (keeps work O(|V_2| + |E_2|)!).
        let mut edges: Vec<(u32, u32, u8)> = Vec::new();
        let mut active_verts: Vec<u32> = Vec::new();

        for wi in 0..code.m_words {
            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
            let base = wi << 6;
            while bits != 0 {
                let row = base + (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                if let Some((u, v)) = check_deg2_pair(code, state, row) {
                    edges.push((u, v, 1));
                    active_verts.push(u);
                    active_verts.push(v);
                }
            }
        }

        if edges.len() < 2 {
            return PruneDecision::Continue;
        }

        // Expand 1 hop into satisfied deg-2 checks touching active_verts.
        active_verts.sort_unstable();
        active_verts.dedup();
        let mut sat_checks: Vec<u32> = Vec::new();
        for &v in &active_verts {
            for &c_u32 in code.vc(v as usize) {
                if !state.unsatisfied(c_u32 as usize) {
                    sat_checks.push(c_u32);
                }
            }
        }
        sat_checks.sort_unstable();
        sat_checks.dedup();
        for &c_u32 in &sat_checks {
            if let Some((u, v)) = check_deg2_pair(code, state, c_u32 as usize) {
                edges.push((u, v, 0));
                active_verts.push(u);
                active_verts.push(v);
            }
        }
        active_verts.sort_unstable();
        active_verts.dedup();

        let nv = active_verts.len();
        let idx_of = |site: u32| -> usize { active_verts.binary_search(&site).unwrap() };

        let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); nv];
        for &(u, v, par) in &edges {
            let iu = idx_of(u);
            let iv = idx_of(v);
            adj[iu].push((iv, par));
            adj[iv].push((iu, par));
        }

        // 2-coloring BFS into connected components.
        let mut color = vec![-1i8; nv];
        let mut comps: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
        let mut queue = Vec::new();

        for start in 0..nv {
            if color[start] != -1 {
                continue;
            }
            color[start] = 0;
            queue.clear();
            queue.push(start);
            let mut left = Vec::new();
            let mut right = Vec::new();
            let mut qhead = 0usize;
            while qhead < queue.len() {
                let cur = queue[qhead];
                qhead += 1;
                if color[cur] == 0 {
                    left.push(active_verts[cur]);
                } else {
                    right.push(active_verts[cur]);
                }
                for &(nxt, par) in &adj[cur] {
                    let expected = color[cur] ^ (par as i8);
                    if color[nxt] == -1 {
                        color[nxt] = expected;
                        queue.push(nxt);
                    } else if color[nxt] != expected {
                        // Odd-parity cycle conflict!
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                }
            }
            comps.push((left, right));
        }

        let m2: usize = comps.iter().map(|(l, r)| l.len().min(r.len())).sum();
        if m2 > *budget {
            return PruneDecision::Prune(PruneReason::Custom);
        }

        // Side-feasibility forcing (Cond S1b-1: immediately return/break on first forced component!).
        for (left, right) in &comps {
            let mk = left.len().min(right.len());
            let left_infeas = (!left.is_empty() && m2 - mk + left.len() > *budget)
                || (self.use_coset && side_violates_coset(code, state, left));
            let right_infeas = (!right.is_empty() && m2 - mk + right.len() > *budget)
                || (self.use_coset && side_violates_coset(code, state, right));

            if left_infeas && right_infeas {
                return PruneDecision::Prune(PruneReason::Custom);
            }
            if left_infeas || right_infeas {
                let (force_zero, force_one) = if left_infeas {
                    (left.as_slice(), right.as_slice())
                } else {
                    (right.as_slice(), left.as_slice())
                };
                for &u in force_zero {
                    state.block_site(code, u as usize);
                }
                for &u_u32 in force_one {
                    let u = u_u32 as usize;
                    if state.is_forbidden(u) {
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                    if *budget == 0 {
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                    state.block_site(code, u);
                    state.flip_add(code, u, self.use_coset);
                    *wt += 1;
                    *budget -= 1;
                    if state.bad > 0 {
                        return PruneDecision::Prune(PruneReason::Coset);
                    }
                    if state.sw == 0 {
                        if code.stab_basis.is_nontrivial_words(state.selected.words()) {
                            let sup = state.selected.support();
                            return PruneDecision::Witness(Witness {
                                weight: sup.len(),
                                support: sup,
                            });
                        } else {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                    }
                }
                // Cond S1b-1: MUST break immediately after forcing a component so stale M_2
                // is never evaluated against subsequent components!
                break;
            }
        }

        PruneDecision::Continue
    }
}
