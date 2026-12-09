//! Protocol `S2`: Exact Reduced-Support Canonical Lex-Leader Coset Tie-Breaking.
//!
//! Strictly implements `docs/proposals/search_protocols.md §5` and `verify/soundness_audit.md`
//! (`Cond S2-1`, `Cond S2-2`, `Cond S2-4`):
//! - Filters empty (`|g| == 0`) stabilizer rows (`Cond S2-1`).
//! - Uses anchor-first coordinate ranking `pi` (`pi(j) = j` when `anchor_site == 0`;
//!   `pi(j) = j - a` for `j >= a`, `j + (n - a)` for `j < a` when `anchor_site = a > 0`, `Cond S2-4`).
//! - For every even-weight stabilizer `g` (`|g| = 2t >= 2`), drops `q* = argmin_{j in g} pi(j)`
//!   from `g` and lowers `stab_init_slack` from `t` to `t - 1` (strictly negative runtime overhead!).
//! - Permanently blocks every site in any stabilizer with `stab_init_slack == 0` (`Cond S2-2`)
//!   and skips them as root orbit representatives.

use crate::csr::CsrCode;
use crate::protocols::SearchProtocol;
use crate::state::SearchState;

/// Compute the `S2` coordinate rank `pi(j)` (`anchor_site`-first when `anchor_site > 0`).
#[inline(always)]
pub fn s2_rank(site: usize, n: usize, anchor_site: usize) -> usize {
    if anchor_site == 0 {
        site
    } else if site >= anchor_site {
        site - anchor_site
    } else {
        site + (n - anchor_site)
    }
}

/// Transform `code` into its `S2`-reduced `CsrCode` and return `(reduced_code, S2Protocol)`.
///
/// If `use_coset_pruning` is `false`, returns an unmodified clone and a no-op `S2Protocol`.
pub fn build_s2(code: &CsrCode, use_coset_pruning: bool) -> (CsrCode, S2Protocol) {
    if !use_coset_pruning {
        return (
            code.clone(),
            S2Protocol {
                permanently_blocked: Vec::new(),
                is_perm_blocked: vec![false; code.n],
            },
        );
    }

    let n = code.n;
    let anchor = code.anchor_site;

    let mut gr_off = Vec::with_capacity(code.g + 1);
    let mut gr_cols = Vec::with_capacity(code.gr_cols.len());
    let mut stab_init_slack = Vec::with_capacity(code.g);
    let mut vg_deg = vec![0u32; n];
    let mut is_perm_blocked = vec![false; n];

    for row in 0..code.g {
        let cols = code.gr(row);
        let w = cols.len();
        // Cond S2-1: explicitly filter empty/zero stabilizer rows.
        if w == 0 {
            continue;
        }
        gr_off.push(gr_cols.len() as u32);
        if w % 2 == 1 {
            // Odd stabilizer: g_red = g, tau = (w - 1) / 2.
            let tau = (w / 2) as i16;
            stab_init_slack.push(tau);
            for &s in cols {
                gr_cols.push(s);
                vg_deg[s as usize] += 1;
                if tau == 0 {
                    is_perm_blocked[s as usize] = true;
                }
            }
        } else {
            // Even stabilizer (w = 2t >= 2): drop q* = argmin_{j in g} pi(j), tau = t - 1.
            let mut q_min = cols[0];
            let mut best_rank = s2_rank(q_min as usize, n, anchor);
            for &s in &cols[1..] {
                let r = s2_rank(s as usize, n, anchor);
                if r < best_rank {
                    best_rank = r;
                    q_min = s;
                }
            }
            let tau = (w / 2 - 1) as i16;
            stab_init_slack.push(tau);
            for &s in cols {
                if s == q_min {
                    continue;
                }
                gr_cols.push(s);
                vg_deg[s as usize] += 1;
                if tau == 0 {
                    is_perm_blocked[s as usize] = true;
                }
            }
        }
    }
    let new_g = stab_init_slack.len();
    gr_off.push(gr_cols.len() as u32);

    // Rebuild vg CSR from reduced stabilizers.
    let mut vg_off = Vec::with_capacity(n + 1);
    let mut total_vg = 0u32;
    for &d in &vg_deg {
        vg_off.push(total_vg);
        total_vg += d;
    }
    vg_off.push(total_vg);
    let mut vg_rows = vec![0u32; total_vg as usize];
    let mut vg_cur = vg_off[..n].to_vec();
    for row in 0..new_g {
        let start = gr_off[row] as usize;
        let end = gr_off[row + 1] as usize;
        for &s in &gr_cols[start..end] {
            let su = s as usize;
            let dst = vg_cur[su] as usize;
            vg_rows[dst] = row as u32;
            vg_cur[su] += 1;
        }
    }

    let permanently_blocked: Vec<u32> = (0..n)
        .filter(|&s| is_perm_blocked[s])
        .map(|s| s as u32)
        .collect();

    let mut reduced = code.clone();
    reduced.g = new_g;
    reduced.gr_off = gr_off;
    reduced.gr_cols = gr_cols;
    reduced.stab_init_slack = stab_init_slack;
    reduced.vg_off = vg_off;
    reduced.vg_rows = vg_rows;
    reduced.sync_stabilizer_derived();

    (
        reduced,
        S2Protocol {
            permanently_blocked,
            is_perm_blocked,
        },
    )
}

/// Zero-per-node-overhead `S2` protocol: only enforces permanent blocking of `tau == 0` sites
/// at root startup (`Cond S2-2`). All `HOOK_*` flags are `false`.
#[derive(Clone, Debug)]
pub struct S2Protocol {
    pub permanently_blocked: Vec<u32>,
    pub is_perm_blocked: Vec<bool>,
}

impl S2Protocol {
    pub fn disabled() -> Self {
        Self {
            permanently_blocked: Vec::new(),
            is_perm_blocked: Vec::new(),
        }
    }
}

impl SearchProtocol for S2Protocol {
    #[inline(always)]
    fn name(&self) -> &'static str {
        "S2"
    }

    #[inline(always)]
    fn on_root_start(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        _root_idx: usize,
        v: usize,
        effective_w: usize,
    ) -> Option<usize> {
        if self.is_perm_blocked[v] {
            return None;
        }
        for &u in &self.permanently_blocked {
            state.block_site(code, u as usize);
        }
        Some(effective_w)
    }
}
