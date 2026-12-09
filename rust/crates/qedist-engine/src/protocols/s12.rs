//! Protocol `S12ab` (`W6-A` / `W6-B`): Unified Monotonic Bitboard-Accelerated `SCALE=256`
//! Water-Filling + `K`-Hop Residual-Slack Augmenting-Chain Parity-Cut Dual Ascent +
//! Global `RC-0` Variable Fixing + Top-`b` Bound + `A9a-Polish` Co-Design.
//!
//! Strictly implements `docs/proposals/search_protocols.md §22.1, §22.5`,
//! `docs/proposals/hardware_architecture_w6.md §4.1`, and `verify/soundness_audit.md`
//! (`Cond S12-1..7`, `Cond S12-3b`, `Cond W6-ALG-A9`).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason};
use crate::simd::IsaLevel;
use crate::state::SearchState;

const SCALE: u16 = 256;
const WATERFILL_CAP: u16 = 64; // SCALE >> 2 on rounds 0..2
const MAX_BFS_NODES: usize = 12;

struct S12Scratch {
    load: Vec<u16>,
    touched: Vec<u32>,
    tight: Vec<u64>,
    forbid: Vec<u64>,
    forbid_touched: Vec<u32>,
    visited: Vec<u64>,
    visited_touched: Vec<u32>,
    mult: Vec<i16>,
    mult_touched: Vec<u32>,
    partial: Vec<u16>,
    u_alive_tmp: Vec<u64>,
    row_sites: Vec<u32>,
    tight_sites: Vec<u32>,
    chains: Vec<(u32, u32)>,
    j_sites: Vec<u32>,
}

impl S12Scratch {
    fn new() -> Self {
        Self {
            load: Vec::new(),
            touched: Vec::with_capacity(256),
            tight: Vec::new(),
            forbid: Vec::new(),
            forbid_touched: Vec::with_capacity(64),
            visited: Vec::new(),
            visited_touched: Vec::with_capacity(64),
            mult: Vec::new(),
            mult_touched: Vec::with_capacity(128),
            partial: Vec::with_capacity(256),
            u_alive_tmp: Vec::new(),
            row_sites: Vec::with_capacity(64),
            tight_sites: Vec::with_capacity(16),
            chains: Vec::with_capacity(32),
            j_sites: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn ensure_size(&mut self, n: usize, nw: usize) {
        if self.load.len() < n {
            self.load.resize(n, 0);
            self.mult.resize(n, 0);
        }
        if self.tight.len() < nw {
            self.tight.resize(nw, 0);
            self.forbid.resize(nw, 0);
            self.visited.resize(nw, 0);
            self.u_alive_tmp.resize(nw, 0);
        }
    }
}

thread_local! {
    static S12_SCRATCH: RefCell<S12Scratch> = RefCell::new(S12Scratch::new());
}

#[inline(always)]
fn bit_get(words: &[u64], q: usize) -> bool {
    ((unsafe { *words.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0
}

#[inline(always)]
fn bit_set(words: &mut [u64], q: usize) {
    unsafe {
        *words.get_unchecked_mut(q >> 6) |= 1u64 << (q & 63);
    }
}

/// Collect available free sites of check `row` into `out` (`state.available[row]`).
#[inline(always)]
fn collect_avail_row(code: &CsrCode, state: &SearchState, row: usize, out: &mut Vec<u32>) {
    out.clear();
    if code.single_word_checks {
        let mut av = state.avail_word(code, row);
        if code.has_u16_hr {
            let hr = code.hr_u16(row);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                out.push(unsafe { *hr.get_unchecked(idx) } as u32);
            }
        } else {
            let hr = code.hr(row);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                out.push(unsafe { *hr.get_unchecked(idx) });
            }
        }
    } else {
        for &q_u32 in code.hr(row) {
            if !state.is_forbidden(q_u32 as usize) {
                out.push(q_u32);
            }
        }
    }
}

/// Inspect satisfied check `j` for tight sites in `A_j \ {pivot}` (`Cond S12-2`).
/// Returns:
/// - `-1`: 0 other tight sites -> **direct sink!**
/// - `w >= 0`: exact 1 other tight site `w` -> candidate chain edge `pivot -> j -> w`
/// - `-2`: >= 2 other tight sites -> skip!
#[inline(always)]
fn check_other_tight_in_row(
    code: &CsrCode,
    state: &SearchState,
    tight: &[u64],
    j: usize,
    pivot: usize,
) -> i32 {
    // Wave-7 `CODE-W7-ND3` (Astra `#249`): scan ACTUAL `hr_u16` length for ALL single-word widths
    // `<= 64` (never read padded fixed-slot sentinels that could OOB `tight` at word `n_words`!).
    if code.single_word_checks && code.has_u16_hr {
        // Cond W6-HW-4: `tight` is strictly a subset of `free_mask`, so forbidden sites read 0!
        let hr = code.hr_u16(j);
        let mut cnt = 0u32;
        let mut w_xor = 0u32;
        for &s in hr {
            let u = s as usize;
            if u == pivot {
                continue;
            }
            let b = ((unsafe { *tight.get_unchecked(u >> 6) } >> (u & 63)) & 1) as u32;
            cnt += b;
            w_xor ^= (u as u32) & 0u32.wrapping_sub(b);
        }
        if cnt == 0 {
            -1
        } else if cnt == 1 {
            w_xor as i32
        } else {
            -2
        }
    } else if code.single_word_checks {
        let mut av = state.avail_word(code, j);
        let hr = code.hr(j);
        let mut cnt = 0u32;
        let mut found_w = 0i32;
        while av != 0 {
            let idx = av.trailing_zeros() as usize;
            av &= av - 1;
            let u = unsafe { *hr.get_unchecked(idx) } as usize;
            if u == pivot {
                continue;
            }
            if bit_get(tight, u) {
                cnt += 1;
                if cnt > 1 {
                    return -2;
                }
                found_w = u as i32;
            }
        }
        if cnt == 0 {
            -1
        } else {
            found_w
        }
    } else {
        let mut cnt = 0u32;
        let mut found_w = 0i32;
        for &q_u32 in code.hr(j) {
            let u = q_u32 as usize;
            if u == pivot || state.is_forbidden(u) {
                continue;
            }
            if bit_get(tight, u) {
                cnt += 1;
                if cnt > 1 {
                    return -2;
                }
                found_w = u as i32;
            }
        }
        if cnt == 0 {
            -1
        } else {
            found_w
        }
    }
}

/// Fast 2-operand dense bitboard check for other tight sites in row `j` (assuming `piv_bit` has
/// been temporarily cleared in `tight`, and since `tight` is strictly a subset of `free`, no
/// `& free` is required!). Returns `-1` if 0 other tight sites (sink), `w >= 0` if exactly 1,
/// or `-2` if >= 2.
#[inline(always)]
fn dense_other_tight_in_row<const DW: usize>(row: &[u64], tight: &[u64]) -> i32 {
    let mut found_w: i32 = -1;
    for w in 0..DW {
        let m = unsafe { *row.get_unchecked(w) & *tight.get_unchecked(w) };
        if m != 0 {
            if (m & (m - 1)) != 0 || found_w >= 0 {
                return -2;
            }
            found_w = ((w << 6) + (m.trailing_zeros() as usize)) as i32;
        }
    }
    found_w
}

/// Dispatch dense or sparse other-tight-site check for check `j` (assuming `piv_bit` was
/// temporarily cleared in `tight` before the `vc(piv)` loop!).
#[inline(always)]
fn fast_other_tight_in_row(
    code: &CsrCode,
    state: &SearchState,
    tight: &[u64],
    j: usize,
    pivot: usize,
) -> i32 {
    match code.dense_w {
        4 => dense_other_tight_in_row::<4>(code.dense_row(j), tight),
        8 => dense_other_tight_in_row::<8>(code.dense_row(j), tight),
        12 => dense_other_tight_in_row::<12>(code.dense_row(j), tight),
        16 => dense_other_tight_in_row::<16>(code.dense_row(j), tight),
        24 => dense_other_tight_in_row::<24>(code.dense_row(j), tight),
        32 => dense_other_tight_in_row::<32>(code.dense_row(j), tight),
        40 => dense_other_tight_in_row::<40>(code.dense_row(j), tight),
        _ => check_other_tight_in_row(code, state, tight, j, pivot),
    }
}

/// Cold-outlined `S12ab` kernel (`W6-A`: `max_hops=2, max_rounds=6`; `W6-B`: `max_hops=5, max_rounds=8`)
/// with runtime `IsaLevel` `#[target_feature]` dispatch (`avx512`/`avx2`/`bmi2`/`popcnt`/`scalar`)
/// so `S12ab` runs at full native SIMD/BMI2/POPCNT speed with zero `dfs_iterative` L1i bloat.
///
/// Strictly obeys:
/// - `Cond S12-1..3, 3b`: pivot disjointness & residual-slack boundary (`m_v >= 0` strictly!).
/// - `Cond S12-4, 5`: exact `RC-0` strict `<` & zero-duplicate `s12_touched`.
/// - `Cond S12-6`: unconditional labeled-block dirty-clear on every exit path.
/// - `Cond S12-7`: never mutates `load_ge*` / `even_repairs`; updates `u_alive` & `u_alive_dirty`.
/// - `Cond W6-ALG-A9`: `A9a-Polish` `Obj'` used ONLY for direct prune (`Obj' > b * 256`);
///   `Top-b` & `RC-0` computed strictly on unpolished `(obj, load)`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s12ab(
    code: &CsrCode,
    state: &mut SearchState,
    budget: usize,
    max_hops: usize,
    max_rounds: usize,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
    isa_level: IsaLevel,
) -> PruneDecision {
    if budget == 0 || state.unsat_count == 0 {
        return PruneDecision::Continue;
    }
    S12_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc: &mut S12Scratch = &mut *sc_guard;
        #[cfg(target_arch = "x86_64")]
        {
            match isa_level {
                IsaLevel::Avx512Vpopcntdq => unsafe {
                    run_s12ab_avx512(
                        code,
                        state,
                        sc,
                        budget,
                        max_hops,
                        max_rounds,
                        enable_a9_polish,
                        a9_blk_syn,
                        a9_block_of,
                    )
                },
                IsaLevel::Avx2 => unsafe {
                    run_s12ab_avx2(
                        code,
                        state,
                        sc,
                        budget,
                        max_hops,
                        max_rounds,
                        enable_a9_polish,
                        a9_blk_syn,
                        a9_block_of,
                    )
                },
                IsaLevel::PopcntBmi2 => unsafe {
                    run_s12ab_bmi2(
                        code,
                        state,
                        sc,
                        budget,
                        max_hops,
                        max_rounds,
                        enable_a9_polish,
                        a9_blk_syn,
                        a9_block_of,
                    )
                },
                IsaLevel::Popcnt => unsafe {
                    run_s12ab_popcnt(
                        code,
                        state,
                        sc,
                        budget,
                        max_hops,
                        max_rounds,
                        enable_a9_polish,
                        a9_blk_syn,
                        a9_block_of,
                    )
                },
                IsaLevel::Scalar => run_s12ab_inner(
                    code,
                    state,
                    sc,
                    budget,
                    max_hops,
                    max_rounds,
                    enable_a9_polish,
                    a9_blk_syn,
                    a9_block_of,
                ),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = isa_level;
            run_s12ab_inner(
                code,
                state,
                sc,
                budget,
                max_hops,
                max_rounds,
                enable_a9_polish,
                a9_blk_syn,
                a9_block_of,
            )
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s12ab_avx512(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut S12Scratch,
    budget: usize,
    max_hops: usize,
    max_rounds: usize,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
) -> PruneDecision {
    run_s12ab_inner(
        code,
        state,
        sc,
        budget,
        max_hops,
        max_rounds,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s12ab_avx2(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut S12Scratch,
    budget: usize,
    max_hops: usize,
    max_rounds: usize,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
) -> PruneDecision {
    run_s12ab_inner(
        code,
        state,
        sc,
        budget,
        max_hops,
        max_rounds,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,popcnt")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s12ab_bmi2(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut S12Scratch,
    budget: usize,
    max_hops: usize,
    max_rounds: usize,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
) -> PruneDecision {
    run_s12ab_inner(
        code,
        state,
        sc,
        budget,
        max_hops,
        max_rounds,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s12ab_popcnt(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut S12Scratch,
    budget: usize,
    max_hops: usize,
    max_rounds: usize,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
) -> PruneDecision {
    run_s12ab_inner(
        code,
        state,
        sc,
        budget,
        max_hops,
        max_rounds,
        enable_a9_polish,
        a9_blk_syn,
        a9_block_of,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_s12ab_inner(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut S12Scratch,
    budget: usize,
    max_hops: usize,
    max_rounds: usize,
    enable_a9_polish: bool,
    a9_blk_syn: u64,
    a9_block_of: &[u8],
) -> PruneDecision {
    let n = code.n;
    let nw = code.n_words;
    let target: u64 = (budget as u64) * (SCALE as u64);

    sc.ensure_size(n, nw.max(code.dense_w));

        let mut row_sites = std::mem::take(&mut sc.row_sites);
        let mut tight_sites = std::mem::take(&mut sc.tight_sites);
        let mut chains = std::mem::take(&mut sc.chains);
        let mut j_sites = std::mem::take(&mut sc.j_sites);
        let mut failed_mask: u64 = 0;

        let unsat_cnt = state.unsat_count;

        let decision: PruneDecision = 's12: {
            let mut obj: u64 = 0;

            for round in 0..max_rounds {
                let mut progressed = false;

                for ci in 0..unsat_cnt {
                    if ci < 64 && (failed_mask & (1u64 << ci)) != 0 {
                        continue;
                    }
                    let row = unsafe { *state.ids.get_unchecked(ci) } as usize;
                    collect_avail_row(code, state, row, &mut row_sites);
                    if row_sites.is_empty() {
                        break 's12 PruneDecision::Prune(PruneReason::Fractional);
                    }

                    tight_sites.clear();
                    let mut min_sl = SCALE;
                    for &q_u32 in &row_sites {
                        let l = unsafe { *sc.load.get_unchecked(q_u32 as usize) };
                        let sl = SCALE - l;
                        if sl == 0 {
                            tight_sites.push(q_u32);
                        } else if sl < min_sl {
                            min_sl = sl;
                        }
                    }

                    if tight_sites.is_empty() {
                        // 0-hop balanced water-filling step!
                        let step = if round < 2 {
                            min_sl.min(WATERFILL_CAP)
                        } else {
                            min_sl
                        };
                        for &q_u32 in &row_sites {
                            let q = q_u32 as usize;
                            let prev = unsafe { *sc.load.get_unchecked(q) };
                            if prev == 0 {
                                sc.touched.push(q_u32);
                            }
                            let next = prev + step;
                            unsafe {
                                *sc.load.get_unchecked_mut(q) = next;
                            }
                            if next == SCALE {
                                bit_set(&mut sc.tight, q);
                            }
                        }
                        obj += step as u64;
                        progressed = true;
                        if obj > target {
                            break 's12 PruneDecision::Prune(PruneReason::Fractional);
                        }
                        continue;
                    }

                    // Case 1: Repair every `q0 in T_c` via disjoint `K`-hop chains (`Cond S12-1..3, 3b`)!
                    sc.forbid_touched.clear();
                    for &q0_u32 in &tight_sites {
                        let q0 = q0_u32 as usize;
                        if !bit_get(&sc.forbid, q0) {
                            bit_set(&mut sc.forbid, q0);
                            sc.forbid_touched.push(q0_u32);
                        }
                    }

                    chains.clear();
                    let mut all_repaired = true;

                    for &q0_u32 in &tight_sites {
                        // BFS in residual-slack graph (`visited >= forbid_mask >= T_c`, Cond S12-3b).
                        // Node tuple: (pivot_q, depth, parent_idx, via_check)
                        let mut bfs: [(u32, u8, i8, u32); MAX_BFS_NODES] =
                            [(0, 0, -1, 0); MAX_BFS_NODES];
                        bfs[0] = (q0_u32, 1, -1, 0);
                        let mut bfs_len = 1usize;
                        let mut bfs_head = 0usize;
                        let mut sink_hit: Option<(usize, u32)> = None;

                        sc.visited_touched.clear();

                        'bfs: while bfs_head < bfs_len {
                            let (piv_u32, depth, _, _) = bfs[bfs_head];
                            let piv = piv_u32 as usize;

                            // Temporarily clear `piv_bit` in `sc.tight` so `fast_other_tight_in_row`
                            // runs branchless 2-operand `dense_row(j) & sc.tight` (`#232`), then
                            // unconditionally restore `piv_bit` before checking `sink_hit`!
                            let piv_w = piv >> 6;
                            let piv_bit = 1u64 << (piv & 63);
                            let piv_was_tight =
                                (unsafe { *sc.tight.get_unchecked(piv_w) } & piv_bit) != 0;
                            if piv_was_tight {
                                unsafe {
                                    *sc.tight.get_unchecked_mut(piv_w) &= !piv_bit;
                                }
                            }

                            if code.single_word_checks {
                                for &packed in code.vc_packed(piv) {
                                    let j = (packed >> 6) as usize;
                                    if state.unsatisfied(j) {
                                        continue;
                                    }
                                    let res = fast_other_tight_in_row(
                                        code,
                                        state,
                                        &sc.tight,
                                        j,
                                        piv,
                                    );
                                    if res == -1 {
                                        sink_hit = Some((bfs_head, j as u32));
                                        break;
                                    } else if res >= 0
                                        && (depth as usize) < max_hops
                                        && bfs_len < MAX_BFS_NODES
                                    {
                                        let w = res as usize;
                                        if !bit_get(&sc.forbid, w) && !bit_get(&sc.visited, w) {
                                            bit_set(&mut sc.visited, w);
                                            sc.visited_touched.push(w as u32);
                                            bfs[bfs_len] =
                                                (w as u32, depth + 1, bfs_head as i8, j as u32);
                                            bfs_len += 1;
                                        }
                                    }
                                }
                            } else {
                                for &j_u32 in code.vc(piv) {
                                    let j = j_u32 as usize;
                                    if state.unsatisfied(j) {
                                        continue;
                                    }
                                    let res = fast_other_tight_in_row(
                                        code,
                                        state,
                                        &sc.tight,
                                        j,
                                        piv,
                                    );
                                    if res == -1 {
                                        sink_hit = Some((bfs_head, j_u32));
                                        break;
                                    } else if res >= 0
                                        && (depth as usize) < max_hops
                                        && bfs_len < MAX_BFS_NODES
                                    {
                                        let w = res as usize;
                                        if !bit_get(&sc.forbid, w) && !bit_get(&sc.visited, w) {
                                            bit_set(&mut sc.visited, w);
                                            sc.visited_touched.push(w as u32);
                                            bfs[bfs_len] =
                                                (w as u32, depth + 1, bfs_head as i8, j_u32);
                                            bfs_len += 1;
                                        }
                                    }
                                }
                            }

                            if piv_was_tight {
                                unsafe {
                                    *sc.tight.get_unchecked_mut(piv_w) |= piv_bit;
                                }
                            }
                            if sink_hit.is_some() {
                                break 'bfs;
                            }
                            bfs_head += 1;
                        }

                        // Clear `visited` immediately for next `q0`.
                        for &v_u32 in &sc.visited_touched {
                            unsafe {
                                *sc.visited.get_unchecked_mut((v_u32 as usize) >> 6) = 0;
                            }
                        }
                        sc.visited_touched.clear();

                        if let Some((mut cur, sink_j)) = sink_hit {
                            // Reconstruct chain `(pivot, check)` and mark all intermediate pivots in `forbid`!
                            let mut rev_steps: [(u32, u32); 8] = [(0, 0); 8];
                            let mut rlen = 0usize;
                            rev_steps[rlen] = (bfs[cur].0, sink_j);
                            rlen += 1;
                            while bfs[cur].2 >= 0 {
                                let p_idx = bfs[cur].2 as usize;
                                let via_j = bfs[cur].3;
                                let w_piv = bfs[cur].0;
                                if !bit_get(&sc.forbid, w_piv as usize) {
                                    bit_set(&mut sc.forbid, w_piv as usize);
                                    sc.forbid_touched.push(w_piv);
                                }
                                rev_steps[rlen] = (bfs[p_idx].0, via_j);
                                rlen += 1;
                                cur = p_idx;
                            }
                            for idx in (0..rlen).rev() {
                                chains.push(rev_steps[idx]);
                            }
                        } else {
                            all_repaired = false;
                            break;
                        }
                    }

                    // Unconditionally clear `forbid` after this check attempt!
                    for &f_u32 in &sc.forbid_touched {
                        unsafe {
                            *sc.forbid.get_unchecked_mut((f_u32 as usize) >> 6) = 0;
                        }
                    }
                    sc.forbid_touched.clear();

                    if !all_repaired {
                        if ci < 64 {
                            failed_mask |= 1u64 << ci;
                        }
                        continue;
                    }

                    // Compute exact net site multiplicity `m_v` (`Cond S12-1..3`, guaranteed `>= 0`!).
                    sc.mult_touched.clear();
                    for &q_u32 in &row_sites {
                        let q = q_u32 as usize;
                        let prev = unsafe { *sc.mult.get_unchecked(q) };
                        if prev == 0 {
                            sc.mult_touched.push(q_u32);
                        }
                        unsafe {
                            *sc.mult.get_unchecked_mut(q) = prev + 1;
                        }
                    }
                    for &(piv_u32, j_u32) in &chains {
                        let piv = piv_u32 as usize;
                        let prev_p = unsafe { *sc.mult.get_unchecked(piv) };
                        if prev_p == 0 {
                            sc.mult_touched.push(piv_u32);
                        }
                        unsafe {
                            *sc.mult.get_unchecked_mut(piv) = prev_p - 1;
                        }
                        collect_avail_row(code, state, j_u32 as usize, &mut j_sites);
                        for &u_u32 in &j_sites {
                            if u_u32 == piv_u32 {
                                continue;
                            }
                            let u = u_u32 as usize;
                            let prev_u = unsafe { *sc.mult.get_unchecked(u) };
                            if prev_u == 0 {
                                sc.mult_touched.push(u_u32);
                            }
                            unsafe {
                                *sc.mult.get_unchecked_mut(u) = prev_u + 1;
                            }
                        }
                    }

                    let mut delta_max = SCALE;
                    for &v_u32 in &sc.mult_touched {
                        let v = v_u32 as usize;
                        let m = unsafe { *sc.mult.get_unchecked(v) };
                        debug_assert!(m >= 0, "S12ab pivot disjointness violated: m_v < 0");
                        if m > 0 {
                            let sl = SCALE - unsafe { *sc.load.get_unchecked(v) };
                            let d = sl / (m as u16);
                            if d < delta_max {
                                delta_max = d;
                                if delta_max == 0 {
                                    break;
                                }
                            }
                        }
                    }

                    if delta_max > 0 {
                        let step = if round < 3 && delta_max >= 32 {
                            delta_max >> 1
                        } else {
                            delta_max
                        };
                        for &v_u32 in &sc.mult_touched {
                            let v = v_u32 as usize;
                            let m = unsafe { *sc.mult.get_unchecked(v) };
                            if m > 0 {
                                let prev = unsafe { *sc.load.get_unchecked(v) };
                                if prev == 0 {
                                    sc.touched.push(v_u32);
                                }
                                let next = prev + step * (m as u16);
                                debug_assert!(next <= SCALE);
                                unsafe {
                                    *sc.load.get_unchecked_mut(v) = next;
                                }
                                if next == SCALE {
                                    bit_set(&mut sc.tight, v);
                                }
                            }
                        }
                        obj += step as u64;
                        progressed = true;
                    }

                    // Unconditionally dirty-clear `mult` after every check attempt (`Cond S12-6`)!
                    for &v_u32 in &sc.mult_touched {
                        unsafe {
                            *sc.mult.get_unchecked_mut(v_u32 as usize) = 0;
                        }
                    }
                    sc.mult_touched.clear();

                    if obj > target {
                        break 's12 PruneDecision::Prune(PruneReason::Fractional);
                    }
                }

                if !progressed {
                    break;
                }
            }

            // 1. Optional `A9a-Polish` direct prune ONLY (`Cond W6-ALG-A9`: never mix `Obj'` into unpolished Top-b / RC-0!).
            if enable_a9_polish && a9_blk_syn != 0 && !a9_block_of.is_empty() {
                let mut max_load = [0u16; 64];
                for &q_u32 in &sc.touched {
                    let q = q_u32 as usize;
                    let cb = unsafe { *a9_block_of.get_unchecked(q) };
                    if cb != 0xFF {
                        let l = unsafe { *sc.load.get_unchecked(q) };
                        let slot = unsafe { max_load.get_unchecked_mut(cb as usize) };
                        if l > *slot {
                            *slot = l;
                        }
                    }
                }
                let mut obj_polish = obj;
                let mut bs = a9_blk_syn;
                while bs != 0 {
                    let cb = bs.trailing_zeros() as usize;
                    bs &= bs - 1;
                    obj_polish += (SCALE - max_load[cb]) as u64;
                }
                if obj_polish > target {
                    break 's12 PruneDecision::Prune(PruneReason::Fractional);
                }
            }

            // 2. Exact `O(|s12_touched|)` Top-`b` Prune & Top-`(b-1)` Bound on unpolished `(obj, load)` (`Theorem 22.2`)!
            let mut n256 = 0usize;
            sc.partial.clear();
            for &q_u32 in &sc.touched {
                let l = unsafe { *sc.load.get_unchecked(q_u32 as usize) };
                if l == SCALE {
                    n256 += 1;
                } else if l > 0 {
                    sc.partial.push(l);
                }
            }

            let (phi_b, phi_bm1, b_th_load): (u64, u64, u64) = if n256 >= budget {
                (
                    (budget as u64) * (SCALE as u64),
                    ((budget - 1) as u64) * (SCALE as u64),
                    SCALE as u64,
                )
            } else {
                let rem_b = budget - n256;
                let plen = sc.partial.len();
                let mut sum_top = (n256 as u64) * (SCALE as u64);
                let mut min_in_top = SCALE as u64;
                if plen <= rem_b {
                    for &v in &sc.partial {
                        sum_top += v as u64;
                        if (v as u64) < min_in_top {
                            min_in_top = v as u64;
                        }
                    }
                    let bm1 = if plen < rem_b {
                        sum_top
                    } else {
                        sum_top - min_in_top
                    };
                    let th = if plen < rem_b { 0 } else { min_in_top };
                    (sum_top, bm1, th)
                } else {
                    let pivot_idx = plen - rem_b;
                    sc.partial.select_nth_unstable(pivot_idx);
                    for &v in &sc.partial[pivot_idx..] {
                        sum_top += v as u64;
                        if (v as u64) < min_in_top {
                            min_in_top = v as u64;
                        }
                    }
                    (sum_top, sum_top - min_in_top, min_in_top)
                }
            };

            if phi_b < obj {
                break 's12 PruneDecision::Prune(PruneReason::Fractional);
            }

            // 3. Global `RC-0` Variable Fixing (`Theorem 22.2(3)-(4)`, `Cond S12-4`, `Cond S12-5`, `Cond S12-7`)!
            let need_std = obj.saturating_sub(((budget - 1) as u64) * (SCALE as u64));
            let need_top = if phi_bm1 < obj {
                (obj - phi_bm1).min(b_th_load)
            } else {
                0
            };
            let thresh = need_std.max(need_top);

            if thresh > 0 {
                // Zero-`O(n)`-scan `u_alive` intersection / population!
                let had_u_alive = state.u_alive_valid;
                let use_dirty = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                if !had_u_alive {
                    if use_dirty {
                        state.u_alive_dirty.for_each_word(|wi| {
                            unsafe {
                                *state.u_alive.get_unchecked_mut(wi) = 0;
                            }
                        });
                        state.u_alive_dirty.clear_all();
                    } else {
                        for wi in 0..nw {
                            unsafe {
                                *state.u_alive.get_unchecked_mut(wi) = 0;
                            }
                        }
                    }
                    let mut alive_cnt = 0usize;
                    for &q_u32 in &sc.touched {
                        let q = q_u32 as usize;
                        if (unsafe { *sc.load.get_unchecked(q) } as u64) >= thresh
                            && !state.is_forbidden(q)
                        {
                            let w = q >> 6;
                            let bit = 1u64 << (q & 63);
                            let slot = unsafe { state.u_alive.get_unchecked_mut(w) };
                            if (*slot & bit) == 0 {
                                *slot |= bit;
                                alive_cnt += 1;
                                if use_dirty {
                                    SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                }
                            }
                        }
                    }
                    if alive_cnt == 0 {
                        break 's12 PruneDecision::Prune(PruneReason::Fractional);
                    }
                    state.u_alive_valid = true;
                    state.u_alive_count = alive_cnt;
                } else {
                    // Intersect existing `state.u_alive` with S12 surviving sites in `sc.u_alive_tmp`!
                    let mut tmp_dirty = crate::state::DirtyMask::ZERO;
                    let mut alive_cnt = 0usize;
                    for &q_u32 in &sc.touched {
                        let q = q_u32 as usize;
                        if (unsafe { *sc.load.get_unchecked(q) } as u64) >= thresh {
                            let w = q >> 6;
                            let bit = 1u64 << (q & 63);
                            if (unsafe { *state.u_alive.get_unchecked(w) } & bit) != 0 {
                                let slot = unsafe { sc.u_alive_tmp.get_unchecked_mut(w) };
                                if (*slot & bit) == 0 {
                                    *slot |= bit;
                                    alive_cnt += 1;
                                    if use_dirty {
                                        SearchState::mark_dirty(&mut tmp_dirty, w);
                                    }
                                }
                            }
                        }
                    }
                    if use_dirty {
                        state.u_alive_dirty.for_each_word(|wi| {
                            unsafe {
                                *state.u_alive.get_unchecked_mut(wi) = 0;
                            }
                        });
                        tmp_dirty.for_each_word(|wi| {
                            unsafe {
                                *state.u_alive.get_unchecked_mut(wi) =
                                    *sc.u_alive_tmp.get_unchecked(wi);
                                *sc.u_alive_tmp.get_unchecked_mut(wi) = 0;
                            }
                        });
                        state.u_alive_dirty = tmp_dirty;
                    } else {
                        for wi in 0..nw {
                            unsafe {
                                *state.u_alive.get_unchecked_mut(wi) =
                                    *sc.u_alive_tmp.get_unchecked(wi);
                                *sc.u_alive_tmp.get_unchecked_mut(wi) = 0;
                            }
                        }
                    }
                    if alive_cnt == 0 {
                        break 's12 PruneDecision::Prune(PruneReason::Fractional);
                    }
                    state.u_alive_count = alive_cnt;
                }
            }

            PruneDecision::Continue
        };

        // Cond S12-6: Unconditional leak-proof dirty-clear on EVERY exit path!
        for &q_u32 in &sc.touched {
            let q = q_u32 as usize;
            unsafe {
                *sc.load.get_unchecked_mut(q) = 0;
                *sc.tight.get_unchecked_mut(q >> 6) = 0;
            }
        }
        sc.touched.clear();
        sc.row_sites = row_sites;
        sc.tight_sites = tight_sites;
        sc.chains = chains;
        sc.j_sites = j_sites;
        decision
}

#[cfg(test)]
mod w7_nd3_tests {
    use super::*;
    use qedist_core::{BitVec, Sector, SectorProblem};

    #[test]
    fn w7_nd3_s12_actual_len_and_code24_boundary_parity() {
        // Astra `#249` ND3 OOB guard: n = 9216 => n_words = 144, bitboard_words = 145,
        // `tight` scratch has exact length 144 (NO 145th sentinel word!).
        // Include mixed widths (8, 12, 16, 17, 19, 64) and verify exact zero/one/many parity.
        let n = 9216usize;
        let widths = [8usize, 12, 16, 17, 19, 64];
        let mut checks = Vec::new();
        for (idx, &w) in widths.iter().enumerate() {
            let base = if idx == 0 { 9216 - w } else { idx * 100 };
            let sup: Vec<usize> = (base..base + w).collect();
            checks.push(BitVec::from_support(n, &sup).unwrap());
        }
        let prob = SectorProblem {
            label: "nd3_9216".into(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers: Vec::new(),
            generators: Vec::new(),
            period: 1,
            fiber: 0,
            anchor_site: 0,
            stripes: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        assert_eq!(code.n_words, 144);
        assert!(code.single_word_checks && code.has_u16_hr);
        let state = SearchState::new(&code, 16);
        let mut tight = vec![0u64; code.n_words]; // exact 144 words, NO sentinel!

        for j in 0..code.m {
            let hr = code.hr(j);
            let pivot = hr[0] as usize;
            // Case 0: only pivot tight => -1
            tight.fill(0);
            tight[pivot >> 6] |= 1u64 << (pivot & 63);
            assert_eq!(check_other_tight_in_row(&code, &state, &tight, j, pivot), -1);

            // Case 1: pivot + last site tight => last site
            let other1 = hr[hr.len() - 1] as usize;
            tight[other1 >> 6] |= 1u64 << (other1 & 63);
            assert_eq!(
                check_other_tight_in_row(&code, &state, &tight, j, pivot),
                other1 as i32
            );

            // Case 2: pivot + two other sites tight => -2
            let other2 = hr[1] as usize;
            tight[other2 >> 6] |= 1u64 << (other2 & 63);
            assert_eq!(check_other_tight_in_row(&code, &state, &tight, j, pivot), -2);
        }
    }
}
