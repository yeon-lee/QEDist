//! Protocol `S7a`: Post-Dual Viable-Degree MRV Check Selection & Option Filtering.
//!
//! Unconditionally APPROVED in `verify/soundness_audit.md` (Theorem 10.1):
//! arbitrary check selection and option ordering never affect exactness or soundness.
//!
//! Wave 3E (`#61` §3.3 + `#62` §1):
//! - Zero-overhead fast return whenever `!state.u_alive_valid` (no redundant `n1/n2` scans!).
//! - Bit-parallel `viable_deg(row) = popcnt(row & state.u_alive)` via `dense_row` / `row_chunk_range`.
//! - Computes `default_vdeg` of `default_best` FIRST and ONLY overrides `default_best` when
//!   `vdeg < best_vdeg` (**strictly smaller** — preserving `repair_check`'s tie-breaker and
//!   eliminating the `tile_259` 2.8x node blowup!).

use crate::csr::CsrCode;
use crate::protocols::SearchProtocol;
use crate::state::{BranchOption, SearchState};

#[inline(always)]
fn row_alive_deg(code: &CsrCode, state: &SearchState, row: usize) -> usize {
    let u_alive = &state.u_alive;
    let mut deg = 0usize;
    if code.dense_w > 0 {
        let base = row * code.dense_w;
        for w in 0..code.n_words {
            let bits =
                unsafe { *code.dense_row_bits.get_unchecked(base + w) & *u_alive.get_unchecked(w) };
            deg += bits.count_ones() as usize;
        }
    } else if code.single_word_checks {
        let mut av = state.avail_word(code, row);
        if code.has_u16_hr {
            let hr = code.hr_u16(row);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let q = unsafe { *hr.get_unchecked(idx) } as usize;
                deg += ((unsafe { *u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1) as usize;
            }
        } else {
            let hr = code.hr(row);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let q = unsafe { *hr.get_unchecked(idx) } as usize;
                deg += ((unsafe { *u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1) as usize;
            }
        }
    } else {
        let range = code.row_chunk_range(row);
        for c in range {
            let w = unsafe { *code.row_chunk_word.get_unchecked(c) as usize };
            let m = unsafe { *code.row_chunk_mask.get_unchecked(c) };
            deg += (m & unsafe { *u_alive.get_unchecked(w) }).count_ones() as usize;
        }
    }
    deg
}

#[derive(Clone, Copy, Debug, Default)]
pub struct S7aProtocol;

impl SearchProtocol for S7aProtocol {
    const HOOK_SELECT_CHECK: bool = true;
    const HOOK_FILTER_OPTIONS: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        "S7a"
    }

    #[inline(always)]
    fn select_check(
        &self,
        code: &CsrCode,
        state: &SearchState,
        _wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        if minavail <= 2 || budget == 0 || !state.u_alive_valid {
            return default_best;
        }
        // Wave 9 `W9-EA-COMP`: reuse fused `ea_best_check` in O(1) when already computed!
        if state.ea_best_check != usize::MAX {
            return state.ea_best_check;
        }

        let mut best_row = default_best;
        let mut best_vdeg = row_alive_deg(code, state, default_best);
        if best_vdeg <= 1 {
            return best_row;
        }

        // Wave 5 Pillar 1: iterate L1-resident `&state.ids[..state.unsat_count]` (zero `0..m_words` scan!).
        // Only override `default_best` on STRICTLY smaller `vdeg < best_vdeg` (fixes `tile_259`!).
        let unsat_cnt = state.unsat_count;
        for idx in 0..unsat_cnt {
            let row = unsafe { *state.ids.get_unchecked(idx) } as usize;
            if row == default_best {
                continue;
            }
            let vdeg = row_alive_deg(code, state, row);
            if vdeg < best_vdeg {
                best_vdeg = vdeg;
                best_row = row;
                if vdeg <= 1 {
                    return best_row;
                }
            }
        }
        best_row
    }

    #[inline(always)]
    fn filter_options(
        &self,
        _code: &CsrCode,
        state: &SearchState,
        _wt: usize,
        budget: usize,
        options: &mut [BranchOption],
    ) {
        if options.len() <= 1 || budget == 0 || !state.u_alive_valid {
            return;
        }
        let u_alive = &state.u_alive;
        for opt in options.iter_mut() {
            if opt.impossible {
                continue;
            }
            let s = opt.site as usize;
            if (unsafe { *u_alive.get_unchecked(s >> 6) } & (1u64 << (s & 63))) == 0 {
                opt.impossible = true;
            }
        }
    }
}
