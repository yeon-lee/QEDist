//! Protocols `S14-LA` (`W6-D`), `S23` (`W11-B1` `S23-D4+` + Tier-A `S23-S18`), and
//! `S24` (`W11-B2` Sibling-Tail Dual Cut).
//!
//! Strictly implements:
//! - `docs/proposals/search_protocols.md §22.2, §22.5, §27.2–§27.3` (Theorems 22.4, 27.1, 27.2)
//! - `docs/proposals/hardware_architecture_w9.md §10` (`W11-S23-HW`, `W11-S24-HW`, `W11-S23-D4+-HW`)
//! - `verify/soundness_audit.md §14` (`Cond S14-1..4`, `Cond S23-1..8e`, `Cond S24-1..6c`).
//! - 100% OSG-safe `#[target_feature]` (`avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt`) with
//!   hoisted single 5-tier ISA dispatch and `D4SparseScratch` outside `match isa_level`!

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::{a1, a11, p0, s12_d4, s18_tightker};
use crate::protocols::{PruneDecision, PruneReason};
use crate::simd::IsaLevel;
use crate::state::{SearchState, SolverConfig, Witness};

const MAX_CAND_CHECKS_S14: usize = 4;
const MAX_CAND_CHECKS_S23: usize = 8;
const MAX_PROBED_CACHE_S14: usize = 40;
const MAX_PROBED_CACHE_S23: usize = 64;

/// Wave 16 (`W16-S53a`, `Cond W16-S53a-1`): `round(1.50^g * 1000)` for `g in 0..=48`.
const POW_150: [u64; 49] = [
    1000_u64, 1500_u64, 2250_u64, 3375_u64, 5062_u64, 7594_u64, 11391_u64,
    17086_u64, 25629_u64, 38443_u64, 57665_u64, 86498_u64, 129746_u64, 194620_u64,
    291929_u64, 437894_u64, 656841_u64, 985261_u64, 1477892_u64, 2216838_u64, 3325257_u64,
    4987885_u64, 7481828_u64, 11222741_u64, 16834112_u64, 25251168_u64, 37876752_u64, 56815129_u64,
    85222693_u64, 127834039_u64, 191751059_u64, 287626589_u64, 431439883_u64, 647159825_u64, 970739737_u64,
    1456109606_u64, 2184164409_u64, 3276246614_u64, 4914369920_u64, 7371554881_u64, 11057332321_u64, 16585998481_u64,
    24878997722_u64, 37318496583_u64, 55977744875_u64, 83966617312_u64, 125949925968_u64, 188924888952_u64, 283387333428_u64,
];

/// Astra Max `#107 v2` (`+p84` / `+usb`): exact `1.50^g * 1000` extension across `g in 0..=85`,
/// bit-identical to `POW_150[0..=48]` with `16 * POW_150_84[84] < u64::MAX` (zero overflow, zero saturation up to `W = 42`).
const fn build_pow_150_84() -> [u64; 86] {
    let mut out = [0u64; 86];
    let mut i = 0;
    while i < 49 {
        out[i] = POW_150[i];
        i += 1;
    }
    while i < 86 {
        out[i] = (out[i - 1] * 3 + 1) / 2;
        i += 1;
    }
    out
}
const POW_150_84: [u64; 86] = build_pow_150_84();

/// Wave 24B `W24B-B1` (`Cond W24B-B1-1`, `wave24b_w25_routes.md §1.2`):
/// `S18`-cliff-calibrated bounded potential (`>= 1` everywhere -> preserves exact `S76-BB` monotonicity!).
const W24B_ABOVE_CLIFF: [u64; 7] = [16, 20, 26, 33, 42, 53, 67];

#[inline(always)]
fn w24b_psi(g2: i64, cliff: i64) -> u64 {
    let g = g2.clamp(0, 48);
    if g <= cliff {
        1
    } else {
        W24B_ABOVE_CLIFF[((g - cliff - 1).min(6)) as usize]
    }
}

/// Wave 25B `G04b` (`out_g04 §G04b`): strictly-increasing cliff potential preserving `POW_150[0..=8]`
/// bit-for-bit, adding `+6,000`/step through the `S18`-covered shoulder `9..=cliff`, jumping by
/// `+40,000` (`Soft`) / `+55,000` (`Steep`) at `cliff + 1`, and `+8,000` / `+16,000` per tail step!
const POW_TIGHT_G04B: [u64; 9] = [1000, 1500, 2250, 3375, 5062, 7594, 11391, 17086, 25629];

const fn w25b_mono_table(cliff: usize, jump: u64, tail: u64) -> [u64; 49] {
    let c = if cliff > 48 { 48 } else { cliff };
    let tight = if c < 8 { c } else { 8 };
    let mut out = [0u64; 49];
    let mut g = 0;
    while g < out.len() {
        out[g] = if g <= tight {
            POW_TIGHT_G04B[g]
        } else if g <= c {
            out[g - 1] + 6_000
        } else if g == c + 1 {
            out[g - 1] + jump
        } else {
            out[g - 1] + tail
        };
        g += 1;
    }
    out
}

const W25B_MONO_SOFT_C12: [u64; 49] = w25b_mono_table(12, 40_000, 8_000);
const W25B_MONO_SOFT_C8: [u64; 49] = w25b_mono_table(8, 40_000, 8_000);
const W25B_MONO_STEEP_C12: [u64; 49] = w25b_mono_table(12, 55_000, 16_000);
const W25B_MONO_STEEP_C8: [u64; 49] = w25b_mono_table(8, 55_000, 16_000);

#[inline(always)]
#[allow(dead_code)]
fn select_w25b_mono_table(mode: u8, max_s18_gap: i64) -> [u64; 49] {
    let c = (max_s18_gap / 2).clamp(0, 48) as usize;
    if mode >= 2 {
        match c {
            8 => W25B_MONO_STEEP_C8,
            12 => W25B_MONO_STEEP_C12,
            _ => w25b_mono_table(c, 55_000, 16_000),
        }
    } else {
        match c {
            8 => W25B_MONO_SOFT_C8,
            12 => W25B_MONO_SOFT_C12,
            _ => w25b_mono_table(c, 40_000, 8_000),
        }
    }
}

#[inline(always)]
fn w25b_mono_table_ref(
    mode: u8,
    max_s18_gap: i64,
    custom: &mut core::mem::MaybeUninit<[u64; 49]>,
) -> &[u64; 49] {
    let c = (max_s18_gap / 2).clamp(0, 48) as usize;
    match (mode >= 2, c) {
        (true, 8) => &W25B_MONO_STEEP_C8,
        (true, 12) => &W25B_MONO_STEEP_C12,
        (false, 8) => &W25B_MONO_SOFT_C8,
        (false, 12) => &W25B_MONO_SOFT_C12,
        (true, _) => custom.write(w25b_mono_table(c, 55_000, 16_000)),
        (false, _) => custom.write(w25b_mono_table(c, 40_000, 8_000)),
    }
}

/// Wave 25B `G03c`: half-step `1.50^(g4/2) * 1000` table for `S23` on `max_row <= 6`
/// (fixes `S23`'s squared `2.25^d2_gap` distortion when `child_gap4 = 2 * d2_gap`!).
#[allow(dead_code)]
const POW_S23_W6: [u64; 49] = [
    1000, 1225, 1500, 1837, 2250, 2756, 3375, 4134, 5062, 6200, 7594, 9300, 11391, 13951, 17086,
    20926, 25629, 31389, 38443, 47083, 57665, 70625, 86498, 105937, 129746, 158906, 194620, 238359,
    291929, 357539, 437894, 536308, 656841, 804462, 985261, 1206694, 1477892, 1810040, 2216838,
    2715061, 3325257, 4072591, 4987885, 6108887, 7481828, 9163330, 11222741, 13744995, 16834112,
];

#[inline(always)]
fn live_deg_of_check(code: &CsrCode, state: &SearchState, row: usize) -> usize {
    if code.single_word_checks {
        state.avail_word(code, row).count_ones() as usize
    } else {
        let mut d = 0usize;
        for aw in code.avail_range(row) {
            d += unsafe { *state.available.get_unchecked(aw) }.count_ones() as usize;
        }
        d
    }
}

/// Helper: check `(deg, first_site)` of `row` during incremental `S1a` probe.
#[inline(always)]
fn probe_check_deg_and_first(code: &CsrCode, state: &SearchState, row: usize) -> (usize, usize) {
    if code.single_word_checks {
        let m = state.avail_word(code, row);
        let deg = m.count_ones() as usize;
        let first = if deg == 1 {
            let start = unsafe { *code.hr_off.get_unchecked(row) as usize };
            let pos = m.trailing_zeros() as usize;
            if code.has_u16_hr {
                unsafe { *code.hr_cols_u16.get_unchecked(start + pos) as usize }
            } else {
                unsafe { *code.hr_cols.get_unchecked(start + pos) as usize }
            }
        } else {
            0
        };
        (deg, first)
    } else {
        let mut deg = 0usize;
        let mut first_pos = 0usize;
        for (wi, aw) in code.avail_range(row).enumerate() {
            let m = unsafe { *state.available.get_unchecked(aw) };
            if m != 0 {
                if deg == 0 {
                    first_pos = (wi << 6) + (m.trailing_zeros() as usize);
                }
                deg += m.count_ones() as usize;
                if deg > 1 {
                    return (deg, 0);
                }
            }
        }
        let first = if deg == 1 {
            let start = unsafe { *code.hr_off.get_unchecked(row) as usize };
            unsafe { *code.hr_cols.get_unchecked(start + first_pos) as usize }
        } else {
            0
        };
        (deg, first)
    }
}

/// Incremental `O(deg(seed))` `S1a` unit-propagation inside a tentative probe (`Cond S23-1`, `Cond S24-2`).
/// Always checks `sw == 0` exact witness before pruning on EVERY forced push!
/// Caller MUST clear `state.s1_unit_q` and `state.s1_sat_q` on rollback!
#[inline(always)]
fn probe_incremental_s1a(
    code: &CsrCode,
    state: &mut SearchState,
    seed_site: usize,
    seed_was_selected: bool,
    preseeded: bool,
    p_blk_start: usize,
    wt: &mut usize,
    budget: &mut usize,
    use_coset: bool,
) -> PruneDecision {
    state.s1_sat_q.clear();
    if !preseeded {
        state.s1_unit_q.clear();
    }

    if seed_was_selected && use_coset && *wt >= code.min_stab_slack {
        for &g_u32 in code.vg(seed_site) {
            let sl = state.slack_i32(code, g_u32 as usize);
            if sl < 0 {
                return PruneDecision::Prune(PruneReason::Coset);
            }
            if sl == 0 {
                state.s1_sat_q.push(g_u32);
            }
        }
    }

    // Seed incident checks of all newly blocked sites since `p_blk_start` (plus `seed_site`).
    if !preseeded {
    let tlen = state.block_trail.len();
    for idx in p_blk_start..tlen {
        let s = unsafe { *state.block_trail.get_unchecked(idx) as usize };
        if code.single_word_checks {
            for &packed in code.vc_packed(s) {
                let row = (packed >> 6) as usize;
                let m = state.avail_word(code, row);
                if m == 0 {
                    if state.unsatisfied(row) {
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                } else if (m & (m - 1)) == 0 {
                    state.s1_unit_q.push(row as u32);
                }
            }
        } else {
            for &row_u32 in code.vc(s) {
                let row = row_u32 as usize;
                let (d, _) = probe_check_deg_and_first(code, state, row);
                if d == 0 {
                    if state.unsatisfied(row) {
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                } else if d == 1 {
                    state.s1_unit_q.push(row_u32);
                }
            }
        }
    }
    }

    // Fixpoint loop (Rules S1.1, S1.2, S1.3).
    loop {
        while let Some(g_u32) = state.s1_sat_q.pop() {
            let g = g_u32 as usize;
            let sl = state.slack_i32(code, g);
            if sl < 0 {
                return PruneDecision::Prune(PruneReason::Coset);
            }
            if sl == 0 {
                for &u_u32 in code.gr(g) {
                    let u = u_u32 as usize;
                    if !state.is_forbidden(u) && !state.block_site_and_queue_unit(code, u) {
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                }
            }
        }

        let Some(row_u32) = state.s1_unit_q.pop() else {
            break;
        };
        let row = row_u32 as usize;
        let (deg, u) = probe_check_deg_and_first(code, state, row);
        let odd = state.unsatisfied(row);
        if deg == 0 {
            if odd {
                return PruneDecision::Prune(PruneReason::Custom);
            }
            continue;
        }
        if deg > 1 {
            continue;
        }

        if !odd {
            if !state.block_site_and_queue_unit(code, u) {
                return PruneDecision::Prune(PruneReason::Custom);
            }
        } else {
            if *budget == 0 {
                return PruneDecision::Prune(PruneReason::Custom);
            }
            state.block_site(code, u);
            state.flip_add(code, u, use_coset);
            *wt += 1;
            *budget -= 1;

            if state.bad > 0 {
                return PruneDecision::Prune(PruneReason::Coset);
            }
            // Cond S23-1 / Cond S24-2: ALWAYS check `sw == 0` exact witness BEFORE `budget == 0`!
            if state.sw == 0 {
                if code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                    && code.stab_basis.is_nontrivial_words(state.selected.words())
                {
                    let sup = state.selected.support();
                    return PruneDecision::Witness(Witness {
                        weight: sup.len(),
                        support: sup,
                    });
                } else {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
            }
            if *budget == 0 {
                return PruneDecision::Prune(PruneReason::Custom);
            }
            if use_coset {
                for &g_u32 in code.vg(u) {
                    let sl = state.slack_i32(code, g_u32 as usize);
                    if sl < 0 {
                        return PruneDecision::Prune(PruneReason::Coset);
                    }
                    if sl == 0 {
                        state.s1_sat_q.push(g_u32);
                    }
                }
            }
            if code.single_word_checks {
                for &packed in code.vc_packed(u) {
                    let c = (packed >> 6) as usize;
                    let m = state.avail_word(code, c);
                    if m == 0 {
                        if state.unsatisfied(c) {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                    } else if (m & (m - 1)) == 0 {
                        state.s1_unit_q.push(c as u32);
                    }
                }
            } else {
                for &c_u32 in code.vc(u) {
                    let c = c_u32 as usize;
                    let (d, _) = probe_check_deg_and_first(code, state, c);
                    if d == 0 {
                        if state.unsatisfied(c) {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                    } else if d == 1 {
                        state.s1_unit_q.push(c_u32);
                    }
                }
            }
        }
    }

    PruneDecision::Continue
}

#[inline(always)]
fn viable_deg_of_check(code: &CsrCode, state: &SearchState, row: usize, use_u_alive: bool) -> usize {
    if !use_u_alive {
        return live_deg_of_check(code, state, row);
    }
    let mut cnt = 0usize;
    if code.single_word_checks {
        let mut av = state.avail_word(code, row);
        if code.has_u16_hr {
            let hr = code.hr_u16(row);
            while av != 0 {
                let bi = av.trailing_zeros() as usize;
                av &= av - 1;
                let q = unsafe { *hr.get_unchecked(bi) as usize };
                if ((unsafe { *state.u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0 {
                    cnt += 1;
                }
            }
        } else {
            let hr = code.hr(row);
            while av != 0 {
                let bi = av.trailing_zeros() as usize;
                av &= av - 1;
                let q = unsafe { *hr.get_unchecked(bi) as usize };
                if ((unsafe { *state.u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0 {
                    cnt += 1;
                }
            }
        }
    } else {
        for &q_u32 in code.hr(row) {
            let q = q_u32 as usize;
            if !state.is_forbidden(q)
                && ((unsafe { *state.u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0
            {
                cnt += 1;
            }
        }
    }
    cnt
}

// ============================================================================
// Wave 11/12 `W11-B1` / `W11.5-S23-TURBO` / `W12-B1` (`S29`) / `W12-B2` (`S30`):
// Hoisted single 5-tier ISA dispatch + zero-TLS `D4SparseScratch` & `S18Scratch`!
// ============================================================================


/// Wave 19 (`W19-R2` `Theorem A18.1` + `W19-CPU-R2`, `#840`/`#842`/`#845`):
struct W27R2Wide512 {
    k: usize,
    tight_sites: [u32; 512],
    has_pivot: [u64; 8],
    pivot_p: [[u64; 8]; 512],
    pivot_combo: [[u64; 8]; 512],
    piv_row_id: [u16; 512],
    pivot_rhs: [u8; 512],
    null_src_len: usize,
    null_src_row: [u16; s18_tightker::MAX_NULL_SRC],
    null_src_combo: [[u64; 8]; s18_tightker::MAX_NULL_SRC],
    rref_p: [[u64; 8]; 512],
    rref_combo: [[u64; 8]; 512],
    fb_cand_p: Vec<[u64; 8]>,
    fb_row_epoch: Vec<u16>,
    fb_cur_epoch: u16,
}

impl W27R2Wide512 {
    #[cold]
    fn new() -> Box<Self> {
        let mut out = Box::<Self>::new_uninit();
        let p = out.as_mut_ptr();
        unsafe {
            p.write_bytes(0, 1);
            core::ptr::addr_of_mut!((*p).fb_cand_p).write(Vec::new());
            core::ptr::addr_of_mut!((*p).fb_row_epoch).write(Vec::new());
            out.assume_init()
        }
    }

    #[inline(always)]
    fn record_incidence(
        &mut self,
        rows: &mut Vec<u32>,
        cap: usize,
        c: usize,
        wi: usize,
        bit: u64,
    ) {
        if self.fb_row_epoch[c] != self.fb_cur_epoch {
            if rows.len() == cap {
                return;
            }
            self.fb_row_epoch[c] = self.fb_cur_epoch;
            self.fb_cand_p[c].fill(0);
            rows.push(c as u32);
        }
        self.fb_cand_p[c][wi] |= bit;
    }

    #[cold]
    fn build_fallback_handoff_512(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        rows: &mut Vec<u32>,
        k: usize,
    ) {
        debug_assert!((256..=512).contains(&k));

        let cap = code.m.min(2048);
        rows.clear();
        rows.reserve(cap);
        if self.fb_row_epoch.len() < code.m {
            self.fb_row_epoch.resize(code.m, 0);
            self.fb_cand_p.resize(code.m, [0u64; 8]);
        }
        self.fb_cur_epoch = self.fb_cur_epoch.wrapping_add(1);
        if self.fb_cur_epoch == 0 {
            self.fb_row_epoch.fill(0);
            self.fb_cur_epoch = 1;
        }

        let mut i = 0usize;
        for w in 0..code.n_words {
            let mut sites = state.d4_scratch.b2[w] & state.free_mask[w];
            while sites != 0 {
                let q = (w << 6) + sites.trailing_zeros() as usize;
                sites &= sites - 1;
                self.tight_sites[i] = q as u32;

                let wi = i >> 6;
                let bit = 1u64 << (i & 63);
                if code.single_word_checks {
                    for &packed in code.vc_packed(q) {
                        self.record_incidence(rows, cap, (packed >> 6) as usize, wi, bit);
                    }
                } else {
                    for &c in code.vc(q) {
                        self.record_incidence(rows, cap, c as usize, wi, bit);
                    }
                }
                i += 1;
            }
        }
        debug_assert_eq!(i, k);

        self.has_pivot.fill(0);
        self.null_src_len = 0;

        let p = &mut self.rref_p[0];
        let combo = &mut self.rref_combo[0];

        for &c_u32 in rows.iter() {
            let c = c_u32 as usize;
            p.copy_from_slice(&self.fb_cand_p[c]);
            combo.fill(0);
            let mut rhs = state.unsatisfied(c) as u8;
            let mut stored = false;

            'reduce: for wi in 0..8 {
                while p[wi] != 0 {
                    let b = p[wi].trailing_zeros() as usize;
                    let bit = 1u64 << b;
                    let piv = (wi << 6) + b;
                    if self.has_pivot[wi] & bit == 0 {
                        combo[wi] |= bit;
                        self.pivot_p[piv].copy_from_slice(p);
                        self.pivot_combo[piv].copy_from_slice(combo);
                        self.piv_row_id[piv] = c as u16;
                        self.pivot_rhs[piv] = rhs;
                        self.has_pivot[wi] |= bit;
                        stored = true;
                        break 'reduce;
                    }
                    for j in wi..8 {
                        p[j] ^= self.pivot_p[piv][j];
                    }
                    for j in 0..=wi {
                        combo[j] ^= self.pivot_combo[piv][j];
                    }
                    rhs ^= self.pivot_rhs[piv];
                }
            }

            if !stored && rhs == 0 && self.null_src_len < s18_tightker::MAX_NULL_SRC {
                let si = self.null_src_len;
                self.null_src_row[si] = c as u16;
                self.null_src_combo[si].copy_from_slice(combo);
                self.null_src_len += 1;
            }
        }
        self.k = k;
    }

    #[cold]
    fn back_substitute(&mut self, rhs: &mut [u8; 512], single: &mut [u64; 8]) {
        for j in 0..self.k {
            if self.has_pivot[j >> 6] & (1u64 << (j & 63)) != 0 {
                self.rref_p[j].copy_from_slice(&self.pivot_p[j]);
                self.rref_combo[j].copy_from_slice(&self.pivot_combo[j]);
                rhs[j] = self.pivot_rhs[j];
            }
        }

        for piv in (0..self.k).rev() {
            let pw = piv >> 6;
            let pb = piv & 63;
            if self.has_pivot[pw] & (1u64 << pb) == 0 {
                continue;
            }

            let (lower_p, higher_p) = self.rref_p.split_at_mut(piv + 1);
            let (lower_c, higher_c) = self.rref_combo.split_at_mut(piv + 1);
            let rp = &mut lower_p[piv];
            let rc = &mut lower_c[piv];
            let mut rr = rhs[piv];

            for wi in pw..8 {
                let mut m = rp[wi] & self.has_pivot[wi];
                if wi == pw {
                    m &= (!1u64) << pb;
                }
                while m != 0 {
                    let q = (wi << 6) + m.trailing_zeros() as usize;
                    m &= m - 1;
                    let hi = q - (piv + 1);
                    for j in 0..8 {
                        rp[j] ^= higher_p[hi][j];
                        rc[j] ^= higher_c[hi][j];
                    }
                    rr ^= rhs[q];
                }
            }
            rhs[piv] = rr;
            if rp.iter().map(|word| word.count_ones()).sum::<u32>() == 1 {
                single[pw] |= 1u64 << pb;
            }
        }
    }
}

/// Dedicated lazily-boxed scratch embedded inside `S46ProbeCache` (`Cond W19-R2-TLS`: zero
/// `S18Scratch` aliasing when `S80` `PROBE_1R` or `S20` runs, zero stack bloat!).
struct W19R2Scratch {
    handoff: s18_tightker::S18R2Handoff,
    handoff_ready: bool,
    active_wide512: bool,
    wide512: Option<Box<W27R2Wide512>>,

    rref_p: [[u64; 4]; 255],
    rref_combo: [[u64; 4]; 255],
    rref_rhs: [u8; 512],
    has_singleton: [u64; 8],
    singleton_ready: [u64; 8],
    singleton_rows: Vec<[u64; 48]>,

    schur_ready: u64,
    schur_par_rhs: u64,
    schur_rows: Vec<[u64; 48]>,
    schur_cnt: usize,
    global_cnt: usize,
    global_sel_len: usize,

    site_to_b2: [u16; 3072],
    prev_k: usize,
    prev_sites: [u32; 512],
    b2_cols: [u16; 4],

    /// Lazily-sized fallback scratch for `build_fallback_handoff` when `S20`/`W13-A1`/`w17_coker`
    /// invalidated `S18Scratch` (`#860` #4: `100%` tight-node coverage, `0` `S18Scratch` touch!).
    fb_row_epoch: Vec<u16>,
    fb_cur_epoch: u16,
    fb_cand_rows: Vec<u32>,
    fb_cand_p: Vec<[u64; 4]>,
    /// Astra Max `#102` (`+r4hp`, default `false` via `write_bytes(0, 1)`):
    /// enables zero-copy child Rank-4 `F_2^4` Hyperplane × Deficit DP + `PackedBasis` audit.
    w29_rank4_hyperplane: bool,
}

impl W19R2Scratch {
    fn new() -> Box<Self> {
        let singleton_rows = vec![[0u64; 48]; 255];
        let schur_rows = vec![[0u64; 48]; 64];
        let fb_cand_rows = Vec::with_capacity(768);

        let mut out = Box::<Self>::new_uninit();
        let p = out.as_mut_ptr();
        unsafe {
            p.write_bytes(0, 1);
            core::ptr::addr_of_mut!((*p).handoff).write(s18_tightker::S18R2Handoff::new());
            core::ptr::addr_of_mut!((*p).wide512).write(None);
            core::ptr::addr_of_mut!((*p).singleton_rows).write(singleton_rows);
            core::ptr::addr_of_mut!((*p).schur_rows).write(schur_rows);
            core::ptr::addr_of_mut!((*p).fb_row_epoch).write(Vec::new());
            core::ptr::addr_of_mut!((*p).fb_cand_rows).write(fb_cand_rows);
            core::ptr::addr_of_mut!((*p).fb_cand_p).write(Vec::new());
            core::ptr::addr_of_mut!((*p).site_to_b2)
                .cast::<u16>()
                .write_bytes(0xff, 3072);
            out.assume_init()
        }
    }

    #[inline(always)]
    fn publish_narrow(&mut self, ready: bool) {
        self.active_wide512 = false;
        self.handoff_ready = ready;
    }

    #[inline(always)]
    fn build_fallback_handoff_w27(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        enable_wide: bool,
    ) -> bool {
        self.publish_narrow(false);
        if !enable_wide {
            return self.build_fallback_handoff(code, state);
        }

        let nw = code.n_words;
        if !state.d4_valid || nw > 48 || code.n > 3072 || code.m > 65_500 {
            return false;
        }
        let k: usize = (0..nw)
            .map(|w| (state.d4_scratch.b2[w] & state.free_mask[w]).count_ones() as usize)
            .sum();
        if k <= 255 {
            return self.build_fallback_handoff(code, state);
        }
        if k > 512 {
            return false;
        }

        let wide = self.wide512.get_or_insert_with(W27R2Wide512::new);
        wide.build_fallback_handoff_512(code, state, &mut self.fb_cand_rows, k);
        self.active_wide512 = true;
        self.handoff_ready = true;
        true
    }

    #[inline(always)]
    fn xor_unmasked_row(code: &CsrCode, r: usize, nw: usize, dst: &mut [u64; 48]) {
        // `#860` #3 (`W18-CPU-1`): prefer L1d-hot `hr_u16` scatter on `nw >= 16` (`max_row <= 10`)
        // to avoid `58–553 KiB` `dense_row` L1d thrash on `902/972/996/994/bb_2880`!
        if nw >= 16 && code.has_u16_hr && code.max_row <= 10 {
            for &q_u16 in code.hr_u16(r) {
                let q = q_u16 as usize;
                unsafe {
                    *dst.get_unchecked_mut(q >> 6) ^= 1u64 << (q & 63);
                }
            }
        } else if code.dense_w > 0 && code.dense_w >= nw {
            let dr = code.dense_row(r);
            for w in 0..nw {
                unsafe {
                    *dst.get_unchecked_mut(w) ^= *dr.get_unchecked(w);
                }
            }
        } else if code.has_u16_hr {
            for &q_u16 in code.hr_u16(r) {
                let q = q_u16 as usize;
                unsafe {
                    *dst.get_unchecked_mut(q >> 6) ^= 1u64 << (q & 63);
                }
            }
        } else {
            for &q_u32 in code.hr(r) {
                let q = q_u32 as usize;
                unsafe {
                    *dst.get_unchecked_mut(q >> 6) ^= 1u64 << (q & 63);
                }
            }
        }
    }

    /// Fallback `~2 µs` `PW = 4` forward elim directly into `self.handoff` when `S20`/`W13-A1`/`w17_coker`
    /// invalidated `S18Scratch` on a tight `cur_d4_gap <= 20` node (`#860` #4).
    #[inline(always)]
    fn build_fallback_handoff(&mut self, code: &CsrCode, state: &SearchState) -> bool {
        let nw = code.n_words;
        if !state.d4_valid || nw > 48 || code.n > 3072 || code.m > 65_500 {
            return false;
        }
        let mut k = 0usize;
        for w in 0..nw {
            let mut m = unsafe {
                *state.d4_scratch.b2.get_unchecked(w) & *state.free_mask.get_unchecked(w)
            };
            let base = w << 6;
            while m != 0 {
                let q = base + (m.trailing_zeros() as usize);
                m &= m - 1;
                if k >= 255 {
                    return false;
                }
                self.handoff.tight_sites[k] = q as u32;
                k += 1;
            }
        }
        if k == 0 {
            return false;
        }
        if self.fb_row_epoch.len() < code.m {
            self.fb_row_epoch.resize(code.m, 0);
        }
        if self.fb_cand_p.len() < code.m {
            self.fb_cand_p.resize(code.m, [0u64; 4]);
        }
        self.fb_cur_epoch = self.fb_cur_epoch.wrapping_add(1);
        if self.fb_cur_epoch == 0 {
            self.fb_row_epoch[..code.m].fill(0);
            self.fb_cur_epoch = 1;
        }
        let epoch = self.fb_cur_epoch;
        self.fb_cand_rows.clear();
        for i in 0..k {
            let q = self.handoff.tight_sites[i] as usize;
            let wi = i >> 6;
            let bit = 1u64 << (i & 63);
            if code.single_word_checks {
                for &packed in code.vc_packed(q) {
                    let c = (packed >> 6) as usize;
                    if unsafe { *self.fb_row_epoch.get_unchecked(c) } != epoch {
                        if self.fb_cand_rows.len() < 768 {
                            unsafe {
                                *self.fb_row_epoch.get_unchecked_mut(c) = epoch;
                                let p = self.fb_cand_p.get_unchecked_mut(c);
                                *p = [0u64; 4];
                                *p.get_unchecked_mut(wi) = bit;
                            }
                            self.fb_cand_rows.push(c as u32);
                        }
                    } else {
                        unsafe {
                            *self.fb_cand_p.get_unchecked_mut(c).get_unchecked_mut(wi) |= bit;
                        }
                    }
                }
            } else {
                for &c_u32 in code.vc(q) {
                    let c = c_u32 as usize;
                    if unsafe { *self.fb_row_epoch.get_unchecked(c) } != epoch {
                        if self.fb_cand_rows.len() < 768 {
                            unsafe {
                                *self.fb_row_epoch.get_unchecked_mut(c) = epoch;
                                let p = self.fb_cand_p.get_unchecked_mut(c);
                                *p = [0u64; 4];
                                *p.get_unchecked_mut(wi) = bit;
                            }
                            self.fb_cand_rows.push(c as u32);
                        }
                    } else {
                        unsafe {
                            *self.fb_cand_p.get_unchecked_mut(c).get_unchecked_mut(wi) |= bit;
                        }
                    }
                }
            }
        }
        let mut has_pivot = [0u64; 4];
        let mut nsl = 0usize;
        for ci in 0..self.fb_cand_rows.len() {
            let c = self.fb_cand_rows[ci] as usize;
            let mut p = unsafe { *self.fb_cand_p.get_unchecked(c) };
            let mut combo = [0u64; 4];
            let mut rhs = state.unsatisfied(c) as u8;
            let mut stored = false;
            'red_fb: for wi in 0..4 {
                while p[wi] != 0 {
                    let b_idx = p[wi].trailing_zeros() as usize;
                    let bit = 1u64 << b_idx;
                    let piv = (wi << 6) + b_idx;
                    if (has_pivot[wi] & bit) != 0 {
                        let pv = self.handoff.pivot_p[piv];
                        let pc = self.handoff.pivot_combo[piv];
                        for w2 in wi..4 {
                            p[w2] ^= pv[w2];
                        }
                        for w2 in 0..=wi {
                            combo[w2] ^= pc[w2];
                        }
                        rhs ^= self.handoff.pivot_rhs[piv];
                    } else {
                        combo[wi] |= bit;
                        self.handoff.pivot_p[piv] = p;
                        self.handoff.pivot_combo[piv] = combo;
                        self.handoff.piv_row_id[piv] = c as u16;
                        self.handoff.pivot_rhs[piv] = rhs;
                        has_pivot[wi] |= bit;
                        stored = true;
                        break 'red_fb;
                    }
                }
            }
            if !stored && rhs == 0 && nsl < s18_tightker::MAX_NULL_SRC {
                self.handoff.null_src_row[nsl] = c as u16;
                self.handoff.null_src_combo[nsl] = combo;
                nsl += 1;
            }
        }
        self.handoff.k = k;
        self.handoff.has_pivot = has_pivot;
        self.handoff.null_src_len = nsl;
        self.handoff_ready = true;
        true
    }

    #[inline(always)]
    fn parity_with_ds(row: &[u64; 48], ds: &[u32]) -> u8 {
        let mut p = 0u8;
        for &v_u32 in ds {
            let v = v_u32 as usize;
            p ^= ((unsafe { *row.get_unchecked(v >> 6) } >> (v & 63)) & 1) as u8;
        }
        p
    }

    /// `~0.8 µs` parent `B_2` descending back-substitution (`Cond W19-R2a` + `W27-BR` `R2-512`).
    #[inline(always)]
    fn prepare(&mut self, code: &CsrCode) -> bool {
        self.global_cnt = 0;
        self.global_sel_len = 0;
        self.schur_par_rhs = 0;
        if !self.handoff_ready || code.n > 3072 || code.n_words > 48 {
            return false;
        }

        let (sites, null_count): (&[u32], usize) = if self.active_wide512 {
            let Some(h) = self.wide512.as_deref() else {
                return false;
            };
            if !(256..=512).contains(&h.k) {
                return false;
            }
            (&h.tight_sites[..h.k], h.null_src_len)
        } else {
            let h = &self.handoff;
            if h.k == 0 || h.k > 255 {
                return false;
            }
            (&h.tight_sites[..h.k], h.null_src_len)
        };
        let k = sites.len();
        if sites.iter().any(|&q| q as usize >= code.n) {
            return false;
        }

        for &q in &self.prev_sites[..self.prev_k] {
            if (q as usize) < 3072 {
                self.site_to_b2[q as usize] = u16::MAX;
            }
        }
        for (i, &q) in sites.iter().enumerate() {
            self.site_to_b2[q as usize] = i as u16;
            self.prev_sites[i] = q;
        }
        self.prev_k = k;

        self.has_singleton.fill(0);
        self.singleton_ready.fill(0);
        self.schur_ready = 0;
        self.schur_cnt = null_count.min(s18_tightker::MAX_NULL_SRC);

        if self.active_wide512 {
            if self.singleton_rows.len() < k {
                self.singleton_rows.resize(512, [0u64; 48]);
            }
            self.wide512.as_deref_mut().unwrap().back_substitute(
                &mut self.rref_rhs,
                &mut self.has_singleton,
            );
            return true;
        }

        let hp = self.handoff.has_pivot;
        for j in 0..k {
            if ((hp[j >> 6] >> (j & 63)) & 1) != 0 {
                self.rref_p[j] = self.handoff.pivot_p[j];
                self.rref_combo[j] = self.handoff.pivot_combo[j];
                self.rref_rhs[j] = self.handoff.pivot_rhs[j];
            }
        }

        for piv in (0..k).rev() {
            let pw = piv >> 6;
            let pb = piv & 63;
            if ((hp[pw] >> pb) & 1) == 0 {
                continue;
            }
            let mut rp = self.rref_p[piv];
            let mut rc = self.rref_combo[piv];
            let mut rr = self.rref_rhs[piv];
            for wi in pw..4 {
                let mut m = rp[wi] & hp[wi];
                if wi == pw {
                    m &= (!1u64) << pb;
                }
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let q = (wi << 6) + b;
                    let q_rp = self.rref_p[q];
                    let q_rc = self.rref_combo[q];
                    rp[0] ^= q_rp[0];
                    rp[1] ^= q_rp[1];
                    rp[2] ^= q_rp[2];
                    rp[3] ^= q_rp[3];
                    rc[0] ^= q_rc[0];
                    rc[1] ^= q_rc[1];
                    rc[2] ^= q_rc[2];
                    rc[3] ^= q_rc[3];
                    rr ^= self.rref_rhs[q];
                }
            }
            self.rref_p[piv] = rp;
            self.rref_combo[piv] = rc;
            self.rref_rhs[piv] = rr;
            let wt_p =
                rp[0].count_ones() + rp[1].count_ones() + rp[2].count_ones() + rp[3].count_ones();
            if wt_p == 1 {
                self.has_singleton[pw] |= 1u64 << pb;
            }
        }
        true
    }

    #[inline(always)]
    fn bt_global_layout(&self) -> (&[u32], &[u64]) {
        if self.active_wide512 {
            let h = self.wide512.as_deref().unwrap();
            (&h.tight_sites[..h.k], &h.has_pivot)
        } else {
            let h = &self.handoff;
            (&h.tight_sites[..h.k], &h.has_pivot)
        }
    }

    #[inline(always)]
    fn xor_pivot_combo(
        code: &CsrCode,
        nw: usize,
        combo: &[u64],
        ids: &[u16],
        dst: &mut [u64; 48],
    ) {
        for (cw, &word) in combo.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let pj = (cw << 6) + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Self::xor_unmasked_row(code, ids[pj] as usize, nw, dst);
            }
        }
    }

    /// Lazy on-demand UNMASKED `b2_singletons[p]` materializer (`Cond W19-R2a`, `~80 ns` first hit).
    #[inline(always)]
    fn ensure_singleton(&mut self, code: &CsrCode, p: usize, nw: usize) {
        let pw = p >> 6;
        let bit = 1u64 << (p & 63);
        if self.singleton_ready[pw] & bit != 0 {
            return;
        }
        let (combo, ids): (&[u64], &[u16]) = if self.active_wide512 {
            let h = self.wide512.as_deref().unwrap();
            (&h.rref_combo[p], &h.piv_row_id)
        } else {
            (&self.rref_combo[p], &self.handoff.piv_row_id)
        };
        let dst = &mut self.singleton_rows[p];
        dst[..nw].fill(0);
        Self::xor_pivot_combo(code, nw, combo, ids, dst);
        self.singleton_ready[pw] |= bit;
    }

    /// Lazy on-demand UNMASKED `schur_rows[si]` materializer (`Cond W19-R2a`, `par_rhs == 0`).
    #[inline(always)]
    fn ensure_schur(&mut self, code: &CsrCode, si: usize, nw: usize) {
        let bit = 1u64 << si;
        if self.schur_ready & bit != 0 {
            return;
        }
        let (c, combo, ids): (usize, &[u64], &[u16]) = if self.active_wide512 {
            let h = self.wide512.as_deref().unwrap();
            (
                h.null_src_row[si] as usize,
                &h.null_src_combo[si],
                &h.piv_row_id,
            )
        } else {
            let h = &self.handoff;
            (
                h.null_src_row[si] as usize,
                &h.null_src_combo[si],
                &h.piv_row_id,
            )
        };
        let dst = &mut self.schur_rows[si];
        dst[..nw].fill(0);
        Self::xor_unmasked_row(code, c, nw, dst);
        Self::xor_pivot_combo(code, nw, combo, ids, dst);
        self.schur_ready |= bit;
    }

    /// Try packing one odd cut `cut_unmasked & nf2` into `(b0, b1, b2, tot4)`. Returns `true` if `cut & nf2 == 0` (PRUNE!).
    #[inline(always)]
    fn pack_odd_cut(
        cut_unmasked: &[u64; 48],
        nf2: &[u64],
        nw: usize,
        b0: &mut [u64; 48],
        b1: &mut [u64; 48],
        b2: &mut [u64; 48],
        tot4: &mut i64,
    ) -> bool {
        let mut any_nz = 0u64;
        let mut hit_b2 = 0u64;
        let mut hit_l3 = 0u64;
        let mut hit_l2 = 0u64;
        let mut hit_l1 = 0u64;
        for w in 0..nw {
            let cw = unsafe { *cut_unmasked.get_unchecked(w) & *nf2.get_unchecked(w) };
            any_nz |= cw;
            let b2w = b2[w];
            let b1w = b1[w];
            let b0w = b0[w];
            hit_b2 |= cw & b2w;
            hit_l3 |= cw & b1w & b0w;
            hit_l2 |= cw & b1w & !b0w;
            hit_l1 |= cw & !b1w & b0w;
        }
        if any_nz == 0 {
            return true;
        }
        if hit_b2 != 0 {
            return false;
        }
        let delta = if hit_l3 != 0 {
            1i64
        } else if hit_l2 != 0 {
            2i64
        } else if hit_l1 != 0 {
            3i64
        } else {
            4i64
        };
        for w in 0..nw {
            let cw = unsafe { *cut_unmasked.get_unchecked(w) & *nf2.get_unchecked(w) };
            if cw != 0 {
                s18_tightker::d4_add_delta_word(&mut b0[w], &mut b1[w], &mut b2[w], cw, delta);
            }
        }
        *tot4 += delta;
        false
    }

    /// `15 ns` pre-`S1a` `b2_singletons[p]` pre-kill for `(x_q = 0)` (`#847`, `Cond W19-R3e`):
    /// strictly before `S1a` (`ΔS == empty`, `nf2 = par_free \ {q}` -> `par_rhs(p)` is 100% exact!).
    #[inline(always)]
    fn prekill_x0_singleton(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        q: usize,
        cur_wt: usize,
        cur_b: usize,
        nw: usize,
    ) -> bool {
        let col = self.site_to_b2[q];
        if col == u16::MAX {
            return false;
        }
        let p = col as usize;
        if ((self.has_singleton[p >> 6] >> (p & 63)) & 1) == 0 || self.rref_rhs[p] == 0 {
            return false;
        }
        self.ensure_singleton(code, p, nw);
        let mut b0 = [0u64; 48];
        let mut b1 = [0u64; 48];
        let mut b2 = [0u64; 48];
        let mut nf2 = [0u64; 48];
        for w in 0..nw {
            let mut fm = unsafe { *state.free_mask.get_unchecked(w) };
            if w == (q >> 6) {
                fm &= !(1u64 << (q & 63));
            }
            nf2[w] = fm;
            b0[w] = unsafe { *state.d4_scratch.b0.get_unchecked(w) } & fm;
            b1[w] = unsafe { *state.d4_scratch.b1.get_unchecked(w) } & fm;
            b2[w] = unsafe { *state.d4_scratch.b2.get_unchecked(w) } & fm;
        }
        let mut tot4 = state.d4_scratch.total;
        if Self::pack_odd_cut(
            &self.singleton_rows[p],
            &nf2[..nw],
            nw,
            &mut b0,
            &mut b1,
            &mut b2,
            &mut tot4,
        ) {
            return true;
        }
        let mut p2 = 0i64;
        let mut p1 = 0i64;
        let mut p0 = 0i64;
        let mut p10 = 0i64;
        for w in 0..nw {
            p2 += b2[w].count_ones() as i64;
            p1 += b1[w].count_ones() as i64;
            p0 += b0[w].count_ones() as i64;
            p10 += (b1[w] & b0[w]).count_ones() as i64;
        }
        let phi_b = s18_tightker::top_k_sum_d4(cur_b as i64, p2, p10, p1 - p10, p0 - p10);
        if tot4 > phi_b {
            return true;
        }
        if cur_b >= 1 {
            let phi_bm1 =
                s18_tightker::top_k_sum_d4((cur_b - 1) as i64, p2, p10, p1 - p10, p0 - p10);
            if (tot4 > 4 * ((cur_b - 1) as i64) || phi_bm1 < tot4)
                && code.parity.even
                && ((cur_wt + cur_b) & 1) != 0
            {
                return true;
            }
        }
        false
    }

    /// Wave 27 `W27-W` + `W27-Y` + `W27-AR` + `W27-AT` + `W27-BT` (`out_w27bt`): materialize up to `8`
    /// unmasked Schur-reduced `S87`/`A9a` + shortest distinct `W25bQuotientCuts` + even-code `1_n`
    /// global rowspace equations into `schur_rows[48..56]` via `O(nw + popcount(ov))` bitscan (`0` allocs).
    #[cold]
    #[inline(never)]
    fn prepare_w27_globals(&mut self, code: &CsrCode, state: &SearchState) {
        const SLOTS: usize = 8;
        const TEMP: usize = 62;

        let first = s18_tightker::MAX_NULL_SRC;
        let nw = code.n_words;
        if nw == 0
            || nw > 48
            || code.n > 64 * nw
            || self.schur_rows.len() < 64
            || state.free_mask.len() < nw
            || (state.d4_valid && state.d4_scratch.b2.len() < nw)
        {
            return;
        }

        let (sites, has) = self.bt_global_layout();
        let pw = has.len();
        let mut piv_b2_mask = [0u64; 48];
        let mut live_b2_mask = [0u64; 48];

        for (j, &site) in sites.iter().enumerate() {
            if has[j >> 6] & (1u64 << (j & 63)) != 0 {
                let q = site as usize;
                if q >= code.n || usize::from(self.site_to_b2[q]) != j {
                    return;
                }
                piv_b2_mask[q >> 6] |= 1u64 << (q & 63);
            }
        }
        if state.d4_valid {
            for w in 0..nw {
                live_b2_mask[w] = state.free_mask[w] & state.d4_scratch.b2[w];
            }
        }

        let live_weight = |row: &[u64]| -> Option<u32> {
            let mut weight = 0u32;
            for w in 0..nw {
                let live = row[w] & state.free_mask[w];
                if state.d4_valid && (live & state.d4_scratch.b2[w]) != 0 {
                    return None;
                }
                weight += live.count_ones();
            }
            if weight == 0 {
                None
            } else {
                Some(weight)
            }
        };

        let duplicate = |rows: &[[u64; 48]], count: usize| -> bool {
            rows[first..first + count]
                .iter()
                .any(|prev| prev[..nw] == rows[TEMP][..nw])
        };

        let mut count = self.global_cnt;

        if let Ok(Some((family, _))) =
            crate::protocols::w27_tjoin::W27Family::from_code_for_state(
                code,
                state.s87_syn,
                state.blk_syn,
                &state.free_mask[..nw],
            )
        {
            for ordinal in 0..family.len() {
                if count == SLOTS {
                    break;
                }

                self.schur_rows[TEMP][..nw].fill(0);
                if !family.write_unmasked_row(code.n, ordinal, &mut self.schur_rows[TEMP][..nw]) {
                    continue;
                }
                if !self.reduce_global_row(code, TEMP, &piv_b2_mask) {
                    continue;
                }
                if live_weight(&self.schur_rows[TEMP][..nw]).is_none()
                    || duplicate(&self.schur_rows, count)
                {
                    continue;
                }

                self.schur_rows.copy_within(TEMP..TEMP + 1, first + count);
                count += 1;
            }
        }

        let fixed = count;
        if fixed < SLOTS {
            let cuts = if code.w25b_quotient.active && state.d4_valid {
                &code.w25b_quotient.cuts[..]
            } else {
                &[]
            };
            let bb_cuts = if state.d4_valid && code.n.div_ceil(64) <= nw {
                code.w29_bb_bank
                    .as_deref()
                    .map_or(&[][..], |b| &b.cuts[..])
            } else {
                &[]
            };
            let mut weights = [0u32; SLOTS];

            let ones = code.parity.even.then_some(None);
            let mut deferred: Option<&[u64]> = None;

            for candidate in cuts
                .iter()
                .map(|c| Some(&c.support[..]))
                .chain(bb_cuts.iter().map(|c| Some(&c.support[..])))
                .chain(ones)
            {
                let fast_key = match candidate {
                    Some(cut_support) => {
                        let Some(src) = cut_support.get(..nw) else {
                            continue;
                        };

                        let mut ov_piv = 0u64;
                        let mut ov_live_b2 = 0u64;
                        let mut raw_live_wt = 0u32;
                        for w in 0..nw {
                            let x = src[w];
                            ov_piv |= x & piv_b2_mask[w];
                            ov_live_b2 |= x & live_b2_mask[w];
                            raw_live_wt += (x & state.free_mask[w]).count_ones();
                        }

                        let key = if ov_piv == 0 {
                            if ov_live_b2 != 0 || raw_live_wt == 0 {
                                deferred = Some(src);
                                continue;
                            }
                            let pos = fixed
                                + weights[fixed..count].partition_point(|&old| old <= raw_live_wt);
                            if pos == SLOTS {
                                deferred = Some(src);
                                continue;
                            }
                            Some((raw_live_wt, pos))
                        } else {
                            None
                        };

                        self.schur_rows[TEMP][..nw].copy_from_slice(src);
                        key
                    }
                    None => {
                        let dst = &mut self.schur_rows[TEMP];
                        let full = code.n >> 6;
                        let tail = code.n & 63;
                        dst.fill(0);
                        dst[..full].fill(u64::MAX);
                        if tail != 0 {
                            dst[full] = (1u64 << tail) - 1;
                        }
                        None
                    }
                };

                deferred = None;
                let (weight, pos) = if let Some(key) = fast_key {
                    self.schur_rows[63][..pw].fill(0);
                    key
                } else {
                    if !self.reduce_global_row(code, TEMP, &piv_b2_mask) {
                        continue;
                    }
                    let Some(weight) = live_weight(&self.schur_rows[TEMP][..nw]) else {
                        continue;
                    };
                    let pos = fixed + weights[fixed..count].partition_point(|&old| old <= weight);
                    (weight, pos)
                };

                if pos == SLOTS || duplicate(&self.schur_rows, count) {
                    continue;
                }

                let end = count.min(SLOTS - 1);
                if pos < end {
                    self.schur_rows
                        .copy_within(first + pos..first + end, first + pos + 1);
                    weights.copy_within(pos..end, pos + 1);
                }
                self.schur_rows.copy_within(TEMP..TEMP + 1, first + pos);
                weights[pos] = weight;
                count = (count + 1).min(SLOTS);
            }

            if let Some(src) = deferred {
                self.schur_rows[TEMP][..nw].copy_from_slice(src);
                self.schur_rows[63][..pw].fill(0);
            }
        }

        for si in first..first + count {
            let bit = 1u64 << si;
            if Self::parity_with_ds(&self.schur_rows[si], &state.selected_list[..]) != 0 {
                self.schur_par_rhs |= bit;
            } else {
                self.schur_par_rhs &= !bit;
            }
            self.schur_ready |= bit;
        }

        self.global_cnt = count;
        if count != 0 {
            self.global_sel_len = state.selected_list.len();
        }
    }

    #[inline(always)]
    fn reduce_global_row(
        &mut self,
        code: &CsrCode,
        si: usize,
        piv_b2_mask: &[u64; 48],
    ) -> bool {
        let nw = code.n_words;
        let (rows, tail) = self.schur_rows.split_at_mut(63);
        let row = &mut rows[si];

        macro_rules! reduce {
            ($h:expr, $rref:expr, $pw:literal) => {{
                let h = $h;
                let rref = $rref;
                let combo = &mut tail[0][..$pw];
                combo.fill(0);

                for w in 0..nw {
                    let mut bits = row[w] & piv_b2_mask[w];
                    while bits != 0 {
                        let q = (w << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let j = usize::from(self.site_to_b2[q]);
                        for cw in 0..$pw {
                            combo[cw] ^= rref[j][cw];
                        }
                    }
                }
                for cw in 0..$pw {
                    let mut bits = combo[cw];
                    while bits != 0 {
                        let j = (cw << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let Some(&id) = h.piv_row_id.get(j) else {
                            return false;
                        };
                        let r = usize::from(id);
                        if r >= code.m {
                            return false;
                        }
                        Self::xor_unmasked_row(code, r, nw, row);
                    }
                }
                true
            }};
        }

        if self.active_wide512 {
            let h = self.wide512.as_deref().unwrap();
            reduce!(h, &h.rref_combo, 8)
        } else {
            reduce!(&self.handoff, &self.rref_combo, 4)
        }
    }

    /// Wave 27 `W27-AE` (`out_w27ae §B`, `#383`): zero-stack-copy `O(1)` child Rank-2 `F_2^2`
    /// hyperplane DP covering wide (`20..150`-site) `A9a`/`S87` globals dropped by `TJoinBuilder`'s
    /// `MAX_SUPPORT = 12` cap! Never mutates `u_br`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn offer_child_r2(
        active: bool,
        keys: &mut [u16; 2],
        kind: u16,
        index: usize,
        row: &[u64],
        nf2: &[u64],
        b2: &[u64],
        nw: usize,
        odd: bool,
    ) {
        if !active || index >= 8192 {
            return;
        }
        let key = (u16::from(!odd) << 15) | (kind << 13) | (index as u16);
        if key >= keys[1] || key == keys[0] {
            return;
        }
        let mut support = 0u64;
        for j in 0..nw {
            let v = row[j] & nf2[j];
            if (v & b2[j]) != 0 {
                return;
            }
            support |= v;
        }
        if support != 0 {
            keys[1] = keys[0].max(key);
            keys[0] = keys[0].min(key);
        }
    }

    #[cold]
    #[inline(never)]
    fn child_rank2(
        &self,
        keys: [u16; 2],
        state: &SearchState,
        free: &[u64],
        b: usize,
        exact: bool,
        total: i64,
    ) -> bool {
        static ZERO_48: [u64; 48] = [0u64; 48];
        let nw = free.len();
        let zero = &ZERO_48[..nw];
        let [a, mut c] = keys.map(|key| {
            let i = usize::from(key & 8191);
            if key == u16::MAX {
                zero
            } else if ((key >> 13) & 3) == 2 {
                &self.singleton_rows[i][..nw]
            } else {
                &self.schur_rows[i][..nw]
            }
        });
        let mut rhs = keys.map(|key| (key & 0x8000) == 0);
        if (0..nw).all(|j| ((a[j] ^ c[j]) & free[j]) == 0) {
            if rhs[0] != rhs[1] {
                return true;
            }
            c = zero;
            rhs[1] = false;
        }
        let d = &state.d4_scratch;
        matches!(
            crate::protocols::w27_tjoin::rank2_at(
                crate::protocols::w27_tjoin::W27Tier::from_validated(state.isa_level),
                4,
                free,
                &d.b0[..nw],
                &d.b1[..nw],
                &d.b2[..nw],
                [a, c],
                rhs,
                b,
                exact,
                4 * (b as i64),
                total,
                false,
            ),
            crate::protocols::w27_tjoin::W27Rank2::Prune
        )
    }

    /// Astra Max `#102` (`+r4hp`): zero-copy child key collector (`<= 8` sorted distinct `u16` keys,
    /// odd-first). Returns `true` ONLY on an exact `0 == 1` contradiction (`support == 0 && odd`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn offer_child_r4(
        active: bool,
        keys: &mut [u16; 8],
        len: &mut usize,
        kind: u16,
        index: usize,
        row: &[u64],
        nf2: &[u64],
        b2: &[u64],
        nw: usize,
        odd: bool,
    ) -> bool {
        if !active {
            return false;
        }
        let Some(key) = crate::protocols::w27_tjoin::r4_key(kind, index, odd) else {
            return false;
        };
        let mut support = 0u64;
        for j in 0..nw {
            let v = row[j] & nf2[j];
            if (v & b2[j]) != 0 {
                return false;
            }
            support |= v;
        }
        if support == 0 {
            return odd;
        }
        let n = *len;
        let mut pos = 0usize;
        while pos < n {
            if keys[pos] == key {
                return false;
            }
            if keys[pos] > key {
                break;
            }
            pos += 1;
        }
        if pos == 8 {
            return false;
        }
        let new_len = (n + 1).min(8);
        if pos + 1 < new_len {
            keys.copy_within(pos..new_len - 1, pos + 1);
        }
        keys[pos] = key;
        *len = new_len;
        false
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn child_rank4(
        &self,
        keys: &[u16],
        s2_rows: &[[u64; 48]],
        s2_rhs: &[bool],
        state: &SearchState,
        free: &[u64],
        wt: usize,
        b: usize,
        even: bool,
        total: i64,
    ) -> bool {
        use crate::protocols::w27_tjoin as w27;
        let nw = free.len();
        let d = &state.d4_scratch;
        let view = w27::FrozenPw4 {
            free,
            b0: &d.b0[..nw],
            b1: &d.b1[..nw],
            b2: &d.b2[..nw],
            price: w27::pw4_initial_price,
        };
        let input = w27::R4Input {
            view,
            wt,
            b,
            even,
            exact_wt: false,
            total,
        };
        let a = match input.prepare() {
            Ok(a) => a,
            Err(r) => return r == w27::W27Rank2::Prune,
        };
        let tier = w27::W27Tier::from_validated(state.isa_level);
        w27::with_r4_audit(nw, keys.len() + s2_rows.len(), |audit| {
            for &key in keys {
                let i = usize::from(key & 8191);
                let odd = (key & 0x8000) == 0;
                let row = if ((key >> 13) & 3) == 2 {
                    &self.singleton_rows[i][..nw]
                } else {
                    &self.schur_rows[i][..nw]
                };
                if audit.offer(a, row, odd, Some(key)).is_err() {
                    return true;
                }
            }
            for (row, &odd) in s2_rows.iter().zip(s2_rhs) {
                if audit.offer(a, &row[..nw], odd, Some(0)).is_err() {
                    return true;
                }
            }
            audit.decide(tier, a) == w27::W27Rank2::Prune
        })
    }

    /// `~150 ns` Zero-Gauss Probe Cut Transfer (`Theorem A18.1`, `Cond W19-R2a/b/c`) +
    /// Wave 27 `W27-P2b` (`out_w27n §3A`, `Cond W27-20`) zero-heap residual `T-Join`!
    /// Returns `None` on exact prune, or `Some(g4_r2)` while intersecting `u_br` if `want_u_br`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn probe_transfer(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        p_blk: usize,
        p_sel: usize,
        p_wt: usize,
        p_b: usize,
        nw: usize,
        want_u_br: bool,
        enable_w27_tjoin: bool,
        u_br: &mut [u64],
    ) -> Option<i64> {
        let ds = &state.selected_list[p_sel..];
        let mut tot4 = state.d4_scratch.total;
        for &v_u32 in ds {
            let v = v_u32 as usize;
            let w = v >> 6;
            let sh = v & 63;
            let lv = ((((unsafe { *state.d4_scratch.b2.get_unchecked(w) } >> sh) & 1) << 2)
                | (((unsafe { *state.d4_scratch.b1.get_unchecked(w) } >> sh) & 1) << 1)
                | ((unsafe { *state.d4_scratch.b0.get_unchecked(w) } >> sh) & 1))
                as i64;
            tot4 -= lv;
        }
        let mut b0 = [0u64; 48];
        let mut b1 = [0u64; 48];
        let mut b2 = [0u64; 48];
        for w in 0..nw {
            let fm = unsafe { *state.free_mask.get_unchecked(w) };
            b0[w] = unsafe { *state.d4_scratch.b0.get_unchecked(w) } & fm;
            b1[w] = unsafe { *state.d4_scratch.b1.get_unchecked(w) } & fm;
            b2[w] = unsafe { *state.d4_scratch.b2.get_unchecked(w) } & fm;
        }
        let nf2 = &state.free_mask[..nw];

        // Wave 27 `W27-P2b` + `W27-AF` (`out_w27n/af`): hoist even-parity `rb`, prune `ti > eff_t4`
        // in `O(1)` BEFORE Streams 1..4, and snapshot immutable `(tot4_init, d4_scratch)` (`100%` bit-exact when `false`!).
        let even_code = code.parity.even;
        let rb = if enable_w27_tjoin {
            crate::protocols::w27_tjoin::rank2_budget(even_code, p_wt, p_b)?
        } else {
            p_b
        };
        if enable_w27_tjoin && rb == 0 && state.sw > 0 {
            return None;
        }
        let (eff_t4, tot4_init, mut tj) = if enable_w27_tjoin {
            let et4 = 4 * (rb as i64);
            let ti = tot4;
            if ti > et4 {
                return None;
            }
            let ig = et4 - ti;
            let b = if (0..=12).contains(&ig) {
                Some(crate::protocols::w27_tjoin::TJoinBuilder::with_tier(
                    crate::protocols::w27_tjoin::FrozenPw4 {
                        free: nf2,
                        b0: &state.d4_scratch.b0[..nw],
                        b1: &state.d4_scratch.b1[..nw],
                        b2: &state.d4_scratch.b2[..nw],
                        price: crate::protocols::w27_tjoin::pw4_initial_price,
                    },
                    crate::protocols::w27_tjoin::W27Tier::from_validated(state.isa_level),
                ))
            } else {
                None
            };
            (et4, ti, b)
        } else {
            (0i64, 0i64, None)
        };
        let r2_child_active = enable_w27_tjoin
            && rb <= 48
            && nw <= 48
            && (0..=12).contains(&(eff_t4 - tot4_init));
        let mut r2_keys = [u16::MAX; 2];

        // Astra Max `#102` (`+r4hp`): zero-copy child Rank-4 `F_2^4` Hyperplane × Deficit DP setup.
        let tot4_before = tot4;
        let r4_rb = if self.w29_rank4_hyperplane {
            let Some(rb4) = crate::protocols::w27_tjoin::rank2_budget(even_code, p_wt, p_b) else {
                return None;
            };
            if rb4 == 0 && state.sw > 0 {
                return None;
            }
            if tot4_before > 4 * (rb4 as i64) {
                return None;
            }
            Some(rb4)
        } else {
            None
        };
        let r4_child_active = r4_rb.is_some_and(|rb4| {
            nw <= 48 && (0..=12).contains(&(4 * (rb4 as i64) - tot4_before))
        });
        let mut r4_keys = [u16::MAX; 8];
        let mut r4_len = 0usize;
        let mut r4_s2_rows: [core::mem::MaybeUninit<[u64; 48]>; 2] =
            [core::mem::MaybeUninit::uninit(); 2];
        let mut r4_s2_rhs = [false; 2];
        let mut r4_s2_len = 0usize;

        // 1. Activate `b2_singletons[p]` for all `p in B_2 \ nf2` (scanned via `state.block_trail[p_blk..]`).
        for &q_u32 in &state.block_trail[p_blk..] {
            let q = q_u32 as usize;
            let col = self.site_to_b2[q];
            if col == u16::MAX {
                continue;
            }
            let p = col as usize;
            if ((self.has_singleton[p >> 6] >> (p & 63)) & 1) == 0 {
                continue;
            }
            self.ensure_singleton(code, p, nw);
            let prhs = self.rref_rhs[p] ^ Self::parity_with_ds(&self.singleton_rows[p], ds);
            if let Some(builder) = tj.as_mut() {
                builder.offer(&self.singleton_rows[p][..nw], prhs != 0);
            }
            Self::offer_child_r2(
                r2_child_active,
                &mut r2_keys,
                2,
                p,
                &self.singleton_rows[p][..nw],
                nf2,
                &state.d4_scratch.b2[..nw],
                nw,
                prhs != 0,
            );
            if Self::offer_child_r4(
                r4_child_active,
                &mut r4_keys,
                &mut r4_len,
                2,
                p,
                &self.singleton_rows[p][..nw],
                nf2,
                &state.d4_scratch.b2[..nw],
                nw,
                prhs != 0,
            ) {
                return None;
            }
            if prhs != 0
                && Self::pack_odd_cut(
                    &self.singleton_rows[p],
                    nf2,
                    nw,
                    &mut b0,
                    &mut b1,
                    &mut b2,
                    &mut tot4,
                )
            {
                return None;
            }
        }

        // 2. Eliminate `B_2 & nf2` from newly odd checks touched by `ds` (`<= 4` XORs, zero `m_words` scan!).
        let mut seen_c = [0u32; 32];
        let mut seen_len = 0usize;
        for &v_u32 in ds {
            let v = v_u32 as usize;
            for &c_u32 in code.vc(v) {
                let c = c_u32 as usize;
                if !state.unsatisfied(c) {
                    continue;
                }
                let mut dup = false;
                for si in 0..seen_len {
                    if seen_c[si] == c_u32 {
                        dup = true;
                        break;
                    }
                }
                if dup {
                    continue;
                }
                if seen_len < 32 {
                    seen_c[seen_len] = c_u32;
                    seen_len += 1;
                }
                // Collect live `B_2 & nf2` sites in check `c`.
                let mut b2_cnt = 0usize;
                let mut ok = true;
                if code.has_u16_hr {
                    for &u_u16 in code.hr_u16(c) {
                        let u = u_u16 as usize;
                        if state.is_forbidden(u) {
                            continue;
                        }
                        let col = self.site_to_b2[u];
                        if col != u16::MAX {
                            let p = col as usize;
                            if b2_cnt >= 4 || ((self.has_singleton[p >> 6] >> (p & 63)) & 1) == 0 {
                                ok = false;
                                break;
                            }
                            self.b2_cols[b2_cnt] = col;
                            b2_cnt += 1;
                        }
                    }
                } else {
                    for &u_u32 in code.hr(c) {
                        let u = u_u32 as usize;
                        if state.is_forbidden(u) {
                            continue;
                        }
                        let col = self.site_to_b2[u];
                        if col != u16::MAX {
                            let p = col as usize;
                            if b2_cnt >= 4 || ((self.has_singleton[p >> 6] >> (p & 63)) & 1) == 0 {
                                ok = false;
                                break;
                            }
                            self.b2_cols[b2_cnt] = col;
                            b2_cnt += 1;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let mut rhs = 1u8;
                let mut row = [0u64; 48];
                Self::xor_unmasked_row(code, c, nw, &mut row);
                for bi in 0..b2_cnt {
                    let p = self.b2_cols[bi] as usize;
                    self.ensure_singleton(code, p, nw);
                    rhs ^= self.rref_rhs[p] ^ Self::parity_with_ds(&self.singleton_rows[p], ds);
                    for w in 0..nw {
                        row[w] ^= self.singleton_rows[p][w];
                    }
                }
                if let Some(builder) = tj.as_mut() {
                    builder.offer(&row[..nw], rhs != 0);
                }
                if r4_child_active {
                    let mut support = 0u64;
                    let mut b2_hit = 0u64;
                    for j in 0..nw {
                        let v = row[j] & nf2[j];
                        b2_hit |= v & state.d4_scratch.b2[j];
                        support |= v;
                    }
                    if b2_hit == 0 {
                        if support == 0 {
                            if rhs != 0 {
                                return None;
                            }
                        } else if r4_s2_len < 2 && (rhs != 0 || r4_s2_len == 0) {
                            r4_s2_rows[r4_s2_len].write(row);
                            r4_s2_rhs[r4_s2_len] = rhs != 0;
                            r4_s2_len += 1;
                        }
                    }
                }
                if rhs != 0
                    && Self::pack_odd_cut(&row, nf2, nw, &mut b0, &mut b1, &mut b2, &mut tot4)
                {
                    return None;
                }
            }
        }

        // 3. Apply `schur_cuts` (`par_rhs == 0`, `frow & B_2 == 0`; capped to `16` for L1d speed).
        let max_sc = self.schur_cnt.min(16);
        for si in 0..max_sc {
            self.ensure_schur(code, si, nw);
            let s_odd = Self::parity_with_ds(&self.schur_rows[si], ds) != 0;
            if let Some(builder) = tj.as_mut() {
                builder.offer(&self.schur_rows[si][..nw], s_odd);
            }
            Self::offer_child_r2(
                r2_child_active,
                &mut r2_keys,
                1,
                si,
                &self.schur_rows[si][..nw],
                nf2,
                &state.d4_scratch.b2[..nw],
                nw,
                s_odd,
            );
            if Self::offer_child_r4(
                r4_child_active,
                &mut r4_keys,
                &mut r4_len,
                1,
                si,
                &self.schur_rows[si][..nw],
                nf2,
                &state.d4_scratch.b2[..nw],
                nw,
                s_odd,
            ) {
                return None;
            }
            if s_odd
                && Self::pack_odd_cut(
                    &self.schur_rows[si],
                    nf2,
                    nw,
                    &mut b0,
                    &mut b1,
                    &mut b2,
                    &mut tot4,
                )
            {
                return None;
            }
        }

        // 3b. Wave 27 `W27-W` (`out_w27w`, `Cond W27-23`): `~5 ns/probe` transfer of parent
        // Schur-reduced `S87`/`A9a` global rowspace equations into `TJoinBuilder`, `+r4hp`, & `pack_odd_cut`!
        if (enable_w27_tjoin || r4_child_active)
            && self.global_cnt > 0
            && state.selected_list.len() >= self.global_sel_len
        {
            let global_ds = &state.selected_list[self.global_sel_len..];
            let first = s18_tightker::MAX_NULL_SRC;
            for si in first..first + self.global_cnt {
                let row = &self.schur_rows[si];
                let par_odd = ((self.schur_par_rhs >> si) & 1) != 0;
                let s_odd = par_odd ^ (Self::parity_with_ds(row, global_ds) != 0);
                if let Some(builder) = tj.as_mut() {
                    builder.offer(&row[..nw], s_odd);
                }
                Self::offer_child_r2(
                    r2_child_active,
                    &mut r2_keys,
                    0,
                    si,
                    &row[..nw],
                    nf2,
                    &state.d4_scratch.b2[..nw],
                    nw,
                    s_odd,
                );
                if Self::offer_child_r4(
                    r4_child_active,
                    &mut r4_keys,
                    &mut r4_len,
                    0,
                    si,
                    &row[..nw],
                    nf2,
                    &state.d4_scratch.b2[..nw],
                    nw,
                    s_odd,
                ) {
                    return None;
                }
                if enable_w27_tjoin
                    && s_odd
                    && Self::pack_odd_cut(
                        row,
                        nf2,
                        nw,
                        &mut b0,
                        &mut b1,
                        &mut b2,
                        &mut tot4,
                    )
                {
                    return None;
                }
            }
        }

        // Wave 27 `W27-AE` (`out_w27ae §B`, `#383`): independent `O(1)` child Rank-2 `F_2^2` DP
        // (covers wide `20..150`-site `A9a`/`S87` globals + parity-lifted gaps `13..=16`; NEVER touches `u_br`!).
        if r2_keys[0] != u16::MAX
            && self.child_rank2(
                r2_keys,
                state,
                nf2,
                rb,
                crate::protocols::w27_tjoin::rank2_exact(even_code, rb, tot4_init),
                tot4_init,
            )
        {
            return None;
        }

        // Astra Max `#102` (`+r4hp`): zero-copy child Rank-4 `F_2^4` Hyperplane × Deficit DP +
        // arbitrary-rank `PackedBasis` `0 = 1` audit (NEVER mutates `u_br`!).
        if r4_child_active
            && (r4_len > 0 || r4_s2_len > 0)
            && self.child_rank4(
                &r4_keys[..r4_len],
                unsafe {
                    core::slice::from_raw_parts(
                        r4_s2_rows.as_ptr().cast::<[u64; 48]>(),
                        r4_s2_len,
                    )
                },
                &r4_s2_rhs[..r4_s2_len],
                state,
                nf2,
                p_wt,
                p_b,
                even_code,
                tot4_before,
            )
        {
            return None;
        }

        // Wave 27 `W27-P2b` (`Theorem W27-D.1`, `Cond W27-20`, `out_w27n §3A`):
        // Independent zero-heap residual `T-Join` scalar prune + `S80` radar tightening ONLY!
        // NEVER substitutes into Step 4's per-site `need = tot4 - phi_bm1` / `u_br` mask!
        let tjoin_gap = if let Some(builder) = tj.as_ref() {
            match builder.solve() {
                crate::protocols::w27_tjoin::TJoinBound::Infeasible => return None,
                crate::protocols::w27_tjoin::TJoinBound::Cost(tau) => {
                    let tot4_tjoin = tot4_init + i64::from(tau);
                    if tot4_tjoin > eff_t4 {
                        return None;
                    }
                    Some(eff_t4 - tot4_tjoin)
                }
            }
        } else {
            None
        };

        // 4. Exact `Top-b` prune + `g4_r2` radar + `Cond W19-R2b/c` exact `need = tot4 - phi_bm1` narrowing!
        let mut p2 = 0i64;
        let mut p1 = 0i64;
        let mut p0 = 0i64;
        let mut p10 = 0i64;
        for w in 0..nw {
            p2 += b2[w].count_ones() as i64;
            p1 += b1[w].count_ones() as i64;
            p0 += b0[w].count_ones() as i64;
            p10 += (b1[w] & b0[w]).count_ones() as i64;
        }
        let n4 = p2;
        let n3 = p10;
        let n2 = p1 - p10;
        let n1 = p0 - p10;
        let step4_b = if enable_w27_tjoin { rb } else { p_b };
        let phi_b = s18_tightker::top_k_sum_d4(step4_b as i64, n4, n3, n2, n1);
        if tot4 > phi_b {
            return None;
        }
        let g4_r2 = phi_b - tot4;
        if step4_b >= 1 {
            let phi_bm1 = s18_tightker::top_k_sum_d4((step4_b - 1) as i64, n4, n3, n2, n1);
            if !enable_w27_tjoin
                && (tot4 > 4 * ((p_b - 1) as i64) || phi_bm1 < tot4)
                && code.parity.even
                && ((p_wt + p_b) & 1) != 0
            {
                return None;
            }
            let need = tot4 - phi_bm1;
            if need > 4 {
                return None;
            }
            if want_u_br && need >= 1 {
                for w in 0..nw {
                    let lv_m = match need {
                        4 => b2[w],
                        3 => b2[w] | (b1[w] & b0[w]),
                        2 => b2[w] | b1[w],
                        _ => b2[w] | b1[w] | b0[w],
                    };
                    u_br[w] &= lv_m;
                }
            }
        }
        let out_g4 = if let Some(gap) = tjoin_gap {
            g4_r2.min(gap)
        } else {
            g4_r2
        };
        Some(out_g4)
    }
}

struct WideS46ConjCache {
    u_cache: [[u64; 88]; MAX_PROBED_CACHE_S23],
    f1_cache: [[u64; 88]; MAX_PROBED_CACHE_S23],
}

impl WideS46ConjCache {
    fn new_boxed() -> Box<Self> {
        let mut storage = Box::<Self>::new_uninit();
        // SAFETY: `WideS46ConjCache` consists solely of `u64` arrays, for which all-zero is valid.
        unsafe {
            storage.as_mut().as_mut_ptr().write_bytes(0, 1);
            storage.assume_init()
        }
    }
}

/// Wave 15 (`W15-LP`, `#599` §2): Lazily-boxed TLS bitboard cache for `S46`/`S47b` (`0 B` when OFF,
/// hoisted outside `#[target_feature]` -> `0` nested `RefCell` conflict!).
struct S46ProbeCache {
    u_cache: [[u64; 48]; MAX_PROBED_CACHE_S23],
    f1_cache: [[u64; 48]; MAX_PROBED_CACHE_S23],
    r2: Option<Box<W19R2Scratch>>,
    sf: Option<Box<crate::protocols::w27_shortforest::ShortForestScratch>>,
    /// Wave 27 `W27-Y` (`out_w27y §2`): lazily provisioned `88`-word parent-`D2` snapshot for `nw in 49..=88`.
    wide_d2_proj: Option<Box<[[u64; 88]; 2]>>,
    /// Wave 27 `W27-BQ.2` (`out_w27bq §2`): lazily provisioned `88`-word `S76a` cache for `nw in 49..=88`.
    wide_conj: Option<Box<WideS46ConjCache>>,
}

mod s14_stack {
    use core::mem::MaybeUninit;
    use core::ops::{Deref, DerefMut};
    use core::slice;

    pub(super) struct PushBuf<T: Copy, const N: usize> {
        slots: [MaybeUninit<T>; N],
        len: usize,
    }

    impl<T: Copy, const N: usize> PushBuf<T, N> {
        #[inline(always)]
        pub(super) fn new() -> Self {
            Self {
                slots: [MaybeUninit::uninit(); N],
                len: 0,
            }
        }

        #[inline(always)]
        pub(super) fn clear(&mut self) {
            self.len = 0;
        }

        #[inline(always)]
        pub(super) fn push(&mut self, value: T) {
            self.slots[self.len].write(value);
            self.len += 1;
        }

        #[inline(always)]
        pub(super) fn reset_with(&mut self, n: usize, mut value: impl FnMut(usize) -> T) {
            let slots = &mut self.slots[..n];
            self.len = 0;
            for (i, slot) in slots.iter_mut().enumerate() {
                slot.write(value(i));
            }
            self.len = n;
        }

        #[inline(always)]
        pub(super) fn set_from(&mut self, src: &[T]) {
            self.reset_with(src.len(), |i| src[i]);
        }

        #[inline(always)]
        pub(super) fn as_slice(&self) -> &[T] {
            // SAFETY: `push` and `reset_with` publish only initialized elements.
            // `MaybeUninit<T>` has the size and alignment of `T`.
            unsafe { slice::from_raw_parts(self.slots.as_ptr().cast::<T>(), self.len) }
        }

        #[inline(always)]
        pub(super) fn as_mut_slice(&mut self) -> &mut [T] {
            // SAFETY: the same prefix invariant holds, and `&mut self` is exclusive.
            unsafe { slice::from_raw_parts_mut(self.slots.as_mut_ptr().cast::<T>(), self.len) }
        }
    }

    impl<T: Copy, const N: usize> Deref for PushBuf<T, N> {
        type Target = [T];

        #[inline(always)]
        fn deref(&self) -> &[T] {
            self.as_slice()
        }
    }

    impl<T: Copy, const N: usize> DerefMut for PushBuf<T, N> {
        #[inline(always)]
        fn deref_mut(&mut self) -> &mut [T] {
            self.as_mut_slice()
        }
    }

    pub(super) type WordPrefix<const N: usize> = PushBuf<u64, N>;
}

use s14_stack::{PushBuf, WordPrefix};

#[inline(always)]
fn clear_probe_hints(hints: &mut [u8], probed: &[(u32, bool, i64)]) {
    for &(site, _, _) in probed {
        hints[site as usize] = u8::MAX;
    }
}

/// Addendum 18g `#118` (`+sb2`): mode-1 D2 gap probe (`probe_dual_prune_fast_inline` already
/// returns `(d2_gap, minavail, ran_d2)` — never double-subtract from `2 * budget`!).
#[inline(always)]
fn w29_sb2_probe_gap<const ALLOW_DW40: bool>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    budget: usize,
    isa_level: IsaLevel,
) -> Option<(i64, bool)> {
    let saved_mode = state.probe_d2_mode;
    state.probe_d2_mode = 1;
    let res = p0::probe_dual_prune_fast_inline::<ALLOW_DW40>(
        code, config, state, budget, false, isa_level,
    );
    state.probe_d2_mode = saved_mode;
    res.map(|(gap, _, ran_d2)| (gap.max(0), ran_d2))
}

#[inline(always)]
fn fold_live_branch<const N: usize>(
    u_chk: &mut WordPrefix<N>,
    f1_chk: &mut WordPrefix<N>,
    have_chk_op: &mut bool,
    u: &[u64],
    f1: &[u64],
) {
    debug_assert_eq!(u.len(), f1.len());
    if *have_chk_op {
        for w in 0..u.len() {
            u_chk[w] |= u[w];
            f1_chk[w] &= f1[w];
        }
    } else {
        u_chk.set_from(u);
        f1_chk.set_from(f1);
        *have_chk_op = true;
    }
}

impl S46ProbeCache {
    fn new() -> Box<Self> {
        Box::new(Self {
            u_cache: [[0u64; 48]; MAX_PROBED_CACHE_S23],
            f1_cache: [[0u64; 48]; MAX_PROBED_CACHE_S23],
            r2: None,
            sf: None,
            wide_d2_proj: None,
            wide_conj: None,
        })
    }

    #[inline(always)]
    fn cache_store(&mut self, slot: usize, nw: usize, u: &[u64], f1: &[u64]) {
        if nw <= 48 {
            self.u_cache[slot][..nw].copy_from_slice(&u[..nw]);
            self.f1_cache[slot][..nw].copy_from_slice(&f1[..nw]);
        } else {
            assert!(nw <= 88);
            let wide = self.wide_conj.as_deref_mut().expect("wide S70 cache");
            wide.u_cache[slot][..nw].copy_from_slice(&u[..nw]);
            wide.f1_cache[slot][..nw].copy_from_slice(&f1[..nw]);
        }
    }

    #[inline(always)]
    fn cache_slices(&self, slot: usize, nw: usize) -> Option<(&[u64], &[u64])> {
        match nw {
            0..=48 => Some((
                self.u_cache.get(slot)?.get(..nw)?,
                self.f1_cache.get(slot)?.get(..nw)?,
            )),
            49..=88 => {
                let wide = self.wide_conj.as_deref()?;
                Some((
                    wide.u_cache.get(slot)?.get(..nw)?,
                    wide.f1_cache.get(slot)?.get(..nw)?,
                ))
            }
            _ => None,
        }
    }

    #[inline(always)]
    #[allow(dead_code)]
    fn fold_cached(
        &self,
        slot: usize,
        nw: usize,
        u_chk: &mut [u64],
        f1_chk: &mut [u64],
        have_chk_op: &mut bool,
    ) -> bool {
        let Some((u, f1)) = self.cache_slices(slot, nw) else {
            return false;
        };
        if *have_chk_op {
            for w in 0..nw {
                u_chk[w] |= u[w];
                f1_chk[w] &= f1[w];
            }
        } else {
            u_chk[..nw].copy_from_slice(u);
            f1_chk[..nw].copy_from_slice(f1);
            *have_chk_op = true;
        }
        true
    }

    #[inline(always)]
    fn fold_cached_prefix<const N: usize>(
        &self,
        slot: usize,
        nw: usize,
        u_chk: &mut WordPrefix<N>,
        f1_chk: &mut WordPrefix<N>,
        have_chk_op: &mut bool,
    ) -> bool {
        let Some((u, f1)) = self.cache_slices(slot, nw) else {
            return false;
        };
        fold_live_branch(u_chk, f1_chk, have_chk_op, u, f1);
        true
    }
}

#[cfg(test)]
mod w27_bq_wide_cache_tests {
    use super::*;

    #[test]
    fn width_51_cached_survivors_union_u_and_intersect_f1() {
        let mut sc = S46ProbeCache::new();
        let mut u = [0u64; 88];
        let mut f = [0u64; 88];

        u[47] = 7;
        sc.cache_store(0, 48, &u, &f);
        assert_eq!(sc.cache_slices(0, 48).unwrap().0[47], 7);
        assert!(sc.cache_slices(0, 51).is_none());

        sc.wide_conj = Some(WideS46ConjCache::new_boxed());
        u[47] = 0;
        u[48] = 0x30;
        u[50] = 0b011;
        f[50] = 0b001;
        sc.cache_store(0, 51, &u, &f);

        u[48] = 0x50;
        u[50] = 0b101;
        f[50] = 0b101;
        sc.cache_store(1, 51, &u, &f);

        let mut uc = [0u64; 88];
        let mut fc = [0u64; 88];
        let mut have = false;
        assert!(sc.fold_cached(0, 51, &mut uc, &mut fc, &mut have));
        assert!(sc.fold_cached(1, 51, &mut uc, &mut fc, &mut have));
        assert!(have);
        assert_eq!((uc[48], uc[50], fc[50]), (0x70, 0b111, 0b001));
        assert_eq!(sc.cache_slices(0, 48).unwrap().0[47], 7);

        u[87] = 1 << 63;
        sc.cache_store(0, 88, &u, &f);
        assert_eq!(sc.cache_slices(0, 88).unwrap().0[87], 1 << 63);
        assert!(sc.cache_slices(0, 89).is_none());
        assert!(sc.cache_slices(MAX_PROBED_CACHE_S23, 51).is_none());
    }
}

thread_local! {
    static S46_CACHE: RefCell<Option<Box<S46ProbeCache>>> = RefCell::new(None);
}

#[inline(always)]
fn with_s46_cache<R, F: FnOnce(&mut S46ProbeCache) -> R>(f: F) -> R {
    S46_CACHE.with(|cell| {
        let mut opt = cell.borrow_mut();
        let sc = opt.get_or_insert_with(S46ProbeCache::new);
        f(sc)
    })
}

/// Wave 15 (`S50`, `Cond S50-1`): Budget-tiered read-only `S18+S40c` probe escalation.
#[inline(always)]
fn s50_probe_tier(w6: &crate::w6_flags::W6Flags, p_b: usize) -> (usize, i64, bool) {
    if w6.w15_s50 {
        if p_b >= 16 {
            (5usize, 12i64, w6.w14_s40c)
        } else if p_b >= 14 {
            (4usize, 10i64, w6.w14_s40c)
        } else if p_b >= 12 {
            (3usize, 8i64, w6.w14_s40c)
        } else {
            (0usize, 0i64, false)
        }
    } else if w6.w14_s42_full && p_b >= 12 {
        (3usize, 8i64, w6.w14_s40c)
    } else if w6.w14_s42_lean && p_b >= 12 {
        (2usize, 6i64, w6.w14_s40c)
    } else if w6.w12_s30_1r && p_b >= 12 {
        (1usize, 4i64, false)
    } else {
        (0usize, 0i64, false)
    }
}

#[inline]
fn s23_pre_d2_prunes_base(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: &mut usize,
    use_s87: bool,
    use_a9: bool,
) -> bool {
    let decision = if use_s87 {
        s18_tightker::s87_eval_node_or_probe(code, state, wt, budget, false, false, true)
    } else if use_a9 {
        s18_tightker::a9_eval_node_w27(code, state, wt, budget, false, false)
    } else {
        return false;
    };
    matches!(decision, PruneDecision::Prune(_))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn s23_child_d2_gap_base(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: &mut usize,
    d2_gap: i64,
    ran_d2: bool,
    use_s87: bool,
    use_a9: bool,
) -> Option<i64> {
    if !(use_s87 || use_a9) || !ran_d2 || state.completion_total <= 0 || d2_gap > 12 {
        return Some(d2_gap);
    }
    let (cap, par_g2) = if use_s87 {
        s18_tightker::s87_child_d2_from_node(code, state, wt, *budget)
    } else {
        s18_tightker::a9_child_d2_from_node(code, state, wt, *budget)
    }?;
    let mut eff_d2_gap = d2_gap.min(par_g2);
    if cap < *budget {
        *budget = cap;
        state.s12_exact_wt = false;
        let new_g2 = 2 * (cap as i64) - state.completion_total;
        if new_g2 < 0 || cap == 0 {
            return None;
        }
        eff_d2_gap = eff_d2_gap.min(new_g2);
    }
    Some(eff_d2_gap)
}

#[inline]
fn bb_pre_state(code: &CsrCode, state: &mut SearchState, wt: usize, b: &mut usize) -> bool {
    let Some(f) = code.w29_fib64.as_deref() else {
        return false;
    };
    let old = *b;
    let ok = crate::protocols::w29_bb_fib64::fib64_probe_pre_d2(
        f,
        state.fib64_syn,
        &state.free_mask[..code.n_words],
        wt,
        b,
        code.parity.even,
    );
    if ok && *b < old {
        state.s12_exact_wt = false;
    }
    !ok
}

#[inline]
fn bb_post_state(
    code: &CsrCode,
    state: &SearchState,
    wt: usize,
    b: usize,
) -> Option<crate::protocols::w29_bb_fib64::FibChild> {
    let f = code.w29_fib64.as_deref()?;
    let nw = code.n_words;
    crate::protocols::w29_bb_fib64::fib64_child_d2(
        f,
        state.fib64_syn,
        &state.free_mask[..nw],
        &state.load_ge1[..nw],
        &state.load_ge2[..nw],
        state.completion_total,
        wt,
        b,
        code.parity.even,
        None,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn s23_pre_d2_prunes(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: &mut usize,
    use_s87: bool,
    use_a9: bool,
    bb: bool,
) -> bool {
    if s23_pre_d2_prunes_base(code, state, wt, budget, use_s87, use_a9) {
        return true;
    }
    bb && bb_pre_state(code, state, wt, budget)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn s23_child_d2_gap(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: &mut usize,
    d2_gap: i64,
    ran_d2: bool,
    use_s87: bool,
    use_a9: bool,
    bb: bool,
) -> Option<i64> {
    let old_gap = s23_child_d2_gap_base(
        code, state, wt, budget, d2_gap, ran_d2, use_s87, use_a9,
    )?;
    if !bb || !ran_d2 || state.completion_total <= 0 || d2_gap > 14 {
        return Some(old_gap);
    }
    let r = bb_post_state(code, state, wt, *budget)?;
    if r.cap < *budget {
        *budget = r.cap;
        state.s12_exact_wt = false;
    }
    Some(old_gap.min(r.g2))
}

#[inline(always)]
fn s70_keep_on_s1a_prune(sw_zero: bool, bad_zero: bool) -> bool {
    sw_zero && bad_zero
}

#[inline(always)]
fn s70_bb_candidate(alive: bool, no_witness: bool, sw_positive: bool) -> bool {
    alive && no_witness && sw_positive
}

/// Wave 15 (`Cond S46-1`, `Cond S46-7c`, `Cond S46-7d`): Conservatively capture `(u_br, f1_br)`
/// of a surviving tentative probe BEFORE rollback (`selected_list[p_sel..]` ORed into BOTH!).
#[inline(always)]
#[allow(clippy::too_many_arguments, dead_code)]
fn capture_probe_u_f1(
    state: &SearchState,
    d4_sc: &s12_d4::D4SparseScratch,
    s18_sc: &s18_tightker::S18Scratch,
    nw: usize,
    p_sel: usize,
    d4_g4: Option<i64>,
    ran_tier_a: bool,
    u_out: &mut [u64; 48],
    f1_out: &mut [u64; 48],
) {
    for w in 0..nw {
        let mut m = unsafe { *state.free_mask.get_unchecked(w) };
        if s18_sc.probe_out_u_valid {
            m &= s18_sc.probe_out_u[w];
        } else if let Some(g4) = d4_g4 {
            if g4 <= 3 && d4_sc.probe_b0.len() >= nw {
                let need = 4 - g4;
                let b2w = unsafe { *d4_sc.probe_b2.get_unchecked(w) };
                let b1w = unsafe { *d4_sc.probe_b1.get_unchecked(w) };
                let b0w = unsafe { *d4_sc.probe_b0.get_unchecked(w) };
                let d4_m = match need {
                    4 => b2w,
                    3 => b2w | (b1w & b0w),
                    2 => b2w | b1w,
                    _ => b2w | b1w | b0w,
                };
                m &= d4_m;
            }
        }
        if ran_tier_a && state.u_alive_valid {
            m &= unsafe { *state.u_alive.get_unchecked(w) };
        }
        u_out[w] = m;
        f1_out[w] = 0;
    }
    for &v_u32 in &state.selected_list[p_sel..] {
        let v = v_u32 as usize;
        let vw = v >> 6;
        let vbit = 1u64 << (v & 63);
        if vw < nw {
            f1_out[vw] |= vbit;
            u_out[vw] |= vbit;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn capture_probe_u_f1_prefix(
    state: &SearchState,
    d4_sc: &s12_d4::D4SparseScratch,
    s18_sc: &s18_tightker::S18Scratch,
    nw: usize,
    p_sel: usize,
    d4_g4: Option<i64>,
    ran_tier_a: bool,
    u_out: &mut WordPrefix<48>,
    f1_out: &mut WordPrefix<48>,
) {
    u_out.reset_with(nw, |w| {
        let mut m = unsafe { *state.free_mask.get_unchecked(w) };
        if s18_sc.probe_out_u_valid {
            m &= s18_sc.probe_out_u[w];
        } else if let Some(g4) = d4_g4 {
            if g4 <= 3 && d4_sc.probe_b0.len() >= nw {
                let b2 = unsafe { *d4_sc.probe_b2.get_unchecked(w) };
                let b1 = unsafe { *d4_sc.probe_b1.get_unchecked(w) };
                let b0 = unsafe { *d4_sc.probe_b0.get_unchecked(w) };
                m &= match 4 - g4 {
                    4 => b2,
                    3 => b2 | (b1 & b0),
                    2 => b2 | b1,
                    _ => b2 | b1 | b0,
                };
            }
        }
        if ran_tier_a && state.u_alive_valid {
            m &= unsafe { *state.u_alive.get_unchecked(w) };
        }
        m
    });
    f1_out.reset_with(nw, |_| 0);

    for &site in &state.selected_list[p_sel..] {
        let v = site as usize;
        let w = v >> 6;
        if w < nw {
            let bit = 1u64 << (v & 63);
            f1_out[w] |= bit;
            u_out[w] |= bit;
        }
    }
}

use crate::protocols::w27_shortforest::{
    ShortForestScratch as W27BsForest, SF_PROBE_LIMIT as W27_BS_SF_LIMIT,
};
use crate::protocols::w27_tjoin::rank2_budget as w27_bs_budget;

#[inline]
fn w27_bs_sf_node(
    code: &CsrCode,
    config: &SolverConfig,
    state: &SearchState,
    wt: usize,
    budget: usize,
) -> bool {
    config.w6.w27_p2c_shortforest
        && state.d4_valid
        && budget >= 8
        && (code.n_words <= 48 || (config.w6.w27_p1_wide && code.n_words <= 88))
        && code.max_row <= 10
        && code.n <= usize::from(u16::MAX)
        && w27_bs_budget(code.parity.even, wt, budget)
            .is_some_and(|rb| 4 * rb as i64 - state.d4_scratch.total <= 16)
}

fn w27_bs_provision_sf(
    cache: &mut S46ProbeCache,
    code: &CsrCode,
    config: &SolverConfig,
    state: &SearchState,
    wt: usize,
    budget: usize,
) {
    if w27_bs_sf_node(code, config, state, wt, budget) {
        cache.sf.get_or_insert_with(W27BsForest::new).reserve_for(code);
    }
}

#[inline]
fn w27_bs_prepare_sf(
    cache: &mut Option<&mut S46ProbeCache>,
    code: &CsrCode,
    state: &SearchState,
) -> bool {
    cache
        .as_deref_mut()
        .and_then(|sc| sc.sf.as_deref_mut())
        .is_some_and(|sf| sf.prepare_reserved(code, state, code.n_words))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn w27_bs_assess_sf(
    cache: &mut Option<&mut S46ProbeCache>,
    ordinal: &mut usize,
    code: &CsrCode,
    state: &SearchState,
    p_sel: usize,
    p_wt: usize,
    p_b: usize,
    ran_d2: bool,
) -> Option<i64> {
    if *ordinal >= W27_BS_SF_LIMIT {
        return Some(0);
    }
    let Some(sf) = cache.as_deref_mut().and_then(|sc| sc.sf.as_deref_mut()) else {
        return Some(0);
    };
    let ord = *ordinal;
    *ordinal += 1;
    sf.assess(ord, code, state, p_sel, p_wt, p_b, code.n_words, ran_d2)
}

#[inline]
fn w27_bs_parent_d4_info(
    enabled: bool,
    state: &SearchState,
    nw: usize,
) -> (bool, usize) {
    let d4 = &state.d4_scratch;
    if !enabled
        || !state.d4_valid
        || d4.total < 0
        || nw == 0
        || state.free_mask.len() < nw
        || d4.b0.len() < nw
        || d4.b1.len() < nw
        || d4.b2.len() < nw
    {
        return (false, 0);
    }
    let mut n4 = 0usize;
    for w in 0..nw {
        let four = d4.b2[w] & state.free_mask[w];
        if four & (d4.b0[w] | d4.b1[w]) != 0 {
            return (false, 0);
        }
        n4 += four.count_ones() as usize;
    }
    (true, n4)
}

/// Strictly prune-only (`bool`) + optional `u_br` narrowing (`BOTTLENECK_45M_ROUTES.md §4` line 222:
/// NEVER mutates surviving `child_g2` or `child_gap4`!).
#[inline]
#[allow(clippy::too_many_arguments)]
fn w27_parent_d4_child_step(
    code: &CsrCode,
    state: &SearchState,
    nw: usize,
    parent_n4: usize,
    p_blk: usize,
    p_sel: usize,
    p_wt: usize,
    p_b: usize,
    u_br: Option<&mut [u64]>,
) -> bool {
    if state.sw == 0 {
        return true;
    }
    let rb = match w27_bs_budget(code.parity.even, p_wt, p_b) {
        Some(rb) if rb > 0 => rb,
        _ => return false,
    };

    let d4 = &state.d4_scratch;
    let mut rhs = d4.total;
    for &site in &state.selected_list[p_sel..] {
        let q = site as usize;
        let w = q >> 6;
        let bit = q & 63;
        let load = ((d4.b0[w] >> bit) & 1)
            + 2 * ((d4.b1[w] >> bit) & 1)
            + 4 * ((d4.b2[w] >> bit) & 1);
        rhs -= load as i64;
    }
    if rhs <= 0 {
        return true;
    }
    if rhs > 4 * rb as i64 {
        return false;
    }

    let delta_blk = state.trail_mark().saturating_sub(p_blk);
    if parent_n4.saturating_sub(delta_blk) >= rb
        && (u_br.is_none() || rhs <= 4 * (rb - 1) as i64)
    {
        return true;
    }

    let mut n4 = 0i64;
    let mut n3 = 0i64;
    let mut n2 = 0i64;
    let mut n1 = 0i64;
    for w in 0..nw {
        let f = state.free_mask[w];
        let b0 = d4.b0[w];
        let b1 = d4.b1[w];
        n4 += i64::from((f & d4.b2[w]).count_ones());
        n3 += i64::from((f & b1 & b0).count_ones());
        n2 += i64::from((f & b1 & !b0).count_ones());
        n1 += i64::from((f & b0 & !b1).count_ones());
    }

    if s18_tightker::top_k_sum_d4(rb as i64, n4, n3, n2, n1) < rhs {
        return false;
    }
    let need = rhs - s18_tightker::top_k_sum_d4((rb - 1) as i64, n4, n3, n2, n1);
    if need > 4 {
        return false;
    }
    if let Some(words) = u_br {
        if need >= 1 {
            for (w, word) in words[..nw].iter_mut().enumerate() {
                let b0 = d4.b0[w];
                let b1 = d4.b1[w];
                let b2 = d4.b2[w];
                let level = match need {
                    1 => b2 | b1 | b0,
                    2 => b2 | b1,
                    3 => b2 | (b1 & b0),
                    _ => b2,
                };
                *word &= state.free_mask[w] & level;
            }
        }
    }
    true
}

struct S23Tail<'s> {
    code: &'s CsrCode,
    config: &'s SolverConfig,
    state: &'s mut SearchState,
    d4_sc: &'s mut s12_d4::D4SparseScratch,
    s18_sc: &'s mut s18_tightker::S18Scratch,
    s46_sc: Option<&'s mut S46ProbeCache>,
    wt: &'s mut usize,
    budget: &'s mut usize,
    best: &'s mut usize,
    minavail: usize,
    isa_level: IsaLevel,

    cur_wt: usize,
    cur_b: usize,
    orig_vdeg: usize,
    parent_d4_gap: i64,
    turbo: bool,
    use_coset: bool,
    enable_a9: bool,
    w27_s23_par: bool,
    s23_s87: bool,
    s23_s87_pre: bool,
    s23_a9: bool,
    s23_route_changed: bool,
    saved_exact_wt: bool,
    hom_ker: bool,
    saved_d4_valid: bool,
    saved_u_alive: bool,
    saved_s18_runs: u8,
    saved_s18_last_blk_len: usize,
    saved_s18_rearm: bool,
    saved_prep_restart: bool,
    ran_tier_a: bool,
    nw_top: usize,
    lp_active: bool,
    parent_d4_ok: bool,
    parent_n4: usize,
    sf_active: bool,
    sf_probe_ordinal: usize,

    best_row: usize,
    best_surv: usize,
    found_witness: Option<Witness>,
    all_dead_prune: bool,
    have_conj: bool,
    probed: &'s [(u32, bool, i64)],
    dead_sites: &'s [u32],
    u_all: &'s mut WordPrefix<48>,
    f1_all: &'s mut WordPrefix<48>,
}

macro_rules! s23_phase_set {
    ($module:ident $(, $features:literal)?) => {
        mod $module {
            use super::*;

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe)]
            unsafe fn run_s23_multi_row(
                code: &CsrCode,
                state: &SearchState,
                r: usize,
                filter_u_alive: bool,
                row_stack: &mut PushBuf<u32, 64>,
                stack_len: &mut usize,
                check_complete: &mut bool,
            ) {
                for &s_u32 in code.hr(r) {
                    let q = s_u32 as usize;
                    if !state.is_forbidden(q)
                        && (!filter_u_alive
                            || ((unsafe { *state.u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1)
                                != 0)
                    {
                        if *stack_len < 64 {
                            row_stack.push(s_u32);
                            *stack_len += 1;
                        } else {
                            *check_complete = false;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe, clippy::too_many_arguments)]
            unsafe fn run_s23_tier_a(
                code: &CsrCode,
                w6: &crate::w6_flags::W6Flags,
                state: &mut SearchState,
                s18_sc: &mut s18_tightker::S18Scratch,
                p_wt: &mut usize,
                p_b: &mut usize,
                use_coset: bool,
                enable_a9: bool,
                hom_ker: bool,
                s23_route_changed: bool,
                ran_d2: bool,
                isa_level: IsaLevel,
                ran_tier_a: &mut bool,
                probe_ran_tier_a: &mut bool,
                child_gap4: &mut i64,
                alive: &mut bool,
                found_witness: &mut Option<Witness>,
            ) {
                *ran_tier_a = true;
                *probe_ran_tier_a = true;
                state.d4_valid = false;
                state.u_alive_valid = false;
                state.used_bitboard_d2 = ran_d2;
                state.completion_denom = 2;
                let mut s20_probe = s18_tightker::S20Config {
                    gray: w6.w10_s20_gray,
                    use_coset,
                    hom_ker,
                    w27_p1_wide: w6.w27_p1_wide,
                    ..s18_tightker::S20Config::default()
                };
                if s23_route_changed {
                    s20_probe.w19_r2_handoff = false;
                    s20_probe.w27_p1_tjoin = false;
                    s20_probe.w26_r1_quotient = w6.w26_r1_quotient;
                    s20_probe.w26_r2_s512_s40c = w6.w26_r2_s512_s40c;
                    s20_probe.w26_r3b_free_par = w6.w26_r3b_free_par;
                }
                match s18_tightker::run_s18_cut_with_scratch(
                    code,
                    state,
                    s18_sc,
                    p_wt,
                    p_b,
                    4,
                    16,
                    enable_a9,
                    state.blk_syn,
                    &code.a9_block_of,
                    s20_probe,
                    isa_level,
                ) {
                    PruneDecision::Continue => {
                        if state.d4_valid {
                            *child_gap4 = ((4 * (*p_b as i64)) - state.d4_scratch.total).max(0);
                        }
                        if state.u_alive_valid && (1..=255).contains(&state.u_alive_count) {
                            match s18_tightker::run_s18_fast_with_scratch(
                                code,
                                state,
                                s18_sc,
                                p_wt,
                                p_b,
                                s20_probe,
                            ) {
                                PruneDecision::Continue => {}
                                PruneDecision::Prune(_) => *alive = false,
                                PruneDecision::Witness(wit) => *found_witness = Some(wit),
                            }
                        }
                    }
                    PruneDecision::Prune(_) => *alive = false,
                    PruneDecision::Witness(wit) => *found_witness = Some(wit),
                }
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe)]
            unsafe fn run_s23_phase_b_s29_s47b<const ALLOW_DW40: bool>(
                t: &mut S23Tail<'_>,
            ) -> Option<PruneDecision> {
                let code = t.code;
                let config = t.config;
                let w6 = &config.w6;
                let state = &mut *t.state;
                let d4_sc = &mut *t.d4_sc;
                let s18_sc = &mut *t.s18_sc;
                let mut s46_sc = t.s46_sc.as_deref_mut();
                let wt = &mut *t.wt;
                let budget = &mut *t.budget;
                let isa_level = t.isa_level;
                let cur_wt = t.cur_wt;
                let cur_b = t.cur_b;
                let pd2p_s23_here = w6.w29_pd2p_s23_at(code, cur_wt, cur_b);
                let parent_d4_gap = t.parent_d4_gap;
                let turbo = t.turbo;
                let use_coset = t.use_coset;
                let enable_a9 = t.enable_a9;
                let w27_s23_par = t.w27_s23_par;
                let s23_s87 = t.s23_s87;
                let s23_s87_pre = t.s23_s87_pre;
                let s23_a9 = t.s23_a9;
                let s23_route_changed = t.s23_route_changed;
                let saved_exact_wt = t.saved_exact_wt;
                let hom_ker = t.hom_ker;
                let saved_s18_runs = t.saved_s18_runs;
                let saved_s18_last_blk_len = t.saved_s18_last_blk_len;
                let saved_s18_rearm = t.saved_s18_rearm;
                let saved_prep_restart = t.saved_prep_restart;
                let ran_tier_a = t.ran_tier_a;
                let nw_top = t.nw_top;
                let lp_active = t.lp_active;
                let parent_d4_ok = t.parent_d4_ok;
                let parent_n4 = t.parent_n4;
                let sf_active = t.sf_active;
                let mut sf_probe_ordinal = t.sf_probe_ordinal;
                let best_row = t.best_row;
                let mut have_conj = t.have_conj;
                let probed = t.probed;
                let probed_len = probed.len();
                let u_all = &mut *t.u_all;
                let f1_all = &mut *t.f1_all;

                const K0_S29: usize = 12;
                let nw = code.n_words;
                let mut f1_sites = PushBuf::<u32, 64>::new();
                let mut f1_len = 0usize;
                let mut found_witness: Option<Witness> = None;

                // Step S29-0: `5 ns` zero-probe `Top-b` instant-force when `parent_d4_gap == 0 && |B_2| == b`!
                let mut n4_cnt = 0usize;
                for w in 0..nw {
                    let b2w = unsafe {
                        *state.d4_scratch.b2.get_unchecked(w) & *state.free_mask.get_unchecked(w)
                    };
                    n4_cnt += b2w.count_ones() as usize;
                }
                if parent_d4_gap == 0 && n4_cnt == cur_b && n4_cnt <= 64 {
                    for w in 0..nw {
                        let mut b2w = unsafe {
                            *state.d4_scratch.b2.get_unchecked(w)
                                & *state.free_mask.get_unchecked(w)
                        };
                        let base = w << 6;
                        while b2w != 0 {
                            let q = base + (b2w.trailing_zeros() as usize);
                            b2w &= b2w - 1;
                            if f1_len < 64 {
                                f1_sites.push(q as u32);
                                f1_len += 1;
                            }
                        }
                    }
                } else if n4_cnt > 0 {
                    // Step S29-1: Rank top `K_0 = 12` `B_2` sites by `(not_in_best, min_unsat_deg, -unsat_deg, q)`.
                    let mut z_keys = [u64::MAX; K0_S29];
                    let mut z_sites = [0u32; K0_S29];
                    let mut z_len = 0usize;
                    for w in 0..nw {
                        let mut b2w = unsafe {
                            *state.d4_scratch.b2.get_unchecked(w)
                                & *state.free_mask.get_unchecked(w)
                        };
                        let base = w << 6;
                        while b2w != 0 {
                            let q = base + (b2w.trailing_zeros() as usize);
                            b2w &= b2w - 1;
                            let mut in_best = false;
                            let mut min_udeg = 63u64;
                            let mut udeg = 0u64;
                            if code.single_word_checks {
                                for &packed in code.vc_packed(q) {
                                    let row = (packed >> 6) as usize;
                                    if state.unsatisfied(row) {
                                        udeg += 1;
                                        if row == best_row {
                                            in_best = true;
                                        }
                                        let d = (state.avail_word(code, row).count_ones() as u64)
                                            .min(63);
                                        if d < min_udeg {
                                            min_udeg = d;
                                        }
                                    }
                                }
                            } else {
                                for &row_u32 in code.vc(q) {
                                    let row = row_u32 as usize;
                                    if state.unsatisfied(row) {
                                        udeg += 1;
                                        if row == best_row {
                                            in_best = true;
                                        }
                                    }
                                }
                            }
                            let not_in_best = u64::from(!in_best);
                            let inv_udeg = 255u64.saturating_sub(udeg.min(255));
                            let key = (not_in_best << 48)
                                | (min_udeg << 40)
                                | (inv_udeg << 32)
                                | (q as u64);
                            if z_len < K0_S29 {
                                let mut pos = z_len;
                                while pos > 0 && key < z_keys[pos - 1] {
                                    z_keys[pos] = z_keys[pos - 1];
                                    z_sites[pos] = z_sites[pos - 1];
                                    pos -= 1;
                                }
                                z_keys[pos] = key;
                                z_sites[pos] = q as u32;
                                z_len += 1;
                            } else if key < z_keys[K0_S29 - 1] {
                                let mut pos = K0_S29 - 1;
                                while pos > 0 && key < z_keys[pos - 1] {
                                    z_keys[pos] = z_keys[pos - 1];
                                    z_sites[pos] = z_sites[pos - 1];
                                    pos -= 1;
                                }
                                z_keys[pos] = key;
                                z_sites[pos] = q as u32;
                            }
                        }
                    }

                    // Step S29-2: Probe `x_q = 0` on top `z_sites[..z_len]` (`Cond S29-1..8d`).
                    for zi in 0..z_len {
                        let q = z_sites[zi] as usize;
                        let p_blk = state.trail_mark();
                        let p_sel = state.select_mark();
                        let mut p_wt = cur_wt;
                        let mut p_b = cur_b;
                        state.s1_unit_q.clear();
                        state.s1_sat_q.clear();

                        s18_sc.probe_out_u_valid = false;
                        let mut z_d4_g4: Option<i64> = None;
                        let mut zero_alive = state.block_site_and_queue_unit(code, q);
                        if zero_alive && !state.s1_unit_q.is_empty() {
                            match probe_incremental_s1a(
                                code,
                                state,
                                q,
                                false,
                                true,
                                p_blk,
                                &mut p_wt,
                                &mut p_b,
                                use_coset,
                            ) {
                                PruneDecision::Continue => {}
                                PruneDecision::Prune(_) => zero_alive = false,
                                PruneDecision::Witness(wit) => found_witness = Some(wit),
                            }
                        }

                        let s23_bb = w6.w29_bb_branch && code.w29_fib64.is_some();
                        if zero_alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && (w27_s23_par || s23_bb)
                        {
                            zero_alive = !s23_pre_d2_prunes(
                                code,
                                state,
                                p_wt,
                                &mut p_b,
                                w27_s23_par && s23_s87_pre,
                                w27_s23_par && s23_a9,
                                s23_bb,
                            );
                        }
                        if parent_d4_ok
                            && !ran_tier_a
                            && zero_alive
                            && found_witness.is_none()
                            && state.sw > 0
                        {
                            zero_alive = w27_parent_d4_child_step(
                                code, state, nw_top, parent_n4, p_blk, p_sel, p_wt, p_b, None,
                            );
                        }

                        if zero_alive && found_witness.is_none() && state.sw > 0 {
                            let saved_pd2_mode = state.probe_d2_mode;
                            if pd2p_s23_here {
                                state.probe_d2_mode = 3;
                            }
                            let pd2_res = p0::probe_dual_prune_inline::<ALLOW_DW40>(
                                code, config, state, p_b, isa_level,
                            );
                            state.probe_d2_mode = saved_pd2_mode;
                            match pd2_res {
                                None => zero_alive = false,
                                Some((d2_gap, _c_minav, ran_d2)) => 's29_d2: {
                                    let before_child_d2 = p_b;
                                    let Some(eff_d2_gap) = s23_child_d2_gap(
                                        code, state, p_wt, &mut p_b, d2_gap, ran_d2, s23_s87,
                                        s23_a9, s23_bb,
                                    ) else {
                                        zero_alive = false;
                                        break 's29_d2;
                                    };
                                    if parent_d4_ok
                                        && !ran_tier_a
                                        && p_b < before_child_d2
                                        && !w27_parent_d4_child_step(
                                            code, state, nw_top, parent_n4, p_blk, p_sel, p_wt,
                                            p_b, None,
                                        )
                                    {
                                        zero_alive = false;
                                        break 's29_d2;
                                    }
                                    if sf_active
                                        && !ran_tier_a
                                        && w27_bs_assess_sf(
                                            &mut s46_sc,
                                            &mut sf_probe_ordinal,
                                            code,
                                            state,
                                            p_sel,
                                            p_wt,
                                            p_b,
                                            ran_d2,
                                        )
                                        .is_none()
                                    {
                                        zero_alive = false;
                                        break 's29_d2;
                                    }
                                    let (z_rounds, z_gap, z_s40c) = if w6.w15_s50 {
                                        s50_probe_tier(w6, p_b)
                                    } else if w6.w12_s30_1r && p_b >= 12 {
                                        (1usize, 4i64, false)
                                    } else {
                                        (0usize, 0i64, false)
                                    };
                                    let z_snap_gap: i64 = if z_rounds > 0 { z_gap } else { 4 };
                                    let z_d2_lim: i64 = if z_gap >= 12 {
                                        6
                                    } else if z_gap >= 10 {
                                        5
                                    } else if z_gap >= 8 {
                                        4
                                    } else {
                                        3
                                    };
                                    if ran_d2 && eff_d2_gap <= z_d2_lim && p_b >= 4 {
                                        match s12_d4::probe_d4_gap_only::<ALLOW_DW40>(
                                            code,
                                            state,
                                            d4_sc,
                                            p_wt,
                                            p_b,
                                            false,
                                            enable_a9,
                                            state.blk_syn,
                                            &code.a9_block_of,
                                            z_snap_gap,
                                            w6.d4_cpu_flags(),
                                            isa_level,
                                        ) {
                                            None => zero_alive = false,
                                            Some(g4) => {
                                                z_d4_g4 = Some(g4);
                                                if g4 <= 3 && nw <= 48 && d4_sc.probe_b0.len() >= nw
                                                {
                                                    if s18_tightker::probe_zero_ca_d4_with_scratch(
                                                        code,
                                                        state,
                                                        s18_sc,
                                                        &d4_sc.probe_b0[..nw],
                                                        &d4_sc.probe_b1[..nw],
                                                        &d4_sc.probe_b2[..nw],
                                                        4 - g4,
                                                        hom_ker,
                                                    ) {
                                                        zero_alive = false;
                                                    } else if !w6.w15_s50
                                                        && w6.w10_s20_gray
                                                        && s18_tightker::probe_s20_gray8_d4_with_scratch(
                                                            code,
                                                            state,
                                                            s18_sc,
                                                            &d4_sc.probe_b0[..nw],
                                                            &d4_sc.probe_b1[..nw],
                                                            &d4_sc.probe_b2[..nw],
                                                            p_b,
                                                            4 - g4,
                                                            hom_ker,
                                                        )
                                                    {
                                                        zero_alive = false;
                                                    }
                                                }
                                                if zero_alive
                                                    && z_rounds > 0
                                                    && p_b >= 12
                                                    && (1..=z_gap).contains(&g4)
                                                    && nw <= 48
                                                    && d4_sc.probe_b0.len() >= nw
                                                    && s18_tightker::probe_s30_1r_with_scratch(
                                                        code,
                                                        state,
                                                        s18_sc,
                                                        &d4_sc.probe_b0[..nw],
                                                        &d4_sc.probe_b1[..nw],
                                                        &d4_sc.probe_b2[..nw],
                                                        (4 * (p_b as i64)) - g4,
                                                        p_wt,
                                                        p_b,
                                                        z_rounds,
                                                        z_gap,
                                                        z_s40c,
                                                        enable_a9,
                                                        state.blk_syn,
                                                        &code.a9_block_of,
                                                        hom_ker,
                                                        w6.w26_r1_quotient,
                                                        isa_level,
                                                    )
                                                {
                                                    zero_alive = false;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Wave 15 (`S47b`, `Cond S46-7c`): capture `(u_0, f1_0)` of surviving `x_q = 0` BEFORE rollback!
                        let mut u_0 = WordPrefix::<48>::new();
                        let mut f1_0 = WordPrefix::<48>::new();
                        let do_s47b = lp_active
                            && w6.w15_s47b
                            && zi < 8
                            && zero_alive
                            && found_witness.is_none();
                        if do_s47b {
                            capture_probe_u_f1_prefix(
                                state, d4_sc, s18_sc, nw, p_sel, z_d4_g4, false, &mut u_0,
                                &mut f1_0,
                            );
                        }

                        // Unconditional rollback (`Cond S29-2/8b`)!
                        state.s1_unit_q.clear();
                        state.s1_sat_q.clear();
                        state.unselect_to(code, p_sel, use_coset);
                        state.unblock_to(code, p_blk);
                        if s23_route_changed {
                            state.s12_exact_wt = saved_exact_wt;
                        }
                        state.prep_restart = saved_prep_restart;
                        state.s18_cut_runs = saved_s18_runs;
                        state.s18_last_blk_len = saved_s18_last_blk_len;
                        state.s18_rearm = saved_s18_rearm;

                        if let Some(wit) = found_witness {
                            return Some(PruneDecision::Witness(wit));
                        }
                        if !zero_alive && f1_len < 64 {
                            f1_sites.push(q as u32);
                            f1_len += 1;
                            break;
                        }

                        // Wave 15 (`S47b`, Thm `30.2`): binary conjunction `(x_q = 1) v (x_q = 0)` on top `K_b = 8`!
                        if do_s47b {
                            let q_u32 = q as u32;
                            let mut hit_idx: Option<usize> = None;
                            for pi in 0..probed_len {
                                if probed[pi].0 == q_u32 {
                                    hit_idx = Some(pi);
                                    break;
                                }
                            }
                            if let Some(pi) = hit_idx {
                                if probed[pi].1 {
                                    if let Some(ref sc46) = s46_sc {
                                        for w in 0..nw {
                                            u_all[w] &= u_0[w] | sc46.u_cache[pi][w];
                                            f1_all[w] |= f1_0[w] & sc46.f1_cache[pi][w];
                                        }
                                        have_conj = true;
                                    }
                                } else {
                                    for w in 0..nw {
                                        u_all[w] &= u_0[w];
                                        f1_all[w] |= f1_0[w];
                                    }
                                    have_conj = true;
                                }
                            } else if !state.is_forbidden(q) {
                                // Wave 16 (`W16-S47b-FAST`, `#640`/`#645`): skip uncached `x_q = 1` when `u_0` dropped
                                // nothing outside `{q}` AND `f1_0 == 0` (algebraically guaranteed no-op if `x_q = 1` lives!).
                                let mut u0_useful = !w6.w16_s47b_fast;
                                if !u0_useful {
                                    let qw = q >> 6;
                                    let qbit = 1u64 << (q & 63);
                                    for w in 0..nw {
                                        let mut fm = unsafe { *state.free_mask.get_unchecked(w) };
                                        if w == qw {
                                            fm &= !qbit;
                                        }
                                        if (fm & !u_0[w]) != 0 || f1_0[w] != 0 {
                                            u0_useful = true;
                                            break;
                                        }
                                    }
                                }
                                if u0_useful {
                                    // Probe `x_q = 1` once to complete the binary conjunction!
                                    let p1_blk = state.trail_mark();
                                    let p1_sel = state.select_mark();
                                    state.block_site(code, q);
                                    state.flip_add(code, q, use_coset);
                                    let mut p1_wt = cur_wt + 1;
                                    let mut p1_b = cur_b - 1;
                                    let mut one_alive = true;
                                    let mut one_d4_g4: Option<i64> = None;
                                    s18_sc.probe_out_u_valid = false;

                                    if state.bad > 0 {
                                        one_alive = false;
                                    } else if state.sw == 0 {
                                        if code.is_nontrivial_fast(
                                            state.selected.words(),
                                            &state.selected_list,
                                        ) && code
                                            .stab_basis
                                            .is_nontrivial_words(state.selected.words())
                                        {
                                            let sup = state.selected.support();
                                            found_witness = Some(Witness {
                                                weight: sup.len(),
                                                support: sup,
                                            });
                                        } else {
                                            one_alive = false;
                                        }
                                    } else if (w6.w9_a11_2g || w6.w11_a2_span)
                                        && code.a11_active
                                        && !(turbo && code.a11_v2_mode)
                                        && !a11::on_push_site(code, state, q, w6.w9_a11_chain)
                                    {
                                        one_alive = false;
                                    } else {
                                        match probe_incremental_s1a(
                                            code,
                                            state,
                                            q,
                                            true,
                                            false,
                                            p1_blk,
                                            &mut p1_wt,
                                            &mut p1_b,
                                            use_coset,
                                        ) {
                                            PruneDecision::Continue => {}
                                            PruneDecision::Prune(_) => one_alive = false,
                                            PruneDecision::Witness(wit) => {
                                                found_witness = Some(wit)
                                            }
                                        }
                                    }
                                    let s47b_bb = w6.w29_bb_branch && code.w29_fib64.is_some();
                                    if one_alive
                                        && found_witness.is_none()
                                        && state.sw > 0
                                        && (w27_s23_par || s47b_bb)
                                    {
                                        one_alive = !s23_pre_d2_prunes(
                                            code,
                                            state,
                                            p1_wt,
                                            &mut p1_b,
                                            w27_s23_par && s23_s87_pre,
                                            w27_s23_par && s23_a9,
                                            s47b_bb,
                                        );
                                    }
                                    if parent_d4_ok
                                        && !ran_tier_a
                                        && one_alive
                                        && found_witness.is_none()
                                        && state.sw > 0
                                    {
                                        one_alive = w27_parent_d4_child_step(
                                            code, state, nw_top, parent_n4, p1_blk, p1_sel, p1_wt,
                                            p1_b, None,
                                        );
                                    }
                                    if one_alive && found_witness.is_none() && state.sw > 0 {
                                        let saved_pd2_mode = state.probe_d2_mode;
                                        if pd2p_s23_here {
                                            state.probe_d2_mode = 3;
                                        }
                                        let pd2_res = p0::probe_dual_prune_inline::<ALLOW_DW40>(
                                            code, config, state, p1_b, isa_level,
                                        );
                                        state.probe_d2_mode = saved_pd2_mode;
                                        match pd2_res {
                                            None => one_alive = false,
                                            Some((d2_gap, _, ran_d2)) => 's47b_d2: {
                                                let before_child_d2 = p1_b;
                                                let Some(eff_d2_gap) = s23_child_d2_gap(
                                                    code, state, p1_wt, &mut p1_b, d2_gap, ran_d2,
                                                    s23_s87, s23_a9, s47b_bb,
                                                ) else {
                                                    one_alive = false;
                                                    break 's47b_d2;
                                                };
                                                if parent_d4_ok
                                                    && !ran_tier_a
                                                    && p1_b < before_child_d2
                                                    && !w27_parent_d4_child_step(
                                                        code, state, nw_top, parent_n4, p1_blk,
                                                        p1_sel, p1_wt, p1_b, None,
                                                    )
                                                {
                                                    one_alive = false;
                                                    break 's47b_d2;
                                                }
                                                let (o_rounds, o_gap, o_s40c) =
                                                    s50_probe_tier(w6, p1_b);
                                                let o_snap_gap: i64 =
                                                    if o_rounds > 0 { o_gap } else { 4 };
                                                let o_d2_lim: i64 = if o_gap >= 12 {
                                                    6
                                                } else if o_gap >= 10 {
                                                    5
                                                } else if o_gap >= 8 {
                                                    4
                                                } else {
                                                    3
                                                };
                                                if ran_d2 && eff_d2_gap <= o_d2_lim && p1_b >= 4 {
                                                    match s12_d4::probe_d4_gap_only::<ALLOW_DW40>(
                                                        code,
                                                        state,
                                                        d4_sc,
                                                        p1_wt,
                                                        p1_b,
                                                        false,
                                                        enable_a9,
                                                        state.blk_syn,
                                                        &code.a9_block_of,
                                                        o_snap_gap,
                                                        w6.d4_cpu_flags(),
                                                        isa_level,
                                                    ) {
                                                        None => one_alive = false,
                                                        Some(g4) => {
                                                            one_d4_g4 = Some(g4);
                                                            if g4 <= 3
                                                                && d4_sc.probe_b0.len() >= nw
                                                                && s18_tightker::probe_zero_ca_d4_with_scratch(
                                                                    code,
                                                                    state,
                                                                    s18_sc,
                                                                    &d4_sc.probe_b0[..nw],
                                                                    &d4_sc.probe_b1[..nw],
                                                                    &d4_sc.probe_b2[..nw],
                                                                    4 - g4,
                                                                    hom_ker,
                                                                )
                                                            {
                                                                one_alive = false;
                                                            }
                                                            if one_alive
                                                                && o_rounds > 0
                                                                && p1_b >= 12
                                                                && (1..=o_gap).contains(&g4)
                                                                && d4_sc.probe_b0.len() >= nw
                                                                && s18_tightker::probe_s30_1r_with_scratch(
                                                                    code,
                                                                    state,
                                                                    s18_sc,
                                                                    &d4_sc.probe_b0[..nw],
                                                                    &d4_sc.probe_b1[..nw],
                                                                    &d4_sc.probe_b2[..nw],
                                                                    (4 * (p1_b as i64)) - g4,
                                                                    p1_wt,
                                                                    p1_b,
                                                                    o_rounds,
                                                                    o_gap,
                                                                    o_s40c,
                                                                    enable_a9,
                                                                    state.blk_syn,
                                                                    &code.a9_block_of,
                                                                    hom_ker,
                                                                    w6.w26_r1_quotient,
                                                                    isa_level,
                                                                )
                                                            {
                                                                one_alive = false;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    let mut u_1 = WordPrefix::<48>::new();
                                    let mut f1_1 = WordPrefix::<48>::new();
                                    if one_alive && found_witness.is_none() {
                                        capture_probe_u_f1_prefix(
                                            state, d4_sc, s18_sc, nw, p1_sel, one_d4_g4, false,
                                            &mut u_1, &mut f1_1,
                                        );
                                    }
                                    state.s1_unit_q.clear();
                                    state.s1_sat_q.clear();
                                    state.unselect_to(code, p1_sel, use_coset);
                                    state.unblock_to(code, p1_blk);
                                    if s23_route_changed {
                                        state.s12_exact_wt = saved_exact_wt;
                                    }
                                    state.prep_restart = saved_prep_restart;
                                    state.s18_cut_runs = saved_s18_runs;
                                    state.s18_last_blk_len = saved_s18_last_blk_len;
                                    state.s18_rearm = saved_s18_rearm;

                                    if let Some(wit) = found_witness {
                                        return Some(PruneDecision::Witness(wit));
                                    }
                                    if one_alive {
                                        for w in 0..nw {
                                            u_all[w] &= u_0[w] | u_1[w];
                                            f1_all[w] |= f1_0[w] & f1_1[w];
                                        }
                                        have_conj = true;
                                    } else {
                                        for w in 0..nw {
                                            u_all[w] &= u_0[w];
                                            f1_all[w] |= f1_0[w];
                                        }
                                        have_conj = true;
                                    }
                                }
                            }
                        }
                    }
                }

                // Step S29-3: Commit forced-1s strictly obeying `Cond S29-8a/8b/8e`!
                if f1_len > 0 {
                    for fi in 0..f1_len {
                        let q = f1_sites[fi] as usize;
                        if state.is_forbidden(q) || *budget == 0 {
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            return Some(PruneDecision::Prune(PruneReason::Fractional));
                        }
                        state.block_site(code, q);
                        state.flip_add(code, q, use_coset);
                        *wt += 1;
                        *budget -= 1;
                        if state.bad > 0 {
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            return Some(PruneDecision::Prune(PruneReason::Coset));
                        }
                        // Cond S29-8a: ALWAYS check `sw == 0` exact witness BEFORE `a11` / `*budget == 0`!
                        if state.sw == 0 {
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            if code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                                && code.stab_basis.is_nontrivial_words(state.selected.words())
                            {
                                let sup = state.selected.support();
                                return Some(PruneDecision::Witness(Witness {
                                    weight: sup.len(),
                                    support: sup,
                                }));
                            } else {
                                return Some(PruneDecision::Prune(PruneReason::Fractional));
                            }
                        }
                        if (w6.w9_a11_2g || w6.w11_a2_span)
                            && code.a11_active
                            && !a11::on_push_site(code, state, q, w6.w9_a11_chain)
                        {
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            return Some(PruneDecision::Prune(PruneReason::Coset));
                        }
                        if *budget == 0 {
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            return Some(PruneDecision::Prune(PruneReason::Fractional));
                        }
                    }
                    state.s1_unit_q.clear();
                    state.s1_sat_q.clear();
                    state.u_alive_valid = false;
                    state.d4_valid = false;
                    state.used_bitboard_d2 = false;
                    state.s1_need_full_scan = true;
                    state.s18_rearm = true;
                    state.prep_restart = true;
                    return Some(PruneDecision::Continue);
                }

                t.have_conj = have_conj;
                t.sf_probe_ordinal = sf_probe_ordinal;
                None
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe)]
            unsafe fn run_s23_tail<const ALLOW_DW40: bool>(mut t: S23Tail<'_>) -> PruneDecision {
                // Cond S23-3: invalidate stale probe-overwritten caches (`#473` #4: preserve `u_alive`/`d4` when `!ran_tier_a`)!
                t.state.u_alive_valid = if t.ran_tier_a { false } else { t.saved_u_alive };
                t.state.used_bitboard_d2 = false;
                t.state.s1_need_full_scan = true;
                t.state.d4_valid = if t.ran_tier_a { false } else { t.saved_d4_valid };
                if t.s23_route_changed {
                    t.state.s12_exact_wt = t.saved_exact_wt;
                }

                if let Some(wit) = t.found_witness.take() {
                    return PruneDecision::Witness(wit);
                }
                if t.all_dead_prune {
                    return PruneDecision::Prune(PruneReason::Custom);
                }

                // Cond S23-8c: trail-block all dead literals & trigger clean `'prep_loop` restart!
                let dead_len = t.dead_sites.len();
                let mut dead_blocked_any = false;
                if dead_len > 0 {
                    for &q_u32 in t.dead_sites {
                        let q = q_u32 as usize;
                        if !t.state.is_forbidden(q) {
                            if !t.state.block_site_and_queue_unit(t.code, q) {
                                t.state.s1_unit_q.clear();
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                            dead_blocked_any = true;
                        }
                    }
                    t.state.s1_unit_q.clear();
                    if dead_blocked_any {
                        t.state.s1_need_full_scan = true;
                        t.state.s18_rearm = true;
                        t.state.prep_restart = true;
                    }
                }

                // Wave 12 `W12-B1`: Protocol `S29` (`ZeroProbe-B2`, Thm `28.1`, `Cond S29-1..8e`)!
                // Strictly gated on `b >= 12 && saved_d4_valid && !ran_tier_a && parent_d4_gap <= 8` & `dead_len == 0`!
                let s29_max_parent_gap: i64 = if t.config.w6.w15_s50 {
                    if t.cur_b >= 16 {
                        12
                    } else if t.cur_b >= 14 {
                        10
                    } else {
                        8
                    }
                } else {
                    8
                };
                if t.config.w6.w12_s29_zero
                    && dead_len == 0
                    && t.cur_b >= 12
                    && t.saved_d4_valid
                    && !t.ran_tier_a
                    && t.parent_d4_gap <= s29_max_parent_gap
                {
                    if let Some(dec) =
                        unsafe { self::run_s23_phase_b_s29_s47b::<ALLOW_DW40>(&mut t) }
                    {
                        return dec;
                    }
                }

                let code = t.code;
                let w6 = &t.config.w6;
                let state = t.state;
                let wt = t.wt;
                let budget = t.budget;
                let best = t.best;
                let minavail = t.minavail;
                let cur_wt = t.cur_wt;
                let cur_b = t.cur_b;
                let orig_vdeg = t.orig_vdeg;
                let turbo = t.turbo;
                let use_coset = t.use_coset;
                let saved_u_alive = t.saved_u_alive;
                let nw_top = t.nw_top;
                let lp_active = t.lp_active;
                let best_row = t.best_row;
                let best_surv = t.best_surv;
                let have_conj = t.have_conj;
                let u_all = t.u_all;
                let f1_all = t.f1_all;

                // Wave 15/16 (`W15-LP`, `Cond S46-7b/7e/5`, `Cond W16-S46-1..3`): Commit proven `(u_all, f1_all)` conjunction!
                if have_conj
                    && lp_active
                    && (dead_len == 0 || w6.w16_s46_unstarve)
                    && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                {
                    let mut f1_cnt = 0usize;
                    let mut drop_any = false;
                    let mut drop_mask = WordPrefix::<48>::new();
                    for w in 0..nw_top {
                        let fm = unsafe { *state.free_mask.get_unchecked(w) };
                        let ua = u_all[w] & fm;
                        let f1 = f1_all[w];
                        if (f1 & !ua) != 0 {
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        f1_cnt += f1.count_ones() as usize;
                        let dm = fm & !ua;
                        drop_mask.push(dm);
                        if dm != 0 {
                            drop_any = true;
                        }
                    }
                    if f1_cnt > *budget {
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    if drop_any || f1_cnt > 0 {
                        state.s1_unit_q.clear();
                        state.s1_sat_q.clear();
                        let mut blocked_cnt = 0usize;
                        if drop_any {
                            for w in 0..nw_top {
                                let mut m = drop_mask[w];
                                let base = w << 6;
                                while m != 0 {
                                    let q = base + (m.trailing_zeros() as usize);
                                    m &= m - 1;
                                    if q < code.n && !state.is_forbidden(q) {
                                        if !state.block_site_and_queue_unit(code, q) {
                                            state.s1_unit_q.clear();
                                            state.s1_sat_q.clear();
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                        blocked_cnt += 1;
                                    }
                                }
                            }
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                        }
                        if f1_cnt > 0 {
                            for w in 0..nw_top {
                                let mut m = f1_all[w];
                                let base = w << 6;
                                while m != 0 {
                                    let v = base + (m.trailing_zeros() as usize);
                                    m &= m - 1;
                                    if v >= code.n {
                                        continue;
                                    }
                                    if state.is_forbidden(v) || *budget == 0 {
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                    state.block_site(code, v);
                                    state.flip_add(code, v, use_coset);
                                    *wt += 1;
                                    *budget -= 1;
                                    if state.bad > 0 {
                                        return PruneDecision::Prune(PruneReason::Coset);
                                    }
                                    // Cond S46-7e: ALWAYS check `sw == 0` exact witness BEFORE `a11` and BEFORE `*budget == 0`!
                                    if state.sw == 0 {
                                        if code.is_nontrivial_fast(
                                            state.selected.words(),
                                            &state.selected_list,
                                        ) && code
                                            .stab_basis
                                            .is_nontrivial_words(state.selected.words())
                                        {
                                            let sup = state.selected.support();
                                            return PruneDecision::Witness(Witness {
                                                weight: sup.len(),
                                                support: sup,
                                            });
                                        } else {
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                    }
                                    if (w6.w9_a11_2g || w6.w11_a2_span)
                                        && code.a11_active
                                        && !a11::on_push_site(code, state, v, w6.w9_a11_chain)
                                    {
                                        return PruneDecision::Prune(PruneReason::Coset);
                                    }
                                    if *budget == 0 {
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                }
                            }
                        }
                        state.s46_restarts = state.s46_restarts.saturating_add(1);
                        state.u_alive_valid = false;
                        state.d4_valid = false;
                        state.used_bitboard_d2 = false;
                        state.s1_need_full_scan = true;
                        state.s18_rearm = true;
                        state.prep_restart = true;
                        if state.s46_restarts < 2 && (f1_cnt > 0 || blocked_cnt >= 8) {
                            state.sb_ran = false;
                        }
                        return PruneDecision::Continue;
                    }
                }

                // Wave 16 (`W16-S46-UNSTARVE`, `Cond W16-S46-2/3`): allow ONE post-dead-literal `S29/S46/S47b` pass!
                if w6.w16_s46_unstarve
                    && dead_blocked_any
                    && cur_b >= 12
                    && (w6.w15_s46 || w6.w15_s47b)
                    && state.s46_restarts == 0
                {
                    state.s46_restarts = 1;
                    state.sb_ran = false;
                }

                // `#497` + `#499` + `Cond W16-S53a-2`: Protect `W9-A1c` `front_q` & MRV using `best_surv`!
                if turbo {
                    let a8_protect = w6.w9_a8_frontier
                        && state.a8_root_active
                        && cur_wt <= 6
                        && !saved_u_alive
                        && state.a8_front_q != u32::MAX
                        && minavail > 2;
                    let use_expgap =
                        w6.w16_s53a_expgap && (!w6.w17_s53a_w8_only || code.max_row == 8);
                    if (!a8_protect && (use_expgap || best_surv <= orig_vdeg))
                        || best_surv < orig_vdeg
                    {
                        *best = best_row;
                    }
                } else {
                    *best = best_row;
                }
                PruneDecision::Continue
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe, clippy::too_many_arguments)]
            pub(super) unsafe fn run<const ALLOW_DW40: bool>(
                code: &CsrCode,
                config: &SolverConfig,
                state: &mut SearchState,
                d4_sc: &mut s12_d4::D4SparseScratch,
                s18_sc: &mut s18_tightker::S18Scratch,
                mut s46_sc: Option<&mut S46ProbeCache>,
                wt: &mut usize,
                budget: &mut usize,
                best: &mut usize,
                minavail: usize,
                isa_level: IsaLevel,
            ) -> PruneDecision {
                let w6 = &config.w6;
                let cur_wt = *wt;
                let cur_b = *budget;
                if state.sb_ran || cur_b < 5 || minavail < 2 || state.unsat_count == 0 {
                    return PruneDecision::Continue;
                }
                let turbo = w6.w12_s23_turbo;
                let run_s23_x1 = w6.w11_s23 || turbo;
                let tier_a = w6.w11_s23_s18
                    && cur_wt <= 3
                    && cur_b >= 14
                    && code.max_row <= 10
                    && code.n_words <= 48;

                let parent_d4_gap: i64 = if state.d4_valid {
                    (4 * (cur_b as i64)) - state.d4_scratch.total
                } else {
                    i64::MAX
                };
                let parent_d2_gap: i64 = if state.used_bitboard_d2 && state.completion_denom == 2 {
                    (2 * (cur_b as i64)) - state.completion_total
                } else {
                    i64::MAX
                };

                // Wave 12 `W11.5-S23-TURBO` (`S23_b10_K4`, `#494`/`#497`/`#499`):
                if turbo {
                    if cur_b < 10 {
                        return PruneDecision::Continue;
                    }
                    if !tier_a {
                        if state.d4_valid {
                            if parent_d4_gap > 15 {
                                return PruneDecision::Continue;
                            }
                        } else if (w6.w14_s23_skip_nod2 && !state.used_bitboard_d2)
                            || (cur_b < 14 && (!state.used_bitboard_d2 || parent_d2_gap > 12))
                        {
                            return PruneDecision::Continue;
                        }
                    }
                }

                let k_cap = if tier_a || (turbo && cur_b <= 11) {
                    4usize
                } else {
                    MAX_CAND_CHECKS_S23
                };

                // Cond S23-4: at most once per DFS node!
                state.sb_ran = true;

                let use_coset = config.use_coset_pruning && code.g > 0;
                let enable_a9 = w6.a9_a1b_hybrid && code.a9_active;
                let pd2p_s23_here = w6.w29_pd2p_s23_at(code, cur_wt, cur_b);
                let w27_s23_par = w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin;
                let s23_s87 = w27_s23_par && code.s87_active && w6.w20_s87_parity;
                let s23_s87_pre = s23_s87 && (w6.w21_clean_cpu || code.s87_ker_len > 1);
                let s23_a9 = w27_s23_par && !code.s87_active && enable_a9;
                let s23_route_changed = w27_s23_par
                    || w6.w26_r1_quotient
                    || w6.w26_r2_s512_s40c
                    || w6.w26_r3b_free_par;
                let saved_exact_wt = state.s12_exact_wt;
                let hom_ker = w6.w11_a1_hom;
                let orig_best = *best;
                let saved_d4_valid = state.d4_valid;
                let saved_u_alive = state.u_alive_valid;
                let saved_s18_runs = state.s18_cut_runs;
                let saved_s18_last_blk_len = state.s18_last_blk_len;
                let saved_s18_rearm = state.s18_rearm;
                let saved_prep_restart = state.prep_restart;
                let mut ran_tier_a = false;

                let mut dead_sites = PushBuf::<u32, MAX_PROBED_CACHE_S23>::new();
                let mut dead_len = 0usize;
                let mut best_row = orig_best;
                let mut found_witness: Option<Witness> = None;
                let mut all_dead_prune = false;

                let nw_top = code.n_words;
                let lp_active = (w6.w15_s46 || w6.w15_s47b)
                    && s46_sc.is_some()
                    && nw_top <= 48
                    && state.s46_restarts < 2
                    && !(state.defer_work_stealing && cur_wt <= a1::MAX_ORBITAL_DEPTH);
                let mut u_all = WordPrefix::<48>::new();
                let mut f1_all = WordPrefix::<48>::new();
                let mut have_conj = false;
                if lp_active {
                    u_all.set_from(&state.free_mask[..nw_top]);
                    f1_all.reset_with(nw_top, |_| 0);
                }
                let mut probed = PushBuf::<(u32, bool, i64), MAX_PROBED_CACHE_S23>::new();
                let mut probed_len = 0usize;

                let orig_vdeg = if turbo {
                    viable_deg_of_check(code, state, orig_best, saved_u_alive)
                } else {
                    usize::MAX
                };
                let mut best_key: (usize, i64, usize) = if turbo {
                    (orig_vdeg, i64::MAX, 0usize)
                } else {
                    (usize::MAX, i64::MAX, usize::MAX)
                };
                let mut best_expgap_key: (u64, usize, usize) = if turbo {
                    (u64::MAX, orig_vdeg, 0usize)
                } else {
                    (u64::MAX, usize::MAX, usize::MAX)
                };
                let mut best_surv: usize = if turbo { orig_vdeg } else { usize::MAX };

                let (parent_d4_ok, parent_n4) =
                    w27_bs_parent_d4_info(w6.w27_p2a_s86_warm, state, nw_top);
                let sf_active = !tier_a
                    && saved_d4_valid
                    && w27_bs_sf_node(code, config, state, cur_wt, cur_b)
                    && w27_bs_prepare_sf(&mut s46_sc, code, state);
                let mut sf_probe_ordinal = 0usize;
                if run_s23_x1 {
                    // 1. Collect up to `K` candidate checks BEFORE any probe mutates `state.ids` (`Cond S23-3/8d`).
                    let mut cand_keys = [u64::MAX; MAX_CAND_CHECKS_S23];
                    let mut cand_rows = [0u32; MAX_CAND_CHECKS_S23];
                    let mut cand_len = 0usize;
                    let start_slot = if turbo && orig_vdeg > 0 && orig_vdeg <= 64 {
                        cand_rows[0] = orig_best as u32;
                        cand_keys[0] = 0;
                        cand_len = 1;
                        1usize
                    } else {
                        0usize
                    };

                    let use_s26 = saved_d4_valid && code.single_word_checks;
                    let deg_lim = if use_s26 {
                        (minavail + 2).min(code.max_row)
                    } else {
                        minavail
                    };
                    let nw = code.n_words;
                    let unsat_cnt = state.unsat_count;

                    for idx in 0..unsat_cnt {
                        let row = unsafe { *state.ids.get_unchecked(idx) as usize };
                        if start_slot == 1 && row == orig_best {
                            continue;
                        }
                        let d = if turbo && saved_u_alive {
                            viable_deg_of_check(code, state, row, true)
                        } else {
                            live_deg_of_check(code, state, row)
                        };
                        if d == 0 {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if d > deg_lim || d > 64 {
                            continue;
                        }
                        let key: u64 = if use_s26 {
                            let mut ov4 = 0u64;
                            let mut ov3 = 0u64;
                            let mut ov2 = 0u64;
                            let mut av = state.avail_word(code, row);
                            if code.has_u16_hr {
                                let hr = code.hr_u16(row);
                                while av != 0 {
                                    let bi = av.trailing_zeros() as usize;
                                    av &= av - 1;
                                    let q = unsafe { *hr.get_unchecked(bi) as usize };
                                    let w = q >> 6;
                                    if w < nw {
                                        let sh = q & 63;
                                        let b2 = (unsafe {
                                            *state.d4_scratch.b2.get_unchecked(w)
                                        } >> sh)
                                            & 1;
                                        let b1 = (unsafe {
                                            *state.d4_scratch.b1.get_unchecked(w)
                                        } >> sh)
                                            & 1;
                                        let b0 = (unsafe {
                                            *state.d4_scratch.b0.get_unchecked(w)
                                        } >> sh)
                                            & 1;
                                        ov4 += b2;
                                        ov3 += b2 | (b1 & b0);
                                        ov2 += b2 | b1;
                                    }
                                }
                            } else {
                                let hr = code.hr(row);
                                while av != 0 {
                                    let bi = av.trailing_zeros() as usize;
                                    av &= av - 1;
                                    let q = unsafe { *hr.get_unchecked(bi) as usize };
                                    let w = q >> 6;
                                    if w < nw {
                                        let sh = q & 63;
                                        let b2 = (unsafe {
                                            *state.d4_scratch.b2.get_unchecked(w)
                                        } >> sh)
                                            & 1;
                                        let b1 = (unsafe {
                                            *state.d4_scratch.b1.get_unchecked(w)
                                        } >> sh)
                                            & 1;
                                        let b0 = (unsafe {
                                            *state.d4_scratch.b0.get_unchecked(w)
                                        } >> sh)
                                            & 1;
                                        ov4 += b2;
                                        ov3 += b2 | (b1 & b0);
                                        ov2 += b2 | b1;
                                    }
                                }
                            }
                            (ov4 << 48)
                                | (ov3 << 40)
                                | (ov2 << 32)
                                | ((d as u64) << 24)
                                | (row as u64)
                        } else {
                            ((d as u64) << 24) | (row as u64)
                        };

                        if cand_len < k_cap {
                            let mut pos = cand_len;
                            while pos > start_slot && key < cand_keys[pos - 1] {
                                cand_keys[pos] = cand_keys[pos - 1];
                                cand_rows[pos] = cand_rows[pos - 1];
                                pos -= 1;
                            }
                            cand_keys[pos] = key;
                            cand_rows[pos] = row as u32;
                            cand_len += 1;
                        } else if key < cand_keys[k_cap - 1] {
                            let mut pos = k_cap - 1;
                            while pos > start_slot && key < cand_keys[pos - 1] {
                                cand_keys[pos] = cand_keys[pos - 1];
                                cand_rows[pos] = cand_rows[pos - 1];
                                pos -= 1;
                            }
                            cand_keys[pos] = key;
                            cand_rows[pos] = row as u32;
                        }
                    }

                    // 2. Deduplicated probe loop across `cand_rows[..cand_len]`.
                    let mut row_stack = PushBuf::<u32, 64>::new();
                    let mut u_chk = WordPrefix::<48>::new();
                    let mut f1_chk = WordPrefix::<48>::new();
                    let mut u_br = WordPrefix::<48>::new();
                    let mut f1_br = WordPrefix::<48>::new();

                    'cand_loop: for ci in 0..cand_len {
                        let r = cand_rows[ci] as usize;
                        row_stack.clear();
                        let mut stack_len = 0usize;
                        let mut check_complete = true;
                        let filter_u_alive = turbo && saved_u_alive && !ran_tier_a;
                        if code.single_word_checks {
                            let mut av = state.avail_word(code, r);
                            if code.has_u16_hr {
                                let hr = code.hr_u16(r);
                                while av != 0 {
                                    let bi = av.trailing_zeros() as usize;
                                    av &= av - 1;
                                    let q = unsafe { *hr.get_unchecked(bi) as usize };
                                    if filter_u_alive
                                        && ((unsafe { *state.u_alive.get_unchecked(q >> 6) }
                                            >> (q & 63))
                                            & 1)
                                            == 0
                                    {
                                        continue;
                                    }
                                    if stack_len < 64 {
                                        row_stack.push(q as u32);
                                        stack_len += 1;
                                    } else {
                                        check_complete = false;
                                    }
                                }
                            } else {
                                let hr = code.hr(r);
                                while av != 0 {
                                    let bi = av.trailing_zeros() as usize;
                                    av &= av - 1;
                                    let q = unsafe { *hr.get_unchecked(bi) as usize };
                                    if filter_u_alive
                                        && ((unsafe { *state.u_alive.get_unchecked(q >> 6) }
                                            >> (q & 63))
                                            & 1)
                                            == 0
                                    {
                                        continue;
                                    }
                                    if stack_len < 64 {
                                        row_stack.push(q as u32);
                                        stack_len += 1;
                                    } else {
                                        check_complete = false;
                                    }
                                }
                            }
                        } else {
                            unsafe {
                                self::run_s23_multi_row(
                                    code,
                                    state,
                                    r,
                                    filter_u_alive,
                                    &mut row_stack,
                                    &mut stack_len,
                                    &mut check_complete,
                                );
                            }
                        }

                        let s23_g4_shift = if w6.w29_pow150_84 {
                            (4 * (cur_b.saturating_sub(1) as i64) - 80).max(0)
                        } else {
                            0
                        };
                        let mut surv = 0usize;
                        let mut sum_gap4 = 0i64;
                        let mut sum_pow150 = 0u64;
                        let mut have_chk_op = false;

                        for si in 0..stack_len {
                            let s_u32 = row_stack[si];
                            let s = s_u32 as usize;
                            if state.is_forbidden(s) {
                                continue;
                            }

                            let hint = unsafe { *state.s14_probe_hint.get_unchecked(s) } as usize;
                            if hint < probed_len {
                                let (_, alive, g4) = probed[hint];
                                if alive {
                                    surv += 1;
                                    sum_gap4 += g4;
                                    let p_step = if w6.w29_pow150_84 {
                                        POW_150_84[(g4 - s23_g4_shift).clamp(0, 84) as usize]
                                    } else {
                                        POW_150[g4.clamp(0, 48) as usize]
                                    };
                                    sum_pow150 = sum_pow150.saturating_add(p_step);
                                    if lp_active {
                                        if let Some(ref sc46) = s46_sc {
                                            fold_live_branch(
                                                &mut u_chk,
                                                &mut f1_chk,
                                                &mut have_chk_op,
                                                &sc46.u_cache[hint][..nw_top],
                                                &sc46.f1_cache[hint][..nw_top],
                                            );
                                        }
                                    }
                                }
                                continue;
                            }

                            // Tentative probe of `s` at `budget - 1` (`Cond S23-1/2/8a/8b`).
                            let p_blk = state.trail_mark();
                            let p_sel = state.select_mark();
                            state.block_site(code, s);
                            state.flip_add(code, s, use_coset);
                            let mut p_wt = cur_wt + 1;
                            let mut p_b = cur_b - 1;

                            let mut alive = true;
                            let mut child_gap4 = (4 * p_b) as i64;
                            let mut probe_d4_g4: Option<i64> = None;
                            let mut probe_ran_tier_a = false;
                            s18_sc.probe_out_u_valid = false;

                            if state.bad > 0 {
                                alive = false;
                            } else if state.sw == 0 {
                                if code.is_nontrivial_fast(
                                    state.selected.words(),
                                    &state.selected_list,
                                ) && code.stab_basis.is_nontrivial_words(state.selected.words())
                                {
                                    let sup = state.selected.support();
                                    found_witness = Some(Witness {
                                        weight: sup.len(),
                                        support: sup,
                                    });
                                } else {
                                    alive = false;
                                }
                            } else if (w6.w9_a11_2g || w6.w11_a2_span)
                                && code.a11_active
                                && !(turbo && code.a11_v2_mode)
                                && !a11::on_push_site(code, state, s, w6.w9_a11_chain)
                            {
                                alive = false;
                            } else {
                                // Incremental `O(deg(s))` `S1a` unit-propagation (`Cond S23-1`).
                                match probe_incremental_s1a(
                                    code,
                                    state,
                                    s,
                                    true,
                                    false,
                                    p_blk,
                                    &mut p_wt,
                                    &mut p_b,
                                    use_coset,
                                ) {
                                    PruneDecision::Continue => {}
                                    PruneDecision::Prune(_) => alive = false,
                                    PruneDecision::Witness(wit) => found_witness = Some(wit),
                                }
                            }

                            let s23_bb = w6.w29_bb_branch && code.w29_fib64.is_some();
                            if alive
                                && found_witness.is_none()
                                && state.sw > 0
                                && (w27_s23_par || s23_bb)
                            {
                                alive = !s23_pre_d2_prunes(
                                    code,
                                    state,
                                    p_wt,
                                    &mut p_b,
                                    w27_s23_par && s23_s87_pre,
                                    w27_s23_par && s23_a9,
                                    s23_bb,
                                );
                                child_gap4 = (4 * p_b) as i64;
                            }
                            if parent_d4_ok
                                && !ran_tier_a
                                && alive
                                && found_witness.is_none()
                                && state.sw > 0
                            {
                                alive = w27_parent_d4_child_step(
                                    code, state, nw_top, parent_n4, p_blk, p_sel, p_wt, p_b, None,
                                );
                            }

                            if alive && found_witness.is_none() && state.sw > 0 {
                                let saved_pd2_mode = state.probe_d2_mode;
                                if pd2p_s23_here {
                                    state.probe_d2_mode = 3;
                                }
                                let pd2_res = p0::probe_dual_prune_inline::<ALLOW_DW40>(
                                    code, config, state, p_b, isa_level,
                                );
                                state.probe_d2_mode = saved_pd2_mode;
                                match pd2_res {
                                    None => alive = false,
                                    Some((d2_gap, _c_minav, ran_d2)) => 's23_d2: {
                                        let before_child_d2 = p_b;
                                        let Some(eff_d2_gap) = s23_child_d2_gap(
                                            code, state, p_wt, &mut p_b, d2_gap, ran_d2, s23_s87,
                                            s23_a9, s23_bb,
                                        ) else {
                                            alive = false;
                                            break 's23_d2;
                                        };
                                        if parent_d4_ok
                                            && !ran_tier_a
                                            && p_b < before_child_d2
                                            && !w27_parent_d4_child_step(
                                                code, state, nw_top, parent_n4, p_blk, p_sel, p_wt,
                                                p_b, None,
                                            )
                                        {
                                            alive = false;
                                            break 's23_d2;
                                        }
                                        child_gap4 = (2 * eff_d2_gap).max(0);

                                        let sf_gap4 = if sf_active && !ran_tier_a {
                                            match w27_bs_assess_sf(
                                                &mut s46_sc,
                                                &mut sf_probe_ordinal,
                                                code,
                                                state,
                                                p_sel,
                                                p_wt,
                                                p_b,
                                                ran_d2,
                                            ) {
                                                None => {
                                                    alive = false;
                                                    break 's23_d2;
                                                }
                                                Some(q) if q > 0 => {
                                                    w27_bs_budget(code.parity.even, p_wt, p_b)
                                                        .map(|rb| (4 * rb as i64 - q).max(0))
                                                }
                                                Some(_) => None,
                                            }
                                        } else {
                                            None
                                        };
                                        let (s42_rounds, s42_gap, s42_s40c) =
                                            s50_probe_tier(w6, p_b);
                                        let s42_snap_gap: i64 =
                                            if s42_rounds > 0 { s42_gap } else { 4 };
                                        let d2_lim: i64 = if s42_gap >= 12 {
                                            6
                                        } else if s42_gap >= 10 {
                                            5
                                        } else if s42_gap >= 8 {
                                            4
                                        } else {
                                            3
                                        };
                                        if ran_d2 && eff_d2_gap <= d2_lim && p_b >= 4 {
                                            match s12_d4::probe_d4_gap_only::<ALLOW_DW40>(
                                                code,
                                                state,
                                                d4_sc,
                                                p_wt,
                                                p_b,
                                                false,
                                                enable_a9,
                                                state.blk_syn,
                                                &code.a9_block_of,
                                                s42_snap_gap,
                                                w6.d4_cpu_flags(),
                                                isa_level,
                                            ) {
                                                None => alive = false,
                                                Some(g4) => {
                                                    child_gap4 = g4;
                                                    probe_d4_g4 = Some(g4);
                                                    // `S23-D4+` + `W12-CPU-5` (`Cond S23-8e`, `Cond W12-CPU-5a`):
                                                    let nw_c = code.n_words;
                                                    if g4 <= 3
                                                        && nw_c <= 48
                                                        && d4_sc.probe_b0.len() >= nw_c
                                                        && s18_tightker::probe_zero_ca_d4_with_scratch(
                                                            code,
                                                            state,
                                                            s18_sc,
                                                            &d4_sc.probe_b0[..nw_c],
                                                            &d4_sc.probe_b1[..nw_c],
                                                            &d4_sc.probe_b2[..nw_c],
                                                            4 - g4,
                                                            hom_ker,
                                                        )
                                                    {
                                                        alive = false;
                                                    }
                                                    if alive
                                                        && s42_rounds > 0
                                                        && p_b >= 12
                                                        && (1..=s42_gap).contains(&g4)
                                                        && nw_c <= 48
                                                        && d4_sc.probe_b0.len() >= nw_c
                                                        && s18_tightker::probe_s30_1r_with_scratch(
                                                            code,
                                                            state,
                                                            s18_sc,
                                                            &d4_sc.probe_b0[..nw_c],
                                                            &d4_sc.probe_b1[..nw_c],
                                                            &d4_sc.probe_b2[..nw_c],
                                                            (4 * (p_b as i64)) - g4,
                                                            p_wt,
                                                            p_b,
                                                            s42_rounds,
                                                            s42_gap,
                                                            s42_s40c,
                                                            enable_a9,
                                                            state.blk_syn,
                                                            &code.a9_block_of,
                                                            hom_ker,
                                                            w6.w26_r1_quotient,
                                                            isa_level,
                                                        )
                                                    {
                                                        alive = false;
                                                    }
                                                }
                                            }
                                        }
                                        if alive {
                                            if let Some(gap) = sf_gap4 {
                                                child_gap4 = child_gap4.min(gap);
                                            }
                                        }

                                        // Tier A (`S23-S18`, shallow `wt <= 3 && budget >= 14`, `Cond S23-8b`):
                                        if alive && tier_a && p_b >= 4 && child_gap4 <= 16 {
                                            unsafe {
                                                self::run_s23_tier_a(
                                                    code,
                                                    w6,
                                                    state,
                                                    s18_sc,
                                                    &mut p_wt,
                                                    &mut p_b,
                                                    use_coset,
                                                    enable_a9,
                                                    hom_ker,
                                                    s23_route_changed,
                                                    ran_d2,
                                                    isa_level,
                                                    &mut ran_tier_a,
                                                    &mut probe_ran_tier_a,
                                                    &mut child_gap4,
                                                    &mut alive,
                                                    &mut found_witness,
                                                );
                                            }
                                        }
                                    }
                                }
                            }

                            // Wave 15 (`Cond S46-1`, `Cond S46-7c`, `#607` #1): capture `(u_br, f1_br)` BEFORE rollback!
                            if lp_active && alive && found_witness.is_none() {
                                capture_probe_u_f1_prefix(
                                    state,
                                    d4_sc,
                                    s18_sc,
                                    nw_top,
                                    p_sel,
                                    probe_d4_g4,
                                    probe_ran_tier_a,
                                    &mut u_br,
                                    &mut f1_br,
                                );
                            }

                            // Unconditional rollback (`Cond S23-2`, `Cond S23-8b`)!
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            state.unselect_to(code, p_sel, use_coset);
                            state.unblock_to(code, p_blk);
                            if s23_route_changed {
                                state.s12_exact_wt = saved_exact_wt;
                            }
                            state.prep_restart = saved_prep_restart;
                            state.s18_cut_runs = saved_s18_runs;
                            state.s18_last_blk_len = saved_s18_last_blk_len;
                            state.s18_rearm = saved_s18_rearm;

                            if found_witness.is_some() {
                                break 'cand_loop;
                            }

                            if probed_len < MAX_PROBED_CACHE_S23 {
                                probed.push((s_u32, alive, child_gap4));
                                unsafe {
                                    *state.s14_probe_hint.get_unchecked_mut(s) = probed_len as u8;
                                }
                                if lp_active && alive {
                                    if let Some(ref mut sc46) = s46_sc {
                                        sc46.u_cache[probed_len][..nw_top]
                                            .copy_from_slice(&u_br[..nw_top]);
                                        sc46.f1_cache[probed_len][..nw_top]
                                            .copy_from_slice(&f1_br[..nw_top]);
                                    }
                                }
                                probed_len += 1;
                            }
                            if alive {
                                surv += 1;
                                sum_gap4 += child_gap4;
                                let p_step = if w6.w29_pow150_84 {
                                    POW_150_84[(child_gap4 - s23_g4_shift).clamp(0, 84) as usize]
                                } else {
                                    POW_150[child_gap4.clamp(0, 48) as usize]
                                };
                                sum_pow150 = sum_pow150.saturating_add(p_step);
                                if lp_active {
                                    fold_live_branch(
                                        &mut u_chk,
                                        &mut f1_chk,
                                        &mut have_chk_op,
                                        &u_br,
                                        &f1_br,
                                    );
                                }
                            } else if dead_len < MAX_PROBED_CACHE_S23 {
                                dead_sites.push(s_u32);
                                dead_len += 1;
                            }
                        }

                        if surv == 0 {
                            all_dead_prune = true;
                            break 'cand_loop;
                        }
                        // Wave 15 (`S46`, `Cond S46-7a`): fold ONLY complete non-truncated checks into `(u_all, f1_all)`!
                        if lp_active && w6.w15_s46 && check_complete && have_chk_op {
                            for w in 0..nw_top {
                                u_all[w] &= u_chk[w];
                                f1_all[w] |= f1_chk[w];
                            }
                            have_conj = true;
                        }
                        let tie_r = if turbo {
                            if r == orig_best {
                                0usize
                            } else {
                                r + 1
                            }
                        } else {
                            r
                        };
                        let use_expgap =
                            w6.w16_s53a_expgap && (!w6.w17_s53a_w8_only || code.max_row == 8);
                        if use_expgap {
                            let ekey = (sum_pow150, surv, tie_r);
                            if ekey < best_expgap_key {
                                best_expgap_key = ekey;
                                best_surv = surv;
                                best_row = r;
                            }
                        } else {
                            let key = (surv, sum_gap4, tie_r);
                            if key < best_key {
                                best_key = key;
                                best_surv = surv;
                                best_row = r;
                            }
                        }
                        // Instant `surv == 1` break + Wave 12 immediate `dead_len > 0` break (`#492`/`#494`)!
                        if surv == 1 || (turbo && dead_len > 0) {
                            break 'cand_loop;
                        }
                    }
                    clear_probe_hints(&mut state.s14_probe_hint[..], probed.as_slice());
                }

                unsafe {
                    self::run_s23_tail::<ALLOW_DW40>(S23Tail {
                        code,
                        config,
                        state,
                        d4_sc,
                        s18_sc,
                        s46_sc,
                        wt,
                        budget,
                        best,
                        minavail,
                        isa_level,
                        cur_wt,
                        cur_b,
                        orig_vdeg,
                        parent_d4_gap,
                        turbo,
                        use_coset,
                        enable_a9,
                        w27_s23_par,
                        s23_s87,
                        s23_s87_pre,
                        s23_a9,
                        s23_route_changed,
                        saved_exact_wt,
                        hom_ker,
                        saved_d4_valid,
                        saved_u_alive,
                        saved_s18_runs,
                        saved_s18_last_blk_len,
                        saved_s18_rearm,
                        saved_prep_restart,
                        ran_tier_a,
                        nw_top,
                        lp_active,
                        parent_d4_ok,
                        parent_n4,
                        sf_active,
                        sf_probe_ordinal,
                        best_row,
                        best_surv,
                        found_witness,
                        all_dead_prune,
                        have_conj,
                        probed: probed.as_slice(),
                        dead_sites: dead_sites.as_slice(),
                        u_all: &mut u_all,
                        f1_all: &mut f1_all,
                    })
                }
            }
        }
    };
}

s23_phase_set!(s23_portable);

#[cfg(target_arch = "x86_64")]
s23_phase_set!(s23_popcnt, "popcnt");

#[cfg(target_arch = "x86_64")]
s23_phase_set!(s23_bmi2, "bmi1,bmi2,popcnt");

#[cfg(target_arch = "x86_64")]
s23_phase_set!(s23_avx2, "avx2,bmi1,bmi2,popcnt");

#[cfg(target_arch = "x86_64")]
s23_phase_set!(s23_avx512, "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt");

/// Wave 11/12/14 `S23` / `S23_b10_K4` / `S29` / `S30` / `S42` with hoisted
/// 5-tier ISA dispatch + zero-TLS `D4SparseScratch` & `S18Scratch` (`Cond W12-CPU-5a`)!
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s23_lookahead(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    best: &mut usize,
    minavail: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    if state.sb_ran || *budget < 5 || minavail < 2 || state.unsat_count == 0 {
        return PruneDecision::Continue;
    }
    if config.w6.w12_s23_turbo && *budget < 10 {
        return PruneDecision::Continue;
    }
    let run_disp = |d4_sc: &mut s12_d4::D4SparseScratch,
                    s18_sc: &mut s18_tightker::S18Scratch,
                    s46_sc: Option<&mut S46ProbeCache>,
                    state: &mut SearchState,
                    wt: &mut usize,
                    budget: &mut usize,
                    best: &mut usize|
     -> PruneDecision {
        #[cfg(target_arch = "x86_64")]
        {
            match isa_level {
                IsaLevel::Avx512Vpopcntdq => unsafe {
                    s23_avx512::run::<true>(
                        code, config, state, d4_sc, s18_sc, s46_sc, wt, budget, best, minavail,
                        isa_level,
                    )
                },
                IsaLevel::Avx2 => unsafe {
                    s23_avx2::run::<true>(
                        code, config, state, d4_sc, s18_sc, s46_sc, wt, budget, best, minavail,
                        isa_level,
                    )
                },
                IsaLevel::PopcntBmi2 => unsafe {
                    s23_bmi2::run::<false>(
                        code, config, state, d4_sc, s18_sc, s46_sc, wt, budget, best, minavail,
                        isa_level,
                    )
                },
                IsaLevel::Popcnt => unsafe {
                    s23_popcnt::run::<false>(
                        code, config, state, d4_sc, s18_sc, s46_sc, wt, budget, best, minavail,
                        isa_level,
                    )
                },
                IsaLevel::Scalar => unsafe {
                    s23_portable::run::<false>(
                        code, config, state, d4_sc, s18_sc, s46_sc, wt, budget, best, minavail,
                        isa_level,
                    )
                },
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            unsafe {
                s23_portable::run::<false>(
                    code, config, state, d4_sc, s18_sc, s46_sc, wt, budget, best, minavail,
                    isa_level,
                )
            }
        }
    };
    s12_d4::with_d4_sparse_scratch(|d4_sc| {
        s18_tightker::with_s18_scratch(|s18_sc| {
            if config.w6.w15_s46 || config.w6.w15_s47b || config.w6.w27_p2c_shortforest {
                with_s46_cache(|s46_sc| {
                    if config.w6.w27_p2c_shortforest {
                        let tier_a = config.w6.w11_s23_s18
                            && *wt <= 3
                            && *budget >= 14
                            && code.max_row <= 10
                            && code.n_words <= 48;
                        if !tier_a {
                            w27_bs_provision_sf(s46_sc, code, config, state, *wt, *budget);
                        }
                    }
                    run_disp(d4_sc, s18_sc, Some(s46_sc), state, wt, budget, best)
                })
            } else {
                run_disp(d4_sc, s18_sc, None, state, wt, budget, best)
            }
        })
    })
}

// ============================================================================
// Wave 11 `W11-B2`: Protocol `S24` (Sibling-Tail Dual Cut)
// Strictly obeys `Cond S24-1..6c` (pure refutation, unconditional rollback)!
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn probe_sibling_tail_inner<const ALLOW_DW40: bool>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    d4_sc: &mut s12_d4::D4SparseScratch,
    s18_sc: &mut s18_tightker::S18Scratch,
    last_blocked_v: usize,
    wt: usize,
    budget: usize,
    opt_start: usize,
    next_opt: usize,
    opt_end: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    let w6 = &config.w6;
    let use_coset = config.use_coset_pruning && code.g > 0;
    let enable_a9 = w6.a9_a1b_hybrid && code.a9_active;

    // Cond S24-6b/c: save parent state, run pure refutation ONLY, unconditionally rollback!
    let t_blk = state.trail_mark();
    let t_sel = state.select_mark();
    let saved_a8_m = state.a8_prev_m_off;
    let saved_a8_s = state.a8_prev_sel_len;
    let saved_prep_restart = state.prep_restart;
    let saved_s18_runs = state.s18_cut_runs;
    let saved_s18_last_blk_len = state.s18_last_blk_len;
    let saved_s18_rearm = state.s18_rearm;
    let s24_ext = w6.w29_s24_modern || w6.w29_s24_paced || w6.w29_s24_trimmed;
    let w27_s24_par = w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin;
    let w27_s24_even = w6.w27_p1_tjoin
        || w6.w26_r1_quotient
        || w6.w26_r2_s512_s40c
        || w6.w26_r3b_free_par;
    let w27_s24_any = w27_s24_par
        || w27_s24_even
        || (w6.w27_p1_wide && code.n_words > 48)
        || s24_ext;
    let saved_tightness = w27_s24_any.then(|| (state.s12_exact_wt, state.d4_rc0_tight));

    let mut p_wt = wt;
    let mut p_b = budget;

    // Seed incremental `S1a` from the newly blocked sibling `last_blocked_v` (`Cond S24-2`).
    let mut decision = 'tail: {
        // `#813`: clear any stale child `u_alive_valid` on entry (rollback also clears at exit).
        state.u_alive_valid = false;
        state.s1_sat_q.clear();
        state.s1_unit_q.clear();
        if code.single_word_checks {
            for &packed in code.vc_packed(last_blocked_v) {
                let row = (packed >> 6) as usize;
                let m = state.avail_word(code, row);
                if m == 0 {
                    if state.unsatisfied(row) {
                        break 'tail PruneDecision::Prune(PruneReason::Custom);
                    }
                } else if (m & (m - 1)) == 0 {
                    state.s1_unit_q.push(row as u32);
                }
            }
        } else {
            for &row_u32 in code.vc(last_blocked_v) {
                let row = row_u32 as usize;
                let (d, _) = probe_check_deg_and_first(code, state, row);
                if d == 0 {
                    if state.unsatisfied(row) {
                        break 'tail PruneDecision::Prune(PruneReason::Custom);
                    }
                } else if d == 1 {
                    state.s1_unit_q.push(row_u32);
                }
            }
        }

        // Drain `s1_unit_q` via incremental `S1a` (checking `sw == 0` witness on every push!).
        if !state.s1_unit_q.is_empty() {
            match probe_incremental_s1a(
                code,
                state,
                last_blocked_v,
                false,
                true,
                t_blk,
                &mut p_wt,
                &mut p_b,
                use_coset,
            ) {
                PruneDecision::Continue => {}
                other => break 'tail other,
            }
        }

        if state.sw == 0 {
            if code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                && code.stab_basis.is_nontrivial_words(state.selected.words())
            {
                let sup = state.selected.support();
                break 'tail PruneDecision::Witness(Witness {
                    weight: sup.len(),
                    support: sup,
                });
            } else {
                break 'tail PruneDecision::Prune(PruneReason::Custom);
            }
        }

        let use_s87 = w27_s24_par
            && w6.w20_s87_parity
            && code.s87_active
            && (w6.w21_clean_cpu || code.s87_ker_len > 1);
        let use_a9 = w27_s24_par && !code.s87_active && enable_a9;
        let round_nonempty = |cap: &mut usize, exact: &mut bool| -> bool {
            let Some(eb) = crate::protocols::w27_tjoin::rank2_budget(code.parity.even, p_wt, *cap)
            else {
                return false;
            };
            if eb < *cap {
                *cap = eb;
                *exact = false;
            }
            eb != 0
        };
        if w27_s24_even && !round_nonempty(&mut p_b, &mut state.s12_exact_wt) {
            break 'tail PruneDecision::Prune(PruneReason::Even);
        }
        let before_pre = p_b;
        if use_s87 || use_a9 {
            state.s12_exact_wt = false;
        }
        if s23_pre_d2_prunes(code, state, p_wt, &mut p_b, use_s87, use_a9, false) {
            break 'tail PruneDecision::Prune(PruneReason::Fractional);
        }
        if p_b < before_pre {
            state.s12_exact_wt = false;
            if w27_s24_even && !round_nonempty(&mut p_b, &mut state.s12_exact_wt) {
                break 'tail PruneDecision::Prune(PruneReason::Even);
            }
            if p_b == 0 {
                break 'tail PruneDecision::Prune(PruneReason::Fractional);
            }
        }

        // Cond S24-6b: `probe_dual_prune_inline` freshly re-buckets `state.ids`/`head`/`minavail`!
        let saved_pd2_mode = state.probe_d2_mode;
        if w6.w29_s24_paced || w6.w29_s24_trimmed {
            state.probe_d2_mode = 2;
        }
        let pd2_s24 =
            p0::probe_dual_prune_inline::<ALLOW_DW40>(code, config, state, p_b, isa_level);
        state.probe_d2_mode = saved_pd2_mode;
        let Some((d2_gap, _minav, ran_d2)) = pd2_s24 else {
            break 'tail PruneDecision::Prune(PruneReason::Fractional);
        };
        let before_post = p_b;
        let Some(mut d2_gap) = s23_child_d2_gap(
            code, state, p_wt, &mut p_b, d2_gap, ran_d2, use_s87, use_a9, false,
        ) else {
            break 'tail PruneDecision::Prune(PruneReason::Fractional);
        };
        if w27_s24_even && p_b < before_post {
            if !round_nonempty(&mut p_b, &mut state.s12_exact_wt) {
                break 'tail PruneDecision::Prune(PruneReason::Even);
            }
            if ran_d2 {
                let new_g2 = 2 * (p_b as i64) - state.completion_total;
                if new_g2 < 0 {
                    break 'tail PruneDecision::Prune(PruneReason::Fractional);
                }
                d2_gap = d2_gap.min(new_g2);
            }
        }

        let blocked_siblings = next_opt.saturating_sub(opt_start);
        let s24_modern_ok = s24_ext && wt >= state.wdeg_min_depth as usize;
        let modern_s24 = s24_modern_ok && blocked_siblings >= 3 && p_b >= 12;
        let mut ran_d4 = false;
        let mut ran_s18 = false;
        let mut d4_gap = (2 * d2_gap).max(0);
        let d4_trigger_gap = if modern_s24 { 7 } else { 3 };
        let d4_snap_gap = if modern_s24 { 18 } else { 4 };
        if ran_d2 && d2_gap <= d4_trigger_gap && p_b >= 4 {
            match s12_d4::probe_d4_gap_only::<ALLOW_DW40>(
                code,
                state,
                d4_sc,
                p_wt,
                p_b,
                false,
                enable_a9,
                state.blk_syn,
                &code.a9_block_of,
                d4_snap_gap,
                w6.d4_cpu_flags(),
                isa_level,
            ) {
                None => break 'tail PruneDecision::Prune(PruneReason::Fractional),
                Some(g4) => {
                    ran_d4 = true;
                    d4_gap = g4;
                    let nw_c = code.n_words;
                    if g4 <= 3
                        && nw_c <= 48
                        && d4_sc.probe_b0.len() >= nw_c
                        && s18_tightker::probe_zero_ca_d4_with_scratch(
                            code,
                            state,
                            s18_sc,
                            &d4_sc.probe_b0[..nw_c],
                            &d4_sc.probe_b1[..nw_c],
                            &d4_sc.probe_b2[..nw_c],
                            4 - g4,
                            w6.w11_a1_hom,
                        )
                    {
                        break 'tail PruneDecision::Prune(PruneReason::Fractional);
                    }
                }
            }
        }

        // Cond S24-5 / Cond S24-6c: Pure-refutation `S18-Cut` (`p_b >= 10 && d4_gap <= 12`, or
        // `<= 14` under opt-in `+s24m` when `blocked_siblings >= 3 && p_b >= 12`, `#853` fix:
        // keep `w13_s18_512: false`, `s18_max_rounds = 4`, and pass `w25_pace_v2` so `S18-512`
        // never burns `35.8 us/N` on wide-gap sibling tails!).
        let s18_max_gap = if modern_s24 { 14 } else { 12 };
        let s18_max_rounds = 4usize;
        if p_b >= 10
            && d4_gap <= s18_max_gap
            && code.max_row <= 10
            && (code.n_words <= 48 || (w6.w27_p1_wide && code.n_words <= 88))
            && (w6.w9_s18_cut || w6.w9_s18_lite)
        {
            ran_s18 = true;
            // `#812` §3.1: warm-start `+s24m` `S18` directly from freshly computed `D4` packing
            // (`d4_snap_gap == 18`, rolled back unconditionally at `state.d4_valid = false` on exit).
            if modern_s24
                && ran_d4
                && d4_gap <= d4_snap_gap
                && code.n_words <= 48
                && d4_sc.probe_b0.len() >= code.n_words
            {
                let nw_c = code.n_words;
                state.d4_scratch.ensure_words(nw_c);
                state.d4_scratch.b0[..nw_c].copy_from_slice(&d4_sc.probe_b0[..nw_c]);
                state.d4_scratch.b1[..nw_c].copy_from_slice(&d4_sc.probe_b1[..nw_c]);
                state.d4_scratch.b2[..nw_c].copy_from_slice(&d4_sc.probe_b2[..nw_c]);
                state.d4_scratch.total = 4 * (p_b as i64) - d4_gap;
                state.d4_valid = true;
            } else {
                state.d4_valid = false;
            }
            state.u_alive_valid = false;
            state.used_bitboard_d2 = ran_d2;
            state.completion_denom = 2;
            let s20_pure = s18_tightker::S20Config {
                use_coset,
                hom_ker: w6.w11_a1_hom,
                w13_hcut0: modern_s24 && w6.w13_a1_hcut0,
                w13_s18_512: false,
                w14_s40c: modern_s24 && w6.w14_s40c,
                w19_cpu_opt: modern_s24 && w6.w19_cpu_opt,
                w19_r2_handoff: false,
                // `#807/#809` zero-drift CPU fast-paths (`100.000%` bit-exact across all presets).
                w20_cpu_opt: w6.w20_cpu_opt,
                w20_s81_wf: modern_s24 && w6.w20_s81_wf,
                w20_a3_parrow: modern_s24 && w6.w20_a3_parrow,
                w21_clean_cpu: modern_s24 && w6.w21_clean_cpu,
                w21_s81_r8: modern_s24 && w6.w21_s81_r8,
                w22b_cpu: w6.w22b_cpu,
                w23_cpu: w6.w23_cpu,
                w25_cpu: w6.w25_cpu,
                w25_pace_v2: modern_s24 && w6.w25_pace_v2,
                w25b_s18_ceil: modern_s24 && w6.w25b_s18_ceil,
                w26_r1_quotient: w6.w26_r1_quotient,
                w26_r2_s512_s40c: w6.w26_r2_s512_s40c,
                w26_r3b_free_par: w6.w26_r3b_free_par,
                w27_p1_tjoin: false,
                w27_p1_wide: w6.w27_p1_wide,
                w27_p3d_midceil: modern_s24 && w6.w27_p3d_midceil,
                ..s18_tightker::S20Config::default()
            };
            match s18_tightker::run_s18_cut_with_scratch(
                code,
                state,
                s18_sc,
                &mut p_wt,
                &mut p_b,
                s18_max_rounds,
                s18_max_gap,
                enable_a9,
                state.blk_syn,
                &code.a9_block_of,
                s20_pure,
                isa_level,
            ) {
                PruneDecision::Continue => {}
                other => break 'tail other,
            }
        }

        // `#809` Replacement B1 (`S24-RC0` Sibling Harvesting, strictly BEFORE rollback):
        // Harvest pure-deduction forced/forbidden sites, `S18` `u_alive`, `D4` `probe_b0/1/2`,
        // and `D2` `load_ge1/2` onto remaining parent options (`W_0 == 0` identically!).
        if s24_modern_ok {
            let end = opt_end.min(state.option_arena.len());
            if next_opt < end {
                let mut any_live = false;
                let mut forced_tail_from = end;
                let d4_rc_ok = ran_d4
                    && d4_gap <= 3
                    && code.n_words <= 48
                    && d4_sc.probe_b0.len() >= code.n_words;
                for k in next_opt..end {
                    let q = state.option_arena[k].site as usize;
                    if k >= forced_tail_from {
                        state.option_arena[k].impossible = true;
                        continue;
                    }
                    if state.selected.get(q) {
                        // Pure deduction (`S1a`) proved `x_q == 1` in ALL completions of `P'`;
                        // every later sibling `m > k` blocks `q = 0`, hence is impossible.
                        forced_tail_from = k + 1;
                        if !state.option_arena[k].impossible {
                            any_live = true;
                        }
                        continue;
                    }
                    if state.option_arena[k].impossible {
                        continue;
                    }
                    let mut kill = state.is_forbidden(q);
                    if !kill && ran_s18 && state.u_alive_valid && (q >> 6) < state.u_alive.len() {
                        kill = ((state.u_alive[q >> 6] >> (q & 63)) & 1) == 0;
                    }
                    if !kill && d4_rc_ok {
                        let w = q >> 6;
                        let sh = q & 63;
                        let ld4 = (((d4_sc.probe_b2[w] >> sh) & 1) << 2)
                            | (((d4_sc.probe_b1[w] >> sh) & 1) << 1)
                            | ((d4_sc.probe_b0[w] >> sh) & 1);
                        kill = (ld4 as i64) < (4 - d4_gap);
                    }
                    if !kill
                        && !ran_s18
                        && ran_d2
                        && p_b >= 1
                        && (q >> 6) < state.load_ge1.len()
                    {
                        let w = q >> 6;
                        let sh = q & 63;
                        let ld2 = (((state.load_ge1[w] >> sh) & 1)
                            + ((state.load_ge2[w] >> sh) & 1)) as i64;
                        kill = state.completion_total - ld2 > 2 * ((p_b - 1) as i64);
                    }
                    if kill {
                        state.option_arena[k].impossible = true;
                    } else {
                        any_live = true;
                    }
                }
                if !any_live {
                    break 'tail PruneDecision::Prune(PruneReason::Fractional);
                }
            }
        }

        PruneDecision::Continue
    };

    // Cond S24-6b/c: UNCONDITIONAL rollback & restore!
    state.s1_unit_q.clear();
    state.s1_sat_q.clear();
    state.unselect_to(code, t_sel, use_coset);
    state.unblock_to(code, t_blk);
    state.a8_prev_m_off = saved_a8_m;
    state.a8_prev_sel_len = saved_a8_s;
    state.d4_valid = false;
    state.u_alive_valid = false;
    state.prep_restart = saved_prep_restart;
    state.s18_cut_runs = saved_s18_runs;
    state.s18_last_blk_len = saved_s18_last_blk_len;
    state.s18_rearm = saved_s18_rearm;
    if let Some((saved_exact_wt, saved_rc0_tight)) = saved_tightness {
        state.s12_exact_wt = saved_exact_wt;
        state.d4_rc0_tight = saved_rc0_tight;
    }
    state.used_bitboard_d2 = false;
    state.s1_need_full_scan = true;

    // Ensure any unexpected non-witness mutation doesn't leak.
    if matches!(decision, PruneDecision::Witness(_)) {
        return decision;
    }
    if matches!(decision, PruneDecision::Prune(_)) {
        return decision;
    }
    decision = PruneDecision::Continue;
    decision
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn probe_sibling_tail_avx512(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    d4_sc: &mut s12_d4::D4SparseScratch,
    s18_sc: &mut s18_tightker::S18Scratch,
    last_blocked_v: usize,
    wt: usize,
    budget: usize,
    opt_start: usize,
    next_opt: usize,
    opt_end: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    probe_sibling_tail_inner::<true>(
        code,
        config,
        state,
        d4_sc,
        s18_sc,
        last_blocked_v,
        wt,
        budget,
        opt_start,
        next_opt,
        opt_end,
        isa_level,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn probe_sibling_tail_avx2(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    d4_sc: &mut s12_d4::D4SparseScratch,
    s18_sc: &mut s18_tightker::S18Scratch,
    last_blocked_v: usize,
    wt: usize,
    budget: usize,
    opt_start: usize,
    next_opt: usize,
    opt_end: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    probe_sibling_tail_inner::<true>(
        code,
        config,
        state,
        d4_sc,
        s18_sc,
        last_blocked_v,
        wt,
        budget,
        opt_start,
        next_opt,
        opt_end,
        isa_level,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn probe_sibling_tail_bmi2(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    d4_sc: &mut s12_d4::D4SparseScratch,
    s18_sc: &mut s18_tightker::S18Scratch,
    last_blocked_v: usize,
    wt: usize,
    budget: usize,
    opt_start: usize,
    next_opt: usize,
    opt_end: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    probe_sibling_tail_inner::<false>(
        code,
        config,
        state,
        d4_sc,
        s18_sc,
        last_blocked_v,
        wt,
        budget,
        opt_start,
        next_opt,
        opt_end,
        isa_level,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn probe_sibling_tail_popcnt(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    d4_sc: &mut s12_d4::D4SparseScratch,
    s18_sc: &mut s18_tightker::S18Scratch,
    last_blocked_v: usize,
    wt: usize,
    budget: usize,
    opt_start: usize,
    next_opt: usize,
    opt_end: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    probe_sibling_tail_inner::<false>(
        code,
        config,
        state,
        d4_sc,
        s18_sc,
        last_blocked_v,
        wt,
        budget,
        opt_start,
        next_opt,
        opt_end,
        isa_level,
    )
}

/// Outlined `W11-B2` (`S24`) Sibling-Tail Dual Cut entry point (`p0.rs:4392`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn probe_sibling_tail(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    last_blocked_v: usize,
    wt: usize,
    budget: usize,
    opt_start: usize,
    next_opt: usize,
    opt_end: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    s12_d4::with_d4_sparse_scratch(|d4_sc| {
        s18_tightker::with_s18_scratch(|s18_sc| {
            #[cfg(target_arch = "x86_64")]
            {
                match isa_level {
                    IsaLevel::Avx512Vpopcntdq => unsafe {
                        probe_sibling_tail_avx512(
                            code,
                            config,
                            state,
                            d4_sc,
                            s18_sc,
                            last_blocked_v,
                            wt,
                            budget,
                            opt_start,
                            next_opt,
                            opt_end,
                            isa_level,
                        )
                    },
                    IsaLevel::Avx2 => unsafe {
                        probe_sibling_tail_avx2(
                            code,
                            config,
                            state,
                            d4_sc,
                            s18_sc,
                            last_blocked_v,
                            wt,
                            budget,
                            opt_start,
                            next_opt,
                            opt_end,
                            isa_level,
                        )
                    },
                    IsaLevel::PopcntBmi2 => unsafe {
                        probe_sibling_tail_bmi2(
                            code,
                            config,
                            state,
                            d4_sc,
                            s18_sc,
                            last_blocked_v,
                            wt,
                            budget,
                            opt_start,
                            next_opt,
                            opt_end,
                            isa_level,
                        )
                    },
                    IsaLevel::Popcnt => unsafe {
                        probe_sibling_tail_popcnt(
                            code,
                            config,
                            state,
                            d4_sc,
                            s18_sc,
                            last_blocked_v,
                            wt,
                            budget,
                            opt_start,
                            next_opt,
                            opt_end,
                            isa_level,
                        )
                    },
                    IsaLevel::Scalar => probe_sibling_tail_inner::<false>(
                        code,
                        config,
                        state,
                        d4_sc,
                        s18_sc,
                        last_blocked_v,
                        wt,
                        budget,
                        opt_start,
                        next_opt,
                        opt_end,
                        isa_level,
                    ),
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                probe_sibling_tail_inner::<false>(
                    code,
                    config,
                    state,
                    d4_sc,
                    s18_sc,
                    last_blocked_v,
                    wt,
                    budget,
                    opt_start,
                    next_opt,
                    opt_end,
                    isa_level,
                )
            }
        })
    })
}

// ============================================================================
// Legacy Wave 6–10 `S14-LA` (preserved 100% bit-exact for `p_best_w8`/`w9`/`w10`!)
// ============================================================================

/// Outlined Top-4 Deduplicated Dual-Lookahead Check Selection + Failed-Literal Probing (`W6-D`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s14_lookahead(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    best: &mut usize,
    minavail: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    let w6 = &config.w6;
    if !w6.s14_probe
        || code.max_row < w6.s14_min_row_w
        || wt > w6.s14_max_wt
        || budget < w6.s14_min_budget
        || minavail < w6.s14_min_deg
        || state.unsat_count == 0
    {
        return PruneDecision::Continue;
    }

    let mut cand_rows = [0u32; MAX_CAND_CHECKS_S14];
    let mut cand_degs = [usize::MAX; MAX_CAND_CHECKS_S14];
    let mut cand_len = 0usize;

    let init_best = *best;
    if init_best < code.m {
        cand_rows[0] = init_best as u32;
        cand_degs[0] = live_deg_of_check(code, state, init_best);
        cand_len = 1;
    }

    let unsat_cnt = state.unsat_count;
    for idx in 0..unsat_cnt {
        let row = unsafe { *state.ids.get_unchecked(idx) as usize };
        if row == init_best {
            continue;
        }
        let d = live_deg_of_check(code, state, row);
        if d == 0 {
            return PruneDecision::Prune(PruneReason::Custom);
        }
        if cand_len < MAX_CAND_CHECKS_S14 {
            let mut pos = cand_len;
            while pos > 0 && d < cand_degs[pos - 1] {
                cand_degs[pos] = cand_degs[pos - 1];
                cand_rows[pos] = cand_rows[pos - 1];
                pos -= 1;
            }
            cand_degs[pos] = d;
            cand_rows[pos] = row as u32;
            cand_len += 1;
        } else if d < cand_degs[MAX_CAND_CHECKS_S14 - 1] {
            let mut pos = MAX_CAND_CHECKS_S14 - 1;
            while pos > 0 && d < cand_degs[pos - 1] {
                cand_degs[pos] = cand_degs[pos - 1];
                cand_rows[pos] = cand_rows[pos - 1];
                pos -= 1;
            }
            cand_degs[pos] = d;
            cand_rows[pos] = row as u32;
        }
    }

    if cand_len == 0 {
        return PruneDecision::Continue;
    }

    let mut probed: [(u32, bool); MAX_PROBED_CACHE_S14] = [(0, false); MAX_PROBED_CACHE_S14];
    let mut probed_len = 0usize;
    let mut row_stack = [0u32; 64];
    let mut row_overflow: Vec<u32> = Vec::new();

    let mut best_row = cand_rows[0] as usize;
    let mut best_surv = usize::MAX;
    let use_coset = config.use_coset_pruning;

    for ci in 0..cand_len {
        let r = cand_rows[ci] as usize;
        let mut stack_len = 0usize;
        row_overflow.clear();
        if code.single_word_checks {
            let mut av = state.avail_word(code, r);
            if code.has_u16_hr {
                let hr = code.hr_u16(r);
                while av != 0 {
                    let b = av.trailing_zeros() as usize;
                    av &= av - 1;
                    let s_u32 = unsafe { *hr.get_unchecked(b) as u32 };
                    if stack_len < 64 {
                        row_stack[stack_len] = s_u32;
                        stack_len += 1;
                    } else {
                        row_overflow.push(s_u32);
                    }
                }
            } else {
                let hr = code.hr(r);
                while av != 0 {
                    let b = av.trailing_zeros() as usize;
                    av &= av - 1;
                    let s_u32 = unsafe { *hr.get_unchecked(b) };
                    if stack_len < 64 {
                        row_stack[stack_len] = s_u32;
                        stack_len += 1;
                    } else {
                        row_overflow.push(s_u32);
                    }
                }
            }
        } else {
            for &s_u32 in code.hr(r) {
                if !state.is_forbidden(s_u32 as usize) {
                    if stack_len < 64 {
                        row_stack[stack_len] = s_u32;
                        stack_len += 1;
                    } else {
                        row_overflow.push(s_u32);
                    }
                }
            }
        }

        let mut surv = 0usize;
        let total_sites = stack_len + row_overflow.len();

        for si in 0..total_sites {
            let s_u32 = if si < stack_len {
                row_stack[si]
            } else {
                row_overflow[si - stack_len]
            };
            let s = s_u32 as usize;
            if state.is_forbidden(s) {
                continue;
            }

            let mut cached: Option<bool> = None;
            for pi in 0..probed_len {
                if probed[pi].0 == s_u32 {
                    cached = Some(probed[pi].1);
                    break;
                }
            }
            if let Some(alive) = cached {
                if alive {
                    surv += 1;
                }
                continue;
            }

            let p_blk = state.trail_mark();
            let p_sel = state.select_mark();
            state.block_site(code, s);
            state.flip_add(code, s, use_coset);

            let mut found_wit: Option<Witness> = None;
            let probe_res: Option<(i64, usize)> = if state.bad > 0 {
                None
            } else if state.sw == 0 {
                if code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                    && code.stab_basis.is_nontrivial_words(state.selected.words())
                {
                    let sup = state.selected.support();
                    found_wit = Some(Witness {
                        weight: sup.len(),
                        support: sup,
                    });
                    Some((0, 0))
                } else {
                    None
                }
            } else {
                p0::probe_dual_prune(code, config, state, budget - 1, isa_level)
            };

            state.unselect_to(code, p_sel, use_coset);
            state.unblock_to(code, p_blk);

            if let Some(wit) = found_wit {
                state.u_alive_valid = false;
                state.s1_need_full_scan = true;
                return PruneDecision::Witness(wit);
            }

            if probe_res.is_some() {
                if probed_len < MAX_PROBED_CACHE_S14 {
                    probed[probed_len] = (s_u32, true);
                    probed_len += 1;
                }
                surv += 1;
            } else {
                if probed_len < MAX_PROBED_CACHE_S14 {
                    probed[probed_len] = (s_u32, false);
                    probed_len += 1;
                }
                state.block_site(code, s);
            }
        }

        if surv == 0 {
            state.u_alive_valid = false;
            state.s1_need_full_scan = true;
            return PruneDecision::Prune(PruneReason::Custom);
        }
        if ci == 0 {
            best_surv = surv;
            best_row = r;
            if surv == 1 || (surv == cand_degs[0] && wt <= 4) {
                break;
            }
        } else if surv < best_surv {
            best_surv = surv;
            best_row = r;
            if surv == 1 {
                break;
            }
        }
    }

    state.u_alive_valid = false;
    state.s1_need_full_scan = true;
    *best = best_row;
    PruneDecision::Continue
}


// ============================================================================
// Wave 17.1 `W17.1-S70` (`#707` + `#710` `Cond S70-1..3`) +
// Wave 18 `S76` (`M3_D2Conj`: `S70_AllGap(b >= 10)` + `S76a` `D2/S1a` `F0/F1` Conjunction,
// `#739` + `#740` `Cond S76-1..2`):
// Ultra-Cheap D2-Only `ExpGap` Lookahead (`probe_dual_prune` ONLY, ZERO S18/D4/S20!)
// ============================================================================

/// Addendum 18g Priority (b) (`+usb`) + Astra Max `#107 v2`: exact integer `u128` continuous Q20
/// extension of `POW_150_84` (`0` FP ops, 100% bit-exact across all 5 ISA tiers, unsaturated up to `g = 84`).
#[inline(always)]
fn pow150_q20(gap2_q20: i64) -> u64 {
    const Q_CERT: i64 = crate::protocols::w29_pp1_simplex::Q_CERT;
    let g = gap2_q20.max(0);
    let whole = (g >> 20) as usize;
    if whole >= 84 {
        return POW_150_84[84];
    }
    let frac = (g & (Q_CERT - 1)) as u128;
    let lo = POW_150_84[whole] as u128;
    let hi = POW_150_84[whole + 1] as u128;
    (lo + (((hi - lo) * frac) >> 20)) as u64
}

const MAX_CAND_S76: usize = 12;

type S76Key = (
    u16,
    u16,
    u16,
    u16,
    std::cmp::Reverse<i64>,
    std::cmp::Reverse<i64>,
    u32,
);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn s70_cached_hit(
    site: u32,
    hint: usize,
    probed: &[(u32, bool, i64)],
    q20: Option<&[i64]>,
    mono: Option<&[u64; 49]>,
    cliff: Option<i64>,
    pow84: bool,
    track_hints: bool,
    conj_active: bool,
    nw_top: usize,
    s46_sc: Option<&S46ProbeCache>,
    surv: &mut usize,
    sum: &mut u64,
    sites: &mut [u32; 10],
    gaps: &mut [i32; 10],
    live_mask: &mut u16,
    hint_len: &mut u8,
    u_chk: &mut WordPrefix<88>,
    f1_chk: &mut WordPrefix<88>,
    have_chk_op: &mut bool,
    complete: &mut bool,
) -> Option<Option<i64>> {
    let &(cached_site, alive, g2) = probed.get(hint)?;
    if q20.is_some() && cached_site != site {
        return None;
    }
    if !alive {
        return Some(None);
    }

    *surv += 1;
    let (pot, hint_gap) = if let Some(words) = q20 {
        let g = words[hint];
        (pow150_q20(g), g)
    } else {
        let pot = if let Some(table) = mono {
            table[g2.clamp(0, 48) as usize]
        } else if let Some(c) = cliff {
            w24b_psi(g2, c)
        } else if pow84 {
            POW_150_84[g2.clamp(0, 84) as usize]
        } else {
            POW_150[g2.clamp(0, 48) as usize]
        };
        (pot, g2)
    };
    *sum = sum.saturating_add(pot);

    let i = usize::from(*hint_len);
    if track_hints && i < 10 {
        sites[i] = site;
        gaps[i] = hint_gap.clamp(0, i64::from(i32::MAX)) as i32;
        *live_mask |= 1u16 << i;
        *hint_len += 1;
    }

    if conj_active {
        let folded = s46_sc.is_some_and(|sc| {
            sc.fold_cached_prefix(hint, nw_top, u_chk, f1_chk, have_chk_op)
        });
        if !folded {
            *complete = false;
        }
    }
    Some(Some(g2))
}

struct S70Tail<'s> {
    code: &'s CsrCode,
    config: &'s SolverConfig,
    state: &'s mut SearchState,
    wt: &'s mut usize,
    budget: &'s mut usize,
    best: &'s mut usize,
    s46_sc: Option<&'s mut S46ProbeCache>,
    s18_sc: Option<&'s mut s18_tightker::S18Scratch>,
    isa_level: IsaLevel,

    cur_wt: usize,
    cur_b: usize,
    minavail: usize,
    orig_best: usize,
    orig_vdeg: usize,
    saved_u_alive: bool,
    nw_top: usize,
    use_coset: bool,
    fast_s76: bool,
    conj_active: bool,
    r2_active: bool,
    enable_a9_s80: bool,
    fast_probe_w19: bool,

    s86_enabled: bool,
    s86_w27_warm: bool,
    s86_rounds: usize,
    s86_top_rows: [usize; 2],
    s86_top_len: usize,
    wdeg_active: bool,
    b_ready: bool,

    best_row: usize,
    best_surv: usize,
    best_hints: crate::state::S76OrderHints,
    hit_surv1: bool,
    all_dead_prune: bool,
    found_witness: Option<Witness>,
    have_conj: bool,
    s86_have_conj: bool,
    probed: &'s [(u32, bool, i64)],
    dead_sites: &'s mut PushBuf<u32, MAX_PROBED_CACHE_S23>,
    dead_len: usize,
    u_all: &'s mut WordPrefix<88>,
    f1_all: &'s mut WordPrefix<88>,
}

const S70_DELTA_CAP: usize = 256;

trait S70HintStore {
    fn s70_hint_bytes(&mut self) -> &mut [u8];
}

impl S70HintStore for SearchState {
    #[inline(always)]
    fn s70_hint_bytes(&mut self) -> &mut [u8] {
        self.s14_probe_hint.as_mut_slice()
    }
}

struct S70DeltaMemo<'a, S: S70HintStore = SearchState> {
    state: &'a mut S,
    dirty: PushBuf<u16, S70_DELTA_CAP>,
    enabled: bool,
}

impl<'a, S: S70HintStore> S70DeltaMemo<'a, S> {
    #[inline(always)]
    fn new(state: &'a mut S, use_s92: bool, n: usize) -> Self {
        let len_ok = state.s70_hint_bytes().len() >= n;
        Self {
            state,
            dirty: PushBuf::new(),
            enabled: use_s92 && n <= usize::from(u16::MAX) && len_ok,
        }
    }

    #[inline(always)]
    fn delta(
        &mut self,
        q: usize,
        on_miss: impl FnOnce(&S) -> (usize, i64),
    ) -> i64 {
        if !self.enabled {
            return on_miss(&*self.state).1;
        }

        let byte = self.state.s70_hint_bytes()[q];
        if byte != u8::MAX {
            return i64::from(byte) - 64;
        }

        let (degree, delta) = on_miss(&*self.state);
        if degree <= 62 && self.dirty.len() < S70_DELTA_CAP {
            debug_assert!((-63..=63).contains(&delta));
            self.dirty.push(q as u16);
            self.state.s70_hint_bytes()[q] = (delta + 64) as u8;
        }
        delta
    }
}

impl<S: S70HintStore> Drop for S70DeltaMemo<'_, S> {
    #[inline]
    fn drop(&mut self) {
        let hints = self.state.s70_hint_bytes();
        for &q in self.dirty.as_slice() {
            hints[usize::from(q)] = u8::MAX;
        }
    }
}

#[inline(always)]
fn s70_count_delta(degree: usize, unsatisfied: impl Iterator<Item = bool>) -> i64 {
    let mut u = 0i64;
    for bit in unsatisfied {
        u += bit as i64;
    }
    degree as i64 - 2 * u
}

#[inline(always)]
fn s70_repair_delta(
    degree: usize,
    unsatisfied: impl Iterator<Item = bool>,
    distance: impl Fn(usize) -> u8,
) -> i64 {
    let mut before = 0usize;
    for (bit, unsat) in unsatisfied.enumerate() {
        before |= (unsat as usize) << bit;
    }
    let after = before ^ ((1usize << degree) - 1);
    let cap = (degree + 1) as u8;
    i64::from(distance(after).min(cap)) - i64::from(distance(before).min(cap))
}

#[inline(never)]
fn s70_multi_s92(code: &CsrCode, state: &SearchState, q: usize) -> (usize, i64) {
    let vc = code.vc(q);
    let degree = vc.len();
    let unsatisfied = vc.iter().map(|&r| state.unsatisfied(r as usize));
    (degree, s70_count_delta(degree, unsatisfied))
}

#[inline(never)]
fn s70_packed_delta(
    code: &CsrCode,
    state: &SearchState,
    q: usize,
    repair_on: bool,
) -> (usize, i64) {
    let vc = code.vc_packed(q);
    let degree = vc.len();
    let unsatisfied = vc
        .iter()
        .map(|&packed| state.unsatisfied((packed >> 6) as usize));

    let dist = if repair_on {
        code.w25_nbhd.local_repair_cost.as_slice().get(q)
    } else {
        None
    };
    let delta = match dist {
        Some(dist) => s70_repair_delta(degree, unsatisfied, |mask| dist[mask]),
        None => s70_count_delta(degree, unsatisfied),
    };
    (degree, delta)
}

#[derive(Clone, Copy)]
struct S70ScoreMode {
    def_mrv: bool,
    s92: bool,
    short_rows: bool,
    has_d4: bool,
    has_d2: bool,
}

impl S70ScoreMode {
    #[inline(always)]
    fn load(self, state: &SearchState, q: usize) -> i64 {
        let word = q >> 6;
        let mask = 1u64 << (q & 63);
        if self.has_d4 {
            let d4 = &state.d4_scratch;
            if d4.b2[word] & mask != 0 {
                4
            } else if d4.b1[word] & mask != 0 {
                2 + (d4.b0[word] & mask != 0) as i64
            } else {
                (self.s92 && d4.b0[word] & mask != 0) as i64
            }
        } else if self.has_d2 && state.load_ge2[word] & mask != 0 {
            4
        } else if self.has_d2 && state.load_ge1[word] & mask != 0 {
            2
        } else {
            0
        }
    }
}

struct S70RowScore {
    b2: u16,
    l3: u16,
    l2: u16,
    total: i64,
    min_site: i64,
}

impl S70RowScore {
    #[inline(always)]
    fn new() -> Self {
        Self {
            b2: 0,
            l3: 0,
            l2: 0,
            total: 0,
            min_site: i64::MAX,
        }
    }

    #[inline(always)]
    fn add_site<S: S70HintStore>(
        &mut self,
        memo: &mut S70DeltaMemo<'_, S>,
        mode: S70ScoreMode,
        q: usize,
        load: i64,
        on_miss: impl FnOnce(&S) -> (usize, i64),
    ) {
        if mode.def_mrv {
            match load {
                4 => self.b2 += 1,
                3 => self.l3 += 1,
                2 => self.l2 += 1,
                _ => {}
            }
        }
        if mode.s92 {
            let site_score = 2 * memo.delta(q, on_miss) + (4 - load);
            self.total += site_score;
            if mode.short_rows {
                self.min_site = self.min_site.min(site_score);
            }
        }
    }

    #[inline(always)]
    fn key(self, d: usize, row_tie: u32) -> S76Key {
        let min_site = if self.min_site == i64::MAX {
            0
        } else {
            self.min_site
        };
        (
            self.b2,
            self.l3,
            self.l2,
            d as u16,
            std::cmp::Reverse(self.total),
            std::cmp::Reverse(min_site),
            row_tie,
        )
    }
}

#[inline(never)]
fn s70_multi_def(
    code: &CsrCode,
    memo: &mut S70DeltaMemo<'_>,
    row: usize,
    saved_u_alive: bool,
    mode: S70ScoreMode,
    score: &mut S70RowScore,
) {
    for &site in code.hr(row) {
        let q = site as usize;
        if memo.state.is_forbidden(q)
            || (saved_u_alive && memo.state.u_alive[q >> 6] & (1u64 << (q & 63)) == 0)
        {
            continue;
        }
        let load = mode.load(memo.state, q);
        score.add_site(memo, mode, q, load, |state| {
            s70_multi_s92(code, state, q)
        });
    }
}

#[inline(never)]
fn s70_multi_row(
    code: &CsrCode,
    state: &SearchState,
    r: usize,
    saved_u_alive: bool,
    row_stack: &mut PushBuf<u32, 64>,
    stack_len: &mut usize,
    check_complete: &mut bool,
) {
    for &s_u32 in code.hr(r) {
        let q = s_u32 as usize;
        if !state.is_forbidden(q)
            && (!saved_u_alive || ((state.u_alive[q >> 6] >> (q & 63)) & 1) != 0)
        {
            if *stack_len < 64 {
                row_stack.push(s_u32);
                *stack_len += 1;
            } else {
                *check_complete = false;
            }
        }
    }
}

#[inline(never)]
fn s70_pre_pp1(
    code: &CsrCode,
    state: &mut SearchState,
    p_wt: usize,
    p_b: usize,
    conj_active: bool,
    alive: &mut bool,
    pre_pp1: &mut Option<crate::protocols::w29_pp1_simplex::W29PreScreen>,
) {
    if let Some(pre) = crate::protocols::w29_pp1_simplex::screen_child_pp1_pre_d2(
        code,
        state,
        state.frames.len(),
        p_wt,
        p_b,
        conj_active,
    ) {
        if pre.result.outcome == crate::protocols::w29_pp1_simplex::W29Pp1Outcome::Prune {
            *alive = false;
        } else {
            *pre_pp1 = Some(pre);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn s70_paced_pp1(
    code: &CsrCode,
    w6: &crate::w6_flags::W6Flags,
    state: &mut SearchState,
    nw_top: usize,
    p_wt: usize,
    p_b: usize,
    p_b_before_child_d2: usize,
    probe_d2_gap: i64,
    conj_active: bool,
    pre_pp1: Option<crate::protocols::w29_pp1_simplex::W29PreScreen>,
    u_br: &mut WordPrefix<88>,
    alive: &mut bool,
    child_g2: &mut i64,
    force_zero_piv: bool,
    mutate_g2: bool,
) {
    let branch_words = if conj_active {
        Some(&mut u_br[..nw_top])
    } else {
        None
    };
    let zero_piv = force_zero_piv || w6.w29_r1_zero_child_pivots || probe_d2_gap > 18;
    let hop1 = if force_zero_piv {
        code.max_row > 6
    } else {
        w6.w29_r1_hop1
    };
    let pre_reuse = if p_b < p_b_before_child_d2 {
        None
    } else {
        pre_pp1
    };
    let res = crate::protocols::w29_pp1_simplex::probe_child_pp1_simplex_paced(
        code,
        state,
        state.frames.len(),
        p_wt,
        p_b,
        branch_words,
        hop1,
        zero_piv,
        w6.w29_child_piv_pace,
        pre_reuse,
    );
    if res.outcome == crate::protocols::w29_pp1_simplex::W29Pp1Outcome::Prune {
        *alive = false;
    } else if mutate_g2 {
        *child_g2 = (*child_g2).min(res.pp1_g2);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn s70_upper_sb(
    code: &CsrCode,
    w6: &crate::w6_flags::W6Flags,
    state: &mut SearchState,
    nw_top: usize,
    cur_wt: usize,
    p_wt: usize,
    p_b: usize,
    conj_active: bool,
    u_br: &mut WordPrefix<88>,
    alive: &mut bool,
    lp_lb_q20: &mut i64,
) {
    let branch_words = if conj_active {
        Some(&mut u_br[..nw_top])
    } else {
        None
    };
    let child_piv = if cur_wt <= 2 { 24usize } else { 16usize };
    let res = crate::protocols::w29_pp1_simplex::probe_child_pp1_upper(
        code,
        state,
        state.frames.len(),
        p_wt,
        p_b,
        branch_words,
        w6.w29_r1_hop1,
        child_piv,
    );
    if res.outcome == crate::protocols::w29_pp1_simplex::W29Pp1Outcome::Prune {
        *alive = false;
    } else {
        *lp_lb_q20 = res.lb_q20;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn s70_upper_lp(
    code: &CsrCode,
    w6: &crate::w6_flags::W6Flags,
    state: &mut SearchState,
    nw_top: usize,
    p_wt: usize,
    p_b: usize,
    conj_active: bool,
    u_br: &mut WordPrefix<88>,
    alive: &mut bool,
) {
    let branch_words = if conj_active {
        Some(&mut u_br[..nw_top])
    } else {
        None
    };
    let res = crate::protocols::w29_pp1_simplex::probe_child_pp1_upper(
        code,
        state,
        state.frames.len(),
        p_wt,
        p_b,
        branch_words,
        w6.w29_r1_hop1,
        0,
    );
    if res.outcome == crate::protocols::w29_pp1_simplex::W29Pp1Outcome::Prune {
        *alive = false;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn s70_sparse_s80(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    sc18: &mut s18_tightker::S18Scratch,
    nw: usize,
    p_wt: usize,
    p_b: usize,
    rounds: usize,
    enable_a9: bool,
    isa: IsaLevel,
) -> PruneDecision {
    static B0: [u64; 48] = [0; 48];
    let mut b1 = WordPrefix::<48>::new();
    let mut b2 = WordPrefix::<48>::new();
    for w in 0..nw {
        let fm = state.free_mask[w];
        let g2 = state.load_ge2[w] & fm;
        let g1 = state.load_ge1[w] & fm;
        b2.push(g2);
        b1.push(g1 & !g2);
    }

    let total4 = 2 * state.completion_total;
    let blk_syn = state.blk_syn;
    let w6 = &config.w6;
    s18_tightker::probe_s80_with_scratch(
        code,
        state,
        sc18,
        &B0[..nw],
        b1.as_slice(),
        b2.as_slice(),
        total4,
        p_wt,
        p_b,
        rounds,
        i64::MAX,
        w6.w14_s40c,
        enable_a9,
        blk_syn,
        &code.a9_block_of,
        w6.w11_a1_hom,
        w6.w26_r1_quotient,
        isa,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn s70_sniper(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    s18_sc: &mut Option<&mut s18_tightker::S18Scratch>,
    nw_top: usize,
    p_wt: usize,
    p_b: usize,
    r2_active: bool,
    probe_g4_r2: i64,
    probe_d2_gap: i64,
    conj_active: bool,
    enable_a9_s80: bool,
    isa_level: IsaLevel,
    s80_used: &mut usize,
    u_br: &mut WordPrefix<88>,
    alive: &mut bool,
    found_witness: &mut Option<Witness>,
) {
    let radar = if r2_active && probe_g4_r2 < i64::MAX {
        probe_g4_r2
    } else {
        2 * probe_d2_gap
    };
    let (s80_r, _) = if (0..=4).contains(&radar) && p_b >= 7 {
        (2usize, 4i64)
    } else if (5..=8).contains(&radar) && p_b >= 11 {
        (3usize, 8i64)
    } else {
        (0usize, 0i64)
    };
    if s80_r > 0 {
        if let Some(ref mut sc18) = s18_sc {
            *s80_used += 1;
            // `#860` #2: pass `max_gap = i64::MAX` since `s14.rs` already gated on `radar`!
            match s70_sparse_s80(
                code,
                config,
                state,
                sc18,
                nw_top,
                p_wt,
                p_b,
                s80_r,
                enable_a9_s80,
                isa_level,
            ) {
                PruneDecision::Prune(_) => *alive = false,
                PruneDecision::Witness(wit) => *found_witness = Some(wit),
                PruneDecision::Continue => {
                    if conj_active && sc18.probe_out_u_valid {
                        for w in 0..nw_top {
                            u_br[w] &= sc18.probe_out_u[w];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod s70_candidate_score_tests {
    use super::*;
    use std::cmp::Reverse;

    impl S70HintStore for Vec<u8> {
        fn s70_hint_bytes(&mut self) -> &mut [u8] {
            self.as_mut_slice()
        }
    }

    #[test]
    fn delta_encoding_endpoints_hits_and_degree_fallback() {
        let mut hints = vec![u8::MAX; 3];
        {
            let mut memo = S70DeltaMemo::new(&mut hints, true, 3);
            assert_eq!(memo.delta(0, |_| (62, -63)), -63);
            assert_eq!(memo.delta(1, |_| (62, 63)), 63);
            assert_eq!(&memo.state[..2], &[1, 127]);
            assert_eq!(memo.delta(0, |_| panic!("gather on hit")), -63);
            assert_eq!(memo.delta(1, |_| panic!("gather on hit")), 63);

            let mut calls = 0;
            for _ in 0..2 {
                assert_eq!(
                    memo.delta(2, |_| {
                        calls += 1;
                        (63, -1)
                    }),
                    -1
                );
            }
            assert_eq!(calls, 2);
            assert_eq!(memo.state[2], u8::MAX);
            assert_eq!(memo.dirty.as_slice(), &[0, 1]);
        }
        assert_eq!(hints, vec![u8::MAX; 3]);
    }

    #[test]
    fn capacity_preserves_hits_and_falls_back_for_new_sites() {
        let n = S70_DELTA_CAP + 1;
        let mut hints = vec![u8::MAX; n];
        {
            let mut memo = S70DeltaMemo::new(&mut hints, true, n);
            for q in 0..S70_DELTA_CAP {
                assert_eq!(memo.delta(q, |_| (1, 1)), 1);
            }
            assert_eq!(memo.delta(0, |_| panic!("lost hit at capacity")), 1);
            let mut calls = 0;
            for _ in 0..2 {
                memo.delta(S70_DELTA_CAP, |_| {
                    calls += 1;
                    (1, -1)
                });
            }
            assert_eq!(calls, 2);
            assert_eq!(memo.dirty.len(), S70_DELTA_CAP);
            assert_eq!(memo.state[S70_DELTA_CAP], u8::MAX);
        }
        assert!(hints.iter().all(|&v| v == u8::MAX));
    }

    #[test]
    fn width_and_flag_gates() {
        let limit = usize::from(u16::MAX);
        for (n, s92, expected_byte) in [
            (limit, true, 65u8),
            (limit + 1, true, u8::MAX),
            (limit + 2, true, u8::MAX),
            (2, false, u8::MAX),
        ] {
            let mut hints = vec![u8::MAX; n];
            let mut memo = S70DeltaMemo::new(&mut hints, s92, n);
            assert_eq!(memo.delta(n - 1, |_| (1, 1)), 1);
            assert_eq!(memo.state[n - 1], expected_byte);
            drop(memo);
            assert!(hints.iter().all(|&v| v == u8::MAX));
        }
        // Defensive length check: undersized hint buffer disables caching cleanly.
        let mut short_hints = vec![u8::MAX; 2];
        let mut memo = S70DeltaMemo::new(&mut short_hints, true, 4);
        assert!(!memo.enabled);
        assert_eq!(memo.delta(3, |_| (2, -2)), -2);
        drop(memo);
        assert_eq!(short_hints, vec![u8::MAX; 2]);
    }

    #[test]
    fn repair_preserves_bit_order_sign_and_cap() {
        let dist = [0u8, 255, 0, 0];
        let first = [true, false];
        let second = [false, true];

        assert_eq!(s70_count_delta(2, first.iter().copied()), 0);
        assert_eq!(
            s70_repair_delta(2, first.iter().copied(), |m| dist[m]),
            -3
        );
        assert_eq!(
            s70_repair_delta(2, second.iter().copied(), |m| dist[m]),
            3
        );
    }

    #[test]
    fn repeated_site_scores_and_counts_in_each_row() {
        for def_mrv in [false, true] {
            for s92 in [false, true] {
                for short_rows in [false, true] {
                    let mode = S70ScoreMode {
                        def_mrv,
                        s92,
                        short_rows,
                        has_d4: false,
                        has_d2: false,
                    };
                    let mut hints = vec![u8::MAX; 3];
                    let mut memo = S70DeltaMemo::new(&mut hints, s92, 3);
                    let mut a = S70RowScore::new();
                    let mut b = S70RowScore::new();

                    a.add_site(&mut memo, mode, 0, 4, |_| (2, -3));
                    a.add_site(&mut memo, mode, 1, 2, |_| (2, 2));
                    b.add_site(&mut memo, mode, 0, 4, |_| panic!("repeated gather"));
                    b.add_site(&mut memo, mode, 2, 3, |_| (2, 0));

                    let count = def_mrv as u16;
                    let min = if s92 && short_rows { -6 } else { 0 };
                    let total_b = if s92 { -5 } else { 0 };
                    assert_eq!(
                        a.key(2, 7),
                        (count, 0, count, 2, Reverse(0), Reverse(min), 7)
                    );
                    assert_eq!(
                        b.key(2, 8),
                        (count, count, 0, 2, Reverse(total_b), Reverse(min), 8)
                    );
                    assert_eq!(
                        S70RowScore::new().key(2, 9),
                        (0, 0, 0, 2, Reverse(0), Reverse(0), 9)
                    );
                }
            }
        }
    }

    #[test]
    fn dirty_prefix_is_restored_on_early_return_and_fallthrough() {
        fn scan_prefix(hints: &mut Vec<u8>, next_degree: usize) -> bool {
            let n = hints.len();
            let mut memo = S70DeltaMemo::new(hints, true, n);
            memo.delta(1, |_| (2, 0));
            assert_eq!(memo.state[1], 64);

            if next_degree == 0 {
                return true;
            }
            drop(memo);
            assert!(hints.iter().all(|&v| v == u8::MAX));
            false
        }

        let mut hints = vec![u8::MAX; 3];
        assert!(scan_prefix(&mut hints, 0));
        assert!(hints.iter().all(|&v| v == u8::MAX));
        assert!(!scan_prefix(&mut hints, 2));
        assert!(hints.iter().all(|&v| v == u8::MAX));
    }
}

macro_rules! s70_phase_set {
    ($module:ident $(, $features:literal)?) => {
        mod $module {
            use super::*;

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe, clippy::too_many_arguments)]
            unsafe fn s70_upper_rows(
                code: &CsrCode,
                state: &SearchState,
                minavail: usize,
                max_cand: usize,
                cand_rows: &mut [u32; MAX_CAND_S76],
                cand_keys: &mut [S76Key; MAX_CAND_S76],
                cand_len: &mut usize,
            ) {
                let f_depth = state.frames.len();
                let mut y_rows = [0usize; 4];
                let y_cnt = match state.w29_pp1.as_ref() {
                    Some(sc) if sc.has_warm_slot(f_depth, code) => {
                        sc.top_y_unsat_rows(f_depth, &mut y_rows)
                    }
                    _ => 0,
                };
                let y_cap = 2usize;
                for &r in &y_rows[..y_cnt.min(y_cap)] {
                    if r >= code.m || !state.unsatisfied(r) {
                        continue;
                    }
                    let d = if code.single_word_checks {
                        state.avail_word(code, r).count_ones() as usize
                    } else {
                        let ws = unsafe { *code.avail_off.get_unchecked(r) } as usize;
                        let we = unsafe { *code.avail_off.get_unchecked(r + 1) } as usize;
                        let mut cnt = 0usize;
                        for wi in ws..we {
                            cnt += unsafe { *state.available.get_unchecked(wi) }.count_ones()
                                as usize;
                        }
                        cnt
                    };
                    if d < 2 || d > minavail + 3 {
                        continue;
                    }
                    let r_u32 = r as u32;
                    let mut dup = false;
                    for ci in 0..*cand_len {
                        if cand_rows[ci] == r_u32 {
                            dup = true;
                            break;
                        }
                    }
                    if !dup && *cand_len < max_cand {
                        cand_rows[*cand_len] = r_u32;
                        cand_keys[*cand_len] = (
                            u16::MAX,
                            u16::MAX,
                            u16::MAX,
                            u16::MAX,
                            std::cmp::Reverse(i64::MIN),
                            std::cmp::Reverse(i64::MIN),
                            u32::MAX - 2,
                        );
                        *cand_len += 1;
                    }
                }
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe)]
            unsafe fn s70_pp1_row(
                code: &CsrCode,
                state: &SearchState,
                minavail: usize,
                cand_rows: &mut [u32; MAX_CAND_S76],
                cand_keys: &mut [S76Key; MAX_CAND_S76],
                cand_len: &mut usize,
            ) {
                let f_depth = state.frames.len();
                if let Some(r) = state
                    .w29_pp1
                    .as_ref()
                    .filter(|sc| sc.has_warm_slot(f_depth, code))
                    .and_then(|sc| sc.max_y_unsat_row(f_depth))
                {
                    if r < code.m && state.unsatisfied(r) {
                        let d = if code.single_word_checks {
                            state.avail_word(code, r).count_ones() as usize
                        } else {
                            let ws = unsafe { *code.avail_off.get_unchecked(r) } as usize;
                            let we = unsafe { *code.avail_off.get_unchecked(r + 1) } as usize;
                            let mut cnt = 0usize;
                            for wi in ws..we {
                                cnt += unsafe { *state.available.get_unchecked(wi) }.count_ones()
                                    as usize;
                            }
                            cnt
                        };
                        if d >= 2 && d <= minavail + 3 {
                            let r_u32 = r as u32;
                            let mut dup = false;
                            for ci in 0..*cand_len {
                                if cand_rows[ci] == r_u32 {
                                    dup = true;
                                    break;
                                }
                            }
                            if !dup {
                                cand_rows[*cand_len] = r_u32;
                                cand_keys[*cand_len] = (
                                    u16::MAX,
                                    u16::MAX,
                                    u16::MAX,
                                    u16::MAX,
                                    std::cmp::Reverse(i64::MIN),
                                    std::cmp::Reverse(i64::MIN),
                                    u32::MAX - 2,
                                );
                                *cand_len += 1;
                            }
                        }
                    }
                }
            }

            $(#[target_feature(enable = $features)])?
            #[cold]
            #[inline(never)]
            #[allow(unused_unsafe, clippy::too_many_arguments)]
            pub(super) unsafe fn run_w29_upper_sb2<const ALLOW_DW40: bool>(
                code: &CsrCode,
                config: &SolverConfig,
                state: &mut SearchState,
                wt: &mut usize,
                budget: &mut usize,
                best: &mut usize,
                minavail: usize,
                isa_level: IsaLevel,
            ) -> PruneDecision {
                let w6 = &config.w6;
                let cur_wt = *wt;
                let cur_b = *budget;
                state.sb_ran = true;

                let use_coset = config.use_coset_pruning && code.g > 0;
                let orig_best = *best;
                let saved_u_alive = state.u_alive_valid;
                let orig_vdeg = viable_deg_of_check(code, state, orig_best, saved_u_alive);
                let nw_top = code.n_words;
                let wdeg_active = w6.w20_s85_wdeg
                    && cur_wt >= (state.wdeg_min_depth as usize)
                    && state.wdeg.len() >= code.m;

                const K_SB2: usize = 6;
                let max_cand_d = (minavail + 2).min(16);
                let mut cand_rows = [0u32; K_SB2];
                let mut cand_keys = [(usize::MAX, i32::MAX, u32::MAX); K_SB2];
                let mut cand_len = 0usize;
                let start_slot = if orig_vdeg > 0 && orig_vdeg <= 16 {
                    cand_rows[0] = orig_best as u32;
                    cand_keys[0] = (0, i32::MIN, 0);
                    cand_len = 1;
                    1usize
                } else {
                    0usize
                };
                let parent_has_d2 = state.used_bitboard_d2 && state.load_ge2.len() >= nw_top;
                let unsat_cnt = state.unsat_count;
                for idx in 0..unsat_cnt {
                    let row = unsafe { *state.ids.get_unchecked(idx) as usize };
                    if start_slot == 1 && row == orig_best {
                        continue;
                    }
                    let mut av = state.avail_word(code, row);
                    let mut d = 0usize;
                    let mut g2_cnt = 0i32;
                    while av != 0 {
                        let bi = av.trailing_zeros() as usize;
                        av &= av - 1;
                        let q = if code.has_u16_hr {
                            code.hr_u16(row)[bi] as usize
                        } else {
                            code.hr(row)[bi] as usize
                        };
                        if saved_u_alive
                            && ((state.u_alive[q >> 6] >> (q & 63)) & 1) == 0
                        {
                            continue;
                        }
                        d += 1;
                        if parent_has_d2
                            && ((state.load_ge2[q >> 6] >> (q & 63)) & 1) != 0
                        {
                            g2_cnt += 1;
                        }
                    }
                    if d == 0 {
                        if wdeg_active {
                            state.wdeg[row] = state.wdeg[row].saturating_add(4);
                            state.wdeg_dirty = true;
                        }
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                    if d > max_cand_d {
                        continue;
                    }
                    let key = (d, -g2_cnt, row as u32);
                    if cand_len < K_SB2 {
                        let mut pos = cand_len;
                        while pos > start_slot && key < cand_keys[pos - 1] {
                            cand_keys[pos] = cand_keys[pos - 1];
                            cand_rows[pos] = cand_rows[pos - 1];
                            pos -= 1;
                        }
                        cand_keys[pos] = key;
                        cand_rows[pos] = row as u32;
                        cand_len += 1;
                    } else if key < cand_keys[K_SB2 - 1] {
                        let mut pos = K_SB2 - 1;
                        while pos > start_slot && key < cand_keys[pos - 1] {
                            cand_keys[pos] = cand_keys[pos - 1];
                            cand_rows[pos] = cand_rows[pos - 1];
                            pos -= 1;
                        }
                        cand_keys[pos] = key;
                        cand_rows[pos] = row as u32;
                    }
                }

                let use_parent_d2_proj = w6.w25_parent_d2_proj
                    && state.used_bitboard_d2
                    && state.completion_denom == 2
                    && state.load_ge1.len() >= nw_top
                    && state.load_ge2.len() >= nw_top
                    && nw_top <= 48;
                let mut parent_ge1 = WordPrefix::<48>::new();
                let mut parent_ge2 = WordPrefix::<48>::new();
                let parent_d2_tot = state.completion_total;
                if use_parent_d2_proj {
                    parent_ge1.set_from(&state.load_ge1[..nw_top]);
                    parent_ge2.set_from(&state.load_ge2[..nw_top]);
                }

                let mut probed = PushBuf::<(u32, bool, i64), MAX_PROBED_CACHE_S23>::new();
                let mut probed_len = 0usize;
                let mut dead_sites = PushBuf::<u32, MAX_PROBED_CACHE_S23>::new();
                let mut dead_len = 0usize;
                let mut row_stack = PushBuf::<u32, 16>::new();
                let mut found_witness: Option<Witness> = None;
                let mut all_dead_prune = false;
                let mut hit_surv1 = false;
                let mut best_row = orig_best;
                let mut best_surv = orig_vdeg;
                let mut best_key: (u64, usize, usize) = (u64::MAX, orig_vdeg, usize::MAX);
                let mut best_hints = crate::state::S76OrderHints::default();

                'sb2_cand: for ci in 0..cand_len {
                    let r = cand_rows[ci] as usize;
                    row_stack.clear();
                    let mut stack_len = 0usize;
                    let mut check_complete = true;
                    let mut av = state.avail_word(code, r);
                    while av != 0 {
                        let bi = av.trailing_zeros() as usize;
                        av &= av - 1;
                        let q = if code.has_u16_hr {
                            code.hr_u16(r)[bi] as usize
                        } else {
                            code.hr(r)[bi] as usize
                        };
                        if saved_u_alive && ((state.u_alive[q >> 6] >> (q & 63)) & 1) == 0 {
                            continue;
                        }
                        if stack_len < 16 {
                            row_stack.push(q as u32);
                            stack_len += 1;
                        } else {
                            check_complete = false;
                        }
                    }
                    if !check_complete {
                        continue;
                    }

                    let mut surv = 0usize;
                    let mut sum_pow150 = 0u64;
                    let mut chk_hint_sites = [0u32; 10];
                    let mut chk_hint_g2 = [i32::MAX; 10];
                    let mut chk_hint_live_mask = 0u16;
                    let mut chk_hint_len = 0u8;

                    for si in 0..stack_len {
                        let s_u32 = row_stack[si];
                        let s = s_u32 as usize;

                        let hint_idx = state.s14_probe_hint[s];
                        if hint_idx != u8::MAX {
                            let (_, c_alive, c_g2) = probed[hint_idx as usize];
                            if c_alive {
                                surv += 1;
                                sum_pow150 = sum_pow150.saturating_add(
                                    POW_150_84[c_g2.clamp(0, 84) as usize],
                                );
                                if (chk_hint_len as usize) < 10 {
                                    let hi = chk_hint_len as usize;
                                    chk_hint_sites[hi] = s_u32;
                                    chk_hint_g2[hi] = c_g2.clamp(0, i32::MAX as i64) as i32;
                                    chk_hint_live_mask |= 1u16 << hi;
                                    chk_hint_len += 1;
                                }
                            }
                            if surv >= 1 && (sum_pow150, surv, r) > best_key && dead_len == 0 {
                                continue 'sb2_cand;
                            }
                            continue;
                        }

                        // Ply 1: Tentative `x_s = 1` probe (`Cond S70-1/2`).
                        let p_blk = state.trail_mark();
                        let p_sel = state.select_mark();
                        let saved_exact_wt = state.s12_exact_wt;
                        state.block_site(code, s);
                        state.flip_add(code, s, use_coset);
                        let mut p_wt = cur_wt + 1;
                        let mut p_b = cur_b - 1;
                        let mut alive = true;
                        let mut child_g2 = (2 * p_b) as i64;
                        let mut probe_ran_d2 = false;

                        if state.bad > 0 {
                            alive = false;
                        } else if state.sw == 0 {
                            if code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                                && code.stab_basis.is_nontrivial_words(state.selected.words())
                            {
                                let sup = state.selected.support();
                                found_witness = Some(Witness {
                                    weight: sup.len(),
                                    support: sup,
                                });
                            }
                        } else {
                            if w6.w28_r3b_coset
                                && code.w28_comp.active
                                && !a11::check_w28_comp_coset(code, state, s)
                            {
                                alive = false;
                            }
                            if alive
                                && (w6.w9_a11_2g || w6.w11_a2_span)
                                && code.a11_active
                                && !code.a11_v2_mode
                                && !a11::on_push_site(code, state, s, w6.w9_a11_chain)
                            {
                                alive = false;
                            }
                            if alive {
                                match probe_incremental_s1a(
                                    code, state, s, true, false, p_blk, &mut p_wt, &mut p_b,
                                    use_coset,
                                ) {
                                    PruneDecision::Continue => {}
                                    PruneDecision::Prune(_) => {
                                        if !(state.sw == 0 && state.bad == 0) {
                                            alive = false;
                                        }
                                    }
                                    PruneDecision::Witness(wit) => found_witness = Some(wit),
                                }
                                if alive
                                    && found_witness.is_none()
                                    && state.sw > 0
                                    && w6.w28_r3b_coset
                                    && code.w28_comp.active
                                    && state.selected_list.len() > p_sel + 1
                                {
                                    for idx in (p_sel + 1)..state.selected_list.len() {
                                        let fv = state.selected_list[idx] as usize;
                                        if !a11::check_w28_comp_coset(code, state, fv) {
                                            alive = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && w6.w20_s87_parity
                            && code.s87_active
                            && (w6.w21_clean_cpu || code.s87_ker_len > 1)
                        {
                            if matches!(
                                s18_tightker::s87_eval_node_or_probe(
                                    code,
                                    state,
                                    p_wt,
                                    &mut p_b,
                                    false,
                                    false,
                                    w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin,
                                ),
                                PruneDecision::Prune(_)
                            ) {
                                alive = false;
                            }
                        } else if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && !code.s87_active
                            && code.a9_active
                            && w6.a9_a1b_hybrid
                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                        {
                            if matches!(
                                s18_tightker::a9_eval_node_w27(
                                    code, state, p_wt, &mut p_b, false, false,
                                ),
                                PruneDecision::Prune(_)
                            ) {
                                alive = false;
                            }
                        }

                        // Wave 29 BB-Track #5 (`+bbbr`): pre-`D2` `FibQuot64` child-probe pruner (honoring `Cond S70-1` `sw > 0`).
                        if alive && found_witness.is_none() && state.sw > 0 && use_parent_d2_proj {
                            let mut used_a = 0i64;
                            for &v_u32 in &state.selected_list[p_sel..] {
                                let v = v_u32 as usize;
                                let vw = v >> 6;
                                if vw < nw_top {
                                    let vb = v & 63;
                                    used_a += ((parent_ge1[vw] >> vb) & 1) as i64
                                        + ((parent_ge2[vw] >> vb) & 1) as i64;
                                }
                            }
                            if parent_d2_tot - used_a > 2 * (p_b as i64) {
                                alive = false;
                            }
                        }

                        if alive && found_witness.is_none() && state.sw > 0 {
                            match w29_sb2_probe_gap::<ALLOW_DW40>(
                                code, config, state, p_b, isa_level,
                            ) {
                                None => alive = false,
                                Some((d2_gap, ran_d2)) => {
                                    child_g2 = d2_gap;
                                    probe_ran_d2 = ran_d2;
                                }
                            }
                        }

                        if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && probe_ran_d2
                            && state.completion_total > 0
                            && child_g2 <= 12
                            && code.s87_active
                            && w6.w20_s87_parity
                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                        {
                            match s18_tightker::s87_child_d2_from_node(code, state, p_wt, p_b) {
                                None => alive = false,
                                Some((cap, s87_g2)) => {
                                    child_g2 = child_g2.min(s87_g2);
                                    if cap < p_b {
                                        p_b = cap;
                                        let g = 2 * (p_b as i64) - state.completion_total;
                                        if g < 0 {
                                            alive = false;
                                        } else {
                                            child_g2 = child_g2.min(g);
                                        }
                                    }
                                }
                            }
                        } else if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && probe_ran_d2
                            && state.completion_total > 0
                            && child_g2 <= 12
                            && !code.s87_active
                            && code.a9_active
                            && w6.a9_a1b_hybrid
                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                        {
                            match s18_tightker::a9_child_d2_from_node(code, state, p_wt, p_b) {
                                None => alive = false,
                                Some((cap, a9_g2)) => {
                                    child_g2 = child_g2.min(a9_g2);
                                    if cap < p_b {
                                        p_b = cap;
                                        let g = 2 * (p_b as i64) - state.completion_total;
                                        if g < 0 {
                                            alive = false;
                                        } else {
                                            child_g2 = child_g2.min(g);
                                        }
                                    }
                                }
                            }
                        }

                        // Ply 2: Disjoint sequential inner exclusion `(u_0..u_{t-1} = 0, u_t = 1)` on `r*(C_s)`!
                        if alive && found_witness.is_none() && state.sw > 0 && p_b >= 4 {
                            let mut best_in_row = usize::MAX;
                            let mut best_in_key = (usize::MAX, i32::MAX, usize::MAX);
                            let mut dead_on_cs = false;
                            let c_has_d2 = probe_ran_d2 && state.load_ge2.len() >= nw_top;
                            'find_in: for mw in 0..code.m_words {
                                let mut syn_w = state.syndrome[mw];
                                let r_base = mw << 6;
                                while syn_w != 0 {
                                    let rb = syn_w.trailing_zeros() as usize;
                                    syn_w &= syn_w - 1;
                                    let r_in = r_base + rb;
                                    if r_in >= code.m {
                                        break 'find_in;
                                    }
                                    let av_in = state.avail_word(code, r_in);
                                    let deg_in = av_in.count_ones() as usize;
                                    if deg_in == 0 {
                                        dead_on_cs = true;
                                        break 'find_in;
                                    }
                                    if deg_in > 10 {
                                        continue;
                                    }
                                    let mut g2_in = 0i32;
                                    if c_has_d2 {
                                        let mut m = av_in;
                                        while m != 0 {
                                            let bi = m.trailing_zeros() as usize;
                                            m &= m - 1;
                                            let u = if code.has_u16_hr {
                                                code.hr_u16(r_in)[bi] as usize
                                            } else {
                                                code.hr(r_in)[bi] as usize
                                            };
                                            if ((state.load_ge2[u >> 6] >> (u & 63)) & 1) != 0 {
                                                g2_in += 1;
                                            }
                                        }
                                    }
                                    let k_in = (deg_in, -g2_in, r_in);
                                    if k_in < best_in_key {
                                        best_in_key = k_in;
                                        best_in_row = r_in;
                                    }
                                }
                            }

                            if dead_on_cs {
                                alive = false;
                            } else if best_in_row != usize::MAX {
                                let mut u_in = [0u32; 10];
                                let mut n_in = 0usize;
                                let mut av_in = state.avail_word(code, best_in_row);
                                while av_in != 0 {
                                    let bi = av_in.trailing_zeros() as usize;
                                    av_in &= av_in - 1;
                                    let u = if code.has_u16_hr {
                                        code.hr_u16(best_in_row)[bi] as u32
                                    } else {
                                        code.hr(best_in_row)[bi]
                                    };
                                    u_in[n_in] = u;
                                    n_in += 1;
                                }

                                let p_wt_base = p_wt;
                                let p_b_base = p_b;
                                let in_prefix_blk = state.trail_mark();
                                let in_prefix_sel = state.select_mark();
                                let in_prefix_exact = state.s12_exact_wt;
                                let mut excl_wt = p_wt_base;
                                let mut excl_b = p_b_base;
                                let mut inner_surv = 0usize;
                                let mut max_adj_g2 = 0i64;

                                'inner_ti: for ti in 0..n_in {
                                    if ti > 0 {
                                        let prev_u = u_in[ti - 1] as usize;
                                        state.s1_unit_q.clear();
                                        state.s1_sat_q.clear();
                                        if state.selected.get(prev_u) {
                                            break 'inner_ti;
                                        }
                                        if !state.is_forbidden(prev_u) {
                                            let excl_step_blk = state.trail_mark();
                                            let excl_step_sel = state.select_mark();
                                            if !state.block_site_and_queue_unit(code, prev_u) {
                                                state.s1_unit_q.clear();
                                                state.s1_sat_q.clear();
                                                break 'inner_ti;
                                            }
                                            if !state.s1_unit_q.is_empty() {
                                                match probe_incremental_s1a(
                                                    code,
                                                    state,
                                                    prev_u,
                                                    false,
                                                    true,
                                                    excl_step_blk,
                                                    &mut excl_wt,
                                                    &mut excl_b,
                                                    use_coset,
                                                ) {
                                                    PruneDecision::Continue => {}
                                                    PruneDecision::Prune(_) => {
                                                        if state.sw == 0 && state.bad == 0 {
                                                            inner_surv += 1;
                                                            max_adj_g2 = max_adj_g2
                                                                .max((2 * p_b_base) as i64);
                                                        }
                                                        state.s1_unit_q.clear();
                                                        state.s1_sat_q.clear();
                                                        break 'inner_ti;
                                                    }
                                                    PruneDecision::Witness(wit) => {
                                                        found_witness = Some(wit);
                                                        state.s1_unit_q.clear();
                                                        state.s1_sat_q.clear();
                                                        break 'inner_ti;
                                                    }
                                                }
                                                if w6.w28_r3b_coset
                                                    && code.w28_comp.active
                                                    && state.selected_list.len() > excl_step_sel
                                                {
                                                    let mut prefix_bad = false;
                                                    for idx in
                                                        excl_step_sel..state.selected_list.len()
                                                    {
                                                        let fv =
                                                            state.selected_list[idx] as usize;
                                                        if !a11::check_w28_comp_coset(
                                                            code, state, fv,
                                                        ) {
                                                            prefix_bad = true;
                                                            break;
                                                        }
                                                    }
                                                    if prefix_bad {
                                                        break 'inner_ti;
                                                    }
                                                }
                                                if state.sw == 0 && state.bad == 0 {
                                                    inner_surv += 1;
                                                    max_adj_g2 =
                                                        max_adj_g2.max((2 * p_b_base) as i64);
                                                    break 'inner_ti;
                                                }
                                            }
                                        }
                                    }

                                    let u_t = u_in[ti] as usize;
                                    let forced_one = state.selected.get(u_t);
                                    if !forced_one && (state.is_forbidden(u_t) || excl_b == 0) {
                                        continue 'inner_ti;
                                    }

                                    let br_blk = state.trail_mark();
                                    let br_sel = state.select_mark();
                                    let br_exact = state.s12_exact_wt;
                                    let (mut g_wt, mut g_b, mut g_alive, mut g_gap, mut g_trivial_zero) =
                                        if forced_one {
                                            (
                                                excl_wt,
                                                excl_b,
                                                state.bad == 0,
                                                (2 * excl_b) as i64,
                                                state.sw == 0,
                                            )
                                        } else {
                                            state.block_site(code, u_t);
                                            state.flip_add(code, u_t, use_coset);
                                            (
                                                excl_wt + 1,
                                                excl_b - 1,
                                                true,
                                                (2 * (excl_b - 1)) as i64,
                                                false,
                                            )
                                        };

                                    if !forced_one {
                                        if state.bad > 0 {
                                            g_alive = false;
                                        } else if state.sw == 0 {
                                            if code.is_nontrivial_fast(
                                                state.selected.words(),
                                                &state.selected_list,
                                            ) && code
                                                .stab_basis
                                                .is_nontrivial_words(state.selected.words())
                                            {
                                                let sup = state.selected.support();
                                                found_witness = Some(Witness {
                                                    weight: sup.len(),
                                                    support: sup,
                                                });
                                            } else {
                                                g_trivial_zero = true;
                                            }
                                        } else {
                                            if w6.w28_r3b_coset
                                                && code.w28_comp.active
                                                && !a11::check_w28_comp_coset(code, state, u_t)
                                            {
                                                g_alive = false;
                                            }
                                            if g_alive
                                                && (w6.w9_a11_2g || w6.w11_a2_span)
                                                && code.a11_active
                                                && !code.a11_v2_mode
                                                && !a11::on_push_site(
                                                    code,
                                                    state,
                                                    u_t,
                                                    w6.w9_a11_chain,
                                                )
                                            {
                                                g_alive = false;
                                            }
                                            if g_alive {
                                                match probe_incremental_s1a(
                                                    code,
                                                    state,
                                                    u_t,
                                                    true,
                                                    false,
                                                    br_blk,
                                                    &mut g_wt,
                                                    &mut g_b,
                                                    use_coset,
                                                ) {
                                                    PruneDecision::Continue => {}
                                                    PruneDecision::Prune(_) => {
                                                        if state.sw == 0 && state.bad == 0 {
                                                            g_trivial_zero = true;
                                                        } else {
                                                            g_alive = false;
                                                        }
                                                    }
                                                    PruneDecision::Witness(wit) => {
                                                        found_witness = Some(wit);
                                                    }
                                                }
                                                if g_alive
                                                    && found_witness.is_none()
                                                    && state.sw > 0
                                                    && w6.w28_r3b_coset
                                                    && code.w28_comp.active
                                                    && state.selected_list.len() > br_sel + 1
                                                {
                                                    for idx in
                                                        (br_sel + 1)..state.selected_list.len()
                                                    {
                                                        let fv = state.selected_list[idx] as usize;
                                                        if !a11::check_w28_comp_coset(
                                                            code, state, fv,
                                                        ) {
                                                            g_alive = false;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    let mut g_ran_d2 = false;
                                    if g_alive
                                        && found_witness.is_none()
                                        && !g_trivial_zero
                                        && state.sw > 0
                                    {
                                        if w6.w20_s87_parity
                                            && code.s87_active
                                            && (w6.w21_clean_cpu || code.s87_ker_len > 1)
                                            && matches!(
                                                s18_tightker::s87_eval_node_or_probe(
                                                    code,
                                                    state,
                                                    g_wt,
                                                    &mut g_b,
                                                    false,
                                                    false,
                                                    w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin,
                                                ),
                                                PruneDecision::Prune(_)
                                            )
                                        {
                                            g_alive = false;
                                        } else if !code.s87_active
                                            && code.a9_active
                                            && w6.a9_a1b_hybrid
                                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                                            && matches!(
                                                s18_tightker::a9_eval_node_w27(
                                                    code, state, g_wt, &mut g_b, false, false,
                                                ),
                                                PruneDecision::Prune(_)
                                            )
                                        {
                                            g_alive = false;
                                        }
                                    }

                                    if g_alive
                                        && found_witness.is_none()
                                        && !g_trivial_zero
                                        && state.sw > 0
                                    {
                                        match w29_sb2_probe_gap::<ALLOW_DW40>(
                                            code, config, state, g_b, isa_level,
                                        ) {
                                            None => g_alive = false,
                                            Some((d2_gap, ran_d2)) => {
                                                g_gap = d2_gap;
                                                g_ran_d2 = ran_d2;
                                            }
                                        }
                                    }

                                    if g_alive
                                        && found_witness.is_none()
                                        && !g_trivial_zero
                                        && state.sw > 0
                                        && g_ran_d2
                                        && state.completion_total > 0
                                        && g_gap <= 12
                                    {
                                        if code.s87_active
                                            && w6.w20_s87_parity
                                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                                        {
                                            match s18_tightker::s87_child_d2_from_node(
                                                code, state, g_wt, g_b,
                                            ) {
                                                None => g_alive = false,
                                                Some((cap, s87_g2)) => {
                                                    g_gap = g_gap.min(s87_g2);
                                                    if cap < g_b {
                                                        g_b = cap;
                                                        let gg = 2 * (g_b as i64)
                                                            - state.completion_total;
                                                        if gg < 0 {
                                                            g_alive = false;
                                                        } else {
                                                            g_gap = g_gap.min(gg);
                                                        }
                                                    }
                                                }
                                            }
                                        } else if !code.s87_active
                                            && code.a9_active
                                            && w6.a9_a1b_hybrid
                                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                                        {
                                            match s18_tightker::a9_child_d2_from_node(
                                                code, state, g_wt, g_b,
                                            ) {
                                                None => g_alive = false,
                                                Some((cap, a9_g2)) => {
                                                    g_gap = g_gap.min(a9_g2);
                                                    if cap < g_b {
                                                        g_b = cap;
                                                        let gg = 2 * (g_b as i64)
                                                            - state.completion_total;
                                                        if gg < 0 {
                                                            g_alive = false;
                                                        } else {
                                                            g_gap = g_gap.min(gg);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    let g_zero_syn = g_trivial_zero || state.sw == 0;
                                    state.s1_unit_q.clear();
                                    state.s1_sat_q.clear();
                                    state.unselect_to(code, br_sel, use_coset);
                                    state.unblock_to(code, br_blk);
                                    state.s12_exact_wt = br_exact;

                                    if found_witness.is_some() {
                                        break 'inner_ti;
                                    }
                                    if g_alive {
                                        inner_surv += 1;
                                        let adj_g2 = if g_zero_syn {
                                            (2 * p_b_base) as i64
                                        } else {
                                            let t_sel = (g_wt - p_wt_base) as i64;
                                            let b_adj = 2
                                                * ((p_b_base as i64) - t_sel - (g_b as i64));
                                            (g_gap + b_adj).max(0)
                                        };
                                        max_adj_g2 = max_adj_g2.max(adj_g2);
                                    }
                                    if forced_one {
                                        break 'inner_ti;
                                    }
                                }

                                state.s1_unit_q.clear();
                                state.s1_sat_q.clear();
                                state.unselect_to(code, in_prefix_sel, use_coset);
                                state.unblock_to(code, in_prefix_blk);
                                state.s12_exact_wt = in_prefix_exact;

                                if found_witness.is_none() {
                                    if inner_surv == 0 {
                                        alive = false;
                                    } else {
                                        child_g2 = child_g2.min(max_adj_g2);
                                    }
                                }
                            }
                        }

                        // Roll back outer Ply-1 probe `s`.
                        state.s1_unit_q.clear();
                        state.s1_sat_q.clear();
                        state.unselect_to(code, p_sel, use_coset);
                        state.unblock_to(code, p_blk);
                        state.s12_exact_wt = saved_exact_wt;

                        if found_witness.is_some() {
                            break 'sb2_cand;
                        }
                        if probed_len < MAX_PROBED_CACHE_S23 {
                            probed.push((s_u32, alive, child_g2));
                            state.s14_probe_hint[s] = probed_len as u8;
                            probed_len += 1;
                        }
                        if alive {
                            if w6.w30_g6sc && state.g6rc_valid && s < state.g6rc_plus.len() {
                                let rp = state.g6rc_plus[s];
                                if rp < u16::MAX {
                                    let g2_cap = (state.g6rc_g4 - i64::from(rp)).max(0) >> 1;
                                    child_g2 = child_g2.min(g2_cap);
                                }
                            }
                            surv += 1;
                            sum_pow150 = sum_pow150.saturating_add(
                                POW_150_84[child_g2.clamp(0, 84) as usize],
                            );
                            if (chk_hint_len as usize) < 10 {
                                let hi = chk_hint_len as usize;
                                chk_hint_sites[hi] = s_u32;
                                chk_hint_g2[hi] = child_g2.clamp(0, i32::MAX as i64) as i32;
                                chk_hint_live_mask |= 1u16 << hi;
                                chk_hint_len += 1;
                            }
                        } else if dead_len < MAX_PROBED_CACHE_S23 {
                            dead_sites.push(s_u32);
                            dead_len += 1;
                        }
                        if surv >= 1 && (sum_pow150, surv, r) > best_key && dead_len == 0 {
                            continue 'sb2_cand;
                        }
                    }

                    if surv == 0 {
                        if wdeg_active {
                            state.wdeg[r] = state.wdeg[r].saturating_add(4);
                            state.wdeg_dirty = true;
                        }
                        all_dead_prune = true;
                        break 'sb2_cand;
                    }
                    let key = (sum_pow150, surv, r);
                    if key < best_key {
                        best_key = key;
                        best_surv = surv;
                        best_row = r;
                        best_hints.site = chk_hint_sites;
                        best_hints.child_g2 = chk_hint_g2;
                        best_hints.row_id = r as u32;
                        best_hints.live_mask = chk_hint_live_mask;
                        best_hints.len = chk_hint_len;
                        best_hints.valid = chk_hint_len > 0;
                    }
                    if surv == 1 {
                        hit_surv1 = true;
                        break 'sb2_cand;
                    }
                }

                clear_probe_hints(&mut state.s14_probe_hint[..], probed.as_slice());
                state.used_bitboard_d2 = false;
                state.s1_need_full_scan = true;

                if let Some(wit) = found_witness {
                    return PruneDecision::Witness(wit);
                }
                if all_dead_prune {
                    state.set_trace_tag("sb2:all_dead");
                    return PruneDecision::Prune(PruneReason::Custom);
                }

                if dead_len > 0 {
                    let mut dead_blocked_cnt = 0usize;
                    state.s1_unit_q.clear();
                    for di in 0..dead_len {
                        let q = dead_sites[di] as usize;
                        if !state.is_forbidden(q) {
                            if !state.block_site_and_queue_unit(code, q) {
                                state.s1_unit_q.clear();
                                state.set_trace_tag("sb2:dead_block");
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                            dead_blocked_cnt += 1;
                        }
                    }
                    let dead_had_unit = !state.s1_unit_q.is_empty();
                    state.s1_unit_q.clear();
                    if dead_blocked_cnt > 0 {
                        if !w6.w18_2_s76_fast
                            || dead_blocked_cnt >= 4
                            || hit_surv1
                            || dead_had_unit
                        {
                            state.prep_restart = true;
                        }
                        if !w6.w18_2_s76_fast || dead_blocked_cnt >= 8 || hit_surv1 {
                            state.s18_rearm = true;
                        }
                    }
                }

                let w19_c0_pin = w6.w19_r1_b2
                    && code.anchor_site == 0
                    && code.max_row >= 8
                    && state.a8_root_active
                    && cur_wt == 1
                    && state.a8_front_q != u32::MAX;
                let a8_protect = w6.w9_a8_frontier
                    && !(w6.w19_r1_b2 && code.max_row >= 8)
                    && state.a8_root_active
                    && cur_wt <= 6
                    && !saved_u_alive
                    && state.a8_front_q != u32::MAX
                    && minavail > 2;
                if w19_c0_pin {
                    if best_surv <= 1 {
                        *best = best_row;
                        if best_hints.valid && best_hints.row_id == best_row as u32 {
                            state.s76_hints = best_hints;
                        }
                    }
                } else if !a8_protect || best_surv < orig_vdeg {
                    *best = best_row;
                    if best_hints.valid && best_hints.row_id == best_row as u32 {
                        state.s76_hints = best_hints;
                    }
                }
                PruneDecision::Continue
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe, clippy::too_many_arguments)]
            pub(super) unsafe fn run_s70_d2_with_tail<const ALLOW_DW40: bool>(
                code: &CsrCode,
                config: &SolverConfig,
                state: &mut SearchState,
                wt: &mut usize,
                budget: &mut usize,
                best: &mut usize,
                minavail: usize,
                all_gap: bool,
                d2_conj: bool,
                mut s46_sc: Option<&mut S46ProbeCache>,
                mut s18_sc: Option<&mut s18_tightker::S18Scratch>,
                pp_moat: Option<&crate::protocols::w29_pp_moat::PpDisjointFams>,
                isa_level: IsaLevel,
            ) -> PruneDecision {
                let w6 = &config.w6;
                let cur_wt = *wt;
                let cur_b = *budget;
                let bb_upper = w6.bb12_owns_upper(code);
                let even_enabled = config.even_repair_cap > 0;
                let upper_sb_here = !w6.w29_pp1_active_for(code)
                    && w6.upper_sb_node(code, state, cur_wt, cur_b, even_enabled);
                let upper_lp_here = if bb_upper {
                    upper_sb_here
                } else {
                    !w6.w29_pp1_active_for(code) && w6.w29_upper_lp_at(code, cur_wt, cur_b)
                };
                let bb_paired = bb_upper && upper_sb_here;
                // `#1319` #2: preserve `w29_upper_pd2_guarded_at` (full-lifetime `A8` frontier guard on `w >= 9`)!
                let upper_pd2_here = bb_paired
                    || (bb_upper && w6.w29_upper_pd2_at(code, cur_wt, cur_b))
                    || w6.w29_upper_pd2_guarded_at(code, state, cur_wt, cur_b);
                let bb_paced_here = w6.w29_bb_pd2_paced_at(code, cur_wt, cur_b)
                    && !w6.price_branch_owns_node(code, state, cur_wt);
                let mid_lp_here = !w6.w29_pp1_active_for(code)
                    && w6.w29_mid_lp
                    && cur_wt > w6.upper_lp_end(code)
                    && !state.d4_valid
                    && state.w29_pp1_runs > 0
                    && crate::w6_flags::pp1_warm_here(code, state);
                if !state.sb_ran
                    && minavail >= 2
                    && state.unsat_count > 0
                    && w6.w29_upper_sb2_at(code, cur_wt, cur_b)
                    && !w6.w29_usb_front_guard(state, cur_wt)
                {
                    return unsafe {
                        self::run_w29_upper_sb2::<ALLOW_DW40>(
                            code, config, state, wt, budget, best, minavail, isa_level,
                        )
                    };
                }
                if state.sb_ran || cur_b < 6 || minavail < 2 || state.unsat_count == 0 {
                    #[cfg(feature = "midtree_forensics")]
                    if !state.sb_ran {
                        crate::midtree_forensics::record_s76_state(if cur_b < 10 { 1 } else { 2 });
                    }
                    return PruneDecision::Continue;
                }
                // `#720` wide-gap guard + Wave 18 `M2_AllGap` (`#739`) + Addendum 18g `+usb`/`+upd2`/`+mpd2`:
                // - `0.00%` tax on `!d4_valid && !used_bitboard_d2` (`nm_p83`) and tight `b = 6..9` leaves!
                // - When `all_gap && cur_b >= 10`, run D2-only lookahead at ALL `d4_gap`.
                // - When `upper_sb_here` (`+usb`) or `upper_pd2_here` (`+upd2`), bypass the `!d4 && !d2` skip!
                let cur_d4_gap: i64 = if state.d4_valid {
                    4 * (cur_b as i64) - state.d4_scratch.total
                } else if state.completion_denom == 2 {
                    4 * (cur_b as i64) - 2 * state.completion_total
                } else {
                    i64::MAX
                };
                let mid_pd2_here = w6.w29_mid_pd2_at(code, cur_wt, cur_b, cur_d4_gap);
                let use_p84 = w6.w29_pow150_84 || upper_pd2_here || mid_pd2_here;
                if !upper_sb_here && !upper_pd2_here {
                    if !state.d4_valid && !state.used_bitboard_d2 {
                        if cur_b < 14 || (w6.w14_s23_skip_nod2 && !bb_paced_here) {
                            #[cfg(feature = "midtree_forensics")]
                            crate::midtree_forensics::record_s76_state(if cur_b < 10 {
                                1
                            } else {
                                2
                            });
                            return PruneDecision::Continue;
                        }
                    } else {
                        let low = code.max_row <= 6;
                        let bb76 = crate::protocols::w29_bb_fib64::Bb76::new(
                            low,
                            code.n,
                            w6.w29_bb_s76_fallback,
                            w6.w29_bb_s76_full,
                        );
                        let min_s70_gap = bb76.gap_floor(
                            w6.w12_s23_turbo || w6.w11_s23,
                            w6.w18_adaptive,
                            low,
                        );
                        if crate::protocols::w29_bb_fib64::blocked_at_s70_gap(
                            all_gap,
                            cur_b,
                            cur_d4_gap,
                            min_s70_gap,
                        ) {
                            #[cfg(feature = "midtree_forensics")]
                            crate::midtree_forensics::record_s76_state(if cur_b < 10 {
                                1
                            } else {
                                2
                            });
                            return PruneDecision::Continue;
                        }
                    }
                }
                state.sb_ran = true;
                #[cfg(feature = "midtree_forensics")]
                {
                    crate::midtree_forensics::record_s76_state(0);
                    state.mf_s76_active = true;
                    state.mf_s76_top6.clear();
                }

                let use_coset = config.use_coset_pruning && code.g > 0;
                let orig_best = *best;
                let saved_u_alive = state.u_alive_valid;
                let orig_vdeg = viable_deg_of_check(code, state, orig_best, saved_u_alive);
                let nw_top = code.n_words;
                // Wave 18.2 (`W18.2-S76-Fast`, `#804`/`#807`/`#810`): gate `d2_conj` strictly on `cur_d4_gap <= 8`
                // and cap candidates to `K = 6` when `w18_2_s76_fast` (`100%` W17.1/W18/W18.1 parity when `false`!).
                let fast_s76 = w6.w18_2_s76_fast;
                let use_w24b_psi = w6.w24b_s76_cliff > 0;
                let w24b_cliff: i64 = w6.w24b_s76_cliff as i64;
                let use_w25b_mono = w6.w25b_mono_psi > 0 && w6.w9_s18_cut;
                let mut custom_w25b = core::mem::MaybeUninit::<[u64; 49]>::uninit();
                let w25b_mono_tbl: &[u64; 49] = if use_w25b_mono {
                    let eff_s18_gap = if w6.w24a_s18_gap > 0 && code.max_row >= 7 {
                        w6.w24a_s18_gap as i64
                    } else if w6.w18_2_mid_gap && code.max_row == 8 {
                        20
                    } else if code.max_row <= 6 {
                        32
                    } else {
                        16
                    };
                    w25b_mono_table_ref(w6.w25b_mono_psi, eff_s18_gap, &mut custom_w25b)
                } else {
                    &POW_150
                };
                let wide_conj_w27 = w6.w27_p1_wide && w6.w27_p1_tjoin;
                let (d2_conj_here, conj_active) = if wide_conj_w27 {
                    let here =
                        d2_conj && (!fast_s76 || cur_d4_gap <= 8 || upper_sb_here) && nw_top <= 88;
                    let active = here
                        && (nw_top <= 48
                            || matches!(s46_sc.as_deref(), Some(sc) if sc.wide_conj.is_some()));
                    (here, active)
                } else {
                    let here = d2_conj
                        && (!fast_s76 || cur_d4_gap <= 8 || upper_sb_here)
                        && (!w6.w27_p1_wide || nw_top <= 48);
                    (here, here && nw_top <= 48)
                };
                let max_cand = if upper_sb_here {
                    6usize.min(MAX_CAND_S76)
                } else if fast_s76 {
                    6usize.min(MAX_CAND_CHECKS_S23)
                } else {
                    MAX_CAND_CHECKS_S23
                };
                // Wave 19 `W19-R2` (`Theorem A18.1`) + `W19-R3` (`Protocol S80`, `Cond W19-R3a`) + `W27-BR` (`R2-512`):
                let r2_active = (w6.w19_r2_transfer
                    || w6.w27_p1_tjoin
                    || w6.w29_rank4_hyperplane)
                    && state.d4_valid
                    && cur_b >= 10
                    && nw_top <= 48
                    && code.n <= 3072
                    && match s46_sc.as_mut() {
                        Some(sc46) => match sc46.r2.as_mut() {
                            Some(r2) => {
                                if r2.active_wide512
                                    && !(w6.w27_p1_tjoin || w6.w29_rank4_hyperplane)
                                {
                                    r2.publish_narrow(false);
                                }
                                if !r2.handoff_ready
                                    && cur_d4_gap
                                        <= if w6.w24b_s18_pace || w6.w25_pace_v2 {
                                            10
                                        } else {
                                            20
                                        }
                                {
                                    r2.build_fallback_handoff_w27(
                                        code,
                                        state,
                                        w6.w27_p1_tjoin || w6.w29_rank4_hyperplane,
                                    );
                                }
                                r2.w29_rank4_hyperplane = w6.w29_rank4_hyperplane;
                                let ok = r2.prepare(code);
                                if ok
                                    && (w6.w27_p1_tjoin || w6.w29_rank4_hyperplane)
                                    && (code.s87_active
                                        || code.a9_active
                                        || code.w25b_quotient.active
                                        || matches!(code.w29_bb_bank.as_deref(), Some(b) if !b.cuts.is_empty())
                                        || code.parity.even)
                                {
                                    r2.prepare_w27_globals(code, state);
                                }
                                ok
                            }
                            None => false,
                        },
                        None => false,
                    };
                let s80_min_b = if code.n <= 512 { 14usize } else { 12usize };
                let s80_enabled =
                    w6.w19_r3_s80 && cur_b >= s80_min_b && nw_top <= 48 && s18_sc.is_some();
                let mut s80_used = 0usize;
                let (parent_d4_ok, parent_n4) = w27_bs_parent_d4_info(
                    w6.w27_p2a_s86_warm && nw_top <= 88,
                    state,
                    nw_top,
                );
                let sf_active = w27_bs_sf_node(code, config, state, cur_wt, cur_b)
                    && w27_bs_prepare_sf(&mut s46_sc, code, state);
                let mut sf_probe_ordinal = 0usize;
                let enable_a9_s80 = w6.a9_a1b_hybrid && code.a9_active;
                // Wave 19.1 (`#880`/`#884`): gate `W19-S76-Fast2` strictly on `code.max_row >= 8`
                // (restoring `100.000%` `p_best_w182` node parity on `w <= 6` `bb_1440/2880`!).
                let fast_probe_w19 = w6.w19_s76_fast2 && code.max_row >= 8;
                // Wave 20 `W20-S85` (`S85-Det3`, `Cond W20-S85-MT`): frontier-task-local `dom/wdeg`
                // active strictly at `cur_wt >= state.wdeg_min_depth` (`nodes(T) == nodes(1)`!).
                let wdeg_active = w6.w20_s85_wdeg
                    && cur_wt >= (state.wdeg_min_depth as usize)
                    && state.wdeg.len() >= code.m;
                let max_wdeg_d = (minavail + 3).min(64);
                // Wave 20 `W20-S86` (`S86-2Stage`, `Cond W20-S86-1..2`) + Wave 27 `W27-P2a`/`W27-BS.2`:
                let s86_eff_gap = if w6.w27_p2a_s86_warm && state.d4_valid {
                    w27_bs_budget(code.parity.even, cur_wt, cur_b)
                        .map_or(i64::MAX, |eb| 4 * eb as i64 - state.d4_scratch.total)
                } else {
                    i64::MAX
                };
                let s86_w27_warm = w6.w27_p2a_s86_warm
                    && w6.w20_s86_2stage
                    && state.d4_valid
                    && cur_b >= 12
                    && s86_eff_gap <= 12
                    && nw_top <= 48
                    && code.max_row <= 10
                    && s18_sc.is_some();
                let s86_enabled = s86_w27_warm
                    || (w6.w20_s86_2stage
                        && cur_b >= 12
                        && cur_d4_gap <= 10
                        && (cur_wt & 1) == 0
                        && nw_top <= 48
                        && code.max_row <= 10
                        && s18_sc.is_some());
                let s86_rounds = if s86_w27_warm && s86_eff_gap <= 8 {
                    2usize
                } else {
                    3usize
                };

                // 1. Collect up to `K = 8` candidate checks (`orig_best` pinned in slot `0`).
                // Wave 18 `B3_S76_DefMRV` (`#751`): when `all_gap && (d4_valid || used_bitboard_d2)`,
                // widen to `d <= minavail + 2` ranked by `(b2_cnt, l3_cnt, l2_cnt, d, row)` (`0` extra probes!).
                let use_def_mrv = all_gap && (state.d4_valid || state.used_bitboard_d2);
                let use_s92 = w6.w22_s92_tie;
                let lp_s76_here =
                    w6.w29_lp_s76_w10 && crate::w6_flags::W6Flags::is_lp_w10_4cyc(code);
                let w25_short_rows = w6.w25_s76_v2 && (code.max_row < 9 || lp_s76_here);
                let w25_repair = if w25_short_rows
                    && (code.n <= 4096 || w6.w27_p1_wide)
                    && code.w25_nbhd.has_four_cycle
                {
                    code.w25_nbhd.local_repair_cost.as_slice()
                } else {
                    &[]
                };
                let max_cand_d = if use_def_mrv {
                    (minavail + 2).min(64)
                } else {
                    minavail.min(64)
                };
                let mut cand_keys: [S76Key; MAX_CAND_S76] = [(
                    u16::MAX,
                    u16::MAX,
                    u16::MAX,
                    u16::MAX,
                    std::cmp::Reverse(i64::MIN),
                    std::cmp::Reverse(i64::MIN),
                    u32::MAX,
                ); MAX_CAND_S76];
                let mut cand_rows = [0u32; MAX_CAND_S76];
                let mut cand_len = 0usize;
                let mut wdeg_rows = [0u32; 4];
                let mut wdeg_w = [0u64; 4];
                let mut wdeg_d = [1u64; 4];
                let mut wdeg_len = 0usize;
                let pin_orig = !w6.w27_p2a_s86_warm && orig_vdeg > 0 && orig_vdeg <= 64;
                let start_slot = if pin_orig {
                    cand_rows[0] = orig_best as u32;
                    cand_keys[0] = (
                        0,
                        0,
                        0,
                        0,
                        std::cmp::Reverse(i64::MAX),
                        std::cmp::Reverse(i64::MAX),
                        0,
                    );
                    cand_len = 1;
                    1usize
                } else {
                    0usize
                };
                let unsat_cnt = state.unsat_count;
                let has_d4 = state.d4_valid
                    && (w6.w27_p2a_s86_warm
                        || (!use_w24b_psi && !w6.w25_s76_v2)
                        || cur_d4_gap <= 16)
                    && state.d4_scratch.b0.len() >= code.n_words
                    && state.d4_scratch.b1.len() >= code.n_words
                    && state.d4_scratch.b2.len() >= code.n_words;
                let has_d2 = state.used_bitboard_d2;
                let hr_u16_on = code.has_u16_hr;
                let repair_on = !w25_repair.is_empty();
                let score_mode = S70ScoreMode {
                    def_mrv: use_def_mrv,
                    s92: use_s92,
                    short_rows: w25_short_rows,
                    has_d4,
                    has_d2,
                };
                let mut memo = S70DeltaMemo::new(&mut *state, use_s92, code.n);
                for idx in 0..unsat_cnt {
                    let row = unsafe { *memo.state.ids.get_unchecked(idx) as usize };
                    if start_slot == 1 && row == orig_best {
                        continue;
                    }
                    let d = if saved_u_alive {
                        viable_deg_of_check(code, memo.state, row, true)
                    } else {
                        live_deg_of_check(code, memo.state, row)
                    };
                    if d == 0 {
                        if wdeg_active {
                            let slot = &mut memo.state.wdeg[row];
                            *slot = slot.saturating_add(4);
                            memo.state.wdeg_dirty = true;
                        }
                        drop(memo);
                        #[cfg(test)]
                        assert!(state.s14_probe_hint.iter().all(|&v| v == u8::MAX));
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                    if wdeg_active && d <= max_wdeg_d {
                        let wv = unsafe { *memo.state.wdeg.get_unchecked(row) as u64 };
                        if wv > 1 {
                            let dv = d as u64;
                            let r_u32 = row as u32;
                            let mut pos = wdeg_len;
                            while pos > 0 {
                                let lhs = wv * wdeg_d[pos - 1];
                                let rhs = wdeg_w[pos - 1] * dv;
                                let better = lhs > rhs
                                    || (lhs == rhs
                                        && (dv < wdeg_d[pos - 1]
                                            || (dv == wdeg_d[pos - 1]
                                                && r_u32 < wdeg_rows[pos - 1])));
                                if !better {
                                    break;
                                }
                                if pos < 4 {
                                    wdeg_rows[pos] = wdeg_rows[pos - 1];
                                    wdeg_w[pos] = wdeg_w[pos - 1];
                                    wdeg_d[pos] = wdeg_d[pos - 1];
                                }
                                pos -= 1;
                            }
                            if pos < 4 {
                                wdeg_rows[pos] = r_u32;
                                wdeg_w[pos] = wv;
                                wdeg_d[pos] = dv;
                                if wdeg_len < 4 {
                                    wdeg_len += 1;
                                }
                            }
                        }
                    }
                    if d > max_cand_d {
                        continue;
                    }
                    let mut score = S70RowScore::new();
                    if use_def_mrv || use_s92 {
                        if code.single_word_checks {
                            let mut av = memo.state.avail_word(code, row);
                            while av != 0 {
                                let bi = av.trailing_zeros() as usize;
                                av &= av - 1;
                                let q = if hr_u16_on {
                                    code.hr_u16(row)[bi] as usize
                                } else {
                                    code.hr(row)[bi] as usize
                                };
                                if saved_u_alive
                                    && memo.state.u_alive[q >> 6] & (1u64 << (q & 63)) == 0
                                {
                                    continue;
                                }
                                let load = score_mode.load(memo.state, q);
                                score.add_site(&mut memo, score_mode, q, load, |state| {
                                    s70_packed_delta(code, state, q, repair_on)
                                });
                            }
                        } else {
                            s70_multi_def(
                                code,
                                &mut memo,
                                row,
                                saved_u_alive,
                                score_mode,
                                &mut score,
                            );
                        }
                    }

                    let row_tie = if w6.w27_p2a_s86_warm {
                        if row == orig_best {
                            0u32
                        } else {
                            (row + 1) as u32
                        }
                    } else {
                        row as u32
                    };
                    let key: S76Key = score.key(d, row_tie);
                    if cand_len < max_cand {
                        let mut pos = cand_len;
                        while pos > start_slot && key < cand_keys[pos - 1] {
                            cand_keys[pos] = cand_keys[pos - 1];
                            cand_rows[pos] = cand_rows[pos - 1];
                            pos -= 1;
                        }
                        cand_keys[pos] = key;
                        cand_rows[pos] = row as u32;
                        cand_len += 1;
                    } else if key < cand_keys[max_cand - 1] {
                        let mut pos = max_cand - 1;
                        while pos > start_slot && key < cand_keys[pos - 1] {
                            cand_keys[pos] = cand_keys[pos - 1];
                            cand_rows[pos] = cand_rows[pos - 1];
                            pos -= 1;
                        }
                        cand_keys[pos] = key;
                        cand_rows[pos] = row as u32;
                    }
                }
                drop(memo);
                #[cfg(test)]
                assert!(state.s14_probe_hint.iter().all(|&v| v == u8::MAX));
                // Wave 20 `W20-S85`: append up to `2` highest-`wdeg[row]/d` conflict checks (`d <= minavail + 3`).
                let cand_cap = if upper_sb_here {
                    max_cand
                } else {
                    MAX_CAND_CHECKS_S23
                };
                if wdeg_active && wdeg_len > 0 {
                    let mut added = 0usize;
                    for wi in 0..wdeg_len {
                        if added >= 2 || cand_len >= cand_cap {
                            break;
                        }
                        let r_u32 = wdeg_rows[wi];
                        let mut dup = false;
                        for ci in 0..cand_len {
                            if cand_rows[ci] == r_u32 {
                                dup = true;
                                break;
                            }
                        }
                        if !dup {
                            cand_rows[cand_len] = r_u32;
                            cand_keys[cand_len] = (
                                u16::MAX,
                                u16::MAX,
                                u16::MAX,
                                u16::MAX,
                                std::cmp::Reverse(i64::MIN),
                                std::cmp::Reverse(i64::MIN),
                                u32::MAX - 1,
                            );
                            cand_len += 1;
                            added += 1;
                        }
                    }
                }
                // Wave 29 `W29-R1` (`#627/#655`) & Addendum 18g `+usb` (`#905` §2.3): inject top-2 `y*`
                // unsatisfied checks under `+usb` (`K_SB = 6`), or `max_y_unsat_row` under `W29-R1`!
                if upper_sb_here {
                    unsafe {
                        self::s70_upper_rows(
                            code,
                            state,
                            minavail,
                            (max_cand + 2).min(MAX_CAND_S76),
                            &mut cand_rows,
                            &mut cand_keys,
                            &mut cand_len,
                        );
                    }
                } else if (w6.w29_pp1_active_for(code) || mid_lp_here)
                    && cand_len < MAX_CAND_CHECKS_S23
                {
                    unsafe {
                        self::s70_pp1_row(
                            code,
                            state,
                            minavail,
                            &mut cand_rows,
                            &mut cand_keys,
                            &mut cand_len,
                        );
                    }
                }

                // 2. Deduplicated D2-only probe loop (`Cond S70-1..3`, `Cond S76-1..2`).
                let mut probed = PushBuf::<(u32, bool, i64), MAX_PROBED_CACHE_S23>::new();
                let mut probed_gap2_q20 = PushBuf::<i64, MAX_PROBED_CACHE_S23>::new();
                let mut probed_len = 0usize;
                let track_hints = w6.w29_s76_failfirst && !upper_sb_here;
                let mut best_hints = crate::state::S76OrderHints::default();
                let mut dead_sites = PushBuf::<u32, MAX_PROBED_CACHE_S23>::new();
                let mut dead_len = 0usize;
                let mut row_stack = PushBuf::<u32, 64>::new();
                let mut found_witness: Option<Witness> = None;
                let mut all_dead_prune = false;
                let mut hit_surv1 = false;

                let mut u_all = WordPrefix::<88>::new();
                let mut f1_all = WordPrefix::<88>::new();
                let mut u_chk = WordPrefix::<88>::new();
                let mut f1_chk = WordPrefix::<88>::new();
                let mut u_br = WordPrefix::<88>::new();
                let mut f1_br = WordPrefix::<88>::new();
                let mut have_conj = false;
                let mut w25_folded_checks = 0usize;
                if conj_active {
                    u_all.set_from(&state.free_mask[..nw_top]);
                    f1_all.reset_with(nw_top, |_| 0);
                }
                // Wave 25 `#08 §4` (`w25_parent_d2_proj`) + Wave 27 `W27-Y` (`nw_top in 49..=88` `wide_d2_proj`):
                let use_parent_d2_proj = w6.w25_parent_d2_proj
                    && state.used_bitboard_d2
                    && state.completion_denom == 2
                    && state.load_ge1.len() >= nw_top
                    && state.load_ge2.len() >= nw_top
                    && (nw_top <= 48
                        || (w6.w27_p1_wide
                            && nw_top <= 88
                            && s46_sc
                                .as_deref()
                                .and_then(|sc46| sc46.wide_d2_proj.as_deref())
                                .is_some()));
                let mut parent_ge1 = WordPrefix::<48>::new();
                let mut parent_ge2 = WordPrefix::<48>::new();
                let parent_d2_tot = state.completion_total;
                if use_parent_d2_proj {
                    if nw_top <= 48 {
                        parent_ge1.set_from(&state.load_ge1[..nw_top]);
                        parent_ge2.set_from(&state.load_ge2[..nw_top]);
                    } else if let Some(wp) = s46_sc
                        .as_deref_mut()
                        .and_then(|sc46| sc46.wide_d2_proj.as_deref_mut())
                    {
                        wp[0][..nw_top].copy_from_slice(&state.load_ge1[..nw_top]);
                        wp[1][..nw_top].copy_from_slice(&state.load_ge2[..nw_top]);
                    }
                }

                let mut best_row = orig_best;
                let mut best_surv = orig_vdeg;
                let mut best_key: (u64, usize, usize) = (u64::MAX, orig_vdeg, 0usize);
                let mut s86_top_rows = [0usize; 2];
                let mut s86_top_keys = [(u64::MAX, usize::MAX, usize::MAX); 2];
                let mut s86_top_len = 0usize;
                let mut pp_child_probes = 0usize;

                's70_cand: for ci in 0..cand_len {
                    let r = cand_rows[ci] as usize;
                    row_stack.clear();
                    let mut stack_len = 0usize;
                    let mut check_complete = true;
                    if code.single_word_checks {
                        let mut av = state.avail_word(code, r);
                        if code.has_u16_hr {
                            let hr = code.hr_u16(r);
                            while av != 0 {
                                let bi = av.trailing_zeros() as usize;
                                av &= av - 1;
                                let q = unsafe { *hr.get_unchecked(bi) as usize };
                                if saved_u_alive
                                    && ((unsafe { *state.u_alive.get_unchecked(q >> 6) }
                                        >> (q & 63))
                                        & 1)
                                        == 0
                                {
                                    continue;
                                }
                                if stack_len < 64 {
                                    row_stack.push(q as u32);
                                    stack_len += 1;
                                } else {
                                    check_complete = false;
                                }
                            }
                        } else {
                            let hr = code.hr(r);
                            while av != 0 {
                                let bi = av.trailing_zeros() as usize;
                                av &= av - 1;
                                let q = unsafe { *hr.get_unchecked(bi) as usize };
                                if saved_u_alive
                                    && ((unsafe { *state.u_alive.get_unchecked(q >> 6) }
                                        >> (q & 63))
                                        & 1)
                                        == 0
                                {
                                    continue;
                                }
                                if stack_len < 64 {
                                    row_stack.push(q as u32);
                                    stack_len += 1;
                                } else {
                                    check_complete = false;
                                }
                            }
                        }
                    } else {
                        s70_multi_row(
                            code,
                            state,
                            r,
                            saved_u_alive,
                            &mut row_stack,
                            &mut stack_len,
                            &mut check_complete,
                        );
                    }

                    let mut surv = 0usize;
                    let mut sum_pow150 = 0u64;
                    let mut chk_hint_sites = [0u32; 10];
                    let mut chk_hint_g2 = [i32::MAX; 10];
                    let mut chk_hint_live_mask = 0u16;
                    let mut chk_hint_len = 0u8;
                    #[cfg(feature = "midtree_forensics")]
                    let mf_cap = crate::midtree_forensics::need_s76_top6_capture(cur_wt, cur_b)
                        && state.mf_s76_top6.len() < 6;
                    #[cfg(feature = "midtree_forensics")]
                    let mut mf_g2: Vec<i64> = Vec::new();
                    let mut have_chk_op = false;
                    let tie_r = if r == orig_best { 0usize } else { r + 1 };
                    // Wave 19 `W19-S76-Fast2` Component A (`S76-BB`, `Cond W19-S76-1..3`) +
                    // Wave 25 `#02` (`w25_folded_checks >= 2` + `Cond W25-R2-CacheConj` cache-fold fix!) +
                    // Addendum 18g `+usb`: never early-abort the first 2 checks so `F0`/`F1` conjunction runs!
                    let use_s76_bb = fast_probe_w19
                        && best_key.0 < u64::MAX
                        && (!upper_sb_here || ci >= 2)
                        && (!d2_conj_here
                            || (w25_short_rows && conj_active && w25_folded_checks >= 2));

                    let mut misses = PushBuf::<u32, 64>::new();
                    let eval_list: &[u32] = if use_s76_bb {
                        for &site in &row_stack[..stack_len] {
                            let s = site as usize;
                            if state.is_forbidden(s) {
                                continue;
                            }
                            let hint = unsafe { *state.s14_probe_hint.get_unchecked(s) } as usize;
                            match s70_cached_hit(
                                site,
                                hint,
                                probed.as_slice(),
                                upper_sb_here.then_some(probed_gap2_q20.as_slice()),
                                use_w25b_mono.then_some(w25b_mono_tbl),
                                use_w24b_psi.then_some(w24b_cliff),
                                use_p84,
                                track_hints,
                                conj_active,
                                nw_top,
                                s46_sc.as_deref(),
                                &mut surv,
                                &mut sum_pow150,
                                &mut chk_hint_sites,
                                &mut chk_hint_g2,
                                &mut chk_hint_live_mask,
                                &mut chk_hint_len,
                                &mut u_chk,
                                &mut f1_chk,
                                &mut have_chk_op,
                                &mut check_complete,
                            ) {
                                Some(Some(g2)) => {
                                    #[cfg(feature = "midtree_forensics")]
                                    if mf_cap {
                                        mf_g2.push(g2);
                                    }
                                    #[cfg(not(feature = "midtree_forensics"))]
                                    let _ = g2;
                                    if surv >= 1 && (sum_pow150, surv, tie_r) > best_key {
                                        continue 's70_cand;
                                    }
                                }
                                Some(None) => {}
                                None => misses.push(site),
                            }
                        }
                        misses.as_slice()
                    } else {
                        &row_stack[..stack_len]
                    };
                    let eval_len = eval_list.len();

                    // Wave 25 `T1-3` (`Cond W25-S9-3`): hoist common-parent rollback marks across probe batch!
                    let p_blk = state.trail_mark();
                    let p_sel = state.select_mark();
                    let saved_exact_wt = state.s12_exact_wt;
                    for ei in 0..eval_len {
                        let s_u32 = eval_list[ei];
                        let s = s_u32 as usize;
                        if state.is_forbidden(s) {
                            continue;
                        }
                        if !use_s76_bb {
                            let hint = unsafe { *state.s14_probe_hint.get_unchecked(s) } as usize;
                            if let Some(live_g2) = s70_cached_hit(
                                s_u32,
                                hint,
                                probed.as_slice(),
                                upper_sb_here.then_some(probed_gap2_q20.as_slice()),
                                use_w25b_mono.then_some(w25b_mono_tbl),
                                use_w24b_psi.then_some(w24b_cliff),
                                use_p84,
                                track_hints,
                                conj_active,
                                nw_top,
                                s46_sc.as_deref(),
                                &mut surv,
                                &mut sum_pow150,
                                &mut chk_hint_sites,
                                &mut chk_hint_g2,
                                &mut chk_hint_live_mask,
                                &mut chk_hint_len,
                                &mut u_chk,
                                &mut f1_chk,
                                &mut have_chk_op,
                                &mut check_complete,
                            ) {
                                #[cfg(feature = "midtree_forensics")]
                                if let Some(g2) = live_g2 {
                                    if mf_cap {
                                        mf_g2.push(g2);
                                    }
                                }
                                #[cfg(not(feature = "midtree_forensics"))]
                                let _ = live_g2;
                                continue;
                            }
                        }

                        // Tentative `x_s = 1` probe (`Cond S70-1/2`, `Cond S76-1`, `Cond W19-S76-4a`, `Cond W20-S87-1..9`).
                        state.block_site(code, s);
                        state.flip_add(code, s, use_coset);
                        let mut p_wt = cur_wt + 1;
                        let mut p_b = cur_b - 1;
                        let mut alive = true;
                        let mut child_g2 = (2 * p_b) as i64;
                        let mut probe_ran_d2 = false;
                        let mut probe_d2_gap = i64::MAX;
                        let mut d2_lb_q20 = 0i64;
                        let mut lp_lb_q20 = 0i64;

                        if state.bad > 0 {
                            alive = false;
                        } else if state.sw == 0 {
                            // Cond S70-1 (CRITICAL): if `sw == 0` at weight <= W, return Witness if nontrivial,
                            // else treat probe as ALIVE (NEVER mark `s` as `fl_dead`!).
                            if code.is_nontrivial_fast(
                                state.selected.words(),
                                &state.selected_list,
                            ) && code.stab_basis.is_nontrivial_words(state.selected.words())
                            {
                                let sup = state.selected.support();
                                found_witness = Some(Witness {
                                    weight: sup.len(),
                                    support: sup,
                                });
                            }
                        } else {
                            if w6.w28_r3b_coset
                                && code.w28_comp.active
                                && !a11::check_w28_comp_coset(code, state, s)
                            {
                                alive = false;
                            }
                            if alive
                                && (w6.w9_a11_2g || w6.w11_a2_span)
                                && code.a11_active
                                && !code.a11_v2_mode
                                && !a11::on_push_site(code, state, s, w6.w9_a11_chain)
                            {
                                alive = false;
                            }
                            if alive {
                                match probe_incremental_s1a(
                                    code,
                                    state,
                                    s,
                                    true,
                                    false,
                                    p_blk,
                                    &mut p_wt,
                                    &mut p_b,
                                    use_coset,
                                ) {
                                    PruneDecision::Continue => {}
                                    PruneDecision::Prune(_) => {
                                        // Cond S70-1: if `probe_incremental_s1a` hit trivial `sw == 0`, keep ALIVE!
                                        if !s70_keep_on_s1a_prune(state.sw == 0, state.bad == 0) {
                                            alive = false;
                                        }
                                    }
                                    PruneDecision::Witness(wit) => found_witness = Some(wit),
                                }
                                if alive
                                    && found_witness.is_none()
                                    && state.sw > 0
                                    && w6.w28_r3b_coset
                                    && code.w28_comp.active
                                    && state.selected_list.len() > p_sel + 1
                                {
                                    let end_sel = state.selected_list.len();
                                    for idx in (p_sel + 1)..end_sel {
                                        let forced_v = state.selected_list[idx] as usize;
                                        if !a11::check_w28_comp_coset(code, state, forced_v) {
                                            alive = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        // Wave 20 `W20-S87` (`Cond W20-S87-1..9`, post-`sw == 0`): O(M) parity DP inside probe
                        // BEFORE `D2` so any budget shrink `p_b` tightens `probe_dual_prune_fast_inline`!
                        if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && w6.w20_s87_parity
                            && code.s87_active
                            && (w6.w21_clean_cpu || code.s87_ker_len > 1)
                        {
                            if matches!(
                                s18_tightker::s87_eval_node_or_probe(
                                    code,
                                    state,
                                    p_wt,
                                    &mut p_b,
                                    false,
                                    false,
                                    w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin,
                                ),
                                PruneDecision::Prune(_)
                            ) {
                                alive = false;
                            }
                        } else if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && !code.s87_active
                            && code.a9_active
                            && w6.a9_a1b_hybrid
                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                        {
                            if matches!(
                                s18_tightker::a9_eval_node_w27(
                                    code, state, p_wt, &mut p_b, false, false,
                                ),
                                PruneDecision::Prune(_)
                            ) {
                                alive = false;
                            }
                        }

                        // Wave 29 BB-Track #5 (`+bbbr`): pre-`D2` `FibQuot64` child-probe pruner (honoring `Cond S70-1` `sw > 0`).
                        let bb_s76 = w6.w29_bb_branch && code.w29_fib64.is_some();
                        if bb_s76
                            && s70_bb_candidate(alive, found_witness.is_none(), state.sw > 0)
                            && bb_pre_state(code, state, p_wt, &mut p_b)
                        {
                            alive = false;
                        }

                        if parent_d4_ok && alive && found_witness.is_none() && state.sw > 0 {
                            alive = w27_parent_d4_child_step(
                                code, state, nw_top, parent_n4, p_blk, p_sel, p_wt, p_b, None,
                            );
                        }

                        // Wave 29 `#719/#721` (`+prepp1`): `~150 ns` zero-pivot `screen_report` BEFORE child `D2`
                        // (`u_br` is NOT touched here — deferred `W29PreScreen` is applied right after `u_br` init!).
                        let mut pre_pp1: Option<crate::protocols::w29_pp1_simplex::W29PreScreen> =
                            None;
                        if ((w6.w29_pre_d2_screen && w6.w29_pp1_active_for(code)) || mid_lp_here)
                            && !parent_d4_ok
                            && alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && state
                                .w29_pp1
                                .as_ref()
                                .is_some_and(|sc| sc.has_warm_slot(state.frames.len(), code))
                        {
                            s70_pre_pp1(
                                code,
                                state,
                                p_wt,
                                p_b,
                                conj_active,
                                &mut alive,
                                &mut pre_pp1,
                            );
                        }

                        // Wave 25 `#08 §4` (`w25_parent_d2_proj` + `#203`) + Wave 27 `W27-Y` (`wide_d2_proj`):
                        // prune-only parent-`D2` linear projection (`P' = P - sum_{v in delta_S1} a_v > 2*p_b`).
                        if alive && found_witness.is_none() && state.sw > 0 && use_parent_d2_proj {
                            let mut used_a = 0i64;
                            if nw_top <= 48 {
                                for &v_u32 in &state.selected_list[p_sel..] {
                                    let v = v_u32 as usize;
                                    let vw = v >> 6;
                                    if vw < nw_top {
                                        let vb = v & 63;
                                        used_a += ((parent_ge1[vw] >> vb) & 1) as i64
                                            + ((parent_ge2[vw] >> vb) & 1) as i64;
                                    }
                                }
                            } else if let Some(wp) = s46_sc
                                .as_deref()
                                .and_then(|sc46| sc46.wide_d2_proj.as_deref())
                            {
                                for &v_u32 in &state.selected_list[p_sel..] {
                                    let v = v_u32 as usize;
                                    let vw = v >> 6;
                                    if vw < nw_top {
                                        let vb = v & 63;
                                        used_a += ((wp[0][vw] >> vb) & 1) as i64
                                            + ((wp[1][vw] >> vb) & 1) as i64;
                                    }
                                }
                            }
                            let p_rem = parent_d2_tot - used_a;
                            if p_rem > 2 * (p_b as i64) {
                                alive = false;
                            }
                        }

                        let mut bb_pair_ready = false;
                        if alive && found_witness.is_none() && state.sw > 0 {
                            let saved_pd2_mode = state.probe_d2_mode;
                            if upper_pd2_here {
                                state.probe_d2_mode = 1;
                            } else if bb_paced_here {
                                state.probe_d2_mode = 5;
                            } else if mid_pd2_here {
                                state.probe_d2_mode = 4;
                            }
                            let mut even_called = false;
                            let pd2_res = if bb_paired {
                                p0::probe_dual_prune_fast_inline_report::<ALLOW_DW40>(
                                    code,
                                    config,
                                    state,
                                    p_b,
                                    fast_probe_w19,
                                    isa_level,
                                    &mut even_called,
                                )
                            } else {
                                p0::probe_dual_prune_fast_inline::<ALLOW_DW40>(
                                    code,
                                    config,
                                    state,
                                    p_b,
                                    fast_probe_w19,
                                    isa_level,
                                )
                            };
                            state.probe_d2_mode = saved_pd2_mode;
                            match pd2_res {
                                None => alive = false,
                                Some((d2_gap, _, ran_d2)) => {
                                    // `#203`: NEVER clamp `child_g2` by `p_proj_gap` (`w25_parent_d2_proj` is prune-only)!
                                    child_g2 = d2_gap.max(0);
                                    probe_ran_d2 = ran_d2;
                                    probe_d2_gap = d2_gap;
                                    bb_pair_ready = bb_paired && ran_d2 && even_called;
                                    if upper_sb_here && ran_d2 && (!bb_paired || bb_pair_ready) {
                                        d2_lb_q20 = (state.completion_total.max(0)
                                            * crate::protocols::w29_pp1_simplex::Q_CERT)
                                            / 2;
                                    }
                                }
                            }
                        }

                        // Wave 29 PP-Track #2 (`+pp2branch`): bounded fresh-child `PP-MultiMoat(D2)` (`6` pairs,
                        // `<= 24` probes/node, `p_wt >= 5`) tightening `child_g2`, harvesting dead literals, & narrowing `u_br`!
                        let mut pp_child_has_dead = false;
                        if w6.w29_pp2_branch
                            && alive
                            && found_witness.is_none()
                            && state.sw >= 2
                            && probe_ran_d2
                            && p_wt >= 5
                            && pp_child_probes < 24
                            && probe_d2_gap <= if code.max_row <= 6 { 48 } else { 32 }
                        {
                            if let Some(fams) = pp_moat {
                                let pnw = fams.nw;
                                if state.free_mask.len() >= pnw
                                    && state.load_ge1.len() >= pnw
                                    && state.load_ge2.len() >= pnw
                                    && state.syndrome.len() >= code.m_words
                                    && state.completion_total >= 0
                                {
                                    pp_child_probes += 1;
                                    let child_mismatch =
                                        code.parity.even && ((p_wt ^ p_b) & 1) != 0;
                                    if child_mismatch && p_b == 0 {
                                        alive = false;
                                    } else {
                                        let eff_p_b = p_b - usize::from(child_mismatch);
                                        let allow_lock_child =
                                            !w6.w29_pp_moat_nolock && conj_active;
                                        let mut scratch = state
                                            .w29_pp_moat
                                            .take()
                                            .unwrap_or_else(|| {
                                                Box::new(crate::protocols::w29_pp_moat::PpMoatScratch::new(
                                                    fams,
                                                ))
                                            });
                                        scratch.fill_terminals_from_syndrome(
                                            &state.syndrome,
                                            code.m,
                                        );
                                        let terms = std::mem::take(&mut scratch.terminals);
                                        let view = crate::protocols::w29_pp_moat::View {
                                            free: &state.free_mask[..pnw],
                                            alive: None,
                                            terminals: &terms,
                                            lo: &state.load_ge1[..pnw],
                                            hi: &state.load_ge2[..pnw],
                                            top: &[],
                                            total: state.completion_total as u32,
                                            eff_b: eff_p_b as u32,
                                        };
                                        let child_s87_opt = if w6.w29_pp2_s87 {
                                            Some(crate::protocols::w29_pp_moat::PpS87Query {
                                                s87_syn: (state.s87_syn & 0xFFFF) as u16,
                                                exact: false,
                                                parity: if code.parity.even {
                                                    Some((p_wt & 1) as u32)
                                                } else {
                                                    None
                                                },
                                                compute_locks: allow_lock_child,
                                            })
                                        } else {
                                            None
                                        };
                                        let dec_pp = crate::protocols::w29_pp_moat::run_pp_multimoat_d2_with_s87(
                                            fams,
                                            &view,
                                            &mut scratch,
                                            crate::protocols::w29_pp_moat::Grid::EvenWorkingCapacity,
                                            6,
                                            child_s87_opt,
                                        );
                                        scratch.terminals = terms;
                                        match dec_pp {
                                            crate::protocols::w29_pp_moat::Decision::BasePrune
                                            | crate::protocols::w29_pp_moat::Decision::OddConflict
                                            | crate::protocols::w29_pp_moat::Decision::PackedPrune => {
                                                alive = false;
                                            }
                                            crate::protocols::w29_pp_moat::Decision::Keep => {
                                                let c = 4i64;
                                                let total_ticks = 2 * state.completion_total.max(0)
                                                    + (scratch.dual as i64);
                                                let slack =
                                                    (c * (eff_p_b as i64) - total_ticks).max(0);
                                                let moat_g2 = (2 * slack + c - 1) / c;
                                                child_g2 = child_g2.min(moat_g2);
                                                pp_child_has_dead =
                                                    allow_lock_child && !scratch.dead.is_empty();
                                            }
                                        }
                                        state.w29_pp_moat = Some(scratch);
                                    }
                                }
                            }
                        }

                        // Wave 27 `W27-AW` (`Theorem W27-AW.1`, `2A`): Child `S87 × D2` 5-bin intra-group
                        // pair-sum pruner, child budget shrinker, & `child_g2` tightener before `u_br`/`R2`/`SF`!
                        let p_b_before_child_d2 = p_b;
                        if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && probe_ran_d2
                            && state.completion_total > 0
                            && probe_d2_gap <= 12
                            && code.s87_active
                            && w6.w20_s87_parity
                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                        {
                            match s18_tightker::s87_child_d2_from_node(code, state, p_wt, p_b) {
                                None => alive = false,
                                Some((cap, s87_g2)) => {
                                    child_g2 = child_g2.min(s87_g2);
                                    if cap < p_b {
                                        p_b = cap;
                                        probe_d2_gap = 2 * (p_b as i64) - state.completion_total;
                                        if probe_d2_gap < 0 {
                                            alive = false;
                                        } else {
                                            child_g2 = child_g2.min(probe_d2_gap);
                                        }
                                    }
                                }
                            }
                        } else if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && probe_ran_d2
                            && state.completion_total > 0
                            && probe_d2_gap <= 12
                            && !code.s87_active
                            && code.a9_active
                            && w6.a9_a1b_hybrid
                            && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                        {
                            match s18_tightker::a9_child_d2_from_node(code, state, p_wt, p_b) {
                                None => alive = false,
                                Some((cap, a9_g2)) => {
                                    child_g2 = child_g2.min(a9_g2);
                                    if cap < p_b {
                                        p_b = cap;
                                        probe_d2_gap = 2 * (p_b as i64) - state.completion_total;
                                        if probe_d2_gap < 0 {
                                            alive = false;
                                        } else {
                                            child_g2 = child_g2.min(probe_d2_gap);
                                        }
                                    }
                                }
                            }
                        }

                        // Wave 29 BB-Track #5 (`+bbbr`): post-`D2` `FibQuot64` child pricing & multi-site-safe `zero_fibers`!
                        // Keeps physical `probe_d2_gap` untouched for `load_ge2`/`load_ge1` `u_br` init below.
                        let mut bb_zero_fibers = 0u64;
                        if bb_s76
                            && s70_bb_candidate(alive, found_witness.is_none(), state.sw > 0)
                            && probe_ran_d2
                            && state.completion_total > 0
                            && probe_d2_gap <= 14
                        {
                            match bb_post_state(code, state, p_wt, p_b) {
                                None => alive = false,
                                Some(r) => {
                                    child_g2 = child_g2.min(r.g2);
                                    bb_zero_fibers = r.zero_fibers;
                                    if r.cap < p_b {
                                        p_b = r.cap;
                                        state.s12_exact_wt = false;
                                        probe_d2_gap = 2 * (p_b as i64) - state.completion_total;
                                        if probe_d2_gap < 0 {
                                            alive = false;
                                        } else {
                                            child_g2 = child_g2.min(probe_d2_gap);
                                        }
                                    }
                                }
                            }
                        }

                        // Initialize conservative `u_br` from `state.free_mask` + `D2` (`Cond S76-2`) BEFORE
                        // `W19-R2` and `W19-R3` (`S80`) narrow it; OR `selected_list[p_sel..]` AFTER all intersections!
                        if conj_active && alive && found_witness.is_none() {
                            f1_br.reset_with(nw_top, |_| 0);
                            if probe_ran_d2 && probe_d2_gap == 0 {
                                u_br.reset_with(nw_top, |w| unsafe {
                                    *state.free_mask.get_unchecked(w)
                                        & *state.load_ge2.get_unchecked(w)
                                });
                            } else if probe_ran_d2 && probe_d2_gap == 1 {
                                u_br.reset_with(nw_top, |w| unsafe {
                                    *state.free_mask.get_unchecked(w)
                                        & *state.load_ge1.get_unchecked(w)
                                });
                            } else {
                                u_br.set_from(&state.free_mask[..nw_top]);
                            }
                            if pp_child_has_dead {
                                if let Some(ref sc_pp) = state.w29_pp_moat {
                                    for &q_u16 in &sc_pp.dead {
                                        let q = q_u16 as usize;
                                        let qw = q >> 6;
                                        if qw < nw_top {
                                            u_br[qw] &= !(1u64 << (q & 63));
                                        }
                                    }
                                }
                            }
                            if bb_zero_fibers != 0 {
                                if let Some(f) = code.w29_fib64.as_deref() {
                                    crate::protocols::w29_bb_fib64::fib64_clear_zero(
                                        f,
                                        bb_zero_fibers,
                                        &mut u_br[..nw_top],
                                    );
                                }
                            }
                        }

                        if parent_d4_ok
                            && !r2_active
                            && (conj_active || p_b < p_b_before_child_d2)
                            && alive
                            && found_witness.is_none()
                            && state.sw > 0
                        {
                            let branch_words = if conj_active {
                                Some(&mut u_br[..nw_top])
                            } else {
                                None
                            };
                            alive = w27_parent_d4_child_step(
                                code,
                                state,
                                nw_top,
                                parent_n4,
                                p_blk,
                                p_sel,
                                p_wt,
                                p_b,
                                branch_words,
                            );
                        } else if !parent_d4_ok
                            && (w6.w29_pp1_active_for(code)
                                || (mid_lp_here && conj_active && pre_pp1.is_some()))
                            && alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && (mid_lp_here || probe_d2_gap <= 18 || pre_pp1.is_some())
                            && state
                                .w29_pp1
                                .as_ref()
                                .is_some_and(|sc| sc.has_warm_slot(state.frames.len(), code))
                        {
                            s70_paced_pp1(
                                code,
                                w6,
                                state,
                                nw_top,
                                p_wt,
                                p_b,
                                p_b_before_child_d2,
                                probe_d2_gap,
                                conj_active,
                                pre_pp1,
                                &mut u_br,
                                &mut alive,
                                &mut child_g2,
                                mid_lp_here,
                                !mid_lp_here,
                            );
                        }
                        if upper_sb_here
                            && (!bb_paired || bb_pair_ready)
                            && alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && crate::w6_flags::pp1_warm_here(code, state)
                        {
                            s70_upper_sb(
                                code,
                                w6,
                                state,
                                nw_top,
                                cur_wt,
                                p_wt,
                                p_b,
                                conj_active,
                                &mut u_br,
                                &mut alive,
                                &mut lp_lb_q20,
                            );
                        } else if upper_lp_here
                            && !upper_sb_here
                            && alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && crate::w6_flags::pp1_warm_here(code, state)
                        {
                            // Addendum 18g `+ulp` (`wt = 9..10`): zero-pivot screen for prunes & `u_br` ONLY
                            // (NEVER mutates `D2`'s `child_g2`!).
                            s70_upper_lp(
                                code,
                                w6,
                                state,
                                nw_top,
                                p_wt,
                                p_b,
                                conj_active,
                                &mut u_br,
                                &mut alive,
                            );
                        }

                        // Wave 19 `W19-R2` (`Theorem A18.1`, `Cond W19-R2a/b/c`): `~150 ns` zero-Gauss probe transfer!
                        let mut probe_g4_r2 = i64::MAX;
                        if alive && found_witness.is_none() && state.sw > 0 && r2_active {
                            if let Some(ref mut sc46) = s46_sc {
                                if let Some(ref mut r2) = sc46.r2 {
                                    match r2.probe_transfer(
                                        code,
                                        state,
                                        p_blk,
                                        p_sel,
                                        p_wt,
                                        p_b,
                                        nw_top,
                                        conj_active,
                                        w6.w27_p1_tjoin,
                                        &mut u_br,
                                    ) {
                                        None => alive = false,
                                        Some(g4) => probe_g4_r2 = g4,
                                    }
                                }
                            }
                        }

                        // Wave 27 `W27-P2c` + `W27-BS.1`: Child-Conditioned `B_2` `ShortForest` (`<= 24` probes/node)!
                        if sf_active && alive && found_witness.is_none() && state.sw > 0 {
                            match w27_bs_assess_sf(
                                &mut s46_sc,
                                &mut sf_probe_ordinal,
                                code,
                                state,
                                p_sel,
                                p_wt,
                                p_b,
                                probe_ran_d2,
                            ) {
                                None => alive = false,
                                Some(q) if q > 0 => {
                                    if let Some(rb) = w27_bs_budget(code.parity.even, p_wt, p_b) {
                                        let sf_g2 = 2 * rb as i64 - q.div_euclid(2);
                                        child_g2 = child_g2.min(sf_g2.max(0));
                                    }
                                }
                                Some(_) => {}
                            }
                        }

                        // Wave 19 `W19-R3` (`Protocol S80`, `Cond W19-R3a/b/d`): `g4_r2`-radar-guided sparse-`D2`
                        // `PROBE_1R` sniper (`<= 6`/node, NEVER warm-started from dense `(b0_p, b1_p, b2_p)`!).
                        if alive
                            && found_witness.is_none()
                            && state.sw > 0
                            && s80_enabled
                            && probe_ran_d2
                            && s80_used < 6
                        {
                            s70_sniper(
                                code,
                                config,
                                state,
                                &mut s18_sc,
                                nw_top,
                                p_wt,
                                p_b,
                                r2_active,
                                probe_g4_r2,
                                probe_d2_gap,
                                conj_active,
                                enable_a9_s80,
                                isa_level,
                                &mut s80_used,
                                &mut u_br,
                                &mut alive,
                                &mut found_witness,
                            );
                        }

                        if conj_active && alive && found_witness.is_none() {
                            for &v_u32 in &state.selected_list[p_sel..] {
                                let v = v_u32 as usize;
                                let vw = v >> 6;
                                let vbit = 1u64 << (v & 63);
                                if vw < nw_top {
                                    f1_br[vw] |= vbit;
                                    u_br[vw] |= vbit;
                                }
                            }
                        }

                        let child_gap2_q20 = if upper_sb_here {
                            let q_cert = crate::protocols::w29_pp1_simplex::Q_CERT;
                            if bb_paired && !bb_pair_ready {
                                child_g2.max(0).saturating_mul(q_cert)
                            } else {
                                let comb_lb_q20 = lp_lb_q20.max(d2_lb_q20);
                                let eff_b_child = if code.parity.even && ((p_wt ^ p_b) & 1) != 0 {
                                    p_b.saturating_sub(1)
                                } else {
                                    p_b
                                };
                                ((eff_b_child as i64) * q_cert - comb_lb_q20).max(0) * 2
                            }
                        } else {
                            0
                        };

                        // Unconditional rollback (`Cond S70-2`, `Cond W19-S76-3a`)!
                        state.s1_unit_q.clear();
                        state.s1_sat_q.clear();
                        state.unselect_to(code, p_sel, use_coset);
                        state.unblock_to(code, p_blk);
                        state.s12_exact_wt = saved_exact_wt;

                        if found_witness.is_some() {
                            break 's70_cand;
                        }
                        if probed_len < MAX_PROBED_CACHE_S23 {
                            probed.push((s_u32, alive, child_g2));
                            if upper_sb_here {
                                probed_gap2_q20.push(child_gap2_q20);
                            }
                            unsafe {
                                *state.s14_probe_hint.get_unchecked_mut(s) = probed_len as u8;
                            }
                            if conj_active && alive {
                                if let Some(ref mut sc46) = s46_sc {
                                    sc46.cache_store(probed_len, nw_top, &u_br, &f1_br);
                                }
                            }
                            probed_len += 1;
                        }
                        if alive {
                            if w6.w30_g6sc && state.g6rc_valid && s < state.g6rc_plus.len() {
                                let rp = state.g6rc_plus[s];
                                if rp < u16::MAX {
                                    let g2_cap = (state.g6rc_g4 - i64::from(rp)).max(0) >> 1;
                                    child_g2 = child_g2.min(g2_cap);
                                }
                            }
                            surv += 1;
                            let pot = if upper_sb_here {
                                pow150_q20(child_gap2_q20)
                            } else if bb_paced_here {
                                POW_150_84[child_g2.clamp(0, 84) as usize]
                            } else if use_w25b_mono {
                                w25b_mono_tbl[child_g2.clamp(0, 48) as usize]
                            } else if use_w24b_psi {
                                w24b_psi(child_g2, w24b_cliff)
                            } else if use_p84 {
                                POW_150_84[child_g2.clamp(0, 84) as usize]
                            } else {
                                POW_150[child_g2.clamp(0, 48) as usize]
                            };
                            sum_pow150 = sum_pow150.saturating_add(pot);
                            if track_hints && (chk_hint_len as usize) < 10 {
                                let hi = chk_hint_len as usize;
                                chk_hint_sites[hi] = s_u32;
                                chk_hint_g2[hi] = if upper_sb_here {
                                    child_gap2_q20.clamp(0, i32::MAX as i64) as i32
                                } else {
                                    child_g2.clamp(0, i32::MAX as i64) as i32
                                };
                                chk_hint_live_mask |= 1u16 << hi;
                                chk_hint_len += 1;
                            }
                            #[cfg(feature = "midtree_forensics")]
                            if mf_cap {
                                mf_g2.push(child_g2);
                            }
                            if conj_active {
                                fold_live_branch(
                                    &mut u_chk,
                                    &mut f1_chk,
                                    &mut have_chk_op,
                                    &u_br,
                                    &f1_br,
                                );
                            }
                        } else if dead_len < MAX_PROBED_CACHE_S23 {
                            dead_sites.push(s_u32);
                            dead_len += 1;
                        }
                        // `Cond W19-S76-3a`: BB abort strictly AFTER rollback, witness check, caching & updates!
                        if use_s76_bb && surv >= 1 && (sum_pow150, surv, tie_r) > best_key {
                            if dead_len > 0 {
                                break 's70_cand;
                            }
                            continue 's70_cand;
                        }
                    }

                    if surv == 0 {
                        if wdeg_active {
                            let slot = unsafe { state.wdeg.get_unchecked_mut(r) };
                            *slot = slot.saturating_add(4);
                            state.wdeg_dirty = true;
                        }
                        all_dead_prune = true;
                        break 's70_cand;
                    }
                    // `Cond S76-2(i)`: fold `(u_chk, f1_chk)` ONLY when ALL live sites of check `r` were evaluated!
                    if conj_active && check_complete && have_chk_op {
                        for w in 0..nw_top {
                            u_all[w] &= u_chk[w];
                            f1_all[w] |= f1_chk[w];
                        }
                        have_conj = true;
                        w25_folded_checks += 1;
                    }
                    #[cfg(feature = "midtree_forensics")]
                    if mf_cap {
                        let mut b2_c = 0usize;
                        if state.d4_valid && state.d4_scratch.b2.len() >= code.n_words {
                            for si in 0..stack_len {
                                let q = row_stack[si] as usize;
                                if ((state.d4_scratch.b2[q >> 6] >> (q & 63)) & 1) != 0 {
                                    b2_c += 1;
                                }
                            }
                        }
                        state
                            .mf_s76_top6
                            .push(crate::midtree_forensics::S76CandRec {
                                row: r,
                                surv,
                                b2_cnt: b2_c,
                                child_g2: mf_g2,
                            });
                    }
                    let key = (sum_pow150, surv, tie_r);
                    if s86_enabled {
                        if key < s86_top_keys[0] {
                            s86_top_keys[1] = s86_top_keys[0];
                            s86_top_rows[1] = s86_top_rows[0];
                            s86_top_keys[0] = key;
                            s86_top_rows[0] = r;
                            s86_top_len = (s86_top_len + 1).min(2);
                        } else if key < s86_top_keys[1] {
                            s86_top_keys[1] = key;
                            s86_top_rows[1] = r;
                            s86_top_len = (s86_top_len + 1).min(2);
                        }
                    }
                    if key < best_key {
                        best_key = key;
                        best_surv = surv;
                        best_row = r;
                        if track_hints {
                            best_hints.site = chk_hint_sites;
                            best_hints.child_g2 = chk_hint_g2;
                            best_hints.row_id = r as u32;
                            best_hints.live_mask = chk_hint_live_mask;
                            best_hints.len = chk_hint_len;
                            best_hints.valid = chk_hint_len > 0;
                        }
                    }
                    if surv == 1 {
                        hit_surv1 = true;
                    }
                    if surv == 1 || (!d2_conj_here && dead_len > 0) {
                        break 's70_cand;
                    }
                }
                clear_probe_hints(&mut state.s14_probe_hint[..], probed.as_slice());

                let b_ready = s80_enabled
                    && conj_active
                    && state.d4_valid
                    && cur_d4_gap <= 8
                    && dead_len == 0
                    && !all_dead_prune
                    && found_witness.is_none()
                    && !(state.defer_work_stealing && cur_wt <= a1::MAX_ORBITAL_DEPTH);

                let mut t = S70Tail {
                    code,
                    config,
                    state,
                    wt,
                    budget,
                    best,
                    s46_sc,
                    s18_sc,
                    isa_level,
                    cur_wt,
                    cur_b,
                    minavail,
                    orig_best,
                    orig_vdeg,
                    saved_u_alive,
                    nw_top,
                    use_coset,
                    fast_s76,
                    conj_active,
                    r2_active,
                    enable_a9_s80,
                    fast_probe_w19,
                    s86_enabled,
                    s86_w27_warm,
                    s86_rounds,
                    s86_top_rows,
                    s86_top_len,
                    wdeg_active,
                    b_ready,
                    best_row,
                    best_surv,
                    best_hints,
                    hit_surv1,
                    all_dead_prune,
                    found_witness,
                    have_conj,
                    s86_have_conj: false,
                    probed: probed.as_slice(),
                    dead_sites: &mut dead_sites,
                    dead_len,
                    u_all: &mut u_all,
                    f1_all: &mut f1_all,
                };
                if t.b_ready {
                    unsafe {
                        self::run_s70_phase_b_s80::<ALLOW_DW40>(&mut t);
                    }
                }
                if t.s86_enabled
                    && t.s86_top_len > 0
                    && !t.all_dead_prune
                    && t.found_witness.is_none()
                    && t.best_surv >= 3
                    && t.dead_len == 0
                    && !t.hit_surv1
                {
                    unsafe {
                        self::run_s70_phase_c_s86::<ALLOW_DW40>(&mut t);
                    }
                }
                unsafe { self::run_s70_phase_d_commit(t) }
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe)]
            pub(super) unsafe fn run_s70_phase_b_s80<const ALLOW_DW40: bool>(
                t: &mut S70Tail<'_>,
            ) {
                let code = t.code;
                let config = t.config;
                let w6 = &config.w6;
                let state = &mut *t.state;
                let mut s46_sc = t.s46_sc.as_deref_mut();
                let mut s18_sc = t.s18_sc.as_deref_mut();
                let cur_wt = t.cur_wt;
                let cur_b = t.cur_b;
                let nw_top = t.nw_top;
                let use_coset = t.use_coset;
                let r2_active = t.r2_active;
                let fast_probe_w19 = t.fast_probe_w19;
                let enable_a9_s80 = t.enable_a9_s80;
                let isa_level = t.isa_level;
                let probed = t.probed;
                let probed_len = probed.len();
                let dead_sites = &mut *t.dead_sites;
                let u_all = &mut *t.u_all;
                let f1_all = &mut *t.f1_all;
                let mut dead_len = t.dead_len;
                let mut have_conj = t.have_conj;
                let mut all_dead_prune = t.all_dead_prune;
                let mut found_witness = t.found_witness.take();

                // Wave 19 `W19-R3` Part B (`Protocol S80` Top-4 `B_2` Binary Conjunction `(x_q = 0) v (x_q = 1)`,
                // `Cond W19-R3c/d/e`): pre-`S1a` `15 ns` singleton pre-kill + `probe_dual_prune_fast_inline` +
                // sparse-`D2` `1R` `PROBE_1R` sniper!
                {
                    let mut b2_cands = [0u32; 4];
                    let mut b2_cand_len = 0usize;
                    // Prefer `B_2` sites already cached in `probed[..]` (`5 ns` `x_q = 1` cache hit!).
                    for pi in 0..probed_len {
                        if b2_cand_len >= 4 {
                            break;
                        }
                        if !probed[pi].1 {
                            continue;
                        }
                        let q = probed[pi].0 as usize;
                        if !state.is_forbidden(q)
                            && ((unsafe { *state.d4_scratch.b2.get_unchecked(q >> 6) } >> (q & 63))
                                & 1)
                                != 0
                        {
                            b2_cands[b2_cand_len] = q as u32;
                            b2_cand_len += 1;
                        }
                    }
                    if b2_cand_len < 4 {
                        'scan_b2: for w in 0..nw_top {
                            let mut m = unsafe {
                                *state.d4_scratch.b2.get_unchecked(w)
                                    & *state.free_mask.get_unchecked(w)
                            };
                            let base = w << 6;
                            while m != 0 {
                                let q = base + (m.trailing_zeros() as usize);
                                m &= m - 1;
                                let q_u32 = q as u32;
                                let mut dup = false;
                                for ci in 0..b2_cand_len {
                                    if b2_cands[ci] == q_u32 {
                                        dup = true;
                                        break;
                                    }
                                }
                                if !dup {
                                    b2_cands[b2_cand_len] = q_u32;
                                    b2_cand_len += 1;
                                    if b2_cand_len >= 4 {
                                        break 'scan_b2;
                                    }
                                }
                            }
                        }
                    }

                    'b2_conj: for bi in 0..b2_cand_len {
                        let q_u32 = b2_cands[bi];
                        let q = q_u32 as usize;
                        if state.is_forbidden(q) {
                            continue;
                        }
                        // Branch 0: `x_q = 0` (`Cond W19-R3c/e`).
                        let mut alive0 = true;
                        let mut u_0 = WordPrefix::<48>::new();
                        let mut f1_0 = WordPrefix::<48>::new();
                        if r2_active {
                            if let Some(ref mut sc46) = s46_sc {
                                if let Some(ref mut r2) = sc46.r2 {
                                    if r2.prekill_x0_singleton(code, state, q, cur_wt, cur_b, nw_top)
                                    {
                                        alive0 = false;
                                    }
                                }
                            }
                        }
                        if alive0 {
                            let p_blk = state.trail_mark();
                            let p_sel = state.select_mark();
                            let mut p_wt = cur_wt;
                            let mut p_b = cur_b;
                            let mut p_ran_d2 = false;
                            let mut p_d2_gap = i64::MAX;
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            if !state.block_site_and_queue_unit(code, q) {
                                alive0 = false;
                            } else {
                                match probe_incremental_s1a(
                                    code,
                                    state,
                                    q,
                                    false,
                                    true,
                                    p_blk,
                                    &mut p_wt,
                                    &mut p_b,
                                    use_coset,
                                ) {
                                    PruneDecision::Continue => {}
                                    PruneDecision::Prune(_) => {
                                        if !(state.sw == 0 && state.bad == 0) {
                                            alive0 = false;
                                        }
                                    }
                                    PruneDecision::Witness(wit) => found_witness = Some(wit),
                                }
                            }
                            if alive0 && found_witness.is_none() && state.sw > 0 {
                                // `Cond W19-R3e`: call `probe_dual_prune_fast_inline` on `(x_q = 0)` too!
                                match p0::probe_dual_prune_fast_inline::<ALLOW_DW40>(
                                    code,
                                    config,
                                    state,
                                    p_b,
                                    fast_probe_w19,
                                    isa_level,
                                ) {
                                    None => alive0 = false,
                                    Some((d2_gap, _, ran_d2)) => {
                                        p_ran_d2 = ran_d2;
                                        p_d2_gap = d2_gap;
                                    }
                                }
                            }
                            if alive0 && found_witness.is_none() {
                                f1_0.reset_with(nw_top, |_| 0);
                                if p_ran_d2 && p_d2_gap == 0 {
                                    u_0.reset_with(nw_top, |w| unsafe {
                                        *state.free_mask.get_unchecked(w)
                                            & *state.load_ge2.get_unchecked(w)
                                    });
                                } else if p_ran_d2 && p_d2_gap == 1 {
                                    u_0.reset_with(nw_top, |w| unsafe {
                                        *state.free_mask.get_unchecked(w)
                                            & *state.load_ge1.get_unchecked(w)
                                    });
                                } else {
                                    u_0.set_from(&state.free_mask[..nw_top]);
                                }
                                let mut g4_0 = i64::MAX;
                                if state.sw > 0 && r2_active {
                                    if let Some(ref mut sc46) = s46_sc {
                                        if let Some(ref mut r2) = sc46.r2 {
                                            match r2.probe_transfer(
                                                code,
                                                state,
                                                p_blk,
                                                p_sel,
                                                p_wt,
                                                p_b,
                                                nw_top,
                                                true,
                                                w6.w27_p1_tjoin,
                                                &mut u_0,
                                            ) {
                                                None => alive0 = false,
                                                Some(g4) => g4_0 = g4,
                                            }
                                        }
                                    }
                                }
                                if alive0 && state.sw > 0 && p_ran_d2 && p_b >= 7 {
                                    let radar0 = if r2_active && g4_0 < i64::MAX {
                                        g4_0
                                    } else {
                                        2 * p_d2_gap
                                    };
                                    if (0..=4).contains(&radar0) {
                                        if let Some(ref mut sc18) = s18_sc {
                                            match s70_sparse_s80(
                                                code,
                                                config,
                                                state,
                                                sc18,
                                                nw_top,
                                                p_wt,
                                                p_b,
                                                1,
                                                enable_a9_s80,
                                                isa_level,
                                            ) {
                                                PruneDecision::Prune(_) => alive0 = false,
                                                PruneDecision::Witness(wit) => {
                                                    found_witness = Some(wit)
                                                }
                                                PruneDecision::Continue => {
                                                    if sc18.probe_out_u_valid {
                                                        for w in 0..nw_top {
                                                            u_0[w] &= sc18.probe_out_u[w];
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if alive0 && found_witness.is_none() {
                                    for &v_u32 in &state.selected_list[p_sel..] {
                                        let v = v_u32 as usize;
                                        let vw = v >> 6;
                                        let vbit = 1u64 << (v & 63);
                                        if vw < nw_top {
                                            f1_0[vw] |= vbit;
                                            u_0[vw] |= vbit;
                                        }
                                    }
                                }
                            }
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            state.unselect_to(code, p_sel, use_coset);
                            state.unblock_to(code, p_blk);
                            if found_witness.is_some() {
                                break 'b2_conj;
                            }
                        }

                        // Branch 1: `x_q = 1` (reuse `probed`/`s46_sc` cache if present!).
                        let mut alive1 = true;
                        let mut u_1 = WordPrefix::<48>::new();
                        let mut f1_1 = WordPrefix::<48>::new();
                        let mut hit_cache1 = false;
                        for pi in 0..probed_len {
                            if probed[pi].0 == q_u32 {
                                alive1 = probed[pi].1;
                                if alive1 {
                                    if let Some(ref sc46) = s46_sc {
                                        u_1.set_from(&sc46.u_cache[pi][..nw_top]);
                                        f1_1.set_from(&sc46.f1_cache[pi][..nw_top]);
                                        hit_cache1 = true;
                                    }
                                } else {
                                    hit_cache1 = true;
                                }
                                break;
                            }
                        }
                        if !hit_cache1 {
                            let p_blk = state.trail_mark();
                            let p_sel = state.select_mark();
                            state.block_site(code, q);
                            state.flip_add(code, q, use_coset);
                            let mut p_wt = cur_wt + 1;
                            let mut p_b = cur_b - 1;
                            let mut p_ran_d2 = false;
                            let mut p_d2_gap = i64::MAX;
                            if state.bad > 0 {
                                alive1 = false;
                            } else if state.sw == 0 {
                                if code.is_nontrivial_fast(
                                    state.selected.words(),
                                    &state.selected_list,
                                ) && code.stab_basis.is_nontrivial_words(state.selected.words())
                                {
                                    let sup = state.selected.support();
                                    found_witness = Some(Witness {
                                        weight: sup.len(),
                                        support: sup,
                                    });
                                }
                            } else if (w6.w9_a11_2g || w6.w11_a2_span)
                                && code.a11_active
                                && !code.a11_v2_mode
                                && !a11::on_push_site(code, state, q, w6.w9_a11_chain)
                            {
                                alive1 = false;
                            } else {
                                match probe_incremental_s1a(
                                    code,
                                    state,
                                    q,
                                    true,
                                    false,
                                    p_blk,
                                    &mut p_wt,
                                    &mut p_b,
                                    use_coset,
                                ) {
                                    PruneDecision::Continue => {}
                                    PruneDecision::Prune(_) => {
                                        if !(state.sw == 0 && state.bad == 0) {
                                            alive1 = false;
                                        }
                                    }
                                    PruneDecision::Witness(wit) => found_witness = Some(wit),
                                }
                            }
                            if alive1 && found_witness.is_none() && state.sw > 0 {
                                match p0::probe_dual_prune_fast_inline::<ALLOW_DW40>(
                                    code,
                                    config,
                                    state,
                                    p_b,
                                    fast_probe_w19,
                                    isa_level,
                                ) {
                                    None => alive1 = false,
                                    Some((d2_gap, _, ran_d2)) => {
                                        p_ran_d2 = ran_d2;
                                        p_d2_gap = d2_gap;
                                    }
                                }
                            }
                            if alive1 && found_witness.is_none() {
                                f1_1.reset_with(nw_top, |_| 0);
                                if p_ran_d2 && p_d2_gap == 0 {
                                    u_1.reset_with(nw_top, |w| unsafe {
                                        *state.free_mask.get_unchecked(w)
                                            & *state.load_ge2.get_unchecked(w)
                                    });
                                } else if p_ran_d2 && p_d2_gap == 1 {
                                    u_1.reset_with(nw_top, |w| unsafe {
                                        *state.free_mask.get_unchecked(w)
                                            & *state.load_ge1.get_unchecked(w)
                                    });
                                } else {
                                    u_1.set_from(&state.free_mask[..nw_top]);
                                }
                                let mut g4_1 = i64::MAX;
                                if state.sw > 0 && r2_active {
                                    if let Some(ref mut sc46) = s46_sc {
                                        if let Some(ref mut r2) = sc46.r2 {
                                            match r2.probe_transfer(
                                                code,
                                                state,
                                                p_blk,
                                                p_sel,
                                                p_wt,
                                                p_b,
                                                nw_top,
                                                true,
                                                w6.w27_p1_tjoin,
                                                &mut u_1,
                                            ) {
                                                None => alive1 = false,
                                                Some(g4) => g4_1 = g4,
                                            }
                                        }
                                    }
                                }
                                if alive1 && state.sw > 0 && p_ran_d2 && p_b >= 7 {
                                    let radar1 = if r2_active && g4_1 < i64::MAX {
                                        g4_1
                                    } else {
                                        2 * p_d2_gap
                                    };
                                    if (0..=4).contains(&radar1) {
                                        if let Some(ref mut sc18) = s18_sc {
                                            match s70_sparse_s80(
                                                code,
                                                config,
                                                state,
                                                sc18,
                                                nw_top,
                                                p_wt,
                                                p_b,
                                                1,
                                                enable_a9_s80,
                                                isa_level,
                                            ) {
                                                PruneDecision::Prune(_) => alive1 = false,
                                                PruneDecision::Witness(wit) => {
                                                    found_witness = Some(wit)
                                                }
                                                PruneDecision::Continue => {
                                                    if sc18.probe_out_u_valid {
                                                        for w in 0..nw_top {
                                                            u_1[w] &= sc18.probe_out_u[w];
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if alive1 && found_witness.is_none() {
                                    for &v_u32 in &state.selected_list[p_sel..] {
                                        let v = v_u32 as usize;
                                        let vw = v >> 6;
                                        let vbit = 1u64 << (v & 63);
                                        if vw < nw_top {
                                            f1_1[vw] |= vbit;
                                            u_1[vw] |= vbit;
                                        }
                                    }
                                }
                            }
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            state.unselect_to(code, p_sel, use_coset);
                            state.unblock_to(code, p_blk);
                            if found_witness.is_some() {
                                break 'b2_conj;
                            }
                        }

                        // Combine `(x_q = 0) v (x_q = 1)` (`Cond W19-R3c`):
                        if !alive0 && !alive1 {
                            all_dead_prune = true;
                            break 'b2_conj;
                        } else if alive0 && !alive1 {
                            if dead_len < MAX_PROBED_CACHE_S23 {
                                dead_sites.push(q_u32);
                                dead_len += 1;
                            }
                            for w in 0..nw_top {
                                u_all[w] &= u_0[w];
                                f1_all[w] |= f1_0[w];
                            }
                            have_conj = true;
                        } else if !alive0 && alive1 {
                            for w in 0..nw_top {
                                u_all[w] &= u_1[w];
                                f1_all[w] |= f1_1[w];
                            }
                            f1_all[q >> 6] |= 1u64 << (q & 63);
                            have_conj = true;
                        } else {
                            for w in 0..nw_top {
                                u_all[w] &= u_0[w] | u_1[w];
                                f1_all[w] |= f1_0[w] & f1_1[w];
                            }
                            have_conj = true;
                        }
                    }
                }

                t.dead_len = dead_len;
                t.have_conj = have_conj;
                t.all_dead_prune = all_dead_prune;
                t.found_witness = found_witness;
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe)]
            pub(super) unsafe fn run_s70_phase_c_s86<const ALLOW_DW40: bool>(
                t: &mut S70Tail<'_>,
            ) {
                let code = t.code;
                let config = t.config;
                let w6 = &config.w6;
                let state = &mut *t.state;
                let mut s46_sc = t.s46_sc.as_deref_mut();
                let mut s18_sc = t.s18_sc.as_deref_mut();
                let cur_wt = t.cur_wt;
                let cur_b = t.cur_b;
                let nw_top = t.nw_top;
                let use_coset = t.use_coset;
                let orig_best = t.orig_best;
                let saved_u_alive = t.saved_u_alive;
                let conj_active = t.conj_active;
                let s86_top_len = t.s86_top_len;
                let s86_top_rows = t.s86_top_rows;
                let s86_w27_warm = t.s86_w27_warm;
                let s86_rounds = t.s86_rounds;
                let wdeg_active = t.wdeg_active;
                let fast_probe_w19 = t.fast_probe_w19;
                let enable_a9_s80 = t.enable_a9_s80;
                let isa_level = t.isa_level;
                let dead_sites = &mut *t.dead_sites;
                let u_all = &mut *t.u_all;
                let f1_all = &mut *t.f1_all;
                let mut dead_len = t.dead_len;
                let mut all_dead_prune = t.all_dead_prune;
                let mut found_witness = t.found_witness.take();
                let mut best_row = t.best_row;
                let mut best_surv = t.best_surv;
                let mut hit_surv1 = t.hit_surv1;
                let s86_d4_gap: i64 = if state.d4_valid {
                    4 * (cur_b as i64) - state.d4_scratch.total
                } else if state.completion_denom == 2 {
                    4 * (cur_b as i64) - 2 * state.completion_total
                } else {
                    i64::MAX
                };
                let use_p84_s86 = w6.w29_pow150_84
                    || w6.w29_upper_pd2_guarded_at(code, state, cur_wt, cur_b)
                    || w6.w29_mid_pd2_at(code, cur_wt, cur_b, s86_d4_gap);

                let mut row_stack = PushBuf::<u32, 64>::new();
                let mut u_chk = WordPrefix::<48>::new();
                let mut f1_chk = WordPrefix::<48>::new();
                let mut u_br = WordPrefix::<48>::new();
                let mut f1_br = WordPrefix::<48>::new();

                // Wave 20 `W20-S86` (`S86-2Stage`, `Cond W20-S86-1..2`):
                // Strictly when Stage A fails to collapse (`best_surv >= 3 && dead_len == 0 && !hit_surv1`)
                // at `cur_b >= 12 && cur_d4_gap <= 10 && (cur_wt & 1) == 0`, upgrade ONLY top `K_s86 = 2`
                // Stage-A checks via surgical `3R` `S81-WF` (`probe_s86_with_scratch`) + `S46` Conjunction!
                let mut s86_have_conj = false;
                {
                    if !conj_active {
                        u_all.set_from(&state.free_mask[..nw_top]);
                        f1_all.reset_with(nw_top, |_| 0);
                    }
                    let mut s86_probed = PushBuf::<(u32, bool, i64), MAX_PROBED_CACHE_S23>::new();
                    let mut s86_probed_len = 0usize;
                    let mut s86_best_row = best_row;
                    let mut s86_best_surv = best_surv;
                    let mut s86_best_key: (u64, usize, usize) =
                        (u64::MAX, usize::MAX, usize::MAX);

                    's86_cand: for ci in 0..s86_top_len {
                        let r = s86_top_rows[ci];
                        row_stack.clear();
                        let mut stack_len = 0usize;
                        let mut s86_complete = true;
                        if code.single_word_checks {
                            let mut av = state.avail_word(code, r);
                            if code.has_u16_hr {
                                let hr = code.hr_u16(r);
                                while av != 0 {
                                    let bi = av.trailing_zeros() as usize;
                                    av &= av - 1;
                                    let q = unsafe { *hr.get_unchecked(bi) as usize };
                                    if saved_u_alive
                                        && ((unsafe { *state.u_alive.get_unchecked(q >> 6) }
                                            >> (q & 63))
                                            & 1)
                                            == 0
                                    {
                                        continue;
                                    }
                                    if stack_len < 64 {
                                        row_stack.push(q as u32);
                                        stack_len += 1;
                                    } else {
                                        s86_complete = false;
                                    }
                                }
                            } else {
                                let hr = code.hr(r);
                                while av != 0 {
                                    let bi = av.trailing_zeros() as usize;
                                    av &= av - 1;
                                    let q = unsafe { *hr.get_unchecked(bi) as usize };
                                    if saved_u_alive
                                        && ((unsafe { *state.u_alive.get_unchecked(q >> 6) }
                                            >> (q & 63))
                                            & 1)
                                            == 0
                                    {
                                        continue;
                                    }
                                    if stack_len < 64 {
                                        row_stack.push(q as u32);
                                        stack_len += 1;
                                    } else {
                                        s86_complete = false;
                                    }
                                }
                            }
                        } else {
                            s70_multi_row(
                                code,
                                state,
                                r,
                                saved_u_alive,
                                &mut row_stack,
                                &mut stack_len,
                                &mut s86_complete,
                            );
                        }

                        let mut s86_surv = 0usize;
                        let mut s86_sum_pow150 = 0u64;
                        let mut have_s86_chk_op = false;
                        let tie_r = if r == orig_best { 0usize } else { r + 1 };

                        for si in 0..stack_len {
                            let s_u32 = row_stack[si];
                            let s = s_u32 as usize;
                            if state.is_forbidden(s) {
                                continue;
                            }
                            let hint = unsafe { *state.s14_probe_hint.get_unchecked(s) } as usize;
                            if hint < s86_probed_len {
                                let (_, alive, g2) = s86_probed[hint];
                                if alive {
                                    s86_surv += 1;
                                    let p_step = if use_p84_s86 {
                                        POW_150_84[g2.clamp(0, 84) as usize]
                                    } else {
                                        POW_150[g2.clamp(0, 48) as usize]
                                    };
                                    s86_sum_pow150 = s86_sum_pow150.saturating_add(p_step);
                                    if let Some(ref sc46) = s46_sc {
                                        fold_live_branch(
                                            &mut u_chk,
                                            &mut f1_chk,
                                            &mut have_s86_chk_op,
                                            &sc46.u_cache[hint][..nw_top],
                                            &sc46.f1_cache[hint][..nw_top],
                                        );
                                    } else {
                                        s86_complete = false;
                                    }
                                }
                                continue;
                            }

                            // Tentative `x_s = 1` Stage-B probe (`Cond W20-S86-1`, `Cond S70-1`).
                            let p_blk = state.trail_mark();
                            let p_sel = state.select_mark();
                            let saved_exact_wt = state.s12_exact_wt;
                            state.block_site(code, s);
                            state.flip_add(code, s, use_coset);
                            let mut p_wt = cur_wt + 1;
                            let mut p_b = cur_b - 1;
                            let mut alive = true;
                            let mut child_g2 = (2 * p_b) as i64;
                            let mut probe_ran_d2 = false;
                            let mut probe_d2_gap = i64::MAX;

                            if state.bad > 0 {
                                alive = false;
                            } else if state.sw == 0 {
                                // `Cond W20-S86-1` / `Cond S70-1`: exact witness check BEFORE any probe prune!
                                if code.is_nontrivial_fast(
                                    state.selected.words(),
                                    &state.selected_list,
                                ) && code.stab_basis.is_nontrivial_words(state.selected.words())
                                {
                                    let sup = state.selected.support();
                                    found_witness = Some(Witness {
                                        weight: sup.len(),
                                        support: sup,
                                    });
                                }
                            } else if (w6.w9_a11_2g || w6.w11_a2_span)
                                && code.a11_active
                                && !code.a11_v2_mode
                                && !a11::on_push_site(code, state, s, w6.w9_a11_chain)
                            {
                                alive = false;
                            } else {
                                match probe_incremental_s1a(
                                    code,
                                    state,
                                    s,
                                    true,
                                    false,
                                    p_blk,
                                    &mut p_wt,
                                    &mut p_b,
                                    use_coset,
                                ) {
                                    PruneDecision::Continue => {}
                                    PruneDecision::Prune(_) => {
                                        if !(state.sw == 0 && state.bad == 0) {
                                            alive = false;
                                        }
                                    }
                                    PruneDecision::Witness(wit) => found_witness = Some(wit),
                                }
                            }

                            // Wave 27 `W27-P2a` (`out_w27i:35-146`): prefix-free parent-`D4` restriction seed
                            // constructed strictly AFTER `S1a` witness/budget exits (reading parent `d4_scratch`
                            // BEFORE masking!). Tested for zero-round refutation BOTH before & after `S87`!
                            struct W27Seed48 {
                                planes: [[u64; 48]; 3],
                                rhs: i64,
                                count: [usize; 5],
                            }
                            impl W27Seed48 {
                                #[inline(always)]
                                fn build(
                                    free: &[u64],
                                    rhs: i64,
                                    word: impl Fn(usize) -> [u64; 3],
                                ) -> Option<Self> {
                                    if free.len() > 48 {
                                        return None;
                                    }
                                    let mut s = Self {
                                        planes: [[0u64; 48]; 3],
                                        rhs,
                                        count: [0usize; 5],
                                    };
                                    for (i, &fm) in free.iter().enumerate() {
                                        let [a, b, c] = word(i).map(|v| v & fm);
                                        if (c & (a | b)) != 0 {
                                            return None;
                                        }
                                        s.planes[0][i] = a;
                                        s.planes[1][i] = b;
                                        s.planes[2][i] = c;
                                        s.count[1] += (a & !b).count_ones() as usize;
                                        s.count[2] += (b & !a).count_ones() as usize;
                                        s.count[3] += (a & b).count_ones() as usize;
                                        s.count[4] += c.count_ones() as usize;
                                    }
                                    Some(s)
                                }
                                #[inline]
                                fn refutes(&self, budget: usize) -> bool {
                                    if self.rhs > 4 * (budget as i64) {
                                        return true;
                                    }
                                    let mut left = budget;
                                    let mut cap = 0i64;
                                    for load in (1..=4).rev() {
                                        let take = left.min(self.count[load]);
                                        cap += (load as i64) * (take as i64);
                                        left -= take;
                                    }
                                    cap < self.rhs
                                }
                            }

                            let warm_seed = if s86_w27_warm
                                && alive
                                && found_witness.is_none()
                                && state.sw > 0
                                && state.d4_scratch.b2.len() >= nw_top
                            {
                                let d = &state.d4_scratch;
                                let mut rhs = d.total;
                                for &q_u32 in &state.selected_list[p_sel..] {
                                    let q = q_u32 as usize;
                                    let w = q >> 6;
                                    let sh = q & 63;
                                    if w < nw_top {
                                        let l0 = ((d.b0[w] >> sh) & 1) as i64;
                                        let l1 = ((d.b1[w] >> sh) & 1) as i64;
                                        let l2 = ((d.b2[w] >> sh) & 1) as i64;
                                        rhs -= l0 + 2 * l1 + 4 * l2;
                                    }
                                }
                                W27Seed48::build(&state.free_mask[..nw_top], rhs, |i| {
                                    [d.b0[i], d.b1[i], d.b2[i]]
                                })
                            } else {
                                None
                            };

                            let mut eff_p_b = if s86_w27_warm
                                && alive
                                && found_witness.is_none()
                                && state.sw > 0
                            {
                                match crate::protocols::w27_tjoin::rank2_budget(
                                    code.parity.even,
                                    p_wt,
                                    p_b,
                                ) {
                                    Some(eb) if eb > 0 => eb,
                                    _ => {
                                        alive = false;
                                        0
                                    }
                                }
                            } else {
                                p_b
                            };

                            if alive && warm_seed.as_ref().is_some_and(|s| s.refutes(eff_p_b)) {
                                alive = false;
                            }

                            if alive
                                && found_witness.is_none()
                                && state.sw > 0
                                && w6.w20_s87_parity
                                && code.s87_active
                                && (w6.w21_clean_cpu || code.s87_ker_len > 1)
                            {
                                if matches!(
                                    s18_tightker::s87_eval_node_or_probe(
                                        code,
                                        state,
                                        p_wt,
                                        &mut p_b,
                                        false,
                                        false,
                                        w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin,
                                    ),
                                    PruneDecision::Prune(_)
                                ) {
                                    alive = false;
                                } else {
                                    if s86_w27_warm {
                                        match crate::protocols::w27_tjoin::rank2_budget(
                                            code.parity.even,
                                            p_wt,
                                            p_b,
                                        ) {
                                            Some(eb) if eb > 0 => eff_p_b = eb,
                                            _ => alive = false,
                                        }
                                    } else {
                                        eff_p_b = p_b;
                                    }
                                    if alive
                                        && warm_seed.as_ref().is_some_and(|s| s.refutes(eff_p_b))
                                    {
                                        alive = false;
                                    }
                                }
                            } else if alive
                                && found_witness.is_none()
                                && state.sw > 0
                                && !code.s87_active
                                && code.a9_active
                                && w6.a9_a1b_hybrid
                                && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                            {
                                if matches!(
                                    s18_tightker::a9_eval_node_w27(
                                        code, state, p_wt, &mut p_b, false, false,
                                    ),
                                    PruneDecision::Prune(_)
                                ) {
                                    alive = false;
                                } else {
                                    if s86_w27_warm {
                                        match crate::protocols::w27_tjoin::rank2_budget(
                                            code.parity.even,
                                            p_wt,
                                            p_b,
                                        ) {
                                            Some(eb) if eb > 0 => eff_p_b = eb,
                                            _ => alive = false,
                                        }
                                    } else {
                                        eff_p_b = p_b;
                                    }
                                    if alive
                                        && warm_seed.as_ref().is_some_and(|s| s.refutes(eff_p_b))
                                    {
                                        alive = false;
                                    }
                                }
                            }

                            if alive && found_witness.is_none() && state.sw > 0 {
                                match p0::probe_dual_prune_fast_inline::<ALLOW_DW40>(
                                    code,
                                    config,
                                    state,
                                    p_b,
                                    fast_probe_w19,
                                    isa_level,
                                ) {
                                    None => alive = false,
                                    Some((d2_gap, _, ran_d2)) => {
                                        child_g2 = d2_gap.max(0);
                                        probe_ran_d2 = ran_d2;
                                        probe_d2_gap = d2_gap;
                                    }
                                }
                            }

                            // Wave 27 `W27-AW` (`Theorem W27-AW.1`, `2A`): Stage-2 `S86` child `S87 × D2`
                            // pruner, child budget shrinker, `child_g2` tightener, & `eff_p_b` / `warm_seed` refresh!
                            let p_b_before_child_s87 = p_b;
                            if alive
                                && found_witness.is_none()
                                && state.sw > 0
                                && probe_ran_d2
                                && state.completion_total > 0
                                && probe_d2_gap <= 12
                                && code.s87_active
                                && w6.w20_s87_parity
                                && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                            {
                                match s18_tightker::s87_child_d2_from_node(code, state, p_wt, p_b) {
                                    None => alive = false,
                                    Some((cap, s87_g2)) => {
                                        child_g2 = child_g2.min(s87_g2);
                                        if cap < p_b {
                                            p_b = cap;
                                            probe_d2_gap =
                                                2 * (p_b as i64) - state.completion_total;
                                            if probe_d2_gap < 0 {
                                                alive = false;
                                            } else {
                                                child_g2 = child_g2.min(probe_d2_gap);
                                            }
                                        }
                                    }
                                }
                            } else if alive
                                && found_witness.is_none()
                                && state.sw > 0
                                && probe_ran_d2
                                && state.completion_total > 0
                                && probe_d2_gap <= 12
                                && !code.s87_active
                                && code.a9_active
                                && w6.a9_a1b_hybrid
                                && (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
                            {
                                match s18_tightker::a9_child_d2_from_node(code, state, p_wt, p_b) {
                                    None => alive = false,
                                    Some((cap, a9_g2)) => {
                                        child_g2 = child_g2.min(a9_g2);
                                        if cap < p_b {
                                            p_b = cap;
                                            probe_d2_gap =
                                                2 * (p_b as i64) - state.completion_total;
                                            if probe_d2_gap < 0 {
                                                alive = false;
                                            } else {
                                                child_g2 = child_g2.min(probe_d2_gap);
                                            }
                                        }
                                    }
                                }
                            }
                            if alive && p_b != p_b_before_child_s87 {
                                if s86_w27_warm {
                                    match crate::protocols::w27_tjoin::rank2_budget(
                                        code.parity.even,
                                        p_wt,
                                        p_b,
                                    ) {
                                        Some(eb) if eb > 0 => eff_p_b = eb,
                                        _ => alive = false,
                                    }
                                } else {
                                    eff_p_b = p_b;
                                }
                                if alive && warm_seed.as_ref().is_some_and(|s| s.refutes(eff_p_b)) {
                                    alive = false;
                                }
                            }

                            if alive && found_witness.is_none() {
                                f1_br.reset_with(nw_top, |_| 0);
                                if probe_ran_d2 && probe_d2_gap == 0 {
                                    u_br.reset_with(nw_top, |w| unsafe {
                                        *state.free_mask.get_unchecked(w)
                                            & *state.load_ge2.get_unchecked(w)
                                    });
                                } else if probe_ran_d2 && probe_d2_gap == 1 {
                                    u_br.reset_with(nw_top, |w| unsafe {
                                        *state.free_mask.get_unchecked(w)
                                            & *state.load_ge1.get_unchecked(w)
                                    });
                                } else {
                                    u_br.set_from(&state.free_mask[..nw_top]);
                                }

                                // Surgical `S81-WF` probe (`Cond W20-S86-1` + `Cond W27-17` + `W27-AO`): strictly post-`sw == 0`,
                                // `w20_a3_parrow = false` to guarantee zero parent `s12_exact_wt` leakage.
                                if s86_w27_warm {
                                    if state.sw > 0 {
                                        let cold_seed = if probe_ran_d2 {
                                            W27Seed48::build(
                                                &state.free_mask[..nw_top],
                                                2 * state.completion_total,
                                                |i| {
                                                    let g2 = unsafe {
                                                        *state.load_ge2.get_unchecked(i)
                                                    };
                                                    [
                                                        0,
                                                        unsafe { *state.load_ge1.get_unchecked(i) }
                                                            & !g2,
                                                        g2,
                                                    ]
                                                },
                                            )
                                        } else {
                                            None
                                        };
                                        let seeds = [warm_seed.as_ref(), cold_seed.as_ref()];
                                        if seeds.iter().flatten().any(|s| s.refutes(eff_p_b)) {
                                            alive = false;
                                        } else if eff_p_b >= 4 {
                                            if let Some(best_s) = seeds
                                                .iter()
                                                .copied()
                                                .flatten()
                                                .max_by_key(|s| (s.rhs, s.count[4]))
                                            {
                                                if let Some(ref mut sc18) = s18_sc {
                                                    let cur_blk_syn = state.blk_syn;
                                                    let mut dec = if best_s.count[4] < 255 {
                                                        s18_tightker::probe_s86_with_scratch_w27(
                                                            code,
                                                            state,
                                                            sc18,
                                                            &best_s.planes[0][..nw_top],
                                                            &best_s.planes[1][..nw_top],
                                                            &best_s.planes[2][..nw_top],
                                                            best_s.rhs,
                                                            p_wt,
                                                            eff_p_b,
                                                            s86_rounds,
                                                            i64::MAX,
                                                            w6.w14_s40c,
                                                            enable_a9_s80,
                                                            cur_blk_syn,
                                                            &code.a9_block_of,
                                                            w6.w11_a1_hom,
                                                            w6.w20_cpu_opt,
                                                            w6.w20_s81_wf,
                                                            false,
                                                            w6.w26_r1_quotient,
                                                            w6.w27_p1_tjoin,
                                                            isa_level,
                                                        )
                                                    } else {
                                                        sc18.probe_out_u_valid = false;
                                                        sc18.probe_out_total_d4 = None;
                                                        sc18.probe_out_b2_overflow = false;
                                                        PruneDecision::Continue
                                                    };
                                                    let mut best_d4_tot = sc18.probe_out_total_d4;
                                                    if matches!(dec, PruneDecision::Continue)
                                                        && ((255..=511).contains(&best_s.count[4])
                                                            || (best_s.count[4] < 255
                                                                && sc18.probe_out_b2_overflow))
                                                    {
                                                        // Preserve any `probe_out_u` from `PW=4` if it ran before overflow retry.
                                                        if sc18.probe_out_u_valid {
                                                            for w in 0..nw_top {
                                                                u_br[w] &= sc18.probe_out_u[w];
                                                            }
                                                        }
                                                        dec = s18_tightker::probe_s86_512_cold(
                                                            code,
                                                            state,
                                                            sc18,
                                                            &best_s.planes[0][..nw_top],
                                                            &best_s.planes[1][..nw_top],
                                                            &best_s.planes[2][..nw_top],
                                                            best_s.rhs,
                                                            p_wt,
                                                            eff_p_b,
                                                            s86_rounds.min(3),
                                                            w6.w14_s40c,
                                                            enable_a9_s80,
                                                            cur_blk_syn,
                                                            &code.a9_block_of,
                                                            w6.w11_a1_hom,
                                                            w6.w20_cpu_opt,
                                                            w6.w20_s81_wf,
                                                            w6.w26_r1_quotient,
                                                            w6.w27_p1_tjoin,
                                                            isa_level,
                                                        );
                                                        if let Some(d4_512) =
                                                            sc18.probe_out_total_d4
                                                        {
                                                            best_d4_tot = Some(best_d4_tot.map_or(
                                                                d4_512,
                                                                |prev| prev.max(d4_512),
                                                            ));
                                                        }
                                                    }
                                                    match dec {
                                                        PruneDecision::Prune(_) => alive = false,
                                                        PruneDecision::Witness(wit) => {
                                                            found_witness = Some(wit)
                                                        }
                                                        PruneDecision::Continue => {
                                                            let achieved_d4 =
                                                                best_d4_tot.map_or(best_s.rhs, |d4| {
                                                                    d4.max(best_s.rhs)
                                                                });
                                                            let s86_g2 = ((4 * (eff_p_b as i64)
                                                                - achieved_d4)
                                                                .max(0)
                                                                + 1)
                                                                >> 1;
                                                            child_g2 = child_g2.min(s86_g2);
                                                            if sc18.probe_out_u_valid {
                                                                for w in 0..nw_top {
                                                                    u_br[w] &= sc18.probe_out_u[w];
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else if state.sw > 0 && probe_ran_d2 && p_b >= 4 {
                                    if let Some(ref mut sc18) = s18_sc {
                                        static B0: [u64; 48] = [0; 48];
                                        let mut d2_b1 = WordPrefix::<48>::new();
                                        let mut d2_b2 = WordPrefix::<48>::new();
                                        for w in 0..nw_top {
                                            let fm = unsafe { *state.free_mask.get_unchecked(w) };
                                            let g2 =
                                                unsafe { *state.load_ge2.get_unchecked(w) } & fm;
                                            let g1 =
                                                unsafe { *state.load_ge1.get_unchecked(w) } & fm;
                                            d2_b2.push(g2);
                                            d2_b1.push(g1 & !g2);
                                        }
                                        let d2_tot4 = 2 * state.completion_total;
                                        let cur_blk_syn = state.blk_syn;
                                        match s18_tightker::probe_s86_with_scratch(
                                            code,
                                            state,
                                            sc18,
                                            &B0[..nw_top],
                                            d2_b1.as_slice(),
                                            d2_b2.as_slice(),
                                            d2_tot4,
                                            p_wt,
                                            p_b,
                                            3,
                                            i64::MAX,
                                            w6.w14_s40c,
                                            enable_a9_s80,
                                            cur_blk_syn,
                                            &code.a9_block_of,
                                            w6.w11_a1_hom,
                                            w6.w20_cpu_opt,
                                            w6.w20_s81_wf,
                                            false,
                                            w6.w26_r1_quotient,
                                            isa_level,
                                        ) {
                                            PruneDecision::Prune(_) => alive = false,
                                            PruneDecision::Witness(wit) => {
                                                found_witness = Some(wit)
                                            }
                                            PruneDecision::Continue => {
                                                if sc18.probe_out_u_valid {
                                                    for w in 0..nw_top {
                                                        u_br[w] &= sc18.probe_out_u[w];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                if alive && found_witness.is_none() {
                                    for &v_u32 in &state.selected_list[p_sel..] {
                                        let v = v_u32 as usize;
                                        let vw = v >> 6;
                                        let vbit = 1u64 << (v & 63);
                                        if vw < nw_top {
                                            f1_br[vw] |= vbit;
                                            u_br[vw] |= vbit;
                                        }
                                    }
                                }
                            }

                            // Unconditional rollback (`Cond S70-2`)!
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                            state.unselect_to(code, p_sel, use_coset);
                            state.unblock_to(code, p_blk);
                            state.s12_exact_wt = saved_exact_wt;

                            if found_witness.is_some() {
                                break 's86_cand;
                            }
                            if s86_probed_len < MAX_PROBED_CACHE_S23 {
                                s86_probed.push((s_u32, alive, child_g2));
                                unsafe {
                                    *state.s14_probe_hint.get_unchecked_mut(s) =
                                        s86_probed_len as u8;
                                }
                                if alive {
                                    if let Some(ref mut sc46) = s46_sc {
                                        sc46.u_cache[s86_probed_len][..nw_top]
                                            .copy_from_slice(&u_br[..nw_top]);
                                        sc46.f1_cache[s86_probed_len][..nw_top]
                                            .copy_from_slice(&f1_br[..nw_top]);
                                    }
                                }
                                s86_probed_len += 1;
                            }
                            if alive {
                                s86_surv += 1;
                                let p_step = if use_p84_s86 {
                                    POW_150_84[child_g2.clamp(0, 84) as usize]
                                } else {
                                    POW_150[child_g2.clamp(0, 48) as usize]
                                };
                                s86_sum_pow150 = s86_sum_pow150.saturating_add(p_step);
                                fold_live_branch(
                                    &mut u_chk,
                                    &mut f1_chk,
                                    &mut have_s86_chk_op,
                                    &u_br,
                                    &f1_br,
                                );
                            } else if dead_len < MAX_PROBED_CACHE_S23 {
                                dead_sites.push(s_u32);
                                dead_len += 1;
                            }
                        }

                        if s86_surv == 0 {
                            if wdeg_active {
                                let slot = unsafe { state.wdeg.get_unchecked_mut(r) };
                                *slot = slot.saturating_add(4);
                                state.wdeg_dirty = true;
                            }
                            all_dead_prune = true;
                            break 's86_cand;
                        }
                        // `Cond W20-S86-2`: fold `(u_chk, f1_chk)` ONLY on complete exhaustive check partitions!
                        if s86_complete && have_s86_chk_op {
                            for w in 0..nw_top {
                                u_all[w] &= u_chk[w];
                                f1_all[w] |= f1_chk[w];
                            }
                            s86_have_conj = true;
                        }
                        let s86_key = (s86_sum_pow150, s86_surv, tie_r);
                        if s86_key < s86_best_key {
                            s86_best_key = s86_key;
                            s86_best_surv = s86_surv;
                            s86_best_row = r;
                        }
                        if s86_surv == 1 {
                            hit_surv1 = true;
                            break 's86_cand;
                        }
                    }
                    clear_probe_hints(&mut state.s14_probe_hint[..], s86_probed.as_slice());
                    if !all_dead_prune && found_witness.is_none() && s86_best_key.0 < u64::MAX {
                        best_row = s86_best_row;
                        best_surv = s86_best_surv;
                    }
                }

                t.dead_len = dead_len;
                t.all_dead_prune = all_dead_prune;
                t.found_witness = found_witness;
                t.s86_have_conj = s86_have_conj;
                t.best_row = best_row;
                t.best_surv = best_surv;
                if t.best_hints.valid && t.best_hints.row_id != best_row as u32 {
                    t.best_hints.valid = false;
                }
                t.hit_surv1 = hit_surv1;
            }

            $(#[target_feature(enable = $features)])?
            #[inline(never)]
            #[allow(unused_unsafe)]
            pub(super) unsafe fn run_s70_phase_d_commit(t: S70Tail<'_>) -> PruneDecision {
                let S70Tail {
                    code,
                    config,
                    state,
                    wt,
                    budget,
                    best,
                    mut s46_sc,
                    cur_wt,
                    minavail,
                    orig_vdeg,
                    saved_u_alive,
                    nw_top,
                    use_coset,
                    fast_s76,
                    conj_active,
                    r2_active,
                    best_row,
                    best_surv,
                    best_hints,
                    hit_surv1,
                    all_dead_prune,
                    found_witness,
                    have_conj,
                    s86_have_conj,
                    dead_sites,
                    dead_len,
                    u_all,
                    f1_all,
                    ..
                } = t;
                let w6 = &config.w6;

                state.used_bitboard_d2 = false;
                state.s1_need_full_scan = true;

                if let Some(wit) = found_witness {
                    return PruneDecision::Witness(wit);
                }
                if all_dead_prune {
                    state.set_trace_tag("s76:all_dead");
                    return PruneDecision::Prune(PruneReason::Custom);
                }

                let mut dead_blocked_cnt = 0usize;
                let mut dead_had_unit = false;
                if dead_len > 0 {
                    state.s1_unit_q.clear();
                    for di in 0..dead_len {
                        let q = dead_sites[di] as usize;
                        if !state.is_forbidden(q) {
                            if !state.block_site_and_queue_unit(code, q) {
                                state.s1_unit_q.clear();
                                state.set_trace_tag("s76:dead_block");
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                            dead_blocked_cnt += 1;
                        }
                    }
                    dead_had_unit = !state.s1_unit_q.is_empty();
                    state.s1_unit_q.clear();
                    if dead_blocked_cnt > 0 {
                        state.s1_need_full_scan = true;
                        if !fast_s76 {
                            state.s18_rearm = true;
                            state.prep_restart = true;
                        } else {
                            // Wave 18.2 `NoRest1`/`NoRearm` (`#807`/`#810`): avoid discarding `*best` & re-running
                            // 6R `S18` for 1..3 dead literals unless a unit check or `surv == 1` was created!
                            if dead_blocked_cnt >= 4 || hit_surv1 || dead_had_unit {
                                state.prep_restart = true;
                            }
                            if dead_blocked_cnt >= 8 || hit_surv1 {
                                state.s18_rearm = true;
                            }
                        }
                    }
                }

                // Wave 18 `S76a` (`Cond S76-2(iii)`) + Wave 20 `W20-S86` (`Cond W20-S86-2`):
                // Commit proven `(u_all, f1_all)` conjunction!
                if ((have_conj && conj_active) || s86_have_conj)
                    && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                {
                    let mut f1_cnt = 0usize;
                    let mut drop_any = false;
                    let mut drop_mask = WordPrefix::<88>::new();
                    for w in 0..nw_top {
                        let fm = unsafe { *state.free_mask.get_unchecked(w) };
                        let ua = u_all[w] & fm;
                        let f1 = f1_all[w];
                        if (f1 & !ua) != 0 {
                            state.set_trace_tag("s76:conj_f1_ua");
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        f1_cnt += f1.count_ones() as usize;
                        let dm = fm & !ua;
                        drop_mask.push(dm);
                        if dm != 0 {
                            drop_any = true;
                        }
                    }
                    if f1_cnt > *budget {
                        state.set_trace_tag("s76:conj_f1_b");
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    if drop_any || f1_cnt > 0 {
                        state.s1_unit_q.clear();
                        state.s1_sat_q.clear();
                        let mut blocked_cnt = 0usize;
                        let mut conj_had_unit = false;
                        if drop_any {
                            for w in 0..nw_top {
                                let mut m = drop_mask[w];
                                let base = w << 6;
                                while m != 0 {
                                    let q = base + (m.trailing_zeros() as usize);
                                    m &= m - 1;
                                    if q < code.n && !state.is_forbidden(q) {
                                        if !state.block_site_and_queue_unit(code, q) {
                                            state.s1_unit_q.clear();
                                            state.s1_sat_q.clear();
                                            state.set_trace_tag("s76:conj_drop");
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                        blocked_cnt += 1;
                                    }
                                }
                            }
                            conj_had_unit = !state.s1_unit_q.is_empty();
                            state.s1_unit_q.clear();
                            state.s1_sat_q.clear();
                        }
                        if f1_cnt > 0 {
                            for w in 0..nw_top {
                                let mut m = f1_all[w];
                                let base = w << 6;
                                while m != 0 {
                                    let v = base + (m.trailing_zeros() as usize);
                                    m &= m - 1;
                                    if v >= code.n {
                                        continue;
                                    }
                                    if state.is_forbidden(v) || *budget == 0 {
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                    state.block_site(code, v);
                                    state.flip_add(code, v, use_coset);
                                    *wt += 1;
                                    *budget -= 1;
                                    if state.bad > 0 {
                                        return PruneDecision::Prune(PruneReason::Coset);
                                    }
                                    // `Cond S76-2(iii)` / `Cond S46-7e`: ALWAYS check `sw == 0` exact witness
                                    // BEFORE `a11::on_push_site` and BEFORE `*budget == 0`!
                                    if state.sw == 0 {
                                        if code.is_nontrivial_fast(
                                            state.selected.words(),
                                            &state.selected_list,
                                        ) && code
                                            .stab_basis
                                            .is_nontrivial_words(state.selected.words())
                                        {
                                            let sup = state.selected.support();
                                            return PruneDecision::Witness(Witness {
                                                weight: sup.len(),
                                                support: sup,
                                            });
                                        } else {
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                    }
                                    if (w6.w9_a11_2g || w6.w11_a2_span)
                                        && code.a11_active
                                        && !a11::on_push_site(code, state, v, w6.w9_a11_chain)
                                    {
                                        return PruneDecision::Prune(PruneReason::Coset);
                                    }
                                    if *budget == 0 {
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                }
                            }
                        }
                        state.s46_restarts = state.s46_restarts.saturating_add(1);
                        state.u_alive_valid = false;
                        state.d4_valid = false;
                        state.used_bitboard_d2 = false;
                        state.s1_need_full_scan = true;
                        if !fast_s76 {
                            state.s18_rearm = true;
                            state.prep_restart = true;
                            if state.s46_restarts < 2 && (f1_cnt > 0 || blocked_cnt >= 8) {
                                state.sb_ran = false;
                            }
                            return PruneDecision::Continue;
                        }
                        let total_dropped = dead_blocked_cnt + blocked_cnt;
                        let do_restart = f1_cnt > 0
                            || total_dropped >= 4
                            || hit_surv1
                            || dead_had_unit
                            || conj_had_unit;
                        if do_restart {
                            state.prep_restart = true;
                        }
                        if f1_cnt > 0 || total_dropped >= 8 || hit_surv1 {
                            state.s18_rearm = true;
                        }
                        if state.s46_restarts < 2 && (f1_cnt > 0 || total_dropped >= 8) {
                            state.sb_ran = false;
                        }
                        if do_restart {
                            return PruneDecision::Continue;
                        }
                    }
                }

                // Wave 19.1 (`#877`/`#878`/`#884`):
                // - `w19_c0_pin` strictly on `code.anchor_site == 0 && code.max_row >= 8` (never hijacks `X-a5-anchor`!)
                // - `a8_protect` disabled on `w19_r1_b2 && code.max_row >= 8` so `TransverseRootTable` `active_frontier`
                //   never discards `S76` `ExpGap` selection at `cur_wt = 2..6` (while `w <= 6` BB stays `100%` exact!).
                let w19_c0_pin = w6.w19_r1_b2
                    && code.anchor_site == 0
                    && code.max_row >= 8
                    && state.a8_root_active
                    && cur_wt == 1
                    && state.a8_front_q != u32::MAX;
                let a8_protect = w6.w9_a8_frontier
                    && !(w6.w19_r1_b2 && code.max_row >= 8)
                    && state.a8_root_active
                    && cur_wt <= 6
                    && !saved_u_alive
                    && state.a8_front_q != u32::MAX
                    && minavail > 2;
                if w19_c0_pin {
                    if best_surv <= 1 {
                        *best = best_row;
                        if best_hints.valid && best_hints.row_id == best_row as u32 {
                            state.s76_hints = best_hints;
                        }
                    }
                } else if !a8_protect || best_surv < orig_vdeg {
                    *best = best_row;
                    if best_hints.valid && best_hints.row_id == best_row as u32 {
                        state.s76_hints = best_hints;
                    }
                }
                // Astra Max `#99` Batch 2 (`+s18inh`, `#845` §2.1): materialize up to `4` verified
                // `has_singleton` rows (`C_p & B_elim == {p}`) for live sites of the winning check `*best`
                // while `R2Handoff` is live (`!r2.active_wide512`), restricted to `slot.free_p`!
                if w6.w29_s18_inherit
                    && r2_active
                    && !state.prep_restart
                    && nw_top <= crate::state::W29_INH_MAX_W
                {
                    if let Some(mut inh) = state.w29_inh.take() {
                        let f_idx = state.frames.len();
                        if let Some(slot_idx) =
                            inh.find_for_frame(f_idx, state.selected_list.len(), nw_top)
                        {
                            if let Some(sc46) = s46_sc.as_deref_mut() {
                                if let Some(ref mut r2) = sc46.r2 {
                                    if !r2.active_wide512 && r2.handoff_ready {
                                        let slot = &mut inh.slots[slot_idx];
                                        let mut n_sg = (slot.num_singletons as usize)
                                            .min(crate::state::W29_INH_SINGLETONS);
                                        let win_row = *best;
                                        for &q_u32 in code.hr(win_row) {
                                            if n_sg >= crate::state::W29_INH_SINGLETONS {
                                                break;
                                            }
                                            if slot.singletons[..n_sg]
                                                .iter()
                                                .any(|s| s.valid && s.piv_site == q_u32)
                                            {
                                                continue;
                                            }
                                            let q = q_u32 as usize;
                                            if q >= 3072 || state.is_forbidden(q) {
                                                continue;
                                            }
                                            let p = r2.site_to_b2[q] as usize;
                                            if p >= r2.prev_k {
                                                continue;
                                            }
                                            if ((r2.has_singleton[p >> 6] >> (p & 63)) & 1) == 0 {
                                                continue;
                                            }
                                            r2.ensure_singleton(code, p, nw_top);
                                            let sg = &mut slot.singletons[n_sg];
                                            for w in 0..nw_top {
                                                sg.support[w] =
                                                    r2.singleton_rows[p][w] & slot.free_p[w];
                                            }
                                            if nw_top < crate::state::W29_INH_MAX_W {
                                                sg.support[nw_top..].fill(0);
                                            }
                                            sg.piv_site = q_u32;
                                            sg.rref_rhs = r2.rref_rhs[p];
                                            sg.valid = true;
                                            n_sg += 1;
                                        }
                                        slot.num_singletons = n_sg as u8;
                                    }
                                }
                            }
                        }
                        state.w29_inh = Some(inh);
                    }
                }
                PruneDecision::Continue
            }
        }
    };
}

s70_phase_set!(s70_portable);

#[cfg(target_arch = "x86_64")]
s70_phase_set!(s70_popcnt, "popcnt");

#[cfg(target_arch = "x86_64")]
s70_phase_set!(s70_bmi2, "bmi1,bmi2,popcnt");

#[cfg(target_arch = "x86_64")]
s70_phase_set!(s70_avx2, "avx2,bmi1,bmi2,popcnt");

#[cfg(target_arch = "x86_64")]
s70_phase_set!(s70_avx512, "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt");

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_s70_d2_dispatch(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    best: &mut usize,
    minavail: usize,
    all_gap: bool,
    d2_conj: bool,
    s46_sc: Option<&mut S46ProbeCache>,
    s18_sc: Option<&mut s18_tightker::S18Scratch>,
    pp_moat: Option<&crate::protocols::w29_pp_moat::PpDisjointFams>,
    isa_level: IsaLevel,
) -> PruneDecision {
    #[cfg(target_arch = "x86_64")]
    {
        match isa_level {
            IsaLevel::Avx512Vpopcntdq => unsafe {
                s70_avx512::run_s70_d2_with_tail::<true>(
                    code, config, state, wt, budget, best, minavail, all_gap, d2_conj, s46_sc,
                    s18_sc, pp_moat, isa_level,
                )
            },
            IsaLevel::Avx2 => unsafe {
                s70_avx2::run_s70_d2_with_tail::<true>(
                    code, config, state, wt, budget, best, minavail, all_gap, d2_conj, s46_sc,
                    s18_sc, pp_moat, isa_level,
                )
            },
            IsaLevel::PopcntBmi2 => unsafe {
                s70_bmi2::run_s70_d2_with_tail::<false>(
                    code, config, state, wt, budget, best, minavail, all_gap, d2_conj, s46_sc,
                    s18_sc, pp_moat, isa_level,
                )
            },
            IsaLevel::Popcnt => unsafe {
                s70_popcnt::run_s70_d2_with_tail::<false>(
                    code, config, state, wt, budget, best, minavail, all_gap, d2_conj, s46_sc,
                    s18_sc, pp_moat, isa_level,
                )
            },
            IsaLevel::Scalar => unsafe {
                s70_portable::run_s70_d2_with_tail::<false>(
                    code, config, state, wt, budget, best, minavail, all_gap, d2_conj, s46_sc,
                    s18_sc, pp_moat, isa_level,
                )
            },
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        unsafe {
            s70_portable::run_s70_d2_with_tail::<false>(
                code, config, state, wt, budget, best, minavail, all_gap, d2_conj, s46_sc, s18_sc,
                pp_moat, isa_level,
            )
        }
    }
}

/// Wave 17.1 `W17.1-S70` + Wave 18 `S76` (`M3_D2Conj`, `Cond S70-1..3`, `Cond S76-1..2`) +
/// Wave 19 `W19-S76-Fast2` / `W19-R2` / `W19-R3` (`S80`):
/// Ultra-cheap D2-only `ExpGap` lookahead (5-tier OSG-safe, ALL TLS hoisted outside `#[target_feature]`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s70_d2_lookahead_mode(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    best: &mut usize,
    minavail: usize,
    all_gap: bool,
    d2_conj: bool,
    pp_moat: Option<&crate::protocols::w29_pp_moat::PpDisjointFams>,
    isa_level: IsaLevel,
) -> PruneDecision {
    if state.sb_ran || *budget < 6 || minavail < 2 || state.unsat_count == 0 {
        return PruneDecision::Continue;
    }
    let wide_conj_width = config.w6.w27_p1_wide
        && config.w6.w27_p1_tjoin
        && (49..=88).contains(&code.n_words);
    let need_s46 = ((d2_conj
        || config.w6.w19_r2_transfer
        || config.w6.w27_p1_tjoin
        || config.w6.w29_rank4_hyperplane
        || config.w6.w20_s86_2stage
        || config.w6.w27_p2c_shortforest)
        && code.n_words <= 48)
        || (config.w6.w27_p1_wide
            && (49..=88).contains(&code.n_words)
            && (config.w6.w27_p2c_shortforest || config.w6.w25_parent_d2_proj))
        || wide_conj_width;
    let need_s18 = (config.w6.w19_r3_s80 || config.w6.w20_s86_2stage) && code.n_words <= 48;
    if need_s46 {
        with_s46_cache(|s46_sc| {
            if config.w6.w27_p2c_shortforest {
                w27_bs_provision_sf(s46_sc, code, config, state, *wt, *budget);
            }
            if wide_conj_width {
                s46_sc
                    .wide_conj
                    .get_or_insert_with(WideS46ConjCache::new_boxed);
            }
            if config.w6.w27_p1_wide
                && (49..=88).contains(&code.n_words)
                && config.w6.w25_parent_d2_proj
            {
                s46_sc
                    .wide_d2_proj
                    .get_or_insert_with(|| Box::new([[0u64; 88]; 2]));
            }
            // `Cond W19-R2-Valid` + `Cond W19-R2-TLS`: snapshot `S18Scratch` BEFORE borrowing
            // `S18_SCRATCH` for `S80` (`0` nested `RefCell` borrows, `0` TLS inside `#[target_feature]`!).
            if (config.w6.w19_r2_transfer
                || config.w6.w27_p1_tjoin
                || config.w6.w29_rank4_hyperplane)
                && state.d4_valid
                && *budget >= 10
                && code.n <= 3072
            {
                let r2 = s46_sc.r2.get_or_insert_with(W19R2Scratch::new);
                let ready = s18_tightker::try_snapshot_r2_handoff(
                    code,
                    state,
                    &mut r2.handoff,
                    config.w6.w27_p1_tjoin,
                );
                r2.publish_narrow(ready);
            } else if let Some(ref mut r2) = s46_sc.r2 {
                r2.publish_narrow(false);
            }
            if need_s18 {
                s18_tightker::with_s18_scratch(|s18_sc| {
                    run_s70_d2_dispatch(
                        code,
                        config,
                        state,
                        wt,
                        budget,
                        best,
                        minavail,
                        all_gap,
                        d2_conj,
                        Some(s46_sc),
                        Some(s18_sc),
                        pp_moat,
                        isa_level,
                    )
                })
            } else {
                run_s70_d2_dispatch(
                    code,
                    config,
                    state,
                    wt,
                    budget,
                    best,
                    minavail,
                    all_gap,
                    d2_conj,
                    Some(s46_sc),
                    None,
                    pp_moat,
                    isa_level,
                )
            }
        })
    } else if need_s18 {
        s18_tightker::with_s18_scratch(|s18_sc| {
            run_s70_d2_dispatch(
                code,
                config,
                state,
                wt,
                budget,
                best,
                minavail,
                all_gap,
                false,
                None,
                Some(s18_sc),
                pp_moat,
                isa_level,
            )
        })
    } else {
        run_s70_d2_dispatch(
            code, config, state, wt, budget, best, minavail, all_gap, false, None, None, pp_moat,
            isa_level,
        )
    }
}

/// Wave 17.1 `W17.1-S70` (`Cond S70-1..3`): Ultra-cheap D2-only `ExpGap` lookahead (100% W17.1 parity).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s70_d2_lookahead(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    best: &mut usize,
    minavail: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    run_s70_d2_lookahead_mode(
        code, config, state, wt, budget, best, minavail, false, false, None, isa_level,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s70_d2_lookahead_with_pp(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    best: &mut usize,
    minavail: usize,
    pp_moat: Option<&crate::protocols::w29_pp_moat::PpDisjointFams>,
    isa_level: IsaLevel,
) -> PruneDecision {
    run_s70_d2_lookahead_mode(
        code, config, state, wt, budget, best, minavail, false, false, pp_moat, isa_level,
    )
}

/// Wave 18 `S76` (`M3_D2Conj`: `S70_AllGap(b >= 10)` + `S76a` `D2/S1a` `F0/F1` Conjunction, `Cond S76-1..2`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s76_d2_lookahead(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    best: &mut usize,
    minavail: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    run_s70_d2_lookahead_mode(
        code, config, state, wt, budget, best, minavail, true, true, None, isa_level,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_s76_d2_lookahead_with_pp(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    best: &mut usize,
    minavail: usize,
    pp_moat: Option<&crate::protocols::w29_pp_moat::PpDisjointFams>,
    isa_level: IsaLevel,
) -> PruneDecision {
    run_s70_d2_lookahead_mode(
        code, config, state, wt, budget, best, minavail, true, true, pp_moat, isa_level,
    )
}

#[cfg(test)]
impl W19R2Scratch {
    fn bt_scalar_reduce_global_row(&mut self, code: &CsrCode, si: usize) -> bool {
        let (rows, scratch) = self.schur_rows.split_at_mut(63);
        let row = &mut rows[si];
        macro_rules! reduce {
            ($handoff:expr, $rref:expr, $pw:literal) => {{
                let h = $handoff;
                let rref = $rref;
                let combo = &mut scratch[0][..$pw];
                combo.fill(0);
                for j in 0..h.k {
                    if h.has_pivot[j >> 6] & (1u64 << (j & 63)) == 0 {
                        continue;
                    }
                    let q = h.tight_sites[j] as usize;
                    if q >= code.n {
                        return false;
                    }
                    if row[q >> 6] & (1u64 << (q & 63)) != 0 {
                        for cw in 0..$pw {
                            combo[cw] ^= rref[j][cw];
                        }
                    }
                }
                for cw in 0..$pw {
                    let mut bits = combo[cw];
                    while bits != 0 {
                        let pj = (cw << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let Some(&id) = h.piv_row_id.get(pj) else {
                            return false;
                        };
                        let r = id as usize;
                        if r >= code.m {
                            return false;
                        }
                        Self::xor_unmasked_row(code, r, code.n_words, row);
                    }
                }
                true
            }};
        }
        if self.active_wide512 {
            let h = self.wide512.as_deref().unwrap();
            reduce!(h, &h.rref_combo, 8)
        } else {
            reduce!(&self.handoff, &self.rref_combo, 4)
        }
    }

    fn bt_scalar_prepare_w27_globals(&mut self, code: &CsrCode, state: &SearchState) {
        const SLOTS: usize = 8;
        const TEMP: usize = 62;
        let first = s18_tightker::MAX_NULL_SRC;
        let nw = code.n_words;
        if nw == 0
            || nw > 48
            || code.n > 64 * nw
            || self.schur_rows.len() < 64
            || state.free_mask.len() < nw
            || (state.d4_valid && state.d4_scratch.b2.len() < nw)
        {
            return;
        }
        let live_weight = |row: &[u64]| -> Option<u32> {
            let mut weight = 0u32;
            for w in 0..nw {
                let live = row[w] & state.free_mask[w];
                if state.d4_valid && (live & state.d4_scratch.b2[w]) != 0 {
                    return None;
                }
                weight += live.count_ones();
            }
            if weight == 0 {
                None
            } else {
                Some(weight)
            }
        };
        let duplicate = |rows: &[[u64; 48]], count: usize| -> bool {
            rows[first..first + count]
                .iter()
                .any(|prev| prev[..nw] == rows[TEMP][..nw])
        };
        let mut count = self.global_cnt;
        if let Ok(Some((family, _))) =
            crate::protocols::w27_tjoin::W27Family::from_code_for_state(
                code,
                state.s87_syn,
                state.blk_syn,
                &state.free_mask[..nw],
            )
        {
            for ordinal in 0..family.len() {
                if count == SLOTS {
                    break;
                }
                self.schur_rows[TEMP][..nw].fill(0);
                if !family.write_unmasked_row(code.n, ordinal, &mut self.schur_rows[TEMP][..nw]) {
                    continue;
                }
                if !self.bt_scalar_reduce_global_row(code, TEMP) {
                    continue;
                }
                if live_weight(&self.schur_rows[TEMP][..nw]).is_none()
                    || duplicate(&self.schur_rows, count)
                {
                    continue;
                }
                self.schur_rows.copy_within(TEMP..TEMP + 1, first + count);
                count += 1;
            }
        }
        let fixed = count;
        if fixed < SLOTS {
            let cuts = if code.w25b_quotient.active && state.d4_valid {
                &code.w25b_quotient.cuts[..]
            } else {
                &[]
            };
            let mut weights = [0u32; SLOTS];
            let ones = code.parity.even.then_some(None);
            for candidate in cuts.iter().map(Some).chain(ones) {
                let dst = &mut self.schur_rows[TEMP];
                match candidate {
                    Some(cut) => {
                        if cut.support.len() < nw {
                            continue;
                        }
                        dst[..nw].copy_from_slice(&cut.support[..nw]);
                    }
                    None => {
                        let full = code.n >> 6;
                        let tail = code.n & 63;
                        dst.fill(0);
                        dst[..full].fill(u64::MAX);
                        if tail != 0 {
                            dst[full] = (1u64 << tail) - 1;
                        }
                    }
                }
                if !self.bt_scalar_reduce_global_row(code, TEMP) {
                    continue;
                }
                let Some(weight) = live_weight(&self.schur_rows[TEMP][..nw]) else {
                    continue;
                };
                let pos = fixed + weights[fixed..count].partition_point(|&old| old <= weight);
                if pos == SLOTS || duplicate(&self.schur_rows, count) {
                    continue;
                }
                let end = count.min(SLOTS - 1);
                if pos < end {
                    self.schur_rows
                        .copy_within(first + pos..first + end, first + pos + 1);
                    weights.copy_within(pos..end, pos + 1);
                }
                self.schur_rows.copy_within(TEMP..TEMP + 1, first + pos);
                weights[pos] = weight;
                count = (count + 1).min(SLOTS);
            }
        }
        for si in first..first + count {
            let bit = 1u64 << si;
            if Self::parity_with_ds(&self.schur_rows[si], &state.selected_list[..]) != 0 {
                self.schur_par_rhs |= bit;
            } else {
                self.schur_par_rhs &= !bit;
            }
            self.schur_ready |= bit;
        }
        self.global_cnt = count;
        if count != 0 {
            self.global_sel_len = state.selected_list.len();
        }
    }
}

#[cfg(test)]
mod w27_br_r2_512_tests {
    use super::*;
    use crate::protocols::w25b_w10_lp::{QuotientCut, W25bQuotientCuts};
    use qedist_core::code::{CSSCode, Sector};
    use qedist_core::lp::SectorProblem;

    fn words(sites: &[usize]) -> [u64; 8] {
        let mut out = [0u64; 8];
        for &q in sites {
            out[q >> 6] |= 1u64 << (q & 63);
        }
        out
    }

    fn with_br_fixture(
        f: impl FnOnce(
            &CsrCode,
            &SearchState,
            &SearchState,
            &SearchState,
            &SearchState,
            &SearchState,
        ),
    ) {
        let mut hz: Vec<Vec<usize>> = Vec::new();
        for g in 0..38usize {
            let start = 8 * g;
            let end = (start + 8).min(300);
            let mut row: Vec<usize> = (start..end).collect();
            row.push(300 + g);
            hz.push(row);
        }
        for g in 0..16usize {
            hz.push(vec![8 * g + 2, 338 + g]);
            hz.push(vec![8 * g + 2, 354 + g]);
        }
        hz.push(vec![298, 337, 370]);
        hz.push(vec![299, 371]);
        let b_row_id = hz.len();
        hz.push(vec![299, 372]);
        for i in 0..10usize {
            hz.push(vec![400 + i, 410 + i]);
        }

        let css = CSSCode::from_sparse(
            Some("w27_br_test".into()),
            512,
            &[],
            &hz,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob = SectorProblem::whole(&css, Sector::X, false);
        let mut code = CsrCode::from_sector_problem(&prob).unwrap();
        assert!(!code.parity.even);
        code.s87_active = false;
        code.a9_active = false;
        code.w25b_quotient = W25bQuotientCuts {
            active: true,
            cuts: vec![QuotientCut {
                ids: vec![b_row_id as u16].into_boxed_slice(),
                support: words(&[299, 372]).to_vec().into_boxed_slice(),
            }],
        };

        let build_parent = |sel_sites: &[usize], b2_sites: &[usize], tot4: i64| -> SearchState {
            let mut s = SearchState::new(&code, 64);
            for &q in sel_sites {
                s.block_site(&code, q);
                s.flip_add(&code, q, false);
            }
            s.d4_scratch.ensure_words(8);
            s.d4_scratch.b0[..8].fill(0);
            s.d4_scratch.b1[..8].fill(0);
            s.d4_scratch.b2[..8].copy_from_slice(&words(b2_sites));
            s.d4_scratch.total = tot4;
            s.d4_valid = true;
            s
        };

        let seeds: Vec<usize> = (300..338).collect();
        let b2_300: Vec<usize> = (0..300).collect();
        let parent = build_parent(&seeds, &b2_300, 152);

        let clone_child = |sel_extra: &[usize], blk_extra: &[usize]| -> SearchState {
            let mut c = build_parent(&seeds, &b2_300, 152);
            for &q in sel_extra {
                c.block_site(&code, q);
                c.flip_add(&code, q, false);
            }
            for &q in blk_extra {
                c.block_site(&code, q);
            }
            c
        };

        let x0 = clone_child(&[], &[298]);
        let v_free_a = clone_child(&[372], &[]);
        let v_block_a = clone_child(&[372], &[371]);
        let narrow_seeds: Vec<usize> = (410..420).collect();
        let narrow_b2: Vec<usize> = (400..410).collect();
        let narrow = build_parent(&narrow_seeds, &narrow_b2, 40);

        f(&code, &parent, &x0, &v_free_a, &v_block_a, &narrow);
    }

    fn prepared(code: &CsrCode, parent: &SearchState) -> Box<W19R2Scratch> {
        let mut r2 = W19R2Scratch::new();
        assert!(r2.build_fallback_handoff_w27(code, parent, true));
        assert!(r2.prepare(code));
        r2
    }

    #[test]
    fn wide_fallback_requires_p1_and_grows_once() {
        with_br_fixture(|code, parent, _, _, _, _| {
            let mut r2 = W19R2Scratch::new();
            assert!(!r2.build_fallback_handoff_w27(code, parent, false));
            assert!(!r2.prepare(code));
            assert!(r2.wide512.is_none());
            assert_eq!(r2.singleton_rows.len(), 255);

            assert!(r2.build_fallback_handoff_w27(code, parent, true));
            assert!(r2.prepare(code));
            assert!(r2.active_wide512);
            assert_eq!(r2.wide512.as_deref().unwrap().k, 300);
            assert_eq!(r2.singleton_rows.len(), 512);
            let rows = r2.singleton_rows.as_ptr();
            assert!(r2.prepare(code));
            assert_eq!(r2.singleton_rows.as_ptr(), rows);
        });
    }

    #[test]
    fn high_singletons_null_sources_and_global_have_exact_physical_rows() {
        with_br_fixture(|code, parent, _, _, _, _| {
            let mut r2 = prepared(code, parent);
            let nw = code.n_words;
            assert_eq!(nw, 8);

            for (p, expected, rhs) in [
                (298, words(&[298, 370, 337]), 1u8),
                (299, words(&[299, 371]), 0u8),
            ] {
                assert_ne!(r2.has_singleton[p >> 6] & (1u64 << (p & 63)), 0);
                r2.ensure_singleton(code, p, nw);
                assert_eq!(&r2.singleton_rows[p][..nw], &expected[..]);
                assert_eq!(r2.rref_rhs[p], rhs);
            }

            assert_eq!(r2.schur_cnt, 17);
            for g in 0..16 {
                r2.ensure_schur(code, g, nw);
                assert_eq!(
                    &r2.schur_rows[g][..nw],
                    &words(&[338 + g, 354 + g])[..],
                );
            }
            r2.ensure_schur(code, 16, nw);
            assert_eq!(&r2.schur_rows[16][..nw], &words(&[371, 372])[..]);

            r2.prepare_w27_globals(code, parent);
            let si = s18_tightker::MAX_NULL_SRC;
            assert_eq!(r2.global_cnt, 1);
            assert_eq!(r2.global_sel_len, parent.selected_list.len());
            assert_eq!(&r2.schur_rows[si][..nw], &words(&[371, 372])[..]);
            assert_ne!(r2.schur_ready & (1u64 << si), 0);
            assert_eq!(r2.schur_par_rhs & (1u64 << si), 0);
        });
    }

    #[test]
    fn high_column_probes_prekill_rank2_and_narrowing() {
        with_br_fixture(|code, parent, x0, v_free_a, v_block_a, _| {
            let mut r2 = prepared(code, parent);
            let nw = code.n_words;
            let blk = parent.trail_mark();
            let sel = parent.select_mark();

            assert!(r2.prekill_x0_singleton(code, parent, 298, sel, 38, nw));
            assert!(!r2.prekill_x0_singleton(code, parent, 298, sel, 39, nw));

            r2.ensure_singleton(code, 298, nw);
            let mut keys = [u16::MAX; 2];
            W19R2Scratch::offer_child_r2(
                true,
                &mut keys,
                2,
                298,
                &r2.singleton_rows[298][..nw],
                &x0.free_mask[..nw],
                &x0.d4_scratch.b2[..nw],
                nw,
                true,
            );
            assert_eq!(keys, [(2u16 << 13) | 298, u16::MAX]);
            assert!(r2.child_rank2(keys, x0, &x0.free_mask[..nw], 38, true, 152));

            let mut u = [u64::MAX; 88];
            assert_eq!(
                r2.probe_transfer(code, x0, blk, sel, sel, 39, nw, true, true, &mut u),
                Some(0),
            );
            let mut expected = words(&(0..300).collect::<Vec<_>>());
            expected[298 >> 6] &= !(1u64 << (298 & 63));
            expected[370 >> 6] |= 1u64 << (370 & 63);
            assert_eq!(&u[..nw], &expected[..]);
            assert!(u[nw..].iter().all(|&w| w == u64::MAX));

            assert_eq!(r2.global_cnt, 0);
            let mut spare = [u64::MAX; 48];
            assert!(r2
                .probe_transfer(code, v_free_a, blk, sel, sel + 1, 40, nw, false, true, &mut spare)
                .is_some());
            assert_eq!(
                r2.probe_transfer(
                    code,
                    v_block_a,
                    blk,
                    sel,
                    sel + 1,
                    40,
                    nw,
                    false,
                    true,
                    &mut spare,
                ),
                None,
            );
        });
    }

    #[test]
    fn successful_narrow_publication_replaces_wide_parent() {
        with_br_fixture(|code, parent, _, _, _, narrow| {
            let mut r2 = prepared(code, parent);
            r2.ensure_singleton(code, 299, code.n_words);
            r2.ensure_schur(code, 16, code.n_words);
            r2.prepare_w27_globals(code, parent);
            assert!(r2.active_wide512);
            assert_eq!(r2.prev_k, 300);

            let ready = r2.build_fallback_handoff(code, narrow);
            assert!(ready);
            r2.publish_narrow(ready);
            assert!(r2.prepare(code));

            assert!(!r2.active_wide512);
            assert_eq!(r2.prev_k, 10);
            assert!(r2.site_to_b2[..300].iter().all(|&v| v == u16::MAX));
            for i in 0..10 {
                assert_eq!(r2.site_to_b2[400 + i], i as u16);
                assert_eq!(r2.rref_rhs[i], 1);
            }
            assert_eq!(r2.has_singleton, [0x3ff, 0, 0, 0, 0, 0, 0, 0]);
            assert_eq!(r2.singleton_ready, [0; 8]);
            assert_eq!(r2.schur_ready, 0);
            assert_eq!(r2.schur_par_rhs, 0);
            assert_eq!(r2.schur_cnt, 0);
            assert_eq!(r2.global_cnt, 0);
            assert_eq!(r2.global_sel_len, 0);

            r2.ensure_singleton(code, 9, code.n_words);
            assert_eq!(
                &r2.singleton_rows[9][..code.n_words],
                &words(&[409, 419])[..],
            );
        });
    }

    #[test]
    fn bt_wide_globals_and_child_outputs_match_scalar() {
        with_br_fixture(|code, parent, x0, v_free_a, v_block_a, _| {
            let mut old = prepared(code, parent);
            let mut new = prepared(code, parent);
            old.bt_scalar_prepare_w27_globals(code, parent);
            new.prepare_w27_globals(code, parent);
            assert_eq!(new.global_cnt, old.global_cnt);
            assert_eq!(new.global_sel_len, old.global_sel_len);
            assert_eq!(new.schur_ready, old.schur_ready);
            assert_eq!(new.schur_par_rhs, old.schur_par_rhs);
            assert_eq!(new.schur_rows, old.schur_rows);

            let blk = parent.trail_mark();
            let sel = parent.select_mark();
            for (child, child_sel, rb, rank2) in [
                (x0, sel, 39, true),
                (v_free_a, sel + 1, 40, false),
                (v_block_a, sel + 1, 40, false),
            ] {
                let mut a = [u64::MAX; 88];
                let mut b = a;
                let da = old.probe_transfer(
                    code,
                    child,
                    blk,
                    sel,
                    child_sel,
                    rb,
                    code.n_words,
                    rank2,
                    true,
                    &mut a,
                );
                let db = new.probe_transfer(
                    code,
                    child,
                    blk,
                    sel,
                    child_sel,
                    rb,
                    code.n_words,
                    rank2,
                    true,
                    &mut b,
                );
                assert_eq!(db, da);
                assert_eq!(b, a);
            }
        });
    }
}

#[cfg(test)]
mod w27_bt_s14_tests {
    use super::*;
    use crate::protocols::w27_tjoin::bt_fixture;

    #[test]
    fn narrow_global_slots_and_metadata_match_scalar() {
        let mut hz = vec![
            vec![0, 64, 520],
            vec![64, 521],
            vec![0, 522],
            vec![5, 523],
        ];
        for q in 530..542 {
            hz.push(vec![q, q + 20]);
        }
        let mut ids: Vec<usize> = (2..hz.len()).collect();
        ids.extend([4, 3]);
        let code = bt_fixture::code(640, &hz, &ids);
        assert!(!code.parity.even);

        let mut state = SearchState::new(&code, 64);
        state.d4_scratch.ensure_words(code.n_words);
        state.d4_scratch.b2[..code.n_words].fill(0);
        for q in 0..255 {
            state.d4_scratch.b2[q >> 6] |= 1u64 << (q & 63);
        }
        state.d4_valid = true;
        state.block_site(&code, 530);
        state.flip_add(&code, 530, false);

        let make = || {
            let mut r = W19R2Scratch::new();
            let h = &mut r.handoff;
            h.k = 255;
            for j in 0..h.k {
                h.tight_sites[j] = j as u32;
            }
            h.has_pivot[0] = 1;
            h.has_pivot[1] = 1;
            h.pivot_p[0] = [1, 1, 0, 0];
            h.pivot_combo[0] = [1, 0, 0, 0];
            h.pivot_p[64] = [0, 1, 0, 0];
            h.pivot_combo[64] = [0, 1, 0, 0];
            h.piv_row_id[0] = 0;
            h.piv_row_id[64] = 1;
            r.handoff_ready = true;
            assert!(r.prepare(&code));
            r.schur_rows[62].fill(0x5555);
            r.schur_rows[63].fill(0xaaaa);
            r
        };

        let mut old = make();
        let mut new = make();
        old.bt_scalar_prepare_w27_globals(&code, &state);
        new.prepare_w27_globals(&code, &state);
        assert_eq!(new.global_cnt, 8);
        assert_eq!(new.global_cnt, old.global_cnt);
        assert_eq!(new.global_sel_len, old.global_sel_len);
        assert_eq!(new.schur_ready, old.schur_ready);
        assert_eq!(new.schur_par_rhs, old.schur_par_rhs);
        assert_eq!(new.schur_rows, old.schur_rows);
    }
}

#[cfg(test)]
mod w27_bs_parent_tests {
    use super::*;
    use crate::protocols::w27_shortforest::make_x_code;

    fn select(code: &CsrCode, state: &mut SearchState, site: usize) {
        state.block_site(code, site);
        state.flip_add(code, site, false);
    }

    fn prepare_parent(code: &CsrCode, state: &mut SearchState) {
        select(code, state, 6);
        select(code, state, 7);
        state.d4_scratch.ensure_words(code.n_words);
        state.d4_scratch.b0[..code.n_words].fill(0);
        state.d4_scratch.b1[..code.n_words].fill(0);
        state.d4_scratch.b2[..code.n_words].fill(0);
        state.d4_scratch.b2[0] = 0b1111;
        state.d4_scratch.total = 8;
        state.d4_valid = true;
        assert!(state.sw > 0);
    }

    #[test]
    fn preflight_rejects_bad_parent_free_encoding_and_ignores_fixed_bits() {
        let code = make_x_code(16, &[], &[vec![0, 1, 6], vec![2, 3, 7]]);
        let mut state = SearchState::new(&code, 16);
        prepare_parent(&code, &mut state);
        assert_eq!(w27_bs_parent_d4_info(false, &state, 1), (false, 0));
        assert_eq!(w27_bs_parent_d4_info(true, &state, 1), (true, 4));

        state.d4_scratch.b0[0] |= 1;
        assert_eq!(w27_bs_parent_d4_info(true, &state, 1), (false, 0));
        state.d4_scratch.b0[0] = 1 << 6;
        state.d4_scratch.b2[0] |= 1 << 6;
        assert_eq!(w27_bs_parent_d4_info(true, &state, 1), (true, 4));

        state.d4_scratch.total = -1;
        assert_eq!(w27_bs_parent_d4_info(true, &state, 1), (false, 0));
    }

    #[test]
    fn selected_discount_equality_and_top_rb_minus_one() {
        let code = make_x_code(16, &[], &[vec![0, 1, 6], vec![2, 3, 7]]);
        let mut state = SearchState::new(&code, 16);
        prepare_parent(&code, &mut state);
        let (ok, n4) = w27_bs_parent_d4_info(true, &state, 1);
        assert!(ok);
        let blk = state.trail_mark();
        let sel = state.select_mark();
        select(&code, &mut state, 0);
        assert!(state.sw > 0);

        assert!(w27_parent_d4_child_step(
            &code, &state, 1, n4, blk, sel, 3, 1, None
        ));
        let mut words = [u64::MAX; 48];
        assert!(w27_parent_d4_child_step(
            &code,
            &state,
            1,
            n4,
            blk,
            sel,
            3,
            1,
            Some(&mut words[..1]),
        ));
        assert_eq!(words[0], 0b1110);
        assert_eq!(words[1], u64::MAX);
        assert!(!w27_parent_d4_child_step(
            &code, &state, 1, n4, blk, sel, 3, 0, None
        ));
    }

    #[test]
    fn trail_bound_handles_removed_fours_and_removed_zeroes() {
        let code = make_x_code(16, &[], &[vec![0, 1, 6], vec![2, 3, 7]]);
        let mut state = SearchState::new(&code, 16);
        prepare_parent(&code, &mut state);
        let (ok, n4) = w27_bs_parent_d4_info(true, &state, 1);
        assert!(ok);
        let blk = state.trail_mark();
        let sel = state.select_mark();

        select(&code, &mut state, 4);
        let mut words = [state.free_mask[0]];
        let before = words;
        assert!(w27_parent_d4_child_step(
            &code,
            &state,
            1,
            n4,
            blk,
            sel,
            3,
            3,
            Some(&mut words),
        ));
        assert_eq!(words, before);
        state.unselect_to(&code, sel, false);
        state.unblock_to(&code, blk);

        for q in [1, 2, 3] {
            state.block_site(&code, q);
        }
        let actual = (state.free_mask[0] & state.d4_scratch.b2[0]).count_ones() as usize;
        assert_eq!(actual, 1);
        assert!(n4.saturating_sub(state.trail_mark() - blk) <= actual);

        assert!(!w27_parent_d4_child_step(
            &code, &state, 1, n4, blk, sel, 2, 2, None
        ));
        assert!(!w27_parent_d4_child_step(
            &code, &state, 1, n4, blk, sel, 2, 1, None
        ));
    }

    #[test]
    fn wide_branch_slice_reaches_word_87() {
        let hi = 87 * 64;
        let code = make_x_code(
            hi + 3,
            &[],
            &[vec![0, 1, 6], vec![hi, hi + 1, hi + 2]],
        );
        assert_eq!(code.n_words, 88);
        let mut state = SearchState::new(&code, 16);
        select(&code, &mut state, 6);
        select(&code, &mut state, hi + 2);
        state.d4_scratch.ensure_words(88);
        state.d4_scratch.b0[..88].fill(0);
        state.d4_scratch.b1[..88].fill(0);
        state.d4_scratch.b2[..88].fill(0);
        state.d4_scratch.b2[0] = 3;
        state.d4_scratch.b2[87] = 3;
        state.d4_scratch.total = 8;
        state.d4_valid = true;

        let (ok, n4) = w27_bs_parent_d4_info(true, &state, 88);
        assert_eq!((ok, n4), (true, 4));
        let blk = state.trail_mark();
        let sel = state.select_mark();
        select(&code, &mut state, 0);
        let mut branch = [u64::MAX; 88];
        assert!(w27_parent_d4_child_step(
            &code,
            &state,
            88,
            n4,
            blk,
            sel,
            3,
            1,
            Some(&mut branch[..]),
        ));
        assert_eq!(branch[0], 2);
        assert!(branch[1..87].iter().all(|&w| w == 0));
        assert_eq!(branch[87], 3);
    }

    #[test]
    fn parity_mismatch_moves_raw_gaps_13_through_16_into_the_warm_band() {
        let wt = 1usize;
        let budget = 12usize;
        let rb = w27_bs_budget(true, wt, budget).unwrap();
        assert_eq!(rb, 11);
        for raw_gap in 13i64..=16 {
            let total = 4 * budget as i64 - raw_gap;
            let effective = 4 * rb as i64 - total;
            assert_eq!(effective, raw_gap - 4);
            assert!((9..=12).contains(&effective));
        }
    }
}

/// Wave 28 `W28-2a` (`w28_r2a_branch`, `out_w28_2a §3`, `#563` #2):
/// Deterministic 24-step Q24 fixed-point characteristic root `z = floor(2^24 / R)` solving
/// `sum_i (weights[i] / denom) * z^{deltas[i]} <= 1` (`z in [0, 1<<24]`; larger `z` <=> smaller `R`).
#[inline]
fn w28_char_root_inv_q24(deltas: &[u8], weights: &[u64], denom: u64) -> u64 {
    const ONE: u64 = 1u64 << 24;
    if deltas.is_empty() {
        return ONE;
    }
    let rhs: u128 = (denom.max(1) as u128) << 24;
    let eval = |z: u64| -> u128 {
        let mut sum: u128 = 0;
        for i in 0..deltas.len() {
            let d = deltas[i].max(1) as usize;
            let mut p: u128 = ONE as u128;
            let zu = z as u128;
            for _ in 0..d {
                p = (p * zu) >> 24;
            }
            sum += (weights[i] as u128) * p;
        }
        sum
    };
    if eval(ONE) <= rhs {
        return ONE;
    }
    let mut lo = 0u64;
    let mut hi = ONE;
    for _ in 0..24 {
        let mid = (lo + hi + 1) >> 1;
        if eval(mid) <= rhs {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Wave 28 `W28-2a` (`w28_r2a_branch`, `out_w28_2a §1-§3`, `#563` #2):
/// Wide-gap (`!state.d4_valid && d2_gap > 8`) characteristic-root & cumulative-sibling repaired-`D2`
/// branch chooser. Preserves the EXACT probed option order `[BranchOption { site, impossible }]` in
/// `state.w28_r2a_opts` so `p0.rs` executes every `impossible` mark in the exact cumulative-exclusion
/// state under which it was proved (zero re-sorting, zero heap allocations, 100% deterministic!).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_w28_r2a_wide_chooser(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    best: &mut usize,
    minavail: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    let cur_wt = *wt;
    let cur_b = *budget;
    if !code.single_word_checks
        || code.max_row > 10
        || cur_b < 6
        || state.d4_valid
        || !state.used_bitboard_d2
        || state.completion_denom != 2
    {
        return PruneDecision::Continue;
    }
    let parent_d2_gap = 2 * (cur_b as i64) - state.completion_total;
    if parent_d2_gap <= 8 {
        return PruneDecision::Continue;
    }
    if (state.defer_work_stealing && cur_wt <= a1::MAX_ORBITAL_DEPTH)
        || (state.a8_root_active && state.a8_front_q != u32::MAX && cur_wt <= 6)
    {
        return PruneDecision::Continue;
    }
    let allow_dw40 = matches!(isa_level, IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2);
    if allow_dw40 {
        run_w28_r2a_wide_chooser_inner::<true>(
            code,
            config,
            state,
            cur_wt,
            cur_b,
            parent_d2_gap,
            best,
            minavail,
            isa_level,
        )
    } else {
        run_w28_r2a_wide_chooser_inner::<false>(
            code,
            config,
            state,
            cur_wt,
            cur_b,
            parent_d2_gap,
            best,
            minavail,
            isa_level,
        )
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_w28_r2a_wide_chooser_inner<const ALLOW_DW40: bool>(
    code: &CsrCode,
    config: &SolverConfig,
    state: &mut SearchState,
    cur_wt: usize,
    cur_b: usize,
    parent_d2_gap: i64,
    best: &mut usize,
    minavail: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    let w6 = &config.w6;
    let use_coset = config.use_coset_pruning && code.g > 0;
    let orig_best = *best;
    if orig_best == usize::MAX || !state.unsatisfied(orig_best) {
        return PruneDecision::Continue;
    }

    let mut cand_rows = [0usize; 8];
    let mut cand_len = 1usize;
    cand_rows[0] = orig_best;
    let max_d = (minavail + 2).min(10).min(code.max_row);
    let mut scored_extra: [(u16, usize); 32] = [(0, usize::MAX); 32];
    let mut extra_len = 0usize;
    for deg in minavail..=max_d {
        let mut k = unsafe { *state.head.get_unchecked(deg) };
        while k >= 0 {
            let r = unsafe { *state.ids.get_unchecked(k as usize) } as usize;
            k = unsafe { *state.next.get_unchecked(k as usize) };
            if r == orig_best {
                continue;
            }
            let wd = if w6.w20_s85_wdeg {
                unsafe { *state.wdeg.get_unchecked(r) }
            } else {
                1u16
            };
            if extra_len < 32 {
                scored_extra[extra_len] = (wd, r);
                extra_len += 1;
            } else {
                let mut worst = 0usize;
                for i in 1..32 {
                    if scored_extra[i].0 < scored_extra[worst].0
                        || (scored_extra[i].0 == scored_extra[worst].0
                            && scored_extra[i].1 > scored_extra[worst].1)
                    {
                        worst = i;
                    }
                }
                if wd > scored_extra[worst].0
                    || (wd == scored_extra[worst].0 && r < scored_extra[worst].1)
                {
                    scored_extra[worst] = (wd, r);
                }
            }
        }
    }
    scored_extra[..extra_len].sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(_, r) in &scored_extra[..extra_len] {
        if cand_len == 8 {
            break;
        }
        cand_rows[cand_len] = r;
        cand_len += 1;
    }

    #[derive(Clone, Copy)]
    struct PlanRec {
        row: usize,
        is_control: bool,
        tie_key: usize,
        z0: u64,
        z_phi: u64,
        surv: usize,
        opt_len: u8,
        opts: [crate::state::BranchOption; 16],
    }

    let mut plans: [PlanRec; 16] = [PlanRec {
        row: 0,
        is_control: false,
        tie_key: usize::MAX,
        z0: 0,
        z_phi: 0,
        surv: usize::MAX,
        opt_len: 0,
        opts: [crate::state::BranchOption {
            site: 0,
            score: 0,
            impossible: false,
        }; 16],
    }; 16];
    let mut plan_cnt = 0usize;
    let mut z0_star = 0u64;
    let phi_parent = (1 + (parent_d2_gap / 2)).max(1) as u64;

    let site_unsat_deg = |st: &SearchState, q: usize| -> i32 {
        let mut s = 0i32;
        for &packed in code.vc_packed(q) {
            let crow = (packed >> 6) as usize;
            s += st.unsatisfied(crow) as i32;
        }
        s
    };

    for ci in 0..cand_len {
        let r = cand_rows[ci];
        let mut raw_sites = [0u32; 16];
        let mut raw_len = 0usize;
        let mut av = state.avail_word(code, r);
        if code.has_u16_hr {
            let hr = code.hr_u16(r);
            while av != 0 {
                let bi = av.trailing_zeros() as usize;
                av &= av - 1;
                if raw_len < 16 {
                    raw_sites[raw_len] = unsafe { *hr.get_unchecked(bi) } as u32;
                    raw_len += 1;
                }
            }
        } else {
            let hr = code.hr(r);
            while av != 0 {
                let bi = av.trailing_zeros() as usize;
                av &= av - 1;
                if raw_len < 16 {
                    raw_sites[raw_len] = unsafe { *hr.get_unchecked(bi) };
                    raw_len += 1;
                }
            }
        }
        if raw_len == 0 || raw_len > 10 {
            continue;
        }

        let mut ctrl_ord = [0u32; 16];
        ctrl_ord[..raw_len].copy_from_slice(&raw_sites[..raw_len]);
        let mut deg_cache = [0i32; 16];
        for i in 0..raw_len {
            deg_cache[i] = site_unsat_deg(state, ctrl_ord[i] as usize);
        }
        for i in 1..raw_len {
            let ks = ctrl_ord[i];
            let kd = deg_cache[i];
            let mut j = i;
            while j > 0
                && (deg_cache[j - 1] < kd || (deg_cache[j - 1] == kd && ctrl_ord[j - 1] > ks))
            {
                ctrl_ord[j] = ctrl_ord[j - 1];
                deg_cache[j] = deg_cache[j - 1];
                j -= 1;
            }
            ctrl_ord[j] = ks;
            deg_cache[j] = kd;
        }

        let mut ov_ord = [0u32; 16];
        let mut has_ov_plan = false;
        let mut best_partner = usize::MAX;
        let mut best_shared = 1usize;
        let mut best_p_deg = usize::MAX;
        let mut partner_seen = [usize::MAX; 32];
        let mut partner_cnt = [0u8; 32];
        let mut p_len = 0usize;
        for &q_u32 in &ctrl_ord[..raw_len] {
            for &packed in code.vc_packed(q_u32 as usize) {
                let pr = (packed >> 6) as usize;
                if pr == r || !state.unsatisfied(pr) {
                    continue;
                }
                let mut found_p = None;
                for idx in 0..p_len {
                    if partner_seen[idx] == pr {
                        found_p = Some(idx);
                        break;
                    }
                }
                if let Some(idx) = found_p {
                    partner_cnt[idx] = partner_cnt[idx].saturating_add(1);
                } else if p_len < 32 {
                    partner_seen[p_len] = pr;
                    partner_cnt[p_len] = 1;
                    p_len += 1;
                }
            }
        }
        for idx in 0..p_len {
            let s_cnt = partner_cnt[idx] as usize;
            if s_cnt < 2 || s_cnt >= raw_len {
                continue;
            }
            let pr = partner_seen[idx];
            let p_deg = state.avail_word(code, pr).count_ones() as usize;
            if s_cnt > best_shared
                || (s_cnt == best_shared
                    && (p_deg < best_p_deg || (p_deg == best_p_deg && pr < best_partner)))
            {
                best_shared = s_cnt;
                best_p_deg = p_deg;
                best_partner = pr;
            }
        }
        if best_partner != usize::MAX {
            let mut sh_idx = 0usize;
            let mut pr_buf = [0u32; 16];
            let mut pr_idx = 0usize;
            for &q_u32 in &ctrl_ord[..raw_len] {
                let mut in_p = false;
                for &packed in code.vc_packed(q_u32 as usize) {
                    if ((packed >> 6) as usize) == best_partner {
                        in_p = true;
                        break;
                    }
                }
                if in_p {
                    ov_ord[sh_idx] = q_u32;
                    sh_idx += 1;
                } else {
                    pr_buf[pr_idx] = q_u32;
                    pr_idx += 1;
                }
            }
            ov_ord[sh_idx..sh_idx + pr_idx].copy_from_slice(&pr_buf[..pr_idx]);
            if ov_ord[..raw_len] != ctrl_ord[..raw_len] {
                has_ov_plan = true;
            }
        }

        let num_variants = if has_ov_plan { 2usize } else { 1usize };
        for var in 0..num_variants {
            if plan_cnt >= 16 {
                break;
            }
            let ord = if var == 0 {
                &ctrl_ord[..raw_len]
            } else {
                &ov_ord[..raw_len]
            };

            let plan_blk = state.trail_mark();
            let saved_exact_wt = state.s12_exact_wt;
            let mut opts = [crate::state::BranchOption {
                site: 0,
                score: 0,
                impossible: false,
            }; 16];
            let mut deltas = [1u8; 16];
            let mut w_ones = [1u64; 16];
            let mut w_phi = [1u64; 16];
            let mut surv = 0usize;
            let mut found_witness: Option<Witness> = None;
            let mut prefix_dead = false;

            for i in 0..raw_len {
                let q_u32 = ord[i];
                let q = q_u32 as usize;
                if prefix_dead || state.is_forbidden(q) {
                    opts[i] = crate::state::BranchOption {
                        site: q_u32,
                        score: 0,
                        impossible: true,
                    };
                    continue;
                }
                let p_blk = state.trail_mark();
                let p_sel = state.select_mark();
                state.block_site(code, q);
                state.flip_add(code, q, use_coset);
                let mut p_wt = cur_wt + 1;
                let mut p_b = cur_b - 1;
                let mut alive = true;
                let mut child_g2 = (2 * p_b) as i64;

                if state.bad > 0 {
                    alive = false;
                } else if state.sw == 0 {
                    // Cond S70-1: NEVER mark trivial `sw == 0` as impossible!
                    if code.is_nontrivial_fast(state.selected.words(), &state.selected_list)
                        && code.stab_basis.is_nontrivial_words(state.selected.words())
                    {
                        let sup = state.selected.support();
                        found_witness = Some(Witness {
                            weight: sup.len(),
                            support: sup,
                        });
                    } else {
                        child_g2 = 0;
                    }
                } else {
                    if w6.w28_r3b_coset
                        && code.w28_comp.active
                        && !a11::check_w28_comp_coset(code, state, q)
                    {
                        alive = false;
                    }
                    if alive
                        && (w6.w9_a11_2g || w6.w11_a2_span)
                        && code.a11_active
                        && !code.a11_v2_mode
                        && !a11::on_push_site(code, state, q, w6.w9_a11_chain)
                    {
                        alive = false;
                    }
                    if alive {
                        match probe_incremental_s1a(
                            code,
                            state,
                            q,
                            true,
                            false,
                            p_blk,
                            &mut p_wt,
                            &mut p_b,
                            use_coset,
                        ) {
                            PruneDecision::Continue => {}
                            PruneDecision::Prune(_) => {
                                if !(state.sw == 0 && state.bad == 0) {
                                    alive = false;
                                }
                            }
                            PruneDecision::Witness(wit) => found_witness = Some(wit),
                        }
                    }
                    if alive
                        && found_witness.is_none()
                        && state.sw > 0
                        && w6.w28_r3b_coset
                        && code.w28_comp.active
                        && state.selected_list.len() > p_sel + 1
                    {
                        let end_sel = state.selected_list.len();
                        for si in (p_sel + 1)..end_sel {
                            let fv = state.selected_list[si] as usize;
                            if !a11::check_w28_comp_coset(code, state, fv) {
                                alive = false;
                                break;
                            }
                        }
                    }
                    if alive
                        && found_witness.is_none()
                        && state.sw > 0
                        && w6.w20_s87_parity
                        && code.s87_active
                        && (w6.w21_clean_cpu || code.s87_ker_len > 1)
                    {
                        if matches!(
                            s18_tightker::s87_eval_node_or_probe(
                                code,
                                state,
                                p_wt,
                                &mut p_b,
                                false,
                                false,
                                w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin,
                            ),
                            PruneDecision::Prune(_)
                        ) {
                            alive = false;
                        }
                    }
                    if alive && found_witness.is_none() && state.sw > 0 {
                        match p0::probe_dual_prune_fast_inline::<ALLOW_DW40>(
                            code, config, state, p_b, false, isa_level,
                        ) {
                            None => alive = false,
                            Some((d2_gap, _, _)) => {
                                child_g2 = d2_gap.max(0);
                            }
                        }
                    }
                }

                state.s1_unit_q.clear();
                state.s1_sat_q.clear();
                state.unselect_to(code, p_sel, use_coset);
                state.unblock_to(code, p_blk);
                state.s12_exact_wt = saved_exact_wt;

                if let Some(wit) = found_witness {
                    state.unblock_to(code, plan_blk);
                    state.used_bitboard_d2 = false;
                    return PruneDecision::Witness(wit);
                }

                opts[i] = crate::state::BranchOption {
                    site: q_u32,
                    score: 0,
                    impossible: !alive,
                };
                if alive {
                    let delta = p_wt.saturating_sub(cur_wt).clamp(1, 16) as u8;
                    deltas[surv] = delta;
                    w_ones[surv] = 1;
                    w_phi[surv] = (1 + (child_g2 / 2)).max(1) as u64;
                    surv += 1;
                }

                state.block_site(code, q);
                for &packed in code.vc_packed(q) {
                    let crow = (packed >> 6) as usize;
                    if state.unsatisfied(crow) && state.avail_word(code, crow) == 0 {
                        prefix_dead = true;
                        break;
                    }
                }
            }

            state.unblock_to(code, plan_blk);
            state.s12_exact_wt = saved_exact_wt;

            if surv == 0 {
                state.used_bitboard_d2 = false;
                return PruneDecision::Prune(PruneReason::Custom);
            }

            let z0 = w28_char_root_inv_q24(&deltas[..surv], &w_ones[..surv], 1);
            let z_phi = w28_char_root_inv_q24(&deltas[..surv], &w_phi[..surv], phi_parent);
            let is_ctrl = var == 0;
            if is_ctrl && z0 > z0_star {
                z0_star = z0;
            }
            let tie_key = (if r == orig_best { 0usize } else { r + 1 }) * 2 + var;
            plans[plan_cnt] = PlanRec {
                row: r,
                is_control: is_ctrl,
                tie_key,
                z0,
                z_phi,
                surv,
                opt_len: raw_len as u8,
                opts,
            };
            plan_cnt += 1;
            if surv == 1 {
                break;
            }
        }
        if plan_cnt > 0 && plans[plan_cnt - 1].surv == 1 {
            break;
        }
    }

    state.used_bitboard_d2 = false;
    if plan_cnt == 0 {
        return PruneDecision::Continue;
    }

    let mut win_idx = 0usize;
    let mut have_win = false;
    for i in 0..plan_cnt {
        let p = &plans[i];
        if p.z0.saturating_add(2) < z0_star {
            continue;
        }
        let better = if !have_win {
            true
        } else {
            let w = &plans[win_idx];
            (p.z_phi, p.z0, usize::MAX - p.surv, usize::MAX - p.tie_key)
                > (w.z_phi, w.z0, usize::MAX - w.surv, usize::MAX - w.tie_key)
        };
        if better {
            win_idx = i;
            have_win = true;
        }
    }
    if !have_win {
        for i in 0..plan_cnt {
            if plans[i].is_control {
                win_idx = i;
                break;
            }
        }
    }

    let win = &plans[win_idx];
    *best = win.row;
    let n_o = win.opt_len as usize;
    state.w28_r2a_opts[..n_o].copy_from_slice(&win.opts[..n_o]);
    state.w28_r2a_opt_len = win.opt_len;
    state.w28_r2a_has_opts = true;
    state.sb_ran = true;
    PruneDecision::Continue
}

#[cfg(test)]
mod w28_r2a_tests {
    use super::*;

    #[test]
    fn w28_char_root_exact_ordering() {
        let z5 = w28_char_root_inv_q24(&[1; 5], &[1; 5], 1);
        let z6 = w28_char_root_inv_q24(&[1; 6], &[1; 6], 1);
        assert!(z5 > z6);
        assert!((z5 as i64 - ((1i64 << 24) / 5)).abs() <= 2);
        assert!((z6 as i64 - ((1i64 << 24) / 6)).abs() <= 2);

        let z3_2 = w28_char_root_inv_q24(&[2, 2, 2], &[1, 1, 1], 1);
        let z2_1 = w28_char_root_inv_q24(&[1, 1], &[1, 1], 1);
        assert!(z3_2 > z2_1);
        assert_eq!(w28_char_root_inv_q24(&[1], &[1], 1), 1u64 << 24);
    }
}

#[cfg(test)]
mod w29_s14_split_tests {
    use super::*;
    use crate::protocols::w27_tjoin::bt_fixture;
    use crate::w6_flags::W6Flags;
    use core::mem::MaybeUninit;

    #[test]
    fn prefix_reuse_exposes_only_the_current_words() {
        let mut words = WordPrefix::<88>::new();
        assert!(words.is_empty());

        words.reset_with(88, |i| i as u64 + 1);
        assert_eq!(words[87], 88);

        words.set_from(&[13, 21]);
        assert_eq!(words.as_slice(), &[13, 21]);

        words.clear();
        words.push(34);
        assert_eq!(words.as_mut_slice(), &mut [34]);
    }

    #[test]
    fn first_fold_overwrites_both_masks_and_later_folds_combine() {
        let mut u = WordPrefix::<88>::new();
        let mut f1 = WordPrefix::<88>::new();
        let mut have = false;

        fold_live_branch(&mut u, &mut f1, &mut have, &[1, 2], &[7, 3]);
        fold_live_branch(&mut u, &mut f1, &mut have, &[4, 1], &[2, 1]);
        assert!(have);
        assert_eq!(u.as_slice(), &[5, 3]);
        assert_eq!(f1.as_slice(), &[2, 1]);

        have = false;
        fold_live_branch(&mut u, &mut f1, &mut have, &[], &[]);
        assert!(have);
        assert!(u.is_empty());
        assert!(f1.is_empty());
    }

    #[test]
    fn cleanup_resets_only_sites_published_by_this_call() {
        let mut hints = [19u8; 8];
        let mut probed = PushBuf::<(u32, bool, i64), 64>::new();
        for (site, alive) in [(6, true), (2, false)] {
            let index = probed.len();
            probed.push((site, alive, 5));
            hints[site as usize] = index as u8;
        }
        clear_probe_hints(&mut hints, &probed);
        assert_eq!(hints, [19, 19, u8::MAX, 19, 19, 19, u8::MAX, 19]);
    }

    #[test]
    fn borrowed_and_custom_potentials_match_the_original_selector() {
        let mut custom = MaybeUninit::uninit();
        for mode in [0, 1, 2, u8::MAX] {
            for gap in -3..=101 {
                let table = w25b_mono_table_ref(mode, gap, &mut custom);
                assert_eq!(table, &select_w25b_mono_table(mode, gap));
            }
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct LookaheadObs {
        decision_tag: u8,
        witness_support: Vec<usize>,
        wt: usize,
        budget: usize,
        best: usize,
        free_mask: Vec<u64>,
        block_trail: Vec<u32>,
        selected_list: Vec<u32>,
        hints_valid: bool,
        hints_len: u8,
        hints_row_id: u32,
        hints_live_mask: u16,
        hints_site: [u32; 10],
        hints_g2: [i32; 10],
        wdeg: Vec<u16>,
        s46_restarts: u8,
        sb_ran: bool,
        prep_restart: bool,
        s18_rearm: bool,
    }

    fn observe(
        state: &SearchState,
        wt: usize,
        budget: usize,
        best: usize,
        dec: PruneDecision,
    ) -> LookaheadObs {
        assert!(
            state.s14_probe_hint.iter().all(|&h| h == u8::MAX),
            "all probe hints must be cleared on return"
        );
        let (decision_tag, witness_support) = match dec {
            PruneDecision::Continue => (0, Vec::new()),
            PruneDecision::Prune(_) => (1, Vec::new()),
            PruneDecision::Witness(w) => (2, w.support),
        };
        LookaheadObs {
            decision_tag,
            witness_support,
            wt,
            budget,
            best,
            free_mask: state.free_mask.to_vec(),
            block_trail: state.block_trail.clone(),
            selected_list: state.selected_list.clone(),
            hints_valid: state.s76_hints.valid,
            hints_len: state.s76_hints.len,
            hints_row_id: state.s76_hints.row_id,
            hints_live_mask: state.s76_hints.live_mask,
            hints_site: state.s76_hints.site,
            hints_g2: state.s76_hints.child_g2,
            wdeg: state.wdeg.clone(),
            s46_restarts: state.s46_restarts,
            sb_ran: state.sb_ran,
            prep_restart: state.prep_restart,
            s18_rearm: state.s18_rearm,
        }
    }

    fn supported_tiers() -> Vec<IsaLevel> {
        const TIERS: &[IsaLevel] = &[
            IsaLevel::Scalar,
            #[cfg(target_arch = "x86_64")]
            IsaLevel::Popcnt,
            #[cfg(target_arch = "x86_64")]
            IsaLevel::PopcntBmi2,
            #[cfg(target_arch = "x86_64")]
            IsaLevel::Avx2,
            #[cfg(target_arch = "x86_64")]
            IsaLevel::Avx512Vpopcntdq,
        ];
        TIERS
            .iter()
            .copied()
            .filter(|&isa| crate::simd::resolve_isa_level(Some(isa)) == Ok(isa))
            .collect()
    }

    fn build_lookahead_code() -> CsrCode {
        let mut hz: Vec<Vec<usize>> = Vec::new();
        for g in 0..16usize {
            let b = 4 * g;
            hz.push(vec![b, b + 1, b + 2, 64 + g]);
            hz.push(vec![b + 1, b + 2, b + 3, 80 + g]);
        }
        hz.push(vec![0, 4, 8, 12, 100]);
        hz.push(vec![1, 5, 9, 13, 101]);
        hz.push(vec![2, 6, 10, 14, 102]);
        let ids: Vec<usize> = (0..hz.len()).collect();
        bt_fixture::code(128, &hz, &ids)
    }

    #[test]
    fn five_tier_s23_and_s76_lookahead_equivalence() {
        let tiers = supported_tiers();
        assert!(tiers.contains(&IsaLevel::Scalar));

        let run_s23_case = |isa: IsaLevel| -> LookaheadObs {
            std::thread::scope(|s| {
                s.spawn(move || {
                    let code = build_lookahead_code();
                    let mut config = SolverConfig::default();
                    config.cutoff = 18;
                    config.use_coset_pruning = false;
                    config.w6 = W6Flags::from_protocol_token("p_best_w28+s2p+pd2").unwrap();
                    config.w6.w12_s23_turbo = true;
                    config.w6.w12_s29_zero = true;
                    config.w6.w15_s46 = true;
                    config.w6.w15_s47b = true;
                    config.w6.w16_s53a_expgap = true;
                    let mut state = SearchState::new(&code, 18);
                    state.block_site(&code, 0);
                    state.flip_add(&code, 0, false);
                    state.block_site(&code, 4);
                    state.flip_add(&code, 4, false);
                    state.d4_scratch.ensure_words(code.n_words);
                    state.d4_scratch.b0[..code.n_words].fill(0);
                    state.d4_scratch.b1[..code.n_words].fill(0);
                    state.d4_scratch.b2[..code.n_words].fill(0);
                    state.d4_scratch.b2[0] = 0b1111_0000_1110;
                    state.d4_scratch.total = 4 * 14 - 4;
                    state.d4_valid = true;
                    let mut wt = 2usize;
                    let mut budget = 14usize;
                    let mut best = 0usize;
                    let dec = run_s23_lookahead(
                        &code, &config, &mut state, &mut wt, &mut budget, &mut best, 3, isa,
                    );
                    observe(&state, wt, budget, best, dec)
                })
                .join()
                .unwrap()
            })
        };

        let ref_s23 = run_s23_case(IsaLevel::Scalar);
        for &isa in &tiers {
            if isa != IsaLevel::Scalar {
                assert_eq!(run_s23_case(isa), ref_s23, "S23 mismatch on {isa:?}");
            }
        }

        // Case 2a (`conj_active = true`, tight gap `d4_gap = 6`) and Case 2b (`conj_active = false`,
        // `d4_gap = 10`, even `wt = 2`, `w20_s86_2stage = true`, directly exercising Phase C S86
        // `!conj_active` `u_all` + `f1_all` initialization!).
        for d4_gap in [6i64, 10i64] {
            let run_s76_case = |isa: IsaLevel| -> LookaheadObs {
                std::thread::scope(|s| {
                    s.spawn(move || {
                        let code = build_lookahead_code();
                        let mut config = SolverConfig::default();
                        config.cutoff = 18;
                        config.use_coset_pruning = false;
                        config.w6 = W6Flags::from_protocol_token("p_best_w28+s2p+pd2").unwrap();
                        config.w6.w20_s86_2stage = true;
                        config.w6.w18_2_s76_fast = true;
                        config.w6.w29_s76_failfirst = true;
                        let mut state = SearchState::new(&code, 18);
                        state.block_site(&code, 0);
                        state.flip_add(&code, 0, false);
                        state.block_site(&code, 4);
                        state.flip_add(&code, 4, false);
                        state.d4_scratch.ensure_words(code.n_words);
                        state.d4_scratch.b0[..code.n_words].fill(0);
                        state.d4_scratch.b1[..code.n_words].fill(0);
                        state.d4_scratch.b2[..code.n_words].fill(0);
                        state.d4_scratch.b2[0] = 0b1111_0000_1110;
                        state.d4_scratch.total = 4 * 14 - d4_gap;
                        state.d4_valid = true;
                        let mut wt = 2usize;
                        let mut budget = 14usize;
                        let mut best = 0usize;
                        let dec = run_s76_d2_lookahead(
                            &code, &config, &mut state, &mut wt, &mut budget, &mut best, 3, isa,
                        );
                        observe(&state, wt, budget, best, dec)
                    })
                    .join()
                    .unwrap()
                })
            };

            let ref_s76 = run_s76_case(IsaLevel::Scalar);
            for &isa in &tiers {
                if isa != IsaLevel::Scalar {
                    assert_eq!(
                        run_s76_case(isa),
                        ref_s76,
                        "S76 (d4_gap={d4_gap}) mismatch on {isa:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_pow150_84_monotone_and_unsaturated_up_to_w42() {
        const Q_CERT: i64 = crate::protocols::w29_pp1_simplex::Q_CERT;
        for i in 0..49 {
            assert_eq!(POW_150_84[i], POW_150[i], "mismatch at index {i}");
        }
        for i in 1..86 {
            assert!(POW_150_84[i] > POW_150_84[i - 1], "non-monotone at {i}");
        }
        assert!(16u64.checked_mul(POW_150_84[84]).is_some());
        let mut prev = 0u64;
        for g in 0..=84i64 {
            let v0 = pow150_q20(g * Q_CERT);
            assert_eq!(v0, POW_150_84[g as usize]);
            if g > 0 {
                assert!(v0 > prev, "non-monotone pow150_q20 at g={g}");
            }
            if g < 84 {
                let v_mid = pow150_q20(g * Q_CERT + (Q_CERT >> 1));
                assert!(v_mid > v0 && v_mid < POW_150_84[(g + 1) as usize]);
            }
            prev = v0;
        }
        assert!(pow150_q20(48 * Q_CERT) < pow150_q20(64 * Q_CERT));
        assert!(pow150_q20(64 * Q_CERT) < pow150_q20(84 * Q_CERT));
        assert_eq!(pow150_q20(100 * Q_CERT), POW_150_84[84]);
    }

    #[test]
    fn sb2_one_ply_and_two_ply_witness_and_trivial_zero_syn() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;

        let make_fixture = |rows: Vec<Vec<usize>>, stab: Vec<usize>| -> CsrCode {
            let checks = rows
                .into_iter()
                .map(|sup| BitVec::from_support(28, &sup).unwrap())
                .collect();
            let stabilizers = vec![BitVec::from_support(28, &stab).unwrap()];
            let prob = SectorProblem {
                label: "sb2_fixture".to_string(),
                sector: Sector::X,
                n: 28,
                checks,
                stabilizers,
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: Vec::new(),
            };
            CsrCode::from_sector_problem(&prob).expect("csr")
        };

        // 1. One-ply fixture (`#118` §3): `{0,2,3}`, `{0,1}`, disjoint pairs `{4,5}..={26,27}`; stab `{0,1,2}`.
        let mut rows1 = vec![vec![0, 2, 3], vec![0, 1]];
        for q in (4..28).step_by(2) {
            rows1.push(vec![q, q + 1]);
        }
        let code1 = make_fixture(rows1, vec![0, 1, 2]);
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 28;
        cfg.use_coset_pruning = false;
        cfg.w6 = W6Flags::from_protocol_token("w28-base+s2p+sb2").unwrap();
        assert!(cfg.w6.w29_upper_sb2_at(&code1, 2, 26));
        assert!(!cfg.w6.w29_upper_sb2_at(&code1, 2, 23)); // W=25 Guardrail-20 off

        let sync_unsat = |code: &CsrCode, st: &mut SearchState| {
            st.unsat_count = 0;
            for r in 0..code.m {
                if st.unsatisfied(r) {
                    st.ids[st.unsat_count] = r as u32;
                    st.unsat_count += 1;
                }
            }
        };

        let mut st1 = SearchState::new(&code1, 28);
        st1.block_site(&code1, 0);
        st1.flip_add(&code1, 0, false);
        st1.block_site(&code1, 1);
        st1.flip_add(&code1, 1, false);
        sync_unsat(&code1, &mut st1);
        let (mut wt1, mut b1, mut best1) = (2usize, 26usize, 0usize);
        let dec1 = run_s76_d2_lookahead(
            &code1,
            &cfg,
            &mut st1,
            &mut wt1,
            &mut b1,
            &mut best1,
            2,
            IsaLevel::Scalar,
        );
        assert!(
            st1.s14_probe_hint.iter().all(|&h| h == u8::MAX),
            "s14_probe_hint must be cleared on Witness exit"
        );
        match dec1 {
            PruneDecision::Witness(w) => assert_eq!(w.support, vec![0, 1, 3]),
            other => panic!("expected 1-ply Witness [0,1,3], got {other:?}"),
        }

        // 2. Two-ply fixture (`#118` §3): `{0,2,5}`, `{2,3,4}`, `{0,1}`, disjoint pairs `{6,7}..={26,27}`; stab `{0,1,2,3}`.
        let mut rows2 = vec![vec![0, 2, 5], vec![2, 3, 4], vec![0, 1]];
        for q in (6..28).step_by(2) {
            rows2.push(vec![q, q + 1]);
        }
        let code2 = make_fixture(rows2, vec![0, 1, 2, 3]);
        let mut st2 = SearchState::new(&code2, 28);
        st2.block_site(&code2, 0);
        st2.flip_add(&code2, 0, false);
        st2.block_site(&code2, 1);
        st2.flip_add(&code2, 1, false);
        sync_unsat(&code2, &mut st2);
        let (mut wt2, mut b2, mut best2) = (2usize, 26usize, 0usize);
        let dec2 = run_s76_d2_lookahead(
            &code2,
            &cfg,
            &mut st2,
            &mut wt2,
            &mut b2,
            &mut best2,
            2,
            IsaLevel::Scalar,
        );
        assert!(
            st2.s14_probe_hint.iter().all(|&h| h == u8::MAX),
            "s14_probe_hint must be cleared on 2-ply Witness exit"
        );
        match dec2 {
            PruneDecision::Witness(w) => assert_eq!(w.support, vec![0, 1, 2, 4]),
            other => panic!("expected 2-ply Witness [0,1,2,4], got {other:?}"),
        }

        // 3. Forced-1 `deg_in == 2` survival regression guard (`#1096` §1):
        // Outer check `{0,2,3}`: `s=3` prunes (`{3,11}` -> `{0,1,11}` bad); `s=2` yields inner
        // `deg_in == 2` check `{2,4,5}` where `u_0=4` prunes (`{4,6}` -> `{0,1,6}` bad) and
        // excluding `4=0` unit-forces `u_1=5=1` with `sw > 0` (`{5,7,8}` unsat) and live
        // witness `{0,1,2,5,7}` -> `s=2` MUST survive (never false-prune!).
        let mut rows3 = vec![
            vec![0, 2, 3],
            vec![0, 1],
            vec![2, 4, 5],
            vec![4, 6],
            vec![0, 1, 6],
            vec![5, 7, 8],
            vec![3, 11],
            vec![0, 1, 11],
        ];
        for q in (12..28).step_by(2) {
            rows3.push(vec![q, q + 1]);
        }
        let code3 = make_fixture(rows3, vec![0, 1, 2, 3]);
        let mut st3 = SearchState::new(&code3, 28);
        st3.block_site(&code3, 0);
        st3.flip_add(&code3, 0, false);
        st3.block_site(&code3, 1);
        st3.flip_add(&code3, 1, false);
        sync_unsat(&code3, &mut st3);
        let (mut wt3, mut b3, mut best3) = (2usize, 26usize, 0usize);
        let dec3 = run_s76_d2_lookahead(
            &code3,
            &cfg,
            &mut st3,
            &mut wt3,
            &mut b3,
            &mut best3,
            2,
            IsaLevel::Scalar,
        );
        assert!(
            matches!(dec3, PruneDecision::Continue),
            "deg_in==2 forced-1 live branch must survive, got {dec3:?}"
        );
        assert!(
            !st3.is_forbidden(2) && st3.is_forbidden(3) && st3.prep_restart,
            "s=2 must stay alive while dead s=3 is blocked with prep_restart"
        );

        // 4. Five-tier ISA equivalence for `+sb2` at `wt = 2, budget = 24` (`W = 26`).
        let tiers = supported_tiers();
        let run_sb2_tier = |isa: IsaLevel| -> LookaheadObs {
            std::thread::scope(|s| {
                s.spawn(move || {
                    let code = build_lookahead_code();
                    let mut config = SolverConfig::default();
                    config.cutoff = 26;
                    config.use_coset_pruning = false;
                    config.w6 = W6Flags::from_protocol_token("w28-base+s2p+sb2").unwrap();
                    let mut state = SearchState::new(&code, 26);
                    state.block_site(&code, 0);
                    state.flip_add(&code, 0, false);
                    state.block_site(&code, 4);
                    state.flip_add(&code, 4, false);
                    state.unsat_count = 0;
                    for r in 0..code.m {
                        if state.unsatisfied(r) {
                            state.ids[state.unsat_count] = r as u32;
                            state.unsat_count += 1;
                        }
                    }
                    let (mut wt, mut budget, mut best) = (2usize, 24usize, 0usize);
                    let dec = run_s76_d2_lookahead(
                        &code,
                        &config,
                        &mut state,
                        &mut wt,
                        &mut budget,
                        &mut best,
                        3,
                        isa,
                    );
                    observe(&state, wt, budget, best, dec)
                })
                .join()
                .unwrap()
            })
        };
        let ref_sb2 = run_sb2_tier(IsaLevel::Scalar);
        for &isa in &tiers {
            if isa != IsaLevel::Scalar {
                assert_eq!(run_sb2_tier(isa), ref_sb2, "SB2 mismatch on {isa:?}");
            }
        }
    }

    #[test]
    fn trivial_probe_cannot_reach_either_bb_pruner() {
        let direct_alive = true;
        let propagated_alive = s70_keep_on_s1a_prune(true, true);
        assert!(propagated_alive);
        for alive in [direct_alive, propagated_alive] {
            assert!(!s70_bb_candidate(alive, true, false));
        }
        assert!(!s70_keep_on_s1a_prune(false, true));
        assert!(!s70_keep_on_s1a_prune(true, false));
        assert!(s70_bb_candidate(true, true, true));
    }
}
