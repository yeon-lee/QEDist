//! Protocol `W9-A2` (`A11-Span`) & Wave 11 `W11-A2` (`A11-v2` / `S2-MultiSpan`):
//! Zero-Trail Incremental Multi-Generator Stabilizer Coset Pruning & Blocking.
//!
//! Strictly implements:
//! - `docs/proposals/algebra_protocols.md §16.2` (Theorems `A11.1–A11.2`) & `§17.3` (Theorem `A12.4`)
//! - `verify/soundness_audit.md §12, §14` (`Cond W9-A2-1..8c`, `Cond W11-A2-1..7c`):
//!   - `Cond W9-A2-1` / `Cond W11-A2-7b`: strict `z.is_empty()` guard & `[u16; 24]` overflow cap.
//!   - `Cond W9-A2-2` / `Cond W11-A2-2/3/7c`: pre-`S2` immutable `a11_gr8`/`a11_wt`/`a11_vg` and
//!     exact `orig_wt` + `s2_rank` (`wrapping_sub(anchor)`) comparison in `check_a11_vec`.
//!   - `Cond W11-A2-1/7a`: zero-tax gate `w_max <= 6 || (w_max <= 8 && w_min <= 6)` (non-empty `w > 0`),
//!     strictly `a11_active = false` on uniform `w >= 8` BB/GB/CPM, `w = 7` LP, or `A1b` sectors.
//!   - `Cond W11-A2-5`: deterministic `(delta ASC, len ASC, lex ASC)` beam tie-breaking & ascending blocks.

use crate::csr::CsrCode;
use crate::state::SearchState;

/// Sorted symmetric difference `out = a ^ b` of two strictly ascending `u16` slices.
/// Returns `Some(len)` if `len <= out.len()`, or `None` if output would overflow `out.len()`.
#[inline(always)]
fn sorted_xor_u16(a: &[u16], b: &[u16], out: &mut [u16]) -> Option<usize> {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut k = 0usize;
    let na = a.len();
    let nb = b.len();
    let cap = out.len();
    while i < na && j < nb {
        let av = unsafe { *a.get_unchecked(i) };
        let bv = unsafe { *b.get_unchecked(j) };
        if av < bv {
            if k >= cap {
                return None;
            }
            unsafe {
                *out.get_unchecked_mut(k) = av;
            }
            k += 1;
            i += 1;
        } else if bv < av {
            if k >= cap {
                return None;
            }
            unsafe {
                *out.get_unchecked_mut(k) = bv;
            }
            k += 1;
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    while i < na {
        if k >= cap {
            return None;
        }
        unsafe {
            *out.get_unchecked_mut(k) = *a.get_unchecked(i);
        }
        k += 1;
        i += 1;
    }
    while j < nb {
        if k >= cap {
            return None;
        }
        unsafe {
            *out.get_unchecked_mut(k) = *b.get_unchecked(j);
        }
        k += 1;
        j += 1;
    }
    Some(k)
}

/// Check composite stabilizer `z in row(G_stab)` against current `state.selected` (`orig_wt`)
/// under `s2_rank` (`wrapping_sub(anchor)`).
/// Returns `false` to prune immediately; otherwise blocks any free `u in z` (in ascending site
/// order) when `2*ov == |z|` and `q_min(z) in S`, returning `false` if any incident unsatisfied
/// check hits `available == 0`.
#[inline(always)]
fn check_a11_vec(code: &CsrCode, state: &mut SearchState, z: &[u16]) -> bool {
    // Cond W9-A2-1 / Cond W11-A2-7b: rank-deficient zero-XOR guard!
    let zl = z.len();
    if zl == 0 {
        return true;
    }
    let mut ov = 0usize;
    for &u_u16 in z {
        if state.selected.get(u_u16 as usize) {
            ov += 1;
        }
    }
    let two_ov = ov << 1;
    if two_ov > zl {
        return false;
    }
    if two_ov == zl {
        // Cond W9-A2-2 / Cond W11-A2-3: exact `s2_rank` minimum `argmin (u as u32).wrapping_sub(anchor)`!
        let anchor = code.anchor_site as u32;
        let mut best_u = z[0] as usize;
        let mut best_rank = (z[0] as u32).wrapping_sub(anchor);
        for &u_u16 in &z[1..] {
            let r = (u_u16 as u32).wrapping_sub(anchor);
            if r < best_rank {
                best_rank = r;
                best_u = u_u16 as usize;
            }
        }
        if !state.selected.get(best_u) {
            return false;
        }
        // `q_min(z) in S`: every free `u in z \ S` is provably `0` (`Theorem A11.1(3)` / `A12.4(3)`).
        // `z` is strictly ascending; keep `s1_unit_q` clean so child `S1a::pre_bound` harvests unit cascades (`#464` #3).
        for &u_u16 in z {
            let u = u_u16 as usize;
            if !state.is_forbidden(u) {
                state.block_site(code, u);
                if code.single_word_checks {
                    for &packed in code.vc_packed(u) {
                        let row = (packed >> 6) as usize;
                        if state.unsatisfied(row) && state.avail_word(code, row) == 0 {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Wave 20 `W20-A11-Tri` (`#924`/`#925`, `Thm W20-A4.1`) + Wave 25B `G03a` (`HalfBank` saturation):
/// strict weight-drop (`2 * ov > w`) + reversible `2 * ov == w` saturation blocking on `w in 6..=12`!
#[inline(always)]
fn check_a11_tri_strict(code: &CsrCode, state: &mut SearchState, v: usize) -> bool {
    if code.a11_tri_sat_active {
        if state.selected_list.len() < (code.a11_tri_first_half as usize) {
            return true;
        }
        for &ti_u16 in code.a11_tri_vg(v) {
            let ti = ti_u16 as usize;
            let ov = unsafe { *state.a11_tri_ov.get_unchecked(ti) } as usize;
            let w = unsafe { *code.a11_tri_wt.get_unchecked(ti) } as usize;
            let ov2 = ov << 1;
            if ov2 > w {
                return false;
            }
            if ov2 == w {
                let row = unsafe { code.a11_tri_rows.get_unchecked(ti) };
                for i in 0..w {
                    let u = unsafe { *row.get_unchecked(i) } as usize;
                    if !state.is_forbidden(u) {
                        state.block_site(code, u);
                        if code.single_word_checks {
                            for &packed in code.vc_packed(u) {
                                let crow = (packed >> 6) as usize;
                                if state.unsatisfied(crow) && state.avail_word(code, crow) == 0 {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
        }
        return true;
    }
    if state.selected_list.len() < 4 {
        return true;
    }
    for &ti_u16 in code.a11_tri_vg(v) {
        let ti = ti_u16 as usize;
        let w = unsafe { *code.a11_tri_wt.get_unchecked(ti) } as usize;
        let row = unsafe { code.a11_tri_rows.get_unchecked(ti) };
        let mut ov = 0usize;
        for i in 0..w {
            let u = unsafe { *row.get_unchecked(i) } as usize;
            if state.selected.get(u) {
                ov += 1;
            }
        }
        if (ov << 1) > w {
            return false;
        }
    }
    true
}

/// Wave 25B `G03a`: enforce any already-saturated `a11_tri` rows after restoring a frontier seed.
pub fn enforce_a11_tri_sat_on_seed(code: &CsrCode, state: &mut SearchState) -> bool {
    if !code.a11_tri_sat_active || state.selected_list.len() < (code.a11_tri_first_half as usize) {
        return true;
    }
    for ti in 0..code.a11_tri_wt.len() {
        let ov = unsafe { *state.a11_tri_ov.get_unchecked(ti) } as usize;
        let w = unsafe { *code.a11_tri_wt.get_unchecked(ti) } as usize;
        let ov2 = ov << 1;
        if ov2 > w {
            return false;
        }
        if ov2 == w {
            let row = unsafe { code.a11_tri_rows.get_unchecked(ti) };
            for i in 0..w {
                let u = unsafe { *row.get_unchecked(i) } as usize;
                if !state.is_forbidden(u) {
                    state.block_site(code, u);
                    if code.single_word_checks {
                        for &packed in code.vc_packed(u) {
                            let crow = (packed >> 6) as usize;
                            if state.unsatisfied(crow) && state.avail_word(code, crow) == 0 {
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }
    true
}

/// Wave 25 `#05` (`out05_cpm_coset_a8.md` + `w25_alg_synthesis_carbon.md §2.2`, `Cond W25-INT-07/08`):
/// `A8`-safe `O(1)` slack-filtered 1-row & 2-row stabilizer strict weight-drop (`dz < 0`) and
/// saturation-blocking (`dz == 0`, ZERO equal-weight lex tie-break!).
#[inline(always)]
pub fn check_w25_strict_coset(code: &CsrCode, state: &mut SearchState, v: usize) -> bool {
    if !code.w25_strict.active || state.selected_list.len() < 4 {
        return true;
    }
    let blk0 = state.trail_mark();
    let ok = check_w25_strict_coset_body(code, state, v);
    if !ok || state.trail_mark() > blk0 {
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
    }
    ok
}

#[inline(always)]
fn check_w25_strict_coset_body(code: &CsrCode, state: &mut SearchState, v: usize) -> bool {
    let st = &code.w25_strict;
    for &g1_u16 in st.vg(v) {
        let g1 = g1_u16 as usize;
        let ov1 = unsafe { *state.raw_stab_ov.get_unchecked(g1) } as i32;
        let d1 = (unsafe { *st.raw_half.get_unchecked(g1) } as i32) - ov1;
        if d1 < 0 {
            return false;
        }
        if d1 == 0 {
            for &u_u16 in &st.raw_rows[g1] {
                let u = u_u16 as usize;
                if !state.is_forbidden(u) {
                    state.block_site(code, u);
                    if code.single_word_checks {
                        for &packed in code.vc_packed(u) {
                            let row = (packed >> 6) as usize;
                            if state.unsatisfied(row) && state.avail_word(code, row) == 0 {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        if d1 <= 2 {
            let odd1 = unsafe { *st.raw_odd.get_unchecked(g1) };
            for &(g2_u16, p_u8, cap_u8) in st.pair_adj(g1) {
                let g2 = g2_u16 as usize;
                let ov2 = unsafe { *state.raw_stab_ov.get_unchecked(g2) } as i32;
                let d2 = (unsafe { *st.raw_half.get_unchecked(g2) } as i32) - ov2;
                let both_odd = (odd1 & unsafe { *st.raw_odd.get_unchecked(g2) }) as i32;
                if d1 + d2 + both_odd > (p_u8 as i32) {
                    continue;
                }
                // Exact overlap `ov_z = ov1 + ov2 - 2*|S ∩ g1 ∩ g2|` via sorted merge-walk!
                let r1 = &st.raw_rows[g1];
                let r2 = &st.raw_rows[g2];
                let (mut i, mut j) = (0usize, 0usize);
                let mut t = 0i32;
                while i < r1.len() && j < r2.len() {
                    let a = r1[i];
                    let b = r2[j];
                    if a < b {
                        i += 1;
                    } else if b < a {
                        j += 1;
                    } else {
                        if state.selected.get(a as usize) {
                            t += 1;
                        }
                        i += 1;
                        j += 1;
                    }
                }
                let dz = (cap_u8 as i32) - (ov1 + ov2 - 2 * t);
                if dz < 0 {
                    return false;
                }
                if dz == 0 {
                    // Reversible ascending block of all free sites in `g1 ^ g2` (ZERO lex tie-break!).
                    let (mut i, mut j) = (0usize, 0usize);
                    while i < r1.len() || j < r2.len() {
                        let u_u16 = if j >= r2.len() || (i < r1.len() && r1[i] < r2[j]) {
                            let x = r1[i];
                            i += 1;
                            x
                        } else if i >= r1.len() || r2[j] < r1[i] {
                            let x = r2[j];
                            j += 1;
                            x
                        } else {
                            i += 1;
                            j += 1;
                            continue;
                        };
                        let u = u_u16 as usize;
                        if !state.is_forbidden(u) {
                            state.block_site(code, u);
                            if code.single_word_checks {
                                for &packed in code.vc_packed(u) {
                                    let row = (packed >> 6) as usize;
                                    if state.unsatisfied(row) && state.avail_word(code, row) == 0 {
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    true
}

/// Wave 28 `W28-5c` (`w28_r3b_coset`, `#563` #5): floor-half composite stabilizer strict-drop
/// (`hits > floor(|z|/2)`) and saturation-blocking (`hits == floor(|z|/2)`) check.
/// Runs with zero coordinate-order tie-break (100% automorphism-invariant).
#[inline(always)]
pub fn check_w28_comp_coset(code: &CsrCode, state: &mut SearchState, v: usize) -> bool {
    let bank = &code.w28_comp;
    if !bank.active || state.w28_comp_tight == 0 {
        return true;
    }
    let blk0 = state.trail_mark();
    let ok = check_w28_comp_coset_inner(code, state, v);
    if !ok || state.trail_mark() > blk0 {
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
    }
    ok
}

#[inline(never)]
fn check_w28_comp_coset_inner(code: &CsrCode, state: &mut SearchState, v: usize) -> bool {
    let bank = &code.w28_comp;
    for &ri_u16 in bank.vg(v) {
        let ri = ri_u16 as usize;
        let rem = unsafe { *state.w28_comp_rem.get_unchecked(ri) };
        if rem > 0 {
            continue;
        }
        if rem < 0 {
            return false;
        }
        let row = unsafe { bank.rows.get_unchecked(ri) };
        let len = row.len as usize;
        for i in 0..len {
            let u = unsafe { *row.sites.get_unchecked(i) } as usize;
            if !state.is_forbidden(u) {
                state.block_site(code, u);
                if code.single_word_checks {
                    for &packed in code.vc_packed(u) {
                        let crow = (packed >> 6) as usize;
                        if state.unsatisfied(crow) && state.avail_word(code, crow) == 0 {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Inline ~3 ns fast-skip trigger (`Cond W9-A2-7`, `Cond W11-A2-4`):
/// dispatches cleanly to Wave 11 `A11-v2` depth-3 bridge prober when `code.a11_v2_mode` is set,
/// preserving 100% bit-exact Wave 9/10 `A11-Span` behavior when `!code.a11_v2_mode`.
#[inline(always)]
pub fn on_push_site(code: &CsrCode, state: &mut SearchState, v: usize, enable_chain: bool) -> bool {
    let blk0 = state.trail_mark();
    let ok = on_push_site_body(code, state, v, enable_chain);
    if !ok || state.trail_mark() > blk0 {
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
    }
    ok
}

#[inline(always)]
fn on_push_site_body(code: &CsrCode, state: &mut SearchState, v: usize, enable_chain: bool) -> bool {
    if code.a11_tri_active && !check_a11_tri_strict(code, state, v) {
        return false;
    }
    if !code.a11_active {
        return true;
    }
    if code.a11_v2_mode {
        return on_push_site_v2(code, state, v);
    }
    let mut trigger = false;
    for &g1_u16 in code.a11_vg(v) {
        let g1 = g1_u16 as usize;
        let w1 = unsafe { *code.a11_wt.get_unchecked(g1) };
        let ov1 = unsafe { *state.a11_ov.get_unchecked(g1) };
        let half1 = w1 >> 1;
        if (w1 & 1) == 0 && ov1 == half1 {
            trigger = true;
            break;
        }
        if ov1 + 1 >= half1 {
            let row1 = unsafe { code.a11_gr8.get_unchecked(g1) };
            for i in 0..(w1 as usize) {
                let u = unsafe { *row1.get_unchecked(i) } as usize;
                if !state.selected.get(u)
                    && ((unsafe { *state.a11_sat0_sites_mask.get_unchecked(u >> 6) } >> (u & 63))
                        & 1)
                        != 0
                {
                    trigger = true;
                    break;
                }
            }
            if trigger {
                break;
            }
        }
    }
    if !trigger {
        return true;
    }
    probe_on_push_cold(code, state, v, enable_chain)
}

/// Wave 11 `W11-A2` (`A11-v2` / `S2-MultiSpan`) inline fast-skip trigger (`Cond W11-A2-4`).
#[inline(always)]
fn on_push_site_v2(code: &CsrCode, state: &mut SearchState, v: usize) -> bool {
    let wt = state.selected_list.len();
    if wt < 4 {
        return true;
    }
    let mut trigger = false;
    for &g1_u16 in code.a11_vg(v) {
        let g1 = g1_u16 as usize;
        let w1 = unsafe { *code.a11_wt.get_unchecked(g1) } as i32;
        let ov1 = unsafe { *state.a11_ov.get_unchecked(g1) } as i32;
        if w1 - (ov1 << 1) <= 2 {
            trigger = true;
            break;
        }
    }
    if !trigger {
        return true;
    }
    probe_a11_v2_d3(code, state, v)
}

#[derive(Clone, Copy)]
struct BeamEntry {
    delta: i8,
    len: u8,
    g1: u16,
    g2: u16,
    z: [u16; 24],
}

impl BeamEntry {
    const EMPTY: Self = Self {
        delta: i8::MAX,
        len: 0,
        g1: 0,
        g2: 0,
        z: [0u16; 24],
    };

    #[inline(always)]
    fn cmp_key(&self, other_delta: i8, other_len: u8, other_z: &[u16]) -> std::cmp::Ordering {
        self.delta
            .cmp(&other_delta)
            .then_with(|| self.len.cmp(&other_len))
            .then_with(|| self.z[..(self.len as usize)].cmp(other_z))
    }
}

/// Inline 3-line `u16` membership scan (`W11.5-A11-FIX`: eliminates out-of-line `slice::contains`!).
#[inline(always)]
fn seen_contains(buf: &[u16], len: usize, target: u16) -> bool {
    for i in 0..len {
        if unsafe { *buf.get_unchecked(i) } == target {
            return true;
        }
    }
    false
}

/// Wave 11 `W11-A2` (`A11-v2` / `S2-MultiSpan`, Theorem `A12.4`, `Cond W11-A2-1..7c`):
/// Stack-only, zero-heap depth-3 `delta <= +2` bridge beam prober (`beam_w = 6`, `[u16; 24]`).
/// Not tagged `#[cold]` (`#464` #3) so LLVM emits full `-O3` codegen while keeping `dfs_entry` L1i-clean.
#[inline(never)]
fn probe_a11_v2_d3(code: &CsrCode, state: &mut SearchState, v: usize) -> bool {
    const BEAM_W: usize = 6;
    let mut beam = [BeamEntry::EMPTY; BEAM_W];
    let mut beam_len = 0usize;
    let mut z2_buf = [0u16; 24];
    let mut z3_buf = [0u16; 24];
    let mut seen_g2 = [0u16; 32];
    let mut seen_g3 = [0u16; 32];

    // Step 1: depth-1 & depth-2 expansion from `g1 in a11_vg(v)` with `delta1 <= 2`.
    for &g1_u16 in code.a11_vg(v) {
        let g1 = g1_u16 as usize;
        let w1 = unsafe { *code.a11_wt.get_unchecked(g1) } as usize;
        let ov1 = unsafe { *state.a11_ov.get_unchecked(g1) } as usize;
        let delta1 = (w1 as i32) - ((ov1 as i32) << 1);
        if delta1 > 2 {
            continue;
        }
        let g1_slice = &unsafe { code.a11_gr8.get_unchecked(g1) }[..w1];
        if delta1 <= 0 && !check_a11_vec(code, state, g1_slice) {
            return false;
        }

        let mut seen2_len = 0usize;
        // `#464` #3: expand strictly over unselected `u in g1 \ S` (since `w_g - 2*ov_g >= 0`).
        for &u_u16 in g1_slice {
            let u = u_u16 as usize;
            if state.selected.get(u) {
                continue;
            }
            for &g2_u16 in code.a11_vg(u) {
                if g2_u16 == g1_u16 || seen_contains(&seen_g2, seen2_len, g2_u16) {
                    continue;
                }
                if seen2_len < 32 {
                    seen_g2[seen2_len] = g2_u16;
                    seen2_len += 1;
                }
                let g2 = g2_u16 as usize;
                let w2 = unsafe { *code.a11_wt.get_unchecked(g2) } as usize;
                let ov2 = unsafe { *state.a11_ov.get_unchecked(g2) } as usize;
                let delta2 = (w2 as i32) - ((ov2 as i32) << 1);
                // `W11.5-A11-FIX` (`#492`): bound `delta1 + delta2 <= 4`!
                if delta1 + delta2 > 4 {
                    continue;
                }
                let g2_slice = &unsafe { code.a11_gr8.get_unchecked(g2) }[..w2];
                if let Some(l2) = sorted_xor_u16(g1_slice, g2_slice, &mut z2_buf) {
                    if l2 == 0 {
                        continue;
                    }
                    let z2 = &z2_buf[..l2];
                    if !check_a11_vec(code, state, z2) {
                        return false;
                    }
                    let mut ov_z2 = 0usize;
                    for &q_u16 in z2 {
                        if state.selected.get(q_u16 as usize) {
                            ov_z2 += 1;
                        }
                    }
                    let d2 = (l2 as i32) - ((ov_z2 as i32) << 1);
                    if d2 <= 2 {
                        let d2_i8 = d2.clamp(i8::MIN as i32, i8::MAX as i32) as i8;
                        let l2_u8 = l2 as u8;
                        // Deduplicate identical `z2` and insert deterministically (`Cond W11-A2-5`).
                        let mut dup = false;
                        for bi in 0..beam_len {
                            if beam[bi].len == l2_u8 && &beam[bi].z[..l2] == z2 {
                                dup = true;
                                break;
                            }
                        }
                        if dup {
                            continue;
                        }
                        if beam_len < BEAM_W
                            || beam[BEAM_W - 1].cmp_key(d2_i8, l2_u8, z2).is_gt()
                        {
                            let mut pos = if beam_len < BEAM_W {
                                let p = beam_len;
                                beam_len += 1;
                                p
                            } else {
                                BEAM_W - 1
                            };
                            while pos > 0 && beam[pos - 1].cmp_key(d2_i8, l2_u8, z2).is_gt() {
                                beam[pos] = beam[pos - 1];
                                pos -= 1;
                            }
                            let mut entry = BeamEntry {
                                delta: d2_i8,
                                len: l2_u8,
                                g1: g1_u16,
                                g2: g2_u16,
                                z: [0u16; 24],
                            };
                            entry.z[..l2].copy_from_slice(z2);
                            beam[pos] = entry;
                        }
                    }
                }
            }
        }
    }

    // Step 2: depth-3 expansion from top `beam_w <= 6` bridge pairs `(g1, g2, z2)`.
    for bi in 0..beam_len {
        let item = beam[bi];
        let z2 = &item.z[..(item.len as usize)];
        let d2 = item.delta as i32;
        let mut seen3_len = 0usize;
        for &u_u16 in z2 {
            let u = u_u16 as usize;
            if state.selected.get(u) {
                continue;
            }
            for &g3_u16 in code.a11_vg(u) {
                if g3_u16 == item.g1
                    || g3_u16 == item.g2
                    || seen_contains(&seen_g3, seen3_len, g3_u16)
                {
                    continue;
                }
                if seen3_len < 32 {
                    seen_g3[seen3_len] = g3_u16;
                    seen3_len += 1;
                }
                let g3 = g3_u16 as usize;
                let w3 = unsafe { *code.a11_wt.get_unchecked(g3) } as usize;
                let ov3 = unsafe { *state.a11_ov.get_unchecked(g3) } as usize;
                let delta3 = (w3 as i32) - ((ov3 as i32) << 1);
                // `W11.5-A11-FIX` (`#492`): bound `d2 + delta3 <= 4`!
                if d2 + delta3 > 4 {
                    continue;
                }
                let g3_slice = &unsafe { code.a11_gr8.get_unchecked(g3) }[..w3];
                if let Some(l3) = sorted_xor_u16(z2, g3_slice, &mut z3_buf) {
                    if !check_a11_vec(code, state, &z3_buf[..l3]) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Cold-outlined zero-heap `A11-Span` prober (`w9_a11_2g` + optional `w9_a11_chain`, `Cond W9-A2-7`).
#[cold]
#[inline(never)]
fn probe_on_push_cold(
    code: &CsrCode,
    state: &mut SearchState,
    v: usize,
    enable_chain: bool,
) -> bool {
    let mut z_buf = [0u16; 16];
    let mut seen_g2 = [0u16; 32];

    for &g1_u16 in code.a11_vg(v) {
        let g1 = g1_u16 as usize;
        let w1 = unsafe { *code.a11_wt.get_unchecked(g1) } as usize;
        let ov1 = unsafe { *state.a11_ov.get_unchecked(g1) } as usize;
        let half1 = w1 >> 1;
        let g1_slice = &unsafe { code.a11_gr8.get_unchecked(g1) }[..w1];

        let mut seen_len = 0usize;
        if (w1 & 1) == 0 && ov1 == half1 {
            // `g1` is `sat0`: pair with any adjacent `g2` having `ov2 + 1 >= half2`!
            for &u_u16 in g1_slice {
                let u = u_u16 as usize;
                if state.selected.get(u) {
                    continue;
                }
                for &g2_u16 in code.a11_vg(u) {
                    if g2_u16 == g1_u16 {
                        continue;
                    }
                    if seen_contains(&seen_g2, seen_len, g2_u16) {
                        continue;
                    }
                    if seen_len < 32 {
                        seen_g2[seen_len] = g2_u16;
                        seen_len += 1;
                    }
                    let g2 = g2_u16 as usize;
                    let w2 = unsafe { *code.a11_wt.get_unchecked(g2) } as usize;
                    let ov2 = unsafe { *state.a11_ov.get_unchecked(g2) } as usize;
                    if ov2 + 1 < (w2 >> 1) {
                        continue;
                    }
                    let g2_slice = &unsafe { code.a11_gr8.get_unchecked(g2) }[..w2];
                    if let Some(zl) = sorted_xor_u16(g1_slice, g2_slice, &mut z_buf) {
                        if !check_a11_vec(code, state, &z_buf[..zl]) {
                            return false;
                        }
                        if enable_chain && !probe_chain_bfs(code, state, &z_buf[..zl], g1_u16, g2_u16)
                        {
                            return false;
                        }
                    }
                }
            }
        } else if ov1 + 1 >= half1 {
            // `g1` is near-saturated: pair with any adjacent `sat0` `g2`!
            for &u_u16 in g1_slice {
                let u = u_u16 as usize;
                if state.selected.get(u) {
                    continue;
                }
                if ((unsafe { *state.a11_sat0_sites_mask.get_unchecked(u >> 6) } >> (u & 63)) & 1)
                    == 0
                {
                    continue;
                }
                for &g2_u16 in code.a11_vg(u) {
                    if g2_u16 == g1_u16 {
                        continue;
                    }
                    if seen_contains(&seen_g2, seen_len, g2_u16) {
                        continue;
                    }
                    if seen_len < 32 {
                        seen_g2[seen_len] = g2_u16;
                        seen_len += 1;
                    }
                    let g2 = g2_u16 as usize;
                    let w2 = unsafe { *code.a11_wt.get_unchecked(g2) } as usize;
                    let ov2 = unsafe { *state.a11_ov.get_unchecked(g2) } as usize;
                    if (w2 & 1) != 0 || ov2 != (w2 >> 1) {
                        continue;
                    }
                    let g2_slice = &unsafe { code.a11_gr8.get_unchecked(g2) }[..w2];
                    if let Some(zl) = sorted_xor_u16(g1_slice, g2_slice, &mut z_buf) {
                        if !check_a11_vec(code, state, &z_buf[..zl]) {
                            return false;
                        }
                        if enable_chain && !probe_chain_bfs(code, state, &z_buf[..zl], g1_u16, g2_u16)
                        {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Optional `w9_a11_chain` stack-only BFS extending `(g1, g2)` over adjacent `sat0` stabilizers
/// (`z_len <= 24`, `dep <= 4`, `exp <= 12`, `Cond W9-A2-8c`).
#[inline(never)]
fn probe_chain_bfs(
    code: &CsrCode,
    state: &mut SearchState,
    seed_z: &[u16],
    g1_u16: u16,
    g2_u16: u16,
) -> bool {
    if seed_z.is_empty() || seed_z.len() > 24 {
        return true;
    }
    let mut queue: [([u16; 24], u8, u8); 12] = [([0u16; 24], 0, 0); 12];
    queue[0].0[..seed_z.len()].copy_from_slice(seed_z);
    queue[0].1 = seed_z.len() as u8;
    queue[0].2 = 2; // depth = 2 generators already combined
    let mut q_head = 0usize;
    let mut q_len = 1usize;

    let mut vis_g = [0u16; 32];
    vis_g[0] = g1_u16;
    vis_g[1] = g2_u16;
    let mut vis_len = 2usize;

    let mut next_z = [0u16; 24];

    while q_head < q_len {
        let (cur_arr, cur_l_u8, cur_dep) = queue[q_head];
        q_head += 1;
        if cur_dep >= 4 {
            continue;
        }
        let cur_slice = &cur_arr[..(cur_l_u8 as usize)];
        for &u_u16 in cur_slice {
            let u = u_u16 as usize;
            if state.selected.get(u) {
                continue;
            }
            if ((unsafe { *state.a11_sat0_sites_mask.get_unchecked(u >> 6) } >> (u & 63)) & 1) == 0
            {
                continue;
            }
            for &g3_u16 in code.a11_vg(u) {
                if seen_contains(&vis_g, vis_len, g3_u16) {
                    continue;
                }
                let g3 = g3_u16 as usize;
                let w3 = unsafe { *code.a11_wt.get_unchecked(g3) } as usize;
                let ov3 = unsafe { *state.a11_ov.get_unchecked(g3) } as usize;
                if (w3 & 1) != 0 || ov3 != (w3 >> 1) {
                    continue;
                }
                if vis_len < 32 {
                    vis_g[vis_len] = g3_u16;
                    vis_len += 1;
                }
                let g3_slice = &unsafe { code.a11_gr8.get_unchecked(g3) }[..w3];
                // Cond W9-A2-8c: cap cleanly at `z_len <= 24`!
                if let Some(nl) = sorted_xor_u16(cur_slice, g3_slice, &mut next_z) {
                    if !check_a11_vec(code, state, &next_z[..nl]) {
                        return false;
                    }
                    if q_len < 12 && nl > 0 {
                        queue[q_len].0[..nl].copy_from_slice(&next_z[..nl]);
                        queue[q_len].1 = nl as u8;
                        queue[q_len].2 = cur_dep + 1;
                        q_len += 1;
                    }
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod w28_comp_tests {
    use super::*;
    use crate::state::SearchState;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn make_odd_comp_problem(is_anchor: bool) -> SectorProblem {
        let n = 12;
        let checks = vec![
            BitVec::from_support(n, &[0, 1]).unwrap(),
            BitVec::from_support(n, &[2, 3]).unwrap(),
            BitVec::from_support(n, &[6, 7]).unwrap(),
            BitVec::from_support(n, &[8, 9]).unwrap(),
            BitVec::from_support(n, &[10, 11]).unwrap(),
        ];
        let stabilizers = vec![
            BitVec::from_support(n, &[0, 1, 2, 3, 4, 5]).unwrap(),
            BitVec::from_support(n, &[4, 5, 6, 7, 8, 9, 10]).unwrap(),
        ];
        SectorProblem {
            label: "w28_comp_test".into(),
            sector: Sector::X,
            n,
            checks,
            stabilizers,
            anchor_site: if is_anchor { 1 } else { 0 },
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        }
    }

    #[test]
    fn w28_comp_odd_weight9_cap4_saturates_prunes_and_rolls_back() {
        let prob = make_odd_comp_problem(false);
        let pre = CsrCode::from_sector_problem(&prob).expect("csr");
        let mut code = pre.clone();
        code.init_w28_comp_from_pre_s2(&pre, 10, true, false, true);
        assert!(code.w28_comp.active);
        assert_eq!(code.w28_comp.rows.len(), 1);
        assert_eq!(code.w28_comp.rows[0].len, 9);
        assert_eq!(code.w28_comp.rows[0].cap, 4);

        let mut st = SearchState::new(&code, 10);
        for &q in &[0usize, 1, 2] {
            st.block_site(&code, q);
            st.flip_add(&code, q, true);
            assert!(check_w28_comp_coset(&code, &mut st, q));
        }
        assert!(!st.is_forbidden(6));
        assert!(!st.is_forbidden(10));
        assert_eq!(st.w28_comp_rem[0], 1);
        assert_eq!(st.w28_comp_tight, 0);

        let p_sel = st.selected_list.len();
        let p_blk = st.block_trail.len();

        st.block_site(&code, 3);
        st.flip_add(&code, 3, true);
        assert_eq!(st.w28_comp_rem[0], 0);
        assert_eq!(st.w28_comp_tight, 1);
        assert!(check_w28_comp_coset(&code, &mut st, 3));
        for &u in &[6usize, 7, 8, 9, 10] {
            assert!(st.is_forbidden(u), "site {u} must be blocked at cap=4");
        }
        st.flip_add(&code, 6, true);
        assert_eq!(st.w28_comp_rem[0], -1);
        assert_eq!(st.w28_comp_tight, 1);
        assert!(!check_w28_comp_coset(&code, &mut st, 6));

        // Verify exact unwind from `hits = 5 -> 4` (tight MUST remain 1) and `4 -> 3` (`tight -> 0`).
        st.flip_remove(&code, 6, true);
        assert_eq!(st.w28_comp_rem[0], 0);
        assert_eq!(st.w28_comp_tight, 1);

        st.unselect_to(&code, p_sel, true);
        st.unblock_to(&code, p_blk);
        assert_eq!(st.w28_comp_rem[0], 1);
        assert_eq!(st.w28_comp_tight, 0);
        assert!(!st.is_forbidden(3));
        assert!(!st.is_forbidden(6));
        assert!(!st.is_forbidden(10));
    }

    #[test]
    fn w28_comp_guards_disable_on_trace_anchor_and_flag_off() {
        let prob = make_odd_comp_problem(false);
        let pre = CsrCode::from_sector_problem(&prob).expect("csr");

        let mut c_off = pre.clone();
        c_off.init_w28_comp_from_pre_s2(&pre, 10, true, false, false);
        assert!(!c_off.w28_comp.active);

        let mut c_trace = pre.clone();
        c_trace.init_w28_comp_from_pre_s2(&pre, 10, true, true, true);
        assert!(!c_trace.w28_comp.active);

        let mut c_anchor = pre.clone();
        c_anchor.is_anchor_subproblem = true;
        c_anchor.init_w28_comp_from_pre_s2(&pre, 10, true, false, true);
        assert!(!c_anchor.w28_comp.active);
    }
}
