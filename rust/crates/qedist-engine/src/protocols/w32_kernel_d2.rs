//! Wave 32 `W32-K2` (`+w32wd2`): `0.000%`-drift High-ILP Wide `D2` (`even_attempt_fixed`) Kernels.
//!
//! Targets the `#1` `D2` hotspot on `w = 6` BB/PK Stage-3 giants (`bb_2880_w6` `5.01%`,
//! `pk_b3_1270` `6.92%`, `230` Stage-3 core-h) and `w = 8..10` fixed-stride codes:
//! 1. Compile-time monomorphized `N = 6` (`max_row <= 6`, zero runtime `if row6` branch!),
//!    `N = 8`, and `N = 10` fixed-stride repair kernels outlined `#[inline(never)]` so
//!    `even_bound_d2_avx512` stays strictly `<= 16,384 B`.
//! 2. Balanced ILP bitmask probes (`hit_mask_n` + `blsr`/`tzcnt` `col_at_most_one_n`) replacing
//!    serial `cnt += b; xor_site ^= u & -b` dependency chains (zero `vpgatherqq` GDS penalty,
//!    zero `_pext_u64`/`_pdep_u64`, 100% Dual-ISA pure across `v3` and `v4`).
//! 3. Fast `num_over == 0` path + hoisted raw slice pointers (`load_ge2`, `syndrome`) + exact
//!    `row_g1_pending`, temp `site_bit` clear, 2-hop aliasing-safe restore (`w_word` FIRST, then
//!    `j1_sat`), `even_repairs`, and `load_dirty` on `fixed_undo_g1` only when `Ok`.

use crate::csr::CsrCode;
#[cfg(target_arch = "x86_64")]
use crate::simd::IsaLevel;
use crate::state::SearchState;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W32FixedAttempt {
    Ok = 0,
    Failed = 1,
    TooMany = 2,
}

#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn hit_mask_n<const N: usize>(row: &[u16], g2: *const u64) -> u32 {
    debug_assert!(N <= 10 && row.len() >= N);
    if N == 6 {
        let u0 = *row.get_unchecked(0) as usize;
        let u1 = *row.get_unchecked(1) as usize;
        let u2 = *row.get_unchecked(2) as usize;
        let u3 = *row.get_unchecked(3) as usize;
        let u4 = *row.get_unchecked(4) as usize;
        let u5 = *row.get_unchecked(5) as usize;
        let b0 = ((*g2.add(u0 >> 6) >> (u0 & 63)) & 1) as u32;
        let b1 = ((*g2.add(u1 >> 6) >> (u1 & 63)) & 1) as u32;
        let b2 = ((*g2.add(u2 >> 6) >> (u2 & 63)) & 1) as u32;
        let b3 = ((*g2.add(u3 >> 6) >> (u3 & 63)) & 1) as u32;
        let b4 = ((*g2.add(u4 >> 6) >> (u4 & 63)) & 1) as u32;
        let b5 = ((*g2.add(u5 >> 6) >> (u5 & 63)) & 1) as u32;
        (b0 | (b1 << 1) | (b2 << 2)) | ((b3 << 3) | (b4 << 4) | (b5 << 5))
    } else if N == 8 {
        let u0 = *row.get_unchecked(0) as usize;
        let u1 = *row.get_unchecked(1) as usize;
        let u2 = *row.get_unchecked(2) as usize;
        let u3 = *row.get_unchecked(3) as usize;
        let u4 = *row.get_unchecked(4) as usize;
        let u5 = *row.get_unchecked(5) as usize;
        let u6 = *row.get_unchecked(6) as usize;
        let u7 = *row.get_unchecked(7) as usize;
        let b0 = ((*g2.add(u0 >> 6) >> (u0 & 63)) & 1) as u32;
        let b1 = ((*g2.add(u1 >> 6) >> (u1 & 63)) & 1) as u32;
        let b2 = ((*g2.add(u2 >> 6) >> (u2 & 63)) & 1) as u32;
        let b3 = ((*g2.add(u3 >> 6) >> (u3 & 63)) & 1) as u32;
        let b4 = ((*g2.add(u4 >> 6) >> (u4 & 63)) & 1) as u32;
        let b5 = ((*g2.add(u5 >> 6) >> (u5 & 63)) & 1) as u32;
        let b6 = ((*g2.add(u6 >> 6) >> (u6 & 63)) & 1) as u32;
        let b7 = ((*g2.add(u7 >> 6) >> (u7 & 63)) & 1) as u32;
        ((b0 | (b1 << 1)) | ((b2 << 2) | (b3 << 3)))
            | (((b4 << 4) | (b5 << 5)) | ((b6 << 6) | (b7 << 7)))
    } else {
        let mut hm = 0u32;
        for i in 0..N {
            let u = *row.get_unchecked(i) as usize;
            hm |= (((*g2.add(u >> 6) >> (u & 63)) & 1) as u32) << i;
        }
        hm
    }
}

#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn any_hit_n<const N: usize>(row: &[u16], g2: *const u64) -> bool {
    hit_mask_n::<N>(row, g2) != 0
}

#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn col_at_most_one_n<const N: usize>(row: &[u16], g2: *const u64) -> i32 {
    let hm = hit_mask_n::<N>(row, g2);
    if hm == 0 {
        -1
    } else if (hm & (hm - 1)) == 0 {
        *row.get_unchecked(hm.trailing_zeros() as usize) as i32
    } else {
        -2
    }
}

#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn popcnt_n<const N: usize>(row: &[u16], g1: *const u64) -> u32 {
    hit_mask_n::<N>(row, g1).count_ones()
}

/// Safe public wrapper for differential unit tests (enforces release bounds checks!).
pub fn hit_mask_checked<const N: usize>(row: &[u16], bits: &[u64]) -> u32 {
    assert!(N <= 10 && row.len() >= N);
    for &u in &row[..N] {
        assert!(((u as usize) >> 6) < bits.len());
    }
    unsafe { hit_mask_n::<N>(row, bits.as_ptr()) }
}

/// Safe public wrapper for `col_at_most_one_n` (enforces release bounds checks!).
pub fn col_at_most_one_checked<const N: usize>(row: &[u16], bits: &[u64]) -> i32 {
    assert!(N <= 10 && row.len() >= N);
    for &u in &row[..N] {
        assert!(((u as usize) >> 6) < bits.len());
    }
    unsafe { col_at_most_one_n::<N>(row, bits.as_ptr()) }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn even_attempt_fixed_fast_body<const SLOT: usize, const N: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> W32FixedAttempt {
    assert!(
        N <= SLOT
            && SLOT <= 10
            && eff_cap <= 10
            && row < hr_tbl.len()
            && hr_tbl.len() >= code.m
            && state.load_ge1.len() >= code.bitboard_words
            && state.load_ge2.len() >= code.bitboard_words
            && state.syndrome.len() >= code.m_words
    );
    let hr_row = unsafe { hr_tbl.get_unchecked(row) };

    // 1. Single-pass ILP overloaded bitmask & instant `TooMany` reject (0 mutations on reject!).
    let over_mask = unsafe { hit_mask_n::<N>(hr_row, state.load_ge2.as_ptr()) };
    let num_over = over_mask.count_ones() as usize;
    if num_over > eff_cap {
        return W32FixedAttempt::TooMany;
    }

    let m_row_orig = state.avail_word(code, row);

    // Fast path: 0 overloaded sites -> commit `row` directly, mark `load_dirty`, return `Ok`!
    if num_over == 0 {
        let mut m_row = m_row_orig;
        while m_row != 0 {
            let i = m_row.trailing_zeros() as usize;
            m_row &= m_row - 1;
            let u = unsafe { *hr_row.get_unchecked(i) } as usize;
            let w = u >> 6;
            let sh = u & 63;
            let bit = 1u64 << sh;
            unsafe {
                let p2 = state.load_ge2.get_unchecked_mut(w);
                let g2 = *p2;
                if (g2 & bit) == 0 {
                    let p1 = state.load_ge1.get_unchecked_mut(w);
                    let g1 = *p1;
                    *p2 = g2 | (g1 & bit);
                    *p1 = g1 | bit;
                    if track_dirty && (g1 & bit) == 0 {
                        SearchState::mark_dirty(&mut state.load_dirty, w);
                    }
                }
            }
        }
        return W32FixedAttempt::Ok;
    }

    // Extract overloaded sites in strictly ascending slot order (exact parity with `0..N` scan!).
    let mut over_buf = [0u16; 10];
    {
        let mut m = over_mask;
        let mut k = 0usize;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            over_buf[k] = unsafe { *hr_row.get_unchecked(i) };
            k += 1;
        }
    }

    let repair_mark = if record_dual_cert {
        state.even_repairs.len()
    } else {
        0
    };

    let mut n_undo_g1 = 0usize;
    let mut n_undo_g2 = 0usize;
    let mut row_g1_pending = false;

    // 2. Add `row` (2-phase `G2-First` when `g2_first`, since `num_over > 0` here!).
    if g2_first {
        let mut m_row = m_row_orig;
        while m_row != 0 {
            let i = m_row.trailing_zeros() as usize;
            m_row &= m_row - 1;
            let u = unsafe { *hr_row.get_unchecked(i) } as usize;
            let w = u >> 6;
            let sh = u & 63;
            let bit = 1u64 << sh;
            unsafe {
                let p2 = state.load_ge2.get_unchecked_mut(w);
                let g2 = *p2;
                if (g2 & bit) == 0 {
                    let g1 = *state.load_ge1.get_unchecked(w);
                    if (g1 & bit) != 0 {
                        *p2 = g2 | bit;
                        *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                        n_undo_g2 += 1;
                    }
                }
            }
        }
        row_g1_pending = true;
    } else {
        let mut m_row = m_row_orig;
        while m_row != 0 {
            let i = m_row.trailing_zeros() as usize;
            m_row &= m_row - 1;
            let u = unsafe { *hr_row.get_unchecked(i) } as usize;
            let w = u >> 6;
            let sh = u & 63;
            let bit = 1u64 << sh;
            unsafe {
                let p2 = state.load_ge2.get_unchecked_mut(w);
                let g2 = *p2;
                if (g2 & bit) == 0 {
                    let p1 = state.load_ge1.get_unchecked_mut(w);
                    let g1 = *p1;
                    let was1 = ((g1 >> sh) & 1) as usize;
                    *p2 = g2 | (g1 & bit);
                    *p1 = g1 | bit;
                    *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                    n_undo_g2 += was1;
                    *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                    n_undo_g1 += 1 - was1;
                }
            }
        }
    }

    // 3. Repair each overloaded site with zero-branch ILP `hit_mask_n` / `col_at_most_one_n`.
    let mut ok = true;
    let mut oi = 0usize;
    while oi < num_over {
        let site = unsafe { *over_buf.get_unchecked(oi) } as usize;
        oi += 1;
        let site_w = site >> 6;
        let site_bit = 1u64 << (site & 63);
        let mut repair_packed: i32 = -1;
        let mut cands_2hop = [(0u32, 0u32); 4];
        let mut n_2hop = 0usize;

        let vc_slice = code.vc_packed(site);
        let use_minc = enable_s11_w5 && vc_slice.len() <= 6;
        let mut fit_packed = [0u32; 8];
        let mut n_fit = 0usize;

        let mut saved_g2 = 0u64;
        if row_g1_pending {
            unsafe {
                *state.load_ge2.get_unchecked_mut(site_w) &= !site_bit;
            }
        } else {
            saved_g2 = unsafe { *state.load_ge2.get_unchecked(site_w) };
            unsafe {
                *state.load_ge2.get_unchecked_mut(site_w) = saved_g2 & !site_bit;
            }
        }

        {
            let g2_ptr = state.load_ge2.as_ptr();
            let syn_ptr = state.syndrome.as_ptr();
            if !allow_two_hop {
                for &entry in vc_slice {
                    let check = (entry >> 6) as usize;
                    let unsat =
                        unsafe { (*syn_ptr.add(check >> 6) >> (check & 63)) & 1 } != 0;
                    if !unsat {
                        let hr_c = unsafe { hr_tbl.get_unchecked(check) };
                        if unsafe { !any_hit_n::<N>(hr_c, g2_ptr) } {
                            if use_minc {
                                fit_packed[n_fit] = entry;
                                n_fit += 1;
                            } else {
                                repair_packed = entry as i32;
                                break;
                            }
                        }
                    }
                }
            } else {
                for &entry in vc_slice {
                    let check = (entry >> 6) as usize;
                    let unsat =
                        unsafe { (*syn_ptr.add(check >> 6) >> (check & 63)) & 1 } != 0;
                    if !unsat {
                        let hr_c = unsafe { hr_tbl.get_unchecked(check) };
                        if n_fit > 0 {
                            if unsafe { !any_hit_n::<N>(hr_c, g2_ptr) } {
                                fit_packed[n_fit] = entry;
                                n_fit += 1;
                            }
                            continue;
                        }
                        let col = unsafe { col_at_most_one_n::<N>(hr_c, g2_ptr) };
                        if col == -1 {
                            if use_minc {
                                fit_packed[n_fit] = entry;
                                n_fit += 1;
                            } else {
                                repair_packed = entry as i32;
                                break;
                            }
                        } else if col >= 0 && n_2hop < 4 {
                            cands_2hop[n_2hop] = (entry, col as u32);
                            n_2hop += 1;
                        }
                    }
                }
            }
        }

        if row_g1_pending {
            unsafe {
                *state.load_ge2.get_unchecked_mut(site_w) |= site_bit;
            }
            if repair_packed < 0 && n_fit == 0 && (!allow_two_hop || n_2hop == 0) {
                for i in 0..n_undo_g2 {
                    let u = unsafe { *state.cold.fixed_undo_g2.get_unchecked(i) } as usize;
                    unsafe {
                        *state.load_ge2.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
                    }
                }
                return W32FixedAttempt::Failed;
            }
            // Phase 2: commit deferred `load_ge1` updates for `row` before `use_minc`/`repair`/`2-hop`.
            let mut m_row = m_row_orig;
            while m_row != 0 {
                let i = m_row.trailing_zeros() as usize;
                m_row &= m_row - 1;
                let u = unsafe { *hr_row.get_unchecked(i) } as usize;
                let w = u >> 6;
                let bit = 1u64 << (u & 63);
                unsafe {
                    let p1 = state.load_ge1.get_unchecked_mut(w);
                    let g1 = *p1;
                    if (g1 & bit) == 0 {
                        *p1 = g1 | bit;
                        *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                        n_undo_g1 += 1;
                    }
                }
            }
            row_g1_pending = false;
        } else {
            unsafe {
                *state.load_ge2.get_unchecked_mut(site_w) = saved_g2;
            }
        }

        if use_minc && n_fit > 0 {
            if n_fit == 1 {
                repair_packed = fit_packed[0] as i32;
            } else {
                let g1_ptr = state.load_ge1.as_ptr();
                let mut best_c1 = u32::MAX;
                for fi in 0..n_fit {
                    let entry = fit_packed[fi];
                    let check = (entry >> 6) as usize;
                    let hr_c = unsafe { hr_tbl.get_unchecked(check) };
                    let c1 = unsafe { popcnt_n::<N>(hr_c, g1_ptr) }.saturating_sub(1);
                    if c1 < best_c1 {
                        best_c1 = c1;
                        repair_packed = entry as i32;
                        if c1 == 0 {
                            break;
                        }
                    }
                }
            }
        }

        if repair_packed >= 0 {
            let rp = repair_packed as usize;
            let r_check = rp >> 6;
            let r_pos = rp & 63;
            let mut m_r = state.avail_word(code, r_check) & !(1u64 << r_pos);
            let hr_r = unsafe { hr_tbl.get_unchecked(r_check) };
            while m_r != 0 {
                let i = m_r.trailing_zeros() as usize;
                m_r &= m_r - 1;
                let u = unsafe { *hr_r.get_unchecked(i) } as usize;
                let w = u >> 6;
                let sh = u & 63;
                let bit = 1u64 << sh;
                unsafe {
                    let p1 = state.load_ge1.get_unchecked_mut(w);
                    let p2 = state.load_ge2.get_unchecked_mut(w);
                    let g1 = *p1;
                    let was1 = ((g1 >> sh) & 1) as usize;
                    *p2 |= g1 & bit;
                    *p1 = g1 | bit;
                    *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                    n_undo_g2 += was1;
                    *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                    n_undo_g1 += 1 - was1;
                }
            }
            if record_dual_cert {
                state.even_repairs.push((r_check as u32, site as u32));
            }
        } else if n_2hop > 0 {
            let mut chained = false;
            for ci in 0..n_2hop {
                #[cfg(feature = "profile_stats")]
                {
                    state.stats.profile.s11b_probes += 1;
                }
                let j1_entry = cands_2hop[ci].0 as usize;
                let j1 = j1_entry >> 6;
                let j1_site_pos = j1_entry & 63;
                let w_site = cands_2hop[ci].1 as usize;
                let w_word = w_site >> 6;
                let w_bit = 1u64 << (w_site & 63);

                let mut j1_sat = [0u16; 16];
                let mut sat_cnt = 0usize;
                let hr_j1 = unsafe { hr_tbl.get_unchecked(j1) };
                for i in 0..N {
                    let u = unsafe { *hr_j1.get_unchecked(i) } as usize;
                    let w = u >> 6;
                    let sh = u & 63;
                    let g1 = (unsafe { *state.load_ge1.get_unchecked(w) } >> sh) & 1;
                    let g2 = (unsafe { *state.load_ge2.get_unchecked(w) } >> sh) & 1;
                    let take = ((g1 & (g2 ^ 1)) as usize) & usize::from(u != site && u != w_site);
                    unsafe {
                        *j1_sat.get_unchecked_mut(sat_cnt) = u as u16;
                    }
                    sat_cnt += take;
                }

                for idx in 0..sat_cnt {
                    let u = unsafe { *j1_sat.get_unchecked(idx) } as usize;
                    unsafe {
                        *state.load_ge2.get_unchecked_mut(u >> 6) |= 1u64 << (u & 63);
                    }
                }
                let saved_w = unsafe { *state.load_ge2.get_unchecked(w_word) };
                unsafe {
                    *state.load_ge2.get_unchecked_mut(w_word) = saved_w & !w_bit;
                }

                let mut j2_packed: i32 = -1;
                {
                    let g2_ptr = state.load_ge2.as_ptr();
                    let syn_ptr = state.syndrome.as_ptr();
                    for &entry2 in code.vc_packed(w_site) {
                        let ch2 = (entry2 >> 6) as usize;
                        let unsat2 =
                            unsafe { (*syn_ptr.add(ch2 >> 6) >> (ch2 & 63)) & 1 } != 0;
                        if !unsat2 {
                            let hr_2 = unsafe { hr_tbl.get_unchecked(ch2) };
                            if unsafe { !any_hit_n::<N>(hr_2, g2_ptr) } {
                                j2_packed = entry2 as i32;
                                break;
                            }
                        }
                    }
                }

                // Exact aliasing-safe restore order (`Cond W5-HW-6b`, `#56` Catch #2b):
                // restore `w_word` FIRST, then clear `j1_sat`!
                unsafe {
                    *state.load_ge2.get_unchecked_mut(w_word) = saved_w;
                }
                for idx in 0..sat_cnt {
                    let u = unsafe { *j1_sat.get_unchecked(idx) } as usize;
                    unsafe {
                        *state.load_ge2.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
                    }
                }

                if j2_packed >= 0 {
                    let mut m_j1 = state.avail_word(code, j1) & !(1u64 << j1_site_pos);
                    while m_j1 != 0 {
                        let i = m_j1.trailing_zeros() as usize;
                        m_j1 &= m_j1 - 1;
                        let u = unsafe { *hr_j1.get_unchecked(i) } as usize;
                        if u != w_site {
                            let w = u >> 6;
                            let sh = u & 63;
                            let bit = 1u64 << sh;
                            unsafe {
                                let p1 = state.load_ge1.get_unchecked_mut(w);
                                let p2 = state.load_ge2.get_unchecked_mut(w);
                                let g1 = *p1;
                                let was1 = ((g1 >> sh) & 1) as usize;
                                *p2 |= g1 & bit;
                                *p1 = g1 | bit;
                                *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                                n_undo_g2 += was1;
                                *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                                n_undo_g1 += 1 - was1;
                            }
                        }
                    }
                    let j2p = j2_packed as usize;
                    let j2 = j2p >> 6;
                    let j2_pos = j2p & 63;
                    let mut m_j2 = state.avail_word(code, j2) & !(1u64 << j2_pos);
                    let hr_j2 = unsafe { hr_tbl.get_unchecked(j2) };
                    while m_j2 != 0 {
                        let i = m_j2.trailing_zeros() as usize;
                        m_j2 &= m_j2 - 1;
                        let u = unsafe { *hr_j2.get_unchecked(i) } as usize;
                        let w = u >> 6;
                        let sh = u & 63;
                        let bit = 1u64 << sh;
                        unsafe {
                            let p1 = state.load_ge1.get_unchecked_mut(w);
                            let p2 = state.load_ge2.get_unchecked_mut(w);
                            let g1 = *p1;
                            let was1 = ((g1 >> sh) & 1) as usize;
                            *p2 |= g1 & bit;
                            *p1 = g1 | bit;
                            *state.cold.fixed_undo_g2.get_unchecked_mut(n_undo_g2) = u as u16;
                            n_undo_g2 += was1;
                            *state.cold.fixed_undo_g1.get_unchecked_mut(n_undo_g1) = u as u16;
                            n_undo_g1 += 1 - was1;
                        }
                    }
                    if record_dual_cert {
                        state.even_repairs.push((j1 as u32, site as u32));
                        state.even_repairs.push((j2 as u32, w_site as u32));
                    }
                    #[cfg(feature = "profile_stats")]
                    {
                        state.stats.profile.s11b_wins += 1;
                        *used_s11b_this_row = true;
                    }
                    chained = true;
                    break;
                }
            }
            if !chained {
                ok = false;
                break;
            }
        } else {
            ok = false;
            break;
        }
    }

    if !ok {
        for i in 0..n_undo_g2 {
            let u = unsafe { *state.cold.fixed_undo_g2.get_unchecked(i) } as usize;
            unsafe {
                *state.load_ge2.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
            }
        }
        for i in 0..n_undo_g1 {
            let u = unsafe { *state.cold.fixed_undo_g1.get_unchecked(i) } as usize;
            unsafe {
                *state.load_ge1.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
            }
        }
        if record_dual_cert {
            state.even_repairs.truncate(repair_mark);
        }
        return W32FixedAttempt::Failed;
    }

    // Mark `load_dirty` ONLY on `fixed_undo_g1` when `ok == true`!
    if track_dirty {
        for i in 0..n_undo_g1 {
            let u = unsafe { *state.cold.fixed_undo_g1.get_unchecked(i) } as usize;
            SearchState::mark_dirty(&mut state.load_dirty, u >> 6);
        }
    }
    W32FixedAttempt::Ok
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
unsafe fn even_attempt_fixed_fast_bmi2<const SLOT: usize, const N: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> W32FixedAttempt {
    even_attempt_fixed_fast_body::<SLOT, N>(
        code,
        hr_tbl,
        state,
        row,
        eff_cap,
        allow_two_hop,
        track_dirty,
        enable_s11_w5,
        record_dual_cert,
        g2_first,
        #[cfg(feature = "profile_stats")]
        used_s11b_this_row,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn even_attempt_fixed_fast_scalar<const SLOT: usize, const N: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> W32FixedAttempt {
    even_attempt_fixed_fast_body::<SLOT, N>(
        code,
        hr_tbl,
        state,
        row,
        eff_cap,
        allow_two_hop,
        track_dirty,
        enable_s11_w5,
        record_dual_cert,
        g2_first,
        #[cfg(feature = "profile_stats")]
        used_s11b_this_row,
    )
}

/// Outlined dispatch for `W32-K2` (`+w32wd2`), supporting `SLOT == 8` (`N = 6` specialized on
/// `code.max_row <= 6` and `N = 8` on `max_row > 6`) and `SLOT == 10` (`N = 10`).
///
/// # Safety
/// Caller must ensure `hr_tbl` is the canonical `CsrCode::hr_fixed{8,10}` table for `code`
/// (every entry `<= code.n`, sentinel `code.n` having bit 0 in `load_ge1`/`load_ge2`, and
/// `code.vc_packed(site)` check indices `< hr_tbl.len()`).
#[inline(always)]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn even_attempt_fixed_w32_dispatch<const SLOT: usize>(
    code: &CsrCode,
    hr_tbl: &[[u16; SLOT]],
    state: &mut SearchState,
    row: usize,
    eff_cap: usize,
    allow_two_hop: bool,
    track_dirty: bool,
    enable_s11_w5: bool,
    record_dual_cert: bool,
    g2_first: bool,
    #[cfg(feature = "profile_stats")] used_s11b_this_row: &mut bool,
) -> W32FixedAttempt {
    let use_row6 = SLOT == 8 && code.max_row <= 6;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "bmi1",
        target_feature = "bmi2",
        target_feature = "popcnt"
    ))]
    {
        if matches!(
            state.isa_level,
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2
        ) {
            return unsafe {
                if use_row6 {
                    even_attempt_fixed_fast_bmi2::<SLOT, 6>(
                        code,
                        hr_tbl,
                        state,
                        row,
                        eff_cap,
                        allow_two_hop,
                        track_dirty,
                        enable_s11_w5,
                        record_dual_cert,
                        g2_first,
                        #[cfg(feature = "profile_stats")]
                        used_s11b_this_row,
                    )
                } else {
                    even_attempt_fixed_fast_bmi2::<SLOT, SLOT>(
                        code,
                        hr_tbl,
                        state,
                        row,
                        eff_cap,
                        allow_two_hop,
                        track_dirty,
                        enable_s11_w5,
                        record_dual_cert,
                        g2_first,
                        #[cfg(feature = "profile_stats")]
                        used_s11b_this_row,
                    )
                }
            };
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(
            target_feature = "avx2",
            target_feature = "bmi1",
            target_feature = "bmi2",
            target_feature = "popcnt"
        ))
    ))]
    {
        if matches!(
            state.isa_level,
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2
        ) && crate::simd::detect_isa_level() >= IsaLevel::Avx2
        {
            return unsafe {
                if use_row6 {
                    even_attempt_fixed_fast_bmi2::<SLOT, 6>(
                        code,
                        hr_tbl,
                        state,
                        row,
                        eff_cap,
                        allow_two_hop,
                        track_dirty,
                        enable_s11_w5,
                        record_dual_cert,
                        g2_first,
                        #[cfg(feature = "profile_stats")]
                        used_s11b_this_row,
                    )
                } else {
                    even_attempt_fixed_fast_bmi2::<SLOT, SLOT>(
                        code,
                        hr_tbl,
                        state,
                        row,
                        eff_cap,
                        allow_two_hop,
                        track_dirty,
                        enable_s11_w5,
                        record_dual_cert,
                        g2_first,
                        #[cfg(feature = "profile_stats")]
                        used_s11b_this_row,
                    )
                }
            };
        }
    }
    if use_row6 {
        even_attempt_fixed_fast_scalar::<SLOT, 6>(
            code,
            hr_tbl,
            state,
            row,
            eff_cap,
            allow_two_hop,
            track_dirty,
            enable_s11_w5,
            record_dual_cert,
            g2_first,
            #[cfg(feature = "profile_stats")]
            used_s11b_this_row,
        )
    } else {
        even_attempt_fixed_fast_scalar::<SLOT, SLOT>(
            code,
            hr_tbl,
            state,
            row,
            eff_cap,
            allow_two_hop,
            track_dirty,
            enable_s11_w5,
            record_dual_cert,
            g2_first,
            #[cfg(feature = "profile_stats")]
            used_s11b_this_row,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    #[test]
    fn hit_mask_and_col_at_most_one_exact_parity() {
        let mut seed = 0x5733_324B_3244_3201u64;
        for nw in [1usize, 8, 20, 45, 48] {
            let n = nw * 64 - 1;
            let mut bits = vec![0u64; nw];
            for trial in 0..64 {
                for w in &mut bits {
                    // Vary density from sparse (0..1 hits) to dense (multi-hit).
                    let r = lcg(&mut seed);
                    *w = if trial % 3 == 0 {
                        r & lcg(&mut seed) & lcg(&mut seed) & lcg(&mut seed)
                    } else if trial % 3 == 1 {
                        r & lcg(&mut seed)
                    } else {
                        r
                    };
                }
                bits[n >> 6] &= !(1u64 << (n & 63)); // sentinel n always 0!
                let mut row10 = [n as u16; 10];
                for s in 0..10 {
                    row10[s] = (lcg(&mut seed) as usize % n) as u16;
                }
                // Check N = 6, 8, 10 against scalar reference!
                for &(k, hm, col) in &[
                    (
                        6usize,
                        hit_mask_checked::<6>(&row10[..6], &bits),
                        col_at_most_one_checked::<6>(&row10[..6], &bits),
                    ),
                    (
                        8usize,
                        hit_mask_checked::<8>(&row10[..8], &bits),
                        col_at_most_one_checked::<8>(&row10[..8], &bits),
                    ),
                    (
                        10usize,
                        hit_mask_checked::<10>(&row10[..10], &bits),
                        col_at_most_one_checked::<10>(&row10[..10], &bits),
                    ),
                ] {
                    let mut exp_hm = 0u32;
                    let mut cnt = 0u32;
                    let mut last = -1i32;
                    for i in 0..k {
                        let u = row10[i] as usize;
                        if ((bits[u >> 6] >> (u & 63)) & 1) != 0 {
                            exp_hm |= 1u32 << i;
                            cnt += 1;
                            last = u as i32;
                        }
                    }
                    let exp_col = if cnt == 0 {
                        -1
                    } else if cnt == 1 {
                        last
                    } else {
                        -2
                    };
                    assert_eq!(hm, exp_hm, "hm mismatch nw={nw} k={k} trial={trial}");
                    assert_eq!(col, exp_col, "col mismatch nw={nw} k={k} trial={trial}");
                }
            }
        }
    }
}
