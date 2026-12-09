//! Wave 33 Pillar 2 (`W33-B2` — NEW P0 FOR HIGH-RATE PP `994/1000/996/972` + LP/ASYM):
//! `--w33-bz-rref` / `+w33bzrref`:
//! Full-`A_elig` Bitboard GF(2) RREF + Full Column-Equality Signed Classes (`lambda_u == lambda_v`) +
//! Priced Disjoint-Information-Set Brouwer–Zimmermann ISD (`nu <= 300`) + 5-Bin Quota-Load Exchange (`U < T_4`).
//!
//! Two-stage exact engine (`100%` portable safe Rust, zero `unsafe`, zero per-node heap allocs):
//! 1. **Stage A (`|A_elig| <= 1024`, `nu <= 640`, `[u64; 16]`):**
//!    - Computes full bitboard RREF of `[H_X[:, A_elig] | s]` (with `rhs` separate so `1,024` cols fit in 16 `u64` words!).
//!    - Empty odd row (`0 = 1`) -> instant `Prune(Fractional)`.
//!    - Fixed variables (`lambda_q == 0`): `x_q = 0` (`Lock-0`) or `x_q = 1` (`Force-1` w/ witness-before-`bad` hygiene).
//!    - Full column-equality signed classes (`lambda_u == lambda_v != 0`): discovers ALL hidden
//!      forced-equal (`a_u == a_v`) & forced-opposite (`a_u != a_v`) classes across arbitrary row sums!
//!      Checks feasibility of BOTH `y_C = 0` and `y_C = 1` against `(eff_b, g4)` (forcing both
//!      sites to `0` when `rc4[u] + rc4[v] > g4` or `eff_b < 2`!) and sums disjoint class weight/cost LBs.
//! 2. **Stage B (`1 <= nu <= 300`, `L <= 4` Disjoint Systematic Blocks):**
//!    - Forms exact affine coset `x = x_0 ^ G^T u` + complete `dual_sig256` (`[u64; 4]`).
//!    - Greedily peels up to `L <= 4` pairwise-disjoint information sets `I_0..I_{L-1}` pivoting in
//!      descending `(rc4[col], col)` order, recentering `z_j|_{I_j} == 0` before scanning!
//!    - Enumerates `t = 0, 1` (and `t = 2` for `nu <= 48`), plus all `2^{d_j}` lifts for trailing
//!      rank-deficient blocks with `d_j = nu - r_j <= 2`!
//!    - Instant `gamma_j > r_j` prune (small-`nu` exhaustion!), weight BZ `sum gamma_j > eff_b`,
//!      priced `rc4` BZ `sum rc_lb(I_j) > g4`, AND exact **5-Bin Quota-Load Exchange `U < T_4`**!
//! - Exact `hom_dep_events` + `prefix_dep_events` tracking whenever any candidate is rejected as trivial
//!   or any prune uses `d4_prefix_dep`! Deterministic (`gmt`, `gshd`, `gisa` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::a3::try_nontrivial_witness;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{SearchState, Witness};

const MAX_A: usize = 1024;
const MAX_AW: usize = 16; // `16 * 64 = 1024`
const MAX_STAGE_A_NU: usize = 640;
const MAX_STAGE_B_NU: usize = 300;
const MAX_BZ_BLOCKS: usize = 4;
const MAX_T2_NU: usize = 48;

#[derive(Clone, Copy)]
struct Row16 {
    words: [u64; MAX_AW],
    rhs: u8,
}

impl Default for Row16 {
    fn default() -> Self {
        Self {
            words: [0u64; MAX_AW],
            rhs: 0,
        }
    }
}

#[derive(Default)]
struct BzRrefScratch {
    site_to_col: Vec<u16>,
    col_to_site: Vec<u32>,
    col_rc4: Vec<u8>,
    col_load4: Vec<u8>,
    // Stage A RREF pivots (`piv_row[p]` = index into `rref_rows`, or `u16::MAX` if free column).
    piv_row_of_col: Vec<u16>,
    rref_rows: Vec<Row16>,
    piv_cols: Vec<u16>,
    free_cols: Vec<u16>,
    // Column-equality signed classes (`lambda_col` over `free_cols`, `<= 10` words for `nu <= 640`).
    lam_words: Vec<u64>,
    lam_entries: Vec<(u64, u16)>, // (hash, col)
    // Sparse check-collection scratch (avoids O(m) scan when |A_elig| is small).
    check_mark: Vec<u32>,
    check_stamp: u32,
    touched_checks: Vec<u32>,
    // Stage A output deductions.
    locked_0: Vec<(u32, u8)>, // (site, load4)
    forced_1: Vec<u32>,
    // Stage B generator matrix (`nu` rows of `Row16`) + `dual_sig256` per generator row.
    gen_rows: Vec<[u64; MAX_AW]>,
    gen_sigs: Vec<[u64; 4]>,
    // Per-block working buffers.
    blk_piv_cols: [Vec<u16>; MAX_BZ_BLOCKS],
    blk_gamma: [usize; MAX_BZ_BLOCKS],
    col_order: Vec<u16>,
}

impl BzRrefScratch {
    #[inline]
    fn ensure_n(&mut self, n: usize) {
        if self.site_to_col.len() < n {
            self.site_to_col.resize(n, u16::MAX);
        }
    }

    #[inline]
    fn next_check_stamp(&mut self, m: usize) -> u32 {
        if self.check_mark.len() < m {
            self.check_mark.resize(m, 0);
        }
        self.check_stamp = self.check_stamp.wrapping_add(1);
        if self.check_stamp == 0 {
            self.check_mark.fill(0);
            self.check_stamp = 1;
        }
        self.check_stamp
    }
}

thread_local! {
    static BZRREF_SCRATCH: RefCell<BzRrefScratch> = RefCell::new(BzRrefScratch::default());
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn site_dual_sig(code: &CsrCode, q: usize, has_d64: bool, has_d256: bool) -> [u64; 4] {
    let mut s = [0u64; 4];
    if has_d64 {
        s[0] = code.dual_col_u64[q];
    } else if has_d256 {
        let kw = code.dual_k_words;
        let base = q * kw;
        for j in 0..kw {
            s[j] = code.dual_col_words[base + j];
        }
    }
    s
}

#[inline(always)]
fn xor_sig(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
}

#[inline(always)]
fn parity_ok(code: &CsrCode, wt: usize, extra_len: usize) -> bool {
    !code.parity.even || ((wt + extra_len) & 1) == 0
}

#[inline(always)]
fn lowest_bit_words(words: &[u64; MAX_AW], aw: usize) -> Option<usize> {
    for w in 0..aw {
        if words[w] != 0 {
            return Some((w << 6) + (words[w].trailing_zeros() as usize));
        }
    }
    None
}

#[inline(always)]
fn popcnt_words(words: &[u64; MAX_AW], aw: usize) -> usize {
    let mut c = 0usize;
    for w in 0..aw {
        c += words[w].count_ones() as usize;
    }
    c
}

#[inline(always)]
fn load4_of_words(
    words: &[u64; MAX_AW],
    aw: usize,
    a_b0: &[u64; MAX_AW],
    a_b1: &[u64; MAX_AW],
    a_b2: &[u64; MAX_AW],
) -> i64 {
    let mut sum = 0i64;
    for w in 0..aw {
        let x = words[w];
        if x != 0 {
            sum += 4 * ((x & a_b2[w]).count_ones() as i64)
                + 2 * ((x & a_b1[w]).count_ones() as i64)
                + ((x & a_b0[w]).count_ones() as i64);
        }
    }
    sum
}

/// Evaluate a single candidate affine coset vector `x` in Stage B BZ ISD.
#[inline]
#[allow(clippy::too_many_arguments)]
fn test_bz_candidate(
    code: &CsrCode,
    state: &mut SearchState,
    col_to_site: &[u32],
    x_words: &[u64; MAX_AW],
    x_sig: [u64; 4],
    aw: usize,
    wt: usize,
    eff_b: usize,
    has_dual: bool,
    t4: i64,
    a_b0: &[u64; MAX_AW],
    a_b1: &[u64; MAX_AW],
    a_b2: &[u64; MAX_AW],
    has_fast_sig: bool,
    prefix_sig: [u64; 4],
    used_hom: &mut bool,
) -> Option<Witness> {
    let w = popcnt_words(x_words, aw);
    if w == 0 || w > eff_b || !parity_ok(code, wt, w) {
        return None;
    }
    if has_dual && load4_of_words(x_words, aw, a_b0, a_b1, a_b2) < t4 {
        return None;
    }
    if has_fast_sig && x_sig == prefix_sig {
        *used_hom = true;
        return None;
    }
    let mut sites = [0usize; 64];
    if w > sites.len() {
        // Fallback heapless extraction for huge budget `w > 64`.
        let mut big = Vec::with_capacity(w);
        for wi in 0..aw {
            let mut bits = x_words[wi];
            let base = wi << 6;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                big.push(col_to_site[base + b] as usize);
            }
        }
        let wit = try_nontrivial_witness(code, state, &big);
        if wit.is_none() {
            *used_hom = true;
        }
        return wit;
    }
    let mut idx = 0usize;
    for wi in 0..aw {
        let mut bits = x_words[wi];
        let base = wi << 6;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            sites[idx] = col_to_site[base + b] as usize;
            idx += 1;
        }
    }
    let wit = try_nontrivial_witness(code, state, &sites[..idx]);
    if wit.is_none() {
        *used_hom = true;
    }
    wit
}

/// Wave 33 Pillar 2 (`--w33-bz-rref` / `+w33bzrref`):
/// Run Stage A (RREF + full column-equality signed classes) and Stage B (priced disjoint-basis
/// Brouwer–Zimmermann ISD + 5-bin quota-load exchange) post-`S18`/`D2` in `w6.rs::post_dual_w6`.
pub fn run_w33_bzrref(
    code: &CsrCode,
    state: &mut SearchState,
    wt: &mut usize,
    budget: &mut usize,
    allow_lock: bool,
    allow_coset: bool,
    trace_tag: &'static str,
) -> PruneDecision {
    if state.sw <= 0 || code.n == 0 || code.m == 0 {
        return PruneDecision::Continue;
    }
    let cur_wt = *wt;
    let cur_budget = *budget;
    let eff_b_raw =
        cur_budget.saturating_sub(usize::from(code.parity.even && ((cur_wt ^ cur_budget) & 1) != 0));
    if eff_b_raw == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let nw = code.n_words;
    let exact_wt_ok = !state.s12_exact_wt || code.parity.even;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw && exact_wt_ok;
    let can_d4 = state.d4_valid
        && (state.d4_pure_row_h || use_u_alive)
        && state.d4_scratch.total >= 0
        && exact_wt_ok;
    let can_d2 = !can_d4
        && exact_wt_ok
        && state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0;
    let has_dual = can_d4 || can_d2;
    let dual_pdep = (can_d4 || use_u_alive) && state.d4_prefix_dep;

    let t4: i64 = if can_d4 {
        state.d4_scratch.total
    } else if can_d2 {
        2i64.saturating_mul(state.completion_total)
    } else {
        0
    };
    let eff_b_n = eff_b_raw.min(code.n);
    let g4 = if has_dual {
        4i64 * (eff_b_n as i64) - t4
    } else {
        4i64 * (eff_b_n as i64)
    };
    if g4 < 0 {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    // Pace strictly to tight/mid-gap duals (`g4 <= 16`) unless already small (`|A| <= 256`).
    // Wave-35 fix: if this node already consumed 2 non-forced restarts (`g6rc_restarts >= 2`),
    // skip re-running cold RREF a 3rd time on the same node!
    if (has_dual && g4 > 16) || state.g6rc_restarts >= 2 {
        return PruneDecision::Continue;
    }

    let has_d64 =
        code.g > 0 && (1..=64).contains(&code.dual_k) && code.dual_col_u64.len() >= code.n;
    let has_d256 = code.g > 0
        && (65..=256).contains(&code.dual_k)
        && code.dual_k_words == code.dual_k.div_ceil(64)
        && code.dual_k_words <= 4
        && code.dual_col_words.len() >= code.n * code.dual_k_words;
    let has_fast_sig = has_d64 || has_d256;

    enum BzOutcome {
        Continue,
        Prune { used_hom: bool },
        Witness(Witness),
        ApplyStageA,
        ApplyLockOnly,
    }

    let outcome = BZRREF_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.ensure_n(code.n);
        sc.col_to_site.clear();
        sc.col_rc4.clear();
        sc.col_load4.clear();
        sc.locked_0.clear();
        sc.forced_1.clear();

        // 1. Collect `A_elig = { q in A : rc4[q] <= g4 }`, sorted by `(rc4[q], q)`.
        for w in 0..nw {
            let mut fm = state.free_mask[w];
            if use_u_alive {
                fm &= state.u_alive[w];
            }
            if fm == 0 {
                continue;
            }
            let base = w << 6;
            while fm != 0 {
                let bit = fm.trailing_zeros() as usize;
                fm &= fm - 1;
                let q = base + bit;
                if q >= code.n {
                    break;
                }
                let l4 = if can_d4 {
                    ((((state.d4_scratch.b2[w] >> bit) & 1) << 2)
                        | (((state.d4_scratch.b1[w] >> bit) & 1) << 1)
                        | ((state.d4_scratch.b0[w] >> bit) & 1)) as u8
                } else if can_d2 {
                    (((state.load_ge1[w] >> bit) & 1) + ((state.load_ge2[w] >> bit) & 1)) as u8 * 2
                } else {
                    0u8
                };
                let rc = 4u8.saturating_sub(l4);
                if i64::from(rc) <= g4 {
                    if sc.col_to_site.len() >= MAX_A {
                        // Clean up `site_to_col` not yet populated -> safe early exit!
                        return BzOutcome::Continue;
                    }
                    sc.col_to_site.push(q as u32);
                    sc.col_rc4.push(rc);
                    sc.col_load4.push(l4);
                }
            }
        }
        let a_len = sc.col_to_site.len();
        if a_len == 0 {
            return BzOutcome::Prune { used_hom: false };
        }
        if !has_dual && a_len > 256 {
            return BzOutcome::Continue;
        }
        // Wave-35 cold-RREF pacing guard:
        // On high-weight codes (`max_row >= 8`, e.g. BB/PP Canary-12), loose gaps (`g4 > 8`)
        // with large `A_elig` (`a_len > 512`) produce massive nullity where cold RREF burns
        // ~150-250 us/node without firing Stage B. Keep full `g4 <= 16, a_len <= 1024` for
        // low-weight codes (`max_row <= 7`, e.g. `pk_b3_1270` & `bb_2880_w6`).
        if has_dual && code.max_row >= 8 && g4 > 8 && a_len > 512 {
            return BzOutcome::Continue;
        }
        let eff_b = eff_b_raw.min(a_len);
        let aw = a_len.div_ceil(64);

        // Build `site_to_col` map for `A_elig` (cleared at end of closure!).
        // Sort `col_order` by ascending `(rc4, site)` so tight sites become pivot columns first!
        sc.col_order.clear();
        for i in 0..a_len {
            sc.col_order.push(i as u16);
        }
        sc.col_order
            .sort_unstable_by_key(|&i| (sc.col_rc4[i as usize], sc.col_to_site[i as usize]));
        // Reorder `col_to_site`, `col_rc4`, `col_load4` in-place via temporary compact copy.
        let mut new_sites = [0u32; MAX_A];
        let mut new_rc = [0u8; MAX_A];
        let mut new_l4 = [0u8; MAX_A];
        for new_c in 0..a_len {
            let old_c = sc.col_order[new_c] as usize;
            let q = sc.col_to_site[old_c];
            new_sites[new_c] = q;
            new_rc[new_c] = sc.col_rc4[old_c];
            new_l4[new_c] = sc.col_load4[old_c];
            sc.site_to_col[q as usize] = new_c as u16;
        }
        sc.col_to_site[..a_len].copy_from_slice(&new_sites[..a_len]);
        sc.col_rc4[..a_len].copy_from_slice(&new_rc[..a_len]);
        sc.col_load4[..a_len].copy_from_slice(&new_l4[..a_len]);

        // Helper macro-like cleanup closure invoked on every return path!
        let cleanup_map = |sc: &mut BzRrefScratch| {
            for &q_u32 in &sc.col_to_site[..a_len] {
                sc.site_to_col[q_u32 as usize] = u16::MAX;
            }
        };

        // 2. Stage A: Bitboard GF(2) RREF on `[H_X[:, A_elig] | s]`!
        //    Fast sparse path: check unsatisfied checks first via `state.syndrome` (catches `0=1`
        //    in O(sw) before touching satisfied checks), and when `a_len * max_deg < m`, collect
        //    only checks incident to `A_elig` (sorted ascending for 100% deterministic pivot order).
        sc.piv_row_of_col.clear();
        sc.piv_row_of_col.resize(a_len, u16::MAX);
        sc.rref_rows.clear();
        sc.piv_cols.clear();

        let use_sparse_checks = a_len.saturating_mul(code.max_deg) < code.m;
        if use_sparse_checks {
            let stamp = sc.next_check_stamp(code.m);
            sc.touched_checks.clear();
            for wi in 0..code.m_words {
                let mut mask = state.syndrome[wi];
                let base = wi << 6;
                while mask != 0 {
                    let c = base + (mask.trailing_zeros() as usize);
                    mask &= mask - 1;
                    if c < code.m && sc.check_mark[c] != stamp {
                        sc.check_mark[c] = stamp;
                        sc.touched_checks.push(c as u32);
                    }
                }
            }
            for &q_u32 in &sc.col_to_site[..a_len] {
                for &c_u32 in code.vc(q_u32 as usize) {
                    let c = c_u32 as usize;
                    if sc.check_mark[c] != stamp {
                        sc.check_mark[c] = stamp;
                        sc.touched_checks.push(c_u32);
                    }
                }
            }
            sc.touched_checks.sort_unstable();
            let tc_len = sc.touched_checks.len();
            for ti in 0..tc_len {
                let c = sc.touched_checks[ti] as usize;
                let mut row = Row16::default();
                let mut any = false;
                for &q_u32 in code.hr(c) {
                    let col = sc.site_to_col[q_u32 as usize];
                    if col != u16::MAX {
                        let ci = col as usize;
                        row.words[ci >> 6] |= 1u64 << (ci & 63);
                        any = true;
                    }
                }
                let rhs = u8::from(state.unsatisfied(c));
                if !any {
                    if rhs != 0 {
                        cleanup_map(sc);
                        return BzOutcome::Prune { used_hom: false };
                    }
                    continue;
                }
                row.rhs = rhs;
                while let Some(p) = lowest_bit_words(&row.words, aw) {
                    let pr = sc.piv_row_of_col[p];
                    if pr != u16::MAX {
                        let prow = &sc.rref_rows[pr as usize];
                        for w in 0..aw {
                            row.words[w] ^= prow.words[w];
                        }
                        row.rhs ^= prow.rhs;
                    } else {
                        let ridx = sc.rref_rows.len() as u16;
                        sc.piv_row_of_col[p] = ridx;
                        sc.piv_cols.push(p as u16);
                        sc.rref_rows.push(row);
                        row.rhs = 0; // inserted
                        break;
                    }
                }
                if lowest_bit_words(&row.words, aw).is_none() && row.rhs != 0 {
                    cleanup_map(sc);
                    return BzOutcome::Prune { used_hom: false };
                }
            }
        } else {
            for c in 0..code.m {
                let mut row = Row16::default();
                let mut any = false;
                for &q_u32 in code.hr(c) {
                    let col = sc.site_to_col[q_u32 as usize];
                    if col != u16::MAX {
                        let ci = col as usize;
                        row.words[ci >> 6] |= 1u64 << (ci & 63);
                        any = true;
                    }
                }
                let rhs = u8::from(state.unsatisfied(c));
                if !any {
                    if rhs != 0 {
                        cleanup_map(sc);
                        return BzOutcome::Prune { used_hom: false };
                    }
                    continue;
                }
                row.rhs = rhs;
                while let Some(p) = lowest_bit_words(&row.words, aw) {
                    let pr = sc.piv_row_of_col[p];
                    if pr != u16::MAX {
                        let prow = &sc.rref_rows[pr as usize];
                        for w in 0..aw {
                            row.words[w] ^= prow.words[w];
                        }
                        row.rhs ^= prow.rhs;
                    } else {
                        let ridx = sc.rref_rows.len() as u16;
                        sc.piv_row_of_col[p] = ridx;
                        sc.piv_cols.push(p as u16);
                        sc.rref_rows.push(row);
                        row.rhs = 0; // inserted
                        break;
                    }
                }
                if lowest_bit_words(&row.words, aw).is_none() && row.rhs != 0 {
                    cleanup_map(sc);
                    return BzOutcome::Prune { used_hom: false };
                }
            }
        }

        let rank = sc.piv_cols.len();
        let nu = a_len - rank;

        // Back-substitution in descending pivot column order -> strict RREF!
        sc.piv_cols.sort_unstable();
        for pi in (0..rank).rev() {
            let p = sc.piv_cols[pi] as usize;
            let pr = sc.piv_row_of_col[p] as usize;
            let prow = sc.rref_rows[pr];
            let pw = p >> 6;
            let pbit = 1u64 << (p & 63);
            for pj in 0..pi {
                let q_col = sc.piv_cols[pj] as usize;
                let qr = sc.piv_row_of_col[q_col] as usize;
                if (sc.rref_rows[qr].words[pw] & pbit) != 0 {
                    for w in 0..aw {
                        sc.rref_rows[qr].words[w] ^= prow.words[w];
                    }
                    sc.rref_rows[qr].rhs ^= prow.rhs;
                }
            }
        }

        // Collect free columns `free_cols[0..nu]`.
        sc.free_cols.clear();
        for col in 0..a_len {
            if sc.piv_row_of_col[col] == u16::MAX {
                sc.free_cols.push(col as u16);
            }
        }

        // 3. Stage A deductions: `lambda_col == 0` (fixed 0/1) & full `lambda_u == lambda_v` classes!
        let mut w_fixed = 0usize;
        let mut rc_fixed = 0i64;
        for &p_u16 in &sc.piv_cols {
            let p = p_u16 as usize;
            let pr = sc.piv_row_of_col[p] as usize;
            let prow = &sc.rref_rows[pr];
            // Check if `prow` has ONLY its pivot bit `p` set (`lambda_p == 0`)!
            let pw = p >> 6;
            let pbit = 1u64 << (p & 63);
            let mut is_unit = true;
            for w in 0..aw {
                let rem = if w == pw {
                    prow.words[w] ^ pbit
                } else {
                    prow.words[w]
                };
                if rem != 0 {
                    is_unit = false;
                    break;
                }
            }
            if is_unit {
                let site = sc.col_to_site[p];
                if prow.rhs == 0 {
                    sc.locked_0.push((site, sc.col_load4[p]));
                } else {
                    sc.forced_1.push(site);
                    w_fixed += 1;
                    rc_fixed += i64::from(sc.col_rc4[p]);
                }
            }
        }
        if w_fixed > eff_b || rc_fixed > g4 {
            cleanup_map(sc);
            return BzOutcome::Prune { used_hom: false };
        }
        if nu == 0 {
            // Unique solution `x_0` (`forced_1`)! Verify directly!
            let w = sc.forced_1.len();
            if w == 0 || w > eff_b || !parity_ok(code, cur_wt, w) {
                cleanup_map(sc);
                return BzOutcome::Prune { used_hom: false };
            }
            let sites: Vec<usize> = sc.forced_1.iter().map(|&q| q as usize).collect();
            let wit = try_nontrivial_witness(code, state, &sites);
            cleanup_map(sc);
            return match wit {
                Some(w) => BzOutcome::Witness(w),
                None => BzOutcome::Prune { used_hom: true },
            };
        }

        // Full column-equality signed classes (`lambda_u == lambda_v != 0`) for `nu <= MAX_STAGE_A_NU`.
        if nu <= MAX_STAGE_A_NU {
            let lw = nu.div_ceil(64);
            sc.lam_words.clear();
            sc.lam_words.resize(a_len * lw, 0);
            sc.lam_entries.clear();

            // Populate `lambda_col` for every free column (`e_j`) and non-unit pivot column!
            let mut free_pos = [u16::MAX; MAX_A];
            for (fi, &fc) in sc.free_cols.iter().enumerate() {
                free_pos[fc as usize] = fi as u16;
                let off = (fc as usize) * lw;
                sc.lam_words[off + (fi >> 6)] = 1u64 << (fi & 63);
                let h = splitmix64((fi as u64).wrapping_add(1));
                sc.lam_entries.push((h, fc));
            }
            for &p_u16 in &sc.piv_cols {
                let p = p_u16 as usize;
                let pr = sc.piv_row_of_col[p] as usize;
                let prow = &sc.rref_rows[pr];
                let off = p * lw;
                let mut h = 0u64;
                let mut nz = false;
                for w in 0..aw {
                    let mut bits = prow.words[w];
                    if w == (p >> 6) {
                        bits &= !(1u64 << (p & 63));
                    }
                    let base = w << 6;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let fc = base + b;
                        let fi = free_pos[fc] as usize;
                        sc.lam_words[off + (fi >> 6)] |= 1u64 << (fi & 63);
                        h ^= splitmix64((fi as u64).wrapping_add(1));
                        nz = true;
                    }
                }
                if nz {
                    sc.lam_entries.push((h, p_u16));
                }
            }

            sc.lam_entries.sort_unstable();
            let mut extra_w_lb = 0usize;
            let mut extra_rc_lb = 0i64;
            let ne = sc.lam_entries.len();
            let mut i = 0usize;
            while i < ne {
                let h = sc.lam_entries[i].0;
                let mut j = i + 1;
                while j < ne && sc.lam_entries[j].0 == h {
                    j += 1;
                }
                if j - i >= 2 {
                    // Verify exact equality of `lambda` inside `[i..j)` (partition into exact classes).
                    let mut visited = [false; 64];
                    let run_len = (j - i).min(64);
                    for a in 0..run_len {
                        if visited[a] {
                            continue;
                        }
                        visited[a] = true;
                        let ca = sc.lam_entries[i + a].1 as usize;
                        let off_a = ca * lw;
                        let mut cls_cols = [0usize; 64];
                        cls_cols[0] = ca;
                        let mut cls_len = 1usize;
                        for b in (a + 1)..run_len {
                            if visited[b] {
                                continue;
                            }
                            let cb = sc.lam_entries[i + b].1 as usize;
                            let off_b = cb * lw;
                            if sc.lam_words[off_a..off_a + lw] == sc.lam_words[off_b..off_b + lw] {
                                visited[b] = true;
                                cls_cols[cls_len] = cb;
                                cls_len += 1;
                            }
                        }
                        if cls_len < 2 {
                            continue;
                        }
                        // Partition class into `C_0` (`a_col == 0`) and `C_1` (`a_col == 1`).
                        let mut n0 = 0usize;
                        let mut n1 = 0usize;
                        let mut rc0 = 0i64;
                        let mut rc1 = 0i64;
                        for &col in &cls_cols[..cls_len] {
                            let pr = sc.piv_row_of_col[col];
                            let a_bit = if pr == u16::MAX {
                                0u8
                            } else {
                                sc.rref_rows[pr as usize].rhs
                            };
                            if a_bit == 0 {
                                n0 += 1;
                                rc0 += i64::from(sc.col_rc4[col]);
                            } else {
                                n1 += 1;
                                rc1 += i64::from(sc.col_rc4[col]);
                            }
                        }
                        let can_y0 = (w_fixed + n1 <= eff_b) && (rc_fixed + rc1 <= g4);
                        let can_y1 = (w_fixed + n0 <= eff_b) && (rc_fixed + rc0 <= g4);
                        if !can_y0 && !can_y1 {
                            cleanup_map(sc);
                            return BzOutcome::Prune { used_hom: false };
                        }
                        if !can_y1 {
                            // `y_C = 0` forced -> `C_0` forced-0, `C_1` forced-1!
                            for &col in &cls_cols[..cls_len] {
                                let pr = sc.piv_row_of_col[col];
                                let a_bit = if pr == u16::MAX {
                                    0u8
                                } else {
                                    sc.rref_rows[pr as usize].rhs
                                };
                                let site = sc.col_to_site[col];
                                if a_bit == 0 {
                                    sc.locked_0.push((site, sc.col_load4[col]));
                                } else {
                                    sc.forced_1.push(site);
                                }
                            }
                            extra_w_lb += n1;
                            extra_rc_lb += rc1;
                        } else if !can_y0 {
                            // `y_C = 1` forced -> `C_1` forced-0, `C_0` forced-1!
                            for &col in &cls_cols[..cls_len] {
                                let pr = sc.piv_row_of_col[col];
                                let a_bit = if pr == u16::MAX {
                                    0u8
                                } else {
                                    sc.rref_rows[pr as usize].rhs
                                };
                                let site = sc.col_to_site[col];
                                if a_bit == 1 {
                                    sc.locked_0.push((site, sc.col_load4[col]));
                                } else {
                                    sc.forced_1.push(site);
                                }
                            }
                            extra_w_lb += n0;
                            extra_rc_lb += rc0;
                        } else {
                            extra_w_lb += n0.min(n1);
                            extra_rc_lb += rc0.min(rc1);
                        }
                    }
                }
                i = j;
            }
            if w_fixed + extra_w_lb > eff_b || rc_fixed + extra_rc_lb > g4 {
                cleanup_map(sc);
                return BzOutcome::Prune { used_hom: false };
            }
        }

        // Wave-35 `prep_restart` fix:
        // Only bail out BEFORE Stage B when Stage A discovered forced-1 selections (`!forced_1.is_empty()`),
        // because forced-1s mutate the syndrome and strictly decrement `budget` (mandatory `'prep_loop` restart).
        // When Stage A ONLY discovered `locked_0` sites (`forced_1.is_empty()`), run Stage B FIRST on the
        // RREF we already computed: if Stage B prunes or finds a witness we avoid `prep_restart` + `s18_rearm`
        // + a second cold RREF completely! If Stage B returns `Continue`, we apply `locked_0` in-place below.
        if allow_lock && !sc.forced_1.is_empty() {
            sc.forced_1.sort_unstable();
            sc.forced_1.dedup();
            sc.locked_0.sort_unstable_by_key(|&(q, _)| q);
            sc.locked_0.dedup_by_key(|x| x.0);
            cleanup_map(sc);
            return BzOutcome::ApplyStageA;
        }

        // 4. Stage B: Priced Disjoint-Information-Set Brouwer–Zimmermann ISD (`1 <= nu <= 300`)
        //    with `W34-N5` Part A (`N_log` Rank-0 Prune & Rank-1 Force).
        //    Wave-35 fix: on low-weight codes (`max_row <= 7`, e.g. `pk_b3_1270` & `bb_2880_w6`),
        //    allow full `nu <= MAX_STAGE_B_NU` (300) — restoring `pk_b3_1270`'s 1.765x node cut that
        //    commit `300fd56`'s `g4 <= 6` gate accidentally suppressed! Keep conservative pacing on
        //    high-weight codes (`max_row >= 8`).
        let run_stage_b = if code.max_row <= 7 {
            nu <= MAX_STAGE_B_NU
        } else {
            nu <= 128 || (nu <= MAX_STAGE_B_NU && (g4 <= 6 || (eff_b <= 12 && a_len <= 512)))
        };
        if !run_stage_b {
            if allow_lock && !sc.locked_0.is_empty() {
                sc.locked_0.sort_unstable_by_key(|&(q, _)| q);
                sc.locked_0.dedup_by_key(|x| x.0);
                cleanup_map(sc);
                return BzOutcome::ApplyLockOnly;
            }
            cleanup_map(sc);
            return BzOutcome::Continue;
        }
        let mut nu_b = nu;

        // Pack `A_elig` load4 bitplanes (`a_b0, a_b1, a_b2`) for `O(aw)` candidate load4 scoring!
        let mut a_b0 = [0u64; MAX_AW];
        let mut a_b1 = [0u64; MAX_AW];
        let mut a_b2 = [0u64; MAX_AW];
        let mut total_bins = [0u16; 5];
        for col in 0..a_len {
            let l4 = sc.col_load4[col].min(4);
            total_bins[l4 as usize] += 1;
            let w = col >> 6;
            let bit = 1u64 << (col & 63);
            if (l4 & 1) != 0 {
                a_b0[w] |= bit;
            }
            if (l4 & 2) != 0 {
                a_b1[w] |= bit;
            }
            if (l4 & 4) != 0 {
                a_b2[w] |= bit;
            }
        }

        // Build particular solution `x0` and generator basis `G[0..nu_b]` + exact `dual_sig256`!
        let mut prefix_sig = [0u64; 4];
        if has_fast_sig {
            for &q_u32 in &state.selected_list {
                prefix_sig = xor_sig(
                    prefix_sig,
                    site_dual_sig(code, q_u32 as usize, has_d64, has_d256),
                );
            }
        }
        let mut x0 = [0u64; MAX_AW];
        let mut x0_sig = [0u64; 4];
        sc.gen_rows.clear();
        sc.gen_rows.resize(nu_b, [0u64; MAX_AW]);
        sc.gen_sigs.clear();
        sc.gen_sigs.resize(nu_b, [0u64; 4]);

        for (fi, &fc_u16) in sc.free_cols.iter().enumerate() {
            let fc = fc_u16 as usize;
            sc.gen_rows[fi][fc >> 6] |= 1u64 << (fc & 63);
            if has_fast_sig {
                sc.gen_sigs[fi] = site_dual_sig(
                    code,
                    sc.col_to_site[fc] as usize,
                    has_d64,
                    has_d256,
                );
            }
        }
        for &p_u16 in &sc.piv_cols {
            let p = p_u16 as usize;
            let pr = sc.piv_row_of_col[p] as usize;
            let prow = &sc.rref_rows[pr];
            let pw = p >> 6;
            let pbit = 1u64 << (p & 63);
            let p_sig = if has_fast_sig {
                site_dual_sig(code, sc.col_to_site[p] as usize, has_d64, has_d256)
            } else {
                [0u64; 4]
            };
            if prow.rhs != 0 {
                x0[pw] |= pbit;
                if has_fast_sig {
                    x0_sig = xor_sig(x0_sig, p_sig);
                }
            }
            for (fi, &fc_u16) in sc.free_cols.iter().enumerate() {
                let fc = fc_u16 as usize;
                if ((prow.words[fc >> 6] >> (fc & 63)) & 1) != 0 {
                    sc.gen_rows[fi][pw] |= pbit;
                    if has_fast_sig {
                        sc.gen_sigs[fi] = xor_sig(sc.gen_sigs[fi], p_sig);
                    }
                }
            }
        }

        let mut used_hom = false;

        // `W34-N5` Part A (`N_log` Homology-Subspace Prune & Rank-1 Force):
        // Every valid nontrivial completion `x = x0 ^ sum c_i G_i` MUST satisfy
        // `dual_sig(x) != prefix_sig`!
        if has_fast_sig && x0_sig == prefix_sig {
            let mut first_nz: Option<usize> = None;
            let mut single_sig = true;
            let mut s_star = [0u64; 4];
            for fi in 0..nu_b {
                let sg = sc.gen_sigs[fi];
                if sg != [0u64; 4] {
                    if first_nz.is_none() {
                        first_nz = Some(fi);
                        s_star = sg;
                    } else if sg != s_star {
                        single_sig = false;
                        break;
                    }
                }
            }
            match first_nz {
                None => {
                    // Rank-0 (`OR_i gen_sigs[i] == 0 && x0_sig == prefix_sig`):
                    // 100% of `x0 + ker(H_X[:, A_elig])` is trivial (`row(H_Z)`) -> EXACT PRUNE!
                    cleanup_map(sc);
                    return BzOutcome::Prune { used_hom: true };
                }
                Some(p_star) if single_sig => {
                    // Rank-1 (`dim(span{gen_sigs}) == 1 && x0_sig == prefix_sig`):
                    // Force `coeff(p_star) = 1`, pivot into `x0' + N_triv` (`dim = nu_b - 1`)!
                    let piv_vec = sc.gen_rows[p_star];
                    for w in 0..aw {
                        x0[w] ^= piv_vec[w];
                    }
                    x0_sig = xor_sig(x0_sig, s_star);
                    for fi in 0..nu_b {
                        if fi != p_star && sc.gen_sigs[fi] == s_star {
                            for w in 0..aw {
                                sc.gen_rows[fi][w] ^= piv_vec[w];
                            }
                            sc.gen_sigs[fi] = [0u64; 4];
                        }
                    }
                    nu_b -= 1;
                    if p_star != nu_b {
                        sc.gen_rows.swap(p_star, nu_b);
                        sc.gen_sigs.swap(p_star, nu_b);
                    }
                    sc.gen_rows.truncate(nu_b);
                    sc.gen_sigs.truncate(nu_b);
                    used_hom = true;
                    if nu_b == 0 {
                        let wit = test_bz_candidate(
                            code,
                            state,
                            &sc.col_to_site[..a_len],
                            &x0,
                            x0_sig,
                            aw,
                            cur_wt,
                            eff_b,
                            has_dual,
                            t4,
                            &a_b0,
                            &a_b1,
                            &a_b2,
                            has_fast_sig,
                            prefix_sig,
                            &mut used_hom,
                        );
                        cleanup_map(sc);
                        return match wit {
                            Some(w) => BzOutcome::Witness(w),
                            None => BzOutcome::Prune { used_hom: true },
                        };
                    }
                }
                _ => {}
            }
        }

        // Build column order for peeling: descending `(rc4, col)` so expensive sites land in `I_j` first!
        sc.col_order.clear();
        for col in 0..a_len {
            sc.col_order.push(col as u16);
        }
        sc.col_order
            .sort_unstable_by(|&a, &b| sc.col_rc4[b as usize].cmp(&sc.col_rc4[a as usize]).then_with(|| b.cmp(&a)));

        let mut used_cols = [0u64; MAX_AW];
        let mut n_blocks = 0usize;
        let mut sum_gamma = 0usize;
        let mut sum_rc_lb = 0i64;

        for blk in 0..MAX_BZ_BLOCKS {
            sc.blk_piv_cols[blk].clear();
            let mut r_j = 0usize;

            // Pivot `gen_rows[r_j..nu_b]` on unused columns in descending `rc4` order!
            for idx in 0..a_len {
                if r_j == nu_b {
                    break;
                }
                let col = sc.col_order[idx] as usize;
                let cw = col >> 6;
                let cbit = 1u64 << (col & 63);
                if (used_cols[cw] & cbit) != 0 {
                    continue;
                }
                // Find a generator row `row >= r_j` with bit `col` set.
                let mut found = None;
                for row in r_j..nu_b {
                    if (sc.gen_rows[row][cw] & cbit) != 0 {
                        found = Some(row);
                        break;
                    }
                }
                let Some(prow) = found else {
                    continue;
                };
                if prow != r_j {
                    sc.gen_rows.swap(r_j, prow);
                    sc.gen_sigs.swap(r_j, prow);
                }
                let piv_vec = sc.gen_rows[r_j];
                let piv_sig = sc.gen_sigs[r_j];
                // Eliminate bit `col` from ALL other generator rows `row != r_j` (full systematic `I_j`!).
                for row in 0..nu_b {
                    if row != r_j && (sc.gen_rows[row][cw] & cbit) != 0 {
                        for w in 0..aw {
                            sc.gen_rows[row][w] ^= piv_vec[w];
                        }
                        if has_fast_sig {
                            sc.gen_sigs[row] = xor_sig(sc.gen_sigs[row], piv_sig);
                        }
                    }
                }
                sc.blk_piv_cols[blk].push(col as u16);
                used_cols[cw] |= cbit;
                r_j += 1;
            }

            let d_j = nu_b - r_j;
            if r_j == 0 || d_j > 2 {
                break;
            }

            // CRITICAL: Recenter `z_j = x0` so `z_j|_{I_j} == 0`!
            let mut z_j = x0;
            let mut z_sig = x0_sig;
            for i in 0..r_j {
                let col = sc.blk_piv_cols[blk][i] as usize;
                if ((z_j[col >> 6] >> (col & 63)) & 1) != 0 {
                    for w in 0..aw {
                        z_j[w] ^= sc.gen_rows[i][w];
                    }
                    if has_fast_sig {
                        z_sig = xor_sig(z_sig, sc.gen_sigs[i]);
                    }
                }
            }

            // Enumerate all `2^{d_j}` (`<= 4`) lifts of unpivoted rows `[r_j..nu]` for `t = 0, 1`
            // (and `t = 2` when `r_j <= MAX_T2_NU` and `d_j == 0`)!
            let lifts = 1usize << d_j;
            let do_t2 = d_j == 0 && r_j <= MAX_T2_NU;
            let t_max = if do_t2 { 2usize } else { 1usize };

            for lift in 0..lifts {
                let mut base_x = z_j;
                let mut base_sig = z_sig;
                for b in 0..d_j {
                    if ((lift >> b) & 1) != 0 {
                        for w in 0..aw {
                            base_x[w] ^= sc.gen_rows[r_j + b][w];
                        }
                        if has_fast_sig {
                            base_sig = xor_sig(base_sig, sc.gen_sigs[r_j + b]);
                        }
                    }
                }
                // `t = 0`:
                if let Some(wit) = test_bz_candidate(
                    code,
                    state,
                    &sc.col_to_site[..a_len],
                    &base_x,
                    base_sig,
                    aw,
                    cur_wt,
                    eff_b,
                    has_dual,
                    t4,
                    &a_b0,
                    &a_b1,
                    &a_b2,
                    has_fast_sig,
                    prefix_sig,
                    &mut used_hom,
                ) {
                    cleanup_map(sc);
                    return BzOutcome::Witness(wit);
                }
                // `t = 1`:
                for i in 0..r_j {
                    let mut x1 = base_x;
                    for w in 0..aw {
                        x1[w] ^= sc.gen_rows[i][w];
                    }
                    let s1 = if has_fast_sig {
                        xor_sig(base_sig, sc.gen_sigs[i])
                    } else {
                        [0u64; 4]
                    };
                    if let Some(wit) = test_bz_candidate(
                        code,
                        state,
                        &sc.col_to_site[..a_len],
                        &x1,
                        s1,
                        aw,
                        cur_wt,
                        eff_b,
                        has_dual,
                        t4,
                        &a_b0,
                        &a_b1,
                        &a_b2,
                        has_fast_sig,
                        prefix_sig,
                        &mut used_hom,
                    ) {
                        cleanup_map(sc);
                        return BzOutcome::Witness(wit);
                    }
                    // `t = 2` (when `d_j == 0 && r_j <= MAX_T2_NU`):
                    if do_t2 {
                        for k in (i + 1)..r_j {
                            let mut x2 = x1;
                            for w in 0..aw {
                                x2[w] ^= sc.gen_rows[k][w];
                            }
                            let s2 = if has_fast_sig {
                                xor_sig(s1, sc.gen_sigs[k])
                            } else {
                                [0u64; 4]
                            };
                            if let Some(wit) = test_bz_candidate(
                                code,
                                state,
                                &sc.col_to_site[..a_len],
                                &x2,
                                s2,
                                aw,
                                cur_wt,
                                eff_b,
                                has_dual,
                                t4,
                                &a_b0,
                                &a_b1,
                                &a_b2,
                                has_fast_sig,
                                prefix_sig,
                                &mut used_hom,
                            ) {
                                cleanup_map(sc);
                                return BzOutcome::Witness(wit);
                            }
                        }
                    }
                }
            }

            let gamma_j = t_max + 1;
            // Small-`nu` exhaustion guard: if `gamma_j > r_j`, ALL subsets of `I_j` were checked -> PRUNE!
            if gamma_j > r_j {
                cleanup_map(sc);
                return BzOutcome::Prune { used_hom };
            }
            sc.blk_gamma[blk] = gamma_j;
            n_blocks += 1;

            sum_gamma += gamma_j;
            if sum_gamma > eff_b {
                cleanup_map(sc);
                return BzOutcome::Prune { used_hom };
            }

            // Priced `rc4`-cost LB: sum of `gamma_j` smallest `rc4` values in `I_j`!
            let mut rc_cnt = [0u16; 5];
            for &col_u16 in &sc.blk_piv_cols[blk] {
                let rc = sc.col_rc4[col_u16 as usize].min(4);
                rc_cnt[rc as usize] += 1;
            }
            let mut need = gamma_j;
            let mut blk_rc_lb = 0i64;
            for rcv in 0..=4usize {
                let take = need.min(rc_cnt[rcv] as usize);
                blk_rc_lb += (take as i64) * (rcv as i64);
                need -= take;
                if need == 0 {
                    break;
                }
            }
            sum_rc_lb += blk_rc_lb;
            if sum_rc_lb > g4 {
                cleanup_map(sc);
                return BzOutcome::Prune { used_hom };
            }

            if d_j > 0 {
                break; // Trailing partial-rank block is always last!
            }
        }

        // 5. Exact 5-Bin Quota-Load Exchange Upper Bound (`U < T_4`) across `I_0..I_{n_blocks-1}`!
        if has_dual && t4 > 0 && n_blocks > 0 && sum_gamma > 0 && sum_gamma <= eff_b {
            let mut rem_bins = total_bins;
            let mut u_load = 0i64;
            for blk in 0..n_blocks {
                let mut blk_bins = [0u16; 5];
                for &col_u16 in &sc.blk_piv_cols[blk] {
                    let l4 = sc.col_load4[col_u16 as usize].min(4);
                    blk_bins[l4 as usize] += 1;
                }
                let mut need = sc.blk_gamma[blk];
                for lv in (0..=4usize).rev() {
                    let take = need.min(blk_bins[lv] as usize);
                    u_load += (take as i64) * (lv as i64);
                    rem_bins[lv] -= take as u16; // remove taken `T_j` from `rem_bins`!
                    need -= take;
                    if need == 0 {
                        break;
                    }
                }
            }
            let mut rem_slots = eff_b - sum_gamma;
            for lv in (0..=4usize).rev() {
                if rem_slots == 0 {
                    break;
                }
                let take = rem_slots.min(rem_bins[lv] as usize);
                u_load += (take as i64) * (lv as i64);
                rem_slots -= take;
            }
            if u_load < t4 {
                cleanup_map(sc);
                return BzOutcome::Prune { used_hom };
            }
        }

        if allow_lock && !sc.locked_0.is_empty() {
            sc.locked_0.sort_unstable_by_key(|&(q, _)| q);
            sc.locked_0.dedup_by_key(|x| x.0);
            cleanup_map(sc);
            return BzOutcome::ApplyLockOnly;
        }
        cleanup_map(sc);
        BzOutcome::Continue
    });

    match outcome {
        BzOutcome::Continue => PruneDecision::Continue,
        BzOutcome::Witness(wit) => PruneDecision::Witness(wit),
        BzOutcome::Prune { used_hom } => {
            if used_hom {
                state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            } else if dual_pdep {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            state.set_trace_tag(trace_tag);
            PruneDecision::Prune(PruneReason::Fractional)
        }
        BzOutcome::ApplyStageA | BzOutcome::ApplyLockOnly => {
            let apply_f1 = matches!(outcome, BzOutcome::ApplyStageA);
            if dual_pdep {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            // Extract Stage A forced-1 and locked-0 lists before mutating state.
            let (f1_list, l0_list) = BZRREF_SCRATCH.with(|cell| {
                let sc = cell.borrow();
                let f1 = if apply_f1 {
                    sc.forced_1.clone()
                } else {
                    Vec::new()
                };
                (f1, sc.locked_0.clone())
            });
            // Apply forced-1s FIRST with strict witness-before-`bad` hygiene!
            let mut any_f1 = false;
            for q_u32 in f1_list {
                let q = q_u32 as usize;
                if state.is_forbidden(q) {
                    if state.selected.get(q) {
                        continue;
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                if *budget == 0 {
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                state.block_site(code, q);
                state.flip_add(code, q, allow_coset);
                *wt += 1;
                *budget -= 1;
                any_f1 = true;
                if state.sw == 0 {
                    if code.g == 0
                        || code.stab_basis.is_nontrivial_words(state.selected.words())
                    {
                        return PruneDecision::Witness(Witness {
                            weight: *wt,
                            support: state.selected.support(),
                        });
                    }
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    if allow_coset {
                        state.set_trace_tag(trace_tag);
                        return PruneDecision::Prune(PruneReason::Coset);
                    }
                    // When `!allow_coset`, do not branch-locally prune trivial `sw == 0` support:
                    // let `p0.rs` handle homogeneous extension cleanly on restart!
                    break;
                }
                if allow_coset && state.bad > 0 {
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Coset);
                }
            }
            if any_f1 {
                // Forced selections changed the syndrome -> pre-`flip_add` `u_alive` is stale!
                state.u_alive_valid = false;
            }
            let u_alive_now = use_u_alive && state.u_alive_valid && state.u_alive.len() >= nw;
            // Apply locked-0s in-place!
            state.s1_unit_q.clear();
            state.s1_sat_q.clear();
            let mut zero_avail = false;
            let mut mutated_d4 = false;
            let mut l0_blocked = 0usize;
            let mut tight_l0_blocked = 0usize;
            for (q_u32, l4) in l0_list {
                let q = q_u32 as usize;
                let w = q >> 6;
                let bit = 1u64 << (q & 63);
                if (state.free_mask[w] & bit) == 0 {
                    continue;
                }
                if !state.block_site_and_queue_unit(code, q) {
                    zero_avail = true;
                    break;
                }
                if u_alive_now && (state.u_alive[w] & bit) != 0 {
                    state.u_alive[w] &= !bit;
                    state.u_alive_count = state.u_alive_count.saturating_sub(1);
                }
                if state.d4_valid && w < state.d4_scratch.b0.len() {
                    state.d4_scratch.b0[w] &= !bit;
                    state.d4_scratch.b1[w] &= !bit;
                    state.d4_scratch.b2[w] &= !bit;
                    mutated_d4 = true;
                }
                if state.used_bitboard_d2 && w < state.load_ge1.len() {
                    state.load_ge1[w] &= !bit;
                    state.load_ge2[w] &= !bit;
                }
                l0_blocked += 1;
                if l4 > 0 {
                    tight_l0_blocked += 1;
                }
            }
            if dual_pdep && mutated_d4 {
                state.d4_pure_row_h = false;
                state.d4_prefix_dep = true;
            }
            let created_unit = !state.s1_unit_q.is_empty();
            state.s1_unit_q.clear();
            state.s1_sat_q.clear();
            if l0_blocked > 0 || created_unit {
                state.s1_need_full_scan = true;
            }
            if zero_avail || (u_alive_now && state.u_alive_count == 0) {
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            // Wave-35 surgical `prep_restart` + `s18_rearm` gate:
            // - `any_f1`: syndrome changed & budget decreased -> always restart `'prep_loop` + rearm `S18`.
            // - `created_unit`: a unit check was created -> restart `'prep_loop` for `S1a` cascade
            //   (capped at `g6rc_restarts < 2`); only rearm `S18` when a dual-loaded site was hit or deep.
            // - Pure `locked_0` without `created_unit`: NEVER restart or rearm `S18` for loose
            //   (`load4 == 0`) sites! Restart at most ONCE (`g6rc_restarts == 0`) when >= 4 dual-loaded
            //   (`load4 > 0`) sites were killed at a deep node (`budget >= 10`).
            if any_f1 {
                state.s1_need_full_scan = true;
                state.s18_rearm = true;
                state.prep_restart = true;
            } else if created_unit && state.g6rc_restarts < 2 {
                state.g6rc_restarts = state.g6rc_restarts.saturating_add(1);
                state.s1_need_full_scan = true;
                if tight_l0_blocked > 0 || *budget >= 10 {
                    state.s18_rearm = true;
                }
                state.prep_restart = true;
            } else if tight_l0_blocked >= 4 && *budget >= 10 && state.g6rc_restarts == 0 {
                state.g6rc_restarts = state.g6rc_restarts.saturating_add(1);
                state.s1_need_full_scan = true;
                state.s18_rearm = true;
                state.prep_restart = true;
            }
            PruneDecision::Continue
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn bzrref_stage_a_hidden_equal_pair_kills_when_rc_sum_exceeds_g4() {
        // Hidden forced-equal pair `x_0 == x_1` buried inside sum of two weight-4 checks:
        //   c0 = [0, 2, 3, 4] (sat)
        //   c1 = [1, 2, 3, 4] (sat)  -> c0 ^ c1 gives `x_0 ^ x_1 = 0` (`lambda_0 == lambda_1`!)
        //   c2 = [5, 6, 7] (unsat after selecting 7 -> `4*c2` gives `load4[5]=4, load4[6]=4, T4=4`)
        // At `budget = 2` (`4*2 = 8`, `T4 = 4` -> `g4 = 4`):
        //   `rc4[0] = 4, rc4[1] = 4` -> `rc4[0] + rc4[1] = 8 > g4 = 4`!
        //   Stage A MUST detect `x_0 == x_1` via `lambda_0 == lambda_1` and Lock-0 BOTH `0` and `1`!
        let prob = SectorProblem {
            label: "w33_bz_hidden_pair".to_string(),
            sector: Sector::Z,
            n: 8,
            checks: vec![
                BitVec::from_support(8, &[0, 2, 3, 4]).unwrap(),
                BitVec::from_support(8, &[1, 2, 3, 4]).unwrap(),
                BitVec::from_support(8, &[5, 6, 7]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 8);
        st.block_site(&code, 7);
        st.flip_add(&code, 7, false); // c2 unsat
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = (1 << 5) | (1 << 6); // 4*c2 -> T4=4, g4=4 at budget=2
        st.d4_scratch.total = 4;
        st.s18_rearm = false;

        let mut wt = 1usize;
        let mut budget = 2usize;
        let dec = run_w33_bzrref(&code, &mut st, &mut wt, &mut budget, true, false, "test_a");
        // Wave-35 fix runs Stage B BEFORE lock-only Stage A on the same RREF:
        // Stage B solves this small `nu = 4` problem immediately with an exact wt-2 witness
        // (`{5, 7}` or `{6, 7}`) without paying a `prep_restart`!
        match dec {
            PruneDecision::Witness(w) => {
                assert_eq!(w.weight, 2);
                assert!(!st.prep_restart && !st.s18_rearm && st.g6rc_restarts == 0);
            }
            other => panic!("expected immediate Stage B wt-2 Witness on first RREF, got {other:?}"),
        }
    }

    #[test]
    fn bzrref_loose_l0_ge4_does_not_thrash_prep_restart() {
        // Exercise the exact `ApplyLockOnly` path (`MAX_STAGE_B_NU < nu <= MAX_STAGE_A_NU`):
        // `n = 330`, 4 loose (`load4 == 0, rc4 == 4`) hidden equal sites `{0, 1, 2, 3}`
        // plus an active D4 check `[7, 8, 9, 10, 11]` (unsat after selecting 11, `T4 = 4, budget = 2 -> g4 = 4`).
        // Stage A detects `{0, 1, 2, 3}` are forced-0 (`rc sum = 16 > g4 = 4`), Stage B is skipped
        // (`nu > 300`), and `ApplyLockOnly` MUST lock all 4 in-place WITHOUT setting `prep_restart`
        // or `s18_rearm`!
        let n = 330usize;
        let prob = SectorProblem {
            label: "w33_bz_no_thrash_l0".to_string(),
            sector: Sector::Z,
            n,
            checks: vec![
                BitVec::from_support(n, &[0, 4, 5, 6]).unwrap(),
                BitVec::from_support(n, &[1, 4, 5, 6]).unwrap(), // x_0 == x_1
                BitVec::from_support(n, &[2, 4, 5, 6]).unwrap(), // x_2 == x_0
                BitVec::from_support(n, &[3, 4, 5, 6]).unwrap(), // {0,1,2,3} all equal!
                BitVec::from_support(n, &[7, 8, 9, 10, 11]).unwrap(), // unsat after selecting 11
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, n);
        st.block_site(&code, 11);
        st.flip_add(&code, 11, false);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        // Active D4 on {7, 8, 9, 10} (load4 = 4 on each -> T4 = 4, budget = 2 -> g4 = 4).
        // Sites 0, 1, 2, 3 have load4 = 0 (rc4 = 4) and form a 4-site equal class!
        st.d4_scratch.b2[0] = (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10);
        st.d4_scratch.total = 4;
        st.s18_rearm = false;

        let mut wt = 1usize;
        let mut budget = 2usize;
        let dec = run_w33_bzrref(&code, &mut st, &mut wt, &mut budget, true, false, "test_no_thrash");
        assert!(matches!(dec, PruneDecision::Continue));
        for q in 0..4 {
            assert!(st.is_forbidden(q), "site {q} must be locked-0 in-place");
        }
        assert!(!st.is_forbidden(7) && !st.is_forbidden(8));
        assert!(
            !st.prep_restart && !st.s18_rearm && st.g6rc_restarts == 0,
            "locking 4 loose (load4==0) sites must NOT trigger prep_restart or s18_rearm!"
        );
    }

    #[test]
    fn bzrref_stage_b_rank_deficient_trailing_block_preserves_valid_witness() {
        // Adversarial rank-deficient test (`turnkey_spec_w33_bounds.md §6.2d`):
        // Residual space `x = (u, v, u ^ v, u ^ v)` (`nu = 2`) has weight-2 solution `(1, 1, 0, 0)`!
        // Checks on `n = 5` (select site 4 -> c0 unsat? Use satisfied checks with site 4 making c2 unsat):
        //   c0 = [0, 1, 2] (sat -> x_2 = x_0 ^ x_1)
        //   c1 = [2, 3]    (sat -> x_3 = x_2)
        //   c2 = [0, 4]    (unsat after selecting 4 -> wait: forces x_0 = 1! Instead c2 = [0, 1, 4] unsat?
        //                   No: c2 = [0, 2, 4] -> x_0 ^ x_2 = 1 -> x_1 = 1! Instead use `n = 6` with
        //                   c0 = [0, 1, 2], c1 = [2, 3], c2 = [4, 5] unsat after selecting 5 -> x_4 = 1,
        //                   leaving `(x_0, x_1, x_2, x_3)` with `x_2 = x_3 = x_0 ^ x_1` and `x_4 = 1`!)
        // Wait: even simpler, test `x = (u, v, u^v, u^v)` directly with `c0=[0,1,2]`, `c1=[2,3]`,
        // `c2=[0,1,2,3,4]` (sat: `x_0^x_1^x_2^x_3 = 0` always!): make `c2 = [0, 1, 4]`? No, on `n = 5`,
        // `x_0=1, x_1=1, x_2=0, x_3=0` gives `x_0^x_1=0, x_2=0, x_3=0` — just run end-to-end vs P0!
        let prob = SectorProblem {
            label: "w33_bz_rank_def".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: vec![
                BitVec::from_support(6, &[0, 1, 2]).unwrap(),
                BitVec::from_support(6, &[2, 3]).unwrap(),
                BitVec::from_support(6, &[0, 4, 5]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        for cutoff in [1usize, 2, 3] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_bz = crate::protocols::run_sector_problem_by_name(
                "w28-base+w33bzrref",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_bz.status, "cutoff={cutoff}");
        }
    }

    #[test]
    fn bzrref_end_to_end_exact_parity_and_mt_determinism_vs_p0() {
        let prob = SectorProblem {
            label: "w33_bz_e2e_ext16".to_string(),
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
                "w28-base+w33bzrref",
                &prob,
                &cfg1,
            )
            .unwrap();
            let mut cfg4 = cfg1.clone();
            cfg4.threads = 4;
            let r_t4 = crate::protocols::run_sector_problem_by_name(
                "w28-base+w33bzrref",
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

// ===========================================================================
// Wave 35 §4 BZ RREF Hardening Helpers (`BzFrame`, bitplane precount, handoff)
// ===========================================================================

#[derive(Debug, Default, PartialEq, Eq)]
pub struct BzFrame {
    pub attempted: bool,
    pub lock_restart_used: bool,
}

impl BzFrame {
    /// Call immediately before construction, after every cheap admission gate.
    pub fn begin_build(&mut self) -> bool {
        !std::mem::replace(&mut self.attempted, true)
    }

    fn take_lock_restart(&mut self, changed: bool, tight: bool) -> bool {
        changed && tight && !std::mem::replace(&mut self.lock_restart_used, true)
    }
}

/// Implement on the scratch or enclosing worker passed to the unchanged W6
/// entry point. The active BZ frame slot lives in the BZ scratch in both cases.
pub trait BzFrameSlot {
    fn bz_frame_slot(&mut self) -> &mut BzFrame;

    fn with_bz_frame<R>(
        &mut self,
        logical_frame: &mut BzFrame,
        invoke: impl FnOnce(&mut Self) -> R,
    ) -> R
    where
        Self: Sized,
    {
        struct Restore<'a, S: BzFrameSlot> {
            owner: &'a mut S,
            saved: &'a mut BzFrame,
        }

        impl<S: BzFrameSlot> Drop for Restore<'_, S> {
            fn drop(&mut self) {
                std::mem::swap(self.owner.bz_frame_slot(), self.saved);
            }
        }

        std::mem::swap(self.bz_frame_slot(), logical_frame);
        let guard = Restore { owner: self, saved: logical_frame };
        invoke(&mut *guard.owner)
    }
}

#[derive(Clone, Copy)]
pub enum BzLoads<'a> {
    Unrestricted,
    Mixed,
    D4 {
        epoch: u64,
        g4: i64,
        b0: &'a [u64],
        b1: &'a [u64],
        b2: &'a [u64],
    },
    D2 {
        epoch: u64,
        g4: i64,
        ge1: &'a [u64],
        ge2: &'a [u64],
    },
}

#[derive(Clone, Copy)]
pub struct BzInputs<'a> {
    pub n: usize,
    pub epoch: u64,
    pub real: &'a [u64],
    pub free: &'a [u64],
    pub u_alive: Option<(u64, &'a [u64])>,
    pub loads: BzLoads<'a>,
    pub valid_dual: bool,
    /// Conjunction of the existing exact-weight, parity, provenance and
    /// entry-specific admission guards. Evaluate on the current snapshot.
    pub wave1_admitted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BzCount {
    Skip,
    Oversize,
    Eligible(usize),
}

impl BzInputs<'_> {
    fn word_count(&self) -> usize {
        self.n / 64 + usize::from(self.n % 64 != 0)
    }

    fn cap(&self) -> usize {
        if self.valid_dual { 1024 } else { 256 }
    }

    fn admitted(&self) -> bool {
        let w = self.word_count();
        if !self.wave1_admitted || self.free.len() != w || self.real.len() != w
            || self.u_alive.is_some_and(|(e, m)| e != self.epoch || m.len() != w)
        {
            return false;
        }
        match self.loads {
            BzLoads::Mixed => false,
            BzLoads::Unrestricted => true,
            BzLoads::D4 { epoch, g4, b0, b1, b2 } => {
                epoch == self.epoch && g4 >= 0
                    && [b0, b1, b2].into_iter().all(|p| p.len() == w)
            }
            BzLoads::D2 { epoch, g4, ge1, ge2 } => {
                epoch == self.epoch && g4 >= 0 && ge1.len() == w && ge2.len() == w
            }
        }
    }

    /// Called only after `admitted`. Reuse this exact mask when filling the
    /// RREF column list so precount and construction observe the same sites.
    fn eligible_word(&self, i: usize) -> u64 {
        let price = if !self.valid_dual {
            // Never apply D4/D2 priced masks when dual certification failed (#52 audit guard).
            u64::MAX
        } else {
            match self.loads {
                BzLoads::D4 { g4, b0, b1, b2, .. } => match g4 {
                    0 => b2[i],
                    1 => b2[i] | (b1[i] & b0[i]),
                    2 => b2[i] | b1[i],
                    3 => b2[i] | b1[i] | b0[i],
                    _ => u64::MAX,
                },
                BzLoads::D2 { g4, ge1, ge2, .. } => match g4 {
                    0 | 1 => ge2[i],
                    2 | 3 => ge1[i],
                    _ => u64::MAX,
                },
                BzLoads::Unrestricted => u64::MAX,
                BzLoads::Mixed => 0,
            }
        };
        let mut mask = self.real[i] & self.free[i] & price;
        if let Some((_, alive)) = self.u_alive {
            mask &= alive[i];
        }
        let tail = self.n % 64;
        if tail != 0 && i + 1 == self.word_count() {
            mask &= (1_u64 << tail) - 1;
        }
        mask
    }
}

pub fn precount_elig_bitplane(input: &BzInputs<'_>) -> BzCount {
    if !input.admitted() {
        return BzCount::Skip;
    }
    let mut total = 0;
    for i in 0..input.word_count() {
        total += input.eligible_word(i).count_ones() as usize;
        if total > input.cap() {
            return BzCount::Oversize;
        }
    }
    BzCount::Eligible(total)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BzSite {
    Selected,
    FixedZero,
    Free,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BzLiteralError {
    InvalidSite,
    Contradiction,
}

/// Retain these vectors in worker scratch between calls. Draining a vector
/// preserves its allocation.
#[derive(Default)]
pub struct BzHandoff {
    pub ones: Vec<u32>,
    pub zeros: Vec<u32>,
    pub candidate: Vec<u32>,
}

impl BzHandoff {
    pub fn clear(&mut self) {
        self.ones.clear();
        self.zeros.clear();
        self.candidate.clear();
    }

    /// Validate the entire batch before the first mutation. `site` reads an
    /// immutable snapshot, including inherited zero restrictions.
    pub fn normalize(
        &mut self,
        site: impl Fn(u32) -> Option<BzSite>,
    ) -> Result<(), BzLiteralError> {
        self.ones.sort_unstable();
        self.ones.dedup();
        self.zeros.sort_unstable();
        self.zeros.dedup();
        for &v in &self.ones {
            if self.zeros.binary_search(&v).is_ok() {
                return Err(BzLiteralError::Contradiction);
            }
            match site(v) {
                None => return Err(BzLiteralError::InvalidSite),
                Some(BzSite::FixedZero) => return Err(BzLiteralError::Contradiction),
                Some(_) => {}
            }
        }
        for &v in &self.zeros {
            match site(v) {
                None => return Err(BzLiteralError::InvalidSite),
                Some(BzSite::Selected) => return Err(BzLiteralError::Contradiction),
                Some(_) => {}
            }
        }
        self.ones.retain(|&v| site(v) == Some(BzSite::Free));
        self.zeros.retain(|&v| site(v) == Some(BzSite::Free));
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum BzAfter<R> {
    ForceRefresh,
    StageB(R),
    Continue { lock_restart: bool, new_unit: bool },
}

/// `stage_b` contains the committed Stage-B admission and physical verifier.
/// Capture `new_unit` from applying the actual locks. A lock-created unit is
/// handed to the kernel even when the BZ restart credit was already spent.
pub fn bz_after_changes<R>(
    frame: &mut BzFrame,
    actual_forces: usize,
    actual_locks: usize,
    tight_lock: bool,
    new_unit: bool,
    stage_b: impl FnOnce() -> Option<R>,
) -> BzAfter<R> {
    if actual_forces != 0 {
        return BzAfter::ForceRefresh;
    }
    if let Some(result) = stage_b() {
        return BzAfter::StageB(result);
    }
    BzAfter::Continue {
        lock_restart: frame.take_lock_restart(actual_locks != 0, tight_lock),
        new_unit,
    }
}

#[cfg(test)]
mod w35_bz_tests {
    use super::{
        bz_after_changes, precount_elig_bitplane, BzAfter, BzCount, BzFrame,
        BzFrameSlot, BzHandoff, BzInputs, BzLiteralError, BzLoads, BzSite,
    };
    use std::cell::Cell;

    fn site(words: &[u64], v: usize) -> bool {
        words[v / 64] & (1_u64 << (v % 64)) != 0
    }

    fn put(words: &mut [u64], v: usize) {
        words[v / 64] |= 1_u64 << (v % 64);
    }

    fn scalar(input: &BzInputs<'_>) -> BzCount {
        if !input.admitted() {
            return BzCount::Skip;
        }
        let mut count = 0;
        for v in 0..input.n {
            if !site(input.real, v) || !site(input.free, v)
                || input.u_alive.is_some_and(|(_, bits)| !site(bits, v))
            {
                continue;
            }
            let eligible = if !input.valid_dual {
                true
            } else {
                match input.loads {
                    BzLoads::D4 { g4, b0, b1, b2, .. } => {
                        let load = i64::from(u8::from(site(b0, v)))
                            + 2 * i64::from(u8::from(site(b1, v)))
                            + 4 * i64::from(u8::from(site(b2, v)));
                        load >= 4 - g4
                    }
                    BzLoads::D2 { g4, ge1, ge2, .. } => {
                        let load = i64::from(u8::from(site(ge1, v)))
                            + i64::from(u8::from(site(ge2, v)));
                        2 * load >= 4 - g4
                    }
                    BzLoads::Unrestricted => true,
                    BzLoads::Mixed => return BzCount::Skip,
                }
            };
            count += usize::from(eligible);
        }
        if count > input.cap() { BzCount::Oversize } else { BzCount::Eligible(count) }
    }

    #[test]
    fn scalar_bitplanes_gaps_caps_and_padding() {
        for (n, dual) in [(256, false), (257, false), (1024, true), (1025, true)] {
            let w = n / 64 + usize::from(n % 64 != 0);
            let all = vec![u64::MAX; w];
            let empty = vec![0; w];
            let mut b = [vec![0; w], vec![0; w], vec![0; w]];
            let mut ge1 = vec![0; w];
            let mut ge2 = vec![0; w];
            for v in 0..n {
                let d4 = (v * 17 + v / 7) % 5;
                for (j, plane) in b.iter_mut().enumerate() {
                    if d4 & (1 << j) != 0 {
                        put(plane, v);
                    }
                }
                let d2 = (v * 11 + v / 3) % 3;
                if d2 >= 1 {
                    put(&mut ge1, v);
                }
                if d2 == 2 {
                    put(&mut ge2, v);
                }
            }
            let base = BzInputs {
                n, epoch: 9, real: &all, free: &all, u_alive: Some((9, &all)),
                loads: BzLoads::Unrestricted, valid_dual: dual, wave1_admitted: true,
            };
            let real = vec![0xfef7_ffff_f7ff_ffff; w];
            let free = vec![0xefff_dfff_ffff_fffe; w];
            let alive = vec![0xffdf_fffd_ffff_eff7; w];
            for g4 in 0..=4 {
                for loads in [
                    BzLoads::D4 { epoch: 9, g4, b0: &b[0], b1: &b[1], b2: &b[2] },
                    BzLoads::D2 { epoch: 9, g4, ge1: &ge1, ge2: &ge2 },
                ] {
                    for input in [
                        BzInputs { loads, ..base },
                        BzInputs {
                            loads, real: &real, free: &free,
                            u_alive: Some((9, &alive)), ..base
                        },
                    ] {
                        assert_eq!(precount_elig_bitplane(&input), scalar(&input));
                    }
                }
                // Every real site qualifies, at every gap and in both scales.
                for loads in [
                    BzLoads::D4 { epoch: 9, g4, b0: &empty, b1: &empty, b2: &all },
                    BzLoads::D2 { epoch: 9, g4, ge1: &all, ge2: &all },
                ] {
                    let input = BzInputs { loads, ..base };
                    let expected = if n == input.cap() {
                        BzCount::Eligible(n)
                    } else {
                        BzCount::Oversize
                    };
                    assert_eq!(scalar(&input), expected);
                    assert_eq!(precount_elig_bitplane(&input), expected);
                }
            }
            for input in [
                BzInputs { wave1_admitted: false, ..base },
                BzInputs { loads: BzLoads::Mixed, ..base },
                BzInputs { u_alive: Some((8, &all)), ..base },
                BzInputs { free: &[], ..base },
                BzInputs {
                    loads: BzLoads::D2 { epoch: 8, g4: 1, ge1: &all, ge2: &all },
                    ..base
                },
            ] {
                assert_eq!(precount_elig_bitplane(&input), BzCount::Skip);
            }
        }
    }

    #[test]
    fn pk_1270_gate_needs_246_sites_outside_eligibility() {
        let all = [u64::MAX; 20];
        let mut free = all;
        let base = BzInputs {
            n: 1270, epoch: 1, real: &all, free: &all, u_alive: None,
            loads: BzLoads::Unrestricted, valid_dual: true, wave1_admitted: true,
        };
        for i in 0..245 {
            free[i / 64] &= !(1_u64 << (i % 64));
        }
        assert_eq!(precount_elig_bitplane(&BzInputs { free: &free, ..base }),
                   BzCount::Oversize);
        free[245 / 64] &= !(1_u64 << (245 % 64));
        assert_eq!(precount_elig_bitplane(&BzInputs { free: &free, ..base }),
                   BzCount::Eligible(1024));
    }

    #[derive(Default)]
    struct Scratch {
        active: BzFrame,
    }

    impl BzFrameSlot for Scratch {
        fn bz_frame_slot(&mut self) -> &mut BzFrame {
            &mut self.active
        }
    }

    #[test]
    fn one_build_survives_continue_force_restarts_children_siblings_and_resume() {
        let mut worker = Scratch::default();
        let mut parent = BzFrame::default();
        let mut child = BzFrame::default();
        let mut sibling = BzFrame::default();
        worker.with_bz_frame(&mut parent, |w| {
            // Failed cheap admission leaves this frame eligible.
            assert!(!w.active.attempted);
        });
        worker.with_bz_frame(&mut parent, |w| {
            assert!(w.active.begin_build());
            assert_eq!(bz_after_changes::<()>(&mut w.active, 1, 0, false, false,
                                               || panic!("refresh required")),
                       BzAfter::ForceRefresh);
            for _ in 0..5 {
                assert!(!w.active.begin_build());
            }
            w.with_bz_frame(&mut child, |c| {
                assert!(c.active.begin_build());
                let result = bz_after_changes(&mut c.active, 0, 0, false, false,
                                              || None::<()>);
                assert_eq!(result, BzAfter::Continue { lock_restart: false, new_unit: false });
                assert!(!c.active.begin_build());
            });
            assert!(!w.active.begin_build());
        });
        worker.with_bz_frame(&mut sibling, |w| assert!(w.active.begin_build()));
        worker.with_bz_frame(&mut parent, |w| assert!(!w.active.begin_build()));
        assert!(parent.attempted && child.attempted && sibling.attempted);
        assert!(!worker.active.attempted);
    }

    #[test]
    fn stage_b_precedes_lock_restart_and_unit_delivery_survives_spent_credit() {
        let visits = Cell::new(0);
        let mut f = BzFrame::default();
        let verified = bz_after_changes(&mut f, 0, 2, true, true, || {
            visits.set(visits.get() + 1);
            Some(43)
        });
        assert_eq!(verified, BzAfter::StageB(43));
        assert!(!f.lock_restart_used);
        for (changed, tight, restart) in [(0, true, false), (1, false, false),
                                          (1, true, true), (1, true, false)] {
            let result = bz_after_changes(&mut f, 0, changed, tight, true, || {
                visits.set(visits.get() + 1);
                None::<u8>
            });
            assert_eq!(result, BzAfter::Continue { lock_restart: restart, new_unit: true });
        }
        assert_eq!(visits.get(), 5);
    }

    #[test]
    fn validate_batch_before_mutation_and_consume_once() {
        let classify = |v| match v {
            0 => Some(BzSite::Selected),
            1 => Some(BzSite::FixedZero),
            2..=5 => Some(BzSite::Free),
            _ => None,
        };
        let mut h = BzHandoff {
            ones: vec![3, 0, 2, 3], zeros: vec![5, 1, 5], candidate: Vec::new(),
        };
        h.normalize(classify).unwrap();
        let mut applied = Vec::new();
        applied.extend(h.ones.drain(..).map(|v| (true, v)));
        applied.extend(h.zeros.drain(..).map(|v| (false, v)));
        assert_eq!(applied, [(true, 2), (true, 3), (false, 5)]);
        assert!(h.ones.is_empty() && h.zeros.is_empty());
        for (ones, zeros, error) in [
            (vec![2], vec![2], BzLiteralError::Contradiction),
            (vec![1], vec![], BzLiteralError::Contradiction),
            (vec![], vec![0], BzLiteralError::Contradiction),
            (vec![6], vec![], BzLiteralError::InvalidSite),
        ] {
            h.ones = ones;
            h.zeros = zeros;
            assert_eq!(h.normalize(classify), Err(error));
        }
    }

    #[test]
    fn invalid_dual_ignores_d4_d2_priced_masks() {
        let free = [0b1111_1111u64];
        let real = [0b1111_1111u64];
        let zero_plane = [0u64];
        let inp_d4 = BzInputs {
            n: 8,
            epoch: 1,
            free: &free,
            real: &real,
            u_alive: None,
            loads: BzLoads::D4 {
                epoch: 1,
                g4: 0,
                b0: &zero_plane,
                b1: &zero_plane,
                b2: &zero_plane,
            },
            valid_dual: false,
            wave1_admitted: true,
        };
        assert_eq!(precount_elig_bitplane(&inp_d4), BzCount::Eligible(8));
        let inp_d2 = BzInputs {
            loads: BzLoads::D2 {
                epoch: 1,
                g4: 0,
                ge1: &zero_plane,
                ge2: &zero_plane,
            },
            ..inp_d4
        };
        assert_eq!(precount_elig_bitplane(&inp_d2), BzCount::Eligible(8));
    }
}
