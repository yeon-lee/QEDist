//! Wave 3E Unified Dual & Leaf Collapse Engine:
//! `S11` (Multi-Pass Even-Repaired Dual) + `S10` (Complementary-Slackness Collapse) +
//! `S9` (Tight-Packing Block Collapse) + `S4a` (Top-b Dual & Global Fixing) +
//! `S5a` (1-Pass `s5_check_mask` Scatter + Direct-Indexed Echelon Leaf Solver).
//!
//! Strictly implements `docs/proposals/search_protocols.md §7.2, §8.1, §16.1–§16.3, §18`,
//! `#61` §3.1, `#63` #2–#3, and `verify/soundness_audit.md` (`Cond S4a-1..3`, `Cond S5a-1..3`,
//! `Cond S9-1..3`, `Cond S10-1`).

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason, SearchProtocol};
use crate::state::{SearchState, Witness};
use super::w25_lift4::{stage_call, stage_tiers, Prefix};

const MAX_NULLSPACE_ENUM_DUAL: usize = 1024;
const MAX_NULLSPACE_ENUM_FALLBACK: usize = 256;

/// Compute exact binomial sum `sum_{j=0..=min(nu, b)} C(nu, j)`, capped at `limit + 1`.
#[inline(always)]
fn bounded_comb_sum(nu: usize, b: usize, limit: usize) -> usize {
    let k_max = nu.min(b);
    let mut sum = 1usize;
    let mut cur = 1usize;
    for j in 1..=k_max {
        cur = cur.saturating_mul(nu + 1 - j) / j;
        sum = sum.saturating_add(cur);
        if sum > limit {
            return limit + 1;
        }
    }
    sum
}

/// Bit-parallel intersection count & last site of `row & u_alive`.
#[inline(always)]
fn row_intersect_u_alive(code: &CsrCode, state: &SearchState, row: usize) -> (usize, usize) {
    let u_alive = &state.u_alive;
    let mut cnt = 0usize;
    let mut last_site = 0usize;
    if code.dense_w > 0 {
        let base = row * code.dense_w;
        for w in 0..code.n_words {
            let bits =
                unsafe { *code.dense_row_bits.get_unchecked(base + w) & *u_alive.get_unchecked(w) };
            if bits != 0 {
                let c = bits.count_ones() as usize;
                cnt += c;
                if cnt > 1 {
                    return (cnt, 0);
                }
                last_site = (w << 6) + (bits.trailing_zeros() as usize);
            }
        }
    } else if code.single_word_checks {
        let mut av = state.avail_word(code, row);
        if code.has_u16_hr {
            let hr = code.hr_u16(row);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let q = unsafe { *hr.get_unchecked(idx) } as usize;
                if ((unsafe { *u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0 {
                    cnt += 1;
                    if cnt > 1 {
                        return (cnt, 0);
                    }
                    last_site = q;
                }
            }
        } else {
            let hr = code.hr(row);
            while av != 0 {
                let idx = av.trailing_zeros() as usize;
                av &= av - 1;
                let q = unsafe { *hr.get_unchecked(idx) } as usize;
                if ((unsafe { *u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1) != 0 {
                    cnt += 1;
                    if cnt > 1 {
                        return (cnt, 0);
                    }
                    last_site = q;
                }
            }
        }
    } else {
        let range = code.row_chunk_range(row);
        for ci in range {
            let w = unsafe { *code.row_chunk_word.get_unchecked(ci) as usize };
            let m = unsafe { *code.row_chunk_mask.get_unchecked(ci) };
            let bits = m & unsafe { *u_alive.get_unchecked(w) };
            if bits != 0 {
                let c = bits.count_ones() as usize;
                cnt += c;
                if cnt > 1 {
                    return (cnt, 0);
                }
                last_site = (w << 6) + (bits.trailing_zeros() as usize);
            }
        }
    }
    (cnt, last_site)
}

/// Test whether a candidate leaf solution `x` (over `alive_sites[0..k]`) yields a nontrivial logical.
#[inline(always)]
fn check_leaf_candidate(
    code: &CsrCode,
    state: &mut SearchState,
    alive_sites: &[u32],
    x: u64,
) -> Option<Witness> {
    let nw = code.n_words;
    let scratch = &mut state.s5_scratch_words[..nw];
    scratch.copy_from_slice(state.selected.words());
    let mut bits = x;
    while bits != 0 {
        let j = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let q = alive_sites[j] as usize;
        scratch[q >> 6] ^= 1u64 << (q & 63);
    }
    if code.stab_basis.is_nontrivial_words(scratch) {
        let mut sup = Vec::new();
        for (wi, &w) in scratch.iter().enumerate() {
            let mut bw = w;
            let base = wi << 6;
            while bw != 0 {
                sup.push(base + (bw.trailing_zeros() as usize));
                bw &= bw - 1;
            }
        }
        return Some(Witness {
            weight: sup.len(),
            support: sup,
        });
    }
    None
}

/// Recursive combination enumerator for `|T| <= k_max` over `z[0..nu]` when `nu > gray_max`.
/// Strictly obeys `Cond S5a-4` (NEVER prunes recursion early on intermediate weight!) and
/// `Cond W5-HW-3` / `Cond W5.5-3` (1-cycle `dual_col_u64` / `dual_col_words` filter + `stab_basis`!).
macro_rules! combo_kernel {
    ($tier:literal, $($tf:tt)*) => {
        $($tf)*
        #[allow(clippy::too_many_arguments, unused_unsafe)]
        pub(super) unsafe fn enum_combos(
            code: &CsrCode,
            state: &mut SearchState,
            alive_sites: &[u32],
            z: &[u64],
            z_sig: &[u64],
            dual_kw: usize,
            start: usize,
            rem_picks: usize,
            cur_x: u64,
            cur_sig: [u64; 8],
            budget: usize,
            exact_wt: bool,
        ) -> Option<Witness> {
            let w_x = cur_x.count_ones() as usize;
            let wt_ok = if exact_wt { w_x == budget } else { w_x <= budget };
            if wt_ok {
                let sig_ok = if dual_kw == 0 {
                    true
                } else if dual_kw == 1 {
                    cur_sig[0] != 0
                } else {
                    let mut any = 0u64;
                    for j in 0..dual_kw {
                        any |= cur_sig[j];
                    }
                    any != 0
                };
                if sig_ok {
                    if let Some(w) = check_leaf_candidate(code, state, alive_sites, cur_x) {
                        return Some(w);
                    }
                }
            }
            if rem_picks == 0 {
                return None;
            }
            for i in start..z.len() {
                let mut next_sig = cur_sig;
                if dual_kw == 1 {
                    next_sig[0] ^= z_sig[i];
                } else if dual_kw > 1 {
                    for j in 0..dual_kw {
                        next_sig[j] ^= z_sig[i * dual_kw + j];
                    }
                }
                if let Some(w) = unsafe {
                    enum_combos(
                        code,
                        state,
                        alive_sites,
                        z,
                        z_sig,
                        dual_kw,
                        i + 1,
                        rem_picks - 1,
                        cur_x ^ z[i],
                        next_sig,
                        budget,
                        exact_wt,
                    )
                } {
                    return Some(w);
                }
            }
            None
        }
    };
}

/// Unified `#61` §3.1 1-Pass `s5_check_mask` Scatter + Step B (`deg-1` sat kill) +
/// Direct-Indexed Echelon `S5a-DualCol` Leaf Solver (`1 <= alive_sites.len() <= 64`, 0 heap allocs!).
///
/// Strictly obeys `Cond S5a-1` (`k == 64` mask), `Cond S5a-2` (full back-elim to true RREF),
/// `Cond S5a-3` (scans `&state.ids[..state.unsat_count]` for untouched `mask == 0` dead odd checks,
/// unconditional dirty-clear), `Cond S5a-4` (`exact_wt`), and `Cond W5-HW-3` (`dual_col_u64` + `stab_basis`).
macro_rules! scatter_kernel {
    ($tier:literal, $($tf:tt)*) => {
        $($tf)*
        #[cold]
        #[inline(never)]
        #[allow(unused_unsafe)]
        pub(super) unsafe fn run_unified_scatter_s5a<const ENABLE_S5A: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    alive_sites: &[u32],
    wt: &mut usize,
    budget: &mut usize,
    use_coset: bool,
    exact_wt: bool,
) -> PruneDecision {
    let _ = (wt, use_coset);
    let k = alive_sites.len();
    debug_assert!((1..=64).contains(&k));

    state.s5_touched.clear();

    // 1. Scatter all `k <= 64` alive sites into `state.s5_check_mask[c] |= 1u64 << j`.
    for (j, &q_u32) in alive_sites.iter().enumerate() {
        let bit = 1u64 << j;
        if code.single_word_checks {
            for &packed in code.vc_packed(q_u32 as usize) {
                let c = (packed >> 6) as usize;
                let prev = unsafe { *state.s5_check_mask.get_unchecked(c) };
                if prev == 0 {
                    state.s5_touched.push(c as u32);
                }
                unsafe {
                    *state.s5_check_mask.get_unchecked_mut(c) = prev | bit;
                }
            }
        } else {
            for &c_u32 in code.vc(q_u32 as usize) {
                let c = c_u32 as usize;
                let prev = unsafe { *state.s5_check_mask.get_unchecked(c) };
                if prev == 0 {
                    state.s5_touched.push(c_u32);
                }
                unsafe {
                    *state.s5_check_mask.get_unchecked_mut(c) = prev | bit;
                }
            }
        }
    }

    // Labeled block (zero closure frame, stays 100% inside `#[target_feature]`!) so
    // `state.s5_check_mask` is ALWAYS dirty-cleared right after `'s5a`!
    let decision: PruneDecision = 's5a: {
        // Cond S5a-3 + Wave 5 Pillar 1: scan L1-resident `&state.ids[..state.unsat_count]`!
        let unsat_cnt = state.unsat_count;
        for idx in 0..unsat_cnt {
            let row = unsafe { *state.ids.get_unchecked(idx) } as usize;
            if unsafe { *state.s5_check_mask.get_unchecked(row) } == 0 {
                break 's5a PruneDecision::Prune(PruneReason::Custom);
            }
        }

        // Fast Step B pass: any satisfied check with `(m & (m - 1)) == 0` kills that bit in 1 cycle!
        let mut dead_bits = 0u64;
        for &c_u32 in &state.s5_touched {
            let c = c_u32 as usize;
            if !state.unsatisfied(c) {
                let m = unsafe { *state.s5_check_mask.get_unchecked(c) };
                if (m & (m - 1)) == 0 {
                    dead_bits |= m;
                }
            }
        }
        if dead_bits != 0 {
            let mut db = dead_bits;
            while db != 0 {
                let j = db.trailing_zeros() as usize;
                db &= db - 1;
                let q = alive_sites[j] as usize;
                let w = q >> 6;
                let bit = 1u64 << (q & 63);
                if (unsafe { *state.u_alive.get_unchecked(w) } & bit) != 0 {
                    unsafe {
                        *state.u_alive.get_unchecked_mut(w) &= !bit;
                    }
                    state.u_alive_count = state.u_alive_count.saturating_sub(1);
                }
            }
            if state.u_alive_count == 0 {
                break 's5a PruneDecision::Prune(PruneReason::Custom);
            }
        }

        if !ENABLE_S5A {
            // Check if dead_bits killed any odd check.
            if dead_bits != 0 {
                for &c_u32 in &state.s5_touched {
                    let c = c_u32 as usize;
                    if state.unsatisfied(c) {
                        let m = unsafe { *state.s5_check_mask.get_unchecked(c) } & !dead_bits;
                        if m == 0 {
                            break 's5a PruneDecision::Prune(PruneReason::Custom);
                        }
                    }
                }
            }
            break 's5a PruneDecision::Continue;
        }

        // Direct-indexed upper-triangular echelon `basis[lsb]` (O(1) lookup, no eager back-elim!).
        let mut basis = [0u64; 64];
        let mut basis_rhs = [0u8; 64];
        let mut rank = 0usize;

        for &c_u32 in &state.s5_touched {
            let c = c_u32 as usize;
            let mut m = unsafe { *state.s5_check_mask.get_unchecked(c) } & !dead_bits;
            let mut rhs = u8::from(state.unsatisfied(c));
            while m != 0 {
                let lsb = m.trailing_zeros() as usize;
                let piv = basis[lsb];
                if piv != 0 {
                    m ^= piv;
                    rhs ^= basis_rhs[lsb];
                } else {
                    basis[lsb] = m;
                    basis_rhs[lsb] = rhs;
                    rank += 1;
                    break;
                }
            }
            if m == 0 && rhs != 0 {
                break 's5a PruneDecision::Prune(PruneReason::Custom);
            }
        }

        // Account for `dead_bits` as explicit singleton equations `x_j = 0` so `k` & `rank` match!
        let mut db = dead_bits;
        while db != 0 {
            let j = db.trailing_zeros() as usize;
            db &= db - 1;
            let mut m = 1u64 << j;
            let mut rhs = 0u8;
            while m != 0 {
                let lsb = m.trailing_zeros() as usize;
                let piv = basis[lsb];
                if piv != 0 {
                    m ^= piv;
                    rhs ^= basis_rhs[lsb];
                } else {
                    basis[lsb] = m;
                    basis_rhs[lsb] = rhs;
                    rank += 1;
                    break;
                }
            }
            if m == 0 && rhs != 0 {
                break 's5a PruneDecision::Prune(PruneReason::Custom);
            }
        }

        // Cond S5a-1: exact local parity check directly on upper-triangular `basis[lsb]`!
        let mut ones = if k == 64 {
            u64::MAX
        } else {
            (1u64 << k) - 1
        };
        let mut par = 0u8;
        while ones != 0 {
            let lsb = ones.trailing_zeros() as usize;
            let piv = basis[lsb];
            if piv != 0 {
                ones ^= piv;
                par ^= basis_rhs[lsb];
            } else {
                break;
            }
        }
        if ones == 0 && ((*budget & 1) != (par as usize)) {
            if *budget <= 1 {
                break 's5a PruneDecision::Prune(PruneReason::Even);
            }
            *budget -= 1;
        }

        // Wave 5.5 (`#138` Bug A, Cond W5.5-3): adaptive `max_enum` (`1024` with `dual_col*` up to
        // `k <= 512`, `256` fallback when `k > 512` — NEVER 4096 full `stab_basis` reductions!).
        let dual_kw = if !code.dual_col_u64.is_empty() {
            1
        } else if !code.dual_col_words.is_empty() && code.dual_k_words <= 8 {
            code.dual_k_words
        } else {
            0
        };
        let max_enum = if dual_kw > 0 {
            MAX_NULLSPACE_ENUM_DUAL
        } else {
            MAX_NULLSPACE_ENUM_FALLBACK
        };
        let gray_max_nu = if dual_kw > 0 { 10 } else { 8 };

        let nu = k - rank;
        let total_cands = bounded_comb_sum(nu, *budget, max_enum);
        if total_cands > max_enum {
            break 's5a PruneDecision::Continue;
        }

        // Cond S5a-2: back-eliminate `basis` into true RREF ONCE before nullspace enumeration!
        for col in (0..k).rev() {
            let piv = basis[col];
            if piv == 0 {
                continue;
            }
            let prhs = basis_rhs[col];
            for lower in 0..col {
                if ((basis[lower] >> col) & 1) != 0 {
                    basis[lower] ^= piv;
                    basis_rhs[lower] ^= prhs;
                }
            }
        }

        // Build particular solution `x0` and nullspace basis `z[0..nu]` from true RREF `basis`.
        let mut x0 = 0u64;
        for col in 0..k {
            if basis[col] != 0 && basis_rhs[col] != 0 {
                x0 |= 1u64 << col;
            }
        }
        let mut z = Prefix::<u64, 64>::new();
        for col in 0..k {
            if basis[col] == 0 {
                let mut vec = 1u64 << col;
                for pcol in 0..k {
                    if basis[pcol] != 0 && ((basis[pcol] >> col) & 1) != 0 {
                        vec |= 1u64 << pcol;
                    }
                }
                z.push(vec);
            }
        }

        // Wave 5.5 (`S5a-DualCol` up to `k <= 512`, Cond W5-HW-3, Cond W5.5-3, Cond S5a-4):
        let mut x0_sig = [0u64; 8];
        let mut z_sig = Prefix::<u64, 512>::new();
        debug_assert_eq!(z.len(), nu);

        if dual_kw == 1 {
            let cols: &[u64] = if code.dual_col_u64.is_empty() {
                &code.dual_col_words
            } else {
                &code.dual_col_u64
            };

            let mut s0 = 0;
            for &q in &state.selected_list {
                s0 ^= cols[q as usize];
            }
            let mut bits = x0;
            while bits != 0 {
                let j = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                s0 ^= cols[alive_sites[j] as usize];
            }
            x0_sig[0] = s0;

            for &zi in z.iter() {
                let mut si = 0;
                let mut bits = zi;
                while bits != 0 {
                    let j = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    si ^= cols[alive_sites[j] as usize];
                }
                z_sig.push(si);
            }
        } else if dual_kw > 1 {
            for &q in &state.selected_list {
                let base = q as usize * dual_kw;
                for j in 0..dual_kw {
                    x0_sig[j] ^= code.dual_col_words[base + j];
                }
            }
            let mut bits = x0;
            while bits != 0 {
                let j = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let base = alive_sites[j] as usize * dual_kw;
                for w in 0..dual_kw {
                    x0_sig[w] ^= code.dual_col_words[base + w];
                }
            }

            for &zi in z.iter() {
                let mut sig = [0u64; 8];
                let mut bits = zi;
                while bits != 0 {
                    let j = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let base = alive_sites[j] as usize * dual_kw;
                    for w in 0..dual_kw {
                        sig[w] ^= code.dual_col_words[base + w];
                    }
                }
                for &word in &sig[..dual_kw] {
                    z_sig.push(word);
                }
            }
        }
        debug_assert_eq!(z_sig.len(), nu * dual_kw);

        if nu <= gray_max_nu && nu <= *budget {
            let mut cur_x = x0;
            let mut cur_sig = x0_sig;
            let limit = 1usize << nu;
            let b_target = *budget;
            for step in 0..limit {
                if step > 0 {
                    let bit = step.trailing_zeros() as usize;
                    cur_x ^= z[bit];
                    if dual_kw == 1 {
                        cur_sig[0] ^= z_sig[bit];
                    } else if dual_kw > 1 {
                        for wj in 0..dual_kw {
                            cur_sig[wj] ^= z_sig[bit * dual_kw + wj];
                        }
                    }
                }
                let w_x = cur_x.count_ones() as usize;
                let wt_ok = if exact_wt { w_x == b_target } else { w_x <= b_target };
                if wt_ok {
                    let sig_ok = if dual_kw == 0 {
                        true
                    } else if dual_kw == 1 {
                        cur_sig[0] != 0
                    } else {
                        let mut any = 0u64;
                        for wj in 0..dual_kw {
                            any |= cur_sig[wj];
                        }
                        any != 0
                    };
                    if sig_ok {
                        if let Some(w) = check_leaf_candidate(code, state, alive_sites, cur_x) {
                            break 's5a PruneDecision::Witness(w);
                        }
                    }
                }
            }
        } else if let Some(w) = unsafe {
            enum_combos(
                code,
                state,
                alive_sites,
                &z[..nu],
                &z_sig,
                dual_kw,
                0,
                (*budget).min(nu),
                x0,
                x0_sig,
                *budget,
                exact_wt,
            )
        } {
            break 's5a PruneDecision::Witness(w);
        }

        PruneDecision::Prune(PruneReason::Custom)
    };

    // Unconditional dirty-clear of `state.s5_check_mask` on EVERY exit path!
    for &c_u32 in &state.s5_touched {
        unsafe {
            *state.s5_check_mask.get_unchecked_mut(c_u32 as usize) = 0;
        }
    }
    state.s5_touched.clear();
    decision
}
    };
}

/// Remove site `q` from `state.u_alive` (and triple-sync `s9_block_of` + `block_size` if `s9_active`).
/// Returns `false` immediately if any S9 block becomes empty (`block_size[bk] == 0 => PRUNE`).
#[inline(always)]
fn remove_alive_site(
    state: &mut SearchState,
    q: usize,
    alive_cnt: &mut usize,
    s9_active: bool,
    block_size: &mut [u16],
) -> bool {
    let w = q >> 6;
    let bit = 1u64 << (q & 63);
    let word = unsafe { state.u_alive.get_unchecked_mut(w) };
    if (*word & bit) != 0 {
        *word &= !bit;
        *alive_cnt -= 1;
        if s9_active {
            let bk = unsafe { *state.s9_block_of.get_unchecked(q) };
            if bk != 0xFF {
                unsafe {
                    *state.s9_block_of.get_unchecked_mut(q) = 0xFF;
                }
                let bs = &mut block_size[bk as usize];
                *bs -= 1;
                if *bs == 0 {
                    return false;
                }
            }
        }
    }
    true
}

/// Check if site `q` is in check `row` (O(1) bit test on `dense_row_bits`, or L1 linear scan on short `hr(row)`).
#[inline(always)]
fn check_contains_site(code: &CsrCode, row: usize, q: usize) -> bool {
    if code.dense_w > 0 {
        ((unsafe { *code.dense_row_bits.get_unchecked(row * code.dense_w + (q >> 6)) } >> (q & 63))
            & 1)
            != 0
    } else {
        let hr = code.hr(row);
        let q32 = q as u32;
        if hr.len() <= 16 {
            hr.iter().any(|&s| s == q32)
        } else {
            hr.binary_search(&q32).is_ok()
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct S4aProtocol<const ENABLE_S5A: bool, const ENABLE_S9_S10: bool = true> {
    pub use_coset: bool,
    pub s4_persist: bool,
    pub w9_ea_comp: bool,
}

impl<const ENABLE_S5A: bool, const ENABLE_S9_S10: bool> S4aProtocol<ENABLE_S5A, ENABLE_S9_S10> {
    pub fn new(use_coset: bool) -> Self {
        Self {
            use_coset,
            s4_persist: false,
            w9_ea_comp: false,
        }
    }

    pub fn with_s4_persist(use_coset: bool, s4_persist: bool) -> Self {
        Self {
            use_coset,
            s4_persist,
            w9_ea_comp: false,
        }
    }

    pub fn with_wave9(use_coset: bool, s4_persist: bool, w9_ea_comp: bool) -> Self {
        Self {
            use_coset,
            s4_persist,
            w9_ea_comp,
        }
    }
}

/// Wave 9 `W9-EA-COMP` (`#374`/`#375`, `Cond W9-EA-1..7c`):
/// Unlimited-`|u_alive|` (`<= 512`) L1d XOR-accumulator even-check unit-kill fixpoint +
/// `deg=2` satisfied-check equivalence-component collapse (`budget` / `odd-sat` / signed `i32`
/// `coset` / `D=4` or `D=2` `dual-load`) + fused `S4a` Phase 2 forced-1 & `S7a` `ea_best_check`.
///
/// Returns `(decision, forced_u, alive_cnt)`. Unconditionally dirty-clears `state.ea_acc` before returning!
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_w9_ea_comp(
    code: &CsrCode,
    state: &mut SearchState,
    budget: usize,
    use_coset: bool,
    d2_valid: bool,
    persist_kills: bool,
    alive_cnt: usize,
) -> (PruneDecision, Option<usize>, usize) {
    unsafe {
        stage_call!(
            state.isa_level,
            ea(
                code,
                state,
                budget,
                use_coset,
                d2_valid,
                persist_kills,
                alive_cnt
            )
        )
    }
}

#[inline]
fn run_unified_scatter_s5a<const ENABLE_S5A: bool>(
    code: &CsrCode,
    state: &mut SearchState,
    alive_sites: &[u32],
    wt: &mut usize,
    budget: &mut usize,
    use_coset: bool,
    exact_wt: bool,
) -> PruneDecision {
    unsafe {
        stage_call!(
            state.isa_level,
            run_unified_scatter_s5a::<ENABLE_S5A>(
                code,
                state,
                alive_sites,
                wt,
                budget,
                use_coset,
                exact_wt
            )
        )
    }
}

macro_rules! ea_kernel {
    ($tier:literal, $($tf:tt)*) => {
        $($tf)*
        #[inline(never)]
        #[allow(clippy::too_many_arguments, unused_unsafe)]
        pub(super) unsafe fn ea(
            code: &CsrCode,
            state: &mut SearchState,
            budget: usize,
            use_coset: bool,
            d2_valid: bool,
            persist_kills: bool,
            mut alive_cnt: usize,
        ) -> (PruneDecision, Option<usize>, usize) {
            let nw = code.n_words;
            state.s5_touched.clear();
            state.ea_ev1_q.clear();
            state.ea_ev2_checks.clear();
            state.ea_best_check = usize::MAX;
            let mut killed_sites = Prefix::<u16, 512>::new();
            let mut killed_len = 0usize;

    // 1. Scatter `u_alive` into `state.ea_acc[c] = (cnt << 16) | xor_q`.
    if code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS {
        let mut h = state.u_alive_dirty.hi_mask();
        while h != 0 {
            let hi = h.trailing_zeros() as usize;
            h &= h - 1;
            let mut dm = state.u_alive_dirty.word(hi);
            let wbase = hi << 6;
            while dm != 0 {
                let wi = wbase + (dm.trailing_zeros() as usize);
                dm &= dm - 1;
                let mut bits = unsafe { *state.u_alive.get_unchecked(wi) };
                let base = wi << 6;
                while bits != 0 {
                    let q = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    let q32 = q as u32;
                    if code.single_word_checks {
                        for &packed in code.vc_packed(q) {
                            let c = (packed >> 6) as usize;
                            let prev = unsafe { *state.ea_acc.get_unchecked(c) };
                            if prev == 0 {
                                state.s5_touched.push(c as u32);
                            }
                            unsafe {
                                *state.ea_acc.get_unchecked_mut(c) =
                                    (prev + (1u32 << 16)) ^ q32;
                            }
                        }
                    } else {
                        for &c_u32 in code.vc(q) {
                            let c = c_u32 as usize;
                            let prev = unsafe { *state.ea_acc.get_unchecked(c) };
                            if prev == 0 {
                                state.s5_touched.push(c_u32);
                            }
                            unsafe {
                                *state.ea_acc.get_unchecked_mut(c) =
                                    (prev + (1u32 << 16)) ^ q32;
                            }
                        }
                    }
                }
            }
        }
    } else {
        for wi in 0..nw {
            let mut bits = unsafe { *state.u_alive.get_unchecked(wi) };
            let base = wi << 6;
            while bits != 0 {
                let q = base + (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                let q32 = q as u32;
                if code.single_word_checks {
                    for &packed in code.vc_packed(q) {
                        let c = (packed >> 6) as usize;
                        let prev = unsafe { *state.ea_acc.get_unchecked(c) };
                        if prev == 0 {
                            state.s5_touched.push(c as u32);
                        }
                        unsafe {
                            *state.ea_acc.get_unchecked_mut(c) = (prev + (1u32 << 16)) ^ q32;
                        }
                    }
                } else {
                    for &c_u32 in code.vc(q) {
                        let c = c_u32 as usize;
                        let prev = unsafe { *state.ea_acc.get_unchecked(c) };
                        if prev == 0 {
                            state.s5_touched.push(c_u32);
                        }
                        unsafe {
                            *state.ea_acc.get_unchecked_mut(c) = (prev + (1u32 << 16)) ^ q32;
                        }
                    }
                }
            }
        }
    }

    let mut forced_u: Option<usize> = None;

    // Labeled `'ea:` block (`Cond W9-EA-7c`) guaranteeing unconditional dirty-clear of `ea_acc`!
    let decision: PruneDecision = 'ea: {
        // Untouched unsatisfied checks => immediate prune!
        let unsat_cnt = state.unsat_count;
        for idx in 0..unsat_cnt {
            let row = unsafe { *state.ids.get_unchecked(idx) } as usize;
            if unsafe { *state.ea_acc.get_unchecked(row) } == 0 {
                break 'ea PruneDecision::Prune(PruneReason::Fractional);
            }
        }

        // Seed `ea_ev1_q` (deg-1 satisfied) and `ea_ev2_checks` (deg-2 satisfied).
        let tlen = state.s5_touched.len();
        for ti in 0..tlen {
            let c = unsafe { *state.s5_touched.get_unchecked(ti) } as usize;
            if state.unsatisfied(c) {
                continue;
            }
            let acc = unsafe { *state.ea_acc.get_unchecked(c) };
            let cnt = acc >> 16;
            if cnt == 1 {
                state.ea_ev1_q.push((acc & 0xFFFF) as u16);
            } else if cnt == 2 {
                state.ea_ev2_checks.push(c as u16);
            }
        }

        // Helper macro for `W9-EA-1` even-check unit-kill fixpoint (`Cond W9-EA-1`).
        macro_rules! drain_ev1 {
            () => {
                while let Some(q_u16) = state.ea_ev1_q.pop() {
                    let q = q_u16 as usize;
                    let w = q >> 6;
                    let bit = 1u64 << (q & 63);
                    // Cond W9-EA-1: MUST guard every kill with `u_alive.get(q)`!
                    let word = unsafe { state.u_alive.get_unchecked_mut(w) };
                    if (*word & bit) == 0 {
                        continue;
                    }
                    *word &= !bit;
                    alive_cnt -= 1;
                    if persist_kills && killed_len < 512 {
                        killed_sites.push(q_u16);
                        killed_len += 1;
                    }
                    if alive_cnt == 0 {
                        break 'ea PruneDecision::Prune(PruneReason::Fractional);
                    }
                    let q32 = q as u32;
                    if code.single_word_checks {
                        for &packed in code.vc_packed(q) {
                            let c = (packed >> 6) as usize;
                            let acc = unsafe { *state.ea_acc.get_unchecked(c) };
                            let new_acc = (acc - (1u32 << 16)) ^ q32;
                            unsafe {
                                *state.ea_acc.get_unchecked_mut(c) = new_acc;
                            }
                            let new_cnt = new_acc >> 16;
                            if new_cnt == 0 {
                                if state.unsatisfied(c) {
                                    break 'ea PruneDecision::Prune(PruneReason::Fractional);
                                }
                            } else if new_cnt == 1 && !state.unsatisfied(c) {
                                state.ea_ev1_q.push((new_acc & 0xFFFF) as u16);
                            } else if new_cnt == 2 && !state.unsatisfied(c) {
                                state.ea_ev2_checks.push(c as u16);
                            }
                        }
                    } else {
                        for &c_u32 in code.vc(q) {
                            let c = c_u32 as usize;
                            let acc = unsafe { *state.ea_acc.get_unchecked(c) };
                            let new_acc = (acc - (1u32 << 16)) ^ q32;
                            unsafe {
                                *state.ea_acc.get_unchecked_mut(c) = new_acc;
                            }
                            let new_cnt = new_acc >> 16;
                            if new_cnt == 0 {
                                if state.unsatisfied(c) {
                                    break 'ea PruneDecision::Prune(PruneReason::Fractional);
                                }
                            } else if new_cnt == 1 && !state.unsatisfied(c) {
                                state.ea_ev1_q.push((new_acc & 0xFFFF) as u16);
                            } else if new_cnt == 2 && !state.unsatisfied(c) {
                                state.ea_ev2_checks.push(c as u16);
                            }
                        }
                    }
                }
            };
        }

        drain_ev1!();

        // 2. `W9-EA-2`: `deg=2` Satisfied-Check Equivalence-Component Collapse (`Cond W9-EA-2a..d`).
        // Wave 25B `G09-1`: persistent tagged direct-map DSU + reverse-prepended component lists
        // (eliminates `5.6 KiB` stack zeroing & BOTH `O(v^2)` loops, 100.0000% identical order!).
        if !state.ea_ev2_checks.is_empty() && alive_cnt >= 2 {
            let mut edges = Prefix::<(u16, u16), 512>::new();
            let mut e_len = 0usize;

            let ev2_len = state.ea_ev2_checks.len();
            for ei in 0..ev2_len {
                let c = unsafe { *state.ea_ev2_checks.get_unchecked(ei) } as usize;
                if state.unsatisfied(c) || (unsafe { *state.ea_acc.get_unchecked(c) } >> 16) != 2 {
                    continue;
                }
                let mut pair = [0u16; 2];
                let mut pcnt = 0usize;
                if code.single_word_checks && code.has_u16_hr {
                    let mut av = state.avail_word(code, c);
                    let hr = code.hr_u16(c);
                    while av != 0 {
                        let bi = av.trailing_zeros() as usize;
                        av &= av - 1;
                        let s = unsafe { *hr.get_unchecked(bi) } as usize;
                        if ((unsafe { *state.u_alive.get_unchecked(s >> 6) } >> (s & 63)) & 1) != 0
                        {
                            if pcnt < 2 {
                                pair[pcnt] = s as u16;
                            }
                            pcnt += 1;
                        }
                    }
                } else {
                    for &s_u32 in code.hr(c) {
                        let s = s_u32 as usize;
                        if ((unsafe { *state.u_alive.get_unchecked(s >> 6) } >> (s & 63)) & 1) != 0
                        {
                            if pcnt < 2 {
                                pair[pcnt] = s as u16;
                            }
                            pcnt += 1;
                        }
                    }
                }
                if pcnt == 2 && e_len < 512 {
                    edges.push((pair[0], pair[1]));
                    e_len += 1;
                }
            }

            if e_len > 0 {
                const NIL: u16 = u16::MAX;
                let cold = &mut *state.cold;
                cold.ea_dsu_tag = cold.ea_dsu_tag.wrapping_add(512);
                if cold.ea_dsu_tag == 0 {
                    cold.ea_dsu_id.fill(0);
                    cold.ea_dsu_tag = 512;
                }
                let tag = cold.ea_dsu_tag;
                let mut v_len = 0usize;

                #[inline(always)]
                fn dsu_find(parent: &mut [u16; 512], mut x: usize) -> usize {
                    while parent[x] as usize != x {
                        let p = parent[x] as usize;
                        parent[x] = parent[p];
                        x = p;
                    }
                    x
                }

                #[inline(always)]
                fn dsu_vertex(
                    id_by_site: &mut [u32],
                    verts: &mut [u16; 512],
                    parent: &mut [u16; 512],
                    head: &mut [u16; 512],
                    v_len: &mut usize,
                    tag: u32,
                    q: u16,
                ) -> Option<usize> {
                    let slot = unsafe { *id_by_site.get_unchecked(q as usize) };
                    if (slot & !511u32) == tag {
                        return Some((slot & 511) as usize);
                    }
                    let id = *v_len;
                    if id >= 512 {
                        return None;
                    }
                    *v_len = id + 1;
                    verts[id] = q;
                    parent[id] = id as u16;
                    head[id] = NIL;
                    unsafe {
                        *id_by_site.get_unchecked_mut(q as usize) = tag | (id as u32);
                    }
                    Some(id)
                }

                for ei in 0..e_len {
                    let (u, v) = edges[ei];
                    let iu = dsu_vertex(
                        &mut cold.ea_dsu_id,
                        &mut cold.ea_dsu_verts,
                        &mut cold.ea_dsu_parent,
                        &mut cold.ea_dsu_head,
                        &mut v_len,
                        tag,
                        u,
                    );
                    let iv = dsu_vertex(
                        &mut cold.ea_dsu_id,
                        &mut cold.ea_dsu_verts,
                        &mut cold.ea_dsu_parent,
                        &mut cold.ea_dsu_head,
                        &mut v_len,
                        tag,
                        v,
                    );
                    if let (Some(iu), Some(iv)) = (iu, iv) {
                        let ru = dsu_find(&mut cold.ea_dsu_parent, iu);
                        let rv = dsu_find(&mut cold.ea_dsu_parent, iv);
                        if ru != rv {
                            cold.ea_dsu_parent[rv] = ru as u16;
                        }
                    }
                }

                // Reverse-prepend into component lists -> exact ascending insertion-ID order!
                for i in (0..v_len).rev() {
                    let r = dsu_find(&mut cold.ea_dsu_parent, i);
                    cold.ea_dsu_parent[i] = r as u16;
                    cold.ea_dsu_next[i] = cold.ea_dsu_head[r];
                    cold.ea_dsu_head[r] = i as u16;
                }

                let mut killed_any_comp = false;
                for i in 0..v_len {
                    let r = state.cold.ea_dsu_parent[i] as usize;
                    if state.cold.ea_dsu_head[r] != i as u16 {
                        continue;
                    }
                    let mut clen = 0usize;
                    let mut p = i as u16;
                    while p != NIL {
                        state.cold.ea_dsu_comp[clen] = state.cold.ea_dsu_verts[p as usize];
                        clen += 1;
                        p = state.cold.ea_dsu_next[p as usize];
                    }
                    if clen < 2 {
                        continue;
                    }
                    let comp = &state.cold.ea_dsu_comp[..clen];

                    // Test (a): Budget `|K| > budget` => `x_K = 1` impossible!
                    let mut kill_comp = clen > budget;

                    // Test (d): Dual-load (`Cond W9-EA-2d` + `Cond W9-EA-7b`).
                    if !kill_comp && state.d4_valid {
                        let mut load_sum = 0i64;
                        for ci in 0..clen {
                            let q = comp[ci] as usize;
                            let w = q >> 6;
                            let sh = q & 63;
                            let lv = ((((unsafe { *state.d4_scratch.b2.get_unchecked(w) } >> sh)
                                & 1)
                                << 2)
                                | (((unsafe { *state.d4_scratch.b1.get_unchecked(w) } >> sh) & 1)
                                    << 1)
                                | ((unsafe { *state.d4_scratch.b0.get_unchecked(w) } >> sh) & 1))
                                as i64;
                            load_sum += lv;
                        }
                        if load_sum + 4 * ((budget - clen) as i64) < state.d4_scratch.total {
                            kill_comp = true;
                        }
                    } else if !kill_comp && d2_valid {
                        let mut load_sum = 0i64;
                        for ci in 0..clen {
                            let q = comp[ci] as usize;
                            let w = q >> 6;
                            let sh = q & 63;
                            let g2 = (unsafe { *state.load_ge2.get_unchecked(w) } >> sh) & 1;
                            let g1 = (unsafe { *state.load_ge1.get_unchecked(w) } >> sh) & 1;
                            load_sum += (g1 + g2) as i64;
                        }
                        if load_sum + 2 * ((budget - clen) as i64) < state.completion_total {
                            kill_comp = true;
                        }
                    }

                    // Test (c): Coset (`Cond W9-EA-2c`, strict signed `i32` comparison!).
                    let mut coset_hit_g: Option<usize> = None;
                    if !kill_comp && use_coset && code.g > 0 {
                        let mut stabs = Prefix::<(u32, u16), 64>::new();
                        let mut slen = 0usize;
                        'coset: for ci in 0..clen {
                            let q = comp[ci] as usize;
                            for &g_u32 in code.vg(q) {
                                let mut found = false;
                                for si in 0..slen {
                                    if stabs[si].0 == g_u32 {
                                        stabs[si].1 += 1;
                                        if state.slack_i32(code, g_u32 as usize)
                                            < (stabs[si].1 as i32)
                                        {
                                            coset_hit_g = Some(g_u32 as usize);
                                            kill_comp = true;
                                            break 'coset;
                                        }
                                        found = true;
                                        break;
                                    }
                                }
                                if !found {
                                    if state.slack_i32(code, g_u32 as usize) < 1 {
                                        coset_hit_g = Some(g_u32 as usize);
                                        kill_comp = true;
                                        break 'coset;
                                    }
                                    if slen < 64 {
                                        stabs.push((g_u32, 1));
                                        slen += 1;
                                    }
                                }
                            }
                        }
                    }

                    // Test (b): Contained-check parity (`#390` §3: odd contained even-`k_cnt` => Prune;
                    // sat contained odd-`k_cnt` => kill `K`!).
                    if !kill_comp {
                        let mut chks = Prefix::<(u32, u16), 64>::new();
                        let mut chk_len = 0usize;
                        for ci in 0..clen {
                            let q = comp[ci] as usize;
                            if code.single_word_checks {
                                for &packed in code.vc_packed(q) {
                                    let c = packed >> 6;
                                    let mut found = false;
                                    for xi in 0..chk_len {
                                        if chks[xi].0 == c {
                                            chks[xi].1 += 1;
                                            found = true;
                                            break;
                                        }
                                    }
                                    if !found && chk_len < 64 {
                                        chks.push((c, 1));
                                        chk_len += 1;
                                    }
                                }
                            } else {
                                for &c in code.vc(q) {
                                    let mut found = false;
                                    for xi in 0..chk_len {
                                        if chks[xi].0 == c {
                                            chks[xi].1 += 1;
                                            found = true;
                                            break;
                                        }
                                    }
                                    if !found && chk_len < 64 {
                                        chks.push((c, 1));
                                        chk_len += 1;
                                    }
                                }
                            }
                        }
                        for xi in 0..chk_len {
                            let (c, k_cnt) = chks[xi];
                            if (unsafe { *state.ea_acc.get_unchecked(c as usize) } >> 16)
                                == (k_cnt as u32)
                            {
                                let odd = state.unsatisfied(c as usize);
                                if odd && (k_cnt & 1) == 0 {
                                    break 'ea PruneDecision::Prune(PruneReason::Fractional);
                                } else if !odd && (k_cnt & 1) == 1 {
                                    kill_comp = true;
                                    break;
                                }
                            }
                        }
                    }

                    if kill_comp {
                        for ci in 0..clen {
                            state.ea_ev1_q.push(comp[ci]);
                        }
                        if let Some(g) = coset_hit_g {
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            crate::protocols::w33_bounds_dagnogood::record_coset_stab_hit(state, g);
                        }
                        killed_any_comp = true;
                    }
                }

                if killed_any_comp {
                    drain_ev1!();
                }
            }
        }

        // 3. Fused `S4a` Phase 2 Forced-1 check + `S7a` `ea_best_check` (1 pass over `ids[..unsat_count]`).
        let mut best_row = usize::MAX;
        let mut best_vdeg = u32::MAX;
        for idx in 0..unsat_cnt {
            let row = unsafe { *state.ids.get_unchecked(idx) } as usize;
            let acc = unsafe { *state.ea_acc.get_unchecked(row) };
            let cnt = acc >> 16;
            if cnt == 0 {
                break 'ea PruneDecision::Prune(PruneReason::Fractional);
            }
            if cnt == 1 {
                forced_u = Some((acc & 0xFFFF) as usize);
                break;
            }
            if cnt < best_vdeg {
                best_vdeg = cnt;
                best_row = row;
            }
        }
        state.ea_best_check = best_row;

        PruneDecision::Continue
    };

    // Cond W9-EA-7c: UNCONDITIONAL leak-proof dirty-clear of `ea_acc` BEFORE returning!
    for &c_u32 in &state.s5_touched {
        unsafe {
            *state.ea_acc.get_unchecked_mut(c_u32 as usize) = 0;
        }
    }
    state.s5_touched.clear();

    // `S4a-Persist++` (`Cond W9-EA-5/7c`): trail-block sites killed by `W9-EA-COMP`!
    if matches!(decision, PruneDecision::Continue) && persist_kills && killed_len > 0 {
        let mut blocked_any = false;
        for ki in 0..killed_len {
            let q = killed_sites[ki] as usize;
            if !state.is_forbidden(q) {
                state.block_site(code, q);
                blocked_any = true;
            }
        }
        if blocked_any {
            state.s1_need_full_scan = true;
            if state.bad > 0 {
                return (PruneDecision::Prune(PruneReason::Coset), None, alive_cnt);
            }
        }
    }

    (decision, forced_u, alive_cnt)
}
    };
}

impl<const ENABLE_S5A: bool, const ENABLE_S9_S10: bool> SearchProtocol
    for S4aProtocol<ENABLE_S5A, ENABLE_S9_S10>
{
    const USES_FORCED_SELECT: bool = true;
    const RECORD_DUAL_CERT: bool = ENABLE_S9_S10;
    const HOOK_POST_BOUND: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        match (ENABLE_S5A, ENABLE_S9_S10) {
            (true, true) => "S11+S10+S9+S4a+S5a",
            (true, false) => "S4a+S5a",
            (false, true) => "S11+S10+S9+S4a",
            (false, false) => "S4a",
        }
    }

    #[inline(always)]
    fn post_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        _unsat_count: usize,
    ) -> PruneDecision {
        if *budget == 0 {
            return PruneDecision::Continue;
        }
        let nw = code.n_words;
        let b = *budget as i64;
        let d2_valid =
            state.used_bitboard_d2 && state.completion_denom == 2 && state.completion_total > 0;

        let s9_active =
            ENABLE_S9_S10 && state.pack_tight_len == *budget && *budget > 0 && *budget <= 64;
        let s10_active = ENABLE_S9_S10 && d2_valid && state.completion_total == 2 * b;

        // Fast 1-cycle reject when neither S9 nor S10 nor S12ab RC-0 is active and 2*b > total + 2!
        if !s9_active
            && !s10_active
            && !state.u_alive_valid
            && (!d2_valid || 2 * b > state.completion_total + 2)
        {
            return PruneDecision::Continue;
        }

        // Step 0: Dual `theta1` / `theta0` evaluation (`S4a` Step 1, `Cond S4a-1`, `Cond S4a-3`,
        // Wave 5 Pillars 1 & 8: `[u64; 2]` `load_dirty`, zero `& free_mask`, AVX-512 `vpopcntq`!).
        let mut theta0: i64 = 0;
        if d2_valid && 2 * b <= state.completion_total + 2 {
            let total = state.completion_total;
            let mut n2 = 0i64;
            let mut n1_plus_n2 = 0i64;
            if code.dense_w > 0 {
                for wi in 0..nw {
                    let g1 = unsafe { *state.load_ge1.get_unchecked(wi) };
                    let g2 = unsafe { *state.load_ge2.get_unchecked(wi) };
                    debug_assert_eq!(g1 & !unsafe { *state.free_mask.get_unchecked(wi) }, 0);
                    debug_assert_eq!(g2 & !unsafe { *state.free_mask.get_unchecked(wi) }, 0);
                    n1_plus_n2 += g1.count_ones() as i64;
                    n2 += g2.count_ones() as i64;
                }
            } else if code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS {
                state.load_dirty.for_each_word(|wi| {
                    let g1 = unsafe { *state.load_ge1.get_unchecked(wi) };
                    let g2 = unsafe { *state.load_ge2.get_unchecked(wi) };
                    debug_assert_eq!(g1 & !unsafe { *state.free_mask.get_unchecked(wi) }, 0);
                    debug_assert_eq!(g2 & !unsafe { *state.free_mask.get_unchecked(wi) }, 0);
                    n1_plus_n2 += g1.count_ones() as i64;
                    n2 += g2.count_ones() as i64;
                });
            } else {
                for wi in 0..nw {
                    let g1 = unsafe { *state.load_ge1.get_unchecked(wi) };
                    let g2 = unsafe { *state.load_ge2.get_unchecked(wi) };
                    debug_assert_eq!(g1 & !unsafe { *state.free_mask.get_unchecked(wi) }, 0);
                    debug_assert_eq!(g2 & !unsafe { *state.free_mask.get_unchecked(wi) }, 0);
                    n1_plus_n2 += g1.count_ones() as i64;
                    n2 += g2.count_ones() as i64;
                }
            }
            let n1 = (n1_plus_n2 - n2).max(0);
            let take2 = b.min(n2);
            let take1 = (b - take2).min(n1);
            let phi_b = 2 * take2 + take1;
            if phi_b < total {
                return PruneDecision::Prune(PruneReason::Fractional);
            }

            let take2_m1 = (b - 1).min(n2);
            let take1_m1 = (b - 1 - take2_m1).min(n1);
            let phi_bm1 = 2 * take2_m1 + take1_m1;
            let c_bp1 = if n2 > b {
                2
            } else if n2 + n1 > b {
                1
            } else {
                0
            };

            let theta1 = phi_b - total + c_bp1;
            if theta1 < 2 {
                let mut forced_any = false;
                // W7-C4 + `CODE-W5-N2b`: iterate `load_dirty` on sparse `bitboard_words <= 576`!
                if code.dense_w == 0 && code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS {
                    let mut h = state.load_dirty.hi_mask();
                    while h != 0 {
                        let hi = h.trailing_zeros() as usize;
                        h &= h - 1;
                        let mut dm = state.load_dirty.word(hi);
                        let wbase = hi << 6;
                        while dm != 0 {
                            let wi = wbase + (dm.trailing_zeros() as usize);
                            dm &= dm - 1;
                            let fm = unsafe { *state.free_mask.get_unchecked(wi) };
                            let mut mask = if theta1 == 1 {
                                let g2 = unsafe { *state.load_ge2.get_unchecked(wi) };
                                g2 & fm
                            } else {
                                let g1 = unsafe { *state.load_ge1.get_unchecked(wi) };
                                g1 & fm
                            };
                            let base = wi << 6;
                            while mask != 0 {
                                let u = base + (mask.trailing_zeros() as usize);
                                mask &= mask - 1;
                                if state.is_forbidden(u) {
                                    continue;
                                }
                                if *budget == 0 {
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                                state.block_site(code, u);
                                state.flip_add(code, u, self.use_coset);
                                *wt += 1;
                                *budget -= 1;
                                forced_any = true;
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
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for wi in 0..nw {
                        let fm = unsafe { *state.free_mask.get_unchecked(wi) };
                        let mut mask = if theta1 == 1 {
                            let g2 = unsafe { *state.load_ge2.get_unchecked(wi) };
                            g2 & fm
                        } else {
                            let g1 = unsafe { *state.load_ge1.get_unchecked(wi) };
                            g1 & fm
                        };
                        let base = wi << 6;
                        while mask != 0 {
                            let u = base + (mask.trailing_zeros() as usize);
                            mask &= mask - 1;
                            if state.is_forbidden(u) {
                                continue;
                            }
                            if *budget == 0 {
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                            state.block_site(code, u);
                            state.flip_add(code, u, self.use_coset);
                            *wt += 1;
                            *budget -= 1;
                            forced_any = true;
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
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                            }
                        }
                    }
                }
                if forced_any {
                    // Cond S4a-1: return immediately so 'prep_loop refreshes dual!
                    if *budget == 0 {
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    return PruneDecision::Continue;
                }
            }

            theta0 = total - phi_bm1;
            if theta0 > 2 {
                return PruneDecision::Prune(PruneReason::Fractional);
            }
        }

        let had_s12_alive = state.u_alive_valid;
        let s4_active = d2_valid && theta0 >= 1 && theta0 <= 2;
        if !s9_active && !s10_active && !s4_active && !had_s12_alive {
            return PruneDecision::Continue;
        }

        // Exact-weight parity check (`CS-1` / `TP-1`): |x| = b exact!
        if (s9_active || s10_active) && code.parity.even && ((*wt + *budget) & 1) != 0 {
            return PruneDecision::Prune(PruneReason::Even);
        }

        // Step 1: Initialize `state.u_alive[..nw]` (`Cond W5-HW-1a` dirty-clear + preserve/intersect `S12ab` `RC-0`!).
        let mut alive_cnt = 0usize;
        let mut block_off = Prefix::<u16, 65>::new();
        let mut block_size = Prefix::<u16, 64>::new();

        let use_dirty = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
        if s9_active {
            if had_s12_alive {
                state.s5_scratch_words[..nw].copy_from_slice(&state.u_alive[..nw]);
            }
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
            state.s9_touched.clear();
            let num_blocks = *budget;
            let use_g2 = s10_active || theta0 == 2;
            let use_g1 = !use_g2 && theta0 == 1;
            for bk in 0..num_blocks {
                block_off.push(state.s9_touched.len() as u16);
                let row = state.pack_rows[bk] as usize;
                let mut bsz = 0u16;
                for &q_u32 in code.hr(row) {
                    let q = q_u32 as usize;
                    if state.is_forbidden(q) {
                        continue;
                    }
                    let w = q >> 6;
                    let bit = 1u64 << (q & 63);
                    if had_s12_alive
                        && (unsafe { *state.s5_scratch_words.get_unchecked(w) } & bit) == 0
                    {
                        continue;
                    }
                    if use_g2 && (unsafe { *state.load_ge2.get_unchecked(w) } & bit) == 0 {
                        continue;
                    }
                    if use_g1 && (unsafe { *state.load_ge1.get_unchecked(w) } & bit) == 0 {
                        continue;
                    }
                    unsafe {
                        *state.u_alive.get_unchecked_mut(w) |= bit;
                        *state.s9_block_of.get_unchecked_mut(q) = bk as u8;
                    }
                    if use_dirty {
                        SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                    }
                    state.s9_touched.push(q_u32);
                    bsz += 1;
                    alive_cnt += 1;
                }
                if bsz == 0 {
                    // Clean up `s9_block_of` immediately before returning!
                    for &q_u32 in &state.s9_touched {
                        unsafe {
                            *state.s9_block_of.get_unchecked_mut(q_u32 as usize) = 0xFF;
                        }
                    }
                    state.s9_touched.clear();
                    return PruneDecision::Prune(PruneReason::Packing);
                }
                block_size.push(bsz);
            }
            block_off.push(state.s9_touched.len() as u16);
        } else if !s10_active && !s4_active {
            // Only `S12ab` `RC-0` populated `state.u_alive` (`had_s12_alive == true`):
            // fall straight through into `S4a` Phase 2 forced-1s + `S5a` RREF!
            alive_cnt = state.u_alive_count;
            if alive_cnt == 0 {
                return PruneDecision::Prune(PruneReason::Fractional);
            }
        } else {
            let use_g2 = s10_active || theta0 == 2;
            if had_s12_alive {
                if code.dense_w == 0 && use_dirty {
                    state.u_alive_dirty.for_each_and_not_word(&state.load_dirty, |wi| {
                        unsafe {
                            *state.u_alive.get_unchecked_mut(wi) = 0;
                        }
                    });
                    state.u_alive_dirty.and_assign(&state.load_dirty);
                    state.u_alive_dirty.for_each_word(|wi| {
                        let m_load = if use_g2 {
                            unsafe { *state.load_ge2.get_unchecked(wi) }
                        } else {
                            unsafe { *state.load_ge1.get_unchecked(wi) }
                        };
                        let m = m_load & unsafe { *state.u_alive.get_unchecked(wi) };
                        unsafe {
                            *state.u_alive.get_unchecked_mut(wi) = m;
                        }
                        alive_cnt += m.count_ones() as usize;
                    });
                } else {
                    state.u_alive_dirty.clear_all();
                    for wi in 0..nw {
                        let m_load = if use_g2 {
                            unsafe { *state.load_ge2.get_unchecked(wi) }
                        } else {
                            unsafe { *state.load_ge1.get_unchecked(wi) }
                        };
                        let m = m_load & unsafe { *state.u_alive.get_unchecked(wi) };
                        unsafe {
                            *state.u_alive.get_unchecked_mut(wi) = m;
                        }
                        if m != 0 {
                            if use_dirty {
                                SearchState::mark_dirty(&mut state.u_alive_dirty, wi);
                            }
                            alive_cnt += m.count_ones() as usize;
                        }
                    }
                }
            } else if code.dense_w == 0 && use_dirty {
                state.u_alive_dirty.for_each_word(|wi| {
                    unsafe {
                        *state.u_alive.get_unchecked_mut(wi) = 0;
                    }
                });
                state.u_alive_dirty = state.load_dirty;
                state.load_dirty.for_each_word(|wi| {
                    let m = if use_g2 {
                        unsafe { *state.load_ge2.get_unchecked(wi) }
                    } else {
                        unsafe { *state.load_ge1.get_unchecked(wi) }
                    };
                    unsafe {
                        *state.u_alive.get_unchecked_mut(wi) = m;
                    }
                    alive_cnt += m.count_ones() as usize;
                });
            } else {
                state.u_alive_dirty.clear_all();
                for wi in 0..nw {
                    let m = if use_g2 {
                        unsafe { *state.load_ge2.get_unchecked(wi) }
                    } else {
                        unsafe { *state.load_ge1.get_unchecked(wi) }
                    };
                    unsafe {
                        *state.u_alive.get_unchecked_mut(wi) = m;
                    }
                    if m != 0 {
                        if use_dirty {
                            SearchState::mark_dirty(&mut state.u_alive_dirty, wi);
                        }
                        alive_cnt += m.count_ones() as usize;
                    }
                }
            }
            if alive_cnt == 0 || (s10_active && alive_cnt < *budget) {
                return PruneDecision::Prune(PruneReason::Fractional);
            }
        }

        // Step 2 — Phase 1: Pure 0-Removal Collapse (`S9` + `S10`, Cond S9-1..3, Cond S10-1, ZERO flip_add!)
        // Wave 9 `W9-L1I` (`#390` §3): cold-outlined out of `post_bound` (`-60..80 KiB` L1i in `dfs_entry`!).
        if s9_active || s10_active {
            match unsafe {
                stage_call!(
                    state.isa_level,
                    run_s9_s10_phase1(
                        code,
                        state,
                        s9_active,
                        s10_active,
                        budget,
                        &block_off,
                        &mut block_size,
                        &mut alive_cnt,
                    )
                )
            } {
                PruneDecision::Continue => {}
                other => return other,
            }
        }

        // Step 2b — Wave 9 `W9-EA-COMP` (`#374`/`#375`, `Cond W9-EA-1..7c`):
        // Runs strictly when `w9_ea_comp && 0 < alive_cnt <= 512 && n <= 65_535 && m <= 65_535`!
        let mut ran_ea_comp = false;
        if self.w9_ea_comp
            && alive_cnt > 0
            && alive_cnt <= 512
            && !state.ea_acc.is_empty()
            && code.n <= (u16::MAX as usize)
            && code.m <= (u16::MAX as usize)
        {
            let persist_kills = self.s4_persist
                && !(state.defer_work_stealing && *wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH);
            let (ea_dec, forced_u, new_alive) = run_w9_ea_comp(
                code,
                state,
                *budget,
                self.use_coset,
                d2_valid,
                persist_kills,
                alive_cnt,
            );
            alive_cnt = new_alive;
            match ea_dec {
                PruneDecision::Continue => {}
                other => return other,
            }
            if let Some(u) = forced_u {
                if *budget == 0 {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                unsafe {
                    *state.u_alive.get_unchecked_mut(u >> 6) &= !(1u64 << (u & 63));
                }
                alive_cnt = alive_cnt.saturating_sub(1);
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
                if *budget == 0 {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                state.s1_need_full_scan = true;
                state.u_alive_valid = true;
                state.u_alive_count = alive_cnt;
                return PruneDecision::Continue;
            }
            ran_ea_comp = true;
        }

        // Step 3 — Phase 2: Bit-Parallel `S4a` Step A Forced-1 (ZERO re-entry into S9/S10!).
        // Wave 5 Pillar 1 (`Cond W5-HW-1c`): use `&state.ids[..state.unsat_count]` ONLY on pass 1
        // while `!forced_in_phase2`; after any `flip_add`, use `syn_nonempty` / `0..m_words`!
        // Wave 9: skipped when `ran_ea_comp == true` (already fused in `run_w9_ea_comp`!).
        let mut forced_in_phase2 = false;
        while !ran_ea_comp {
            let mut changed = false;
            if !forced_in_phase2 {
                let unsat_cnt = state.unsat_count;
                for idx in 0..unsat_cnt {
                    let row = unsafe { *state.ids.get_unchecked(idx) } as usize;
                    let (cnt, last_site) = row_intersect_u_alive(code, state, row);
                    if cnt == 0 {
                        return PruneDecision::Prune(PruneReason::Custom);
                    }
                    if cnt == 1 {
                        if *budget == 0 {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        unsafe {
                            *state.u_alive.get_unchecked_mut(last_site >> 6) &=
                                !(1u64 << (last_site & 63));
                        }
                        alive_cnt -= 1;
                        state.block_site(code, last_site);
                        state.flip_add(code, last_site, self.use_coset);
                        *wt += 1;
                        *budget -= 1;
                        changed = true;
                        forced_in_phase2 = true;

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
                        if *budget == 0 {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if self.use_coset {
                            for &g_u32 in code.vg(last_site) {
                                let g = g_u32 as usize;
                                if state.slack_i32(code, g) == 0 {
                                    for &s_u32 in code.gr(g) {
                                        let s = s_u32 as usize;
                                        let bit = 1u64 << (s & 63);
                                        let w = unsafe { state.u_alive.get_unchecked_mut(s >> 6) };
                                        if (*w & bit) != 0 {
                                            *w &= !bit;
                                            alive_cnt -= 1;
                                        }
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
            } else {
                'step_a: for wi in 0..code.m_words {
                    let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
                    let base = wi << 6;
                    while bits != 0 {
                        let row = base + (bits.trailing_zeros() as usize);
                        bits &= bits - 1;
                        if !state.unsatisfied(row) {
                            continue;
                        }
                        let (cnt, last_site) = row_intersect_u_alive(code, state, row);
                        if cnt == 0 {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if cnt == 1 {
                            if *budget == 0 {
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                            unsafe {
                                *state.u_alive.get_unchecked_mut(last_site >> 6) &=
                                    !(1u64 << (last_site & 63));
                            }
                            alive_cnt -= 1;
                            state.block_site(code, last_site);
                            state.flip_add(code, last_site, self.use_coset);
                            *wt += 1;
                            *budget -= 1;
                            changed = true;
                            forced_in_phase2 = true;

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
                            if *budget == 0 {
                                return PruneDecision::Prune(PruneReason::Custom);
                            }
                            if self.use_coset {
                                for &g_u32 in code.vg(last_site) {
                                    let g = g_u32 as usize;
                                    if state.slack_i32(code, g) == 0 {
                                        for &s_u32 in code.gr(g) {
                                            let s = s_u32 as usize;
                                            let bit = 1u64 << (s & 63);
                                            let w =
                                                unsafe { state.u_alive.get_unchecked_mut(s >> 6) };
                                            if (*w & bit) != 0 {
                                                *w &= !bit;
                                                alive_cnt -= 1;
                                            }
                                        }
                                    }
                                }
                            }
                            break 'step_a;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        if alive_cnt == 0 {
            return PruneDecision::Prune(PruneReason::Custom);
        }

        // Publish `state.u_alive` for downstream `A3-3b` & `S7a`!
        state.u_alive_valid = true;
        state.u_alive_count = alive_cnt;

        // If Phase 2 forced a site to 1, return Continue so 'prep_loop refreshes dual cleanly!
        if forced_in_phase2 {
            return PruneDecision::Continue;
        }

        // Step 3b — Wave 7 `W7-B2` (`S4a-Persist`, Theorem 23.2, `Cond S4p-1..5`):
        // Subtree-persistent trail-blocking of dead sites ONLY inside currently unsatisfied checks
        // `A_r \ u_alive` (5–25 sites, strictly BEFORE `frame.post_blk_mark`!).
        if self.s4_persist
            && (s9_active || s10_active || theta0 == 2 || state.d4_rc0_tight)
            && !(state.defer_work_stealing && *wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
        {
            let mut blocked_any = false;
            let unsat_cnt = state.unsat_count;
            if code.single_word_checks {
                for idx in 0..unsat_cnt {
                    let row = unsafe { *state.ids.get_unchecked(idx) } as usize;
                    // Snapshot `available[row]` before `block_site` mutates it!
                    let mut av = state.avail_word(code, row);
                    if code.has_u16_hr {
                        let hr = code.hr_u16(row);
                        while av != 0 {
                            let b_idx = av.trailing_zeros() as usize;
                            av &= av - 1;
                            let q = unsafe { *hr.get_unchecked(b_idx) } as usize;
                            if ((unsafe { *state.u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1)
                                == 0
                                && !state.is_forbidden(q)
                            {
                                state.block_site(code, q);
                                blocked_any = true;
                            }
                        }
                    } else {
                        let hr = code.hr(row);
                        while av != 0 {
                            let b_idx = av.trailing_zeros() as usize;
                            av &= av - 1;
                            let q = unsafe { *hr.get_unchecked(b_idx) } as usize;
                            if ((unsafe { *state.u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1)
                                == 0
                                && !state.is_forbidden(q)
                            {
                                state.block_site(code, q);
                                blocked_any = true;
                            }
                        }
                    }
                }
            } else {
                for idx in 0..unsat_cnt {
                    let row = unsafe { *state.ids.get_unchecked(idx) } as usize;
                    for &q_u32 in code.hr(row) {
                        let q = q_u32 as usize;
                        if !state.is_forbidden(q)
                            && ((unsafe { *state.u_alive.get_unchecked(q >> 6) } >> (q & 63)) & 1)
                                == 0
                        {
                            state.block_site(code, q);
                            blocked_any = true;
                        }
                    }
                }
            }
            if blocked_any {
                state.s1_need_full_scan = true;
                if state.bad > 0 {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            }
        }

        // Step 4: Unified `#61` 1-Pass `s5_check_mask` Scatter + Step B + `S5a-DualCol` Leaf Solver!
        let run_scatter = if s9_active || s10_active {
            alive_cnt <= 56
        } else if theta0 == 2 {
            alive_cnt <= 48
        } else {
            alive_cnt <= 64 && (alive_cnt <= 32 || *budget <= 5)
        };
        if run_scatter {
            let mut alive_sites = Prefix::<u32, 64>::new();
            if use_dirty {
                state.u_alive_dirty.for_each_word(|wi| {
                    let mut bits = unsafe { *state.u_alive.get_unchecked(wi) };
                    let base = wi << 6;
                    while bits != 0 {
                        alive_sites.push((base + (bits.trailing_zeros() as usize)) as u32);
                        bits &= bits - 1;
                    }
                });
            } else {
                for wi in 0..nw {
                    let mut bits = unsafe { *state.u_alive.get_unchecked(wi) };
                    let base = wi << 6;
                    while bits != 0 {
                        alive_sites.push((base + (bits.trailing_zeros() as usize)) as u32);
                        bits &= bits - 1;
                    }
                }
            }
            let exact_wt = s9_active || s10_active;
            return run_unified_scatter_s5a::<ENABLE_S5A>(
                code,
                state,
                &alive_sites,
                wt,
                budget,
                self.use_coset,
                exact_wt,
            );
        }

        PruneDecision::Continue
    }
}

macro_rules! phase_kernel {
    ($tier:literal, $($tf:tt)*) => {
        $($tf)*
        #[cold]
        #[inline(never)]
        #[allow(clippy::too_many_arguments, unused_unsafe)]
        pub(super) unsafe fn run_s9_s10_phase1(
            code: &CsrCode,
            state: &mut SearchState,
            s9_active: bool,
            s10_active: bool,
            budget: &usize,
            block_off: &[u16],
            block_size: &mut [u16],
            alive_cnt_io: &mut usize,
        ) -> PruneDecision {
            let mut alive_cnt = *alive_cnt_io;
            let mut s10_done: u64 = 0;
            let phase1_res: PruneDecision = 'phase1: {
                for pass in 0..4 {
                    let prev_alive = alive_cnt;
                    let mut changed = false;

                    // S9: 1-Pass Block-Hit Scatter on `state.s5_check_mask` (#63 #2)!
                    if s9_active {
                        state.s5_touched.clear();
                        for idx in 0..state.s9_touched.len() {
                            let q = unsafe { *state.s9_touched.get_unchecked(idx) } as usize;
                            let bk = unsafe { *state.s9_block_of.get_unchecked(q) };
                            if bk == 0xFF {
                                continue;
                            }
                            let bbit = 1u64 << bk;
                            if code.single_word_checks {
                                for &packed in code.vc_packed(q) {
                                    let c = (packed >> 6) as usize;
                                    let prev = unsafe { *state.s5_check_mask.get_unchecked(c) };
                                    if prev == 0 {
                                        state.s5_touched.push(c as u32);
                                    }
                                    unsafe {
                                        *state.s5_check_mask.get_unchecked_mut(c) = prev | bbit;
                                    }
                                }
                            } else {
                                for &c_u32 in code.vc(q) {
                                    let c = c_u32 as usize;
                                    let prev = unsafe { *state.s5_check_mask.get_unchecked(c) };
                                    if prev == 0 {
                                        state.s5_touched.push(c_u32);
                                    }
                                    unsafe {
                                        *state.s5_check_mask.get_unchecked_mut(c) = prev | bbit;
                                    }
                                }
                            }
                        }

                        // Wave 5 Pillar 1: scan L1-resident `&state.ids[..state.unsat_count]` for untouched `mask == 0`!
                        let unsat_cnt = state.unsat_count;
                        for idx in 0..unsat_cnt {
                            let row = unsafe { *state.ids.get_unchecked(idx) } as usize;
                            if unsafe { *state.s5_check_mask.get_unchecked(row) } == 0 {
                                break 'phase1 PruneDecision::Prune(PruneReason::Packing);
                            }
                        }

                        // Consume `state.s5_touched`, clearing `s5_check_mask[c] = 0` on the fly!
                        let tlen = state.s5_touched.len();
                        for ti in 0..tlen {
                            let c = unsafe { *state.s5_touched.get_unchecked(ti) } as usize;
                            let hit = unsafe { *state.s5_check_mask.get_unchecked(c) };
                            unsafe {
                                *state.s5_check_mask.get_unchecked_mut(c) = 0;
                            }
                            let hcnt = hit.count_ones();
                            if hcnt >= 3 {
                                continue;
                            }
                            let odd = state.unsatisfied(c);
                            if hcnt == 1 {
                                let k = hit.trailing_zeros() as usize;
                                if odd {
                                    // S9.1: retain only q in block k present in check c!
                                    let bs = block_off[k] as usize;
                                    let be = block_off[k + 1] as usize;
                                    for si in bs..be {
                                        let q =
                                            unsafe { *state.s9_touched.get_unchecked(si) } as usize;
                                        if unsafe { *state.s9_block_of.get_unchecked(q) } == k as u8
                                            && !check_contains_site(code, c, q)
                                        {
                                            if !remove_alive_site(
                                                state,
                                                q,
                                                &mut alive_cnt,
                                                true,
                                                block_size,
                                            ) {
                                                break 'phase1 PruneDecision::Prune(
                                                    PruneReason::Packing,
                                                );
                                            }
                                            changed = true;
                                        }
                                    }
                                } else {
                                    // S9.2 (#84 #5): direct `code.hr(c)` scan (6-8 L1 loads, 0 binary_search!).
                                    for &q_u32 in code.hr(c) {
                                        let q = q_u32 as usize;
                                        if unsafe { *state.s9_block_of.get_unchecked(q) } == k as u8
                                        {
                                            if !remove_alive_site(
                                                state,
                                                q,
                                                &mut alive_cnt,
                                                true,
                                                block_size,
                                            ) {
                                                break 'phase1 PruneDecision::Prune(
                                                    PruneReason::Packing,
                                                );
                                            }
                                            changed = true;
                                        }
                                    }
                                }
                            } else if hcnt == 2 && !odd {
                                // S9.3 (#84 #5 + Cond S9-3): count live c1, c2 in ONE direct `code.hr(c)` scan!
                                let k1 = hit.trailing_zeros() as usize;
                                let k2 = (hit & (hit - 1)).trailing_zeros() as usize;
                                let k1_u8 = k1 as u8;
                                let k2_u8 = k2 as u8;
                                let mut c1 = 0u16;
                                let mut c2 = 0u16;
                                for &q_u32 in code.hr(c) {
                                    let bk =
                                        unsafe { *state.s9_block_of.get_unchecked(q_u32 as usize) };
                                    if bk == k1_u8 {
                                        c1 += 1;
                                    } else if bk == k2_u8 {
                                        c2 += 1;
                                    }
                                }
                                if c1 == 0 && c2 == 0 {
                                    continue;
                                }
                                if c1 == 0 {
                                    // Cond S9-3 fallback to S9.2 on k2 (direct `hr(c)` scan)!
                                    for &q_u32 in code.hr(c) {
                                        let q = q_u32 as usize;
                                        if unsafe { *state.s9_block_of.get_unchecked(q) } == k2_u8 {
                                            if !remove_alive_site(
                                                state,
                                                q,
                                                &mut alive_cnt,
                                                true,
                                                block_size,
                                            ) {
                                                break 'phase1 PruneDecision::Prune(
                                                    PruneReason::Packing,
                                                );
                                            }
                                            changed = true;
                                        }
                                    }
                                } else if c2 == 0 {
                                    // Cond S9-3 fallback to S9.2 on k1 (direct `hr(c)` scan)!
                                    for &q_u32 in code.hr(c) {
                                        let q = q_u32 as usize;
                                        if unsafe { *state.s9_block_of.get_unchecked(q) } == k1_u8 {
                                            if !remove_alive_site(
                                                state,
                                                q,
                                                &mut alive_cnt,
                                                true,
                                                block_size,
                                            ) {
                                                break 'phase1 PruneDecision::Prune(
                                                    PruneReason::Packing,
                                                );
                                            }
                                            changed = true;
                                        }
                                    }
                                } else {
                                    // Save full1, full2 BEFORE mutating either block!
                                    let full1 = c1 == block_size[k1];
                                    let full2 = c2 == block_size[k2];
                                    if full1 {
                                        let (b2s, b2e) =
                                            (block_off[k2] as usize, block_off[k2 + 1] as usize);
                                        for si in b2s..b2e {
                                            let q = unsafe { *state.s9_touched.get_unchecked(si) }
                                                as usize;
                                            if unsafe { *state.s9_block_of.get_unchecked(q) }
                                                == k2_u8
                                                && !check_contains_site(code, c, q)
                                            {
                                                if !remove_alive_site(
                                                    state,
                                                    q,
                                                    &mut alive_cnt,
                                                    true,
                                                    block_size,
                                                ) {
                                                    break 'phase1 PruneDecision::Prune(
                                                        PruneReason::Packing,
                                                    );
                                                }
                                                changed = true;
                                            }
                                        }
                                    }
                                    if full2 {
                                        let (b1s, b1e) =
                                            (block_off[k1] as usize, block_off[k1 + 1] as usize);
                                        for si in b1s..b1e {
                                            let q = unsafe { *state.s9_touched.get_unchecked(si) }
                                                as usize;
                                            if unsafe { *state.s9_block_of.get_unchecked(q) }
                                                == k1_u8
                                                && !check_contains_site(code, c, q)
                                            {
                                                if !remove_alive_site(
                                                    state,
                                                    q,
                                                    &mut alive_cnt,
                                                    true,
                                                    block_size,
                                                ) {
                                                    break 'phase1 PruneDecision::Prune(
                                                        PruneReason::Packing,
                                                    );
                                                }
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        state.s5_touched.clear();
                    }

                    // S10: Complementary-Slackness Repair Conservation (`CS-3a` & `CS-3b`, Cond S10-1)!
                    if s10_active && !state.even_repairs.is_empty() {
                        let rlen = state.even_repairs.len();
                        for ri in 0..rlen {
                            if ri < 64 && (s10_done & (1u64 << ri)) != 0 {
                                continue;
                            }
                            let (j_u32, v_u32) =
                                unsafe { *state.even_repairs.get_unchecked(ri) };
                            let j = j_u32 as usize;
                            let v = v_u32 as usize;
                            let v_alive = ((unsafe { *state.u_alive.get_unchecked(v >> 6) }
                                >> (v & 63))
                                & 1)
                                != 0;
                            if !v_alive {
                                // CS-3a: v_t not in u_alive => clear all u in A_j \ {v_t} and mark done!
                                if ri < 64 {
                                    s10_done |= 1u64 << ri;
                                }
                                for &u_u32 in code.hr(j) {
                                    let u = u_u32 as usize;
                                    if u != v
                                        && ((unsafe { *state.u_alive.get_unchecked(u >> 6) }
                                            >> (u & 63))
                                            & 1)
                                            != 0
                                    {
                                        if !remove_alive_site(
                                            state,
                                            u,
                                            &mut alive_cnt,
                                            s9_active,
                                            block_size,
                                        ) {
                                            break 'phase1 PruneDecision::Prune(
                                                PruneReason::Fractional,
                                            );
                                        }
                                        changed = true;
                                    }
                                }
                            } else {
                                // CS-3b (Cond S10-1: skip u == v!): if no other u in A_j is alive, clear v!
                                let mut other_alive = false;
                                for &u_u32 in code.hr(j) {
                                    let u = u_u32 as usize;
                                    if u != v
                                        && ((unsafe { *state.u_alive.get_unchecked(u >> 6) }
                                            >> (u & 63))
                                            & 1)
                                            != 0
                                    {
                                        other_alive = true;
                                        break;
                                    }
                                }
                                if !other_alive {
                                    if ri < 64 {
                                        s10_done |= 1u64 << ri;
                                    }
                                    if !remove_alive_site(
                                        state,
                                        v,
                                        &mut alive_cnt,
                                        s9_active,
                                        block_size,
                                    ) {
                                        break 'phase1 PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                    changed = true;
                                }
                            }
                        }
                    }

                    if alive_cnt < *budget {
                        break 'phase1 PruneDecision::Prune(PruneReason::Fractional);
                    }
                    if !changed || (pass >= 1 && prev_alive - alive_cnt < 2) {
                        break;
                    }
                }
                PruneDecision::Continue
            };

            // Unconditional leak-proof cleanup of `s9_block_of` & `s5_check_mask` (#63 #3)!
            if s9_active {
                for &q_u32 in &state.s9_touched {
                    unsafe {
                        *state.s9_block_of.get_unchecked_mut(q_u32 as usize) = 0xFF;
                    }
                }
                state.s9_touched.clear();
            }
            for &c_u32 in &state.s5_touched {
                unsafe {
                    *state.s5_check_mask.get_unchecked_mut(c_u32 as usize) = 0;
                }
            }
            state.s5_touched.clear();

            *alive_cnt_io = alive_cnt;
            phase1_res
        }
    };
}

stage_tiers!(combo_kernel, scatter_kernel, ea_kernel, phase_kernel);

#[cfg(test)]
mod stage2_tests {
    use super::*;
    use crate::protocols::w25_lift4::checked_tiers;
    use crate::protocols::w27_shortforest::make_x_code;
    use crate::simd::IsaLevel;

    fn seed(code: &CsrCode, s: &mut SearchState, isa: IsaLevel, mask: u64) {
        s.isa_level = isa;
        s.block_site(code, 2);
        s.flip_add(code, 2, false);

        s.ids = vec![0; code.m].into();
        let mut used = 0;
        for r in 0..code.m {
            if s.unsatisfied(r) {
                s.ids[used] = r as _;
                used += 1;
            }
        }
        s.unsat_count = used;

        s.u_alive = vec![mask].into();
        s.u_alive_dirty = crate::state::DirtyMask::ZERO;
        s.u_alive_dirty.mark(0);
        s.u_alive_count = mask.count_ones() as usize;
        s.u_alive_valid = true;
        s.s5_check_mask = vec![0; code.m].into();
        s.s5_scratch_words = vec![0; code.n_words].into();
        s.s9_block_of = vec![0xff; code.n].into();
        s.ea_acc = vec![0; code.m].into();
        s.cold.ea_dsu_id = vec![0; code.n].into();
        s.pack_tight_len = 0;
        s.used_bitboard_d2 = false;
        s.d4_valid = false;
    }

    fn same_decision(a: PruneDecision, b: PruneDecision) {
        match (a, b) {
            (PruneDecision::Continue, PruneDecision::Continue) => {}
            (PruneDecision::Prune(a), PruneDecision::Prune(b)) => {
                assert_eq!(core::mem::discriminant(&a), core::mem::discriminant(&b));
            }
            (PruneDecision::Witness(a), PruneDecision::Witness(b)) => {
                assert_eq!(a.weight, b.weight);
                assert_eq!(a.support, b.support);
            }
            _ => panic!("different prune decisions"),
        }
    }

    fn same_state(a: &SearchState, b: &SearchState) {
        macro_rules! fields {
            ($($f:ident),+ $(,)?) => {
                $(assert!(a.$f == b.$f, stringify!($f));)+
            };
        }
        fields!(
            u_alive,
            u_alive_dirty,
            u_alive_count,
            u_alive_valid,
            ea_acc,
            ea_best_check,
            ea_ev1_q,
            ea_ev2_checks,
            s5_check_mask,
            s5_touched,
            s5_scratch_words,
            s9_block_of,
            s9_touched,
            block_trail,
            selected_list,
            s1_need_full_scan,
            syndrome,
            ids,
            unsat_count,
            free_mask,
            bad,
            sw,
        );
        assert_eq!(a.selected.words(), b.selected.words());
        assert_eq!(a.cold.ea_dsu_tag, b.cold.ea_dsu_tag);
        assert!(a.cold.ea_dsu_id == b.cold.ea_dsu_id);
        assert!(a.cold.ea_dsu_verts == b.cold.ea_dsu_verts);
        assert!(a.cold.ea_dsu_parent == b.cold.ea_dsu_parent);
        assert!(a.cold.ea_dsu_head == b.cold.ea_dsu_head);
        assert!(a.cold.ea_dsu_next == b.cold.ea_dsu_next);
        assert!(a.cold.ea_dsu_comp == b.cold.ea_dsu_comp);
    }

    fn exercise(
        mode: usize,
        code: &CsrCode,
        s: &mut SearchState,
    ) -> (PruneDecision, usize, usize, Option<usize>, usize) {
        let sites: Vec<u32> = (0..code.n)
            .filter(|&q| s.u_alive[0] >> q & 1 != 0)
            .map(|q| q as u32)
            .collect();
        let mut wt = 1;
        let mut budget = if mode == 2 { 1 } else { 4 };
        let mut alive = sites.len();
        let mut forced = None;

        let decision = match mode {
            0 => {
                let (d, f, n) = run_w9_ea_comp(code, s, budget, false, false, true, alive);
                forced = f;
                alive = n;
                d
            }
            1 | 2 => run_unified_scatter_s5a::<true>(
                code,
                s,
                &sites,
                &mut wt,
                &mut budget,
                false,
                mode == 1,
            ),
            3 => run_unified_scatter_s5a::<false>(
                code,
                s,
                &sites,
                &mut wt,
                &mut budget,
                false,
                false,
            ),
            4 | 5 => {
                let s9 = mode == 4;
                let mut off = Prefix::<u16, 65>::new();
                let mut size = Prefix::<u16, 64>::new();
                if s9 {
                    budget = 2;
                    for &q in &[0u32, 1, 3, 4, 5] {
                        s.s9_touched.push(q);
                        s.s9_block_of[q as usize] = u8::from(q >= 3);
                    }
                    for x in [0, 2, 5] {
                        off.push(x);
                    }
                    size.push(2);
                    size.push(3);
                }
                s.even_repairs.push((1, 3));
                unsafe {
                    stage_call!(
                        s.isa_level,
                        run_s9_s10_phase1(code, s, s9, true, &budget, &off, &mut size, &mut alive)
                    )
                }
            }
            _ => {
                let p = S4aProtocol::<true, false>::with_wave9(false, true, mode == 7);
                let unsat = s.unsat_count;
                p.post_bound(code, s, &mut wt, &mut budget, unsat)
            }
        };
        (decision, wt, budget, forced, alive)
    }

    #[test]
    fn tiers_match_at_stage2_exits() {
        let code = make_x_code(
            20,
            &[],
            &[vec![0, 1, 2], vec![1, 3], vec![4, 5], vec![5, 6]],
        );
        assert_eq!(code.n_words, 1);
        for isa in checked_tiers() {
            for mode in 0..8 {
                let mask = if mode == 2 {
                    ((1u64 << 20) - 1) & !4
                } else {
                    0b11_1011
                };
                let mut a = SearchState::new(&code, 20);
                let mut b = SearchState::new(&code, 20);
                seed(&code, &mut a, IsaLevel::Scalar, mask);
                seed(&code, &mut b, isa, mask);
                let (da, wa, ba, fa, na) = exercise(mode, &code, &mut a);
                let (db, wb, bb, fb, nb) = exercise(mode, &code, &mut b);
                same_decision(da, db);
                assert_eq!((wa, ba, fa, na), (wb, bb, fb, nb));
                same_state(&a, &b);
            }
        }
    }
}
