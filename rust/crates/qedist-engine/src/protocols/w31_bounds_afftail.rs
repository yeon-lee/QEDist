//! Wave 31b `W31b-B2` (`--w31-aff-tail` / `+w31afftail`):
//! Universal Complete-Core Affine-Cokernel Defect Tail (`B = 5..12`, `g4 <= 8`).
//!
//! Converged #1 tail recommendation from Astra-BB §4 & Astra-LP §4 across ALL 4 families
//! (BB, LP, PP, `|Aut|=1`):
//! 1. Partitions alive domain `A = F ∩ u_alive` (or `F`) under certified `D4`/`D2` dual (`g4 in 0..=8`)
//!    into the **complete** zero-cost core `C = { q in A : rc4[q] == 0 }` (`1 <= |C| <= 256`; never
//!    truncated -> defers cleanly if `|C| > 256`!) and positive-cost defects `O = { q in A : 1 <= rc4[q] <= g4 }`.
//! 2. Computes the exact sorted-cost defect cap `D = max{ d <= min(B_eff, |O|) : sum_{i<d} c_{(i)} <= g4 }`.
//!    Gates `D <= 4` (defers cleanly if `D > 4`).
//! 3. Factors the **complete** matrix `H_C` via ascending-bitscan upper-triangular column echelon
//!    over full `0..m` (keeping zero rows `c ∩ C == ∅` intact in cokernel residuals!). If
//!    `nu = dim(ker(H_C)) > 14`, defers cleanly.
//! 4. Computes unique canonical cokernel residuals `r(s)` and `r(H_q)` + exact particular lifts
//!    `L(s)`, `L(H_q)` in `F_2^{|C|}` (`[u64; 4]`).
//! 5. Matches ALL defect subsets `Y ⊆ O` of size `d in 0..=D` with `rc(Y) <= g4` and
//!    `r(H_Y) == r(s)` (`d = 0, 1, 2, 3, 4`), sweeping `L(s) ^ L(H_Y) ^ ker(H_C)` in Gray order
//!    under `gray_credits <= 16_384` (never false-pruning on credit/size deferral!).
//! 6. Accepts ANY weight `|X| = |X_C| + |Y| <= B_eff` satisfying `rc(Y) + 4*(B_eff - |X|) <= g4`
//!    and parity; checks `try_nontrivial_witness` directly (bumping `state.hom_dep_events` on
//!    trivial stabilizer hits and continuing).
//! - 100% pure portable Rust, deterministic (`nodes(T) == nodes(1)`, 5-ISA `gisa` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::a3::try_nontrivial_witness;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{SearchState, Witness};

const MAX_CORE: usize = 256;
const MAX_NU: usize = 14;
const MAX_M: usize = 4096;
const MAX_M_WORDS: usize = 64;
const MAX_D: usize = 4;
const MAX_DEFECTS_D2: usize = 256;
const MAX_DEFECTS_D3: usize = 96;
const MAX_DEFECTS_D4: usize = 64;
const MAX_PAIRS_D4: usize = 2048;
const GRAY_CREDITS_MAX: usize = 16_384;
const HASH_BUCKETS: usize = 512;
const HASH_MASK: usize = HASH_BUCKETS - 1;
const NIL16: u16 = u16::MAX;

#[inline(always)]
fn xor_words(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

#[inline(always)]
fn xor4(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
}

#[inline(always)]
fn popcnt4(a: [u64; 4]) -> usize {
    (a[0].count_ones() + a[1].count_ones() + a[2].count_ones() + a[3].count_ones()) as usize
}

/// 100% GF(2)-linear 64-bit fingerprint (`hash_words(a ^ b) == hash_words(a) ^ hash_words(b)`).
/// Required by `d = 2, 3, 4` XOR joins; `bucket_of` performs non-linear mixing on the final XOR.
#[inline(always)]
fn hash_words(words: &[u64]) -> u64 {
    let mut h = 0u64;
    for (i, &w) in words.iter().enumerate() {
        if w != 0 {
            let r1 = ((i * 17 + 5) & 63) as u32;
            let r2 = ((i * 31 + 19) & 63) as u32;
            h ^= w.rotate_left(r1) ^ (w.rotate_right(r2) & 0xAAAA_AAAA_AAAA_AAAAu64);
        }
    }
    h
}

#[inline(always)]
fn bucket_of(h: u64) -> usize {
    let z = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    ((z ^ (z >> 27)) as usize) & HASH_MASK
}

#[derive(Clone, Copy, Default)]
struct PairRec {
    hash: u64,
    i: u16,
    j: u16,
    rc: u8,
    next: u16,
}

struct AffTailScratch {
    core_sites: Vec<u16>,
    defects: Vec<(u16, u8)>,
    piv_for_row: Vec<u16>,
    piv_rows: Vec<u16>,
    piv_cols: Vec<Vec<u64>>,
    piv_combos: Vec<[u64; 4]>,
    ker_basis: Vec<[u64; 4]>,
    res_o: Vec<Vec<u64>>,
    res_hash_o: Vec<u64>,
    lift_o: Vec<[u64; 4]>,
    // Hash table for single defects (`d = 2, 3`).
    o_head: [u16; HASH_BUCKETS],
    o_next: Vec<u16>,
    // Hash table for defect pairs (`d = 4`).
    p_head: [u16; HASH_BUCKETS],
    p_recs: Vec<PairRec>,
    tmp_res: Vec<u64>,
}

impl Default for AffTailScratch {
    fn default() -> Self {
        Self {
            core_sites: Vec::with_capacity(MAX_CORE),
            defects: Vec::with_capacity(MAX_DEFECTS_D2),
            piv_for_row: Vec::new(),
            piv_rows: Vec::with_capacity(MAX_CORE),
            piv_cols: Vec::with_capacity(MAX_CORE),
            piv_combos: Vec::with_capacity(MAX_CORE),
            ker_basis: Vec::with_capacity(MAX_NU + 1),
            res_o: Vec::new(),
            res_hash_o: Vec::new(),
            lift_o: Vec::new(),
            o_head: [NIL16; HASH_BUCKETS],
            o_next: Vec::new(),
            p_head: [NIL16; HASH_BUCKETS],
            p_recs: Vec::new(),
            tmp_res: Vec::new(),
        }
    }
}

impl AffTailScratch {
    #[inline]
    fn reset_pivs(&mut self, m: usize) {
        for &r in &self.piv_rows {
            if (r as usize) < self.piv_for_row.len() {
                self.piv_for_row[r as usize] = NIL16;
            }
        }
        if self.piv_for_row.len() < m {
            self.piv_for_row.resize(m, NIL16);
        }
        self.piv_rows.clear();
        self.piv_cols.clear();
        self.piv_combos.clear();
        self.ker_basis.clear();
    }
}

thread_local! {
    static AFFTAIL_SCRATCH: RefCell<AffTailScratch> = RefCell::new(AffTailScratch::default());
}

/// Ascending-bitscan canonical reduction modulo upper-triangular `piv_cols`:
/// transforms `v` into its UNIQUE canonical cokernel residual `res(v)` and accumulates
/// the exact particular core lift `lift` (`H_C * lift ^ res(v) == v_orig`).
#[inline]
fn reduce_to_residual(
    v: &mut [u64],
    lift: &mut [u64; 4],
    piv_for_row: &[u16],
    piv_cols: &[Vec<u64>],
    piv_combos: &[[u64; 4]],
) {
    let m_len = piv_for_row.len();
    for wi in 0..v.len() {
        let mut mask = v[wi];
        let base = wi << 6;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let r = base + bit;
            if r < m_len {
                let pi = unsafe { *piv_for_row.get_unchecked(r) };
                if pi != NIL16 {
                    let pi = pi as usize;
                    xor_words(v, &piv_cols[pi]);
                    let pc = piv_combos[pi];
                    lift[0] ^= pc[0];
                    lift[1] ^= pc[1];
                    lift[2] ^= pc[2];
                    lift[3] ^= pc[3];
                    let cleared_lo = (1u64 << bit) | ((1u64 << bit) - 1);
                    mask = v[wi] & !cleared_lo;
                }
            }
        }
    }
}

enum SweepOutcome {
    Continue,
    Witness(Witness),
    Defer,
}

#[allow(clippy::too_many_arguments)]
fn gray_sweep_core(
    code: &CsrCode,
    state: &mut SearchState,
    core_sites: &[u16],
    ker_basis: &[[u64; 4]],
    base_lift: [u64; 4],
    defects: &[usize],
    defect_rc: usize,
    wt: usize,
    b_eff: usize,
    g4: usize,
    exact_wt_only: bool,
    credits: &mut usize,
) -> SweepOutcome {
    let nu = ker_basis.len();
    let total_steps = 1usize << nu;
    if *credits < total_steps {
        return SweepOutcome::Defer;
    }
    *credits -= total_steps;

    let d_len = defects.len();
    let max_c_wt = b_eff - d_len;
    let even_code = code.parity.even;
    let mut cur = base_lift;
    let mut cand = [0usize; 16];

    for step in 0..total_steps {
        if step > 0 {
            let bit = step.trailing_zeros() as usize;
            let kb = unsafe { *ker_basis.get_unchecked(bit) };
            cur = xor4(cur, kb);
        }
        let c_wt = popcnt4(cur);
        if c_wt > max_c_wt {
            continue;
        }
        let tot_wt = c_wt + d_len;
        if tot_wt == 0 {
            continue;
        }
        if exact_wt_only && tot_wt != b_eff {
            continue;
        }
        if even_code && ((wt + tot_wt) & 1) != 0 {
            continue;
        }
        if defect_rc + 4 * (b_eff - tot_wt) > g4 {
            continue;
        }

        // Reconstruct exact physical support `X_C ⊔ Y`.
        let mut pos = 0usize;
        for wi in 0..4 {
            let mut bits = cur[wi];
            let base = wi << 6;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                cand[pos] = core_sites[base + b] as usize;
                pos += 1;
            }
        }
        for &q in defects {
            cand[pos] = q;
            pos += 1;
        }
        debug_assert_eq!(pos, tot_wt);

        if let Some(wit) = try_nontrivial_witness(code, state, &cand[..pos]) {
            return SweepOutcome::Witness(wit);
        }
        state.hom_dep_events = state.hom_dep_events.wrapping_add(1);
    }

    SweepOutcome::Continue
}

/// Entry point for `W31b-B2` (`--w31-aff-tail` / `+w31afftail`) at `budget in 5..=12` in `post_bound_inner`.
pub fn solve_w31_aff_tail(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
) -> PruneDecision {
    if state.sw == 0
        || code.n == 0
        || code.m == 0
        || code.n > u16::MAX as usize
        || code.m > MAX_M
        || code.m_words > MAX_M_WORDS
    {
        return PruneDecision::Continue;
    }
    let mismatch = code.parity.even && ((wt ^ budget) & 1) != 0;
    if mismatch && (budget == 0 || state.s12_exact_wt) {
        return PruneDecision::Prune(PruneReason::Even);
    }
    let b_eff = budget - usize::from(mismatch);
    if !(5..=12).contains(&b_eff) {
        return PruneDecision::Continue;
    }

    let nw = code.n_words;
    let mw = code.m_words;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;

    // Require certified `D4` (with `d4_pure_row_h || u_alive_valid`) or `D2` dual with `g4 in 0..=8`.
    let (is_d4, g4_i64, exact_wt_only) = if state.d4_valid
        && state.d4_scratch.total >= 0
        && state.d4_scratch.b0.len() >= nw
        && state.d4_scratch.b1.len() >= nw
        && state.d4_scratch.b2.len() >= nw
        && (state.d4_pure_row_h || use_u_alive)
    {
        let g4 = 4 * (b_eff as i64) - state.d4_scratch.total;
        if g4 < 0 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        if g4 > 8 {
            return PruneDecision::Continue;
        }
        let exact = (!mismatch && state.s12_exact_wt) || g4 <= 3;
        (true, g4, exact)
    } else if state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0
        && state.load_ge1.len() >= nw
        && state.load_ge2.len() >= nw
    {
        let g4 = 4 * (b_eff as i64) - 2 * state.completion_total;
        if g4 < 0 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        if g4 > 8 {
            return PruneDecision::Continue;
        }
        let exact = g4 <= 3;
        (false, g4, exact)
    } else {
        return PruneDecision::Continue;
    };
    let g4 = g4_i64 as usize;

    AFFTAIL_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.core_sites.clear();
        sc.defects.clear();

        // 1. Partition alive domain `A` into COMPLETE zero-cost core `C` (`rc4 == 0`) & defects `O`.
        for w in 0..nw {
            let mut bits = if use_u_alive {
                state.free_mask[w] & state.u_alive[w]
            } else {
                state.free_mask[w]
            };
            if bits == 0 {
                continue;
            }
            let base = w << 6;
            if is_d4 {
                let b0 = state.d4_scratch.b0[w];
                let b1 = state.d4_scratch.b1[w];
                let b2 = state.d4_scratch.b2[w];
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l4 = (((b2 >> bit) & 1) << 2)
                        | (((b1 >> bit) & 1) << 1)
                        | ((b0 >> bit) & 1);
                    let r = 4u8.saturating_sub(l4 as u8) as usize;
                    if r == 0 {
                        if sc.core_sites.len() >= MAX_CORE {
                            // Catch W31b-3b: NEVER truncate `C` or demote into `O`!
                            return PruneDecision::Continue;
                        }
                        sc.core_sites.push(q as u16);
                    } else if r <= g4 {
                        sc.defects.push((q as u16, r as u8));
                    }
                }
            } else {
                let g1 = state.load_ge1[w];
                let g2 = state.load_ge2[w];
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l2 = ((g1 >> bit) & 1) + ((g2 >> bit) & 1);
                    let r = 4u8.saturating_sub((l2 * 2) as u8) as usize;
                    if r == 0 {
                        if sc.core_sites.len() >= MAX_CORE {
                            return PruneDecision::Continue;
                        }
                        sc.core_sites.push(q as u16);
                    } else if r <= g4 {
                        sc.defects.push((q as u16, r as u8));
                    }
                }
            }
        }

        if sc.core_sites.is_empty() {
            return PruneDecision::Continue;
        }
        sc.defects.sort_unstable_by_key(|&(q, r)| (r, q));

        // 2. Exact sorted-cost defect cap `D = max{ d <= min(b_eff, |O|) : sum_{i<d} c_{(i)} <= g4 }`.
        let mut d_cap = 0usize;
        let mut rc_acc = 0usize;
        for &(_, r) in &sc.defects {
            if d_cap >= b_eff || rc_acc + (r as usize) > g4 {
                break;
            }
            rc_acc += r as usize;
            d_cap += 1;
        }
        if d_cap > MAX_D {
            return PruneDecision::Continue;
        }
        let n_o = sc.defects.len();
        if (d_cap >= 2 && n_o > MAX_DEFECTS_D2)
            || (d_cap >= 3 && n_o > MAX_DEFECTS_D3)
            || (d_cap == 4 && n_o > MAX_DEFECTS_D4)
        {
            return PruneDecision::Continue;
        }

        // 3. Ascending-bitscan upper-triangular column echelon of complete `H_C` over full `0..m`.
        sc.reset_pivs(code.m);
        for ci in 0..sc.core_sites.len() {
            let q = sc.core_sites[ci] as usize;
            let mut col = vec![0u64; mw];
            for &r_u32 in code.vc(q) {
                let r = r_u32 as usize;
                col[r >> 6] |= 1u64 << (r & 63);
            }
            let mut combo = [0u64; 4];
            combo[ci >> 6] = 1u64 << (ci & 63);

            // Reduce `col` by scanning set bits in ascending order until the first missing pivot row!
            let mut inserted = false;
            'echelon: for wi in 0..mw {
                let mut mask = col[wi];
                let base = wi << 6;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let r = base + bit;
                    let pi = sc.piv_for_row[r];
                    if pi != NIL16 {
                        let pi = pi as usize;
                        xor_words(&mut col, &sc.piv_cols[pi]);
                        combo = xor4(combo, sc.piv_combos[pi]);
                        let cleared_lo = (1u64 << bit) | ((1u64 << bit) - 1);
                        mask = col[wi] & !cleared_lo;
                    } else {
                        let new_pi = sc.piv_cols.len() as u16;
                        sc.piv_for_row[r] = new_pi;
                        sc.piv_rows.push(r as u16);
                        sc.piv_cols.push(col);
                        sc.piv_combos.push(combo);
                        inserted = true;
                        break 'echelon;
                    }
                }
            }
            if !inserted {
                if sc.ker_basis.len() >= MAX_NU {
                    return PruneDecision::Continue;
                }
                sc.ker_basis.push(combo);
            }
        }

        // 4. Compute canonical cokernel residual `(res_s, lift_s)` for current syndrome.
        let mut res_s = state.syndrome[..mw].to_vec();
        let mut lift_s = [0u64; 4];
        reduce_to_residual(
            &mut res_s,
            &mut lift_s,
            &sc.piv_for_row,
            &sc.piv_cols,
            &sc.piv_combos,
        );
        let res_s_hash = hash_words(&res_s);
        let res_s_zero = res_s.iter().all(|&w| w == 0);

        let mut credits = GRAY_CREDITS_MAX;

        // d = 0: pure zero-cost core completions (`Y = ∅`).
        if res_s_zero {
            match gray_sweep_core(
                code,
                state,
                &sc.core_sites,
                &sc.ker_basis,
                lift_s,
                &[],
                0,
                wt,
                b_eff,
                g4,
                exact_wt_only,
                &mut credits,
            ) {
                SweepOutcome::Witness(w) => return PruneDecision::Witness(w),
                SweepOutcome::Defer => return PruneDecision::Continue,
                SweepOutcome::Continue => {}
            }
        }

        if d_cap == 0 || n_o == 0 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        // Compute canonical cokernel residuals & lifts for all defects `O`.
        sc.res_o.clear();
        sc.res_hash_o.clear();
        sc.lift_o.clear();
        sc.o_head.fill(NIL16);
        sc.o_next.resize(n_o, NIL16);

        for i in 0..n_o {
            let q = sc.defects[i].0 as usize;
            let mut col = vec![0u64; mw];
            for &r_u32 in code.vc(q) {
                let r = r_u32 as usize;
                col[r >> 6] |= 1u64 << (r & 63);
            }
            let mut lift = [0u64; 4];
            reduce_to_residual(
                &mut col,
                &mut lift,
                &sc.piv_for_row,
                &sc.piv_cols,
                &sc.piv_combos,
            );
            let h = hash_words(&col);
            let b = bucket_of(h);
            sc.o_next[i] = sc.o_head[b];
            sc.o_head[b] = i as u16;
            sc.res_o.push(col);
            sc.res_hash_o.push(h);
            sc.lift_o.push(lift);
        }

        // d = 1: single defect `Y = {O[i]}`.
        {
            let mut cur = sc.o_head[bucket_of(res_s_hash)];
            while cur != NIL16 {
                let i = cur as usize;
                cur = sc.o_next[i];
                if sc.res_hash_o[i] == res_s_hash && sc.res_o[i] == res_s {
                    let (q_u16, rc) = sc.defects[i];
                    match gray_sweep_core(
                        code,
                        state,
                        &sc.core_sites,
                        &sc.ker_basis,
                        xor4(lift_s, sc.lift_o[i]),
                        &[q_u16 as usize],
                        rc as usize,
                        wt,
                        b_eff,
                        g4,
                        exact_wt_only,
                        &mut credits,
                    ) {
                        SweepOutcome::Witness(w) => return PruneDecision::Witness(w),
                        SweepOutcome::Defer => return PruneDecision::Continue,
                        SweepOutcome::Continue => {}
                    }
                }
            }
        }
        if d_cap == 1 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        // d = 2: defect pair `Y = {O[i], O[j]}` (`i < j`, hash lookup on `res_s ^ res_o[j]`).
        sc.tmp_res.resize(mw, 0);
        for j in 1..n_o {
            let (qj, rcj) = sc.defects[j];
            let target_h = res_s_hash ^ sc.res_hash_o[j];
            let mut cur = sc.o_head[bucket_of(target_h)];
            while cur != NIL16 {
                let i = cur as usize;
                cur = sc.o_next[i];
                if i >= j {
                    continue;
                }
                let (qi, rci) = sc.defects[i];
                let rc_sum = (rci as usize) + (rcj as usize);
                if rc_sum > g4 || sc.res_hash_o[i] != target_h {
                    continue;
                }
                let mut eq = true;
                for w in 0..mw {
                    if (sc.res_o[i][w] ^ sc.res_o[j][w]) != res_s[w] {
                        eq = false;
                        break;
                    }
                }
                if eq {
                    let base_l = xor4(lift_s, xor4(sc.lift_o[i], sc.lift_o[j]));
                    match gray_sweep_core(
                        code,
                        state,
                        &sc.core_sites,
                        &sc.ker_basis,
                        base_l,
                        &[qi as usize, qj as usize],
                        rc_sum,
                        wt,
                        b_eff,
                        g4,
                        exact_wt_only,
                        &mut credits,
                    ) {
                        SweepOutcome::Witness(w) => return PruneDecision::Witness(w),
                        SweepOutcome::Defer => return PruneDecision::Continue,
                        SweepOutcome::Continue => {}
                    }
                }
            }
        }
        if d_cap == 2 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        // d = 3: ordered `2 + 1` join (`i < j < k`).
        for i in 0..n_o {
            let (qi, rci) = sc.defects[i];
            if (rci as usize) + 2 > g4 {
                break;
            }
            for j in (i + 1)..n_o {
                let (qj, rcj) = sc.defects[j];
                let rcij = (rci as usize) + (rcj as usize);
                if rcij + 1 > g4 {
                    break;
                }
                let target_h = res_s_hash ^ sc.res_hash_o[i] ^ sc.res_hash_o[j];
                let mut cur = sc.o_head[bucket_of(target_h)];
                while cur != NIL16 {
                    let k = cur as usize;
                    cur = sc.o_next[k];
                    if k <= j {
                        continue;
                    }
                    let (qk, rck) = sc.defects[k];
                    let rc_sum = rcij + (rck as usize);
                    if rc_sum > g4 || sc.res_hash_o[k] != target_h {
                        continue;
                    }
                    let mut eq = true;
                    for w in 0..mw {
                        if (sc.res_o[i][w] ^ sc.res_o[j][w] ^ sc.res_o[k][w]) != res_s[w] {
                            eq = false;
                            break;
                        }
                    }
                    if eq {
                        let base_l = xor4(
                            lift_s,
                            xor4(sc.lift_o[i], xor4(sc.lift_o[j], sc.lift_o[k])),
                        );
                        match gray_sweep_core(
                            code,
                            state,
                            &sc.core_sites,
                            &sc.ker_basis,
                            base_l,
                            &[qi as usize, qj as usize, qk as usize],
                            rc_sum,
                            wt,
                            b_eff,
                            g4,
                            exact_wt_only,
                            &mut credits,
                        ) {
                            SweepOutcome::Witness(w) => return PruneDecision::Witness(w),
                            SweepOutcome::Defer => return PruneDecision::Continue,
                            SweepOutcome::Continue => {}
                        }
                    }
                }
            }
        }
        if d_cap == 3 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        // d = 4: ordered `2 + 2` join (`i < j < k < l`), bounded by `MAX_PAIRS_D4`.
        sc.p_head.fill(NIL16);
        sc.p_recs.clear();
        for i in 0..n_o {
            let rci = sc.defects[i].1 as usize;
            if rci + 3 > g4 {
                break;
            }
            for j in (i + 1)..n_o {
                let rcj = sc.defects[j].1 as usize;
                let rcij = rci + rcj;
                if rcij + 2 > g4 {
                    break;
                }
                if sc.p_recs.len() >= MAX_PAIRS_D4 {
                    return PruneDecision::Continue;
                }
                let h = sc.res_hash_o[i] ^ sc.res_hash_o[j];
                let b = bucket_of(h);
                let idx = sc.p_recs.len() as u16;
                sc.p_recs.push(PairRec {
                    hash: h,
                    i: i as u16,
                    j: j as u16,
                    rc: rcij as u8,
                    next: sc.p_head[b],
                });
                sc.p_head[b] = idx;
            }
        }
        for k in 2..n_o {
            let (qk, rck) = sc.defects[k];
            for l in (k + 1)..n_o {
                let (ql, rcl) = sc.defects[l];
                let rckl = (rck as usize) + (rcl as usize);
                if rckl + 2 > g4 {
                    break;
                }
                let target_h = res_s_hash ^ sc.res_hash_o[k] ^ sc.res_hash_o[l];
                let mut cur = sc.p_head[bucket_of(target_h)];
                while cur != NIL16 {
                    let rec = sc.p_recs[cur as usize];
                    cur = rec.next;
                    let i = rec.i as usize;
                    let j = rec.j as usize;
                    if j >= k {
                        continue;
                    }
                    let rc_sum = (rec.rc as usize) + rckl;
                    if rc_sum > g4 || rec.hash != target_h {
                        continue;
                    }
                    let mut eq = true;
                    for w in 0..mw {
                        if (sc.res_o[i][w] ^ sc.res_o[j][w] ^ sc.res_o[k][w] ^ sc.res_o[l][w])
                            != res_s[w]
                        {
                            eq = false;
                            break;
                        }
                    }
                    if eq {
                        let qi = sc.defects[i].0 as usize;
                        let qj = sc.defects[j].0 as usize;
                        let base_l = xor4(
                            lift_s,
                            xor4(
                                xor4(sc.lift_o[i], sc.lift_o[j]),
                                xor4(sc.lift_o[k], sc.lift_o[l]),
                            ),
                        );
                        match gray_sweep_core(
                            code,
                            state,
                            &sc.core_sites,
                            &sc.ker_basis,
                            base_l,
                            &[qi, qj, qk as usize, ql as usize],
                            rc_sum,
                            wt,
                            b_eff,
                            g4,
                            exact_wt_only,
                            &mut credits,
                        ) {
                            SweepOutcome::Witness(w) => return PruneDecision::Witness(w),
                            SweepOutcome::Defer => return PruneDecision::Continue,
                            SweepOutcome::Continue => {}
                        }
                    }
                }
            }
        }

        PruneDecision::Prune(PruneReason::Fractional)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocols::a3::flip_syndrome_only;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_code(n: usize, rows: &[&[usize]], stabs: &[&[usize]]) -> CsrCode {
        let prob = SectorProblem {
            label: "w31_afftail_test".to_string(),
            sector: Sector::Z,
            n,
            checks: rows.iter().map(|r| BitVec::from_support(n, r).unwrap()).collect(),
            stabilizers: stabs
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn afftail_finds_d2_defect_witness_and_prunes_infeasible_with_zero_rows() {
        // 6-site valid-prefix / valid-price exact regression test (Astra Batch C counterexample):
        // Sites r=0 (selected), free x_0..x_4 = sites 1..=5; 5 checks {0, 1+i}.
        // Unique nonzero ker(H_X) vector is {0, 1, 2, 3, 4, 5} (weight 6 -> wt=1, budget=5).
        // Row dual prices in D4: rows 0..=2 have weight 4 (sites 1,2,3 -> load4=4, rc4=0 = core C),
        // rows 3..=4 have weight 2 (sites 4,5 -> load4=2, rc4=2 = defects O; checks 3,4 are ZERO rows in H_C!).
        // Total = 16, g4 = 4*5 - 16 = 4 -> D = 2 -> MUST find exact d=2 defect witness {0..=5} (weight 6)!
        // With budget = 4 (too tight for unique weight-6 codeword), g4 = 0 -> MUST Prune(Fractional)!
        let code = mk_code(
            6,
            &[&[0, 1], &[0, 2], &[0, 3], &[0, 4], &[0, 5]],
            &[],
        );
        let mk_st = || {
            let mut st = SearchState::new(&code, 6);
            st.block_site(&code, 0);
            st.flip_add(&code, 0, false);
            st.d4_valid = true;
            st.d4_pure_row_h = true;
            st.d4_scratch.ensure_words(code.n_words);
            // sites 1,2,3: load4=4 (rc4=0); sites 4,5: load4=2 (rc4=2)
            st.d4_scratch.b1[0] = (1 << 4) | (1 << 5);
            st.d4_scratch.b2[0] = (1 << 1) | (1 << 2) | (1 << 3);
            st.d4_scratch.total = 16;
            st
        };

        let mut st = mk_st();
        let dec = solve_w31_aff_tail(&code, &mut st, 1, 5);
        match dec {
            PruneDecision::Witness(w) => {
                assert_eq!(w.support, vec![0, 1, 2, 3, 4, 5]);
                assert_eq!(w.weight, 6);
            }
            other => panic!("afftail must find d=2 defect witness, got {other:?}"),
        }

        // Genuine infeasible negative case: 7-site star with 6 required free sites and valid
        // row prices 4,4,4,2,2,2 (`total = 18`, `budget = 5` -> `g4 = 2`, `D = 1 < 3` defects) -> Prune!
        let code7 = mk_code(
            7,
            &[&[0, 1], &[0, 2], &[0, 3], &[0, 4], &[0, 5], &[0, 6]],
            &[],
        );
        let mut st2 = SearchState::new(&code7, 7);
        st2.block_site(&code7, 0);
        st2.flip_add(&code7, 0, false);
        st2.d4_valid = true;
        st2.d4_pure_row_h = true;
        st2.d4_scratch.ensure_words(code7.n_words);
        st2.d4_scratch.b1[0] = (1 << 4) | (1 << 5) | (1 << 6); // load4=2 (rc4=2)
        st2.d4_scratch.b2[0] = (1 << 1) | (1 << 2) | (1 << 3); // load4=4 (rc4=0)
        st2.d4_scratch.total = 18; // budget=5 -> g4=2 (D=1)
        let dec2 = solve_w31_aff_tail(&code7, &mut st2, 1, 5);
        assert!(matches!(dec2, PruneDecision::Prune(PruneReason::Fractional)));
    }

    #[test]
    fn afftail_catches_shorter_weight_b_minus_1_under_g4_eq_4_and_matches_p0() {
        // Weight-4 witness {0, 1, 2, 3} all in core C (rc=0) at budget=5, g4=4 (`4*(5-4) + 0 == 4 <= 4`!),
        // while defect-only {4, 5} (wt=2, rc=4) violates Lemma B1.1 (`4*(5-2)+4 = 16 > 4`).
        let code = mk_code(6, &[&[0, 4], &[1, 5], &[2, 4], &[3, 5]], &[]);
        let mut st = SearchState::new(&code, 8);
        for &q in &[0usize, 1, 2, 3] {
            flip_syndrome_only(&code, &mut st, q);
            st.syn_hash ^= code.col_syn_hash[q];
        }
        assert_eq!(st.sw, 4);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b1[0] = 0b11_0000; // 4,5: rc4=2
        st.d4_scratch.b2[0] = 0b00_1111; // 0..=3: rc4=0
        st.d4_scratch.total = 16; // budget = 5 -> g4 = 4

        let dec = solve_w31_aff_tail(&code, &mut st, 0, 5);
        match dec {
            PruneDecision::Witness(w) => assert_eq!(w.support, vec![0, 1, 2, 3]),
            other => panic!("must find weight-(b-1) core witness under g4=4, got {other:?}"),
        }

        // End-to-end exact parity vs P0 on CSS code across cutoffs 5..=7.
        let prob = SectorProblem {
            label: "w31_afftail_e2e".to_string(),
            sector: Sector::Z,
            n: 12,
            checks: vec![
                BitVec::from_support(12, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(12, &[2, 3, 4, 5]).unwrap(),
                BitVec::from_support(12, &[4, 5, 6, 7]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9]).unwrap(),
                BitVec::from_support(12, &[8, 9, 10, 11]).unwrap(),
                BitVec::from_support(12, &[0, 1, 4, 5, 8, 9]).unwrap(),
            ],
            stabilizers: vec![
                BitVec::from_support(12, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        for cutoff in [5usize, 6, 7] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_at = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31afftail",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_at.status, "cutoff={cutoff}");
            assert_eq!(
                r_p0.witness.as_ref().map(|w| w.weight),
                r_at.witness.as_ref().map(|w| w.weight),
                "cutoff={cutoff}"
            );
        }
    }
}
