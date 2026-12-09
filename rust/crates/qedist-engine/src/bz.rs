//! Protocol `A6`: Exact Quantum CSS Brouwer–Zimmermann & Gray-Code Hybrid Solver.
//!
//! Logical signatures retain all `k` bits of `G^{(i)} L_X^T`, including when `k > 64`.
//! The solver checks that the signature matrix has rank `k` and handles `k == 0`, `K == 0`,
//! and `W_eff == 0` separately. A dynamic program over overlapping information sets gives
//! the Zimmermann lower bound.
//!
//! Generator rows and signatures are stored contiguously, with active rows first.
//! The leaf loop checks the signature before reading the word and stops counting
//! once the weight exceeds the cutoff. The population-count kernel is selected at
//! runtime. Workers partition the active rows and share a witness-found flag.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use qedist_core::algebra::{BitVec, F2Basis, KernelParity};
use qedist_core::lp::SectorProblem;

use crate::simd::{resolve_isa_level, IsaLevel};
use crate::state::{SearchResult, SearchStatus, SolverStats, Witness};

/// Default per-core codeword evaluation cap for dispatching to `A6` (`Q-BZ` / Gray-code).
/// Kept crisp (`500k` 1c, scaling up to `2M` on `>= 4` cores, `< 3ms`) per `#87` #2 so `A6`
/// accelerates every small stripe/HGP/BB subproblem without hijacking large LP stripes where B&B is faster!
pub const DEFAULT_BZ_MAX_EVALS: u64 = 500_000;

/// One Zimmermann systematic information-set block stored in flat contiguous row-major layout,
/// ordered `[active_rows..., zero_rows...]` so `0..n_active` are all non-zero-signature rows.
struct InfoBlock {
    fresh_count: usize,
    k_dim: usize,
    n_words: usize,
    sig_words: usize,
    n_active: usize,
    n_zero: usize,
    /// Contiguous `k_dim * n_words` u64s (`row r` is `gen_flat[r*n_words .. (r+1)*n_words]`).
    gen_flat: Vec<u64>,
    /// Contiguous `k_dim * sig_words` u64s (`row r` is `sig_flat[r*sig_words .. (r+1)*sig_words]`).
    sig_flat: Vec<u64>,
}

impl InfoBlock {
    #[inline(always)]
    fn gen_row(&self, r: usize) -> &[u64] {
        let s = r * self.n_words;
        unsafe { self.gen_flat.get_unchecked(s..s + self.n_words) }
    }

    #[inline(always)]
    fn sig_row(&self, r: usize) -> &[u64] {
        let s = r * self.sig_words;
        unsafe { self.sig_flat.get_unchecked(s..s + self.sig_words) }
    }
}

/// Exact binomial coefficient `C(n, k)` saturated at `u64::MAX`.
fn binom_sat(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 0..k {
        acc = acc.saturating_mul((n - i) as u128) / ((i + 1) as u128);
        if acc >= u64::MAX as u128 {
            return u64::MAX;
        }
    }
    acc as u64
}

/// Pascal-exact saturated layer cost `C(k, w) - C(z, w)` (`W27-P3e`, `out_w27j:65-84`,
/// eliminates `u64::MAX - u64::MAX == 0` cancellation!).
fn bz_layer_cost(k: usize, z: usize, w: usize) -> u64 {
    debug_assert!(z <= k);
    if w == 0 || w > k || z == k {
        return 0;
    }
    let all = binom_sat(k, w);
    if all < u64::MAX {
        let skipped = if w <= z { binom_sat(z, w) } else { 0 };
        return all - skipped;
    }
    let mut cost = 0u64;
    for j in z.max(w - 1)..k {
        cost = cost.saturating_add(binom_sat(j, w - 1));
        if cost == u64::MAX {
            break;
        }
    }
    cost
}

/// `-t`-independent deterministic global evaluation budget (`W27-P3e` + `#668` staged schedule:
/// avoids the `eff=12` `400×` cliff on `bp_320_64_14` while preserving `52×` `ls_r21_4x5 W=29`!).
fn bz_budget_deterministic(n: usize, k: usize, r_z: usize, effective_w: usize) -> u64 {
    const BASE: u64 = 500_000;
    debug_assert!(r_z <= k);
    if k == r_z || effective_w < 16 {
        return BASE;
    }
    let cap = if effective_w < 20 {
        10_000_000u64
    } else if r_z == 0 {
        250_000_000u64
    } else {
        50_000_000u64
    };
    let words = n.div_ceil(64).max(4) as u64;
    BASE.max(4 * cap / words)
}

/// Disjoint round-robin shard partition of planned `(bi, w, i0)` BZ enumeration units (`W27-P3e`,
/// `out_w27j:10-40`, `100%` `Cond W21-SHARD-1` coverage!).
fn bz_shard_units(
    k: usize,
    layers: impl IntoIterator<Item = (usize, usize)>,
    shard: Option<(usize, usize)>,
) -> Result<Vec<(usize, usize, usize)>, String> {
    let (si, st) = shard.unwrap_or((0, 1));
    if st == 0 || si >= st {
        return Err(format!("invalid BZ shard {si}/{st}"));
    }
    let mut units = Vec::new();
    let mut owner = 0usize;
    for (bi, w) in layers {
        if w > k {
            return Err("BZ layer exceeds basis dimension".into());
        }
        if w == 0 {
            continue;
        }
        for i0 in 0..=k - w {
            if owner == si {
                units.push((bi, w, i0));
            }
            owner += 1;
            if owner == st {
                owner = 0;
            }
        }
    }
    Ok(units)
}

/// Rank-spreading column-order selector retaining identity on ties (`W27-P3e`, `out_w27j:95-117`).
fn choose_bz_order<P, E>(
    n: usize,
    block_len: usize,
    compare_orders: bool,
    mut plan: impl FnMut(&[usize]) -> Result<(u64, P), E>,
) -> Result<(u64, P), E> {
    let identity: Vec<usize> = (0..n).collect();
    let first = plan(&identity)?;
    if !compare_orders || n < 2 {
        return Ok(first);
    }
    let len = block_len.clamp(1, n);
    let spread: Vec<usize> = (0..len)
        .flat_map(|offset| (offset..n).step_by(len))
        .collect();
    if spread == identity {
        return Ok(first);
    }
    let second = plan(&spread)?;
    Ok(if second.0 < first.0 { second } else { first })
}

/// Build an exact `k`-row dual logical basis `L_X` satisfying:
///   1. `H_Z L_X^T = 0` (every row in `ker(H_Z)`),
///   2. `rank(G L_X^T) == k` (`Cond A6-1` explicitly verified!).
fn build_dual_logical_basis(
    n: usize,
    gen_basis: &[BitVec],
    stabilizers: &[BitVec],
) -> Result<Vec<BitVec>, String> {
    let stab_basis = F2Basis::from_rows(n, stabilizers);
    let k_dim = gen_basis.len();
    let r_z = stab_basis.rank();
    let k = k_dim
        .checked_sub(r_z)
        .ok_or_else(|| format!("BZ internal error: dim(ker H_X)={k_dim} < rank(H_Z)={r_z}"))?;
    if k == 0 {
        return Ok(Vec::new());
    }

    let dual_ker = stab_basis.kernel_basis();
    let mut sig_echelon = F2Basis::new(k_dim);
    let mut l_x = Vec::with_capacity(k);

    for cand in dual_ker {
        let mut ip = BitVec::zeros(k_dim);
        for (ri, g_row) in gen_basis.iter().enumerate() {
            if g_row.dot_parity(&cand) {
                ip.set(ri);
            }
        }
        if sig_echelon.add(ip) {
            l_x.push(cand);
            if l_x.len() == k {
                break;
            }
        }
    }

    if l_x.len() != k {
        return Err(format!(
            "BZ internal error: dual logical rank {} != expected k={k}",
            l_x.len()
        ));
    }
    Ok(l_x)
}

/// Compute systematic generator matrix `G^{(i)}` pivoted on column sequence `pivots` (len `K`).
fn systematic_generator(gen_basis: &[BitVec], pivots: &[usize]) -> Option<Vec<BitVec>> {
    let k_dim = gen_basis.len();
    debug_assert_eq!(pivots.len(), k_dim);
    let mut rows: Vec<BitVec> = gen_basis.to_vec();
    for (r_idx, &col) in pivots.iter().enumerate() {
        let pr = (r_idx..k_dim).find(|&cand| rows[cand].get(col))?;
        rows.swap(r_idx, pr);
        let prow = rows[r_idx].clone();
        for other in 0..k_dim {
            if other != r_idx && rows[other].get(col) {
                rows[other].xor_assign(&prow);
            }
        }
    }
    Some(rows)
}

/// Construct greedy maximal-fresh Zimmermann information sets `(I_1, ..., I_t)` with pairwise
/// disjoint fresh subsets `F_i` of sizes `a_i >= 1`, visiting columns in `order`.
fn build_zimmermann_blocks_ordered(
    n: usize,
    gen_basis: &[BitVec],
    l_x: &[BitVec],
    order: &[usize],
) -> Result<Vec<InfoBlock>, String> {
    let k_dim = gen_basis.len();
    let k = l_x.len();
    let n_words = (n + 63) / 64;
    let sig_words = (k + 63) / 64;
    let mut used_col = vec![false; n];
    let mut blocks = Vec::new();

    loop {
        let mut rows: Vec<BitVec> = gen_basis.to_vec();
        let mut chosen_cols: Vec<usize> = Vec::with_capacity(k_dim);

        // Pass 1: greedily pick fresh unused columns in `order`!
        for &col in order {
            if used_col[col] || chosen_cols.len() == k_dim {
                continue;
            }
            let r_idx = chosen_cols.len();
            if let Some(pr) = (r_idx..k_dim).find(|&r| rows[r].get(col)) {
                rows.swap(r_idx, pr);
                let prow = rows[r_idx].clone();
                for other in (r_idx + 1)..k_dim {
                    if rows[other].get(col) {
                        rows[other].xor_assign(&prow);
                    }
                }
                chosen_cols.push(col);
            }
        }

        let fresh_count = chosen_cols.len();
        if fresh_count == 0 {
            break;
        }
        for &c in &chosen_cols {
            used_col[c] = true;
        }

        // Pass 2: complete information set using previously used columns in `order` if needed.
        if chosen_cols.len() < k_dim {
            for &col in order {
                if !used_col[col] || chosen_cols.contains(&col) {
                    continue;
                }
                let r_idx = chosen_cols.len();
                if let Some(pr) = (r_idx..k_dim).find(|&r| rows[r].get(col)) {
                    rows.swap(r_idx, pr);
                    let prow = rows[r_idx].clone();
                    for other in (r_idx + 1)..k_dim {
                        if rows[other].get(col) {
                            rows[other].xor_assign(&prow);
                        }
                    }
                    chosen_cols.push(col);
                    if chosen_cols.len() == k_dim {
                        break;
                    }
                }
            }
        }

        if chosen_cols.len() != k_dim {
            return Err("BZ internal error: failed to complete full-rank information set".into());
        }

        let sys = systematic_generator(gen_basis, &chosen_cols)
            .ok_or("BZ internal error: systematic_generator failed on verified pivots")?;

        // Compute multi-word logical signature M^{(i)} = G^{(i)} L_X^T and assert rank == k (`Cond A6-1`)!
        let mut sig_bvs = Vec::with_capacity(k_dim);
        let mut active_idx = Vec::new();
        let mut zero_idx = Vec::new();

        for (ri, row) in sys.iter().enumerate() {
            let mut sig = BitVec::zeros(k);
            for (li, lx_row) in l_x.iter().enumerate() {
                if row.dot_parity(lx_row) {
                    sig.set(li);
                }
            }
            if sig.is_zero() {
                zero_idx.push(ri);
            } else {
                active_idx.push(ri);
            }
            sig_bvs.push(sig);
        }

        let m_rank = F2Basis::from_rows(k, &sig_bvs).rank();
        if m_rank != k {
            return Err(format!(
                "BZ Cond A6-1 violation: rank(M^(i))={m_rank} != k={k}"
            ));
        }

        // Pack into flat contiguous row-major layout ordered `[active_idx..., zero_idx...]`.
        let n_active = active_idx.len();
        let n_zero = zero_idx.len();
        let mut gen_flat = vec![0u64; k_dim * n_words];
        let mut sig_flat = vec![0u64; k_dim * sig_words];
        let mut dst_r = 0usize;
        for &ri in active_idx.iter().chain(zero_idx.iter()) {
            let g_src = sys[ri].words();
            gen_flat[dst_r * n_words..dst_r * n_words + g_src.len()].copy_from_slice(g_src);
            let s_src = sig_bvs[ri].words();
            sig_flat[dst_r * sig_words..dst_r * sig_words + s_src.len()].copy_from_slice(s_src);
            dst_r += 1;
        }

        blocks.push(InfoBlock {
            fresh_count,
            k_dim,
            n_words,
            sig_words,
            n_active,
            n_zero,
            gen_flat,
            sig_flat,
        });
    }

    Ok(blocks)
}

fn build_zimmermann_blocks(
    n: usize,
    gen_basis: &[BitVec],
    l_x: &[BitVec],
) -> Result<Vec<InfoBlock>, String> {
    let order: Vec<usize> = (0..n).collect();
    build_zimmermann_blocks_ordered(n, gen_basis, l_x, &order)
}

/// Optimal per-block weight allocation `(w_1, ..., w_t)` minimizing total evaluations subject to
/// `sum_i max(0, w_i + 1 + a_i - K) >= target_lb` (Theorem `A6.1`).
fn plan_bz_weights(blocks: &[InfoBlock], k_dim: usize, target_lb: usize) -> (u64, Vec<usize>) {
    let t = blocks.len();
    let mut cum_cost: Vec<Vec<u64>> = Vec::with_capacity(t);
    for blk in blocks {
        let z = blk.n_zero;
        let mut c = vec![0u64; k_dim + 1];
        for w in 1..=k_dim {
            c[w] = c[w - 1].saturating_add(bz_layer_cost(k_dim, z, w));
        }
        cum_cost.push(c);
    }

    let inf = u64::MAX;
    let mut dp = vec![vec![inf; target_lb + 1]; t + 1];
    let mut choice = vec![vec![0usize; target_lb + 1]; t + 1];
    dp[0][0] = 0;

    for i in 0..t {
        let a_i = blocks[i].fresh_count;
        for lb in 0..=target_lb {
            let base = dp[i][lb];
            if base == inf {
                continue;
            }
            for w in 0..=k_dim {
                let cost = base.saturating_add(cum_cost[i][w]);
                let contrib = if w == k_dim {
                    target_lb
                } else {
                    (w + 1 + a_i).saturating_sub(k_dim)
                };
                let next_lb = (lb + contrib).min(target_lb);
                if cost < dp[i + 1][next_lb] {
                    dp[i + 1][next_lb] = cost;
                    choice[i + 1][next_lb] = w;
                }
            }
        }
    }

    let best_cost = dp[t][target_lb];
    if best_cost == inf {
        return (inf, vec![0; t]);
    }

    let mut weights = vec![0usize; t];
    let mut cur_lb = target_lb;
    for i in (0..t).rev() {
        let w = choice[i + 1][cur_lb];
        weights[i] = w;
        if w == k_dim {
            cur_lb = 0;
        } else {
            let a_i = blocks[i].fresh_count;
            let contrib = (w + 1 + a_i).saturating_sub(k_dim);
            let target_val = dp[i + 1][cur_lb];
            let step_cost = cum_cost[i][w];
            let mut found_prev = cur_lb.saturating_sub(contrib);
            for prev_lb in 0..=target_lb {
                if (prev_lb + contrib).min(target_lb) == cur_lb
                    && dp[i][prev_lb].saturating_add(step_cost) == target_val
                {
                    found_prev = prev_lb;
                    break;
                }
            }
            cur_lb = found_prev;
        }
    }

    (best_cost, weights)
}

#[inline(always)]
fn sig_nonzero(sig: &[u64]) -> bool {
    sig.iter().any(|&w| w != 0)
}

/// Zero-write test: is `(a ^ b) != 0`? Single `!=` when `sig_words == 1` (`k <= 64`)!
#[inline(always)]
fn sig_differs(a: &[u64], b: &[u64]) -> bool {
    if a.len() == 1 {
        unsafe { *a.get_unchecked(0) != *b.get_unchecked(0) }
    } else {
        for i in 0..a.len() {
            if unsafe { *a.get_unchecked(i) != *b.get_unchecked(i) } {
                return true;
            }
        }
        false
    }
}

#[inline(always)]
fn xor_slice_inline(dst: &mut [u64], src: &[u64]) {
    let n = dst.len();
    for i in 0..n {
        unsafe { *dst.get_unchecked_mut(i) ^= *src.get_unchecked(i) };
    }
}

#[inline(always)]
fn popcnt_slice_inline(words: &[u64]) -> usize {
    let mut acc = 0u32;
    for &w in words {
        acc += w.count_ones();
    }
    acc as usize
}

/// Zero-write in-register XOR + popcount with early abort if `wt > limit`.
#[inline(always)]
fn xor_popcnt_le_scalar(a: &[u64], b: &[u64], limit: usize) -> Option<usize> {
    let mut wt = 0usize;
    let n = a.len();
    for i in 0..n {
        wt += unsafe { (*a.get_unchecked(i) ^ *b.get_unchecked(i)).count_ones() } as usize;
        if wt > limit {
            return None;
        }
    }
    Some(wt)
}

/// AVX-512 `vpopcntq` zero-write XOR + popcount (512 bits in 3 instructions!).
#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vpopcntdq,popcnt")]
#[inline]
unsafe fn xor_popcnt_le_avx512(a: &[u64], b: &[u64], limit: usize) -> Option<usize> {
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_setzero_si512,
        _mm512_storeu_si512, _mm512_xor_si512,
    };
    let n = a.len();
    let mut i = 0usize;
    let mut wt = 0usize;
    if n >= 8 {
        let mut vacc = _mm512_setzero_si512();
        while i + 8 <= n {
            let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
            let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
            let vx = _mm512_xor_si512(va, vb);
            let pc = _mm512_popcnt_epi64(vx);
            vacc = _mm512_add_epi64(vacc, pc);
            i += 8;
        }
        let mut lanes = [0u64; 8];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, vacc);
        wt = lanes.iter().sum::<u64>() as usize;
        if wt > limit {
            return None;
        }
    }
    while i < n {
        wt += (*a.get_unchecked(i) ^ *b.get_unchecked(i)).count_ones() as usize;
        if wt > limit {
            return None;
        }
        i += 1;
    }
    Some(wt)
}

fn words_to_support(words: &[u64]) -> Vec<usize> {
    let mut out = Vec::new();
    for (wi, &word) in words.iter().enumerate() {
        let mut w = word;
        let base = wi << 6;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            out.push(base + tz);
            w &= w - 1;
        }
    }
    out
}

fn words_xor_to_support(a: &[u64], b: &[u64]) -> Vec<usize> {
    let mut out = Vec::new();
    for wi in 0..a.len() {
        let mut w = a[wi] ^ b[wi];
        let base = wi << 6;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            out.push(base + tz);
            w &= w - 1;
        }
    }
    out
}

/// Independently verify a candidate witness against `prob.checks` and `stab_basis`.
fn verify_sector_witness(prob: &SectorProblem, stab_basis: &F2Basis, sup: &[usize]) -> bool {
    if sup.is_empty() {
        return false;
    }
    let Ok(bv) = BitVec::from_support(prob.n, sup) else {
        return false;
    };
    prob.checks.iter().all(|row| !row.dot_parity(&bv)) && stab_basis.is_nontrivial(&bv)
}

/// A verified witness or a reached deadline stops the remaining enumeration.
struct EnumerationStop {
    deadline: Option<Instant>,
    stopped: AtomicBool,
}

impl EnumerationStop {
    fn should_stop(&self) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return true;
        }
        if self.deadline.is_some_and(|limit| Instant::now() >= limit) {
            self.stopped.store(true, Ordering::Release);
            return true;
        }
        false
    }
}

/// Fast-path 1: Full Gray-code enumeration of all `2^K - 1` nonzero codewords in `ker(H_X)`.
#[inline(always)]
fn run_full_gray_inner(
    prob: &SectorProblem,
    stab_basis: &F2Basis,
    blk: &InfoBlock,
    effective_w: usize,
    stop: &EnumerationStop,
    eval_count: &mut u64,
) -> Option<Witness> {
    let mut cur_z = vec![0u64; blk.n_words];
    let mut cur_sig = vec![0u64; blk.sig_words];
    let total = 1u64 << blk.k_dim;
    let mut prev_gray = 0u64;

    for step in 1..total {
        if (step - 1) & 255 == 0 && stop.should_stop() {
            return None;
        }
        let gray = step ^ (step >> 1);
        let bit = (gray ^ prev_gray).trailing_zeros() as usize;
        prev_gray = gray;
        xor_slice_inline(&mut cur_z, blk.gen_row(bit));
        xor_slice_inline(&mut cur_sig, blk.sig_row(bit));
        *eval_count += 1;

        if sig_nonzero(&cur_sig) {
            let wt = popcnt_slice_inline(&cur_z);
            if wt > 0 && wt <= effective_w {
                let sup = words_to_support(&cur_z);
                if verify_sector_witness(prob, stab_basis, &sup) {
                    return Some(Witness {
                        weight: sup.len(),
                        support: sup,
                    });
                }
            }
        }
    }
    None
}

fn run_full_gray(
    prob: &SectorProblem,
    stab_basis: &F2Basis,
    blk: &InfoBlock,
    effective_w: usize,
    stop: &EnumerationStop,
    eval_count: &mut u64,
    isa: IsaLevel,
) -> Option<Witness> {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(not(feature = "strict_v3"))]
        #[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,popcnt")]
        unsafe fn gray_avx512(
            prob: &SectorProblem,
            stab_basis: &F2Basis,
            blk: &InfoBlock,
            effective_w: usize,
            stop: &EnumerationStop,
            eval_count: &mut u64,
        ) -> Option<Witness> {
            run_full_gray_inner(prob, stab_basis, blk, effective_w, stop, eval_count)
        }
        #[target_feature(enable = "avx2,bmi1,popcnt")]
        unsafe fn gray_avx2(
            prob: &SectorProblem,
            stab_basis: &F2Basis,
            blk: &InfoBlock,
            effective_w: usize,
            stop: &EnumerationStop,
            eval_count: &mut u64,
        ) -> Option<Witness> {
            run_full_gray_inner(prob, stab_basis, blk, effective_w, stop, eval_count)
        }
        #[target_feature(enable = "popcnt")]
        unsafe fn gray_popcnt(
            prob: &SectorProblem,
            stab_basis: &F2Basis,
            blk: &InfoBlock,
            effective_w: usize,
            stop: &EnumerationStop,
            eval_count: &mut u64,
        ) -> Option<Witness> {
            run_full_gray_inner(prob, stab_basis, blk, effective_w, stop, eval_count)
        }
        match isa {
            #[cfg(not(feature = "strict_v3"))]
            IsaLevel::Avx512Vpopcntdq => {
                return unsafe { gray_avx512(prob, stab_basis, blk, effective_w, stop, eval_count) };
            }
            #[cfg(feature = "strict_v3")]
            IsaLevel::Avx512Vpopcntdq => {
                return unsafe { gray_avx2(prob, stab_basis, blk, effective_w, stop, eval_count) };
            }
            IsaLevel::Avx2 => {
                return unsafe { gray_avx2(prob, stab_basis, blk, effective_w, stop, eval_count) };
            }
            IsaLevel::PopcntBmi2 | IsaLevel::Popcnt => {
                return unsafe { gray_popcnt(prob, stab_basis, blk, effective_w, stop, eval_count) };
            }
            IsaLevel::Scalar => {}
        }
    }
    let _ = isa;
    run_full_gray_inner(prob, stab_basis, blk, effective_w, stop, eval_count)
}

/// Zero-write iterative combination sweep for fixed first active row `i0` at weight `w >= 2`.
/// Evaluates leaves purely in registers (`sig_differs` first, then `xor_popcnt_le` with early abort!).
#[inline(always)]
fn enumerate_from_i0_inner<const USE_AVX512: bool>(
    prob: &SectorProblem,
    stab_basis: &F2Basis,
    blk: &InfoBlock,
    w: usize,
    i0: usize,
    effective_w: usize,
    cur_z: &mut [u64],
    cur_sig: &mut [u64],
    stop: &EnumerationStop,
    eval_count: &mut u64,
) -> Option<Witness> {
    let total_rows = blk.k_dim;
    cur_z.copy_from_slice(blk.gen_row(i0));
    cur_sig.copy_from_slice(blk.sig_row(i0));

    if w == 2 {
        // Ultra-hot w == 2 direct leaf sweep (zero stack overhead!).
        for i1 in (i0 + 1)..total_rows {
            if *eval_count & 255 == 0 && stop.should_stop() {
                return None;
            }
            *eval_count += 1;
            if sig_differs(cur_sig, blk.sig_row(i1)) {
                let wt_opt = if USE_AVX512 {
                    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
                    unsafe {
                        xor_popcnt_le_avx512(cur_z, blk.gen_row(i1), effective_w)
                    }
                    #[cfg(not(all(target_arch = "x86_64", not(feature = "strict_v3"))))]
                    xor_popcnt_le_scalar(cur_z, blk.gen_row(i1), effective_w)
                } else {
                    xor_popcnt_le_scalar(cur_z, blk.gen_row(i1), effective_w)
                };
                if let Some(wt) = wt_opt {
                    if wt > 0 {
                        let sup = words_xor_to_support(cur_z, blk.gen_row(i1));
                        if verify_sector_witness(prob, stab_basis, &sup) {
                            return Some(Witness {
                                weight: sup.len(),
                                support: sup,
                            });
                        }
                    }
                }
            }
        }
        return None;
    }

    // General w >= 3 iterative stack (`depth` runs `1 .. w - 1`, widened `32 -> 64` for `W27-P3e`!).
    let mut idx = [0usize; 64];
    let mut next_i = [0usize; 64];
    let mut pushed = [false; 64];
    let mut depth = 1usize;
    next_i[1] = i0 + 1;

    loop {
        if pushed[depth] {
            let r = idx[depth];
            xor_slice_inline(cur_z, blk.gen_row(r));
            xor_slice_inline(cur_sig, blk.sig_row(r));
            pushed[depth] = false;
        }
        let rem = w - depth;
        let max_i = total_rows - rem + 1;

        if depth == w - 1 {
            let start = next_i[depth];
            for i in start..max_i {
                if *eval_count & 255 == 0 && stop.should_stop() {
                    return None;
                }
                *eval_count += 1;
                if sig_differs(cur_sig, blk.sig_row(i)) {
                    let wt_opt = if USE_AVX512 {
                        #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
                        unsafe {
                            xor_popcnt_le_avx512(cur_z, blk.gen_row(i), effective_w)
                        }
                        #[cfg(not(all(target_arch = "x86_64", not(feature = "strict_v3"))))]
                        xor_popcnt_le_scalar(cur_z, blk.gen_row(i), effective_w)
                    } else {
                        xor_popcnt_le_scalar(cur_z, blk.gen_row(i), effective_w)
                    };
                    if let Some(wt) = wt_opt {
                        if wt > 0 {
                            let sup = words_xor_to_support(cur_z, blk.gen_row(i));
                            if verify_sector_witness(prob, stab_basis, &sup) {
                                return Some(Witness {
                                    weight: sup.len(),
                                    support: sup,
                                });
                            }
                        }
                    }
                }
            }
            if depth == 1 {
                break;
            }
            depth -= 1;
            continue;
        }

        let i = next_i[depth];
        if i >= max_i {
            if depth == 1 {
                break;
            }
            depth -= 1;
            continue;
        }
        next_i[depth] = i + 1;
        idx[depth] = i;
        xor_slice_inline(cur_z, blk.gen_row(i));
        xor_slice_inline(cur_sig, blk.sig_row(i));
        pushed[depth] = true;
        depth += 1;
        next_i[depth] = i + 1;
        pushed[depth] = false;
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn enumerate_from_i0(
    prob: &SectorProblem,
    stab_basis: &F2Basis,
    blk: &InfoBlock,
    w: usize,
    i0: usize,
    effective_w: usize,
    cur_z: &mut [u64],
    cur_sig: &mut [u64],
    stop: &EnumerationStop,
    eval_count: &mut u64,
    isa: IsaLevel,
) -> Option<Witness> {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(not(feature = "strict_v3"))]
        #[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,popcnt")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn f_avx512(
            prob: &SectorProblem,
            stab_basis: &F2Basis,
            blk: &InfoBlock,
            w: usize,
            i0: usize,
            effective_w: usize,
            cur_z: &mut [u64],
            cur_sig: &mut [u64],
            stop: &EnumerationStop,
            eval_count: &mut u64,
        ) -> Option<Witness> {
            enumerate_from_i0_inner::<true>(
                prob,
                stab_basis,
                blk,
                w,
                i0,
                effective_w,
                cur_z,
                cur_sig,
                stop,
                eval_count,
            )
        }
        #[target_feature(enable = "avx2,bmi1,popcnt")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn f_avx2(
            prob: &SectorProblem,
            stab_basis: &F2Basis,
            blk: &InfoBlock,
            w: usize,
            i0: usize,
            effective_w: usize,
            cur_z: &mut [u64],
            cur_sig: &mut [u64],
            stop: &EnumerationStop,
            eval_count: &mut u64,
        ) -> Option<Witness> {
            enumerate_from_i0_inner::<false>(
                prob,
                stab_basis,
                blk,
                w,
                i0,
                effective_w,
                cur_z,
                cur_sig,
                stop,
                eval_count,
            )
        }
        #[target_feature(enable = "popcnt")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn f_popcnt(
            prob: &SectorProblem,
            stab_basis: &F2Basis,
            blk: &InfoBlock,
            w: usize,
            i0: usize,
            effective_w: usize,
            cur_z: &mut [u64],
            cur_sig: &mut [u64],
            stop: &EnumerationStop,
            eval_count: &mut u64,
        ) -> Option<Witness> {
            enumerate_from_i0_inner::<false>(
                prob,
                stab_basis,
                blk,
                w,
                i0,
                effective_w,
                cur_z,
                cur_sig,
                stop,
                eval_count,
            )
        }
        match isa {
            #[cfg(not(feature = "strict_v3"))]
            IsaLevel::Avx512Vpopcntdq => {
                return unsafe {
                    f_avx512(
                        prob,
                        stab_basis,
                        blk,
                        w,
                        i0,
                        effective_w,
                        cur_z,
                        cur_sig,
                        stop,
                        eval_count,
                    )
                };
            }
            #[cfg(feature = "strict_v3")]
            IsaLevel::Avx512Vpopcntdq => {
                return unsafe {
                    f_avx2(
                        prob,
                        stab_basis,
                        blk,
                        w,
                        i0,
                        effective_w,
                        cur_z,
                        cur_sig,
                        stop,
                        eval_count,
                    )
                };
            }
            IsaLevel::Avx2 => {
                return unsafe {
                    f_avx2(
                        prob,
                        stab_basis,
                        blk,
                        w,
                        i0,
                        effective_w,
                        cur_z,
                        cur_sig,
                        stop,
                        eval_count,
                    )
                };
            }
            IsaLevel::PopcntBmi2 | IsaLevel::Popcnt => {
                return unsafe {
                    f_popcnt(
                        prob,
                        stab_basis,
                        blk,
                        w,
                        i0,
                        effective_w,
                        cur_z,
                        cur_sig,
                        stop,
                        eval_count,
                    )
                };
            }
            IsaLevel::Scalar => {}
        }
    }
    let _ = isa;
    enumerate_from_i0_inner::<false>(
        prob,
        stab_basis,
        blk,
        w,
        i0,
        effective_w,
        cur_z,
        cur_sig,
        stop,
        eval_count,
    )
}

/// Enumerate all weight-`w` combinations of rows of `blk` containing at least one active row,
/// parallelized across `threads` via lock-free `AtomicUsize` over `i0 in 0..max_i0`!
#[allow(clippy::too_many_arguments)]
fn enumerate_block_weight(
    prob: &SectorProblem,
    stab_basis: &F2Basis,
    blk: &InfoBlock,
    w: usize,
    effective_w: usize,
    threads: usize,
    stop: &EnumerationStop,
    eval_count: &mut u64,
    isa: IsaLevel,
) -> Option<Witness> {
    if w == 0 || w > blk.k_dim || blk.n_active == 0 {
        return None;
    }
    if w == 1 {
        for i in 0..blk.n_active {
            if *eval_count & 255 == 0 && stop.should_stop() {
                return None;
            }
            *eval_count += 1;
            let row = blk.gen_row(i);
            let wt = popcnt_slice_inline(row);
            if wt > 0 && wt <= effective_w {
                let sup = words_to_support(row);
                if verify_sector_witness(prob, stab_basis, &sup) {
                    return Some(Witness {
                        weight: sup.len(),
                        support: sup,
                    });
                }
            }
        }
        return None;
    }

    let max_i0 = blk.n_active.min(blk.k_dim - w + 1);

    // Single-thread fast path (or tiny loop where spawning threads isn't worthwhile).
    let est_work = binom_sat(blk.k_dim, w).saturating_sub(binom_sat(blk.n_zero, w));
    if threads <= 1 || max_i0 <= 1 || est_work < 65_536 {
        let mut cur_z = vec![0u64; blk.n_words];
        let mut cur_sig = vec![0u64; blk.sig_words];
        for i0 in 0..max_i0 {
            if stop.should_stop() {
                break;
            }
            if let Some(wit) = enumerate_from_i0(
                prob,
                stab_basis,
                blk,
                w,
                i0,
                effective_w,
                &mut cur_z,
                &mut cur_sig,
                stop,
                eval_count,
                isa,
            ) {
                return Some(wit);
            }
        }
        return None;
    }

    // Lock-free multicore parallelization over `i0 in 0..max_i0` with instant witness abort!
    let next_i0 = AtomicUsize::new(0);
    let total_evals = AtomicU64::new(0);
    let found: Mutex<Option<Witness>> = Mutex::new(None);
    let num_workers = threads.min(max_i0);

    std::thread::scope(|scope| {
        for _ in 0..num_workers {
            let next_i0 = &next_i0;
            let total_evals = &total_evals;
            let found = &found;
            scope.spawn(move || {
                let mut cur_z = vec![0u64; blk.n_words];
                let mut cur_sig = vec![0u64; blk.sig_words];
                let mut local_evals = 0u64;
                loop {
                    if stop.should_stop() {
                        break;
                    }
                    let i0 = next_i0.fetch_add(1, Ordering::Relaxed);
                    if i0 >= max_i0 {
                        break;
                    }
                    if let Some(wit) = enumerate_from_i0(
                        prob,
                        stab_basis,
                        blk,
                        w,
                        i0,
                        effective_w,
                        &mut cur_z,
                        &mut cur_sig,
                        stop,
                        &mut local_evals,
                        isa,
                    ) {
                        let mut g = found.lock().unwrap();
                        if g.as_ref().map_or(true, |prev| wit.weight < prev.weight) {
                            *g = Some(wit);
                        }
                        stop.stopped.store(true, Ordering::Release);
                        break;
                    }
                }
                total_evals.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    *eval_count += total_evals.load(Ordering::Acquire);
    found.into_inner().unwrap()
}

/// Attempt to solve `prob` through `cutoff` using Exact Quantum CSS Brouwer–Zimmermann (`A6`).
///
/// Returns:
/// - `Ok(Some(SearchResult))` when `N_BZ <= max_evals` and `A6` solved `prob` **100% exactly**,
/// - `Ok(None)` when `N_BZ > max_evals` (caller should fall back to CSS Branch-and-Bound),
/// - `Err(msg)` on internal invariant violation.
pub fn try_solve_bz(
    prob: &SectorProblem,
    cutoff: usize,
    use_parity_cutoff: bool,
    threads: usize,
    max_evals: u64,
) -> Result<Option<SearchResult>, String> {
    try_solve_bz_with_isa(prob, cutoff, use_parity_cutoff, threads, max_evals, None)
}

/// Same as [`try_solve_bz`], honoring an optional `--force-isa` override.
pub fn try_solve_bz_with_isa(
    prob: &SectorProblem,
    cutoff: usize,
    use_parity_cutoff: bool,
    threads: usize,
    max_evals: u64,
    force_isa: Option<IsaLevel>,
) -> Result<Option<SearchResult>, String> {
    try_solve_bz_with_isa_and_shard(
        prob,
        cutoff,
        use_parity_cutoff,
        threads,
        max_evals,
        force_isa,
        None,
        false,
    )
}

/// Wave 27 `W27-P3e` (`Cond W27-18`, `out_w27j §1–2`): Shard-deterministic `-t`-independent
/// `r_z`-aware Quantum Brouwer-Zimmermann solver! When `w27_p3e == false`, preserves `100%`
/// legacy `try_solve_bz_with_isa` behavior.
#[allow(clippy::too_many_arguments)]
pub fn try_solve_bz_with_isa_and_shard(
    prob: &SectorProblem,
    cutoff: usize,
    use_parity_cutoff: bool,
    threads: usize,
    max_evals: u64,
    force_isa: Option<IsaLevel>,
    shard: Option<(usize, usize)>,
    w27_p3e: bool,
) -> Result<Option<SearchResult>, String> {
    try_solve_bz_until(
        prob, cutoff, use_parity_cutoff, threads, max_evals, force_isa, shard, w27_p3e, None,
    )
}

/// Exact algebraic fast path with a cooperative wall-clock deadline.
#[allow(clippy::too_many_arguments)]
pub fn try_solve_bz_until(
    prob: &SectorProblem,
    cutoff: usize,
    use_parity_cutoff: bool,
    threads: usize,
    max_evals: u64,
    force_isa: Option<IsaLevel>,
    shard: Option<(usize, usize)>,
    w27_p3e: bool,
    deadline: Option<Instant>,
) -> Result<Option<SearchResult>, String> {
    let start = Instant::now();
    let isa_level = resolve_isa_level(force_isa)?;
    let (shard_idx_opt, shard_tot_opt) = match shard {
        Some((si, st)) => {
            if st == 0 || si >= st {
                return Err(format!("invalid BZ shard {si}/{st}"));
            }
            (Some(si), Some(st))
        }
        None => (None, None),
    };
    let st = shard_tot_opt.unwrap_or(1);
    let parity = KernelParity::compute(prob.n, &prob.checks);
    let effective_w = if use_parity_cutoff && parity.even && (cutoff % 2 == 1) {
        cutoff.saturating_sub(1)
    } else {
        cutoff
    };

    let stop = EnumerationStop { deadline, stopped: AtomicBool::new(false) };
    let result = |witness: Option<Witness>, nodes: u64, completed: u64, total: u64| {
        let status = if witness.is_some() {
            SearchStatus::Witness
        } else if stop.stopped.load(Ordering::Acquire) {
            SearchStatus::Incomplete
        } else {
            SearchStatus::Excluded
        };
        SearchResult {
            status,
            cutoff,
            effective_cutoff: effective_w,
            kernel_even: parity.even,
            witness,
            stats: SolverStats { nodes, ..Default::default() },
            wall_s: start.elapsed().as_secs_f64(),
            tasks_spawned: total,
            tasks_completed: completed,
            isa_level,
            completed_frontier_tasks: completed,
            total_frontier_tasks: total,
            checkpoint_remaining_tasks: None,
            stop_reason: (status == SearchStatus::Incomplete).then_some("timeout"),
            progress_pct: if total == 0 { 100.0 } else { 100.0 * completed as f64 / total as f64 },
            shard_index: shard_idx_opt,
            shard_total: shard_tot_opt,
        }
    };
    if effective_w == 0 {
        return Ok(Some(result(None, 0, 1, 1)));
    }
    if stop.should_stop() {
        return Ok(Some(result(None, 0, 0, 1)));
    }
    let check_basis = F2Basis::from_rows(prob.n, &prob.checks);
    let gen_basis = check_basis.kernel_basis();
    let k_dim = gen_basis.len();
    let stab_basis = F2Basis::from_rows(prob.n, &prob.stabilizers);
    let r_z = stab_basis.rank();

    // Cond A6-2: K == 0 or k == 0 => no nontrivial logicals exist in this subproblem!
    if k_dim == 0 || k_dim <= r_z {
        return Ok(Some(result(None, 0, 1, 1)));
    }
    if stop.should_stop() {
        return Ok(Some(result(None, 0, 0, 1)));
    }

    let scaled_max_evals = if w27_p3e {
        bz_budget_deterministic(prob.n, k_dim, r_z, effective_w)
    } else {
        // Legacy `#87` #2: scale evaluation budget smoothly with thread count (`500k` -> `2M`).
        max_evals.saturating_mul(threads.clamp(1, 4) as u64)
    };

    // Quick cost guard before building full dual basis when K is huge.
    let max_possible_blocks = (prob.n + k_dim - 1) / k_dim;
    let optimistic_w = effective_w / max_possible_blocks.max(1);
    if w27_p3e {
        // `out_w27j:58-90`: only veto when Gray (`k_dim <= 24 && st == 1`) is unavailable!
        let gray_avail = st == 1 && k_dim <= 24 && ((1u64 << k_dim) - 1) <= scaled_max_evals;
        if !gray_avail
            && optimistic_w >= 1
            && bz_layer_cost(k_dim, r_z, optimistic_w) > scaled_max_evals
        {
            return Ok(None);
        }
    } else if k_dim > 22 && optimistic_w >= 1 && binom_sat(k_dim, optimistic_w) > scaled_max_evals {
        return Ok(None);
    }

    let l_x = build_dual_logical_basis(prob.n, &gen_basis, &prob.stabilizers)?;
    if stop.should_stop() {
        return Ok(Some(result(None, 0, 0, 1)));
    }
    let target_lb = effective_w + 1;
    let gray_cost_raw = if k_dim <= 24 {
        (1u64 << k_dim) - 1
    } else {
        u64::MAX
    };

    if w27_p3e {
        let gray_cost = if st == 1 { gray_cost_raw } else { u64::MAX };
        let compare_orders = scaled_max_evals > 500_000;
        let block_len = prob.n.div_ceil(2);
        let (best_cost, (blocks, weights, use_gray)) =
            choose_bz_order(prob.n, block_len, compare_orders, |order| {
                let blks = if stop.should_stop() {
                    Vec::new()
                } else {
                    build_zimmermann_blocks_ordered(prob.n, &gen_basis, &l_x, order)?
                };
                if blks.is_empty() || stop.should_stop() {
                    return Ok::<(u64, (Vec<InfoBlock>, Vec<usize>, bool)), String>((
                        u64::MAX,
                        (blks, Vec::new(), false),
                    ));
                }
                let (bz_cost, wts) = plan_bz_weights(&blks, k_dim, target_lb);
                let max_w_p = wts.iter().copied().max().unwrap_or(0);
                let blk_cost = if max_w_p < 64 { bz_cost } else { u64::MAX };
                let u_gray = gray_cost <= blk_cost;
                let cost = blk_cost.min(gray_cost);
                Ok((cost, (blks, wts, u_gray)))
            })?;
        if stop.should_stop() {
            return Ok(Some(result(None, 0, 0, 1)));
        }
        if blocks.is_empty() || best_cost > scaled_max_evals {
            return Ok(None);
        }

        let mut evals = 0u64;
        if use_gray {
            let witness = run_full_gray(
                prob,
                &stab_basis,
                &blocks[0],
                effective_w,
                &stop,
                &mut evals,
                isa_level,
            );
            let complete = u64::from(witness.is_some() || !stop.stopped.load(Ordering::Acquire));
            return Ok(Some(result(witness, evals, complete, 1)));
        }

        let layers = weights.iter().enumerate().flat_map(|(bi, &max_w)| {
            (1..=max_w).map(move |w| (bi, w))
        });
        let units = bz_shard_units(k_dim, layers, shard)?;
        let total_units = units.len() as u64;
        if units.is_empty() {
            return Ok(Some(result(None, 0, 0, 0)));
        }

        let next_u = AtomicUsize::new(0);
        let total_evals = AtomicU64::new(0);
        let completed_units = AtomicU64::new(0);
        let found: Mutex<Option<Witness>> = Mutex::new(None);
        let num_workers = threads.max(1).min(units.len());

        std::thread::scope(|scope| {
            for _ in 0..num_workers {
                let units = &units;
                let blocks = &blocks;
                let stab_basis = &stab_basis;
                let stop = &stop;
                let next_u = &next_u;
                let total_evals = &total_evals;
                let completed_units = &completed_units;
                let found = &found;
                scope.spawn(move || {
                    let n_words = blocks[0].n_words;
                    let sig_words = blocks[0].sig_words;
                    let mut cur_z = vec![0u64; n_words];
                    let mut cur_sig = vec![0u64; sig_words];
                    let mut local_evals = 0u64;
                    let mut local_done = 0u64;
                    loop {
                        if stop.should_stop() {
                            break;
                        }
                        let ui = next_u.fetch_add(1, Ordering::Relaxed);
                        if ui >= units.len() {
                            break;
                        }
                        let (bi, w, i0) = units[ui];
                        let blk = &blocks[bi];
                        let wit_opt = if i0 >= blk.n_active {
                            None
                        } else if w == 1 {
                            local_evals += 1;
                            let row = blk.gen_row(i0);
                            let wt = popcnt_slice_inline(row);
                            if wt > 0 && wt <= effective_w {
                                let sup = words_to_support(row);
                                if verify_sector_witness(prob, stab_basis, &sup) {
                                    Some(Witness {
                                        weight: sup.len(),
                                        support: sup,
                                    })
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            enumerate_from_i0(
                                prob,
                                stab_basis,
                                blk,
                                w,
                                i0,
                                effective_w,
                                &mut cur_z,
                                &mut cur_sig,
                                stop,
                                &mut local_evals,
                                isa_level,
                            )
                        };
                        if let Some(wit) = wit_opt {
                            let mut g = found.lock().unwrap();
                            if g.as_ref().map_or(true, |prev| wit.weight < prev.weight) {
                                *g = Some(wit);
                            }
                            stop.stopped.store(true, Ordering::Release);
                            break;
                        }
                        if stop.stopped.load(Ordering::Acquire) {
                            break;
                        }
                        local_done += 1;
                    }
                    total_evals.fetch_add(local_evals, Ordering::Relaxed);
                    completed_units.fetch_add(local_done, Ordering::Relaxed);
                });
            }
        });

        let witness = found.into_inner().unwrap();
        let evals_tot = total_evals.load(Ordering::Acquire);
        let done_u = completed_units.load(Ordering::Acquire);
        return Ok(Some(result(witness, evals_tot, done_u, total_units)));
    }

    let blocks = build_zimmermann_blocks(prob.n, &gen_basis, &l_x)?;
    if stop.should_stop() {
        return Ok(Some(result(None, 0, 0, 1)));
    }
    if blocks.is_empty() {
        return Ok(None);
    }

    let (bz_cost, weights) = plan_bz_weights(&blocks, k_dim, target_lb);
    let gray_cost = gray_cost_raw;

    // Guard stack depth `w <= 31` for legacy path.
    let max_w_planned = weights.iter().copied().max().unwrap_or(0);
    let use_gray = gray_cost <= bz_cost || max_w_planned >= 32;
    let best_cost = if use_gray { gray_cost } else { bz_cost };
    if best_cost > scaled_max_evals {
        return Ok(None);
    }

    let mut evals = 0u64;
    let witness = if use_gray {
        run_full_gray(
            prob,
            &stab_basis,
            &blocks[0],
            effective_w,
            &stop,
            &mut evals,
            isa_level,
        )
    } else {
        let mut found = None;
        'outer: for (bi, &max_w) in weights.iter().enumerate() {
            if max_w == 0 {
                continue;
            }
            for w in 1..=max_w {
                if stop.should_stop() {
                    break 'outer;
                }
                if let Some(wit) = enumerate_block_weight(
                    prob,
                    &stab_basis,
                    &blocks[bi],
                    w,
                    effective_w,
                    threads,
                    &stop,
                    &mut evals,
                    isa_level,
                ) {
                    found = Some(wit);
                    break 'outer;
                }
            }
        }
        found
    };

    let complete = u64::from(witness.is_some() || !stop.stopped.load(Ordering::Acquire));
    Ok(Some(result(witness, evals, complete, 1)))
}


#[cfg(test)]
mod deadline_tests {
    use super::*;
    use qedist_core::code::{CSSCode, Sector};
    use std::time::Duration;

    #[test]
    fn deadline_interrupts_gray_and_fixed_weight_enumeration() {
        let code = CSSCode::from_sparse(None, 20, &[], &[], 1, vec![], None, &[], &[], None).unwrap();
        let prob = SectorProblem::whole(&code, Sector::X, false);
        let stab = F2Basis::new(20);
        let blk = InfoBlock {
            fresh_count: 20, k_dim: 20, n_words: 1, sig_words: 1,
            n_active: 20, n_zero: 0,
            gen_flat: (0..20).map(|i| 1 << i).collect(),
            sig_flat: vec![1; 20],
        };
        let expired = || EnumerationStop {
            deadline: Some(Instant::now() - Duration::from_secs(1)),
            stopped: AtomicBool::new(false),
        };
        let stop = expired();
        let mut evals = 0;
        assert!(run_full_gray(&prob, &stab, &blk, 0, &stop, &mut evals, IsaLevel::Scalar).is_none());
        assert_eq!(evals, 0);
        assert!(stop.stopped.load(Ordering::Acquire));
        for w in [2, 3] {
            let stop = expired();
            // Start partway through the polling interval and require an in-loop stop.
            let mut evals = 254;
            assert!(enumerate_from_i0(&prob, &stab, &blk, w, 0, 0, &mut [0], &mut [0],
                &stop, &mut evals, IsaLevel::Scalar).is_none());
            assert_eq!(evals, 256);
            assert!(stop.stopped.load(Ordering::Acquire));
        }
        for modern in [false, true] {
            let result = try_solve_bz_until(&prob, 1, false, 4, DEFAULT_BZ_MAX_EVALS,
                None, None, modern, expired().deadline).unwrap().unwrap();
            assert_eq!(result.status, SearchStatus::Incomplete);
            assert_eq!(result.stop_reason, Some("timeout"));
            assert_eq!(result.tasks_completed, 0);
            assert!(result.certified_exclusion_floor().is_none());
        }
    }
}
