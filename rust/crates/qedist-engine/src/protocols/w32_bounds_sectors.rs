//! Wave 32 `W32-B3` (`--w32-bb-sectors` / `+w32bbsect` & `--w32-fold-pairs` / `+w32qpair`):
//! Two-Block Parity/Capacity `SectorProbe` & Column-Verified Coupled Quotient `(w_0, w_1)` `PairTable`.
//!
//! Targets all 2-block / composite-order symmetric Stage-3 codes (`406`, `558`, `620`, `bb_2880_w6`,
//! `420-28-32`, `902-42-38`, `684-*` = `857` Stage-3 core-h!):
//! 1. **Two-Block Partition `V = V_L ⊔ V_R` & Certified `row(H_X)` Block-Parity Vectors (`+w32bbsect`):**
//!    - Auto-detects `V_L ⊔ V_R` from `anchor_site > 0`, 2-orbit symmetry partition, or half split.
//!    - Precomputes certified `row(H_X)` pure-`V_L` and pure-`V_R` parity vectors `(Q_L, S_L)`, `(Q_R, S_R)`
//!      so at every DFS node, exact parity-constrained top-`k` load envelopes `TopLoad_L(l)` and
//!      `TopLoad_R(r)` certify `surviving_left_caps: u64` (`eff_b in 1..=63`)!
//!    - `surviving_left_caps == 0` -> instant `Prune`; `== 1` -> lock all alive `V_L`;
//!      `== (1 << eff_b)` -> lock all alive `V_R`!
//! 2. **Column-Verified Group-Divisor Quotient `(w_0, w_1)` `PairTable` (`+w32qpair`):**
//!    - Finds a subgroup generator `h = gen^d` (`d in 3..=11`) whose orbits fold checks into
//!      `num_cf <= 10` quotient checks (`states <= 1024`), explicitly verifying column-by-column
//!      that `H_bar[:, q1] == H_bar[:, q2]` for all qubits in the same fiber!
//!    - Builds exact superset `[u64; 64]` `(w_0, w_1)` attainability table per quotient syndrome
//!      (retaining `s == 0` profiles and handling `eff_b in 1..=63` safely for `W <= 63`!),
//!      intersecting with `TopLoad_L(w_0) + TopLoad_R(w_1) >= T_4`!
//! - 100% pure portable Rust, deterministic (`gmt`, `gisa`, `gshd` exact).

use std::collections::HashMap;

use qedist_core::symmetry::SymmetryOrbits;

use crate::csr::CsrCode;
use crate::protocols::w30_g6rc::active_dual_g4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::SearchState;

const MAX_SEC_N: usize = 4096;
const MAX_SEC_M: usize = 4096;
const MAX_QUOT_CF: usize = 10; // 2^10 = 1024 states -> 512 KiB PairTable!

/// Certified `row(H_X)` vector `q_vec = XOR_{c in check_combo} H_X[c, :]` supported inside one block.
struct BlockParityCert {
    /// Bitmask over `0..n` (`n_words` words) of `supp(q_vec)`.
    mask: Vec<u64>,
    /// Explicit raw check indices XORed to form `q_vec` (runtime parity = XOR of `unsatisfied(c)`).
    check_combo: Vec<u32>,
    /// True iff `q_vec` covers EVERY site in its block (`|x ∩ block| % 2 == D_q` directly!).
    covers_full_block: bool,
}

/// Column-verified divisor-quotient `(w_0, w_1)` `PairTable` (`num_cf <= 10`, `w_0, w_1 in 0..=63`).
struct QuotientPairTable {
    num_cf: usize,
    /// Raw check indices XORed to form each quotient check `cf in 0..num_cf`.
    cf_checks: Vec<Vec<u32>>,
    /// Flat `states * 64` table: bit `w1` of `pair_reach[s * 64 + w0]` is `1` iff `(w0, w1)` is attainable.
    pair_reach: Vec<u64>,
}

/// Immutable per-`W6Protocol` `W32-B3` sector & quotient table (wrapped in `Arc` for O(1) clone).
pub struct W32SectorTable {
    n: usize,
    nw: usize,
    block_l_mask: Vec<u64>,
    block_r_mask: Vec<u64>,
    cert_l: Option<BlockParityCert>,
    cert_r: Option<BlockParityCert>,
    qpair: Option<QuotientPairTable>,
}

#[inline(always)]
fn first_set_bit(words: &[u64]) -> Option<usize> {
    for (wi, &w) in words.iter().enumerate() {
        if w != 0 {
            return Some((wi << 6) + (w.trailing_zeros() as usize));
        }
    }
    None
}

#[inline(always)]
fn xor_in_place(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

/// Compute a certified `row(H_X)` vector supported PURELY inside `target_mask` (`& !target_mask == 0`),
/// prioritizing `target_mask` itself (`covers_full_block == true`), or a nonzero pure-block row.
fn build_block_parity_cert(
    code: &CsrCode,
    target_mask: &[u64],
    other_mask: &[u64],
) -> Option<BlockParityCert> {
    let nw = code.n_words;
    let m = code.m;
    let mw = code.m_words;
    if m == 0 || nw == 0 {
        return None;
    }

    // Phase 1: Eliminate all `other_mask` bits first to extract pure-`target_mask` rows of `row(H_X)`!
    let mut other_pivs: Vec<Option<(Vec<u64>, Vec<u64>)>> = vec![None; code.n];
    let mut pure_rows: Vec<(Vec<u64>, Vec<u64>)> = Vec::new();
    let mut row_v = vec![0u64; nw];
    let mut row_c = vec![0u64; mw];
    let mut tmp_other = vec![0u64; nw];

    for c in 0..m {
        row_v.fill(0);
        for &q_u32 in code.hr(c) {
            let q = q_u32 as usize;
            row_v[q >> 6] |= 1u64 << (q & 63);
        }
        row_c.fill(0);
        row_c[c >> 6] |= 1u64 << (c & 63);

        loop {
            for w in 0..nw {
                tmp_other[w] = row_v[w] & other_mask[w];
            }
            let Some(p) = first_set_bit(&tmp_other) else {
                // Zero on `other_mask`! Pure `target_mask` row of `row(H_X)`!
                if row_v.iter().any(|&w| w != 0) {
                    pure_rows.push((row_v.clone(), row_c.clone()));
                }
                break;
            };
            if let Some((ref pv, ref pc)) = other_pivs[p] {
                xor_in_place(&mut row_v, pv);
                xor_in_place(&mut row_c, pc);
            } else {
                other_pivs[p] = Some((row_v.clone(), row_c.clone()));
                break;
            }
        }
    }

    if pure_rows.is_empty() {
        return None;
    }

    // Phase 2: Try to represent `target_mask` exactly in `span(pure_rows)` (gives `covers_full_block = true`!).
    let mut tgt_pivs: Vec<Option<(Vec<u64>, Vec<u64>)>> = vec![None; code.n];
    let mut best_pure_idx = 0usize;
    let mut best_pure_wt = 0usize;
    for (idx, (rv, rc)) in pure_rows.iter().enumerate() {
        let wt: usize = rv.iter().map(|&w| w.count_ones() as usize).sum();
        if wt > best_pure_wt {
            best_pure_wt = wt;
            best_pure_idx = idx;
        }
        let mut v = rv.clone();
        let mut cvec = rc.clone();
        while let Some(p) = first_set_bit(&v) {
            if let Some((ref pv, ref pc)) = tgt_pivs[p] {
                xor_in_place(&mut v, pv);
                xor_in_place(&mut cvec, pc);
            } else {
                tgt_pivs[p] = Some((v, cvec));
                break;
            }
        }
    }

    let mut rem = target_mask.to_vec();
    let mut combo = vec![0u64; mw];
    let mut exact_full = true;
    while let Some(p) = first_set_bit(&rem) {
        if let Some((ref pv, ref pc)) = tgt_pivs[p] {
            xor_in_place(&mut rem, pv);
            xor_in_place(&mut combo, pc);
        } else {
            exact_full = false;
            break;
        }
    }

    let (chosen_mask, chosen_combo_words, covers_full_block) = if exact_full {
        (target_mask.to_vec(), combo, true)
    } else {
        let (rv, rc) = &pure_rows[best_pure_idx];
        (rv.clone(), rc.clone(), false)
    };

    let mut check_combo = Vec::new();
    for wi in 0..mw {
        let mut word = chosen_combo_words[wi];
        let base = wi << 6;
        while word != 0 {
            let b = word.trailing_zeros() as usize;
            word &= word - 1;
            let c = base + b;
            if c < m {
                check_combo.push(c as u32);
            }
        }
    }
    if check_combo.is_empty() {
        return None;
    }
    // Sanity check: verify `chosen_mask` is strictly disjoint from `other_mask`.
    debug_assert!((0..nw).all(|w| (chosen_mask[w] & other_mask[w]) == 0));

    Some(BlockParityCert {
        mask: chosen_mask,
        check_combo,
        covers_full_block,
    })
}

fn compose_perm_pow(generator: &[usize], exp: usize) -> Vec<usize> {
    let n = generator.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut base = generator.to_vec();
    let mut tmp = vec![0usize; n];
    let mut e = exp;
    while e > 0 {
        if (e & 1) != 0 {
            for i in 0..n {
                tmp[i] = base[cur[i]];
            }
            cur.copy_from_slice(&tmp);
        }
        e >>= 1;
        if e > 0 {
            for i in 0..n {
                tmp[i] = base[base[i]];
            }
            base.copy_from_slice(&tmp);
        }
    }
    cur
}

fn perm_order_capped(perm: &[usize], cap: usize) -> usize {
    let n = perm.len();
    let mut vis = vec![false; n];
    let mut ord = 1usize;
    for i in 0..n {
        if vis[i] {
            continue;
        }
        let mut cur = i;
        let mut len = 0usize;
        while !vis[cur] {
            vis[cur] = true;
            cur = perm[cur];
            len += 1;
        }
        if len > 1 {
            let g = gcd_usize(ord, len);
            ord = ord.saturating_mul(len / g);
            if ord > cap {
                return 0;
            }
        }
    }
    ord
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Build a column-verified divisor-quotient `(w_0, w_1)` `PairTable` from `gens`.
fn build_quotient_pair_table(
    code: &CsrCode,
    gens: &[Vec<usize>],
    is_right: &[bool],
) -> Option<QuotientPairTable> {
    let n = code.n;
    let m = code.m;
    if gens.is_empty() || n == 0 || m == 0 {
        return None;
    }

    // Build check-support lookup map so we can verify any permutation `h` maps every check to a check!
    let mut check_map: HashMap<Vec<u32>, usize> = HashMap::with_capacity(m * 2);
    for c in 0..m {
        let mut sup = code.hr(c).to_vec();
        sup.sort_unstable();
        check_map.insert(sup, c);
    }

    // Try each generator and small divisor `d in 3..=MAX_QUOT_CF` so `h = gen^d` yields
    // `3 <= num_cf <= MAX_QUOT_CF` check orbits!
    let mut best_table: Option<QuotientPairTable> = None;
    let mut best_cf = 0usize;

    for generator in gens {
        if generator.len() != n {
            continue;
        }
        let ord = perm_order_capped(generator, 16_384);
        if ord < 4 {
            continue;
        }
        // Only try PROPER divisors `d < ord` (`ord / d >= 2`) so `h = generator^d` is a
        // nontrivial quotient fold (never the identity `d == ord`)!
        for d in (2..=MAX_QUOT_CF).rev() {
            if d >= ord || ord % d != 0 || d <= best_cf {
                continue;
            }
            let h = compose_perm_pow(generator, d);
            // Verify `h` acts on checks (`h(hr(c)) == hr(c')`) AND preserves blocks `V_L`/`V_R`!
            if (0..n).any(|q| is_right[q] != is_right[h[q]]) {
                continue;
            }
            let mut c_perm = vec![0usize; m];
            let mut valid_h = true;
            let mut img_buf = Vec::new();
            for c in 0..m {
                img_buf.clear();
                for &q_u32 in code.hr(c) {
                    img_buf.push(h[q_u32 as usize] as u32);
                }
                img_buf.sort_unstable();
                if let Some(&c2) = check_map.get(&img_buf) {
                    c_perm[c] = c2;
                } else {
                    valid_h = false;
                    break;
                }
            }
            if !valid_h {
                continue;
            }

            // Compute check orbits under `c_perm`.
            let mut c_vis = vec![false; m];
            let mut cf_checks: Vec<Vec<u32>> = Vec::new();
            for c in 0..m {
                if c_vis[c] {
                    continue;
                }
                let mut orb = Vec::new();
                let mut cur = c;
                while !c_vis[cur] {
                    c_vis[cur] = true;
                    orb.push(cur as u32);
                    cur = c_perm[cur];
                }
                cf_checks.push(orb);
                if cf_checks.len() > MAX_QUOT_CF {
                    break;
                }
            }
            let num_cf = cf_checks.len();
            if num_cf < 2 || num_cf > MAX_QUOT_CF || num_cf <= best_cf {
                continue;
            }

            // Compute exact `num_cf`-bit quotient column signatures `col_sig[q]` directly from `H_X`,
            // AND explicitly verify `col_sig[q] == col_sig[h[q]]` for EVERY qubit `q` (column-verified!).
            let mut col_sig = vec![0u16; n];
            for (cf, group) in cf_checks.iter().enumerate() {
                let bit = 1u16 << cf;
                for &c_u32 in group {
                    for &q_u32 in code.hr(c_u32 as usize) {
                        col_sig[q_u32 as usize] ^= bit;
                    }
                }
            }
            if (0..n).any(|q| col_sig[q] != col_sig[h[q]]) {
                continue;
            }

            // Build exact superset `(w_0, w_1)` `PairTable` (`[u64; 64]` per syndrome `s in 0..states`)!
            let states = 1usize << num_cf;
            let mut cnt_sig = [vec![0u32; states], vec![0u32; states]];
            for q in 0..n {
                let blk = usize::from(is_right[q]);
                cnt_sig[blk][col_sig[q] as usize] += 1;
            }

            let mut cur = vec![0u64; states * 64];
            let mut nxt = vec![0u64; states * 64];
            cur[0] = 1u64; // (s = 0, w0 = 0, w1 = 0) is reachable!

            // 1. 0/1 relaxation over every distinct `(block, sig)` that appears at least once.
            for sig in 0..states {
                if cnt_sig[0][sig] > 0 {
                    nxt.copy_from_slice(&cur);
                    for s in 0..states {
                        let ns = s ^ sig;
                        let s_base = s * 64;
                        let ns_base = ns * 64;
                        for w0 in 0..63 {
                            nxt[ns_base + w0 + 1] |= cur[s_base + w0];
                        }
                    }
                    core::mem::swap(&mut cur, &mut nxt);
                }
                if cnt_sig[1][sig] > 0 {
                    nxt.copy_from_slice(&cur);
                    for s in 0..states {
                        let ns = s ^ sig;
                        let s_base = s * 64;
                        let ns_base = ns * 64;
                        for w0 in 0..64 {
                            let mask = cur[s_base + w0];
                            if mask != 0 {
                                nxt[ns_base + w0] |= mask << 1;
                            }
                        }
                    }
                    core::mem::swap(&mut cur, &mut nxt);
                }
            }

            // 2. Pair-cancellation closure (`+= 2` in block 0 / block 1 whenever any signature has count >= 2).
            let has_dup_0 = cnt_sig[0].iter().any(|&c| c >= 2);
            let has_dup_1 = cnt_sig[1].iter().any(|&c| c >= 2);
            if has_dup_0 {
                for s in 0..states {
                    let base = s * 64;
                    for w0 in 0..62 {
                        cur[base + w0 + 2] |= cur[base + w0];
                    }
                }
            }
            if has_dup_1 {
                for s in 0..states {
                    let base = s * 64;
                    for w0 in 0..64 {
                        let mut m = cur[base + w0];
                        if m != 0 {
                            m |= m << 2;
                            m |= m << 4;
                            m |= m << 8;
                            m |= m << 16;
                            m |= m << 32;
                            cur[base + w0] = m;
                        }
                    }
                }
            }

            best_cf = num_cf;
            best_table = Some(QuotientPairTable {
                num_cf,
                cf_checks,
                pair_reach: cur,
            });
        }
    }

    best_table
}

impl W32SectorTable {
    /// Build `W32-B3` sector parity certificates and/or divisor-quotient `PairTable`.
    pub fn build(code: &CsrCode, want_sectors: bool, want_qpair: bool) -> Option<Self> {
        if (!want_sectors && !want_qpair)
            || code.n < 4
            || code.m == 0
            || code.n > MAX_SEC_N
            || code.m > MAX_SEC_M
        {
            return None;
        }
        let n = code.n;
        let nw = code.n_words;

        // `CsrCode::from_sector_problem` already folds any cyclic `period` into `code.generators`.
        let gens = code.generators.clone();

        // Auto-detect two-block partition `V_L ⊔ V_R`.
        let mut is_right = vec![false; n];
        let mut split_ok = false;
        if code.anchor_site > 0 && code.anchor_site < n {
            for q in code.anchor_site..n {
                is_right[q] = true;
            }
            split_ok = true;
        } else if !gens.is_empty() {
            if let Ok(orbs) = SymmetryOrbits::compute(n, &gens, 1) {
                let mut reps: Vec<usize> = Vec::new();
                for q in 0..n {
                    let r = orbs.site_rep[q];
                    if !reps.contains(&r) {
                        reps.push(r);
                    }
                }
                if reps.len() == 2 {
                    let r1 = reps[1];
                    for q in 0..n {
                        is_right[q] = orbs.site_rep[q] == r1;
                    }
                    split_ok = true;
                }
            }
        }
        if !split_ok {
            if n % 2 != 0 {
                return None;
            }
            let half = n / 2;
            for q in half..n {
                is_right[q] = true;
            }
        }

        let mut block_l_mask = vec![0u64; nw];
        let mut block_r_mask = vec![0u64; nw];
        for q in 0..n {
            if is_right[q] {
                block_r_mask[q >> 6] |= 1u64 << (q & 63);
            } else {
                block_l_mask[q >> 6] |= 1u64 << (q & 63);
            }
        }

        let cert_l = if want_sectors {
            build_block_parity_cert(code, &block_l_mask, &block_r_mask)
        } else {
            None
        };
        let cert_r = if want_sectors {
            build_block_parity_cert(code, &block_r_mask, &block_l_mask)
        } else {
            None
        };
        let qpair = if want_qpair {
            build_quotient_pair_table(code, &gens, &is_right)
        } else {
            None
        };

        if cert_l.is_none() && cert_r.is_none() && qpair.is_none() {
            return None;
        }

        Some(Self {
            n,
            nw,
            block_l_mask,
            block_r_mask,
            cert_l,
            cert_r,
            qpair,
        })
    }

    #[inline(always)]
    fn cert_parity(state: &SearchState, cert: &BlockParityCert) -> usize {
        let mut par = 0usize;
        for &c_u32 in &cert.check_combo {
            par ^= usize::from(state.unsatisfied(c_u32 as usize));
        }
        par
    }

    /// Count load-4 histogram `[c0, c1, c2, c3, c4]` over sites matching `mask` in active dual.
    #[inline]
    fn count_hist(
        state: &SearchState,
        is_d4: bool,
        use_u_alive: bool,
        nw: usize,
        mask_a: &[u64],
        mask_b: Option<&[u64]>,
        invert_b: bool,
    ) -> [usize; 5] {
        let mut cnt = [0usize; 5];
        for w in 0..nw {
            let mut fm = state.free_mask[w] & mask_a[w];
            if use_u_alive {
                fm &= state.u_alive[w];
            }
            if let Some(mb) = mask_b {
                fm &= if invert_b { !mb[w] } else { mb[w] };
            }
            if fm == 0 {
                continue;
            }
            if is_d4 {
                let b2 = state.d4_scratch.b2[w] & fm;
                let open = fm & !b2;
                let b1 = state.d4_scratch.b1[w] & open;
                let b0 = state.d4_scratch.b0[w] & open;
                let c4 = b2.count_ones() as usize;
                let c3 = (b1 & b0).count_ones() as usize;
                let c2 = (b1 & !b0).count_ones() as usize;
                let c1 = (!b1 & b0).count_ones() as usize;
                let tot = fm.count_ones() as usize;
                cnt[4] += c4;
                cnt[3] += c3;
                cnt[2] += c2;
                cnt[1] += c1;
                cnt[0] += tot - (c4 + c3 + c2 + c1);
            } else {
                let g2 = state.load_ge2[w] & fm;
                let g1 = state.load_ge1[w] & fm & !g2;
                let c4 = g2.count_ones() as usize;
                let c2 = g1.count_ones() as usize;
                let tot = fm.count_ones() as usize;
                cnt[4] += c4;
                cnt[2] += c2;
                cnt[0] += tot - (c4 + c2);
            }
        }
        cnt
    }

    /// Exact sum of top-`k` loads from histogram `cnt[0..=4]`, returning `None` if `k > sum(cnt)`.
    #[inline(always)]
    fn top_k_hist(cnt: &[usize; 5], k: usize) -> Option<i64> {
        let mut rem = k;
        let t4 = rem.min(cnt[4]);
        rem -= t4;
        let t3 = rem.min(cnt[3]);
        rem -= t3;
        let t2 = rem.min(cnt[2]);
        rem -= t2;
        let t1 = rem.min(cnt[1]);
        rem -= t1;
        let t0 = rem.min(cnt[0]);
        rem -= t0;
        if rem > 0 {
            return None;
        }
        Some((t4 * 4 + t3 * 3 + t2 * 2 + t1) as i64)
    }

    /// Exact parity-constrained `top_k_block[0..=eff_b]` for one block (`-1` = infeasible).
    fn block_envelope(
        &self,
        state: &SearchState,
        is_d4: bool,
        use_u_alive: bool,
        block_mask: &[u64],
        cert: Option<&BlockParityCert>,
        eff_b: usize,
        out: &mut [i64; 64],
    ) {
        out[..=eff_b].fill(-1);
        match cert {
            None => {
                let cnt = Self::count_hist(state, is_d4, use_u_alive, self.nw, block_mask, None, false);
                for k in 0..=eff_b {
                    if let Some(s) = Self::top_k_hist(&cnt, k) {
                        out[k] = s;
                    }
                }
            }
            Some(c) if c.covers_full_block => {
                let par = Self::cert_parity(state, c);
                let cnt = Self::count_hist(state, is_d4, use_u_alive, self.nw, block_mask, None, false);
                for k in (par..=eff_b).step_by(2) {
                    if let Some(s) = Self::top_k_hist(&cnt, k) {
                        out[k] = s;
                    }
                }
            }
            Some(c) => {
                let par = Self::cert_parity(state, c);
                let cnt_in = Self::count_hist(
                    state,
                    is_d4,
                    use_u_alive,
                    self.nw,
                    block_mask,
                    Some(&c.mask),
                    false,
                );
                let cnt_out = Self::count_hist(
                    state,
                    is_d4,
                    use_u_alive,
                    self.nw,
                    block_mask,
                    Some(&c.mask),
                    true,
                );
                let mut top_in = [-1i64; 64];
                let mut top_out = [-1i64; 64];
                for k in 0..=eff_b {
                    if let Some(s) = Self::top_k_hist(&cnt_in, k) {
                        top_in[k] = s;
                    }
                    if let Some(s) = Self::top_k_hist(&cnt_out, k) {
                        top_out[k] = s;
                    }
                }
                for k in 0..=eff_b {
                    let mut best = -1i64;
                    let mut ki = par;
                    while ki <= k {
                        let ti = top_in[ki];
                        let to = top_out[k - ki];
                        if ti >= 0 && to >= 0 && ti + to > best {
                            best = ti + to;
                        }
                        ki += 2;
                    }
                    out[k] = best;
                }
            }
        }
    }

    /// Evaluate `+w32bbsect` & `+w32qpair` after `D2`/`S18` (`w6.rs::post_dual_w6`).
    pub fn post_dual_probe(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
        allow_lock: bool,
        trace_tag: &'static str,
    ) -> PruneDecision {
        if state.sw <= 0 || code.n != self.n {
            return PruneDecision::Continue;
        }
        let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
        if eff_b == 0 || eff_b > 63 {
            return PruneDecision::Continue;
        }
        let Some((g4, is_d4)) = active_dual_g4(code, state, wt, budget) else {
            return PruneDecision::Continue;
        };
        if is_d4 && state.s12_exact_wt && !code.parity.even {
            return PruneDecision::Continue;
        }
        if g4 < 0 {
            if is_d4 && state.d4_prefix_dep {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            state.set_trace_tag(trace_tag);
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        // Only run when dual is reasonably tight (`g4 <= 24`) or `qpair` is active.
        if g4 > 24 && self.qpair.is_none() {
            return PruneDecision::Continue;
        }
        let t4 = if is_d4 {
            if state.d4_scratch.total < 0 {
                return PruneDecision::Continue;
            }
            state.d4_scratch.total
        } else {
            if state.completion_total < 0 {
                return PruneDecision::Continue;
            }
            2 * state.completion_total
        };
        let use_u_alive = state.u_alive_valid && state.u_alive.len() >= self.nw;
        let dual_pdep = (is_d4 || use_u_alive) && state.d4_prefix_dep;

        // 1. Exact per-block parity-constrained top-`k` load envelopes `env_l[0..=eff_b]`, `env_r[0..=eff_b]`.
        let mut env_l = [-1i64; 64];
        let mut env_r = [-1i64; 64];
        self.block_envelope(
            state,
            is_d4,
            use_u_alive,
            &self.block_l_mask,
            self.cert_l.as_ref(),
            eff_b,
            &mut env_l,
        );
        self.block_envelope(
            state,
            is_d4,
            use_u_alive,
            &self.block_r_mask,
            self.cert_r.as_ref(),
            eff_b,
            &mut env_r,
        );

        // 2. Optional coupled quotient `(w0, w1)` reachability row for current quotient syndrome.
        let qpair_row: Option<&[u64]> = self.qpair.as_ref().map(|qp| {
            let mut syn = 0usize;
            for cf in 0..qp.num_cf {
                let mut par = false;
                for &c_u32 in &qp.cf_checks[cf] {
                    par ^= state.unsatisfied(c_u32 as usize);
                }
                if par {
                    syn |= 1usize << cf;
                }
            }
            &qp.pair_reach[syn * 64..(syn + 1) * 64]
        });

        // 3. Intersect all constraints into `surviving_left_caps: u64`.
        let mut surviving_left_caps = 0u64;
        let need_even = code.parity.even;
        let wt_par = wt & 1;

        for w0 in 0..=eff_b {
            let tl = env_l[w0];
            if tl < 0 {
                continue;
            }
            let max_w1 = eff_b - w0;
            let qp_mask = qpair_row.map(|r| r[w0]).unwrap_or(u64::MAX);
            if qp_mask == 0 {
                continue;
            }
            for w1 in 0..=max_w1 {
                if need_even && ((wt_par + w0 + w1) & 1) != 0 {
                    continue;
                }
                if ((qp_mask >> w1) & 1) == 0 {
                    continue;
                }
                let tr = env_r[w1];
                if tr >= 0 && tl + tr >= t4 {
                    surviving_left_caps |= 1u64 << w0;
                    break;
                }
            }
        }

        if surviving_left_caps == 0 {
            if dual_pdep {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            state.set_trace_tag(trace_tag);
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        // Exact whole-block lock when `w0 == 0` ONLY (`== 1`) or `w0 == eff_b` ONLY (`== 1 << eff_b`)!
        let lock_block = if surviving_left_caps == 1u64 {
            Some(&self.block_l_mask)
        } else if surviving_left_caps == (1u64 << eff_b) {
            Some(&self.block_r_mask)
        } else {
            None
        };

        if let Some(bmask) = lock_block {
            if allow_lock {
                state.s1_unit_q.clear();
                state.s1_sat_q.clear();
                let mut blocked = 0usize;
                let mut zero_avail = false;
                let mut mutated_d4 = false;
                'blk: for w in 0..self.nw {
                    let mut m = state.free_mask[w] & bmask[w];
                    let base = w << 6;
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let q = base + bit;
                        if q >= self.n {
                            break;
                        }
                        if !state.block_site_and_queue_unit(code, q) {
                            zero_avail = true;
                            break 'blk;
                        }
                        let b = 1u64 << bit;
                        if state.u_alive_valid && w < state.u_alive.len() && (state.u_alive[w] & b) != 0 {
                            state.u_alive[w] &= !b;
                            state.u_alive_count -= 1;
                        }
                        if state.d4_valid && w < state.d4_scratch.b0.len() {
                            state.d4_scratch.b0[w] &= !b;
                            state.d4_scratch.b1[w] &= !b;
                            state.d4_scratch.b2[w] &= !b;
                            mutated_d4 = true;
                        }
                        if state.used_bitboard_d2 && w < state.load_ge1.len() {
                            state.load_ge1[w] &= !b;
                            state.load_ge2[w] &= !b;
                        }
                        blocked += 1;
                    }
                }
                if dual_pdep && (blocked > 0 || zero_avail) {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    if mutated_d4 {
                        state.d4_pure_row_h = false;
                        state.d4_prefix_dep = true;
                    }
                }
                let created_unit = !state.s1_unit_q.is_empty();
                state.s1_unit_q.clear();
                state.s1_sat_q.clear();
                if created_unit {
                    state.s1_need_full_scan = true;
                }
                if zero_avail || (state.u_alive_valid && state.u_alive_count == 0) {
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                if blocked > 0 && (created_unit || blocked >= 4) && state.g6rc_restarts < 2 {
                    state.s1_need_full_scan = true;
                    state.g6rc_restarts += 1;
                    state.s18_rearm = true;
                    state.prep_restart = true;
                }
            }
        }

        PruneDecision::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn bbsect_parity_envelope_prunes_impossible_split_and_locks_empty_block() {
        // 8-site two-block code (`V_L = {0..4}`, `V_R = {4..8}`):
        // Checks: c0=[0,1,2,3] (pure V_L!), c1=[4,5,6,7] (pure V_R!), c2=[0,1,4,5], c3=[2,3,6,7].
        // When `c0` is satisfied (`par_L = 0`) and `c1` is UNSATISFIED (`par_R = 1`),
        // `w0` MUST be EVEN (`0, 2, ...`) and `w1` MUST be ODD (`1, 3, ...`)!
        // With budget = 2 (`eff_b = 2`):
        // - Only `(w0=0, w1=1)` is parity-feasible (since `(w0=2, w1=1)` needs weight 3 > 2!).
        // - If valid dual has `total = 6` (`load4 = 4` on V_R sites, `load4 = 4` on V_L sites):
        //   top_L(0) + top_R(1) = 0 + 4 = 4 < 6 -> PRUNES IMMEDIATELY!
        // - If valid dual has `total = 4` (satisfied by `(w0=0, w1=1)`):
        //   `surviving_left_caps == 1u64` (`w0 == 0` ONLY!) -> LOCKS ALL OF `V_L`!
        let prob = SectorProblem {
            label: "w32_sect_test".to_string(),
            sector: Sector::Z,
            n: 8,
            checks: vec![
                BitVec::from_support(8, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(8, &[4, 5, 6, 7]).unwrap(),
                BitVec::from_support(8, &[0, 1, 4, 5]).unwrap(),
                BitVec::from_support(8, &[2, 3, 6, 7]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 4,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let tbl = W32SectorTable::build(&code, true, false).expect("sector table");

        // Case 1 (Envelope prune with `g4 == 0 >= 0` & reachable syndrome):
        // Select site 5 (`wt = 1`) and block site 4 (`free = {0,1,2,3,6,7}`):
        //   c1=[4,5,6,7] & c2=[0,1,4,5] are unsatisfied (`par_L = 0, par_R = 1`).
        //   Realizable D4 = `4*c2` (`c2 ∩ F = {0, 1} ⊆ V_L`): `load4[0]=4, load4[1]=4`, `T_4 = 4`.
        //   At `budget = 1` (`eff_b = 1`), `g4 = 4 - 4 = 0` and naive `Top-1 = 4 >= 4` (cannot prune!),
        //   yet `SectorProbe` knows `(w0=0, w1=1)` is the only parity-feasible pair and
        //   `env_L(0) + env_R(1) = 0 + 0 = 0 < 4` -> PRUNES IMMEDIATELY!
        let mut st = SearchState::new(&code, 8);
        st.block_site(&code, 5);
        st.flip_add(&code, 5, false);
        st.block_site(&code, 4);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = (1 << 0) | (1 << 1); // 4*c2 on free {0, 1}
        st.d4_scratch.total = 4;
        let dec = tbl.post_dual_probe(&code, &mut st, 1, 1, true, "test_sect_prune");
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Fractional)));

        // Case 2 (Endpoint lock with `g4 == 0 >= 0` & reachable syndrome):
        // Select site 5 (`wt = 1`, `free = {0,1,2,3,4,6,7}`), realizable D4 = `4*c1` (`load4=4` on `{4,6,7}`, `T_4=4`):
        // at `budget = 1` (`eff_b = 1`), ONLY `(w0=0, w1=1)` survives -> locks all of V_L `{0..4}`!
        let mut st2 = SearchState::new(&code, 8);
        st2.block_site(&code, 5);
        st2.flip_add(&code, 5, false);
        st2.d4_valid = true;
        st2.d4_pure_row_h = true;
        st2.d4_scratch.ensure_words(code.n_words);
        st2.d4_scratch.b2[0] = (1 << 4) | (1 << 6) | (1 << 7); // 4*c1 on free {4, 6, 7}
        st2.d4_scratch.total = 4;
        let dec2 = tbl.post_dual_probe(&code, &mut st2, 1, 1, true, "test_sect_lock");
        assert!(matches!(dec2, PruneDecision::Continue));
        for q in 0..4 {
            assert!(st2.is_forbidden(q), "V_L site {q} must be locked when w0==0 only");
        }
        for q in 4..8 {
            if q != 5 {
                assert!(!st2.is_forbidden(q), "V_R site {q} must stay free");
            }
        }
    }

    #[test]
    fn qpair_cyclic_2orbit_builds_and_matches_p0_exact_parity() {
        // 12-qubit 2-orbit cyclic code (order 6 = 3 * 2 -> proper divisor 3 gives 3 check fibers!):
        // Checks: c_i = {i, (i+1)%6, 6 + i, 6 + (i+2)%6} for i in 0..6.
        let mut checks = Vec::new();
        for i in 0..6 {
            checks.push(
                BitVec::from_support(12, &[i, (i + 1) % 6, 6 + i, 6 + (i + 2) % 6]).unwrap(),
            );
        }
        let cyc: Vec<usize> = (0..6)
            .map(|i| (i + 1) % 6)
            .chain((0..6).map(|i| 6 + (i + 1) % 6))
            .collect();
        let prob = SectorProblem {
            label: "w32_qpair_test".to_string(),
            sector: Sector::Z,
            n: 12,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![cyc],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let tbl = W32SectorTable::build(&code, true, true).expect("qpair table");
        let qp = tbl
            .qpair
            .as_ref()
            .expect("must build proper divisor quotient PairTable");
        assert_eq!(qp.num_cf, 3, "must fold order-6 checks into 3 proper fibers, not identity 6");

        for cutoff in [2usize, 3, 4, 5] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_qp = crate::protocols::run_sector_problem_by_name(
                "w28-base+w32bbsect+w32qpair",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_qp.status, "cutoff={cutoff}");
            if let Some(ref w) = r_qp.witness {
                assert!(w.weight <= cutoff);
            }
        }
    }
}
