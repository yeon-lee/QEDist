#![forbid(unsafe_code)]
//! Wave-10 Pillar 10B — Native `Q = 60` `M1(1b)` + Transactional Multi-Hop Deep-SPD (`NEON19-4`)
//! and Lossless `Q = 60 -> Q = 12` Exact Quantizer (`#174`/`#175`/`#176`).
//!
//! - 100% pure-`H_X` integer dual certificate (`0 <= c60[v] <= 60`, valid even under `s12_exact_wt`).
//! - Zero heap allocations on steady-state hot path (worker-local `Spd60Scratch` with epoch arrays).
//! - Enforces all `@verifier` `#175` #3 guards:
//!   1. `quantize_q60_to_q12_exact` returns `Option<i64>` (`None` = fail closed if ANY live `v60`
//!      lies outside `0..=60` — NEVER silently clamps downward!).
//!   2. Trial `tent` stays in `i16` (no `u8` overflow on depth-6 cascades), FIFO queue uses an
//!      `in_queue_epoch` flag (recomputing `ex = tent[u] - 60` on pop), and every even relief row
//!      `e \ {u}` is restricted strictly to live sites in `F`.

pub const SPD60_Q: i32 = 60;
pub const SPD60_STEPS: [i16; 9] = [15, 12, 10, 6, 5, 4, 3, 2, 1];
/// Wave-12 `A1`: compact 5-step ladder for bounded-trial Deep-SPD (`max_trials > 0`).
pub const SPD60_STEPS_FAST: [i16; 5] = [15, 10, 5, 2, 1];
const MAX_QUEUE: usize = 16;
const MAX_TOUCHED: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Spd60Params {
    pub max_rounds: u8,    // default: 1 (Tier-1) / 2 (Tier-2)
    pub max_depth: u8,     // default: 3 (Tier-1) / 4 (Tier-2)
    pub max_ops: u8,       // default: 8 (Tier-1) / 12 (Tier-2)
    pub max_even_deg: u16, // default: 16 (all code checks have deg <= 12)
    pub max_gap60: i64,    // default: 240 (Tier-1) / 300 (Tier-2)
    /// Wave-12 `A1`: cap TOTAL Deep-SPD BFS trials (failed + committed); `0` = unlimited legacy.
    pub max_trials: u16,
}

impl Default for Spd60Params {
    fn default() -> Self {
        Self::tier1_default()
    }
}

impl Spd60Params {
    pub const fn tier1_default() -> Self {
        Self {
            max_rounds: 1,
            max_depth: 3,
            max_ops: 8,
            max_even_deg: 16,
            max_gap60: 240,
            max_trials: 24,
        }
    }

    pub const fn tier2_default() -> Self {
        Self {
            max_rounds: 2,
            max_depth: 4,
            max_ops: 12,
            max_even_deg: 16,
            max_gap60: 300,
            max_trials: 36,
        }
    }

    /// Wave-12 `A1`: `M1(1b)`-only fast path (~2 us, zero Deep-SPD BFS).
    pub const fn m1_only() -> Self {
        Self {
            max_rounds: 0,
            max_depth: 0,
            max_ops: 8,
            max_even_deg: 16,
            max_gap60: 240,
            max_trials: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DualRowOrder {
    Ascending,
    Descending,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Spd60Outcome {
    PrunedEmptyOddCheck,
    PrunedByBound { total_60: i32 },
    Survived { total_60: i32 },
}

/// Reusable worker-local scratch for zero-allocation `Q=60` `M1(1b)` + Deep-SPD (`#175` #3b, `#182`).
#[derive(Default)]
pub struct Spd60Scratch {
    raw_odds: Vec<usize>,
    odd_rows: Vec<(usize, usize)>, // (live_deg, row_id)
    tent: Vec<i32>,                // i32 + checked_add eliminates multi-predecessor DAG overflow!
    touched: Vec<usize>,
    touched_epoch: Vec<u32>,
    relieved_epoch: Vec<u32>,
    in_queue_epoch: Vec<u32>,
    queue: [(usize, u8); MAX_QUEUE],
    epoch: u32,
}

impl Spd60Scratch {
    #[inline]
    fn ensure_n(&mut self, n: usize) {
        if self.tent.len() < n {
            self.tent.resize(n, 0);
            self.touched_epoch.resize(n, 0);
            self.relieved_epoch.resize(n, 0);
            self.in_queue_epoch.resize(n, 0);
        }
    }

    #[inline]
    fn next_epoch(&mut self, n: usize) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.touched_epoch[..n].fill(0);
            self.relieved_epoch[..n].fill(0);
            self.in_queue_epoch[..n].fill(0);
            self.epoch = 1;
        }
        self.epoch
    }
}

#[inline]
fn bit_is_set(words: &[u64], idx: usize) -> bool {
    ((words.get(idx >> 6).copied().unwrap_or(0) >> (idx & 63)) & 1) != 0
}

/// Exact lossless `Q = 60 -> Q = 12` quantization (`Cond C19-Q60-1`, `#175` Guard #3a).
/// Fails closed (`None`) if `tot60 < 0` or ANY live site `v` has `c60[v]` outside `0..=60`
/// (NEVER silently clamps downward!).
#[inline]
pub fn quantize_q60_to_q12_exact(
    c60: &[i16],
    live_words: &[u64],
    n: usize,
    tot60: i32,
    out_c12: &mut [u8],
) -> Option<i64> {
    if c60.len() < n || out_c12.len() < n || tot60 < 0 {
        return None;
    }
    out_c12[..n].fill(0);
    let nw = n.div_ceil(64);
    if live_words.len() < nw {
        return None;
    }
    for w in 0..nw {
        let mut bits = live_words[w];
        let base = w << 6;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let v = base + tz;
            if v >= n {
                break;
            }
            let v60 = c60[v];
            if !(0..=60).contains(&v60) {
                return None;
            }
            // `5 * c12 >= v60` ALWAYS, and `v60 <= 60 => (v60 + 4) / 5 <= 12`.
            out_c12[v] = ((v60 + 4) / 5) as u8;
        }
    }
    Some(if tot60 == 0 {
        0
    } else {
        (i64::from(tot60) + 4) / 5
    })
}

/// Validate initial `0 <= c60[v] <= cap(v) <= 60` on all live sites (auto-vectorized fast-path!).
#[inline]
fn validate_c60_live_capped(
    c60: &[i16],
    live_words: &[u64],
    n: usize,
    q_art_cap: Option<&[i16]>,
) -> bool {
    if c60.len() < n {
        return false;
    }
    if let Some(caps) = q_art_cap {
        if caps.len() < n {
            return false;
        }
        let nw = n.div_ceil(64);
        for w in 0..nw {
            let mut bits = live_words.get(w).copied().unwrap_or(0);
            let base = w << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let v = base + tz;
                if v < n {
                    let cap = caps[v];
                    if !(1..=60).contains(&cap) || !(0..=cap).contains(&c60[v]) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
    if !c60[..n].iter().any(|&v| !(0..=60).contains(&v)) {
        return true;
    }
    let nw = n.div_ceil(64);
    for w in 0..nw {
        let mut bits = live_words.get(w).copied().unwrap_or(0);
        let base = w << 6;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let v = base + tz;
            if v < n && !(0..=60).contains(&c60[v]) {
                return false;
            }
        }
    }
    true
}

/// Stage 1 (`M1(1b)` 1-blocker relief at `Q = 60`) + Stage 2 (Transactional Multi-Hop Deep-SPD
/// at `Q = 60`, `NEON19-4`). Mutates `c60[..n]` strictly preserving `0 <= c60[v] <= 60` on all
/// live sites `F` and `sum_{v in z} c60[v] >= total_60` for EVERY completion `z subset F`.
#[allow(clippy::too_many_arguments)]
pub fn run_m1_and_deep_spd_q60<'a, FR, FC>(
    n: usize,
    m: usize,
    row_qubits: FR,
    col_checks: FC,
    live_words: &[u64],
    odd_words: &[u64],
    c60: &mut [i16],
    total_60: i32,
    eff_b: usize,
    params: Spd60Params,
    sc: &mut Spd60Scratch,
) -> Spd60Outcome
where
    FR: Fn(usize) -> &'a [u32],
    FC: Fn(usize) -> &'a [u32],
{
    run_m1_and_deep_spd_q60_ext(
        n,
        m,
        row_qubits,
        col_checks,
        live_words,
        odd_words,
        c60,
        total_60,
        eff_b,
        params,
        DualRowOrder::Ascending,
        None,
        sc,
    )
}

/// Extended `Q = 60` `M1(1b)` + Deep-SPD supporting `DualRowOrder::Descending` and optional
/// per-site upper caps `q_art_cap[v] in 1..=60` (used strictly inside isolated `NEON19-MB`, `#209`).
#[allow(clippy::too_many_arguments)]
pub fn run_m1_and_deep_spd_q60_ext<'a, FR, FC>(
    n: usize,
    m: usize,
    row_qubits: FR,
    col_checks: FC,
    live_words: &[u64],
    odd_words: &[u64],
    c60: &mut [i16],
    mut total_60: i32,
    eff_b: usize,
    params: Spd60Params,
    row_order: DualRowOrder,
    q_art_cap: Option<&[i16]>,
    sc: &mut Spd60Scratch,
) -> Spd60Outcome
where
    FR: Fn(usize) -> &'a [u32],
    FC: Fn(usize) -> &'a [u32],
{
    if n == 0 || m == 0 || total_60 < 0 || !validate_c60_live_capped(c60, live_words, n, q_art_cap) {
        return Spd60Outcome::Survived { total_60 };
    }
    let limit = i64::from(SPD60_Q).saturating_mul(eff_b as i64);
    if i64::from(total_60) > limit {
        return Spd60Outcome::PrunedByBound { total_60 };
    }
    let nw = n.div_ceil(64);
    let mw = m.div_ceil(64);
    if live_words.len() < nw || odd_words.len() < mw {
        return Spd60Outcome::Survived { total_60 };
    }
    let cap_of = |v: usize| -> i16 {
        match q_art_cap {
            Some(caps) => caps[v],
            None => 60i16,
        }
    };

    sc.ensure_n(n);
    sc.raw_odds.clear();
    sc.odd_rows.clear();

    // Collect all live odd checks (in Ascending or Descending row order) + direct greedy slack harvest!
    for wi in 0..mw {
        let mut sw = odd_words[wi];
        let base = wi << 6;
        while sw != 0 {
            let r = base + (sw.trailing_zeros() as usize);
            sw &= sw - 1;
            if r >= m {
                break;
            }
            sc.raw_odds.push(r);
        }
    }
    if row_order == DualRowOrder::Descending {
        sc.raw_odds.reverse();
    }

    for idx_r in 0..sc.raw_odds.len() {
        let r = sc.raw_odds[idx_r];
        let mut deg = 0usize;
        let mut min_slack = 60i16;
        for &q_u32 in row_qubits(r) {
            let v = q_u32 as usize;
            if v < n && bit_is_set(live_words, v) {
                deg += 1;
                let sl = cap_of(v) - c60[v];
                if sl < min_slack {
                    min_slack = sl;
                }
            }
        }
        if deg == 0 {
            return Spd60Outcome::PrunedEmptyOddCheck;
        }
        if min_slack > 0 {
            for &q_u32 in row_qubits(r) {
                let v = q_u32 as usize;
                if v < n && bit_is_set(live_words, v) {
                    c60[v] += min_slack;
                }
            }
            total_60 = total_60.saturating_add(i32::from(min_slack));
            if i64::from(total_60) > limit {
                return Spd60Outcome::PrunedByBound { total_60 };
            }
        }
        sc.odd_rows.push((deg, r));
    }

    if sc.odd_rows.is_empty() {
        return Spd60Outcome::Survived { total_60 };
    }
    match row_order {
        DualRowOrder::Ascending => sc.odd_rows.sort_unstable(),
        DualRowOrder::Descending => {
            sc.odd_rows
                .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        }
    }

    let max_even_deg = usize::from(params.max_even_deg);

    // Stage 1: Fast `M1(1b)` 1-blocker even-check relief (`§2.2` #2).
    let mut m1_ops = 0usize;
    let m1_cap = usize::from(params.max_ops).max(8);
    let odd_len = sc.odd_rows.len();
    for idx in 0..odd_len {
        if m1_ops >= m1_cap {
            break;
        }
        let r = sc.odd_rows[idx].1;
        let mut sat_cnt = 0usize;
        let mut blocker = 0usize;
        let mut min_other_slack = 60i16;
        for &q_u32 in row_qubits(r) {
            let v = q_u32 as usize;
            if v < n && bit_is_set(live_words, v) {
                let sl = cap_of(v) - c60[v];
                if sl == 0 {
                    sat_cnt += 1;
                    blocker = v;
                    if sat_cnt > 1 {
                        break;
                    }
                } else if sl < min_other_slack {
                    min_other_slack = sl;
                }
            }
        }
        if sat_cnt != 1 || min_other_slack <= 0 {
            continue;
        }
        let mut best_e: Option<(usize, i16, usize)> = None;
        for &e_u32 in col_checks(blocker) {
            let e = e_u32 as usize;
            if e >= m || bit_is_set(odd_words, e) {
                continue;
            }
            let mut deg_e = 0usize;
            let mut s_e = 60i16;
            for &q_u32 in row_qubits(e) {
                let v = q_u32 as usize;
                if v < n && bit_is_set(live_words, v) {
                    deg_e += 1;
                    if v != blocker {
                        let sl = cap_of(v) - c60[v];
                        if sl < s_e {
                            s_e = sl;
                        }
                    }
                }
            }
            if deg_e == 0 || deg_e > max_even_deg || s_e <= 0 {
                continue;
            }
            let better = match best_e {
                None => true,
                Some((be, bs, bd)) => {
                    s_e > bs || (s_e == bs && (deg_e < bd || (deg_e == bd && e < be)))
                }
            };
            if better {
                best_e = Some((e, s_e, deg_e));
            }
        }
        let Some((e, s_e, _)) = best_e else {
            continue;
        };
        let delta = s_e.min(min_other_slack).min(c60[blocker]);
        if delta <= 0 {
            continue;
        }
        c60[blocker] -= delta;
        for &q_u32 in row_qubits(e) {
            let v = q_u32 as usize;
            if v < n && v != blocker && bit_is_set(live_words, v) {
                c60[v] += delta;
            }
        }
        m1_ops += 1;
        for &r2_u32 in col_checks(blocker) {
            let r2 = r2_u32 as usize;
            if r2 >= m || !bit_is_set(odd_words, r2) {
                continue;
            }
            let mut ms = 60i16;
            for &q_u32 in row_qubits(r2) {
                let v = q_u32 as usize;
                if v < n && bit_is_set(live_words, v) {
                    let sl = cap_of(v) - c60[v];
                    if sl < ms {
                        ms = sl;
                    }
                }
            }
            if ms > 0 {
                for &q_u32 in row_qubits(r2) {
                    let v = q_u32 as usize;
                    if v < n && bit_is_set(live_words, v) {
                        c60[v] += ms;
                    }
                }
                total_60 = total_60.saturating_add(i32::from(ms));
                if i64::from(total_60) > limit {
                    return Spd60Outcome::PrunedByBound { total_60 };
                }
            }
        }
    }

    // Stage 2: Transactional Multi-Hop Barahona-Groetschel Deep-SPD at `Q = 60` (`§2.2` #3 + `#175` #3b).
    let max_rounds = usize::from(params.max_rounds);
    let max_depth = params.max_depth;
    let max_ops = usize::from(params.max_ops);
    if max_rounds == 0 || max_depth == 0 || max_ops == 0 {
        return Spd60Outcome::Survived { total_60 };
    }

    let max_trials = if params.max_trials == 0 {
        usize::MAX
    } else {
        usize::from(params.max_trials)
    };
    let steps: &[i16] = if params.max_trials > 0 {
        &SPD60_STEPS_FAST
    } else {
        &SPD60_STEPS
    };

    let mut ops_used = 0usize;
    let mut trials_used = 0usize;
    for _round in 0..max_rounds {
        let mut any_gain = false;
        for idx in 0..odd_len {
            if ops_used >= max_ops || trials_used >= max_trials {
                return Spd60Outcome::Survived { total_60 };
            }
            let r = sc.odd_rows[idx].1;

            for &step in steps {
                if trials_used >= max_trials {
                    return Spd60Outcome::Survived { total_60 };
                }
                trials_used += 1;
                let ep = sc.next_epoch(n);
                sc.touched.clear();
                let mut q_head = 0usize;
                let mut q_tail = 0usize;
                let mut aborted = false;

                for &q_u32 in row_qubits(r) {
                    let v = q_u32 as usize;
                    if v < n && bit_is_set(live_words, v) {
                        if sc.touched_epoch[v] != ep {
                            if sc.touched.len() >= MAX_TOUCHED {
                                aborted = true;
                                break;
                            }
                            sc.touched_epoch[v] = ep;
                            sc.tent[v] = i32::from(c60[v]);
                            sc.touched.push(v);
                        }
                        let Some(next_v) = sc.tent[v].checked_add(i32::from(step)) else {
                            aborted = true;
                            break;
                        };
                        sc.tent[v] = next_v;
                        if sc.tent[v] > i32::from(cap_of(v)) && sc.in_queue_epoch[v] != ep {
                            if q_tail >= MAX_QUEUE {
                                aborted = true;
                                break;
                            }
                            sc.in_queue_epoch[v] = ep;
                            sc.queue[q_tail] = (v, 0);
                            q_tail += 1;
                        }
                    }
                }

                while !aborted && q_head < q_tail {
                    let (u, depth) = sc.queue[q_head];
                    q_head += 1;
                    sc.in_queue_epoch[u] = 0;

                    let cap_u = i32::from(cap_of(u));
                    let ex: i32 = sc.tent[u] - cap_u;
                    if ex <= 0 {
                        continue;
                    }
                    if sc.relieved_epoch[u] == ep {
                        aborted = true;
                        break;
                    }
                    let leaf_depth = depth + 1 >= max_depth;

                    let mut best_e: Option<(usize, usize, usize)> = None;
                    for &e_u32 in col_checks(u) {
                        let e = e_u32 as usize;
                        if e >= m || bit_is_set(odd_words, e) {
                            continue;
                        }
                        let mut deg_e = 0usize;
                        let mut new_ov = 0usize;
                        let mut bad = false;
                        for &q_u32 in row_qubits(e) {
                            let v = q_u32 as usize;
                            if v < n && bit_is_set(live_words, v) {
                                deg_e += 1;
                                if deg_e > max_even_deg {
                                    bad = true;
                                    break;
                                }
                                if v != u {
                                    if sc.relieved_epoch[v] == ep {
                                        bad = true;
                                        break;
                                    }
                                    let cur_v: i32 = if sc.touched_epoch[v] == ep {
                                        sc.tent[v]
                                    } else {
                                        i32::from(c60[v])
                                    };
                                    let Some(sum_v) = cur_v.checked_add(ex) else {
                                        bad = true;
                                        break;
                                    };
                                    if sum_v > i32::from(cap_of(v)) {
                                        new_ov += 1;
                                        if leaf_depth {
                                            bad = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if bad || deg_e == 0 {
                            continue;
                        }
                        let better = match best_e {
                            None => true,
                            Some((be, bov, bd)) => {
                                new_ov < bov
                                    || (new_ov == bov && (deg_e < bd || (deg_e == bd && e < be)))
                            }
                        };
                        if better {
                            best_e = Some((e, new_ov, deg_e));
                            if new_ov == 0 && deg_e <= 2 {
                                break;
                            }
                        }
                    }

                    let Some((e, _, _)) = best_e else {
                        aborted = true;
                        break;
                    };

                    // Apply `ex * P_{e, u}` strictly on live sites `F` in `tent` (`i32` + `checked_add`).
                    sc.tent[u] = cap_u;
                    sc.relieved_epoch[u] = ep;
                    for &q_u32 in row_qubits(e) {
                        let v = q_u32 as usize;
                        if v < n && v != u && bit_is_set(live_words, v) {
                            if sc.touched_epoch[v] != ep {
                                if sc.touched.len() >= MAX_TOUCHED {
                                    aborted = true;
                                    break;
                                }
                                sc.touched_epoch[v] = ep;
                                sc.tent[v] = i32::from(c60[v]);
                                sc.touched.push(v);
                            }
                            let Some(next_v) = sc.tent[v].checked_add(ex) else {
                                aborted = true;
                                break;
                            };
                            sc.tent[v] = next_v;
                            if sc.tent[v] > i32::from(cap_of(v)) && sc.in_queue_epoch[v] != ep {
                                if q_tail >= MAX_QUEUE {
                                    aborted = true;
                                    break;
                                }
                                sc.in_queue_epoch[v] = ep;
                                sc.queue[q_tail] = (v, depth + 1);
                                q_tail += 1;
                            }
                        }
                    }
                }

                // Commit ONLY if queue emptied cleanly AND every touched site has `0 <= tent[v] <= cap(v)`!
                if !aborted
                    && sc
                        .touched
                        .iter()
                        .all(|&v| (0..=i32::from(cap_of(v))).contains(&sc.tent[v]))
                {
                    for &v in &sc.touched {
                        c60[v] = sc.tent[v] as i16;
                    }
                    total_60 = total_60.saturating_add(i32::from(step));
                    ops_used += 1;
                    any_gain = true;
                    if i64::from(total_60) > limit {
                        return Spd60Outcome::PrunedByBound { total_60 };
                    }
                    break; // Move to next odd check after committing largest feasible step.
                }
            }
        }
        if !any_gain {
            break;
        }
    }

    Spd60Outcome::Survived { total_60 }
}

// ---------------------------------------------------------------------------
// Exhaustive 2^n Soundness Oracle & Quantizer Tests (`§5` #2)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Wave-10B Acceptance Test (`test_w10_spd60_and_q60_to_q12_exhaustive`):
    /// 1,000+ exhaustive `2^n` brute-force checks covering `M1(1b)`, multi-hop `Q=60` Deep-SPD
    /// (including `deg_e == 1`, `s12_exact_wt`, `0 <= c60 <= 60`, and even surplus!),
    /// plus 500 checks of `quantize_q60_to_q12_exact` and fail-closed rejection on out-of-range loads.
    #[test]
    fn test_w10_spd60_and_q60_to_q12_exhaustive() {
        let mut seed = 0xdead_beef_cafe_babe_u64;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut sc = Spd60Scratch::default();
        let mut verified_cases = 0usize;
        let mut strict_gains = 0usize;
        let mut quant_checks = 0usize;

        for case in 0..1200usize {
            let n = 6 + ((next_u64() >> 32) % 5) as usize; // n in 6..=10 (2^n <= 1024)
            let m = 5 + ((next_u64() >> 36) % 7) as usize; // m in 5..=11
            let mut rows: Vec<Vec<u32>> = Vec::with_capacity(m);
            let mut cols: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut row_masks: Vec<u32> = Vec::with_capacity(m);

            for r in 0..m {
                // Deliberately include weight-1..5 checks (so `deg_e == 1` gets hit often!).
                let target_w = 1 + ((next_u64() >> 40) % 4) as usize;
                let mut mask = 0u32;
                let mut supp = Vec::new();
                for _ in 0..target_w {
                    let q = ((next_u64() >> 44) % (n as u64)) as usize;
                    if (mask & (1u32 << q)) == 0 {
                        mask |= 1u32 << q;
                        supp.push(q as u32);
                    }
                }
                supp.sort_unstable();
                for &q in &supp {
                    cols[q as usize].push(r as u32);
                }
                rows.push(supp);
                row_masks.push(mask);
            }

            // Random live mask `F` (at least 4 live sites) and syndrome `s`.
            let mut live_mask = 0u64;
            for v in 0..n {
                if ((next_u64() >> 48) % 5) != 0 {
                    live_mask |= 1u64 << v;
                }
            }
            if live_mask.count_ones() < 3 {
                live_mask = (1u64 << n) - 1;
            }
            let odd_mask = (next_u64() >> 32) & ((1u64 << m) - 1);
            if odd_mask == 0 {
                continue;
            }

            // Exhaustively compute true minimum completion weight `min_wt` over all `z subset F`
            // matching `odd_mask`!
            let mut min_wt = usize::MAX;
            let mut all_valid: Vec<u32> = Vec::new();
            for z in 0u32..(1u32 << n) {
                if (u64::from(z) & !live_mask) != 0 {
                    continue;
                }
                let mut ok = true;
                for r in 0..m {
                    let par = (z & row_masks[r]).count_ones() & 1;
                    let req = ((odd_mask >> r) & 1) as u32;
                    if par != req {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let wt = z.count_ones() as usize;
                    if wt < min_wt {
                        min_wt = wt;
                    }
                    all_valid.push(z);
                }
            }

            // Seed with a valid D2-style initial dual (scale 30 -> 0/30/60) on half the cases,
            // or zero seed on the other half!
            let mut c60 = vec![0i16; n];
            let mut init_tot = 0i32;
            if (case & 1) == 0 {
                for r in 0..m {
                    if ((odd_mask >> r) & 1) == 0 {
                        continue;
                    }
                    let mut min_sl = 60i16;
                    let mut deg = 0usize;
                    for &q in &rows[r] {
                        let v = q as usize;
                        if ((live_mask >> v) & 1) != 0 {
                            deg += 1;
                            min_sl = min_sl.min(60 - c60[v]);
                        }
                    }
                    if deg > 0 && min_sl >= 30 {
                        for &q in &rows[r] {
                            let v = q as usize;
                            if ((live_mask >> v) & 1) != 0 {
                                c60[v] += 30;
                            }
                        }
                        init_tot += 30;
                    }
                }
            }

            let eff_b = if min_wt == usize::MAX {
                n
            } else {
                min_wt // exact critical cutoff: MUST NEVER prune when `min_wt <= eff_b`!
            };
            let params = Spd60Params::tier2_default();
            let out = run_m1_and_deep_spd_q60(
                n,
                m,
                |r| &rows[r],
                |v| &cols[v],
                &[live_mask],
                &[odd_mask],
                &mut c60,
                init_tot,
                eff_b,
                params,
                &mut sc,
            );

            match out {
                Spd60Outcome::PrunedEmptyOddCheck | Spd60Outcome::PrunedByBound { .. } => {
                    assert_eq!(
                        min_wt,
                        usize::MAX,
                        "FALSE PRUNE on case={case}: min_wt={min_wt}, eff_b={eff_b}"
                    );
                }
                Spd60Outcome::Survived { total_60 } => {
                    if total_60 > init_tot {
                        strict_gains += 1;
                    }
                    // Verify `0 <= c60[v] <= 60` on every live site and `sum_{v in z} c60[v] >= total_60`
                    // on EVERY valid completion `z` (also proving `s12_exact_wt` compatibility!).
                    for v in 0..n {
                        if ((live_mask >> v) & 1) != 0 {
                            assert!(
                                (0..=60).contains(&c60[v]),
                                "c60[{v}]={} out of [0,60]",
                                c60[v]
                            );
                        }
                    }
                    for &z in &all_valid {
                        let mut lhs = 0i64;
                        for v in 0..n {
                            if ((z >> v) & 1) != 0 {
                                lhs += i64::from(c60[v]);
                            }
                        }
                        assert!(
                            lhs >= i64::from(total_60),
                            "Dual violation on case={case}: lhs={lhs} < total_60={total_60}"
                        );
                    }
                    // Test lossless `quantize_q60_to_q12_exact` on every surviving certificate!
                    let mut c12 = vec![0u8; n];
                    let tot12 = quantize_q60_to_q12_exact(&c60, &[live_mask], n, total_60, &mut c12)
                        .expect("valid c60 must quantize");
                    for v in 0..n {
                        if ((live_mask >> v) & 1) != 0 {
                            assert!(c12[v] <= 12);
                            assert!(5 * i16::from(c12[v]) >= c60[v]);
                        } else {
                            assert_eq!(c12[v], 0);
                        }
                    }
                    for &z in &all_valid {
                        let mut lhs12 = 0i64;
                        for v in 0..n {
                            if ((z >> v) & 1) != 0 {
                                lhs12 += i64::from(c12[v]);
                            }
                        }
                        assert!(
                            lhs12 >= tot12,
                            "Q12 quantization violation: lhs12={lhs12} < tot12={tot12}"
                        );
                    }
                    quant_checks += 1;
                }
            }
            verified_cases += 1;
        }
        assert!(verified_cases >= 1000);
        assert!(quant_checks >= 500);
        assert!(strict_gains > 0, "Q=60 Deep-SPD must produce strict dual gains");

        // `#175` Guard #3a: fail-closed rejection on ANY out-of-range live load (`-1` or `61`) or negative `tot60`!
        let mut out12 = [0u8; 4];
        assert!(quantize_q60_to_q12_exact(&[0, 61, 0, 0], &[0b1111], 4, 30, &mut out12).is_none());
        assert!(quantize_q60_to_q12_exact(&[0, -1, 0, 0], &[0b1111], 4, 30, &mut out12).is_none());
        assert!(quantize_q60_to_q12_exact(&[0, 30, 0, 0], &[0b1111], 4, -5, &mut out12).is_none());
        // Out-of-range value on a NON-live site is safely ignored and zeroed!
        let ok_nonlive =
            quantize_q60_to_q12_exact(&[60, 99, 15, 0], &[0b0101], 4, 61, &mut out12).unwrap();
        assert_eq!(ok_nonlive, 13); // ceil(61/5) = 13
        assert_eq!(out12, [12, 0, 3, 0]);

        // `#182` P0 regression test: 16-site `w <= 6`, `max_depth = 4` exponential DAG cascade
        // (`odd_r = [0..5]`, `e_u = [u..min(16, u+6)]`, initial `c60 = 60` on sites `0..15`,
        // `c60[15] = 0`) that previously overflowed `i16::MAX` (53,850)!
        let n_dag = 16usize;
        let mut dag_rows: Vec<Vec<u32>> = Vec::new();
        dag_rows.push((0..6u32).collect()); // odd row 0: [0..=5]
        for u in 0..15u32 {
            let end = (u + 6).min(16);
            dag_rows.push((u..end).collect()); // even rows 1..=15
        }
        let m_dag = dag_rows.len();
        let mut dag_cols: Vec<Vec<u32>> = vec![Vec::new(); n_dag];
        for (r, row) in dag_rows.iter().enumerate() {
            for &q in row {
                dag_cols[q as usize].push(r as u32);
            }
        }
        let mut c60_dag = vec![60i16; n_dag];
        c60_dag[15] = 0;
        let live_dag = (1u64 << n_dag) - 1;
        let odd_dag = 1u64; // only row 0 is odd!
        let out_dag = run_m1_and_deep_spd_q60(
            n_dag,
            m_dag,
            |r| &dag_rows[r],
            |v| &dag_cols[v],
            &[live_dag],
            &[odd_dag],
            &mut c60_dag,
            0,
            1, // single-site witness z = {15}? No, row 0=[0..5], valid wt-2 witness exists; verify no panic/overflow & valid c60!
            Spd60Params::tier1_default(),
            &mut sc,
        );
        match out_dag {
            Spd60Outcome::Survived { total_60 } => {
                assert!(total_60 >= 0);
                for &lv in &c60_dag {
                    assert!((0..=60).contains(&lv));
                }
            }
            Spd60Outcome::PrunedByBound { .. } | Spd60Outcome::PrunedEmptyOddCheck => {
                // Verify minimum completion weight really exceeds `eff_b = 1`!
                // Any wt-1 `z = {v}` touching odd row 0 (`v in 0..6`) violates even row `v+1` (which also contains `v+1..`!).
                // So min_wt >= 2 > eff_b = 1; pruning is sound!
                for v in 0..n_dag {
                    let z = 1u32 << v;
                    let mut ok = true;
                    for (r, row) in dag_rows.iter().enumerate() {
                        let par = row.iter().filter(|&&q| ((z >> q) & 1) != 0).count() & 1;
                        let req = usize::from(r == 0);
                        if par != req {
                            ok = false;
                            break;
                        }
                    }
                    assert!(!ok, "FALSE PRUNE on 16-site DAG cascade for wt-1 witness {v}!");
                }
            }
        }
    }
}
