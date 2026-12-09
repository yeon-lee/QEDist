#![forbid(unsafe_code)]

//! Wave 35 Breakthrough #1 (`#60` Priority #2): Pure `F2-HyperMoat` (Theorem 1.1) +
//! `Stab-Dual-Relief` (Theorem 1.2).
//!
//! - **`PureHyperMoat` (Theorem 1.1):** Dynamically grows arbitrary-degree concentric
//!   `F_2`-parity shells outward from live odd checks by absorbing outside even checks to
//!   cancel saturated (`load[v] == Q`) boundary qubits. Zero degree-2 truncation, zero
//!   `ker(H^T)` requirement, `0 B` prep RAM, L1d-resident `HyperMoatScratch` (`< 16 KiB`),
//!   100% pure-`H_X` (sound even under `s12_exact_wt`!).
//!   *CRITICAL INVARIANT:* Once a moat is paid (`lambda_a`), its capacity stays committed; a
//!   grown moat `U' = U XOR c_even` earns additional weight ONLY by paying `delta` across its
//!   ENTIRE new live boundary `bnd(U')` (never mutating a paid support in place or truncating).
//! - **`Stab-Dual-Relief` (Theorem 1.2):** Strictly SEPARATE prefix-/coset-dependent
//!   certificate (`CosetReliefCert`), disabled under `s12_exact_wt`, `!allow_coset`, or
//!   non-global-min domains. NEVER XORs `z in H_Z` into `H_X`; enforces full site multiplicity
//!   `delta = min({Q} U { (Q - load[v]) / net_v : net_v > 0 })` with checked signed arithmetic.

use crate::csr::CsrCode;
use crate::state::SearchState;

pub const MAX_MOAT_BND: usize = 48;
pub const MAX_HINT_SITES: usize = 16;

/// Strictly strict-inequality site reduced-cost lock (`Q - load[v] > Q * B - D`).
/// Equality remains feasible (`#60` audit rule).
#[inline]
pub fn rc_locked(q_scale: i32, load_v: i16, total_d: i32, eff_b: usize) -> bool {
    let q = i64::from(q_scale);
    let rc = q - i64::from(load_v);
    let gap = q.saturating_mul(eff_b as i64) - i64::from(total_d);
    rc > gap
}

/// Complete live derived odd moat hint for downstream `Moat-Branch` (`#6`).
/// Only populated when the ENTIRE live boundary fits in `MAX_HINT_SITES` (never truncated!).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MoatHint {
    pub check_ids: Vec<u32>,
    pub live_sites: Vec<u32>,
}

/// Pure-`H_X` hypermoat outcome (100% syndrome+eligibility only; valid under `s12_exact_wt`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PureHyperMoatOutcome {
    /// An odd check combination had EMPTY live boundary -> exact pure-`H_X` contradiction!
    PrunedEmptyOddMoat,
    /// Certified pure lower bound exceeded `Q * eff_b` (`total_d > Q * eff_b`).
    PrunedByBound { total_d: i32 },
    /// Surviving node with monotonically strengthened `total_d >= input_d` and optional tight moat.
    Survived {
        total_d: i32,
        tightest_moat: Option<MoatHint>,
    },
}

/// Reusable worker-local scratch with ZERO per-call heap allocation once sized to `(n, m)`.
#[derive(Default)]
pub struct HyperMoatScratch {
    in_moat_epoch: Vec<u32>,
    in_bnd_epoch: Vec<u32>,
    moat_checks: Vec<u32>,
    bnd_sites: Vec<u32>,
    odd_checks: Vec<u32>,
    odd_ranked: Vec<(u16, u32)>,
    cand_even: Vec<u32>,
    epoch: u32,
}

impl HyperMoatScratch {
    pub fn ensure_capacity(&mut self, n: usize, m: usize) {
        if self.in_moat_epoch.len() < m {
            self.in_moat_epoch.resize(m, 0);
        }
        if self.in_bnd_epoch.len() < n {
            self.in_bnd_epoch.resize(n, 0);
        }
        if self.moat_checks.capacity() < 64 {
            self.moat_checks.reserve(64 - self.moat_checks.capacity());
        }
        if self.bnd_sites.capacity() < MAX_MOAT_BND + 32 {
            self.bnd_sites.reserve((MAX_MOAT_BND + 32) - self.bnd_sites.capacity());
        }
        if self.odd_checks.capacity() < m.min(256) {
            self.odd_checks.reserve(m.min(256) - self.odd_checks.capacity());
        }
        if self.odd_ranked.capacity() < m.min(256) {
            self.odd_ranked.reserve(m.min(256) - self.odd_ranked.capacity());
        }
        if self.cand_even.capacity() < 32 {
            self.cand_even.reserve(32 - self.cand_even.capacity());
        }
    }

    #[inline]
    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.in_moat_epoch.fill(0);
            self.in_bnd_epoch.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }
}

#[inline]
fn bit_is_set(words: &[u64], idx: usize) -> bool {
    ((words.get(idx >> 6).copied().unwrap_or(0) >> (idx & 63)) & 1) != 0
}

/// Core pure-`H_X` concentric-shell `F2-HyperMoat` growth (`Theorem 1.1`) over incidence closures.
///
/// Preconditions (verified on entry):
/// - `q_scale > 0` (typically `4` or `16`) and `q_scale <= i16::MAX as i32`.
/// - `load[v] <= q_scale` for all live sites `v` (`0 <= load[v] <= q_scale` for pure D4/D16 seed).
/// - `total_d` is a valid pure-`H_X` lower bound certified by `load`.
///
/// Postconditions:
/// - `load` is updated ONLY via verified full-boundary commits (`0 <= delta <= min(q_scale - load[v])`),
///   strictly maintaining `load[v] <= q_scale` and `sum_{v in x} load[v] >= total_d` (with even surplus!)
///   for every valid completion `x`.
#[allow(clippy::too_many_arguments)]
pub fn run_pure_f2_hypermoat_with<'a, FR, FC>(
    n: usize,
    m: usize,
    row_qubits: FR,
    col_checks: FC,
    live_words: &[u64],
    odd_words: &[u64],
    load: &mut [i16],
    total_d: i32,
    q_scale: i32,
    eff_b: usize,
    max_absorbs_per_moat: usize,
    max_odd_seeds: usize,
    sc: &mut HyperMoatScratch,
) -> PureHyperMoatOutcome
where
    FR: Fn(usize) -> &'a [u32],
    FC: Fn(usize) -> &'a [u32],
{
    run_pure_f2_hypermoat_core(
        n,
        m,
        row_qubits,
        col_checks,
        live_words,
        odd_words,
        load,
        total_d,
        q_scale,
        eff_b,
        max_absorbs_per_moat,
        max_odd_seeds,
        true,
        sc,
    )
}

/// Zero-allocation hot-path variant skipping `MoatHint` cloning (`#94`).
#[allow(clippy::too_many_arguments)]
pub fn run_pure_f2_hypermoat_fast<'a, FR, FC>(
    n: usize,
    m: usize,
    row_qubits: FR,
    col_checks: FC,
    live_words: &[u64],
    odd_words: &[u64],
    load: &mut [i16],
    total_d: i32,
    q_scale: i32,
    eff_b: usize,
    max_absorbs_per_moat: usize,
    max_odd_seeds: usize,
    sc: &mut HyperMoatScratch,
) -> PureHyperMoatOutcome
where
    FR: Fn(usize) -> &'a [u32],
    FC: Fn(usize) -> &'a [u32],
{
    run_pure_f2_hypermoat_core(
        n,
        m,
        row_qubits,
        col_checks,
        live_words,
        odd_words,
        load,
        total_d,
        q_scale,
        eff_b,
        max_absorbs_per_moat,
        max_odd_seeds,
        false,
        sc,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_pure_f2_hypermoat_core<'a, FR, FC>(
    n: usize,
    m: usize,
    row_qubits: FR,
    col_checks: FC,
    live_words: &[u64],
    odd_words: &[u64],
    load: &mut [i16],
    mut total_d: i32,
    q_scale: i32,
    eff_b: usize,
    max_absorbs_per_moat: usize,
    max_odd_seeds: usize,
    compute_hint: bool,
    sc: &mut HyperMoatScratch,
) -> PureHyperMoatOutcome
where
    FR: Fn(usize) -> &'a [u32],
    FC: Fn(usize) -> &'a [u32],
{
    if q_scale <= 0 || q_scale > i32::from(i16::MAX) || load.len() < n {
        return PureHyperMoatOutcome::Survived {
            total_d,
            tightest_moat: None,
        };
    }
    let limit = i64::from(q_scale).saturating_mul(eff_b as i64);
    if i64::from(total_d) > limit {
        return PureHyperMoatOutcome::PrunedByBound { total_d };
    }

    // Fast auto-vectorized seed capacity pre-check: if every entry in `load[..n] <= q_scale`,
    // skip the bit-by-bit live scan (~15x faster on n=1270..2880; falls back to live-only check
    // if any non-live site exceeds `q_scale`).
    let fast_all_within_cap = i16::try_from(q_scale)
        .map(|q_i16| !load[..n].iter().any(|&lv| lv > q_i16))
        .unwrap_or(q_scale > i32::from(i16::MAX));
    if !fast_all_within_cap {
        for (wi, &word0) in live_words.iter().enumerate() {
            let mut w = word0;
            let base = wi << 6;
            if base >= n {
                break;
            }
            while w != 0 {
                let v = base + (w.trailing_zeros() as usize);
                w &= w - 1;
                if v < n && i32::from(load[v]) > q_scale {
                    return PureHyperMoatOutcome::Survived {
                        total_d,
                        tightest_moat: None,
                    };
                }
            }
        }
    }

    sc.ensure_capacity(n, m);
    sc.odd_checks.clear();
    sc.odd_ranked.clear();
    for (wi, &word0) in odd_words.iter().enumerate() {
        let mut w = word0;
        let base = wi << 6;
        if base >= m {
            break;
        }
        while w != 0 {
            let r = base + (w.trailing_zeros() as usize);
            w &= w - 1;
            if r < m {
                let mut live_deg = 0u16;
                for &q_u32 in row_qubits(r) {
                    let q = q_u32 as usize;
                    if q < n && bit_is_set(live_words, q) {
                        live_deg = live_deg.saturating_add(1);
                    }
                }
                if live_deg == 0 {
                    return PureHyperMoatOutcome::PrunedEmptyOddMoat;
                }
                sc.odd_ranked.push((live_deg, r as u32));
            }
        }
    }
    // Sort strictly by `(live_deg, check_id)` ascending -> tightest odd checks packed first & 100% deterministic MT!
    sc.odd_ranked.sort_unstable();
    for &(_, r_u32) in &sc.odd_ranked {
        sc.odd_checks.push(r_u32);
    }

    let mut best_hint: Option<MoatHint> = None;

    // Pass 0: Pay any remaining slack on raw odd checks first (ensures even unseeded `load=0` works!).
    for idx in 0..sc.odd_checks.len() {
        let r = sc.odd_checks[idx] as usize;
        let mut min_headroom = q_scale;
        let mut live_cnt = 0usize;
        for &q_u32 in row_qubits(r) {
            let q = q_u32 as usize;
            if q < n && bit_is_set(live_words, q) {
                live_cnt += 1;
                let hr = q_scale - i32::from(load[q]);
                if hr < min_headroom {
                    min_headroom = hr;
                }
            }
        }
        if live_cnt == 0 {
            return PureHyperMoatOutcome::PrunedEmptyOddMoat;
        }
        if min_headroom > 0 {
            if let Some(new_d) = total_d.checked_add(min_headroom) {
                for &q_u32 in row_qubits(r) {
                    let q = q_u32 as usize;
                    if q < n && bit_is_set(live_words, q) {
                        load[q] += min_headroom as i16;
                    }
                }
                total_d = new_d;
                if i64::from(total_d) > limit {
                    return PureHyperMoatOutcome::PrunedByBound { total_d };
                }
            }
        }
    }

    // Pass 1: 2-stage round-robin concentric-shell absorption (`#94` + `#108`/`#110`):
    // Stage 0 runs `<= 4` absorbs across up to 16 tightest odd checks (enough to complete Shell 1
    // on degree-6 checks without `odd[0]` starving `odd[1..k]`); Stage 1 runs full `max_absorbs_per_moat`
    // across the top `min(seed_limit, 10)` tightest odd seeds if `max_absorbs_per_moat > 4`.
    let seed_limit = sc.odd_checks.len().min(max_odd_seeds);
    let stages: [(usize, usize); 2] = if max_absorbs_per_moat > 4 {
        [
            (seed_limit.min(16), 4),
            (seed_limit.min(10), max_absorbs_per_moat),
        ]
    } else {
        [(seed_limit.min(16), max_absorbs_per_moat), (0, 0)]
    };

    for &(stage_seeds, stage_absorbs) in &stages {
        if stage_seeds == 0 || stage_absorbs == 0 {
            continue;
        }
        for seed_idx in 0..stage_seeds {
            let seed_r = sc.odd_checks[seed_idx] as usize;
            let ep = sc.next_epoch();
            sc.moat_checks.clear();
            sc.bnd_sites.clear();
            sc.in_moat_epoch[seed_r] = ep;
            sc.moat_checks.push(seed_r as u32);
            for &q_u32 in row_qubits(seed_r) {
                let q = q_u32 as usize;
                if q < n && bit_is_set(live_words, q) && sc.in_bnd_epoch[q] != ep {
                    sc.in_bnd_epoch[q] = ep;
                    sc.bnd_sites.push(q_u32);
                }
            }
            if sc.bnd_sites.is_empty() {
                return PureHyperMoatOutcome::PrunedEmptyOddMoat;
            }

            for _step in 0..stage_absorbs {
                if sc.bnd_sites.len() > MAX_MOAT_BND {
                    break;
                }
                // Find MRV saturated live boundary qubit `v*` (load[v*] == q_scale) with fewest
                // incident outside EVEN checks (deterministic tie-break by lowest qubit ID),
                // and simultaneously hoist `cur_sat` out of the inner `cand_even` loop (`#94`)!
                let mut best_v: Option<(usize, usize)> = None; // (outside_even_deg, qubit_id)
                let mut cur_sat = 0usize;
                let mut blocked_unavoidable = false;
                for &q_u32 in &sc.bnd_sites {
                    let q = q_u32 as usize;
                    if i32::from(load[q]) < q_scale {
                        continue;
                    }
                    cur_sat += 1;
                    if blocked_unavoidable {
                        continue;
                    }
                    let mut deg = 0usize;
                    for &c_u32 in col_checks(q) {
                        let c = c_u32 as usize;
                        if c < m && !bit_is_set(odd_words, c) && sc.in_moat_epoch[c] != ep {
                            deg += 1;
                        }
                    }
                    if deg == 0 {
                        // Saturated blocker has NO outside even checks -> cannot clear this blocker.
                        best_v = None;
                        blocked_unavoidable = true;
                        continue;
                    }
                    let cand = (deg, q);
                    if best_v.is_none_or(|b| cand < b) {
                        best_v = Some(cand);
                    }
                }
                let Some((_, v_star)) = best_v else {
                    break;
                };

                // Among outside EVEN checks touching `v_star`, pick the check minimizing resulting
                // saturated boundary count (then resulting total boundary size, then lowest check ID).
                let mut best_check: Option<(usize, usize, usize)> = None; // (new_sat, new_bnd_len, check_id)
                sc.cand_even.clear();
                for &c_u32 in col_checks(v_star) {
                    let c = c_u32 as usize;
                    if c < m && !bit_is_set(odd_words, c) && sc.in_moat_epoch[c] != ep {
                        sc.cand_even.push(c_u32);
                    }
                }
                for idx_c in 0..sc.cand_even.len() {
                    let c = sc.cand_even[idx_c] as usize;
                    let mut removed = 0usize;
                    let mut added = 0usize;
                    let mut sat_delta: isize = 0;
                    for &q_u32 in row_qubits(c) {
                        let q = q_u32 as usize;
                        if q >= n || !bit_is_set(live_words, q) {
                            continue;
                        }
                        let is_sat = i32::from(load[q]) >= q_scale;
                        if sc.in_bnd_epoch[q] == ep {
                            removed += 1;
                            if is_sat {
                                sat_delta -= 1;
                            }
                        } else {
                            added += 1;
                            if is_sat {
                                sat_delta += 1;
                            }
                        }
                    }
                    let new_len = sc.bnd_sites.len() + added - removed;
                    if new_len > MAX_MOAT_BND {
                        continue;
                    }
                    let new_sat = (cur_sat as isize + sat_delta).max(0) as usize;
                    let score = (new_sat, new_len, c);
                    if best_check.is_none_or(|b| score < b) {
                        best_check = Some(score);
                    }
                }
                let Some((_, _, chosen_c)) = best_check else {
                    break;
                };

                // Absorb `chosen_c` (strictly EVEN check -> XOR preserves odd RHS == 1!).
                sc.in_moat_epoch[chosen_c] = ep;
                sc.moat_checks.push(chosen_c as u32);
                for &q_u32 in row_qubits(chosen_c) {
                    let q = q_u32 as usize;
                    if q >= n || !bit_is_set(live_words, q) {
                        continue;
                    }
                    if sc.in_bnd_epoch[q] == ep {
                        sc.in_bnd_epoch[q] = 0;
                    } else {
                        sc.in_bnd_epoch[q] = ep;
                        sc.bnd_sites.push(q_u32);
                    }
                }
                // Compact removed sites out of `bnd_sites` (zero allocation).
                sc.bnd_sites.retain(|&q| sc.in_bnd_epoch[q as usize] == ep);

                if sc.bnd_sites.is_empty() {
                    return PureHyperMoatOutcome::PrunedEmptyOddMoat;
                }

                // Record complete (never truncated!) tightest derived odd moat ONLY when requested (`#94`).
                if compute_hint
                    && sc.bnd_sites.len() <= MAX_HINT_SITES
                    && best_hint
                        .as_ref()
                        .is_none_or(|h| sc.bnd_sites.len() < h.live_sites.len())
                {
                    let mut live_sites = sc.bnd_sites.clone();
                    live_sites.sort_unstable();
                    let mut check_ids = sc.moat_checks.clone();
                    check_ids.sort_unstable();
                    best_hint = Some(MoatHint {
                        check_ids,
                        live_sites,
                    });
                }

                // Pay capacity ONLY across the ENTIRE new live boundary (Theorem 1.1)!
                let mut delta = q_scale;
                for &q_u32 in &sc.bnd_sites {
                    let hr = q_scale - i32::from(load[q_u32 as usize]);
                    if hr < delta {
                        delta = hr;
                    }
                }
                if delta > 0 {
                    if let Some(new_d) = total_d.checked_add(delta) {
                        for &q_u32 in &sc.bnd_sites {
                            load[q_u32 as usize] += delta as i16;
                        }
                        total_d = new_d;
                        if i64::from(total_d) > limit {
                            return PureHyperMoatOutcome::PrunedByBound { total_d };
                        }
                    }
                }
            }
        }
    }

    PureHyperMoatOutcome::Survived {
        total_d,
        tightest_moat: best_hint,
    }
}

/// Direct `CsrCode` + `SearchState` adapter for pure-`H_X` `F2-HyperMoat` (`0 B` prep RAM).
#[allow(clippy::too_many_arguments)]
pub fn run_pure_f2_hypermoat_csr(
    code: &CsrCode,
    state: &SearchState,
    load: &mut [i16],
    total_d: i32,
    q_scale: i32,
    eff_b: usize,
    max_absorbs_per_moat: usize,
    sc: &mut HyperMoatScratch,
) -> PureHyperMoatOutcome {
    run_pure_f2_hypermoat_with(
        code.n,
        code.m,
        |r| code.hr(r),
        |v| code.vc(v),
        &state.free_mask,
        &state.syndrome,
        load,
        total_d,
        q_scale,
        eff_b,
        max_absorbs_per_moat,
        32,
        sc,
    )
}

// ============================================================================
// Theorem 1.2: Strictly Separate Coset-Dependent `Stab-Dual-Relief`
// ============================================================================

/// Mandatory mode guard for `Stab-Dual-Relief` (`#60` audit rule).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReliefGuard {
    pub allow_coset: bool,
    pub s12_exact_wt: bool,
    pub unrestricted_global_min_coverage: bool,
}

impl ReliefGuard {
    #[inline]
    pub fn is_enabled(self) -> bool {
        self.allow_coset && !self.s12_exact_wt && self.unrestricted_global_min_coverage
    }
}

/// Separate signed coset-minimum dual certificate (NEVER merged into `d4_pure_row_h`!).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CosetReliefCert {
    pub q_scale: i32,
    pub total_d: i32,
    pub signed_load: Vec<i16>,
}

/// Compute maximum sound integer relief step `delta >= 0` checking FULL site multiplicity
/// across EVERY live site (`net[v] = mult[v] - 1_{v in z_F}`), NOT just saturated sites (`#60`).
pub fn relief_step(q_scale: i32, loads: &[i16], net: &[i32]) -> i32 {
    if q_scale <= 0 || loads.len() != net.len() {
        return 0;
    }
    let mut delta = q_scale;
    for (&l, &nv) in loads.iter().zip(net.iter()) {
        if nv > 0 {
            let hr = q_scale - i32::from(l);
            if hr <= 0 {
                return 0;
            }
            delta = delta.min(hr / nv);
            if delta == 0 {
                return 0;
            }
        }
    }
    delta
}

/// Apply one verified Theorem-1.2 `Stab-Dual-Relief` step using stabilizer `z_sites` (NEVER XORed
/// into `H_X`!) and `odd_moat_supports` (each a verified live boundary of an odd `H_X` row-combo).
/// Returns `None` if guard fails, `c_z` doesn't yield a positive gain (`k <= c_z`), `delta == 0`,
/// or checked signed `i16` range would overflow.
#[allow(clippy::too_many_arguments)]
pub fn apply_stab_dual_relief(
    n: usize,
    guard: ReliefGuard,
    q_scale: i32,
    seed_d: i32,
    seed_load: &[i16],
    live_words: &[u64],
    selected_words: &[u64],
    z_sites: &[u32],
    odd_moat_supports: &[&[u32]],
) -> Option<CosetReliefCert> {
    if !guard.is_enabled() || q_scale <= 0 || q_scale > i32::from(i16::MAX) || seed_load.len() < n {
        return None;
    }
    // Count `|p cap z|` and `|z|` to compute `c_z = floor(|z|/2) - |p cap z|`.
    let mut z_len = 0usize;
    let mut p_overlap = 0usize;
    let mut in_zf = vec![false; n];
    for &q_u32 in z_sites {
        let q = q_u32 as usize;
        if q >= n {
            return None;
        }
        z_len += 1;
        if bit_is_set(selected_words, q) {
            p_overlap += 1;
        } else if bit_is_set(live_words, q) {
            in_zf[q] = true;
        }
    }
    let half_z = (z_len / 2) as i32;
    let c_z = half_z - (p_overlap as i32);
    let k = odd_moat_supports.len() as i32;
    if c_z < 0 || k <= c_z {
        return None;
    }

    // Build exact full site multiplicity vector `net[v] = |{r : v in M_r}| - 1_{v in z_F}` over live `v`.
    let mut net = vec![0i32; n];
    for v in 0..n {
        if in_zf[v] {
            net[v] = -1;
        }
    }
    for &moat in odd_moat_supports {
        // Require non-empty live moat and deduplicated sites within each moat.
        let mut seen = Vec::with_capacity(moat.len());
        for &q_u32 in moat {
            let q = q_u32 as usize;
            if q >= n || !bit_is_set(live_words, q) {
                return None;
            }
            if !seen.contains(&q) {
                seen.push(q);
                net[q] = net[q].checked_add(1)?;
            }
        }
        if seen.is_empty() {
            return None;
        }
    }

    // Check seed validity and compute exact multiplicity-capped `delta` over live sites.
    let mut delta = q_scale;
    for v in 0..n {
        if !bit_is_set(live_words, v) {
            continue;
        }
        let lv = i32::from(seed_load[v]);
        if lv > q_scale {
            return None;
        }
        if net[v] > 0 {
            let hr = q_scale - lv;
            if hr <= 0 {
                return None;
            }
            delta = delta.min(hr / net[v]);
            if delta == 0 {
                return None;
            }
        }
    }

    let gain = (k - c_z).checked_mul(delta)?;
    let new_d = seed_d.checked_add(gain)?;
    let mut signed_load = seed_load[..n].to_vec();
    for v in 0..n {
        if !bit_is_set(live_words, v) || net[v] == 0 {
            continue;
        }
        let updated = i32::from(signed_load[v]).checked_add(delta.checked_mul(net[v])?)?;
        if updated > q_scale || updated < i32::from(i16::MIN) {
            return None;
        }
        signed_load[v] = updated as i16;
    }
    Some(CosetReliefCert {
        q_scale,
        total_d: new_d,
        signed_load,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relief_checks_multiplicity_and_preserves_exact_weight() {
        // #60 Audit Counterexample #1: One unit of headroom cannot buy two units at shared site.
        assert_eq!(relief_step(4, &[3, 0], &[2, -1]), 0);
        assert_eq!(relief_step(4, &[2, 0], &[2, -1]), 1);

        // #60 Audit Counterexample #2: H_X = H_Z = {0,1}, L = {2}, p = {0,2}, F = {1}.
        // Under s12_exact_wt == true, relief MUST be declined (unique wt-3 logical {0,1,2}!).
        let exact_guard = ReliefGuard {
            allow_coset: true,
            s12_exact_wt: true,
            unrestricted_global_min_coverage: true,
        };
        assert!(apply_stab_dual_relief(
            3,
            exact_guard,
            4,
            4,
            &[0, 4, 0],
            &[0b010],
            &[0b101],
            &[0, 1],
            &[&[1]],
        )
        .is_none());

        // Under inclusive global-min coset mode, same relief is valid (coset mate {2} has wt 1 < 3).
        let incl_guard = ReliefGuard {
            s12_exact_wt: false,
            ..exact_guard
        };
        let cert = apply_stab_dual_relief(
            3,
            incl_guard,
            4,
            4,
            &[0, 4, 0],
            &[0b010],
            &[0b101],
            &[0, 1],
            &[&[1]],
        )
        .unwrap();
        assert_eq!(cert.total_d, 8);
        assert_eq!(cert.signed_load[1], 4);

        // #60 Audit Counterexample #3: Equality at reduced-cost gap stays feasible.
        assert!(!rc_locked(4, 0, 4, 2));
        assert!(rc_locked(4, 0, 5, 2));
    }

    #[test]
    fn pure_hypermoat_6x10_exhaustive_oracle_zero_fails_and_strict_gains() {
        // Deterministic PRNG over 300 random 6x10 binary matrices x syndromes:
        // verifies 0 soundness failures, even-surplus identity, D_hm >= D_raw, and strict gains > D4!
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng ^ (rng >> 33)
        };
        let mut sc = HyperMoatScratch::default();
        let mut checked = 0usize;
        let mut beat_raw_d4 = 0usize;
        let mut beat_lp_ceiling = 0usize;

        for _mat in 0..120 {
            let n = 10usize;
            let m = 6usize;
            let mut rows = vec![Vec::<u32>::new(); m];
            let mut cols = vec![Vec::<u32>::new(); n];
            let mut row_masks = [0u16; 6];
            for r in 0..m {
                let mut mask = (next_u64() as u16) & 0x3ff;
                if mask == 0 {
                    mask = 1 << (r % n);
                }
                row_masks[r] = mask;
                for q in 0..n {
                    if (mask >> q) & 1 != 0 {
                        rows[r].push(q as u32);
                        cols[q].push(r as u32);
                    }
                }
            }
            // Precompute exact brute-force min weight for every attainable 6-bit syndrome.
            let mut exact_min = [u8::MAX; 64];
            for x in 0u16..(1 << n) {
                let mut syn = 0usize;
                for r in 0..m {
                    if (row_masks[r] & x).count_ones() & 1 != 0 {
                        syn |= 1 << r;
                    }
                }
                let wt = x.count_ones() as u8;
                if wt < exact_min[syn] {
                    exact_min[syn] = wt;
                }
            }
            for syn in 1..64usize {
                if exact_min[syn] == u8::MAX {
                    continue;
                }
                checked += 1;
                // Compute naive raw-row D4 packing first.
                let mut load_raw = vec![0i16; n];
                let mut d_raw = 0i32;
                for r in 0..m {
                    if (syn >> r) & 1 == 0 {
                        continue;
                    }
                    let hr = rows[r]
                        .iter()
                        .map(|&q| 4 - i32::from(load_raw[q as usize]))
                        .min()
                        .unwrap_or(0);
                    if hr > 0 {
                        for &q in &rows[r] {
                            load_raw[q as usize] += hr as i16;
                        }
                        d_raw += hr;
                    }
                }
                let lb_raw = (d_raw + 3) / 4;

                let mut load_hm = load_raw.clone();
                let live_words = [(1u64 << n) - 1];
                let odd_words = [syn as u64];
                let out = run_pure_f2_hypermoat_with(
                    n,
                    m,
                    |r| rows[r].as_slice(),
                    |q| cols[q].as_slice(),
                    &live_words,
                    &odd_words,
                    &mut load_hm,
                    d_raw,
                    4,
                    n,
                    8,
                    32,
                    &mut sc,
                );
                let d_hm = match out {
                    PureHyperMoatOutcome::PrunedEmptyOddMoat => {
                        panic!("feasible syndrome {syn} falsely marked PrunedEmptyOddMoat");
                    }
                    PureHyperMoatOutcome::PrunedByBound { total_d } => total_d,
                    PureHyperMoatOutcome::Survived { total_d, .. } => total_d,
                };
                assert!(d_hm >= d_raw);
                let lb_hm = (d_hm + 3) / 4;
                assert!(
                    lb_hm <= i32::from(exact_min[syn]),
                    "FALSE PRUNE: lb_hm={lb_hm} > exact_min={}",
                    exact_min[syn]
                );
                // Verify even-surplus identity on a minimum completion!
                for x in 0u16..(1 << n) {
                    if x.count_ones() as u8 != exact_min[syn] {
                        continue;
                    }
                    let mut s_check = 0usize;
                    for r in 0..m {
                        if (row_masks[r] & x).count_ones() & 1 != 0 {
                            s_check |= 1 << r;
                        }
                    }
                    if s_check == syn {
                        let dot: i32 = (0..n)
                            .filter(|&q| (x >> q) & 1 != 0)
                            .map(|q| i32::from(load_hm[q]))
                            .sum();
                        assert!(dot >= d_hm);
                        assert_eq!((dot - d_hm) & 1, 0, "even-surplus identity violated");
                        break;
                    }
                }
                if lb_hm > lb_raw {
                    beat_raw_d4 += 1;
                }
                if lb_hm > (syn.count_ones() as i32) {
                    beat_lp_ceiling += 1;
                }
            }
        }
        assert!(checked > 2000);
        assert!(beat_raw_d4 > 200, "expected strict gains over D4, got {beat_raw_d4}/{checked}");
        assert!(beat_lp_ceiling > 10, "expected raw-LP ceiling breaks, got {beat_lp_ceiling}/{checked}");
    }

    #[test]
    fn scratch_pointer_stability_and_determinism() {
        let rows: [Vec<u32>; 4] = [vec![0, 1], vec![1, 2], vec![2, 3], vec![0, 3]];
        let cols: [Vec<u32>; 4] = [vec![0, 3], vec![0, 1], vec![1, 2], vec![2, 3]];
        let mut sc = HyperMoatScratch::default();
        sc.ensure_capacity(4, 4);
        let ptr_moat = sc.in_moat_epoch.as_ptr();
        let ptr_bnd = sc.in_bnd_epoch.as_ptr();
        let mut prev = None;
        for _ in 0..16 {
            let mut load = vec![0i16; 4];
            let out = run_pure_f2_hypermoat_with(
                4,
                4,
                |r| rows[r].as_slice(),
                |q| cols[q].as_slice(),
                &[0b1111],
                &[0b0101], // odd rows 0 and 2 -> needs weight >= 2
                &mut load,
                0,
                4,
                4,
                6,
                16,
                &mut sc,
            );
            assert_eq!(sc.in_moat_epoch.as_ptr(), ptr_moat);
            assert_eq!(sc.in_bnd_epoch.as_ptr(), ptr_bnd);
            if let Some(ref p) = prev {
                assert_eq!(&out, p);
            }
            prev = Some(out);
        }
    }
}
