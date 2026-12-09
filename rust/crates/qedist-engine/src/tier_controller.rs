//! Wave W34+ 3-Tier Cost-Aware Escalation Controller (`Tier 0 / Tier 1 / Tier 2`),
//! online Knuth tree-size / `W-2 -> W-1` ladder cost gate, per-subtree straggler escalation
//! policy, and deterministic `code_prep.bin` fingerprint/manifest hook.
//!
//! Design invariants:
//! - **Tier 0 (`--tier off`, `--tier 0`, or `--tier auto` estimating `<= 10 CPU-h`)**:
//!   Preserves `w30g-pgo` / legacy protocols with **zero** flag overlays, **zero** straggler
//!   escalation overhead, and **zero** checkpoint `BindKey` drift.
//! - **Tier 1 (`10–500 CPU-h`)** and **Tier 2 (`>= 500 CPU-h`)**:
//!   Applies strictly exact, verified runtime overlays + per-subtree dynamic straggler
//!   escalation so easy subtrees stay fast while slow straggler shards locally escalate.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::w6_flags::W6Flags;

/// Magic header for versioned `code_prep.bin` files (synchronized with `prep_cache.rs`).
pub const PREP_CACHE_MAGIC: [u8; 8] = *b"QDPREP01";
/// Current container format version.
pub const PREP_CACHE_VERSION: u32 = 1;

/// Execution tier resolved by the adaptive controller.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TierLevel {
    /// `<= 10 CPU-h`: pure `w30g-pgo` fast path, zero extra overhead.
    #[default]
    Tier0 = 0,
    /// `10–500 CPU-h`: moderate upfront prep + mid/deep-tree accelerators + straggler escalation.
    Tier1 = 1,
    /// `>= 500 CPU-h`: heavy upfront prep + full Tier-2 deep-tree artillery + aggressive straggler escalation.
    Tier2 = 2,
}

impl TierLevel {
    #[inline]
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Tier0,
            1 => Self::Tier1,
            _ => Self::Tier2,
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tier0 => "tier0",
            Self::Tier1 => "tier1",
            Self::Tier2 => "tier2",
        }
    }
}

/// CLI / API mode for the 3-tier escalation controller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TierMode {
    /// Completely bypassed (default): 100.000% bit-identical legacy fast path.
    #[default]
    Off,
    /// Fast online Knuth tree-size probe (fixed `--cutoff`) or `W-2 -> W-1` ladder (`--exact`).
    Auto,
    /// Explicitly forced tier (`0`, `1`, or `2`).
    Force(TierLevel),
}

impl TierMode {
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "0" | "tier0" | "t0" => Ok(Self::Force(TierLevel::Tier0)),
            "1" | "tier1" | "t1" => Ok(Self::Force(TierLevel::Tier1)),
            "2" | "tier2" | "t2" => Ok(Self::Force(TierLevel::Tier2)),
            other => Err(format!(
                "invalid --tier '{other}', expected off, auto, 0, 1, or 2"
            )),
        }
    }
}

/// Per-subtree dynamic straggler escalation policy (`parallel.rs` + `p0.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StragglerConfig {
    /// Master enable switch (`false` on Tier 0 / `--tier off` -> 0 overhead).
    pub enabled: bool,
    /// Maximum runtime escalation tier (`0`, `1`, or `2`).
    pub max_tier: u8,
    /// Task-local node count at which a Tier-0 task peels a straggler subtree to Tier 1.
    pub tier1_node_threshold: u64,
    /// Task-local node count at which a Tier-1 task peels a straggler subtree to Tier 2.
    pub tier2_node_threshold: u64,
    /// Minimum remaining DFS `budget` required to peel a subtree (never peel leaf nodes).
    pub min_budget: usize,
    /// Wave-3 Addendum C (`#46`): immediate canonical-root structural L2 trigger
    /// (`wt <= 6 && gap4 >= 12 && neighborhood_nullity >= 6`). Always `false` on Tier 0.
    #[serde(default)]
    pub structural_l2: bool,
}

impl Default for StragglerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_tier: 2,
            tier1_node_threshold: 250_000,
            tier2_node_threshold: 2_000_000,
            min_budget: 8,
            structural_l2: false,
        }
    }
}

impl StragglerConfig {
    /// Return the node threshold for escalating from `current_tier` -> `current_tier + 1`,
    /// or `0` if disabled or already at `max_tier`.
    #[inline(always)]
    pub fn threshold_for_tier(&self, current_tier: u8) -> u64 {
        if !self.enabled || current_tier >= self.max_tier.min(2) {
            return 0;
        }
        match current_tier {
            0 => self.tier1_node_threshold.max(1),
            1 => self.tier2_node_threshold.max(1),
            _ => 0,
        }
    }
}

/// Top-level 3-tier controller configuration embedded on `SolverConfig`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierConfig {
    pub mode: TierMode,
    /// Upfront resolved tier applied before `W6Protocol::build` (default `Tier0` = no overlay).
    pub resolved_tier: TierLevel,
    /// Wall-clock cap for the online Knuth probe in `--tier auto` mode (seconds, default `15.0`).
    pub probe_secs: f64,
    /// Maximum number of random root-to-leaf dives during `--tier auto` Knuth probing.
    pub probe_max_dives: usize,
    /// Tier-1 escalation boundary in estimated CPU-hours (default `10.0`).
    pub tier1_threshold_cpu_h: f64,
    /// Tier-2 escalation boundary in estimated CPU-hours (default `500.0`).
    pub tier2_threshold_cpu_h: f64,
    /// Per-subtree straggler escalation settings.
    pub straggler: StragglerConfig,
    /// Optional path to shared `code_prep.bin` disk/mmap cache.
    pub prep_cache_path: Option<PathBuf>,
    /// RAM budget for upfront prep tables (GiB, default `64`, kept synced with `prep_ram_budget_mib`).
    pub prep_ram_budget_gib: u64,
    /// Exact RAM budget for upfront prep tables in MiB (default `65_536` = 64 GiB; OSG uses `<= 2048`).
    pub prep_ram_budget_mib: u64,
}

impl Default for TierConfig {
    fn default() -> Self {
        Self {
            mode: TierMode::Off,
            resolved_tier: TierLevel::Tier0,
            probe_secs: 15.0,
            probe_max_dives: 512,
            tier1_threshold_cpu_h: 10.0,
            tier2_threshold_cpu_h: 500.0,
            straggler: StragglerConfig::default(),
            prep_cache_path: None,
            prep_ram_budget_gib: 64,
            prep_ram_budget_mib: 64 * 1024,
        }
    }
}

/// Raw statistics produced by `p0::knuth_probe_csr` during `--tier auto`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct KnuthProbeReport {
    pub dives_completed: usize,
    pub total_probe_nodes: u64,
    pub probe_wall_s: f64,
    pub us_per_node: f64,
    pub estimated_nodes: f64,
    pub estimated_cpu_h: f64,
    pub fast_bypass: bool,
    pub early_witness_seen: bool,
}

/// Telemetry emitted in JSON output whenever `--tier` is active (omitted when `--tier off`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TierDecision {
    pub mode: TierMode,
    pub resolved_tier: TierLevel,
    pub reason: String,
    pub estimated_cpu_h: Option<f64>,
    pub estimated_nodes: Option<f64>,
    pub probe_dives: usize,
    pub probe_nodes: u64,
    pub probe_wall_s: f64,
    pub us_per_node: Option<f64>,
    pub straggler_enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prep_cache_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prep_cache_status: Option<String>,
}

/// Maximum safe byte size for owned `PrepCache::load` under `prep_ram_budget_mib`
/// (strictly respects `--ram-budget-mb`, clamped to `PREP_OSG_COMPACT_MAX_BYTES = 500 MiB`,
/// `#77` item 1).
#[inline]
pub fn owned_prep_cache_max_bytes(prep_ram_budget_mib: u64) -> u64 {
    let user_bytes = prep_ram_budget_mib.saturating_mul(1024 * 1024);
    user_bytes.min(crate::prep_cache::PREP_OSG_COMPACT_MAX_BYTES)
}

/// Fast saturating binomial-sum Tier-0 bypass:
/// returns `true` iff $\sum_{i=0}^{\min(n, W)} \binom{n}{i} \le 65{,}536$, guaranteeing the
/// entire search space is tiny so `--tier auto` skips probing with zero overhead.
pub fn fast_tier0_bypass(n: usize, cutoff: usize) -> bool {
    const MAX_COMBINATIONS: u64 = 65_536;
    if n == 0 || cutoff == 0 {
        return true;
    }
    let k_max = cutoff.min(n);
    let mut sum = 1u64; // i = 0
    let mut binom = 1u64;
    for i in 1..=k_max {
        let num = (n - i + 1) as u128;
        let den = i as u128;
        let next = (binom as u128).saturating_mul(num) / den;
        if next > MAX_COMBINATIONS as u128 {
            return false;
        }
        binom = next as u64;
        sum = sum.saturating_add(binom);
        if sum > MAX_COMBINATIONS {
            return false;
        }
    }
    true
}

/// `W-2 -> W-1` ladder cost estimator for `--exact` mode.
/// Given empirical CPU-seconds at `W-2` and `W-1`, returns projected CPU-hours for cutoff `W`.
/// Returns `Some(0.0)` immediately when `prev1_cpu_s < 0.05` (trivially Tier 0).
pub fn ladder_estimate_cpu_h(prev2_cpu_s: f64, prev1_cpu_s: f64) -> f64 {
    if !prev1_cpu_s.is_finite() || prev1_cpu_s <= 0.0 || prev1_cpu_s < 0.05 {
        return 0.0;
    }
    let ratio = if prev2_cpu_s.is_finite() && prev2_cpu_s > 1e-4 {
        (prev1_cpu_s / prev2_cpu_s).clamp(1.5, 25.0)
    } else {
        4.0
    };
    (prev1_cpu_s * ratio) / 3600.0
}

/// Map estimated CPU-hours to `TierLevel` using configured Tier-1 / Tier-2 boundaries.
#[inline]
pub fn classify_cpu_hours(est_cpu_h: f64, cfg: &TierConfig) -> TierLevel {
    if !est_cpu_h.is_finite() || est_cpu_h <= cfg.tier1_threshold_cpu_h {
        TierLevel::Tier0
    } else if est_cpu_h < cfg.tier2_threshold_cpu_h {
        TierLevel::Tier1
    } else {
        TierLevel::Tier2
    }
}

/// Heavy-tail-resistant median-of-means estimator for Knuth dive samples.
/// Splits `samples` into `B = min(8, len)` contiguous blocks, averages each block,
/// and returns the median block mean.
pub fn median_of_means(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let n = samples.len();
    if n < 8 {
        let sum: f64 = samples.iter().copied().sum();
        return sum / (n as f64);
    }
    let blocks = 8usize;
    let mut means = [0.0f64; 8];
    for b in 0..blocks {
        let s = b * n / blocks;
        let e = (b + 1) * n / blocks;
        let cnt = (e - s).max(1) as f64;
        let mut acc = 0.0f64;
        for &v in &samples[s..e] {
            acc += v;
        }
        means[b] = acc / cnt;
    }
    means.sort_by(|a, b| a.total_cmp(b));
    0.5 * (means[3] + means[4])
}

/// Apply the **upfront** tier overlay before `W6Protocol::build` (used when `Tier1` or `Tier2`
/// is resolved upfront by `--tier 1`, `--tier 2`, or `--tier auto`).
///
/// **Tier 0 invariant:** returns `*base` bit-identically untouched!
pub fn apply_upfront_tier_overlay(base: &W6Flags, tier: TierLevel) -> W6Flags {
    apply_upfront_tier_overlay_for_code(base, tier, false)
}

/// Code-shape-aware upfront tier overlay (`#115`/`#116` fix for `#113` `bb_2880_w6`/`bb_2304_w6`):
/// On `w=6` BB codes (`is_bb_w6 = max_row == 6 && base.w29_bb_canon`), avoids injecting
/// `w29_upper_sb` / `w32_cut_branch` / `w34_d4pair` / `w33_bz_rref` which perturb `select_check`.
pub fn apply_upfront_tier_overlay_for_code(
    base: &W6Flags,
    tier: TierLevel,
    is_bb_w6: bool,
) -> W6Flags {
    match tier {
        TierLevel::Tier0 => *base,
        TierLevel::Tier1 => {
            let mut f = apply_straggler_tier_overlay_for_code(base, 1, is_bb_w6);
            // Upfront deterministic primal witness hunter (clock-free, 0 UNSAT node mutation).
            f.w34_primal_isd = true;
            f
        }
        TierLevel::Tier2 => {
            let mut f = apply_straggler_tier_overlay_for_code(base, 2, is_bb_w6);
            f.w34_primal_isd = true;
            f
        }
    }
}

/// Apply the **strictly runtime-safe** straggler escalation overlay for a peeled `WorkTask`
/// on an already-constructed `CsrCode` + `W6Protocol`.
///
/// Soundness contract (verified against `W6Protocol::build`, `CsrCode::from_sector_problem_w29`,
/// and `W6Flags::has_stateful_replay_depth`):
/// - NEVER enables any flag that requires rebuilding `CsrCode`, `SectorProblem`, or `W6Protocol`
///   build-time tables (`A8`/`S6b`/`A11`/`A9a`/`w29_bb_*`/`w29_pp_moat`/`w31_stab`/`w33_lexorb`/etc.).
/// - NEVER enables `w29_lp_price` or any `has_stateful_replay_depth` flag.
/// - ONLY enables pure-runtime, node-stateless or lazy-scratch `post_dual_w6`/`pre_branch_w6`/`p0.rs`
///   accelerators that read `config.w6` dynamically.
pub fn apply_straggler_tier_overlay(base: &W6Flags, escalation_tier: u8) -> W6Flags {
    apply_straggler_tier_overlay_for_code(base, escalation_tier, false)
}

/// Code-shape-aware straggler overlay (`#38` root-cause fix):
/// On `w=6` BB codes (`is_bb_w6 = code.max_row == 6 && base.w29_bb_canon`), keep straggler
/// escalation strictly node-monotonic (skip `w29_upper_sb` / `w32_cut_branch` / `w33_bz_rref`,
/// which perturbed `select_check` on `bb_2880_w6` while delivering `+1.088x` on `pk_b3_1270`).
pub fn apply_straggler_tier_overlay_for_code(
    base: &W6Flags,
    escalation_tier: u8,
    is_bb_w6: bool,
) -> W6Flags {
    if escalation_tier == 0 {
        return *base;
    }
    let mut f = *base;
    // Tier-1 runtime-safe straggler artillery (pure `config.w6`, zero build-time CSR deps):
    f.w29_s18_early_prune = true;
    f.w29_s18_fixpoint_lean = true;
    f.w29_coker_512 = true;
    f.w29_s11b_gap4 = true;
    f.w29_c2_bridge6 = true;
    f.w29_upper_lp = true;
    if !is_bb_w6 {
        f.w34_d4pair = true;
        f.w29_upper_sb = true;
        f.w32_cut_branch = true;
    }
    if escalation_tier >= 2 {
        // Tier-2 runtime-safe straggler artillery (heavier mid-tree LP + deep S18):
        f.w29_s18_high_budget = true;
        f.w29_s11b_gap6 = true;
        f.w29_mid_pd2 = true;
        f.w29_mid_lp = true;
        if !is_bb_w6 {
            f.w33_bz_rref = true;
        }
    }
    f
}

/// Build an escalated `SolverConfig` for worker execution at `escalation_tier` (`0`, `1`, or `2`).
pub fn build_straggler_config(
    base: &crate::state::SolverConfig,
    escalation_tier: u8,
) -> crate::state::SolverConfig {
    let mut cfg = base.clone();
    cfg.w6 = apply_straggler_tier_overlay(&base.w6, escalation_tier);
    cfg
}

/// Build a code-shape-aware escalated `SolverConfig` for worker execution at `escalation_tier`.
pub fn build_straggler_config_for_code(
    base: &crate::state::SolverConfig,
    code: &crate::csr::CsrCode,
    escalation_tier: u8,
) -> crate::state::SolverConfig {
    let is_bb_w6 = code.max_row == 6 && base.w6.w29_bb_canon;
    let mut cfg = base.clone();
    cfg.w6 = apply_straggler_tier_overlay_for_code(&base.w6, escalation_tier, is_bb_w6);
    cfg
}

/// Wave-3 Addendum C §1 (`#46`): read-only parity view for deterministic 32-site
/// BFS neighborhood nullity estimation (policy input ONLY — never alters exactness).
pub trait C3ParityView {
    fn first_unsatisfied(&self) -> Option<usize>;
    fn row_sites(&self, row: usize) -> &[u32];
    fn incident_rows(&self, site: usize) -> &[u32];
    fn is_free(&self, site: usize) -> bool;
}

/// Reusable zero-allocation scratch for 32-site GF(2) neighborhood nullity.
#[derive(Clone, Debug)]
pub struct NullityScratch {
    masks: Vec<u32>,
    touched: Vec<usize>,
}

impl NullityScratch {
    pub fn new(row_count: usize) -> Self {
        Self {
            masks: vec![0u32; row_count],
            touched: Vec::with_capacity(row_count.min(256)),
        }
    }

    #[inline]
    pub fn ensure_rows(&mut self, row_count: usize) {
        if self.masks.len() < row_count {
            self.masks.resize(row_count, 0);
        }
    }
}

/// Zero-copy `C3ParityView` directly over `(&CsrCode, &SearchState)`.
pub struct CsrParityView<'a> {
    pub code: &'a crate::csr::CsrCode,
    pub state: &'a crate::state::SearchState,
}

impl C3ParityView for CsrParityView<'_> {
    #[inline]
    fn first_unsatisfied(&self) -> Option<usize> {
        for (wi, &w) in self.state.syndrome.iter().enumerate() {
            if w != 0 {
                let r = wi * 64 + (w.trailing_zeros() as usize);
                if r < self.code.m {
                    return Some(r);
                }
            }
        }
        None
    }

    #[inline]
    fn row_sites(&self, row: usize) -> &[u32] {
        self.code.hr(row)
    }

    #[inline]
    fn incident_rows(&self, site: usize) -> &[u32] {
        self.code.vc(site)
    }

    #[inline]
    fn is_free(&self, site: usize) -> bool {
        ((self.state.free_mask[site >> 6] >> (site & 63)) & 1) != 0
    }
}

fn append_free_u32<V: C3ParityView>(
    view: &V,
    row: usize,
    sites: &mut [usize; 32],
    len: &mut usize,
) {
    for &q32 in view.row_sites(row) {
        if *len == sites.len() {
            break;
        }
        let q = q32 as usize;
        if view.is_free(q) && !sites[..*len].contains(&q) {
            sites[*len] = q;
            *len += 1;
        }
    }
}

/// Deterministic 32-site BFS neighborhood GF(2) nullity (`sample_len - rank`),
/// projecting every parity row incident to any sampled site (`turnkey_w3_sb_straggler.md §1`).
pub fn neighborhood_nullity<V: C3ParityView>(view: &V, scratch: &mut NullityScratch) -> u8 {
    let Some(seed) = view.first_unsatisfied() else {
        return 0;
    };

    let mut sites = [0usize; 32];
    let mut len = 0usize;
    append_free_u32(view, seed, &mut sites, &mut len);

    let mut head = 0usize;
    while head < len && len < sites.len() {
        let q = sites[head];
        head += 1;
        for &r32 in view.incident_rows(q) {
            append_free_u32(view, r32 as usize, &mut sites, &mut len);
            if len == sites.len() {
                break;
            }
        }
    }

    for (column, &q) in sites[..len].iter().enumerate() {
        for &r32 in view.incident_rows(q) {
            let r = r32 as usize;
            if r >= scratch.masks.len() {
                scratch.masks.resize(r + 1, 0);
            }
            if scratch.masks[r] == 0 {
                scratch.touched.push(r);
            }
            scratch.masks[r] ^= 1u32 << column;
        }
    }

    let mut basis = [0u32; 32];
    let mut rank = 0u8;
    for r in scratch.touched.drain(..) {
        let mut x = std::mem::take(&mut scratch.masks[r]);
        while x != 0 {
            let pivot = 31 - x.leading_zeros() as usize;
            if basis[pivot] == 0 {
                basis[pivot] = x;
                rank += 1;
                break;
            }
            x ^= basis[pivot];
        }
    }
    (len as u8).saturating_sub(rank)
}

/// Immediate canonical-root structural L2 trigger (`wt <= 6 && gap4 >= 12 && nullity >= 6`).
/// Short-circuits BEFORE invoking `view` whenever any cheap gate fails!
#[inline]
pub fn structural_l2<V: C3ParityView>(
    canonical_root: bool,
    wt: usize,
    gap4: i64,
    view: &V,
    scratch: &mut NullityScratch,
) -> bool {
    canonical_root && wt <= 6 && gap4 >= 12 && neighborhood_nullity(view, scratch) >= 6
}

/// Deterministic 256-bit SHA-256 fingerprint of a CSS sector problem (zero external dependencies;
/// matches `prep_cache.rs` `CodeFingerprint([u8; 32])` contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CodeFingerprint(pub [u8; 32]);

impl CodeFingerprint {
    /// Compute SHA-256 over canonical `(sector_tag, n, m, g, checks, stabilizers)`.
    pub fn from_sector_problem(prob: &qedist_core::lp::SectorProblem) -> Self {
        let mut h = Sha256::new();
        h.update(b"QEDIST-CODE-FP-V1");
        h.update(&[match prob.sector {
            qedist_core::code::Sector::X => b'X',
            qedist_core::code::Sector::Z => b'Z',
        }]);
        h.update(&(prob.n as u64).to_le_bytes());
        h.update(&(prob.checks.len() as u64).to_le_bytes());
        h.update(&(prob.stabilizers.len() as u64).to_le_bytes());
        h.update(&(prob.anchor_site as u64).to_le_bytes());
        for row in &prob.checks {
            let sup = row.support();
            h.update(&(sup.len() as u32).to_le_bytes());
            for q in sup {
                h.update(&(q as u32).to_le_bytes());
            }
        }
        for row in &prob.stabilizers {
            let sup = row.support();
            h.update(&(sup.len() as u32).to_le_bytes());
            for q in sup {
                h.update(&(q as u32).to_le_bytes());
            }
        }
        Self(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for &b in &self.0 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0xf) as usize] as char);
        }
        s
    }
}

/// Wave-1 versioned `code_prep.bin` header container (`64` bytes fixed header, aligned for mmap).
/// Designed for zero-conflict handoff to `impl-bounds`'s `prep_cache.rs` sections on merge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrepCacheManifest {
    pub version: u32,
    pub tier: TierLevel,
    pub fingerprint: CodeFingerprint,
    pub n: u32,
    pub m: u32,
    pub g: u32,
    pub section_count: u32,
}

impl PrepCacheManifest {
    pub const HEADER_BYTES: usize = 64;

    pub fn encode_header(&self) -> [u8; Self::HEADER_BYTES] {
        let mut buf = [0u8; Self::HEADER_BYTES];
        buf[0..8].copy_from_slice(&PREP_CACHE_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12] = self.tier.as_u8();
        buf[16..48].copy_from_slice(&self.fingerprint.0);
        buf[48..52].copy_from_slice(&self.n.to_le_bytes());
        buf[52..56].copy_from_slice(&self.m.to_le_bytes());
        buf[56..60].copy_from_slice(&self.g.to_le_bytes());
        buf[60..64].copy_from_slice(&self.section_count.to_le_bytes());
        buf
    }

    pub fn decode_header(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < Self::HEADER_BYTES {
            return Err(format!(
                "prep cache truncated: {} < {} bytes",
                buf.len(),
                Self::HEADER_BYTES
            ));
        }
        if buf[0..8] != PREP_CACHE_MAGIC {
            return Err("invalid prep cache magic (expected QDPREP01)".into());
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != PREP_CACHE_VERSION {
            return Err(format!("unsupported prep cache version {version}"));
        }
        let tier = match buf[12] {
            0 => TierLevel::Tier0,
            1 => TierLevel::Tier1,
            2 => TierLevel::Tier2,
            other => return Err(format!("invalid prep cache tier byte {other} (expected 0..=2)")),
        };
        let mut fp = [0u8; 32];
        fp.copy_from_slice(&buf[16..48]);
        let n = u32::from_le_bytes(buf[48..52].try_into().unwrap());
        let m = u32::from_le_bytes(buf[52..56].try_into().unwrap());
        let g = u32::from_le_bytes(buf[56..60].try_into().unwrap());
        let section_count = u32::from_le_bytes(buf[60..64].try_into().unwrap());
        Ok(Self {
            version,
            tier,
            fingerprint: CodeFingerprint(fp),
            n,
            m,
            g,
            section_count,
        })
    }

    /// Atomically write the header to `path` via uniquely-named exclusive temp file + rename.
    /// Refuses to overwrite an existing non-`QDPREP01` file or a populated `QDPREP01` cache
    /// (`len > HEADER_BYTES`) with a header-only manifest!
    pub fn write_atomic(&self, path: &Path) -> Result<(), String> {
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        if path.exists() {
            let meta = fs::metadata(path)
                .map_err(|e| format!("failed to stat existing '{}': {e}", path.display()))?;
            if meta.is_dir() {
                return Err(format!(
                    "refusing to overwrite directory '{}' with prep cache",
                    path.display()
                ));
            }
            if meta.len() > 0 {
                let mut f = File::open(path)
                    .map_err(|e| format!("failed to inspect existing '{}': {e}", path.display()))?;
                let mut magic = [0u8; 8];
                let ok_magic = f.read_exact(&mut magic).is_ok() && magic == PREP_CACHE_MAGIC;
                if !ok_magic {
                    return Err(format!(
                        "refusing to overwrite non-QDPREP01 file '{}' ({} bytes)",
                        path.display(),
                        meta.len()
                    ));
                }
                if self.section_count == 0 && meta.len() > Self::HEADER_BYTES as u64 {
                    return Err(format!(
                        "refusing to clobber populated QDPREP01 cache '{}' ({} bytes) with empty 64B manifest",
                        path.display(),
                        meta.len()
                    ));
                }
            }
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
            }
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("tmp.{}.{}", std::process::id(), seq));
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| format!("failed to create '{}': {e}", tmp.display()))?;
            f.write_all(&self.encode_header())
                .map_err(|e| format!("failed to write '{}': {e}", tmp.display()))?;
            f.sync_all()
                .map_err(|e| format!("failed to sync '{}': {e}", tmp.display()))?;
        }
        // Race-free atomic publication:
        // - Header-only (`section_count == 0`): use POSIX-atomic `hard_link` (fails with
        //   `AlreadyExists` instead of ever racing/clobbering a concurrently published cache!).
        // - Populated (`section_count > 0`): atomic `rename`.
        if self.section_count == 0 {
            let link_res = fs::hard_link(&tmp, path);
            let _ = fs::remove_file(&tmp);
            link_res.map_err(|e| {
                format!(
                    "refusing to overwrite existing prep cache '{}' atomically: {e}",
                    path.display()
                )
            })?;
        } else {
            fs::rename(&tmp, path).map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!(
                    "failed to atomically rename '{}' -> '{}': {e}",
                    tmp.display(),
                    path.display()
                )
            })?;
        }
        let dir_path = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        File::open(dir_path)
            .and_then(|d| d.sync_all())
            .map_err(|e| format!("failed to sync directory '{}': {e}", dir_path.display()))
    }

    /// Read and validate `code_prep.bin` header against `expected_fp`.
    pub fn load_and_verify(path: &Path, expected_fp: &CodeFingerprint) -> Result<Self, String> {
        let mut f =
            File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
            .len();
        let mut buf = [0u8; Self::HEADER_BYTES];
        f.read_exact(&mut buf)
            .map_err(|e| format!("failed to read header from '{}': {e}", path.display()))?;
        let manifest = Self::decode_header(&buf)?;
        if manifest.section_count > 0 && file_len <= Self::HEADER_BYTES as u64 {
            return Err(format!(
                "prep cache '{}' claims {} sections but contains header only ({file_len} bytes)",
                path.display(),
                manifest.section_count
            ));
        }
        if manifest.fingerprint != *expected_fp {
            return Err(format!(
                "prep cache fingerprint mismatch for '{}': file={} expected={}",
                path.display(),
                manifest.fingerprint.to_hex(),
                expected_fp.to_hex()
            ));
        }
        Ok(manifest)
    }
}

/// Minimal FIPS 180-4 SHA-256 implementation (zero external crates).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            let rem = 64 - self.buf_len;
            self.update(&pad[..rem]);
        }
        let pad = [0u8; 56];
        let rem = 56 - self.buf_len;
        self.update(&pad[..rem]);
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.state[i].to_be_bytes());
        }
        out
    }
}

// ============================================================================
// Wave-12B (`W35SURV1`): Deterministic `S18`-Survivor Reservoir Dumper & Codec
// ============================================================================

/// Magic header for atomic `S18`-survivor trace dumps consumed by the Wave-12B offline miner.
pub const W35SURV1_MAGIC: [u8; 8] = *b"W35SURV1";
pub const W35SURV1_VERSION: u16 = 1;
pub const DEFAULT_DUMP_S18_MAX: usize = 8_192;

/// Single captured `PostS18` surviving DFS node snapshot for offline `BoxDual512` mining.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S18SurvivorTrace {
    pub wt: u16,
    pub eff_b: u16,
    pub d4_total: i32,
    pub selected: Vec<u32>,
    pub live_words: Vec<u64>,
    pub syn_words: Vec<u64>,
}

/// Verified `W35SURV1` file payload containing deterministically sorted & deduped `S18`-survivors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S18SurvivorFile {
    pub code_fingerprint: [u8; 32],
    pub css_side: u8,
    pub n: u32,
    pub m: u32,
    pub g: u32,
    pub total_seen: u64,
    pub traces: Vec<S18SurvivorTrace>,
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Per-worker deterministic Vitter-R reservoir sampler for qualifying `PostS18` survivors.
/// Stored as `Option<S18SurvivorReservoir>` on `SearchState` (`None` => 0 overhead in normal runs).
#[derive(Clone, Debug)]
pub struct S18SurvivorReservoir {
    cap: usize,
    seen: u64,
    rng: u64,
    traces: Vec<S18SurvivorTrace>,
}

impl S18SurvivorReservoir {
    pub fn new(cap: usize, worker_id: usize) -> Self {
        let seed = 0x5733_3553_5552_5631u64
            ^ ((worker_id as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((cap as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        Self {
            cap,
            seen: 0,
            rng: seed,
            traces: Vec::with_capacity(cap.min(1024)),
        }
    }

    pub fn seen(&self) -> u64 {
        self.seen
    }

    pub fn len(&self) -> usize {
        self.traces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.traces.is_empty()
    }

    /// Observe one qualifying `PostS18` survivor node (`live_words = free_mask [& u_alive]`).
    pub fn observe(
        &mut self,
        wt: usize,
        eff_b: usize,
        d4_total: i32,
        selected: &[u32],
        live_words: &[u64],
        syn_words: &[u64],
    ) {
        if self.cap == 0 {
            return;
        }
        let idx_seen = self.seen;
        self.seen = self.seen.saturating_add(1);
        let slot = if self.traces.len() < self.cap {
            None
        } else {
            let r = splitmix64_next(&mut self.rng) % (idx_seen + 1);
            if (r as usize) < self.cap {
                Some(r as usize)
            } else {
                return;
            }
        };

        let wt_u16 = wt.min(u16::MAX as usize) as u16;
        let eff_b_u16 = eff_b.min(u16::MAX as usize) as u16;

        match slot {
            None => {
                let mut sel: Vec<u32> = selected.to_vec();
                sel.sort_unstable();
                sel.dedup();
                self.traces.push(S18SurvivorTrace {
                    wt: wt_u16,
                    eff_b: eff_b_u16,
                    d4_total,
                    selected: sel,
                    live_words: live_words.to_vec(),
                    syn_words: syn_words.to_vec(),
                });
            }
            Some(pos) => {
                let dst = &mut self.traces[pos];
                dst.wt = wt_u16;
                dst.eff_b = eff_b_u16;
                dst.d4_total = d4_total;
                dst.selected.clear();
                dst.selected.extend_from_slice(selected);
                dst.selected.sort_unstable();
                dst.selected.dedup();
                dst.live_words.clear();
                dst.live_words.extend_from_slice(live_words);
                dst.syn_words.clear();
                dst.syn_words.extend_from_slice(syn_words);
            }
        }
    }

    /// Merge per-worker reservoirs, deterministically sort & dedup (`#281` Guard #5),
    /// and cap cleanly to `<= cap` traces via deterministic even-stride selection.
    pub fn merge_and_finalize(
        reservoirs: Vec<Self>,
        cap: usize,
        code_fingerprint: [u8; 32],
        css_side: u8,
        n: u32,
        m: u32,
        g: u32,
    ) -> S18SurvivorFile {
        let mut total_seen = 0u64;
        let mut all = Vec::new();
        for mut r in reservoirs {
            total_seen = total_seen.saturating_add(r.seen);
            all.append(&mut r.traces);
        }
        all.sort_unstable_by(|a, b| {
            a.wt.cmp(&b.wt)
                .then_with(|| a.eff_b.cmp(&b.eff_b))
                .then_with(|| a.selected.cmp(&b.selected))
                .then_with(|| a.syn_words.cmp(&b.syn_words))
                .then_with(|| a.live_words.cmp(&b.live_words))
                .then_with(|| a.d4_total.cmp(&b.d4_total))
        });
        all.dedup_by(|a, b| {
            a.wt == b.wt
                && a.eff_b == b.eff_b
                && a.selected == b.selected
                && a.syn_words == b.syn_words
                && a.live_words == b.live_words
        });
        if cap > 0 && all.len() > cap {
            let len = all.len();
            let mut down = Vec::with_capacity(cap);
            for i in 0..cap {
                let idx = (i * len) / cap;
                down.push(all[idx].clone());
            }
            all = down;
        } else if cap == 0 {
            all.clear();
        }
        S18SurvivorFile {
            code_fingerprint,
            css_side,
            n,
            m,
            g,
            total_seen,
            traces: all,
        }
    }
}

/// Encode `S18SurvivorFile` to canonical little-endian `W35SURV1` bytes with trailing SHA-256.
pub fn encode_w35surv1(file: &S18SurvivorFile) -> Result<Vec<u8>, String> {
    if file.css_side > 1 {
        return Err(format!("invalid W35SURV1 css_side {}", file.css_side));
    }
    let nw = (file.n as usize).div_ceil(64);
    let mw = (file.m as usize).div_ceil(64);
    if file.traces.len() > u32::MAX as usize {
        return Err("W35SURV1 trace count exceeds u32::MAX".into());
    }
    let est_per = 10 + 8 * (nw + mw) + 64;
    let mut out = Vec::with_capacity(72 + file.traces.len().saturating_mul(est_per) + 32);
    out.extend_from_slice(&W35SURV1_MAGIC);
    out.extend_from_slice(&W35SURV1_VERSION.to_le_bytes());
    out.push(file.css_side);
    out.push(0u8); // reserved
    out.extend_from_slice(&file.n.to_le_bytes());
    out.extend_from_slice(&file.m.to_le_bytes());
    out.extend_from_slice(&file.g.to_le_bytes());
    out.extend_from_slice(&file.code_fingerprint);
    out.extend_from_slice(&file.total_seen.to_le_bytes());
    out.extend_from_slice(&(file.traces.len() as u32).to_le_bytes());

    for (ti, t) in file.traces.iter().enumerate() {
        if t.selected.len() > u16::MAX as usize {
            return Err(format!("W35SURV1 trace {ti} selected len exceeds u16::MAX"));
        }
        if t.live_words.len() != nw || t.syn_words.len() != mw {
            return Err(format!(
                "W35SURV1 trace {ti} word length mismatch (live {} != {nw}, syn {} != {mw})",
                t.live_words.len(),
                t.syn_words.len()
            ));
        }
        out.extend_from_slice(&t.wt.to_le_bytes());
        out.extend_from_slice(&t.eff_b.to_le_bytes());
        out.extend_from_slice(&t.d4_total.to_le_bytes());
        out.extend_from_slice(&(t.selected.len() as u16).to_le_bytes());
        let mut prev_q: Option<u32> = None;
        for &q in &t.selected {
            if q >= file.n {
                return Err(format!("W35SURV1 trace {ti} site {q} >= n {}", file.n));
            }
            if let Some(pq) = prev_q {
                if q <= pq {
                    return Err(format!(
                        "W35SURV1 trace {ti} selected sites not strictly ascending ({pq}, {q})"
                    ));
                }
            }
            prev_q = Some(q);
            out.extend_from_slice(&q.to_le_bytes());
        }
        for &w in &t.live_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &t.syn_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    let mut h = Sha256::new();
    h.update(&out);
    let digest = h.finalize();
    out.extend_from_slice(&digest);
    Ok(out)
}

/// Zero-trust decode & verify `W35SURV1` bytes (checks SHA-256, magic/version, optional fingerprint/sector,
/// word dimensions, site bounds, and exact EOF).
pub fn decode_w35surv1(
    bytes: &[u8],
    expected_fp: Option<&[u8; 32]>,
    expected_css_side: Option<u8>,
) -> Result<S18SurvivorFile, String> {
    const HDR_LEN: usize = 8 + 2 + 1 + 1 + 4 + 4 + 4 + 32 + 8 + 4; // 68 bytes
    if bytes.len() < HDR_LEN + 32 {
        return Err(format!(
            "W35SURV1 truncated: {} bytes < minimum {}",
            bytes.len(),
            HDR_LEN + 32
        ));
    }
    let payload_end = bytes.len() - 32;
    let payload = &bytes[..payload_end];
    let stored_digest = &bytes[payload_end..];
    let mut h = Sha256::new();
    h.update(payload);
    if h.finalize().as_slice() != stored_digest {
        return Err("W35SURV1 SHA-256 checksum mismatch (corrupted or tampered file)".into());
    }

    if payload[0..8] != W35SURV1_MAGIC {
        return Err("W35SURV1 magic mismatch".into());
    }
    let version = u16::from_le_bytes([payload[8], payload[9]]);
    if version != W35SURV1_VERSION {
        return Err(format!("unsupported W35SURV1 version {version}"));
    }
    let css_side = payload[10];
    if css_side > 1 {
        return Err(format!("invalid W35SURV1 css_side {css_side}"));
    }
    if payload[11] != 0 {
        return Err(format!("non-zero W35SURV1 reserved byte {}", payload[11]));
    }
    let n = u32::from_le_bytes(payload[12..16].try_into().unwrap());
    let m = u32::from_le_bytes(payload[16..20].try_into().unwrap());
    let g = u32::from_le_bytes(payload[20..24].try_into().unwrap());
    let mut code_fingerprint = [0u8; 32];
    code_fingerprint.copy_from_slice(&payload[24..56]);
    let total_seen = u64::from_le_bytes(payload[56..64].try_into().unwrap());
    let num_traces = u32::from_le_bytes(payload[64..68].try_into().unwrap()) as usize;

    if let Some(exp_fp) = expected_fp {
        if &code_fingerprint != exp_fp {
            return Err("W35SURV1 code_fingerprint mismatch".into());
        }
    }
    if let Some(exp_side) = expected_css_side {
        if css_side != exp_side {
            return Err(format!(
                "W35SURV1 css_side mismatch: file has {css_side}, expected {exp_side}"
            ));
        }
    }

    let nw = (n as usize).div_ceil(64);
    let mw = (m as usize).div_ceil(64);
    let mut cur = HDR_LEN;
    let mut traces = Vec::with_capacity(num_traces.min(16_384));

    for ti in 0..num_traces {
        if cur + 10 > payload.len() {
            return Err(format!("W35SURV1 truncated reading trace {ti} header"));
        }
        let wt = u16::from_le_bytes([payload[cur], payload[cur + 1]]);
        let eff_b = u16::from_le_bytes([payload[cur + 2], payload[cur + 3]]);
        let d4_total = i32::from_le_bytes(payload[cur + 4..cur + 8].try_into().unwrap());
        let sel_len = u16::from_le_bytes([payload[cur + 8], payload[cur + 9]]) as usize;
        cur += 10;

        let need = sel_len
            .checked_mul(4)
            .and_then(|x| x.checked_add(nw.checked_mul(8)?))
            .and_then(|x| x.checked_add(mw.checked_mul(8)?))
            .ok_or_else(|| format!("W35SURV1 overflow reading trace {ti}"))?;
        if cur + need > payload.len() {
            return Err(format!("W35SURV1 truncated reading trace {ti} body"));
        }

        let mut selected = Vec::with_capacity(sel_len);
        let mut prev_q: Option<u32> = None;
        for _ in 0..sel_len {
            let q = u32::from_le_bytes(payload[cur..cur + 4].try_into().unwrap());
            cur += 4;
            if q >= n {
                return Err(format!("W35SURV1 trace {ti} site {q} >= n {n}"));
            }
            if let Some(pq) = prev_q {
                if q <= pq {
                    return Err(format!(
                        "W35SURV1 trace {ti} selected sites not strictly ascending ({pq}, {q})"
                    ));
                }
            }
            prev_q = Some(q);
            selected.push(q);
        }

        let mut live_words = Vec::with_capacity(nw);
        for _ in 0..nw {
            let w = u64::from_le_bytes(payload[cur..cur + 8].try_into().unwrap());
            cur += 8;
            live_words.push(w);
        }
        let mut syn_words = Vec::with_capacity(mw);
        for _ in 0..mw {
            let w = u64::from_le_bytes(payload[cur..cur + 8].try_into().unwrap());
            cur += 8;
            syn_words.push(w);
        }

        traces.push(S18SurvivorTrace {
            wt,
            eff_b,
            d4_total,
            selected,
            live_words,
            syn_words,
        });
    }

    if cur != payload.len() {
        return Err(format!(
            "W35SURV1 trailing garbage: cursor {cur} != payload len {}",
            payload.len()
        ));
    }

    Ok(S18SurvivorFile {
        code_fingerprint,
        css_side,
        n,
        m,
        g,
        total_seen,
        traces,
    })
}

/// Atomically write `W35SURV1` file to `path` via temp file + fsync + rename.
pub fn write_w35surv1_atomic(path: &Path, file: &S18SurvivorFile) -> Result<usize, String> {
    let bytes = encode_w35surv1(file)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("create parent dir '{}' failed: {e}", parent.display())
            })?;
        }
    }
    let tmp_name = format!(
        "{}.tmp.{}",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("w35surv1"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create '{}' failed: {e}", tmp_path.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write '{}' failed: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync '{}' failed: {e}", tmp_path.display()))?;
    }
    std::fs::rename(&tmp_path, path)
        .map_err(|e| format!("atomic rename '{}' -> '{}' failed: {e}", tmp_path.display(), path.display()))?;
    Ok(bytes.len())
}

/// Read & zero-trust verify a `W35SURV1` survivor dump file from disk.
pub fn read_w35surv1_verified(
    path: &Path,
    expected_fp: Option<&[u8; 32]>,
    expected_css_side: Option<u8>,
) -> Result<S18SurvivorFile, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("read W35SURV1 '{}' failed: {e}", path.display()))?;
    decode_w35surv1(&bytes, expected_fp, expected_css_side)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::code::{CSSCode, Sector};
    use qedist_core::lp::SectorProblem;

    fn make_steane_7_1_3() -> CSSCode {
        let rows = vec![
            vec![0, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        CSSCode::from_sparse(
            Some("steane_7_1_3".into()),
            7,
            &rows,
            &rows,
            1,
            Vec::new(),
            None,
            &[],
            &[],
            None,
        )
        .unwrap()
    }

    #[test]
    fn sha256_known_vectors() {
        let mut h_empty = Sha256::new();
        h_empty.update(b"");
        assert_eq!(
            CodeFingerprint(h_empty.finalize()).to_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            CodeFingerprint(h_abc.finalize()).to_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn tier_mode_and_bypass_and_ladder() {
        assert_eq!(TierMode::parse_str("off").unwrap(), TierMode::Off);
        assert_eq!(TierMode::parse_str("auto").unwrap(), TierMode::Auto);
        assert_eq!(
            TierMode::parse_str("0").unwrap(),
            TierMode::Force(TierLevel::Tier0)
        );
        assert_eq!(
            TierMode::parse_str("1").unwrap(),
            TierMode::Force(TierLevel::Tier1)
        );
        assert_eq!(
            TierMode::parse_str("2").unwrap(),
            TierMode::Force(TierLevel::Tier2)
        );
        assert!(TierMode::parse_str("3").is_err());

        assert!(fast_tier0_bypass(16, 16)); // 2^16 = 65536 <= 65536
        assert!(!fast_tier0_bypass(17, 17)); // 2^17 = 131072 > 65536
        assert!(fast_tier0_bypass(200, 2)); // 1 + 200 + 19900 = 20101 <= 65536
        assert!(!fast_tier0_bypass(200, 3)); // > 1.3M > 65536

        let cfg = TierConfig::default();
        assert_eq!(classify_cpu_hours(0.0, &cfg), TierLevel::Tier0);
        assert_eq!(classify_cpu_hours(10.0, &cfg), TierLevel::Tier0);
        assert_eq!(classify_cpu_hours(10.1, &cfg), TierLevel::Tier1);
        assert_eq!(classify_cpu_hours(499.9, &cfg), TierLevel::Tier1);
        assert_eq!(classify_cpu_hours(500.0, &cfg), TierLevel::Tier2);

        // Ladder gate: tiny prev1 -> 0.0 (Tier 0); steep growth clamps ratio at 25x.
        assert_eq!(ladder_estimate_cpu_h(0.001, 0.01), 0.0);
        let est = ladder_estimate_cpu_h(1000.0, 5000.0); // ratio 5 -> 25000s = 6.94h
        assert!((est - 25_000.0 / 3600.0).abs() < 1e-6);
        let est_t1 = ladder_estimate_cpu_h(2000.0, 10_000.0); // ratio 5 -> 50000s = 13.89h
        assert_eq!(classify_cpu_hours(est_t1, &cfg), TierLevel::Tier1);
    }

    #[test]
    fn median_of_means_tames_single_outlier() {
        let mut v = vec![100.0; 64];
        v[7] = 1e12; // single wild outlier in one of 8 blocks
        let m = median_of_means(&v);
        assert!((m - 100.0).abs() < 1e-9);
    }

    #[test]
    fn runtime_straggler_overlay_preserves_zero_tier0_and_stateless_invariants() {
        let base = W6Flags::from_protocol_token("w28-base+s2p+upd2+pd2p+p84+bbc+bbc2+bbcpu+bba3d2+lpck+s18fast+bbvec")
            .unwrap();
        assert_eq!(apply_upfront_tier_overlay(&base, TierLevel::Tier0), base);
        assert_eq!(
            apply_upfront_tier_overlay_for_code(&base, TierLevel::Tier0, true),
            base
        );
        // `#115`/`#116`: On `w=6` BB (`is_bb_w6 = true`), upfront Tier 1/2 MUST NOT enable
        // `w29_upper_sb`, `w32_cut_branch`, `w34_d4pair`, or `w33_bz_rref`.
        let bb_t1 = apply_upfront_tier_overlay_for_code(&base, TierLevel::Tier1, true);
        let bb_t2 = apply_upfront_tier_overlay_for_code(&base, TierLevel::Tier2, true);
        assert_eq!(bb_t1.w29_upper_sb, base.w29_upper_sb);
        assert_eq!(bb_t1.w32_cut_branch, base.w32_cut_branch);
        assert_eq!(bb_t1.w34_d4pair, base.w34_d4pair);
        assert_eq!(bb_t2.w33_bz_rref, base.w33_bz_rref);
        assert_eq!(apply_straggler_tier_overlay(&base, 0), base);

        let t1 = apply_straggler_tier_overlay(&base, 1);
        let t2 = apply_straggler_tier_overlay(&base, 2);
        // Must NEVER flip build-time CSR flags or stateful replay / lp_price flags!
        assert_eq!(t1.w29_lp_price, base.w29_lp_price);
        assert_eq!(t2.w29_lp_price, base.w29_lp_price);
        assert_eq!(t1.w29_bb_canon, base.w29_bb_canon);
        assert_eq!(t2.w29_bb_canon, base.w29_bb_canon);
        assert_eq!(t1.w28_r2b_replay, base.w28_r2b_replay);
        assert_eq!(t2.w28_r2b_replay, base.w28_r2b_replay);
        assert_eq!(t1.w29_s18_inherit, base.w29_s18_inherit);
        assert_eq!(t2.w29_s18_inherit, base.w29_s18_inherit);
        assert_eq!(t1.w34_primal_isd, base.w34_primal_isd);
        assert_eq!(t2.w34_primal_isd, base.w34_primal_isd);
        // Tier 1/2 runtime flags active on general codes:
        assert!(t1.w29_s18_early_prune && t1.w29_upper_lp && t1.w29_upper_sb && t1.w34_d4pair);
        assert!(t2.w29_s18_high_budget && t2.w29_mid_lp && t2.w33_bz_rref);
        // BB w=6 monotonic guard (`#38`):
        let bb1 = apply_straggler_tier_overlay_for_code(&base, 1, true);
        let bb2 = apply_straggler_tier_overlay_for_code(&base, 2, true);
        assert!(bb1.w29_s18_early_prune && bb1.w29_upper_lp && !bb1.w29_upper_sb && !bb1.w32_cut_branch);
        assert!(bb2.w29_s18_high_budget && bb2.w29_mid_lp && !bb2.w33_bz_rref);
    }

    #[test]
    fn prep_cache_manifest_roundtrip_and_fp_guard() {
        let code = make_steane_7_1_3();
        let prob = SectorProblem::whole(&code, Sector::Z, true);
        let fp = CodeFingerprint::from_sector_problem(&prob);
        let m = PrepCacheManifest {
            version: PREP_CACHE_VERSION,
            tier: TierLevel::Tier2,
            fingerprint: fp,
            n: prob.n as u32,
            m: prob.checks.len() as u32,
            g: prob.stabilizers.len() as u32,
            section_count: 0,
        };
        let mut p = std::env::temp_dir();
        p.push(format!("qedist_prep_ut_{}.bin", std::process::id()));
        m.write_atomic(&p).unwrap();
        let loaded = PrepCacheManifest::load_and_verify(&p, &fp).unwrap();
        assert_eq!(loaded, m);
        let bad_fp = CodeFingerprint([0xffu8; 32]);
        assert!(PrepCacheManifest::load_and_verify(&p, &bad_fp).is_err());
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn straggler_escalation_exact_parity_unsat_and_sat() {
        let steane = make_steane_7_1_3();
        let prob_steane = SectorProblem::whole(&steane, Sector::Z, true);

        // [[18, 2, 3]] 3x3 toric code: 18 qubits, 9 X checks, 9 Z checks, d = 3.
        let mut hx: Vec<Vec<usize>> = Vec::new();
        let mut hz: Vec<Vec<usize>> = Vec::new();
        let l = 3usize;
        let h_edge = |r: usize, c: usize| -> usize { r * l + c };
        let v_edge = |r: usize, c: usize| -> usize { l * l + r * l + c };
        for r in 0..l {
            for c in 0..l {
                let cm = (c + l - 1) % l;
                let rm = (r + l - 1) % l;
                hx.push(vec![
                    h_edge(r, c),
                    h_edge(r, cm),
                    v_edge(r, c),
                    v_edge(rm, c),
                ]);
                let cp = (c + 1) % l;
                let rp = (r + 1) % l;
                hz.push(vec![
                    h_edge(r, c),
                    h_edge(rp, c),
                    v_edge(r, c),
                    v_edge(r, cp),
                ]);
            }
        }
        let toric = CSSCode::from_sparse(
            Some("toric_3x3".into()),
            2 * l * l,
            &hx,
            &hz,
            1,
            Vec::new(),
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob_toric = SectorProblem::whole(&toric, Sector::Z, false);

        for (prob, w_excl, w_wit) in [(&prob_steane, 2usize, 3usize), (&prob_toric, 2usize, 3usize)]
        {
            for &cutoff in &[w_excl, w_wit] {
                let mut base_cfg = crate::state::SolverConfig::default();
                base_cfg.cutoff = cutoff;
                base_cfg.threads = 1;
                let base_res =
                    crate::protocols::run_sector_problem_by_name("w30-auto", prob, &base_cfg)
                        .unwrap();

                for &threads in &[1usize, 4usize] {
                    let mut esc_cfg = base_cfg.clone();
                    esc_cfg.threads = threads;
                    esc_cfg.tier.mode = TierMode::Force(TierLevel::Tier1);
                    esc_cfg.tier.straggler = StragglerConfig {
                        enabled: true,
                        max_tier: 2,
                        tier1_node_threshold: 1, // force immediate peeling on first tick!
                        tier2_node_threshold: 1,
                        min_budget: 1,
                        structural_l2: false,
                    };
                    let esc_res =
                        crate::protocols::run_sector_problem_by_name("w30-auto", prob, &esc_cfg)
                            .unwrap();
                    assert_eq!(esc_res.status, base_res.status);
                    if let Some(ref w) = esc_res.witness {
                        assert_eq!(w.weight, base_res.witness.as_ref().unwrap().weight);
                    }
                }
            }
        }

        // Verify Knuth probe exercises the real dive loop on a code above `fast_tier0_bypass`
        // (`toric_5x5`: n = 50, W = 5 -> sum C(50, i) > 2.3M > 65,536 -> no bypass!).
        let l5 = 5usize;
        let mut hx5: Vec<Vec<usize>> = Vec::new();
        let mut hz5: Vec<Vec<usize>> = Vec::new();
        let h5 = |r: usize, c: usize| -> usize { r * l5 + c };
        let v5 = |r: usize, c: usize| -> usize { l5 * l5 + r * l5 + c };
        for r in 0..l5 {
            for c in 0..l5 {
                let cm = (c + l5 - 1) % l5;
                let rm = (r + l5 - 1) % l5;
                hx5.push(vec![h5(r, c), h5(r, cm), v5(r, c), v5(rm, c)]);
                let cp = (c + 1) % l5;
                let rp = (r + 1) % l5;
                hz5.push(vec![h5(r, c), h5(rp, c), v5(r, c), v5(r, cp)]);
            }
        }
        let toric5 = CSSCode::from_sparse(
            Some("toric_5x5".into()),
            2 * l5 * l5,
            &hx5,
            &hz5,
            1,
            Vec::new(),
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob_toric5 = SectorProblem::whole(&toric5, Sector::Z, false);
        let mut p_cfg = crate::state::SolverConfig::default();
        p_cfg.cutoff = 5;
        let t_cfg = TierConfig {
            mode: TierMode::Auto,
            probe_secs: 2.0,
            probe_max_dives: 24,
            ..TierConfig::default()
        };
        let rep = crate::protocols::probe_sector_problem_by_name(
            "w30-auto",
            &prob_toric5,
            &p_cfg,
            &t_cfg,
        )
        .unwrap();
        assert!(!rep.fast_bypass);
        assert!(rep.dives_completed > 0);
        assert!(rep.total_probe_nodes > 0);
        assert!(rep.estimated_nodes > 0.0 && rep.estimated_cpu_h.is_finite());
    }

    #[test]
    fn structural_l2_threshold_boundaries_and_short_circuit() {
        use std::cell::Cell;

        struct FixtureView {
            rows: Vec<Vec<u32>>,
            inc: Vec<Vec<u32>>,
            calls: Cell<usize>,
        }
        impl FixtureView {
            fn build(k_pairs: usize) -> Self {
                let mut rows = Vec::with_capacity(1 + k_pairs);
                rows.push((0u32..32).collect());
                for i in 1..=k_pairs {
                    rows.push(vec![0, i as u32]);
                }
                let mut inc = vec![Vec::new(); 32];
                for (r, sites) in rows.iter().enumerate() {
                    for &q in sites {
                        inc[q as usize].push(r as u32);
                    }
                }
                Self {
                    rows,
                    inc,
                    calls: Cell::new(0),
                }
            }
        }
        impl C3ParityView for FixtureView {
            fn first_unsatisfied(&self) -> Option<usize> {
                self.calls.set(self.calls.get() + 1);
                Some(0)
            }
            fn row_sites(&self, row: usize) -> &[u32] {
                &self.rows[row]
            }
            fn incident_rows(&self, site: usize) -> &[u32] {
                &self.inc[site]
            }
            fn is_free(&self, _site: usize) -> bool {
                true
            }
        }

        let mut sc = NullityScratch::new(64);
        let v25 = FixtureView::build(25);
        assert!(!structural_l2(false, 6, 12, &v25, &mut sc));
        assert!(!structural_l2(true, 7, 12, &v25, &mut sc));
        assert!(!structural_l2(true, 6, 11, &v25, &mut sc));
        assert_eq!(v25.calls.get(), 0);
        assert!(structural_l2(true, 6, 12, &v25, &mut sc));
        assert_eq!(v25.calls.get(), 1);
        let v26 = FixtureView::build(26);
        assert!(!structural_l2(true, 6, 12, &v26, &mut sc));
        assert_eq!(neighborhood_nullity(&v26, &mut sc), 5);
    }

    #[test]
    fn live_p0_w35_rcef_sb_and_structural_l2_exact_parity() {
        let steane = make_steane_7_1_3();
        let prob_steane = SectorProblem::whole(&steane, Sector::Z, true);

        let l = 3usize;
        let h_edge = |r: usize, c: usize| -> usize { r * l + c };
        let v_edge = |r: usize, c: usize| -> usize { l * l + r * l + c };
        let mut hx: Vec<Vec<usize>> = Vec::new();
        let mut hz: Vec<Vec<usize>> = Vec::new();
        for r in 0..l {
            for c in 0..l {
                let mut xrow = vec![
                    h_edge(r, c),
                    h_edge(r, (c + l - 1) % l),
                    v_edge(r, c),
                    v_edge((r + l - 1) % l, c),
                ];
                xrow.sort_unstable();
                hx.push(xrow);
                let mut zrow = vec![
                    h_edge(r, c),
                    h_edge((r + 1) % l, c),
                    v_edge(r, c),
                    v_edge(r, (c + 1) % l),
                ];
                zrow.sort_unstable();
                hz.push(zrow);
            }
        }
        let toric = CSSCode::from_sparse(
            Some("toric_3x3".into()),
            18,
            &hx,
            &hz,
            1,
            Vec::new(),
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob_toric = SectorProblem::whole(&toric, Sector::Z, false);

        for (code, prob, cutoff, expect_wit) in [
            (&steane, &prob_steane, 2usize, false),
            (&steane, &prob_steane, 3usize, true),
            (&toric, &prob_toric, 2usize, false),
            (&toric, &prob_toric, 3usize, true),
            // Exercise `budget >= 12` live Strong Branching path (`try_w35_strong_branch`)!
            (&toric, &prob_toric, 14usize, true),
        ] {
            let mut base_cfg = crate::state::SolverConfig::default();
            base_cfg.cutoff = cutoff;
            base_cfg.threads = 1;
            let r_base =
                crate::protocols::run_sector_problem_by_name("w30-auto", prob, &base_cfg).unwrap();

            for force_isa in [Some(crate::simd::IsaLevel::Scalar), None] {
                let mut w35_cfg = base_cfg.clone();
                w35_cfg.threads = 2;
                w35_cfg.force_isa = force_isa;
                w35_cfg.tier.resolved_tier = TierLevel::Tier1;
                w35_cfg.tier.straggler.enabled = true;
                w35_cfg.tier.straggler.structural_l2 = true;
                w35_cfg.tier.straggler.tier1_node_threshold = 4;
                w35_cfg.tier.straggler.min_budget = 1;
                let r_w35 = crate::protocols::run_sector_problem_by_name(
                    "w30-auto+w35rcef+w35sb",
                    prob,
                    &w35_cfg,
                )
                .unwrap();
                assert_eq!(r_w35.status, r_base.status);
                assert_eq!(r_w35.witness.is_some(), expect_wit);
                if let Some(w) = r_w35.witness {
                    assert!(code.verify_witness_support(&w.support, Sector::Z));
                    assert!(w.weight <= cutoff && w.weight >= 3);
                }
            }
        }
    }

    #[test]
    fn live_w35_bounds_bridge_and_prep_cache_exact_parity() {
        // `#77` item 1: `--ram-budget-mb` clamping on owned `PrepCache::load`.
        assert_eq!(owned_prep_cache_max_bytes(0), 0);
        assert_eq!(owned_prep_cache_max_bytes(16), 16 * 1024 * 1024);
        assert_eq!(
            owned_prep_cache_max_bytes(1024),
            crate::prep_cache::PREP_OSG_COMPACT_MAX_BYTES
        );

        let steane = make_steane_7_1_3();
        for sector in [Sector::Z, Sector::X] {
            let prob_steane = SectorProblem::whole(&steane, sector, true);
            let css_side = crate::protocols::css_side_for_sector(sector);

            for (tier_lvl, proto_tok) in [
                (
                    TierLevel::Tier0,
                    "w30-auto+w35cokerbank+w35autply+w35mitmtail+w35cdcl+w35rcef+w35sb",
                ),
                (TierLevel::Tier1, "w30-auto"),
                (TierLevel::Tier2, "w30-auto"),
            ] {
                for (cutoff, expect_wit) in [(2usize, false), (3usize, true)] {
                    let mut prep_cfg = crate::state::SolverConfig::default();
                    prep_cfg.cutoff = cutoff;
                    prep_cfg.tier.resolved_tier = tier_lvl;
                    let work_csr = crate::protocols::prepare_work_code_by_name(
                        proto_tok,
                        &prob_steane,
                        &prep_cfg,
                    )
                    .unwrap();
                    let mut prep_path = std::env::temp_dir();
                    prep_path.push(format!(
                        "qedist_w35_bridge_prep_{}_{}_{}_{}.bin",
                        std::process::id(),
                        sector.as_lower(),
                        tier_lvl.as_str(),
                        cutoff
                    ));
                    let prep_tier = match tier_lvl {
                        TierLevel::Tier0 => crate::prep_cache::PrepTier::Tier0,
                        TierLevel::Tier1 => crate::prep_cache::PrepTier::Tier1,
                        TierLevel::Tier2 => crate::prep_cache::PrepTier::Tier2,
                    };
                    let opts = crate::prep_cache::PrepBuildOptions::compact_osg(prep_tier);
                    let saved = crate::prep_cache::PrepCache::build_w35_and_save(
                        &work_csr, css_side, &opts, &prep_path,
                    )
                    .unwrap();
                    assert!(!saved.sections().is_empty());

                    // `#77` item 1: `--ram-budget-mb=0` MUST reject loading a binary `PrepCache`
                    // (tested on UNSAT cutoff where `solve_problem` is guaranteed to execute
                    // without `w34_primal_isd` early witness exit).
                    if !expect_wit {
                        let mut tiny_cfg = crate::state::SolverConfig::default();
                        tiny_cfg.cutoff = cutoff;
                        tiny_cfg.tier.resolved_tier = tier_lvl;
                        tiny_cfg.tier.prep_cache_path = Some(prep_path.clone());
                        tiny_cfg.tier.prep_ram_budget_mib = 0;
                        assert!(
                            crate::protocols::run_sector_problem_by_name(
                                proto_tok,
                                &prob_steane,
                                &tiny_cfg
                            )
                            .is_err(),
                            "0 MiB RAM budget must reject non-manifest PrepCache load"
                        );
                    }

                    for threads in [1usize, 2usize] {
                        let mut cfg = crate::state::SolverConfig::default();
                        cfg.cutoff = cutoff;
                        cfg.threads = threads;
                        cfg.tier.resolved_tier = tier_lvl;
                        cfg.tier.prep_cache_path = Some(prep_path.clone());
                        cfg.tier.prep_ram_budget_mib = 500;
                        let res = crate::protocols::run_sector_problem_by_name(
                            proto_tok,
                            &prob_steane,
                            &cfg,
                        )
                        .unwrap();
                        assert_eq!(res.witness.is_some(), expect_wit);
                        if let Some(w) = res.witness {
                            assert!(steane.verify_witness_support(&w.support, sector));
                            assert_eq!(w.weight, 3);
                        } else {
                            assert_eq!(res.status, crate::state::SearchStatus::Excluded);
                        }
                    }
                    let _ = fs::remove_file(&prep_path);
                }
            }
        }
    }

    #[test]
    fn wave6_individual_engine_flags_telemetry_and_sb_parity() {
        use crate::w6_flags::W6Flags;

        // Verify all 9 individual Wave-6 per-engine protocol flags parse & trip `any_w35_bounds()`
        // on BOTH `w30-auto+...` AND `w28-base+...` (`#105`/`#107` #2).
        let base_flags = W6Flags::from_protocol_token("w30-auto").unwrap();
        assert!(!base_flags.any_w35_bounds());
        for prefix in ["w30-auto", "w28-base"] {
            for suffix in [
                "+w35hypermoat",
                "+w35tjoin",
                "+w35tile",
                "+w35qmitm",
                "+w35packk",
                "+w35prefixdom",
                "+w35cgbank",
                "+w35a2",
                "+w35coset",
            ] {
                let tok = format!("{prefix}{suffix}");
                let f = W6Flags::from_protocol_token(&tok)
                    .unwrap_or_else(|| panic!("token {tok} must parse"));
                assert!(f.any_w35_bounds(), "token {tok} must set any_w35_bounds()");
            }
        }

        // Verify Tier-0 emits `w35_bounds == None`, while Tier-1 & solo flags emit telemetry
        // and preserve exact parity on Steane (including 2-way sharding union!).
        let steane = make_steane_7_1_3();
        let prob_z = SectorProblem::whole(&steane, Sector::Z, true);

        let mut t0_cfg = crate::state::SolverConfig::default();
        t0_cfg.cutoff = 2;
        let r0 = crate::protocols::run_sector_problem_by_name("w30-auto", &prob_z, &t0_cfg)
            .unwrap();
        assert_eq!(r0.status, crate::state::SearchStatus::Excluded);
        assert!(r0.stats.w35_bounds.is_none());

        for tok in [
            "w30-auto+w35hypermoat",
            "w30-auto+w35coset",
            "w30-auto+w35autply",
            "w30-auto+w35a2",
            "w30-auto+w35prefixdom",
            "w30-auto+w35rcef",
        ] {
            for (cutoff, expect_wit) in [(2usize, false), (3usize, true)] {
                let mut cfg = crate::state::SolverConfig::default();
                cfg.cutoff = cutoff;
                cfg.threads = 2;
                let res =
                    crate::protocols::run_sector_problem_by_name(tok, &prob_z, &cfg).unwrap();
                assert_eq!(res.witness.is_some(), expect_wit, "tok={tok} W={cutoff}");
                if let Some(w) = res.witness {
                    assert!(steane.verify_witness_support(&w.support, Sector::Z));
                    assert_eq!(w.weight, 3);
                } else {
                    assert_eq!(res.status, crate::state::SearchStatus::Excluded);
                }
            }
        }

        // Verify 2-way sharding union exactness under `+w35autply` + Tier 1 on Steane W=3.
        let mut found_sharded = false;
        for si in 0..2 {
            let mut scfg = crate::state::SolverConfig::default();
            scfg.cutoff = 3;
            scfg.threads = 1;
            scfg.shard_index = Some(si);
            scfg.shard_total = Some(2);
            scfg.tier.resolved_tier = TierLevel::Tier1;
            let res = crate::protocols::run_sector_problem_by_name(
                "w30-auto+w35autply",
                &prob_z,
                &scfg,
            )
            .unwrap();
            if let Some(w) = res.witness {
                assert!(steane.verify_witness_support(&w.support, Sector::Z));
                assert_eq!(w.weight, 3);
                found_sharded = true;
            }
        }
        assert!(found_sharded, "2-way sharded union under +w35autply must find Steane d=3 witness");
    }

    #[test]
    fn w35surv1_reservoir_codec_and_tamper_rejection() {
        let fp = [0x42u8; 32];
        let mut r0 = S18SurvivorReservoir::new(4, 0);
        let mut r1 = S18SurvivorReservoir::new(4, 1);
        for i in 0..10usize {
            r0.observe(2, 12, 40, &[5, 1], &[0xFFu64], &[0x03u64 ^ (i as u64)]);
            r1.observe(2, 12, 40, &[1, 5], &[0xFFu64], &[0x03u64 ^ (i as u64)]);
        }
        let merged_a = S18SurvivorReservoir::merge_and_finalize(
            vec![r0.clone(), r1.clone()],
            4,
            fp,
            0,
            64,
            32,
            16,
        );
        // Order-independent deterministic merge (`T=1 == T=64` `#281` Guard #5)
        let merged_b =
            S18SurvivorReservoir::merge_and_finalize(vec![r1, r0], 4, fp, 0, 64, 32, 16);
        assert_eq!(merged_a, merged_b);
        assert_eq!(merged_a.total_seen, 20);
        assert!(merged_a.traces.len() <= 4 && !merged_a.traces.is_empty());
        for t in &merged_a.traces {
            assert_eq!(t.selected, vec![1u32, 5u32], "selected must be canonically sorted");
        }

        let bytes = encode_w35surv1(&merged_a).expect("encode_w35surv1");
        let decoded = decode_w35surv1(&bytes, Some(&fp), Some(0)).expect("decode_w35surv1");
        assert_eq!(decoded, merged_a);

        // Reject wrong fingerprint, wrong css_side, and 1-bit tamper!
        let bad_fp = [0x99u8; 32];
        assert!(decode_w35surv1(&bytes, Some(&bad_fp), Some(0)).is_err());
        assert!(decode_w35surv1(&bytes, Some(&fp), Some(1)).is_err());
        let mut tampered = bytes.clone();
        tampered[20] ^= 0x01;
        assert!(decode_w35surv1(&tampered, Some(&fp), Some(0)).is_err());
    }
}
