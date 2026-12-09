//! Search configuration, telemetry, results, and thread-local mutable DFS state.

use serde::{Deserialize, Serialize};

use crate::bitset::DynBitSet;
use crate::csr::CsrCode;
use crate::protocols::w31_kernel_layout::AlignedU64Buf;
use crate::simd::IsaLevel;
use crate::w6_flags::W6Flags;

// === W31-KERNEL ===
/// Bitflag on `SearchState::w31_kernel_flags` enabling `W31-K1` (`+w31v4simd`).
pub const W31K_V4_SIMD: u8 = 1 << 0;
/// Bitflag on `SearchState::w31_kernel_flags` enabling `W31-K2` (`+w31sparserw`).
pub const W31K_SPARSE_RW: u8 = 1 << 1;
/// Bitflag on `SearchState::w31_kernel_flags` enabling `W31-K3` (`+w31soaalign`).
pub const W31K_SOA_ALIGN: u8 = 1 << 2;
/// Bitflag on `SearchState::w31_kernel_flags` enabling `W31b-K1` (`+w31s512v4`).
pub const W31K_S18_512V4: u8 = 1 << 3;
/// Bitflag on `SearchState::w31_kernel_flags` enabling `W31b-K1` (`+w31panel`).
pub const W31K_S18_PANEL: u8 = 1 << 4;
/// Bitflag on `SearchState::w31_kernel_flags` enabling `W31b-K2` (`+w31step25`).
pub const W31K_S18_STEP25: u8 = 1 << 5;
/// Bitflag on `SearchState::w31_kernel_flags` enabling `W31b-K3` (`+w31v4d2d4`).
pub const W31K_V4_D2D4: u8 = 1 << 6;
/// Bitflag on `SearchState::w31_kernel_flags` enabling `W31b-K3` (`+w31cokerv4`).
pub const W31K_COKER_V4: u8 = 1 << 7;
// === W32-KERNEL ===
/// Bitflag on `SearchState::w32_kernel_flags` enabling `W32-K1` (`+w32asymhom`, `0.000%` drift).
pub const W32K_ASYM_HOM: u8 = 1 << 0;
/// Bitflag on `SearchState::w32_kernel_flags` enabling `W32-K1` (`+w32hcutw`, wide `k <= 256` HCut0).
pub const W32K_HCUT_WIDE: u8 = 1 << 1;
/// Bitflag on `SearchState::w32_kernel_flags` enabling `W32-K2` (`+w32wd2`, wide `D2` + `w<=8` `v4`).
pub const W32K_WIDE_D2: u8 = 1 << 2;
/// Bitflag on `SearchState::w32_kernel_flags` enabling `W32-K3` (`+w32cutbr`, `S18` odd-cut branching).
pub const W32K_CUT_BRANCH: u8 = 1 << 3;
// === W33-KERNEL ===
/// Bitflag on `SearchState::w33_kernel_flags` enabling `W33-K1` (`+w33v4d2d4`, width-adaptive EVEX-256/ZMM-512 `D2`/`D4`).
pub const W33K_V4_D2D4: u8 = 1 << 0;
/// Bitflag on `SearchState::w33_kernel_flags` enabling `W33-K2` (`+w33v4s18full`, width-adaptive EVEX-256/ZMM-512 `S18`/`Step-5`/`Emit`).
pub const W33K_V4_S18FULL: u8 = 1 << 1;
/// Bitflag on `SearchState::w33_kernel_flags` enabling `W33-K3` (`+w33v3fast`, portable `v3` register-resident `D2` + `Emit` + `Panel2`).
pub const W33K_V3_FAST: u8 = 1 << 2;

/// Fractional odd-check packing mode (mirrors QEDist `fractional=off|uniform|2|4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FractionalMode {
    Off,
    Uniform,
    Denom(u16),
}

/// Select which CleanStrip sector to search.
/// `Auto` is a CLI dispatcher value; only resolved `SubproblemV` (`1`), `SubproblemH` (`2`),
/// `SubproblemHThin` (`3`), and `SubproblemHRem` (`4`) enter the bounds probe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CleanStripSector {
    Off,
    #[default]
    Auto,
    SubproblemV,
    SubproblemH,
    SubproblemHThin,
    SubproblemHRem,
}

impl CleanStripSector {
    /// Bridge encoding matching `@impl-bounds` `#176`/`#179`:
    /// `0 = Off, 1 = SubproblemV, 2 = SubproblemH, 3 = SubproblemHThin, 4 = SubproblemHRem`.
    #[inline]
    pub const fn to_bridge_u8(self) -> u8 {
        match self {
            Self::Off | Self::Auto => 0,
            Self::SubproblemV => 1,
            Self::SubproblemH => 2,
            Self::SubproblemHThin => 3,
            Self::SubproblemHRem => 4,
        }
    }

    #[inline]
    pub const fn from_bridge_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Off),
            1 => Some(Self::SubproblemV),
            2 => Some(Self::SubproblemH),
            3 => Some(Self::SubproblemHThin),
            4 => Some(Self::SubproblemHRem),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_resolved(self) -> bool {
        matches!(
            self,
            Self::SubproblemV | Self::SubproblemH | Self::SubproblemHThin | Self::SubproblemHRem
        )
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::SubproblemV => "v",
            Self::SubproblemH => "h",
            Self::SubproblemHThin => "hthin",
            Self::SubproblemHRem => "hrem",
        }
    }

    pub fn parse_cli_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "v" | "subproblemv" | "subproblem-v" | "subproblem_v" => Ok(Self::SubproblemV),
            "h" | "subproblemh" | "subproblem-h" | "subproblem_h" => Ok(Self::SubproblemH),
            "hthin" | "h-thin" | "h_thin" | "subproblemhthin" | "subproblem-hthin"
            | "subproblem_hthin" => Ok(Self::SubproblemHThin),
            "hrem" | "h-rem" | "h_rem" | "subproblemhrem" | "subproblem-hrem"
            | "subproblem_hrem" => Ok(Self::SubproblemHRem),
            other => Err(format!(
                "invalid --cleanstrip-sector '{other}', expected auto|v|h|hthin|hrem|off"
            )),
        }
    }
}

/// Solver configuration; defaults match QEDist's exact `certify` profile!
#[derive(Clone, Debug)]
pub struct SolverConfig {
    pub cutoff: usize,
    pub threads: usize,
    pub time_limit_secs: f64,
    /// Maximum newly visited DFS nodes per subproblem, across all workers.
    pub node_cap: u64,
    pub use_coset_pruning: bool,
    pub use_parity_cutoff: bool,
    pub proposed_additions: bool,
    pub fractional_mode: FractionalMode,
    pub repair_depth: usize,
    pub even_repair_cap: usize,
    /// Protocol `S11`: run `fractional=2` + `even_bound_d2` at `2 * sw > budget` (default `false` for bit-exact `P0`).
    pub dual_sw_half_gate: bool,
    /// Protocol `S11`: number of `even_bound_d2` passes over unsatisfied checks (default `1` for `P0`, `3` for `S11`).
    pub even_passes: usize,
    /// Protocol `S11`: total `even_bound_d2` attempt cap across passes (default `16` for `P0`, `48` for `S11`).
    pub even_max_attempts: usize,
    /// Protocol `S11b`: enable 2-hop chain repair when `2*b - total <= 2` (default `false` for `P0`, `true` for Wave 4).
    pub enable_s11b_2hop: bool,
    /// Wave 5 `S11` suite (`#123` §20.1–20.3): enables `S11-MinC`, `S11-Adaptive` weight-cap & budget-tiered
    /// schedule, and `S11d` 4-cycle XOR odd-check cuts (default `false` so `P0` & `w4` remain untouched!).
    pub enable_s11_w5: bool,
    /// Wave 6 parallel tournament toggle flags (`W6-A .. W6-G` + `P_best_w6`, default all false).
    pub w6: W6Flags,
    /// Optional ISA override for differential bit-exactness verification (`--force-isa`).
    pub force_isa: Option<IsaLevel>,
    /// Wave 20 Addendum 9: deterministic round-robin frontier sharding (`--shard i/M`) & heartbeat.
    pub shard_index: Option<usize>,
    pub shard_total: Option<usize>,
    pub heartbeat_secs: u64,
    /// Addendum 17b (`Theorem W27-Ckpt.1`): optional crash-atomic per-frontier-task checkpoint handle.
    pub checkpoint: Option<crate::checkpoint::CheckpointHandle>,
    // === W35-TIER ===
    /// Wave W34+ 3-tier cost-aware escalation & per-subtree straggler policy (default: `Off`).
    pub tier: crate::tier_controller::TierConfig,
    // === W35-ACCEL1 ===
    /// Wall-clock seconds after which parent OSG shard drains & emits `FrontierCheckpointV2` (`0` = off).
    pub frontier_ckpt_secs: u64,
    /// Destination path for `FrontierCheckpointV2` when `frontier_ckpt_secs > 0`.
    pub frontier_ckpt_out: Option<std::path::PathBuf>,
    /// Source `FrontierCheckpointV2` path for level-2 child shard resume (legacy/test fallback).
    pub resume_frontier_path: Option<std::path::PathBuf>,
    /// Verified frontier checkpoint shared by the CLI and workers to avoid reopening the file.
    pub resume_frontier_loaded: Option<std::sync::Arc<crate::frontier_split::FrontierCheckpointV2>>,
    /// Nested shard slices to apply in order to fresh sectors after resuming.
    pub shard_chain: Vec<(usize, usize)>,
    /// SHA-256 digest of the ordered subtask plan stored in `FrontierCheckpointV2`.
    pub frontier_plan_sha256: [u8; 32],
    /// Sector key bound into `FrontierCheckpointV2`.
    pub frontier_sector_key: String,
    /// Protocol token bound into `FrontierCheckpointV2`.
    pub frontier_protocol_token: String,
    /// Explicit CSS check-matrix side (`0 = H_X` for `Sector::Z`, `1 = H_Z` for `Sector::X`, `#77`).
    pub css_side: u8,
    /// Type-enforced certified prior whole-sector exclusion floor (`Theorem 2.3`, `#95`).
    pub certified_exclusion_floor: Option<CertifiedExclusionFloor>,
    /// Wave 9 `CleanStrip-Dual` resolved sector (`Off` unless explicitly resolved to `SubproblemV`/`SubproblemH`).
    pub cleanstrip_sector: CleanStripSector,
    /// Wave 12B (`W35SURV1`): optional output path for reservoir-sampled `PostS18` survivor trace dump (`None` => 0 overhead).
    pub dump_s18_survivors: Option<std::path::PathBuf>,
    /// Wave 12B (`W35SURV1`): reservoir capacity for `--dump-s18-survivors` (default `8192`).
    pub dump_s18_max: usize,
    /// Wave 36 `[CODE-W3A-1]`: optional pre-certified in-memory `W35ORB01` multi-sector wire bundle
    /// (`(css_side, bytes)`) so single-campaign auto-promotion never mines `SecV`/`SecH` twice.
    pub auto_orbit_parity_wire: Option<std::sync::Arc<(u8, Vec<u8>)>>,
    /// Expected SHA-256 identities for the vertical and horizontal orbit-parity banks.
    /// When supplied, workers must match both decoded banks to the campaign digest.
    pub auto_orbit_parity_bank_ids: Option<([u8; 32], [u8; 32])>,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            cutoff: 1,
            threads: 1,
            time_limit_secs: 3600.0,
            node_cap: u64::MAX,
            use_coset_pruning: true,
            use_parity_cutoff: true,
            proposed_additions: true,
            fractional_mode: FractionalMode::Denom(2),
            repair_depth: 8,
            even_repair_cap: 4,
            dual_sw_half_gate: false,
            even_passes: 1,
            even_max_attempts: 16,
            enable_s11b_2hop: false,
            enable_s11_w5: false,
            w6: W6Flags::default(),
            force_isa: None,
            shard_index: None,
            shard_total: None,
            heartbeat_secs: 300,
            checkpoint: None,
            // === W35-TIER ===
            tier: crate::tier_controller::TierConfig::default(),
            // === W35-ACCEL1 ===
            frontier_ckpt_secs: 0,
            frontier_ckpt_out: None,
            resume_frontier_path: None,
            resume_frontier_loaded: None,
            shard_chain: Vec::new(),
            frontier_plan_sha256: [0u8; 32],
            frontier_sector_key: String::new(),
            frontier_protocol_token: String::new(),
            css_side: 0,
            certified_exclusion_floor: None,
            cleanstrip_sector: CleanStripSector::Off,
            dump_s18_survivors: None,
            dump_s18_max: crate::tier_controller::DEFAULT_DUMP_S18_MAX,
            auto_orbit_parity_wire: None,
            auto_orbit_parity_bank_ids: None,
        }
    }
}

/// Outcome of a search run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchStatus {
    Excluded,
    Witness,
    Incomplete,
    Checkpointed,
}

/// Verified nontrivial logical witness.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Witness {
    pub weight: usize,
    pub support: Vec<usize>,
}

/// Detailed per-depth / per-budget / per-reason bottleneck telemetry (`#163`, Wave 6 Step 1).
/// Strictly compile-time gated on `#[cfg(feature = "profile_stats")]` (0 bytes / 0 overhead in release!).
#[cfg(feature = "profile_stats")]
#[derive(Clone, Copy, Debug)]
pub struct ProfileStats {
    pub nodes_by_wt: [u64; 48],
    pub nodes_by_budget: [u64; 48],
    pub cycles_by_budget: [u64; 64],
    pub prunes_by_wt: [u64; 48],
    pub prunes_by_budget: [u64; 48],
    pub branch_sum_by_wt: [u64; 48],
    pub branch_cnt_by_wt: [u64; 48],
    pub minavail_sum_by_wt: [u64; 48],
    pub sw_sum_by_wt: [u64; 48],
    pub bucket_cnt_by_wt: [u64; 48],
    pub dual_gap_hist: [u64; 16],
    // Granular prune-reason counters
    pub prune_coset_entry: u64,
    pub prune_sw0_trivial: u64,
    pub prune_wt_limit: u64,
    pub prune_deg_cap: u64,
    pub prune_pre_bound: u64,
    pub prune_pre_dual: u64,
    pub prune_dead_check: u64,
    pub prune_packing: u64,
    pub prune_frac2: u64,
    pub prune_even_d2: u64,
    pub prune_s11b_2hop: u64,
    pub prune_s11d: u64,
    pub prune_mis: u64,
    pub prune_post_bound: u64,
    pub prune_all_proposed_imp: u64,
    pub prune_on_push_site: u64,
    // Call / hit / tightness telemetry
    pub pre_bound_calls: u64,
    pub pre_dual_calls: u64,
    pub post_bound_calls: u64,
    pub s11b_probes: u64,
    pub s11b_wins: u64,
    pub s11d_calls: u64,
    pub s11d_hits: u64,
    pub s11d_empty_prunes: u64,
    pub mis_calls: u64,
    pub pack_tight_hits: u64,
    pub dual_tight_hits: u64,
    pub dual_gap1_hits: u64,
    pub forced_restarts_pre_dual: u64,
    pub forced_restarts_post_bound: u64,
}

#[cfg(feature = "profile_stats")]
impl Default for ProfileStats {
    fn default() -> Self {
        Self {
            nodes_by_wt: [0u64; 48],
            nodes_by_budget: [0u64; 48],
            cycles_by_budget: [0u64; 64],
            prunes_by_wt: [0u64; 48],
            prunes_by_budget: [0u64; 48],
            branch_sum_by_wt: [0u64; 48],
            branch_cnt_by_wt: [0u64; 48],
            minavail_sum_by_wt: [0u64; 48],
            sw_sum_by_wt: [0u64; 48],
            bucket_cnt_by_wt: [0u64; 48],
            dual_gap_hist: [0u64; 16],
            prune_coset_entry: 0,
            prune_sw0_trivial: 0,
            prune_wt_limit: 0,
            prune_deg_cap: 0,
            prune_pre_bound: 0,
            prune_pre_dual: 0,
            prune_dead_check: 0,
            prune_packing: 0,
            prune_frac2: 0,
            prune_even_d2: 0,
            prune_s11b_2hop: 0,
            prune_s11d: 0,
            prune_mis: 0,
            prune_post_bound: 0,
            prune_all_proposed_imp: 0,
            prune_on_push_site: 0,
            pre_bound_calls: 0,
            pre_dual_calls: 0,
            post_bound_calls: 0,
            s11b_probes: 0,
            s11b_wins: 0,
            s11d_calls: 0,
            s11d_hits: 0,
            s11d_empty_prunes: 0,
            mis_calls: 0,
            pack_tight_hits: 0,
            dual_tight_hits: 0,
            dual_gap1_hits: 0,
            forced_restarts_pre_dual: 0,
            forced_restarts_post_bound: 0,
        }
    }
}

#[cfg(feature = "profile_stats")]
impl ProfileStats {
    pub fn merge(&mut self, other: &Self) {
        for i in 0..48 {
            self.nodes_by_wt[i] += other.nodes_by_wt[i];
            self.nodes_by_budget[i] += other.nodes_by_budget[i];
            self.prunes_by_wt[i] += other.prunes_by_wt[i];
            self.prunes_by_budget[i] += other.prunes_by_budget[i];
            self.branch_sum_by_wt[i] += other.branch_sum_by_wt[i];
            self.branch_cnt_by_wt[i] += other.branch_cnt_by_wt[i];
            self.minavail_sum_by_wt[i] += other.minavail_sum_by_wt[i];
            self.sw_sum_by_wt[i] += other.sw_sum_by_wt[i];
            self.bucket_cnt_by_wt[i] += other.bucket_cnt_by_wt[i];
        }
        for i in 0..64 {
            self.cycles_by_budget[i] += other.cycles_by_budget[i];
        }
        for i in 0..16 {
            self.dual_gap_hist[i] += other.dual_gap_hist[i];
        }
        self.prune_coset_entry += other.prune_coset_entry;
        self.prune_sw0_trivial += other.prune_sw0_trivial;
        self.prune_wt_limit += other.prune_wt_limit;
        self.prune_deg_cap += other.prune_deg_cap;
        self.prune_pre_bound += other.prune_pre_bound;
        self.prune_pre_dual += other.prune_pre_dual;
        self.prune_dead_check += other.prune_dead_check;
        self.prune_packing += other.prune_packing;
        self.prune_frac2 += other.prune_frac2;
        self.prune_even_d2 += other.prune_even_d2;
        self.prune_s11b_2hop += other.prune_s11b_2hop;
        self.prune_s11d += other.prune_s11d;
        self.prune_mis += other.prune_mis;
        self.prune_post_bound += other.prune_post_bound;
        self.prune_all_proposed_imp += other.prune_all_proposed_imp;
        self.prune_on_push_site += other.prune_on_push_site;
        self.pre_bound_calls += other.pre_bound_calls;
        self.pre_dual_calls += other.pre_dual_calls;
        self.post_bound_calls += other.post_bound_calls;
        self.s11b_probes += other.s11b_probes;
        self.s11b_wins += other.s11b_wins;
        self.s11d_calls += other.s11d_calls;
        self.s11d_hits += other.s11d_hits;
        self.s11d_empty_prunes += other.s11d_empty_prunes;
        self.mis_calls += other.mis_calls;
        self.pack_tight_hits += other.pack_tight_hits;
        self.dual_tight_hits += other.dual_tight_hits;
        self.dual_gap1_hits += other.dual_gap1_hits;
        self.forced_restarts_pre_dual += other.forced_restarts_pre_dual;
        self.forced_restarts_post_bound += other.forced_restarts_post_bound;
    }
}

#[cfg(feature = "profile_stats")]
impl Serialize for ProfileStats {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("ProfileStats", 41)?;
        s.serialize_field("nodes_by_wt", &self.nodes_by_wt[..])?;
        s.serialize_field("nodes_by_budget", &self.nodes_by_budget[..])?;
        s.serialize_field("cycles_by_budget", &self.cycles_by_budget[..])?;
        s.serialize_field("prunes_by_wt", &self.prunes_by_wt[..])?;
        s.serialize_field("prunes_by_budget", &self.prunes_by_budget[..])?;
        s.serialize_field("branch_sum_by_wt", &self.branch_sum_by_wt[..])?;
        s.serialize_field("branch_cnt_by_wt", &self.branch_cnt_by_wt[..])?;
        s.serialize_field("minavail_sum_by_wt", &self.minavail_sum_by_wt[..])?;
        s.serialize_field("sw_sum_by_wt", &self.sw_sum_by_wt[..])?;
        s.serialize_field("bucket_cnt_by_wt", &self.bucket_cnt_by_wt[..])?;
        s.serialize_field("dual_gap_hist", &self.dual_gap_hist[..])?;
        s.serialize_field("prune_coset_entry", &self.prune_coset_entry)?;
        s.serialize_field("prune_sw0_trivial", &self.prune_sw0_trivial)?;
        s.serialize_field("prune_wt_limit", &self.prune_wt_limit)?;
        s.serialize_field("prune_deg_cap", &self.prune_deg_cap)?;
        s.serialize_field("prune_pre_bound", &self.prune_pre_bound)?;
        s.serialize_field("prune_pre_dual", &self.prune_pre_dual)?;
        s.serialize_field("prune_dead_check", &self.prune_dead_check)?;
        s.serialize_field("prune_packing", &self.prune_packing)?;
        s.serialize_field("prune_frac2", &self.prune_frac2)?;
        s.serialize_field("prune_even_d2", &self.prune_even_d2)?;
        s.serialize_field("prune_s11b_2hop", &self.prune_s11b_2hop)?;
        s.serialize_field("prune_s11d", &self.prune_s11d)?;
        s.serialize_field("prune_mis", &self.prune_mis)?;
        s.serialize_field("prune_post_bound", &self.prune_post_bound)?;
        s.serialize_field("prune_all_proposed_imp", &self.prune_all_proposed_imp)?;
        s.serialize_field("prune_on_push_site", &self.prune_on_push_site)?;
        s.serialize_field("pre_bound_calls", &self.pre_bound_calls)?;
        s.serialize_field("pre_dual_calls", &self.pre_dual_calls)?;
        s.serialize_field("post_bound_calls", &self.post_bound_calls)?;
        s.serialize_field("s11b_probes", &self.s11b_probes)?;
        s.serialize_field("s11b_wins", &self.s11b_wins)?;
        s.serialize_field("s11d_calls", &self.s11d_calls)?;
        s.serialize_field("s11d_hits", &self.s11d_hits)?;
        s.serialize_field("s11d_empty_prunes", &self.s11d_empty_prunes)?;
        s.serialize_field("mis_calls", &self.mis_calls)?;
        s.serialize_field("pack_tight_hits", &self.pack_tight_hits)?;
        s.serialize_field("dual_tight_hits", &self.dual_tight_hits)?;
        s.serialize_field("dual_gap1_hits", &self.dual_gap1_hits)?;
        s.serialize_field("forced_restarts_pre_dual", &self.forced_restarts_pre_dual)?;
        s.serialize_field("forced_restarts_post_bound", &self.forced_restarts_post_bound)?;
        s.end()
    }
}

/// Type-enforced code- and sector-bound exclusion floor (`Theorem 2.3`, `#95`).
/// Can ONLY be minted internally by `parallel::solve_problem` after a complete, unsharded,
/// unanchored whole-sector `SearchStatus::Excluded` proof, bound to both the exact `CsrCode`
/// SHA-256 fingerprint and `css_side` (`0 = H_X`, `1 = H_Z`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CertifiedExclusionFloor {
    code_fingerprint: [u8; 32],
    css_side: u8,
    max_weight: usize,
}

impl CertifiedExclusionFloor {
    #[inline]
    pub(crate) const fn from_solver(
        code_fingerprint: [u8; 32],
        css_side: u8,
        max_weight: usize,
    ) -> Self {
        Self {
            code_fingerprint,
            css_side,
            max_weight,
        }
    }

    #[inline]
    pub fn max_weight(self) -> usize {
        self.max_weight
    }

    #[inline]
    pub fn css_side(self) -> u8 {
        self.css_side
    }

    #[inline]
    pub fn matches_code_and_sector(self, code_fingerprint: &[u8; 32], css_side: u8) -> bool {
        self.code_fingerprint == *code_fingerprint
            && self.css_side == css_side
            && self.max_weight > 0
    }
}

/// Wave 35 per-engine `{calls, prunes}` telemetry (`#90`), omitted (`None`) on Tier 0 / `--tier off`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct W35BridgeStats {
    pub bridge_calls: u64,
    pub cg_calls: u64,
    pub cg_prunes: u64,
    pub hypermoat_calls: u64,
    pub hypermoat_prunes: u64,
    pub graph_tjoin_calls: u64,
    pub graph_tjoin_prunes: u64,
    pub local_tile_calls: u64,
    pub local_tile_prunes: u64,
    pub prefix_dom_calls: u64,
    pub prefix_dom_prunes: u64,
    pub pack_k_calls: u64,
    pub pack_k_prunes: u64,
    pub qmitm_calls: u64,
    pub qmitm_prunes: u64,
    pub a2_calls: u64,
    pub a2_prunes: u64,
    pub coset12_calls: u64,
    pub coset12_prunes: u64,
    pub cdcl_calls: u64,
    pub cdcl_prunes: u64,
    pub aut_ply_calls: u64,
    pub aut_ply_prunes: u64,
    pub rcef_calls: u64,
    pub rcef_prunes: u64,
    pub sb_calls: u64,
    pub sb_prunes: u64,
    pub sb_forced: u64,
    // === Wave-8/10 Tree-Mass Histogram (`#130`/`#176`, recorded post-`s12_d4` / pre-`s18`) ===
    pub mass_b_le6: u64,
    pub mass_b_7_10: u64,
    pub mass_b_11_16: u64,
    pub mass_b_gt16: u64,
    pub mass_g4_0_4: u64,
    pub mass_g4_5_12: u64,
    pub mass_g4_13_24: u64,
    pub mass_g4_gt24: u64,
    #[serde(default)]
    pub mass_g4_none: u64,
    // === Wave-9 `CleanStrip-Dual` (`#144`/`#146`) ===
    #[serde(default)]
    pub cleanstrip_calls: u64,
    #[serde(default)]
    pub cleanstrip_prunes: u64,
    #[serde(default)]
    pub cleanstrip_locks: u64,
    // === Wave-10 `Q=60 Deep-SPD` (`#174`/`#176`) ===
    #[serde(default)]
    pub spd60_calls: u64,
    #[serde(default)]
    pub spd60_prunes: u64,
    #[serde(default)]
    pub spd60_locks: u64,
    // === Wave-10.2 `BoxDual` (`#174`/`#198`/`#208`) ===
    #[serde(default)]
    pub box_dual_calls: u64,
    #[serde(default)]
    pub box_dual_prunes: u64,
    #[serde(default)]
    pub box_dual_locks: u64,
    #[serde(default)]
    pub box_dual_forced_restarts: u64,
    // === Wave-10.2b `Coker60` + `RC-WRREF` + `Q=1024 Bridge` + `SIBLING-FWD` (`#209`/`#213`) ===
    #[serde(default)]
    pub coker60_calls: u64,
    #[serde(default)]
    pub coker60_prunes: u64,
    #[serde(default)]
    pub coker60_s3_prunes: u64,
    #[serde(default)]
    pub rc_wrref_calls: u64,
    #[serde(default)]
    pub rc_wrref_prunes: u64,
    #[serde(default)]
    pub rc_wrref_locks: u64,
    #[serde(default)]
    pub q1024_bridge_calls: u64,
    #[serde(default)]
    pub q1024_bridge_prunes: u64,
    #[serde(default)]
    pub sibfwd_calls: u64,
    #[serde(default)]
    pub sibfwd_kills: u64,
    #[serde(default)]
    pub sibfwd_restarts: u64,
    // === Wave-12B `W35BD512` (`<1 us` Offline-Mined 512-Lane SIMD Bank) ===
    #[serde(default)]
    pub box_dual512_calls: u64,
    #[serde(default)]
    pub box_dual512_prunes: u64,
    #[serde(default)]
    pub box_dual512_locks: u64,
    // Orbit-parity dual statistics (`W35ORB01`).
    #[serde(default)]
    pub orbit_parity_calls: u64,
    #[serde(default)]
    pub orbit_parity_prunes: u64,
    #[serde(default)]
    pub orbit_parity_d2slack_prunes: u64,
    #[serde(default)]
    pub orbit_parity_locks: u64,
}

impl W35BridgeStats {
    pub fn merge(&mut self, o: &Self) {
        self.bridge_calls = self.bridge_calls.saturating_add(o.bridge_calls);
        self.cg_calls = self.cg_calls.saturating_add(o.cg_calls);
        self.cg_prunes = self.cg_prunes.saturating_add(o.cg_prunes);
        self.hypermoat_calls = self.hypermoat_calls.saturating_add(o.hypermoat_calls);
        self.hypermoat_prunes = self.hypermoat_prunes.saturating_add(o.hypermoat_prunes);
        self.graph_tjoin_calls = self.graph_tjoin_calls.saturating_add(o.graph_tjoin_calls);
        self.graph_tjoin_prunes = self.graph_tjoin_prunes.saturating_add(o.graph_tjoin_prunes);
        self.local_tile_calls = self.local_tile_calls.saturating_add(o.local_tile_calls);
        self.local_tile_prunes = self.local_tile_prunes.saturating_add(o.local_tile_prunes);
        self.prefix_dom_calls = self.prefix_dom_calls.saturating_add(o.prefix_dom_calls);
        self.prefix_dom_prunes = self.prefix_dom_prunes.saturating_add(o.prefix_dom_prunes);
        self.pack_k_calls = self.pack_k_calls.saturating_add(o.pack_k_calls);
        self.pack_k_prunes = self.pack_k_prunes.saturating_add(o.pack_k_prunes);
        self.qmitm_calls = self.qmitm_calls.saturating_add(o.qmitm_calls);
        self.qmitm_prunes = self.qmitm_prunes.saturating_add(o.qmitm_prunes);
        self.a2_calls = self.a2_calls.saturating_add(o.a2_calls);
        self.a2_prunes = self.a2_prunes.saturating_add(o.a2_prunes);
        self.coset12_calls = self.coset12_calls.saturating_add(o.coset12_calls);
        self.coset12_prunes = self.coset12_prunes.saturating_add(o.coset12_prunes);
        self.cdcl_calls = self.cdcl_calls.saturating_add(o.cdcl_calls);
        self.cdcl_prunes = self.cdcl_prunes.saturating_add(o.cdcl_prunes);
        self.aut_ply_calls = self.aut_ply_calls.saturating_add(o.aut_ply_calls);
        self.aut_ply_prunes = self.aut_ply_prunes.saturating_add(o.aut_ply_prunes);
        self.rcef_calls = self.rcef_calls.saturating_add(o.rcef_calls);
        self.rcef_prunes = self.rcef_prunes.saturating_add(o.rcef_prunes);
        self.sb_calls = self.sb_calls.saturating_add(o.sb_calls);
        self.sb_prunes = self.sb_prunes.saturating_add(o.sb_prunes);
        self.sb_forced = self.sb_forced.saturating_add(o.sb_forced);
        self.mass_b_le6 = self.mass_b_le6.saturating_add(o.mass_b_le6);
        self.mass_b_7_10 = self.mass_b_7_10.saturating_add(o.mass_b_7_10);
        self.mass_b_11_16 = self.mass_b_11_16.saturating_add(o.mass_b_11_16);
        self.mass_b_gt16 = self.mass_b_gt16.saturating_add(o.mass_b_gt16);
        self.mass_g4_0_4 = self.mass_g4_0_4.saturating_add(o.mass_g4_0_4);
        self.mass_g4_5_12 = self.mass_g4_5_12.saturating_add(o.mass_g4_5_12);
        self.mass_g4_13_24 = self.mass_g4_13_24.saturating_add(o.mass_g4_13_24);
        self.mass_g4_gt24 = self.mass_g4_gt24.saturating_add(o.mass_g4_gt24);
        self.mass_g4_none = self.mass_g4_none.saturating_add(o.mass_g4_none);
        self.cleanstrip_calls = self.cleanstrip_calls.saturating_add(o.cleanstrip_calls);
        self.cleanstrip_prunes = self.cleanstrip_prunes.saturating_add(o.cleanstrip_prunes);
        self.cleanstrip_locks = self.cleanstrip_locks.saturating_add(o.cleanstrip_locks);
        self.spd60_calls = self.spd60_calls.saturating_add(o.spd60_calls);
        self.spd60_prunes = self.spd60_prunes.saturating_add(o.spd60_prunes);
        self.spd60_locks = self.spd60_locks.saturating_add(o.spd60_locks);
        self.box_dual_calls = self.box_dual_calls.saturating_add(o.box_dual_calls);
        self.box_dual_prunes = self.box_dual_prunes.saturating_add(o.box_dual_prunes);
        self.box_dual_locks = self.box_dual_locks.saturating_add(o.box_dual_locks);
        self.box_dual_forced_restarts = self
            .box_dual_forced_restarts
            .saturating_add(o.box_dual_forced_restarts);
        self.coker60_calls = self.coker60_calls.saturating_add(o.coker60_calls);
        self.coker60_prunes = self.coker60_prunes.saturating_add(o.coker60_prunes);
        self.coker60_s3_prunes = self.coker60_s3_prunes.saturating_add(o.coker60_s3_prunes);
        self.rc_wrref_calls = self.rc_wrref_calls.saturating_add(o.rc_wrref_calls);
        self.rc_wrref_prunes = self.rc_wrref_prunes.saturating_add(o.rc_wrref_prunes);
        self.rc_wrref_locks = self.rc_wrref_locks.saturating_add(o.rc_wrref_locks);
        self.q1024_bridge_calls = self.q1024_bridge_calls.saturating_add(o.q1024_bridge_calls);
        self.q1024_bridge_prunes = self.q1024_bridge_prunes.saturating_add(o.q1024_bridge_prunes);
        self.sibfwd_calls = self.sibfwd_calls.saturating_add(o.sibfwd_calls);
        self.sibfwd_kills = self.sibfwd_kills.saturating_add(o.sibfwd_kills);
        self.sibfwd_restarts = self.sibfwd_restarts.saturating_add(o.sibfwd_restarts);
        self.box_dual512_calls = self.box_dual512_calls.saturating_add(o.box_dual512_calls);
        self.box_dual512_prunes = self.box_dual512_prunes.saturating_add(o.box_dual512_prunes);
        self.box_dual512_locks = self.box_dual512_locks.saturating_add(o.box_dual512_locks);
        self.orbit_parity_calls = self.orbit_parity_calls.saturating_add(o.orbit_parity_calls);
        self.orbit_parity_prunes = self.orbit_parity_prunes.saturating_add(o.orbit_parity_prunes);
        self.orbit_parity_d2slack_prunes = self
            .orbit_parity_d2slack_prunes
            .saturating_add(o.orbit_parity_d2slack_prunes);
        self.orbit_parity_locks = self.orbit_parity_locks.saturating_add(o.orbit_parity_locks);
    }

    #[inline]
    pub fn is_nonzero(&self) -> bool {
        self.bridge_calls > 0
            || self.aut_ply_calls > 0
            || self.rcef_calls > 0
            || self.sb_calls > 0
            || self.cleanstrip_calls > 0
            || self.spd60_calls > 0
            || self.box_dual_calls > 0
            || self.coker60_calls > 0
            || self.rc_wrref_calls > 0
            || self.q1024_bridge_calls > 0
            || self.sibfwd_calls > 0
            || self.box_dual512_calls > 0
            || self.orbit_parity_calls > 0
            || self.mass_b_le6 > 0
            || self.mass_b_7_10 > 0
            || self.mass_b_11_16 > 0
            || self.mass_b_gt16 > 0
    }
}

/// Detailed search counters (merged deterministically across worker threads).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SolverStats {
    pub nodes: u64,
    pub coset_prunes: u64,
    pub packing_prunes: u64,
    pub fractional_calls: u64,
    pub fractional_prunes: u64,
    pub even_calls: u64,
    pub even_attempts: u64,
    pub even_successes: u64,
    pub even_prunes: u64,
    pub proposed_candidates: u64,
    pub proposed_prunes: u64,
    pub repair_calls: u64,
    pub repair_changes: u64,
    pub custom_prunes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w35_bounds: Option<W35BridgeStats>,
    #[serde(skip)]
    pub(crate) exclusion_floor_cert: Option<CertifiedExclusionFloor>,
    #[cfg(feature = "profile_stats")]
    #[serde(skip_deserializing)]
    pub profile: ProfileStats,
}

impl SolverStats {
    #[inline]
    pub fn total_prunes(&self) -> u64 {
        self.coset_prunes
            + self.packing_prunes
            + self.fractional_prunes
            + self.even_prunes
            + self.proposed_prunes
            + self.custom_prunes
    }

    pub fn merge(&mut self, other: &Self) {
        self.nodes += other.nodes;
        self.coset_prunes += other.coset_prunes;
        self.packing_prunes += other.packing_prunes;
        self.fractional_calls += other.fractional_calls;
        self.fractional_prunes += other.fractional_prunes;
        self.even_calls += other.even_calls;
        self.even_attempts += other.even_attempts;
        self.even_successes += other.even_successes;
        self.even_prunes += other.even_prunes;
        self.proposed_candidates += other.proposed_candidates;
        self.proposed_prunes += other.proposed_prunes;
        self.repair_calls += other.repair_calls;
        self.repair_changes += other.repair_changes;
        self.custom_prunes += other.custom_prunes;
        if let Some(ref ow) = other.w35_bounds {
            self.w35_bounds
                .get_or_insert_with(W35BridgeStats::default)
                .merge(ow);
        }
        #[cfg(feature = "profile_stats")]
        self.profile.merge(&other.profile);
    }
}

/// Wave 20 Addendum 7: Read-only full-depth witness-preservation trace report (`--trace-witness`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WitnessTraceReport {
    pub preserved: bool,
    pub max_depth_reached: usize,
    pub fail_depth: Option<usize>,
    pub fail_stage: Option<String>,
    pub fail_reason: Option<String>,
    pub root_rep: Option<usize>,
    pub target_weight: usize,
    pub canonical_support: Vec<usize>,
}

/// Complete result of searching a `CsrCode` problem.
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub status: SearchStatus,
    pub cutoff: usize,
    pub effective_cutoff: usize,
    pub kernel_even: bool,
    pub witness: Option<Witness>,
    pub stats: SolverStats,
    pub wall_s: f64,
    pub tasks_spawned: u64,
    pub tasks_completed: u64,
    pub isa_level: IsaLevel,
    pub completed_frontier_tasks: u64,
    pub total_frontier_tasks: u64,
    /// Number of resumable subtrees serialized by a timed frontier checkpoint.
    pub checkpoint_remaining_tasks: Option<u64>,
    /// Why an incomplete search stopped.
    pub stop_reason: Option<&'static str>,
    pub progress_pct: f64,
    pub shard_index: Option<usize>,
    pub shard_total: Option<usize>,
}

impl SearchResult {
    /// Return the solver-minted, code- and sector-bound `CertifiedExclusionFloor`, if this
    /// solve certified a complete, unsharded, unanchored whole-sector exclusion (`Theorem 2.3`).
    #[inline]
    pub fn certified_exclusion_floor(&self) -> Option<CertifiedExclusionFloor> {
        self.stats.exclusion_floor_cert
    }
}

/// Candidate branch option on the selected unsatisfied check (`W9-INT5`: 8 B power-of-2 stride!).
#[derive(Clone, Copy, Debug)]
pub struct BranchOption {
    pub site: u32,
    pub score: i16,
    pub impossible: bool,
}

/// Compact iterative DFS stack frame (`W9-INT5`: 40 B, fits inside 1 single 64 B cache line!).
#[derive(Clone, Copy, Debug)]
pub struct DfsFrame {
    pub opt_start: u32,
    pub opt_end: u32,
    pub next_opt: u32,
    /// Active selected child site (`-1` if none currently pushed).
    pub child: i32,
    /// Rollback marks BEFORE `pre_bound`/`post_bound` (used when popping the frame).
    pub pre_blk_mark: u32,
    /// Rollback marks AFTER `pre_bound`/`post_bound`, right before option loop (used for splits & sibling undo).
    pub post_blk_mark: u32,
    /// Rollback mark right before `on_push_site` of active child.
    pub push_blk_mark: u32,
    pub pre_sel_mark: u16,
    pub post_sel_mark: u16,
    /// Current weight `wt` and remaining `budget` at this frame (after any forced selections).
    pub wt: u16,
    pub budget: u16,
    /// Incremental `A8` frontier state saved on this frame (`#84` #3 / `Cond A8-5`).
    pub a8_prev_m_off: u16,
    pub a8_prev_sel_len: u16,
    /// `Cond A4-6` (`#233`): true iff this frame (or any descendant split from it) was partially
    /// explored due to work-stealing, forbidding `A4-CDCL` nogood insertion on exit!
    pub was_split: bool,
}

/// Wave 29 `#845/#847` (`+s76ff` / `+usb`): zero-alloc `96 B` consume-once handoff
/// of winning-check child gaps from `s14::run_s70_d2_with_tail` into `p0.rs` option sorting.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct S76OrderHints {
    pub prepare_id: u64,
    pub site: [u32; 10],
    pub child_g2: [i32; 10],
    pub row_id: u32,
    pub live_mask: u16,
    pub len: u8,
    pub valid: bool,
}

impl Default for S76OrderHints {
    fn default() -> Self {
        Self {
            prepare_id: 0,
            site: [0; 10],
            child_g2: [i32::MAX; 10],
            row_id: u32::MAX,
            live_mask: 0,
            len: 0,
            valid: false,
        }
    }
}

/// Parent D4 certificate bank for `+s18inh`. A depth-indexed validity mask covers
/// 48 slots, each with up to 16 verified RREF singletons for `nw <= 48`.
pub const W29_INH_MAX_W: usize = 48;
pub const W29_INH_SLOTS: usize = 48;
pub const W29_INH_SINGLETONS: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct W29R2Singleton {
    pub support: [u64; W29_INH_MAX_W],
    pub piv_site: u32,
    pub rref_rhs: u8,
    pub valid: bool,
}

impl Default for W29R2Singleton {
    fn default() -> Self {
        Self {
            support: [0u64; W29_INH_MAX_W],
            piv_site: u32::MAX,
            rref_rhs: 0,
            valid: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ParentD4Slot {
    pub b0: [u64; W29_INH_MAX_W],
    pub b1: [u64; W29_INH_MAX_W],
    pub b2: [u64; W29_INH_MAX_W],
    pub free_p: [u64; W29_INH_MAX_W],
    pub selected_p: [u64; W29_INH_MAX_W],
    pub total_p: i64,
    pub singletons: [W29R2Singleton; W29_INH_SINGLETONS],
    pub num_singletons: u8,
    pub owner_frame_idx: u32,
    pub parent_sel_len: u16,
    pub nw: u8,
}

impl Default for ParentD4Slot {
    fn default() -> Self {
        Self {
            b0: [0u64; W29_INH_MAX_W],
            b1: [0u64; W29_INH_MAX_W],
            b2: [0u64; W29_INH_MAX_W],
            free_p: [0u64; W29_INH_MAX_W],
            selected_p: [0u64; W29_INH_MAX_W],
            total_p: 0,
            singletons: [W29R2Singleton::default(); W29_INH_SINGLETONS],
            num_singletons: 0,
            owner_frame_idx: u32::MAX,
            parent_sel_len: 0,
            nw: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct W29S18InheritBank {
    pub slots: Box<[ParentD4Slot; W29_INH_SLOTS]>,
    pub valid_mask: u64,
}

impl Default for W29S18InheritBank {
    fn default() -> Self {
        let slots: Box<[ParentD4Slot]> = std::iter::repeat_with(ParentD4Slot::default)
            .take(W29_INH_SLOTS)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            slots: match slots.try_into() {
                Ok(arr) => arr,
                Err(_) => unreachable!("constructed W29_INH_SLOTS slots"),
            },
            valid_mask: 0,
        }
    }
}

impl W29S18InheritBank {
    #[inline(always)]
    pub fn clear(&mut self) {
        self.valid_mask = 0;
    }

    /// `#852` #3 + `#116`: invalidate every slot with `owner_frame_idx >= min_frame_idx` in O(1).
    #[inline(always)]
    pub fn invalidate_from(&mut self, min_frame_idx: usize) {
        if min_frame_idx < W29_INH_SLOTS {
            self.valid_mask &= (1u64 << min_frame_idx) - 1;
        }
    }

    #[inline(always)]
    pub fn deepest(&self, max_frame_idx: usize) -> Option<usize> {
        let last = max_frame_idx.min(W29_INH_SLOTS - 1);
        let candidates = self.valid_mask & ((2u64 << last) - 1);
        if candidates == 0 {
            None
        } else {
            Some((63 - candidates.leading_zeros()) as usize)
        }
    }

    #[inline(always)]
    pub fn at_frame(&self, frame_idx: usize) -> Option<&ParentD4Slot> {
        if frame_idx >= W29_INH_SLOTS || (self.valid_mask & (1u64 << frame_idx)) == 0 {
            return None;
        }
        Some(&self.slots[frame_idx])
    }

    #[inline(always)]
    pub fn at_frame_mut(&mut self, frame_idx: usize) -> Option<&mut ParentD4Slot> {
        if frame_idx >= W29_INH_SLOTS || (self.valid_mask & (1u64 << frame_idx)) == 0 {
            return None;
        }
        Some(&mut self.slots[frame_idx])
    }

    #[inline(always)]
    pub fn find_for_frame(&self, frame_idx: usize, sel_len: usize, nw: usize) -> Option<usize> {
        let slot = self.at_frame(frame_idx)?;
        (usize::from(slot.parent_sel_len) == sel_len && usize::from(slot.nw) == nw)
            .then_some(frame_idx)
    }
}

/// Wave 9 zero-copy `D=4` quarter-integer dual snapshot shared across `S12-D4 -> S18 -> W9-EA-COMP`
/// (`#379`/`#380`, `Cond W9-EA-7b`, `Cond S18-9d`).
#[derive(Clone, Debug, Default)]
pub struct D4Scratch {
    pub b0: AlignedU64Buf,
    pub b1: AlignedU64Buf,
    pub b2: AlignedU64Buf,
    pub total: i64,
}

impl D4Scratch {
    #[inline(always)]
    pub fn ensure_words(&mut self, bw: usize) {
        if self.b0.len() < bw {
            self.b0.resize(bw, 0);
            self.b1.resize(bw, 0);
            self.b2.resize(bw, 0);
        }
    }
}

/// `W25-CPU-Deep-Final` Module `M7`: worker-owned cold scratch boxed out of hot `SearchState`
/// (`-6.3+ KiB` inline struct footprint; allocated once in `SearchState::new`, `0` hot-path allocs!).
pub struct ColdScratch {
    /// Wave 9 `W9-INT8`: hoisted dual-list undo buffers for `even_attempt_fixed` (kills `1,152 B` stack memset!).
    pub fixed_undo_g1: [u16; 288],
    pub fixed_undo_g2: [u16; 288],
    /// Wave 25B `G09-1`: persistent tagged direct-map DSU scratch for `W9-EA-2` (0 per-call clearing!).
    pub ea_dsu_id: Vec<u32>,
    pub ea_dsu_tag: u32,
    pub ea_dsu_verts: [u16; 512],
    pub ea_dsu_parent: [u16; 512],
    pub ea_dsu_head: [u16; 512],
    pub ea_dsu_next: [u16; 512],
    pub ea_dsu_comp: [u16; 512],
    /// Wave 25B `G03b`: reusable `tight_degree3_cut` DSU scratch (`0 B` unless `is_uniform_deg3_w6`).
    pub d3_parent: Vec<u16>,
    pub d3_size: Vec<u16>,
}

/// Maximum bitboard words tracked by `DirtyMask` (`9 * 64 = 576` words -> `n <= 36,864`,
/// including `n = 32,768` with sentinel `bitboard_words = 513`, `CODE-W5-N2b`).
pub const DIRTY_MASK_MAX_WORDS: usize = 576;

/// Compiler-enforced 2-level dirty-word bitmap (`[u64; 9] + hi: u16`).
///
/// For `bitboard_words <= 128`, `hi <= 3`, so `clear_all`/`for_each_word`/`union_assign`
/// touch only 1–2 `u64` words (zero overhead on `Canary-12` while eliminating `3.5–12 KiB`
/// `fill(0)` + full sweeps on `code1/2/10/22/24`!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DirtyMask {
    words: [u64; 9],
    hi: u16,
}

impl DirtyMask {
    pub const ZERO: Self = Self {
        words: [0u64; 9],
        hi: 0,
    };

    /// Summary bitmap of active 64-word chunks (guaranteed bits `0..9` only).
    #[inline(always)]
    pub fn hi_mask(&self) -> u16 {
        self.hi & 0x01FF
    }

    /// Active word mask for chunk `idx` (`0..9`).
    #[inline(always)]
    pub fn word(&self, idx: usize) -> u64 {
        self.words[idx]
    }

    #[inline(always)]
    pub fn mark(&mut self, w: usize) {
        assert!(
            w < DIRTY_MASK_MAX_WORDS,
            "DirtyMask::mark index {w} out of range (max {DIRTY_MASK_MAX_WORDS})"
        );
        let idx = w >> 6;
        let bit = 1u64 << (w & 63);
        self.words[idx] |= bit;
        self.hi |= 1u16 << idx;
    }

    #[inline(always)]
    pub fn clear_all(&mut self) {
        let mut h = self.hi & 0x01FF;
        while h != 0 {
            let idx = h.trailing_zeros() as usize;
            h &= h - 1;
            self.words[idx] = 0;
        }
        self.hi = 0;
    }

    #[inline(always)]
    pub fn union_assign(&mut self, other: &Self) {
        let mut h = other.hi & 0x01FF;
        self.hi = (self.hi & 0x01FF) | h;
        while h != 0 {
            let idx = h.trailing_zeros() as usize;
            h &= h - 1;
            self.words[idx] |= other.words[idx];
        }
    }

    #[inline(always)]
    pub fn and_assign(&mut self, other: &Self) {
        let mut h = self.hi & 0x01FF;
        let mut new_hi = 0u16;
        while h != 0 {
            let idx = h.trailing_zeros() as usize;
            h &= h - 1;
            let v = self.words[idx] & other.words[idx];
            self.words[idx] = v;
            if v != 0 {
                new_hi |= 1u16 << idx;
            }
        }
        self.hi = new_hi;
    }

    #[inline(always)]
    pub fn for_each_word<F: FnMut(usize)>(&self, mut f: F) {
        let mut h = self.hi & 0x01FF;
        while h != 0 {
            let idx = h.trailing_zeros() as usize;
            h &= h - 1;
            let mut dm = self.words[idx];
            let base = idx << 6;
            while dm != 0 {
                let wi = base + (dm.trailing_zeros() as usize);
                dm &= dm - 1;
                f(wi);
            }
        }
    }

    #[inline(always)]
    pub fn for_each_and_not_word<F: FnMut(usize)>(&self, exclude: &Self, mut f: F) {
        let mut h = self.hi & 0x01FF;
        while h != 0 {
            let idx = h.trailing_zeros() as usize;
            h &= h - 1;
            let mut dm = self.words[idx] & !exclude.words[idx];
            let base = idx << 6;
            while dm != 0 {
                let wi = base + (dm.trailing_zeros() as usize);
                dm &= dm - 1;
                f(wi);
            }
        }
    }
}

/// Thread-local mutable DFS state (cache-aligned, zero heap allocations in the hot loop).
#[repr(align(64))]
pub struct SearchState {
    pub selected: DynBitSet,
    pub selected_list: Vec<u32>,
    /// Bit `site` is 1 iff `site` is currently available (not forbidden); length `code.bitboard_words` (64B-aligned).
    pub free_mask: AlignedU64Buf,
    /// Undo trail of blocked sites (used by both P0 and protocol extensions for safe backtracking).
    pub block_trail: Vec<u32>,
    /// Index into `block_trail` from the parent frame's `post_blk_mark` (0 at root),
    /// so `S1a::pre_bound` can scan all newly blocked sites (sibling + `on_push_site`!) in O(1).
    pub parent_blk_mark: usize,
    pub syndrome: Vec<u64>,
    /// 2-level non-empty bitmask over `syndrome` words when `m_words <= 64` (`m <= 4,096`, `#121` Pillar 1).
    pub syn_nonempty: u64,
    /// Wave 5 `[CODE-W5-N2a]`: 2-level non-empty bitmask over `syndrome` words when `65 <= m_words <= 512`
    /// (`m <= 32,768`, e.g. `code1/2/4/22`); `syn_ne_wide_hi` bit `h` is 1 iff `syn_ne_wide[h] != 0`.
    pub syn_ne_wide: [u64; 8],
    pub syn_ne_wide_hi: u8,
    /// Incremental 1-XOR Zobrist hash of `syndrome` (maintained in `flip_add`/`flip_remove` for `A3`).
    pub syn_hash: u64,
    pub sw: i32,
    /// Number of unsatisfied checks populated in `ids[0..unsat_count]` by `prepare_node` bucketing.
    pub unsat_count: usize,
    /// Set `true` on `reset()` and stolen tasks so incremental `S1a` runs a full scan once (`Cond W5-HW-4`).
    pub s1_need_full_scan: bool,
    pub available: Vec<u64>,
    /// Wave 10 default (`W9-INT2` winner): compact `u8` availability array when `code.has_avail_u8` (`max_row <= 8`).
    pub available_u8: Vec<u8>,
    /// `W25-CPU-Deep-Final` Module `M5` (`G08`): compact `u16` availability array when `code.has_avail_u16` (`9 <= max_row <= 16`).
    pub available_u16: Vec<u16>,
    /// Signed stabilizer slack `floor(w(g)/2) - overlap[g]`:
    /// `< 0` => coset violation (`bad`), `== 0` => saturated (ready for eager coset blocking `S1`).
    pub stab_slack: Vec<i16>,
    /// Wave 11 default (`W9-INT3` dynamic gate): compact `i8` stabilizer slack when `code.has_slack_i8`
    /// (`g >= 512 && max_stab_wt <= 250`).
    pub stab_slack_i8: Vec<i8>,
    pub bad: i32,

    // Reusable L1-resident scratch buffers (never allocated during DFS).
    pub ids: Vec<u32>,
    /// Length `code.m + code.max_row + 1`: trailing `m..=m+max_row` are dummy-tail FIFO sentinels (`W9-CPU3a`).
    pub next: Vec<i32>,
    pub head: Vec<i32>,
    pub tail: Vec<i32>,
    /// `W25-CPU-Deep-Final` Module `M7`: cold inline arrays boxed out of hot `SearchState` (`-6.3+ KiB`!).
    pub cold: Box<ColdScratch>,

    // Bit-parallel packing & 2-bit bitboard (`D=2`) fractional / non-destructive even-repair buffers (64B-aligned).
    // Compiler-enforced `DirtyMask` (`[u64; 9], hi: u16`) covers up to `bitboard_words <= 576` (`n <= 36,864`,
    // including `n = 32,768` with sentinel `bitboard_words = 513`, `CODE-W5-N2b`).
    pub used_bits: AlignedU64Buf,
    pub used_dirty: DirtyMask,
    pub load_ge1: AlignedU64Buf,
    pub load_ge2: AlignedU64Buf,
    pub load_dirty: DirtyMask,
    pub u_alive_dirty: DirtyMask,
    pub overloaded: Vec<u32>,
    /// Zero-memset reusable 4-byte site undo log for fallback sparse `even_bound_d2` (`max_row > 12`).
    pub even_undo: Vec<u32>,

    // Exposed dual & tight-packing certificate state for `S9`, `S10`, `S4a`, `S5a`, `A3-3b`, `S7a`, `S6a`.
    pub completion_total: i64,
    pub completion_denom: i64,
    pub used_bitboard_d2: bool,
    /// Committed `(repair_check, overloaded_site)` pairs from `even_bound_d2` (`S10`).
    pub even_repairs: Vec<(u32, u32)>,
    /// Disjoint packed odd checks from greedy packing (`S9`), valid for `0..pack_tight_len`.
    pub pack_rows: [u32; 64],
    pub pack_tight_len: usize,
    /// Minimum-degree unsatisfied check & its degree exposed before `post_bound` (avoids rescan in `A3-3b`).
    pub best_check: usize,
    pub minavail: usize,
    /// Set by `S6a::on_root_start` when root parity is already fixed (O(1) skip in `pre_bound`).
    pub root_parity_fixed: bool,
    /// Incremental `A8` delta cursor propagated across parent->child frames (`#84` #3).
    pub a8_prev_m_off: u16,
    pub a8_prev_sel_len: u16,
    pub u_alive: AlignedU64Buf,
    pub u_alive_valid: bool,
    pub u_alive_count: usize,

    // Zero-memset reusable protocol scratch buffers (`#61` §2.2 & `#62` §18).
    pub s1_sat_q: Vec<u32>,
    pub s1_unit_q: Vec<u32>,
    pub s5_check_mask: Vec<u64>,
    pub s5_touched: Vec<u32>,
    pub s5_scratch_words: Vec<u64>,
    pub s9_block_of: Vec<u8>,
    pub s9_touched: Vec<u32>,

    // Wave 6 / Wave 7 compact scalar state (`W7-C4`: removed dead `s12_*` buffers -> -95 KiB/thread!):
    pub s12_exact_wt: bool,
    /// Wave 7 `W7-B2` (`Cond S4p-5`): reset `false` at node entry; set `true` ONLY when `S12-D4`
    /// actually populated/intersected `state.u_alive` (`need in 1..=4`).
    pub d4_rc0_tight: bool,
    /// `W6-G` (`A9a`): 1-`u64` disjoint `C_P`-quotient block parity syndrome (1 XOR per `flip_add`/`flip_remove`).
    pub blk_syn: u64,
    /// Wave 20 `W20-A1`/`W20-S87` + Wave 29 `BB-Quotient32`: 1-`u32` exact orbit-parity quotient syndrome (`K <= 32`).
    pub s87_syn: u32,
    /// Wave 29 `BB-FibQuot64.1` (`+bbc3`/`+bbbr`): 1-`u64` coupled fiber-quotient syndrome (`K <= 64`).
    pub fib64_syn: u64,
    /// Wave 20 `W20-S85` (`S85-Det3`, `Cond W20-S85-MT`): compact frontier-task-local `dom/wdeg` weights.
    pub wdeg: Vec<u16>,
    pub wdeg_min_depth: u8,
    /// Set when a branching weight changes. Clear when restoring the initial weights
    /// above the subtree's `wdeg_min_depth`.
    pub wdeg_dirty: bool,
    /// Wave 20 Addendum 9 (`Cond W20-Prog-1`): current task's frontier bucket ID (`u32::MAX` if untracked).
    pub current_frontier_id: u32,
    /// Wave 20 Addenda 7/9: when `true`, `dfs_iterative` returns immediately after `prepare_node`
    /// (lets `expand_frontier_tasks` & `--trace-witness` reuse exact `(DW, ISA)` codegen with `0` extra monomorphizations!).
    pub stop_after_prepare: bool,
    /// Wave 21 Addendum 7 diagnostic: exact sub-stage tag written ONLY when `stop_after_prepare == true` (`0` hot-path cost!).
    pub trace_prune_tag: &'static str,
    /// `W6-G` (`A1b` adaptive hybrid): set `true` on `|Stab| >= 4` roots to defer shallow stealing (`Cond A1b-Hybrid-6b`).
    pub defer_work_stealing: bool,
    /// Wave 25B `G11-1`: exact per-root point-stabilizer predicate (`!a1b.root_stabs[root_v].is_empty()`),
    /// decoupled from `defer_work_stealing` so trivial-stabilizer `A1b` roots steal at `wt = 1..2`!
    pub a1b_root_has_nontrivial_stab: bool,

    // Wave 9 `W9-A1` (`A8-Frontier`, `Cond W9-A1-1..6`):
    pub a8_root_active: bool,
    pub a8_front_q: u32,
    pub a8_boost_hi: u32,

    // Wave 9 `W9-A2` (`A11-Span`, `Cond W9-A2-5/8c`): reversible per-worker state (`0 B` when `!code.a11_active`).
    pub a11_ov: Vec<u8>,
    pub a11_sat0_mask: Vec<u8>,
    pub a11_sat0_site_cnt: Vec<u8>,
    pub a11_sat0_sites_mask: Vec<u64>,
    // Wave 25 `#05` (`w25_strict_coset`): reversible raw pre-`S2` stabilizer overlap counts (`0 B` when inactive).
    pub raw_stab_ov: Vec<u8>,
    /// Wave 25B `G03a`: reversible `|S ∩ tri_i|` overlap counters (`0 B` unless `a11_tri_sat_active`).
    pub a11_tri_ov: Vec<u8>,
    /// Wave 28 `W28-5c` (`w28_r3b_coset`): reversible remaining slack `cap - |S ∩ z_i|`
    /// (`rem == 0` => saturated, `rem < 0` => violated; `0 B` when inactive).
    pub w28_comp_rem: Vec<i8>,
    /// Exact count of composite stabilizer rows currently at `rem <= 0` (`hits >= cap`).
    pub w28_comp_tight: i32,
    /// Wave 28 `W28-3` (`w28_r3a_col2`): lazily allocated domain bitset scratch (`0 B` when inactive).
    pub w28_a3_dom: Vec<u64>,
    /// Wave 28 `W28-2a` (`w28_r2a_branch`, `#563` #2): exact probed option stream preserved without re-sort.
    pub w28_r2a_has_opts: bool,
    pub w28_r2a_opt_len: u8,
    pub w28_r2a_opts: [BranchOption; 16],
    /// Wave 28 `W28-4` (`w28_r2b_replay`, `#563` #3): per-frontier-task L1 Eq.(1) cert ring (`0 B` when `None`).
    pub w28_replay: Option<Box<crate::protocols::w28_replay::W28CertRing>>,
    /// Wave 28 `W28-1` (`w28_r1_pp1`, `#581`): 2-hop fixed-point `Q12` PDHG scratch (`0 B` when `None`).
    pub w28_pp1: Option<Box<crate::protocols::w28_pp1_pdhg::W28Pp1Scratch>>,
    /// Bounded `PP1-Fixpoint` runs per DFS node (reset `0` ONCE before `'prep_loop`, capped `< 2`).
    pub w28_pp1_runs: u8,
    /// Wave 29 `W29-R1` (`w29_r1_pp1`, `#655`): zero-alloc 2-hop exact Dual Simplex scratch (`0 B` when `None`).
    pub w29_pp1: Option<Box<crate::protocols::w29_pp1_simplex::W29Pp1SimplexScratch>>,
    /// Bounded Wave 29 `PP1` simplex runs per DFS node (reset `0` ONCE before `'prep_loop`, capped `< 2`).
    pub w29_pp1_runs: u8,

    // Wave 9 `W9-EA-COMP` + `S18` zero-copy `D=4` pipeline (`Cond W9-EA-1..7c`, `Cond S18-9d`):
    pub ea_acc: Vec<u32>,
    pub ea_ev1_q: Vec<u16>,
    pub ea_ev2_checks: Vec<u16>,
    pub ea_best_check: usize,
    /// Wave 25B `G10-2`: validated 1-byte `site -> slot` `O(1)` probe cache hint (`0` clear/call!).
    pub s14_probe_hint: Vec<u8>,
    /// Wave 29 `#845/#847` (`+s76ff`/`+usb`): consume-once `96 B` winning-check option order hints.
    pub s76_hints: S76OrderHints,
    /// Wave 29 `#845` §2.1 (`+s18inh`): lazily allocated pinned parent D4 bank (`0 B` when `None`).
    pub w29_inh: Option<Box<W29S18InheritBank>>,
    pub d4_valid: bool,
    /// True iff `state.d4_scratch` was produced strictly from pure `H_X` raw-check combinations.
    pub d4_pure_row_h: bool,
    pub d4_scratch: D4Scratch,
    /// Wave 29 PP-Track #1 (`+ppmoat`): lazily allocated zero-heap sequential residual moat scratch (`0 B` when `None`).
    pub w29_pp_moat: Option<Box<crate::protocols::w29_pp_moat::PpMoatScratch>>,
    /// Bounded `PP-MultiMoat` `Lock-0` `'prep_loop` restarts per DFS node (reset `0` ONCE before `'prep_loop`, capped `< 2`).
    pub w29_pp_moat_restarts: u8,
    /// Addendum 18o (`+g6rc` / `+g6sc`): bounded `'prep_loop` restarts (capped `< 2`) + cached certified `rc_plus` child bounds.
    pub g6rc_restarts: u8,
    pub g6rc_valid: bool,
    pub g6rc_g4: i64,
    pub g6rc_plus: Vec<u16>,
    /// Wave 29 LP-Track #1B (`+lpprice`): lazily allocated 64-row signed-price inherited certificate (`0 B` when `None`).
    pub w29_lp_price: Option<Box<crate::protocols::w29_lp_price::LpPriceState>>,
    pub lp_node_pre_mark: crate::protocols::w29_lp_price::LpPriceMark,
    pub lp_price_repaired: bool,
    pub lp_price_restarts: u8,
    pub lp_br_check: u32,
    pub lp_br_len: u8,
    pub lp_br_sites: [u32; 10],
    pub lp_br_dead_mask: u16,

    // Wave 10/14 (`S20` + `S40b`, `Cond S20-2`, `Cond S40-3/7d/7h`):
    /// Number of `S18-Cut` runs on this DFS node (reset to `0` ONCE before `'prep_loop`, NOT inside
    /// `'prep_loop`; capped at `3` under `w14_s40` else `1` for 100% W10..W13 bit-exact parity).
    pub s18_cut_runs: u8,
    /// Addendum 18g `#948` (`+s18fp`): `block_trail.len()` recorded when `S18-Cut` last ran on this node.
    pub s18_last_blk_len: usize,
    /// Addendum 18g `#958` (`+upd2` / `+s24p`): transient probe D2 mode (`0` = default,
    /// `1` = `+upd2` upper-tree full `D2+even_bound_d2(gap=84)`, `2` = `+s24p` `S24` `pd2`-tier `(24,24,u8::MAX)`).
    pub probe_d2_mode: u8,
    /// Reset `true` ONCE before `'prep_loop`; cleared on `S18-Cut` entry and re-armed (`true`) ONLY
    /// when `S40a`/`S20`/`W13-A1`/`S23`/`S29` blocks or forces `>= 1` site (`Cond S40-3/7d`).
    pub s18_rearm: bool,
    /// Wave 29 PP-Track #5 (`+ppb2av`/`+pportho`/`+ppstall`): transient node-local orthogonal-`B_2`
    /// restart handoff flags (`0` extra bitboards — reuses existing `state.d4_scratch.b2`!).
    pub s18_avoid_b2: bool,
    pub s18_stall_used: bool,
    pub s18_stall_pending: bool,
    /// Reset `false` at top of `'prep_loop`; set `true` by `S20-F0` / `S23` / `S40a` when blocking `>= 1` site
    /// to trigger a clean `'prep_loop` restart (`Cond S20-8b`, `Cond S23-8c`, `Cond S40-7c`).
    pub prep_restart: bool,
    /// Wave 11 `W11-B1` (`S23`, `Cond S23-8c`): reset `false` ONCE before `'prep_loop` alongside
    /// `s18_cut_runs` so strong-branching failed-literal cascades run at most once per DFS node.
    pub sb_ran: bool,
    /// Wave 15 `W15-B1/B2` (`S46`/`S47b`, `Cond S46-5`): bounded conjunction-triggered `'prep_loop`
    /// restarts per DFS node (reset `0` ONCE before `'prep_loop`; capped at `<= 2`).
    pub s46_restarts: u8,
    #[cfg(feature = "midtree_forensics")]
    pub mf_s76_active: bool,
    #[cfg(feature = "midtree_forensics")]
    pub mf_s76_top6: Vec<crate::midtree_forensics::S76CandRec>,
    /// Active runtime `IsaLevel` for this worker (set at `dfs_iterative` entry so 5-tier outlined
    /// `W6Protocol::{pre_bound, post_bound, select_check}` hooks dispatch with zero SSE2 drop!).
    pub isa_level: IsaLevel,
    // === W31-KERNEL ===
    /// Packed `W31a + W31b` kernel toggle bitmask.
    pub w31_kernel_flags: u8,
    // === W32-KERNEL ===
    /// Packed `W32-K1/K2/K3` kernel toggle bitmask (`W32K_*`).
    pub w32_kernel_flags: u8,
    // === W33-KERNEL ===
    pub w33_kernel_flags: u8,
    /// Wave 32 `W32-K3` (`+w32cutbr`): captured `S18` `B_2`-free odd-cut viable support `V(K*)` (`2..=6` sites).
    pub w32_cut_branch_sites: [u32; 8],
    pub w32_cut_branch_len: u8,
    pub w32_cut_branch_pdep: bool,

    // Fallback epoch/load arrays for non-default `fractional=4` or `fractional=uniform`.
    pub frac_mark: Vec<u32>,
    pub frac_epoch: u32,
    pub frac_load: Vec<i16>,
    pub changed_v: Vec<u32>,
    pub changed_delta: Vec<i16>,

    // Dirty-tracked MIS adjacency scratch (zero `vc` chase!).
    pub site_check_mask: Vec<u64>,
    pub touched_sites: Vec<u32>,

    // Iterative DFS stack & flat option arena (zero per-node heap allocs).
    pub frames: Vec<DfsFrame>,
    pub option_arena: Vec<BranchOption>,

    // W31-BOUNDS: monotonic (never-rolled-back) dependency counters & lazy bounds state.
    pub prefix_dep_events: u64,
    pub hom_dep_events: u64,
    pub d4_prefix_dep: bool,
    pub w31_d4_inh: Option<Box<crate::protocols::w31_bounds_d4inh::W31D4InhStack>>,
    pub w31_nogood: Option<Box<crate::protocols::w31_bounds_nogood::W31NogoodState>>,
    pub w32_cutbank: Option<Box<crate::protocols::w32_bounds_cutbank::W32CutBankStack>>,
    // === W33-BOUNDS ===
    pub w33_coset_events: u64,
    pub w33_dagnogood: Option<Box<crate::protocols::w33_bounds_dagnogood::W33DagNogoodState>>,
    // === W34-BOUNDS ===
    pub w34_pres18: Option<Box<crate::protocols::w34_bounds_pres18::W34PreS18State>>,
    // === W35-TIER ===
    /// Task-entry `stats.nodes` snapshot for zero-hot-path-cost straggler threshold detection.
    pub task_start_nodes: u64,
    /// Set inside the 16,384-node tick when the current task crossed its straggler threshold (`false` on Tier 0).
    pub task_escalated: bool,
    /// Single boxed scratch bundle for Wave-35 kernel accelerators (8 bytes `None` on Tier 0!).
    pub w35_kernel: Option<Box<W35KernelScratch>>,
    /// Unsatisfied check suggested by the second BoxDual stage. Clear it in both
    /// `SearchState::reset()` and `prepare_node` so no suggestion survives into another node.
    pub w35_rc_branch_row: Option<usize>,
    /// Wave-11 `G7` (`#242` Guard #1): certified `rc_forced` (`x_j = 1`) sites exported from Stage-2
    /// `BoxDual` for real trail `block_site` + `flip_add` + `'prep_loop` restart (`0` alloc via reuse).
    pub w35_forced_ones_buf: Vec<u32>,
    pub w35_forced_ones_hom: bool,
    pub w35_forced_ones_pdep: bool,
    /// Wave-12B (`W35SURV1`): per-worker reservoir sampler for `--dump-s18-survivors` (`None` => 0 overhead!).
    pub s18_survivor_reservoir: Option<crate::tier_controller::S18SurvivorReservoir>,

    // Stats & termination flags local to this worker.
    pub stats: SolverStats,
    pub found: Option<Witness>,
    pub incomplete: bool,
}

/// Single boxed scratch bundle for Wave-35 kernel accelerators (zero heap alloc on Tier 0).
#[derive(Default)]
pub struct W35KernelScratch {
    pub nullity: Option<crate::tier_controller::NullityScratch>,
    pub rcef: Option<crate::protocols::w35_kernel_rcef::LazyTriRcefScratch>,
    pub rcef_h_buf: Vec<u64>,
    pub rcef_l_buf: Vec<[u64; 4]>,
    pub rcef_row_map: Vec<u16>,
    pub rcef_live_buf: Vec<u32>,
    pub sb: Option<crate::protocols::w35_kernel_sb::StrongBranchScratch>,
    pub sb_trace: Option<crate::protocols::w35_kernel_sb::TracePivotTracker>,
    pub rc_branch_sites: Vec<u32>,
    pub bounds: Option<crate::prep_cache::w35_bounds_bridge::W35BoundsScratch>,
}

impl SearchState {
    pub fn new(code: &CsrCode, max_depth: usize) -> Self {
        let bw = code.bitboard_words;
        let use_avail_u8 = code.has_avail_u8;
        let use_avail_u16 = code.has_avail_u16;
        let use_slack_i8 = code.has_slack_i8;
        let a11_m = if code.a11_active { code.a11_wt.len() } else { 0 };
        let a11_n = if code.a11_active { code.n } else { 0 };
        let a11_nw = if code.a11_active { code.n_words } else { 0 };
        let ea_m = if code.n <= (u16::MAX as usize) && code.m <= (u16::MAX as usize) {
            code.m
        } else {
            0
        };
        Self {
            selected: DynBitSet::zeros(code.n),
            selected_list: Vec::with_capacity(max_depth + 4),
            free_mask: AlignedU64Buf::from_slice(&code.initial_free_mask),
            block_trail: Vec::with_capacity(code.n),
            parent_blk_mark: 0,
            syndrome: vec![0u64; code.m_words],
            syn_nonempty: 0,
            syn_ne_wide: [0u64; 8],
            syn_ne_wide_hi: 0,
            syn_hash: 0,
            sw: 0,
            unsat_count: 0,
            s1_need_full_scan: true,
            available: if use_avail_u8 || use_avail_u16 {
                Vec::new()
            } else {
                code.initial_available.clone()
            },
            available_u8: if use_avail_u8 {
                code.initial_available_u8.clone()
            } else {
                Vec::new()
            },
            available_u16: if use_avail_u16 {
                code.initial_available_u16.clone()
            } else {
                Vec::new()
            },
            stab_slack: if use_slack_i8 {
                Vec::new()
            } else {
                code.stab_init_slack.clone()
            },
            stab_slack_i8: if use_slack_i8 {
                code.stab_init_slack_i8.clone()
            } else {
                Vec::new()
            },
            bad: 0,
            ids: vec![0u32; code.m],
            next: vec![-1i32; code.m + code.max_row + 1],
            head: vec![-1i32; code.max_row + 1],
            tail: vec![-1i32; code.max_row + 1],
            cold: Box::new(ColdScratch {
                fixed_undo_g1: [0u16; 288],
                fixed_undo_g2: [0u16; 288],
                ea_dsu_id: if ea_m > 0 { vec![0u32; code.n] } else { Vec::new() },
                ea_dsu_tag: 0,
                ea_dsu_verts: [0u16; 512],
                ea_dsu_parent: [0u16; 512],
                ea_dsu_head: [u16::MAX; 512],
                ea_dsu_next: [u16::MAX; 512],
                ea_dsu_comp: [0u16; 512],
                d3_parent: vec![0u16; if code.is_uniform_deg3_w6 { code.m } else { 0 }],
                d3_size: vec![0u16; if code.is_uniform_deg3_w6 { code.m } else { 0 }],
            }),
            used_bits: AlignedU64Buf::zeroed(bw),
            used_dirty: DirtyMask::ZERO,
            load_ge1: AlignedU64Buf::zeroed(bw),
            load_ge2: AlignedU64Buf::zeroed(bw),
            load_dirty: DirtyMask::ZERO,
            u_alive_dirty: DirtyMask::ZERO,
            overloaded: Vec::with_capacity(64),
            even_undo: Vec::with_capacity(256),
            completion_total: 0,
            completion_denom: 0,
            used_bitboard_d2: false,
            even_repairs: Vec::with_capacity(256),
            pack_rows: [0u32; 64],
            pack_tight_len: 0,
            best_check: 0,
            minavail: 0,
            root_parity_fixed: false,
            a8_prev_m_off: 1,
            a8_prev_sel_len: 0,
            u_alive: AlignedU64Buf::zeroed(bw),
            u_alive_valid: false,
            u_alive_count: 0,
            s1_sat_q: Vec::with_capacity(64),
            s1_unit_q: Vec::with_capacity(64),
            s5_check_mask: vec![0u64; code.m],
            s5_touched: Vec::with_capacity(code.m.min(256)),
            s5_scratch_words: vec![0u64; code.n_words],
            s9_block_of: vec![0xFFu8; code.n],
            s9_touched: Vec::with_capacity(code.n.min(256)),
            s12_exact_wt: false,
            d4_rc0_tight: false,
            blk_syn: 0,
            s87_syn: 0,
            fib64_syn: 0,
            wdeg: vec![1u16; code.m],
            wdeg_min_depth: 0,
            wdeg_dirty: false,
            current_frontier_id: u32::MAX,
            stop_after_prepare: false,
            trace_prune_tag: "",
            defer_work_stealing: false,
            a1b_root_has_nontrivial_stab: false,
            a8_root_active: false,
            a8_front_q: u32::MAX,
            a8_boost_hi: 0,
            a11_ov: vec![0u8; a11_m],
            a11_sat0_mask: vec![0u8; a11_m],
            a11_sat0_site_cnt: vec![0u8; a11_n],
            a11_sat0_sites_mask: vec![0u64; a11_nw],
            raw_stab_ov: vec![0u8; if code.w25_strict.active { code.w25_strict.raw_half.len() } else { 0 }],
            a11_tri_ov: vec![0u8; if code.a11_tri_sat_active { code.a11_tri_wt.len() } else { 0 }],
            w28_comp_rem: if code.w28_comp.active {
                code.w28_comp.init_caps.clone()
            } else {
                Vec::new()
            },
            w28_comp_tight: 0,
            w28_a3_dom: Vec::new(),
            w28_r2a_has_opts: false,
            w28_r2a_opt_len: 0,
            w28_r2a_opts: [BranchOption {
                site: 0,
                score: 0,
                impossible: false,
            }; 16],
            w28_replay: None,
            w28_pp1: None,
            w28_pp1_runs: 0,
            w29_pp1: None,
            w29_pp1_runs: 0,
            ea_acc: vec![0u32; ea_m],
            ea_ev1_q: Vec::with_capacity(256),
            ea_ev2_checks: Vec::with_capacity(256),
            ea_best_check: usize::MAX,
            s14_probe_hint: vec![u8::MAX; code.n],
            s76_hints: S76OrderHints::default(),
            w29_inh: None,
            d4_valid: false,
            d4_pure_row_h: false,
            d4_scratch: D4Scratch::default(),
            w29_pp_moat: None,
            w29_pp_moat_restarts: 0,
            g6rc_restarts: 0,
            g6rc_valid: false,
            g6rc_g4: 0,
            g6rc_plus: Vec::new(),
            w29_lp_price: None,
            lp_node_pre_mark: crate::protocols::w29_lp_price::LpPriceMark::default(),
            lp_price_repaired: false,
            lp_price_restarts: 0,
            lp_br_check: u32::MAX,
            lp_br_len: 0,
            lp_br_sites: [0; 10],
            lp_br_dead_mask: 0,
            s18_cut_runs: 0,
            s18_last_blk_len: 0,
            probe_d2_mode: 0,
            s18_rearm: true,
            s18_avoid_b2: false,
            s18_stall_used: false,
            s18_stall_pending: false,
            prep_restart: false,
            sb_ran: false,
            s46_restarts: 0,
            #[cfg(feature = "midtree_forensics")]
            mf_s76_active: false,
            #[cfg(feature = "midtree_forensics")]
            mf_s76_top6: Vec::new(),
            isa_level: IsaLevel::Scalar,
            w31_kernel_flags: 0,
            w32_kernel_flags: 0,
            // === W33-KERNEL ===
            w33_kernel_flags: 0,
            w32_cut_branch_sites: [0u32; 8],
            w32_cut_branch_len: 0,
            w32_cut_branch_pdep: false,
            // Lazy-allocated non-default scratch (`W7-C4`: saves ~95 KiB/worker on n=5,278!).
            frac_mark: Vec::new(),
            frac_epoch: 0,
            frac_load: Vec::new(),
            changed_v: Vec::new(),
            changed_delta: Vec::new(),
            site_check_mask: Vec::new(),
            touched_sites: Vec::new(),
            frames: Vec::with_capacity(max_depth + 4),
            option_arena: Vec::with_capacity((max_depth + 4) * code.max_row.min(64).max(8)),
            // W31-BOUNDS
            prefix_dep_events: 0,
            hom_dep_events: 0,
            d4_prefix_dep: false,
            w31_d4_inh: None,
            w31_nogood: None,
            w32_cutbank: None,
            // === W33-BOUNDS ===
            w33_coset_events: 0,
            w33_dagnogood: None,
            // === W34-BOUNDS ===
            w34_pres18: None,
            // === W35-TIER ===
            task_start_nodes: 0,
            task_escalated: false,
            w35_kernel: None,
            w35_rc_branch_row: None,
            w35_forced_ones_buf: Vec::new(),
            w35_forced_ones_hom: false,
            w35_forced_ones_pdep: false,
            s18_survivor_reservoir: None,
            stats: SolverStats::default(),
            found: None,
            incomplete: false,
        }
    }

    pub fn reset(&mut self, code: &CsrCode) {
        self.selected.clear_all();
        self.selected_list.clear();
        self.free_mask.copy_from_slice(&code.initial_free_mask);
        self.block_trail.clear();
        self.parent_blk_mark = 0;
        self.syndrome.fill(0);
        self.syn_nonempty = 0;
        self.syn_ne_wide = [0u64; 8];
        self.syn_ne_wide_hi = 0;
        self.syn_hash = 0;
        self.sw = 0;
        self.unsat_count = 0;
        self.s1_need_full_scan = true;
        if code.has_avail_u8 {
            self.available_u8.copy_from_slice(&code.initial_available_u8);
        } else if code.has_avail_u16 {
            self.available_u16
                .copy_from_slice(&code.initial_available_u16);
        } else {
            self.available.copy_from_slice(&code.initial_available);
        }
        if code.has_slack_i8 {
            self.stab_slack_i8.copy_from_slice(&code.stab_init_slack_i8);
        } else {
            self.stab_slack.copy_from_slice(&code.stab_init_slack);
        }
        self.bad = 0;
        self.used_bits.fill(0);
        self.used_dirty = DirtyMask::ZERO;
        self.load_ge1.fill(0);
        self.load_ge2.fill(0);
        self.load_dirty = DirtyMask::ZERO;
        self.u_alive.fill(0);
        self.u_alive_dirty = DirtyMask::ZERO;
        self.even_undo.clear();
        self.even_repairs.clear();
        self.pack_tight_len = 0;
        self.best_check = 0;
        self.minavail = 0;
        self.root_parity_fixed = false;
        self.a8_prev_m_off = 1;
        self.a8_prev_sel_len = 0;
        self.u_alive_valid = false;
        self.u_alive_count = 0;
        self.s1_sat_q.clear();
        self.s1_unit_q.clear();
        for &c in &self.s5_touched {
            self.s5_check_mask[c as usize] = 0;
            if !self.ea_acc.is_empty() {
                self.ea_acc[c as usize] = 0;
            }
        }
        self.s5_touched.clear();
        for &q in &self.s9_touched {
            self.s9_block_of[q as usize] = 0xFF;
        }
        self.s9_touched.clear();
        self.s12_exact_wt = false;
        #[cfg(feature = "midtree_forensics")]
        {
            self.mf_s76_active = false;
            self.mf_s76_top6.clear();
        }
        self.d4_rc0_tight = false;
        self.blk_syn = 0;
        self.s87_syn = 0;
        self.fib64_syn = 0;
        self.wdeg.fill(1);
        self.wdeg_min_depth = 0;
        self.wdeg_dirty = false;
        self.current_frontier_id = u32::MAX;
        self.stop_after_prepare = false;
        self.trace_prune_tag = "";
        self.defer_work_stealing = false;
        self.a1b_root_has_nontrivial_stab = false;
        self.a8_root_active = false;
        self.a8_front_q = u32::MAX;
        self.a8_boost_hi = 0;
        if code.a11_active {
            self.a11_ov.fill(0);
            self.a11_sat0_mask.fill(0);
            self.a11_sat0_site_cnt.fill(0);
            self.a11_sat0_sites_mask.fill(0);
        }
        if code.w25_strict.active {
            self.raw_stab_ov.fill(0);
        }
        if code.a11_tri_sat_active {
            self.a11_tri_ov.fill(0);
        }
        if code.w28_comp.active {
            self.w28_comp_rem.copy_from_slice(&code.w28_comp.init_caps);
        }
        self.w28_comp_tight = 0;
        self.w28_r2a_has_opts = false;
        self.w28_r2a_opt_len = 0;
        if let Some(ref mut r) = self.w28_replay {
            r.clear();
        }
        if let Some(ref mut pp1) = self.w28_pp1 {
            pp1.clear_warm();
        }
        self.w28_pp1_runs = 0;
        if let Some(ref mut pp1) = self.w29_pp1 {
            pp1.clear_warm();
        }
        self.w29_pp1_runs = 0;
        self.s14_probe_hint.fill(u8::MAX);
        self.s76_hints.valid = false;
        if let Some(ref mut inh) = self.w29_inh {
            inh.clear();
        }
        self.ea_ev1_q.clear();
        self.ea_ev2_checks.clear();
        self.ea_best_check = usize::MAX;
        self.d4_valid = false;
        self.d4_pure_row_h = false;
        self.w29_pp_moat_restarts = 0;
        self.g6rc_restarts = 0;
        self.g6rc_valid = false;
        self.g6rc_g4 = 0;
        if let Some(ref mut lp) = self.w29_lp_price {
            lp.clear();
        }
        self.lp_node_pre_mark = crate::protocols::w29_lp_price::LpPriceMark::default();
        self.lp_price_repaired = false;
        self.lp_price_restarts = 0;
        self.lp_br_check = u32::MAX;
        self.lp_br_len = 0;
        self.lp_br_dead_mask = 0;
        self.s18_cut_runs = 0;
        self.s18_last_blk_len = 0;
        self.probe_d2_mode = 0;
        self.s18_rearm = true;
        self.s18_avoid_b2 = false;
        self.s18_stall_used = false;
        self.s18_stall_pending = false;
        self.prep_restart = false;
        self.sb_ran = false;
        self.s46_restarts = 0;
        self.w35_rc_branch_row = None;
        self.w35_forced_ones_buf.clear();
        self.w35_forced_ones_hom = false;
        self.w35_forced_ones_pdep = false;
        self.frames.clear();
        self.option_arena.clear();
    }

    /// Unified single-word availability reader (`W9-INT2` + `M5` `G08`: 1 `movzx` load!).
    #[inline(always)]
    pub fn avail_word(&self, code: &CsrCode, row: usize) -> u64 {
        if code.has_avail_u8 {
            unsafe { *self.available_u8.get_unchecked(row) as u64 }
        } else if code.has_avail_u16 {
            unsafe { *self.available_u16.get_unchecked(row) as u64 }
        } else {
            unsafe { *self.available.get_unchecked(row) }
        }
    }

    /// Unified signed stabilizer slack reader (`W9-INT3`: compiles down to 1 `movsx` load!).
    #[inline(always)]
    pub fn slack_i32(&self, code: &CsrCode, g: usize) -> i32 {
        if code.has_slack_i8 {
            unsafe { *self.stab_slack_i8.get_unchecked(g) as i32 }
        } else {
            unsafe { *self.stab_slack.get_unchecked(g) as i32 }
        }
    }

    /// Wave 20 `W20-S85` (`S85-Det3`, `#942` Catch #10): bump `wdeg` on active unsatisfied checks
    /// when `1 <= sw <= 16` (`#[cold]`, zero overhead when `!w20_s85_wdeg`!).
    #[cold]
    #[inline(never)]
    pub fn bump_wdeg_syn(&mut self, amt: u16) {
        if self.sw > 0 && self.sw <= 16 {
            self.wdeg_dirty = true;
            let m = self.wdeg.len();
            for (wi, &word) in self.syndrome.iter().enumerate() {
                let mut w = word;
                let base = wi << 6;
                while w != 0 {
                    let r = base + (w.trailing_zeros() as usize);
                    w &= w - 1;
                    if r < m {
                        self.wdeg[r] = self.wdeg[r].saturating_add(amt);
                    }
                }
            }
        }
    }

    /// Wave 21 Addendum 7 diagnostic: record first prune sub-stage strictly when `stop_after_prepare == true`.
    #[inline(always)]
    pub fn set_trace_tag(&mut self, tag: &'static str) {
        if self.stop_after_prepare && self.trace_prune_tag.is_empty() {
            self.trace_prune_tag = tag;
        }
    }

    #[inline(always)]
    pub fn unsatisfied(&self, row: usize) -> bool {
        ((unsafe { *self.syndrome.get_unchecked(row >> 6) } >> (row & 63)) & 1) != 0
    }

    #[inline(always)]
    pub fn is_forbidden(&self, site: usize) -> bool {
        ((unsafe { *self.free_mask.get_unchecked(site >> 6) } >> (site & 63)) & 1) == 0
    }

    #[inline(always)]
    pub fn trail_mark(&self) -> usize {
        self.block_trail.len()
    }

    #[inline(always)]
    pub fn select_mark(&self) -> usize {
        self.selected_list.len()
    }

    /// Undo forced selections pushed onto `selected_list` since `mark` (for `S1a`/`S4a`).
    #[inline(always)]
    pub fn unselect_to(&mut self, code: &CsrCode, mark: usize, use_coset: bool) {
        while self.selected_list.len() > mark {
            let site = *self.selected_list.last().unwrap() as usize;
            self.flip_remove(code, site, use_coset);
        }
    }

    /// Block `site` if not already forbidden, pushing onto `block_trail` for automatic undo.
    #[inline(always)]
    pub fn block_site(&mut self, code: &CsrCode, site: usize) {
        assert!(
            site < code.n,
            "block_site out of bounds: site={site} >= n={}",
            code.n
        );
        let w = site >> 6;
        let bit = 1u64 << (site & 63);
        let word = unsafe { self.free_mask.get_unchecked_mut(w) };
        if (*word & bit) != 0 {
            *word &= !bit;
            self.block_trail.push(site as u32);
            if code.single_word_checks {
                if code.has_avail_u8 {
                    let avail8 = &mut self.available_u8;
                    for &packed in code.vc_packed(site) {
                        let row = (packed >> 6) as usize;
                        let b = packed & 63;
                        unsafe {
                            *avail8.get_unchecked_mut(row) ^= 1u8 << b;
                        }
                    }
                } else if code.has_avail_u16 {
                    let avail16 = &mut self.available_u16;
                    for &packed in code.vc_packed(site) {
                        let row = (packed >> 6) as usize;
                        let b = packed & 63;
                        unsafe {
                            *avail16.get_unchecked_mut(row) ^= 1u16 << b;
                        }
                    }
                } else {
                    let avail = &mut self.available;
                    for &packed in code.vc_packed(site) {
                        let row = (packed >> 6) as usize;
                        let b = packed & 63;
                        unsafe {
                            *avail.get_unchecked_mut(row) ^= 1u64 << b;
                        }
                    }
                }
            } else {
                let avail = &mut self.available;
                let range = code.edge_range(site);
                let ew = &code.edge_word;
                let em = &code.edge_mask;
                for e in range {
                    unsafe {
                        let aw = *ew.get_unchecked(e) as usize;
                        *avail.get_unchecked_mut(aw) ^= *em.get_unchecked(e);
                    }
                }
            }
        }
    }

    /// Wave 25B `G09-3`: Fused single-pass `block_site` + unsatisfied-dead check (`100%` exact).
    /// Always finishes XORing every incident check of `site` before returning `false`.
    #[inline(always)]
    pub fn block_site_check_dead(&mut self, code: &CsrCode, site: usize) -> bool {
        let w = site >> 6;
        let bit = 1u64 << (site & 63);
        let word = unsafe { self.free_mask.get_unchecked_mut(w) };
        if (*word & bit) == 0 {
            return true;
        }
        *word &= !bit;
        self.block_trail.push(site as u32);
        if code.single_word_checks {
            let mut dead = false;
            if code.has_avail_u8 {
                let avail8 = &mut self.available_u8;
                let syn = &self.syndrome;
                for &packed in code.vc_packed(site) {
                    let row = (packed >> 6) as usize;
                    let b = packed & 63;
                    let p = unsafe { avail8.get_unchecked_mut(row) };
                    let v = *p ^ (1u8 << b);
                    *p = v;
                    if v == 0
                        && ((unsafe { *syn.get_unchecked(row >> 6) } >> (row & 63)) & 1) != 0
                    {
                        dead = true;
                    }
                }
            } else if code.has_avail_u16 {
                let avail16 = &mut self.available_u16;
                let syn = &self.syndrome;
                for &packed in code.vc_packed(site) {
                    let row = (packed >> 6) as usize;
                    let b = packed & 63;
                    let p = unsafe { avail16.get_unchecked_mut(row) };
                    let v = *p ^ (1u16 << b);
                    *p = v;
                    if v == 0
                        && ((unsafe { *syn.get_unchecked(row >> 6) } >> (row & 63)) & 1) != 0
                    {
                        dead = true;
                    }
                }
            } else {
                let avail = &mut self.available;
                let syn = &self.syndrome;
                for &packed in code.vc_packed(site) {
                    let row = (packed >> 6) as usize;
                    let b = packed & 63;
                    let p = unsafe { avail.get_unchecked_mut(row) };
                    let v = *p ^ (1u64 << b);
                    *p = v;
                    if v == 0
                        && ((unsafe { *syn.get_unchecked(row >> 6) } >> (row & 63)) & 1) != 0
                    {
                        dead = true;
                    }
                }
            }
            !dead
        } else {
            let avail = &mut self.available;
            let range = code.edge_range(site);
            let ew = &code.edge_word;
            let em = &code.edge_mask;
            for e in range {
                unsafe {
                    let aw = *ew.get_unchecked(e) as usize;
                    *avail.get_unchecked_mut(aw) ^= *em.get_unchecked(e);
                }
            }
            true
        }
    }

    /// Wave 9 `W9-INT2b`: Fused single-pass `block_site` + `S1a` dead/unit-check queueing!
    /// Eliminates the duplicate `vc_packed` CSR walk and store-to-load forwarding round-trip in `S1a`.
    /// Update every check incident to the site before returning `false`. This keeps
    /// `available` consistent with `block_trail` when `unblock_to` rolls the branch back.
    #[inline(always)]
    pub fn block_site_and_queue_unit(&mut self, code: &CsrCode, site: usize) -> bool {
        let w = site >> 6;
        let bit = 1u64 << (site & 63);
        let word = unsafe { self.free_mask.get_unchecked_mut(w) };
        if (*word & bit) == 0 {
            return true;
        }
        *word &= !bit;
        self.block_trail.push(site as u32);
        if code.single_word_checks {
            let mut dead = false;
            if code.has_avail_u8 {
                for &packed in code.vc_packed(site) {
                    let row = (packed >> 6) as usize;
                    let b = packed & 63;
                    let m: u64 = {
                        let p = unsafe { self.available_u8.get_unchecked_mut(row) };
                        let v = *p ^ (1u8 << b);
                        *p = v;
                        v as u64
                    };
                    if m == 0 {
                        if ((unsafe { *self.syndrome.get_unchecked(row >> 6) } >> (row & 63)) & 1)
                            != 0
                        {
                            dead = true;
                        }
                    } else if !dead && (m & (m - 1)) == 0 {
                        self.s1_unit_q.push(row as u32);
                    }
                }
            } else if code.has_avail_u16 {
                for &packed in code.vc_packed(site) {
                    let row = (packed >> 6) as usize;
                    let b = packed & 63;
                    let m: u64 = {
                        let p = unsafe { self.available_u16.get_unchecked_mut(row) };
                        let v = *p ^ (1u16 << b);
                        *p = v;
                        v as u64
                    };
                    if m == 0 {
                        if ((unsafe { *self.syndrome.get_unchecked(row >> 6) } >> (row & 63)) & 1)
                            != 0
                        {
                            dead = true;
                        }
                    } else if !dead && (m & (m - 1)) == 0 {
                        self.s1_unit_q.push(row as u32);
                    }
                }
            } else {
                for &packed in code.vc_packed(site) {
                    let row = (packed >> 6) as usize;
                    let b = packed & 63;
                    let m: u64 = {
                        let p = unsafe { self.available.get_unchecked_mut(row) };
                        let v = *p ^ (1u64 << b);
                        *p = v;
                        v
                    };
                    if m == 0 {
                        if ((unsafe { *self.syndrome.get_unchecked(row >> 6) } >> (row & 63)) & 1)
                            != 0
                        {
                            dead = true;
                        }
                    } else if !dead && (m & (m - 1)) == 0 {
                        self.s1_unit_q.push(row as u32);
                    }
                }
            }
            !dead
        } else {
            let avail = &mut self.available;
            let range = code.edge_range(site);
            let ew = &code.edge_word;
            let em = &code.edge_mask;
            for e in range {
                unsafe {
                    let aw = *ew.get_unchecked(e) as usize;
                    *avail.get_unchecked_mut(aw) ^= *em.get_unchecked(e);
                }
            }
            for &row_u32 in code.vc(site) {
                let row = row_u32 as usize;
                let mut deg = 0usize;
                for aw in code.avail_range(row) {
                    deg += unsafe { *self.available.get_unchecked(aw) }.count_ones() as usize;
                    if deg > 1 {
                        break;
                    }
                }
                if deg == 0 {
                    if self.unsatisfied(row) {
                        return false;
                    }
                } else if deg == 1 {
                    self.s1_unit_q.push(row_u32);
                }
            }
            true
        }
    }

    /// Unblock all sites pushed since `mark`.
    #[inline(always)]
    pub fn unblock_to(&mut self, code: &CsrCode, mark: usize) {
        if code.single_word_checks {
            if code.has_avail_u8 {
                let avail8 = &mut self.available_u8;
                let fmask = &mut self.free_mask;
                while self.block_trail.len() > mark {
                    let site = unsafe { self.block_trail.pop().unwrap_unchecked() } as usize;
                    unsafe {
                        *fmask.get_unchecked_mut(site >> 6) |= 1u64 << (site & 63);
                    }
                    for &packed in code.vc_packed(site) {
                        let row = (packed >> 6) as usize;
                        let b = packed & 63;
                        unsafe {
                            *avail8.get_unchecked_mut(row) ^= 1u8 << b;
                        }
                    }
                }
            } else if code.has_avail_u16 {
                let avail16 = &mut self.available_u16;
                let fmask = &mut self.free_mask;
                while self.block_trail.len() > mark {
                    let site = unsafe { self.block_trail.pop().unwrap_unchecked() } as usize;
                    unsafe {
                        *fmask.get_unchecked_mut(site >> 6) |= 1u64 << (site & 63);
                    }
                    for &packed in code.vc_packed(site) {
                        let row = (packed >> 6) as usize;
                        let b = packed & 63;
                        unsafe {
                            *avail16.get_unchecked_mut(row) ^= 1u16 << b;
                        }
                    }
                }
            } else {
                let avail = &mut self.available;
                let fmask = &mut self.free_mask;
                while self.block_trail.len() > mark {
                    let site = unsafe { self.block_trail.pop().unwrap_unchecked() } as usize;
                    unsafe {
                        *fmask.get_unchecked_mut(site >> 6) |= 1u64 << (site & 63);
                    }
                    for &packed in code.vc_packed(site) {
                        let row = (packed >> 6) as usize;
                        let b = packed & 63;
                        unsafe {
                            *avail.get_unchecked_mut(row) ^= 1u64 << b;
                        }
                    }
                }
            }
        } else {
            let avail = &mut self.available;
            let fmask = &mut self.free_mask;
            let ew = &code.edge_word;
            let em = &code.edge_mask;
            while self.block_trail.len() > mark {
                let site = unsafe { self.block_trail.pop().unwrap_unchecked() } as usize;
                unsafe {
                    *fmask.get_unchecked_mut(site >> 6) |= 1u64 << (site & 63);
                }
                let range = code.edge_range(site);
                for e in range {
                    unsafe {
                        let aw = *ew.get_unchecked(e) as usize;
                        *avail.get_unchecked_mut(aw) ^= *em.get_unchecked(e);
                    }
                }
            }
        }
    }

    /// Mark word `w < DIRTY_MASK_MAX_WORDS` (`576`) in a `DirtyMask` (0 branches!).
    #[inline(always)]
    pub fn mark_dirty(mask: &mut DirtyMask, w: usize) {
        mask.mark(w);
    }

    /// Wave 14/15 `S40a` (`Subtree-UAlive-Lock`, `W14-CPU-2a` + `W14.3-S40-FAST`, `Cond S40-1..7b`,
    /// `Cond W14.3-1..2`): Permanently trail-block `F \ u_alive` in ascending qubit order when
    /// `enabled && u_alive_valid` and outside `A1b` orbital depth.
    /// Clears `s1_unit_q`/`s1_sat_q` BOTH before and unconditionally after `'words` (`Cond W14.3-1`),
    /// always sets `s1_need_full_scan = true` when `blocked_cnt > 0`, and sets
    /// `s18_rearm = prep_restart = true` iff `!fast_gate || had_unit || (budget >= 10 && blocked_cnt >= 8)`.
    /// Returns `false` iff blocking empties an unsatisfied check (caller returns `Prune(Fractional)`).
    #[inline(always)]
    pub fn lock_u_alive_into_trail(
        &mut self,
        code: &CsrCode,
        enabled: bool,
        wt: usize,
        budget: usize,
        fast_gate: bool,
    ) -> bool {
        if !enabled
            || !self.u_alive_valid
            || (self.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
        {
            return true;
        }
        self.lock_u_alive_into_trail_slow(code, budget, fast_gate, false, 10)
    }

    /// Wave 29 PP-Track #5 (`+ppb2av`/`+pportho`): orthogonal `B_2`-avoiding companion to
    /// `lock_u_alive_into_trail`. Keeps the legacy 5-arg method 100% bit-exact when flags are off.
    #[inline(always)]
    pub fn lock_u_alive_into_trail_ortho(
        &mut self,
        code: &CsrCode,
        enabled: bool,
        wt: usize,
        budget: usize,
        fast_gate: bool,
        ortho_b2av: bool,
        min_restart_budget: usize,
    ) -> bool {
        if !enabled
            || !self.u_alive_valid
            || (self.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
        {
            return true;
        }
        self.lock_u_alive_into_trail_slow(code, budget, fast_gate, ortho_b2av, min_restart_budget)
    }

    #[inline(never)]
    fn lock_u_alive_into_trail_slow(
        &mut self,
        code: &CsrCode,
        budget: usize,
        fast_gate: bool,
        ortho_b2av: bool,
        min_restart_budget: usize,
    ) -> bool {
        // `Cond W14.3-1`: clear `s1_unit_q`/`s1_sat_q` BEFORE `'words` so stale entries never
        // fabricate `had_unit = true`!
        self.s1_unit_q.clear();
        self.s1_sat_q.clear();
        let nw = code.n_words;
        let n = code.n;
        let mut blocked_cnt = 0usize;
        let mut pruned = false;
        'words: for w in 0..nw {
            let mut dead =
                unsafe { *self.free_mask.get_unchecked(w) & !*self.u_alive.get_unchecked(w) };
            let base = w << 6;
            while dead != 0 {
                let q = base + (dead.trailing_zeros() as usize);
                dead &= dead - 1;
                if q < n && !self.is_forbidden(q) {
                    if !self.block_site_and_queue_unit(code, q) {
                        pruned = true;
                        break 'words;
                    }
                    blocked_cnt += 1;
                }
            }
        }
        let had_unit = !self.s1_unit_q.is_empty();
        // `Cond S40-7b` + `Cond W14.3-1`: clear `s1_unit_q`/`s1_sat_q` UNCONDITIONALLY even on `Continue`!
        self.s1_unit_q.clear();
        self.s1_sat_q.clear();
        if pruned {
            return false;
        }
        if blocked_cnt > 0 {
            self.s1_need_full_scan = true;
            if !fast_gate || had_unit || (budget >= min_restart_budget && blocked_cnt >= 8) {
                self.s18_rearm = true;
                self.prep_restart = true;
                if ortho_b2av {
                    self.s18_avoid_b2 = self.d4_valid && self.d4_scratch.b2.len() >= code.n_words;
                }
            }
        }
        true
    }

    #[inline(always)]
    fn a11_enter_sat0(&mut self, code: &CsrCode, g: usize) {
        let w = unsafe { *code.a11_wt.get_unchecked(g) } as usize;
        let row = unsafe { code.a11_gr8.get_unchecked(g) };
        let mut mask = 0u8;
        for pos in 0..w {
            let u = row[pos] as usize;
            if !self.selected.get(u) {
                mask |= 1u8 << pos;
                unsafe {
                    let cnt = self.a11_sat0_site_cnt.get_unchecked_mut(u);
                    let old_c = *cnt;
                    *cnt = old_c + 1;
                    if old_c == 0 {
                        *self.a11_sat0_sites_mask.get_unchecked_mut(u >> 6) |= 1u64 << (u & 63);
                    }
                }
            }
        }
        unsafe {
            *self.a11_sat0_mask.get_unchecked_mut(g) = mask;
        }
    }

    #[inline(always)]
    fn a11_leave_sat0(&mut self, code: &CsrCode, g: usize) {
        // `Cond W9-A2-8c`: iterate strictly over set bits of `a11_sat0_mask[g]` before zeroing it!
        let mut mask = unsafe { *self.a11_sat0_mask.get_unchecked(g) };
        if mask != 0 {
            unsafe {
                *self.a11_sat0_mask.get_unchecked_mut(g) = 0;
            }
            let row = unsafe { code.a11_gr8.get_unchecked(g) };
            while mask != 0 {
                let pos = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let u = row[pos] as usize;
                unsafe {
                    let cnt = self.a11_sat0_site_cnt.get_unchecked_mut(u);
                    let new_c = *cnt - 1;
                    *cnt = new_c;
                    if new_c == 0 {
                        *self.a11_sat0_sites_mask.get_unchecked_mut(u >> 6) &=
                            !(1u64 << (u & 63));
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn a11_on_flip_add(&mut self, code: &CsrCode, site: usize) {
        for &g_u16 in code.a11_vg(site) {
            let g = g_u16 as usize;
            let (old, new, w) = unsafe {
                let p = self.a11_ov.get_unchecked_mut(g);
                let old = *p;
                let new = old + 1;
                *p = new;
                (old, new, *code.a11_wt.get_unchecked(g))
            };
            if (w & 1) == 0 {
                let half = w >> 1;
                if old == half {
                    self.a11_leave_sat0(code, g);
                } else if new == half {
                    self.a11_enter_sat0(code, g);
                }
            }
        }
    }

    #[inline(always)]
    fn a11_on_flip_remove(&mut self, code: &CsrCode, site: usize) {
        for &g_u16 in code.a11_vg(site) {
            let g = g_u16 as usize;
            let (old, new, w) = unsafe {
                let p = self.a11_ov.get_unchecked_mut(g);
                let old = *p;
                let new = old - 1;
                *p = new;
                (old, new, *code.a11_wt.get_unchecked(g))
            };
            if (w & 1) == 0 {
                let half = w >> 1;
                if old == half {
                    self.a11_leave_sat0(code, g);
                } else if new == half {
                    self.a11_enter_sat0(code, g);
                }
            }
        }
    }

    /// Select qubit `site` (`x_site: 0 -> 1`) using zero-chase signed stabilizer slack.
    #[inline(always)]
    pub fn flip_add(&mut self, code: &CsrCode, site: usize, use_coset: bool) {
        self.selected.toggle(site);
        self.selected_list.push(site as u32);
        // `Cond W9-A2-8c`: strictly AFTER `self.selected` mutation!
        if code.a11_active {
            self.a11_on_flip_add(code, site);
        }
        if code.w25_strict.active {
            for &g_u16 in code.w25_strict.vg(site) {
                unsafe {
                    *self.raw_stab_ov.get_unchecked_mut(g_u16 as usize) += 1;
                }
            }
        }
        if code.a11_tri_sat_active && self.a11_tri_ov.len() >= code.a11_tri_wt.len() {
            for &ti_u16 in code.a11_tri_vg(site) {
                unsafe {
                    *self.a11_tri_ov.get_unchecked_mut(ti_u16 as usize) += 1;
                }
            }
        }
        if code.w28_comp.active {
            let mut tight = self.w28_comp_tight;
            let rem = &mut self.w28_comp_rem;
            let mut hit_comp = false;
            for &ri_u16 in code.w28_comp.vg(site) {
                unsafe {
                    let r = rem.get_unchecked_mut(ri_u16 as usize);
                    *r -= 1;
                    tight += i32::from(*r == 0);
                    if *r <= 0 {
                        hit_comp = true;
                    }
                }
            }
            self.w28_comp_tight = tight;
            if hit_comp {
                self.prefix_dep_events = self.prefix_dep_events.saturating_add(1);
            }
        }
        self.syn_hash ^= unsafe { *code.col_syn_hash.get_unchecked(site) };
        if code.a9_active {
            let cb = unsafe { *code.a9_block_of.get_unchecked(site) };
            if cb != 0xFF {
                self.blk_syn ^= 1u64 << cb;
            }
        }
        if code.s87_active {
            let g = unsafe { *code.s87_group_of.get_unchecked(site) };
            if g < 32 {
                self.s87_syn ^= 1u32 << g;
            }
        }
        if let Some(f) = code.w29_fib64.as_deref() {
            self.fib64_syn ^= 1u64 << f.of[site];
        }
        let syn = &mut self.syndrome;
        let mut sw = self.sw;
        let use_ne = code.m_words <= 64;
        let use_ne_wide = !use_ne && code.m_words <= 512;
        let mut syn_ne = self.syn_nonempty;
        let mut syn_ne_w = self.syn_ne_wide;
        let mut syn_ne_hi = self.syn_ne_wide_hi;
        macro_rules! flip_syn_row {
            ($row:ident) => {{
                let w = $row >> 6;
                let bit = 1u64 << ($row & 63);
                let word = unsafe { syn.get_unchecked_mut(w) };
                let old_w = *word;
                let new_w = old_w ^ bit;
                *word = new_w;
                sw += if (old_w & bit) != 0 { -1 } else { 1 };
                if use_ne {
                    let wbit = 1u64 << w;
                    syn_ne = if new_w != 0 {
                        syn_ne | wbit
                    } else {
                        syn_ne & !wbit
                    };
                } else if use_ne_wide {
                    let hi = w >> 6;
                    let wbit = 1u64 << (w & 63);
                    let slot = unsafe { syn_ne_w.get_unchecked_mut(hi) };
                    let new_slot = if new_w != 0 {
                        *slot | wbit
                    } else {
                        *slot & !wbit
                    };
                    *slot = new_slot;
                    let hbit = 1u8 << hi;
                    syn_ne_hi = if new_slot != 0 {
                        syn_ne_hi | hbit
                    } else {
                        syn_ne_hi & !hbit
                    };
                }
            }};
        }
        if code.single_word_checks {
            for &packed in code.vc_packed(site) {
                let row = (packed >> 6) as usize;
                flip_syn_row!(row);
            }
        } else {
            for &row_u32 in code.vc(site) {
                let row = row_u32 as usize;
                flip_syn_row!(row);
            }
        }
        self.sw = sw;
        self.syn_nonempty = syn_ne;
        if use_ne_wide {
            self.syn_ne_wide = syn_ne_w;
            self.syn_ne_wide_hi = syn_ne_hi;
        }
        if use_coset {
            let mut bad = self.bad;
            let mut hit_coset = false;
            let mut hit_rows = [0u32; 5];
            let mut n_hit = 0usize;
            if code.has_slack_i8 {
                let slack = &mut self.stab_slack_i8;
                for &row_u32 in code.vg(site) {
                    unsafe {
                        let sl = slack.get_unchecked_mut(row_u32 as usize);
                        *sl -= 1;
                        bad += i32::from(*sl == -1);
                        if *sl <= 0 {
                            hit_coset = true;
                            if n_hit < 5 {
                                hit_rows[n_hit] = row_u32;
                                n_hit += 1;
                            }
                        }
                    }
                }
            } else {
                let slack = &mut self.stab_slack;
                for &row_u32 in code.vg(site) {
                    unsafe {
                        let sl = slack.get_unchecked_mut(row_u32 as usize);
                        *sl -= 1;
                        bad += i32::from(*sl == -1);
                        if *sl <= 0 {
                            hit_coset = true;
                            if n_hit < 5 {
                                hit_rows[n_hit] = row_u32;
                                n_hit += 1;
                            }
                        }
                    }
                }
            }
            self.bad = bad;
            if hit_coset {
                self.prefix_dep_events = self.prefix_dep_events.saturating_add(1);
                self.w33_coset_events = self.w33_coset_events.saturating_add(1);
                if let Some(ref mut ng) = self.w33_dagnogood {
                    if n_hit > 4 {
                        ng.log_tight_stab(usize::MAX);
                    } else {
                        for &r in &hit_rows[..n_hit] {
                            ng.log_tight_stab(r as usize);
                        }
                    }
                }
            }
        }
    }

    /// Deselect qubit `site` (`x_site: 1 -> 0`) using zero-chase signed stabilizer slack.
    #[inline(always)]
    pub fn flip_remove(&mut self, code: &CsrCode, site: usize, use_coset: bool) {
        self.selected.toggle(site);
        let popped = self.selected_list.pop();
        debug_assert_eq!(popped, Some(site as u32));
        // `Cond W9-A2-8c`: strictly AFTER `self.selected` mutation!
        if code.a11_active {
            self.a11_on_flip_remove(code, site);
        }
        if code.w25_strict.active {
            for &g_u16 in code.w25_strict.vg(site) {
                unsafe {
                    *self.raw_stab_ov.get_unchecked_mut(g_u16 as usize) -= 1;
                }
            }
        }
        if code.a11_tri_sat_active && self.a11_tri_ov.len() >= code.a11_tri_wt.len() {
            for &ti_u16 in code.a11_tri_vg(site) {
                unsafe {
                    *self.a11_tri_ov.get_unchecked_mut(ti_u16 as usize) -= 1;
                }
            }
        }
        if code.w28_comp.active {
            let mut tight = self.w28_comp_tight;
            let rem = &mut self.w28_comp_rem;
            for &ri_u16 in code.w28_comp.vg(site) {
                unsafe {
                    let r = rem.get_unchecked_mut(ri_u16 as usize);
                    tight -= i32::from(*r == 0);
                    *r += 1;
                }
            }
            self.w28_comp_tight = tight;
        }
        self.syn_hash ^= unsafe { *code.col_syn_hash.get_unchecked(site) };
        if code.a9_active {
            let cb = unsafe { *code.a9_block_of.get_unchecked(site) };
            if cb != 0xFF {
                self.blk_syn ^= 1u64 << cb;
            }
        }
        if code.s87_active {
            let g = unsafe { *code.s87_group_of.get_unchecked(site) };
            if g < 32 {
                self.s87_syn ^= 1u32 << g;
            }
        }
        if let Some(f) = code.w29_fib64.as_deref() {
            self.fib64_syn ^= 1u64 << f.of[site];
        }
        let syn = &mut self.syndrome;
        let mut sw = self.sw;
        let use_ne = code.m_words <= 64;
        let use_ne_wide = !use_ne && code.m_words <= 512;
        let mut syn_ne = self.syn_nonempty;
        let mut syn_ne_w = self.syn_ne_wide;
        let mut syn_ne_hi = self.syn_ne_wide_hi;
        macro_rules! flip_syn_row_rm {
            ($row:ident) => {{
                let w = $row >> 6;
                let bit = 1u64 << ($row & 63);
                let word = unsafe { syn.get_unchecked_mut(w) };
                let old_w = *word;
                let new_w = old_w ^ bit;
                *word = new_w;
                sw += if (old_w & bit) != 0 { -1 } else { 1 };
                if use_ne {
                    let wbit = 1u64 << w;
                    syn_ne = if new_w != 0 {
                        syn_ne | wbit
                    } else {
                        syn_ne & !wbit
                    };
                } else if use_ne_wide {
                    let hi = w >> 6;
                    let wbit = 1u64 << (w & 63);
                    let slot = unsafe { syn_ne_w.get_unchecked_mut(hi) };
                    let new_slot = if new_w != 0 {
                        *slot | wbit
                    } else {
                        *slot & !wbit
                    };
                    *slot = new_slot;
                    let hbit = 1u8 << hi;
                    syn_ne_hi = if new_slot != 0 {
                        syn_ne_hi | hbit
                    } else {
                        syn_ne_hi & !hbit
                    };
                }
            }};
        }
        if code.single_word_checks {
            for &packed in code.vc_packed(site) {
                let row = (packed >> 6) as usize;
                flip_syn_row_rm!(row);
            }
        } else {
            for &row_u32 in code.vc(site) {
                let row = row_u32 as usize;
                flip_syn_row_rm!(row);
            }
        }
        self.sw = sw;
        self.syn_nonempty = syn_ne;
        if use_ne_wide {
            self.syn_ne_wide = syn_ne_w;
            self.syn_ne_wide_hi = syn_ne_hi;
        }
        if use_coset {
            let mut bad = self.bad;
            if code.has_slack_i8 {
                let slack = &mut self.stab_slack_i8;
                for &row_u32 in code.vg(site) {
                    unsafe {
                        let sl = slack.get_unchecked_mut(row_u32 as usize);
                        bad -= i32::from(*sl == -1);
                        *sl += 1;
                    }
                }
            } else {
                let slack = &mut self.stab_slack;
                for &row_u32 in code.vg(site) {
                    unsafe {
                        let sl = slack.get_unchecked_mut(row_u32 as usize);
                        bad -= i32::from(*sl == -1);
                        *sl += 1;
                    }
                }
            }
            self.bad = bad;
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
    fn block_site_and_queue_unit_restores_available_exact_on_dead_check() {
        // Site 0 lies in 3 checks: c0 = {0,1}, c1 = {0,2}, c2 = {0,3}.
        // Make c0 unsatisfied and block site 1 so c0 has only site 0 left.
        // Calling `block_site_and_queue_unit(0)` triggers `dead = true` on c0 (first check!),
        // yet MUST still XOR c1 and c2 so `unblock_to` restores every check bit-exact!
        let prob = SectorProblem {
            label: "unit_block_restore".to_string(),
            sector: Sector::Z,
            n: 4,
            checks: vec![
                BitVec::from_support(4, &[0, 1]).unwrap(),
                BitVec::from_support(4, &[0, 2]).unwrap(),
                BitVec::from_support(4, &[0, 3]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).expect("valid CsrCode");
        let mut state = SearchState::new(&code, 4);

        state.block_site(&code, 1);
        state.flip_add(&code, 1, false);
        assert!(state.unsatisfied(0));
        assert_eq!(state.avail_word(&code, 0), 0b01);
        assert_eq!(state.avail_word(&code, 1), 0b11);
        assert_eq!(state.avail_word(&code, 2), 0b11);

        let before_avail: Vec<u64> = (0..3).map(|r| state.avail_word(&code, r)).collect();
        let before_free = state.free_mask.clone();
        let mark = state.trail_mark();

        let alive = state.block_site_and_queue_unit(&code, 0);
        assert!(!alive, "blocking last site of unsat check c0 must return false");
        assert_eq!(state.avail_word(&code, 0), 0b00);
        assert_eq!(state.avail_word(&code, 1), 0b10, "c1 must still be XORed before returning");
        assert_eq!(state.avail_word(&code, 2), 0b10, "c2 must still be XORed before returning");

        state.unblock_to(&code, mark);
        let after_avail: Vec<u64> = (0..3).map(|r| state.avail_word(&code, r)).collect();
        assert_eq!(after_avail, before_avail, "available[] must be 100% restored on unblock_to");
        assert_eq!(state.free_mask, before_free, "free_mask must be 100% restored on unblock_to");
    }

    #[test]
    fn sync_stabilizer_derived_refreshes_compact_tables() {
        let prob = SectorProblem {
            label: "sync_stab".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: vec![BitVec::from_support(6, &[0, 1]).unwrap()],
            stabilizers: vec![
                BitVec::from_support(6, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(6, &[2, 3, 4, 5]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let mut code = CsrCode::from_sector_problem(&prob).expect("valid CsrCode");
        assert!(code.has_avail_u8);
        assert_eq!(code.max_stab_wt, 4);
        // Simulate S2 dropping row 0 and shrinking row 1 to support [3, 4, 5] with tau = 1.
        code.g = 1;
        code.gr_off = vec![0, 3];
        code.gr_cols = vec![3, 4, 5];
        code.stab_init_slack = vec![1];
        code.vg_off = vec![0, 0, 0, 0, 1, 2, 3];
        code.vg_rows = vec![0, 0, 0];
        code.sync_stabilizer_derived();
        assert_eq!(code.max_stab_wt, 3);
        assert!(!code.has_slack_i8, "g < 512 keeps i16 slack");
        assert!(code.stab_init_slack_i8.is_empty());
        assert_eq!(code.min_stab_slack, 0);
    }

    #[test]
    fn w5_n2a_syn_ne_wide_exact_sync_across_m_words() {
        // Construct a code with m = 5,184 (m_words = 81 > 64, <= 512) and verify `syn_ne_wide` +
        // `syn_ne_wide_hi` stay bit-for-bit synchronized with `syndrome[0..m_words]` across
        // flip_add, flip_remove, a3::flip_syndrome_only, and reset!
        let n = 64usize;
        let m = 5184usize;
        let mut checks = Vec::with_capacity(m);
        for r in 0..m {
            let a = r % n;
            let b = (r + 1 + (r / n) % (n - 1)) % n;
            let mut sup = vec![a, b];
            sup.sort_unstable();
            sup.dedup();
            checks.push(BitVec::from_support(n, &sup).unwrap());
        }
        let prob = SectorProblem {
            label: "syn_ne_wide_5184".into(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        assert_eq!(code.m_words, 81);
        let mut state = SearchState::new(&code, 16);

        let verify_sync = |st: &SearchState| {
            let mut expected = Vec::new();
            for (wi, &w) in st.syndrome.iter().enumerate() {
                if w != 0 {
                    expected.push(wi);
                }
            }
            let mut actual = Vec::new();
            let mut hm = st.syn_ne_wide_hi;
            while hm != 0 {
                let hi = hm.trailing_zeros() as usize;
                hm &= hm - 1;
                let mut lo = st.syn_ne_wide[hi];
                assert_ne!(lo, 0, "syn_ne_wide_hi bit set for empty group {hi}");
                while lo != 0 {
                    let wi = (hi << 6) + (lo.trailing_zeros() as usize);
                    lo &= lo - 1;
                    actual.push(wi);
                }
            }
            assert_eq!(actual, expected, "syn_ne_wide ascending list mismatch");
        };

        verify_sync(&state);
        for &u in &[0usize, 7, 19, 31, 63] {
            state.flip_add(&code, u, false);
            verify_sync(&state);
        }
        crate::protocols::a3::flip_syndrome_only(&code, &mut state, 12);
        verify_sync(&state);
        crate::protocols::a3::flip_syndrome_only(&code, &mut state, 12);
        verify_sync(&state);
        for &u in &[63usize, 31, 19] {
            state.flip_remove(&code, u, false);
            verify_sync(&state);
        }
        state.reset(&code);
        verify_sync(&state);
        assert_eq!(state.syn_ne_wide_hi, 0);
        assert_eq!(state.syn_ne_wide, [0u64; 8]);
    }

    #[test]
    fn w5_n2b_dirty_mask_576_covers_word_512_sentinel_and_ops() {
        let mut a = DirtyMask::ZERO;
        let mut b = DirtyMask::ZERO;
        for &w in &[0usize, 63, 64, 143, 255, 511, 512, 575] {
            a.mark(w);
        }
        for &w in &[63usize, 143, 512] {
            b.mark(w);
        }
        let mut diff = Vec::new();
        a.for_each_and_not_word(&b, |w| diff.push(w));
        assert_eq!(diff, vec![0, 64, 255, 511, 575]);

        let mut inter = a;
        inter.and_assign(&b);
        let mut inter_v = Vec::new();
        inter.for_each_word(|w| inter_v.push(w));
        assert_eq!(inter_v, vec![63, 143, 512]);

        let mut u = b;
        u.union_assign(&a);
        let mut u_v = Vec::new();
        u.for_each_word(|w| u_v.push(w));
        assert_eq!(u_v, vec![0, 63, 64, 143, 255, 511, 512, 575]);

        u.clear_all();
        assert_eq!(u, DirtyMask::ZERO);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn w6_seal0_dirty_mask_mark_576_panics() {
        let mut d = DirtyMask::ZERO;
        d.mark(DIRTY_MASK_MAX_WORDS);
    }

    #[test]
    fn w6_seal0_padded_bitboard_widths_513_576_577() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;
        let mk = |n: usize| -> CsrCode {
            let prob = SectorProblem {
                label: format!("bw_{n}"),
                sector: Sector::Z,
                n,
                checks: vec![BitVec::from_support(n, &[0, n - 1]).unwrap()],
                stabilizers: Vec::new(),
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: Vec::new(),
            };
            CsrCode::from_sector_problem(&prob).unwrap()
        };
        let c32768 = mk(32_768);
        assert_eq!(c32768.bitboard_words, 513);
        assert!(c32768.bitboard_words <= DIRTY_MASK_MAX_WORDS);
        let c36863 = mk(36_863);
        assert_eq!(c36863.bitboard_words, 576);
        assert!(c36863.bitboard_words <= DIRTY_MASK_MAX_WORDS);
        let c36864 = mk(36_864);
        assert_eq!(c36864.bitboard_words, 577);
        assert!(c36864.bitboard_words > DIRTY_MASK_MAX_WORDS);
    }
}
