#![forbid(unsafe_code)]

//! Wave 35 Unified `CsrCode` <-> `SearchState` Runtime Bridge (`w35_bounds_bridge.rs`).
//!
//! Provides a clean, strictly node-monotonic (`nodes <= CLEAN`, zero destructive `prep_restart`),
//! zero-`unsafe` façade over Wave-2/Wave-3 bounds engines (`w35_bounds_dualbank`,
//! `w35_bounds_autcoset`, `w35_bounds_mitm_table`, `w35_bounds_cdcl_xor`) so `@impl-kernel`
//! can invoke all bounds modules from `p0.rs` / `parallel.rs` / `tier_controller.rs` with a
//! minimal hook and zero code duplication.

use serde::{Deserialize, Serialize};

use crate::csr::CsrCode;
use crate::prep_cache::{
    w35_bounds_autcoset as aut, w35_bounds_box_dual as box_dual,
    w35_bounds_box_dual512 as box_dual512, w35_bounds_cdcl_xor as cdcl,
    w35_bounds_cg_twisted as cg_twisted, w35_bounds_cleanstrip as cleanstrip,
    w35_bounds_coker60 as coker60, w35_bounds_dualbank as dual,
    w35_bounds_graph_tjoin as graph_tjoin, w35_bounds_hypermoat as hypermoat,
    w35_bounds_local_tile as local_tile, w35_bounds_mitm_table as mitm,
    w35_bounds_orbit_parity as orbit_parity, w35_bounds_qmitm as qmitm,
    w35_bounds_rc_cascade as rc_cascade, w35_bounds_spd60 as spd60, CodeFingerprint, PrepCache,
};
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{SearchState, Witness};

/// Domain-preservation policy for Pillar-2 symmetry/coset pruning (`#53` + Wave-7 `W7-B`).
/// When `required_fixed_site` is `Some(anchor)`, only permutations fixing `anchor` and
/// stabilizer translations disjoint from `anchor` are admitted. When `fixed_zero_words` is
/// non-empty (e.g. an A5 stripe's `root_blocked_prefix`), also requires `g(F) == F` and
/// translations/witnesses disjoint from `F`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AnchoredDomain {
    pub required_fixed_site: Option<u32>,
}

/// Extended domain predicate carrying both fixed anchor AND physical fixed-zero stripe mask `F`.
#[derive(Clone, Copy, Debug)]
pub struct AnchoredStripeDomain<'a> {
    pub required_fixed_site: Option<u32>,
    pub fixed_zero_words: &'a [u64],
}

impl<'a> AnchoredStripeDomain<'a> {
    #[inline]
    fn bit_in_f(&self, site: usize) -> bool {
        ((self.fixed_zero_words.get(site >> 6).copied().unwrap_or(0) >> (site & 63)) & 1) != 0
    }
}

impl<'a> aut::PublicDomain for AnchoredStripeDomain<'a> {
    fn preserves_perm(&self, perm: &[u32]) -> bool {
        if let Some(a) = self.required_fixed_site {
            if perm.get(a as usize) != Some(&a) {
                return false;
            }
        }
        if !self.fixed_zero_words.is_empty() {
            for (wi, &word0) in self.fixed_zero_words.iter().enumerate() {
                let mut w = word0;
                let base = wi << 6;
                while w != 0 {
                    let i = base + (w.trailing_zeros() as usize);
                    w &= w - 1;
                    let Some(&img) = perm.get(i) else {
                        return false;
                    };
                    if !self.bit_in_f(img as usize) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn preserves_translation(&self, support: &[u32]) -> bool {
        if let Some(a) = self.required_fixed_site {
            if support.binary_search(&a).is_ok() {
                return false;
            }
        }
        if !self.fixed_zero_words.is_empty() {
            for &s in support {
                if self.bit_in_f(s as usize) {
                    return false;
                }
            }
        }
        true
    }

    fn accepts_witness(&self, physical: &[u32]) -> bool {
        if let Some(a) = self.required_fixed_site {
            if physical.binary_search(&a).is_err() {
                return false;
            }
        }
        if !self.fixed_zero_words.is_empty() {
            for &s in physical {
                if self.bit_in_f(s as usize) {
                    return false;
                }
            }
        }
        true
    }
}

impl aut::PublicDomain for AnchoredDomain {
    fn preserves_perm(&self, perm: &[u32]) -> bool {
        match self.required_fixed_site {
            Some(a) => perm.get(a as usize) == Some(&a),
            None => true,
        }
    }

    fn preserves_translation(&self, support: &[u32]) -> bool {
        match self.required_fixed_site {
            Some(a) => support.binary_search(&a).is_err(),
            None => true,
        }
    }

    fn accepts_witness(&self, physical: &[u32]) -> bool {
        match self.required_fixed_site {
            Some(a) => physical.binary_search(&a).is_ok(),
            None => true,
        }
    }
}

/// Configuration controlling which Wave-35 bounds engines fire in `probe_w35_bounds_post_dual`.
#[derive(Clone, Debug)]
pub struct W35BoundsConfig {
    pub enable_cg_bank: bool,
    pub enable_hypermoat: bool,
    pub hypermoat_max_absorbs: usize,
    pub hypermoat_max_gap4: usize,
    pub hypermoat_max_budget: usize,
    /// Allow `F2-HyperMoat` to publish strengthened `D4` & `u_alive` back to `SearchState`.
    pub hypermoat_allow_d4_writeback: bool,
    pub enable_graph_tjoin: bool,
    pub graph_tjoin_max_gap4: usize,
    pub graph_tjoin_max_budget: usize,
    pub graph_tjoin_max_graphs: usize,
    pub graph_tjoin_blossom_max_wt: usize,
    pub enable_local_tile: bool,
    pub local_tile_max_gap4: usize,
    pub enable_qmitm: bool,
    pub qmitm_max_budget: usize,
    pub enable_prefix_dom: bool,
    pub prefix_dom_min_wt: usize,
    pub enable_pack_k_mitm: bool,
    pub pack_k_max_probes: usize,
    /// Certified sector-bound exclusion floor (`Theorem 2.3`, default `NONE` = never guessed).
    pub exclusion_floor: qmitm::ExclusionFloor,
    /// Explicit opt-in certifying the public request covers the full unrestricted domain (`#60`).
    pub unrestricted_public_domain: bool,
    /// Conservative default `true`: disables global-dominance `Prefix-Dom` when exact witness trace is required.
    pub requires_original_witness_trace: bool,
    pub enable_a2_full_live: bool,
    pub a2_max_budget: usize,
    pub enable_coset_12: bool,
    /// Wave-7 (`W7-B`): enable certified full-child-cube `Aut-Ply` (`wt in 1..=aut_ply_max_wt`).
    pub enable_aut_ply: bool,
    pub aut_ply_max_wt: usize,
    /// Wave-7 (`W7-A`/`W7-B`): `true` when the complete shard/sector union certifies the verdict
    /// (required for strict-weight `Prefix-Dom` and `Aut-Ply` across sharded runs!).
    pub complete_union_verdict: bool,
    /// Optional fixed anchor site for anchored/restricted sectors (`None` = unrestricted).
    pub domain_fixed_anchor: Option<u32>,
    pub enable_cdcl_leaf: bool,
    pub cdcl_max_budget: usize,
    pub cdcl_max_live: usize,
    pub cdcl_limits: cdcl::CdclLimits,
    /// Wave-9/10 (`#144`/`#145`/`#176`): enable `CleanStrip-Dual v2` Q12 bound
    /// (`0=Off, 1=SubproblemV, 2=SubproblemH, 3=SubproblemHThin, 4=SubproblemHRem`).
    pub enable_cleanstrip: bool,
    pub cleanstrip_sector: u8,
    /// Wave-10 (`#176`): enable native `Q = 60` `M1(1b)` + Deep-SPD + `F2-HyperMoat(Q=60)` +
    /// lossless `Q=60 -> Q=12` handoff into `CleanStrip-Dual v2`.
    pub enable_spd60: bool,
    pub spd60_params: spd60::Spd60Params,
    /// Wave-10.2 (`#174` §3 / `#186`): enable Stage-2 certified Box-Constrained Cutting-Plane
    /// Dual Simplex (`C19-BF-DSIMPLEX + NEON-C19-RC-CASCADE`, default `false`, opt-in `+w35boxdual`).
    pub enable_box_dual: bool,
    pub box_dual_max_rounds: usize,
    pub box_dual_max_pivots: usize,
    pub box_dual_max_gap4: i64,
    pub box_dual_min_budget: usize,
    /// Wave-12 `#276` top-ply gate: maximum prefix weight `wt` allowed to invoke online `BoxDual` LP (default `4`).
    pub box_dual_max_wt: usize,
    pub box_dual_max_live: usize,
    /// Wave-10.2b Pillar A (`#209`/`#210`): enable Stage-1 `NEON19` `Q=60` Coker Engine
    /// (`EXACT-D` + `PEEL-1/2` + gap-gated `S3` + `HighNull-FiberDual` + tight-gap `NEON19-MB`).
    pub enable_coker60: bool,
    pub coker60_params: coker60::Coker60Params,
    /// Wave-10.2b Pillar B (`#209`/`#210`): enable Stage-2 `NEON-C19-RC-WRREF` + `NEON19-5` `Q=1024`
    /// Bridge + `NEON-C19-RC-BRANCH` on `BoxDual` survivors (requires `enable_box_dual`).
    pub enable_rc_cascade: bool,
    pub q1024_bridge_params: rc_cascade::Q1024BridgeParams,
    /// Wave-12B Lever #1 (`W35BD512`, `#282`): enable `< 1 us` offline-mined 512-lane dual bank
    /// whenever `code_prep.bin` carries a certified `DualCokerBank` v2 section (0-cost no-op if absent!).
    pub enable_box_dual512: bool,
    /// Wave-12C Lever #2 (`NEON-W12-ORBIT-PARITY`, `W35ORB01`, `#298`): enable `< 0.2–1.5 us`
    /// `G`-equivariant multi-tier orbit-parity dual bound (default `false`, opt-in `+w35orbitparity`).
    pub enable_orbit_parity: bool,
    /// Wave 36 `[CODE-W3A-1]`: resolved ISA level for `--force-isa`-pure SIMD popcnt inside bounds.
    pub isa_level: crate::simd::IsaLevel,
}

impl Default for W35BoundsConfig {
    fn default() -> Self {
        Self {
            enable_cg_bank: true,
            enable_hypermoat: false,
            hypermoat_max_absorbs: 8,
            hypermoat_max_gap4: 24,
            hypermoat_max_budget: 16,
            hypermoat_allow_d4_writeback: true,
            enable_graph_tjoin: false,
            graph_tjoin_max_gap4: 16,
            graph_tjoin_max_budget: 10,
            graph_tjoin_max_graphs: 2,
            graph_tjoin_blossom_max_wt: 5,
            enable_local_tile: false,
            local_tile_max_gap4: 6,
            enable_qmitm: true,
            qmitm_max_budget: 6,
            enable_prefix_dom: false,
            prefix_dom_min_wt: 5,
            enable_pack_k_mitm: false,
            pack_k_max_probes: 256,
            exclusion_floor: qmitm::ExclusionFloor::NONE,
            unrestricted_public_domain: false,
            requires_original_witness_trace: true,
            enable_a2_full_live: true,
            a2_max_budget: 10,
            enable_coset_12: true,
            enable_aut_ply: false,
            aut_ply_max_wt: 4,
            // Conservative fail-closed default: caller (`p0.rs`) explicitly opts in when
            // running a verified complete-sector / complete-shard-union proof!
            complete_union_verdict: false,
            domain_fixed_anchor: None,
            enable_cdcl_leaf: false,
            cdcl_max_budget: 8,
            cdcl_max_live: 192,
            cdcl_limits: cdcl::CdclLimits {
                max_conflicts: 256,
                max_word_ops: 200_000,
                max_learned_bytes: 256 * 1024,
            },
            enable_cleanstrip: false,
            cleanstrip_sector: cleanstrip::CLEANSTRIP_SECTOR_OFF,
            enable_spd60: false,
            spd60_params: spd60::Spd60Params::tier1_default(),
            enable_box_dual: false,
            box_dual_max_rounds: 6,
            box_dual_max_pivots: 768,
            box_dual_max_gap4: 48,
            box_dual_min_budget: 20,
            box_dual_max_wt: 4,
            box_dual_max_live: 4096,
            enable_coker60: false,
            coker60_params: coker60::Coker60Params::default(),
            enable_rc_cascade: false,
            q1024_bridge_params: rc_cascade::Q1024BridgeParams::default(),
            enable_box_dual512: true,
            enable_orbit_parity: false,
            isa_level: crate::simd::IsaLevel::Scalar,
        }
    }
}

impl W35BoundsConfig {
    /// Recommended Wave-7 Tier-1 (`10–500 CPU-h`) preset (`#110`):
    /// Stage 1: `Aut-Ply` (`W7-B`) + Strict `Prefix-Dom` (`W7-A`) + Turbo `F2-HyperMoat` (`gap4<=32`)
    /// + Sparse `Local-Tile` D16 + `QMITM`/`Pack-k` (`CompactExact3`).
    /// Stage 2: `Graph-TJoin` DISABLED in Tier 1 (sheds `4.08M` dead calls / `+10–15 us/n`!).
    pub fn tier1_default() -> Self {
        Self {
            enable_hypermoat: true,
            hypermoat_max_absorbs: 6,
            hypermoat_max_gap4: 32,
            hypermoat_max_budget: 18,
            enable_graph_tjoin: false,
            graph_tjoin_max_gap4: 4,
            graph_tjoin_max_budget: 6,
            graph_tjoin_max_graphs: 2,
            graph_tjoin_blossom_max_wt: 5,
            // Wave-10D (`#159`/`#163`/`#176`): `local_tile` had `0 / 5.12M` prunes; disabled in defaults
            // (explicit `+w35tile` still works!).
            enable_local_tile: false,
            local_tile_max_gap4: 6,
            // Wave-8 (#127/#130/#131): OFF by default on Tier 1 (`Exact3` `|q|<=3` is subsumed
            // by 1+2-row SBP on w=6 codes & cannot hit w>=8 stabilizers; enable via `+w35prefixdom`
            // or ICC High-RAM `Exact4`!).
            enable_prefix_dom: false,
            prefix_dom_min_wt: 4,
            enable_qmitm: true,
            enable_pack_k_mitm: true,
            enable_aut_ply: true,
            aut_ply_max_wt: 4,
            enable_a2_full_live: false,
            enable_coset_12: false,
            enable_spd60: true,
            spd60_params: spd60::Spd60Params::tier1_default(),
            enable_coker60: true,
            ..Self::default()
        }
    }

    /// Recommended Wave-10 Tier-2 (`>= 500 CPU-h`) preset (`#130`/`#131`/`#176`):
    /// Deeper `Q=60` Deep-SPD + `F2-HyperMoat` (`10` absorbs), tight Stage-2 `Graph-TJoin` (`gap4 <= 4`),
    /// and bounded Stage-2 `CDCL-XOR` leaf closure (`local_tile` & `Prefix-Dom` OFF by default).
    pub fn tier2_default() -> Self {
        Self {
            enable_hypermoat: true,
            hypermoat_max_absorbs: 10,
            hypermoat_max_gap4: 32,
            hypermoat_max_budget: 20,
            enable_graph_tjoin: true,
            graph_tjoin_max_gap4: 4,
            graph_tjoin_max_budget: 6,
            graph_tjoin_max_graphs: 2,
            graph_tjoin_blossom_max_wt: 5,
            enable_local_tile: false,
            local_tile_max_gap4: 6,
            enable_prefix_dom: false,
            prefix_dom_min_wt: 4,
            enable_qmitm: true,
            enable_pack_k_mitm: true,
            enable_aut_ply: true,
            aut_ply_max_wt: 4,
            enable_a2_full_live: false,
            enable_coset_12: false,
            enable_cdcl_leaf: true,
            enable_spd60: true,
            spd60_params: spd60::Spd60Params::tier2_default(),
            enable_coker60: true,
            // Wave-11 `G8` (`#241`/`#243`): kept opt-in (`+w35boxdual`) until Stage-2 proves `>= 2x` wall win.
            enable_box_dual: false,
            enable_rc_cascade: true,
            ..Self::default()
        }
    }
}

/// Serializable per-engine `{calls, prunes}` telemetry snapshot for JSON output (`#90`/`#110`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct W35BoundsStats {
    pub cg_calls: u64,
    pub cg_prunes: u64,
    pub aut_ply_calls: u64,
    pub aut_ply_prunes: u64,
    pub hypermoat_calls: u64,
    pub hypermoat_prunes: u64,
    pub hypermoat_rc_locks: u64,
    pub graph_tjoin_calls: u64,
    pub graph_tjoin_prunes: u64,
    pub local_tile_calls: u64,
    pub local_tile_prunes: u64,
    pub prefix_dom_calls: u64,
    pub prefix_dom_prunes: u64,
    pub pack_k_calls: u64,
    pub pack_k_prunes: u64,
    pub pack_k_witnesses: u64,
    pub qmitm_calls: u64,
    pub qmitm_prunes: u64,
    pub qmitm_witnesses: u64,
    pub a2_calls: u64,
    pub a2_prunes: u64,
    pub coset12_calls: u64,
    pub coset12_prunes: u64,
    pub cdcl_calls: u64,
    pub cdcl_prunes: u64,
    pub cdcl_witnesses: u64,
    pub cleanstrip_calls: u64,
    pub cleanstrip_prunes: u64,
    pub cleanstrip_locks: u64,
    pub spd60_calls: u64,
    pub spd60_prunes: u64,
    pub spd60_locks: u64,
    pub box_dual_calls: u64,
    pub box_dual_prunes: u64,
    pub box_dual_locks: u64,
    pub box_dual_forced_restarts: u64,
    pub coker60_calls: u64,
    pub coker60_prunes: u64,
    pub coker60_s3_prunes: u64,
    pub rc_wrref_calls: u64,
    pub rc_wrref_prunes: u64,
    pub rc_wrref_locks: u64,
    pub q1024_bridge_calls: u64,
    pub q1024_bridge_prunes: u64,
    pub box_dual512_calls: u64,
    pub box_dual512_prunes: u64,
    pub box_dual512_locks: u64,
    pub box_dual512_tights: u64,
    pub orbit_parity_calls: u64,
    pub orbit_parity_prunes: u64,
    pub orbit_parity_d2slack_prunes: u64,
    pub orbit_parity_locks: u64,
}

impl W35BoundsStats {
    pub fn merge(&mut self, other: &Self) {
        self.cg_calls = self.cg_calls.saturating_add(other.cg_calls);
        self.cg_prunes = self.cg_prunes.saturating_add(other.cg_prunes);
        self.aut_ply_calls = self.aut_ply_calls.saturating_add(other.aut_ply_calls);
        self.aut_ply_prunes = self.aut_ply_prunes.saturating_add(other.aut_ply_prunes);
        self.hypermoat_calls = self.hypermoat_calls.saturating_add(other.hypermoat_calls);
        self.hypermoat_prunes = self.hypermoat_prunes.saturating_add(other.hypermoat_prunes);
        self.hypermoat_rc_locks = self.hypermoat_rc_locks.saturating_add(other.hypermoat_rc_locks);
        self.graph_tjoin_calls = self.graph_tjoin_calls.saturating_add(other.graph_tjoin_calls);
        self.graph_tjoin_prunes = self.graph_tjoin_prunes.saturating_add(other.graph_tjoin_prunes);
        self.local_tile_calls = self.local_tile_calls.saturating_add(other.local_tile_calls);
        self.local_tile_prunes = self.local_tile_prunes.saturating_add(other.local_tile_prunes);
        self.prefix_dom_calls = self.prefix_dom_calls.saturating_add(other.prefix_dom_calls);
        self.prefix_dom_prunes = self.prefix_dom_prunes.saturating_add(other.prefix_dom_prunes);
        self.pack_k_calls = self.pack_k_calls.saturating_add(other.pack_k_calls);
        self.pack_k_prunes = self.pack_k_prunes.saturating_add(other.pack_k_prunes);
        self.pack_k_witnesses = self.pack_k_witnesses.saturating_add(other.pack_k_witnesses);
        self.qmitm_calls = self.qmitm_calls.saturating_add(other.qmitm_calls);
        self.qmitm_prunes = self.qmitm_prunes.saturating_add(other.qmitm_prunes);
        self.qmitm_witnesses = self.qmitm_witnesses.saturating_add(other.qmitm_witnesses);
        self.a2_calls = self.a2_calls.saturating_add(other.a2_calls);
        self.a2_prunes = self.a2_prunes.saturating_add(other.a2_prunes);
        self.coset12_calls = self.coset12_calls.saturating_add(other.coset12_calls);
        self.coset12_prunes = self.coset12_prunes.saturating_add(other.coset12_prunes);
        self.cdcl_calls = self.cdcl_calls.saturating_add(other.cdcl_calls);
        self.cdcl_prunes = self.cdcl_prunes.saturating_add(other.cdcl_prunes);
        self.cdcl_witnesses = self.cdcl_witnesses.saturating_add(other.cdcl_witnesses);
        self.cleanstrip_calls = self.cleanstrip_calls.saturating_add(other.cleanstrip_calls);
        self.cleanstrip_prunes = self.cleanstrip_prunes.saturating_add(other.cleanstrip_prunes);
        self.cleanstrip_locks = self.cleanstrip_locks.saturating_add(other.cleanstrip_locks);
        self.spd60_calls = self.spd60_calls.saturating_add(other.spd60_calls);
        self.spd60_prunes = self.spd60_prunes.saturating_add(other.spd60_prunes);
        self.spd60_locks = self.spd60_locks.saturating_add(other.spd60_locks);
        self.box_dual_calls = self.box_dual_calls.saturating_add(other.box_dual_calls);
        self.box_dual_prunes = self.box_dual_prunes.saturating_add(other.box_dual_prunes);
        self.box_dual_locks = self.box_dual_locks.saturating_add(other.box_dual_locks);
        self.box_dual_forced_restarts = self
            .box_dual_forced_restarts
            .saturating_add(other.box_dual_forced_restarts);
        self.coker60_calls = self.coker60_calls.saturating_add(other.coker60_calls);
        self.coker60_prunes = self.coker60_prunes.saturating_add(other.coker60_prunes);
        self.coker60_s3_prunes = self.coker60_s3_prunes.saturating_add(other.coker60_s3_prunes);
        self.rc_wrref_calls = self.rc_wrref_calls.saturating_add(other.rc_wrref_calls);
        self.rc_wrref_prunes = self.rc_wrref_prunes.saturating_add(other.rc_wrref_prunes);
        self.rc_wrref_locks = self.rc_wrref_locks.saturating_add(other.rc_wrref_locks);
        self.q1024_bridge_calls = self.q1024_bridge_calls.saturating_add(other.q1024_bridge_calls);
        self.q1024_bridge_prunes = self.q1024_bridge_prunes.saturating_add(other.q1024_bridge_prunes);
        self.box_dual512_calls = self.box_dual512_calls.saturating_add(other.box_dual512_calls);
        self.box_dual512_prunes = self.box_dual512_prunes.saturating_add(other.box_dual512_prunes);
        self.box_dual512_locks = self.box_dual512_locks.saturating_add(other.box_dual512_locks);
        self.box_dual512_tights = self.box_dual512_tights.saturating_add(other.box_dual512_tights);
        self.orbit_parity_calls = self.orbit_parity_calls.saturating_add(other.orbit_parity_calls);
        self.orbit_parity_prunes = self.orbit_parity_prunes.saturating_add(other.orbit_parity_prunes);
        self.orbit_parity_d2slack_prunes = self
            .orbit_parity_d2slack_prunes
            .saturating_add(other.orbit_parity_d2slack_prunes);
        self.orbit_parity_locks = self.orbit_parity_locks.saturating_add(other.orbit_parity_locks);
    }

    pub fn is_zero(&self) -> bool {
        self.cg_calls == 0
            && self.aut_ply_calls == 0
            && self.hypermoat_calls == 0
            && self.graph_tjoin_calls == 0
            && self.local_tile_calls == 0
            && self.prefix_dom_calls == 0
            && self.pack_k_calls == 0
            && self.qmitm_calls == 0
            && self.a2_calls == 0
            && self.coset12_calls == 0
            && self.cdcl_calls == 0
            && self.cleanstrip_calls == 0
            && self.spd60_calls == 0
            && self.box_dual_calls == 0
            && self.coker60_calls == 0
            && self.rc_wrref_calls == 0
            && self.q1024_bridge_calls == 0
            && self.box_dual512_calls == 0
            && self.orbit_parity_calls == 0
    }
}

/// Owned, zero-trust certified Wave-3 `cg_dual` 512-bit CG/XOR dual bank bound to `code_fp`.
#[derive(Clone)]
pub struct CertifiedCgBank {
    code_fp: CodeFingerprint,
    d: u16,
    weights: Vec<[u16; 8]>,
    cuts: [Vec<Vec<u16>>; 8],
}

impl CertifiedCgBank {
    /// Certify `plan` directly against `code` via `cg_dual::Bank::certify`, computing
    /// `CodeFingerprint::from_csr(code)` internally so callers can NEVER pair code A's rows
    /// with code B's fingerprint (`#66` encapsulation).
    pub fn certify(
        code: &CsrCode,
        plan: cg_twisted::cg_dual::BankPlan,
    ) -> Result<Self, &'static str> {
        if code.n > u16::MAX as usize || code.m > u16::MAX as usize {
            return Err("cg_dual dimensions exceed u16");
        }
        let code_fp = CodeFingerprint::from_csr(code);
        let mut rows = Vec::with_capacity(code.m);
        for r in 0..code.m {
            let hr = code.hr(r);
            let mut v = Vec::with_capacity(hr.len());
            for &q in hr {
                if (q as usize) >= code.n {
                    return Err("cg_dual site id out of range");
                }
                v.push(u16::try_from(q).map_err(|_| "cg_dual site id exceeds u16")?);
            }
            v.sort_unstable();
            v.dedup();
            rows.push(v);
        }
        let mat = cg_twisted::cg_dual::Matrix::new(code.n, rows)?;
        let bank = cg_twisted::cg_dual::Bank::certify(
            &mat,
            plan,
            cg_twisted::cg_dual::Ops::SCALAR,
        )?;
        let p = bank.plan();
        Ok(Self {
            code_fp,
            d: p.d,
            weights: p.weights.clone(),
            cuts: p.cuts.clone(),
        })
    }

    pub fn d(&self) -> u16 {
        self.d
    }

    pub fn code_fingerprint(&self) -> &CodeFingerprint {
        &self.code_fp
    }

    /// Strictly syndrome-only certified lower-bound exceedance check against `remaining`.
    pub fn exceeds(&self, residual_words: &[u64], remaining: usize) -> bool {
        let d = u64::from(self.d);
        let half = d / 2;
        let limit = d.saturating_mul(remaining as u64);
        let bit_set = |r: usize| -> bool {
            ((residual_words.get(r >> 6).copied().unwrap_or(0) >> (r & 63)) & 1) != 0
        };
        for lane in 0..8 {
            let mut sum = 0u64;
            for (r, w) in self.weights.iter().enumerate() {
                if bit_set(r) {
                    sum = sum.saturating_add(u64::from(w[lane]));
                }
            }
            let mut odd_cuts = 0u64;
            for ids in &self.cuts[lane] {
                let mut parity = false;
                for &r in ids {
                    parity ^= bit_set(r as usize);
                }
                if parity {
                    odd_cuts += 1;
                }
            }
            if sum.saturating_add(half.saturating_mul(odd_cuts)) > limit {
                return true;
            }
        }
        false
    }
}

/// Immutable, thread-safe (`Send + Sync`) code-level preparation context built ONCE per `CsrCode`.
pub struct W35BoundsContext {
    code_fingerprint: CodeFingerprint,
    origin_arc: Option<std::sync::Arc<CsrCode>>,
    pub n: usize,
    pub m: usize,
    pub g: usize,
    pub dual_k: usize,
    pub anchor_site: usize,
    pub has_complete_logical: bool,
    pub h_rows: Vec<Vec<u64>>,
    pub g_rows: Vec<Vec<u64>>,
    pub l_rows: Vec<Vec<u64>>,
    pub h_cols: Vec<Vec<u64>>,
    pub l_cols: Vec<Vec<u64>>,
    pub h_supports: Vec<Vec<u32>>,
    pub ranked_coker_rows: Vec<u32>,
    pub aut_rows: Option<aut::SectorRows>,
    pub aut_order: Option<aut::S2>,
    pub translation_bank: Option<aut::TranslationBank>,
    pub bsgs_chain: Option<aut::BsgsChain>,
    qmitm_action: Option<qmitm::VerifiedQuotientAction>,
    cg_bank: Option<CertifiedCgBank>,
    graph_tjoin: Option<graph_tjoin::GraphCatalog>,
    local_tile: Option<local_tile::VerifiedTilePair>,
    isolated_roots: Vec<local_tile::IsolatedRootTile>,
    isolated_roots_by_row: Vec<Vec<u32>>,
    a2_frame: Option<dual::OwnedSectorFrame>,
    s2_site_rank: Vec<usize>,
    cleanstrip: Option<cleanstrip::CleanStripCatalog>,
    box_dual_bank: Option<box_dual::Bank2Row>,
    box_dual512: Option<box_dual512::BoxDual512Bank>,
    orbit_parity_wire: Option<(u8, Vec<u8>)>,
    expected_orb_bank_ids: Option<([u8; 32], [u8; 32])>,
    orbit_parity: Option<orbit_parity::OrbitParityBank>,
    coker_row_hashes: Vec<u64>,
}

/// Worker-local reusable scratch for zero-allocation steady-state probing.
#[derive(Default)]
pub struct W35BoundsScratch {
    pub selected: Vec<u64>,
    pub fixed_zero: Vec<u64>,
    pub effective_domain_f: Vec<u64>,
    pub live: Vec<u64>,
    pub syndrome: Vec<u64>,
    pub logical: Vec<u64>,
    pub qmitm_residual: Vec<usize>,
    pub qmitm_live: Vec<bool>,
    pub qmitm_forbidden: Vec<bool>,
    pub qmitm_already: Vec<bool>,
    pub prefix_sites_buf: Vec<usize>,
    pub prefix_dom_scratch: qmitm::PrefixDomScratch,
    pub pack_k_used_q: Vec<bool>,
    pub pack_k_odd_pool: Vec<usize>,
    pub pack_k_odd_ranges: Vec<(usize, usize, usize)>,
    pub pack_k_chosen_ranges: Vec<(usize, usize)>,
    pub hm_load: Vec<i16>,
    pub hm_scratch: hypermoat::HyperMoatScratch,
    pub last_moat_hint: Option<hypermoat::MoatHint>,
    pub gtj_scratch: Option<graph_tjoin::GraphScratch>,
    pub gtj_rc4: Vec<u16>,
    pub gtj_ranked: Vec<(usize, usize)>,
    pub tile_scratch: local_tile::TileProbeScratch,
    pub a2_scratch: dual::A2Scratch,
    pub aut_lex_scratch: aut::ChildCubeLexScratch,
    pub cdcl: cdcl::CdclScratch,
    pub cleanstrip_scratch: Option<cleanstrip::CleanStripScratch>,
    pub cleanstrip_seed_load: Vec<u8>,
    pub cleanstrip_selected: Vec<usize>,
    pub spd60_load: Vec<i16>,
    pub spd60_scratch: spd60::Spd60Scratch,
    pub box_dual_scratch: box_dual::BoxDualScratch,
    /// Wave-11 `G0`: zero-allocation flat-CSR arena for active `CleanStrip` cuts fed to `BoxDual`.
    pub box_dual_ext_arena: box_dual::ExternalHomCutArena,
    pub coker60_scratch: Option<Box<coker60::Coker60Scratch>>,
    pub rc_cascade_scratch: Option<Box<rc_cascade::RcCascadeScratch>>,
    pub box_dual512_scratch: box_dual512::BoxDual512Scratch,
    pub orbit_parity_scratch: orbit_parity::OrbitParityScratch,
    /// Reusable bitboard for `NEON-W12-SMIN-LOCK` global site mask (`0` steady-state allocs).
    pub smin_lock_mask: Vec<u64>,
    /// Last `Q=12` gap captured by `pre_s18` `CleanStrip`, consumed once by `post_s18` (`A6.1`).
    pub last_pre_s18_cs_gap12: Option<i64>,
    pub rc_u_glob: Vec<u32>,
    pub rc_u_vals: Vec<i128>,
    pub rc_d_pos: Vec<i128>,
    pub rc_r_neg: Vec<i128>,
    pub rc_branch_glob_to_u: Vec<i32>,
    /// Wave-10.2b `NEON-C19-RC-BRANCH` (`§2.4`) export for `p0.rs` (cleared on every `pre_s18`/`post_s18` call!).
    pub last_rc_branch_row: Option<usize>,
    pub last_rc_branch_sites: Vec<u32>,
    /// Wave-11 `G7` (`#243` Zero-Collision Contract): certified `rc_forced` (`x_j = 1`) sites exported
    /// to `p0.rs` for immediate trail restart (cleared at top of BOTH `pre_s18` & `post_s18`!).
    pub last_rc_forced_ones: Vec<usize>,
    pub last_rc_forced_hom: bool,
    pub last_rc_forced_pdep: bool,
    pub stats_cg_calls: u64,
    pub stats_cg_prunes: u64,
    pub stats_aut_ply_calls: u64,
    pub stats_aut_ply_prunes: u64,
    pub stats_hypermoat_calls: u64,
    pub stats_hypermoat_prunes: u64,
    pub stats_hypermoat_rc_locks: u64,
    pub stats_graph_tjoin_calls: u64,
    pub stats_graph_tjoin_prunes: u64,
    pub stats_local_tile_calls: u64,
    pub stats_local_tile_prunes: u64,
    pub stats_prefix_dom_calls: u64,
    pub stats_prefix_dom_prunes: u64,
    pub stats_pack_k_calls: u64,
    pub stats_pack_k_prunes: u64,
    pub stats_pack_k_witnesses: u64,
    pub stats_qmitm_calls: u64,
    pub stats_qmitm_prunes: u64,
    pub stats_qmitm_witnesses: u64,
    pub stats_a2_calls: u64,
    pub stats_a2_prunes: u64,
    pub stats_coset12_calls: u64,
    pub stats_coset12_prunes: u64,
    pub stats_cdcl_calls: u64,
    pub stats_cdcl_prunes: u64,
    pub stats_cdcl_witnesses: u64,
    pub stats_cleanstrip_calls: u64,
    pub stats_cleanstrip_prunes: u64,
    pub stats_cleanstrip_locks: u64,
    pub stats_spd60_calls: u64,
    pub stats_spd60_prunes: u64,
    pub stats_spd60_locks: u64,
    pub stats_box_dual_calls: u64,
    pub stats_box_dual_prunes: u64,
    pub stats_box_dual_locks: u64,
    pub stats_box_dual_forced_restarts: u64,
    pub stats_coker60_calls: u64,
    pub stats_coker60_prunes: u64,
    pub stats_coker60_s3_prunes: u64,
    pub stats_rc_wrref_calls: u64,
    pub stats_rc_wrref_prunes: u64,
    pub stats_rc_wrref_locks: u64,
    pub stats_q1024_bridge_calls: u64,
    pub stats_q1024_bridge_prunes: u64,
    pub stats_box_dual512_calls: u64,
    pub stats_box_dual512_prunes: u64,
    pub stats_box_dual512_locks: u64,
    pub stats_box_dual512_tights: u64,
    pub stats_orbit_parity_calls: u64,
    pub stats_orbit_parity_prunes: u64,
    pub stats_orbit_parity_d2slack_prunes: u64,
    pub stats_orbit_parity_locks: u64,
}

impl W35BoundsScratch {
    /// Snapshot per-engine `{calls, prunes}` telemetry for JSON emission (`#90`).
    pub fn stats(&self) -> W35BoundsStats {
        W35BoundsStats {
            cg_calls: self.stats_cg_calls,
            cg_prunes: self.stats_cg_prunes,
            aut_ply_calls: self.stats_aut_ply_calls,
            aut_ply_prunes: self.stats_aut_ply_prunes,
            hypermoat_calls: self.stats_hypermoat_calls,
            hypermoat_prunes: self.stats_hypermoat_prunes,
            hypermoat_rc_locks: self.stats_hypermoat_rc_locks,
            graph_tjoin_calls: self.stats_graph_tjoin_calls,
            graph_tjoin_prunes: self.stats_graph_tjoin_prunes,
            local_tile_calls: self.stats_local_tile_calls,
            local_tile_prunes: self.stats_local_tile_prunes,
            prefix_dom_calls: self.stats_prefix_dom_calls,
            prefix_dom_prunes: self.stats_prefix_dom_prunes,
            pack_k_calls: self.stats_pack_k_calls,
            pack_k_prunes: self.stats_pack_k_prunes,
            pack_k_witnesses: self.stats_pack_k_witnesses,
            qmitm_calls: self.stats_qmitm_calls,
            qmitm_prunes: self.stats_qmitm_prunes,
            qmitm_witnesses: self.stats_qmitm_witnesses,
            a2_calls: self.stats_a2_calls,
            a2_prunes: self.stats_a2_prunes,
            coset12_calls: self.stats_coset12_calls,
            coset12_prunes: self.stats_coset12_prunes,
            cdcl_calls: self.stats_cdcl_calls,
            cdcl_prunes: self.stats_cdcl_prunes,
            cdcl_witnesses: self.stats_cdcl_witnesses,
            cleanstrip_calls: self.stats_cleanstrip_calls,
            cleanstrip_prunes: self.stats_cleanstrip_prunes,
            cleanstrip_locks: self.stats_cleanstrip_locks,
            spd60_calls: self.stats_spd60_calls,
            spd60_prunes: self.stats_spd60_prunes,
            spd60_locks: self.stats_spd60_locks,
            box_dual_calls: self.stats_box_dual_calls,
            box_dual_prunes: self.stats_box_dual_prunes,
            box_dual_locks: self.stats_box_dual_locks,
            box_dual_forced_restarts: self.stats_box_dual_forced_restarts,
            coker60_calls: self.stats_coker60_calls,
            coker60_prunes: self.stats_coker60_prunes,
            coker60_s3_prunes: self.stats_coker60_s3_prunes,
            rc_wrref_calls: self.stats_rc_wrref_calls,
            rc_wrref_prunes: self.stats_rc_wrref_prunes,
            rc_wrref_locks: self.stats_rc_wrref_locks,
            q1024_bridge_calls: self.stats_q1024_bridge_calls,
            q1024_bridge_prunes: self.stats_q1024_bridge_prunes,
            box_dual512_calls: self.stats_box_dual512_calls,
            box_dual512_prunes: self.stats_box_dual512_prunes,
            box_dual512_locks: self.stats_box_dual512_locks,
            box_dual512_tights: self.stats_box_dual512_tights,
            orbit_parity_calls: self.stats_orbit_parity_calls,
            orbit_parity_prunes: self.stats_orbit_parity_prunes,
            orbit_parity_d2slack_prunes: self.stats_orbit_parity_d2slack_prunes,
            orbit_parity_locks: self.stats_orbit_parity_locks,
        }
    }
}

#[inline]
fn words_for(bits: usize) -> usize {
    bits.div_ceil(64)
}

#[inline]
fn mask_tail(words: &mut [u64], bits: usize) {
    let rem = bits & 63;
    if rem != 0 {
        if let Some(last) = words.last_mut() {
            *last &= (1u64 << rem) - 1;
        }
    }
}

impl W35BoundsContext {
    /// Build a verified `W35BoundsContext` from an `Arc<CsrCode>` (default `css_side = 0`).
    pub fn from_arc(code: std::sync::Arc<CsrCode>, prep: Option<&PrepCache>) -> Self {
        Self::from_arc_for_sector(code, 0, prep)
    }

    /// Build a verified `W35BoundsContext` from an `Arc<CsrCode>` for explicit `css_side` (`0=H_X, 1=H_Z`, `#75`).
    pub fn from_arc_for_sector(
        code: std::sync::Arc<CsrCode>,
        css_side: u8,
        prep: Option<&PrepCache>,
    ) -> Self {
        let mut ctx = Self::from_csr_for_sector(code.as_ref(), css_side, prep);
        ctx.origin_arc = Some(code);
        ctx
    }

    /// Build a verified `W35BoundsContext` from `code` and an optional loaded `PrepCache` (`css_side = 0`).
    pub fn from_csr(code: &CsrCode, prep: Option<&PrepCache>) -> Self {
        Self::from_csr_for_sector(code, 0, prep)
    }

    /// Build a verified `W35BoundsContext` for explicit caller-supplied `css_side` (`0=H_X, 1=H_Z`, `#75`).
    pub fn from_csr_for_sector(code: &CsrCode, css_side: u8, prep: Option<&PrepCache>) -> Self {
        let code_fingerprint = CodeFingerprint::from_csr(code);
        let n = code.n;
        let m = code.m;
        let g = code.g;
        let nw = words_for(n);
        let mw = words_for(m);

        let mut h_rows = Vec::with_capacity(m);
        let mut h_cols = vec![vec![0u64; mw]; n];
        let mut h_supports: Vec<Vec<u32>> = Vec::with_capacity(m);
        for r in 0..m {
            let mut row = vec![0u64; nw];
            let mut supp = Vec::new();
            for &q_u32 in code.hr(r) {
                let q = q_u32 as usize;
                if q < n {
                    row[q >> 6] |= 1u64 << (q & 63);
                    h_cols[q][r >> 6] |= 1u64 << (r & 63);
                    supp.push(q_u32);
                }
            }
            h_rows.push(row);
            h_supports.push(supp);
        }

        let mut g_rows = Vec::with_capacity(g);
        let mut g_supports: Vec<Vec<u32>> = Vec::with_capacity(g);
        for r in 0..g {
            let mut row = vec![0u64; nw];
            let mut supp = Vec::new();
            for &q_u32 in code.gr(r) {
                let q = q_u32 as usize;
                if q < n {
                    row[q >> 6] |= 1u64 << (q & 63);
                    supp.push(q_u32);
                }
            }
            g_rows.push(row);
            g_supports.push(supp);
        }

        // Extract dual logical rows `L` (for complete frame verification when `1 <= dual_k <= 256`).
        let mut dual_k = 0usize;
        let mut l_rows = Vec::new();
        let mut l_cols = Vec::new();
        if code.g > 0 && code.dual_k > 0 {
            let has_dense = code.dual_rows_dense.len() >= code.dual_k.saturating_mul(code.n_words)
                && code.n_words >= nw;
            if has_dense {
                dual_k = code.dual_k;
                let kw = words_for(dual_k);
                l_rows = Vec::with_capacity(dual_k);
                l_cols = vec![vec![0u64; kw]; n];
                for li in 0..dual_k {
                    let base = li * code.n_words;
                    let mut row = vec![0u64; nw];
                    for w in 0..nw {
                        row[w] = code.dual_rows_dense[base + w];
                    }
                    mask_tail(&mut row, n);
                    for q in 0..n {
                        if ((row[q >> 6] >> (q & 63)) & 1) != 0 {
                            l_cols[q][li >> 6] |= 1u64 << (li & 63);
                        }
                    }
                    l_rows.push(row);
                }
            }
        }

        // Zero-trust verification of `SectorBinding` (`HG^T=0, LG^T=0, rank[H;L] == n - rank(G)`),
        // cached ONCE as an owned `A2` frame so per-node probing NEVER re-runs `O(n^3)` rank checks (`#91`).
        let terminal = dual::TerminalCss {
            n,
            hx: &h_rows,
            hz: &g_rows,
        };
        let verified_frame = if dual_k > 0 {
            let binding = dual::SectorBinding {
                side: dual::Side::Z,
                n,
                h: &h_rows,
                g: &g_rows,
                l: &l_rows,
            };
            binding.check(dual::Side::Z, terminal).ok()
        } else {
            None
        };
        let has_complete_logical = verified_frame.is_some();
        let a2_frame = if n <= 2048 {
            verified_frame
                .or_else(|| dual::SectorFrame::syndrome_only(terminal, dual::Side::Z).ok())
                .map(dual::SectorFrame::into_owned)
        } else {
            None
        };

        // Zero-trust fingerprint gate: ONLY consume `prep` sections if `prep` matches `code_fingerprint`!
        let verified_prep = prep.filter(|p| p.fingerprint() == code_fingerprint);

        // Trace-trained top-512 coker rows from `PrepCache` (W35 Accel #3), fallback to deterministic 0..m.
        let ranked_coker_rows = verified_prep
            .and_then(|p| p.trace_row_pivot_profile().ok().flatten())
            .map(|tr| tr.top_k_coker_rows(512))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| (0..m.min(512) as u32).collect());

        // Pillar 2: S2 order, verified `SectorRows`, 1-/2-row `TranslationBank` (capped `g <= 128`), and BSGS chain.
        let aut_order = u32::try_from(n)
            .ok()
            .and_then(|n32| u32::try_from(code.anchor_site).ok().and_then(|a32| aut::S2::new(n32, a32)));
        let aut_rows = u32::try_from(n)
            .ok()
            .and_then(|n32| aut::SectorRows::new(n32, &h_supports, &g_supports));
        let translation_bank = match (&aut_rows, aut_order) {
            (Some(rows), Some(ord)) if g > 0 && g <= 128 => aut::TranslationBank::new(rows, ord),
            _ => None,
        };
        let bsgs_chain = match (&aut_rows, aut_order) {
            (Some(rows), Some(ord)) if !code.generators.is_empty() && n <= 4096 => {
                let gens: Vec<Vec<u32>> = code
                    .generators
                    .iter()
                    .filter(|gen| gen.len() == n)
                    .map(|gen| gen.iter().map(|&x| x as u32).collect())
                    .collect();
                aut::BsgsChain::build(
                    rows,
                    ord,
                    &gens,
                    aut::PlySchedule::Cheap,
                    aut::ChainLimits::default(),
                )
            }
            _ => None,
        };

        // Wave-3 Quotient-MITM fast certification (only O(n) fast-path when <=2 commuting generators).
        let qmitm_action = if !code.generators.is_empty() && code.generators.len() <= 2 && n <= 4096 {
            qmitm::from_csr(code).ok().filter(|a| a.group_order() >= 2)
        } else {
            None
        };

        // Precompute physical -> S2 rank map for `#4 Prefix-Dom`.
        let mut s2_site_rank = vec![0usize; n];
        if let Some(ord) = aut_order {
            for (rank, site) in ord.sites().enumerate() {
                if (site as usize) < n {
                    s2_site_rank[site as usize] = rank;
                }
            }
        } else {
            for (i, slot) in s2_site_rank.iter_mut().enumerate() {
                *slot = i;
            }
        }

        // Auto-load verified Wave-4 `GraphTJoinCatalog` & `LocalTileCatalog` using caller's explicit `css_side` (`#75`).
        let graph_tjoin =
            verified_prep.and_then(|p| p.decode_graph_tjoin(code, css_side).ok().flatten());
        let local_tile = verified_prep
            .and_then(|p| p.decode_local_tile(code, css_side).ok().flatten())
            .and_then(|(m, c)| local_tile::VerifiedTilePair::new(m, c).ok());
        // Auto-load zero-trust Wave-12B `W35BD512` (`DualCokerBank` v2) on matching `css_side`!
        let box_dual512 =
            verified_prep.and_then(|p| p.decode_box_dual512(code, css_side).ok().flatten());
        // Retain verified Wave-12C `W35ORB01` raw bundle (`< 6 KiB`) for `init_orbit_parity`!
        let orbit_parity_wire = verified_prep
            .and_then(|p| p.orbit_parity_raw_bytes(css_side).ok().flatten())
            .map(|raw| (css_side, raw));

        Self {
            code_fingerprint,
            origin_arc: None,
            n,
            m,
            g,
            dual_k,
            anchor_site: code.anchor_site,
            has_complete_logical,
            h_rows,
            g_rows,
            l_rows,
            h_cols,
            l_cols,
            h_supports,
            ranked_coker_rows,
            aut_rows,
            aut_order,
            translation_bank,
            bsgs_chain,
            qmitm_action,
            cg_bank: None,
            graph_tjoin,
            local_tile,
            isolated_roots: Vec::new(),
            isolated_roots_by_row: Vec::new(),
            a2_frame,
            s2_site_rank,
            cleanstrip: None,
            box_dual_bank: None,
            box_dual512,
            orbit_parity_wire,
            expected_orb_bank_ids: None,
            orbit_parity: None,
            coker_row_hashes: coker60::build_row_hashes(m),
        }
    }

    /// True iff a zero-trust certified Wave-12B `W35BD512` bank is loaded on this context.
    #[inline]
    pub fn has_box_dual512(&self) -> bool {
        self.box_dual512.is_some()
    }

    /// Attach a certified `BoxDual512Bank` directly (used by tests and in-memory prep).
    pub fn set_box_dual512(&mut self, bank: box_dual512::BoxDual512Bank) -> bool {
        if bank.n != self.n || bank.m != self.m || bank.g != self.g {
            return false;
        }
        self.box_dual512 = Some(bank);
        true
    }

    /// Wave-10.2 (`#174` §3 / `#186`): Lazily mine `Bank2Row` (`<= 1024` distinct 2-row XOR checks)
    /// once when `+w35boxdual` is enabled (zero startup cost when disabled!).
    pub fn init_box_dual(&mut self, code: &CsrCode) -> bool {
        if !self.matches_code(code) {
            return false;
        }
        if self.box_dual_bank.is_some() {
            return true;
        }
        self.box_dual_bank = Some(box_dual::Bank2Row::mine_2row_xor(
            code,
            box_dual::BANK2ROW_MAX_CUTS,
        ));
        true
    }

    /// Read-only access to the mined Wave-10.2 `Bank2Row` if initialized.
    pub fn box_dual_bank(&self) -> Option<&box_dual::Bank2Row> {
        self.box_dual_bank.as_ref()
    }

    /// Wave-9 (`#144`/`#147`): Lazily discover and certify `CleanStripCatalog` once when
    /// `+w35cleanstrip` is enabled (zero startup cost when disabled!).
    pub fn init_cleanstrip(&mut self, code: &CsrCode, css_side: u8) -> bool {
        if !self.matches_code(code) {
            return false;
        }
        if let Some(ref cat) = self.cleanstrip {
            if cat.css_side == css_side {
                return true;
            }
        }
        self.cleanstrip = cleanstrip::CleanStripCatalog::discover_and_certify_with_action(
            code,
            css_side,
            self.qmitm_action.as_ref(),
        );
        self.cleanstrip.is_some()
    }

    /// Read-only access to the certified Wave-9 `CleanStripCatalog` if initialized.
    pub fn cleanstrip_catalog(&self) -> Option<&cleanstrip::CleanStripCatalog> {
        self.cleanstrip.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn set_cleanstrip_for_test(&mut self, cat: cleanstrip::CleanStripCatalog) {
        self.cleanstrip = Some(cat);
    }

    /// Wave-12C (`NEON-W12-ORBIT-PARITY`, `#298`): Initialize the certified `OrbitParityBank`
    /// for `(css_side, cleanstrip_sector)` AFTER `init_cleanstrip` has run.
    /// Loads from `PrepCache` (`< 2 ms`) if present, else runs the `< 0.5s` deterministic online miner
    /// so `+w35orbitparity` works BOTH with and without `code_prep.bin`!
    pub fn init_orbit_parity(
        &mut self,
        code: &CsrCode,
        css_side: u8,
        cleanstrip_sector: u8,
    ) -> bool {
        if !self.matches_code(code) {
            return false;
        }
        let Some(target_sec_id) = orbit_parity::map_cleanstrip_sector_to_orb_sector(cleanstrip_sector)
        else {
            self.orbit_parity = None;
            return false;
        };
        if let Some(ref bank) = self.orbit_parity {
            if bank.css_side == css_side && bank.sector_id == target_sec_id {
                return true;
            }
        }
        // 1. Try zero-trust load from verified `PrepCache` / promoted `W35ORB01` section (`< 2 ms`).
        if let Some((w_side, ref raw)) = self.orbit_parity_wire {
            if w_side == css_side {
                if let Ok(Some(bank)) = orbit_parity::OrbitParityBank::decode_and_certify_for_sector(
                    raw,
                    code,
                    css_side,
                    cleanstrip_sector,
                    self.cleanstrip.as_ref(),
                ) {
                    if let Some((exp_v, exp_h)) = self.expected_orb_bank_ids {
                        let expected = match target_sec_id {
                            1 => Some(exp_v),
                            2 => Some(exp_h),
                            _ => None,
                        };
                        if let Some(exp) = expected {
                            if bank.identity_sha256 != exp {
                                self.orbit_parity = None;
                                return false;
                            }
                        }
                    }
                    self.orbit_parity = Some(bank);
                    return true;
                }
            }
        }
        // Fail-closed when bank IDs are cryptographically pinned by campaign promotion (`#107` seal):
        // never silently substitute an unhashed online-mined bank!
        if self.expected_orb_bank_ids.is_some() {
            self.orbit_parity = None;
            return false;
        }
        // 2. Fallback: fast `< 0.5s` deterministic online mine (strictly Go-gated on `d_S > 8`!).
        let mined = orbit_parity::mine_orbit_parity_for_sector(
            code,
            css_side,
            target_sec_id,
            self.cleanstrip.as_ref(),
            orbit_parity::MineOrbitParams::online_fast(),
        );
        self.orbit_parity = mined.map(|(_, b)| b);
        self.orbit_parity.is_some()
    }

    /// Attach a pre-certified `W35ORB01` multi-sector wire bundle (always overrides any stale
    /// disk wire when promoted by the campaign gate, and pins expected `(id_v, id_h)` bank IDs!).
    pub fn set_orbit_parity_wire_promoted(
        &mut self,
        css_side: u8,
        raw: Vec<u8>,
        expected_ids: Option<([u8; 32], [u8; 32])>,
    ) {
        self.orbit_parity_wire = Some((css_side, raw));
        self.expected_orb_bank_ids = expected_ids;
        self.orbit_parity = None;
    }

    /// Pin expected `(id_v, id_h)` `W35ORB01` bank IDs even when no in-memory wire is supplied
    /// (ensures fail-closed verification against `PrepCache` or immediate error if missing).
    pub fn set_expected_orbit_parity_bank_ids(
        &mut self,
        expected_ids: Option<([u8; 32], [u8; 32])>,
    ) {
        self.expected_orb_bank_ids = expected_ids;
        if expected_ids.is_some() {
            self.orbit_parity = None;
        }
    }

    /// Attach a pre-certified `W35ORB01` multi-sector wire bundle if none was loaded from disk.
    pub fn set_orbit_parity_wire(&mut self, css_side: u8, raw: Vec<u8>) {
        if self.orbit_parity_wire.is_none() {
            self.orbit_parity_wire = Some((css_side, raw));
        }
    }

    /// True iff a zero-trust certified Wave-12C `OrbitParityBank` is loaded on this context.
    #[inline]
    pub fn has_orbit_parity(&self) -> bool {
        self.orbit_parity.is_some()
    }

    /// Attach a certified `OrbitParityBank` directly (used by tests and custom harnesses).
    pub fn set_orbit_parity(&mut self, bank: orbit_parity::OrbitParityBank) -> bool {
        if bank.n != self.n || bank.m != self.m {
            return false;
        }
        self.orbit_parity = Some(bank);
        true
    }

    /// Deterministic SHA-256 identity of the certified `CleanStripCatalog` for `QDCSTR01`/`QDCSTR02` binding.
    pub fn cleanstrip_identity_sha256(&self) -> Option<[u8; 32]> {
        self.cleanstrip.as_ref().map(|c| c.identity_sha256())
    }

    /// Wave-10 (`#176`/`#177`): true iff the certified catalog supports 3-way `V -> HThin -> HRem` dispatch.
    pub fn has_cleanstrip_thin_split(&self) -> bool {
        self.cleanstrip.as_ref().is_some_and(|c| c.has_thin_split())
    }

    /// Alias for `has_cleanstrip_thin_split` matching Wave-10 spec §1.3.
    pub fn has_cleanstrip_h_subsplit(&self) -> bool {
        self.has_cleanstrip_thin_split()
    }

    /// Evaluate exact sector membership of a zero-syndrome word against the certified catalog.
    pub fn eval_cleanstrip_leaf(
        &self,
        selected_words: &[u64],
        sector: u8,
    ) -> cleanstrip::SectorLeaf {
        match self.cleanstrip {
            Some(ref cat) => cat.eval_sector_leaf(selected_words, sector),
            None => cleanstrip::SectorLeaf::InSector,
        }
    }

    /// Verify `code` matches this context's originating `CsrCode` identity (`#61` hardening).
    /// O(1) `std::ptr::eq` ONLY when backed by a live strong `Arc<CsrCode>` (`from_arc`),
    /// otherwise ALWAYS checks full cryptographic `CodeFingerprint::from_csr(code)`.
    #[inline]
    pub fn matches_code(&self, code: &CsrCode) -> bool {
        if let Some(ref arc) = self.origin_arc {
            if std::ptr::eq(arc.as_ref(), code) {
                return true;
            }
        }
        code.n == self.n
            && code.m == self.m
            && code.g == self.g
            && CodeFingerprint::from_csr(code) == self.code_fingerprint
    }

    /// Read-only access to the cryptographically bound originating `CsrCode` fingerprint (`#66`).
    pub fn code_fingerprint(&self) -> CodeFingerprint {
        self.code_fingerprint
    }

    /// Read-only access to the verified Wave-3 `QuotientAction` bound to this context (`#75`).
    pub fn qmitm_action(&self) -> Option<&qmitm::VerifiedQuotientAction> {
        self.qmitm_action.as_ref()
    }

    /// Read-only access to the attached, fingerprint-bound Wave-3 CG/XOR bank.
    pub fn cg_bank(&self) -> Option<&CertifiedCgBank> {
        self.cg_bank.as_ref()
    }

    /// Read-only access to the attached/loaded Wave-4 `GraphTJoin` catalog.
    pub fn graph_tjoin(&self) -> Option<&graph_tjoin::GraphCatalog> {
        self.graph_tjoin.as_ref()
    }

    /// Read-only access to the attached/loaded Wave-4 `LocalTile` catalog.
    pub fn local_tile(&self) -> Option<(&local_tile::Matrix, &local_tile::Catalog)> {
        self.local_tile.as_ref().map(|p| (p.matrix(), p.catalog()))
    }

    /// Build & attach a verified Wave-4 `GraphTJoin` catalog directly from `code`.
    pub fn attach_graph_tjoin(&mut self, code: &CsrCode) -> Result<(), &'static str> {
        if !self.matches_code(code) {
            return Err("graph_tjoin CsrCode does not match W35BoundsContext");
        }
        let cat = graph_tjoin::from_csr(code).map_err(|_| "graph_tjoin mining failed")?;
        if !cat.shapes().is_empty() {
            self.graph_tjoin = Some(cat);
        }
        Ok(())
    }

    /// Build & attach a verified Wave-4 `LocalTile` catalog directly from `code`.
    pub fn attach_local_tile(
        &mut self,
        code: &CsrCode,
        policy: local_tile::Policy,
    ) -> Result<(), &'static str> {
        if !self.matches_code(code) {
            return Err("local_tile CsrCode does not match W35BoundsContext");
        }
        let mat = local_tile::from_csr(code)?;
        let cat = local_tile::Catalog::build(&mat, policy, false, &[])?;
        if !cat.tiles.is_empty() {
            self.local_tile = Some(local_tile::VerifiedTilePair::new(mat, cat)?);
        }
        Ok(())
    }

    /// Attach verified `#59` `IsolatedRootTile`s bound to `code` (pre-indexed by root check row).
    pub fn attach_isolated_roots(
        &mut self,
        code: &CsrCode,
        row_groups: &[Vec<u16>],
    ) -> Result<(), &'static str> {
        if !self.matches_code(code) {
            return Err("isolated_roots CsrCode does not match W35BoundsContext");
        }
        let mat = local_tile::from_csr(code)?;
        let mut tiles = Vec::with_capacity(row_groups.len());
        let mut by_row = vec![Vec::new(); self.m];
        for rows in row_groups {
            let tile = local_tile::IsolatedRootTile::build_verified(&mat, rows.clone())?;
            let root_r = usize::from(tile.rows[0]);
            if root_r < self.m {
                by_row[root_r].push(tiles.len() as u32);
            }
            tiles.push(tile);
        }
        self.isolated_roots = tiles;
        self.isolated_roots_by_row = by_row;
        Ok(())
    }

    /// Certify and attach a Wave-3 512-bit CG/XOR dual bank plan bound to `code` (`#66`).
    pub fn attach_cg_bank(
        &mut self,
        code: &CsrCode,
        plan: cg_twisted::cg_dual::BankPlan,
    ) -> Result<(), &'static str> {
        if !self.matches_code(code) {
            return Err("cg_bank CsrCode does not match W35BoundsContext");
        }
        let bank = CertifiedCgBank::certify(code, plan)?;
        self.cg_bank = Some(bank);
        Ok(())
    }

    /// Build a Wave-3 Quotient-MITM sector from the certified action (e.g. `Profile::CompactOsg`).
    pub fn build_qmitm_sector(
        &self,
        css_side: u8,
        profile: qmitm::Profile,
        scheme: qmitm::KeyScheme,
        seed: u64,
    ) -> Option<qmitm::QuotientSector<'_>> {
        let action = self.qmitm_action.as_ref()?;
        qmitm::QuotientMitmBuilder::new(action, css_side, profile, scheme, seed)
            .build()
            .ok()
    }

    /// Expose Pillar-2 verified `sorted_next_reps` for unrestricted sectors (`parallel.rs` root / ply 1..4).
    pub fn sorted_next_reps(&self, sorted_prefix: &[u32], eligible_next: &[u32]) -> Vec<u32> {
        self.sorted_next_reps_with_domain(&AnchoredDomain::default(), sorted_prefix, eligible_next)
    }

    /// Expose Pillar-2 verified `sorted_next_reps` with an explicit domain-preservation predicate
    /// (use `AnchoredDomain { required_fixed_site: Some(anchor) }` on anchored/restricted sectors).
    pub fn sorted_next_reps_with_domain(
        &self,
        domain: &dyn aut::PublicDomain,
        sorted_prefix: &[u32],
        eligible_next: &[u32],
    ) -> Vec<u32> {
        if let Some(ref chain) = self.bsgs_chain {
            aut::sorted_next_reps(chain, domain, sorted_prefix, eligible_next)
        } else {
            eligible_next.to_vec()
        }
    }
}

/// Strictly node-monotonic (`nodes <= CLEAN`, zero destructive `prep_restart`) Wave-35 post-dual
/// bounds probe callable directly from `W6Protocol::post_dual_w6` / `p0.rs`.
#[allow(clippy::too_many_arguments)]
pub fn probe_w35_bounds_post_dual(
    ctx: &W35BoundsContext,
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_coset: bool,
    cfg: &W35BoundsConfig,
    sc: &mut W35BoundsScratch,
    trace_tag: &'static str,
) -> PruneDecision {
    probe_w35_bounds_post_dual_with_qmitm(
        ctx, code, state, wt, budget, allow_coset, cfg, None, sc, trace_tag,
    )
}

#[inline]
fn decode_d4_load(b0: &[u64], b1: &[u64], b2: &[u64], v: usize) -> i16 {
    let w = v >> 6;
    let bit = 1u64 << (v & 63);
    if (b2[w] & bit) != 0 {
        4
    } else {
        2 * (((b1[w] & bit) != 0) as i16) + (((b0[w] & bit) != 0) as i16)
    }
}

/// Word-sparse D4 bitplane decoder (`#110` `W7-C`): bit-identical to dense `decode_d4_load`
/// across all `0..n` sites (including untouched sites, scratch reuse, and partial tail word).
#[inline]
fn decode_d4_load_sparse(b0: &[u64], b1: &[u64], b2: &[u64], n: usize, out: &mut [i16]) {
    out[..n].fill(0);
    let nw = words_for(n);
    for w in 0..nw {
        let w0 = b0[w];
        let w1 = b1[w];
        let w2 = b2[w];
        let mut any = w0 | w1 | w2;
        if any == 0 {
            continue;
        }
        let base = w << 6;
        while any != 0 {
            let tz = any.trailing_zeros() as usize;
            any &= any - 1;
            let v = base + tz;
            if v >= n {
                break;
            }
            let bit = 1u64 << tz;
            out[v] = if (w2 & bit) != 0 {
                4
            } else {
                2 * (((w1 & bit) != 0) as i16) + (((w0 & bit) != 0) as i16)
            };
        }
    }
}

/// Word-sparse D2 (`scale = 2`) -> D4 (`scale = 4`) decoder for Stage-1 pre-`post_dual_w6`
/// seeding when `state.used_bitboard_d2 && state.completion_denom == 2` (`s18_tightker.rs:18331`).
#[inline]
fn decode_d2_load_sparse(
    load_ge1: &[u64],
    load_ge2: &[u64],
    free_mask: &[u64],
    n: usize,
    out: &mut [i16],
) {
    out[..n].fill(0);
    let nw = words_for(n);
    for w in 0..nw {
        let fm = free_mask[w];
        let g2 = load_ge2[w] & fm;
        let g1 = (load_ge1[w] & fm) & !g2;
        let mut any = g2 | g1;
        if any == 0 {
            continue;
        }
        let base = w << 6;
        while any != 0 {
            let tz = any.trailing_zeros() as usize;
            any &= any - 1;
            let v = base + tz;
            if v >= n {
                break;
            }
            let bit = 1u64 << tz;
            out[v] = if (g2 & bit) != 0 { 4 } else { 2 };
        }
    }
}

#[inline]
fn populate_snapshot(
    ctx: &W35BoundsContext,
    state: &SearchState,
    nw: usize,
    mw: usize,
    use_u_alive: bool,
    sc: &mut W35BoundsScratch,
) -> usize {
    sc.selected.resize(nw, 0);
    sc.live.resize(nw, 0);
    sc.fixed_zero.resize(nw, 0);
    sc.syndrome.resize(mw, 0);
    let sel_words = state.selected.words();
    let mut live_cnt = 0usize;
    for w in 0..nw {
        let s = sel_words.get(w).copied().unwrap_or(0);
        let mut f = state.free_mask.get(w).copied().unwrap_or(0);
        if use_u_alive {
            f &= state.u_alive[w];
        }
        sc.selected[w] = s;
        sc.live[w] = f;
        sc.fixed_zero[w] = !(s | f);
    }
    mask_tail(&mut sc.selected, ctx.n);
    mask_tail(&mut sc.live, ctx.n);
    mask_tail(&mut sc.fixed_zero, ctx.n);
    for &w in &sc.live {
        live_cnt += w.count_ones() as usize;
    }
    for w in 0..mw {
        sc.syndrome[w] = state.syndrome.get(w).copied().unwrap_or(0);
    }
    mask_tail(&mut sc.syndrome, ctx.m);
    live_cnt
}

/// Build the complete certified-domain fixed-zero mask `F = caller_F U (!code.initial_free_mask \ {anchor})`
/// into reusable worker scratch so root-level stripe blocks can NEVER be bypassed.
#[inline]
fn populate_effective_domain_f(
    ctx: &W35BoundsContext,
    code: &CsrCode,
    nw: usize,
    domain_fixed_zero: &[u64],
    domain_fixed_anchor: Option<u32>,
    out: &mut Vec<u64>,
) -> bool {
    out.resize(nw, 0);
    let mut any = false;
    for w in 0..nw {
        let mut root_blk = !code.initial_free_mask.get(w).copied().unwrap_or(!0u64);
        if let Some(a) = domain_fixed_anchor {
            let ai = a as usize;
            if (ai >> 6) == w && ai < ctx.n {
                root_blk &= !(1u64 << (ai & 63));
            }
        }
        let caller_f = domain_fixed_zero.get(w).copied().unwrap_or(0);
        out[w] = root_blk | caller_f;
    }
    mask_tail(out, ctx.n);
    for &w in out.iter() {
        if w != 0 {
            any = true;
            break;
        }
    }
    any
}

#[inline]
fn with_site_words_usize<R>(
    n: usize,
    n_words: usize,
    sites: &[usize],
    f: impl FnOnce(&[u64]) -> R,
) -> Option<R> {
    if n_words <= 64 {
        let mut stack = [0u64; 64];
        let bits = &mut stack[..n_words];
        for &q in sites {
            if q >= n {
                return None;
            }
            bits[q >> 6] |= 1u64 << (q & 63);
        }
        Some(f(bits))
    } else {
        let mut bits = vec![0u64; n_words];
        for &q in sites {
            if q >= n {
                return None;
            }
            bits[q >> 6] |= 1u64 << (q & 63);
        }
        Some(f(&bits))
    }
}

#[inline]
fn with_site_words_u32<R>(
    n: usize,
    n_words: usize,
    sites: &[u32],
    f: impl FnOnce(&[u64]) -> R,
) -> Option<R> {
    if n_words <= 64 {
        let mut stack = [0u64; 64];
        let bits = &mut stack[..n_words];
        for &q_u32 in sites {
            let q = q_u32 as usize;
            if q >= n {
                return None;
            }
            bits[q >> 6] |= 1u64 << (q & 63);
        }
        Some(f(bits))
    } else {
        let mut bits = vec![0u64; n_words];
        for &q_u32 in sites {
            let q = q_u32 as usize;
            if q >= n {
                return None;
            }
            bits[q >> 6] |= 1u64 << (q & 63);
        }
        Some(f(&bits))
    }
}

/// Wave-7 Stage 1 (Pre-`post_dual_w6` / Pre-`S18`, `#110`):
/// Runs fast certified `W7-B` child-cube `Aut-Ply`, `W7-A` strict-weight `Prefix-Dom`
/// (with `domain_fixed_zero` stripe guard), `CG` bank, Turbo `F2-HyperMoat` (word-sparse seeded
/// from `D4` or `D2`, atomically publishing strengthened `D4` + `u_alive` BEFORE `S18`/`Coker`!),
/// sparse `Local-Tile` D16 repair, and `QMITM`/`Pack-k`/`Theorem 2.3`.
#[allow(clippy::too_many_arguments)]
pub fn probe_w35_bounds_pre_s18(
    ctx: &W35BoundsContext,
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_coset: bool,
    cfg: &W35BoundsConfig,
    qmitm_sector: Option<&qmitm::QuotientSector<'_>>,
    domain_fixed_zero: &[u64],
    sc: &mut W35BoundsScratch,
    trace_tag: &'static str,
) -> PruneDecision {
    sc.last_rc_branch_row = None;
    sc.last_rc_branch_sites.clear();
    sc.last_rc_forced_ones.clear();
    sc.last_rc_forced_hom = false;
    sc.last_rc_forced_pdep = false;
    sc.last_pre_s18_cs_gap12 = None;
    if state.sw <= 0 || code.n == 0 || !ctx.matches_code(code) {
        return PruneDecision::Continue;
    }
    let nw = words_for(ctx.n);
    let mw = words_for(ctx.m);
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    if eff_b == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let exact_wt_ok = !state.s12_exact_wt || code.parity.even;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw && exact_wt_ok;
    let has_d4 = state.d4_valid
        && state.d4_pure_row_h
        && state.d4_scratch.total >= 0
        && state.d4_scratch.b0.len() >= nw
        && state.d4_scratch.b1.len() >= nw
        && state.d4_scratch.b2.len() >= nw
        && exact_wt_ok
        && (!state.d4_prefix_dep || use_u_alive);
    let has_d2 = state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0
        && state.load_ge1.len() >= nw
        && state.load_ge2.len() >= nw
        && state.free_mask.len() >= nw
        && exact_wt_ok;
    let eff_b_i128 = i128::from(eff_b.min(ctx.n) as u64);
    let gap4_i128: i128 = if has_d4 {
        4i128 * eff_b_i128 - i128::from(state.d4_scratch.total)
    } else if has_d2 {
        4i128 * eff_b_i128 - 2i128 * i128::from(state.completion_total)
    } else {
        i128::from(i64::MAX)
    };
    let mut gap4: i64 = gap4_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
    if has_d4 && gap4 < 0 {
        if state.d4_prefix_dep || use_u_alive {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    // 0a. Wave-12C Lever #2 (`NEON-W12-ORBIT-PARITY`, Phase 1: `~150–400 ns`, BEFORE `populate_snapshot`!):
    // Strictly checks active `sector_id` match + `#295` Guards #1–#2 (`bank_identity` reset & disjointness).
    let mut want_orbit_p2 = false;
    if cfg.enable_orbit_parity && eff_b > 0 {
        if let Some(ref orb) = ctx.orbit_parity {
            if orbit_parity::map_cleanstrip_sector_to_orb_sector(cfg.cleanstrip_sector)
                == Some(orb.sector_id)
            {
                sc.stats_orbit_parity_calls = sc.stats_orbit_parity_calls.saturating_add(1);
                match orb.probe_orbit_parity_fast(
                    state.selected.words(),
                    &state.free_mask,
                    eff_b,
                    &mut sc.orbit_parity_scratch,
                ) {
                    orbit_parity::OrbitParityFastOutcome::Pruned => {
                        sc.stats_orbit_parity_prunes =
                            sc.stats_orbit_parity_prunes.saturating_add(1);
                        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                        state.set_trace_tag(trace_tag);
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    orbit_parity::OrbitParityFastOutcome::Survived { can_run_phase2, .. } => {
                        want_orbit_p2 = can_run_phase2;
                    }
                    orbit_parity::OrbitParityFastOutcome::Skip => {}
                }
            }
        }
    }

    // Fast ~5 ns admission gate BEFORE copying bitboards (`#90`/`#110`):
    let want_aut_ply = cfg.enable_aut_ply
        && allow_coset
        && !state.s12_exact_wt
        && !state.stop_after_prepare
        && !cfg.requires_original_witness_trace
        && cfg.complete_union_verdict
        && wt >= 1
        && wt <= cfg.aut_ply_max_wt
        && ctx.bsgs_chain.is_some()
        && ctx.aut_order.is_some();
    let has_qmitm_sec = qmitm_sector.is_some() && ctx.qmitm_action.is_some();
    let strict_pdom_guard = qmitm::StrictPrefixDomGuard {
        allow_coset,
        s12_exact_wt: state.s12_exact_wt,
        stop_after_prepare: state.stop_after_prepare || cfg.requires_original_witness_trace,
        complete_union_verdict: cfg.complete_union_verdict,
    };
    let equal_pdom_guard = qmitm::PrefixDomGuard {
        allow_coset,
        s12_exact_wt: state.s12_exact_wt,
        unrestricted_public_domain: cfg.unrestricted_public_domain
            && cfg.complete_union_verdict
            && cfg.domain_fixed_anchor.is_none()
            && code.initial_blocked == 0
            && domain_fixed_zero.is_empty(),
        common_physical_q_order: true,
        requires_original_witness_trace: cfg.requires_original_witness_trace || state.stop_after_prepare,
    };
    let want_prefix_dom = cfg.enable_prefix_dom
        && ctx.g > 0
        && has_qmitm_sec
        && qmitm_sector
            .is_some_and(|sec| sec.header().rows4 > 0 || sec.header().rows3 > 0)
        && (strict_pdom_guard.is_enabled() || equal_pdom_guard.is_enabled())
        && wt >= cfg.prefix_dom_min_wt
        && wt <= 20;
    let want_cg = cfg.enable_cg_bank && ctx.cg_bank.is_some();
    let spd60_gap4_lim = if cfg.enable_coker60 {
        (cfg.hypermoat_max_gap4 as i64).max(48)
    } else {
        cfg.hypermoat_max_gap4 as i64
    };
    let want_spd60 = (cfg.enable_spd60 || cfg.enable_coker60)
        && state.sw >= 2
        && (gap4 <= spd60_gap4_lim || eff_b <= cfg.hypermoat_max_budget);
    let want_hm = cfg.enable_hypermoat
        && !want_spd60
        && cfg.hypermoat_max_absorbs > 0
        && state.sw >= 2
        && (gap4 <= cfg.hypermoat_max_gap4 as i64 || eff_b <= cfg.hypermoat_max_budget);
    // Wave 36 `[CODE-W3A-1]`: skip redundant `SecH` cyclic `CleanStrip` DP when certified `SecH`
    // `W35ORB01` bank (`sector_id == 2`) is active (retaining certified `V/H` split, `SecV`, `HThin`/`HRem`;
    // `sc.last_pre_s18_cs_gap12` is already cleared unconditionally at line 1585).
    let skip_sech_cs_dp = cfg.enable_orbit_parity
        && cfg.cleanstrip_sector == cleanstrip::CLEANSTRIP_SECTOR_H
        && ctx.orbit_parity.as_ref().is_some_and(|o| o.sector_id == 2);
    let want_cleanstrip = cfg.enable_cleanstrip
        && !skip_sech_cs_dp
        && ctx.cleanstrip.as_ref().is_some_and(|cat| match cfg.cleanstrip_sector {
            cleanstrip::CLEANSTRIP_SECTOR_V | cleanstrip::CLEANSTRIP_SECTOR_H => true,
            cleanstrip::CLEANSTRIP_SECTOR_H_THIN | cleanstrip::CLEANSTRIP_SECTOR_H_REM => {
                cat.has_thin_split()
            }
            _ => false,
        });
    let mut want_tile = cfg.enable_local_tile
        && (!ctx.isolated_roots.is_empty()
            || (ctx.local_tile.is_some()
                && (eff_b <= 5 || gap4 <= cfg.local_tile_max_gap4 as i64)));
    let want_pack_k = cfg.enable_pack_k_mitm && has_qmitm_sec && eff_b >= 4 && eff_b <= 8;
    let want_qmitm = cfg.enable_qmitm && has_qmitm_sec && eff_b <= cfg.qmitm_max_budget.min(6);
    let want_bd512_pre = cfg.enable_box_dual512 && ctx.box_dual512.is_some() && state.sw >= 2;

    if !(want_aut_ply
        || want_prefix_dom
        || want_cg
        || want_spd60
        || want_hm
        || want_cleanstrip
        || want_tile
        || want_pack_k
        || want_qmitm
        || want_bd512_pre
        || want_orbit_p2)
    {
        return PruneDecision::Continue;
    }

    let _live_cnt = populate_snapshot(ctx, state, nw, mw, use_u_alive, sc);
    let has_domain_f = populate_effective_domain_f(
        ctx,
        code,
        nw,
        domain_fixed_zero,
        cfg.domain_fixed_anchor,
        &mut sc.effective_domain_f,
    );
    let effective_f_slice: &[u64] = if has_domain_f {
        &sc.effective_domain_f
    } else {
        &[]
    };
    let mut live_deps_u8 = if (use_u_alive && state.d4_prefix_dep) || (has_d4 && state.d4_prefix_dep) {
        1u8
    } else {
        0u8
    };

    // 0b. Wave-12C Lever #2 Phase 2 (`Popcnt1A/1B + D2Slack` + intersection `rc_banned`, `< 1.5 us`,
    // AFTER `populate_snapshot` & BEFORE `SPD60`/`CleanStrip`, `#295` Guard #3 lock writeback hygiene!):
    if want_orbit_p2 {
        if let Some(ref orb) = ctx.orbit_parity {
            match orb.probe_orbit_parity_d2slack_and_locks_with_isa(
                code,
                &sc.live,
                &sc.syndrome,
                eff_b,
                exact_wt_ok,
                &mut sc.orbit_parity_scratch,
                cfg.isa_level,
            ) {
                orbit_parity::OrbitParityPhase2Outcome::PrunedEmptyOddCheck => {
                    sc.stats_orbit_parity_d2slack_prunes =
                        sc.stats_orbit_parity_d2slack_prunes.saturating_add(1);
                    if live_deps_u8 != 0 {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                orbit_parity::OrbitParityPhase2Outcome::PrunedByHom => {
                    sc.stats_orbit_parity_d2slack_prunes =
                        sc.stats_orbit_parity_d2slack_prunes.saturating_add(1);
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                orbit_parity::OrbitParityPhase2Outcome::Survived { rc_banned_len } => {
                    if exact_wt_ok && rc_banned_len > 0 {
                        sc.smin_lock_mask.clear();
                        sc.smin_lock_mask.resize(nw, 0);
                        for &q_u32 in &sc.orbit_parity_scratch.rc_banned_glob {
                            let q = q_u32 as usize;
                            if q < ctx.n {
                                sc.smin_lock_mask[q >> 6] |= 1u64 << (q & 63);
                            }
                        }
                        let intersect_u = state.u_alive_valid && state.u_alive.len() >= nw;
                        let mut locked_here = 0usize;
                        let mut new_live_cnt = 0usize;
                        for w in 0..nw {
                            let old_w = sc.live[w];
                            let mut kept = old_w & !sc.smin_lock_mask[w];
                            if intersect_u {
                                kept &= state.u_alive[w];
                            }
                            let dropped = old_w ^ kept;
                            if dropped != 0 {
                                locked_here += dropped.count_ones() as usize;
                                sc.live[w] = kept;
                                sc.fixed_zero[w] |= dropped;
                            }
                            new_live_cnt += kept.count_ones() as usize;
                        }
                        if locked_here > 0 {
                            live_deps_u8 = 1;
                            sc.stats_orbit_parity_locks = sc
                                .stats_orbit_parity_locks
                                .saturating_add(locked_here as u64);
                            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            state.d4_valid = false;
                            state.d4_rc0_tight = false;
                            if state.u_alive.len() >= nw {
                                let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                                state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                                for w in 0..nw {
                                    let m = sc.live[w];
                                    state.u_alive[w] = m;
                                    if m != 0 && track_u {
                                        SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                    }
                                }
                                for w in nw..state.u_alive.len() {
                                    state.u_alive[w] = 0;
                                }
                                state.u_alive_valid = true;
                                state.u_alive_count = new_live_cnt;
                                state.d4_prefix_dep = true;
                            }
                            if new_live_cnt == 0 {
                                sc.stats_orbit_parity_d2slack_prunes =
                                    sc.stats_orbit_parity_d2slack_prunes.saturating_add(1);
                                state.set_trace_tag(trace_tag);
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                            // Immediately prune if any odd `H_X` check lost all its live sites!
                            for wi in 0..mw {
                                let mut sw = sc.syndrome[wi];
                                let base = wi << 6;
                                while sw != 0 {
                                    let r = base + (sw.trailing_zeros() as usize);
                                    sw &= sw - 1;
                                    if r < ctx.m {
                                        let mut has_live = false;
                                        for &q_u32 in code.hr(r) {
                                            let q = q_u32 as usize;
                                            if q < ctx.n
                                                && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                            {
                                                has_live = true;
                                                break;
                                            }
                                        }
                                        if !has_live {
                                            sc.stats_orbit_parity_d2slack_prunes = sc
                                                .stats_orbit_parity_d2slack_prunes
                                                .saturating_add(1);
                                            state.set_trace_tag(trace_tag);
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 0. Wave-12B Lever #1 (`W35BD512`, `< 1 us` online, `#281` Guards #1–#4):
    //    STRICTLY `allow_rc_forced = false` in `PreS18` (`#281` Guard #4)!
    if want_bd512_pre {
        if let Some(ref bd512) = ctx.box_dual512 {
            sc.stats_box_dual512_calls = sc.stats_box_dual512_calls.saturating_add(1);
            sc.cleanstrip_selected.clear();
            for w in 0..nw {
                let mut bits = sc.selected[w];
                let base_v = w << 6;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let v = base_v + tz;
                    if v < ctx.n {
                        sc.cleanstrip_selected.push(v);
                    }
                }
            }
            let allow_stab_caps = allow_coset
                && !state.s12_exact_wt
                && cfg.complete_union_verdict
                && !cfg.requires_original_witness_trace
                && !state.stop_after_prepare;
            match bd512.probe_node(
                &sc.live,
                &sc.syndrome,
                &sc.cleanstrip_selected,
                eff_b,
                effective_f_slice,
                cfg.domain_fixed_anchor.map(|a| a as usize),
                allow_stab_caps,
                false, // `#281` Guard #4: NEVER export rc_forced in PreS18!
                &mut sc.box_dual512_scratch,
            ) {
                box_dual512::BoxDual512Outcome::Pruned { used_hom } => {
                    sc.stats_box_dual512_prunes = sc.stats_box_dual512_prunes.saturating_add(1);
                    if used_hom {
                        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    } else if live_deps_u8 != 0 {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                box_dual512::BoxDual512Outcome::Tight {
                    used_hom,
                    rc_banned_len,
                    ..
                } => {
                    sc.stats_box_dual512_tights = sc.stats_box_dual512_tights.saturating_add(1);
                    if rc_banned_len > 0 {
                        // First (regardless of `exact_wt_ok`): immediate odd-check emptiness prune!
                        sc.smin_lock_mask.clear();
                        sc.smin_lock_mask.resize(nw, 0);
                        for &q_u32 in &sc.box_dual512_scratch.rc_banned_glob {
                            let q = q_u32 as usize;
                            if q < ctx.n {
                                sc.smin_lock_mask[q >> 6] |= 1u64 << (q & 63);
                            }
                        }
                        for wi in 0..mw {
                            let mut sw = sc.syndrome[wi];
                            let base = wi << 6;
                            while sw != 0 {
                                let r = base + (sw.trailing_zeros() as usize);
                                sw &= sw - 1;
                                if r < ctx.m {
                                    let mut has_surv = false;
                                    for &q_u32 in code.hr(r) {
                                        let q = q_u32 as usize;
                                        if q < ctx.n
                                            && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                            && ((sc.smin_lock_mask[q >> 6] >> (q & 63)) & 1) == 0
                                        {
                                            has_surv = true;
                                            break;
                                        }
                                    }
                                    if !has_surv {
                                        sc.stats_box_dual512_prunes =
                                            sc.stats_box_dual512_prunes.saturating_add(1);
                                        if used_hom {
                                            state.hom_dep_events =
                                                state.hom_dep_events.saturating_add(1);
                                            state.prefix_dep_events =
                                                state.prefix_dep_events.saturating_add(1);
                                        } else if live_deps_u8 != 0 {
                                            state.prefix_dep_events =
                                                state.prefix_dep_events.saturating_add(1);
                                        }
                                        state.set_trace_tag(trace_tag);
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                }
                            }
                        }
                        // Second (guarded on `exact_wt_ok`): monotonic `rc_banned` shrink.
                        if exact_wt_ok {
                            let intersect_u = state.u_alive_valid && state.u_alive.len() >= nw;
                            let mut locked_here = 0usize;
                            let mut new_live_cnt = 0usize;
                            for w in 0..nw {
                                let old_w = sc.live[w];
                                let mut kept = old_w & !sc.smin_lock_mask[w];
                                if intersect_u {
                                    kept &= state.u_alive[w];
                                }
                                let dropped = old_w ^ kept;
                                if dropped != 0 {
                                    locked_here += dropped.count_ones() as usize;
                                    sc.live[w] = kept;
                                    sc.fixed_zero[w] |= dropped;
                                }
                                new_live_cnt += kept.count_ones() as usize;
                            }
                            if locked_here > 0 {
                                live_deps_u8 = 1;
                                sc.stats_box_dual512_locks = sc
                                    .stats_box_dual512_locks
                                    .saturating_add(locked_here as u64);
                                if used_hom {
                                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                }
                                state.d4_valid = false;
                                state.d4_rc0_tight = false;
                                if state.u_alive.len() >= nw {
                                    let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                                    state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                                    for w in 0..nw {
                                        let m = sc.live[w];
                                        state.u_alive[w] = m;
                                        if m != 0 && track_u {
                                            SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                        }
                                    }
                                    for w in nw..state.u_alive.len() {
                                        state.u_alive[w] = 0;
                                    }
                                    state.u_alive_valid = true;
                                    state.u_alive_count = new_live_cnt;
                                    if used_hom || use_u_alive {
                                        state.d4_prefix_dep = true;
                                    }
                                }
                                if new_live_cnt == 0 {
                                    sc.stats_box_dual512_prunes =
                                        sc.stats_box_dual512_prunes.saturating_add(1);
                                    if !used_hom {
                                        state.prefix_dep_events =
                                            state.prefix_dep_events.saturating_add(1);
                                    }
                                    state.set_trace_tag(trace_tag);
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                            }
                        }
                    }
                }
                box_dual512::BoxDual512Outcome::NoHit => {}
            }
        }
    }

    // 1. Wave-7 `W7-B`: Certified full-child-cube `Aut-Ply` (`wt in 1..=aut_ply_max_wt`, zero alloc!).
    if want_aut_ply {
        if let (Some(ref chain), Some(ord)) = (&ctx.bsgs_chain, ctx.aut_order) {
            sc.stats_aut_ply_calls = sc.stats_aut_ply_calls.saturating_add(1);
            if let Some(child_cell) =
                aut::Cell::from_words_ordered(ord, &sc.selected, &sc.fixed_zero, aut::Deps(live_deps_u8))
            {
                let domain = AnchoredStripeDomain {
                    required_fixed_site: cfg.domain_fixed_anchor,
                    fixed_zero_words: effective_f_slice,
                };
                if let aut::Decision::Exclude(_) = aut::check_child_cube_lex_with_scratch(
                    chain,
                    &domain,
                    &child_cell,
                    &mut sc.aut_lex_scratch,
                ) {
                    sc.stats_aut_ply_prunes = sc.stats_aut_ply_prunes.saturating_add(1);
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Coset);
                }
            }
        }
    }

    // 2. Wave-3 CG/XOR 512-bit capacity-certified dual bank (strictly syndrome-only & fp-bound!).
    if want_cg {
        if let Some(ref cg_bank) = ctx.cg_bank {
            if cg_bank.code_fp == ctx.code_fingerprint {
                sc.stats_cg_calls = sc.stats_cg_calls.saturating_add(1);
                if cg_bank.exceeds(&sc.syndrome, eff_b) {
                    sc.stats_cg_prunes = sc.stats_cg_prunes.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            }
        }
    }

    // 3a. Wave-10 Pillar 10B (`NEON19-4`): Native `Q=60` `M1(1b)` + Transactional Multi-Hop Deep-SPD
    // + `F2-HyperMoat(q_scale = 60)`, seeded losslessly from `15*D4` or `30*D2` (breaking the
    // `95–98%` `d4_valid == false` wall!) with strict `60 - c60[v] > gap60` `u_alive` locks and
    // lossless `quantize_q60_to_q12_exact` handoff directly into `CleanStrip-Dual v2`!
    let mut spd60_seed_tot: Option<i32> = None;
    if want_spd60 {
        sc.stats_spd60_calls = sc.stats_spd60_calls.saturating_add(1);
        sc.spd60_load.resize(ctx.n, 0);
        let mut seed_60: i32 = 0;
        let mut seeded = false;
        if has_d4 {
            if let Ok(t4) = i32::try_from(state.d4_scratch.total) {
                if let Some(t60) = t4.checked_mul(15) {
                    decode_d4_load_sparse(
                        &state.d4_scratch.b0,
                        &state.d4_scratch.b1,
                        &state.d4_scratch.b2,
                        ctx.n,
                        &mut sc.spd60_load,
                    );
                    for lv in &mut sc.spd60_load[..ctx.n] {
                        *lv *= 15;
                    }
                    seed_60 = t60;
                    seeded = true;
                }
            }
        }
        if !seeded && has_d2 {
            if let Ok(t2) = i32::try_from(state.completion_total) {
                if let Some(t60) = t2.checked_mul(30) {
                    decode_d2_load_sparse(
                        &state.load_ge1,
                        &state.load_ge2,
                        &state.free_mask,
                        ctx.n,
                        &mut sc.spd60_load,
                    );
                    // `decode_d2_load_sparse` scales D2 loads by 2 (values 0, 2, 4) -> *15 gives {0, 30, 60}!
                    for lv in &mut sc.spd60_load[..ctx.n] {
                        *lv *= 15;
                    }
                    seed_60 = t60;
                    seeded = true;
                }
            }
        }
        if !seeded {
            sc.spd60_load[..ctx.n].fill(0);
            seed_60 = 0;
        }
        match spd60::run_m1_and_deep_spd_q60(
            ctx.n,
            ctx.m,
            |r| code.hr(r),
            |v| code.vc(v),
            &sc.live,
            &sc.syndrome,
            &mut sc.spd60_load,
            seed_60,
            eff_b,
            cfg.spd60_params,
            &mut sc.spd60_scratch,
        ) {
            spd60::Spd60Outcome::PrunedEmptyOddCheck
            | spd60::Spd60Outcome::PrunedByBound { .. } => {
                sc.stats_spd60_prunes = sc.stats_spd60_prunes.saturating_add(1);
                if live_deps_u8 != 0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            spd60::Spd60Outcome::Survived { total_60 } => {
                // Stage 3: Chain `F2-HyperMoat(q_scale = 60)` directly on top of `c60`!
                let mut tot60_final = if cfg.enable_hypermoat && cfg.hypermoat_max_absorbs > 0 {
                    sc.stats_hypermoat_calls = sc.stats_hypermoat_calls.saturating_add(1);
                    match hypermoat::run_pure_f2_hypermoat_fast(
                        ctx.n,
                        ctx.m,
                        |r| code.hr(r),
                        |v| code.vc(v),
                        &sc.live,
                        &sc.syndrome,
                        &mut sc.spd60_load,
                        total_60,
                        spd60::SPD60_Q,
                        eff_b,
                        cfg.hypermoat_max_absorbs,
                        16,
                        &mut sc.hm_scratch,
                    ) {
                        hypermoat::PureHyperMoatOutcome::PrunedEmptyOddMoat
                        | hypermoat::PureHyperMoatOutcome::PrunedByBound { .. } => {
                            sc.stats_hypermoat_prunes =
                                sc.stats_hypermoat_prunes.saturating_add(1);
                            if live_deps_u8 != 0 {
                                state.prefix_dep_events =
                                    state.prefix_dep_events.saturating_add(1);
                            }
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        hypermoat::PureHyperMoatOutcome::Survived { total_d, .. } => total_d,
                    }
                } else {
                    total_60
                };
                // Stage 3b (Wave-10.2b Pillar A, `#209`/`#210`): `NEON19` `Q=60` Coker Engine
                // (`EXACT-D` + `PEEL-1/2` + gap-gated `S3` + `HighNull-FiberDual` + tight-gap `NEON19-MB`)!
                if cfg.enable_coker60 {
                    if sc.coker60_scratch.is_none() {
                        sc.coker60_scratch = Some(Box::new(coker60::Coker60Scratch::default()));
                    }
                    if let Some(ref mut ck_sc) = sc.coker60_scratch {
                        sc.stats_coker60_calls = sc.stats_coker60_calls.saturating_add(1);
                        match coker60::run_coker60_with_mb(
                            code,
                            &ctx.coker_row_hashes,
                            &sc.live,
                            &sc.syndrome,
                            &mut sc.spd60_load,
                            tot60_final,
                            eff_b,
                            cfg.spd60_params,
                            cfg.coker60_params,
                            ck_sc,
                        ) {
                            coker60::Coker60Outcome::PrunedByCoker { s3_used } => {
                                sc.stats_coker60_prunes =
                                    sc.stats_coker60_prunes.saturating_add(1);
                                if s3_used {
                                    sc.stats_coker60_s3_prunes =
                                        sc.stats_coker60_s3_prunes.saturating_add(1);
                                }
                                if live_deps_u8 != 0 {
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                }
                                state.set_trace_tag(trace_tag);
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                            coker60::Coker60Outcome::Survived { total_60: ck_tot, .. } => {
                                tot60_final = ck_tot;
                            }
                        }
                    }
                }
                spd60_seed_tot = Some(tot60_final);
                let gap60_i128 = 60i128 * eff_b_i128 - i128::from(tot60_final);
                let gap60 = gap60_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                if gap60 < 0 {
                    sc.stats_spd60_prunes = sc.stats_spd60_prunes.saturating_add(1);
                    if live_deps_u8 != 0 {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                let gap4_equiv = gap60 / 15;
                if gap4_equiv < gap4 {
                    gap4 = gap4_equiv;
                }
                // Strict `Q=60` reduced-cost locks (`60 - c60[v] > gap60`, i.e., `c60[v] < 60 - gap60`)!
                // Strictly intersects preexisting `state.u_alive` (NEVER widens!), clears `d4_rc0_tight`!
                if exact_wt_ok && (0..60).contains(&gap60) {
                    let min_load = (60 - gap60) as i16;
                    let intersect_u = state.u_alive_valid && state.u_alive.len() >= nw;
                    let mut locked_here = 0usize;
                    let mut new_live_cnt = 0usize;
                    for w in 0..nw {
                        let old_word = sc.live[w];
                        if old_word == 0 {
                            continue;
                        }
                        let mut kept = 0u64;
                        let mut bits = old_word;
                        let base = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let v = base + tz;
                            if v < ctx.n && sc.spd60_load[v] >= min_load {
                                kept |= 1u64 << tz;
                            }
                        }
                        if intersect_u {
                            kept &= state.u_alive[w];
                        }
                        let dropped = old_word ^ kept;
                        if dropped != 0 {
                            locked_here += dropped.count_ones() as usize;
                            sc.live[w] = kept;
                            sc.fixed_zero[w] |= dropped;
                        }
                        new_live_cnt += kept.count_ones() as usize;
                    }
                    if locked_here > 0 {
                        sc.stats_spd60_locks =
                            sc.stats_spd60_locks.saturating_add(locked_here as u64);
                        live_deps_u8 = 1;
                        state.d4_valid = false;
                        state.d4_rc0_tight = false;
                        if state.u_alive.len() >= nw {
                            let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                            state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                            for w in 0..nw {
                                let m = sc.live[w];
                                state.u_alive[w] = m;
                                if m != 0 && track_u {
                                    SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                }
                            }
                            for w in nw..state.u_alive.len() {
                                state.u_alive[w] = 0;
                            }
                            state.u_alive_valid = true;
                            state.u_alive_count = new_live_cnt;
                            if use_u_alive {
                                state.d4_prefix_dep = true;
                            }
                        }
                        let mut empty_prune = new_live_cnt == 0;
                        if !empty_prune {
                            'spd60_raw: for wi in 0..mw {
                                let mut sw = sc.syndrome[wi];
                                let base = wi << 6;
                                while sw != 0 {
                                    let r = base + (sw.trailing_zeros() as usize);
                                    sw &= sw - 1;
                                    if r < ctx.m {
                                        let mut has_live = false;
                                        for &q_u32 in code.hr(r) {
                                            let q = q_u32 as usize;
                                            if q < ctx.n
                                                && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                            {
                                                has_live = true;
                                                break;
                                            }
                                        }
                                        if !has_live {
                                            empty_prune = true;
                                            break 'spd60_raw;
                                        }
                                    }
                                }
                            }
                        }
                        if empty_prune {
                            sc.stats_spd60_prunes = sc.stats_spd60_prunes.saturating_add(1);
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                    }
                }
            }
        }
    }

    // 3. Wave-4/7 Turbo `F2-HyperMoat` (`W7-C`): word-sparse seeded from `D4` or `D2`, Stage-0
    // shell-4, atomically publishing `(b0, b1, b2, total, d4_valid, d4_pure_row_h, d4_rc0_tight, u_alive)`
    // BEFORE `post_dual_w6` so `S18`/`Coker` immediately run on the tightened certificate!
    let mut hm_seed_rhs: Option<i32> = None;
    if want_hm {
        sc.stats_hypermoat_calls = sc.stats_hypermoat_calls.saturating_add(1);
        sc.hm_load.resize(ctx.n, 0);
        let seed_d: i32 = if has_d4 {
            decode_d4_load_sparse(
                &state.d4_scratch.b0,
                &state.d4_scratch.b1,
                &state.d4_scratch.b2,
                ctx.n,
                &mut sc.hm_load,
            );
            i32::try_from(state.d4_scratch.total).unwrap_or(0)
        } else if has_d2 {
            decode_d2_load_sparse(
                &state.load_ge1,
                &state.load_ge2,
                &state.free_mask,
                ctx.n,
                &mut sc.hm_load,
            );
            i32::try_from(state.completion_total.saturating_mul(2)).unwrap_or(0)
        } else {
            sc.hm_load.fill(0);
            0
        };
        let out = hypermoat::run_pure_f2_hypermoat_fast(
            ctx.n,
            ctx.m,
            |r| code.hr(r),
            |v| code.vc(v),
            &sc.live,
            &sc.syndrome,
            &mut sc.hm_load,
            seed_d,
            4,
            eff_b,
            cfg.hypermoat_max_absorbs,
            16,
            &mut sc.hm_scratch,
        );
        match out {
            hypermoat::PureHyperMoatOutcome::PrunedEmptyOddMoat
            | hypermoat::PureHyperMoatOutcome::PrunedByBound { .. } => {
                sc.stats_hypermoat_prunes = sc.stats_hypermoat_prunes.saturating_add(1);
                if live_deps_u8 != 0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            hypermoat::PureHyperMoatOutcome::Survived { total_d, .. } => {
                hm_seed_rhs = Some(total_d);
                let gap4_hm_i128 = 4i128 * eff_b_i128 - i128::from(total_d);
                let gap4_hm = gap4_hm_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                if gap4_hm < gap4 {
                    gap4 = gap4_hm;
                }
                // Atomically publish strengthened pure-`H_X` D4 certificate to `state.d4_scratch`
                // ONLY on full `free_mask` (`!use_u_alive && !state.d4_prefix_dep`) when `total_d`
                // strictly improves over incumbent `d4_scratch` (or initializes from D2) AND
                // `hypermoat_allow_d4_writeback` is enabled (enabled on all families incl. `w=6` BB, `#115`/`#116`).
                let allow_wb = cfg.hypermoat_allow_d4_writeback;
                let mut wrote_d4_back = false;
                let prev_d4 = if has_d4 { state.d4_scratch.total } else { i64::from(seed_d) };
                if allow_wb
                    && !use_u_alive
                    && !state.d4_prefix_dep
                    && (has_d4 || has_d2)
                    && i64::from(total_d) > prev_d4
                {
                    state.d4_scratch.ensure_words(nw);
                    state.d4_scratch.total = i64::from(total_d);
                    for w in 0..nw {
                        let mut w0 = 0u64;
                        let mut w1 = 0u64;
                        let mut w2 = 0u64;
                        let mut live_w = sc.live[w];
                        let base = w << 6;
                        while live_w != 0 {
                            let tz = live_w.trailing_zeros() as usize;
                            live_w &= live_w - 1;
                            let v = base + tz;
                            if v >= ctx.n {
                                break;
                            }
                            let lv = sc.hm_load[v];
                            if lv == 0 {
                                continue;
                            }
                            let bit = 1u64 << tz;
                            if lv >= 4 {
                                w2 |= bit;
                            } else {
                                if (lv & 1) != 0 {
                                    w0 |= bit;
                                }
                                if (lv & 2) != 0 {
                                    w1 |= bit;
                                }
                            }
                        }
                        state.d4_scratch.b0[w] = w0;
                        state.d4_scratch.b1[w] = w1;
                        state.d4_scratch.b2[w] = w2;
                    }
                    state.d4_valid = true;
                    state.d4_pure_row_h = true;
                    state.d4_rc0_tight = false;
                    wrote_d4_back = true;
                }
                // Apply strict reduced-cost locks (`4 - load[v] > gap4_hm`, i.e., `load[v] < 4 - gap4_hm`)
                // when `0 <= gap4_hm <= 3` (`W7-C` atomic publish)!
                if exact_wt_ok && (0..=3).contains(&gap4_hm) {
                    let min_load = (4 - gap4_hm) as i16;
                    let mut locked_here = 0usize;
                    let mut new_live_cnt = 0usize;
                    for w in 0..nw {
                        let old_word = sc.live[w];
                        if old_word == 0 {
                            continue;
                        }
                        let mut kept = 0u64;
                        let mut bits = old_word;
                        let base = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let v = base + tz;
                            if v < ctx.n && sc.hm_load[v] >= min_load {
                                kept |= 1u64 << tz;
                            }
                        }
                        let dropped = old_word ^ kept;
                        if dropped != 0 {
                            locked_here += dropped.count_ones() as usize;
                            sc.live[w] = kept;
                            sc.fixed_zero[w] |= dropped;
                        }
                        new_live_cnt += kept.count_ones() as usize;
                    }
                    if locked_here == 0 {
                        if wrote_d4_back && gap4_hm == 0 {
                            state.d4_rc0_tight = true;
                        }
                    } else {
                        sc.stats_hypermoat_rc_locks =
                            sc.stats_hypermoat_rc_locks.saturating_add(locked_here as u64);
                        if new_live_cnt == 0 {
                            sc.stats_hypermoat_prunes = sc.stats_hypermoat_prunes.saturating_add(1);
                            if live_deps_u8 != 0 {
                                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            }
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        for wi in 0..mw {
                            let mut sw = sc.syndrome[wi];
                            let base = wi << 6;
                            while sw != 0 {
                                let r = base + (sw.trailing_zeros() as usize);
                                sw &= sw - 1;
                                if r < ctx.m {
                                    let mut has_live = false;
                                    for &q_u32 in code.hr(r) {
                                        let q = q_u32 as usize;
                                        if q < ctx.n && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0 {
                                            has_live = true;
                                            break;
                                        }
                                    }
                                    if !has_live {
                                        sc.stats_hypermoat_prunes =
                                            sc.stats_hypermoat_prunes.saturating_add(1);
                                        if live_deps_u8 != 0 {
                                            state.prefix_dep_events =
                                                state.prefix_dep_events.saturating_add(1);
                                        }
                                        state.set_trace_tag(trace_tag);
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                }
                            }
                        }
                        if allow_wb && state.u_alive.len() >= nw {
                            let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                            state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                            for w in 0..nw {
                                let m = sc.live[w];
                                state.u_alive[w] = m;
                                if m != 0 && track_u {
                                    SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                }
                            }
                            for w in nw..state.u_alive.len() {
                                state.u_alive[w] = 0;
                            }
                            state.u_alive_valid = true;
                            state.u_alive_count = new_live_cnt;
                            if !wrote_d4_back {
                                state.d4_valid = false;
                                state.d4_rc0_tight = false;
                            } else {
                                state.d4_rc0_tight = gap4_hm == 0;
                            }
                            if use_u_alive {
                                state.d4_prefix_dep = true;
                            }
                        }
                    }
                }
                if cfg.enable_local_tile
                    && ctx.local_tile.is_some()
                    && gap4 <= cfg.local_tile_max_gap4 as i64
                {
                    want_tile = true;
                }
            }
        }
    }

    // 3b. Wave-9 `CleanStrip-Dual` + Common-Charge Histogram (`#144`/`#145`):
    // Runs right after `F2-HyperMoat` and BEFORE `Local-Tile`/`QMITM`/`Pack-k`/`s18_tightker`.
    // STRICT MIXED-CERTIFICATE ISOLATION: never mutates `state.d4_scratch` or `state.d4_pure_row_h`,
    // never arms `d4_rc0_tight`, and ALWAYS clears `d4_rc0_tight` on strict `u_alive` shrink!
    if want_cleanstrip {
        if let Some(ref cat) = ctx.cleanstrip {
            sc.cleanstrip_seed_load.resize(ctx.n, 0);
            // Adapt pure-H Q12 seed in strict §3/§2.2 priority order:
            // Priority 0: Lossless `Q=60 -> Q=12` exact quantizer (`quantize_q60_to_q12_exact`) ->
            // Priority 1: HyperMoat(4)*3 -> Priority 2: D4(4)*3 -> Priority 3: D2(2)*6 -> 0.
            let mut seed_rhs: i64 = 0;
            let mut seed_ready = false;

            // Priority 0: Wave-10 `Q=60` Deep-SPD + HyperMoat(Q=60) exact lossless handoff (`#175` #3a).
            if let Some(tot60) = spd60_seed_tot {
                if let Some(rhs12) = spd60::quantize_q60_to_q12_exact(
                    &sc.spd60_load,
                    &sc.live,
                    ctx.n,
                    tot60,
                    &mut sc.cleanstrip_seed_load,
                ) {
                    seed_rhs = rhs12;
                    seed_ready = true;
                }
            }

            // Priority 1: Current pure-H HyperMoat result (scale 4 -> *3).
            if !seed_ready {
                if let Some(hm_d) = hm_seed_rhs {
                if hm_d >= 0 && sc.hm_load.len() >= ctx.n {
                    if let Some(rhs12) = i64::from(hm_d).checked_mul(3) {
                        sc.cleanstrip_seed_load[..ctx.n].fill(0);
                        let mut ok = true;
                        for w in 0..nw {
                            let mut bits = sc.live[w];
                            let base_v = w << 6;
                            while bits != 0 {
                                let tz = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let v = base_v + tz;
                                if v >= ctx.n {
                                    break;
                                }
                                let lv = sc.hm_load[v];
                                if !(0..=4).contains(&lv) {
                                    ok = false;
                                    break;
                                }
                                sc.cleanstrip_seed_load[v] = (lv as u8) * 3;
                            }
                            if !ok {
                                break;
                            }
                        }
                        if ok {
                            seed_rhs = rhs12;
                            seed_ready = true;
                        }
                    }
                }
            }
            }

            // Priority 2: Current valid pure-row-H D4 (scale 4 -> *3).
            if !seed_ready && has_d4 {
                if let Some(rhs12) = state.d4_scratch.total.checked_mul(3) {
                    sc.cleanstrip_seed_load[..ctx.n].fill(0);
                    let mut ok = true;
                    for w in 0..nw {
                        let mut bits = sc.live[w];
                        let base_v = w << 6;
                        let b0 = state.d4_scratch.b0[w];
                        let b1 = state.d4_scratch.b1[w];
                        let b2 = state.d4_scratch.b2[w];
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let v = base_v + tz;
                            if v >= ctx.n {
                                break;
                            }
                            let mask = 1u64 << tz;
                            let lv: u8 = if (b2 & mask) != 0 {
                                4
                            } else {
                                u8::from((b0 & mask) != 0) + (u8::from((b1 & mask) != 0) << 1)
                            };
                            if lv > 4 {
                                ok = false;
                                break;
                            }
                            sc.cleanstrip_seed_load[v] = lv * 3;
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok {
                        seed_rhs = rhs12;
                        seed_ready = true;
                    }
                }
            }

            // Priority 3: Current certified pure D2 (scale 2 -> *6).
            if !seed_ready && has_d2 {
                if let Some(rhs12) = state.completion_total.checked_mul(6) {
                    sc.cleanstrip_seed_load[..ctx.n].fill(0);
                    for w in 0..nw {
                        let fm = sc.live[w] & state.free_mask[w];
                        let g2 = state.load_ge2[w] & fm;
                        let g1 = (state.load_ge1[w] & fm) & !g2;
                        let mut any = g2 | g1;
                        let base_v = w << 6;
                        while any != 0 {
                            let tz = any.trailing_zeros() as usize;
                            any &= any - 1;
                            let v = base_v + tz;
                            if v >= ctx.n {
                                break;
                            }
                            let bit = 1u64 << tz;
                            sc.cleanstrip_seed_load[v] = if (g2 & bit) != 0 { 12 } else { 6 };
                        }
                    }
                    seed_rhs = rhs12;
                    seed_ready = true;
                }
            }

            // Priority 4: Zero fallback.
            if !seed_ready {
                sc.cleanstrip_seed_load[..ctx.n].fill(0);
                seed_rhs = 0;
            }

            // Extract sorted `P` (entire selected bitboard, including anchor) into reusable scratch.
            sc.cleanstrip_selected.clear();
            for w in 0..nw {
                let mut bits = sc.selected[w];
                let base_v = w << 6;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let v = base_v + tz;
                    if v < ctx.n {
                        sc.cleanstrip_selected.push(v);
                    }
                }
            }

            // Initialize/reuse worker-local CleanStrip scratch (allocates ONCE per catalog!).
            let cat_id = cat.identity_sha256();
            let need_init = match sc.cleanstrip_scratch {
                Some(ref cs) => cs.catalog_identity != cat_id,
                None => true,
            };
            if need_init {
                sc.cleanstrip_scratch = Some(cleanstrip::CleanStripScratch::for_catalog(cat));
            }
            if let Some(ref mut cs_sc) = sc.cleanstrip_scratch {
                sc.stats_cleanstrip_calls = sc.stats_cleanstrip_calls.saturating_add(1);
                let out = cleanstrip::probe_cleanstrip_q12(
                    cat,
                    cfg.cleanstrip_sector,
                    cleanstrip::CleanStripNode {
                        selected: &sc.cleanstrip_selected,
                        free: &sc.live[..nw],
                        budget: eff_b.min(ctx.n) as i64,
                    },
                    cleanstrip::PureH12 {
                        load: &sc.cleanstrip_seed_load[..ctx.n],
                        rhs: seed_rhs,
                    },
                    cs_sc,
                );
                match out {
                    cleanstrip::CleanStripOutcome::NoChange => {
                        sc.last_pre_s18_cs_gap12 = cs_sc.last_gap;
                    }
                    cleanstrip::CleanStripOutcome::Prune => {
                        sc.stats_cleanstrip_prunes = sc.stats_cleanstrip_prunes.saturating_add(1);
                        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                        state.set_trace_tag(trace_tag);
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    cleanstrip::CleanStripOutcome::Locks { removed, gap } => {
                        sc.last_pre_s18_cs_gap12 = cs_sc.last_gap;
                        let intersect_existing_u =
                            state.u_alive_valid && state.u_alive.len() >= nw;
                        // Wave-11 `SecH` `gap >= 4` lock-storm throttle (`#241` §3.3 + `#242` Guard #5):
                        // When `gap >= 4` in non-V sectors, check if ANY newly dropped site hits an
                        // unsatisfied check in `sc.syndrome`. If zero odd checks are affected, skip
                        // mutating BOTH `state.u_alive` AND `sc.live`/`sc.fixed_zero` (zero divergence!).
                        let mut apply_locks = true;
                        if gap >= 4 && cfg.cleanstrip_sector != cleanstrip::CLEANSTRIP_SECTOR_V {
                            let mut hits_odd = false;
                            'sech_throttle: for wi in 0..mw {
                                let mut sw = sc.syndrome[wi];
                                let base = wi << 6;
                                while sw != 0 {
                                    let r = base + (sw.trailing_zeros() as usize);
                                    sw &= sw - 1;
                                    if r < ctx.m {
                                        for &q_u32 in code.hr(r) {
                                            let q = q_u32 as usize;
                                            if q < ctx.n {
                                                let qw = q >> 6;
                                                let qbit = 1u64 << (q & 63);
                                                let old_w = sc.live[qw];
                                                if (old_w & qbit) != 0 {
                                                    let mut kept = old_w & cs_sc.keep[qw];
                                                    if exact_wt_ok && intersect_existing_u {
                                                        kept &= state.u_alive[qw];
                                                    }
                                                    if (kept & qbit) == 0 {
                                                        hits_odd = true;
                                                        break 'sech_throttle;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            apply_locks = hits_odd;
                        }
                        if apply_locks {
                        sc.stats_cleanstrip_locks =
                            sc.stats_cleanstrip_locks.saturating_add(removed as u64);
                        live_deps_u8 = 1;
                        let mut new_live_cnt = 0usize;
                        for w in 0..nw {
                            let old_w = sc.live[w];
                            let mut kept = old_w & cs_sc.keep[w];
                            if exact_wt_ok && intersect_existing_u {
                                kept &= state.u_alive[w];
                            }
                            let dropped = old_w ^ kept;
                            if dropped != 0 {
                                sc.live[w] = kept;
                                sc.fixed_zero[w] |= dropped;
                            }
                            new_live_cnt += kept.count_ones() as usize;
                        }
                        // Count a single dependence event for this application even if shrink prunes (`§5`).
                        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                        // STRICT ISOLATION: clear `d4_rc0_tight`, never touch `d4_scratch` or `d4_pure_row_h`!
                        // `#152` Blocker #1: guard `state.u_alive` writeback on `exact_wt_ok` (matching
                        // HyperMoat:1482) AND strictly intersect prior `state.u_alive` so it can NEVER widen!
                        state.d4_rc0_tight = false;
                        if exact_wt_ok && state.u_alive.len() >= nw {
                            let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                            state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                            for w in 0..nw {
                                let m = sc.live[w];
                                state.u_alive[w] = m;
                                if m != 0 && track_u {
                                    SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                }
                            }
                            for w in nw..state.u_alive.len() {
                                state.u_alive[w] = 0;
                            }
                            state.u_alive_valid = true;
                            state.u_alive_count = new_live_cnt;
                            state.d4_prefix_dep = true;
                        }
                        // Post-shrink emptiness checks (total live, odd raw checks, and H-sector odd rows).
                        let mut empty_prune = new_live_cnt == 0;
                        if !empty_prune {
                            'check_raw: for wi in 0..mw {
                                let mut sw = sc.syndrome[wi];
                                let base = wi << 6;
                                while sw != 0 {
                                    let r = base + (sw.trailing_zeros() as usize);
                                    sw &= sw - 1;
                                    if r < ctx.m {
                                        let mut has_live = false;
                                        for &q_u32 in code.hr(r) {
                                            let q = q_u32 as usize;
                                            if q < ctx.n
                                                && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                            {
                                                has_live = true;
                                                break;
                                            }
                                        }
                                        if !has_live {
                                            empty_prune = true;
                                            break 'check_raw;
                                        }
                                    }
                                }
                            }
                        }
                        if !empty_prune
                            && matches!(
                                cfg.cleanstrip_sector,
                                cleanstrip::CLEANSTRIP_SECTOR_H
                                    | cleanstrip::CLEANSTRIP_SECTOR_H_THIN
                                    | cleanstrip::CLEANSTRIP_SECTOR_H_REM
                            )
                        {
                            'check_rule_c: for st in cat.v.strips.iter() {
                                let n_rows = st.rows.len();
                                for r_local in 0..n_rows {
                                    if ((cs_sc.raw[st.raw0 + (r_local >> 6)] >> (r_local & 63)) & 1)
                                        == 0
                                    {
                                        continue;
                                    }
                                    let mut has_live = false;
                                    for &q_u32 in st.rows.get(r_local) {
                                        let q = q_u32 as usize;
                                        if q < ctx.n && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0 {
                                            has_live = true;
                                            break;
                                        }
                                    }
                                    if !has_live {
                                        empty_prune = true;
                                        break 'check_rule_c;
                                    }
                                }
                            }
                        }
                        // `#175` Guard #2b: `V_s` Rule-C odd-row emptiness check STRICTLY in `HRem` ONLY!
                        if !empty_prune
                            && cfg.cleanstrip_sector == cleanstrip::CLEANSTRIP_SECTOR_H_REM
                        {
                            if let Some(ref hs) = cat.h_subsplit {
                                'check_rule_c_vs: for r_idx in 0..hs.vs_rows.len() {
                                    if ((cs_sc.raw[hs.vs_raw0 + (r_idx >> 6)] >> (r_idx & 63)) & 1)
                                        == 0
                                    {
                                        continue;
                                    }
                                    let mut has_live = false;
                                    for &q_u32 in hs.vs_rows.get(r_idx) {
                                        let q = q_u32 as usize;
                                        if q < ctx.n && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0 {
                                            has_live = true;
                                            break;
                                        }
                                    }
                                    if !has_live {
                                        empty_prune = true;
                                        break 'check_rule_c_vs;
                                    }
                                }
                            }
                        }
                        if empty_prune {
                            sc.stats_cleanstrip_prunes =
                                sc.stats_cleanstrip_prunes.saturating_add(1);
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        }
                    }
                }
            }
        }
    }

    // 4. Wave-4/7 `Local-Tile`: indexed `IsolatedRootTile` + sparse odd-only scalar (`eff_b <= 5`)
    // + zero-alloc sparse Dynamic D16 Neighborhood Repair (`gap4 <= 6` / `gap16 <= 24`).
    if want_tile {
        let mut tile_called = false;
        if !ctx.isolated_roots.is_empty() && ctx.isolated_roots_by_row.len() >= ctx.m {
            tile_called = true;
            for wi in 0..mw {
                let mut sw = sc.syndrome[wi];
                let base = wi << 6;
                while sw != 0 {
                    let r = base + (sw.trailing_zeros() as usize);
                    sw &= sw - 1;
                    if r < ctx.m {
                        for &iso_idx in &ctx.isolated_roots_by_row[r] {
                            let iso = &ctx.isolated_roots[iso_idx as usize];
                            if let Some(k) = iso.match_isolated_root(&sc.syndrome) {
                                if usize::from(k) > eff_b {
                                    sc.stats_local_tile_calls =
                                        sc.stats_local_tile_calls.saturating_add(1);
                                    sc.stats_local_tile_prunes =
                                        sc.stats_local_tile_prunes.saturating_add(1);
                                    state.set_trace_tag(trace_tag);
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(ref tile_pair) = ctx.local_tile {
            if eff_b <= 5 {
                tile_called = true;
                if sc
                    .tile_scratch
                    .check_raw_dist_exceeds(tile_pair, &sc.syndrome, eff_b)
                {
                    sc.stats_local_tile_calls = sc.stats_local_tile_calls.saturating_add(1);
                    sc.stats_local_tile_prunes = sc.stats_local_tile_prunes.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            }
            if gap4 <= cfg.local_tile_max_gap4 as i64 && state.sw >= 2 {
                tile_called = true;
                let repaired = sc.tile_scratch.repair_sparse_d16(
                    tile_pair,
                    &sc.syndrome,
                    &sc.live,
                    eff_b as u64,
                );
                if repaired.prunes(eff_b as u64) {
                    sc.stats_local_tile_calls = sc.stats_local_tile_calls.saturating_add(1);
                    sc.stats_local_tile_prunes = sc.stats_local_tile_prunes.saturating_add(1);
                    if live_deps_u8 != 0 {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
            }
        }
        if tile_called {
            sc.stats_local_tile_calls = sc.stats_local_tile_calls.saturating_add(1);
        }
    }

    // 5. Wave-3/4/7 Quotient-MITM (`W7-A` Strict `Prefix-Dom` + `Pack-k` + Direct `QMITM` `B<=6`).
    if (want_prefix_dom || want_pack_k || want_qmitm) && has_qmitm_sec {
        if let (Some(sec), Some(expected_action)) = (qmitm_sector, ctx.qmitm_action.as_ref()) {
            if sec.belongs_to(expected_action) {
                let verify_nontrivial = |phys: &[usize]| -> bool {
                    if phys.is_empty() {
                        return false;
                    }
                    if let Some(anchor) = cfg.domain_fixed_anchor {
                        if !phys.contains(&(anchor as usize)) {
                            return false;
                        }
                    }
                    if !effective_f_slice.is_empty() {
                        for &q in phys {
                            if ((effective_f_slice.get(q >> 6).copied().unwrap_or(0) >> (q & 63)) & 1)
                                != 0
                            {
                                return false;
                            }
                        }
                    }
                    if code.parity.even && (phys.len() & 1) != 0 {
                        return false;
                    }
                    if phys.len() > wt + eff_b {
                        return false;
                    }
                    with_site_words_usize(code.n, code.n_words, phys, |bits| {
                        for r in 0..code.m {
                            let mut p = 0u32;
                            for &q_u32 in code.hr(r) {
                                let q = q_u32 as usize;
                                p ^= ((bits[q >> 6] >> (q & 63)) & 1) as u32;
                            }
                            if p != 0 {
                                return false;
                            }
                        }
                        code.g == 0 || code.stab_basis.is_nontrivial_words(bits)
                    })
                    .unwrap_or(false)
                };

                let is_in_stab_rowspace = |z: &[usize]| -> bool {
                    if code.g == 0 {
                        return z.is_empty();
                    }
                    with_site_words_usize(code.n, code.n_words, z, |bits| {
                        !code.stab_basis.is_nontrivial_words(bits)
                    })
                    .unwrap_or(false)
                };

                // 5a. Wave-7 `W7-A` Strict-Weight `Prefix-Dom` / `Sub-Prefix-Dom` (`wt in 4..=20`)!
                if want_prefix_dom {
                    let max_rep_w = if sec.header().rows4 > 0 {
                        4
                    } else if sec.header().rows3 > 0 {
                        3
                    } else {
                        0
                    };
                    if max_rep_w > 0 {
                        sc.stats_prefix_dom_calls =
                            sc.stats_prefix_dom_calls.saturating_add(1);
                        sc.prefix_sites_buf.clear();
                        sc.prefix_sites_buf
                            .extend(state.selected_list.iter().map(|&q| q as usize));
                        if equal_pdom_guard.is_enabled() {
                            if let Ok(pd) = qmitm::check_prefix_dom(
                                sec,
                                equal_pdom_guard,
                                &sc.prefix_sites_buf,
                                &ctx.s2_site_rank,
                                max_rep_w,
                                is_in_stab_rowspace,
                                verify_nontrivial,
                            ) {
                                match pd {
                                    qmitm::PrefixDomResult::Dominated => {
                                        sc.stats_prefix_dom_prunes =
                                            sc.stats_prefix_dom_prunes.saturating_add(1);
                                        state.hom_dep_events =
                                            state.hom_dep_events.saturating_add(1);
                                        state.prefix_dep_events =
                                            state.prefix_dep_events.saturating_add(1);
                                        state.set_trace_tag(trace_tag);
                                        return PruneDecision::Prune(PruneReason::Coset);
                                    }
                                    qmitm::PrefixDomResult::Witness(mut z) => {
                                        z.sort_unstable();
                                        z.dedup();
                                        if verify_nontrivial(&z) {
                                            sc.stats_qmitm_witnesses =
                                                sc.stats_qmitm_witnesses.saturating_add(1);
                                            return PruneDecision::Witness(Witness {
                                                weight: z.len(),
                                                support: z,
                                            });
                                        }
                                    }
                                    qmitm::PrefixDomResult::Continue => {}
                                }
                            }
                        } else if strict_pdom_guard.is_enabled() {
                            let anchor_usize = cfg.domain_fixed_anchor.map(|a| a as usize);
                            // Probe 1: full `selected \ {anchor}` prefix (zero-alloc!).
                            let mut strict_hit = qmitm::check_prefix_dom_strict_with_scratch(
                                sec,
                                strict_pdom_guard,
                                &sc.prefix_sites_buf,
                                anchor_usize,
                                effective_f_slice,
                                max_rep_w,
                                &mut sc.prefix_dom_scratch,
                                is_in_stab_rowspace,
                                verify_nontrivial,
                            )
                            .unwrap_or(qmitm::PrefixDomResult::Continue);
                            // Probe 2: Sub-Prefix-Dom checking trailing 4-subsets (`rows3 > 0`, `|q|<=3`)
                            // AND trailing 5-subsets (`rows4 > 0`, `|q|<=4`) containing `last_site`!
                            if matches!(strict_hit, qmitm::PrefixDomResult::Continue) {
                                let total = sc.prefix_sites_buf.len();
                                if total >= 5 {
                                    let last_site = sc.prefix_sites_buf[total - 1];
                                    if anchor_usize != Some(last_site) {
                                        let mut window = [0usize; 5];
                                        for (sub_k, cap_w) in [(4usize, 3usize), (5usize, 4usize)] {
                                            if cap_w > max_rep_w || total < sub_k + 1 {
                                                continue;
                                            }
                                            let max_windows =
                                                (total - 1).saturating_sub(sub_k - 2).min(4);
                                            for off in 0..max_windows {
                                                let start = total - 1 - (sub_k - 1) - off;
                                                for i in 0..(sub_k - 1) {
                                                    window[i] = sc.prefix_sites_buf[start + i];
                                                }
                                                window[sub_k - 1] = last_site;
                                                if let Ok(pd) =
                                                    qmitm::check_prefix_dom_strict_with_scratch(
                                                        sec,
                                                        strict_pdom_guard,
                                                        &window[..sub_k],
                                                        anchor_usize,
                                                        effective_f_slice,
                                                        cap_w,
                                                        &mut sc.prefix_dom_scratch,
                                                        is_in_stab_rowspace,
                                                        verify_nontrivial,
                                                    )
                                                {
                                                    if !matches!(pd, qmitm::PrefixDomResult::Continue)
                                                    {
                                                        strict_hit = pd;
                                                        break;
                                                    }
                                                }
                                            }
                                            if !matches!(strict_hit, qmitm::PrefixDomResult::Continue)
                                            {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            match strict_hit {
                                qmitm::PrefixDomResult::Dominated => {
                                    sc.stats_prefix_dom_prunes =
                                        sc.stats_prefix_dom_prunes.saturating_add(1);
                                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                    state.set_trace_tag(trace_tag);
                                    return PruneDecision::Prune(PruneReason::Coset);
                                }
                                qmitm::PrefixDomResult::Witness(mut z) => {
                                    z.sort_unstable();
                                    z.dedup();
                                    if verify_nontrivial(&z) {
                                        sc.stats_qmitm_witnesses =
                                            sc.stats_qmitm_witnesses.saturating_add(1);
                                        return PruneDecision::Witness(Witness {
                                            weight: z.len(),
                                            support: z,
                                        });
                                    }
                                }
                                qmitm::PrefixDomResult::Continue => {}
                            }
                        }
                    }
                }

                // 5b/5c. `Pack-k` (`B = 4..7/8`) + Direct `QMITM` (`B <= 6`).
                let max_exact_w = if sec.header().rows4 > 0 {
                    4
                } else if sec.header().rows3 > 0 {
                    3
                } else {
                    0
                };
                let run_pack_k = want_pack_k
                    && max_exact_w >= 3
                    && eff_b > max_exact_w
                    && eff_b <= max_exact_w + 4;
                let run_direct = want_qmitm;

                if run_pack_k || run_direct {
                    sc.qmitm_residual.clear();
                    for (w_idx, &word) in sc.syndrome.iter().enumerate() {
                        let mut x = word;
                        while x != 0 {
                            let tz = x.trailing_zeros() as usize;
                            sc.qmitm_residual.push((w_idx << 6) + tz);
                            x &= x - 1;
                        }
                    }
                    sc.qmitm_live.resize(ctx.n, false);
                    sc.qmitm_forbidden.resize(ctx.n, false);
                    sc.qmitm_already.resize(ctx.n, false);
                    for q in 0..ctx.n {
                        let w = q >> 6;
                        let bit = 1u64 << (q & 63);
                        sc.qmitm_live[q] = (sc.live[w] & bit) != 0;
                        sc.qmitm_forbidden[q] = (sc.fixed_zero[w] & bit) != 0;
                        sc.qmitm_already[q] = (sc.selected[w] & bit) != 0;
                    }

                    if run_pack_k {
                        let k = eff_b - max_exact_w;
                        if k >= 1 && k <= 4 {
                            sc.stats_pack_k_calls = sc.stats_pack_k_calls.saturating_add(1);
                            sc.pack_k_odd_pool.clear();
                            sc.pack_k_odd_ranges.clear();
                            for &r in &sc.qmitm_residual {
                                let start = sc.pack_k_odd_pool.len();
                                for &q_u32 in code.hr(r) {
                                    let q = q_u32 as usize;
                                    if q < ctx.n
                                        && sc.qmitm_live[q]
                                        && !sc.qmitm_forbidden[q]
                                        && !sc.qmitm_already[q]
                                    {
                                        sc.pack_k_odd_pool.push(q);
                                    }
                                }
                                let sub = &mut sc.pack_k_odd_pool[start..];
                                sub.sort_unstable();
                                let mut uniq = 0usize;
                                for i in 0..sub.len() {
                                    if i == 0 || sub[i] != sub[i - 1] {
                                        sub[uniq] = sub[i];
                                        uniq += 1;
                                    }
                                }
                                sc.pack_k_odd_pool.truncate(start + uniq);
                                sc.pack_k_odd_ranges.push((uniq, r, start));
                            }
                            sc.pack_k_odd_ranges.sort_unstable();
                            sc.pack_k_used_q.resize(ctx.n, false);
                            sc.pack_k_used_q.fill(false);
                            sc.pack_k_chosen_ranges.clear();
                            for &(len, _r, start) in &sc.pack_k_odd_ranges {
                                if sc.pack_k_chosen_ranges.len() == k {
                                    break;
                                }
                                let slice = &sc.pack_k_odd_pool[start..start + len];
                                if slice.is_empty()
                                    || slice.iter().all(|&q| !sc.pack_k_used_q[q])
                                {
                                    for &q in slice {
                                        sc.pack_k_used_q[q] = true;
                                    }
                                    sc.pack_k_chosen_ranges.push((start, start + len));
                                }
                            }
                            if sc.pack_k_chosen_ranges.len() == k {
                                let mut pack_slices: [&[usize]; 4] = [&[]; 4];
                                for (i, &(lo, hi)) in sc.pack_k_chosen_ranges.iter().enumerate() {
                                    pack_slices[i] = &sc.pack_k_odd_pool[lo..hi];
                                }
                                if let Ok(pk) = qmitm::close_pack_k_mitm(
                                    sec,
                                    &sc.qmitm_residual,
                                    eff_b,
                                    &pack_slices[..k],
                                    &sc.qmitm_live,
                                    &sc.qmitm_forbidden,
                                    &sc.qmitm_already,
                                    cfg.exclusion_floor,
                                    cfg.pack_k_max_probes,
                                    is_in_stab_rowspace,
                                    verify_nontrivial,
                                ) {
                                    match pk {
                                        qmitm::PackClose::Empty(basis) => {
                                            sc.stats_pack_k_prunes =
                                                sc.stats_pack_k_prunes.saturating_add(1);
                                            if matches!(basis, qmitm::FailureBasis::LogicalOrPrefix)
                                                || live_deps_u8 != 0
                                            {
                                                state.hom_dep_events =
                                                    state.hom_dep_events.saturating_add(1);
                                                state.prefix_dep_events =
                                                    state.prefix_dep_events.saturating_add(1);
                                            }
                                            state.set_trace_tag(trace_tag);
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                        qmitm::PackClose::Witness(added) => {
                                            let mut support: Vec<usize> = state
                                                .selected_list
                                                .iter()
                                                .map(|&q| q as usize)
                                                .chain(added)
                                                .collect();
                                            support.sort_unstable();
                                            support.dedup();
                                            if verify_nontrivial(&support) {
                                                sc.stats_pack_k_witnesses =
                                                    sc.stats_pack_k_witnesses.saturating_add(1);
                                                return PruneDecision::Witness(Witness {
                                                    weight: support.len(),
                                                    support,
                                                });
                                            }
                                        }
                                        qmitm::PackClose::Defer => {}
                                    }
                                }
                            }
                        }
                    }

                    if run_direct {
                        sc.stats_qmitm_calls = sc.stats_qmitm_calls.saturating_add(1);
                        if let Ok(res) = qmitm::probe_quotient_mitm(
                            sec,
                            &sc.qmitm_residual,
                            eff_b,
                            &sc.qmitm_live,
                            &sc.qmitm_forbidden,
                            &sc.qmitm_already,
                            verify_nontrivial,
                        ) {
                            match res {
                                qmitm::ProbeResult::Impossible => {
                                    sc.stats_qmitm_prunes =
                                        sc.stats_qmitm_prunes.saturating_add(1);
                                    let pure_bloom_miss = sec.header().flags & 0x7f
                                        == qmitm::Profile::CompactOsg as u8
                                        && eff_b <= 3;
                                    if !pure_bloom_miss {
                                        state.hom_dep_events =
                                            state.hom_dep_events.saturating_add(1);
                                        state.prefix_dep_events =
                                            state.prefix_dep_events.saturating_add(1);
                                    }
                                    state.set_trace_tag(trace_tag);
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                                qmitm::ProbeResult::Found(added) => {
                                    let mut support: Vec<usize> = state
                                        .selected_list
                                        .iter()
                                        .map(|&q| q as usize)
                                        .chain(added)
                                        .collect();
                                    support.sort_unstable();
                                    support.dedup();
                                    if verify_nontrivial(&support) {
                                        sc.stats_qmitm_witnesses =
                                            sc.stats_qmitm_witnesses.saturating_add(1);
                                        return PruneDecision::Witness(Witness {
                                            weight: support.len(),
                                            support,
                                        });
                                    }
                                }
                                qmitm::ProbeResult::Defer => {}
                            }
                        }
                    }
                }
            }
        }
    }

    PruneDecision::Continue
}

/// Wave-11 `G7` (`#243` Zero-Collision Contract): export deduplicated certified `rc_forced`
/// (`x_j = 1`) sites onto `sc.last_rc_forced_{ones,hom,pdep}` for immediate trail restart in `p0.rs`.
/// Returns `true` iff at least one live forced site was exported.
#[inline]
#[allow(clippy::too_many_arguments)]
fn export_box_dual_rc_forced(
    n: usize,
    live: &[u64],
    rc_forced_glob: &[u32],
    used_hom_cuts: bool,
    live_deps_u8: u8,
    exact_wt_ok: bool,
    stop_after_prepare: bool,
    s12_exact_wt: bool,
    out_ones: &mut Vec<usize>,
    out_hom: &mut bool,
    out_pdep: &mut bool,
    stat_restarts: &mut u64,
) -> bool {
    if rc_forced_glob.is_empty()
        || !exact_wt_ok
        || stop_after_prepare
        || (used_hom_cuts && s12_exact_wt)
    {
        return false;
    }
    out_ones.clear();
    for &q_u32 in rc_forced_glob {
        let q = q_u32 as usize;
        if q < n && ((live[q >> 6] >> (q & 63)) & 1) != 0 {
            out_ones.push(q);
        }
    }
    out_ones.sort_unstable();
    out_ones.dedup();
    if out_ones.is_empty() {
        return false;
    }
    *out_hom = used_hom_cuts;
    *out_pdep = used_hom_cuts || live_deps_u8 != 0;
    *stat_restarts = stat_restarts.saturating_add(1);
    true
}

/// Wave-7 Stage 2 (Post-`post_dual_w6` survivors ONLY, `#110`):
/// Runs heavy tail/tight-gap engines ONLY on nodes surviving `S18`/`Coker`:
/// tight-gap `Graph-TJoin` (`gap4 <= 4` in Tier 2, OFF in Tier 1), `Coset-12` (explicit),
/// cached `A2` (`8 MiB`-capped `A2Scratch`, explicit), and bounded `CDCL-XOR` leaf oracle.
#[allow(clippy::too_many_arguments)]
pub fn probe_w35_bounds_post_s18(
    ctx: &W35BoundsContext,
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_coset: bool,
    cfg: &W35BoundsConfig,
    domain_fixed_zero: &[u64],
    sc: &mut W35BoundsScratch,
    trace_tag: &'static str,
) -> PruneDecision {
    sc.last_rc_branch_row = None;
    sc.last_rc_branch_sites.clear();
    sc.last_rc_forced_ones.clear();
    sc.last_rc_forced_hom = false;
    sc.last_rc_forced_pdep = false;
    let cs_gap12_opt = sc.last_pre_s18_cs_gap12.take();
    if state.sw <= 0 || code.n == 0 || !ctx.matches_code(code) {
        return PruneDecision::Continue;
    }
    let nw = words_for(ctx.n);
    let mw = words_for(ctx.m);
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    if eff_b == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let exact_wt_ok = !state.s12_exact_wt || code.parity.even;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw && exact_wt_ok;
    let has_d4 = state.d4_valid
        && state.d4_pure_row_h
        && state.d4_scratch.total >= 0
        && state.d4_scratch.b0.len() >= nw
        && state.d4_scratch.b1.len() >= nw
        && state.d4_scratch.b2.len() >= nw
        && exact_wt_ok
        && (!state.d4_prefix_dep || use_u_alive);
    let has_d2 = state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0
        && state.load_ge1.len() >= nw
        && state.load_ge2.len() >= nw
        && state.free_mask.len() >= nw
        && exact_wt_ok;
    let eff_b_i128 = i128::from(eff_b.min(ctx.n) as u64);
    // Wave-11 `G10` (`#245`/`#246`): use exact `lb = 0 => 4 * eff_b` fallback (NEVER `i64::MAX` leak!).
    let gap4_i128: i128 = if has_d4 {
        4i128 * eff_b_i128 - i128::from(state.d4_scratch.total)
    } else if state.completion_denom == 2 && state.completion_total > 0 {
        4i128 * eff_b_i128 - 2i128 * i128::from(state.completion_total)
    } else {
        4i128 * eff_b_i128
    };
    let mut gap4: i64 = gap4_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
    if has_d4 && gap4 < 0 {
        if state.d4_prefix_dep || use_u_alive {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let want_gtj = cfg.enable_graph_tjoin
        && ctx.graph_tjoin.is_some()
        && cfg.graph_tjoin_max_graphs > 0
        && state.sw >= 2
        && ((has_d4 && gap4 <= cfg.graph_tjoin_max_gap4 as i64)
            || (!has_d4 && eff_b <= cfg.graph_tjoin_max_budget));
    let want_coset = cfg.enable_coset_12
        && allow_coset
        && !state.s12_exact_wt
        && !state.stop_after_prepare
        && !cfg.requires_original_witness_trace
        && cfg.complete_union_verdict
        && ctx.translation_bank.is_some()
        && wt >= 3
        && wt <= 16;
    let want_a2 = cfg.enable_a2_full_live
        && ctx.a2_frame.is_some()
        && (eff_b <= cfg.a2_max_budget || gap4 <= 4);
    let want_cdcl = cfg.enable_cdcl_leaf && eff_b <= cfg.cdcl_max_budget;
    let want_spd60_post = (cfg.enable_spd60 || cfg.enable_coker60)
        && state.sw >= 2
        && (gap4 <= 28 || (!has_d4 && eff_b <= 12));
    // Wave-12 `#276` top-ply online `BoxDual` admission: strictly `wt <= 4 && eff_b >= 20`
    // (`<1%` of nodes!) on all large codes (`code.n >= 512`), while preserving small-code unit/CLI
    // fixtures (`code.n < 512` or explicit low `box_dual_min_budget < 5`).
    let bd_min_b = if code.n >= 512 && (5..=6).contains(&cfg.box_dual_min_budget) {
        20
    } else if cfg.box_dual_min_budget == 6 && code.max_row <= 8 {
        5
    } else {
        cfg.box_dual_min_budget
    };
    let bd_gap_lim = if cfg.enable_cleanstrip {
        cfg.box_dual_max_gap4
    } else {
        cfg.box_dual_max_gap4.min(32)
    };
    // `#270` Guard #5: fold `bd_cs_ok` early into `want_box_dual_gate` so BB `SecV` skips `populate_snapshot`!
    let bd_cs_ok = !cfg.enable_cleanstrip
        || (cfg.cleanstrip_sector != cleanstrip::CLEANSTRIP_SECTOR_V
            && cs_gap12_opt.is_none_or(|g12| g12 <= 48));
    let bd_top_ply_ok = wt <= cfg.box_dual_max_wt && eff_b >= bd_min_b;
    let want_box_dual_gate = cfg.enable_box_dual
        && bd_cs_ok
        && bd_top_ply_ok
        && (gap4 <= bd_gap_lim || want_spd60_post);
    let want_bd512_post = cfg.enable_box_dual512 && ctx.box_dual512.is_some() && state.sw >= 2;

    if !(want_gtj
        || want_coset
        || want_a2
        || want_cdcl
        || want_spd60_post
        || want_box_dual_gate
        || want_bd512_post)
    {
        return PruneDecision::Continue;
    }

    let mut live_cnt = populate_snapshot(ctx, state, nw, mw, use_u_alive, sc);
    let has_domain_f = populate_effective_domain_f(
        ctx,
        code,
        nw,
        domain_fixed_zero,
        cfg.domain_fixed_anchor,
        &mut sc.effective_domain_f,
    );
    let effective_f_slice: &[u64] = if has_domain_f {
        &sc.effective_domain_f
    } else {
        &[]
    };
    let mut live_deps_u8 = if (use_u_alive && state.d4_prefix_dep) || (has_d4 && state.d4_prefix_dep) {
        1u8
    } else {
        0u8
    };

    // 0a. Wave-12B Lever #1 (`W35BD512`, `< 1 us` online in `PostS18` + `G7` `rc_forced` +
    //     zero-LP handoff to `RC-WRREF` & `Q=1024` Bridge, `#281` Guards #1–#4):
    if want_bd512_post && live_cnt > 0 {
        if let Some(ref bd512) = ctx.box_dual512 {
            sc.stats_box_dual512_calls = sc.stats_box_dual512_calls.saturating_add(1);
            sc.cleanstrip_selected.clear();
            for w in 0..nw {
                let mut bits = sc.selected[w];
                let base_v = w << 6;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let v = base_v + tz;
                    if v < ctx.n {
                        sc.cleanstrip_selected.push(v);
                    }
                }
            }
            let allow_stab_caps = allow_coset
                && !state.s12_exact_wt
                && cfg.complete_union_verdict
                && !cfg.requires_original_witness_trace
                && !state.stop_after_prepare;
            match bd512.probe_node(
                &sc.live,
                &sc.syndrome,
                &sc.cleanstrip_selected,
                eff_b,
                effective_f_slice,
                cfg.domain_fixed_anchor.map(|a| a as usize),
                allow_stab_caps,
                true, // `PostS18`: `G7` `rc_forced` enabled (`#281` Guard #4)!
                &mut sc.box_dual512_scratch,
            ) {
                box_dual512::BoxDual512Outcome::Pruned { used_hom } => {
                    sc.stats_box_dual512_prunes = sc.stats_box_dual512_prunes.saturating_add(1);
                    if used_hom {
                        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    } else if live_deps_u8 != 0 {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                box_dual512::BoxDual512Outcome::Tight {
                    lane,
                    gap_q,
                    used_hom,
                    rc_banned_len,
                    rc_forced_len,
                    ..
                } => {
                    sc.stats_box_dual512_tights = sc.stats_box_dual512_tights.saturating_add(1);
                    let q_i64 = i64::from(bd512.q_scale);
                    let gap4_bd512 = (i64::from(gap_q).saturating_mul(4) + q_i64 - 1) / q_i64;
                    if gap4_bd512 < gap4 {
                        gap4 = gap4_bd512;
                    }
                    if rc_banned_len > 0 {
                        sc.smin_lock_mask.clear();
                        sc.smin_lock_mask.resize(nw, 0);
                        for &q_u32 in &sc.box_dual512_scratch.rc_banned_glob {
                            let q = q_u32 as usize;
                            if q < ctx.n {
                                sc.smin_lock_mask[q >> 6] |= 1u64 << (q & 63);
                            }
                        }
                        for wi in 0..mw {
                            let mut sw = sc.syndrome[wi];
                            let base = wi << 6;
                            while sw != 0 {
                                let r = base + (sw.trailing_zeros() as usize);
                                sw &= sw - 1;
                                if r < ctx.m {
                                    let mut has_surv = false;
                                    for &q_u32 in code.hr(r) {
                                        let q = q_u32 as usize;
                                        if q < ctx.n
                                            && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                            && ((sc.smin_lock_mask[q >> 6] >> (q & 63)) & 1) == 0
                                        {
                                            has_surv = true;
                                            break;
                                        }
                                    }
                                    if !has_surv {
                                        sc.stats_box_dual512_prunes =
                                            sc.stats_box_dual512_prunes.saturating_add(1);
                                        if used_hom {
                                            state.hom_dep_events =
                                                state.hom_dep_events.saturating_add(1);
                                            state.prefix_dep_events =
                                                state.prefix_dep_events.saturating_add(1);
                                        } else if live_deps_u8 != 0 {
                                            state.prefix_dep_events =
                                                state.prefix_dep_events.saturating_add(1);
                                        }
                                        state.set_trace_tag(trace_tag);
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                }
                            }
                        }
                        if exact_wt_ok {
                            let intersect_u = state.u_alive_valid && state.u_alive.len() >= nw;
                            let mut locked_here = 0usize;
                            let mut new_live_cnt = 0usize;
                            for w in 0..nw {
                                let old_w = sc.live[w];
                                let mut kept = old_w & !sc.smin_lock_mask[w];
                                if intersect_u {
                                    kept &= state.u_alive[w];
                                }
                                let dropped = old_w ^ kept;
                                if dropped != 0 {
                                    locked_here += dropped.count_ones() as usize;
                                    sc.live[w] = kept;
                                    sc.fixed_zero[w] |= dropped;
                                }
                                new_live_cnt += kept.count_ones() as usize;
                            }
                            if locked_here > 0 {
                                live_cnt = new_live_cnt;
                                live_deps_u8 = 1;
                                sc.stats_box_dual512_locks = sc
                                    .stats_box_dual512_locks
                                    .saturating_add(locked_here as u64);
                                if used_hom {
                                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                }
                                state.d4_valid = false;
                                state.d4_rc0_tight = false;
                                if state.u_alive.len() >= nw {
                                    let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                                    state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                                    for w in 0..nw {
                                        let m = sc.live[w];
                                        state.u_alive[w] = m;
                                        if m != 0 && track_u {
                                            SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                        }
                                    }
                                    for w in nw..state.u_alive.len() {
                                        state.u_alive[w] = 0;
                                    }
                                    state.u_alive_valid = true;
                                    state.u_alive_count = new_live_cnt;
                                    if used_hom || use_u_alive {
                                        state.d4_prefix_dep = true;
                                    }
                                }
                                if new_live_cnt == 0 {
                                    sc.stats_box_dual512_prunes =
                                        sc.stats_box_dual512_prunes.saturating_add(1);
                                    if !used_hom {
                                        state.prefix_dep_events =
                                            state.prefix_dep_events.saturating_add(1);
                                    }
                                    state.set_trace_tag(trace_tag);
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                            }
                        }
                    }

                    // Stage-3 `G7` `rc_forced` export (`PostS18` ONLY, post-lock `live_deps_u8`!).
                    if rc_forced_len > 0
                        && export_box_dual_rc_forced(
                            ctx.n,
                            &sc.live,
                            &sc.box_dual512_scratch.rc_forced_glob,
                            used_hom,
                            live_deps_u8,
                            exact_wt_ok,
                            state.stop_after_prepare,
                            state.s12_exact_wt,
                            &mut sc.last_rc_forced_ones,
                            &mut sc.last_rc_forced_hom,
                            &mut sc.last_rc_forced_pdep,
                            &mut sc.stats_box_dual_forced_restarts,
                        )
                    {
                        return PruneDecision::Continue;
                    }

                    // Stage-3 zero-LP handoff to `RC-WRREF` + `h_row` `Q=1024` Bridge (`#281` Guard #4:
                    // strictly gated on `rc_forced_len == 0` per `Cond NEON-C19-VER-1`!).
                    if cfg.enable_rc_cascade
                        && rc_forced_len == 0
                        && gap_q <= 2 * i32::from(bd512.q_scale)
                        && live_cnt > 0
                    {
                        bd512.materialize_lane_rc_i128(
                            lane,
                            &sc.live,
                            &mut sc.box_dual512_scratch,
                            &mut sc.rc_u_glob,
                            &mut sc.rc_u_vals,
                            &mut sc.rc_d_pos,
                            &mut sc.rc_r_neg,
                        );
                        if sc.rc_cascade_scratch.is_none() {
                            sc.rc_cascade_scratch =
                                Some(Box::new(rc_cascade::RcCascadeScratch::default()));
                        }
                        if let Some(ref mut rc_sc) = sc.rc_cascade_scratch {
                            let mut wrref_f1_cnt = 0usize;
                            if !sc.rc_u_glob.is_empty()
                                && sc.rc_u_glob.len() <= rc_cascade::RC_WRREF_MAX_COLS
                            {
                                sc.stats_rc_wrref_calls =
                                    sc.stats_rc_wrref_calls.saturating_add(1);
                                match rc_cascade::run_rc_wrref_q(
                                    code,
                                    &sc.live,
                                    &sc.syndrome,
                                    eff_b,
                                    i128::from(gap_q),
                                    &sc.rc_u_glob,
                                    &sc.rc_u_vals,
                                    i128::from(bd512.q_scale),
                                    rc_sc,
                                ) {
                                    rc_cascade::RcWrrefOutcome::Pruned => {
                                        sc.stats_rc_wrref_prunes =
                                            sc.stats_rc_wrref_prunes.saturating_add(1);
                                        if used_hom {
                                            state.hom_dep_events =
                                                state.hom_dep_events.saturating_add(1);
                                            state.prefix_dep_events =
                                                state.prefix_dep_events.saturating_add(1);
                                        } else if live_deps_u8 != 0 {
                                            state.prefix_dep_events =
                                                state.prefix_dep_events.saturating_add(1);
                                        }
                                        state.set_trace_tag(trace_tag);
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                    rc_cascade::RcWrrefOutcome::Survived { f0_count, f1_count } => {
                                        wrref_f1_cnt = f1_count;
                                        if exact_wt_ok && f0_count > 0 {
                                            let mut f0_locked = 0usize;
                                            for &q_u32 in &rc_sc.f0_glob {
                                                let q = q_u32 as usize;
                                                if q < ctx.n {
                                                    let w = q >> 6;
                                                    let bit = 1u64 << (q & 63);
                                                    if (sc.live[w] & bit) != 0 {
                                                        sc.live[w] &= !bit;
                                                        sc.fixed_zero[w] |= bit;
                                                        f0_locked += 1;
                                                    }
                                                }
                                            }
                                            if f0_locked > 0 {
                                                let new_lc: usize = sc.live[..nw]
                                                    .iter()
                                                    .map(|w| w.count_ones() as usize)
                                                    .sum();
                                                live_cnt = new_lc;
                                                live_deps_u8 = 1u8;
                                                sc.stats_rc_wrref_locks = sc
                                                    .stats_rc_wrref_locks
                                                    .saturating_add(f0_locked as u64);
                                                if used_hom {
                                                    state.hom_dep_events =
                                                        state.hom_dep_events.saturating_add(1);
                                                    state.prefix_dep_events =
                                                        state.prefix_dep_events.saturating_add(1);
                                                }
                                                state.d4_valid = false;
                                                state.d4_rc0_tight = false;
                                                if state.u_alive.len() >= nw {
                                                    let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                                                    state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                                                    for w in 0..nw {
                                                        let m = sc.live[w];
                                                        state.u_alive[w] = m;
                                                        if m != 0 && track_u {
                                                            SearchState::mark_dirty(
                                                                &mut state.u_alive_dirty,
                                                                w,
                                                            );
                                                        }
                                                    }
                                                    for w in nw..state.u_alive.len() {
                                                        state.u_alive[w] = 0;
                                                    }
                                                    state.u_alive_valid = true;
                                                    state.u_alive_count = new_lc;
                                                    if used_hom || use_u_alive {
                                                        state.d4_prefix_dep = true;
                                                    }
                                                }
                                                let mut empty_f0 = new_lc == 0;
                                                if !empty_f0 {
                                                    'bd512_f0_chk: for wi in 0..mw {
                                                        let mut sw = sc.syndrome[wi];
                                                        let base = wi << 6;
                                                        while sw != 0 {
                                                            let r = base
                                                                + (sw.trailing_zeros() as usize);
                                                            sw &= sw - 1;
                                                            if r < ctx.m {
                                                                let mut has_l = false;
                                                                for &q_u32 in code.hr(r) {
                                                                    let q = q_u32 as usize;
                                                                    if q < ctx.n
                                                                        && ((sc.live[q >> 6]
                                                                            >> (q & 63))
                                                                            & 1)
                                                                            != 0
                                                                    {
                                                                        has_l = true;
                                                                        break;
                                                                    }
                                                                }
                                                                if !has_l {
                                                                    empty_f0 = true;
                                                                    break 'bd512_f0_chk;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                if empty_f0 {
                                                    sc.stats_rc_wrref_prunes = sc
                                                        .stats_rc_wrref_prunes
                                                        .saturating_add(1);
                                                    if !used_hom {
                                                        state.prefix_dep_events = state
                                                            .prefix_dep_events
                                                            .saturating_add(1);
                                                    }
                                                    state.set_trace_tag(trace_tag);
                                                    return PruneDecision::Prune(
                                                        PruneReason::Fractional,
                                                    );
                                                }
                                                let mut w_idx = 0usize;
                                                for r_idx in 0..sc.rc_u_glob.len() {
                                                    let q = sc.rc_u_glob[r_idx] as usize;
                                                    if ((sc.live[q >> 6] >> (q & 63)) & 1) != 0 {
                                                        sc.rc_u_glob[w_idx] = sc.rc_u_glob[r_idx];
                                                        sc.rc_u_vals[w_idx] = sc.rc_u_vals[r_idx];
                                                        sc.rc_d_pos[w_idx] = sc.rc_d_pos[r_idx];
                                                        sc.rc_r_neg[w_idx] = sc.rc_r_neg[r_idx];
                                                        w_idx += 1;
                                                    }
                                                }
                                                sc.rc_u_glob.truncate(w_idx);
                                                sc.rc_u_vals.truncate(w_idx);
                                                sc.rc_d_pos.truncate(w_idx);
                                                sc.rc_r_neg.truncate(w_idx);
                                            }
                                        }
                                        if f1_count > 0
                                            && export_box_dual_rc_forced(
                                                ctx.n,
                                                &sc.live,
                                                &rc_sc.f1_glob,
                                                used_hom,
                                                live_deps_u8,
                                                exact_wt_ok,
                                                state.stop_after_prepare,
                                                state.s12_exact_wt,
                                                &mut sc.last_rc_forced_ones,
                                                &mut sc.last_rc_forced_hom,
                                                &mut sc.last_rc_forced_pdep,
                                                &mut sc.stats_box_dual_forced_restarts,
                                            )
                                        {
                                            return PruneDecision::Continue;
                                        }
                                    }
                                    rc_cascade::RcWrrefOutcome::Skipped => {}
                                }
                            }
                            if wrref_f1_cnt == 0 && !sc.rc_u_glob.is_empty() {
                                let mut br_p = cfg.q1024_bridge_params;
                                br_p.max_gap_q = 3 * i128::from(bd512.q_scale);
                                sc.stats_q1024_bridge_calls =
                                    sc.stats_q1024_bridge_calls.saturating_add(1);
                                if let rc_cascade::Q1024BridgeOutcome::Pruned { .. } =
                                    rc_cascade::run_neon19_q1024_bridge(
                                        code,
                                        &ctx.coker_row_hashes,
                                        &sc.live,
                                        &sc.syndrome,
                                        eff_b,
                                        i128::from(gap_q),
                                        &sc.rc_u_glob,
                                        &sc.rc_d_pos,
                                        &sc.rc_r_neg,
                                        br_p,
                                        rc_sc,
                                    )
                                {
                                    sc.stats_q1024_bridge_prunes =
                                        sc.stats_q1024_bridge_prunes.saturating_add(1);
                                    if used_hom {
                                        state.hom_dep_events =
                                            state.hom_dep_events.saturating_add(1);
                                        state.prefix_dep_events =
                                            state.prefix_dep_events.saturating_add(1);
                                    } else if live_deps_u8 != 0 {
                                        state.prefix_dep_events =
                                            state.prefix_dep_events.saturating_add(1);
                                    }
                                    state.set_trace_tag(trace_tag);
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                            }
                        }
                    }
                }
                box_dual512::BoxDual512Outcome::NoHit => {}
            }
        }
    }

    // 0b. Wave-12 `Coker60-Turbo` (`Spd60 M1/Fast + Coker60 h_row + NEON-W12-SMIN-LOCK`):
    // Track per-node `ran_spd60_gap60` (`#270` Guard #1) so `Q=60 -> RC-WRREF` never reads stale `spd60_load`!
    let mut ran_spd60_gap60: Option<i64> = None;
    if want_spd60_post && live_cnt > 0 {
        sc.stats_spd60_calls = sc.stats_spd60_calls.saturating_add(1);
        sc.spd60_load.resize(ctx.n, 0);
        let mut seed_60: i32 = 0;
        let mut seeded = false;
        if has_d4 {
            if let Ok(t4) = i32::try_from(state.d4_scratch.total) {
                if let Some(t60) = t4.checked_mul(15) {
                    decode_d4_load_sparse(
                        &state.d4_scratch.b0,
                        &state.d4_scratch.b1,
                        &state.d4_scratch.b2,
                        ctx.n,
                        &mut sc.spd60_load,
                    );
                    for lv in &mut sc.spd60_load[..ctx.n] {
                        *lv *= 15;
                    }
                    seed_60 = t60;
                    seeded = true;
                }
            }
        }
        if !seeded && has_d2 {
            if let Ok(t2) = i32::try_from(state.completion_total) {
                if let Some(t60) = t2.checked_mul(30) {
                    decode_d2_load_sparse(
                        &state.load_ge1,
                        &state.load_ge2,
                        &state.free_mask,
                        ctx.n,
                        &mut sc.spd60_load,
                    );
                    for lv in &mut sc.spd60_load[..ctx.n] {
                        *lv *= 15;
                    }
                    seed_60 = t60;
                    seeded = true;
                }
            }
        }
        if !seeded {
            sc.spd60_load[..ctx.n].fill(0);
            seed_60 = 0;
        }
        let spd_params_eff = if cfg.enable_coker60 && !cfg.enable_spd60 {
            spd60::Spd60Params::m1_only()
        } else if cfg.enable_coker60 && cfg.enable_spd60 {
            spd60::Spd60Params::tier1_default()
        } else {
            cfg.spd60_params
        };
        match spd60::run_m1_and_deep_spd_q60(
            ctx.n,
            ctx.m,
            |r| code.hr(r),
            |v| code.vc(v),
            &sc.live,
            &sc.syndrome,
            &mut sc.spd60_load,
            seed_60,
            eff_b,
            spd_params_eff,
            &mut sc.spd60_scratch,
        ) {
            spd60::Spd60Outcome::PrunedEmptyOddCheck
            | spd60::Spd60Outcome::PrunedByBound { .. } => {
                sc.stats_spd60_prunes = sc.stats_spd60_prunes.saturating_add(1);
                if live_deps_u8 != 0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            spd60::Spd60Outcome::Survived { total_60 } => {
                let mut tot60_final = if cfg.enable_hypermoat
                    && cfg.hypermoat_max_absorbs > 0
                    && !cfg.enable_coker60
                {
                    sc.stats_hypermoat_calls = sc.stats_hypermoat_calls.saturating_add(1);
                    match hypermoat::run_pure_f2_hypermoat_fast(
                        ctx.n,
                        ctx.m,
                        |r| code.hr(r),
                        |v| code.vc(v),
                        &sc.live,
                        &sc.syndrome,
                        &mut sc.spd60_load,
                        total_60,
                        spd60::SPD60_Q,
                        eff_b,
                        cfg.hypermoat_max_absorbs,
                        16,
                        &mut sc.hm_scratch,
                    ) {
                        hypermoat::PureHyperMoatOutcome::PrunedEmptyOddMoat
                        | hypermoat::PureHyperMoatOutcome::PrunedByBound { .. } => {
                            sc.stats_hypermoat_prunes =
                                sc.stats_hypermoat_prunes.saturating_add(1);
                            if live_deps_u8 != 0 {
                                state.prefix_dep_events =
                                    state.prefix_dep_events.saturating_add(1);
                            }
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        hypermoat::PureHyperMoatOutcome::Survived { total_d, .. } => total_d,
                    }
                } else {
                    total_60
                };

                // `#270` Guard #1: unconditionally clear `smin_locked_glob` BEFORE the `gap60_pre` gate!
                if let Some(ref mut ck_sc) = sc.coker60_scratch {
                    ck_sc.smin_locked_glob.clear();
                }
                let mut coker_ran = false;

                // Pre-`Coker60` early-exit & `Q=60` RC0-locks (`§A6.3`).
                let gap60_pre_i128 = 60i128 * eff_b_i128 - i128::from(tot60_final);
                let gap60_pre =
                    gap60_pre_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                if gap60_pre < 0 {
                    sc.stats_spd60_prunes = sc.stats_spd60_prunes.saturating_add(1);
                    if live_deps_u8 != 0 {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                if exact_wt_ok && (0..60).contains(&gap60_pre) {
                    let min_load = (60 - gap60_pre) as i16;
                    let intersect_u = state.u_alive_valid && state.u_alive.len() >= nw;
                    let mut locked_here = 0usize;
                    let mut new_live_cnt = 0usize;
                    for w in 0..nw {
                        let old_word = sc.live[w];
                        if old_word == 0 {
                            continue;
                        }
                        let mut kept = 0u64;
                        let mut bits = old_word;
                        let base = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let v = base + tz;
                            if v < ctx.n && sc.spd60_load[v] >= min_load {
                                kept |= 1u64 << tz;
                            }
                        }
                        if intersect_u {
                            kept &= state.u_alive[w];
                        }
                        let dropped = old_word ^ kept;
                        if dropped != 0 {
                            locked_here += dropped.count_ones() as usize;
                            sc.live[w] = kept;
                            sc.fixed_zero[w] |= dropped;
                        }
                        new_live_cnt += kept.count_ones() as usize;
                    }
                    if locked_here > 0 {
                        sc.stats_spd60_locks =
                            sc.stats_spd60_locks.saturating_add(locked_here as u64);
                        live_cnt = new_live_cnt;
                        live_deps_u8 = 1;
                        state.d4_valid = false;
                        state.d4_rc0_tight = false;
                        if state.u_alive.len() >= nw {
                            let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                            state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                            for w in 0..nw {
                                let m = sc.live[w];
                                state.u_alive[w] = m;
                                if m != 0 && track_u {
                                    SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                }
                            }
                            for w in nw..state.u_alive.len() {
                                state.u_alive[w] = 0;
                            }
                            state.u_alive_valid = true;
                            state.u_alive_count = new_live_cnt;
                            if use_u_alive {
                                state.d4_prefix_dep = true;
                            }
                        }
                        let mut empty_prune = new_live_cnt == 0;
                        if !empty_prune {
                            'pre_ck_raw: for wi in 0..mw {
                                let mut sw = sc.syndrome[wi];
                                let base = wi << 6;
                                while sw != 0 {
                                    let r = base + (sw.trailing_zeros() as usize);
                                    sw &= sw - 1;
                                    if r < ctx.m {
                                        let mut has_live = false;
                                        for &q_u32 in code.hr(r) {
                                            let q = q_u32 as usize;
                                            if q < ctx.n
                                                && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                            {
                                                has_live = true;
                                                break;
                                            }
                                        }
                                        if !has_live {
                                            empty_prune = true;
                                            break 'pre_ck_raw;
                                        }
                                    }
                                }
                            }
                        }
                        if empty_prune {
                            sc.stats_spd60_prunes = sc.stats_spd60_prunes.saturating_add(1);
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                    }
                }

                if cfg.enable_coker60 && gap60_pre <= cfg.coker60_params.max_gap60 {
                    if sc.coker60_scratch.is_none() {
                        sc.coker60_scratch = Some(Box::new(coker60::Coker60Scratch::default()));
                    }
                    if let Some(ref mut ck_sc) = sc.coker60_scratch {
                        coker_ran = true;
                        sc.stats_coker60_calls = sc.stats_coker60_calls.saturating_add(1);
                        // `#279`/`#280` NEON19 A/B wiring: `+w35coker60` alone runs `NEON19-fast` (`M1` + `MB=off`);
                        // pairing `+w35spd60+w35coker60` activates `NEON19-deep` (`Deep-SPD` + tight `gap60<=60` `NEON19-MB`)!
                        let mut ck_params_eff = cfg.coker60_params;
                        if cfg.enable_spd60 {
                            ck_params_eff.enable_mb_tight = true;
                            ck_params_eff.mb_max_gap60 = ck_params_eff.mb_max_gap60.min(60);
                        }
                        match coker60::run_coker60_with_mb(
                            code,
                            &ctx.coker_row_hashes,
                            &sc.live,
                            &sc.syndrome,
                            &mut sc.spd60_load,
                            tot60_final,
                            eff_b,
                            spd_params_eff,
                            ck_params_eff,
                            ck_sc,
                        ) {
                            coker60::Coker60Outcome::PrunedByCoker { s3_used } => {
                                sc.stats_coker60_prunes =
                                    sc.stats_coker60_prunes.saturating_add(1);
                                if s3_used {
                                    sc.stats_coker60_s3_prunes =
                                        sc.stats_coker60_s3_prunes.saturating_add(1);
                                }
                                if live_deps_u8 != 0 {
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                }
                                state.set_trace_tag(trace_tag);
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                            coker60::Coker60Outcome::Survived { total_60: ck_tot, .. } => {
                                tot60_final = ck_tot;
                            }
                        }
                    }
                }
                let gap60_i128 = 60i128 * eff_b_i128 - i128::from(tot60_final);
                let gap60 = gap60_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                if gap60 < 0 {
                    sc.stats_spd60_prunes = sc.stats_spd60_prunes.saturating_add(1);
                    if live_deps_u8 != 0 {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    }
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                ran_spd60_gap60 = Some(gap60);
                // `#242` Guard #4: tighten `gap4` strictly for downstream `BoxDual` admission!
                let gap4_from_60 = gap60.saturating_add(14).div_euclid(15);
                if gap4_from_60 < gap4 {
                    gap4 = gap4_from_60;
                }

                // Post-`Coker60` `Q=60` RC0-locks + `NEON-W12-SMIN-LOCK` + `#242` #5 throttle (`§A6.4`):
                let has_smin_locks = if coker_ran {
                    if let Some(ref ck_sc) = sc.coker60_scratch {
                        if !ck_sc.smin_locked_glob.is_empty() {
                            sc.smin_lock_mask.clear();
                            sc.smin_lock_mask.resize(nw, 0);
                            let mut any = false;
                            for &q_u32 in &ck_sc.smin_locked_glob {
                                let q = q_u32 as usize;
                                if q < ctx.n && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0 {
                                    sc.smin_lock_mask[q >> 6] |= 1u64 << (q & 63);
                                    any = true;
                                }
                            }
                            any
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };

                let tight_gap60 = (0..60).contains(&gap60);
                // First (regardless of `exact_wt_ok` or `gap60 >= 60`): immediate odd-check emptiness prune!
                if tight_gap60 || has_smin_locks {
                    let min_load = if tight_gap60 { (60 - gap60) as i16 } else { i16::MIN };
                    for wi in 0..mw {
                        let mut sw = sc.syndrome[wi];
                        let base = wi << 6;
                        while sw != 0 {
                            let r = base + (sw.trailing_zeros() as usize);
                            sw &= sw - 1;
                            if r < ctx.m {
                                let mut has_surv = false;
                                for &q_u32 in code.hr(r) {
                                    let q = q_u32 as usize;
                                    if q < ctx.n {
                                        let qw = q >> 6;
                                        let qbit = 1u64 << (q & 63);
                                        if (sc.live[qw] & qbit) != 0 {
                                            let banned_rc =
                                                tight_gap60 && sc.spd60_load[q] < min_load;
                                            let banned_smin = has_smin_locks
                                                && (sc.smin_lock_mask[qw] & qbit) != 0;
                                            if !banned_rc && !banned_smin {
                                                has_surv = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if !has_surv {
                                    sc.stats_spd60_prunes =
                                        sc.stats_spd60_prunes.saturating_add(1);
                                    if live_deps_u8 != 0 {
                                        state.prefix_dep_events =
                                            state.prefix_dep_events.saturating_add(1);
                                    }
                                    state.set_trace_tag(trace_tag);
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                            }
                        }
                    }
                }

                // Second (guarded on `exact_wt_ok`): writeback locks to `sc.live` & `state.u_alive`.
                if exact_wt_ok && (tight_gap60 || has_smin_locks) {
                    let mut apply_post_locks = tight_gap60;
                    if !tight_gap60 && has_smin_locks {
                        // `#242` Guard #5 odd-check throttle on `gap60 >= 60`: apply `smin_locked_glob`
                        // ONLY if at least one newly locked live site touches an odd `H_X` check!
                        'smin_throttle: for wi in 0..mw {
                            let mut sw = sc.syndrome[wi];
                            let base = wi << 6;
                            while sw != 0 {
                                let r = base + (sw.trailing_zeros() as usize);
                                sw &= sw - 1;
                                if r < ctx.m {
                                    for &q_u32 in code.hr(r) {
                                        let q = q_u32 as usize;
                                        if q < ctx.n {
                                            let qw = q >> 6;
                                            let qbit = 1u64 << (q & 63);
                                            if (sc.live[qw] & sc.smin_lock_mask[qw] & qbit) != 0 {
                                                apply_post_locks = true;
                                                break 'smin_throttle;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if apply_post_locks {
                        let min_load = if tight_gap60 { (60 - gap60) as i16 } else { i16::MIN };
                        let intersect_u = state.u_alive_valid && state.u_alive.len() >= nw;
                        let mut locked_here = 0usize;
                        let mut new_live_cnt = 0usize;
                        for w in 0..nw {
                            let old_word = sc.live[w];
                            if old_word == 0 {
                                continue;
                            }
                            let smin_w = if has_smin_locks {
                                sc.smin_lock_mask[w]
                            } else {
                                0u64
                            };
                            let mut kept = if tight_gap60 {
                                let mut k = 0u64;
                                let mut bits = old_word & !smin_w;
                                let base = w << 6;
                                while bits != 0 {
                                    let tz = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let v = base + tz;
                                    if v < ctx.n && sc.spd60_load[v] >= min_load {
                                        k |= 1u64 << tz;
                                    }
                                }
                                k
                            } else {
                                old_word & !smin_w
                            };
                            if intersect_u {
                                kept &= state.u_alive[w];
                            }
                            let dropped = old_word ^ kept;
                            if dropped != 0 {
                                locked_here += dropped.count_ones() as usize;
                                sc.live[w] = kept;
                                sc.fixed_zero[w] |= dropped;
                            }
                            new_live_cnt += kept.count_ones() as usize;
                        }
                        if locked_here > 0 {
                            sc.stats_spd60_locks =
                                sc.stats_spd60_locks.saturating_add(locked_here as u64);
                            live_cnt = new_live_cnt;
                            live_deps_u8 = 1;
                            state.d4_valid = false;
                            state.d4_rc0_tight = false;
                            if state.u_alive.len() >= nw {
                                let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                                state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                                for w in 0..nw {
                                    let m = sc.live[w];
                                    state.u_alive[w] = m;
                                    if m != 0 && track_u {
                                        SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                    }
                                }
                                for w in nw..state.u_alive.len() {
                                    state.u_alive[w] = 0;
                                }
                                state.u_alive_valid = true;
                                state.u_alive_count = new_live_cnt;
                                if use_u_alive {
                                    state.d4_prefix_dep = true;
                                }
                            }
                            let mut empty_prune = new_live_cnt == 0;
                            if !empty_prune {
                                'post_spd60_raw: for wi in 0..mw {
                                    let mut sw = sc.syndrome[wi];
                                    let base = wi << 6;
                                    while sw != 0 {
                                        let r = base + (sw.trailing_zeros() as usize);
                                        sw &= sw - 1;
                                        if r < ctx.m {
                                            let mut has_live = false;
                                            for &q_u32 in code.hr(r) {
                                                let q = q_u32 as usize;
                                                if q < ctx.n
                                                    && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                                {
                                                    has_live = true;
                                                    break;
                                                }
                                            }
                                            if !has_live {
                                                empty_prune = true;
                                                break 'post_spd60_raw;
                                            }
                                        }
                                    }
                                }
                            }
                            if empty_prune {
                                sc.stats_spd60_prunes = sc.stats_spd60_prunes.saturating_add(1);
                                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                                state.set_trace_tag(trace_tag);
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                        }
                    }
                }
            }
        }
    }
    let want_box_dual = cfg.enable_box_dual && bd_cs_ok && bd_top_ply_ok && gap4 <= bd_gap_lim;

    // 0c. Wave-12 `NEON-W12-2`: Direct Zero-LP `Q=60 -> run_rc_wrref_q(..., 60)` (`§A6.6`, `#270` #1 & #5):
    // Fires strictly when `!want_box_dual`, `enable_coker60`, `enable_rc_cascade`, `0 <= gap60 < 60`,
    // and per-node `ran_spd60_gap60` is fresh with all live `spd60_load` validated in `0..=60`!
    if cfg.enable_rc_cascade
        && !want_box_dual
        && cfg.enable_coker60
        && live_cnt > 0
        && live_cnt <= rc_cascade::RC_WRREF_MAX_COLS
    {
        if let Some(gap60) = ran_spd60_gap60 {
            if (0..60).contains(&gap60) && sc.spd60_load.len() >= ctx.n {
                sc.rc_u_glob.clear();
                sc.rc_u_vals.clear();
                let mut load_ok = true;
                'build_q60_u: for wi in 0..nw {
                    let mut bits = sc.live[wi];
                    let base = wi << 6;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let q = base + tz;
                        if q < ctx.n {
                            let ld = sc.spd60_load[q];
                            if !(0..=60).contains(&ld) {
                                load_ok = false;
                                break 'build_q60_u;
                            }
                            sc.rc_u_glob.push(q as u32);
                            sc.rc_u_vals.push(i128::from(60 - ld));
                        }
                    }
                }
                if load_ok
                    && !sc.rc_u_glob.is_empty()
                    && sc.rc_u_glob.len() <= rc_cascade::RC_WRREF_MAX_COLS
                {
                    if sc.rc_cascade_scratch.is_none() {
                        sc.rc_cascade_scratch =
                            Some(Box::new(rc_cascade::RcCascadeScratch::default()));
                    }
                    if let Some(ref mut rc_sc) = sc.rc_cascade_scratch {
                        sc.stats_rc_wrref_calls = sc.stats_rc_wrref_calls.saturating_add(1);
                        match rc_cascade::run_rc_wrref_q(
                            code,
                            &sc.live,
                            &sc.syndrome,
                            eff_b,
                            i128::from(gap60),
                            &sc.rc_u_glob,
                            &sc.rc_u_vals,
                            60,
                            rc_sc,
                        ) {
                            rc_cascade::RcWrrefOutcome::Pruned => {
                                sc.stats_rc_wrref_prunes =
                                    sc.stats_rc_wrref_prunes.saturating_add(1);
                                if live_deps_u8 != 0 {
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                }
                                state.set_trace_tag(trace_tag);
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                            rc_cascade::RcWrrefOutcome::Survived { f0_count, f1_count } => {
                                if exact_wt_ok && f0_count > 0 {
                                    let mut f0_locked = 0usize;
                                    for &q_u32 in &rc_sc.f0_glob {
                                        let q = q_u32 as usize;
                                        if q < ctx.n {
                                            let w = q >> 6;
                                            let bit = 1u64 << (q & 63);
                                            if (sc.live[w] & bit) != 0 {
                                                sc.live[w] &= !bit;
                                                sc.fixed_zero[w] |= bit;
                                                f0_locked += 1;
                                            }
                                        }
                                    }
                                    if f0_locked > 0 {
                                        let new_lc: usize = sc.live[..nw]
                                            .iter()
                                            .map(|w| w.count_ones() as usize)
                                            .sum();
                                        live_cnt = new_lc;
                                        live_deps_u8 = 1u8;
                                        sc.stats_rc_wrref_locks = sc
                                            .stats_rc_wrref_locks
                                            .saturating_add(f0_locked as u64);
                                        state.d4_valid = false;
                                        state.d4_rc0_tight = false;
                                        if state.u_alive.len() >= nw {
                                            let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                                            state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                                            for w in 0..nw {
                                                let m = sc.live[w];
                                                state.u_alive[w] = m;
                                                if m != 0 && track_u {
                                                    SearchState::mark_dirty(
                                                        &mut state.u_alive_dirty,
                                                        w,
                                                    );
                                                }
                                            }
                                            for w in nw..state.u_alive.len() {
                                                state.u_alive[w] = 0;
                                            }
                                            state.u_alive_valid = true;
                                            state.u_alive_count = new_lc;
                                            if use_u_alive {
                                                state.d4_prefix_dep = true;
                                            }
                                        }
                                        let mut empty_f0 = new_lc == 0;
                                        if !empty_f0 {
                                            'q60_f0_chk: for wi in 0..mw {
                                                let mut sw = sc.syndrome[wi];
                                                let base = wi << 6;
                                                while sw != 0 {
                                                    let r = base + (sw.trailing_zeros() as usize);
                                                    sw &= sw - 1;
                                                    if r < ctx.m {
                                                        let mut has_l = false;
                                                        for &q_u32 in code.hr(r) {
                                                            let q = q_u32 as usize;
                                                            if q < ctx.n
                                                                && ((sc.live[q >> 6] >> (q & 63))
                                                                    & 1)
                                                                    != 0
                                                            {
                                                                has_l = true;
                                                                break;
                                                            }
                                                        }
                                                        if !has_l {
                                                            empty_f0 = true;
                                                            break 'q60_f0_chk;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if empty_f0 {
                                            sc.stats_rc_wrref_prunes = sc
                                                .stats_rc_wrref_prunes
                                                .saturating_add(1);
                                            // `#270` Guard #5: unconditionally bump `prefix_dep_events` on `f0` empty prune!
                                            state.prefix_dep_events = state
                                                .prefix_dep_events
                                                .saturating_add(1);
                                            state.set_trace_tag(trace_tag);
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                        // Re-filter `rc_u_glob`/`rc_u_vals` to exact `sc.live`.
                                        let mut w_idx = 0usize;
                                        for r_idx in 0..sc.rc_u_glob.len() {
                                            let q = sc.rc_u_glob[r_idx] as usize;
                                            if ((sc.live[q >> 6] >> (q & 63)) & 1) != 0 {
                                                sc.rc_u_glob[w_idx] = sc.rc_u_glob[r_idx];
                                                sc.rc_u_vals[w_idx] = sc.rc_u_vals[r_idx];
                                                w_idx += 1;
                                            }
                                        }
                                        sc.rc_u_glob.truncate(w_idx);
                                        sc.rc_u_vals.truncate(w_idx);
                                    }
                                }
                                // `#270` Guard #5: pass post-lock `live_deps_u8` into `export_box_dual_rc_forced`!
                                if f1_count > 0
                                    && export_box_dual_rc_forced(
                                        ctx.n,
                                        &sc.live,
                                        &rc_sc.f1_glob,
                                        false,
                                        live_deps_u8,
                                        exact_wt_ok,
                                        state.stop_after_prepare,
                                        state.s12_exact_wt,
                                        &mut sc.last_rc_forced_ones,
                                        &mut sc.last_rc_forced_hom,
                                        &mut sc.last_rc_forced_pdep,
                                        &mut sc.stats_box_dual_forced_restarts,
                                    )
                                {
                                    return PruneDecision::Continue;
                                }
                                if !state.stop_after_prepare && !sc.rc_u_glob.is_empty() {
                                    sc.last_rc_branch_row = rc_cascade::select_rc_branch_hint(
                                        code,
                                        &sc.live,
                                        &sc.syndrome,
                                        &sc.rc_u_glob,
                                        &sc.rc_u_vals,
                                        &mut sc.rc_branch_glob_to_u,
                                        &mut sc.last_rc_branch_sites,
                                    );
                                }
                            }
                            rc_cascade::RcWrrefOutcome::Skipped => {}
                        }
                    }
                }
            }
        }
    }

    // 1. Tight-gap `Graph-TJoin` (OFF in Tier 1; `gap4 <= 4` in Tier 2, weighted D4 `rc4`).
    if want_gtj {
        if let Some(ref gtj) = ctx.graph_tjoin {
            if !gtj.shapes().is_empty() {
                if sc.gtj_scratch.is_none() {
                    sc.gtj_scratch = graph_tjoin::GraphScratch::new(gtj, 4).ok();
                }
                if let Some(ref mut work) = sc.gtj_scratch {
                    sc.stats_graph_tjoin_calls = sc.stats_graph_tjoin_calls.saturating_add(1);
                    sc.gtj_ranked.clear();
                    for (s_idx, shape) in gtj.shapes().iter().enumerate() {
                        let mut odd_hits = 0usize;
                        for &r_u16 in shape.rows() {
                            let r = usize::from(r_u16);
                            if ((sc.syndrome.get(r >> 6).copied().unwrap_or(0) >> (r & 63)) & 1) != 0
                            {
                                odd_hits += 1;
                            }
                        }
                        if odd_hits > 0 {
                            sc.gtj_ranked.push((odd_hits, s_idx));
                        }
                    }
                    sc.gtj_ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                    let max_graphs = cfg.graph_tjoin_max_graphs.min(4).min(sc.gtj_ranked.len());
                    if max_graphs > 0 {
                        let cutoff_u64 = if has_d4 {
                            let g = (4i128 * eff_b_i128 - i128::from(state.d4_scratch.total))
                                .max(0)
                                .min(i128::from(u64::MAX)) as u64;
                            sc.gtj_rc4.resize(ctx.n, 0);
                            let b0 = &state.d4_scratch.b0;
                            let b1 = &state.d4_scratch.b1;
                            let b2 = &state.d4_scratch.b2;
                            for v in 0..ctx.n {
                                sc.gtj_rc4[v] = if ((sc.live[v >> 6] >> (v & 63)) & 1) != 0 {
                                    (4 - decode_d4_load(b0, b1, b2, v)).clamp(0, 4) as u16
                                } else {
                                    0
                                };
                            }
                            g
                        } else {
                            eff_b as u64
                        };
                        let price = if has_d4 {
                            graph_tjoin::ColumnPrice::Allocated(&sc.gtj_rc4)
                        } else {
                            graph_tjoin::ColumnPrice::Unit
                        };
                        let max_terminals = if wt <= cfg.graph_tjoin_blossom_max_wt {
                            usize::MAX
                        } else {
                            16
                        };
                        let res = graph_tjoin::Residual {
                            odd_rows: &sc.syndrome,
                            eligible: &sc.live,
                        };
                        for k in 0..max_graphs {
                            let s_idx = sc.gtj_ranked[k].1;
                            if let Ok(inst) = gtj.instance(s_idx, 0) {
                                if let Ok(jr) = graph_tjoin::live_t_join_bounded(
                                    inst,
                                    &res,
                                    price,
                                    Some(cutoff_u64),
                                    max_terminals,
                                    work,
                                ) {
                                    let pruned = match jr {
                                        graph_tjoin::BoundedJoinResult::Exact(
                                            graph_tjoin::JoinResult::Unreachable
                                            | graph_tjoin::JoinResult::AboveBudget { .. },
                                        ) => true,
                                        graph_tjoin::BoundedJoinResult::Exact(
                                            graph_tjoin::JoinResult::Exact(lb),
                                        )
                                        | graph_tjoin::BoundedJoinResult::PartialLowerBound(lb) => {
                                            lb > cutoff_u64
                                        }
                                    };
                                    if pruned {
                                        sc.stats_graph_tjoin_prunes =
                                            sc.stats_graph_tjoin_prunes.saturating_add(1);
                                        if live_deps_u8 != 0 {
                                            state.prefix_dep_events =
                                                state.prefix_dep_events.saturating_add(1);
                                        }
                                        state.set_trace_tag(trace_tag);
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 1b. Wave-11 Zero-Alloc `C19-BF-DSIMPLEX` Turbo (`G0`–`G7` + `G9b`, `#241`–`#246`).
    if want_box_dual && live_cnt > 0 && live_cnt <= cfg.box_dual_max_live {
        sc.stats_box_dual_calls = sc.stats_box_dual_calls.saturating_add(1);
        sc.box_dual_ext_arena.clear();
        if cfg.enable_cleanstrip && cfg.cleanstrip_sector != cleanstrip::CLEANSTRIP_SECTOR_OFF {
            if let Some(ref cat) = ctx.cleanstrip {
                let cat_id = cat.identity_sha256();
                let need_init = match sc.cleanstrip_scratch {
                    Some(ref cs) => cs.catalog_identity != cat_id,
                    None => true,
                };
                if need_init {
                    sc.cleanstrip_scratch = Some(cleanstrip::CleanStripScratch::for_catalog(cat));
                }
                if let Some(ref mut cs_sc) = sc.cleanstrip_scratch {
                    sc.cleanstrip_selected.clear();
                    for w in 0..nw {
                        let mut bits = sc.selected[w];
                        let base_v = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let v = base_v + tz;
                            if v < ctx.n {
                                sc.cleanstrip_selected.push(v);
                            }
                        }
                    }
                    let _ = cat.collect_active_box_cuts_arena(
                        cfg.cleanstrip_sector,
                        &sc.cleanstrip_selected,
                        &sc.live[..nw],
                        cs_sc,
                        &mut sc.box_dual_ext_arena.cols,
                        &mut sc.box_dual_ext_arena.off,
                        &mut sc.box_dual_ext_arena.rhs,
                    );
                }
            }
        }
        let piv_per_round = if code.max_row <= 8 { 192 } else { 160 };
        let bd_params = box_dual::BoxDualParams {
            max_rounds: cfg.box_dual_max_rounds,
            max_pivots_per_round: piv_per_round.min(cfg.box_dual_max_pivots.max(16)),
            max_total_pivots: cfg.box_dual_max_pivots,
            max_cuts_per_round: 40,
            seed_cap: 96,
            bailout_gap_q: 3 * i128::from(box_dual::BOX_Q_SCALE),
        };
        let allow_stab_caps = allow_coset
            && !state.s12_exact_wt
            && cfg.complete_union_verdict
            && !cfg.requires_original_witness_trace
            && !state.stop_after_prepare;
        let bd_out = sc.box_dual_scratch.solve_node_arena(
            code,
            ctx.box_dual_bank.as_ref(),
            &sc.live,
            &sc.syndrome,
            eff_b,
            &sc.box_dual_ext_arena,
            &sc.selected,
            effective_f_slice,
            allow_stab_caps,
            bd_params,
        );
        match bd_out {
            box_dual::BoxDualOutcome::Pruned { used_hom_cuts } => {
                sc.stats_box_dual_prunes = sc.stats_box_dual_prunes.saturating_add(1);
                if used_hom_cuts {
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                } else if live_deps_u8 != 0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            box_dual::BoxDualOutcome::Survived {
                lb_q,
                used_hom_cuts,
                rc_banned_len,
                rc_forced_len,
            } => {
                // `#175` Guard #4c: export ONLY `rc_banned_glob` (NEVER `rc_forced_glob`!) to
                // `state.u_alive`, guarded on `exact_wt_ok`, strictly intersecting `sc.live`,
                // clearing `d4_valid` and `d4_rc0_tight`, and bumping dep counters when `used_hom_cuts`!
                if exact_wt_ok && rc_banned_len > 0 {
                    let mut locked_here = 0usize;
                    for &q_u32 in &sc.box_dual_scratch.rc_banned_glob {
                        let q = q_u32 as usize;
                        if q < ctx.n {
                            let w = q >> 6;
                            let bit = 1u64 << (q & 63);
                            if (sc.live[w] & bit) != 0 {
                                sc.live[w] &= !bit;
                                sc.fixed_zero[w] |= bit;
                                locked_here += 1;
                            }
                        }
                    }
                    if locked_here > 0 {
                        let new_live_cnt: usize = sc.live[..nw]
                            .iter()
                            .map(|w| w.count_ones() as usize)
                            .sum();
                        let prev_live_deps = live_deps_u8;
                        live_cnt = new_live_cnt;
                        live_deps_u8 = 1u8;
                        sc.stats_box_dual_locks =
                            sc.stats_box_dual_locks.saturating_add(locked_here as u64);
                        if used_hom_cuts {
                            state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                        }
                        state.d4_valid = false;
                        state.d4_rc0_tight = false;
                        if state.u_alive.len() >= nw {
                            let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                            state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                            for w in 0..nw {
                                let m = sc.live[w];
                                state.u_alive[w] = m;
                                if m != 0 && track_u {
                                    SearchState::mark_dirty(&mut state.u_alive_dirty, w);
                                }
                            }
                            for w in nw..state.u_alive.len() {
                                state.u_alive[w] = 0;
                            }
                            state.u_alive_valid = true;
                            state.u_alive_count = new_live_cnt;
                            if used_hom_cuts || use_u_alive {
                                state.d4_prefix_dep = true;
                            }
                        }
                        // Post-shrink emptiness check on `sc.live` and all odd `H_X` checks.
                        let mut empty_prune = new_live_cnt == 0;
                        if !empty_prune {
                            'bd_check_raw: for wi in 0..mw {
                                let mut sw = sc.syndrome[wi];
                                let base = wi << 6;
                                while sw != 0 {
                                    let r = base + (sw.trailing_zeros() as usize);
                                    sw &= sw - 1;
                                    if r < ctx.m {
                                        let mut has_live = false;
                                        for &q_u32 in code.hr(r) {
                                            let q = q_u32 as usize;
                                            if q < ctx.n
                                                && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                            {
                                                has_live = true;
                                                break;
                                            }
                                        }
                                        if !has_live {
                                            empty_prune = true;
                                            break 'bd_check_raw;
                                        }
                                    }
                                }
                            }
                        }
                        if empty_prune {
                            sc.stats_box_dual_prunes =
                                sc.stats_box_dual_prunes.saturating_add(1);
                            if !used_hom_cuts && prev_live_deps != 0 {
                                state.prefix_dep_events =
                                    state.prefix_dep_events.saturating_add(1);
                            }
                            state.set_trace_tag(trace_tag);
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                    }
                }

                // Wave-11 `G7` (`#243` Zero-Collision Contract): export deduplicated certified `rc_forced`
                // (`x_j = 1`) sites onto `sc.last_rc_forced_{ones,hom,pdep}` for immediate trail restart
                // in `p0.rs` (skipping `RC-WRREF`/`Q=1024`/`RC-BRANCH` per `Cond NEON-C19-VER-1`!).
                if rc_forced_len > 0
                    && export_box_dual_rc_forced(
                        ctx.n,
                        &sc.live,
                        &sc.box_dual_scratch.rc_forced_glob,
                        used_hom_cuts,
                        live_deps_u8,
                        exact_wt_ok,
                        state.stop_after_prepare,
                        state.s12_exact_wt,
                        &mut sc.last_rc_forced_ones,
                        &mut sc.last_rc_forced_hom,
                        &mut sc.last_rc_forced_pdep,
                        &mut sc.stats_box_dual_forced_restarts,
                    )
                {
                    return PruneDecision::Continue;
                }

                // Wave-10.2b Pillar B (`#209`/`#210` Guard #3 + `Cond NEON-C19-VER-1`):
                // Strictly ONLY when `rc_forced_len == 0` (fresh `(gap_q, r_q)`)!
                if cfg.enable_rc_cascade && rc_forced_len == 0 && live_cnt > 0 {
                    let gap_q_opt = i128::from(box_dual::BOX_Q_SCALE)
                        .checked_mul(i128::from(eff_b as u64))
                        .and_then(|bq| bq.checked_sub(lb_q));
                    if let Some(gap_q) = gap_q_opt {
                        if gap_q >= 0
                            && sc.box_dual_scratch.loc_to_glob().len()
                                == sc.box_dual_scratch.best_rc_i128().len()
                            && !sc.box_dual_scratch.best_rc_i128().is_empty()
                        {
                            sc.rc_u_glob.clear();
                            sc.rc_u_vals.clear();
                            for (&q_u32, &rq) in sc
                                .box_dual_scratch
                                .loc_to_glob()
                                .iter()
                                .zip(sc.box_dual_scratch.best_rc_i128().iter())
                            {
                                let q = q_u32 as usize;
                                if q < ctx.n && ((sc.live[q >> 6] >> (q & 63)) & 1) != 0 {
                                    sc.rc_u_glob.push(q_u32);
                                    sc.rc_u_vals.push(rq);
                                }
                            }

                            if sc.rc_cascade_scratch.is_none() {
                                sc.rc_cascade_scratch =
                                    Some(Box::new(rc_cascade::RcCascadeScratch::default()));
                            }
                            let mut wrref_f1_count = 0usize;
                            if let Some(ref mut rc_sc) = sc.rc_cascade_scratch {
                                // B1: Full-code 2-pass Gauss-Jordan `RC-WRREF` (`gap_q <= 3 * BOX_Q_SCALE`, `|U_rc| <= 1024`, NEVER truncates!).
                                if gap_q <= 3 * i128::from(box_dual::BOX_Q_SCALE)
                                    && !sc.rc_u_glob.is_empty()
                                    && sc.rc_u_glob.len() <= rc_cascade::RC_WRREF_MAX_COLS
                                {
                                    sc.stats_rc_wrref_calls =
                                        sc.stats_rc_wrref_calls.saturating_add(1);
                                    match rc_cascade::run_rc_wrref(
                                        code,
                                        &sc.live,
                                        &sc.syndrome,
                                        eff_b,
                                        gap_q,
                                        &sc.rc_u_glob,
                                        &sc.rc_u_vals,
                                        rc_sc,
                                    ) {
                                        rc_cascade::RcWrrefOutcome::Pruned => {
                                            sc.stats_rc_wrref_prunes =
                                                sc.stats_rc_wrref_prunes.saturating_add(1);
                                            if used_hom_cuts {
                                                state.hom_dep_events =
                                                    state.hom_dep_events.saturating_add(1);
                                                state.prefix_dep_events =
                                                    state.prefix_dep_events.saturating_add(1);
                                            } else if live_deps_u8 != 0 {
                                                state.prefix_dep_events =
                                                    state.prefix_dep_events.saturating_add(1);
                                            }
                                            state.set_trace_tag(trace_tag);
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                        rc_cascade::RcWrrefOutcome::Survived {
                                            f0_count,
                                            f1_count,
                                        } => {
                                            wrref_f1_count = f1_count;
                                            if exact_wt_ok && f0_count > 0 {
                                                let mut f0_locked = 0usize;
                                                for &q_u32 in &rc_sc.f0_glob {
                                                    let q = q_u32 as usize;
                                                    if q < ctx.n {
                                                        let w = q >> 6;
                                                        let bit = 1u64 << (q & 63);
                                                        if (sc.live[w] & bit) != 0 {
                                                            sc.live[w] &= !bit;
                                                            sc.fixed_zero[w] |= bit;
                                                            f0_locked += 1;
                                                        }
                                                    }
                                                }
                                                if f0_locked > 0 {
                                                    let new_lc: usize = sc.live[..nw]
                                                        .iter()
                                                        .map(|w| w.count_ones() as usize)
                                                        .sum();
                                                    let prev_ld = live_deps_u8;
                                                    live_cnt = new_lc;
                                                    live_deps_u8 = 1u8;
                                                    sc.stats_rc_wrref_locks = sc
                                                        .stats_rc_wrref_locks
                                                        .saturating_add(f0_locked as u64);
                                                    if used_hom_cuts {
                                                        state.hom_dep_events = state
                                                            .hom_dep_events
                                                            .saturating_add(1);
                                                        state.prefix_dep_events = state
                                                            .prefix_dep_events
                                                            .saturating_add(1);
                                                    }
                                                    state.d4_valid = false;
                                                    state.d4_rc0_tight = false;
                                                    if state.u_alive.len() >= nw {
                                                        let track_u = code.bitboard_words <= crate::state::DIRTY_MASK_MAX_WORDS;
                                                        state.u_alive_dirty = crate::state::DirtyMask::ZERO;
                                                        for w in 0..nw {
                                                            let m = sc.live[w];
                                                            state.u_alive[w] = m;
                                                            if m != 0 && track_u {
                                                                SearchState::mark_dirty(
                                                                    &mut state.u_alive_dirty,
                                                                    w,
                                                                );
                                                            }
                                                        }
                                                        for w in nw..state.u_alive.len() {
                                                            state.u_alive[w] = 0;
                                                        }
                                                        state.u_alive_valid = true;
                                                        state.u_alive_count = new_lc;
                                                        if used_hom_cuts || use_u_alive {
                                                            state.d4_prefix_dep = true;
                                                        }
                                                    }
                                                    // Post-shrink emptiness check on `sc.live` & odd checks.
                                                    let mut empty_f0 = new_lc == 0;
                                                    if !empty_f0 {
                                                        'f0_chk: for wi in 0..mw {
                                                            let mut sw = sc.syndrome[wi];
                                                            let base = wi << 6;
                                                            while sw != 0 {
                                                                let r = base
                                                                    + (sw.trailing_zeros()
                                                                        as usize);
                                                                sw &= sw - 1;
                                                                if r < ctx.m {
                                                                    let mut has_l = false;
                                                                    for &q_u32 in code.hr(r) {
                                                                        let q = q_u32 as usize;
                                                                        if q < ctx.n
                                                                            && ((sc.live[q >> 6]
                                                                                >> (q & 63))
                                                                                & 1)
                                                                                != 0
                                                                        {
                                                                            has_l = true;
                                                                            break;
                                                                        }
                                                                    }
                                                                    if !has_l {
                                                                        empty_f0 = true;
                                                                        break 'f0_chk;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                    if empty_f0 {
                                                        sc.stats_rc_wrref_prunes = sc
                                                            .stats_rc_wrref_prunes
                                                            .saturating_add(1);
                                                        if !used_hom_cuts {
                                                            state.prefix_dep_events = state
                                                                .prefix_dep_events
                                                                .saturating_add(1);
                                                        }
                                                        let _ = prev_ld;
                                                        state.set_trace_tag(trace_tag);
                                                        return PruneDecision::Prune(
                                                            PruneReason::Fractional,
                                                        );
                                                    }
                                                    // Re-filter `rc_u_glob`/`rc_u_vals` to exact `sc.live`!
                                                    let mut w_idx = 0usize;
                                                    for r_idx in 0..sc.rc_u_glob.len() {
                                                        let q = sc.rc_u_glob[r_idx] as usize;
                                                        if ((sc.live[q >> 6] >> (q & 63)) & 1) != 0
                                                        {
                                                            sc.rc_u_glob[w_idx] =
                                                                sc.rc_u_glob[r_idx];
                                                            sc.rc_u_vals[w_idx] =
                                                                sc.rc_u_vals[r_idx];
                                                            w_idx += 1;
                                                        }
                                                    }
                                                    sc.rc_u_glob.truncate(w_idx);
                                                    sc.rc_u_vals.truncate(w_idx);
                                                }
                                            }
                                            // Wave-12 `§A6.7`: export `RC-WRREF` certified `F1` (`x_j = 1`) for `G7` trail restart!
                                            if f1_count > 0
                                                && export_box_dual_rc_forced(
                                                    ctx.n,
                                                    &sc.live,
                                                    &rc_sc.f1_glob,
                                                    used_hom_cuts,
                                                    live_deps_u8,
                                                    exact_wt_ok,
                                                    state.stop_after_prepare,
                                                    state.s12_exact_wt,
                                                    &mut sc.last_rc_forced_ones,
                                                    &mut sc.last_rc_forced_hom,
                                                    &mut sc.last_rc_forced_pdep,
                                                    &mut sc.stats_box_dual_forced_restarts,
                                                )
                                            {
                                                return PruneDecision::Continue;
                                            }
                                        }
                                        rc_cascade::RcWrrefOutcome::Skipped => {}
                                    }
                                }

                                // B2: `NEON19-5` Universal `Q=1024` Bridge (`wrref_f1_count == 0` ONLY, `#210` #3!).
                                if wrref_f1_count == 0
                                    && gap_q <= cfg.q1024_bridge_params.max_gap_q
                                    && !sc.rc_u_glob.is_empty()
                                {
                                    sc.rc_d_pos.clear();
                                    sc.rc_r_neg.clear();
                                    let mut neg_ok = true;
                                    for &rq in &sc.rc_u_vals {
                                        sc.rc_d_pos.push(rq.max(0));
                                        if rq < 0 {
                                            match rq.checked_neg() {
                                                Some(v) => sc.rc_r_neg.push(v),
                                                None => {
                                                    neg_ok = false;
                                                    break;
                                                }
                                            }
                                        } else {
                                            sc.rc_r_neg.push(0);
                                        }
                                    }
                                    if neg_ok {
                                        sc.stats_q1024_bridge_calls =
                                            sc.stats_q1024_bridge_calls.saturating_add(1);
                                        if let rc_cascade::Q1024BridgeOutcome::Pruned { .. } =
                                            rc_cascade::run_neon19_q1024_bridge(
                                                code,
                                                &ctx.coker_row_hashes,
                                                &sc.live,
                                                &sc.syndrome,
                                                eff_b,
                                                gap_q,
                                                &sc.rc_u_glob,
                                                &sc.rc_d_pos,
                                                &sc.rc_r_neg,
                                                cfg.q1024_bridge_params,
                                                rc_sc,
                                            )
                                        {
                                            sc.stats_q1024_bridge_prunes =
                                                sc.stats_q1024_bridge_prunes.saturating_add(1);
                                            if used_hom_cuts {
                                                state.hom_dep_events =
                                                    state.hom_dep_events.saturating_add(1);
                                                state.prefix_dep_events =
                                                    state.prefix_dep_events.saturating_add(1);
                                            } else if live_deps_u8 != 0 {
                                                state.prefix_dep_events =
                                                    state.prefix_dep_events.saturating_add(1);
                                            }
                                            state.set_trace_tag(trace_tag);
                                            return PruneDecision::Prune(PruneReason::Fractional);
                                        }
                                    }
                                }
                            }

                            // B3: `NEON-C19-RC-BRANCH` export (`§2.4`, strictly when `!stop_after_prepare`).
                            if !state.stop_after_prepare && !sc.rc_u_glob.is_empty() {
                                sc.last_rc_branch_row = rc_cascade::select_rc_branch_hint(
                                    code,
                                    &sc.live,
                                    &sc.syndrome,
                                    &sc.rc_u_glob,
                                    &sc.rc_u_vals,
                                    &mut sc.rc_branch_glob_to_u,
                                    &mut sc.last_rc_branch_sites,
                                );
                            }
                        }
                    }
                }
            }
            box_dual::BoxDualOutcome::Aborted => {}
        }
    }

    // 2. Pillar 2: 1-/2-row stabilizer-coset translation rejection (explicit only).
    if want_coset {
        if let (Some(ref tbank), Some(ord)) = (&ctx.translation_bank, ctx.aut_order) {
            sc.stats_coset12_calls = sc.stats_coset12_calls.saturating_add(1);
            if let Some(cell) =
                aut::Cell::from_words_ordered(ord, &sc.selected, &sc.fixed_zero, aut::Deps(live_deps_u8))
            {
                let domain = AnchoredStripeDomain {
                    required_fixed_site: cfg.domain_fixed_anchor,
                    fixed_zero_words: effective_f_slice,
                };
                if let aut::Decision::Exclude(_) = aut::propagate_translations(tbank, &domain, &cell) {
                    sc.stats_coset12_prunes = sc.stats_coset12_prunes.saturating_add(1);
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Coset);
                }
            }
        }
    }

    // Compute current logical parity `o_0 = L * selected` ONLY if A2 or CDCL will actually run!
    let run_a2_now = want_a2
        && ctx
            .a2_frame
            .as_ref()
            .is_some_and(|f| live_cnt <= f.h_rank().saturating_add(96));
    let run_cdcl_now = want_cdcl && live_cnt <= cfg.cdcl_max_live;
    let has_logical = (run_a2_now || run_cdcl_now) && ctx.has_complete_logical && ctx.dual_k > 0;
    if has_logical {
        let kw = words_for(ctx.dual_k);
        sc.logical.resize(kw, 0);
        sc.logical.fill(0);
        for &q_u32 in &state.selected_list {
            let q = q_u32 as usize;
            if q < ctx.n {
                for w in 0..kw {
                    sc.logical[w] ^= ctx.l_cols[q][w];
                }
            }
        }
    }

    // 3. Cached OwnedSectorFrame A2 Full-Live REF (`8 MiB`-capped `A2Scratch`, explicit only).
    if run_a2_now {
        if let Some(ref frame) = ctx.a2_frame {
            sc.stats_a2_calls = sc.stats_a2_calls.saturating_add(1);
            let domain = dual::TrivialDomain;
            let node = dual::NodeRef {
                selected: &sc.selected,
                fixed_zero: &sc.fixed_zero,
                live: &sc.live,
                syndrome: &sc.syndrome,
                logical: if has_logical {
                    Some(&sc.logical)
                } else {
                    None
                },
                remaining: eff_b as i64,
                decision_ply: wt as u32,
                state_epoch: 0,
                live_deps: dual::Deps(live_deps_u8),
                domain: &domain,
            };
            if let dual::Decision::Exclude(deps) =
                dual::run_a2_full_live_owned(frame, &node, &mut sc.a2_scratch)
            {
                sc.stats_a2_prunes = sc.stats_a2_prunes.saturating_add(1);
                if (deps.0 & dual::Deps::HOMOLOGY.0) != 0 {
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                }
                if (deps.0 & (dual::Deps::STATE.0 | dual::Deps::HOMOLOGY.0)) != 0
                    || live_deps_u8 != 0
                {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
                state.set_trace_tag(trace_tag);
                return PruneDecision::Prune(PruneReason::Fractional);
            }
        }
    }

    // 4. Bounded CDCL-XOR Leaf Oracle.
    if run_cdcl_now {
        sc.stats_cdcl_calls = sc.stats_cdcl_calls.saturating_add(1);
        let terminal_cb = |phys: &[u32]| -> Option<bool> {
            if phys.is_empty() {
                return Some(false);
            }
            if !effective_f_slice.is_empty() {
                for &q_u32 in phys {
                    let q = q_u32 as usize;
                    if ((effective_f_slice.get(q >> 6).copied().unwrap_or(0) >> (q & 63)) & 1) != 0 {
                        return Some(false);
                    }
                }
            }
            with_site_words_u32(code.n, code.n_words, phys, |bits| {
                for r in 0..code.m {
                    let mut parity = 0u32;
                    for &q_u32 in code.hr(r) {
                        let q = q_u32 as usize;
                        parity ^= ((bits[q >> 6] >> (q & 63)) & 1) as u32;
                    }
                    if parity != 0 {
                        return false;
                    }
                }
                code.g == 0 || code.stab_basis.is_nontrivial_words(bits)
            })
            .or(Some(false))
        };
        let logical_arg = if has_logical {
            Some((ctx.dual_k as u32, ctx.l_cols.as_slice()))
        } else {
            None
        };
        if let Ok(sector) = mitm::SectorRef::new(
            ctx.m as u32,
            &ctx.h_cols,
            &ctx.g_rows,
            logical_arg,
            &terminal_cb,
        ) {
            let accept = |phys: &[u32]| -> bool {
                if let Some(anchor) = cfg.domain_fixed_anchor {
                    if !phys.contains(&anchor) {
                        return false;
                    }
                }
                if !effective_f_slice.is_empty() {
                    for &q_u32 in phys {
                        let q = q_u32 as usize;
                        if ((effective_f_slice.get(q >> 6).copied().unwrap_or(0) >> (q & 63)) & 1)
                            != 0
                        {
                            return false;
                        }
                    }
                }
                true
            };
            let node = mitm::NodeRef {
                selected: &sc.selected,
                fixed_zero: &sc.fixed_zero,
                live: &sc.live,
                syndrome: &sc.syndrome,
                logical: if has_logical {
                    Some(&sc.logical)
                } else {
                    None
                },
                remaining: eff_b as i64,
                state_epoch: 0,
                live_deps: mitm::Deps(live_deps_u8),
                domain: &accept,
            };
            sc.cdcl.anchor = ctx.anchor_site as u32;
            match cdcl::decide_tail(&sector, &node, None, cfg.cdcl_limits, &mut sc.cdcl) {
                mitm::Decision::Exclude(deps) => {
                    sc.stats_cdcl_prunes = sc.stats_cdcl_prunes.saturating_add(1);
                    if (deps.0 & 2) != 0 {
                        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    }
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag(trace_tag);
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                mitm::Decision::Witness(phys) => {
                    if terminal_cb(&phys) == Some(true)
                        && (!code.parity.even || (phys.len() & 1) == 0)
                        && phys.len() <= wt + eff_b
                    {
                        sc.stats_cdcl_witnesses = sc.stats_cdcl_witnesses.saturating_add(1);
                        let mut support: Vec<usize> = phys.into_iter().map(|q| q as usize).collect();
                        support.sort_unstable();
                        return PruneDecision::Witness(Witness {
                            weight: support.len(),
                            support,
                        });
                    }
                }
                mitm::Decision::Defer => {}
            }
        }
    }

    PruneDecision::Continue
}

/// Backward-compatible unified post-dual probe (executes Stage 1 followed by Stage 2).
/// New callers in `p0.rs` should call `probe_w35_bounds_pre_s18` BEFORE `post_dual_w6` and
/// `probe_w35_bounds_post_s18` ONLY on `post_dual_w6` survivors (`#110`).
#[allow(clippy::too_many_arguments)]
pub fn probe_w35_bounds_post_dual_with_qmitm(
    ctx: &W35BoundsContext,
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_coset: bool,
    cfg: &W35BoundsConfig,
    qmitm_sector: Option<&qmitm::QuotientSector<'_>>,
    sc: &mut W35BoundsScratch,
    trace_tag: &'static str,
) -> PruneDecision {
    let d1 = probe_w35_bounds_pre_s18(
        ctx,
        code,
        state,
        wt,
        budget,
        allow_coset,
        cfg,
        qmitm_sector,
        &[],
        sc,
        trace_tag,
    );
    if !matches!(d1, PruneDecision::Continue) {
        return d1;
    }
    probe_w35_bounds_post_s18(ctx, code, state, wt, budget, allow_coset, cfg, &[], sc, trace_tag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prep_cache::{CokerRowTrace, PrepCacheWriter, PrepTier};
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn bridge_matches_p0_on_hamming_and_cdcl_witness_and_exclude() {
        // Extended [8, 4, 4] CSS sector with stabilizer `{0,1,2,3}` (distance 4):
        let prob = SectorProblem {
            label: "w35_bridge_ext8".to_string(),
            sector: Sector::Z,
            n: 8,
            checks: vec![
                BitVec::from_support(8, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(8, &[0, 1, 4, 5]).unwrap(),
                BitVec::from_support(8, &[0, 2, 4, 6]).unwrap(),
                BitVec::from_support(8, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(8, &[0, 1, 2, 3]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![1, 0, 3, 2, 5, 4, 7, 6]],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut w = PrepCacheWriter::new(&code, PrepTier::Tier1).unwrap();
        w.add_trace_row_pivot_profile(
            3,
            &[
                CokerRowTrace {
                    row_id: 2,
                    eval_count: 50,
                    prune_hits: 30,
                    score_q16: 40000,
                },
                CokerRowTrace {
                    row_id: 0,
                    eval_count: 50,
                    prune_hits: 5,
                    score_q16: 6553,
                },
            ],
            &[],
        )
        .unwrap();
        let cache = w.finish_in_memory().unwrap();
        let ctx = W35BoundsContext::from_csr(&code, Some(&cache));
        assert_eq!(ctx.ranked_coker_rows, vec![2, 0]);
        assert!(ctx.has_complete_logical);

        let mut cfg = W35BoundsConfig::default();
        cfg.enable_cdcl_leaf = true;
        let mut sc = W35BoundsScratch::default();

        // Select site 0 -> remaining budget 2 (total <= 3 < d=4) must EXCLUDE via CDCL-XOR!
        let mut st = SearchState::new(&code, 8);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, true);
        let d_excl = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st, 1, 2, true, &cfg, &mut sc, "test_bridge_excl",
        );
        assert!(matches!(d_excl, PruneDecision::Prune(_)));
        assert_eq!(sc.stats_cdcl_prunes, 1);

        // Select site 0 -> remaining budget 3 (total <= 4 == d=4) must find exact wt-4 Witness!
        let mut st2 = SearchState::new(&code, 8);
        st2.block_site(&code, 0);
        st2.flip_add(&code, 0, true);
        let d_wit = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st2, 1, 3, true, &cfg, &mut sc, "test_bridge_wit",
        );
        match d_wit {
            PruneDecision::Witness(wit) => {
                assert_eq!(wit.weight, 4);
                assert_eq!(wit.support.len(), 4);
                assert!(wit.support.contains(&0));
                // Verify witness sites satisfy H*w == 0 and are nontrivial mod G (#53 test check).
                let mut wbits = vec![0u64; code.n_words];
                for &q in &wit.support {
                    wbits[q >> 6] |= 1u64 << (q & 63);
                }
                for r in 0..code.m {
                    let parity: u32 = code
                        .hr(r)
                        .iter()
                        .map(|&q| ((wbits[q as usize >> 6] >> (q & 63)) & 1) as u32)
                        .fold(0, |a, b| a ^ b);
                    assert_eq!(parity, 0);
                }
                assert!(code.stab_basis.is_nontrivial_words(&wbits));
                assert_eq!(sc.stats_cdcl_witnesses, 1);
            }
            other => panic!("expected wt-4 witness from bridge CDCL leaf, got {other:?}"),
        }

        // Verify stale-context protection (#53): a different same-sized (n=8, m=4) CsrCode
        // MUST NOT be pruned using `ctx`.
        let prob_other = SectorProblem {
            label: "w35_bridge_other8".to_string(),
            checks: vec![
                BitVec::from_support(8, &[0, 1, 2, 7]).unwrap(),
                BitVec::from_support(8, &[0, 1, 4, 5]).unwrap(),
                BitVec::from_support(8, &[0, 2, 4, 6]).unwrap(),
                BitVec::from_support(8, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap(),
            ],
            ..prob.clone()
        };
        let code_other = CsrCode::from_sector_problem(&prob_other).unwrap();
        assert!(!ctx.matches_code(&code_other));
        let mut st_other = SearchState::new(&code_other, 8);
        st_other.block_site(&code_other, 0);
        st_other.flip_add(&code_other, 0, true);
        let d_other = probe_w35_bounds_post_dual(
            &ctx, &code_other, &mut st_other, 1, 2, true, &cfg, &mut sc, "test_stale_ctx",
        );
        assert!(matches!(d_other, PruneDecision::Continue));
    }

    #[test]
    fn bridge_qmitm_and_cg_bank_end_to_end() {
        // Cyclic 4-qubit repetition/ring check matrix: H rows {0,1}, {1,2}, {2,3}, {0,3}, G empty.
        // Unique nonzero codeword is {0,1,2,3} (d=4), shift generator [1,2,3,0].
        let prob = SectorProblem {
            label: "w35_bridge_qmitm_cg".to_string(),
            sector: Sector::Z,
            n: 4,
            checks: vec![
                BitVec::from_support(4, &[0, 1]).unwrap(),
                BitVec::from_support(4, &[1, 2]).unwrap(),
                BitVec::from_support(4, &[2, 3]).unwrap(),
                BitVec::from_support(4, &[0, 3]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![1, 2, 3, 0]],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut ctx = W35BoundsContext::from_csr(&code, None);
        assert!(ctx.qmitm_action().is_some());
        let sec = ctx
            .build_qmitm_sector(0, qmitm::Profile::IccHighRam, qmitm::KeyScheme::FieldPhase, 42)
            .unwrap();

        let mut cfg = W35BoundsConfig::default();
        cfg.enable_a2_full_live = false;
        cfg.enable_coset_12 = false;
        cfg.enable_cdcl_leaf = false;
        let mut sc = W35BoundsScratch::default();

        // Select {0}: residual = {0, 3}. Remaining budget 2 (total <= 3 < 4) -> QMITM Impossible!
        let mut st = SearchState::new(&code, 4);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, true);
        let d_excl = probe_w35_bounds_post_dual_with_qmitm(
            &ctx, &code, &mut st, 1, 2, false, &cfg, Some(&sec), &mut sc, "test_qmitm_excl",
        );
        assert!(matches!(d_excl, PruneDecision::Prune(_)));
        assert_eq!(sc.stats_qmitm_prunes, 1);

        // Select {0}: remaining budget 3 (total <= 4) -> QMITM finds {0,1,2,3} witness!
        let mut st2 = SearchState::new(&code, 4);
        st2.block_site(&code, 0);
        st2.flip_add(&code, 0, true);
        let d_wit = probe_w35_bounds_post_dual_with_qmitm(
            &ctx, &code, &mut st2, 1, 3, false, &cfg, Some(&sec), &mut sc, "test_qmitm_wit",
        );
        match d_wit {
            PruneDecision::Witness(w) => {
                assert_eq!(w.support, vec![0, 1, 2, 3]);
                assert_eq!(sc.stats_qmitm_witnesses, 1);
            }
            other => panic!("expected wt-4 witness from bridge QMITM, got {other:?}"),
        }

        // Attach a certified CG/XOR dual bank (d=4, raw weights 2 on check 0 & 1 -> load<=4 on all sites).
        // Wait: site 1 is in check 0 and check 1 (load 4<=4), residual {0, 1} gives sum 4 -> budget 0?
        // Better: put 3-check CG cut {0,1,2} (XOR support {0,3}, half-weight 2) + raw weights [2,0,0,0] on lane 0:
        // site 0 load = 2 (row 0) + 2 (cut) = 4 <= 4; site 1 = 2; site 3 = 2.
        // Residual = {0, 2} (from selecting site 0 & 2? no, selecting site 0 gives {0,3}; selecting site 1 gives {0,1}).
        // Selecting site 0 gives residual {0,3}: raw sum = 2 (check 0) + cut {0,1,2} parity (check 0 odd) = 2 -> total 4 <= 4*1.
        // With raw weight 2 on check 0 and check 2 (disjoint supports {0,1} and {2,3} -> max col load 2) + cut {0,1,2} (support {0,3}, half-weight 2 -> max col load 4):
        // Residual {0, 2} (Wait: check 0+check 2 odd => cut {0,1,2} parity = 0; residual {0,1,2} => sum 4 + cut 2 = 6 > 4*1!).
        let mut weights = vec![[0u16; 8]; 4];
        weights[0][0] = 2;
        weights[2][0] = 2;
        let mut cuts: [Vec<Vec<u16>>; 8] = std::array::from_fn(|_| Vec::new());
        cuts[0].push(vec![0, 1, 2]);
        ctx.attach_cg_bank(&code, cg_twisted::cg_dual::BankPlan { d: 4, weights, cuts })
            .unwrap();
        // Verify direct exceedance on syndrome {0, 1, 2} with remaining=1: 2+2+2 = 6 > 4*1.
        assert!(ctx.cg_bank().unwrap().exceeds(&[0b0111], 1));
        assert!(!ctx.cg_bank().unwrap().exceeds(&[0b0111], 2));
    }

    #[test]
    fn bridge_wave4_hypermoat_graph_tjoin_local_tile_end_to_end() {
        // 6-qubit cyclic ring: H rows (i, i+1 mod 6), unique nonzero codeword {0,1,2,3,4,5} (d=6).
        let prob = SectorProblem {
            label: "w35_bridge_wave4_ring6".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: (0..6)
                .map(|i| BitVec::from_support(6, &[i, (i + 1) % 6]).unwrap())
                .collect(),
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![1, 2, 3, 4, 5, 0]],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let prep = PrepCache::build_w35_in_memory(
            &code,
            0,
            &crate::prep_cache::PrepBuildOptions::compact_osg(PrepTier::Tier1),
        )
        .unwrap();
        let ctx = W35BoundsContext::from_csr(&code, Some(&prep));
        assert!(ctx.graph_tjoin().is_some());
        assert!(ctx.local_tile().is_some());

        // Select {0}: residual = {0, 5} (opposite ends of path 1-2-3-4-5, exact live min = 5!).
        // Test 1: Pure `F2-HyperMoat` prunes at budget 2 (eff_b=1..2 < 5) and survives at budget 5!
        let mut cfg_hm = W35BoundsConfig::default();
        cfg_hm.enable_a2_full_live = false;
        cfg_hm.enable_coset_12 = false;
        cfg_hm.enable_qmitm = false;
        cfg_hm.enable_hypermoat = true;
        cfg_hm.hypermoat_max_absorbs = 8;
        let mut sc = W35BoundsScratch::default();
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, true);
        let d_hm = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st, 1, 3, false, &cfg_hm, &mut sc, "test_hm_prune",
        );
        assert!(matches!(d_hm, PruneDecision::Prune(_)));
        assert_eq!(sc.stats_hypermoat_prunes, 1);

        // Test 2: Wave-4 `Graph-TJoin` (loaded from PrepCache!) prunes at budget 3 (< 5) and survives at budget 5!
        let mut cfg_gtj = W35BoundsConfig::default();
        cfg_gtj.enable_a2_full_live = false;
        cfg_gtj.enable_coset_12 = false;
        cfg_gtj.enable_qmitm = false;
        cfg_gtj.enable_graph_tjoin = true;
        let mut st2 = SearchState::new(&code, 6);
        st2.block_site(&code, 0);
        st2.flip_add(&code, 0, true);
        let d_gtj = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st2, 1, 3, false, &cfg_gtj, &mut sc, "test_gtj_prune",
        );
        assert!(matches!(d_gtj, PruneDecision::Prune(_)));
        assert_eq!(sc.stats_graph_tjoin_prunes, 1);
        let d_gtj_ok = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st2, 1, 5, false, &cfg_gtj, &mut sc, "test_gtj_surv",
        );
        assert!(matches!(d_gtj_ok, PruneDecision::Continue));

        // Test 3: Wave-4 `Local-Tile` (loaded from PrepCache!) survives at budget 5!
        let mut cfg_lt = W35BoundsConfig::default();
        cfg_lt.enable_a2_full_live = false;
        cfg_lt.enable_coset_12 = false;
        cfg_lt.enable_qmitm = false;
        cfg_lt.enable_local_tile = true;
        let d_lt_ok = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st2, 1, 5, false, &cfg_lt, &mut sc, "test_lt_surv",
        );
        assert!(matches!(d_lt_ok, PruneDecision::Continue));
        let st_snap = sc.stats();
        assert!(st_snap.hypermoat_calls >= 1);
        assert!(st_snap.graph_tjoin_calls >= 2);
        assert!(st_snap.local_tile_calls >= 1);
    }

    #[test]
    fn bridge_wave6_d4_seeded_hypermoat_weighted_tjoin_and_owned_a2() {
        // 6-qubit cyclic ring (d=6): selecting {0} gives odd rows {0, 5}, min completion {1,2,3,4,5} (wt 5).
        let prob = SectorProblem {
            label: "w35_bridge_wave6_ring6".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: (0..6)
                .map(|i| BitVec::from_support(6, &[i, (i + 1) % 6]).unwrap())
                .collect(),
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![1, 2, 3, 4, 5, 0]],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let prep = PrepCache::build_w35_in_memory(
            &code,
            0,
            &crate::prep_cache::PrepBuildOptions::compact_osg(PrepTier::Tier1),
        )
        .unwrap();
        let ctx = W35BoundsContext::from_csr(&code, Some(&prep));
        assert!(ctx.a2_frame.is_some());

        // 1. Seed certified D4 with only check 0 packed (load[1]=4, total=4) at budget 5 (gap4=16):
        // F2-HyperMoat must lift total_d from 4 up to 20 (exact min 5*4 = 20 -> gap4_hm = 0!)
        // and propagate strengthened `d4_scratch.total == 20` back to `SearchState`!
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 0);
        st.flip_add(&code, 0, true);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = 1u64 << 1; // load[1] = 4 from check 0 = {0,1} (live {1})
        st.d4_scratch.total = 4;

        let mut cfg_hm = W35BoundsConfig::default();
        cfg_hm.enable_a2_full_live = false;
        cfg_hm.enable_coset_12 = false;
        cfg_hm.enable_qmitm = false;
        cfg_hm.enable_hypermoat = true;
        cfg_hm.hypermoat_max_absorbs = 8;
        let mut sc = W35BoundsScratch::default();
        let dec = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st, 1, 5, false, &cfg_hm, &mut sc, "test_w6_hm_d4",
        );
        assert!(matches!(dec, PruneDecision::Continue));
        assert!(st.d4_scratch.total >= 20, "HyperMoat must strengthen D4 total from 4 to 20, got {}", st.d4_scratch.total);

        // 2. Weighted Graph-TJoin on top of certified D4 (total=4, load[1]=4 -> rc4[1]=0, rc4[2..=5]=4):
        // At budget 4 (gap4 = 12), path 1->2->3->4->5 costs rc4[2]+rc4[3]+rc4[4]+rc4[5] = 16 > 12 -> PRUNE!
        let mut st_gtj = SearchState::new(&code, 6);
        st_gtj.block_site(&code, 0);
        st_gtj.flip_add(&code, 0, true);
        st_gtj.d4_valid = true;
        st_gtj.d4_pure_row_h = true;
        st_gtj.d4_scratch.ensure_words(code.n_words);
        st_gtj.d4_scratch.b2[0] = 1u64 << 1;
        st_gtj.d4_scratch.total = 4;

        let mut cfg_gtj = W35BoundsConfig::default();
        cfg_gtj.enable_a2_full_live = false;
        cfg_gtj.enable_coset_12 = false;
        cfg_gtj.enable_qmitm = false;
        cfg_gtj.enable_graph_tjoin = true;
        let dec_gtj = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st_gtj, 1, 4, false, &cfg_gtj, &mut sc, "test_w6_gtj_rc4",
        );
        assert!(matches!(dec_gtj, PruneDecision::Prune(_)));
        assert_eq!(sc.stats_graph_tjoin_prunes, 1);

        // 3. Cached OwnedSectorFrame A2 must prune when site 3 is blocked (breaks ring -> infeasible!)
        // and continue when ring is intact!
        let mut st_a2 = SearchState::new(&code, 6);
        st_a2.block_site(&code, 0);
        st_a2.flip_add(&code, 0, true);
        st_a2.block_site(&code, 3);
        let mut cfg_a2 = W35BoundsConfig::default();
        cfg_a2.enable_a2_full_live = true;
        cfg_a2.enable_coset_12 = false;
        cfg_a2.enable_qmitm = false;
        let dec_a2 = probe_w35_bounds_post_dual(
            &ctx, &code, &mut st_a2, 1, 5, false, &cfg_a2, &mut sc, "test_w6_a2_owned",
        );
        assert!(matches!(dec_a2, PruneDecision::Prune(_)));
        assert_eq!(sc.stats_a2_prunes, 1);

        // Differential parity check: `run_a2_full_live_owned` == `run_a2_full_live` across live masks!
        let term = dual::TerminalCss {
            n: ctx.n,
            hx: &ctx.h_rows,
            hz: &ctx.g_rows,
        };
        let legacy_frame = dual::SectorFrame::syndrome_only(term, dual::Side::Z).unwrap();
        let owned_frame = ctx.a2_frame.as_ref().unwrap();
        let dom = dual::TrivialDomain;
        let mut a2_sc = dual::A2Scratch::default();
        for live_mask in 0u64..(1u64 << 6) {
            if (live_mask & 1) != 0 {
                continue; // site 0 is selected
            }
            let sel = [1u64];
            let live = [live_mask];
            let fz = [(!(1u64 | live_mask)) & 0x3f];
            let syn = [(1u64 << 0) | (1u64 << 5)];
            let node = dual::NodeRef {
                selected: &sel,
                fixed_zero: &fz,
                live: &live,
                syndrome: &syn,
                logical: None,
                remaining: 5,
                decision_ply: 1,
                state_epoch: 0,
                live_deps: dual::Deps(0),
                domain: &dom,
            };
            let d_ref = dual::run_a2_full_live(&legacy_frame, &node);
            let d_own = dual::run_a2_full_live_owned(owned_frame, &node, &mut a2_sc);
            assert_eq!(d_ref, d_own, "A2 owned mismatch at live_mask={live_mask:#x}");
        }

        // 4. Verify `PrepCache::load_owned_with_max_bytes` fd-level cap (`#86` TOCTOU nit):
        let tmp = std::env::temp_dir().join(format!(
            "qedist_w6_cap_{}_{}.bin",
            std::process::id(),
            code.n
        ));
        let mut writer = PrepCacheWriter::new(&code, PrepTier::Tier1).unwrap();
        writer
            .add_trace_row_pivot_profile(
                1,
                &[CokerRowTrace {
                    row_id: 0,
                    eval_count: 1,
                    prune_hits: 1,
                    score_q16: 100,
                }],
                &[],
            )
            .unwrap();
        let hdr = writer.finish_atomic_to_disk(&tmp).unwrap();
        let fp = CodeFingerprint::from_csr(&code);
        assert!(PrepCache::load_owned_with_max_bytes(&tmp, &fp, true, hdr.total_file_len).is_ok());
        assert!(
            PrepCache::load_owned_with_max_bytes(&tmp, &fp, true, hdr.total_file_len - 1).is_err()
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn bridge_wave7_compact_exact3_w7a_stripe_guard_and_sparse_d4() {
        // 1. Verify `CompactExact3` + `qmitm_artifact_digest` + `decode_qmitm_sector_authenticated`:
        let ring6 = SectorProblem {
            label: "w35_w7_ring6".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: (0..6)
                .map(|i| BitVec::from_support(6, &[i, (i + 1) % 6]).unwrap())
                .collect(),
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![1, 2, 3, 4, 5, 0]],
        };
        let code6 = CsrCode::from_sector_problem(&ring6).unwrap();
        let prep6 = PrepCache::build_w35_in_memory(
            &code6,
            0,
            &crate::prep_cache::PrepBuildOptions::compact_osg(PrepTier::Tier1),
        )
        .unwrap();
        assert!(prep6.qmitm_artifact_digest().is_some());
        let ctx6 = W35BoundsContext::from_csr(&code6, Some(&prep6));
        let sec6 = prep6
            .decode_qmitm_sector_from_trusted_cache(ctx6.qmitm_action().unwrap(), 0)
            .unwrap()
            .expect("CompactExact3 section must decode cleanly from trusted PrepCache");
        assert!(sec6.header().rows3 > 0, "CompactExact3 must populate rows3 > 0");
        assert_eq!(sec6.header().rows4, 0);

        // 2. Verify `W7-A` stripe guard counterexample (`audit_w7_unlocks.md:19`):
        // n = 4, H rows {0,1,2} & {0,1,3}, S = <{0,2,3}>, shift/swap symmetry exchanging 2<->3.
        // Anchor at 1, forbid site 0 (F = {0}): sole witness in stripe is {1,2,3}.
        // With F = {0}, strict Prefix-Dom on A={2,3} MUST NOT prune via q={0} (escaped stripe)!
        // With F = empty, strict Prefix-Dom on A={2,3} MUST prune via q={0} (|q|=1 < |A|=2)!
        let stripe_prob = SectorProblem {
            label: "w35_w7a_stripe_guard".to_string(),
            sector: Sector::Z,
            n: 4,
            checks: vec![
                BitVec::from_support(4, &[0, 1, 2]).unwrap(),
                BitVec::from_support(4, &[0, 1, 3]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(4, &[0, 2, 3]).unwrap()],
            anchor_site: 1,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![0, 1, 3, 2]],
        };
        let code_s = CsrCode::from_sector_problem(&stripe_prob).unwrap();
        let ctx_s = W35BoundsContext::from_csr(&code_s, None);
        let sec_s = ctx_s
            .build_qmitm_sector(0, qmitm::Profile::CompactExact3, qmitm::KeyScheme::FieldPhase, 7)
            .unwrap();
        let guard = qmitm::StrictPrefixDomGuard {
            allow_coset: true,
            s12_exact_wt: false,
            stop_after_prepare: false,
            complete_union_verdict: true,
        };
        let in_stab = |z: &[usize]| -> bool {
            let mut bits = [0u64; 1];
            for &v in z {
                bits[0] |= 1u64 << v;
            }
            !code_s.stab_basis.is_nontrivial_words(&bits)
        };
        // Blocked prefix F = {0}: MUST return Continue (never escape stripe!)
        let blocked = qmitm::check_prefix_dom_strict(
            &sec_s,
            guard,
            &[1, 2, 3],
            Some(1),
            &[1u64 << 0],
            3,
            in_stab,
            |_| false,
        )
        .unwrap();
        assert_eq!(blocked, qmitm::PrefixDomResult::Continue);
        // Empty F: {2,3} strictly reduces to {0} (anchor 1 untouched!) -> Dominated!
        let allowed = qmitm::check_prefix_dom_strict(
            &sec_s,
            guard,
            &[1, 2, 3],
            Some(1),
            &[],
            3,
            in_stab,
            |_| false,
        )
        .unwrap();
        assert_eq!(allowed, qmitm::PrefixDomResult::Dominated);

        // 3. Verify `decode_d4_load_sparse` matches dense `decode_d4_load` on n = 131 (partial tail + dirty reuse):
        let n_test = 131usize;
        let b0 = [0x0123_4567_89ab_cdefu64, 0u64, 0x0000_0000_0000_0005u64];
        let b1 = [0xfedc_ba98_7654_3210u64, 0u64, 0x0000_0000_0000_0003u64];
        let b2 = [0x0000_ffff_0000_0001u64, 0u64, 0x0000_0000_0000_0004u64];
        let mut out = vec![99i16; n_test]; // deliberately dirty scratch
        decode_d4_load_sparse(&b0, &b1, &b2, n_test, &mut out);
        for v in 0..n_test {
            assert_eq!(out[v], decode_d4_load(&b0, &b1, &b2, v), "mismatch at site {v}");
        }
    }

    /// Wave-9 Tests 7 & 11: Mixed state isolation (`d4_scratch` & `d4_pure_row_h` untouched,
    /// preexisting `d4_rc0_tight` cleared on strict shrink, never armed) AND pure-H seed fallback
    /// (scale-4 D4, scale-2 D2, stale prefix, negative/overflow RHS -> zero fallback, zero partial mutation).
    #[test]
    fn bridge_wave9_cleanstrip_isolation_and_seed_fallbacks() {
        let n = 24usize;
        let idx_l = |i: usize, j: usize| (i % 3) * 4 + (j % 4);
        let idx_r = |i: usize, j: usize| 12 + (i % 3) * 4 + (j % 4);
        let mut checks = Vec::new();
        let mut stabilizers = Vec::new();
        for i in 0..3 {
            for j in 0..4 {
                checks.push(
                    BitVec::from_support(
                        n,
                        &[
                            idx_l(i, j),
                            idx_l((i + 2) % 3, j),
                            idx_r(i, j),
                            idx_r(i, (j + 2) % 4),
                        ],
                    )
                    .unwrap(),
                );
                stabilizers.push(
                    BitVec::from_support(
                        n,
                        &[
                            idx_l(i, j),
                            idx_r((i + 1) % 3, j),
                            idx_l(i, (j + 2) % 4),
                            idx_r(i, j),
                        ],
                    )
                    .unwrap(),
                );
            }
        }
        let mut gx = vec![0usize; n];
        let mut gy = vec![0usize; n];
        for i in 0..3 {
            for j in 0..4 {
                gx[idx_l(i, j)] = idx_l((i + 1) % 3, j);
                gx[idx_r(i, j)] = idx_r((i + 1) % 3, j);
                gy[idx_l(i, j)] = idx_l(i, (j + 1) % 4);
                gy[idx_r(i, j)] = idx_r(i, (j + 1) % 4);
            }
        }
        let prob = SectorProblem {
            label: "w9_bridge_fixture".into(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers,
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![gx, gy],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut ctx = W35BoundsContext::from_csr_for_sector(&code, 0, None);
        assert!(ctx.cleanstrip_catalog().is_none(), "lazy init must keep cleanstrip None by default");
        assert!(ctx.init_cleanstrip(&code, 0), "fixture must certify cleanstrip");
        assert!(ctx.cleanstrip_identity_sha256().is_some());

        let mut cfg = W35BoundsConfig::default();
        cfg.enable_cg_bank = false;
        cfg.enable_hypermoat = false;
        cfg.enable_local_tile = false;
        cfg.enable_qmitm = false;
        cfg.enable_cleanstrip = true;
        cfg.cleanstrip_sector = cleanstrip::CLEANSTRIP_SECTOR_V;

        let mut sc = W35BoundsScratch::default();

        // Test 7: snapshot `d4_scratch` and `d4_pure_row_h` (both false & true) across NoChange, Locks, Prune!
        for init_pure in [false, true] {
            let mut state = SearchState::new(&code, 6);
            state.block_site(&code, 0);
            state.flip_add(&code, 0, true); // L00 -> sw > 0
            state.d4_scratch.ensure_words(1);
            state.d4_scratch.b0[0] = 0b1010_0100;
            state.d4_scratch.b1[0] = 0b0101_0000;
            state.d4_scratch.b2[0] = 0b0000_0010; // load 4 on site 1 -> Q12 load 12
            state.d4_scratch.total = 3; // Q12 rhs = 9 (when pure)
            state.d4_valid = true;
            state.d4_pure_row_h = init_pure;
            state.d4_rc0_tight = true; // preexisting tight flag!

            let snap_b0 = state.d4_scratch.b0.clone();
            let snap_b1 = state.d4_scratch.b1.clone();
            let snap_b2 = state.d4_scratch.b2.clone();
            let snap_tot = state.d4_scratch.total;

            let dec = probe_w35_bounds_pre_s18(
                &ctx, &code, &mut state, 1, 2, true, &cfg, None, &[], &mut sc, "test_w9_iso",
            );
            assert_eq!(state.d4_scratch.b0, snap_b0);
            assert_eq!(state.d4_scratch.b1, snap_b1);
            assert_eq!(state.d4_scratch.b2, snap_b2);
            assert_eq!(state.d4_scratch.total, snap_tot);
            assert_eq!(state.d4_pure_row_h, init_pure);
            if state.u_alive_valid {
                assert!(!state.d4_rc0_tight, "strict shrink MUST clear preexisting d4_rc0_tight");
                assert!(state.hom_dep_events >= 1 && state.prefix_dep_events >= 1);
            }
            if matches!(dec, PruneDecision::Prune(_)) {
                assert!(state.hom_dep_events >= 1 && state.prefix_dep_events >= 1);
            }
        }

        // Test 11: Seed fallbacks — stale `d4_prefix_dep` without `u_alive`, i64::MAX overflow,
        // and D2 scale-2 fallback (`completion_total * 6`)!
        let mut state_ovf = SearchState::new(&code, 12);
        state_ovf.block_site(&code, 0);
        state_ovf.flip_add(&code, 0, true);
        state_ovf.d4_scratch.ensure_words(1);
        state_ovf.d4_scratch.total = i64::MAX; // checked_mul(3) overflows -> must fall back cleanly!
        state_ovf.d4_valid = true;
        state_ovf.d4_pure_row_h = true;
        state_ovf.d4_prefix_dep = true; // stale without u_alive -> also rejects D4!
        state_ovf.used_bitboard_d2 = true;
        state_ovf.completion_denom = 2;
        state_ovf.completion_total = 1; // valid D2 fallback -> Q12 rhs = 6!
        state_ovf.load_ge1[0] = 1u64 << 1;
        state_ovf.load_ge2[0] = 0;

        let dec_fb = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut state_ovf, 1, 10, true, &cfg, None, &[], &mut sc, "test_w9_fb",
        );
        assert!(matches!(dec_fb, PruneDecision::Continue));
        assert!(!state_ovf.d4_rc0_tight);
        assert!(sc.stats().cleanstrip_calls >= 3);

        // `#152` Blocker #1 regression test: under `s12_exact_wt = true` on a non-even-parity code
        // (or simulated `!exact_wt_ok`), CleanStrip `Locks` MUST NEVER widen a preexisting `state.u_alive`!
        let mut code_odd = code.clone();
        code_odd.parity.even = false;
        let mut ctx_odd = W35BoundsContext::from_csr_for_sector(&code_odd, 0, None);
        assert!(ctx_odd.init_cleanstrip(&code_odd, 0));
        let mut state_no_widen = SearchState::new(&code_odd, 6);
        state_no_widen.block_site(&code_odd, 0);
        state_no_widen.flip_add(&code_odd, 0, true);
        state_no_widen.s12_exact_wt = true;
        state_no_widen.u_alive_valid = true;
        let narrow_u = (1u64 << 1) | (1u64 << 2);
        state_no_widen.u_alive[0] = narrow_u;
        state_no_widen.u_alive_count = 2;
        state_no_widen.d4_rc0_tight = true;
        let _ = probe_w35_bounds_pre_s18(
            &ctx_odd, &code_odd, &mut state_no_widen, 1, 2, true, &cfg, None, &[], &mut sc, "test_w9_nowiden",
        );
        assert_eq!(
            state_no_widen.u_alive[0] & !narrow_u,
            0,
            "CleanStrip Locks MUST NEVER widen preexisting state.u_alive under !exact_wt_ok"
        );

        // Wave-10D + 10B defaults & `Q=60` Deep-SPD -> `CleanStrip v2` lossless handoff check!
        let t1 = W35BoundsConfig::tier1_default();
        let t2 = W35BoundsConfig::tier2_default();
        assert!(!t1.enable_local_tile && !t2.enable_local_tile);
        assert!(t1.enable_spd60 && t2.enable_spd60);

        let mut cfg_w10 = W35BoundsConfig::default();
        cfg_w10.enable_cg_bank = false;
        cfg_w10.enable_hypermoat = true;
        cfg_w10.enable_spd60 = true;
        cfg_w10.enable_cleanstrip = true;
        cfg_w10.cleanstrip_sector = cleanstrip::CLEANSTRIP_SECTOR_V;
        let mut st_w10 = SearchState::new(&code, 6);
        st_w10.block_site(&code, 0);
        st_w10.flip_add(&code, 0, true);
        st_w10.used_bitboard_d2 = true;
        st_w10.completion_denom = 2;
        st_w10.completion_total = 2; // D2 seed -> 30*2 = 60 -> Deep-SPD + HM(Q60) -> quantize -> CleanStrip!
        st_w10.load_ge1[0] = (1u64 << 1) | (1u64 << 2);
        st_w10.load_ge2[0] = 0;
        let mut sc_w10 = W35BoundsScratch::default();
        let _ = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut st_w10, 1, 4, true, &cfg_w10, None, &[], &mut sc_w10, "test_w10_spd60",
        );
        assert_eq!(sc_w10.stats().spd60_calls, 1);
        assert_eq!(sc_w10.stats().cleanstrip_calls, 1);
    }

    #[test]
    fn test_w10_bridge_box_dual_stage2_prune_and_u_alive_isolation() {
        // Two disjoint feasible 4-cycles (n=8, exact min weight = 4 via {0,2,4,6}) + 2 irrelevant
        // slack qubits (q=8,9 in an even check r8={8,9}):
        // - At `eff_b = 3`: Stage-2 BoxDual MUST PRUNE (`lb_q = 4096 > 3072`).
        // - At `eff_b = 4`: Stage-2 BoxDual MUST SURVIVE (`lb_q = 4096`, `gap_q = 0`) and lock
        //   `q = 8, 9` via `rc_banned` into `state.u_alive`, clearing `d4_valid` & `d4_rc0_tight`!
        let mut checks = Vec::new();
        for supp in [
            vec![0usize, 1],
            vec![1, 2],
            vec![2, 3],
            vec![0, 3],
            vec![4, 5],
            vec![5, 6],
            vec![6, 7],
            vec![4, 7],
            vec![8, 9],
        ] {
            checks.push(BitVec::from_support(10, &supp).unwrap());
        }
        let prob = SectorProblem {
            label: "box_dual_bridge_test".into(),
            sector: Sector::Z,
            n: 10,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut ctx = W35BoundsContext::from_csr_for_sector(&code, 0, None);
        assert!(ctx.init_box_dual(&code));
        assert!(ctx.box_dual_bank().is_some());

        // Set syndrome on all 8 4-cycle checks (rows 0..8); row 8 (`{8, 9}`) is even (0).
        let mut cfg = W35BoundsConfig::default();
        cfg.enable_box_dual = true;
        cfg.box_dual_min_budget = 1;
        cfg.box_dual_max_gap4 = 48;

        let mut sc = W35BoundsScratch::default();

        // Case 1: `eff_b = 3` -> min weight is 4 -> Stage-2 BoxDual MUST PRUNE!
        let mut st_prune = SearchState::new(&code, 6);
        for r in 0..8 {
            st_prune.syndrome[0] |= 1u64 << r;
        }
        st_prune.sw = 8;
        let dec = probe_w35_bounds_post_s18(
            &ctx, &code, &mut st_prune, 0, 3, false, &cfg, &[], &mut sc, "test_w10_bd_prune",
        );
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Fractional)));
        assert_eq!(sc.stats().box_dual_calls, 1);
        assert_eq!(sc.stats().box_dual_prunes, 1);

        // Case 2: `eff_b = 4` -> feasible (`{0,2,4,6}`), `lb_q = 4096 == 1024*4` (`gap_q = 0`),
        // so `q=8, 9` have `r_q = 1024 > 0` -> BoxDual bans `q=8, 9` into `state.u_alive` & SURVIVES!
        let mut st_lock = SearchState::new(&code, 6);
        for r in 0..8 {
            st_lock.syndrome[0] |= 1u64 << r;
        }
        st_lock.sw = 8;
        st_lock.d4_valid = true;
        st_lock.d4_rc0_tight = true;
        let dec2 = probe_w35_bounds_post_s18(
            &ctx, &code, &mut st_lock, 0, 4, false, &cfg, &[], &mut sc, "test_w10_bd_lock",
        );
        assert!(matches!(dec2, PruneDecision::Continue));
        assert!(st_lock.u_alive_valid);
        assert_eq!(st_lock.u_alive[0], 0b00_1111_1111u64, "q=8,9 MUST be banned in state.u_alive");
        assert_eq!(st_lock.u_alive_count, 8);
        assert!(!st_lock.d4_valid && !st_lock.d4_rc0_tight);
        assert!(sc.stats().box_dual_locks >= 2);

        // Case 3 (`#175` Guard #4c): under `!exact_wt_ok`, BoxDual MUST NOT write or widen `state.u_alive`!
        let mut code_odd = code.clone();
        code_odd.parity.even = false;
        let mut ctx_odd = W35BoundsContext::from_csr_for_sector(&code_odd, 0, None);
        assert!(ctx_odd.init_box_dual(&code_odd));
        let mut st_now = SearchState::new(&code_odd, 6);
        for r in 0..8 {
            st_now.syndrome[0] |= 1u64 << r;
        }
        st_now.sw = 8;
        st_now.s12_exact_wt = true;
        st_now.u_alive_valid = true;
        let narrow = 0b00_0000_0111u64;
        st_now.u_alive[0] = narrow;
        st_now.u_alive_count = 3;
        let _ = probe_w35_bounds_post_s18(
            &ctx_odd, &code_odd, &mut st_now, 0, 4, false, &cfg, &[], &mut sc, "test_w10_bd_nowiden",
        );
        assert_eq!(st_now.u_alive[0] & !narrow, 0);

        // Case 4 (Wave-10.2b Pillars A & B end-to-end): `Coker60` Stage-1 + `RC-WRREF` + `Q1024 Bridge` + `RC-BRANCH`!
        let mut cfg_ab = W35BoundsConfig::default();
        cfg_ab.enable_cg_bank = false;
        cfg_ab.enable_spd60 = true;
        cfg_ab.enable_coker60 = true;
        cfg_ab.enable_box_dual = true;
        cfg_ab.box_dual_min_budget = 1;
        cfg_ab.enable_rc_cascade = true;

        let mut st_pre = SearchState::new(&code, 6);
        for r in 0..8 {
            st_pre.syndrome[0] |= 1u64 << r;
        }
        st_pre.sw = 8;
        let mut sc_ab = W35BoundsScratch::default();
        let dec_pre = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut st_pre, 0, 4, false, &cfg_ab, None, &[], &mut sc_ab, "test_w10_coker60_pre",
        );
        assert!(matches!(dec_pre, PruneDecision::Continue));
        assert_eq!(sc_ab.stats().coker60_calls, 1);

        let dec_post = probe_w35_bounds_post_s18(
            &ctx, &code, &mut st_pre, 0, 4, false, &cfg_ab, &[], &mut sc_ab, "test_w10_rc_cascade_post",
        );
        assert!(matches!(dec_post, PruneDecision::Continue));
        assert_eq!(sc_ab.stats().rc_wrref_calls, 1);
        assert_eq!(sc_ab.stats().q1024_bridge_calls, 1);
        assert!(sc_ab.last_rc_branch_row.is_some());
        assert!(!sc_ab.last_rc_branch_sites.is_empty());
    }

    #[test]
    fn test_w11_bridge_sech_throttle_posts18_coker60_and_rc_forced_export() {
        // 1. `G7` `last_rc_forced_{ones,hom,pdep}` export + `PostS18` `Spd60 + Coker60 -> BoxDual`
        //    handoff (`#242` Guard #4 + `#243` Zero-Collision Contract):
        //    Build a code where `q = 0` is uniquely forced (`x_0 = 1`) at `eff_b = 2`:
        //      r0 = {0, 1}, r1 = {0, 2}, r2 = {0, 3}, r3 = {4, 5}
        //    With syndrome `{r0, r1, r2, r3}` (`sw = 4`) and `eff_b = 2`:
        //    - Every weight-2 solution MUST pick `q = 0` (covers r0,r1,r2) + either `4` or `5` (covers r3).
        //    - Note `rc_forced = [0]` does NOT cause a refutation cascade (after forcing `q = 0`,
        //      `rem_b = 1` and `r3 = {4, 5}` still has 2 live sites!).
        //    - Therefore `BoxDual` MUST survive with `rc_forced_len == 1` (`q = 0`) and export it
        //      into `sc.last_rc_forced_ones == vec![0]`, bumping `box_dual_forced_restarts == 1`!
        let checks = vec![
            BitVec::from_support(8, &[0, 1]).unwrap(),
            BitVec::from_support(8, &[0, 2]).unwrap(),
            BitVec::from_support(8, &[0, 3]).unwrap(),
            BitVec::from_support(8, &[4, 5]).unwrap(),
            BitVec::from_support(8, &[6, 7]).unwrap(),
        ];
        let prob = SectorProblem {
            label: "w11_forced_export_test".into(),
            sector: Sector::Z,
            n: 8,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut ctx = W35BoundsContext::from_csr_for_sector(&code, 0, None);
        assert!(ctx.init_box_dual(&code));

        // 1a. Verify `PostS18` `Spd60 + Coker60 -> BoxDual` handoff (`#242` Guard #4):
        //     `d4_scratch.total` is NEVER mutated by PostS18 `Spd60+Coker60`, while `spd60_calls`,
        //     `coker60_calls`, and `box_dual_calls` all fire!
        let mut cfg_post = W35BoundsConfig::default();
        cfg_post.enable_cg_bank = false;
        cfg_post.enable_spd60 = true;
        cfg_post.enable_coker60 = true;
        cfg_post.enable_box_dual = true;
        cfg_post.box_dual_min_budget = 1;
        cfg_post.enable_rc_cascade = true;

        let mut st_post = SearchState::new(&code, 4);
        st_post.syndrome[0] = 0b0_1111u64;
        st_post.sw = 4;
        st_post.d4_scratch.ensure_words(1);
        st_post.d4_scratch.total = 0;
        st_post.d4_valid = true;
        st_post.d4_pure_row_h = true;

        let mut sc_post = W35BoundsScratch::default();
        let dec_post = probe_w35_bounds_post_s18(
            &ctx, &code, &mut st_post, 0, 2, false, &cfg_post, &[], &mut sc_post, "test_w11_post_handoff",
        );
        assert!(matches!(dec_post, PruneDecision::Continue));
        assert_eq!(st_post.d4_scratch.total, 0, "#242 Guard #4: PostS18 Spd60 must NEVER mutate d4_scratch.total");
        assert!(sc_post.stats().spd60_calls >= 1);
        assert!(sc_post.stats().coker60_calls >= 1);
        assert!(sc_post.stats().box_dual_calls >= 1);

        // 1b. Verify `G7` `last_rc_forced_{ones,hom,pdep}` export + guards (`#242` #1c + `#243`):
        //     Solve the exact unique-dual forced-1 fixture (`r0={5,6}` + `ExternalHomCutArena`
        //     `{0,1,2}>=2, {0,3,4}>=2`, `eff_b=4` -> `rc_forced_glob == [0], used_hom_cuts == true`),
        //     export via `export_box_dual_rc_forced`, verify `pdep`/`hom`/dedup/guards, and verify
        //     both `pre_s18` and `post_s18` clear `last_rc_forced_*` at entry!
        let mut sc = W35BoundsScratch::default();
        let code_f = CsrCode::from_sector_problem(&SectorProblem {
            label: "w11_g7_exact".into(),
            sector: Sector::Z,
            n: 7,
            checks: vec![BitVec::from_support(7, &[5, 6]).unwrap()],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        })
        .unwrap();
        let mut arena_f = box_dual::ExternalHomCutArena::default();
        arena_f.push_cut(&[0, 1, 2], 2);
        arena_f.push_cut(&[0, 3, 4], 2);
        let bd_f = sc.box_dual_scratch.solve_node_arena(
            &code_f,
            None,
            &[0b111_1111u64],
            &[0b1u64],
            4,
            &arena_f,
            &[0u64],
            &[],
            false,
            box_dual::BoxDualParams::default(),
        );
        assert_eq!(
            bd_f,
            box_dual::BoxDualOutcome::Survived {
                lb_q: 4096,
                used_hom_cuts: true,
                rc_banned_len: 0,
                rc_forced_len: 1,
            }
        );
        // Guard checks: blocked under `stop_after_prepare` or `used_hom_cuts && s12_exact_wt`!
        assert!(!export_box_dual_rc_forced(
            7, &[0b111_1111u64], &sc.box_dual_scratch.rc_forced_glob, true, 0, true, true, false,
            &mut sc.last_rc_forced_ones, &mut sc.last_rc_forced_hom, &mut sc.last_rc_forced_pdep,
            &mut sc.stats_box_dual_forced_restarts,
        ));
        assert!(!export_box_dual_rc_forced(
            7, &[0b111_1111u64], &sc.box_dual_scratch.rc_forced_glob, true, 0, true, false, true,
            &mut sc.last_rc_forced_ones, &mut sc.last_rc_forced_hom, &mut sc.last_rc_forced_pdep,
            &mut sc.stats_box_dual_forced_restarts,
        ));
        // Normal export: sets `ones=[0]`, `hom=true`, `pdep=true`, bumps `box_dual_forced_restarts == 1`!
        assert!(export_box_dual_rc_forced(
            7, &[0b111_1111u64], &sc.box_dual_scratch.rc_forced_glob, true, 0, true, false, false,
            &mut sc.last_rc_forced_ones, &mut sc.last_rc_forced_hom, &mut sc.last_rc_forced_pdep,
            &mut sc.stats_box_dual_forced_restarts,
        ));
        assert_eq!(sc.last_rc_forced_ones, vec![0usize]);
        assert!(sc.last_rc_forced_hom && sc.last_rc_forced_pdep);
        assert_eq!(sc.stats().box_dual_forced_restarts, 1);
        // `#242` Guard #1c: non-hom with `live_deps_u8 != 0` sets `hom=false, pdep=true`!
        assert!(export_box_dual_rc_forced(
            7, &[0b111_1111u64], &[0u32, 0u32], false, 1, true, false, false,
            &mut sc.last_rc_forced_ones, &mut sc.last_rc_forced_hom, &mut sc.last_rc_forced_pdep,
            &mut sc.stats_box_dual_forced_restarts,
        ));
        assert_eq!(sc.last_rc_forced_ones, vec![0usize]);
        assert!(!sc.last_rc_forced_hom && sc.last_rc_forced_pdep);
        assert_eq!(sc.stats().box_dual_forced_restarts, 2);
        // Entry clears on BOTH `pre_s18` and `post_s18`!
        let _ = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut st_post, 0, 2, false, &cfg_post, None, &[], &mut sc, "test_w11_clr_pre",
        );
        assert!(sc.last_rc_forced_ones.is_empty() && !sc.last_rc_forced_hom && !sc.last_rc_forced_pdep);
        sc.last_rc_forced_ones.push(0);
        sc.last_rc_forced_hom = true;
        sc.last_rc_forced_pdep = true;
        let mut cfg_clr = cfg_post;
        cfg_clr.enable_box_dual = false;
        cfg_clr.enable_rc_cascade = false;
        let _ = probe_w35_bounds_post_s18(
            &ctx, &code, &mut st_post, 0, 2, false, &cfg_clr, &[], &mut sc, "test_w11_clr_post",
        );
        assert!(sc.last_rc_forced_ones.is_empty() && !sc.last_rc_forced_hom && !sc.last_rc_forced_pdep);

        // 2. `SecH` `gap >= 4` lock-storm throttle (`#242` Guard #5):
        //    On the 24-qubit BB fixture, set `gap >= 4` in `CLEANSTRIP_SECTOR_H` where dropped sites
        //    are disjoint from odd checks in `state.syndrome`: BOTH `state.u_alive` AND `sc.live`
        //    must stay unmutated! Meanwhile in `CLEANSTRIP_SECTOR_V`, `cs_v` locks unconditionally.
        let n = 24usize;
        let idx_l = |i: usize, j: usize| (i % 3) * 4 + (j % 4);
        let idx_r = |i: usize, j: usize| 12 + (i % 3) * 4 + (j % 4);
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for i in 0..3 {
            for j in 0..4 {
                hx.push(
                    BitVec::from_support(
                        n,
                        &[
                            idx_l(i, j),
                            idx_l((i + 2) % 3, j),
                            idx_r(i, j),
                            idx_r(i, (j + 2) % 4),
                        ],
                    )
                    .unwrap(),
                );
                hz.push(
                    BitVec::from_support(
                        n,
                        &[
                            idx_l(i, j),
                            idx_r((i + 1) % 3, j),
                            idx_l(i, (j + 2) % 4),
                            idx_r(i, j),
                        ],
                    )
                    .unwrap(),
                );
            }
        }
        let mut gx = vec![0usize; n];
        let mut gy = vec![0usize; n];
        for i in 0..3 {
            for j in 0..4 {
                gx[idx_l(i, j)] = idx_l((i + 1) % 3, j);
                gx[idx_r(i, j)] = idx_r((i + 1) % 3, j);
                gy[idx_l(i, j)] = idx_l(i, (j + 1) % 4);
                gy[idx_r(i, j)] = idx_r(i, (j + 1) % 4);
            }
        }
        let prob_bb = SectorProblem {
            label: "w11_sech_throttle_fixture".into(),
            sector: Sector::Z,
            n,
            checks: hx,
            stabilizers: hz,
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![gx, gy],
        };
        let code_bb = CsrCode::from_sector_problem(&prob_bb).unwrap();
        let mut ctx_bb = W35BoundsContext::from_csr_for_sector(&code_bb, 0, None);
        assert!(ctx_bb.init_cleanstrip(&code_bb, 0));

        // Construct a synthetic state where site 1 has D4 load 3 (Q12=9) and site 2 has D4 load 0
        // (Q12=0), `d4_scratch.total = 2` (Q12 rhs = 6), budget = 1 (limit = 12, gap = 6 >= 4),
        // and the single odd check `r = 0` contains sites `{0, 8, 12, 14}` — we make `free_mask`
        // contain ONLY `{1, 2, 12}` where `{1, 12}` have load 3 (kept, slack 3 <= 6) and ONLY site
        // `2` (NOT in odd check `r = 0`!) has load 0 (dropped, slack 12 > 6)!
        let make_throttle_state = || {
            let mut s = SearchState::new(&code_bb, 4);
            s.syndrome[0] = 1u64 << 0; // only r0 = {0, 8, 12, 14} is odd
            s.sw = 1;
            // Include `6 = L(1, 2)` (same V_2 strip as `2 = L(0, 2)`) saturated at D4=4 (Q12=12)
            // alongside `1 = L(0, 1)` (same H_0 strip as `2`) and `12 = R(0, 0)`, so NEITHER H_0
            // NOR V_2 has residual capacity; `total = 2` => rhs=6, limit=12 => exact `gap = 6 >= 4`!
            s.free_mask[0] = (1u64 << 1) | (1u64 << 2) | (1u64 << 6) | (1u64 << 12);
            s.d4_scratch.ensure_words(1);
            s.d4_scratch.b0[0] = 1u64 << 2;
            s.d4_scratch.b1[0] = 0;
            s.d4_scratch.b2[0] = (1u64 << 1) | (1u64 << 6) | (1u64 << 12);
            s.d4_scratch.total = 2;
            s.d4_valid = true;
            s.d4_pure_row_h = true;
            s
        };
        let mut st_h = make_throttle_state();

        let mut cfg_h = W35BoundsConfig::default();
        cfg_h.enable_cg_bank = false;
        cfg_h.enable_hypermoat = false;
        cfg_h.enable_qmitm = false;
        cfg_h.enable_cleanstrip = true;
        cfg_h.cleanstrip_sector = cleanstrip::CLEANSTRIP_SECTOR_H;

        let mut sc_h = W35BoundsScratch::default();
        let dec_h = probe_w35_bounds_pre_s18(
            &ctx_bb, &code_bb, &mut st_h, 0, 1, true, &cfg_h, None, &[], &mut sc_h, "test_w11_sech_throttle",
        );
        assert!(matches!(dec_h, PruneDecision::Continue));
        // Dropped site 2 does NOT touch odd check r0 -> SecH gap>=4 throttle MUST skip mutating
        // BOTH `state.u_alive` AND `sc.live`/`sc.fixed_zero` (`#242` Guard #5)!
        assert!(!st_h.u_alive_valid, "SecH gap>=4 non-odd drop must NOT mutate state.u_alive!");
        assert_eq!(
            sc_h.live[0], st_h.free_mask[0],
            "#242 Guard #5: throttled SecH Locks must NOT mutate sc.live!"
        );
        assert_eq!(sc_h.stats().cleanstrip_locks, 0);

        // Same state in `CLEANSTRIP_SECTOR_V`: `cs_v` MUST still apply the lock!
        let mut st_v = make_throttle_state();
        let mut cfg_v = cfg_h;
        cfg_v.cleanstrip_sector = cleanstrip::CLEANSTRIP_SECTOR_V;
        let mut sc_v = W35BoundsScratch::default();
        let _ = probe_w35_bounds_pre_s18(
            &ctx_bb, &code_bb, &mut st_v, 0, 1, true, &cfg_v, None, &[], &mut sc_v, "test_w11_csv_keeps_locks",
        );
        assert!(st_v.u_alive_valid, "CLEANSTRIP_SECTOR_V must preserve 100% unconditional lock writeback!");
        assert_eq!(st_v.u_alive[0], (1u64 << 1) | (1u64 << 6) | (1u64 << 12));
    }

    #[test]
    fn test_w12_bridge_q60_wrref_secv_skip_and_stale_guards() {
        // 1. Direct zero-LP `Q=60 -> RC-WRREF` (`§A6.6`) + `F0` lock + `F1` (`G7`) export:
        //    4 qubits, checks `r0={0,1}` (odd), `r1={2,3}` (odd), `r2={0,1,2}` (even):
        //    Every valid completion has `x0^x1=1`, `x0^x1^x2=0 => x2=1 (F1!)`, `x2^x3=1 => x3=0 (F0!)`,
        //    with exact wt-2 solutions `{0, 2}` and `{1, 2}`!
        //    With disjoint odd checks `r0, r1` seeded at `d4_load = [4,4,4,4]` (`total = 8`, `eff_b = 2`
        //    => `gap60 = 0`), `P_cols = {0,1,2,3}` spans `syndrome = {0,1}`, so `Coker60` survives and
        //    direct `Q=60 -> RC-WRREF` fires, locks `x3=0`, and exports `last_rc_forced_ones == [2]`!
        let checks_q60 = vec![
            BitVec::from_support(4, &[0, 1]).unwrap(),
            BitVec::from_support(4, &[2, 3]).unwrap(),
            BitVec::from_support(4, &[0, 1, 2]).unwrap(),
        ];
        let prob_q60 = SectorProblem {
            label: "w12_q60_wrref".into(),
            sector: Sector::Z,
            n: 4,
            checks: checks_q60,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code_q60 = CsrCode::from_sector_problem(&prob_q60).unwrap();
        let ctx_q60 = W35BoundsContext::from_csr_for_sector(&code_q60, 0, None);

        let mut cfg = W35BoundsConfig::default();
        cfg.enable_coker60 = true;
        cfg.enable_spd60 = false; // M1-only fast path!
        cfg.enable_rc_cascade = true;
        cfg.enable_box_dual = false; // ZERO BoxDual!
        cfg.enable_hypermoat = false;
        cfg.enable_graph_tjoin = false;
        cfg.enable_cdcl_leaf = false;

        let mut st2 = SearchState::new(&code_q60, 4);
        st2.syndrome[0] = 0b011u64; // r0, r1 odd; r2 even
        st2.sw = 2;
        st2.free_mask[0] = 0b1111u64;
        // Disjoint odd checks r0={0,1} and r1={2,3} give valid D4 load 4 on all 4 sites (`total = 8` => `seed_60 = 120`, `gap60 = 0`)!
        st2.d4_scratch.ensure_words(1);
        st2.d4_scratch.b0[0] = 0;
        st2.d4_scratch.b1[0] = 0;
        st2.d4_scratch.b2[0] = 0b1111u64;
        st2.d4_scratch.total = 8;
        st2.d4_valid = true;
        st2.d4_pure_row_h = true;

        let mut sc2 = W35BoundsScratch::default();
        let dec2 = probe_w35_bounds_post_s18(
            &ctx_q60, &code_q60, &mut st2, 0, 2, true, &cfg, &[], &mut sc2, "w12_q60_wrref_tight",
        );
        assert!(matches!(dec2, PruneDecision::Continue));
        assert_eq!(sc2.stats().box_dual_calls, 0, "BoxDual MUST NOT run in zero-LP Q=60 path!");
        assert_eq!(sc2.stats().rc_wrref_calls, 1, "Direct Q=60 -> RC-WRREF MUST fire!");
        assert_eq!(sc2.stats().rc_wrref_locks, 1, "Direct Q=60 -> RC-WRREF MUST lock x3=0!");
        assert_eq!(st2.u_alive[0], 0b0111u64, "Site 3 must be locked out of u_alive!");
        assert_eq!(
            sc2.last_rc_forced_ones,
            vec![2usize],
            "Direct Q=60 -> RC-WRREF MUST export certified F1 site 2 into last_rc_forced_ones!"
        );
        assert!(
            sc2.last_rc_forced_pdep,
            "#270 Guard #5: post-lock live_deps_u8=1 MUST propagate into last_rc_forced_pdep!"
        );

        // 2. `#270` Guard #1 stale `smin_locked_glob` clear when `Coker60` is skipped (`gap60_pre > max_gap60`):
        let mut st_stale = SearchState::new(&code_q60, 10);
        st_stale.syndrome[0] = 0b011u64;
        st_stale.sw = 2;
        st_stale.free_mask[0] = 0b1111u64;
        let mut cfg_stale = cfg;
        cfg_stale.enable_rc_cascade = false;
        cfg_stale.coker60_params.max_gap60 = 0; // force Coker60 skip (`gap60_pre > 0`)!
        let mut sc_stale = W35BoundsScratch::default();
        let mut ck_dirty = coker60::Coker60Scratch::default();
        ck_dirty.smin_locked_glob = vec![0, 1, 2, 3]; // stale locks from a previous node!
        sc_stale.coker60_scratch = Some(Box::new(ck_dirty));
        let dec_stale = probe_w35_bounds_post_s18(
            &ctx_q60,
            &code_q60,
            &mut st_stale,
            0,
            6,
            true,
            &cfg_stale,
            &[],
            &mut sc_stale,
            "w12_stale_smin",
        );
        assert!(
            matches!(dec_stale, PruneDecision::Continue),
            "#270 Guard #1: stale smin_locked_glob MUST be cleared before gap60_pre gate and NEVER prune!"
        );
        assert!(
            sc_stale
                .coker60_scratch
                .as_ref()
                .unwrap()
                .smin_locked_glob
                .is_empty(),
            "#270 Guard #1: smin_locked_glob MUST be unconditionally cleared!"
        );

        // 3. `#270` Guard #5 `SecV` `bd_cs_ok` early gate skips `BoxDual` completely!
        let mut cfg_secv = W35BoundsConfig::default();
        cfg_secv.enable_cleanstrip = true;
        cfg_secv.cleanstrip_sector = cleanstrip::CLEANSTRIP_SECTOR_V;
        cfg_secv.enable_box_dual = true;
        cfg_secv.box_dual_min_budget = 2;
        cfg_secv.enable_spd60 = false;
        cfg_secv.enable_coker60 = false;
        cfg_secv.enable_graph_tjoin = false;
        cfg_secv.enable_cdcl_leaf = false;
        let mut sc_secv = W35BoundsScratch::default();
        let dec_secv = probe_w35_bounds_post_s18(
            &ctx_q60,
            &code_q60,
            &mut st2,
            0,
            2,
            true,
            &cfg_secv,
            &[],
            &mut sc_secv,
            "w12_secv_skip_bd",
        );
        assert!(matches!(dec_secv, PruneDecision::Continue));
        assert_eq!(
            sc_secv.stats().box_dual_calls,
            0,
            "#270 Guard #5: CLEANSTRIP_SECTOR_V MUST skip BoxDual completely!"
        );

        // 4. `#276` top-ply online `BoxDual` gate (`wt <= 4 && eff_b >= 20`):
        //    `wt = 5 > box_dual_max_wt (4)` MUST skip `BoxDual` completely!
        let mut cfg_top = W35BoundsConfig::default();
        cfg_top.enable_box_dual = true;
        cfg_top.box_dual_min_budget = 2;
        cfg_top.enable_spd60 = false;
        cfg_top.enable_coker60 = false;
        cfg_top.enable_graph_tjoin = false;
        cfg_top.enable_cdcl_leaf = false;
        let mut sc_top = W35BoundsScratch::default();
        let dec_top = probe_w35_bounds_post_s18(
            &ctx_q60,
            &code_q60,
            &mut st2,
            5, // wt = 5 > 4 -> MUST skip online BoxDual!
            2,
            true,
            &cfg_top,
            &[],
            &mut sc_top,
            "w12_top_ply_skip_bd",
        );
        assert!(matches!(dec_top, PruneDecision::Continue));
        assert_eq!(
            sc_top.stats().box_dual_calls,
            0,
            "#276 top-ply gate: wt=5 > box_dual_max_wt(4) MUST skip online BoxDual!"
        );
    }

    #[test]
    fn test_w12b_bridge_box_dual512_pre_post_and_handoff() {
        // End-to-end `PrepCache` v2 auto-load -> `W35BoundsContext::from_csr_for_sector` ->
        // `PreS18` (`allow_rc_forced=false`!) -> `PostS18` (`rc_forced` export + zero-LP handoff to
        // `RC-WRREF` & `Q=1024` Bridge with ZERO online `BoxDual` calls)!
        let checks = vec![
            BitVec::from_support(4, &[0, 1]).unwrap(),
            BitVec::from_support(4, &[2, 3]).unwrap(),
            BitVec::from_support(4, &[0, 1, 2]).unwrap(),
        ];
        let prob = SectorProblem {
            label: "w12b_bridge_bd512".into(),
            sector: Sector::Z,
            n: 4,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        // Lane 0: `r0` (120) + `r1` (120) -> `lb = 240` at `eff_b = 2` (`gap_q = 0`), ZERO online LP!
        let wire = box_dual512::Bd512WireBank {
            css_side: 0,
            q_scale: 120,
            n: 4,
            m: 3,
            g: 0,
            cuts: vec![
                box_dual512::Bd512CutWitness::RawCheck { row: 0 },
                box_dual512::Bd512CutWitness::RawCheck { row: 1 },
            ],
            lanes: vec![box_dual512::Bd512LaneWitness {
                terms: vec![(0, 120), (1, 120)],
            }],
        };
        let mut pw = crate::prep_cache::PrepCacheWriter::new_with_profile(
            &code,
            crate::prep_cache::PrepTier::Tier1,
            crate::prep_cache::PrepProfile::CompactOsg,
        )
        .unwrap();
        pw.add_box_dual512(&wire).unwrap();
        let prep = pw.finish_in_memory().unwrap();

        let ctx = W35BoundsContext::from_csr_for_sector(&code, 0, Some(&prep));
        assert!(ctx.has_box_dual512(), "W35BoundsContext must auto-load DualCokerBank v2!");
        // Wrong css_side (1) MUST NOT load v2 bank!
        let ctx_bad = W35BoundsContext::from_csr_for_sector(&code, 1, Some(&prep));
        assert!(!ctx_bad.has_box_dual512());

        let mut cfg = W35BoundsConfig::default();
        cfg.enable_box_dual512 = true;
        cfg.enable_rc_cascade = true;
        cfg.enable_box_dual = false;
        cfg.enable_spd60 = false;
        cfg.enable_coker60 = false;
        cfg.enable_cg_bank = false;
        cfg.enable_hypermoat = false;
        cfg.enable_qmitm = false;
        cfg.enable_graph_tjoin = false;
        cfg.enable_cdcl_leaf = false;

        // 1. `PreS18`: MUST run `BoxDual512`, MUST NOT export `rc_forced` (`#281` Guard #4)!
        let mut st_pre = SearchState::new(&code, 4);
        st_pre.syndrome[0] = 0b011u64;
        st_pre.sw = 2;
        st_pre.free_mask[0] = 0b1111u64;
        let mut sc = W35BoundsScratch::default();
        let d_pre = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut st_pre, 0, 2, true, &cfg, None, &[], &mut sc, "w12b_pre",
        );
        assert!(matches!(d_pre, PruneDecision::Continue));
        assert_eq!(sc.stats().box_dual512_calls, 1);
        assert_eq!(sc.stats().box_dual512_tights, 1);
        assert!(sc.last_rc_forced_ones.is_empty(), "#281 Guard #4: PreS18 MUST NEVER export rc_forced!");

        // 2. `PostS18`: zero-LP handoff from `BoxDual512` (`gap_q = 0`) straight into `RC-WRREF` ->
        //    locks `x3 = 0` AND exports certified `F1` site `2` into `last_rc_forced_ones` with ZERO `BoxDual` LP!
        let mut st_post = SearchState::new(&code, 4);
        st_post.syndrome[0] = 0b011u64;
        st_post.sw = 2;
        st_post.free_mask[0] = 0b1111u64;
        let mut sc2 = W35BoundsScratch::default();
        let d_post = probe_w35_bounds_post_s18(
            &ctx, &code, &mut st_post, 0, 2, true, &cfg, &[], &mut sc2, "w12b_post",
        );
        assert!(matches!(d_post, PruneDecision::Continue));
        assert_eq!(sc2.stats().box_dual_calls, 0, "Zero online BoxDual LP calls!");
        assert_eq!(sc2.stats().box_dual512_calls, 1);
        assert_eq!(sc2.stats().rc_wrref_calls, 1);
        assert_eq!(sc2.stats().rc_wrref_locks, 1);
        assert_eq!(sc2.last_rc_forced_ones, vec![2usize]);
        assert!(sc2.last_rc_forced_pdep);

        // 3. Direct `< 1 us` `BoxDual512` prune (`wt = 1, budget = 1 => eff_b = 1 < lb = 2`):
        let mut st_pr = SearchState::new(&code, 4);
        st_pr.syndrome[0] = 0b011u64;
        st_pr.sw = 2;
        st_pr.free_mask[0] = 0b1111u64;
        let d_pr = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut st_pr, 1, 1, true, &cfg, None, &[], &mut sc2, "w12b_prune",
        );
        assert!(matches!(d_pr, PruneDecision::Prune(_)));
        assert_eq!(sc2.stats().box_dual512_prunes, 1);
    }

    #[test]
    fn test_w12c_bridge_orbit_parity_phase1_phase2_and_locks() {
        // Build `L = 3` toric code (`n = 18`, `k = 2`, `d = 3`) with 2 translation generators.
        let l = 3usize;
        let n = 2 * l * l;
        let h_edge = |x: usize, y: usize| (x % l) * l + (y % l);
        let v_edge = |x: usize, y: usize| l * l + (x % l) * l + (y % l);
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for x in 0..l {
            for y in 0..l {
                let xm = (x + l - 1) % l;
                let ym = (y + l - 1) % l;
                let mut sb = BitVec::zeros(n);
                for q in [h_edge(x, y), h_edge(xm, y), v_edge(x, y), v_edge(x, ym)] {
                    sb.set(q);
                }
                hx.push(sb);
                let mut pb = BitVec::zeros(n);
                for q in [
                    h_edge(x, y),
                    h_edge(x, (y + 1) % l),
                    v_edge(x, y),
                    v_edge((x + 1) % l, y),
                ] {
                    pb.set(q);
                }
                hz.push(pb);
            }
        }
        let mut gx = vec![0usize; n];
        let mut gy = vec![0usize; n];
        for x in 0..l {
            for y in 0..l {
                gx[h_edge(x, y)] = h_edge(x + 1, y);
                gx[v_edge(x, y)] = v_edge(x + 1, y);
                gy[h_edge(x, y)] = h_edge(x, y + 1);
                gy[v_edge(x, y)] = v_edge(x, y + 1);
            }
        }
        let prob = SectorProblem {
            label: "toric3_bridge".into(),
            sector: Sector::Z,
            n,
            checks: hx,
            stabilizers: hz,
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![gx, gy],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut ctx = W35BoundsContext::from_csr_for_sector(&code, 0, None);
        assert!(ctx.init_orbit_parity(&code, 0, cleanstrip::CLEANSTRIP_SECTOR_OFF));
        assert!(ctx.has_orbit_parity());

        let mut cfg = W35BoundsConfig::default();
        cfg.enable_orbit_parity = true;
        cfg.cleanstrip_sector = cleanstrip::CLEANSTRIP_SECTOR_OFF;
        cfg.enable_box_dual512 = false;
        cfg.enable_spd60 = false;
        cfg.enable_coker60 = false;
        cfg.enable_cg_bank = false;
        cfg.enable_hypermoat = false;
        cfg.enable_qmitm = false;
        cfg.enable_graph_tjoin = false;
        cfg.enable_cdcl_leaf = false;

        // Helper: build a valid DFS state with anchor site `0` selected (`sw = 2 > 0`, `sel & free == 0`).
        let make_anchor_state = |b_rem: usize| -> SearchState {
            let mut s = SearchState::new(&code, b_rem);
            s.selected.set(0);
            s.free_mask[0] &= !1u64;
            let mut sw = 0i32;
            for &r in code.vc(0) {
                s.syndrome[(r as usize) >> 6] |= 1u64 << ((r as usize) & 63);
                sw += 1;
            }
            s.sw = sw;
            s
        };

        // 1. Anchored node with `wt = 1, budget = 1` (`1 + 1 = 2 < d = 3`) MUST be pruned immediately
        //    in Phase 1 (`~150 ns`) and bump BOTH `hom_dep_events` and `prefix_dep_events`!
        let mut st = make_anchor_state(1);
        let mut sc = W35BoundsScratch::default();
        let dec = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut st, 1, 1, true, &cfg, None, &[], &mut sc, "w12c_p1",
        );
        assert!(matches!(dec, PruneDecision::Prune(PruneReason::Fractional)));
        assert_eq!(sc.stats().orbit_parity_calls, 1);
        assert_eq!(sc.stats().orbit_parity_prunes, 1);
        assert!(st.hom_dep_events >= 1 && st.prefix_dep_events >= 1);

        // 2. Anchored node with `wt = 1, budget = 2` (`1 + 2 = 3 == d = 3`) MUST survive (nontrivial weight-3 loop exists!).
        let mut st_ok = make_anchor_state(2);
        let dec_ok = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut st_ok, 1, 2, true, &cfg, None, &[], &mut sc, "w12c_ok",
        );
        assert!(matches!(dec_ok, PruneDecision::Continue));

        // 3. Sector mismatch guard: if `cfg.cleanstrip_sector == V` while `ctx.orbit_parity` is `OFF`,
        //    bridge MUST NOT fire `orbit_parity` (zero calls added)!
        let calls_before = sc.stats().orbit_parity_calls;
        cfg.cleanstrip_sector = cleanstrip::CLEANSTRIP_SECTOR_V;
        let mut st_mis = make_anchor_state(1);
        let _ = probe_w35_bounds_pre_s18(
            &ctx, &code, &mut st_mis, 1, 1, true, &cfg, None, &[], &mut sc, "w12c_mis",
        );
        assert_eq!(sc.stats().orbit_parity_calls, calls_before);
    }
}
