//! Composable zero-cost search protocols (`P0` faithful QEDist baseline + extension slot
//! for `@rust-impl`'s `S1..S8` / `A1..Ak` and compositions `P0+S1`, `P_best`, etc.).

pub mod a1;
pub mod a11;
pub mod a3;
pub mod a4;
pub mod a8;
mod cpu18;
pub mod p0;
pub mod s12;
pub mod s12_d4;
pub mod s14;
pub mod s18_tightker;
pub mod s1a;
pub mod s1b;
pub mod s2;
pub mod s3;
pub mod s4a_s5a;
pub mod s6;
pub mod s7;
pub mod w17_coker;
pub mod w25_lift4;
pub mod w25b_w10_lp;
pub mod w27_shortforest;
pub mod w27_tjoin;
pub mod w28_pp1_pdhg;
pub mod w28_replay;
pub mod w29_bb_fib64;
pub mod w29_lp_price;
pub mod w29_pp1_simplex;
pub mod w29_pp_moat;
pub mod w30_g6rc;
// W31-BOUNDS
pub mod w31_bounds_affcore;
pub mod w31_bounds_afftail;
pub mod w31_bounds_blossom;
pub mod w31_bounds_cdual;
pub mod w31_bounds_cleantail;
pub mod w31_bounds_d4inh;
pub mod w31_bounds_mitm68;
pub mod w31_bounds_nogood;
pub mod w31_bounds_qbfs;
pub mod w31_bounds_rc4c;
pub mod w31_bounds_stab;
pub mod w32_bounds_compsep;
pub mod w32_bounds_cutbank;
pub mod w32_bounds_eqflow;
pub mod w32_bounds_fastrc;
pub mod w32_bounds_sectors;
// === W33-BOUNDS ===
pub mod w33_bounds_bzrref;
pub mod w33_bounds_cclique;
pub mod w33_bounds_dagnogood;
pub mod w33_bounds_lexorb;
pub mod w33_bounds_mitm8;
// === W34-BOUNDS ===
pub mod w34_bounds_branch;
pub mod w34_bounds_lowk;
pub mod w34_bounds_pres18;
pub mod w34_bounds_primal;
// W31-KERNEL
pub mod w31_kernel_layout;
pub mod w31_kernel_sparse;
pub mod w31_kernel_v4;
pub mod w31_kernel_w31b;
// W32-KERNEL
pub mod w32_kernel_d2;
pub mod w32_kernel_hom;
// === W33-KERNEL ===
pub mod w33_kernel_v4_d2d4;
pub mod w33_kernel_v4_s18;
// === W35-KERNEL ===
pub mod w35_kernel_rcef;
pub mod w35_kernel_sb;
pub mod w6;

use qedist_core::lp::SectorProblem;

use crate::csr::CsrCode;
use crate::parallel::solve_problem;
use crate::simd::IsaLevel;
use crate::state::{
    BranchOption, SearchResult, SearchState, SolverConfig, Witness, WitnessTraceReport,
};
use crate::w6_flags::W6Flags;

/// Pruning reason reported by custom protocol hooks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PruneReason {
    Coset,
    Packing,
    Fractional,
    Even,
    Proposed,
    Custom,
}

/// Decision returned by a protocol hook at a search node.
#[derive(Clone, Debug)]
pub enum PruneDecision {
    Continue,
    Prune(PruneReason),
    Witness(Witness),
}

/// Zero-cost compile-time protocol extension trait.
///
/// Compile-time `const` flags let LLVM completely fold away unused hooks in `P0`.
/// `@rust-impl` adds novel protocols under `crates/qedist-engine/src/protocols/*.rs`
/// and registers them in `run_protocol_by_name` cleanly without modifying `p0.rs` or `qedist-core`!
pub trait SearchProtocol: Send + Sync + Clone + 'static {
    const USES_FORCED_SELECT: bool = false;
    const RECORD_DUAL_CERT: bool = false;
    const ENABLE_S11_W5: bool = false;
    const ENABLE_W6: bool = false;
    const HOOK_PRE_BOUND: bool = false;
    const HOOK_PRE_DUAL: bool = false;
    const HOOK_POST_BOUND: bool = false;
    const HOOK_SELECT_CHECK: bool = false;
    const HOOK_FILTER_OPTIONS: bool = false;
    const HOOK_ON_PUSH_SITE: bool = false;
    const HOOK_ON_SIBLING_ADVANCE: bool = false;

    fn name(&self) -> &'static str;

    /// Optional problem preprocessor (e.g. `S2` reduced-support stabilizers, `S6b` orbit ordering).
    /// Returns `(transformed_problem, optional_inverse_permutation)` where `inv_perm[new_q] = old_q`
    /// is used to unmap witnesses back to original coordinates.
    fn preprocess_problem(
        &self,
        problem: &SectorProblem,
        _cutoff: usize,
    ) -> (SectorProblem, Option<Vec<usize>>) {
        (problem.clone(), None)
    }

    /// Called at the start of root orbit representative `v`.
    /// Returns `Some(root_effective_w)` (`<= effective_w`) to run this root (enabling `S6a`
    /// suffix-parity cutoff reduction!), or `None` to skip this root (e.g. `S2` permanently blocked).
    #[inline(always)]
    fn on_root_start(
        &self,
        _code: &CsrCode,
        _state: &mut SearchState,
        _root_idx: usize,
        _v: usize,
        effective_w: usize,
    ) -> Option<usize> {
        Some(effective_w)
    }

    /// Called on every worker thread right after replaying a dequeued task's `(blocked, selected)`
    /// state (before `run_task_dispatched`), ensuring thread-local caches (`A4-CDCL`) and per-state
    /// flags (`defer_work_stealing`) are properly initialized for multi-threaded execution (`-t 2..32`).
    #[inline(always)]
    fn on_task_start(&self, _code: &CsrCode, _state: &mut SearchState, _root_v: usize) {}

    /// Called after `bad` / `sw == 0` / basic budget check, BEFORE P0 packing/fractional/MIS.
    /// May tighten `*budget` (e.g. `S6a` local parity, `S1a` forced-1s), block sites via
    /// `state.block_site`, or force-select sites via `state.flip_add` (if `USES_FORCED_SELECT`).
    #[inline(always)]
    fn pre_bound(
        &self,
        _code: &CsrCode,
        _state: &mut SearchState,
        _wt: &mut usize,
        _budget: &mut usize,
    ) -> PruneDecision {
        PruneDecision::Continue
    }

    /// Called right after check bucketing (`state.best_check`/`minavail`/`unsat_count` ready),
    /// BEFORE P0 packing/`even_bound_d2`/`S11b` (Wave 5 Pillar 2: `A3-3::pre_dual`!).
    #[inline(always)]
    fn pre_dual(
        &self,
        _code: &CsrCode,
        _state: &mut SearchState,
        _wt: &mut usize,
        _budget: &mut usize,
    ) -> PruneDecision {
        PruneDecision::Continue
    }

    /// Called AFTER P0 bounds pass, BEFORE check selection & branching.
    /// `state.completion_total`, `state.completion_denom`, `state.used_bitboard_d2`, and
    /// `state.load_ge1`/`state.load_ge2` are already populated for `S4a`/`S5a`!
    #[inline(always)]
    fn post_bound(
        &self,
        _code: &CsrCode,
        _state: &mut SearchState,
        _wt: &mut usize,
        _budget: &mut usize,
        _unsat_count: usize,
    ) -> PruneDecision {
        PruneDecision::Continue
    }

    /// True iff the protocol's check selector actually owns an active A8 frontier check at this
    /// `(wt, minavail)` state (`#147` seal: carries actual `root_c0_check`/`has_reg_canon_root`
    /// ownership into SB rather than guessing from `max_row`).
    #[inline(always)]
    fn owns_a8_check(
        &self,
        _code: &CsrCode,
        _state: &SearchState,
        _wt: usize,
        _minavail: usize,
    ) -> bool {
        false
    }

    /// Optionally override the chosen unsatisfied check `default_best`.
    #[inline(always)]
    fn select_check(
        &self,
        _code: &CsrCode,
        _state: &SearchState,
        _wt: usize,
        _budget: usize,
        default_best: usize,
        _minavail: usize,
    ) -> usize {
        default_best
    }

    /// Optionally filter (set `impossible = true`) or reorder candidate branch options slice.
    #[inline(always)]
    fn filter_options(
        &self,
        _code: &CsrCode,
        _state: &SearchState,
        _wt: usize,
        _budget: usize,
        _options: &mut [BranchOption],
    ) {
    }

    /// Called immediately after `state.flip_add(code, v)` before descending to child node.
    /// May eagerly block additional sites via `state.block_site(code, s)` (automatically
    /// undone on return!) or return `false` to prune this child immediately.
    #[inline(always)]
    fn on_push_site(
        &self,
        _code: &CsrCode,
        _state: &mut SearchState,
        _v: usize,
        _wt: usize,
        _budget: usize,
    ) -> bool {
        true
    }

    /// Called after exhausting or skipping sibling option `v` before advancing to the next
    /// sibling in the same frame (e.g., `A1b` orbital branching trail-blocking `U_i \ {a_i}`).
    /// Any sites blocked via `state.block_site` are automatically unblocked when the frame pops.
    #[inline(always)]
    fn on_sibling_advance(
        &self,
        _code: &CsrCode,
        _state: &mut SearchState,
        _v: usize,
        _wt: usize,
        _budget: usize,
    ) {
    }

    /// Wave 6 post-dual artillery hook (`W6-A`/`W6-B` `S12ab` + `A9a-Polish` + `RC-0` `u_alive`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn post_dual_w6(
        &self,
        _code: &CsrCode,
        _config: &SolverConfig,
        _state: &mut SearchState,
        _wt: &mut usize,
        _budget: &mut usize,
        _unsat_count: usize,
        _isa_level: IsaLevel,
        _w35_bounds: Option<(
            &crate::prep_cache::w35_bounds_bridge::W35BoundsContext,
            Option<&crate::prep_cache::w35_bounds_qmitm::QuotientSector<'_>>,
            usize,
        )>,
    ) -> PruneDecision {
        PruneDecision::Continue
    }

    /// Wave 6/11/12 pre-branch hook (`S14-LA` / `S23-D4+` / `S29` `ZeroProbe-B2` / `S30` `Tight-1R`).
    /// Widened to `&mut usize` for `wt`/`budget` (`Cond S29-8e`) so `S29` can force-select `x_q = 1` sites.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn pre_branch_w6(
        &self,
        _code: &CsrCode,
        _config: &SolverConfig,
        _state: &mut SearchState,
        _wt: &mut usize,
        _budget: &mut usize,
        _best: &mut usize,
        _minavail: usize,
        _isa_level: IsaLevel,
    ) -> PruneDecision {
        PruneDecision::Continue
    }

    /// Wave 6 clean frame exhaustion hook (`W6-F` `A4-CDCL` nogood cache insert).
    #[inline(always)]
    fn on_node_exhausted_w6(
        &self,
        _code: &CsrCode,
        _config: &SolverConfig,
        _state: &mut SearchState,
        _wt: usize,
        _budget: usize,
    ) {
    }
}

/// Faithful `P0` (`rust-qedist`) protocol: zero-sized, zero-overhead baseline matching QEDist's
/// exact search tree and pruning rules.
#[derive(Clone, Copy, Debug, Default)]
pub struct P0Protocol;

impl SearchProtocol for P0Protocol {
    #[inline(always)]
    fn name(&self) -> &'static str {
        "P0"
    }
}

/// Zero-sized compile-time marker enabling Wave 5 / 5.5 `S11` paths (`ENABLE_S11_W5 = true`)
/// while letting LLVM completely dead-code-eliminate them from `P0` and `W4`!
#[derive(Clone, Copy, Debug, Default)]
pub struct S11W5Marker;

impl SearchProtocol for S11W5Marker {
    const ENABLE_S11_W5: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        "S11_w5"
    }
}

/// Zero-cost compile-time composition of two `SearchProtocol` implementations.
#[derive(Clone, Debug)]
pub struct Compose<A, B>(pub A, pub B);

impl<A: SearchProtocol, B: SearchProtocol> SearchProtocol for Compose<A, B> {
    const USES_FORCED_SELECT: bool = A::USES_FORCED_SELECT || B::USES_FORCED_SELECT;
    const RECORD_DUAL_CERT: bool = A::RECORD_DUAL_CERT || B::RECORD_DUAL_CERT;
    const ENABLE_S11_W5: bool = A::ENABLE_S11_W5 || B::ENABLE_S11_W5;
    const ENABLE_W6: bool = A::ENABLE_W6 || B::ENABLE_W6;
    const HOOK_PRE_BOUND: bool = A::HOOK_PRE_BOUND || B::HOOK_PRE_BOUND;
    const HOOK_PRE_DUAL: bool = A::HOOK_PRE_DUAL || B::HOOK_PRE_DUAL;
    const HOOK_POST_BOUND: bool = A::HOOK_POST_BOUND || B::HOOK_POST_BOUND;
    const HOOK_SELECT_CHECK: bool = A::HOOK_SELECT_CHECK || B::HOOK_SELECT_CHECK;
    const HOOK_FILTER_OPTIONS: bool = A::HOOK_FILTER_OPTIONS || B::HOOK_FILTER_OPTIONS;
    const HOOK_ON_PUSH_SITE: bool = A::HOOK_ON_PUSH_SITE || B::HOOK_ON_PUSH_SITE;
    const HOOK_ON_SIBLING_ADVANCE: bool = A::HOOK_ON_SIBLING_ADVANCE || B::HOOK_ON_SIBLING_ADVANCE;

    fn name(&self) -> &'static str {
        "composed"
    }

    fn preprocess_problem(
        &self,
        problem: &SectorProblem,
        cutoff: usize,
    ) -> (SectorProblem, Option<Vec<usize>>) {
        let (p1, inv1) = self.0.preprocess_problem(problem, cutoff);
        let (p2, inv2) = self.1.preprocess_problem(&p1, cutoff);
        let combined = match (inv1, inv2) {
            (None, None) => None,
            (Some(i1), None) => Some(i1),
            (None, Some(i2)) => Some(i2),
            (Some(i1), Some(i2)) => Some(i2.into_iter().map(|q| i1[q]).collect()),
        };
        (p2, combined)
    }

    #[inline(always)]
    fn on_root_start(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        root_idx: usize,
        v: usize,
        effective_w: usize,
    ) -> Option<usize> {
        let w1 = self.0.on_root_start(code, state, root_idx, v, effective_w)?;
        self.1.on_root_start(code, state, root_idx, v, w1)
    }

    #[inline(always)]
    fn on_task_start(&self, code: &CsrCode, state: &mut SearchState, root_v: usize) {
        self.0.on_task_start(code, state, root_v);
        self.1.on_task_start(code, state, root_v);
    }

    #[inline(always)]
    fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        if A::HOOK_PRE_BOUND {
            match self.0.pre_bound(code, state, wt, budget) {
                PruneDecision::Continue => {}
                other => return other,
            }
        }
        if B::HOOK_PRE_BOUND {
            return self.1.pre_bound(code, state, wt, budget);
        }
        PruneDecision::Continue
    }

    #[inline(always)]
    fn pre_dual(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        if A::HOOK_PRE_DUAL {
            match self.0.pre_dual(code, state, wt, budget) {
                PruneDecision::Continue => {}
                other => return other,
            }
        }
        if B::HOOK_PRE_DUAL {
            return self.1.pre_dual(code, state, wt, budget);
        }
        PruneDecision::Continue
    }

    #[inline(always)]
    fn post_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        unsat_count: usize,
    ) -> PruneDecision {
        let wt_before = *wt;
        if A::HOOK_POST_BOUND {
            match self.0.post_bound(code, state, wt, budget, unsat_count) {
                PruneDecision::Continue => {}
                other => return other,
            }
        }
        // Soundness guard (`#1026`–`#1028`): if `self.0` forced any site or requested restart,
        // return `Continue` immediately so `'prep_loop` refreshes `state.best_check` & `u_alive`
        // before downstream `B::post_bound` (e.g., `A3-3` in `Compose(s45, a3_post)`)!
        if *wt != wt_before || state.prep_restart {
            return PruneDecision::Continue;
        }
        if B::HOOK_POST_BOUND {
            return self.1.post_bound(code, state, wt, budget, unsat_count);
        }
        PruneDecision::Continue
    }

    #[inline(always)]
    fn owns_a8_check(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        minavail: usize,
    ) -> bool {
        self.0.owns_a8_check(code, state, wt, minavail)
            || self.1.owns_a8_check(code, state, wt, minavail)
    }

    #[inline(always)]
    fn select_check(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        let mid = if A::HOOK_SELECT_CHECK {
            self.0
                .select_check(code, state, wt, budget, default_best, minavail)
        } else {
            default_best
        };
        if B::HOOK_SELECT_CHECK {
            self.1
                .select_check(code, state, wt, budget, mid, minavail)
        } else {
            mid
        }
    }

    #[inline(always)]
    fn filter_options(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        options: &mut [BranchOption],
    ) {
        if A::HOOK_FILTER_OPTIONS {
            self.0.filter_options(code, state, wt, budget, options);
        }
        if B::HOOK_FILTER_OPTIONS {
            self.1.filter_options(code, state, wt, budget, options);
        }
    }

    #[inline(always)]
    fn on_push_site(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        v: usize,
        wt: usize,
        budget: usize,
    ) -> bool {
        if A::HOOK_ON_PUSH_SITE && !self.0.on_push_site(code, state, v, wt, budget) {
            return false;
        }
        if B::HOOK_ON_PUSH_SITE && !self.1.on_push_site(code, state, v, wt, budget) {
            return false;
        }
        true
    }

    #[inline(always)]
    fn on_sibling_advance(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        v: usize,
        wt: usize,
        budget: usize,
    ) {
        if A::HOOK_ON_SIBLING_ADVANCE {
            self.0.on_sibling_advance(code, state, v, wt, budget);
        }
        if B::HOOK_ON_SIBLING_ADVANCE {
            self.1.on_sibling_advance(code, state, v, wt, budget);
        }
    }
}

/// Run any `SearchProtocol` on a `SectorProblem`, automatically applying `preprocess_problem`
/// and unmapping any discovered witness back through `inv_perm`.
pub fn solve_sector_problem<P: SearchProtocol>(
    prob: &SectorProblem,
    config: &SolverConfig,
    protocol: P,
) -> Result<SearchResult, String> {
    let (transformed, inv_perm) = protocol.preprocess_problem(prob, config.cutoff);
    let csr = CsrCode::from_sector_problem(&transformed)?;
    let mut res = solve_problem(&csr, config, protocol)?;
    if let (Some(ref mut wit), Some(ref inv)) = (&mut res.witness, &inv_perm) {
        let mut mapped: Vec<usize> = wit.support.iter().map(|&q| inv[q]).collect();
        mapped.sort_unstable();
        wit.weight = mapped.len();
        wit.support = mapped;
    }
    Ok(res)
}

/// Build a `SolverConfig` with Wave 4 `S11b` multi-pass + 2-hop even-repaired dual enabled
/// (leaving `P0` untouched with exact QEDist defaults `false/1/4/16/false/false`).
#[inline]
fn s11_config(config: &SolverConfig) -> SolverConfig {
    let mut cfg = config.clone();
    cfg.dual_sw_half_gate = true;
    cfg.even_passes = 2;
    cfg.even_repair_cap = cfg.even_repair_cap.max(8);
    cfg.even_max_attempts = 48;
    cfg.enable_s11b_2hop = true;
    cfg
}

/// Build a `SolverConfig` with Wave 5 `S11-MinC + S11-Adaptive + S11d` enabled
/// (leaving `P0` and Wave 4 untouched!).
#[inline]
fn s11_w5_config(config: &SolverConfig) -> SolverConfig {
    let mut cfg = s11_config(config);
    cfg.enable_s11_w5 = true;
    cfg
}

/// Compose two optional inverse permutations `inv_total[q] = inv1[inv2[q]]`.
fn compose_inv(inv1: Option<Vec<usize>>, inv2: Option<Vec<usize>>) -> Option<Vec<usize>> {
    match (inv1, inv2) {
        (None, None) => None,
        (Some(i1), None) => Some(i1),
        (None, Some(i2)) => Some(i2),
        (Some(i1), Some(i2)) => Some(i2.into_iter().map(|q| i1[q]).collect()),
    }
}

/// Unmap witness support through `inv_perm` if present.
fn unmap_result(mut res: SearchResult, inv_perm: &Option<Vec<usize>>) -> SearchResult {
    if let (Some(ref mut wit), Some(ref inv)) = (&mut res.witness, inv_perm) {
        let mut mapped: Vec<usize> = wit.support.iter().map(|&q| inv[q]).collect();
        mapped.sort_unstable();
        wit.weight = mapped.len();
        wit.support = mapped;
    }
    res
}

/// Map a CSS `Sector` to its parity-check matrix side (`0 = H_X` for `Sector::Z`, `1 = H_Z` for `Sector::X`, `#77`).
#[inline]
pub const fn css_side_for_sector(sector: qedist_core::Sector) -> u8 {
    match sector {
        qedist_core::Sector::Z => 0,
        qedist_core::Sector::X => 1,
    }
}

/// Build the exact preprocessed `CsrCode` that `run_sector_problem_by_name` hands to `solve_problem`,
/// ensuring `--prep-only` and `--prep-cache` compute the 100% bit-identical `CodeFingerprint::from_csr`.
pub fn prepare_work_code_by_name(
    protocol_name: &str,
    prob: &SectorProblem,
    config: &SolverConfig,
) -> Result<CsrCode, String> {
    let norm = protocol_name.trim().to_ascii_lowercase();
    if let Some(w6_flags) = W6Flags::from_protocol_token(&norm) {
        let mut cfg = s11_w5_config(config);
        cfg.css_side = css_side_for_sector(prob.sector);
        let w6_flags = if w6_flags.w30_auto {
            let facts = crate::w6_flags::W30AutoFacts::from_sector_problem(prob);
            W6Flags::w30_auto_resolve(&norm, Some(facts), cfg.cutoff).unwrap_or(w6_flags)
        } else {
            w6_flags
        };
        let is_bb_w6 = w6_flags.w29_bb_canon
            && prob.checks.iter().map(|r| r.weight()).max().unwrap_or(0) == 6;
        let w6_flags = crate::tier_controller::apply_upfront_tier_overlay_for_code(
            &w6_flags,
            cfg.tier.resolved_tier,
            is_bb_w6,
        );
        cfg.w6 = w6_flags;
        let (work_code, _proto, _inv) = build_w6_work_code(prob, &cfg)?;
        return Ok(work_code);
    }
    match norm.as_str() {
        "p_search" | "psearch" | "p_search_w3e" | "p_search_w4" | "p_search_w5" | "p_search_w5b"
        | "s2+s1a+s6+s4a+s5a+a3" | "p_search+s1b" => {
            let (p1, _) = s6::apply_s6b_preprocess(prob, config.cutoff, config.use_parity_cutoff);
            let (p2, _) = a8::apply_a8_orbit_order(&p1);
            CsrCode::from_sector_problem(&p2)
        }
        "a8" | "p0+a8" => {
            let (p1, _) = a8::apply_a8_orbit_order(prob);
            CsrCode::from_sector_problem(&p1)
        }
        "a1" | "a1a" | "p0+a1" | "p0+a1a" | "a1b" | "p0+a1b" => {
            let (p1, _) = a1::apply_a1a_orbit_order(prob);
            CsrCode::from_sector_problem(&p1)
        }
        "s6" | "s6b" | "p0+s6" | "p0+s6b" | "s2+s1a+s6" | "p0+s2+s1a+s6"
        | "s2+s1a+s6+s4a+s5a" | "p0+s2+s1a+s6+s4a+s5a" => {
            let (transformed, _) =
                s6::apply_s6b_preprocess(prob, config.cutoff, config.use_parity_cutoff);
            CsrCode::from_sector_problem(&transformed)
        }
        _ => CsrCode::from_sector_problem(prob),
    }
}

/// Split metadata for the prepared `SectorProblem`. Records the solver-coordinate `CsrCode`
/// matrix SHA-256, the deterministic catalogue identity and whether the three-way split
/// `V -> HThin -> HRem` is certified for `QDCSTR02` checkpoint binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CleanStripTaskCert {
    pub csr_sha256: [u8; 32],
    pub catalog_digest: [u8; 32],
    pub css_side: u8,
    pub has_thin_split: bool,
}

/// Check whether `problem` admits a certified vertical/horizontal split.
pub fn can_split_cleanstrip(problem: &SectorProblem) -> bool {
    let Ok(csr) = CsrCode::from_sector_problem(problem) else {
        return false;
    };
    let css_side = css_side_for_sector(problem.sector);
    crate::prep_cache::w35_bounds_cleanstrip::CleanStripCatalog::discover_and_certify(
        &csr, css_side,
    )
    .is_some()
}

/// Certify a `CleanStrip-Dual` split on the EXACT preprocessed `work_code` (same `css_side`,
/// same task coordinates, same post-A5 `work_code.generators`) that `run_sector_problem_by_name`
/// will solve.
pub fn certify_cleanstrip_for_protocol(
    protocol_name: &str,
    prob: &SectorProblem,
    config: &SolverConfig,
) -> Result<Option<CleanStripTaskCert>, String> {
    let work_code = prepare_work_code_by_name(protocol_name, prob, config)?;
    let css_side = css_side_for_sector(prob.sector);
    let csr_sha256 = crate::frontier_split::csr_matrices_sha256(&work_code);
    let Some(cat) =
        crate::prep_cache::w35_bounds_cleanstrip::CleanStripCatalog::discover_and_certify(
            &work_code, css_side,
        )
    else {
        return Ok(None);
    };
    let has_thin_split = cat.has_thin_split();
    Ok(Some(CleanStripTaskCert {
        csr_sha256,
        catalog_digest: cat.identity_sha256(),
        css_side,
        has_thin_split,
    }))
}

/// Wave 36 `[CODE-W3A-1]` (`CODE-W3-N2`): Single-campaign 2-sector `CleanStrip V/H` + `W35ORB01`
/// certification gate (ZERO code-name hardcoding!).
///
/// Certifies BOTH physical sector banks (`SecV` `sector_id=1` AND `SecH` `sector_id=2`) on the
/// exact preprocessed `work_code` and requires BOTH to pass the exact `i128` threshold
/// `2 * root_lb_num >= min_cutoff * root_lb_den` (`den > 0`). Returns
/// `Some((cert, wire_bytes, id_v, id_h))` on pass, or `None` (fail-closed) on any miss.
pub fn certify_cleanstrip_with_two_sector_orb(
    protocol_name: &str,
    prob: &SectorProblem,
    config: &SolverConfig,
    min_cutoff: usize,
) -> Result<Option<(CleanStripTaskCert, Vec<u8>, [u8; 32], [u8; 32])>, String> {
    if min_cutoff < 26 {
        return Ok(None);
    }
    let max_row_wt = prob.checks.iter().map(|r| r.weight()).max().unwrap_or(0);
    if max_row_wt == 0 || max_row_wt > 6 {
        return Ok(None);
    }
    let work_code = prepare_work_code_by_name(protocol_name, prob, config)?;
    let css_side = css_side_for_sector(prob.sector);
    let csr_sha256 = crate::frontier_split::csr_matrices_sha256(&work_code);
    let Some(cat) =
        crate::prep_cache::w35_bounds_cleanstrip::CleanStripCatalog::discover_and_certify(
            &work_code, css_side,
        )
    else {
        return Ok(None);
    };
    let params = crate::prep_cache::w35_bounds_orbit_parity::MineOrbitParams::online_fast();
    let Some((rec_v, bank_v)) =
        crate::prep_cache::w35_bounds_orbit_parity::mine_orbit_parity_for_sector(
            &work_code,
            css_side,
            1,
            Some(&cat),
            params,
        )
    else {
        return Ok(None);
    };
    let Some((rec_h, bank_h)) =
        crate::prep_cache::w35_bounds_orbit_parity::mine_orbit_parity_for_sector(
            &work_code,
            css_side,
            2,
            Some(&cat),
            params,
        )
    else {
        return Ok(None);
    };
    let eff_cutoff = if config.use_parity_cutoff && work_code.parity.even && (min_cutoff & 1) == 1 {
        min_cutoff.saturating_sub(1)
    } else {
        min_cutoff
    };
    let min_w = i128::from(eff_cutoff as u64);
    let v_ok = bank_v.root_lb_den > 0
        && 2i128 * i128::from(bank_v.root_lb_num) >= min_w * i128::from(bank_v.root_lb_den);
    let h_ok = bank_h.root_lb_den > 0
        && 2i128 * i128::from(bank_h.root_lb_num) >= min_w * i128::from(bank_h.root_lb_den);
    if !(v_ok && h_ok) {
        return Ok(None);
    }
    let bundle = crate::prep_cache::w35_bounds_orbit_parity::OrbWireBundle {
        css_side,
        n: work_code.n as u32,
        m: work_code.m as u32,
        stab_rank: work_code.stab_basis.rank() as u32,
        sectors: vec![rec_v, rec_h],
    };
    let wire_bytes = bundle.encode_padded_8()?;
    let cert = CleanStripTaskCert {
        csr_sha256,
        catalog_digest: cat.identity_sha256(),
        css_side,
        has_thin_split: cat.has_thin_split(),
    };
    Ok(Some((
        cert,
        wire_bytes,
        bank_v.identity_sha256,
        bank_h.identity_sha256,
    )))
}

fn build_w6_work_code(
    prob: &SectorProblem,
    cfg: &SolverConfig,
) -> Result<(CsrCode, w6::W6Protocol, Option<Vec<usize>>), String> {
    let w6_flags = cfg.w6;
    let (p1, inv1, s6b_rem_orbits) = s6::apply_s6b_preprocess_w20(
        prob,
        cfg.cutoff,
        cfg.use_parity_cutoff,
        w6_flags.w20_a2_s6b,
    );
        let was_anchor = p1.anchor_site > 0;
        let p1_comp_certified = if w6_flags.w29_bb_quot_coset
            && p1.anchor_site > 0
            && p1.anchor_site < p1.n
            && cfg.use_coset_pruning
            && cfg.cutoff > 0
            && !p1.stabilizers.is_empty()
        {
            // Exact O(|E_X| * cw_Z) sparse
            // column-incidence CSS orthogonality check replacing O(mx * mz * n / 64) dense loop
            // (`47s -> 0.2ms` on `code22_ok28800`, bit-exact identical to `H_X H_Z^T == 0 mod 2`).
            let mut hz_inc: Vec<Vec<usize>> = vec![Vec::new(); p1.n];
            let mut css_ok = true;
            'build_hz_inc: for (s_idx, s) in p1.stabilizers.iter().enumerate() {
                for q in s.support() {
                    if q >= p1.n {
                        css_ok = false;
                        break 'build_hz_inc;
                    }
                    hz_inc[q].push(s_idx);
                }
            }
            if css_ok {
                let mut par = vec![0u8; p1.stabilizers.len()];
                let mut touched: Vec<usize> = Vec::new();
                'css_check: for r in &p1.checks {
                    for q in r.support() {
                        if q >= p1.n {
                            css_ok = false;
                            break 'css_check;
                        }
                        for &s_idx in &hz_inc[q] {
                            if par[s_idx] == 0 {
                                touched.push(s_idx);
                            }
                            par[s_idx] ^= 1;
                        }
                    }
                    for &s_idx in &touched {
                        if par[s_idx] != 0 {
                            css_ok = false;
                            par[s_idx] = 0;
                        }
                    }
                    touched.clear();
                    if !css_ok {
                        break;
                    }
                }
            }
            if css_ok {
                let nw1 = p1.n.div_ceil(64);
                let pack_bv = |rows: &[qedist_core::algebra::BitVec]| -> Vec<Vec<u64>> {
                    rows.iter()
                        .map(|r| {
                            let mut v = vec![0u64; nw1];
                            for q in r.support() {
                                v[q >> 6] |= 1u64 << (q & 63);
                            }
                            v
                        })
                        .collect()
                };
                let hx = pack_bv(&p1.checks);
                let hz = pack_bv(&p1.stabilizers);
                crate::csr::certify_complement_no_logical_at_or_below(
                    &hx,
                    &hz,
                    p1.n,
                    p1.anchor_site,
                    cfg.cutoff,
                )
            } else {
                false
            }
        } else {
            false
        };
        let (p2, inv2) = if w6_flags.w18_r1_sbp
            && (cfg.use_coset_pruning || p1.stabilizers.is_empty())
        {
            let (pt, it) = a8::apply_a8_transverse_bfs_w29_bb9(
                &p1,
                inv1.is_some(),
                w6_flags.w19_r1_b2,
                s6b_rem_orbits,
                w6_flags.w20_a2_s6b,
                w6_flags.w22_a8_sym,
                w6_flags.w27_p1_wide,
                w6_flags.w29_bb_canon,
                w6_flags.w29_bb_full_trans_a8,
            );
            if it.is_some() {
                (pt, it)
            } else if (w6_flags.w8_cluster_order || w6_flags.w9_a8_frontier)
                && w6_flags.a9_a1b_hybrid
            {
                a8::apply_a8_orbit_order_w9(
                    &p1,
                    w6_flags.w8_cluster_order && inv1.is_none(),
                    w6_flags.w9_a8_frontier,
                )
            } else if w6_flags.a9_a1b_hybrid {
                a8::apply_a8_orbit_order_deg(&p1)
            } else {
                a8::apply_a8_orbit_order(&p1)
            }
        } else if (w6_flags.w8_cluster_order || w6_flags.w9_a8_frontier)
            && w6_flags.a9_a1b_hybrid
        {
            a8::apply_a8_orbit_order_w9(
                &p1,
                w6_flags.w8_cluster_order && inv1.is_none(),
                w6_flags.w9_a8_frontier,
            )
        } else if w6_flags.a9_a1b_hybrid {
            a8::apply_a8_orbit_order_deg(&p1)
        } else {
            a8::apply_a8_orbit_order(&p1)
        };
        // W31-BOUNDS: `W31-Cluster-S6b` (`+w31cs6b`); `#66/#69`: `+w31ctail` runs zero-permutation
        // `prune_dead_roots_backward` below without disrupting `ClusterOrder`/PP block ordering.
        let (p2, inv2) = if w6_flags.w31_cluster_s6b
            && inv1.is_none()
            && (!was_anchor || p2.anchor_site == p1.anchor_site)
        {
            let (p3, inv3) = s6::apply_s6b_cluster(&p2, cfg.cutoff, cfg.use_parity_cutoff);
            if inv3.is_some() {
                (p3, compose_inv(inv2, inv3))
            } else {
                (p2, inv2)
            }
        } else {
            (p2, inv2)
        };
        let mut csr = CsrCode::from_sector_problem_w29(&p2, w6_flags.w29_bb_canon)?;
        if w6_flags.w31_clean_tail && !was_anchor {
            w31_bounds_cleantail::prune_dead_roots_backward(&mut csr);
        }
        if was_anchor && p2.anchor_site == 0 {
            csr.is_anchor_subproblem = true;
            if csr.n > 0 {
                csr.root_reps = vec![0];
            }
        }
        if p1_comp_certified && csr.n == p1.n && csr.n > 0 {
            let ownership_ok = if p2.anchor_site == p1.anchor_site {
                let m_anch = p1.anchor_site;
                let blocks_ok = match inv2.as_ref() {
                    None => true,
                    Some(iv) => {
                        iv.len() == p1.n
                            && iv[..m_anch].iter().all(|&q| q < m_anch)
                            && iv[m_anch..].iter().all(|&q| q >= m_anch)
                    }
                };
                let gens_ok = csr.generators.iter().all(|g| {
                    g.len() == csr.n && g[m_anch..].iter().all(|&q| q >= m_anch && q < csr.n)
                });
                let roots_ok = if blocks_ok && gens_ok {
                    let mut seen = vec![false; csr.n];
                    let mut req_roots = Vec::new();
                    let mut qbuf = Vec::new();
                    for start in m_anch..csr.n {
                        if seen[start] {
                            continue;
                        }
                        seen[start] = true;
                        req_roots.push(start);
                        qbuf.clear();
                        qbuf.push(start);
                        let mut head = 0;
                        while head < qbuf.len() {
                            let u = qbuf[head];
                            head += 1;
                            for g in &csr.generators {
                                let v = g[u];
                                if !seen[v] {
                                    seen[v] = true;
                                    qbuf.push(v);
                                }
                            }
                        }
                    }
                    req_roots.iter().all(|r| csr.root_reps.contains(r))
                } else {
                    false
                };
                blocks_ok && gens_ok && roots_ok
            } else if was_anchor && p2.anchor_site == 0 {
                let root0_ok = inv2
                    .as_ref()
                    .is_some_and(|iv| iv.len() == p1.n && iv[0] >= p1.anchor_site && iv[0] < p1.n);
                let single_orbit_ok = if root0_ok && !p1.generators.is_empty() {
                    let m_anch = p1.anchor_site;
                    let gens_valid = p1.generators.iter().all(|g| {
                        g.len() == p1.n && g[m_anch..].iter().all(|&q| q >= m_anch && q < p1.n)
                    });
                    if gens_valid {
                        let mut seen = vec![false; p1.n];
                        let mut qbuf = vec![m_anch];
                        seen[m_anch] = true;
                        let mut head = 0;
                        while head < qbuf.len() {
                            let u = qbuf[head];
                            head += 1;
                            for g in &p1.generators {
                                let v = g[u];
                                if !seen[v] {
                                    seen[v] = true;
                                    qbuf.push(v);
                                }
                            }
                        }
                        qbuf.len() == p1.n - m_anch
                    } else {
                        false
                    }
                } else {
                    false
                };
                root0_ok && single_orbit_ok && csr.root_reps == [0]
            } else {
                false
            };
            if ownership_ok {
                csr.anchor_coset_certified = true;
                csr.anchor_coset_cutoff = cfg.cutoff;
            }
        }
        let inv = compose_inv(inv1, inv2);
        let (work_code, proto) = w6::W6Protocol::build(&csr, cfg);
        Ok((work_code, proto, inv))
}

/// Dispatch a protocol name string (case-insensitive) on a `SectorProblem` (supports `S6b` & `A1a`/`A8` `preprocess_problem`!).
pub fn run_sector_problem_by_name(
    protocol_name: &str,
    prob: &SectorProblem,
    config: &SolverConfig,
) -> Result<SearchResult, String> {
    let start = std::time::Instant::now();
    let norm = protocol_name.trim().to_ascii_lowercase();
    if let Some(w6_flags) = W6Flags::from_protocol_token(&norm) {
        let mut cfg = s11_w5_config(config);
        cfg.css_side = css_side_for_sector(prob.sector);
        // `w30j` `w30-auto`: zero-metadata structural routing on the ORIGINAL sector `H` (+ cutoff).
        let w6_flags = if w6_flags.w30_auto {
            let facts = crate::w6_flags::W30AutoFacts::from_sector_problem(prob);
            W6Flags::w30_auto_resolve(&norm, Some(facts), cfg.cutoff).unwrap_or(w6_flags)
        } else {
            w6_flags
        };
        // === W35-TIER ===
        // Upfront tier overlay (`Tier0` is a 100% bit-exact no-op!).
        let is_bb_w6 = w6_flags.w29_bb_canon
            && prob.checks.iter().map(|r| r.weight()).max().unwrap_or(0) == 6;
        let w6_flags = crate::tier_controller::apply_upfront_tier_overlay_for_code(
            &w6_flags,
            cfg.tier.resolved_tier,
            is_bb_w6,
        );
        cfg.w6 = w6_flags;
        // Wave 34 `W34-B1` (`--w34-primal-isd` / `+w34primal`): deterministic
        // pre-shard primal witness hunter (`0` `stats.nodes` mutation on miss -> 100% UNSAT invariance!).
        // Runs on BOTH whole-sector (`anchor_site == 0`) AND `AnchorStripe` (`anchor_site < n`) tasks!
        if w6_flags.w34_primal_isd && cfg.node_cap == u64::MAX
            && cfg.checkpoint.is_none() && prob.anchor_site < prob.n {
            cfg.time_limit_secs = (config.time_limit_secs - start.elapsed().as_secs_f64()).max(0.0);
            if let Some(res) = w34_bounds_primal::try_w34_primal_isd(prob, &cfg)? {
                return Ok(res);
            }
        }
        let (work_code, proto, inv) = build_w6_work_code(prob, &cfg)?;
        cfg.time_limit_secs = (config.time_limit_secs - start.elapsed().as_secs_f64()).max(0.0);
        let res = solve_problem(&work_code, &cfg, proto)?;
        return Ok(unmap_result(res, &inv));
    }
    let target_css_side = css_side_for_sector(prob.sector);
    let needs_css_side = config.tier.resolved_tier != crate::tier_controller::TierLevel::Tier0
        || config.w6.any_w35_bounds();
    let owned_non_w6_cfg;
    let non_w6_cfg: &SolverConfig = if !needs_css_side || config.css_side == target_css_side {
        config
    } else {
        owned_non_w6_cfg = SolverConfig {
            css_side: target_css_side,
            ..config.clone()
        };
        &owned_non_w6_cfg
    };
    match norm.as_str() {
        "p0" | "rust-qedist" | "baseline" => solve_sector_problem(prob, non_w6_cfg, P0Protocol),
        // Unified S6b + A8/A1a orbit-consistent preprocessing (Cond C1, Cond S2-3, Cond A8-2):
        "p_search" | "psearch" | "p_search_w3e" | "p_search_w4" | "p_search_w5" | "p_search_w5b"
        | "s2+s1a+s6+s4a+s5a+a3" | "p_search+s1b" => {
            let (p1, inv1) =
                s6::apply_s6b_preprocess(prob, non_w6_cfg.cutoff, non_w6_cfg.use_parity_cutoff);
            let (p2, inv2) = a8::apply_a8_orbit_order(&p1);
            let inv = compose_inv(inv1, inv2);
            let csr = CsrCode::from_sector_problem(&p2)?;
            let res = run_protocol_by_name(protocol_name, &csr, non_w6_cfg)?;
            Ok(unmap_result(res, &inv))
        }
        "a8" | "p0+a8" => {
            let (p1, inv1) = a8::apply_a8_orbit_order(prob);
            let csr = CsrCode::from_sector_problem(&p1)?;
            let res = run_protocol_by_name(protocol_name, &csr, non_w6_cfg)?;
            Ok(unmap_result(res, &inv1))
        }
        "a1" | "a1a" | "p0+a1" | "p0+a1a" | "a1b" | "p0+a1b" => {
            let (p1, inv1) = a1::apply_a1a_orbit_order(prob);
            let csr = CsrCode::from_sector_problem(&p1)?;
            let res = run_protocol_by_name(protocol_name, &csr, non_w6_cfg)?;
            Ok(unmap_result(res, &inv1))
        }
        "s6" | "s6b" | "p0+s6" | "p0+s6b" | "s2+s1a+s6" | "p0+s2+s1a+s6"
        | "s2+s1a+s6+s4a+s5a" | "p0+s2+s1a+s6+s4a+s5a" => {
            let (transformed, inv_perm) =
                s6::apply_s6b_preprocess(prob, non_w6_cfg.cutoff, non_w6_cfg.use_parity_cutoff);
            let csr = CsrCode::from_sector_problem(&transformed)?;
            let res = run_protocol_by_name(protocol_name, &csr, non_w6_cfg)?;
            Ok(unmap_result(res, &inv_perm))
        }
        _ => {
            let csr = CsrCode::from_sector_problem(prob)?;
            run_protocol_by_name(protocol_name, &csr, non_w6_cfg)
        }
    }
}

/// Wave W34+ online Knuth tree-size probe for `--tier auto`.
/// Strictly read-only (never mutates main search stats or returns an unverified witness).
pub fn probe_sector_problem_by_name(
    protocol_name: &str,
    prob: &SectorProblem,
    config: &SolverConfig,
    tier_cfg: &crate::tier_controller::TierConfig,
) -> Result<crate::tier_controller::KnuthProbeReport, String> {
    let probe_start = std::time::Instant::now();
    if crate::tier_controller::fast_tier0_bypass(prob.n, config.cutoff) {
        return Ok(crate::tier_controller::KnuthProbeReport {
            fast_bypass: true,
            ..Default::default()
        });
    }
    let norm = protocol_name.trim().to_ascii_lowercase();
    if let Some(w6_flags) = W6Flags::from_protocol_token(&norm) {
        let mut cfg = s11_w5_config(config);
        cfg.css_side = css_side_for_sector(prob.sector);
        let w6_flags = if w6_flags.w30_auto {
            let facts = crate::w6_flags::W30AutoFacts::from_sector_problem(prob);
            W6Flags::w30_auto_resolve(&norm, Some(facts), cfg.cutoff).unwrap_or(w6_flags)
        } else {
            w6_flags
        };
        cfg.w6 = w6_flags;
        cfg.threads = 1;
        cfg.checkpoint = None;
        cfg.shard_index = None;
        cfg.shard_total = None;
        cfg.tier.straggler.enabled = false;
        let (p1, inv1, s6b_rem_orbits) = s6::apply_s6b_preprocess_w20(
            prob,
            cfg.cutoff,
            cfg.use_parity_cutoff,
            w6_flags.w20_a2_s6b,
        );
        let was_anchor = p1.anchor_site > 0;
        let (p2, _inv2) = if w6_flags.w18_r1_sbp
            && (cfg.use_coset_pruning || p1.stabilizers.is_empty())
        {
            let (pt, it) = a8::apply_a8_transverse_bfs_w29_bb9(
                &p1,
                inv1.is_some(),
                w6_flags.w19_r1_b2,
                s6b_rem_orbits,
                w6_flags.w20_a2_s6b,
                w6_flags.w22_a8_sym,
                w6_flags.w27_p1_wide,
                w6_flags.w29_bb_canon,
                w6_flags.w29_bb_full_trans_a8,
            );
            if it.is_some() {
                (pt, it)
            } else if (w6_flags.w8_cluster_order || w6_flags.w9_a8_frontier)
                && w6_flags.a9_a1b_hybrid
            {
                a8::apply_a8_orbit_order_w9(
                    &p1,
                    w6_flags.w8_cluster_order && inv1.is_none(),
                    w6_flags.w9_a8_frontier,
                )
            } else if w6_flags.a9_a1b_hybrid {
                a8::apply_a8_orbit_order_deg(&p1)
            } else {
                a8::apply_a8_orbit_order(&p1)
            }
        } else if (w6_flags.w8_cluster_order || w6_flags.w9_a8_frontier)
            && w6_flags.a9_a1b_hybrid
        {
            a8::apply_a8_orbit_order_w9(
                &p1,
                w6_flags.w8_cluster_order && inv1.is_none(),
                w6_flags.w9_a8_frontier,
            )
        } else if w6_flags.a9_a1b_hybrid {
            a8::apply_a8_orbit_order_deg(&p1)
        } else {
            a8::apply_a8_orbit_order(&p1)
        };
        let mut csr = CsrCode::from_sector_problem_w29(&p2, w6_flags.w29_bb_canon)?;
        if was_anchor && p2.anchor_site == 0 {
            csr.is_anchor_subproblem = true;
            if csr.n > 0 {
                csr.root_reps = vec![0];
            }
        }
        let (work_code, proto) = w6::W6Protocol::build(&csr, &cfg);
        return p0::knuth_probe_csr(&work_code, &cfg, &proto, tier_cfg, probe_start);
    }
    let csr = CsrCode::from_sector_problem(prob)?;
    let mut cfg = config.clone();
    cfg.threads = 1;
    cfg.checkpoint = None;
    cfg.tier.straggler.enabled = false;
    p0::knuth_probe_csr(&csr, &cfg, &P0Protocol, tier_cfg, probe_start)
}

/// Validate a normalized inner protocol before preprocessing or algebraic shortcuts.
pub fn validate_protocol_name(name: &str) -> Result<(), String> {
    let name = name.trim().to_ascii_lowercase();
    if W6Flags::from_protocol_token(&name).is_some() {
        Ok(())
    } else {
        legacy_protocol_runner(&name).map(|_| ())
    }
}

/// Dispatch a protocol name string (case-insensitive) directly on a pre-built `CsrCode`.
pub fn run_protocol_by_name(
    protocol_name: &str,
    code: &CsrCode,
    config: &SolverConfig,
) -> Result<SearchResult, String> {
    let norm = protocol_name.trim().to_ascii_lowercase();
    if let Some(w6_flags) = W6Flags::from_protocol_token(&norm) {
        let mut cfg = s11_w5_config(config);
        let w6_flags = if w6_flags.w30_auto {
            let facts = crate::w6_flags::W30AutoFacts::from_csr(code);
            W6Flags::w30_auto_resolve(&norm, Some(facts), cfg.cutoff).unwrap_or(w6_flags)
        } else {
            w6_flags
        };
        cfg.w6 = w6_flags;
        let (work_code, proto) = w6::W6Protocol::build(code, &cfg);
        return solve_problem(&work_code, &cfg, proto);
    }
    legacy_protocol_runner(&norm)?(code, config)
}

type ProtocolRunner = fn(&CsrCode, &SolverConfig) -> Result<SearchResult, String>;

fn legacy_protocol_runner(name: &str) -> Result<ProtocolRunner, String> {
    Ok(match name {
        "p0" | "rust-qedist" | "baseline" => |code, config| solve_problem(code, config, P0Protocol),
        #[cfg(not(feature = "lean_release"))]
        "s11" | "p0+s11" | "s11b" | "p0+s11b" => |code, config| {
            let cfg = s11_config(config);
            solve_problem(code, &cfg, P0Protocol)
        },
        #[cfg(not(feature = "lean_release"))]
        "s11_w5" | "s11d" | "p0+s11_w5" | "p0+s11d" => |code, config| {
            let cfg = s11_w5_config(config);
            solve_problem(code, &cfg, S11W5Marker)
        },
        #[cfg(not(feature = "lean_release"))]
        "s11+s10+s9" | "p0+s11+s10+s9" | "s11b+s10+s9" | "p0+s11b+s10+s9" => |code, config| {
            let cfg = s11_config(config);
            let proto = s4a_s5a::S4aProtocol::<false, true>::new(cfg.use_coset_pruning);
            solve_problem(code, &cfg, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "s11_w5+s10+s9" | "p0+s11_w5+s10+s9" => |code, config| {
            let cfg = s11_w5_config(config);
            let proto = s4a_s5a::S4aProtocol::<false, true>::new(cfg.use_coset_pruning);
            solve_problem(code, &cfg, Compose(S11W5Marker, proto))
        },
        #[cfg(not(feature = "lean_release"))]
        "a8" | "p0+a8" => |code, config| {
            let proto = a8::A8Protocol::build(code);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "a1a" | "p0+a1a" => |code, config| {
            let proto = a1::A1aProtocol::build(code);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "a1" | "a1b" | "p0+a1" | "p0+a1b" => |code, config| {
            let proto = a1::A1bProtocol::build(code);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "s2" | "p0+s2" => |code, config| {
            let (s2_code, s2_proto) = s2::build_s2(code, config.use_coset_pruning);
            solve_problem(&s2_code, config, s2_proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "s3" | "p0+s3" => |code, config| {
            let s3_code = s3::augment_s3_tier1(code, config.use_coset_pruning);
            solve_problem(&s3_code, config, P0Protocol)
        },
        #[cfg(not(feature = "lean_release"))]
        "s1a" | "p0+s1a" => |code, config| {
            let proto = s1a::S1aProtocol::new(config.use_coset_pruning);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "s1b" | "p0+s1b" => |code, config| {
            let s1a_proto = s1a::S1aProtocol::new(config.use_coset_pruning);
            let s1b_proto = s1b::S1bProtocol::new(config.use_coset_pruning);
            solve_problem(code, config, Compose(s1a_proto, s1b_proto))
        },
        #[cfg(not(feature = "lean_release"))]
        "s6" | "s6a" | "s6b" | "p0+s6" | "p0+s6a" | "p0+s6b" => |code, config| {
            let proto =
                s6::S6aProtocol::build(code, config.use_parity_cutoff, config.use_coset_pruning);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "s7" | "s7a" | "p0+s7" | "p0+s7a" => |code, config| solve_problem(code, config, s7::S7aProtocol),
        #[cfg(not(feature = "lean_release"))]
        "s2+s1a" | "p0+s2+s1a" => |code, config| {
            let (s2_code, s2_proto) = s2::build_s2(code, config.use_coset_pruning);
            let s1a_proto = s1a::S1aProtocol::new(config.use_coset_pruning);
            solve_problem(&s2_code, config, Compose(s2_proto, s1a_proto))
        },
        #[cfg(not(feature = "lean_release"))]
        "s2+s1a+s6" | "s2+s1a+s6a" | "p0+s2+s1a+s6" | "p0+s2+s1a+s6a" => |code, config| {
            let (s2_code, s2_proto) = s2::build_s2(code, config.use_coset_pruning);
            let s1a_proto = s1a::S1aProtocol::new(config.use_coset_pruning);
            let s6_proto = s6::S6aProtocol::build(
                &s2_code,
                config.use_parity_cutoff,
                config.use_coset_pruning,
            );
            solve_problem(
                &s2_code,
                config,
                Compose(s2_proto, Compose(s6_proto, s1a_proto)),
            )
        },
        #[cfg(not(feature = "lean_release"))]
        "s4a" | "p0+s4a" => |code, config| {
            let proto = s4a_s5a::S4aProtocol::<false, false>::new(config.use_coset_pruning);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "s4a+s5a" | "p0+s4a+s5a" => |code, config| {
            let proto = s4a_s5a::S4aProtocol::<true, false>::new(config.use_coset_pruning);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "a3" | "a3-2" | "p0+a3" | "p0+a3-2" => |code, config| {
            let proto = a3::A3Protocol::<2>::build(code);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "a3-3" | "p0+a3-3" => |code, config| {
            let proto = a3::A3Protocol::<3>::build(code);
            solve_problem(code, config, proto)
        },
        #[cfg(not(feature = "lean_release"))]
        "s2+s1a+s6+s4a+s5a" | "p0+s2+s1a+s6+s4a+s5a" => |code, config| {
            let (s2_code, s2_proto) = s2::build_s2(code, config.use_coset_pruning);
            let s1a_proto = s1a::S1aProtocol::new(config.use_coset_pruning);
            let s6_proto = s6::S6aProtocol::build(
                &s2_code,
                config.use_parity_cutoff,
                config.use_coset_pruning,
            );
            let s45_proto = s4a_s5a::S4aProtocol::<true, false>::new(config.use_coset_pruning);
            solve_problem(
                &s2_code,
                config,
                Compose(s2_proto, Compose(s6_proto, Compose(s1a_proto, s45_proto))),
            )
        },
        "p_search_w5" | "p_search_w5b" => |code, config| {
            // Wave 5 / 5.5 full stack: `ENABLE_S11_W5 = true` via `S11W5Marker`,
            // Leaf-First Compose (Thm 20.2: A3-2 FIRST in pre_bound!),
            // S6b + A8-Ball + S3(strict) + S2 + S6a(tail-guard) + S1a(inc) + S11(W5.5)+S10+S9+S4a+S5a(DualCol k<=512) + A3-3(pre_dual<=5+post) + S7a!
            let cfg = s11_w5_config(config);
            let s3_code = s3::augment_s3_tier1(code, cfg.use_coset_pruning);
            let (s2_code, s2_proto) = s2::build_s2(&s3_code, cfg.use_coset_pruning);
            let a3_pre = a3::A3Protocol::<2, true>::build(&s2_code);
            let s6_proto =
                s6::S6aProtocol::build(&s2_code, cfg.use_parity_cutoff, cfg.use_coset_pruning);
            let a8_proto = a8::A8Protocol::build(&s2_code);
            let s1a_proto = s1a::S1aProtocol::new(cfg.use_coset_pruning);
            let s45_proto = s4a_s5a::S4aProtocol::<true, true>::new(cfg.use_coset_pruning);
            let a3_post = a3::A3Protocol::<3, false>::build(&s2_code);
            solve_problem(
                &s2_code,
                &cfg,
                Compose(
                    S11W5Marker,
                    Compose(
                        a3_pre,
                        Compose(
                            s2_proto,
                            Compose(
                                s6_proto,
                                Compose(
                                    a8_proto,
                                    Compose(
                                        s1a_proto,
                                        Compose(s45_proto, Compose(a3_post, s7::S7aProtocol)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        },
        #[cfg(not(feature = "lean_release"))]
        "p_search" | "psearch" | "p_search_w3e" | "p_search_w4" | "s2+s1a+s6+s4a+s5a+a3" => |code, config| {
            // Wave 3E full stack: S6b + A8 + S3(strict) + S2 + S6a + S1a + S11+S10+S9+S4a+S5a + A3-3 + S7a!
            // Clean Compose order (#62 §17.1 #5): s2 -> s6 -> a8 -> s1a -> s45 -> a3 -> s7
            let cfg = s11_config(config);
            let s3_code = s3::augment_s3_tier1(code, cfg.use_coset_pruning);
            let (s2_code, s2_proto) = s2::build_s2(&s3_code, cfg.use_coset_pruning);
            let s6_proto =
                s6::S6aProtocol::build(&s2_code, cfg.use_parity_cutoff, cfg.use_coset_pruning);
            let a8_proto = a8::A8Protocol::build(&s2_code);
            let s1a_proto = s1a::S1aProtocol::new(cfg.use_coset_pruning);
            let s45_proto = s4a_s5a::S4aProtocol::<true, true>::new(cfg.use_coset_pruning);
            let a3_proto = a3::A3Protocol::<3>::build(&s2_code);
            solve_problem(
                &s2_code,
                &cfg,
                Compose(
                    s2_proto,
                    Compose(
                        s6_proto,
                        Compose(
                            a8_proto,
                            Compose(
                                s1a_proto,
                                Compose(s45_proto, Compose(a3_proto, s7::S7aProtocol)),
                            ),
                        ),
                    ),
                ),
            )
        },
        #[cfg(not(feature = "lean_release"))]
        "p_search+s1b" => |code, config| {
            let cfg = s11_config(config);
            let s3_code = s3::augment_s3_tier1(code, cfg.use_coset_pruning);
            let (s2_code, s2_proto) = s2::build_s2(&s3_code, cfg.use_coset_pruning);
            let s6_proto =
                s6::S6aProtocol::build(&s2_code, cfg.use_parity_cutoff, cfg.use_coset_pruning);
            let a8_proto = a8::A8Protocol::build(&s2_code);
            let s1a_proto = s1a::S1aProtocol::new(cfg.use_coset_pruning);
            let s1b_proto = s1b::S1bProtocol::new(cfg.use_coset_pruning);
            let s45_proto = s4a_s5a::S4aProtocol::<true, true>::new(cfg.use_coset_pruning);
            let a3_proto = a3::A3Protocol::<3>::build(&s2_code);
            solve_problem(
                &s2_code,
                &cfg,
                Compose(
                    s2_proto,
                    Compose(
                        s6_proto,
                        Compose(
                            a8_proto,
                            Compose(
                                s1a_proto,
                                Compose(
                                    s1b_proto,
                                    Compose(s45_proto, Compose(a3_proto, s7::S7aProtocol)),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        },
        _ => return Err(format!("unknown or unavailable protocol '{name}'")),
    })
}

/// Addendum 7 (`#897`, `Theorem W20-A4.2`): Standalone `#[cold]` witness-preservation tracer.
/// Applies the exact same `S6b` + `A8` + `W6Protocol` preprocessing as `run_sector_problem_by_name`,
/// maps `witness_local` through `inv_perm^{-1}`, invokes `p0::trace_witness_problem` (`0` hot-loop
/// overhead, `0` new `p0.rs` monomorphizations!), and unmaps `canonical_support` back to local coords.
#[cold]
#[inline(never)]
pub fn trace_sector_problem_by_name(
    protocol_name: &str,
    prob: &SectorProblem,
    config: &SolverConfig,
    witness_local: &[usize],
) -> Result<WitnessTraceReport, String> {
    let map_fwd = |n: usize, wit: &[usize], inv: &Option<Vec<usize>>| -> Result<Vec<usize>, String> {
        let mut out = if let Some(ref inv_v) = inv {
            let mut fwd = vec![usize::MAX; n];
            for (new_q, &old_q) in inv_v.iter().enumerate() {
                if old_q < n {
                    fwd[old_q] = new_q;
                }
            }
            let mut mapped = Vec::with_capacity(wit.len());
            for &q in wit {
                if q >= n || fwd[q] == usize::MAX {
                    return Err(format!(
                        "witness site {q} out of range for transformed problem (n={n})"
                    ));
                }
                mapped.push(fwd[q]);
            }
            mapped
        } else {
            for &q in wit {
                if q >= n {
                    return Err(format!("witness site {q} out of range (n={n})"));
                }
            }
            wit.to_vec()
        };
        out.sort_unstable();
        Ok(out)
    };
    let unmap_report = |mut rep: WitnessTraceReport, inv: &Option<Vec<usize>>| -> WitnessTraceReport {
        if let Some(ref inv_v) = inv {
            let mut mapped: Vec<usize> = rep
                .canonical_support
                .iter()
                .filter_map(|&q| inv_v.get(q).copied())
                .collect();
            mapped.sort_unstable();
            rep.canonical_support = mapped;
        }
        rep
    };

    let norm = protocol_name.trim().to_ascii_lowercase();
    if let Some(w6_flags) = W6Flags::from_protocol_token(&norm) {
        let mut cfg = s11_w5_config(config);
        cfg.css_side = css_side_for_sector(prob.sector);
        let w6_flags = if w6_flags.w30_auto {
            let facts = crate::w6_flags::W30AutoFacts::from_sector_problem(prob);
            W6Flags::w30_auto_resolve(&norm, Some(facts), cfg.cutoff).unwrap_or(w6_flags)
        } else {
            w6_flags
        };
        cfg.w6 = w6_flags;
        // Wave 28 `W28-5c` (`#563` #5) + Wave 29 `BB-AnchorCoset.1`: strictly disable coset
        // saturation banks in `--trace-witness` mode so non-minimum witnesses are never rejected.
        cfg.w6.w28_r3b_coset = false;
        if cfg.w6.w29_bb_quot_coset {
            cfg.w6.w25_strict_coset = false;
            cfg.w6.w25b_tri_sat = false;
            cfg.w6.w20_a11_tri = false;
        }
        let w6_flags = cfg.w6;
        let (p1, inv1, s6b_rem_orbits) = s6::apply_s6b_preprocess_w20(
            prob,
            cfg.cutoff,
            cfg.use_parity_cutoff,
            w6_flags.w20_a2_s6b,
        );
        let was_anchor = p1.anchor_site > 0;
        let p1_comp_certified = if w6_flags.w29_bb_quot_coset
            && p1.anchor_site > 0
            && p1.anchor_site < p1.n
            && cfg.use_coset_pruning
            && cfg.cutoff > 0
            && !p1.stabilizers.is_empty()
        {
            // Exact O(|E_X| * cw_Z) sparse
            // column-incidence CSS orthogonality check replacing O(mx * mz * n / 64) dense loop
            // (`47s -> 0.2ms` on `code22_ok28800`, bit-exact identical to `H_X H_Z^T == 0 mod 2`).
            let mut hz_inc: Vec<Vec<usize>> = vec![Vec::new(); p1.n];
            let mut css_ok = true;
            'build_hz_inc: for (s_idx, s) in p1.stabilizers.iter().enumerate() {
                for q in s.support() {
                    if q >= p1.n {
                        css_ok = false;
                        break 'build_hz_inc;
                    }
                    hz_inc[q].push(s_idx);
                }
            }
            if css_ok {
                let mut par = vec![0u8; p1.stabilizers.len()];
                let mut touched: Vec<usize> = Vec::new();
                'css_check: for r in &p1.checks {
                    for q in r.support() {
                        if q >= p1.n {
                            css_ok = false;
                            break 'css_check;
                        }
                        for &s_idx in &hz_inc[q] {
                            if par[s_idx] == 0 {
                                touched.push(s_idx);
                            }
                            par[s_idx] ^= 1;
                        }
                    }
                    for &s_idx in &touched {
                        if par[s_idx] != 0 {
                            css_ok = false;
                            par[s_idx] = 0;
                        }
                    }
                    touched.clear();
                    if !css_ok {
                        break;
                    }
                }
            }
            if css_ok {
                let nw1 = p1.n.div_ceil(64);
                let pack_bv = |rows: &[qedist_core::algebra::BitVec]| -> Vec<Vec<u64>> {
                    rows.iter()
                        .map(|r| {
                            let mut v = vec![0u64; nw1];
                            for q in r.support() {
                                v[q >> 6] |= 1u64 << (q & 63);
                            }
                            v
                        })
                        .collect()
                };
                let hx = pack_bv(&p1.checks);
                let hz = pack_bv(&p1.stabilizers);
                crate::csr::certify_complement_no_logical_at_or_below(
                    &hx,
                    &hz,
                    p1.n,
                    p1.anchor_site,
                    cfg.cutoff,
                )
            } else {
                false
            }
        } else {
            false
        };
        let (p2, inv2) = if w6_flags.w18_r1_sbp
            && (cfg.use_coset_pruning || p1.stabilizers.is_empty())
        {
            let (pt, it) = a8::apply_a8_transverse_bfs_w29_bb9(
                &p1,
                inv1.is_some(),
                w6_flags.w19_r1_b2,
                s6b_rem_orbits,
                w6_flags.w20_a2_s6b,
                w6_flags.w22_a8_sym,
                w6_flags.w27_p1_wide,
                w6_flags.w29_bb_canon,
                w6_flags.w29_bb_full_trans_a8,
            );
            if it.is_some() {
                (pt, it)
            } else if (w6_flags.w8_cluster_order || w6_flags.w9_a8_frontier)
                && w6_flags.a9_a1b_hybrid
            {
                a8::apply_a8_orbit_order_w9(
                    &p1,
                    w6_flags.w8_cluster_order && inv1.is_none(),
                    w6_flags.w9_a8_frontier,
                )
            } else if w6_flags.a9_a1b_hybrid {
                a8::apply_a8_orbit_order_deg(&p1)
            } else {
                a8::apply_a8_orbit_order(&p1)
            }
        } else if (w6_flags.w8_cluster_order || w6_flags.w9_a8_frontier)
            && w6_flags.a9_a1b_hybrid
        {
            a8::apply_a8_orbit_order_w9(
                &p1,
                w6_flags.w8_cluster_order && inv1.is_none(),
                w6_flags.w9_a8_frontier,
            )
        } else if w6_flags.a9_a1b_hybrid {
            a8::apply_a8_orbit_order_deg(&p1)
        } else {
            a8::apply_a8_orbit_order(&p1)
        };
        // W31-BOUNDS: `W31-Cluster-S6b` (`+w31cs6b`); `#66/#69`: `+w31ctail` runs zero-permutation
        // `prune_dead_roots_backward` below without disrupting `ClusterOrder`/PP block ordering.
        let (p2, inv2) = if w6_flags.w31_cluster_s6b
            && inv1.is_none()
            && (!was_anchor || p2.anchor_site == p1.anchor_site)
        {
            let (p3, inv3) = s6::apply_s6b_cluster(&p2, cfg.cutoff, cfg.use_parity_cutoff);
            if inv3.is_some() {
                (p3, compose_inv(inv2, inv3))
            } else {
                (p2, inv2)
            }
        } else {
            (p2, inv2)
        };
        let mut csr = CsrCode::from_sector_problem_w29(&p2, w6_flags.w29_bb_canon)?;
        if w6_flags.w31_clean_tail && !was_anchor {
            w31_bounds_cleantail::prune_dead_roots_backward(&mut csr);
        }
        if was_anchor && p2.anchor_site == 0 {
            csr.is_anchor_subproblem = true;
            if csr.n > 0 {
                csr.root_reps = vec![0];
            }
        }
        if p1_comp_certified && csr.n == p1.n && csr.n > 0 {
            let ownership_ok = if p2.anchor_site == p1.anchor_site {
                let m_anch = p1.anchor_site;
                let blocks_ok = match inv2.as_ref() {
                    None => true,
                    Some(iv) => {
                        iv.len() == p1.n
                            && iv[..m_anch].iter().all(|&q| q < m_anch)
                            && iv[m_anch..].iter().all(|&q| q >= m_anch)
                    }
                };
                let gens_ok = csr.generators.iter().all(|g| {
                    g.len() == csr.n && g[m_anch..].iter().all(|&q| q >= m_anch && q < csr.n)
                });
                let roots_ok = if blocks_ok && gens_ok {
                    let mut seen = vec![false; csr.n];
                    let mut req_roots = Vec::new();
                    let mut qbuf = Vec::new();
                    for start in m_anch..csr.n {
                        if seen[start] {
                            continue;
                        }
                        seen[start] = true;
                        req_roots.push(start);
                        qbuf.clear();
                        qbuf.push(start);
                        let mut head = 0;
                        while head < qbuf.len() {
                            let u = qbuf[head];
                            head += 1;
                            for g in &csr.generators {
                                let v = g[u];
                                if !seen[v] {
                                    seen[v] = true;
                                    qbuf.push(v);
                                }
                            }
                        }
                    }
                    req_roots.iter().all(|r| csr.root_reps.contains(r))
                } else {
                    false
                };
                blocks_ok && gens_ok && roots_ok
            } else if was_anchor && p2.anchor_site == 0 {
                let root0_ok = inv2
                    .as_ref()
                    .is_some_and(|iv| iv.len() == p1.n && iv[0] >= p1.anchor_site && iv[0] < p1.n);
                let single_orbit_ok = if root0_ok && !p1.generators.is_empty() {
                    let m_anch = p1.anchor_site;
                    let gens_valid = p1.generators.iter().all(|g| {
                        g.len() == p1.n && g[m_anch..].iter().all(|&q| q >= m_anch && q < p1.n)
                    });
                    if gens_valid {
                        let mut seen = vec![false; p1.n];
                        let mut qbuf = vec![m_anch];
                        seen[m_anch] = true;
                        let mut head = 0;
                        while head < qbuf.len() {
                            let u = qbuf[head];
                            head += 1;
                            for g in &p1.generators {
                                let v = g[u];
                                if !seen[v] {
                                    seen[v] = true;
                                    qbuf.push(v);
                                }
                            }
                        }
                        qbuf.len() == p1.n - m_anch
                    } else {
                        false
                    }
                } else {
                    false
                };
                root0_ok && single_orbit_ok && csr.root_reps == [0]
            } else {
                false
            };
            if ownership_ok {
                csr.anchor_coset_certified = true;
                csr.anchor_coset_cutoff = cfg.cutoff;
            }
        }
        let inv = compose_inv(inv1, inv2);
        let (work_code, proto) = w6::W6Protocol::build(&csr, &cfg);
        let mut mapped_wit = map_fwd(work_code.n, witness_local, &inv)?;
        // `#939` Note #8 + `#967` Fix: joint outer fixpoint of `G`-orbit `s2_rank`-lex-min BFS
        // (`work_code.generators` + `work_code.root_reps`) and pre-`S2` stabilizer lex-descent
        // (`csr.gr`) so `mapped_wit` enters `trace_witness_problem` SIMULTANEOUSLY `G`-orbit-
        // canonical (no post-shift!) AND `S2`-half-weight-tie-canonical (`|w ∩ g| == |g|/2 => min_q ∈ w`)!
        if !mapped_wit.is_empty() {
            let anch_u32 = work_code.anchor_site as u32;
            let root_set: std::collections::HashSet<usize> =
                work_code.root_reps.iter().copied().collect();
            let has_valid_root = |sup: &[usize]| -> bool {
                sup.iter()
                    .copied()
                    .filter(|&q| q >= work_code.anchor_site)
                    .min()
                    .map(|m| root_set.contains(&m))
                    .unwrap_or(false)
            };
            let rank_key = |sup: &[usize]| -> Vec<u32> {
                let mut k: Vec<u32> = sup
                    .iter()
                    .map(|&q| (q as u32).wrapping_sub(anch_u32))
                    .collect();
                k.sort_unstable();
                k
            };

            let run_orbit_canon = |wit: &mut Vec<usize>| -> bool {
                if work_code.generators.is_empty() {
                    return false;
                }
                let mut cur_sorted = wit.clone();
                cur_sorted.sort_unstable();
                cur_sorted.dedup();
                let mut best_valid: Option<Vec<usize>> = if has_valid_root(&cur_sorted) {
                    Some(cur_sorted.clone())
                } else {
                    None
                };
                let mut best_key: Option<Vec<u32>> = best_valid.as_ref().map(|v| rank_key(v));
                let mut seen: std::collections::HashSet<Vec<usize>> =
                    std::collections::HashSet::new();
                let mut queue: std::collections::VecDeque<Vec<usize>> =
                    std::collections::VecDeque::new();
                seen.insert(cur_sorted.clone());
                queue.push_back(cur_sorted);
                while let Some(cur) = queue.pop_front() {
                    if seen.len() > 4096 {
                        break;
                    }
                    for g in &work_code.generators {
                        if g.len() != work_code.n {
                            continue;
                        }
                        let mut nxt: Vec<usize> = cur.iter().map(|&q| g[q]).collect();
                        nxt.sort_unstable();
                        if has_valid_root(&nxt) {
                            let nk = rank_key(&nxt);
                            let replace = match &best_key {
                                None => true,
                                Some(pk) => nk < *pk,
                            };
                            if replace {
                                best_key = Some(nk);
                                best_valid = Some(nxt.clone());
                            }
                        }
                        if seen.insert(nxt.clone()) {
                            queue.push_back(nxt);
                        }
                    }
                }
                if let Some(best) = best_valid {
                    if best != *wit {
                        *wit = best;
                        return true;
                    }
                }
                false
            };

            let run_s2_descent = |wit: &mut Vec<usize>| -> bool {
                if !cfg.use_coset_pruning || csr.g == 0 {
                    return false;
                }
                let mut in_w = vec![false; csr.n];
                for &q in wit.iter() {
                    if q < csr.n {
                        in_w[q] = true;
                    }
                }
                let mut any_changed = false;
                for _round in 0..256 {
                    let mut improved = false;
                    for g_idx in 0..csr.g {
                        let g = csr.gr(g_idx);
                        if g.is_empty() {
                            continue;
                        }
                        let mut ov = 0usize;
                        let mut min_q = usize::MAX;
                        let mut min_rank = u32::MAX;
                        for &q_u32 in g {
                            let q = q_u32 as usize;
                            if q < csr.n {
                                let rk = q_u32.wrapping_sub(anch_u32);
                                if rk < min_rank {
                                    min_rank = rk;
                                    min_q = q;
                                }
                                if in_w[q] {
                                    ov += 1;
                                }
                            }
                        }
                        let strict_drop = 2 * ov > g.len();
                        let tie_drop = 2 * ov == g.len() && min_q < csr.n && !in_w[min_q];
                        if strict_drop || tie_drop {
                            for &q_u32 in g {
                                let q = q_u32 as usize;
                                if q < csr.n {
                                    in_w[q] = !in_w[q];
                                }
                            }
                            improved = true;
                            any_changed = true;
                            break;
                        }
                    }
                    if !improved {
                        break;
                    }
                }
                if any_changed {
                    wit.clear();
                    for (q, &on) in in_w.iter().enumerate() {
                        if on {
                            wit.push(q);
                        }
                    }
                }
                any_changed
            };

            // Normalize onto `G`-orbit first, then alternate `S2` descent & `G`-orbit lex-min to fixpoint.
            run_orbit_canon(&mut mapped_wit);
            for _outer in 0..16 {
                let c1 = run_s2_descent(&mut mapped_wit);
                let c2 = run_orbit_canon(&mut mapped_wit);
                if !c1 && !c2 {
                    break;
                }
            }
        }
        let rep = p0::trace_witness_problem(&work_code, &cfg, &proto, &mapped_wit)?;
        return Ok(unmap_report(rep, &inv));
    }

    match norm.as_str() {
        "p0" | "rust-qedist" | "baseline" => {
            let csr = CsrCode::from_sector_problem(prob)?;
            let mapped_wit = map_fwd(csr.n, witness_local, &None)?;
            p0::trace_witness_problem(&csr, config, &P0Protocol, &mapped_wit)
        }
        _ => Err(format!(
            "--trace-witness supports P0 and Wave 6..20 protocols (got '{protocol_name}')"
        )),
    }
}
