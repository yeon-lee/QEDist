//! `qedist-cli`: Pure-Rust exact CSS qLDPC minimum-distance verifier.
//!
//! Supports:
//!   qedist-cli certify <code> --cutoff <W> [--sector z|x|both|auto] [--profile css|lp]
//!              [--protocol P0|P0+A2|P0+A5+A6|P_alg|P_best|...] [--threads N] [--timeout SEC]
//!              [--symmetry auto|auto-discover|none|<file>] [--no-symmetry] [--exact] [--json]
//!   qedist-cli inspect <code> [--profile css|lp] [--discover-symmetry] [--json]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

mod basis_canon;
mod disjoint_dual;

use serde::Serialize;

use disjoint_dual::{
    discover_disjoint_dual_lower_bound, opposite_sector, DisjointDualCertOutput,
    DisjointDualLowerBoundCert,
};
#[cfg(test)]
use disjoint_dual::verify_disjoint_dual_lower_bound_cert;

use qedist_core::algebra::BitVec;
use qedist_core::automorphism::{
    adaptive_auto_config, discover_symmetries, filter_lp_block_generators,
};
use qedist_core::code::{CSSCode, Sector};
use qedist_core::decompose::{decompose_sector_w29_bbc_cfg, detect_hgp, SectorDecomposition};
use qedist_core::formats::load_css_from_mtx;
use qedist_core::lp::{lp_sector_problems, SectorProblem};
use qedist_core::symmetry::{parse_symmetry_text, validate_generators};
use qedist_engine::protocols::trace_sector_problem_by_name;
use qedist_engine::{
    detect_isa_level, probe_sector_problem_by_name, run_sector_problem_by_name,
    try_solve_bz_until, Checkpoint, CheckpointHandle, CodeFingerprint, FractionalMode,
    IsaLevel, PrepCacheManifest, SearchResult, SearchStatus, SolverConfig, SolverStats,
    StragglerConfig, TierConfig, TierDecision, TierLevel, TierMode, W6Flags, DEFAULT_BZ_MAX_EVALS,
};

#[derive(Clone, Debug)]
enum Command {
    Version,
    Certify(CertifyArgs),
    Inspect(InspectArgs),
}


#[derive(Clone, Debug)]
struct InspectArgs {
    code_path: PathBuf,
    profile: String,
    discover_symmetry: bool,
}

#[derive(Clone, Debug)]
struct CertifyArgs {
    code_path: Option<PathBuf>,
    hx_mtx: Option<PathBuf>,
    hz_mtx: Option<PathBuf>,
    mtx_period: usize,
    sector: String,
    cutoff: Option<usize>,
    exact_search: bool,
    protocol: String,
    threads: usize,
    symmetry: String,
    profile: String,
    timeout_secs: f64,
    node_cap: u64,
    use_coset_pruning: bool,
    use_parity_cutoff: bool,
    proposed_additions: bool,
    fractional_mode: FractionalMode,
    repair_depth: usize,
    even_repair_cap: usize,
    force_isa: Option<IsaLevel>,
    json_output: bool,
    profile_stats: bool,
    shard_index: Option<usize>,
    shard_total: Option<usize>,
    heartbeat_secs: u64,
    trace_witness: Option<String>,
    checkpoint_path: Option<PathBuf>,
    resume_require_existing: bool,
    // === W35-TIER ===
    tier_mode: TierMode,
    probe_secs: f64,
    prep_cache_path: Option<PathBuf>,
    prep_only: bool,
    prep_ram_gib: u64,
    prep_ram_mib: u64,
    straggler_override: Option<bool>,
    straggler_nodes: Option<u64>,
    straggler_min_budget: Option<usize>,
    // === W35-ACCEL1 ===
    frontier_ckpt_secs: u64,
    frontier_ckpt_out: Option<PathBuf>,
    resume_frontier_path: Option<PathBuf>,
    // === W9-CLEANSTRIP ===
    w35_cleanstrip_cli: bool,
    cleanstrip_sector_override: Option<qedist_engine::state::CleanStripSector>,
    // === W12B-BD512 ===
    dump_s18_survivors: Option<PathBuf>,
    dump_s18_max: usize,
    mine_box_dual512: Option<PathBuf>,
    // === W12C-ORBIT ===
    mine_orbit_parity: bool,
}

impl Default for CertifyArgs {
    fn default() -> Self {
        Self {
            code_path: None,
            hx_mtx: None,
            hz_mtx: None,
            mtx_period: 1,
            sector: "auto".into(),
            cutoff: None,
            exact_search: false,
            protocol: "P0".into(),
            threads: 1,
            symmetry: "auto".into(),
            profile: "css".into(),
            timeout_secs: 3600.0,
            node_cap: u64::MAX,
            use_coset_pruning: true,
            use_parity_cutoff: true,
            proposed_additions: true,
            fractional_mode: FractionalMode::Denom(2),
            repair_depth: 8,
            even_repair_cap: 4,
            force_isa: None,
            json_output: false,
            profile_stats: false,
            shard_index: None,
            shard_total: None,
            heartbeat_secs: 300,
            trace_witness: None,
            checkpoint_path: None,
            resume_require_existing: false,
            tier_mode: TierMode::Off,
            probe_secs: 15.0,
            prep_cache_path: None,
            prep_only: false,
            prep_ram_gib: 64,
            prep_ram_mib: 64 * 1024,
            straggler_override: None,
            straggler_nodes: None,
            straggler_min_budget: None,
            frontier_ckpt_secs: 0,
            frontier_ckpt_out: None,
            resume_frontier_path: None,
            w35_cleanstrip_cli: false,
            cleanstrip_sector_override: None,
            dump_s18_survivors: None,
            dump_s18_max: qedist_engine::tier_controller::DEFAULT_DUMP_S18_MAX,
            mine_box_dual512: None,
            mine_orbit_parity: false,
        }
    }
}

/// Decomposed protocol specification separating core-layer algebraic accelerators
/// (`A2` auto-symmetry, `A5` zero-metadata decomposition, `A6` quantum Brouwer-Zimmermann)
/// from the inner search protocol dispatched via `protocols/mod.rs`.
#[derive(Clone, Debug)]
struct ProtocolPlan {
    inner: String,
    enable_a2: bool,
    enable_a5: bool,
    enable_a6: bool,
}

fn parse_protocol_plan(raw: &str, sym_arg: &str, use_symmetry: bool) -> ProtocolPlan {
    let norm = raw.trim().to_ascii_lowercase();
    let expanded = match norm.as_str() {
        "p_alg" => "p_search+a5+a6".to_string(),
        "p_best" => "p_search+a2+a5+a6".to_string(),
        "p_alg_w3e" => "p_search_w3e+a5+a6".to_string(),
        "p_best_w3e" => "p_search_w3e+a2+a5+a6".to_string(),
        "p_alg_w4" => "p_search_w4+a5+a6".to_string(),
        "p_best_w4" => "p_search_w4+a2+a5+a6".to_string(),
        "p_alg_w5" => "p_search_w5+a5+a6".to_string(),
        "p_best_w5" => "p_search_w5+a2+a5+a6".to_string(),
        "p_alg_w5b" => "p_search_w5b+a5+a6".to_string(),
        "p_best_w5b" => "p_search_w5b+a2+a5+a6".to_string(),
        "p_alg_w6" => "w6-fg+a5+a6".to_string(),
        "p_best_w6" => "p_best_w6+a2+a5+a6".to_string(),
        "p_alg_w7" => "w7-b+a5+a6".to_string(),
        "p_best_w7" => "p_best_w7+a2+a5+a6".to_string(),
        "p_alg_w8" => "w8-a+a5+a6".to_string(),
        "p_best_w8" => "p_best_w8+a2+a5+a6".to_string(),
        "p_alg_w9" => "w9-alg+a5+a6".to_string(),
        "p_best_w9" => "p_best_w9+a2+a5+a6".to_string(),
        "p_best_w10" => "p_best_w10+a2+a5+a6".to_string(),
        "p_best_w11" => "p_best_w11+a2+a5+a6".to_string(),
        "p_best_w12" => "p_best_w12+a2+a5+a6".to_string(),
        "p_best_w13" => "p_best_w13+a2+a5+a6".to_string(),
        "p_best_w14" => "p_best_w14+a2+a5+a6".to_string(),
        "p_best_w15" => "p_best_w15+a2+a5+a6".to_string(),
        "p_best_w16" => "p_best_w16+a2+a5+a6".to_string(),
        "p_best_w17" => "p_best_w17+a2+a5+a6".to_string(),
        "p_best_w171" | "p_best_w17_1" => "p_best_w171+a2+a5+a6".to_string(),
        "p_best_w18" => "p_best_w18+a2+a5+a6".to_string(),
        "p_best_w181" | "p_best_w18_1" => "p_best_w181+a2+a5+a6".to_string(),
        "p_best_w182" | "p_best_w18_2" => "p_best_w182+a2+a5+a6".to_string(),
        "p_best_w19" => "p_best_w19+a2+a5+a6".to_string(),
        "p_best_w20" => "p_best_w20+a2+a5+a6".to_string(),
        "p_best_w21" => "p_best_w21+a2+a5+a6".to_string(),
        "p_best_w22" | "p-best-w22" => "p_best_w22+a2+a5+a6".to_string(),
        "p_best_w23" | "p-best-w23" => "p_best_w23+a2+a5+a6".to_string(),
        "p_best_w25" | "p-best-w25" => "p_best_w25+a2+a5+a6".to_string(),
        s if {
            let head = s.split('+').next().unwrap_or("").trim();
            let has_explicit_outer = s.split('+').skip(1).any(|p| {
                matches!(
                    p.trim(),
                    "a2" | "a2a" | "a2b" | "a5" | "a5a" | "a5b" | "a6" | "bz"
                )
            });
            !has_explicit_outer
                && (head.starts_with("w6-")
                    || head.starts_with("w6_")
                    || head.starts_with("w7-")
                    || head.starts_with("w7_")
                    || head.starts_with("w8-")
                    || head.starts_with("w8_")
                    || head.starts_with("w9-")
                    || head.starts_with("w9_")
                    || head.starts_with("w10-")
                    || head.starts_with("w10_")
                    || head.starts_with("w11-")
                    || head.starts_with("w11_")
                    || head.starts_with("w12-")
                    || head.starts_with("w12_")
                    || head.starts_with("w13-")
                    || head.starts_with("w13_")
                    || head.starts_with("w14-")
                    || head.starts_with("w14_")
                    || head.starts_with("w15-")
                    || head.starts_with("w15_")
                    || head.starts_with("w16-")
                    || head.starts_with("w16_")
                    || head.starts_with("w17-")
                    || head.starts_with("w17_")
                    || head.starts_with("w171-")
                    || head.starts_with("w171_")
                    || head.starts_with("w18-")
                    || head.starts_with("w18_")
                    || head.starts_with("w181-")
                    || head.starts_with("w181_")
                    || head.starts_with("w182-")
                    || head.starts_with("w182_")
                    || head.starts_with("w19-")
                    || head.starts_with("w19_")
                    || head.starts_with("w191-")
                    || head.starts_with("w191_")
                    || head.starts_with("w20-")
                    || head.starts_with("w20_")
                    || head.starts_with("w21-")
                    || head.starts_with("w21_")
                    || head.starts_with("w22-")
                    || head.starts_with("w22_")
                    || head.starts_with("w22b-")
                    || head.starts_with("w22b_")
                    || head.starts_with("w23-")
                    || head.starts_with("w23_")
                    || head.starts_with("w24")
                    || head.starts_with("w24_")
                    || head.starts_with("w25")
                    || head.starts_with("w25_")
                    || head.starts_with("w26")
                    || head.starts_with("w27")
                    || head.starts_with("w28")
                    || head.starts_with("w29")
                    || head.starts_with("w30")
                    || head.starts_with("p_best_w")
                    || head.starts_with("p-best-w"))
        } =>
        {
            format!("{s}+a2+a5+a6")
        }
        _ => norm,
    };

    let mut enable_a2 = matches!(
        sym_arg.trim().to_ascii_lowercase().as_str(),
        "auto-discover" | "discover" | "a2"
    );
    let mut enable_a5 = false;
    let mut enable_a6 = false;
    let mut inner_parts: Vec<&str> = Vec::new();

    for tok in expanded.split('+').map(str::trim).filter(|t| !t.is_empty()) {
        match tok {
            "a2" | "a2a" | "a2b" => enable_a2 = true,
            "a5" | "a5a" | "a5b" => enable_a5 = true,
            "a6" | "bz" => enable_a6 = true,
            other => inner_parts.push(other),
        }
    }

    // Strict soundness contract: `--no-symmetry` MUST completely bypass `A2`!
    if !use_symmetry {
        enable_a2 = false;
    }

    let inner = if inner_parts.is_empty() {
        "p0".to_string()
    } else {
        inner_parts.join("+")
    };

    ProtocolPlan {
        inner,
        enable_a2,
        enable_a5,
        enable_a6,
    }
}

#[derive(Serialize)]
struct SectorExchangeOutput {
    mode: String,
    solved_sector: String,
    inferred_sector: String,
    direction: String,
    digest_sha256: String,
    verified: bool,
}

#[derive(Clone, Debug)]
struct ExchangePlanBinding {
    solved_sector: Sector,
    inferred_sector: Sector,
    direction: qedist_core::ExchangeDirection,
    cert: qedist_core::SectorExchangeCert,
}

#[derive(Serialize)]
struct CertifyOutput {
    solver_version: &'static str,
    matrix_sha256: String,
    code: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    code_path: Option<String>,
    n: usize,
    k: usize,
    cutoff: usize,
    effective_cutoff: usize,
    sector: String,
    distance_scope: &'static str,
    coverage_scope: &'static str,
    sectors_planned: Vec<String>,
    sectors_searched: Vec<String>,
    sectors_completed: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    sectors_inherited: Vec<String>,
    result_method: &'static str,
    last_excluded_cutoff: Option<usize>,
    distance_lower_bound: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<&'static str>,
    symmetry: bool,
    profile: String,
    protocol: String,
    cores: usize,
    wall_s: f64,
    cpu_user_s: Option<f64>,
    cpu_sys_s: Option<f64>,
    cpu_utilization_pct: Option<f64>,
    cpu_model: String,
    nodes: u64,
    prunes: u64,
    coset_prunes: u64,
    packing_prunes: u64,
    fractional_prunes: u64,
    even_prunes: u64,
    proposed_prunes: u64,
    custom_prunes: u64,
    status: String,
    exact_distance: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    witness_weight: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    distance_upper_bound: Option<usize>,
    witness: Option<Vec<usize>>,
    witness_sector: Option<String>,
    witness_verified: bool,
    kernel_even: bool,
    isa_level: String,
    completed_frontier_tasks: u64,
    total_frontier_tasks: u64,
    progress_pct: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    shard_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    shard_total: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    shard_chain: Vec<(usize, usize)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile_stats: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tier_decision: Option<TierDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    w35_bounds: Option<qedist_engine::state::W35BridgeStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frontier_ckpt_out: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frontier_ckpt_tasks: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cleanstrip_sector: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sector_exchange_cert: Option<SectorExchangeOutput>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    disjoint_dual_lb_certs: Vec<DisjointDualCertOutput>,
}

fn print_usage() {
    eprintln!(
        "Usage:\n  \
         qedist-cli certify <code.json> [--exact | --cutoff <W>] [OPTIONS]\n  \
         qedist-cli certify --hx <hx.mtx> --hz <hz.mtx> [--exact | --cutoff <W>] [OPTIONS]\n  \
         qedist-cli inspect <code.json> [--profile css|lp] [--discover-symmetry]\n\n\
         Use both or auto for a whole-code search. A verified X/Z exchange can cover both sectors.\n\
         A shard or interrupted run may return only a bound.\n\n\
         Options:\n  \
           --version, -V               Print the Rust CLI version\n  \
           --period <P>                Cyclic block length for sparse matrix inputs (default: 1)\n  \
           --cutoff <W>                Search for a nontrivial logical of weight at most W\n  \
           --exact                     Increase the cutoff until the selected distance is certified or the search stops\n  \
           --sector <z|x|both|auto>    Distance of one sector, or the whole code with both/auto (default: auto)\n  \
           --profile <css|lp>          Search profile (default: css)\n  \
           --protocol <NAME>           Default P0. Options include w30-auto, P_alg, P_best and +A2/+A5/+A6\n  \
           --threads <N>               Worker threads (default: 1)\n  \
           --symmetry <auto|auto-discover|none|FILE> Symmetry mode or .symmetry file (default: auto)\n  \
           --no-symmetry               Disable symmetry reduction\n  \
           --timeout <SEC>             Wall-clock time limit in seconds (alias: --time-limit)\n  \
           --node-cap <N>              Max DFS nodes per subproblem\n  \
           --no-coset-pruning          Disable stabilizer coset-overlap pruning\n  \
           --no-parity                 Disable even-kernel parity cutoff reduction\n  \
           --no-proposed-additions     Skip the bound that tests a proposed qubit before branching\n  \
           --fractional <off|uniform|2|4> Fractional odd-check packing mode (default: 2)\n  \
           --repair-depth <D>          Tie-breaking repair check depth (default: 8)\n  \
           --even-repairs <C>          Even-check repair cap (default: 4)\n  \
           --force-isa <ISA>           Force ISA tier (auto|scalar|popcnt|bmi2|avx2|avx512)\n  \
           --shard <i/M>               Deterministic round-robin frontier shard i of M (0 <= i < M)\n  \
           --checkpoint <FILE>         Save completed work for a fixed cutoff\n  \
           --resume <FILE>             Resume from that checkpoint at the same cutoff\n  \
           --frontier-ckpt-out <FILE>  Save the pending search tasks once, then exit\n  \
           --frontier-ckpt-secs <N>    Request a snapshot after N seconds with --frontier-ckpt-out\n  \
           --resume-frontier <FILE>    Continue a saved frontier (use a different path for the next snapshot)\n  \
           --heartbeat <SEC>           Print progress to stderr every SEC seconds (default: 300, 0 disables)\n  \
           --trace-witness <SPEC>      Trace the search decisions for a supplied witness (indices or @file)\n  \
           --tier <off|auto|0|1|2>     Choose a pruning tier, or estimate one from search cost (default: off)\n  \
           --probe-secs <SEC>          Time limit for estimating search cost with --tier auto (default: 15 s)\n  \
           --prep-cache <PATH>         Path to a shared cache of precomputed bounds\n  \
           --prep-only                 Save precomputed data to --prep-cache and exit\n  \
           --straggler-escalate        Apply stronger pruning to long-running subtrees\n  \
           --straggler-nodes <N>       Nodes per task before stronger pruning is tried (default: 250000)\n  \
           --w35-cleanstrip            Split eligible toroidal search tasks using logical strip supports\n  \
           --cleanstrip-sector <MODE>  Search all strip sectors (auto), one (v|h|hthin|hrem), or disable (off)\n  \
           --w35-spd60                 Use weighted checks to bound the additional support needed\n  \
           --w35-box-dual              Use signed check weights to bound the remaining search\n  \
           --w35-coker60               Use parity constraints on the residual syndrome to rule out branches\n  \
           --w35-rc-cascade            Use reduced costs to restrict qubit choices and guide branching\n  \
           --w35-sib-fwd               Reuse bounds to skip infeasible sibling branches\n  \
           --w35-bd512                 Evaluate a batch of precomputed dual bounds\n  \
           --dump-s18-survivors <PATH> Save a sample of surviving search nodes for --mine-box-dual512\n  \
           --dump-s18-max <N>          Maximum number of sampled nodes to save (default: 8192)\n  \
           --mine-box-dual512 <PATH>   Build cached dual bounds from sampled nodes (requires --prep-only and --prep-cache)\n  \
           --w35-orbit-parity          Use parity across symmetry orbits to bound the remaining weight\n  \
           --mine-orbit-parity         Build cached orbit-parity bounds (requires --prep-only and --prep-cache)\n  \
           --json                      Emit machine-readable JSON output"
    );
}

fn validate_profile(profile: &str) -> Result<(), String> {
    match profile.trim().to_ascii_lowercase().as_str() {
        "css" | "weighted8192" | "lp" | "lpblocks8192" => Ok(()),
        _ => Err(format!("unknown profile '{profile}', expected 'css' or 'lp'")),
    }
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    if args.len() == 1 && matches!(args[0].as_str(), "--version" | "-V") {
        return Ok(Command::Version);
    }
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        std::process::exit(0);
    }

    let mut idx = 0;
    if args[0] == "inspect" {
        idx = 1;
        let mut code_path = None;
        let mut profile = "css".to_string();
        let mut discover_symmetry = false;
        while idx < args.len() {
            match args[idx].as_str() {
                "--profile" => {
                    idx += 1;
                    profile = args.get(idx).ok_or("--profile requires a value")?.clone();
                }
                "--discover-symmetry" | "--a2" => discover_symmetry = true,
                "--json" => {}
                s if !s.starts_with('-') && code_path.is_none() => {
                    code_path = Some(PathBuf::from(s));
                }
                other => return Err(format!("unknown inspect argument: {other}")),
            }
            idx += 1;
        }
        validate_profile(&profile)?;
        return Ok(Command::Inspect(InspectArgs {
            code_path: code_path.ok_or("inspect requires a code file path")?,
            profile,
            discover_symmetry,
        }));
    }


    if args[0] == "certify" {
        idx = 1;
    }

    let mut cfg = CertifyArgs::default();
    // W31-BOUNDS: order-independent CLI toggle modifiers appended to `cfg.protocol`.
    let mut w31_bounds_mods: Vec<&'static str> = Vec::new();
    // === W31-KERNEL ===
    let mut w31_v4_simd = false;
    let mut w31_sparse_rw = false;
    let mut w31_soa_align = false;
    let mut w31_s18_512v4 = false;
    let mut w31_s18_panel = false;
    let mut w31_s18_step25 = false;
    let mut w31_v4_d2d4 = false;
    let mut w31_coker_v4 = false;
    // === W32-KERNEL ===
    let mut w32_asym_hom = false;
    let mut w32_hcut_wide = false;
    let mut w32_wide_d2 = false;
    let mut w32_cut_branch = false;
    // === W33-KERNEL ===
    let mut w33_v4_d2d4 = false;
    let mut w33_v4_s18full = false;
    let mut w33_v3_fast = false;
    while idx < args.len() {
        let arg = args[idx].as_str();
        match arg {
            "--cutoff" | "-W" => {
                idx += 1;
                let v = args.get(idx).ok_or("--cutoff requires an integer")?;
                cfg.cutoff = Some(v.parse().map_err(|_| format!("invalid --cutoff '{v}'"))?);
            }
            "--exact" => cfg.exact_search = true,
            "--sector" => {
                idx += 1;
                cfg.sector = args.get(idx).ok_or("--sector requires a value")?.clone();
            }
            "--profile" => {
                idx += 1;
                cfg.profile = args.get(idx).ok_or("--profile requires a value")?.clone();
            }
            "--protocol" => {
                idx += 1;
                cfg.protocol = args.get(idx).ok_or("--protocol requires a value")?.clone();
            }
            "--threads" | "--cores" | "-j" => {
                idx += 1;
                let v = args.get(idx).ok_or("--threads requires an integer")?;
                cfg.threads = v.parse().map_err(|_| format!("invalid --threads '{v}'"))?;
                if cfg.threads == 0 {
                    return Err("--threads must be >= 1".into());
                }
            }
            "--symmetry" => {
                idx += 1;
                cfg.symmetry = args.get(idx).ok_or("--symmetry requires a value")?.clone();
            }
            "--no-symmetry" => cfg.symmetry = "none".into(),
            "--timeout" | "--time-limit" | "--seconds" => {
                idx += 1;
                let v = args.get(idx).ok_or("--timeout requires a number")?;
                cfg.timeout_secs = v.parse().map_err(|_| format!("invalid --timeout '{v}'"))?;
            }
            "--node-cap" => {
                idx += 1;
                let v = args.get(idx).ok_or("--node-cap requires an integer")?;
                cfg.node_cap = v.parse().map_err(|_| format!("invalid --node-cap '{v}'"))?;
            }
            "--no-coset-pruning" | "--no-coset" => cfg.use_coset_pruning = false,
            "--no-parity" => cfg.use_parity_cutoff = false,
            "--no-proposed-additions" => cfg.proposed_additions = false,
            "--proposed-additions" => cfg.proposed_additions = true,
            "--fractional" => {
                idx += 1;
                let v = args.get(idx).ok_or("--fractional requires a value")?;
                cfg.fractional_mode = match v.to_ascii_lowercase().as_str() {
                    "off" | "0" => FractionalMode::Off,
                    "uniform" | "-1" => FractionalMode::Uniform,
                    "2" => FractionalMode::Denom(2),
                    "4" => FractionalMode::Denom(4),
                    other => {
                        let d: u16 = other
                            .parse()
                            .map_err(|_| format!("invalid --fractional '{v}'"))?;
                        FractionalMode::Denom(d)
                    }
                };
            }
            "--repair-depth" => {
                idx += 1;
                let v = args.get(idx).ok_or("--repair-depth requires an integer")?;
                cfg.repair_depth = v
                    .parse()
                    .map_err(|_| format!("invalid --repair-depth '{v}'"))?;
            }
            "--even-repairs" => {
                idx += 1;
                let v = args.get(idx).ok_or("--even-repairs requires an integer")?;
                cfg.even_repair_cap = v
                    .parse()
                    .map_err(|_| format!("invalid --even-repairs '{v}'"))?;
            }
            "--force-isa" => {
                idx += 1;
                let v = args.get(idx).ok_or("--force-isa requires a value")?;
                cfg.force_isa = IsaLevel::from_str_loose(v)?;
            }
            "--shard" | "--child-shard" => {
                idx += 1;
                let v = args.get(idx).ok_or("--shard requires <i/M>")?;
                let (si, sm) = v
                    .split_once('/')
                    .ok_or_else(|| format!("invalid --shard '{v}', expected i/M (0 <= i < M)"))?;
                let i: usize = si
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid --shard index '{si}'"))?;
                let m: usize = sm
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid --shard total '{sm}'"))?;
                if m == 0 || i >= m || u32::try_from(m).is_err() {
                    return Err(format!(
                        "invalid --shard '{v}': require 1 <= M <= u32::MAX and 0 <= i < M"
                    ));
                }
                cfg.shard_index = Some(i);
                cfg.shard_total = Some(m);
            }
            "--heartbeat" => {
                idx += 1;
                let v = args.get(idx).ok_or("--heartbeat requires seconds (0=off)")?;
                cfg.heartbeat_secs = v
                    .parse()
                    .map_err(|_| format!("invalid --heartbeat '{v}'"))?;
            }
            "--trace-witness" => {
                idx += 1;
                cfg.trace_witness = Some(
                    args.get(idx)
                        .ok_or("--trace-witness requires indices or @file")?
                        .clone(),
                );
            }
            "--checkpoint" => {
                idx += 1;
                if cfg.checkpoint_path.is_some() {
                    return Err("specify at most one of --checkpoint or --resume".into());
                }
                let p = args.get(idx).ok_or("--checkpoint requires a file path")?;
                cfg.checkpoint_path = Some(PathBuf::from(p));
                cfg.resume_require_existing = false;
            }
            "--resume" => {
                idx += 1;
                if cfg.checkpoint_path.is_some() {
                    return Err("specify at most one of --checkpoint or --resume".into());
                }
                let p = args.get(idx).ok_or("--resume requires a file path")?;
                cfg.checkpoint_path = Some(PathBuf::from(p));
                cfg.resume_require_existing = true;
            }
            "--hx" => {
                idx += 1;
                cfg.hx_mtx = Some(PathBuf::from(args.get(idx).ok_or("--hx requires a path")?));
            }
            "--hz" => {
                idx += 1;
                cfg.hz_mtx = Some(PathBuf::from(args.get(idx).ok_or("--hz requires a path")?));
            }
            "--period" => {
                idx += 1;
                let v = args.get(idx).ok_or("--period requires an integer")?;
                cfg.mtx_period = v.parse().map_err(|_| format!("invalid --period '{v}'"))?;
            }
            "--json" => cfg.json_output = true,
            "--profile-stats" => cfg.profile_stats = true,
            // W31-BOUNDS
            "--w31-cluster-s6b" => w31_bounds_mods.push("w31cs6b"),
            "--w31-rc4c" => w31_bounds_mods.push("w31rc4c"),
            "--w31-mitm68" => w31_bounds_mods.push("w31mitm68"),
            "--w31-d4-inherit" => w31_bounds_mods.push("w31d4inh"),
            "--w31-nogood" => w31_bounds_mods.push("w31nogood"),
            "--w31-blossom" => w31_bounds_mods.push("w31blossom"),
            "--w31-deep-stab" => w31_bounds_mods.push("w31deepstab"),
            "--w31-clean-tail" => w31_bounds_mods.push("w31ctail"),
            "--w31-coset-dual" => w31_bounds_mods.push("w31cdual"),
            "--w31-coset-canon" => w31_bounds_mods.push("w31ccanon"),
            "--w31-aff-tail" => w31_bounds_mods.push("w31afftail"),
            "--w31-cap-cover" => w31_bounds_mods.push("w31capcover"),
            "--w31-rc-cascade" => w31_bounds_mods.push("w31rccasc"),
            "--w31-affcore" => w31_bounds_mods.push("w31affcore"),
            "--w31-quot-bfs" => w31_bounds_mods.push("w31qbfs"),
            // W32-BOUNDS
            "--w32-fast-rc" => w31_bounds_mods.push("w32fastrc"),
            "--w32-cut-bank" => w31_bounds_mods.push("w32bank"),
            "--w32-bb-sectors" => w31_bounds_mods.push("w32bbsect"),
            "--w32-fold-pairs" => w31_bounds_mods.push("w32qpair"),
            "--w32-eq-flow" => w31_bounds_mods.push("w32eqflow"),
            "--w32-comp-sep" => w31_bounds_mods.push("w32compsep"),
            // === W33-BOUNDS ===
            "--w33-mitm8" => w31_bounds_mods.push("w33mitm8"),
            "--w33-mitm2" => w31_bounds_mods.push("w33mitm2"),
            "--w33-lex-orbit" => w31_bounds_mods.push("w33lexorb"),
            "--w33-lex-stab" => w31_bounds_mods.push("w33lexstab"),
            "--w33-bz-rref" => w31_bounds_mods.push("w33bzrref"),
            "--w33-dag-nogood" => w31_bounds_mods.push("w33dagnogood"),
            "--w33-cclique" | "--w33-cg-clique" => w31_bounds_mods.push("w33cclique"),
            // === W34-BOUNDS ===
            "--w34-primal-isd" | "--w34-primal" => w31_bounds_mods.push("w34primal"),
            "--w34-pre-s18" | "--w34-pres18" => w31_bounds_mods.push("w34pres18"),
            "--w34-anc-d4" | "--w34-ancd4" => w31_bounds_mods.push("w34ancd4"),
            "--w34-cut-replay" | "--w34-cutreplay" => w31_bounds_mods.push("w34cutreplay"),
            "--w34-rc-branch" | "--w34-rcbranch" => w31_bounds_mods.push("w34rcbranch"),
            "--w34-d4pair" => w31_bounds_mods.push("w34d4pair"),
            "--w34-fastrc2" => w31_bounds_mods.push("w34fastrc2"),
            "--w34-lowk-cut" | "--w34-lowk" => w31_bounds_mods.push("w34lowk"),
            // === W31-KERNEL ===
            "--w31-v4-simd" => w31_v4_simd = true,
            "--w31-sparse-rw" => w31_sparse_rw = true,
            "--w31-soa-align" => w31_soa_align = true,
            "--w31-s18-512v4" => w31_s18_512v4 = true,
            "--w31-s18-panel" => w31_s18_panel = true,
            "--w31-s18-step25" => w31_s18_step25 = true,
            "--w31-v4-d2d4" => w31_v4_d2d4 = true,
            "--w31-coker-v4" => w31_coker_v4 = true,
            // === W32-KERNEL ===
            "--w32-asym-hom" => w32_asym_hom = true,
            "--w32-hcut-wide" => w32_hcut_wide = true,
            "--w32-wide-d2" => w32_wide_d2 = true,
            "--w32-cut-branch" => w32_cut_branch = true,
            // === W33-KERNEL ===
            "--w33-v4-d2d4" => w33_v4_d2d4 = true,
            "--w33-v4-s18full" => w33_v4_s18full = true,
            "--w33-v3-fast" => w33_v3_fast = true,
            // === W35-TIER & W35 RESERVED ===
            "--tier" => {
                idx += 1;
                let v = args.get(idx).ok_or("--tier requires off|auto|0|1|2")?;
                cfg.tier_mode = TierMode::parse_str(v)?;
            }
            "--probe-secs" => {
                idx += 1;
                let v = args.get(idx).ok_or("--probe-secs requires a number")?;
                let secs: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid --probe-secs '{v}'"))?;
                if !secs.is_finite() || secs <= 0.0 {
                    return Err(format!("invalid --probe-secs '{v}': must be > 0"));
                }
                cfg.probe_secs = secs;
            }
            "--prep-cache" => {
                idx += 1;
                let p = args.get(idx).ok_or("--prep-cache requires a file path")?;
                if p.starts_with('-') {
                    return Err(format!(
                        "--prep-cache requires a file path, got flag '{p}'"
                    ));
                }
                cfg.prep_cache_path = Some(PathBuf::from(p));
            }
            "--prep-only" => cfg.prep_only = true,
            "--prep-ram-gib" => {
                idx += 1;
                let v = args.get(idx).ok_or("--prep-ram-gib requires an integer")?;
                let gib: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid --prep-ram-gib '{v}'"))?;
                cfg.prep_ram_gib = gib;
                cfg.prep_ram_mib = gib.saturating_mul(1024);
            }
            "--straggler-escalate" => cfg.straggler_override = Some(true),
            "--no-straggler-escalate" => cfg.straggler_override = Some(false),
            "--straggler-nodes" => {
                idx += 1;
                let v = args.get(idx).ok_or("--straggler-nodes requires an integer")?;
                let n: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid --straggler-nodes '{v}'"))?;
                if n == 0 {
                    return Err("--straggler-nodes must be >= 1".into());
                }
                cfg.straggler_nodes = Some(n);
            }
            "--straggler-min-budget" => {
                idx += 1;
                let v = args
                    .get(idx)
                    .ok_or("--straggler-min-budget requires an integer")?;
                cfg.straggler_min_budget = Some(
                    v.parse()
                        .map_err(|_| format!("invalid --straggler-min-budget '{v}'"))?,
                );
            }
            "--w35-coker-bank" => w31_bounds_mods.push("w35cokerbank"),
            "--w35-aut-ply" => w31_bounds_mods.push("w35autply"),
            "--w35-mitm-tail" => w31_bounds_mods.push("w35mitmtail"),
            "--w35-lazy-rcef" => w31_bounds_mods.push("w35rcef"),
            "--w35-strong-branch" => w31_bounds_mods.push("w35sb"),
            "--w35-straggler-esc" => w31_bounds_mods.push("w35strag"),
            "--cdcl-xor-leaf" => w31_bounds_mods.push("w35cdcl"),
            "--bandit-coker-rows" => w31_bounds_mods.push("w35bandit"),
            "--w35-cleanstrip" => {
                w31_bounds_mods.push("w35cleanstrip");
                cfg.w35_cleanstrip_cli = true;
            }
            "--w35-spd60" => w31_bounds_mods.push("w35spd60"),
            "--w35-box-dual" => w31_bounds_mods.push("w35boxdual"),
            "--w35-coker60" => w31_bounds_mods.push("w35coker60"),
            "--w35-rc-cascade" => w31_bounds_mods.push("w35rccascade"),
            "--w35-sib-fwd" => w31_bounds_mods.push("w35sibfwd"),
            "--w35-bd512" => w31_bounds_mods.push("w35bd512"),
            "--w35-orbit-parity" | "--w35-orbit" => w31_bounds_mods.push("w35orbitparity"),
            "--mine-orbit-parity" => cfg.mine_orbit_parity = true,
            "--dump-s18-survivors" => {
                idx += 1;
                let v = args
                    .get(idx)
                    .ok_or("--dump-s18-survivors requires a file path")?;
                cfg.dump_s18_survivors = Some(PathBuf::from(v));
            }
            "--dump-s18-max" => {
                idx += 1;
                let v = args
                    .get(idx)
                    .ok_or("--dump-s18-max requires a positive integer")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --dump-s18-max '{v}'"))?;
                if n == 0 {
                    return Err("--dump-s18-max must be >= 1".into());
                }
                cfg.dump_s18_max = n;
            }
            "--mine-box-dual512" => {
                idx += 1;
                let v = args
                    .get(idx)
                    .ok_or("--mine-box-dual512 requires a W35SURV1 survivor file path")?;
                cfg.mine_box_dual512 = Some(PathBuf::from(v));
            }
            "--cleanstrip-sector" => {
                idx += 1;
                let v = args
                    .get(idx)
                    .ok_or("--cleanstrip-sector requires auto|v|h|hthin|hrem|off")?;
                cfg.cleanstrip_sector_override =
                    Some(qedist_engine::state::CleanStripSector::parse_cli_str(v)?);
            }
            "--ram-budget-mb" => {
                idx += 1;
                let v = args.get(idx).ok_or("--ram-budget-mb requires an integer MiB")?;
                let mb: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid --ram-budget-mb '{v}'"))?;
                if mb == 0 {
                    return Err("--ram-budget-mb must be >= 1".into());
                }
                cfg.prep_ram_mib = mb;
                cfg.prep_ram_gib = mb / 1024;
            }
            // === W35-ACCEL1 ===
            "--frontier-ckpt-secs" => {
                idx += 1;
                let v = args
                    .get(idx)
                    .ok_or("--frontier-ckpt-secs requires a positive integer")?;
                let secs: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid --frontier-ckpt-secs '{v}'"))?;
                if secs == 0 {
                    return Err("--frontier-ckpt-secs must be >= 1".into());
                }
                cfg.frontier_ckpt_secs = secs;
            }
            "--frontier-ckpt-out" => {
                idx += 1;
                let p = args
                    .get(idx)
                    .ok_or("--frontier-ckpt-out requires a file path")?;
                if p.starts_with('-') {
                    return Err(format!(
                        "--frontier-ckpt-out requires a file path, got flag '{p}'"
                    ));
                }
                cfg.frontier_ckpt_out = Some(PathBuf::from(p));
            }
            "--resume-frontier" => {
                idx += 1;
                let p = args
                    .get(idx)
                    .ok_or("--resume-frontier requires a file path")?;
                if p.starts_with('-') {
                    return Err(format!(
                        "--resume-frontier requires a file path, got flag '{p}'"
                    ));
                }
                cfg.resume_frontier_path = Some(PathBuf::from(p));
            }
            s if !s.starts_with('-') && cfg.code_path.is_none() => {
                cfg.code_path = Some(PathBuf::from(s));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        idx += 1;
    }

    // W31-BOUNDS: append explicit `--w31-*` toggles to protocol string.
    for m in w31_bounds_mods {
        cfg.protocol.push('+');
        cfg.protocol.push_str(m);
    }
    // === W31-KERNEL ===
    if w31_v4_simd {
        cfg.protocol.push_str("+w31v4simd");
    }
    if w31_sparse_rw {
        cfg.protocol.push_str("+w31sparserw");
    }
    if w31_soa_align {
        cfg.protocol.push_str("+w31soaalign");
    }
    if w31_s18_512v4 {
        cfg.protocol.push_str("+w31s512v4");
    }
    if w31_s18_panel {
        cfg.protocol.push_str("+w31panel");
    }
    if w31_s18_step25 {
        cfg.protocol.push_str("+w31step25");
    }
    if w31_v4_d2d4 {
        cfg.protocol.push_str("+w31v4d2d4");
    }
    if w31_coker_v4 {
        cfg.protocol.push_str("+w31cokerv4");
    }
    // === W32-KERNEL ===
    if w32_asym_hom {
        cfg.protocol.push_str("+w32asymhom");
    }
    if w32_hcut_wide {
        cfg.protocol.push_str("+w32hcutw");
    }
    if w32_wide_d2 {
        cfg.protocol.push_str("+w32wd2");
    }
    if w32_cut_branch {
        cfg.protocol.push_str("+w32cutbr");
    }
    // === W33-KERNEL ===
    if w33_v4_d2d4 {
        cfg.protocol.push_str("+w33v4d2d4");
    }
    if w33_v4_s18full {
        cfg.protocol.push_str("+w33v4s18full");
    }
    if w33_v3_fast {
        cfg.protocol.push_str("+w33v3fast");
    }

    validate_profile(&cfg.profile)?;
    if cfg.protocol.split('+').any(|token| token.trim().is_empty()) {
        return Err("empty protocol name or modifier".into());
    }
    let plan = parse_protocol_plan(&cfg.protocol, &cfg.symmetry, true);
    qedist_engine::protocols::validate_protocol_name(&plan.inner)?;
    if cfg.code_path.is_some() && (cfg.hx_mtx.is_some() || cfg.hz_mtx.is_some()) {
        return Err("choose either a code JSON path or the --hx/--hz matrix pair".into());
    }
    if cfg.exact_search && cfg.cutoff.is_some() {
        return Err("--exact and --cutoff select different search modes; choose one".into());
    }
    if cfg.cutoff == Some(0) {
        return Err("--cutoff must be >= 1".into());
    }
    if !cfg.timeout_secs.is_finite() || cfg.timeout_secs < 0.0
        || !cfg.probe_secs.is_finite() || cfg.probe_secs <= 0.0
    {
        return Err("--timeout must be finite and nonnegative; --probe-secs must be finite and positive".into());
    }
    if cfg.code_path.is_none() && (cfg.hx_mtx.is_none() || cfg.hz_mtx.is_none()) {
        return Err("specify a code JSON path or both --hx and --hz .mtx paths".into());
    }
    if cfg.checkpoint_path.is_some() && cfg.cutoff.is_none() {
        return Err("--checkpoint/--resume requires an explicit --cutoff".into());
    }
    if cfg.prep_only && cfg.prep_cache_path.is_none() {
        return Err("--prep-only requires --prep-cache <path>".into());
    }
    if cfg.mine_box_dual512.is_some() && !cfg.prep_only {
        return Err("--mine-box-dual512 requires --prep-only --prep-cache <path>".into());
    }
    if cfg.mine_orbit_parity && !cfg.prep_only {
        return Err("--mine-orbit-parity requires --prep-only --prep-cache <path>".into());
    }
    if cfg.frontier_ckpt_secs > 0 && cfg.frontier_ckpt_out.is_none() {
        return Err("--frontier-ckpt-secs requires --frontier-ckpt-out <path>".into());
    }
    if cfg.frontier_ckpt_out.is_some() && cfg.frontier_ckpt_secs == 0 {
        return Err("--frontier-ckpt-out requires --frontier-ckpt-secs <N>".into());
    }
    if (cfg.frontier_ckpt_secs > 0 || cfg.resume_frontier_path.is_some())
        && cfg.checkpoint_path.is_some()
    {
        return Err(
            "--frontier-ckpt-* / --resume-frontier cannot be combined with --checkpoint/--resume"
                .into(),
        );
    }
    if (cfg.frontier_ckpt_secs > 0 || cfg.resume_frontier_path.is_some()) && cfg.cutoff.is_none() {
        return Err("--frontier-ckpt-* / --resume-frontier requires an explicit --cutoff".into());
    }
    if cfg.tier_mode == TierMode::Auto
        && (cfg.shard_total.is_some()
            || cfg.checkpoint_path.is_some()
            || cfg.frontier_ckpt_secs > 0
            || cfg.resume_frontier_path.is_some())
    {
        return Err(
            "--tier auto cannot be combined with --shard, --checkpoint/--resume, or frontier checkpointing (probe timing is non-deterministic across runs/shards); pin --tier 0, 1, or 2"
                .into(),
        );
    }
    // Guard output paths (`--prep-cache`, `--frontier-ckpt-out`) against clobbering input code files.
    let same_path = |a: &Path, b: &Path| -> bool {
        if a == b {
            return true;
        }
        match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
            (Ok(ca), Ok(cb)) => ca == cb,
            _ => false,
        }
    };
    for (flag_name, out_opt) in [
        ("--prep-cache", &cfg.prep_cache_path),
        ("--frontier-ckpt-out", &cfg.frontier_ckpt_out),
    ] {
        if let Some(ref out_p) = out_opt {
            for in_opt in [&cfg.code_path, &cfg.hx_mtx, &cfg.hz_mtx] {
                if let Some(ref in_p) = in_opt {
                    if same_path(out_p, in_p) {
                        return Err(format!(
                            "refusing to write {flag_name} '{}' over input file '{}'",
                            out_p.display(),
                            in_p.display()
                        ));
                    }
                }
            }
        }
    }
    if let (Some(ref out_p), Some(ref res_p)) = (&cfg.frontier_ckpt_out, &cfg.resume_frontier_path) {
        if same_path(out_p, res_p) {
            return Err(format!(
                "refusing to write --frontier-ckpt-out '{}' over shared --resume-frontier '{}'",
                out_p.display(),
                res_p.display()
            ));
        }
    }
    if !cfg.prep_only && cfg.cutoff.is_none() && !cfg.exact_search {
        cfg.exact_search = true;
    }
    if cfg.exact_search
        && cfg
            .cleanstrip_sector_override
            .is_some_and(|s| s.is_resolved())
    {
        return Err(
            "--exact cannot be combined with single-sector --cleanstrip-sector v|h|hthin|hrem; use --cleanstrip-sector auto or explicit --cutoff"
                .into(),
        );
    }
    Ok(Command::Certify(cfg))
}

fn load_code(args: &CertifyArgs) -> Result<(CSSCode, String), String> {
    let mut code = if let Some(ref path) = args.code_path {
        CSSCode::load_json_file(path)?
    } else {
        let hx = args.hx_mtx.as_ref().unwrap();
        let hz = args.hz_mtx.as_ref().unwrap();
        load_css_from_mtx(hx, hz, args.mtx_period, None)?
    };
    let name = code.name.clone().unwrap_or_else(|| {
        args.code_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("unnamed")
            .to_string()
    });

    // Apply external symmetry file if specified.
    let sym_lower = args.symmetry.to_ascii_lowercase();
    if !matches!(
        sym_lower.as_str(),
        "auto" | "auto-discover" | "discover" | "a2" | "none" | "off" | "false"
    ) {
        let sym_path = Path::new(&args.symmetry);
        let text = std::fs::read_to_string(sym_path)
            .map_err(|e| format!("failed to read symmetry file {}: {e}", sym_path.display()))?;
        let gens = parse_symmetry_text(&text, code.n)?;
        validate_generators(&gens, code.n, &code.bx, &code.bz)?;
        code.symmetry_generators = gens;
    }
    Ok((code, name))
}

fn resolve_sectors_with_exchange(
    code: &CSSCode,
    sector_arg: &str,
    use_symmetry: bool,
) -> Result<(Vec<Sector>, Option<ExchangePlanBinding>), String> {
    match sector_arg.trim().to_ascii_lowercase().as_str() {
        "z" => Ok((vec![Sector::Z], None)),
        "x" => Ok((vec![Sector::X], None)),
        "both" | "auto" => {
            if use_symmetry {
                let cert_opt = code.sector_exchange_cert.clone().or_else(|| {
                    code.sector_exchange
                        .as_deref()
                        .and_then(|tau| qedist_core::try_certify_declared_exchange(code, tau))
                });
                if let Some(cert) = cert_opt {
                    if qedist_core::verify_sector_exchange_cert(code, &cert) {
                        return Ok((
                            vec![Sector::Z],
                            Some(ExchangePlanBinding {
                                solved_sector: Sector::Z,
                                inferred_sector: Sector::X,
                                direction: qedist_core::ExchangeDirection::Forward,
                                cert,
                            }),
                        ));
                    }
                }
            }
            Ok((vec![Sector::X, Sector::Z], None))
        }
        other => Err(format!(
            "unknown sector '{other}', expected z, x, both, or auto"
        )),
    }
}

#[allow(dead_code)]
fn resolve_sectors(
    code: &CSSCode,
    sector_arg: &str,
    use_symmetry: bool,
) -> Result<Vec<Sector>, String> {
    resolve_sectors_with_exchange(code, sector_arg, use_symmetry).map(|(s, _)| s)
}

/// A concrete subproblem together with how to map local witness indices back to physical qubits.
#[derive(Clone)]
struct PreparedTask {
    problem: SectorProblem,
    /// Optional coordinate map `map[local_q] = physical_q`.
    /// When `None`, `problem.lift_witness` handles LP stripes / whole code.
    phys_map: Option<Vec<usize>>,
}

#[allow(clippy::too_many_arguments)]
fn build_tasks(
    code: &CSSCode,
    sectors: &[Sector],
    profile: &str,
    use_symmetry: bool,
    enable_a5: bool,
    w20_c1_opt: bool,
    w27_p3b_wide: bool,
    w26_sym_canon: bool,
    clock_free_sym: bool,
    w28_sym_fast: bool,
    w29_a5_highdeg: bool,
    w29_bb_canon: bool,
) -> Result<Vec<PreparedTask>, String> {
    let prof = profile.trim().to_ascii_lowercase();
    let mut tasks = Vec::new();
    match prof.as_str() {
        "css" | "weighted8192" => {
            for &s in sectors {
                if enable_a5 {
                    match decompose_sector_w29_bbc_cfg(
                        code,
                        s,
                        use_symmetry,
                        w20_c1_opt,
                        w27_p3b_wide,
                        w26_sym_canon,
                        clock_free_sym,
                        w28_sym_fast,
                        w29_a5_highdeg,
                        w29_bb_canon,
                    ) {
                        SectorDecomposition::HgpKunneth(hgp_tasks) => {
                            for ht in hgp_tasks {
                                tasks.push(PreparedTask {
                                    problem: ht.problem,
                                    phys_map: Some(ht.phys_map),
                                });
                            }
                        }
                        SectorDecomposition::AnchorStripe(decomp) => {
                            // Solve tiny confined stripes first (fast witnesses & O(ms) exclusions),
                            // then solve the reduced-root anchor subproblem!
                            for st in decomp.stripes {
                                tasks.push(PreparedTask {
                                    problem: st.problem,
                                    phys_map: Some(st.phys_sites),
                                });
                            }
                            tasks.push(PreparedTask {
                                problem: decomp.anchor_problem,
                                phys_map: Some(decomp.anchor_inv_perm),
                            });
                        }
                        SectorDecomposition::Whole => {
                            tasks.push(PreparedTask {
                                problem: SectorProblem::whole(code, s, use_symmetry),
                                phys_map: None,
                            });
                        }
                    }
                } else {
                    tasks.push(PreparedTask {
                        problem: SectorProblem::whole(code, s, use_symmetry),
                        phys_map: None,
                    });
                }
            }
        }
        "lp" | "lpblocks8192" => {
            for &s in sectors {
                for p in lp_sector_problems(code, s, use_symmetry)? {
                    tasks.push(PreparedTask {
                        problem: p,
                        phys_map: None,
                    });
                }
            }
        }
        other => {
            return Err(format!(
                "unknown profile '{other}', expected 'css' or 'lp'"
            ));
        }
    }
    if w26_sym_canon {
        for task in &mut tasks {
            qedist_core::automorphism::heal_problem_stabilizers_w26(&mut task.problem);
        }
    }
    Ok(tasks)
}

fn solve_one_task(
    task: &PreparedTask,
    plan: &ProtocolPlan,
    solver_cfg: &SolverConfig,
) -> Result<SearchResult, String> {
    let task_start = Instant::now();
    // Protocol A6 (Exact Quantum CSS Brouwer-Zimmermann / Gray-Code) fast path when profitable
    // and `anchor_site == 0` (whole sectors, HGP constituents, A5a stripes, LP stripes).
    // Gate A6 identically across standalone sharded parents (`shard_total > 1`)
    // and resumed children so multi-sector `t_idx > rti` always shares one common DFS frontier!
    if plan.enable_a6
        && solver_cfg.node_cap == u64::MAX
        && solver_cfg.checkpoint.is_none()
        && solver_cfg.shard_total.is_none_or(|st| st <= 1)
        && solver_cfg.resume_frontier_path.is_none()
        && solver_cfg.resume_frontier_loaded.is_none()
        && solver_cfg.shard_chain.is_empty()
        && solver_cfg.frontier_ckpt_secs == 0
        && !solver_cfg.cleanstrip_sector.is_resolved()
        && task.problem.anchor_site == 0
    {
        let shard = solver_cfg.shard_index.zip(solver_cfg.shard_total);
        let deadline = std::time::Duration::try_from_secs_f64(solver_cfg.time_limit_secs)
            .ok()
            .and_then(|duration| task_start.checked_add(duration));
        if let Some(bz_res) = try_solve_bz_until(
            &task.problem,
            solver_cfg.cutoff,
            solver_cfg.use_parity_cutoff,
            solver_cfg.threads,
            DEFAULT_BZ_MAX_EVALS,
            solver_cfg.force_isa,
            shard,
            solver_cfg.w6.w27_p3e_bz,
            deadline,
        )? {
            return Ok(bz_res);
        }
        let mut dfs_cfg = solver_cfg.clone();
        dfs_cfg.time_limit_secs = (solver_cfg.time_limit_secs - task_start.elapsed().as_secs_f64()).max(0.0);
        return run_sector_problem_by_name(&plan.inner, &task.problem, &dfs_cfg);
    }
    run_sector_problem_by_name(&plan.inner, &task.problem, solver_cfg)
}

/// An explicit --cleanstrip-sector overrides the protocol. Without an override,
/// enabling the split selects all strip sectors (Auto).
fn resolve_cleanstrip_mode(
    args: &CertifyArgs,
    plan_inner: &str,
) -> qedist_engine::state::CleanStripSector {
    use qedist_engine::state::CleanStripSector;
    let token_on = W6Flags::from_protocol_token(plan_inner).is_some_and(|f| f.w35_cleanstrip);
    match args.cleanstrip_sector_override {
        Some(CleanStripSector::Off) => CleanStripSector::Off,
        Some(mode) => mode,
        None => {
            if token_on || args.w35_cleanstrip_cli {
                CleanStripSector::Auto
            } else {
                CleanStripSector::Off
            }
        }
    }
}

struct StagingFileGuard(Option<PathBuf>);

impl Drop for StagingFileGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

enum LoadedResumeArtifact {
    LegacyV2 {
        task_index: usize,
        ckpt: Arc<qedist_engine::frontier_split::FrontierCheckpointV2>,
    },
    CleanStripBundle {
        task_index: usize,
        bundle: Arc<qedist_engine::frontier_split::CleanStripCheckpointBundle>,
    },
}

impl LoadedResumeArtifact {
    fn task_index(&self) -> usize {
        match self {
            Self::LegacyV2 { task_index, .. } | Self::CleanStripBundle { task_index, .. } => {
                *task_index
            }
        }
    }

    fn parent_shard_chain(&self) -> &[(u32, u32)] {
        match self {
            Self::LegacyV2 { ckpt, .. } => &ckpt.binding.shard_chain,
            Self::CleanStripBundle { bundle, .. } => &bundle.identity.shard_chain,
        }
    }
}

fn lift_and_verify_witness(
    code: &CSSCode,
    task: &PreparedTask,
    w: &qedist_engine::state::Witness,
    cutoff: usize,
) -> Result<(Vec<usize>, Sector), String> {
    let sup = if let Some(ref map) = task.phys_map {
        let mut phys: Vec<usize> = w.support.iter().map(|&q| map[q]).collect();
        phys.sort_unstable();
        phys
    } else {
        let local_bv = BitVec::from_support(task.problem.n, &w.support)?;
        task.problem.lift_witness(code, &local_bv)?.support()
    };
    if !code.verify_witness_support_within_cutoff(&sup, task.problem.sector, cutoff) {
        return Err(format!(
            "internal witness (weight {}, cutoff {}) failed exact CSS verification",
            sup.len(),
            cutoff
        ));
    }
    Ok((sup, task.problem.sector))
}

fn check_distance_bounds(lower: Option<usize>, upper: Option<usize>) -> Result<(), String> {
    if let (Some(lo), Some(hi)) = (lower, upper) {
        if lo > hi {
            return Err(format!("inconsistent distance bounds: certified lower bound {lo} exceeds upper bound {hi}"));
        }
    }
    Ok(())
}

fn certify_css_exact_distance(
    exact_search: bool,
    cutoff: Option<usize>,
    sharded: bool,
    resumed: bool,
    witness_weight: Option<usize>,
    certified_lower_bound: Option<usize>,
) -> Option<usize> {
    let w = witness_weight?;
    if (exact_search && cutoff.is_none() && !sharded && !resumed)
        || w == 1
        || certified_lower_bound == Some(w)
    {
        Some(w)
    } else {
        None
    }
}

#[derive(Default)]
struct CutoffExecution {
    started: Vec<String>,
    completed: Vec<String>,
    inherited: Vec<String>,
    stop_reason: Option<&'static str>,
    checkpoint_remaining_tasks: Option<u64>,
    verified_upper: Option<usize>,
}

fn run_single_cutoff(
    code: &CSSCode,
    tasks: &[PreparedTask],
    plan: &ProtocolPlan,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    certified_floors: &mut [Option<qedist_engine::state::CertifiedExclusionFloor>; 2],
    total_start: Instant,
) -> Result<(SearchStatus, usize, bool, SolverStats, u64, u64, Option<(Vec<usize>, Sector)>), String> {
    run_single_cutoff_with_exchange(
        code,
        tasks,
        plan,
        args,
        cutoff,
        tier_cfg,
        certified_floors,
        total_start,
        None,
    )
}

fn verified_witness_distance_fields(
    ok: bool,
    d: usize,
    exact_search: bool,
    cutoff: Option<usize>,
    sharded: bool,
    resumed: bool,
    certified_lower_bound: Option<usize>,
) -> (Option<usize>, Option<usize>, Option<usize>) {
    if !ok {
        return (None, None, None);
    }
    let exact = certify_css_exact_distance(
        exact_search,
        cutoff,
        sharded,
        resumed,
        Some(d),
        certified_lower_bound,
    );
    (Some(d), Some(d), exact)
}

#[allow(clippy::too_many_arguments)]
fn run_single_cutoff_with_exchange_and_chain(
    code: &CSSCode,
    tasks: &[PreparedTask],
    plan: &ProtocolPlan,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    certified_floors: &mut [Option<qedist_engine::state::CertifiedExclusionFloor>; 2],
    total_start: Instant,
    exchange_binding: Option<&ExchangePlanBinding>,
    shard_chain_out: Option<&mut Vec<(usize, usize)>>,
) -> Result<(SearchStatus, usize, bool, SolverStats, u64, u64, Option<(Vec<usize>, Sector)>), String> {
    run_single_cutoff_with_orig_and_chain(
        code,
        code,
        "NONE",
        tasks,
        plan,
        args,
        cutoff,
        tier_cfg,
        certified_floors,
        total_start,
        exchange_binding,
        shard_chain_out,
        &mut CutoffExecution::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_cutoff_with_orig_and_chain(
    orig_code: &CSSCode,
    code: &CSSCode,
    basis_transform_tag: &str,
    tasks: &[PreparedTask],
    plan: &ProtocolPlan,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    certified_floors: &mut [Option<qedist_engine::state::CertifiedExclusionFloor>; 2],
    total_start: Instant,
    exchange_binding: Option<&ExchangePlanBinding>,
    shard_chain_out: Option<&mut Vec<(usize, usize)>>,
    execution: &mut CutoffExecution,
) -> Result<(SearchStatus, usize, bool, SolverStats, u64, u64, Option<(Vec<usize>, Sector)>), String> {
    run_single_cutoff_with_certifier_orig_and_exchange(
        orig_code,
        code,
        basis_transform_tag,
        tasks,
        plan,
        args,
        cutoff,
        tier_cfg,
        certified_floors,
        total_start,
        exchange_binding,
        shard_chain_out,
        execution,
        qedist_engine::protocols::certify_cleanstrip_for_protocol,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_cutoff_with_exchange(
    code: &CSSCode,
    tasks: &[PreparedTask],
    plan: &ProtocolPlan,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    certified_floors: &mut [Option<qedist_engine::state::CertifiedExclusionFloor>; 2],
    total_start: Instant,
    exchange_binding: Option<&ExchangePlanBinding>,
) -> Result<(SearchStatus, usize, bool, SolverStats, u64, u64, Option<(Vec<usize>, Sector)>), String> {
    run_single_cutoff_with_exchange_and_chain(
        code,
        tasks,
        plan,
        args,
        cutoff,
        tier_cfg,
        certified_floors,
        total_start,
        exchange_binding,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn bind_plan_with_code_and_policy(
    base_plan: [u8; 32],
    code: &CSSCode,
    tasks: &[PreparedTask],
    exchange_binding: Option<&ExchangePlanBinding>,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    plan_inner: &str,
    cleanstrip_mode: qedist_engine::state::CleanStripSector,
    base_w6_global: &W6Flags,
) -> Result<[u8; 32], String> {
    bind_plan_with_orig_code_and_policy(
        base_plan,
        code,
        code,
        "NONE",
        tasks,
        exchange_binding,
        args,
        cutoff,
        tier_cfg,
        plan_inner,
        cleanstrip_mode,
        base_w6_global,
    )
}

#[allow(clippy::too_many_arguments)]
fn bind_plan_with_orig_code_and_policy(
    base_plan: [u8; 32],
    orig_code: &CSSCode,
    code: &CSSCode,
    basis_transform_tag: &str,
    tasks: &[PreparedTask],
    exchange_binding: Option<&ExchangePlanBinding>,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    plan_inner: &str,
    cleanstrip_mode: qedist_engine::state::CleanStripSector,
    base_w6_global: &W6Flags,
) -> Result<[u8; 32], String> {
    let mut pbuf = Vec::with_capacity(512);
    pbuf.extend_from_slice(b"W7-CANON-POLICY-V5\0");
    pbuf.extend_from_slice(&(basis_transform_tag.len() as u64).to_le_bytes());
    pbuf.extend_from_slice(basis_transform_tag.as_bytes());
    pbuf.push(0);
    pbuf.extend_from_slice(&base_plan);
    // Full-width solver options & campaign scope (no u32 narrowing; binds requested & resolved
    // CleanStrip campaign scope, cutoff, tier, and per-task roots/generators/policy/LP lifts!).
    pbuf.extend_from_slice(&(cutoff as u64).to_le_bytes());
    pbuf.push(u8::from(args.use_coset_pruning));
    pbuf.push(u8::from(args.use_parity_cutoff));
    pbuf.push(u8::from(args.proposed_additions));
    pbuf.extend_from_slice(&(args.repair_depth as u64).to_le_bytes());
    pbuf.extend_from_slice(&(args.even_repair_cap as u64).to_le_bytes());
    pbuf.extend_from_slice(format!("{:?}", args.fractional_mode).as_bytes());
    pbuf.push(0);
    pbuf.extend_from_slice(args.sector.trim().to_ascii_lowercase().as_bytes());
    pbuf.push(0);
    pbuf.extend_from_slice(plan_inner.as_bytes());
    pbuf.push(0);
    match args.cleanstrip_sector_override {
        Some(req) => {
            pbuf.push(1);
            pbuf.extend_from_slice(req.as_str().as_bytes());
        }
        None => pbuf.push(0),
    }
    pbuf.push(0);
    pbuf.extend_from_slice(cleanstrip_mode.as_str().as_bytes());
    pbuf.push(0);
    pbuf.extend_from_slice(format!("{:?}", args.tier_mode).as_bytes());
    pbuf.push(0);
    pbuf.extend_from_slice(format!("{:?}", tier_cfg.resolved_tier).as_bytes());
    pbuf.push(0);
    pbuf.extend_from_slice(format!("{:?}", base_w6_global).as_bytes());
    pbuf.push(0);
    // Bind both the input and transformed matrices so a checkpoint cannot resume under a different transform.
    for bound_code in [orig_code, code] {
        pbuf.extend_from_slice(&(bound_code.n as u64).to_le_bytes());
        pbuf.extend_from_slice(&(bound_code.hx.len() as u64).to_le_bytes());
        for r in &bound_code.hx {
            pbuf.extend_from_slice(&(r.words().len() as u32).to_le_bytes());
            for &w in r.words() {
                pbuf.extend_from_slice(&w.to_le_bytes());
            }
        }
        pbuf.extend_from_slice(&(bound_code.hz.len() as u64).to_le_bytes());
        for r in &bound_code.hz {
            pbuf.extend_from_slice(&(r.words().len() as u32).to_le_bytes());
            for &w in r.words() {
                pbuf.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    // Bind verified sector-exchange certificate, solved/inferred sectors, and direction.
    match exchange_binding {
        Some(eb) => {
            pbuf.push(1);
            pbuf.push(if eb.solved_sector == Sector::Z { 1 } else { 2 });
            pbuf.push(if eb.inferred_sector == Sector::Z { 1 } else { 2 });
            pbuf.push(eb.direction.as_u8());
            pbuf.extend_from_slice(&eb.cert.digest_sha256);
        }
        None => pbuf.push(0),
    }
    // Bind every task's sector, roots, generators, period, LP stripe/fiber lifts, physical map,
    // raw/effective cutoff, and per-task resolved protocol policy!
    let norm_proto = plan_inner.trim().to_ascii_lowercase();
    let parsed_w6 = W6Flags::from_protocol_token(&norm_proto);
    pbuf.extend_from_slice(&(tasks.len() as u64).to_le_bytes());
    for t in tasks {
        let prob = &t.problem;
        pbuf.push(if prob.sector == Sector::Z { 1 } else { 2 });
        pbuf.extend_from_slice(&(prob.label.len() as u64).to_le_bytes());
        pbuf.extend_from_slice(prob.label.as_bytes());
        pbuf.extend_from_slice(&(prob.n as u64).to_le_bytes());
        pbuf.extend_from_slice(&(prob.anchor_site as u64).to_le_bytes());
        pbuf.extend_from_slice(&(prob.period as u64).to_le_bytes());
        pbuf.extend_from_slice(&(prob.fiber as u64).to_le_bytes());
        // Bind LP stripe placements even when `phys_map == None` (`lp.rs:375`).
        pbuf.extend_from_slice(&(prob.stripes.len() as u64).to_le_bytes());
        for stripe in &prob.stripes {
            pbuf.extend_from_slice(&(stripe.len() as u64).to_le_bytes());
            for &blk in stripe {
                pbuf.extend_from_slice(&(blk as u64).to_le_bytes());
            }
        }
        // Bind exact per-task generators and ordered root representatives.
        pbuf.extend_from_slice(&(prob.generators.len() as u64).to_le_bytes());
        for g in &prob.generators {
            pbuf.extend_from_slice(&(g.len() as u64).to_le_bytes());
            for &img in g {
                pbuf.extend_from_slice(&(img as u64).to_le_bytes());
            }
        }
        let roots = prob.root_representatives()?;
        pbuf.extend_from_slice(&(roots.len() as u64).to_le_bytes());
        for &r in &roots {
            pbuf.extend_from_slice(&(r as u64).to_le_bytes());
        }
        // Bind per-task effective cutoff & resolved W6 policy.
        let kp = qedist_core::algebra::KernelParity::compute(prob.n, &prob.checks);
        let eff_w = if args.use_parity_cutoff && kp.even && (cutoff % 2 == 1) {
            cutoff.saturating_sub(1)
        } else {
            cutoff
        };
        pbuf.extend_from_slice(&(eff_w as u64).to_le_bytes());
        if let Some(wf) = parsed_w6 {
            let resolved_wf = if wf.w30_auto {
                let facts = qedist_engine::w6_flags::W30AutoFacts::from_sector_problem(prob);
                W6Flags::w30_auto_resolve(&norm_proto, Some(facts), cutoff).unwrap_or(wf)
            } else {
                wf
            };
            let is_bb_w6 = resolved_wf.w29_bb_canon
                && prob.checks.iter().map(|r| r.weight()).max().unwrap_or(0) == 6;
            let resolved_wf = qedist_engine::tier_controller::apply_upfront_tier_overlay_for_code(
                &resolved_wf,
                tier_cfg.resolved_tier,
                is_bb_w6,
            );
            pbuf.push(1);
            pbuf.extend_from_slice(format!("{:?}", resolved_wf).as_bytes());
            pbuf.push(0);
        } else {
            pbuf.push(0);
        }
        match &t.phys_map {
            Some(map) => {
                pbuf.push(1);
                pbuf.extend_from_slice(&(map.len() as u64).to_le_bytes());
                for &q in map {
                    pbuf.extend_from_slice(&(q as u64).to_le_bytes());
                }
            }
            None => pbuf.push(0),
        }
    }
    Ok(qedist_engine::prep_cache::w35_bounds_local_tile::sha256(&pbuf))
}

#[allow(dead_code, clippy::too_many_arguments)]
fn run_single_cutoff_with_certifier<F>(
    code: &CSSCode,
    tasks: &[PreparedTask],
    plan: &ProtocolPlan,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    certified_floors: &mut [Option<qedist_engine::state::CertifiedExclusionFloor>; 2],
    total_start: Instant,
    certifier: F,
) -> Result<(SearchStatus, usize, bool, SolverStats, u64, u64, Option<(Vec<usize>, Sector)>), String>
where
    F: FnMut(
        &str,
        &SectorProblem,
        &SolverConfig,
    ) -> Result<Option<qedist_engine::protocols::CleanStripTaskCert>, String>,
{
    run_single_cutoff_with_certifier_and_exchange(
        code,
        tasks,
        plan,
        args,
        cutoff,
        tier_cfg,
        certified_floors,
        total_start,
        None,
        None,
        certifier,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_cutoff_with_certifier_and_exchange<F>(
    code: &CSSCode,
    tasks: &[PreparedTask],
    plan: &ProtocolPlan,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    certified_floors: &mut [Option<qedist_engine::state::CertifiedExclusionFloor>; 2],
    total_start: Instant,
    exchange_binding: Option<&ExchangePlanBinding>,
    shard_chain_out: Option<&mut Vec<(usize, usize)>>,
    certifier: F,
) -> Result<(SearchStatus, usize, bool, SolverStats, u64, u64, Option<(Vec<usize>, Sector)>), String>
where
    F: FnMut(
        &str,
        &SectorProblem,
        &SolverConfig,
    ) -> Result<Option<qedist_engine::protocols::CleanStripTaskCert>, String>,
{
    run_single_cutoff_with_certifier_orig_and_exchange(
        code,
        code,
        "NONE",
        tasks,
        plan,
        args,
        cutoff,
        tier_cfg,
        certified_floors,
        total_start,
        exchange_binding,
        shard_chain_out,
        &mut CutoffExecution::default(),
        certifier,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_cutoff_with_certifier_orig_and_exchange<F>(
    orig_code: &CSSCode,
    code: &CSSCode,
    basis_transform_tag: &str,
    tasks: &[PreparedTask],
    plan: &ProtocolPlan,
    args: &CertifyArgs,
    cutoff: usize,
    tier_cfg: &TierConfig,
    certified_floors: &mut [Option<qedist_engine::state::CertifiedExclusionFloor>; 2],
    total_start: Instant,
    exchange_binding: Option<&ExchangePlanBinding>,
    shard_chain_out: Option<&mut Vec<(usize, usize)>>,
    execution: &mut CutoffExecution,
    mut certifier: F,
) -> Result<(SearchStatus, usize, bool, SolverStats, u64, u64, Option<(Vec<usize>, Sector)>), String>
where
    F: FnMut(
        &str,
        &SectorProblem,
        &SolverConfig,
    ) -> Result<Option<qedist_engine::protocols::CleanStripTaskCert>, String>,
{
    use qedist_engine::frontier_split::{
        compute_solver_options_sha256, create_staging_ckpt_path,
        load_cleanstrip_checkpoint_bundle_verified, load_frontier_checkpoint_v2_verified,
        parse_frontier_checkpoint_v2_verified, peek_checkpoint_magic,
        write_cleanstrip_checkpoint_bundle_atomic, CleanStripCkptIdentity, CLEANSTRIP_CKPT_MAGIC,
        CLEANSTRIP_CKPT_VERSION, CLEANSTRIP_DONE_HTHIN, CLEANSTRIP_DONE_V, FRONTIER_V2_MAGIC,
    };
    use qedist_engine::state::CleanStripSector;

    *execution = CutoffExecution::default();
    let mut agg_stats = SolverStats::default();
    let mut effective_cutoff = cutoff;
    let mut any_kernel_even = false;
    let mut agg_completed_frontier = 0u64;
    let mut agg_total_frontier = 0u64;
    let mut best_witness: Option<(Vec<usize>, Sector)> = None;

    let mut cleanstrip_mode = resolve_cleanstrip_mode(args, &plan.inner);

    let ckpt_arc: Option<Arc<Mutex<Checkpoint>>> = if let Some(ref ckpt_path) = args.checkpoint_path
    {
        qedist_engine::checkpoint::eviction::install()
            .map_err(|e| format!("failed to install SIGTERM handler: {e}"))?;
        let mut db = Checkpoint::open(ckpt_path, args.resume_require_existing)
            .map_err(|e| format!("failed to open checkpoint '{}': {e}", ckpt_path.display()))?;
        if !db.existed_on_open() {
            db.flush(true).map_err(|e| {
                format!(
                    "failed to flush initial checkpoint '{}': {e}",
                    ckpt_path.display()
                )
            })?;
        }
        Some(Arc::new(Mutex::new(db)))
    } else {
        None
    };

    let mut base_w6_global = W6Flags::from_protocol_token(&plan.inner).unwrap_or_default();
    if cleanstrip_mode == CleanStripSector::Off {
        base_w6_global.w35_cleanstrip = false;
    } else {
        base_w6_global.w35_cleanstrip = true;
    }

    // Record the plan and campaign scope before selecting the route. Both checkpoint
    // formats and the bind key must include the requested scope, options, and lifts.
    let mut frontier_plan_sha256: [u8; 32] = if args.frontier_ckpt_secs > 0
        || args.resume_frontier_path.is_some()
        || ckpt_arc.is_some()
    {
        let fps: Vec<[u8; 32]> = tasks
            .iter()
            .map(|t| CodeFingerprint::from_sector_problem(&t.problem).0)
            .collect();
        let entries: Vec<(usize, &str, usize, usize, usize, usize, [u8; 32])> = tasks
            .iter()
            .enumerate()
            .map(|(i, t)| {
                (
                    i,
                    t.problem.label.as_str(),
                    t.problem.n,
                    t.problem.checks.len(),
                    t.problem.stabilizers.len(),
                    t.problem.anchor_site,
                    fps[i],
                )
            })
            .collect();
        let base_plan = qedist_engine::frontier_split::compute_plan_sha256(&entries);
        bind_plan_with_orig_code_and_policy(
            base_plan,
            orig_code,
            code,
            basis_transform_tag,
            tasks,
            exchange_binding,
            args,
            cutoff,
            tier_cfg,
            &plan.inner,
            cleanstrip_mode,
            &base_w6_global,
        )?
    } else {
        [0u8; 32]
    };

    // Resolve the strip partition and orbit-parity bank before validating a resume,
    // so both ordinary and split checkpoints match the route that produced them.
    let mut anchor_certs: Vec<Option<qedist_engine::protocols::CleanStripTaskCert>> =
        vec![None; tasks.len()];
    let mut auto_orb_wires: Vec<Option<Arc<(u8, Vec<u8>)>>> = vec![None; tasks.len()];
    let mut auto_orb_bank_ids: Vec<Option<([u8; 32], [u8; 32])>> = vec![None; tasks.len()];
    let mut auto_orb_plan_owned: Option<ProtocolPlan> = None;

    if cleanstrip_mode == CleanStripSector::Off
        && args.cleanstrip_sector_override != Some(CleanStripSector::Off)
        && cutoff >= 26
        && base_w6_global.w29_s18_fast_cpu
        && !base_w6_global.any_w35_bounds()
    {
        let anchor_indices: Vec<usize> = tasks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.problem.anchor_site > 0)
            .map(|(i, _)| i)
            .collect();
        let all_low_wt = !anchor_indices.is_empty()
            && anchor_indices.iter().all(|&i| {
                let mw = tasks[i]
                    .problem
                    .checks
                    .iter()
                    .map(|r| r.weight())
                    .max()
                    .unwrap_or(0);
                mw > 0 && mw <= 6
            });
        if all_low_wt {
            let mut promoted_certs: Vec<Option<qedist_engine::protocols::CleanStripTaskCert>> =
                vec![None; tasks.len()];
            let mut promoted_wires: Vec<Option<Arc<(u8, Vec<u8>)>>> = vec![None; tasks.len()];
            let mut promoted_ids: Vec<Option<([u8; 32], [u8; 32])>> = vec![None; tasks.len()];
            let mut digest_buf: Vec<u8> = Vec::with_capacity(256);
            digest_buf.extend_from_slice(b"W36-AUTO-ORB-V2\0");
            digest_buf.extend_from_slice(&frontier_plan_sha256);
            digest_buf.extend_from_slice(b"ORDER:VH\0");
            let mut all_certified = true;
            for &t_idx in &anchor_indices {
                let task = &tasks[t_idx];
                let css_side = qedist_engine::protocols::css_side_for_sector(task.problem.sector);
                let probe_cfg = SolverConfig {
                    cutoff,
                    threads: args.threads,
                    time_limit_secs: (args.timeout_secs - total_start.elapsed().as_secs_f64())
                        .max(0.0),
                    node_cap: args.node_cap,
                    use_coset_pruning: args.use_coset_pruning,
                    use_parity_cutoff: args.use_parity_cutoff,
                    proposed_additions: args.proposed_additions,
                    fractional_mode: args.fractional_mode,
                    repair_depth: args.repair_depth,
                    even_repair_cap: args.even_repair_cap,
                    w6: base_w6_global,
                    force_isa: args.force_isa,
                    tier: tier_cfg.clone(),
                    css_side,
                    ..SolverConfig::default()
                };
                match qedist_engine::protocols::certify_cleanstrip_with_two_sector_orb(
                    &plan.inner,
                    &task.problem,
                    &probe_cfg,
                    cutoff,
                )? {
                    Some((cert, wire_bytes, id_v, id_h)) => {
                        digest_buf.extend_from_slice(&(t_idx as u32).to_le_bytes());
                        digest_buf.extend_from_slice(&cert.csr_sha256);
                        digest_buf.extend_from_slice(&cert.catalog_digest);
                        digest_buf.push(u8::from(cert.has_thin_split));
                        digest_buf.extend_from_slice(&id_v);
                        digest_buf.extend_from_slice(&id_h);
                        promoted_certs[t_idx] = Some(cert);
                        promoted_wires[t_idx] = Some(Arc::new((css_side, wire_bytes)));
                        promoted_ids[t_idx] = Some((id_v, id_h));
                    }
                    None => {
                        all_certified = false;
                        break;
                    }
                }
            }
            if all_certified {
                cleanstrip_mode = CleanStripSector::Auto;
                base_w6_global.w35_cleanstrip = true;
                base_w6_global.w35_orbit_parity = true;
                anchor_certs = promoted_certs;
                auto_orb_wires = promoted_wires;
                auto_orb_bank_ids = promoted_ids;
                frontier_plan_sha256 =
                    qedist_engine::prep_cache::w35_bounds_local_tile::sha256(&digest_buf);
                let mut p = plan.clone();
                p.inner = format!("{}+w35cleanstrip+w35orbitparity", plan.inner);
                auto_orb_plan_owned = Some(p);
            }
        }
    }

    let resume_loaded: Option<LoadedResumeArtifact> =
        if let Some(ref rp) = args.resume_frontier_path {
            let magic = peek_checkpoint_magic(rp)?;
            if magic == CLEANSTRIP_CKPT_MAGIC {
                if cleanstrip_mode == CleanStripSector::Off {
                    return Err(format!(
                        "checkpoint '{}' is a CleanStrip sector bundle (QDCSTR02); enable --w35-cleanstrip or --cleanstrip-sector auto|v|h|hthin|hrem",
                        rp.display()
                    ));
                }
                let bundle = load_cleanstrip_checkpoint_bundle_verified(rp)?;
                let rti = bundle.identity.task_index as usize;
                if rti >= tasks.len() {
                    return Err(format!(
                        "QDCSTR02 checkpoint '{}' task_index {rti} out of range (tasks.len() = {})",
                        rp.display(),
                        tasks.len()
                    ));
                }
                if cleanstrip_mode.is_resolved() {
                    if bundle.identity.resolved_sector != cleanstrip_mode.to_bridge_u8() {
                        return Err(format!(
                            "CleanStrip sector mismatch: checkpoint '{}' is sector {}, requested {}",
                            rp.display(),
                            bundle.identity.resolved_sector,
                            cleanstrip_mode.as_str()
                        ));
                    }
                } else if cleanstrip_mode == CleanStripSector::Auto {
                    let expected_mask = match bundle.identity.resolved_sector {
                        1 => 0u8,
                        2 => CLEANSTRIP_DONE_V,
                        3 => CLEANSTRIP_DONE_V,
                        4 => CLEANSTRIP_DONE_V | CLEANSTRIP_DONE_HTHIN,
                        other => {
                            return Err(format!(
                                "invalid QDCSTR02 resolved_sector={other} in '{}'",
                                rp.display()
                            ));
                        }
                    };
                    if bundle.identity.completed_mask != expected_mask {
                        return Err(format!(
                            "refusing auto resume of sector={} checkpoint '{}': completed_mask=0x{:02x} != expected 0x{:02x}",
                            bundle.identity.resolved_sector,
                            rp.display(),
                            bundle.identity.completed_mask,
                            expected_mask
                        ));
                    }
                }
                Some(LoadedResumeArtifact::CleanStripBundle {
                    task_index: rti,
                    bundle: Arc::new(bundle),
                })
            } else if magic == FRONTIER_V2_MAGIC {
                let ckpt_v2 = load_frontier_checkpoint_v2_verified(rp)?;
                let rti = ckpt_v2.binding.task_index as usize;
                if rti >= tasks.len() {
                    return Err(format!(
                        "frontier checkpoint '{}' task_index {rti} out of range (tasks.len() = {})",
                        rp.display(),
                        tasks.len()
                    ));
                }
                Some(LoadedResumeArtifact::LegacyV2 {
                    task_index: rti,
                    ckpt: Arc::new(ckpt_v2),
                })
            } else {
                return Err(format!(
                    "unrecognized frontier checkpoint magic in '{}' (expected QDFRNT02 or QDCSTR02)",
                    rp.display()
                ));
            }
        } else {
            None
        };

    let anchor_plan: &ProtocolPlan = auto_orb_plan_owned.as_ref().unwrap_or(plan);

    // Certify all anchor tasks once before executing any stripe tasks.
    // Fails fast when explicit `v|h` has zero/uncertified anchors (saving stripe CPU) AND avoids
    // false errors when resuming a post-anchor stripe checkpoint (`t_idx > anchor_idx`)!
    if cleanstrip_mode != CleanStripSector::Off && auto_orb_plan_owned.is_none() {
        let mut num_anchors = 0usize;
        let mut any_uncertified_anchor: Option<(usize, &str)> = None;
        for (t_idx, task) in tasks.iter().enumerate() {
            if task.problem.anchor_site > 0 {
                num_anchors += 1;
                let css_side = qedist_engine::protocols::css_side_for_sector(task.problem.sector);
                let mut probe_tier = tier_cfg.clone();
                if probe_tier.prep_cache_path.is_some() && tasks.len() > 1 {
                    let primary_idx = tasks
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, t)| t.problem.n)
                        .map(|(i, _)| i);
                    if primary_idx != Some(t_idx) {
                        probe_tier.prep_cache_path = None;
                    }
                }
                let probe_cfg = SolverConfig {
                    cutoff,
                    threads: args.threads,
                    time_limit_secs: (args.timeout_secs - total_start.elapsed().as_secs_f64()).max(0.0),
                    node_cap: args.node_cap,
                    use_coset_pruning: args.use_coset_pruning,
                    use_parity_cutoff: args.use_parity_cutoff,
                    proposed_additions: args.proposed_additions,
                    fractional_mode: args.fractional_mode,
                    repair_depth: args.repair_depth,
                    even_repair_cap: args.even_repair_cap,
                    w6: base_w6_global,
                    force_isa: args.force_isa,
                    tier: probe_tier,
                    css_side,
                    ..SolverConfig::default()
                };
                anchor_certs[t_idx] = certifier(&plan.inner, &task.problem, &probe_cfg)?;
                if anchor_certs[t_idx].is_none() && any_uncertified_anchor.is_none() {
                    any_uncertified_anchor = Some((t_idx, task.problem.label.as_str()));
                }
            }
        }
        if cleanstrip_mode.is_resolved() {
            if num_anchors == 0 {
                return Err(format!(
                    "requested CleanStrip sector '{}' could not be certified (no anchor task in plan); refusing to emit a sector exclusion",
                    cleanstrip_mode.as_str()
                ));
            }
            if let Some((u_idx, u_lbl)) = any_uncertified_anchor {
                return Err(format!(
                    "requested CleanStrip sector '{}' could not be certified on anchor task '{u_idx}:{u_lbl}'; refusing to emit a sector exclusion",
                    cleanstrip_mode.as_str()
                ));
            }
            if matches!(
                cleanstrip_mode,
                CleanStripSector::SubproblemHThin | CleanStripSector::SubproblemHRem
            ) {
                for (t_idx, task) in tasks.iter().enumerate() {
                    if task.problem.anchor_site > 0 {
                        if let Some(c) = anchor_certs[t_idx] {
                            if !c.has_thin_split {
                                return Err(format!(
                                    "requested CleanStrip 3-way sector '{}' could not certify thin H sub-split on anchor task '{}:{}'; refusing to emit a sector exclusion",
                                    cleanstrip_mode.as_str(),
                                    t_idx,
                                    task.problem.label
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // Before skipping earlier tasks or taking an early exit, verify the checkpoint against the
    // campaign, saved task matrix, protocol, requested and effective cutoffs, and strip partition.
    if let Some(ref rl) = resume_loaded {
        let rti = rl.task_index();
        let target_task = &tasks[rti];
        let mut val_tier_cfg = tier_cfg.clone();
        if val_tier_cfg.prep_cache_path.is_some() && tasks.len() > 1 {
            let primary_idx = tasks
                .iter()
                .enumerate()
                .max_by_key(|(_, t)| t.problem.n)
                .map(|(i, _)| i);
            if primary_idx != Some(rti) {
                val_tier_cfg.prep_cache_path = None;
            }
        }
        let target_css_side = qedist_engine::protocols::css_side_for_sector(target_task.problem.sector);
        let val_cfg = SolverConfig {
            cutoff,
            threads: args.threads,
            use_coset_pruning: args.use_coset_pruning,
            use_parity_cutoff: args.use_parity_cutoff,
            proposed_additions: args.proposed_additions,
            fractional_mode: args.fractional_mode,
            repair_depth: args.repair_depth,
            even_repair_cap: args.even_repair_cap,
            w6: base_w6_global,
            force_isa: args.force_isa,
            tier: val_tier_cfg,
            css_side: target_css_side,
            ..SolverConfig::default()
        };
        match rl {
            LoadedResumeArtifact::LegacyV2 { ckpt, .. } => {
                if anchor_certs[rti].is_some() {
                    return Err(format!(
                        "refusing to resume unbound legacy QDFRNT02 checkpoint into split CleanStrip anchor task '{}:{}'",
                        rti, target_task.problem.label
                    ));
                }
                let wc = qedist_engine::protocols::prepare_work_code_by_name(
                    &plan.inner,
                    &target_task.problem,
                    &val_cfg,
                )?;
                let expected_eff_w =
                    if args.use_parity_cutoff && wc.parity.even && (cutoff % 2 == 1) {
                        cutoff.saturating_sub(1)
                    } else {
                        cutoff
                    };
                let expected_sector_key = format!("{}:{}", rti, target_task.problem.label);
                let expected_binding =
                    qedist_engine::frontier_split::FrontierRunBinding::from_run(
                        &wc,
                        &expected_sector_key,
                        &plan.inner,
                        cutoff,
                        expected_eff_w,
                        frontier_plan_sha256,
                        &[],
                    )?;
                ckpt.binding.verify_compatible(&expected_binding)?;
            }
            LoadedResumeArtifact::CleanStripBundle { bundle, .. } => {
                let Some(cert) = anchor_certs[rti] else {
                    return Err(format!(
                        "QDCSTR02 checkpoint targets task '{}:{}' which is not a certified CleanStrip split anchor",
                        rti, target_task.problem.label
                    ));
                };
                let mut opts_cfg = val_cfg.clone();
                opts_cfg.css_side = cert.css_side;
                let options_sha256 = compute_solver_options_sha256(&opts_cfg);
                let expected_id = CleanStripCkptIdentity {
                    format_version: CLEANSTRIP_CKPT_VERSION,
                    resolved_sector: 1,
                    has_thin_split: cert.has_thin_split,
                    task_index: rti as u32,
                    css_side: cert.css_side,
                    anchor_site: target_task.problem.anchor_site as u32,
                    cutoff: cutoff as u32,
                    shard_chain: Vec::new(),
                    parent_shard_index: 0,
                    parent_shard_total: 1,
                    plan_sha256: frontier_plan_sha256,
                    csr_sha256: cert.csr_sha256,
                    catalog_digest: cert.catalog_digest,
                    options_sha256,
                    protocol_token: anchor_plan.inner.clone(),
                    completed_mask: 0,
                    completed_stats: None,
                };
                let req_sec = cleanstrip_mode
                    .is_resolved()
                    .then(|| cleanstrip_mode.to_bridge_u8());
                bundle
                    .identity
                    .verify_compatible(&expected_id, req_sec, None)?;
                let sec = CleanStripSector::from_bridge_u8(bundle.identity.resolved_sector)
                    .ok_or_else(|| {
                        format!(
                            "invalid QDCSTR02 resolved_sector={}",
                            bundle.identity.resolved_sector
                        )
                    })?;
                let wc = qedist_engine::protocols::prepare_work_code_by_name(
                    &anchor_plan.inner,
                    &target_task.problem,
                    &opts_cfg,
                )?;
                let expected_eff_w =
                    if args.use_parity_cutoff && wc.parity.even && (cutoff % 2 == 1) {
                        cutoff.saturating_sub(1)
                    } else {
                        cutoff
                    };
                let child_sector_key = format!(
                    "{}:{}:cleanstrip:{}",
                    rti,
                    target_task.problem.label,
                    sec.as_str()
                );
                let expected_inner =
                    qedist_engine::frontier_split::FrontierRunBinding::from_run(
                        &wc,
                        &child_sector_key,
                        &anchor_plan.inner,
                        cutoff,
                        expected_eff_w,
                        frontier_plan_sha256,
                        &[],
                    )?;
                bundle.inner.binding.verify_compatible(&expected_inner)?;
            }
        }
    }

    if let Some(chain_out) = shard_chain_out {
        chain_out.clear();
        if let Some(ref rl) = resume_loaded {
            for &(psi, pst) in rl.parent_shard_chain() {
                chain_out.push((psi as usize, pst as usize));
            }
        }
        if let (Some(si), Some(st)) = (args.shard_index, args.shard_total) {
            chain_out.push((si, st));
        }
    }

    // For a fresh, unsharded search over both sectors without sector exchange, try Z first
    // if its known physical witness is lighter. An exclusion still requires every task.
    let has_x_task = tasks.iter().any(|t| t.problem.sector == Sector::X);
    let has_z_task = tasks.iter().any(|t| t.problem.sector == Sector::Z);
    let enable_xz_reorder = has_x_task
        && has_z_task
        && exchange_binding.is_none()
        && resume_loaded.is_none()
        && args.resume_frontier_path.is_none()
        && args.frontier_ckpt_out.is_none()
        && args.frontier_ckpt_secs == 0
        && ckpt_arc.is_none()
        && args.shard_total.is_none_or(|st| st <= 1)
        && args.shard_index.is_none()
        && args.node_cap == u64::MAX
        && cleanstrip_mode == CleanStripSector::Off
        && anchor_certs.iter().all(|c| c.is_none());
    let task_order: Vec<usize> = if enable_xz_reorder && code.n <= 4096 {
        let ub_x = code
            .upper_witness(Sector::X)
            .map(|v| v.weight())
            .unwrap_or(usize::MAX);
        let ub_z = code
            .upper_witness(Sector::Z)
            .map(|v| v.weight())
            .unwrap_or(usize::MAX);
        execution.verified_upper = [ub_x, ub_z].into_iter().filter(|&w| w < usize::MAX).min();
        if ub_z < ub_x {
            let mut ord = Vec::with_capacity(tasks.len());
            for (i, t) in tasks.iter().enumerate() {
                if t.problem.sector == Sector::Z {
                    ord.push(i);
                }
            }
            for (i, t) in tasks.iter().enumerate() {
                if t.problem.sector != Sector::Z {
                    ord.push(i);
                }
            }
            ord
        } else {
            (0..tasks.len()).collect()
        }
    } else {
        (0..tasks.len()).collect()
    };

    for t_idx in task_order {
        let task = &tasks[t_idx];
        if let Some(ref rl) = resume_loaded {
            if t_idx < rl.task_index() {
                execution.inherited.push(task.problem.label.clone());
                continue;
            }
        }
        if ckpt_arc.is_some() && qedist_engine::checkpoint::eviction::requested() {
            execution.stop_reason = Some("interrupted");
            return Ok((
                SearchStatus::Incomplete,
                effective_cutoff,
                any_kernel_even,
                agg_stats,
                agg_completed_frontier,
                agg_total_frontier,
                best_witness,
            ));
        }
        let elapsed = total_start.elapsed().as_secs_f64();
        let remaining = (args.timeout_secs - elapsed).max(0.0);
        if remaining <= 0.0 {
            execution.stop_reason = Some("timeout");
            return Ok((
                SearchStatus::Incomplete,
                effective_cutoff,
                any_kernel_even,
                agg_stats,
                agg_completed_frontier,
                agg_total_frontier,
                best_witness,
            ));
        }

        // For fresh tasks after a resumed checkpoint task (`t_idx > rti`),
        // pass the ordered `shard_chain = parent.shard_chain + [(c_si, c_st)]` so `parallel.rs`
        // reproduces the parent's level-0 frontier and applies each shard slice sequentially!
        let mut eff_shard_chain: Vec<(usize, usize)> = Vec::new();
        if let Some(ref rl) = resume_loaded {
            if t_idx > rl.task_index() {
                for &(psi, pst) in rl.parent_shard_chain() {
                    eff_shard_chain.push((psi as usize, pst as usize));
                }
                if let (Some(c_si), Some(c_st)) = (args.shard_index, args.shard_total) {
                    if c_st > 1 {
                        eff_shard_chain.push((c_si, c_st));
                    }
                }
            }
        }
        // Multi-sector guard: attach `prep_cache_path` ONLY to the primary
        // (largest) sector task matching the `--prep-only` artifact so secondary sectors / tiny
        // A5 stripes never fail on a primary-sector fingerprint mismatch.
        let primary_task_idx = tasks
            .iter()
            .enumerate()
            .max_by_key(|(_, t)| t.problem.n)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut task_tier_cfg = tier_cfg.clone();
        if task_tier_cfg.prep_cache_path.is_some() && tasks.len() > 1 {
            if primary_task_idx != t_idx {
                task_tier_cfg.prep_cache_path = None;
            }
        }

        let base_w6 = base_w6_global;
        let css_side = qedist_engine::protocols::css_side_for_sector(task.problem.sector);

        // Keep the anchor/stripe task order and IDs. Only certified anchor tasks can be split.
        let anchor_cert = anchor_certs[t_idx];

        if let Some(cert) = anchor_cert {
            // Reject legacy unbound QDFRNT02 resume on a split CleanStrip anchor.
            if matches!(
                &resume_loaded,
                Some(LoadedResumeArtifact::LegacyV2 { task_index, .. }) if *task_index == t_idx
            ) {
                return Err(format!(
                    "refusing to resume unbound legacy QDFRNT02 checkpoint into split CleanStrip anchor task '{}:{}'",
                    t_idx, task.problem.label
                ));
            }
            let base_opts_cfg = SolverConfig {
                cutoff,
                use_coset_pruning: args.use_coset_pruning,
                use_parity_cutoff: args.use_parity_cutoff,
                proposed_additions: args.proposed_additions,
                fractional_mode: args.fractional_mode,
                repair_depth: args.repair_depth,
                even_repair_cap: args.even_repair_cap,
                tier: task_tier_cfg.clone(),
                css_side: cert.css_side,
                ..SolverConfig::default()
            };
            let options_sha256 = compute_solver_options_sha256(&base_opts_cfg);
            let expected_id = CleanStripCkptIdentity {
                format_version: CLEANSTRIP_CKPT_VERSION,
                resolved_sector: 1,
                has_thin_split: cert.has_thin_split,
                task_index: t_idx as u32,
                css_side: cert.css_side,
                anchor_site: task.problem.anchor_site as u32,
                cutoff: cutoff as u32,
                shard_chain: Vec::new(),
                parent_shard_index: 0,
                parent_shard_total: 1,
                plan_sha256: frontier_plan_sha256,
                csr_sha256: cert.csr_sha256,
                catalog_digest: cert.catalog_digest,
                options_sha256,
                protocol_token: anchor_plan.inner.clone(),
                completed_mask: 0,
                completed_stats: None,
            };

            let mut prior_completed_mask = 0u8;
            let mut prior_completed_stats: Option<SolverStats> = None;
            let mut resumed_bundle_for_task: Option<
                Arc<qedist_engine::frontier_split::CleanStripCheckpointBundle>,
            > = None;
            if let Some(LoadedResumeArtifact::CleanStripBundle { task_index, bundle }) =
                &resume_loaded
            {
                if *task_index == t_idx {
                    let req_sec = cleanstrip_mode
                        .is_resolved()
                        .then(|| cleanstrip_mode.to_bridge_u8());
                    bundle
                        .identity
                        .verify_compatible(&expected_id, req_sec, None)?;
                    prior_completed_mask = bundle.identity.completed_mask;
                    prior_completed_stats = bundle.identity.completed_stats;
                    resumed_bundle_for_task = Some(Arc::clone(bundle));
                }
            }

            let children: Vec<CleanStripSector> = match cleanstrip_mode {
                CleanStripSector::Auto => {
                    // Auto starts with two sectors, V and H. A resumed three-way checkpoint
                    // retains its HThin/HRem partition.
                    let use_three_way = cert.has_thin_split
                        && resumed_bundle_for_task.as_ref().is_some_and(|b| {
                            b.identity.resolved_sector == 3 || b.identity.resolved_sector == 4
                        });
                    let full_order: Vec<CleanStripSector> = if use_three_way {
                        vec![
                            CleanStripSector::SubproblemV,
                            CleanStripSector::SubproblemHThin,
                            CleanStripSector::SubproblemHRem,
                        ]
                    } else {
                        vec![CleanStripSector::SubproblemV, CleanStripSector::SubproblemH]
                    };
                    if let Some(ref b) = resumed_bundle_for_task {
                        let start_idx = full_order
                            .iter()
                            .position(|s| s.to_bridge_u8() == b.identity.resolved_sector)
                            .ok_or_else(|| {
                                format!(
                                    "QDCSTR02 resolved_sector={} not in auto schedule (has_thin_split={})",
                                    b.identity.resolved_sector, cert.has_thin_split
                                )
                            })?;
                        // Completed earlier children were already validated in `completed_mask`;
                        // skip them without double-counting `completed_stats`!
                        full_order[start_idx..].to_vec()
                    } else {
                        full_order
                    }
                }
                s if s.is_resolved() => vec![s],
                CleanStripSector::Off => unreachable!(),
                _ => unreachable!(),
            };

            let single_child = children.len() == 1;
            for sec in children {
                if ckpt_arc.is_some() && qedist_engine::checkpoint::eviction::requested() {
                    execution.stop_reason = Some("interrupted");
                    return Ok((
                        SearchStatus::Incomplete,
                        effective_cutoff,
                        any_kernel_even,
                        agg_stats,
                        agg_completed_frontier,
                        agg_total_frontier,
                        best_witness,
                    ));
                }
                let child_remaining = (args.timeout_secs - total_start.elapsed().as_secs_f64()).max(0.0);
                if child_remaining <= 0.0 {
                    execution.stop_reason = Some("timeout");
                    return Ok((
                        SearchStatus::Incomplete,
                        effective_cutoff,
                        any_kernel_even,
                        agg_stats,
                        agg_completed_frontier,
                        agg_total_frontier,
                        best_witness,
                    ));
                }

                let child_sector_key =
                    format!("{}:{}:cleanstrip:{}", t_idx, task.problem.label, sec.as_str());
                let ckpt_handle = ckpt_arc.as_ref().map(|db| CheckpointHandle {
                    db: Arc::clone(db),
                    sector_key: child_sector_key.clone(),
                    protocol_token: anchor_plan.inner.clone(),
                });

                let resuming_this_child = resumed_bundle_for_task
                    .as_ref()
                    .is_some_and(|b| b.identity.resolved_sector == sec.to_bridge_u8());
                let child_resume_inner = if resuming_this_child {
                    resumed_bundle_for_task
                        .as_ref()
                        .map(|b| Arc::new(b.inner.clone()))
                } else {
                    None
                };
                let child_shard_chain: Vec<(usize, usize)> = if resuming_this_child {
                    Vec::new()
                } else if let Some(ref b) = resumed_bundle_for_task {
                    // Fresh subsequent child after a resumed sibling (`V -> H`, `V -> HThin -> HRem`,
                    // or `HThin -> HRem`): inherit parent shard chain + current child shard!
                    let mut ch: Vec<(usize, usize)> = b
                        .identity
                        .shard_chain
                        .iter()
                        .map(|&(si, st)| (si as usize, st as usize))
                        .collect();
                    if let (Some(c_si), Some(c_st)) = (args.shard_index, args.shard_total) {
                        if c_st > 1 {
                            ch.push((c_si, c_st));
                        }
                    }
                    ch
                } else {
                    eff_shard_chain.clone()
                };

                let stage_guard = if args.frontier_ckpt_secs > 0 {
                    let out_target = args.frontier_ckpt_out.as_ref().ok_or(
                        "--frontier-ckpt-secs requires --frontier-ckpt-out",
                    )?;
                    StagingFileGuard(Some(create_staging_ckpt_path(out_target, sec)))
                } else {
                    StagingFileGuard(None)
                };

                // Subtract elapsed wall seconds across V -> H so `--frontier-ckpt-secs`
                // fires before `--timeout` even when V consumes a large fraction of the wall budget!
                let child_frontier_ckpt_secs = if args.frontier_ckpt_secs > 0 {
                    args.frontier_ckpt_secs
                        .saturating_sub(total_start.elapsed().as_secs())
                        .max(1)
                } else {
                    0
                };
                let child_cfg = SolverConfig {
                    cutoff,
                    threads: args.threads,
                    time_limit_secs: child_remaining,
                    node_cap: args.node_cap,
                    use_coset_pruning: args.use_coset_pruning,
                    use_parity_cutoff: args.use_parity_cutoff,
                    proposed_additions: args.proposed_additions,
                    fractional_mode: args.fractional_mode,
                    repair_depth: args.repair_depth,
                    even_repair_cap: args.even_repair_cap,
                    w6: base_w6,
                    force_isa: args.force_isa,
                    shard_index: args.shard_index,
                    shard_total: args.shard_total,
                    heartbeat_secs: args.heartbeat_secs,
                    checkpoint: ckpt_handle,
                    tier: task_tier_cfg.clone(),
                    frontier_ckpt_secs: child_frontier_ckpt_secs,
                    frontier_ckpt_out: stage_guard.0.clone(),
                    resume_frontier_path: None,
                    resume_frontier_loaded: child_resume_inner,
                    shard_chain: child_shard_chain,
                    frontier_plan_sha256,
                    frontier_sector_key: child_sector_key,
                    frontier_protocol_token: anchor_plan.inner.clone(),
                    css_side: cert.css_side,
                    certified_exclusion_floor: None,
                    cleanstrip_sector: sec,
                    dump_s18_survivors: if single_child
                        || sec == CleanStripSector::SubproblemH
                    {
                        args.dump_s18_survivors.clone()
                    } else {
                        None
                    },
                    dump_s18_max: args.dump_s18_max,
                    auto_orbit_parity_wire: auto_orb_wires[t_idx].clone(),
                    auto_orbit_parity_bank_ids: auto_orb_bank_ids[t_idx],
                    ..SolverConfig::default()
                };

                if execution.started.last() != Some(&task.problem.label) {
                    execution.started.push(task.problem.label.clone());
                }
                let res = solve_one_task(task, anchor_plan, &child_cfg)?;
                execution.stop_reason = res.stop_reason;
                execution.checkpoint_remaining_tasks = res.checkpoint_remaining_tasks;
                agg_stats.merge(&res.stats);
                agg_completed_frontier += res.completed_frontier_tasks;
                agg_total_frontier += res.total_frontier_tasks;
                effective_cutoff = effective_cutoff.min(res.effective_cutoff);
                any_kernel_even |= res.kernel_even;

                match res.status {
                    SearchStatus::Witness => {
                        let w = res
                            .witness
                            .ok_or("internal error: Witness status with no witness")?;
                        best_witness = Some(lift_and_verify_witness(orig_code, task, &w, cutoff)?);
                        return Ok((
                            SearchStatus::Witness,
                            res.effective_cutoff,
                            any_kernel_even,
                            agg_stats,
                            agg_completed_frontier,
                            agg_total_frontier,
                            best_witness,
                        ));
                    }
                    SearchStatus::Incomplete => {
                        return Ok((
                            SearchStatus::Incomplete,
                            effective_cutoff,
                            any_kernel_even,
                            agg_stats,
                            agg_completed_frontier,
                            agg_total_frontier,
                            None,
                        ));
                    }
                    SearchStatus::Checkpointed => {
                        let stage_path = stage_guard
                            .0
                            .as_ref()
                            .ok_or("internal error: Checkpointed with no staging path")?;
                        let out_target = args
                            .frontier_ckpt_out
                            .as_ref()
                            .ok_or("internal error: Checkpointed with no --frontier-ckpt-out")?;
                        let raw_inner = std::fs::read(stage_path).map_err(|e| {
                            format!(
                                "failed to read staged inner QDFRNT02 '{}': {e}",
                                stage_path.display()
                            )
                        })?;
                        let inner_parsed = parse_frontier_checkpoint_v2_verified(
                            &raw_inner,
                            &stage_path.display().to_string(),
                        )?;
                        let out_id = CleanStripCkptIdentity {
                            resolved_sector: sec.to_bridge_u8(),
                            has_thin_split: cert.has_thin_split,
                            shard_chain: inner_parsed.binding.shard_chain.clone(),
                            parent_shard_index: inner_parsed.binding.parent_shard_index,
                            parent_shard_total: inner_parsed.binding.parent_shard_total,
                            completed_mask: prior_completed_mask,
                            completed_stats: prior_completed_stats,
                            ..expected_id.clone()
                        };
                        write_cleanstrip_checkpoint_bundle_atomic(out_target, &out_id, &raw_inner)?;
                        return Ok((
                            SearchStatus::Checkpointed,
                            effective_cutoff,
                            any_kernel_even,
                            agg_stats,
                            agg_completed_frontier,
                            agg_total_frontier,
                            None,
                        ));
                    }
                    SearchStatus::Excluded => {
                        let done_bit = match sec {
                            CleanStripSector::SubproblemV => CLEANSTRIP_DONE_V,
                            CleanStripSector::SubproblemHThin => CLEANSTRIP_DONE_HTHIN,
                            _ => 0,
                        };
                        if done_bit != 0 {
                            prior_completed_mask |= done_bit;
                            prior_completed_stats
                                .get_or_insert_with(SolverStats::default)
                                .merge(&res.stats);
                        }
                    }
                }
            }
            execution.completed.push(task.problem.label.clone());
            continue;
        }

        // Non-split task (ordinary stripe or `auto` fallback on uncertified anchor):
        if matches!(
            &resume_loaded,
            Some(LoadedResumeArtifact::CleanStripBundle { task_index, .. }) if *task_index == t_idx
        ) {
            return Err(format!(
                "QDCSTR02 checkpoint targets task '{}:{}' which is not a certified CleanStrip split anchor",
                t_idx, task.problem.label
            ));
        }

        let sector_key = format!("{}:{}", t_idx, task.problem.label);
        let ckpt_handle = ckpt_arc.as_ref().map(|db| CheckpointHandle {
            db: Arc::clone(db),
            sector_key: sector_key.clone(),
            protocol_token: plan.inner.clone(),
        });

        let task_frontier_ckpt_secs = if args.frontier_ckpt_secs > 0 {
            args.frontier_ckpt_secs
                .saturating_sub(total_start.elapsed().as_secs())
                .max(1)
        } else {
            0
        };
        let solver_cfg = SolverConfig {
            cutoff,
            threads: args.threads,
            time_limit_secs: remaining,
            node_cap: args.node_cap,
            use_coset_pruning: args.use_coset_pruning,
            use_parity_cutoff: args.use_parity_cutoff,
            proposed_additions: args.proposed_additions,
            fractional_mode: args.fractional_mode,
            repair_depth: args.repair_depth,
            even_repair_cap: args.even_repair_cap,
            w6: base_w6,
            force_isa: args.force_isa,
            shard_index: args.shard_index,
            shard_total: args.shard_total,
            heartbeat_secs: args.heartbeat_secs,
            checkpoint: ckpt_handle,
            tier: task_tier_cfg,
            frontier_ckpt_secs: task_frontier_ckpt_secs,
            frontier_ckpt_out: args.frontier_ckpt_out.clone(),
            resume_frontier_path: None,
            resume_frontier_loaded: match &resume_loaded {
                Some(LoadedResumeArtifact::LegacyV2 { task_index, ckpt })
                    if *task_index == t_idx =>
                {
                    Some(Arc::clone(ckpt))
                }
                _ => None,
            },
            shard_chain: eff_shard_chain,
            frontier_plan_sha256,
            frontier_sector_key: sector_key,
            frontier_protocol_token: plan.inner.clone(),
            css_side,
            certified_exclusion_floor: certified_floors[css_side as usize],
            cleanstrip_sector: CleanStripSector::Off,
            dump_s18_survivors: if t_idx == primary_task_idx {
                args.dump_s18_survivors.clone()
            } else {
                None
            },
            dump_s18_max: args.dump_s18_max,
            ..SolverConfig::default()
        };

        execution.started.push(task.problem.label.clone());
        let res = solve_one_task(task, plan, &solver_cfg)?;
        execution.stop_reason = res.stop_reason;
        execution.checkpoint_remaining_tasks = res.checkpoint_remaining_tasks;
        agg_stats.merge(&res.stats);
        agg_completed_frontier += res.completed_frontier_tasks;
        agg_total_frontier += res.total_frontier_tasks;
        effective_cutoff = effective_cutoff.min(res.effective_cutoff);
        any_kernel_even |= res.kernel_even;

        match res.status {
            SearchStatus::Witness => {
                let w = res
                    .witness
                    .ok_or("internal error: Witness status with no witness")?;
                best_witness = Some(lift_and_verify_witness(orig_code, task, &w, cutoff)?);
                return Ok((
                    SearchStatus::Witness,
                    res.effective_cutoff,
                    any_kernel_even,
                    agg_stats,
                    agg_completed_frontier,
                    agg_total_frontier,
                    best_witness,
                ));
            }
            SearchStatus::Incomplete => {
                return Ok((
                    SearchStatus::Incomplete,
                    effective_cutoff,
                    any_kernel_even,
                    agg_stats,
                    agg_completed_frontier,
                    agg_total_frontier,
                    None,
                ));
            }
            SearchStatus::Checkpointed => {
                return Ok((
                    SearchStatus::Checkpointed,
                    effective_cutoff,
                    any_kernel_even,
                    agg_stats,
                    agg_completed_frontier,
                    agg_total_frontier,
                    None,
                ));
            }
            SearchStatus::Excluded => {
                execution.completed.push(task.problem.label.clone());
                if let Some(floor) = res.certified_exclusion_floor() {
                    let css_side = floor.css_side();
                    if (css_side as usize) < certified_floors.len()
                        && tasks
                            .iter()
                            .filter(|t| t.problem.sector == task.problem.sector)
                            .count()
                            == 1
                    {
                        certified_floors[css_side as usize] = Some(floor);
                    }
                }
            }
        }
    }

    Ok((
        SearchStatus::Excluded,
        effective_cutoff,
        any_kernel_even,
        agg_stats,
        agg_completed_frontier,
        agg_total_frontier,
        None,
    ))
}

fn parse_witness_spec(spec: &str, n: usize) -> Result<Vec<usize>, String> {
    let raw = if let Some(path) = spec.strip_prefix('@') {
        std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read --trace-witness file '{path}': {e}"))?
    } else if Path::new(spec).is_file() {
        std::fs::read_to_string(spec)
            .map_err(|e| format!("failed to read --trace-witness file '{spec}': {e}"))?
    } else {
        spec.to_string()
    };
    let mut out = Vec::new();
    for tok in raw.split(|c: char| c == ',' || c == '[' || c == ']' || c.is_whitespace()) {
        if tok.is_empty() {
            continue;
        }
        let q: usize = tok
            .parse()
            .map_err(|_| format!("invalid witness index '{tok}' in --trace-witness"))?;
        if q >= n {
            return Err(format!("witness index {q} >= n ({n})"));
        }
        out.push(q);
    }
    if out.is_empty() {
        return Err("--trace-witness support is empty".into());
    }
    out.sort_unstable();
    let before = out.len();
    out.dedup();
    if out.len() != before {
        return Err("--trace-witness support contains duplicate qubit indices".into());
    }
    Ok(out)
}

/// Read process `(user_s, sys_s)` from Linux `/proc/self/stat` (zero-dependency, static-musl safe).
fn read_proc_cpu_times() -> Option<(f64, f64)> {
    parse_proc_cpu_times(&std::fs::read_to_string("/proc/self/stat").ok()?)
}

fn parse_proc_cpu_times(stat: &str) -> Option<(f64, f64)> {
    // The command name is parenthesized and can itself contain spaces and ')'.
    let (_, fields) = stat.rsplit_once(')')?;
    let mut fields = fields.split_whitespace();
    let user_ticks = fields.nth(11)?.parse::<u64>().ok()?;
    let sys_ticks = fields.next()?.parse::<u64>().ok()?;
    // Linux x86_64/aarch64 kernel ABI USER_HZ == 100 ticks/sec.
    Some((user_ticks as f64 / 100.0, sys_ticks as f64 / 100.0))
}

fn elapsed_cpu_times(start: Option<(f64, f64)>, end: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let ((u0, s0), (u1, s1)) = start.zip(end)?;
    (u1 >= u0 && s1 >= s0).then_some((u1 - u0, s1 - s0))
}

/// Read host CPU model string from Linux `/proc/cpuinfo` (zero-dependency, static-musl safe).
fn read_cpu_model() -> String {
    if let Ok(s) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, val)) = rest.split_once(':') {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_string();
                    }
                }
            }
        }
    }
    "unknown".to_string()
}

fn run_certify(args: CertifyArgs) -> Result<ExitCode, String> {
    let total_start = Instant::now();
    let cpu_start = read_proc_cpu_times();
    let (orig_code, code_name) = load_code(&args)?;
    if orig_code.k == 0 {
        return Err("code has k=0; nontrivial logical distance is undefined".into());
    }
    let use_symmetry = !matches!(
        args.symmetry.to_ascii_lowercase().as_str(),
        "none" | "off" | "false"
    );
    let plan = parse_protocol_plan(&args.protocol, &args.symmetry, use_symmetry);

    // Protocol A2 (automatic Tanner-graph automorphism & sector-exchange discovery).
    // Strictly bypassed under `--no-symmetry` or when `A5b` HGP Künneth solves directly.
    let prof_is_lp = matches!(
        args.profile.trim().to_ascii_lowercase().as_str(),
        "lp" | "lpblocks8192"
    );
    // Accept a CSS basis change only after verifying equality of both row spaces.
    // Validate witnesses against the input code and bind the transformation to the checkpoint.
    let (mut code, basis_transform_meta) = if !prof_is_lp {
        basis_canon::canonicalize_css_basis(&orig_code)
    } else {
        (orig_code.clone(), None)
    };
    let basis_transform_tag: &str = basis_transform_meta
        .as_ref()
        .map(|m| m.tag)
        .unwrap_or("NONE");
    let cleanstrip_mode_pre = resolve_cleanstrip_mode(&args, &plan.inner);
    let raw_requested_sectors = match args.sector.trim().to_ascii_lowercase().as_str() {
        "z" => vec![Sector::Z],
        "x" => vec![Sector::X],
        "both" | "auto" => vec![Sector::X, Sector::Z],
        other => {
            return Err(format!(
                "unknown sector '{other}', expected z, x, both, or auto"
            ))
        }
    };
    // Try a bound from disjoint dual logicals when the search covers the required scope.
    let allow_am3a = !args.prep_only
        && args.trace_witness.is_none()
        && args.resume_frontier_path.is_none()
        && args.checkpoint_path.is_none()
        && args.frontier_ckpt_secs == 0
        && args.shard_total.is_none()
        && args.node_cap == u64::MAX
        && !cleanstrip_mode_pre.is_resolved()
        && !prof_is_lp;

    let mut am3a_cert_x: Option<DisjointDualLowerBoundCert> = None;
    let mut am3a_cert_z: Option<DisjointDualLowerBoundCert> = None;
    if allow_am3a {
        if let Some(w) = args.cutoff {
            if w == 0 {
                return Err("--cutoff must be >= 1".into());
            }
        }
        for &s in &raw_requested_sectors {
            let cert = discover_disjoint_dual_lower_bound(&code, s);
            match s {
                Sector::X => am3a_cert_x = cert,
                Sector::Z => am3a_cert_z = cert,
            }
        }
        // If single-sector request certified `lb <= cutoff` (or `--exact`), also check the opposite
        // sector because its dual representatives are verified physical witnesses in the requested sector!
        if raw_requested_sectors.len() == 1 {
            let s = raw_requested_sectors[0];
            let have_s_cert = match s {
                Sector::X => am3a_cert_x.as_ref(),
                Sector::Z => am3a_cert_z.as_ref(),
            };
            let want_opp_witness = have_s_cert.is_some_and(|c| {
                args.cutoff.map_or(true, |w| w >= c.lower_bound)
            });
            if want_opp_witness {
                let opp = opposite_sector(s);
                let cert = discover_disjoint_dual_lower_bound(&code, opp);
                match opp {
                    Sector::X => am3a_cert_x = cert,
                    Sector::Z => am3a_cert_z = cert,
                }
            }
        }
    }

    fn am3a_cert_for<'a>(
        s: Sector,
        cx: &'a Option<DisjointDualLowerBoundCert>,
        cz: &'a Option<DisjointDualLowerBoundCert>,
    ) -> Option<&'a DisjointDualLowerBoundCert> {
        match s {
            Sector::X => cx.as_ref(),
            Sector::Z => cz.as_ref(),
        }
    }
    let am3a_pick_best_wit = |allowed: &[Sector],
                              cx: &Option<DisjointDualLowerBoundCert>,
                              cz: &Option<DisjointDualLowerBoundCert>|
     -> Option<(Vec<usize>, Sector)> {
        let mut best: Option<(Vec<usize>, Sector)> = None;
        for cert in cx.iter().chain(cz.iter()) {
            if !allowed.contains(&cert.dual_sector) {
                continue;
            }
            if !orig_code.verify_witness_support(&cert.min_dual_witness, cert.dual_sector) {
                continue;
            }
            let better = best.as_ref().map_or(true, |(b_sup, _)| {
                cert.min_dual_witness.len() < b_sup.len()
            });
            if better {
                best = Some((cert.min_dual_witness.clone(), cert.dual_sector));
            }
        }
        best
    };

    let am3a_lb_all_req: Option<usize> = if allow_am3a
        && raw_requested_sectors
            .iter()
            .all(|&s| am3a_cert_for(s, &am3a_cert_x, &am3a_cert_z).is_some())
    {
        raw_requested_sectors
            .iter()
            .filter_map(|&s| am3a_cert_for(s, &am3a_cert_x, &am3a_cert_z).map(|c| c.lower_bound))
            .min()
    } else {
        None
    };
    let am3a_best_wit_req = am3a_pick_best_wit(&raw_requested_sectors, &am3a_cert_x, &am3a_cert_z);
    let mut am3a_direct_closure: Option<(
        usize,
        SearchStatus,
        usize,
        Option<(Vec<usize>, Sector)>,
        Option<usize>,
    )> = if allow_am3a {
        if let Some(w) = args.cutoff {
            if am3a_lb_all_req.is_some_and(|lb| lb > w) {
                Some((w, SearchStatus::Excluded, w, None, am3a_lb_all_req))
            } else if let Some((sup, sec)) = am3a_best_wit_req.as_ref() {
                if sup.len() <= w {
                    Some((
                        w,
                        SearchStatus::Witness,
                        w,
                        Some((sup.clone(), *sec)),
                        am3a_lb_all_req,
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        } else if let (Some(lb), Some((sup, sec))) = (am3a_lb_all_req, am3a_best_wit_req.as_ref()) {
            if sup.len() == lb {
                Some((
                    lb,
                    SearchStatus::Witness,
                    lb,
                    Some((sup.clone(), *sec)),
                    Some(lb),
                ))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let skip_a2_for_hgp = plan.enable_a5 && !prof_is_lp && detect_hgp(&code).is_some();
    let parsed_w6 = W6Flags::from_protocol_token(&plan.inner);
    let w20_c1_opt = parsed_w6.as_ref().is_some_and(|f| f.w20_c1_opt);
    let w27_p3b_wide = parsed_w6.as_ref().is_some_and(|f| f.w27_p1_wide);
    let w26_sym_canon = plan.enable_a2
        && use_symmetry
        && parsed_w6.as_ref().is_some_and(|f| f.w26_sym_canon);
    let clock_free_sym = w26_sym_canon
        || w27_p3b_wide
        || args.shard_total.is_some()
        || args.checkpoint_path.is_some()
        || args.frontier_ckpt_secs > 0
        || args.resume_frontier_path.is_some();
    if am3a_direct_closure.is_none() && plan.enable_a2 && use_symmetry && !skip_a2_for_hgp {
        let want_exchange = matches!(
            args.sector.trim().to_ascii_lowercase().as_str(),
            "both" | "auto"
        );
        let mut auto_cfg = adaptive_auto_config(&code, want_exchange);
        auto_cfg.clock_free = clock_free_sym;
        if let Some(ref flags) = parsed_w6 {
            auto_cfg.w26_sym_canon = flags.w26_sym_canon;
            // Allow additional symmetry refinement when a small code has no supplied generators.
            if flags.w18_r1_sbp
                && code.cyclic_period <= 1
                && code.symmetry_generators.is_empty()
            {
                auto_cfg.max_time_ms = auto_cfg.max_time_ms.max(150);
                auto_cfg.max_refine_nodes = auto_cfg.max_refine_nodes.max(4096);
            }
        }
        let disc = discover_symmetries(&code, auto_cfg);
        let gens = if prof_is_lp {
            filter_lp_block_generators(&code, &disc.generators)
        } else {
            disc.generators
        };
        code.symmetry_generators = gens;
        code.sector_exchange = disc.sector_exchange;
        code.sector_exchange_cert = disc.sector_exchange_cert;
    }

    let (sectors, exchange_binding) = if am3a_direct_closure.is_some() {
        (raw_requested_sectors.clone(), None)
    } else {
        resolve_sectors_with_exchange(&code, &args.sector, use_symmetry)?
    };
    let am3a_lb_effective: Option<usize> = if allow_am3a
        && sectors
            .iter()
            .all(|&s| am3a_cert_for(s, &am3a_cert_x, &am3a_cert_z).is_some())
    {
        sectors
            .iter()
            .filter_map(|&s| am3a_cert_for(s, &am3a_cert_x, &am3a_cert_z).map(|c| c.lower_bound))
            .min()
    } else {
        am3a_lb_all_req
    };
    // Post-exchange AM3a closure check (e.g. `AM1` collapsed `both -> [Z]` and `Z` has certified LB).
    if am3a_direct_closure.is_none() && allow_am3a {
        if let Some(w) = args.cutoff {
            if am3a_lb_effective.is_some_and(|lb| lb > w) {
                am3a_direct_closure = Some((w, SearchStatus::Excluded, w, None, am3a_lb_effective));
            }
        } else if let (Some(lb), Some(ref eb)) = (am3a_lb_effective, &exchange_binding) {
            if let Some(cert) = am3a_cert_for(eb.solved_sector, &am3a_cert_x, &am3a_cert_z) {
                let rev_dir = match eb.direction {
                    qedist_core::ExchangeDirection::Forward => {
                        qedist_core::ExchangeDirection::Inverse
                    }
                    qedist_core::ExchangeDirection::Inverse => {
                        qedist_core::ExchangeDirection::Forward
                    }
                };
                if cert.min_dual_witness.len() == lb {
                    if let Ok((mapped, to_sec)) = qedist_core::transfer_witness_via_exchange(
                        &code,
                        &eb.cert,
                        &cert.min_dual_witness,
                        cert.dual_sector,
                        rev_dir,
                    ) {
                        if to_sec == eb.solved_sector && mapped.len() == lb {
                            am3a_direct_closure = Some((
                                lb,
                                SearchStatus::Witness,
                                lb,
                                Some((mapped, to_sec)),
                                Some(lb),
                            ));
                        }
                    }
                }
            }
        }
    }
    let active_sectors: Vec<Sector> = if am3a_direct_closure.is_some() {
        Vec::new()
    } else if let Some(w) = args.cutoff {
        sectors
            .iter()
            .copied()
            .filter(|&s| {
                !am3a_cert_for(s, &am3a_cert_x, &am3a_cert_z)
                    .is_some_and(|c| c.lower_bound > w)
            })
            .collect()
    } else {
        sectors.clone()
    };

    // `w30-auto`: resolve structural class before `build_tasks` so bare `w30-auto`
    // enables `w29_a5_highdeg`/`w29_bb_canon` (`+bbc+bbc2`) identically to `protocols/mod.rs`.
    let resolved_w6 = if parsed_w6.as_ref().is_some_and(|f| f.w30_auto) {
        let checks = match sectors.first().copied().unwrap_or(Sector::Z) {
            Sector::Z => &code.hx,
            Sector::X => &code.hz,
        };
        let facts = qedist_engine::w6_flags::W30AutoFacts::from_bitvecs(code.n, checks);
        let norm = plan.inner.trim().to_ascii_lowercase();
        W6Flags::w30_auto_resolve(&norm, Some(facts), args.cutoff.unwrap_or(0)).or(parsed_w6)
    } else {
        parsed_w6
    };
    let w28_sym_fast = resolved_w6.as_ref().is_some_and(|f| f.w28_sym_fast);
    let w29_a5_highdeg = resolved_w6.as_ref().is_some_and(|f| f.w29_a5_highdeg);
    let w29_bb_canon = resolved_w6.as_ref().is_some_and(|f| f.w29_bb_canon);
    let tasks = if am3a_direct_closure.is_some() {
        Vec::new()
    } else {
        build_tasks(
            &code,
            &active_sectors,
            &args.profile,
            use_symmetry,
            plan.enable_a5,
            w20_c1_opt,
            w27_p3b_wide,
            w26_sym_canon,
            clock_free_sym,
            w28_sym_fast,
            w29_a5_highdeg,
            w29_bb_canon,
        )?
    };

    let isa = qedist_engine::simd::resolve_isa_level(args.force_isa)?;

    // === W35-TIER: `--prep-only` & `--prep-cache` validation (zero work when unused!) ===
    let primary_fp: Option<CodeFingerprint> = if args.prep_only || args.prep_cache_path.is_some() {
        tasks
            .iter()
            .max_by_key(|t| t.problem.n)
            .map(|t| CodeFingerprint::from_sector_problem(&t.problem))
    } else {
        None
    };
    if args.prep_only {
        let path = args
            .prep_cache_path
            .as_ref()
            .ok_or("--prep-only requires --prep-cache <path>")?;
        let primary = tasks
            .iter()
            .max_by_key(|t| t.problem.n)
            .ok_or("no sector tasks available for --prep-only")?;
        let prep_tier_lvl = match args.tier_mode {
            TierMode::Force(lvl) => lvl,
            TierMode::Auto | TierMode::Off => TierLevel::Tier1,
        };
        let prep_tier = match prep_tier_lvl {
            TierLevel::Tier0 => qedist_engine::prep_cache::PrepTier::Tier0,
            TierLevel::Tier1 => qedist_engine::prep_cache::PrepTier::Tier1,
            TierLevel::Tier2 => qedist_engine::prep_cache::PrepTier::Tier2,
        };
        if args.prep_ram_mib == 0 {
            return Err("--prep-only requires RAM budget >= 1 MiB (--prep-ram-gib / --ram-budget-mb)".into());
        }
        let mut prep_solver_cfg = SolverConfig {
            cutoff: args.cutoff.unwrap_or(0),
            use_coset_pruning: args.use_coset_pruning,
            use_parity_cutoff: args.use_parity_cutoff,
            w6: W6Flags::from_protocol_token(&plan.inner).unwrap_or_default(),
            css_side: qedist_engine::protocols::css_side_for_sector(primary.problem.sector),
            ..SolverConfig::default()
        };
        prep_solver_cfg.tier.resolved_tier = prep_tier_lvl;
        let csr = qedist_engine::protocols::prepare_work_code_by_name(
            &plan.inner,
            &primary.problem,
            &prep_solver_cfg,
        )?;
        let user_bytes = args.prep_ram_mib.saturating_mul(1024 * 1024);
        let build_opts =
            if args.prep_ram_mib < 64 * 1024 || prep_tier_lvl != TierLevel::Tier2 {
                let mut o = qedist_engine::prep_cache::PrepBuildOptions::compact_osg(prep_tier);
                o.ram_budget_bytes = o.ram_budget_bytes.min(user_bytes);
                o
            } else {
                let mut o =
                    qedist_engine::prep_cache::PrepBuildOptions::icc_high_ram(args.prep_ram_gib);
                o.ram_budget_bytes = o.ram_budget_bytes.min(user_bytes);
                o
            };
        if let Some(ref surv_path) = args.mine_box_dual512 {
            let raw_surv = std::fs::read(surv_path).map_err(|e| {
                format!(
                    "failed to read W35SURV1 survivor file '{}': {e}",
                    surv_path.display()
                )
            })?;
            let surv_traces = qedist_engine::prep_cache::w35_bounds_box_dual512::decode_survivor_traces(
                &raw_surv,
                &csr,
                prep_solver_cfg.css_side,
            )?;
            let mut mparams =
                qedist_engine::prep_cache::w35_bounds_box_dual512::MineBoxDual512Params::default();
            mparams.threads = args.threads.max(1);
            let (wire, _bank, rep) =
                qedist_engine::prep_cache::w35_bounds_box_dual512::mine_box_dual512_from_traces(
                    &csr,
                    prep_solver_cfg.css_side,
                    &surv_traces,
                    mparams,
                )?;
            let hdr = qedist_engine::prep_cache::PrepCache::write_with_box_dual512(
                path,
                &csr,
                &build_opts,
                &wire,
            )
            .map_err(|e| {
                format!(
                    "failed to write W35BD512 prep cache '{}': {e}",
                    path.display()
                )
            })?;
            let fp_hex = hdr.code_fingerprint.to_hex();
            let wall_s = total_start.elapsed().as_secs_f64();
            let profile_str = if hdr.profile == qedist_engine::prep_cache::PrepProfile::CompactOsg {
                "compact_osg"
            } else {
                "icc_high_ram"
            };
            if args.json_output {
                let val = serde_json::json!({
                    "mode": "mine_box_dual512",
                    "code": code_name,
                    "n": code.n,
                    "k": code.k,
                    "tier": prep_tier_lvl.as_str(),
                    "profile": profile_str,
                    "sections": hdr.section_count,
                    "prep_cache_path": path.display().to_string(),
                    "survivors_path": surv_path.display().to_string(),
                    "fingerprint": fp_hex,
                    "unique_traces": rep.unique_traces,
                    "num_lanes": rep.num_lanes,
                    "num_cuts": rep.num_cuts,
                    "hom_lanes": rep.hom_lanes,
                    "pure_hx_lanes": rep.pure_hx_lanes,
                    "direct_prune_count": rep.direct_prune_count,
                    "direct_prune_pct": rep.direct_prune_pct,
                    "tight_gap_lt_q_count": rep.tight_gap_lt_q_count,
                    "tight_gap_lt_q_pct": rep.tight_gap_lt_q_pct,
                    "mean_lift_wt": rep.mean_lift_wt,
                    "section_bytes": rep.section_bytes,
                    "wall_s": wall_s,
                });
                println!("{}", serde_json::to_string(&val).unwrap());
            } else {
                println!(
                    "mine-box-dual512 {} [[{},{}]] traces={} lanes={} (hom={} pure={}) cuts={} direct_prune={:.2}% ({}) tight_lt_q={:.2}% ({}) mean_lift={:.3} bytes={} cache={} fp={} wall_s={:.4}",
                    code_name,
                    code.n,
                    code.k,
                    rep.unique_traces,
                    rep.num_lanes,
                    rep.hom_lanes,
                    rep.pure_hx_lanes,
                    rep.num_cuts,
                    rep.direct_prune_pct,
                    rep.direct_prune_count,
                    rep.tight_gap_lt_q_pct,
                    rep.tight_gap_lt_q_count,
                    rep.mean_lift_wt,
                    rep.section_bytes,
                    path.display(),
                    fp_hex,
                    wall_s,
                );
            }
            return Ok(ExitCode::SUCCESS);
        }
        // Build and cache the orbit-parity bounds and report the bound for each sector.
        if args.mine_orbit_parity {
            let cs_cat = qedist_engine::prep_cache::w35_bounds_cleanstrip::CleanStripCatalog::discover_and_certify(
                &csr,
                prep_solver_cfg.css_side,
            );
            let bundle = qedist_engine::prep_cache::w35_bounds_orbit_parity::mine_orbit_parity_bundle(
                &csr,
                prep_solver_cfg.css_side,
                cs_cat.as_ref(),
                qedist_engine::prep_cache::w35_bounds_orbit_parity::MineOrbitParams::offline_deep(),
            )
            .ok_or_else(|| {
                format!(
                    "--mine-orbit-parity found no Go-gated OrbitParity cover for {} (css_side={})",
                    code_name, prep_solver_cfg.css_side
                )
            })?;
            let encoded = bundle
                .encode_padded_8()
                .map_err(|e| format!("W35ORB01 encode failed: {e}"))?;
            let mut sector_reports = Vec::with_capacity(bundle.sectors.len());
            for sec_rec in &bundle.sectors {
                let bank = qedist_engine::prep_cache::w35_bounds_orbit_parity::OrbitParityBank::decode_and_certify_for_sector(
                    &encoded,
                    &csr,
                    prep_solver_cfg.css_side,
                    sec_rec.sector_id,
                    cs_cat.as_ref(),
                )?
                .ok_or_else(|| format!("internal: failed to recertify mined sector {}", sec_rec.sector_id))?;
                let root_lb = (bank.root_lb_num as f64) / (bank.root_lb_den.max(1) as f64);
                sector_reports.push(serde_json::json!({
                    "sector_id": bank.sector_id,
                    "d_sec": bank.d_sec,
                    "tiers": bank.tiers.len(),
                    "buckets": bank.buckets.len(),
                    "root_lb": root_lb,
                    "root_lb_num": bank.root_lb_num,
                    "root_lb_den": bank.root_lb_den,
                }));
            }
            let mut w = qedist_engine::prep_cache::PrepCacheWriter::new_with_profile(
                &csr,
                prep_tier,
                qedist_engine::prep_cache::PrepProfile::CompactOsg,
            )
            .map_err(|e| format!("PrepCacheWriter init failed: {e}"))?;
            w.add_orbit_parity_bank(&bundle)
                .map_err(|e| format!("add_orbit_parity_bank failed: {e}"))?;
            let hdr = w.finish_atomic_to_disk(path).map_err(|e| {
                format!("failed to write W35ORB01 prep cache '{}': {e}", path.display())
            })?;
            let fp_hex = hdr.code_fingerprint.to_hex();
            let wall_s = total_start.elapsed().as_secs_f64();
            if args.json_output {
                let val = serde_json::json!({
                    "mode": "mine_orbit_parity",
                    "code": code_name,
                    "n": code.n,
                    "k": code.k,
                    "tier": prep_tier_lvl.as_str(),
                    "profile": "compact_osg",
                    "sections": hdr.section_count,
                    "section_bytes": encoded.len(),
                    "prep_cache_path": path.display().to_string(),
                    "fingerprint": fp_hex,
                    "sectors": sector_reports,
                    "wall_s": wall_s,
                });
                println!("{}", serde_json::to_string(&val).unwrap());
            } else {
                println!(
                    "mine-orbit-parity {} [[{},{}]] sectors={} bytes={} cache={} fp={} wall_s={:.4} detail={}",
                    code_name,
                    code.n,
                    code.k,
                    bundle.sectors.len(),
                    encoded.len(),
                    path.display(),
                    fp_hex,
                    wall_s,
                    serde_json::to_string(&sector_reports).unwrap(),
                );
            }
            return Ok(ExitCode::SUCCESS);
        }
        // Write large caches directly to disk to avoid reloading their contents into memory.
        let (fp_hex, sections, profile_str) = if args.prep_ram_mib > 500 {
            let hdr = qedist_engine::prep_cache::PrepCache::build_w35_and_save_to_disk(
                &csr,
                prep_solver_cfg.css_side,
                &build_opts,
                path,
            )
            .map_err(|e| {
                format!(
                    "failed to stream-build & save prep cache '{}': {e}",
                    path.display()
                )
            })?;
            let prof = if hdr.profile == qedist_engine::prep_cache::PrepProfile::CompactOsg {
                "compact_osg"
            } else {
                "icc_high_ram"
            };
            (hdr.code_fingerprint.to_hex(), hdr.section_count as usize, prof)
        } else {
            let cache = qedist_engine::prep_cache::PrepCache::build_w35_and_save(
                &csr,
                prep_solver_cfg.css_side,
                &build_opts,
                path,
            )
            .map_err(|e| format!("failed to build & save prep cache '{}': {e}", path.display()))?;
            let prof = if cache.is_osg_compact() {
                "compact_osg"
            } else {
                "icc_high_ram"
            };
            (cache.fingerprint().to_hex(), cache.sections().len(), prof)
        };
        let wall_s = total_start.elapsed().as_secs_f64();
        if args.json_output {
            let val = serde_json::json!({
                "mode": "prep_only",
                "code": code_name,
                "n": code.n,
                "k": code.k,
                "tier": prep_tier_lvl.as_str(),
                "profile": profile_str,
                "sections": sections,
                "prep_cache_path": path.display().to_string(),
                "fingerprint": fp_hex,
                "wall_s": wall_s,
            });
            println!("{}", serde_json::to_string(&val).unwrap());
        } else {
            println!(
                "prep-only {} [[{},{}]] tier={} sections={} cache={} fp={} wall_s={:.4}",
                code_name,
                code.n,
                code.k,
                prep_tier_lvl.as_str(),
                sections,
                path.display(),
                fp_hex,
                wall_s
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    // Defer `--prep-cache` validation until AFTER `resolved_tier` is known so
    // `TierMode::Auto` resolving to `Tier0` (without explicit `+w35...`) never aborts on a
    // mismatched/oversized cache, and strictly enforce `--ram-budget-mb` clamped `<= 500 MiB`.
    let cleanstrip_mode_out = resolve_cleanstrip_mode(&args, &plan.inner);
    let explicit_w35_bounds = resolved_w6.as_ref().is_some_and(|f| f.any_w35_bounds())
        || cleanstrip_mode_out != qedist_engine::state::CleanStripSector::Off;
    let mut verified_prep_cache_status: Option<String> = None;
    let verify_prep_cache_for_tier = |resolved_tier: TierLevel,
                                      cutoff_w: usize,
                                      cached: &mut Option<String>|
     -> Result<Option<String>, String> {
        let (Some(ref path), Some(fp)) = (&args.prep_cache_path, primary_fp) else {
            return Ok(None);
        };
        let bounds_active = resolved_tier != TierLevel::Tier0 || explicit_w35_bounds;
        if !bounds_active {
            return Ok(Some("skipped:tier0".to_string()));
        }
        if let Some(ref hit) = cached {
            return Ok(Some(hit.clone()));
        }
        let status = if path.exists() {
            let meta = std::fs::metadata(path)
                .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
            if meta.len() == PrepCacheManifest::HEADER_BYTES as u64 {
                let manifest = PrepCacheManifest::load_and_verify(path, &fp)?;
                format!("hit_manifest:{}", manifest.tier.as_str())
            } else {
                let max_owned_bytes =
                    qedist_engine::tier_controller::owned_prep_cache_max_bytes(args.prep_ram_mib);
                let user_budget_bytes = args.prep_ram_mib.saturating_mul(1024 * 1024);
                let use_mmap_high_ram =
                    meta.len() > max_owned_bytes && args.prep_ram_mib > 500 && meta.len() <= user_budget_bytes;
                if meta.len() > max_owned_bytes && !use_mmap_high_ram {
                    return Err(format!(
                        "prep cache '{}' ({} bytes) exceeds RAM budget / safe owned-load limit ({} bytes; --ram-budget-mb={} MiB)",
                        path.display(),
                        meta.len(),
                        max_owned_bytes,
                        args.prep_ram_mib,
                    ));
                }
                let primary = tasks
                    .iter()
                    .max_by_key(|t| t.problem.n)
                    .ok_or("no sector tasks available for --prep-cache")?;
                let mut prep_verify_cfg = SolverConfig {
                    cutoff: cutoff_w,
                    use_coset_pruning: args.use_coset_pruning,
                    use_parity_cutoff: args.use_parity_cutoff,
                    w6: W6Flags::from_protocol_token(&plan.inner).unwrap_or_default(),
                    css_side: qedist_engine::protocols::css_side_for_sector(
                        primary.problem.sector,
                    ),
                    ..SolverConfig::default()
                };
                prep_verify_cfg.tier.resolved_tier = resolved_tier;
                let csr = qedist_engine::protocols::prepare_work_code_by_name(
                    &plan.inner,
                    &primary.problem,
                    &prep_verify_cfg,
                )?;
                let csr_fp = qedist_engine::prep_cache::CodeFingerprint::from_csr(&csr);
                let cache = if use_mmap_high_ram {
                    // Map large caches read-only.
                    // SAFETY: `code_prep.bin` is published atomically and read-only during solver execution.
                    unsafe {
                        qedist_engine::prep_cache::PrepCache::load_mmap_with_verify(
                            path, &csr_fp, false,
                        )
                    }
                    .map_err(|e| {
                        format!("failed to mmap-verify high-RAM prep cache '{}': {e}", path.display())
                    })?
                } else {
                    qedist_engine::prep_cache::PrepCache::load_owned_with_max_bytes(
                        path,
                        &csr_fp,
                        true,
                        max_owned_bytes,
                    )
                    .map_err(|e| format!("failed to verify prep cache '{}': {e}", path.display()))?
                };
                format!("hit:t{}:{}sec", cache.tier() as u8, cache.sections().len())
            }
        } else {
            "miss".to_string()
        };
        *cached = Some(status.clone());
        Ok(Some(status))
    };

    let make_straggler = |resolved_tier: TierLevel| -> StragglerConfig {
        let mut sc = StragglerConfig::default();
        sc.enabled = args
            .straggler_override
            .unwrap_or(resolved_tier != TierLevel::Tier0);
        sc.structural_l2 = sc.enabled && resolved_tier != TierLevel::Tier0;
        if let Some(n) = args.straggler_nodes {
            sc.tier1_node_threshold = n;
            sc.tier2_node_threshold = n.saturating_mul(8);
        }
        if let Some(b) = args.straggler_min_budget {
            sc.min_budget = b;
        }
        sc
    };

    // Trace a supplied witness without starting a search.
    if let Some(ref wit_spec) = args.trace_witness {
        let wit_phys = parse_witness_spec(wit_spec, code.n)?;
        let matched_sector = sectors
            .iter()
            .copied()
            .find(|&s| code.verify_witness_support(&wit_phys, s))
            .ok_or_else(|| {
                format!(
                    "--trace-witness support (weight {}) is NOT a valid nontrivial logical in selected sector(s)",
                    wit_phys.len()
                )
            })?;
        let trace_w = args.cutoff.unwrap_or(wit_phys.len());
        let solver_cfg = SolverConfig {
            cutoff: trace_w,
            threads: 1,
            time_limit_secs: args.timeout_secs,
            node_cap: args.node_cap,
            use_coset_pruning: args.use_coset_pruning,
            use_parity_cutoff: args.use_parity_cutoff,
            proposed_additions: args.proposed_additions,
            fractional_mode: args.fractional_mode,
            repair_depth: args.repair_depth,
            even_repair_cap: args.even_repair_cap,
            w6: W6Flags::from_protocol_token(&plan.inner).unwrap_or_default(),
            force_isa: args.force_isa,
            heartbeat_secs: 0,
            ..SolverConfig::default()
        };
        let mut chosen_task: Option<(&PreparedTask, Vec<usize>)> = None;
        for task in &tasks {
            if task.problem.sector != matched_sector {
                continue;
            }
            if let Some(ref map) = task.phys_map {
                let mut inv = vec![usize::MAX; code.n];
                for (loc_q, &phys_q) in map.iter().enumerate() {
                    if phys_q < code.n {
                        inv[phys_q] = loc_q;
                    }
                }
                let mut local_wit = Vec::with_capacity(wit_phys.len());
                let mut all_in = true;
                for &q in &wit_phys {
                    if inv[q] == usize::MAX {
                        all_in = false;
                        break;
                    }
                    local_wit.push(inv[q]);
                }
                if all_in {
                    local_wit.sort_unstable();
                    chosen_task = Some((task, local_wit));
                    break;
                }
            } else if task.problem.n == code.n {
                chosen_task = Some((task, wit_phys.clone()));
                break;
            }
        }
        let (task, local_wit) = chosen_task.ok_or_else(|| {
            "no prepared subproblem covers the provided --trace-witness support".to_string()
        })?;
        let mut rep = trace_sector_problem_by_name(&plan.inner, &task.problem, &solver_cfg, &local_wit)?;
        if let Some(ref map) = task.phys_map {
            let mut phys: Vec<usize> = rep
                .canonical_support
                .iter()
                .filter_map(|&q| map.get(q).copied())
                .collect();
            phys.sort_unstable();
            rep.canonical_support = phys;
        }
        let wall_s = total_start.elapsed().as_secs_f64();
        if args.json_output {
            let val = serde_json::json!({
                "mode": "trace_witness",
                "code": code_name,
                "n": code.n,
                "k": code.k,
                "sector": matched_sector.as_str(),
                "task_label": task.problem.label,
                "cutoff": trace_w,
                "protocol": args.protocol,
                "symmetry": use_symmetry,
                "coset_pruning": args.use_coset_pruning,
                "isa_level": isa.as_str(),
                "wall_s": wall_s,
                "witness_weight": wit_phys.len(),
                "preserved": rep.preserved,
                "max_depth_reached": rep.max_depth_reached,
                "fail_depth": rep.fail_depth,
                "fail_stage": rep.fail_stage,
                "fail_reason": rep.fail_reason,
                "root_rep": rep.root_rep,
                "canonical_support": rep.canonical_support,
            });
            println!("{}", serde_json::to_string(&val).unwrap());
        } else {
            println!(
                "trace-witness {} [[{},{}]] sector={} task={} W={} proto={} preserved={} depth={}/{} fail={:?}/{:?} wall_s={:.4}",
                code_name,
                code.n,
                code.k,
                matched_sector.as_str(),
                task.problem.label,
                trace_w,
                args.protocol,
                rep.preserved,
                rep.max_depth_reached,
                wit_phys.len(),
                rep.fail_depth,
                rep.fail_reason,
                wall_s
            );
        }
        return Ok(if rep.preserved {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }

    let mut execution = CutoffExecution::default();
    let mut last_excluded_cutoff = None;
    let mut ladder_upper = None;
    let direct_certificate = am3a_direct_closure.is_some();
    let mut tier_decision_out: Option<TierDecision> = None;

    let mut am3a_certified_lb_out: Option<usize> = am3a_lb_effective;
    let (
        final_cutoff,
        status,
        eff_cutoff,
        kernel_even,
        stats,
        completed_frontier_tasks,
        total_frontier_tasks,
        witness,
        final_shard_chain,
    ) = if let Some((fc, st, eff, wit, cert_lb)) = am3a_direct_closure {
        am3a_certified_lb_out = cert_lb;
        (
            fc,
            st,
            eff,
            false,
            SolverStats::default(),
            0u64,
            0u64,
            wit,
            Vec::new(),
        )
    } else if let Some(w) = args.cutoff {
        if w == 0 {
            return Err("--cutoff must be >= 1".into());
        }
        let mut tier_cfg = TierConfig {
            mode: args.tier_mode,
            probe_secs: args.probe_secs,
            prep_cache_path: args.prep_cache_path.clone(),
            prep_ram_budget_gib: args.prep_ram_gib,
            prep_ram_budget_mib: args.prep_ram_mib,
            ..TierConfig::default()
        };
        match args.tier_mode {
            TierMode::Off => {
                tier_cfg.resolved_tier = TierLevel::Tier0;
                tier_cfg.straggler = make_straggler(TierLevel::Tier0);
                if tier_cfg.straggler.enabled || args.prep_cache_path.is_some() {
                    tier_decision_out = Some(TierDecision {
                        mode: TierMode::Off,
                        resolved_tier: TierLevel::Tier0,
                        reason: "off".into(),
                        estimated_cpu_h: None,
                        estimated_nodes: None,
                        probe_dives: 0,
                        probe_nodes: 0,
                        probe_wall_s: 0.0,
                        us_per_node: None,
                        straggler_enabled: tier_cfg.straggler.enabled,
                        prep_cache_path: args
                            .prep_cache_path
                            .as_ref()
                            .map(|p| p.display().to_string()),
                        prep_cache_status: None,
                    });
                }
            }
            TierMode::Force(lvl) => {
                tier_cfg.resolved_tier = lvl;
                tier_cfg.straggler = make_straggler(lvl);
                tier_decision_out = Some(TierDecision {
                    mode: TierMode::Force(lvl),
                    resolved_tier: lvl,
                    reason: "forced".into(),
                    estimated_cpu_h: None,
                    estimated_nodes: None,
                    probe_dives: 0,
                    probe_nodes: 0,
                    probe_wall_s: 0.0,
                    us_per_node: None,
                    straggler_enabled: tier_cfg.straggler.enabled,
                    prep_cache_path: args
                        .prep_cache_path
                        .as_ref()
                        .map(|p| p.display().to_string()),
                    prep_cache_status: None,
                });
            }
            TierMode::Auto => {
                let all_bypass = tasks
                    .iter()
                    .all(|t| qedist_engine::tier_controller::fast_tier0_bypass(t.problem.n, w));
                if all_bypass {
                    tier_cfg.resolved_tier = TierLevel::Tier0;
                    tier_cfg.straggler = make_straggler(TierLevel::Tier0);
                    tier_decision_out = Some(TierDecision {
                        mode: TierMode::Auto,
                        resolved_tier: TierLevel::Tier0,
                        reason: "fast_bypass".into(),
                        estimated_cpu_h: Some(0.0),
                        estimated_nodes: Some(0.0),
                        probe_dives: 0,
                        probe_nodes: 0,
                        probe_wall_s: 0.0,
                        us_per_node: None,
                        straggler_enabled: tier_cfg.straggler.enabled,
                        prep_cache_path: args
                            .prep_cache_path
                            .as_ref()
                            .map(|p| p.display().to_string()),
                        prep_cache_status: None,
                    });
                } else {
                    // Probe all non-bypassed sector tasks (sharing probe_secs) and take max tier
                    // so an easy X sector can never downgrade a hard Z sector.
                    let non_bypass: Vec<&PreparedTask> = tasks
                        .iter()
                        .filter(|t| {
                            !qedist_engine::tier_controller::fast_tier0_bypass(t.problem.n, w)
                        })
                        .collect();
                    let per_task_secs = args.probe_secs / non_bypass.len().max(1) as f64;
                    let mut best_lvl = TierLevel::Tier0;
                    let mut max_cpu_h = 0.0f64;
                    let mut max_nodes = 0.0f64;
                    let mut sum_dives = 0usize;
                    let mut sum_pnodes = 0u64;
                    let mut sum_pwall = 0.0f64;
                    let mut best_us = None;
                    let mut all_rep_bypass = true;
                    let mut probe_deadline_hit = false;
                    for pt in non_bypass {
                        let per_task_secs = per_task_secs
                            .min(args.timeout_secs - total_start.elapsed().as_secs_f64());
                        if per_task_secs <= 0.0 {
                            probe_deadline_hit = true;
                            break;
                        }
                        let mut sub_tier_cfg = tier_cfg.clone();
                        sub_tier_cfg.probe_secs = per_task_secs;
                        let probe_solver_cfg = SolverConfig {
                            cutoff: w,
                            threads: 1,
                            time_limit_secs: per_task_secs,
                            use_coset_pruning: args.use_coset_pruning,
                            use_parity_cutoff: args.use_parity_cutoff,
                            proposed_additions: args.proposed_additions,
                            fractional_mode: args.fractional_mode,
                            repair_depth: args.repair_depth,
                            even_repair_cap: args.even_repair_cap,
                            w6: W6Flags::from_protocol_token(&plan.inner).unwrap_or_default(),
                            force_isa: args.force_isa,
                            heartbeat_secs: 0,
                            ..SolverConfig::default()
                        };
                        let rep = probe_sector_problem_by_name(
                            &plan.inner,
                            &pt.problem,
                            &probe_solver_cfg,
                            &sub_tier_cfg,
                        )?;
                        if !rep.fast_bypass {
                            all_rep_bypass = false;
                            let lvl = qedist_engine::tier_controller::classify_cpu_hours(
                                rep.estimated_cpu_h,
                                &tier_cfg,
                            );
                            if lvl > best_lvl {
                                best_lvl = lvl;
                            }
                            if rep.estimated_cpu_h >= max_cpu_h {
                                max_cpu_h = rep.estimated_cpu_h;
                                max_nodes = rep.estimated_nodes;
                                best_us = Some(rep.us_per_node);
                            }
                        }
                        sum_dives += rep.dives_completed;
                        sum_pnodes += rep.total_probe_nodes;
                        sum_pwall += rep.probe_wall_s;
                    }
                    tier_cfg.resolved_tier = best_lvl;
                    tier_cfg.straggler = make_straggler(best_lvl);
                    tier_decision_out = Some(TierDecision {
                        mode: TierMode::Auto,
                        resolved_tier: best_lvl,
                        reason: if probe_deadline_hit {
                            "timeout".into()
                        } else if all_rep_bypass {
                            "fast_bypass".into()
                        } else {
                            "knuth_probe".into()
                        },
                        estimated_cpu_h: (!probe_deadline_hit).then_some(max_cpu_h),
                        estimated_nodes: (!probe_deadline_hit).then_some(max_nodes),
                        probe_dives: sum_dives,
                        probe_nodes: sum_pnodes,
                        probe_wall_s: sum_pwall,
                        us_per_node: best_us,
                        straggler_enabled: tier_cfg.straggler.enabled,
                        prep_cache_path: args
                            .prep_cache_path
                            .as_ref()
                            .map(|p| p.display().to_string()),
                        prep_cache_status: None,
                    });
                }
            }
        }
        let pcs = verify_prep_cache_for_tier(
            tier_cfg.resolved_tier,
            w,
            &mut verified_prep_cache_status,
        )?;
        if pcs.as_deref() == Some("skipped:tier0") {
            tier_cfg.prep_cache_path = None;
        }
        if let Some(ref mut td) = tier_decision_out {
            td.prep_cache_status = pcs;
        }
        let mut no_floors = [None; 2];
        let mut eff_chain = Vec::new();
        let (st, eff, ke, stats, cf, tf, wit) = run_single_cutoff_with_orig_and_chain(
            &orig_code,
            &code,
            basis_transform_tag,
            &tasks,
            &plan,
            &args,
            w,
            &tier_cfg,
            &mut no_floors,
            total_start,
            exchange_binding.as_ref(),
            Some(&mut eff_chain),
            &mut execution,
        )?;
        (w, st, eff, ke, stats, cf, tf, wit, eff_chain)
    } else {
        let upper = sectors
            .iter()
            .filter_map(|&s| code.upper_witness(s).map(|v| v.weight()))
            .min()
            .unwrap_or(code.n);
        ladder_upper = Some(upper);
        let mut total_stats = SolverStats::default();
        let mut cur_w = am3a_lb_effective.unwrap_or(1).max(1);
        let mut final_st = SearchStatus::Excluded;
        let mut final_eff = 1usize;
        let mut final_ke = false;
        let mut final_cf = 0u64;
        let mut final_tf = 0u64;
        let mut final_wit = None;
        let mut prev2_cpu_s = None;
        let mut prev1_cpu_s = None;
        let mut certified_floors: [Option<qedist_engine::state::CertifiedExclusionFloor>; 2] =
            [None; 2];
        let mut final_chain = Vec::new();
        if cur_w > upper {
            return Err("certified lower bound exceeds the search upper bound".into());
        }
        while cur_w <= upper {
            let mut tier_cfg = TierConfig {
                mode: args.tier_mode,
                probe_secs: args.probe_secs,
                prep_cache_path: args.prep_cache_path.clone(),
                prep_ram_budget_gib: args.prep_ram_gib,
                prep_ram_budget_mib: args.prep_ram_mib,
                ..TierConfig::default()
            };
            match args.tier_mode {
                TierMode::Off => {
                    tier_cfg.resolved_tier = TierLevel::Tier0;
                    tier_cfg.straggler = make_straggler(TierLevel::Tier0);
                }
                TierMode::Force(lvl) => {
                    tier_cfg.resolved_tier = lvl;
                    tier_cfg.straggler = make_straggler(lvl);
                    tier_decision_out = Some(TierDecision {
                        mode: TierMode::Force(lvl),
                        resolved_tier: lvl,
                        reason: "forced".into(),
                        estimated_cpu_h: None,
                        estimated_nodes: None,
                        probe_dives: 0,
                        probe_nodes: 0,
                        probe_wall_s: 0.0,
                        us_per_node: None,
                        straggler_enabled: tier_cfg.straggler.enabled,
                        prep_cache_path: args
                            .prep_cache_path
                            .as_ref()
                            .map(|p| p.display().to_string()),
                        prep_cache_status: None,
                    });
                }
                TierMode::Auto => {
                    let est_cpu_h = prev1_cpu_s.map(|prev| {
                        qedist_engine::tier_controller::ladder_estimate_cpu_h(
                            prev2_cpu_s.unwrap_or(0.0),
                            prev,
                        )
                    });
                    let lvl = est_cpu_h.map_or(TierLevel::Tier0, |hours| {
                        qedist_engine::tier_controller::classify_cpu_hours(hours, &tier_cfg)
                    });
                    tier_cfg.resolved_tier = lvl;
                    tier_cfg.straggler = make_straggler(lvl);
                    tier_decision_out = Some(TierDecision {
                        mode: TierMode::Auto,
                        resolved_tier: lvl,
                        reason: "ladder_gate".into(),
                        estimated_cpu_h: est_cpu_h,
                        estimated_nodes: None,
                        probe_dives: 0,
                        probe_nodes: 0,
                        probe_wall_s: 0.0,
                        us_per_node: None,
                        straggler_enabled: tier_cfg.straggler.enabled,
                        prep_cache_path: args
                            .prep_cache_path
                            .as_ref()
                            .map(|p| p.display().to_string()),
                        prep_cache_status: None,
                    });
                }
            }
            let pcs = verify_prep_cache_for_tier(
                tier_cfg.resolved_tier,
                cur_w,
                &mut verified_prep_cache_status,
            )?;
            if pcs.as_deref() == Some("skipped:tier0") {
                tier_cfg.prep_cache_path = None;
            }
            if let Some(ref mut td) = tier_decision_out {
                td.prep_cache_status = pcs;
            }
            let cpu_before = if args.tier_mode == TierMode::Auto {
                read_proc_cpu_times()
            } else {
                None
            };
            let mut rung_chain = Vec::new();
            let (st, eff, ke, s, cf, tf, wit) = run_single_cutoff_with_orig_and_chain(
                &orig_code,
                &code,
                basis_transform_tag,
                &tasks,
                &plan,
                &args,
                cur_w,
                &tier_cfg,
                &mut certified_floors,
                total_start,
                exchange_binding.as_ref(),
                Some(&mut rung_chain),
                &mut execution,
            )?;
            final_chain = rung_chain;
            if args.tier_mode == TierMode::Auto {
                prev2_cpu_s = prev1_cpu_s;
                prev1_cpu_s = elapsed_cpu_times(cpu_before, read_proc_cpu_times())
                    .map(|(user, sys)| user + sys);
            }
            total_stats.merge(&s);
            final_st = st;
            final_eff = eff;
            final_ke = ke;
            final_cf = cf;
            final_tf = tf;
            final_wit = wit;
            if st != SearchStatus::Excluded {
                break;
            }
            last_excluded_cutoff = Some(cur_w);
            if cur_w == upper {
                break;
            }
            cur_w += 1;
        }
        (
            cur_w,
            final_st,
            final_eff,
            final_ke,
            total_stats,
            final_cf,
            final_tf,
            final_wit,
            final_chain,
        )
    };

    let wall_s = total_start.elapsed().as_secs_f64();
    let cpu_times = elapsed_cpu_times(cpu_start, read_proc_cpu_times());
    let cpu_utilization_pct = cpu_times.filter(|_| wall_s > 0.0).map(|(user, sys)| {
        ((user + sys) / (wall_s * args.threads as f64) * 10_000.0).round() / 100.0
    });
    let (cpu_user_s, cpu_sys_s) = cpu_times.unzip();
    let cpu_model = read_cpu_model();
    let partial_shard = args.shard_total.is_some_and(|m| m > 1)
        || final_shard_chain.iter().any(|&(_, m)| m > 1);
    let partial_cleanstrip = cleanstrip_mode_out.is_resolved();
    let coverage_scope = match (partial_shard, partial_cleanstrip) {
        (false, false) => "full",
        (true, false) => "shard",
        (false, true) => "cleanstrip",
        (true, true) => "shard_cleanstrip",
    };
    if status == SearchStatus::Excluded {
        last_excluded_cutoff = Some(final_cutoff);
    }
    let exhaustive_lb = if let Some(w) = last_excluded_cutoff.filter(|_| coverage_scope == "full") {
        Some(w.checked_add(1).ok_or("completed full exclusion exceeds the representable distance")?)
    } else {
        None
    };
    let certified_lb = am3a_certified_lb_out.max(exhaustive_lb);
    let supplied_upper = raw_requested_sectors
        .iter()
        .flat_map(|sector| match sector {
            Sector::X => &orig_code.known_witnesses_x,
            Sector::Z => &orig_code.known_witnesses_z,
        })
        .map(BitVec::weight)
        .min();
    // Every nonzero logical class has a representative supported on at most n qubits.
    let known_upper = [Some(code.n), supplied_upper, ladder_upper, execution.verified_upper]
        .into_iter().flatten().min();
    check_distance_bounds(certified_lb, known_upper)?;
    let (wit_sup, wit_sec, wit_wt, dist_ub, exact_d, wit_verified) = match witness {
        Some((sup, sec)) => {
            // Verify each returned witness against the original physical checks, including after a basis change.
            let mut ok = orig_code.verify_witness_support_within_cutoff(&sup, sec, final_cutoff);
            if ok {
                if let Some(ref eb) = exchange_binding {
                    ok = match qedist_core::transfer_witness_via_exchange(
                        &code,
                        &eb.cert,
                        &sup,
                        sec,
                        eb.direction,
                    ) {
                        Ok((mapped, to_sec)) => orig_code.verify_witness_support_within_cutoff(
                            &mapped,
                            to_sec,
                            final_cutoff,
                        ),
                        Err(_) => false,
                    };
                }
            }
            if !ok {
                return Err(format!(
                    "final witness verification or sector-exchange transfer failed (weight={}, cutoff={}, sector={})",
                    sup.len(),
                    final_cutoff,
                    sec.as_str()
                ));
            }
            let d = sup.len();
            check_distance_bounds(certified_lb, Some(d))?;
            let (wt_out, ub_out, exact) = verified_witness_distance_fields(
                ok,
                d,
                args.exact_search,
                args.cutoff,
                partial_shard || partial_cleanstrip,
                args.resume_frontier_path.is_some(),
                certified_lb,
            );
            (Some(sup), Some(sec.as_str().to_string()), wt_out, ub_out, exact, ok)
        }
        None => (None, None, None, None, None, false),
    };
    let sector_exchange_cert_out = exchange_binding.as_ref().map(|eb| SectorExchangeOutput {
        mode: eb.cert.mode.as_str().to_string(),
        solved_sector: eb.solved_sector.as_str().to_string(),
        inferred_sector: eb.inferred_sector.as_str().to_string(),
        direction: eb.direction.as_str().to_string(),
        digest_sha256: eb.cert.digest_hex(),
        verified: qedist_core::verify_sector_exchange_cert(&code, &eb.cert),
    });

    let disjoint_dual_lb_certs_out: Vec<DisjointDualCertOutput> = am3a_cert_x
        .iter()
        .chain(am3a_cert_z.iter())
        .map(|c| c.to_output(c.digest_sha256 == c.compute_digest(code.n, code.k)))
        .collect();
    let sectors_planned = tasks.iter().map(|t| t.problem.label.clone()).collect();
    let distance_lower_bound = exact_d.or(certified_lb);

    let status_str = match status {
        SearchStatus::Excluded => "excluded",
        SearchStatus::Witness => "witness",
        SearchStatus::Incomplete if execution.stop_reason == Some("timeout") => "timeout",
        SearchStatus::Incomplete => "incomplete",
        SearchStatus::Checkpointed => "checkpointed",
    };

    let profile_stats_json = if args.profile_stats {
        let orbits = code.orbits(use_symmetry).ok();
        let num_orbits = orbits.as_ref().map(|o| o.representatives.len());
        let hx_max_w = code.hx.iter().map(|r| r.weight()).max().unwrap_or(0);
        let hz_max_w = code.hz.iter().map(|r| r.weight()).max().unwrap_or(0);
        #[cfg(feature = "profile_stats")]
        let detail = serde_json::to_value(&stats.profile).ok();
        #[cfg(not(feature = "profile_stats"))]
        let detail: Option<serde_json::Value> = None;
        Some(serde_json::json!({
            "profile_stats_feature": cfg!(feature = "profile_stats"),
            "symmetry": {
                "generators": code.symmetry_generators.len(),
                "cyclic_period": code.cyclic_period,
                "num_orbits": num_orbits,
                "sector_exchange": code.sector_exchange.is_some(),
            },
            "code_shape": {
                "hx_rows": code.hx.len(),
                "hz_rows": code.hz.len(),
                "hx_max_w": hx_max_w,
                "hz_max_w": hz_max_w,
                "num_subtasks": tasks.len(),
            },
            "solver_counters": {
                "fractional_calls": stats.fractional_calls,
                "even_calls": stats.even_calls,
                "even_attempts": stats.even_attempts,
                "even_successes": stats.even_successes,
                "even_prunes": stats.even_prunes,
                "proposed_candidates": stats.proposed_candidates,
                "proposed_prunes": stats.proposed_prunes,
                "repair_calls": stats.repair_calls,
                "repair_changes": stats.repair_changes,
            },
            "detail": detail,
        }))
    } else {
        None
    };

    let progress_pct = if total_frontier_tasks > 0 {
        ((completed_frontier_tasks as f64 / total_frontier_tasks as f64) * 100.0 * 100.0).round()
            / 100.0
    } else if status == SearchStatus::Excluded {
        100.0
    } else {
        0.0
    };

    let supports = |rows: &[BitVec]| rows.iter().map(BitVec::support).collect::<Vec<_>>();
    let matrix_bytes = serde_json::to_vec(&(
        orig_code.n, supports(&orig_code.hx), supports(&orig_code.hz),
    ))
        .map_err(|e| format!("cannot fingerprint input matrices: {e}"))?;
    let out = CertifyOutput {
        solver_version: env!("CARGO_PKG_VERSION"),
        matrix_sha256: qedist_core::automorphism::sha256_bytes(&matrix_bytes)
            .iter().map(|b| format!("{b:02x}")).collect(),
        code: code_name,
        code_path: args.code_path.as_ref().map(|p| p.display().to_string()),
        n: code.n,
        k: code.k,
        cutoff: final_cutoff,
        effective_cutoff: eff_cutoff,
        sector: args.sector.clone(),
        distance_scope: match raw_requested_sectors.as_slice() {
            [sector] => sector.as_lower(),
            _ => "code",
        },
        coverage_scope,
        sectors_planned,
        sectors_searched: execution.started,
        sectors_completed: execution.completed,
        sectors_inherited: execution.inherited,
        result_method: if direct_certificate { "direct_certificate" } else { "search" },
        last_excluded_cutoff,
        distance_lower_bound,
        stop_reason: execution.stop_reason,
        symmetry: use_symmetry,
        profile: args.profile.clone(),
        protocol: args.protocol.clone(),
        cores: args.threads,
        wall_s,
        cpu_user_s,
        cpu_sys_s,
        cpu_utilization_pct,
        cpu_model,
        nodes: stats.nodes,
        prunes: stats.total_prunes(),
        coset_prunes: stats.coset_prunes,
        packing_prunes: stats.packing_prunes,
        fractional_prunes: stats.fractional_prunes,
        even_prunes: stats.even_prunes,
        proposed_prunes: stats.proposed_prunes,
        custom_prunes: stats.custom_prunes,
        status: status_str.to_string(),
        exact_distance: exact_d,
        witness_weight: wit_wt,
        distance_upper_bound: dist_ub,
        witness: wit_sup,
        witness_sector: wit_sec,
        witness_verified: wit_verified,
        kernel_even,
        isa_level: isa.as_str().to_string(),
        completed_frontier_tasks,
        total_frontier_tasks,
        progress_pct,
        shard_index: args.shard_index,
        shard_total: args.shard_total,
        shard_chain: final_shard_chain,
        profile_stats: profile_stats_json,
        tier_decision: tier_decision_out,
        w35_bounds: stats.w35_bounds.filter(|b| b.is_nonzero()),
        frontier_ckpt_out: if status == SearchStatus::Checkpointed {
            args.frontier_ckpt_out
                .as_ref()
                .map(|p| p.display().to_string())
        } else {
            None
        },
        frontier_ckpt_tasks: execution.checkpoint_remaining_tasks,
        cleanstrip_sector: (cleanstrip_mode_out != qedist_engine::state::CleanStripSector::Off)
            .then(|| cleanstrip_mode_out.as_str().to_string()),
        sector_exchange_cert: sector_exchange_cert_out,
        disjoint_dual_lb_certs: disjoint_dual_lb_certs_out,
    };

    if args.json_output {
        println!(
            "{}",
            serde_json::to_string(&out).map_err(|e| format!("JSON serialize error: {e}"))?
        );
    } else {
        println!(
            "{} [[{},{}]] W={} (eff={}) sector={} profile={} proto={} cores={} isa={}\n  \
             status={} coverage={} stop={:?} wall_s={:.6} nodes={} prunes={} d={:?} witness_verified={}",
            out.code,
            out.n,
            out.k,
            out.cutoff,
            out.effective_cutoff,
            out.sector,
            out.profile,
            out.protocol,
            out.cores,
            out.isa_level,
            out.status,
            out.coverage_scope,
            out.stop_reason,
            out.wall_s,
            out.nodes,
            out.prunes,
            out.exact_distance,
            out.witness_verified
        );
    }

    #[cfg(feature = "midtree_forensics")]
    {
        let rep = qedist_engine::midtree_forensics::snapshot_report();
        let json = serde_json::to_string_pretty(&rep)
            .map_err(|e| format!("midtree_forensics JSON serialize error: {e}"))?;
        if let Ok(path) = std::env::var("QEDIST_MIDTREE_OUT") {
            if !path.is_empty() {
                std::fs::write(&path, &json)
                    .map_err(|e| format!("failed to write QEDIST_MIDTREE_OUT {path}: {e}"))?;
            }
        } else {
            eprintln!("[MIDTREE_FORENSICS]\n{json}");
        }
    }

    Ok(match status {
        SearchStatus::Excluded | SearchStatus::Witness | SearchStatus::Checkpointed => {
            ExitCode::SUCCESS
        }
        SearchStatus::Incomplete => ExitCode::from(75),
    })
}

fn run_inspect(args: InspectArgs) -> Result<ExitCode, String> {
    let mut code = CSSCode::load_json_file(&args.code_path)?;
    let mut a2_info = None;
    if args.discover_symmetry {
        let mut auto_cfg = adaptive_auto_config(&code, true);
        auto_cfg.clock_free = true;
        let t_a2 = Instant::now();
        let disc = discover_symmetries(&code, auto_cfg);
        let a2_wall_s = t_a2.elapsed().as_secs_f64();
        code.symmetry_generators = disc.generators.clone();
        if let Some(ex) = disc.sector_exchange.clone() {
            code.sector_exchange = Some(ex);
        }
        if let Some(cert) = disc.sector_exchange_cert.clone() {
            code.sector_exchange_cert = Some(cert);
        }
        a2_info = Some(serde_json::json!({
            "new_generators": disc.new_generators,
            "discovered_exchange": disc.discovered_exchange,
            "exchange_mode": code.sector_exchange_cert.as_ref().map(|c| c.mode.as_str()),
            "exchange_digest": code.sector_exchange_cert.as_ref().map(|c| c.digest_hex()),
            "elapsed_s": a2_wall_s,
        }));
    }
    let orbits = code.orbits(true)?;
    let kp_x = code.kernel_parity(Sector::X);
    let kp_z = code.kernel_parity(Sector::Z);
    let ub_x = code.upper_witness(Sector::X).map(|v| v.weight());
    let ub_z = code.upper_witness(Sector::Z).map(|v| v.weight());
    let val = serde_json::json!({
        "name": code.name,
        "n": code.n,
        "k": code.k,
        "ranks": { "X": code.bx.rank(), "Z": code.bz.rank() },
        "verified_cyclic_period": code.cyclic_period,
        "verified_symmetry_generators": code.symmetry_generators.len(),
        "symmetry_orbit_representatives": orbits.representatives,
        "verified_sector_exchange": code.sector_exchange.is_some(),
        "kernel_even_weight": { "X": kp_x.even, "Z": kp_z.even },
        "upper_bounds": { "X": ub_x, "Z": ub_z },
        "has_lp_layout": code.lp_layout.is_some(),
        "profile": args.profile,
        "isa_level": detect_isa_level().as_str(),
        "a2_discovery": a2_info,
    });
    println!("{}", serde_json::to_string_pretty(&val).unwrap());
    Ok(ExitCode::SUCCESS)
}



fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let handle = std::thread::Builder::new()
        .name("qedist-main".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || match parse_args(&args) {
            Ok(Command::Certify(c)) => run_certify(c),
            Ok(Command::Inspect(i)) => run_inspect(i),
            Ok(Command::Version) => {
                println!("qedist-cli {}", env!("CARGO_PKG_VERSION"));
                Ok(ExitCode::SUCCESS)
            }
            Err(e) => Err(e),
        })
        .expect("spawn main thread");
    let res = handle.join().unwrap_or_else(|_| Err("solver thread panicked".into()));
    match res {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod css_cli_tests {
    use super::*;

    #[test]
    fn incompatible_witness_and_exclusion_fail_closed() {
        assert!(check_distance_bounds(Some(4), Some(3)).is_err());
        assert!(check_distance_bounds(Some(3), Some(3)).is_ok());
        assert!(check_distance_bounds(None, Some(3)).is_ok());
    }

    #[test]
    fn proc_cpu_times_distinguish_zero_from_unavailable() {
        let stat = "17 (a ) command) R 0 0 0 0 0 0 0 0 0 0 125 50";
        assert_eq!(parse_proc_cpu_times(stat), Some((1.25, 0.5)));
        assert_eq!(parse_proc_cpu_times("17 (missing counters) R"), None);
        assert_eq!(elapsed_cpu_times(None, Some((1.0, 0.0))), None);
        assert_eq!(elapsed_cpu_times(Some((1.0, 0.0)), None), None);
        assert_eq!(
            elapsed_cpu_times(Some((1.0, 0.0)), Some((1.0, 0.0))),
            Some((0.0, 0.0))
        );
    }

    #[test]
    fn cleanstrip_cli_flag_resolution_and_validation() {
        use qedist_engine::state::CleanStripSector;

        // 1. Default: Off.
        let Command::Certify(c_off) = parse_args(&[
            "certify".into(),
            "code.json".into(),
            "--cutoff".into(),
            "36".into(),
            "--protocol".into(),
            "w30-auto".into(),
        ])
        .unwrap()
        else {
            panic!("expected Certify");
        };
        let p_off = parse_protocol_plan(&c_off.protocol, &c_off.symmetry, true);
        assert_eq!(resolve_cleanstrip_mode(&c_off, &p_off.inner), CleanStripSector::Off);

        // 2. `--w35-cleanstrip` enables Auto.
        let Command::Certify(c_flag) = parse_args(&[
            "certify".into(),
            "code.json".into(),
            "--cutoff".into(),
            "36".into(),
            "--protocol".into(),
            "w30-auto".into(),
            "--w35-cleanstrip".into(),
        ])
        .unwrap()
        else {
            panic!("expected Certify");
        };
        let p_flag = parse_protocol_plan(&c_flag.protocol, &c_flag.symmetry, true);
        assert_eq!(resolve_cleanstrip_mode(&c_flag, &p_flag.inner), CleanStripSector::Auto);

        // 3. Explicit `--cleanstrip-sector off` overrides `+w35cleanstrip` token.
        let Command::Certify(c_ovr_off) = parse_args(&[
            "certify".into(),
            "code.json".into(),
            "--cutoff".into(),
            "36".into(),
            "--protocol".into(),
            "w30-auto+w35cleanstrip".into(),
            "--cleanstrip-sector".into(),
            "off".into(),
        ])
        .unwrap()
        else {
            panic!("expected Certify");
        };
        let p_ovr_off = parse_protocol_plan(&c_ovr_off.protocol, &c_ovr_off.symmetry, true);
        assert_eq!(
            resolve_cleanstrip_mode(&c_ovr_off, &p_ovr_off.inner),
            CleanStripSector::Off
        );

        // 4. Explicit `--cleanstrip-sector v` / `h` enables CleanStrip without token.
        let Command::Certify(c_v) = parse_args(&[
            "certify".into(),
            "code.json".into(),
            "--cutoff".into(),
            "36".into(),
            "--protocol".into(),
            "w30-auto".into(),
            "--cleanstrip-sector".into(),
            "v".into(),
        ])
        .unwrap()
        else {
            panic!("expected Certify");
        };
        let p_v = parse_protocol_plan(&c_v.protocol, &c_v.symmetry, true);
        assert_eq!(
            resolve_cleanstrip_mode(&c_v, &p_v.inner),
            CleanStripSector::SubproblemV
        );

        // 5. `--exact` + single-sector `v`/`h` must be rejected!
        assert!(parse_args(&[
            "certify".into(),
            "code.json".into(),
            "--exact".into(),
            "--cleanstrip-sector".into(),
            "h".into(),
        ])
        .is_err());
    }

    #[test]
    fn cleanstrip_test8_disconnected_isolated_h_witness_vs_production_leaf() {
        // H_X = [1100, 0011], empty H_Z, L_V = 1010, L_H = 0010.
        // Closed components `1100` (wt 2, L_V = 1) and `0011` (wt 2, L_V = 1) both have V charge.
        // Their union `1111` (wt 4, L_V = 0, L_H = 1) is the ONLY H witness!
        let hx = vec![vec![0, 1], vec![2, 3]];
        let hz: Vec<Vec<usize>> = Vec::new();
        let code = CSSCode::from_sparse(
            Some("test8_disconnected_h".into()),
            4,
            &hx,
            &hz,
            2,
            Vec::new(),
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob = SectorProblem::whole(&code, Sector::Z, false);

        // 1. Production global search at W=2 finds a verified global witness (component of wt 2).
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 2;
        let res = run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
        assert_eq!(res.status, qedist_engine::SearchStatus::Witness);
        let wit = res.witness.unwrap();
        assert_eq!(wit.weight, 2);
        assert!(code.verify_witness_support(&wit.support, Sector::Z));

        // 2. Isolated H-sector oracle must NOT stop at mismatched closed V components (`1100`/`0011`),
        //    must continue over remaining sites, and must accept `1111` at W=4!
        let lv: u8 = 0b0101; // sites {0, 2} -> 1010 in bit order (q0, q2)
        let lh: u8 = 0b0100; // site {2} -> 0010
        let in_ker = |m: u8| -> bool {
            ((m & 0b0011).count_ones() & 1) == 0 && ((m & 0b1100).count_ones() & 1) == 0
        };
        let mut isolated_h_w2 = Vec::new();
        let mut isolated_h_w4 = Vec::new();
        for mask in 1u8..16u8 {
            if !in_ker(mask) {
                continue;
            }
            let v_charge = (mask & lv).count_ones() & 1;
            let h_charge = (mask & lh).count_ones() & 1;
            if v_charge == 0 && h_charge != 0 {
                let wt = mask.count_ones() as usize;
                if wt <= 2 {
                    isolated_h_w2.push(mask);
                }
                if wt <= 4 {
                    isolated_h_w4.push(mask);
                }
            }
        }
        assert!(isolated_h_w2.is_empty());
        assert_eq!(isolated_h_w4, vec![0b1111]);
    }

    #[test]
    fn cleanstrip_test12_dispatch_sharding_checkpoint_and_rejections() {
        use qedist_engine::frontier_split::{
            compute_plan_sha256, compute_solver_options_sha256, csr_matrices_sha256,
            write_cleanstrip_checkpoint_bundle_atomic, write_frontier_checkpoint_v2,
            CleanStripCkptIdentity, FrontierRunBinding, CLEANSTRIP_CKPT_VERSION,
            CLEANSTRIP_DONE_HTHIN, CLEANSTRIP_DONE_V,
        };
        use qedist_engine::protocols::{prepare_work_code_by_name, CleanStripTaskCert};
        use qedist_engine::state::CleanStripSector;

        // Build Steane [[7,1,3]] with a synthetic anchor task (`anchor_site = 1`) to exercise
        // ordered V->H dispatch, fail-closed uncertified V/H error, sharding union, and QDCSTR01
        // H-resume skipping V without double-counting stats!
        let hx = vec![
            vec![0, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        let code = CSSCode::from_sparse(
            Some("steane_anchor_test12".into()),
            7,
            &hx,
            &hx,
            1,
            Vec::new(),
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let mut anchor_prob = SectorProblem::whole(&code, Sector::Z, false);
        anchor_prob.label = "Z-a5-anchor".into();
        anchor_prob.anchor_site = 1;
        let tasks = vec![PreparedTask {
            problem: anchor_prob.clone(),
            phys_map: None,
        }];
        let plan = parse_protocol_plan("P0", "none", false);
        let tier_cfg = TierConfig::default();

        let make_cert = |proto: &str,
                         prob: &SectorProblem,
                         cfg: &SolverConfig|
         -> Result<Option<CleanStripTaskCert>, String> {
            let wc = prepare_work_code_by_name(proto, prob, cfg)?;
            Ok(Some(CleanStripTaskCert {
                csr_sha256: csr_matrices_sha256(&wc),
                catalog_digest: [0xAB; 32],
                css_side: 0,
                has_thin_split: false,
            }))
        };
        let make_cert_3way = |proto: &str,
                              prob: &SectorProblem,
                              cfg: &SolverConfig|
         -> Result<Option<CleanStripTaskCert>, String> {
            let wc = prepare_work_code_by_name(proto, prob, cfg)?;
            Ok(Some(CleanStripTaskCert {
                csr_sha256: csr_matrices_sha256(&wc),
                catalog_digest: [0xEF; 32],
                css_side: 0,
                has_thin_split: true,
            }))
        };

        // 1. Explicit `v` with uncertified (`None`) certifier MUST error (never emit exclusion!).
        let mut args_uncert = CertifyArgs::default();
        args_uncert.protocol = "P0".into();
        args_uncert.cutoff = Some(2);
        args_uncert.cleanstrip_sector_override = Some(CleanStripSector::SubproblemV);
        let mut floors = [None, None];
        assert!(run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &args_uncert,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            |_, _, _| Ok(None),
        )
        .is_err());

        // 2. Certified `auto` at W=2 excludes (running V then H) and at W=3 finds witness on V!
        let mut args_auto = CertifyArgs::default();
        args_auto.protocol = "P0".into();
        args_auto.cutoff = Some(2);
        args_auto.cleanstrip_sector_override = Some(CleanStripSector::Auto);
        let (st2, _, _, stats_auto_w2, _, _, wit2) = run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &args_auto,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert,
        )
        .unwrap();
        assert_eq!(st2, qedist_engine::SearchStatus::Excluded);
        assert!(wit2.is_none());
        assert!(stats_auto_w2.nodes > 0);
        // Single-sector / anchored split MUST NOT mint a global CertifiedExclusionFloor!
        assert!(floors[0].is_none());

        let (st3, _, _, _, _, _, wit3) = run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &args_auto,
            3,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert,
        )
        .unwrap();
        assert_eq!(st3, qedist_engine::SearchStatus::Witness);
        assert_eq!(wit3.unwrap().0.len(), 3);

        // 3. Sharded `auto` across K=4 shards matches unsplit verdict at W=2 and W=3!
        for (cutoff, expect_wit) in [(2usize, false), (3usize, true)] {
            let mut any_wit = false;
            for si in 0..4usize {
                let mut a = args_auto.clone();
                a.cutoff = Some(cutoff);
                a.shard_index = Some(si);
                a.shard_total = Some(4);
                let (st, _, _, _, _, _, _) = run_single_cutoff_with_certifier(
                    &code,
                    &tasks,
                    &plan,
                    &a,
                    cutoff,
                    &tier_cfg,
                    &mut floors,
                    Instant::now(),
                    make_cert,
                )
                .unwrap();
                if st == qedist_engine::SearchStatus::Witness {
                    any_wit = true;
                }
            }
            assert_eq!(any_wit, expect_wit);
        }

        // 4. QDCSTR01 H-resume skips V without double-counting V's saved stats, and rejects legacy
        //    unbound QDFRNT02 & sector swaps!
        let pid = std::process::id();
        let legacy_path = std::env::temp_dir().join(format!("qedist_t12_legacy_{pid}.bin"));
        let bundle_h_path = std::env::temp_dir().join(format!("qedist_t12_h_{pid}.bin"));
        let bundle_h_bad_path = std::env::temp_dir().join(format!("qedist_t12_h_bad_{pid}.bin"));

        let mut base_cfg = SolverConfig::default();
        base_cfg.cutoff = 2;
        let wc = prepare_work_code_by_name(&plan.inner, &anchor_prob, &base_cfg).unwrap();
        let fp = CodeFingerprint::from_sector_problem(&anchor_prob).0;
        let mut base_w6_auto = W6Flags::from_protocol_token(&plan.inner).unwrap_or_default();
        base_w6_auto.w35_cleanstrip = true;
        let plan_sha = bind_plan_with_code_and_policy(
            compute_plan_sha256(&[(
                0,
                anchor_prob.label.as_str(),
                anchor_prob.n,
                anchor_prob.checks.len(),
                anchor_prob.stabilizers.len(),
                anchor_prob.anchor_site,
                fp,
            )]),
            &code,
            &tasks,
            None,
            &args_auto,
            2,
            &tier_cfg,
            &plan.inner,
            CleanStripSector::Auto,
            &base_w6_auto,
        )
        .unwrap();
        let h_binding = FrontierRunBinding::from_run(
            &wc,
            "0:Z-a5-anchor:cleanstrip:h",
            &plan.inner,
            2,
            2,
            plan_sha,
            &[],
        )
        .unwrap();
        write_frontier_checkpoint_v2(&legacy_path, &h_binding, 0, &SolverStats::default(), &[])
            .unwrap();
        let raw_inner = std::fs::read(&legacy_path).unwrap();

        // 4a. Unbound legacy QDFRNT02 MUST be rejected for a split CleanStrip anchor!
        let mut a_legacy = args_auto.clone();
        a_legacy.resume_frontier_path = Some(legacy_path.clone());
        assert!(run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &a_legacy,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert,
        )
        .is_err());

        // 4b. Valid QDCSTR02 H bundle with `completed_mask=DONE_V` and `v_stats.nodes=77777` resumes H
        //     with 0 pending tasks, skips V, and does NOT double-count 77777 into agg_stats!
        let mut v_saved = SolverStats::default();
        v_saved.nodes = 77_777;
        let id_h = CleanStripCkptIdentity {
            format_version: CLEANSTRIP_CKPT_VERSION,
            resolved_sector: 2,
            has_thin_split: false,
            task_index: 0,
            css_side: 0,
            anchor_site: 1,
            cutoff: 2,
            shard_chain: Vec::new(),
            parent_shard_index: 0,
            parent_shard_total: 1,
            plan_sha256: plan_sha,
            csr_sha256: csr_matrices_sha256(&wc),
            catalog_digest: [0xAB; 32],
            options_sha256: compute_solver_options_sha256(&base_cfg),
            protocol_token: plan.inner.clone(),
            completed_mask: CLEANSTRIP_DONE_V,
            completed_stats: Some(v_saved),
        };
        write_cleanstrip_checkpoint_bundle_atomic(&bundle_h_path, &id_h, &raw_inner).unwrap();

        let mut a_res_h = args_auto.clone();
        a_res_h.resume_frontier_path = Some(bundle_h_path.clone());
        let (st_h, _, _, stats_h, _, _, _) = run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &a_res_h,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert,
        )
        .unwrap();
        assert_eq!(st_h, qedist_engine::SearchStatus::Excluded);
        assert_eq!(stats_h.nodes, 0);

        // 4c. Reject H bundle presented to `--cleanstrip-sector v`!
        let mut a_swap = a_res_h.clone();
        a_swap.cleanstrip_sector_override = Some(CleanStripSector::SubproblemV);
        assert!(run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &a_swap,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert,
        )
        .is_err());

        // 4d. Reject H bundle with `completed_mask=0` in `auto` mode!
        let mut id_h_bad = id_h.clone();
        id_h_bad.completed_mask = 0;
        id_h_bad.completed_stats = None;
        write_cleanstrip_checkpoint_bundle_atomic(&bundle_h_bad_path, &id_h_bad, &raw_inner)
            .unwrap();
        let mut a_bad = args_auto.clone();
        a_bad.resume_frontier_path = Some(bundle_h_bad_path.clone());
        assert!(run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &a_bad,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert,
        )
        .is_err());

        // 4e. Reject changed catalog digest on resume!
        let make_cert_diff = |proto: &str,
                              prob: &SectorProblem,
                              cfg: &SolverConfig|
         -> Result<Option<CleanStripTaskCert>, String> {
            let wc = prepare_work_code_by_name(proto, prob, cfg)?;
            Ok(Some(CleanStripTaskCert {
                csr_sha256: csr_matrices_sha256(&wc),
                catalog_digest: [0xCD; 32],
                css_side: 0,
                has_thin_split: false,
            }))
        };
        assert!(run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &a_res_h,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert_diff,
        )
        .is_err());

        // Three-way dispatch visits V, HThin, then HRem.
        //     - Explicit `--cleanstrip-sector hthin` on `!has_thin_split` MUST fail closed!
        //     - Certified `has_thin_split=true` `auto` runs V->HThin->HRem cleanly at W=2 & W=3!
        //     - QDCSTR02 HRem resume with `completed_mask = V|HThin` skips V & HThin without double-counting!
        let mut a_hthin_fail = args_auto.clone();
        a_hthin_fail.cleanstrip_sector_override = Some(CleanStripSector::SubproblemHThin);
        assert!(run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &a_hthin_fail,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert,
        )
        .is_err());

        let (st_3w2, _, _, stats_3w2, _, _, _) = run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &args_auto,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert_3way,
        )
        .unwrap();
        assert_eq!(st_3w2, qedist_engine::SearchStatus::Excluded);
        // Auto uses V and H even when H admits a further split.
        assert_eq!(stats_3w2.nodes, stats_auto_w2.nodes);

        let bundle_hrem_path = std::env::temp_dir().join(format!("qedist_t12_hrem_{pid}.bin"));
        let hrem_stage_path = std::env::temp_dir().join(format!("qedist_t12_hrem_st_{pid}.bin"));
        let hrem_binding = FrontierRunBinding::from_run(
            &wc,
            "0:Z-a5-anchor:cleanstrip:hrem",
            &plan.inner,
            2,
            2,
            plan_sha,
            &[],
        )
        .unwrap();
        write_frontier_checkpoint_v2(&hrem_stage_path, &hrem_binding, 0, &SolverStats::default(), &[])
            .unwrap();
        let raw_hrem = std::fs::read(&hrem_stage_path).unwrap();
        let id_hrem = CleanStripCkptIdentity {
            format_version: CLEANSTRIP_CKPT_VERSION,
            resolved_sector: 4,
            has_thin_split: true,
            task_index: 0,
            css_side: 0,
            anchor_site: 1,
            cutoff: 2,
            shard_chain: Vec::new(),
            parent_shard_index: 0,
            parent_shard_total: 1,
            plan_sha256: plan_sha,
            csr_sha256: csr_matrices_sha256(&wc),
            catalog_digest: [0xEF; 32],
            options_sha256: compute_solver_options_sha256(&base_cfg),
            protocol_token: plan.inner.clone(),
            completed_mask: CLEANSTRIP_DONE_V | CLEANSTRIP_DONE_HTHIN,
            completed_stats: Some(v_saved),
        };
        write_cleanstrip_checkpoint_bundle_atomic(&bundle_hrem_path, &id_hrem, &raw_hrem).unwrap();
        let mut a_res_hrem = args_auto.clone();
        a_res_hrem.resume_frontier_path = Some(bundle_hrem_path.clone());
        let (st_hrem, _, _, stats_hrem, _, _, _) = run_single_cutoff_with_certifier(
            &code,
            &tasks,
            &plan,
            &a_res_hrem,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert_3way,
        )
        .unwrap();
        assert_eq!(st_hrem, qedist_engine::SearchStatus::Excluded);
        assert_eq!(stats_hrem.nodes, 0);
        let _ = std::fs::remove_file(&bundle_hrem_path);
        let _ = std::fs::remove_file(&hrem_stage_path);

        // 5. Multi-task `[anchor(0), stripe(1)]` resume of post-anchor LegacyV2
        //    stripe checkpoint (`t_idx = 1 > anchor_idx = 0`) under explicit `--cleanstrip-sector v`
        //    must SUCCEED (pre-certified up front, no false error!), while uncertified anchor fails fast!
        let mut stripe_prob = SectorProblem::whole(&code, Sector::Z, false);
        stripe_prob.label = "Z-a5-stripe0".into();
        stripe_prob.anchor_site = 0;
        let two_tasks = vec![
            PreparedTask {
                problem: anchor_prob.clone(),
                phys_map: None,
            },
            PreparedTask {
                problem: stripe_prob.clone(),
                phys_map: None,
            },
        ];
        let post_ckpt_path = std::env::temp_dir().join(format!("qedist_t12_post_stripe_{pid}.bin"));
        let wc_stripe = prepare_work_code_by_name(&plan.inner, &stripe_prob, &base_cfg).unwrap();
        let fp_anchor = CodeFingerprint::from_sector_problem(&anchor_prob).0;
        let fp_stripe = CodeFingerprint::from_sector_problem(&stripe_prob).0;
        let mut a_post_v = args_auto.clone();
        a_post_v.cleanstrip_sector_override = Some(CleanStripSector::SubproblemV);
        a_post_v.resume_frontier_path = Some(post_ckpt_path.clone());
        let plan_sha2 = bind_plan_with_code_and_policy(
            compute_plan_sha256(&[
                (
                    0,
                    anchor_prob.label.as_str(),
                    anchor_prob.n,
                    anchor_prob.checks.len(),
                    anchor_prob.stabilizers.len(),
                    anchor_prob.anchor_site,
                    fp_anchor,
                ),
                (
                    1,
                    stripe_prob.label.as_str(),
                    stripe_prob.n,
                    stripe_prob.checks.len(),
                    stripe_prob.stabilizers.len(),
                    stripe_prob.anchor_site,
                    fp_stripe,
                ),
            ]),
            &code,
            &two_tasks,
            None,
            &a_post_v,
            2,
            &tier_cfg,
            &plan.inner,
            CleanStripSector::SubproblemV,
            &base_w6_auto,
        )
        .unwrap();
        let stripe_binding = FrontierRunBinding::from_run(
            &wc_stripe,
            "1:Z-a5-stripe0",
            &plan.inner,
            2,
            2,
            plan_sha2,
            &[],
        )
        .unwrap();
        write_frontier_checkpoint_v2(
            &post_ckpt_path,
            &stripe_binding,
            0,
            &SolverStats::default(),
            &[],
        )
        .unwrap();

        // A V-only checkpoint cannot resume in Auto mode: it omits the earlier anchor’s H child.
        let mut a_post_auto = args_auto.clone();
        a_post_auto.cleanstrip_sector_override = Some(CleanStripSector::Auto);
        a_post_auto.resume_frontier_path = Some(post_ckpt_path.clone());
        assert!(
            run_single_cutoff_with_certifier(
                &code,
                &two_tasks,
                &plan,
                &a_post_auto,
                2,
                &tier_cfg,
                &mut floors,
                Instant::now(),
                make_cert,
            )
            .is_err(),
            "V-only post-anchor checkpoint MUST refuse resume under Auto campaign!"
        );

        let (st_post, _, _, _, _, _, _) = run_single_cutoff_with_certifier(
            &code,
            &two_tasks,
            &plan,
            &a_post_v,
            2,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            make_cert,
        )
        .unwrap();
        assert_eq!(st_post, qedist_engine::SearchStatus::Excluded);

        let _ = std::fs::remove_file(&post_ckpt_path);
        let _ = std::fs::remove_file(&legacy_path);
        let _ = std::fs::remove_file(&bundle_h_path);
        let _ = std::fs::remove_file(&bundle_h_bad_path);
    }

    #[test]
    fn cleanstrip_live_gross_144_end_to_end_v_union_h_parity_and_tier0_zero_leak() {
        use qedist_engine::state::CleanStripSector;

        // Real Gross [[144, 12, 12]] BB code (l=12, m=6, A = x^3 + y + y^2, B = y^3 + x + x^2):
        // exercises live `AnchorStripe` decomposition -> live `certify_cleanstrip_for_protocol`
        // (with Diagonal D since 6 | 12!) -> live `probe_cleanstrip_q12` on V -> H!
        let (l, m) = (12usize, 6usize);
        let lm = l * m;
        let idx = |b: usize, i: usize, j: usize| b * lm + (i % l) * m + (j % m);
        let mut hx = Vec::with_capacity(lm);
        let mut hz = Vec::with_capacity(lm);
        for i in 0..l {
            for j in 0..m {
                let mut rx = vec![
                    idx(0, i + 3, j),
                    idx(0, i, j + 1),
                    idx(0, i, j + 2),
                    idx(1, i, j + 3),
                    idx(1, i + 1, j),
                    idx(1, i + 2, j),
                ];
                rx.sort_unstable();
                hx.push(rx);
                let mut rz = vec![
                    idx(0, i, j + m - 3),
                    idx(0, i + l - 1, j),
                    idx(0, i + l - 2, j),
                    idx(1, i + l - 3, j),
                    idx(1, i, j + m - 1),
                    idx(1, i, j + m - 2),
                ];
                rz.sort_unstable();
                hz.push(rz);
            }
        }
        let mut gx = vec![0usize; 2 * lm];
        let mut gy = vec![0usize; 2 * lm];
        for b in 0..2 {
            for i in 0..l {
                for j in 0..m {
                    gx[idx(b, i, j)] = idx(b, i + 1, j);
                    gy[idx(b, i, j)] = idx(b, i, j + 1);
                }
            }
        }
        let code = CSSCode::from_sparse(
            Some("gross_144_12_12".into()),
            2 * lm,
            &hx,
            &hz,
            1,
            vec![gx, gy],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();

        let plan_base = parse_protocol_plan("w30-auto+a5", "auto", true);
        let plan_cs = parse_protocol_plan("w30-auto+a5+w35cleanstrip", "auto", true);
        let tasks = build_tasks(
            &code,
            &[Sector::Z],
            "css",
            true,
            plan_cs.enable_a5,
            true,
            true,
            true,
            true,
            true,
            false,
            true,
        )
        .unwrap();
        assert!(
            tasks.iter().any(|t| t.problem.anchor_site > 0),
            "Gross [[144,12,12]] should produce an AnchorStripe anchor task"
        );
        let tier_cfg = TierConfig::default();

        // 1. W=10 Excluded: baseline unsplit vs `--cleanstrip-sector off` (zero Tier-0 leak!)
        //    vs live `--w35-cleanstrip` Auto (V -> H) with live `cleanstrip_calls > 0`!
        let mut args_off = CertifyArgs::default();
        args_off.protocol = "w30-auto+a5+w35cleanstrip".into();
        args_off.cutoff = Some(10);
        args_off.cleanstrip_sector_override = Some(CleanStripSector::Off);
        let mut floors = [None, None];
        let (st_off, _, _, stats_off, _, _, wit_off) = run_single_cutoff(
            &code,
            &tasks,
            &plan_cs,
            &args_off,
            10,
            &tier_cfg,
            &mut floors,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_off, qedist_engine::SearchStatus::Excluded);
        assert!(wit_off.is_none());
        assert!(
            stats_off.w35_bounds.is_none(),
            "`--cleanstrip-sector off` must leave Tier-0 w35_bounds unset"
        );

        let mut args_live = CertifyArgs::default();
        args_live.protocol = "w30-auto+a5+w35cleanstrip".into();
        args_live.cutoff = Some(10);
        let (st_live_10, _, _, stats_live_10, _, _, wit_live_10) = run_single_cutoff(
            &code,
            &tasks,
            &plan_cs,
            &args_live,
            10,
            &tier_cfg,
            &mut floors,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_live_10, qedist_engine::SearchStatus::Excluded);
        assert!(wit_live_10.is_none());
        let wb10 = stats_live_10
            .w35_bounds
            .expect("live CleanStrip Auto on Gross [[144,12,12]] W=10 must emit w35_bounds");
        assert!(
            wb10.cleanstrip_calls > 0,
            "live CleanStrip probe must fire on Tier-0 `--w35-cleanstrip`, got {:?}",
            wb10
        );

        // 2. W=12 Witness: baseline unsplit AND live CleanStrip Auto AND 4-way sharded Auto
        //    must all find a verified weight-12 logical witness!
        let mut args_base12 = CertifyArgs::default();
        args_base12.protocol = "w30-auto+a5".into();
        args_base12.cutoff = Some(12);
        let (st_b12, _, _, _, _, _, wit_b12) = run_single_cutoff(
            &code,
            &tasks,
            &plan_base,
            &args_base12,
            12,
            &tier_cfg,
            &mut floors,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_b12, qedist_engine::SearchStatus::Witness);
        assert_eq!(wit_b12.unwrap().0.len(), 12);

        let mut args_live12 = args_live.clone();
        args_live12.cutoff = Some(12);
        let (st_l12, _, _, _, _, _, wit_l12) = run_single_cutoff(
            &code,
            &tasks,
            &plan_cs,
            &args_live12,
            12,
            &tier_cfg,
            &mut floors,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_l12, qedist_engine::SearchStatus::Witness);
        let (sup12, sec12) = wit_l12.unwrap();
        assert_eq!(sup12.len(), 12);
        assert!(code.verify_witness_support(&sup12, sec12));

        let mut sharded_wit = false;
        for si in 0..4usize {
            let mut a = args_live12.clone();
            a.shard_index = Some(si);
            a.shard_total = Some(4);
            let (st, _, _, _, _, _, wit) = run_single_cutoff(
                &code,
                &tasks,
                &plan_cs,
                &a,
                12,
                &tier_cfg,
                &mut floors,
                Instant::now(),
            )
            .unwrap();
            if st == qedist_engine::SearchStatus::Witness {
                let (sup, sec) = wit.unwrap();
                assert_eq!(sup.len(), 12);
                assert!(code.verify_witness_support(&sup, sec));
                sharded_wit = true;
            }
        }
        assert!(sharded_wit, "4-way sharded live CleanStrip Auto must find d=12 witness");

        // Exercise all three strip sectors and the weighted-check bound on the gross code.
        let anchor_idx = tasks
            .iter()
            .position(|t| t.problem.anchor_site > 0)
            .expect("Gross [[144,12,12]] anchor task");
        let anchor_task = &tasks[anchor_idx];
        let gross_cert = qedist_engine::protocols::certify_cleanstrip_for_protocol(
            &plan_cs.inner,
            &anchor_task.problem,
            &SolverConfig::default(),
        )
        .unwrap()
        .expect("Gross [[144,12,12]] must certify CleanStrip-Dual v2");
        assert!(
            gross_cert.has_thin_split,
            "Gross [[144,12,12]] must certify a three-way strip split"
        );
        let anchor_only = &tasks[anchor_idx..anchor_idx + 1];
        let mut tri_wit = false;
        for sec_ov in [
            CleanStripSector::SubproblemV,
            CleanStripSector::SubproblemHThin,
            CleanStripSector::SubproblemHRem,
        ] {
            // W=10 Excluded: every sector MUST invoke live CleanStrip-Dual v2 (`cleanstrip_calls > 0`).
            let mut a_sec10 = CertifyArgs::default();
            a_sec10.protocol = "w30-auto+a5+w35cleanstrip".into();
            a_sec10.cutoff = Some(10);
            a_sec10.cleanstrip_sector_override = Some(sec_ov);
            let mut f_sec10 = [None, None];
            let (st_s10, _, _, stats_s10, _, _, wit_s10) = run_single_cutoff(
                &code,
                anchor_only,
                &plan_cs,
                &a_sec10,
                10,
                &tier_cfg,
                &mut f_sec10,
                Instant::now(),
            )
            .unwrap();
            assert_eq!(st_s10, qedist_engine::SearchStatus::Excluded);
            assert!(wit_s10.is_none());
            let wbs10 = stats_s10
                .w35_bounds
                .expect("explicit V/HThin/HRem on anchor task W=10 must emit w35_bounds");
            assert!(wbs10.cleanstrip_calls > 0, "{sec_ov:?} W=10 must invoke CleanStrip v2");

            // W=12: union `V ∪ HThin ∪ HRem` on anchor task MUST find a verified d=12 witness!
            let mut a_sec12 = a_sec10.clone();
            a_sec12.cutoff = Some(12);
            let mut f_sec12 = [None, None];
            let (st_s12, _, _, stats_s12, _, _, wit_s12) = run_single_cutoff(
                &code,
                anchor_only,
                &plan_cs,
                &a_sec12,
                12,
                &tier_cfg,
                &mut f_sec12,
                Instant::now(),
            )
            .unwrap();
            let wbs12 = stats_s12
                .w35_bounds
                .expect("explicit V/HThin/HRem on anchor task W=12 must emit w35_bounds");
            assert!(wbs12.cleanstrip_calls > 0, "{sec_ov:?} W=12 must invoke CleanStrip v2");
            if st_s12 == qedist_engine::SearchStatus::Witness {
                let (sup, sec) = wit_s12.unwrap();
                assert_eq!(sup.len(), 12);
                assert!(code.verify_witness_support(&sup, sec));
                tri_wit = true;
            }
        }
        assert!(tri_wit, "LIVE 3-way V ∪ HThin ∪ HRem must find d=12 witness on Gross [[144,12,12]]");

        let plan_spd = parse_protocol_plan("w30-auto+a5+w35spd60", "auto", true);
        let mut a_spd10 = CertifyArgs::default();
        a_spd10.protocol = "w30-auto+a5+w35spd60".into();
        a_spd10.cutoff = Some(10);
        let mut f_spd = [None, None];
        let (st_spd10, _, _, stats_spd10, _, _, wit_spd10) = run_single_cutoff(
            &code,
            &tasks,
            &plan_spd,
            &a_spd10,
            10,
            &tier_cfg,
            &mut f_spd,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_spd10, qedist_engine::SearchStatus::Excluded);
        assert!(wit_spd10.is_none());
        let wb_spd = stats_spd10
            .w35_bounds
            .expect("live +w35spd60 must emit w35_bounds");
        assert!(
            wb_spd.spd60_calls > 0,
            "LIVE +w35spd60 must invoke Q=60 Deep-SPD on Gross [[144,12,12]] W=10, got {:?}",
            wb_spd
        );
        let mut a_spd12 = a_spd10.clone();
        a_spd12.cutoff = Some(12);
        let (st_spd12, _, _, _, _, _, wit_spd12) = run_single_cutoff(
            &code,
            &tasks,
            &plan_spd,
            &a_spd12,
            12,
            &tier_cfg,
            &mut f_spd,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_spd12, qedist_engine::SearchStatus::Witness);
        let (sup_spd, sec_spd) = wit_spd12.unwrap();
        assert_eq!(sup_spd.len(), 12);
        assert!(code.verify_witness_support(&sup_spd, sec_spd));

        // Exercise the signed check-weight bound at cutoffs 10 and 12.
        let plan_box = parse_protocol_plan("w30-auto+a5+w35boxdual", "auto", true);
        let mut a_box10 = CertifyArgs::default();
        a_box10.protocol = "w30-auto+a5+w35boxdual".into();
        a_box10.cutoff = Some(10);
        let mut f_box = [None, None];
        let (st_box10, _, _, stats_box10, _, _, wit_box10) = run_single_cutoff(
            &code,
            &tasks,
            &plan_box,
            &a_box10,
            10,
            &tier_cfg,
            &mut f_box,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_box10, qedist_engine::SearchStatus::Excluded);
        assert!(wit_box10.is_none());
        let wb_box = stats_box10
            .w35_bounds
            .expect("live +w35boxdual must emit w35_bounds");
        assert!(
            wb_box.box_dual_calls > 0,
            "LIVE +w35boxdual must invoke BoxDual on Gross [[144,12,12]] W=10, got {:?}",
            wb_box
        );
        let mut a_box12 = a_box10.clone();
        a_box12.cutoff = Some(12);
        let (st_box12, _, _, _, _, _, wit_box12) = run_single_cutoff(
            &code,
            &tasks,
            &plan_box,
            &a_box12,
            12,
            &tier_cfg,
            &mut f_box,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_box12, qedist_engine::SearchStatus::Witness);
        let (sup_box, sec_box) = wit_box12.unwrap();
        assert_eq!(sup_box.len(), 12);
        assert!(code.verify_witness_support(&sup_box, sec_box));

        // Check sibling pruning at cutoffs 10 and 12.
        let plan_sf = parse_protocol_plan("w30-auto+a5+w35sibfwd", "auto", true);
        let mut a_sf10 = CertifyArgs::default();
        a_sf10.protocol = "w30-auto+a5+w35sibfwd".into();
        a_sf10.cutoff = Some(10);
        let mut f_sf = [None, None];
        let (st_sf10, _, _, _, _, _, wit_sf10) = run_single_cutoff(
            &code,
            &tasks,
            &plan_sf,
            &a_sf10,
            10,
            &tier_cfg,
            &mut f_sf,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_sf10, qedist_engine::SearchStatus::Excluded);
        assert!(wit_sf10.is_none());
        let mut a_sf12 = a_sf10.clone();
        a_sf12.cutoff = Some(12);
        let (st_sf12, _, _, _, _, _, wit_sf12) = run_single_cutoff(
            &code,
            &tasks,
            &plan_sf,
            &a_sf12,
            12,
            &tier_cfg,
            &mut f_sf,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(st_sf12, qedist_engine::SearchStatus::Witness);
        let (sup_sf, sec_sf) = wit_sf12.unwrap();
        assert_eq!(sup_sf.len(), 12);
        assert!(code.verify_witness_support(&sup_sf, sec_sf));

        // Exercise the cokernel and reduced-cost bounds on the gross code at cutoffs 10 and 12.
        let plan_c60 = parse_protocol_plan("w30-auto+a5+w35coker60", "auto", true);
        let mut a_c60 = CertifyArgs::default();
        a_c60.protocol = "w30-auto+a5+w35coker60".into();
        a_c60.cutoff = Some(10);
        let mut f_c60 = [None, None];
        let (st_c60_10, _, _, stats_c60_10, _, _, wit_c60_10) = run_single_cutoff(
            &code, &tasks, &plan_c60, &a_c60, 10, &tier_cfg, &mut f_c60, Instant::now(),
        )
        .unwrap();
        assert_eq!(st_c60_10, qedist_engine::SearchStatus::Excluded);
        assert!(wit_c60_10.is_none());
        let wb_c60 = stats_c60_10.w35_bounds.expect("live +w35coker60 must emit w35_bounds");
        assert!(wb_c60.coker60_calls > 0, "LIVE +w35coker60 must invoke Coker60, got {:?}", wb_c60);
        let mut a_c60_12 = a_c60.clone();
        a_c60_12.cutoff = Some(12);
        let (st_c60_12, _, _, _, _, _, wit_c60_12) = run_single_cutoff(
            &code, &tasks, &plan_c60, &a_c60_12, 12, &tier_cfg, &mut f_c60, Instant::now(),
        )
        .unwrap();
        assert_eq!(st_c60_12, qedist_engine::SearchStatus::Witness);
        let (sup_c60, sec_c60) = wit_c60_12.unwrap();
        assert_eq!(sup_c60.len(), 12);
        assert!(code.verify_witness_support(&sup_c60, sec_c60));

        let plan_rc = parse_protocol_plan("w30-auto+a5+w35boxdual+w35rccascade", "auto", true);
        let mut a_rc = CertifyArgs::default();
        a_rc.protocol = "w30-auto+a5+w35boxdual+w35rccascade".into();
        a_rc.cutoff = Some(10);
        let mut f_rc = [None, None];
        let (st_rc_10, _, _, stats_rc_10, _, _, wit_rc_10) = run_single_cutoff(
            &code, &tasks, &plan_rc, &a_rc, 10, &tier_cfg, &mut f_rc, Instant::now(),
        )
        .unwrap();
        assert_eq!(st_rc_10, qedist_engine::SearchStatus::Excluded);
        assert!(wit_rc_10.is_none());
        let wb_rc = stats_rc_10.w35_bounds.expect("live +w35rccascade must emit w35_bounds");
        assert!(wb_rc.box_dual_calls > 0, "LIVE +w35rccascade must invoke BoxDual, got {:?}", wb_rc);
        let mut a_rc_12 = a_rc.clone();
        a_rc_12.cutoff = Some(12);
        let (st_rc_12, _, _, _, _, _, wit_rc_12) = run_single_cutoff(
            &code, &tasks, &plan_rc, &a_rc_12, 12, &tier_cfg, &mut f_rc, Instant::now(),
        )
        .unwrap();
        assert_eq!(st_rc_12, qedist_engine::SearchStatus::Witness);
        let (sup_rc, sec_rc) = wit_rc_12.unwrap();
        assert_eq!(sup_rc.len(), 12);
        assert!(code.verify_witness_support(&sup_rc, sec_rc));

        // At cutoff 29, the two-block circulant exercises the SB bound. The one-thread and
        // four-thread searches must agree on node and bound-call counts.
        let sb_n = 32usize;
        let shifts_a = [0usize, 1, 2, 4, 7, 11, 16];
        let shifts_b = [0usize, 3, 6, 10, 15, 21, 26];
        let mut sb_hz: Vec<Vec<usize>> = Vec::with_capacity(2 * sb_n);
        for base in 0..sb_n {
            sb_hz.push(shifts_a.iter().map(|&s| (base + s) % sb_n).collect());
            sb_hz.push(shifts_b.iter().map(|&s| (base + s) % sb_n).collect());
        }
        let sb_shift: Vec<usize> = (0..sb_n).map(|q| (q + 1) % sb_n).collect();
        let sb_code = CSSCode::from_sparse(
            Some("sb_w7_circ32".into()),
            sb_n,
            &[],
            &sb_hz,
            1,
            vec![sb_shift],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let plan_sb = parse_protocol_plan("w30-auto+w35sb", "auto", true);
        let sb_tasks = build_tasks(
            &sb_code,
            &[Sector::X],
            "css",
            true,
            plan_sb.enable_a5,
            true,
            true,
            true,
            true,
            true,
            false,
            true,
        )
        .unwrap();
        let mut cfg_sb1 = SolverConfig::default();
        cfg_sb1.cutoff = 29;
        cfg_sb1.threads = 1;
        cfg_sb1.dual_sw_half_gate = true;
        cfg_sb1.even_passes = 3;
        cfg_sb1.even_max_attempts = 48;
        cfg_sb1.enable_s11b_2hop = true;
        cfg_sb1.enable_s11_w5 = true;
        let mut cfg_sb4 = cfg_sb1.clone();
        cfg_sb4.threads = 4;
        let res_sb1 = qedist_engine::protocols::run_sector_problem_by_name(
            &plan_sb.inner,
            &sb_tasks[0].problem,
            &cfg_sb1,
        )
        .unwrap();
        let res_sb4 = qedist_engine::protocols::run_sector_problem_by_name(
            &plan_sb.inner,
            &sb_tasks[0].problem,
            &cfg_sb4,
        )
        .unwrap();
        assert_eq!(res_sb1.status, qedist_engine::SearchStatus::Excluded);
        assert_eq!(res_sb4.status, qedist_engine::SearchStatus::Excluded);
        let sb_calls1 = res_sb1.stats.w35_bounds.as_ref().map_or(0, |w| w.sb_calls);
        let sb_calls4 = res_sb4.stats.w35_bounds.as_ref().map_or(0, |w| w.sb_calls);
        assert!(
            sb_calls1 > 0,
            "SB must run at cutoff=29 (budget>=12) on sb_w7_circ32, got sb_calls=0"
        );
        assert_eq!(
            sb_calls1, sb_calls4,
            "stateless M5 SB must have identical sb_calls across T=1 vs T=4"
        );
        assert_eq!(
            res_sb1.stats.nodes, res_sb4.stats.nodes,
            "stateless M5 SB must have exact T=1 == T=4 node count determinism"
        );
    }

    fn make_gross_144_code() -> CSSCode {
        let (l, m) = (12usize, 6usize);
        let lm = l * m;
        let idx = |b: usize, i: usize, j: usize| b * lm + (i % l) * m + (j % m);
        let mut hx = Vec::with_capacity(lm);
        let mut hz = Vec::with_capacity(lm);
        for i in 0..l {
            for j in 0..m {
                let mut rx = vec![
                    idx(0, i + 3, j),
                    idx(0, i, j + 1),
                    idx(0, i, j + 2),
                    idx(1, i, j + 3),
                    idx(1, i + 1, j),
                    idx(1, i + 2, j),
                ];
                rx.sort_unstable();
                hx.push(rx);
                let mut rz = vec![
                    idx(0, i, j + m - 3),
                    idx(0, i + l - 1, j),
                    idx(0, i + l - 2, j),
                    idx(1, i + l - 3, j),
                    idx(1, i, j + m - 1),
                    idx(1, i, j + m - 2),
                ];
                rz.sort_unstable();
                hz.push(rz);
            }
        }
        let mut gx = vec![0usize; 2 * lm];
        let mut gy = vec![0usize; 2 * lm];
        for b in 0..2 {
            for i in 0..l {
                for j in 0..m {
                    gx[idx(b, i, j)] = idx(b, i + 1, j);
                    gy[idx(b, i, j)] = idx(b, i, j + 1);
                }
            }
        }
        CSSCode::from_sparse(
            Some("gross_144_12_12".into()),
            2 * lm,
            &hx,
            &hz,
            1,
            vec![gx, gy],
            None,
            &[],
            &[],
            None,
        )
        .unwrap()
    }

    #[test]
    fn w12b_cli_flags_and_live_s18_survivor_dump_gross_144() {
        // 1. CLI flag parsing for `--w35-bd512`, `--dump-s18-survivors`, `--dump-s18-max`, `--mine-box-dual512`
        let parsed = parse_args(&[
            "certify".into(),
            "dummy.json".into(),
            "--cutoff".into(),
            "10".into(),
            "--protocol".into(),
            "w30-auto+a5".into(),
            "--w35-bd512".into(),
            "--dump-s18-survivors".into(),
            "/tmp/test_surv.bin".into(),
            "--dump-s18-max".into(),
            "256".into(),
        ])
        .expect("parse cached dual-bound options");
        match parsed {
            Command::Certify(c) => {
                assert!(c.protocol.contains("w35bd512"), "protocol={}", c.protocol);
                assert_eq!(c.dump_s18_survivors, Some(PathBuf::from("/tmp/test_surv.bin")));
                assert_eq!(c.dump_s18_max, 256);
                let plan = parse_protocol_plan(&c.protocol, "auto", true);
                let f = W6Flags::from_protocol_token(&plan.inner).unwrap();
                assert!(f.w35_bd512 && f.any_w35_bounds());
            }
            _ => panic!("expected Command::Certify"),
        }
        // Reject `--mine-box-dual512` without `--prep-only`
        assert!(parse_args(&[
            "certify".into(),
            "dummy.json".into(),
            "--cutoff".into(),
            "10".into(),
            "--mine-box-dual512".into(),
            "/tmp/test_surv.bin".into(),
        ])
        .is_err());
        // The orbit-parity command-line aliases select the same option.
        for flag in ["--w35-orbit-parity", "--w35-orbit"] {
            let parsed_orb = parse_args(&[
                "certify".into(),
                "dummy.json".into(),
                "--cutoff".into(),
                "10".into(),
                "--protocol".into(),
                "w30-auto+a5".into(),
                flag.into(),
            ])
            .expect("parse orbit-parity option");
            match parsed_orb {
                Command::Certify(c) => {
                    let plan = parse_protocol_plan(&c.protocol, "auto", true);
                    let f = W6Flags::from_protocol_token(&plan.inner).unwrap();
                    assert!(f.w35_orbit_parity && f.any_w35_bounds(), "flag={flag}");
                }
                _ => panic!("expected Command::Certify"),
            }
        }
        assert!(parse_args(&[
            "certify".into(),
            "dummy.json".into(),
            "--cutoff".into(),
            "10".into(),
            "--mine-orbit-parity".into(),
        ])
        .is_err());

        // 2. Live `W35SURV1` dump on Gross [[144,12,12]] W=10 under pure Tier-0 `w30-auto+a5`
        //    (verifies BOTH `T=1` and `T=2` emit valid SHA-256 + fingerprint-verified traces with 0 Tier-0 overhead!)
        let code = make_gross_144_code();
        let plan = parse_protocol_plan("w30-auto+a5", "auto", true);
        let tasks = build_tasks(
            &code,
            &[Sector::Z],
            "css",
            true,
            plan.enable_a5,
            true,
            true,
            true,
            true,
            true,
            false,
            true,
        )
        .unwrap();
        let primary = tasks.iter().max_by_key(|t| t.problem.n).unwrap();
        let primary_side = qedist_engine::protocols::css_side_for_sector(primary.problem.sector);
        let prep_cfg = SolverConfig {
            cutoff: 10,
            w6: W6Flags::from_protocol_token(&plan.inner).unwrap(),
            css_side: primary_side,
            ..SolverConfig::default()
        };
        let csr = qedist_engine::protocols::prepare_work_code_by_name(
            &plan.inner,
            &primary.problem,
            &prep_cfg,
        )
        .unwrap();
        let exp_fp = qedist_engine::prep_cache::CodeFingerprint::from_csr(&csr).0;

        let tmp_dir = std::env::temp_dir().join(format!("w12b_surv_ut_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        for threads in [1usize, 2usize] {
            let out_path = tmp_dir.join(format!("gross144_t{threads}.w35surv1"));
            let _ = std::fs::remove_file(&out_path);
            let mut a = CertifyArgs::default();
            a.protocol = "w30-auto+a5".into();
            a.cutoff = Some(10);
            a.threads = threads;
            a.dump_s18_survivors = Some(out_path.clone());
            a.dump_s18_max = 64;
            let tier_cfg = qedist_engine::TierConfig::default();
            let mut floors = [None, None];
            let (st, _, _, stats, _, _, wit) = run_single_cutoff(
                &code, &tasks, &plan, &a, 10, &tier_cfg, &mut floors, Instant::now(),
            )
            .unwrap();
            assert_eq!(st, qedist_engine::SearchStatus::Excluded);
            assert!(wit.is_none());
            assert!(
                stats.w35_bounds.is_none(),
                "Tier-0 --dump-s18-survivors must NOT activate w35_bounds"
            );
            let loaded = qedist_engine::tier_controller::read_w35surv1_verified(
                &out_path,
                Some(&exp_fp),
                Some(primary_side),
            )
            .expect("verify dumped W35SURV1");
            assert!(
                loaded.total_seen > 0 && !loaded.traces.is_empty() && loaded.traces.len() <= 64,
                "T={threads}: expected non-empty <=64 traces, got seen={} len={}",
                loaded.total_seen,
                loaded.traces.len()
            );
            if threads == 1 {
                // 3. End-to-end cross-codec `W35SURV1` -> `mine_box_dual512_from_traces` ->
                //    `PrepCache::write_with_box_dual512` -> live auto-activated `W35BD512` solve!
                let raw = std::fs::read(&out_path).unwrap();
                let dec = qedist_engine::prep_cache::w35_bounds_box_dual512::decode_survivor_traces(
                    &raw,
                    &csr,
                    primary_side,
                )
                .expect("cross-codec decode_survivor_traces on CLI-dumped W35SURV1");
                assert_eq!(dec.len(), loaded.traces.len());
                let mut mp =
                    qedist_engine::prep_cache::w35_bounds_box_dual512::MineBoxDual512Params::default();
                mp.max_lanes = 16;
                mp.max_rounds_per_trace = 2;
                mp.max_pivots_per_trace = 128;
                mp.threads = 2;
                let (wire, _bank, _rep) =
                    qedist_engine::prep_cache::w35_bounds_box_dual512::mine_box_dual512_from_traces(
                        &csr,
                        primary_side,
                        &dec[..dec.len().min(8)],
                        mp,
                    )
                    .expect("mine_box_dual512_from_traces");
                let prep_path = tmp_dir.join("gross144_bd512.bin");
                let opts = qedist_engine::prep_cache::PrepBuildOptions::compact_osg(
                    qedist_engine::prep_cache::PrepTier::Tier1,
                );
                let _hdr = qedist_engine::prep_cache::PrepCache::write_with_box_dual512(
                    &prep_path,
                    &csr,
                    &opts,
                    &wire,
                )
                .expect("write_with_box_dual512");
                let mut tier_bd = qedist_engine::TierConfig::default();
                tier_bd.prep_cache_path = Some(prep_path.clone());
                let mut a_bd = CertifyArgs::default();
                a_bd.protocol = "w30-auto+a5".into();
                a_bd.cutoff = Some(10);
                a_bd.threads = 1;
                a_bd.prep_cache_path = Some(prep_path.clone());
                let mut floors_bd = [None, None];
                let (st_bd, _, _, stats_bd, _, _, wit_bd) = run_single_cutoff(
                    &code, &tasks, &plan, &a_bd, 10, &tier_bd, &mut floors_bd, Instant::now(),
                )
                .unwrap();
                assert_eq!(st_bd, qedist_engine::SearchStatus::Excluded);
                assert!(wit_bd.is_none());
                let wb_bd = stats_bd
                    .w35_bounds
                    .expect("auto-activated W35BD512 must emit w35_bounds stats");
                assert!(
                    wb_bd.box_dual512_calls > 0,
                    "auto-activated W35BD512 must invoke box_dual512, got {:?}",
                    wb_bd
                );
                let _ = std::fs::remove_file(&prep_path);

                // Check on the gross code that the online and cached orbit-parity bounds
                // exclude through weight 10 and that the online search finds a weight-12 witness.
                let plan_orb =
                    parse_protocol_plan("w30-auto+a5+w35cleanstrip+w35orbitparity", "auto", true);
                let mut a_orb = CertifyArgs::default();
                a_orb.protocol = "w30-auto+a5+w35cleanstrip+w35orbitparity".into();
                a_orb.cutoff = Some(10);
                a_orb.threads = 2;
                a_orb.cleanstrip_sector_override = Some(qedist_engine::state::CleanStripSector::Auto);
                let mut f_orb = [None, None];
                let (st_o10, _, _, stats_o10, _, _, wit_o10) = run_single_cutoff(
                    &code, &tasks, &plan_orb, &a_orb, 10, &tier_cfg, &mut f_orb, Instant::now(),
                )
                .unwrap();
                assert_eq!(st_o10, qedist_engine::SearchStatus::Excluded);
                assert!(wit_o10.is_none());
                let wb_o10 = stats_o10
                    .w35_bounds
                    .expect("live +w35orbitparity must emit w35_bounds stats");
                assert!(
                    wb_o10.orbit_parity_calls > 0,
                    "live +w35cleanstrip+w35orbitparity must fire OrbitParity, got {:?}",
                    wb_o10
                );
                let mut a_o12 = a_orb.clone();
                a_o12.cutoff = Some(12);
                let (st_o12, _, _, _, _, _, wit_o12) = run_single_cutoff(
                    &code, &tasks, &plan_orb, &a_o12, 12, &tier_cfg, &mut f_orb, Instant::now(),
                )
                .unwrap();
                assert_eq!(st_o12, qedist_engine::SearchStatus::Witness);
                let (sup_o12, sec_o12) = wit_o12.unwrap();
                assert_eq!(sup_o12.len(), 12);
                assert!(code.verify_witness_support(&sup_o12, sec_o12));

                // (b) `W35ORB01` persisted in `code_prep.bin` -> auto-activates on Tier-0 `--prep-cache`!
                let cs_cat = qedist_engine::prep_cache::w35_bounds_cleanstrip::CleanStripCatalog::discover_and_certify(
                    &csr,
                    primary_side,
                );
                let orb_bundle = qedist_engine::prep_cache::w35_bounds_orbit_parity::mine_orbit_parity_bundle(
                    &csr,
                    primary_side,
                    cs_cat.as_ref(),
                    qedist_engine::prep_cache::w35_bounds_orbit_parity::MineOrbitParams::online_fast(),
                )
                .expect("mine Gross-144 W35ORB01 bundle");
                let orb_prep_path = tmp_dir.join("gross144_orb01.bin");
                let mut ow = qedist_engine::prep_cache::PrepCacheWriter::new_with_profile(
                    &csr,
                    qedist_engine::prep_cache::PrepTier::Tier1,
                    qedist_engine::prep_cache::PrepProfile::CompactOsg,
                )
                .unwrap();
                ow.add_orbit_parity_bank(&orb_bundle).unwrap();
                ow.finish_atomic_to_disk(&orb_prep_path).unwrap();
                let mut tier_orb = qedist_engine::TierConfig::default();
                tier_orb.prep_cache_path = Some(orb_prep_path.clone());
                let mut a_op = CertifyArgs::default();
                a_op.protocol = "w30-auto+a5+w35cleanstrip".into();
                a_op.cutoff = Some(10);
                a_op.threads = 1;
                a_op.prep_cache_path = Some(orb_prep_path.clone());
                a_op.cleanstrip_sector_override = Some(qedist_engine::state::CleanStripSector::Auto);
                let plan_cs_only = parse_protocol_plan("w30-auto+a5+w35cleanstrip", "auto", true);
                let mut f_op = [None, None];
                let (st_op, _, _, stats_op, _, _, wit_op) = run_single_cutoff(
                    &code,
                    &tasks,
                    &plan_cs_only,
                    &a_op,
                    10,
                    &tier_orb,
                    &mut f_op,
                    Instant::now(),
                )
                .unwrap();
                assert_eq!(st_op, qedist_engine::SearchStatus::Excluded);
                assert!(wit_op.is_none());
                let wb_op = stats_op
                    .w35_bounds
                    .expect("auto-loaded W35ORB01 must emit w35_bounds stats");
                assert!(
                    wb_op.orbit_parity_calls > 0,
                    "auto-loaded W35ORB01 via --prep-cache must invoke OrbitParity, got {:?}",
                    wb_op
                );
                let _ = std::fs::remove_file(&orb_prep_path);
            }
            let _ = std::fs::remove_file(&out_path);
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn w5_am1_plan_binding_refuses_exchange_direction_or_cert_mismatch() {
        use qedist_core::automorphism::{discover_symmetries, AutoConfig, ExchangeDirection};
        use qedist_engine::frontier_split::compute_plan_sha256;

        let hx = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
        let code = CSSCode::from_sparse(
            Some("steane_bind_am1".into()),
            7,
            &hx,
            &hx,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let disc = discover_symmetries(&code, AutoConfig::default());
        let cert = disc.sector_exchange_cert.expect("Steane exchange cert");
        let prob = SectorProblem::whole(&code, Sector::Z, true);
        let fp = CodeFingerprint::from_sector_problem(&prob).0;
        let base_plan = compute_plan_sha256(&[(
            0,
            prob.label.as_str(),
            prob.n,
            prob.checks.len(),
            prob.stabilizers.len(),
            prob.anchor_site,
            fp,
        )]);
        let tasks = vec![PreparedTask {
            problem: prob.clone(),
            phys_map: None,
        }];
        let tasks_lifted = vec![PreparedTask {
            problem: prob,
            phys_map: Some((0..7).collect()),
        }];
        let args = CertifyArgs::default();

        let eb_fwd = ExchangePlanBinding {
            solved_sector: Sector::Z,
            inferred_sector: Sector::X,
            direction: ExchangeDirection::Forward,
            cert: cert.clone(),
        };
        let eb_inv = ExchangePlanBinding {
            solved_sector: Sector::Z,
            inferred_sector: Sector::X,
            direction: ExchangeDirection::Inverse,
            cert: cert.clone(),
        };
        let eb_x = ExchangePlanBinding {
            solved_sector: Sector::X,
            inferred_sector: Sector::Z,
            direction: ExchangeDirection::Forward,
            cert,
        };

        let w6_def = W6Flags::default();
        let t_def = TierConfig::default();
        let h_none = bind_plan_with_code_and_policy(
            base_plan,
            &code,
            &tasks,
            None,
            &args,
            3,
            &t_def,
            "w30-auto",
            qedist_engine::state::CleanStripSector::Off,
            &w6_def,
        )
        .unwrap();
        let h_fwd = bind_plan_with_code_and_policy(
            base_plan,
            &code,
            &tasks,
            Some(&eb_fwd),
            &args,
            3,
            &t_def,
            "w30-auto",
            qedist_engine::state::CleanStripSector::Off,
            &w6_def,
        )
        .unwrap();
        let h_inv = bind_plan_with_code_and_policy(
            base_plan,
            &code,
            &tasks,
            Some(&eb_inv),
            &args,
            3,
            &t_def,
            "w30-auto",
            qedist_engine::state::CleanStripSector::Off,
            &w6_def,
        )
        .unwrap();
        let h_x = bind_plan_with_code_and_policy(
            base_plan,
            &code,
            &tasks,
            Some(&eb_x),
            &args,
            3,
            &t_def,
            "w30-auto",
            qedist_engine::state::CleanStripSector::Off,
            &w6_def,
        )
        .unwrap();
        let h_lift = bind_plan_with_code_and_policy(
            base_plan,
            &code,
            &tasks_lifted,
            Some(&eb_fwd),
            &args,
            3,
            &t_def,
            "w30-auto",
            qedist_engine::state::CleanStripSector::Off,
            &w6_def,
        )
        .unwrap();

        assert_ne!(h_none, h_fwd, "exchange presence must bind into plan digest");
        assert_ne!(h_fwd, h_inv, "exchange direction must bind into plan digest");
        assert_ne!(h_fwd, h_x, "solved/inferred sector must bind into plan digest");
        assert_ne!(h_fwd, h_lift, "task physical lift map must bind into plan digest");
    }

    #[test]
    fn w5_seal0_witness_cutoff_and_exact_distance_labeling_and_pinned_orb_error() {
        // 1. Fixed-cutoff CSS witness emits exact_distance=None unless d==1 or certified LB>=d.
        assert_eq!(
            certify_css_exact_distance(false, Some(5), false, false, Some(3), None),
            None
        );
        assert_eq!(
            certify_css_exact_distance(true, None, true, false, Some(3), None),
            None
        );
        assert_eq!(
            certify_css_exact_distance(true, None, false, false, Some(3), None),
            Some(3)
        );
        assert_eq!(
            certify_css_exact_distance(false, Some(5), false, false, Some(1), None),
            Some(1)
        );
        assert_eq!(
            certify_css_exact_distance(false, Some(5), false, false, Some(3), Some(3)),
            Some(3)
        );

        // 2. lift_and_verify_witness MUST fail closed if physical witness weight exceeds cutoff!
        let hx = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
        let code = CSSCode::from_sparse(
            Some("steane_seal0".into()),
            7,
            &hx,
            &hx,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob = SectorProblem::whole(&code, Sector::Z, false);
        let task = PreparedTask {
            problem: prob.clone(),
            phys_map: None,
        };
        let w3 = qedist_engine::state::Witness {
            support: vec![0, 1, 2],
            weight: 3,
        };
        assert!(lift_and_verify_witness(&code, &task, &w3, 3).is_ok());
        assert!(
            lift_and_verify_witness(&code, &task, &w3, 2).is_err(),
            "weight-3 physical witness MUST be rejected when cutoff=2"
        );

        // 3. Pinned W35ORB01 bank initialization failure MUST propagate as Err(...) even on
        //    Tier0 + CleanStrip Off + no W35 flags + no prep cache!
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 2;
        cfg.w6.w35_orbit_parity = true;
        cfg.cleanstrip_sector = qedist_engine::state::CleanStripSector::SubproblemV;
        cfg.auto_orbit_parity_bank_ids = Some(([0xAAu8; 32], [0xBBu8; 32]));
        let err1 = run_sector_problem_by_name("w28-base+w35orbitparity", &prob, &cfg);
        assert!(
            err1.is_err(),
            "missing/mismatched pinned W35ORB01 bank (+w35orbitparity) MUST return Err"
        );
        let err2 = run_sector_problem_by_name("w28-base", &prob, &cfg);
        assert!(
            err2.is_err(),
            "missing/mismatched pinned W35ORB01 bank (bare token w/ V) MUST return Err"
        );
        let mut cfg_bare = SolverConfig::default();
        cfg_bare.cutoff = 2;
        cfg_bare.cleanstrip_sector = qedist_engine::state::CleanStripSector::Off;
        cfg_bare.tier.resolved_tier = TierLevel::Tier0;
        cfg_bare.tier.prep_cache_path = None;
        cfg_bare.w6 = W6Flags::default();
        cfg_bare.auto_orbit_parity_bank_ids = Some(([0xAAu8; 32], [0xBBu8; 32]));
        assert!(
            run_sector_problem_by_name("w28-base", &prob, &cfg_bare).is_err(),
            "pinned bank IDs alone (Tier0 + CleanStrip Off + no W35 flags) MUST return Err on w28-base"
        );
        assert!(
            run_sector_problem_by_name("P0", &prob, &cfg_bare).is_err(),
            "pinned bank IDs alone (Tier0 + CleanStrip Off + no W35 flags) MUST return Err on P0"
        );

        // 4. Formatter helper MUST NEVER emit distance_upper_bound or exact_distance when ok=false!
        assert_eq!(
            verified_witness_distance_fields(false, 3, true, None, false, false, Some(3)),
            (None, None, None),
            "unverified witness (ok=false) MUST NOT emit witness_weight, distance_upper_bound, or exact_distance"
        );
        assert_eq!(
            verified_witness_distance_fields(true, 3, false, Some(5), false, false, None),
            (Some(3), Some(3), None),
            "verified fixed-cutoff witness emits upper bound=3 with exact_distance=None"
        );
    }

    #[test]
    fn w6_seal0_two_qubit_qdfrnt02_resume_rejects_x_skip_and_binds_manifest() {
        use qedist_engine::frontier_split::{
            compute_plan_sha256, write_frontier_checkpoint_v2, FrontierRunBinding,
        };
        use qedist_engine::protocols::prepare_work_code_by_name;
        use qedist_engine::state::CleanStripSector;

        // Regression case for resuming after an unfinished earlier task.
        // Target code: n=2, H_X=[11], H_Z=empty, k=1, P0, Tier0, no symmetry, both sectors, raw W=1.
        //   Task 0 (X): checks = H_Z = empty -> e_0 is weight-1 physical X logical (d_X = 1)!
        //   Task 1 (Z): checks = H_X = [11]  -> kernel {00, 11}, even parity -> effective_w = 0!
        let target = CSSCode::from_sparse(
            Some("two_qubit_target".into()),
            2,
            &[vec![0, 1]],
            &[],
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let target_tasks = build_tasks(
            &target,
            &[Sector::X, Sector::Z],
            "css",
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(target_tasks.len(), 2);

        let plan = parse_protocol_plan("P0", "none", false);
        let tier_cfg = TierConfig::default();
        let mut args_fresh = CertifyArgs::default();
        args_fresh.protocol = "P0".into();
        args_fresh.sector = "both".into();
        args_fresh.cutoff = Some(1);
        args_fresh.use_parity_cutoff = true;
        let mut floors = [None, None];
        let (st_fresh, _, _, _, _, _, wit_fresh) = run_single_cutoff_with_exchange(
            &target,
            &target_tasks,
            &plan,
            &args_fresh,
            1,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            None,
        )
        .unwrap();
        assert_eq!(st_fresh, qedist_engine::SearchStatus::Witness);
        let (wsup, wsec) = wit_fresh.expect("fresh run must find weight-1 X logical");
        assert_eq!(wsec, Sector::X);
        assert_eq!(wsup.len(), 1);
        assert!(target.verify_witness_support_within_cutoff(&wsup, Sector::X, 1));

        // Build matrix-swapped donor: H_X=empty, H_Z=[11].
        // Donor task 1 (Z) has H_X=empty (nonempty work at W=1); craft a well-formed QDFRNT02
        // for task_index=1 (even using target's Z CSR to specifically test campaign mismatch!).
        let donor = CSSCode::from_sparse(
            Some("two_qubit_donor".into()),
            2,
            &[],
            &[vec![0, 1]],
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let donor_tasks = build_tasks(
            &donor,
            &[Sector::X, Sector::Z],
            "css",
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        let compute_campaign_sha = |c: &CSSCode, ts: &[PreparedTask], a: &CertifyArgs, w: usize| {
            let fps: Vec<[u8; 32]> = ts
                .iter()
                .map(|t| CodeFingerprint::from_sector_problem(&t.problem).0)
                .collect();
            let entries: Vec<(usize, &str, usize, usize, usize, usize, [u8; 32])> = ts
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    (
                        i,
                        t.problem.label.as_str(),
                        t.problem.n,
                        t.problem.checks.len(),
                        t.problem.stabilizers.len(),
                        t.problem.anchor_site,
                        fps[i],
                    )
                })
                .collect();
            let base = compute_plan_sha256(&entries);
            bind_plan_with_code_and_policy(
                base,
                c,
                ts,
                None,
                a,
                w,
                &tier_cfg,
                &plan.inner,
                CleanStripSector::Off,
                &W6Flags::default(),
            )
            .unwrap()
        };

        let pid = std::process::id();
        let donor_ckpt = std::env::temp_dir().join(format!("qedist_w6_s0_2q_donor_{pid}.bin"));
        let match_ckpt = std::env::temp_dir().join(format!("qedist_w6_s0_2q_match_{pid}.bin"));
        let mut scfg = SolverConfig::default();
        scfg.cutoff = 1;
        let wc_target_z = prepare_work_code_by_name(&plan.inner, &target_tasks[1].problem, &scfg).unwrap();
        let donor_plan_sha = compute_campaign_sha(&donor, &donor_tasks, &args_fresh, 1);
        let donor_binding = FrontierRunBinding::from_run(
            &wc_target_z,
            "1:Z",
            &plan.inner,
            1,
            0,
            donor_plan_sha,
            &[(1, 4)],
        )
        .unwrap();
        write_frontier_checkpoint_v2(&donor_ckpt, &donor_binding, 0, &SolverStats::default(), &[])
            .unwrap();

        // Resuming target with donor's task-1 frontier MUST FAIL CLOSED (NEVER skip X and return Excluded!).
        let mut args_bad_resume = args_fresh.clone();
        args_bad_resume.resume_frontier_path = Some(donor_ckpt.clone());
        let bad_res = run_single_cutoff_with_exchange(
            &target,
            &target_tasks,
            &plan,
            &args_bad_resume,
            1,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            None,
        );
        assert!(
            bad_res.is_err(),
            "mismatched QDFRNT02 task-1 frontier MUST be rejected BEFORE skipping X!"
        );

        // Matching campaign binding on task 1 (Z, eff=0) with parent shard [(1,4)] + child (2,8)
        // MUST pass and propagate inherited shard_chain `[(1,4), (2,8)]`!
        let target_plan_sha = compute_campaign_sha(&target, &target_tasks, &args_fresh, 1);
        let match_binding = FrontierRunBinding::from_run(
            &wc_target_z,
            "1:Z",
            &plan.inner,
            1,
            0,
            target_plan_sha,
            &[(1, 4)],
        )
        .unwrap();
        write_frontier_checkpoint_v2(&match_ckpt, &match_binding, 0, &SolverStats::default(), &[])
            .unwrap();
        let mut args_ok_resume = args_fresh.clone();
        args_ok_resume.resume_frontier_path = Some(match_ckpt.clone());
        args_ok_resume.shard_index = Some(2);
        args_ok_resume.shard_total = Some(8);
        let mut out_chain = Vec::new();
        let (st_ok, _, _, _, _, _, _) = run_single_cutoff_with_exchange_and_chain(
            &target,
            &target_tasks,
            &plan,
            &args_ok_resume,
            1,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            None,
            Some(&mut out_chain),
        )
        .unwrap();
        assert_eq!(st_ok, qedist_engine::SearchStatus::Excluded);
        assert_eq!(out_chain, vec![(1, 4), (2, 8)]);

        // Unsharded resume of a parent shard checkpoint MUST still retain parent ancestry `[(1,4)]`!
        args_ok_resume.shard_index = None;
        args_ok_resume.shard_total = None;
        let mut out_chain_parent_only = Vec::new();
        let _ = run_single_cutoff_with_exchange_and_chain(
            &target,
            &target_tasks,
            &plan,
            &args_ok_resume,
            1,
            &tier_cfg,
            &mut floors,
            Instant::now(),
            None,
            Some(&mut out_chain_parent_only),
        )
        .unwrap();
        assert_eq!(out_chain_parent_only, vec![(1, 4)]);

        // Verify LP `stripes`/`fiber`, per-task `generators`, and `cutoff` ALL bind into manifest!
        let mut tasks_lp = target_tasks.clone();
        tasks_lp[0].problem.fiber = 1;
        tasks_lp[0].problem.stripes = vec![vec![0, 1]];
        let sha_lp = compute_campaign_sha(&target, &tasks_lp, &args_fresh, 1);
        assert_ne!(target_plan_sha, sha_lp, "LP stripes/fiber lift MUST bind into campaign digest");

        let mut tasks_gen = target_tasks.clone();
        tasks_gen[0].problem.generators = vec![vec![1, 0]];
        let sha_gen = compute_campaign_sha(&target, &tasks_gen, &args_fresh, 1);
        assert_ne!(target_plan_sha, sha_gen, "per-task generators/roots MUST bind into campaign digest");

        let sha_w2 = compute_campaign_sha(&target, &target_tasks, &args_fresh, 2);
        assert_ne!(target_plan_sha, sha_w2, "raw cutoff MUST bind into campaign digest");

        let _ = std::fs::remove_file(&donor_ckpt);
        let _ = std::fs::remove_file(&match_ckpt);
    }

    #[test]
    fn w5_am3a_cli_exact_distance_cert_and_lb_integration() {
        // Build 4x4 2D toric code [[32,2,4]] and verify AM3a certifies exact_distance=4 even under --cutoff 4!
        let l = 4usize;
        let n = 2 * l * l;
        let h_edge = |x: usize, y: usize| -> usize { (y % l) * l + (x % l) };
        let v_edge = |x: usize, y: usize| -> usize { l * l + (y % l) * l + (x % l) };
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for y in 0..l {
            for x in 0..l {
                let mut sx = vec![
                    h_edge(x, y),
                    h_edge((x + l - 1) % l, y),
                    v_edge(x, y),
                    v_edge(x, (y + l - 1) % l),
                ];
                sx.sort_unstable();
                hx.push(sx);
                let mut sz = vec![
                    h_edge(x, y),
                    h_edge(x, (y + 1) % l),
                    v_edge(x, y),
                    v_edge((x + 1) % l, y),
                ];
                sz.sort_unstable();
                hz.push(sz);
            }
        }
        let code = CSSCode::from_sparse(
            Some("toric2d_L4_cli".into()),
            n,
            &hx,
            &hz,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let cz = discover_disjoint_dual_lower_bound(&code, Sector::Z).unwrap();
        let cx = discover_disjoint_dual_lower_bound(&code, Sector::X).unwrap();
        assert!(verify_disjoint_dual_lower_bound_cert(&code, &cz));
        assert!(verify_disjoint_dual_lower_bound_cert(&code, &cx));
        let lb = cz.lower_bound.min(cx.lower_bound);
        assert_eq!(lb, 4);
        assert_eq!(cx.min_dual_witness.len(), 4);
        assert!(code.verify_witness_support(&cx.min_dual_witness, Sector::Z));
        assert_eq!(
            certify_css_exact_distance(false, Some(4), false, false, Some(4), Some(lb)),
            Some(4),
            "fixed-cutoff witness with certified AM3a LB == weight MUST certify exact_distance=Some(4)"
        );
        assert_eq!(
            certify_css_exact_distance(false, Some(5), false, false, Some(4), Some(lb)),
            Some(4)
        );
        assert_eq!(
            certify_css_exact_distance(false, Some(4), false, false, Some(4), Some(3)),
            None,
            "LB < witness weight on fixed-cutoff MUST keep exact_distance=None"
        );
    }

    #[test]
    fn w6_n5a_both_sector_interleave_exact_witness_and_exclusion() {
        // Asymmetric CSS code: n=5, H_X = [[0,1,2,3]], H_Z = [[0,1],[2,3]].
        // Z-sector: ker(H_X) has weight-1 vector [4] not in rowspace(H_Z) => d_Z = 1.
        // X-sector: ker(H_Z) has weight-1 vector [4] not in rowspace(H_X) => d_X = 1.
        // Now construct genuinely asymmetric distances d_X = 3, d_Z = 2:
        // H_X = [[0,1,2,3]], H_Z = [[0,1],[2,3]] on n=4 has k=1, d_Z=2 (e.g. [0,2]), d_X=2 ([0,1] is in H_Z, wait).
        // Better: repetition-like CSS code: n=6, H_X=[[0,1],[1,2],[3,4],[4,5]] (d_Z=3), H_Z=[[0,1,2,3,4,5]] (d_X=2)!
        let hx = vec![vec![0, 1], vec![1, 2], vec![3, 4], vec![4, 5]];
        let hz = vec![vec![0, 1, 2, 3, 4, 5]];
        let code = CSSCode::from_sparse(
            Some("w6_n5a_asym_dx2_dz3".into()),
            6,
            &hx,
            &hz,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        assert_eq!(code.k, 1);
        let plan = parse_protocol_plan("w30-auto", "auto", false);
        let tasks = build_tasks(
            &code,
            &[Sector::X, Sector::Z],
            "css",
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        assert!(tasks.iter().any(|t| t.problem.sector == Sector::X));
        assert!(tasks.iter().any(|t| t.problem.sector == Sector::Z));
        let mut args = CertifyArgs::default();
        args.timeout_secs = 30.0;
        let tier = TierConfig::default();

        // At cutoff=1: BOTH sectors must exclude!
        let mut floors = [None; 2];
        let (st1, _, _, _, _, _, wit1) = run_single_cutoff_with_exchange_and_chain(
            &code,
            &tasks,
            &plan,
            &args,
            1,
            &tier,
            &mut floors,
            Instant::now(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(st1, qedist_engine::SearchStatus::Excluded);
        assert!(wit1.is_none());

        // At cutoff=2: X has weight-2 witness while Z excludes (d_Z=3); must return verified witness!
        let (st2, _, _, _, _, _, wit2) = run_single_cutoff_with_exchange_and_chain(
            &code,
            &tasks,
            &plan,
            &args,
            2,
            &tier,
            &mut floors,
            Instant::now(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(st2, qedist_engine::SearchStatus::Witness);
        let (sup2, sec2) = wit2.expect("cutoff=2 witness");
        assert_eq!(sup2.len(), 2);
        assert_eq!(sec2, Sector::X);
        assert!(code.verify_witness_support_within_cutoff(&sup2, sec2, 2));

        // Reversed code (d_X = 3, d_Z = 2): X excludes at W=2 while Z has weight-2 witness!
        let code_rev = CSSCode::from_sparse(
            Some("w6_n5a_asym_dx3_dz2".into()),
            6,
            &hz,
            &hx,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let tasks_rev = build_tasks(
            &code_rev,
            &[Sector::X, Sector::Z],
            "css",
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        let mut floors_rev = [None; 2];
        let (st_rev, _, _, _, _, _, wit_rev) = run_single_cutoff_with_exchange_and_chain(
            &code_rev,
            &tasks_rev,
            &plan,
            &args,
            2,
            &tier,
            &mut floors_rev,
            Instant::now(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(st_rev, qedist_engine::SearchStatus::Witness);
        let (sup_r, sec_r) = wit_rev.expect("reversed cutoff=2 witness");
        assert_eq!(sup_r.len(), 2);
        assert_eq!(sec_r, Sector::Z);
        assert!(code_rev.verify_witness_support_within_cutoff(&sup_r, sec_r, 2));
    }

    #[test]
    fn w7_canon_bind_key_rejects_cross_transform_resume() {
        // Equivalent row spaces with distinct matrix or transform identities must have distinct
        // checkpoint digests. They cannot share a saved search.
        let hx = vec![vec![0, 1], vec![1, 2], vec![3, 4], vec![4, 5]];
        let hx_alt = vec![vec![0, 2], vec![1, 2], vec![3, 4], vec![4, 5]];
        let hz = vec![vec![0, 1, 2, 3, 4, 5]];
        let c_orig = CSSCode::from_sparse(None, 6, &hx, &hz, 1, vec![], None, &[], &[], None).unwrap();
        let c_alt =
            CSSCode::from_sparse(None, 6, &hx_alt, &hz, 1, vec![], None, &[], &[], None).unwrap();
        let tasks = build_tasks(
            &c_orig,
            &[Sector::Z],
            "css",
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        let args = CertifyArgs::default();
        let tier = TierConfig::default();
        let w6 = W6Flags::default();
        let base_plan = [7u8; 32];
        let h_none = bind_plan_with_orig_code_and_policy(
            base_plan,
            &c_orig,
            &c_orig,
            "NONE",
            &tasks,
            None,
            &args,
            2,
            &tier,
            "w30-auto",
            qedist_engine::state::CleanStripSector::Off,
            &w6,
        )
        .unwrap();
        let h_tag = bind_plan_with_orig_code_and_policy(
            base_plan,
            &c_orig,
            &c_orig,
            "W7-CANON-LOCAL-SPAN-QT9X36-V1",
            &tasks,
            None,
            &args,
            2,
            &tier,
            "w30-auto",
            qedist_engine::state::CleanStripSector::Off,
            &w6,
        )
        .unwrap();
        let h_mat = bind_plan_with_orig_code_and_policy(
            base_plan,
            &c_orig,
            &c_alt,
            "NONE",
            &tasks,
            None,
            &args,
            2,
            &tier,
            "w30-auto",
            qedist_engine::state::CleanStripSector::Off,
            &w6,
        )
        .unwrap();
        assert_ne!(h_none, h_tag, "transform tag change MUST alter BindKey");
        assert_ne!(h_none, h_mat, "transformed matrix change MUST alter BindKey");
        assert_ne!(h_tag, h_mat);
    }
}

