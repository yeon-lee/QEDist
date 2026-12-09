//! Multicore work-stealing scheduler with a direct single-thread path.
//! Workers split the remaining DFS branches and park when idle. Each branch belongs
//! to one task. Frontier construction and worker-local pruning can affect node counts.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crossbeam_deque::{Injector, Steal};

use crate::csr::CsrCode;
use crate::protocols::p0::{run_task_dispatched, DfsContext, NodeBudget};
use crate::protocols::SearchProtocol;
use crate::simd::{resolve_isa_level, IsaLevel};
use crate::state::{
    BranchOption, SearchResult, SearchState, SearchStatus, SolverConfig, SolverStats, Witness,
};

/// 64-byte cache-line-aligned wrapper eliminating cross-socket MESI false sharing at 32–96 cores (`W7-C5`).
#[repr(align(64))]
pub struct CachePadded<T>(pub T);

/// Self-contained subtree task for lock-free work-stealing.
/// Represents the exact DFS state `(selected, blocked)` plus optional stolen sibling slice.
#[derive(Clone, Debug)]
pub struct WorkTask {
    pub selected: Vec<u32>,
    pub blocked: Vec<u32>,
    /// If `Some(opts)`, donor already executed `prepare_node` and split off `[mid..opt_end)`.
    pub pending_options: Option<Vec<BranchOption>>,
    /// Start of the donor frame's sibling exclusions in `blocked`. A saved frontier
    /// only records the physical trail, so its reader uses zero to rescan that trail.
    pub sibling_scan_start: usize,
    pub root_effective_w: usize,
    /// Optional local frame budget (e.g. tightened by `S6a` local parity at the split frame).
    pub frame_budget: Option<usize>,
    /// Wave 20 Addendum 9 (`Cond W20-Prog-1`): index into `frontier_inflight` (`u32::MAX` if untracked).
    pub frontier_id: u32,
    /// Wave 29 LP-Track #1B (`+lpprice`): frozen parent signed-price checkpoint for `W25-INT-09` steals.
    pub lp_price_ckpt: Option<Arc<crate::protocols::w29_lp_price::LpPriceCheckpoint>>,
    // === W35-TIER ===
    /// Per-subtree runtime escalation tier (`0` = base, `1` = Tier-1 straggler, `2` = Tier-2 straggler).
    pub escalation_tier: u8,
}

/// Returns `true` iff any Wave-35 bounds engine (`w35_bounds_bridge`) is requested by
/// resolved tier (`Tier1` / `Tier2`) or explicit `+w35...` protocol flags.
/// Strictly `false` on default `Tier0` / `--tier off` -> zero overhead!
#[inline]
fn w35_bounds_needed(config: &SolverConfig) -> bool {
    config.tier.resolved_tier != crate::tier_controller::TierLevel::Tier0
        || config.w6.any_w35_bounds()
        || config.cleanstrip_sector.is_resolved()
        || config.auto_orbit_parity_bank_ids.is_some()
        || config.auto_orbit_parity_wire.is_some()
}

/// Read an owned preparation-cache snapshot up to the smaller of the RAM budget and
/// 500 MiB. Larger archives may be mapped read-only if they fit the configured budget.
fn load_optional_prep_cache(
    code: &CsrCode,
    config: &SolverConfig,
) -> Result<Option<crate::prep_cache::PrepCache>, String> {
    let Some(ref path) = config.tier.prep_cache_path else {
        return Ok(None);
    };
    if !path.exists() {
        return Ok(None);
    }
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("failed to stat prep cache '{}': {e}", path.display()))?;
    // Legacy 64B header-only manifest (`PrepCacheManifest`) contains no binary sections.
    if meta.len() == crate::tier_controller::PrepCacheManifest::HEADER_BYTES as u64 {
        return Ok(None);
    }
    let max_owned_bytes =
        crate::tier_controller::owned_prep_cache_max_bytes(config.tier.prep_ram_budget_mib);
    let user_budget_bytes = config
        .tier
        .prep_ram_budget_mib
        .saturating_mul(1024 * 1024);
    let fp = crate::prep_cache::CodeFingerprint::from_csr(code);
    if meta.len() <= max_owned_bytes {
        let cache = crate::prep_cache::PrepCache::load_owned_with_max_bytes(
            path,
            &fp,
            true,
            max_owned_bytes,
        )
        .map_err(|e| format!("failed to load prep cache '{}': {e}", path.display()))?;
        return Ok(Some(cache));
    }
    // Wave-12B (`#291`): ICC High-RAM caches (`> 500 MiB`, e.g., `14.5 GiB` `w <= 4` MITM)
    // load via read-only `mmap` when `--ram-budget-mb > 500` and file size fits budget; OSG
    // `<= 500 MiB` stays 100% safe `load_owned_with_max_bytes`.
    if config.tier.prep_ram_budget_mib > 500 && meta.len() <= user_budget_bytes {
        // SAFETY: `code_prep.bin` is published via atomic temp-file rename (`finish_atomic_to_disk`)
        // and treated strictly as read-only immutable archive for the entire solver invocation.
        let cache = unsafe {
            crate::prep_cache::PrepCache::load_mmap_with_verify(path, &fp, false)
        }
        .map_err(|e| format!("failed to mmap high-RAM prep cache '{}': {e}", path.display()))?;
        return Ok(Some(cache));
    }
    Err(format!(
        "prep cache '{}' ({} bytes) exceeds RAM budget / safe owned-load limit ({} bytes; --ram-budget-mb={} MiB)",
        path.display(),
        meta.len(),
        max_owned_bytes,
        config.tier.prep_ram_budget_mib,
    ))
}

/// Solve a single `CsrCode` problem with `config` and zero-cost `protocol`.
pub fn solve_problem<P: SearchProtocol>(
    code: &CsrCode,
    config: &SolverConfig,
    protocol: P,
) -> Result<SearchResult, String> {
    let start = Instant::now();
    let isa_level = resolve_isa_level(config.force_isa)?;
    let effective_w = if config.use_parity_cutoff && code.parity.even && (config.cutoff % 2 == 1) {
        config.cutoff.saturating_sub(1)
    } else {
        config.cutoff
    };

    // Wave-6 `CODE-W6-SEAL0` P0 fix: validate ANY ordinary `QDFRNT02` resume artifact BEFORE
    // returning early on `effective_w == 0 || code.root_reps.is_empty()` so mismatched campaigns
    // can NEVER bypass compatibility verification via parity-zero or root-empty tasks!
    if config.resume_frontier_loaded.is_some() || config.resume_frontier_path.is_some() {
        let loaded_arc: Arc<crate::frontier_split::FrontierCheckpointV2> =
            if let Some(ref pre) = config.resume_frontier_loaded {
                Arc::clone(pre)
            } else {
                Arc::new(crate::frontier_split::load_frontier_checkpoint_v2_verified(
                    config.resume_frontier_path.as_ref().unwrap(),
                )?)
            };
        let expected_binding = crate::frontier_split::FrontierRunBinding::from_run(
            code,
            &config.frontier_sector_key,
            &config.frontier_protocol_token,
            config.cutoff,
            effective_w,
            config.frontier_plan_sha256,
            &[],
        )?;
        loaded_arc.binding.verify_compatible(&expected_binding)?;
        crate::frontier_split::validate_frontier_tasks(&loaded_arc.remaining_tasks, code.n)?;
    }

    if effective_w == 0 || code.root_reps.is_empty() {
        if let Some(ref ckpt) = config.checkpoint {
            let matrices = crate::checkpoint::encode_csr_matrices(code);
            let frontier_bytes = crate::checkpoint::encode_frontier_tasks(&[]);
            let shard_pair = match (config.shard_index, config.shard_total) {
                (Some(i), Some(m)) => Some((i as u64, m as u64)),
                _ => None,
            };
            let mut policy = serde_json::json!({
                "schema": "w4-ckpt-v2",
                "use_coset_pruning": config.use_coset_pruning,
                "use_parity_cutoff": config.use_parity_cutoff,
                "proposed_additions": config.proposed_additions,
                "fractional_mode": config.fractional_mode,
                "repair_depth": config.repair_depth,
                "even_repair_cap": config.even_repair_cap,
                "cleanstrip_sector": config.cleanstrip_sector.as_str(),
                "w35_orbit_parity": config.w6.w35_orbit_parity,
                "frontier_plan_sha256": config.frontier_plan_sha256.as_slice(),
                "auto_orb_bank_ids": config.auto_orbit_parity_bank_ids.map(|(v, h)| (v.to_vec(), h.to_vec())),
                "want_expand": false,
                "seed_stats": SolverStats::default(),
            });
            // `w30j` `#1324`: bind the RESOLVED post-routing `W6Flags` (+ `w30_auto_class`) for `w30-auto`
            // (legacy tokens keep their exact pre-`w30j` `BindKey`).
            if config.w6.w30_auto {
                if let Some(o) = policy.as_object_mut() {
                    o.insert(
                        "w6_resolved".to_string(),
                        serde_json::json!(format!("{:?}", config.w6)),
                    );
                }
            }
            let bind_key = crate::checkpoint::bind(
                code.n as u64,
                code.m as u64,
                &matrices,
                &ckpt.sector_key,
                &ckpt.protocol_token,
                config.cutoff as i64,
                effective_w as u64,
                shard_pair,
                0,
                0,
                &frontier_bytes,
                &policy,
            )
            .map_err(|e| format!("checkpoint bind failed: {e}"))?;
            let mut db = ckpt
                .db
                .lock()
                .map_err(|_| "checkpoint mutex poisoned".to_string())?;
            let _ = db
                .attach(&bind_key, crate::checkpoint::decode_solver_stats)
                .map_err(|e| format!("checkpoint attach failed: {e}"))?;
            db.flush(true)
                .map_err(|e| format!("checkpoint initial sector flush failed: {e}"))?;
        }
        return Ok(SearchResult {
            status: SearchStatus::Excluded,
            cutoff: config.cutoff,
            effective_cutoff: effective_w,
            kernel_even: code.parity.even,
            witness: None,
            stats: SolverStats::default(),
            wall_s: start.elapsed().as_secs_f64(),
            tasks_spawned: 0,
            tasks_completed: 0,
            isa_level,
            completed_frontier_tasks: 0,
            total_frontier_tasks: 0,
            checkpoint_remaining_tasks: None,
            stop_reason: None,
            progress_pct: 100.0,
            shard_index: config.shard_index,
            shard_total: config.shard_total,
        });
    }

    let threads = config.threads.max(1);
    let single_thread_ok = threads == 1
        && config.shard_total.is_none()
        && config.shard_chain.is_empty()
        && !config.w6.w20_s85_wdeg
        && config.checkpoint.is_none()
        && !config.tier.straggler.enabled
        && config.frontier_ckpt_secs == 0
        && config.resume_frontier_path.is_none()
        && config.resume_frontier_loaded.is_none();

    let css_side = if config.css_side <= 1 { config.css_side } else { 0 };
    let mut preloaded_prep_cache: Option<crate::prep_cache::PrepCache> = None;
    let mut bounds_needed = w35_bounds_needed(config);
    // Wave-12B (`§5`): auto-activate `W35BoundsContext` when `--prep-cache` carries `W35BD512`
    // (`SectionKind::DualCokerBank`, `version == 2`, matching `css_side`), preserving 0 Tier-0 overhead
    // whenever `--prep-cache` is absent or lacks `v2`.
    if !bounds_needed && config.tier.prep_cache_path.is_some() {
        let maybe_pc = load_optional_prep_cache(code, config)?;
        if let Some(ref pc) = maybe_pc {
            if pc
                .section_entry(crate::prep_cache::SectionKind::DualCokerBank)
                .is_some_and(|e| e.version == 2 && e.flags == u32::from(css_side))
                || pc
                    .section_entry(crate::prep_cache::SectionKind::OrbitParityBank)
                    .is_some_and(|e| e.flags == u32::from(css_side))
            {
                bounds_needed = true;
            }
        }
        preloaded_prep_cache = maybe_pc;
    }

    if !bounds_needed {
        if single_thread_ok {
            return solve_single_thread(
                code,
                config,
                &protocol,
                effective_w,
                isa_level,
                start,
                None,
                None,
            );
        }
        return solve_multi_thread(
            code,
            config,
            &protocol,
            effective_w,
            isa_level,
            threads,
            start,
            None,
            None,
        );
    }

    // === W35-BOUNDS BRIDGE: build ONCE per problem with `Arc<CsrCode>` for 1-cycle `matches_code`! ===
    let code_arc = Arc::new(code.clone());
    let prep_cache = match preloaded_prep_cache {
        Some(pc) => Some(pc),
        None => load_optional_prep_cache(&code_arc, config)?,
    };
    let prep_bytes = prep_cache
        .as_ref()
        .map_or(0u64, |c| c.header().total_file_len);
    let mut bctx = crate::prep_cache::w35_bounds_bridge::W35BoundsContext::from_arc_for_sector(
        Arc::clone(&code_arc),
        css_side,
        prep_cache.as_ref(),
    );
    if config.cleanstrip_sector.is_resolved() {
        bctx.init_cleanstrip(code_arc.as_ref(), css_side);
    }
    // Initialize the orbit-parity bank after the sector split when requested by the flag
    // or the prepared `W35ORB01` section. Reuse the verified campaign bank if available.
    if let Some(ref wire) = config.auto_orbit_parity_wire {
        bctx.set_orbit_parity_wire_promoted(
            wire.0,
            wire.1.clone(),
            config.auto_orbit_parity_bank_ids,
        );
    } else if config.auto_orbit_parity_bank_ids.is_some() {
        bctx.set_expected_orbit_parity_bank_ids(config.auto_orbit_parity_bank_ids);
    }
    if config.w6.w35_orbit_parity
        || config.auto_orbit_parity_bank_ids.is_some()
        || prep_cache.as_ref().is_some_and(|pc| {
            pc.section_entry(crate::prep_cache::SectionKind::OrbitParityBank)
                .is_some_and(|e| e.flags == u32::from(css_side))
        })
    {
        let orb_ok = bctx.init_orbit_parity(
            code_arc.as_ref(),
            css_side,
            config.cleanstrip_sector.to_bridge_u8(),
        );
        if !orb_ok && config.auto_orbit_parity_bank_ids.is_some() {
            return Err(format!(
                "pinned W35ORB01 bank initialization failed for side={css_side} cleanstrip={}",
                config.cleanstrip_sector.as_str()
            ));
        }
    }
    if config.w6.w35_box_dual || (config.w6.w35_rc_cascade && !config.w6.w35_coker60) {
        bctx.init_box_dual(code_arc.as_ref());
    }
    let remaining_budget_bytes = config
        .tier
        .prep_ram_budget_mib
        .saturating_mul(1024 * 1024)
        .saturating_sub(prep_bytes);
    let want_qmitm = config.w6.w35_mitm_tail
        || config.w6.w35_qmitm
        || config.w6.w35_pack_k
        || config.w6.w35_prefix_dom
        || config.tier.resolved_tier != crate::tier_controller::TierLevel::Tier0;
    // Wave-7B (`#118`/`#122`): Decode prebuilt `QuotientMitmSector` directly from verified
    // `code_prep.bin` (`0` rebuild per shard!), dropping `prep_cache` immediately after;
    // on miss, fall back to `Profile::CompactExact3` (`<= 80 MiB` Bloom3+Exact3, NOT `IccExact3`!).
    let qmitm_sector = if want_qmitm {
        if let Some(action) = bctx.qmitm_action() {
            let from_cache = prep_cache.as_ref().and_then(|pc| {
                let sec_bytes = pc
                    .section_bytes(crate::prep_cache::SectionKind::QuotientMitmSector)
                    .map_or(0u64, |b| b.len() as u64);
                if sec_bytes > remaining_budget_bytes {
                    return None;
                }
                pc.decode_qmitm_sector_from_trusted_cache(action, css_side)
                    .ok()
                    .flatten()
            });
            drop(prep_cache);
            if from_cache.is_some() {
                from_cache
            } else if remaining_budget_bytes >= 16 * 1024 * 1024 {
                let c3 = crate::prep_cache::w35_bounds_qmitm::burnside_support_orbit_cap(action, 3)
                    .unwrap_or(u64::MAX);
                if c3 <= 4_000_000 {
                    let c4 =
                        crate::prep_cache::w35_bounds_qmitm::burnside_support_orbit_cap(action, 4)
                            .unwrap_or(u64::MAX);
                    let profile = if remaining_budget_bytes > 2048 * 1024 * 1024
                        && crate::prep_cache::w35_bounds_qmitm::plan_icc_section_pow2(c3, c4)
                            .is_ok()
                        && c4 <= 500_000
                    {
                        crate::prep_cache::w35_bounds_qmitm::Profile::IccHighRam
                    } else if remaining_budget_bytes >= 80 * 1024 * 1024
                        && crate::prep_cache::w35_bounds_qmitm::plan_compact_exact3_pow2(c3).is_ok()
                    {
                        crate::prep_cache::w35_bounds_qmitm::Profile::CompactExact3
                    } else {
                        crate::prep_cache::w35_bounds_qmitm::Profile::CompactOsg
                    };
                    bctx.build_qmitm_sector(
                        css_side,
                        profile,
                        crate::prep_cache::w35_bounds_qmitm::KeyScheme::FieldPhase,
                        0x5733_3551_4d49_544d,
                    )
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            drop(prep_cache);
            None
        }
    } else {
        drop(prep_cache);
        None
    };

    let mut res = if single_thread_ok {
        solve_single_thread(
            code_arc.as_ref(),
            config,
            &protocol,
            effective_w,
            isa_level,
            start,
            Some(&bctx),
            qmitm_sector.as_ref(),
        )?
    } else {
        solve_multi_thread(
            code_arc.as_ref(),
            config,
            &protocol,
            effective_w,
            isa_level,
            threads,
            start,
            Some(&bctx),
            qmitm_sector.as_ref(),
        )?
    };
    // Mint `CertifiedExclusionFloor` ONLY when every weight `1..=effective_w` across the entire
    // unanchored, unsharded, uncheckpointed sector was exhausted (`#100` item 3).
    if res.status == SearchStatus::Excluded
        && res.effective_cutoff > 0
        && res.effective_cutoff == effective_w
        && res.completed_frontier_tasks == res.total_frontier_tasks
        && !code_arc.is_anchor_subproblem
        && code_arc.anchor_site == 0
        && !code_arc.anchor_coset_certified
        && !config.cleanstrip_sector.is_resolved()
        && config.checkpoint.is_none()
        && config.frontier_ckpt_secs == 0
        && config.shard_total.is_none()
        && config.shard_chain.is_empty()
        && config.resume_frontier_loaded.is_none()
        && config.resume_frontier_path.is_none()
    {
        res.stats.exclusion_floor_cert = Some(
            crate::state::CertifiedExclusionFloor::from_solver(
                bctx.code_fingerprint().0,
                css_side,
                res.effective_cutoff,
            ),
        );
    }
    Ok(res)
}

fn incomplete_reason(node_budget: Option<&NodeBudget>, interrupted: bool) -> &'static str {
    if interrupted {
        "interrupted"
    } else if node_budget.is_some_and(NodeBudget::refused) {
        "node_cap"
    } else {
        "timeout"
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_single_thread<'a, P: SearchProtocol>(
    code: &'a CsrCode,
    config: &'a SolverConfig,
    protocol: &'a P,
    effective_w: usize,
    isa_level: IsaLevel,
    start: Instant,
    w35_bounds_ctx: Option<&'a crate::prep_cache::w35_bounds_bridge::W35BoundsContext>,
    w35_qmitm_sector: Option<&'a crate::prep_cache::w35_bounds_qmitm::QuotientSector<'a>>,
) -> Result<SearchResult, String> {
    let global_stop = AtomicBool::new(false);
    let node_budget = NodeBudget::for_cap(config.node_cap);
    let mut state = SearchState::new(code, effective_w.min(code.n));
    if config.dump_s18_survivors.is_some() && config.dump_s18_max > 0 {
        state.s18_survivor_reservoir = Some(crate::tier_controller::S18SurvivorReservoir::new(
            config.dump_s18_max,
            0,
        ));
    }
    let next_heartbeat_sec = CachePadded(AtomicU64::new(config.heartbeat_secs));
    let total_nodes_approx = CachePadded(AtomicU64::new(0));
    let completed_frontier_atomic = CachePadded(AtomicU64::new(0));
    let ctx = DfsContext {
        code,
        config,
        protocol,
        isa_level,
        start,
        global_stop: &global_stop,
        node_budget: node_budget.as_ref(),
        idle_workers: None,
        parked_workers: None,
        injector: None,
        spawned_counter: None,
        active_tasks: None,
        wake_pair: None,
        frontier_inflight: None,
        frontier_roots: None,
        completed_frontier_tasks: Some(&completed_frontier_atomic.0),
        total_frontier_tasks: code.root_reps.len() as u64,
        next_heartbeat_sec: if config.heartbeat_secs > 0 {
            Some(&next_heartbeat_sec.0)
        } else {
            None
        },
        total_nodes_approx: Some(&total_nodes_approx.0),
        escalation_tier: 0,
        straggler_max_tier: 0,
        straggler_node_threshold: 0,
        straggler_min_budget: 0,
        frontier_tier: None,
        straggler_peels: None,
        frontier_ckpt_stop: None,
        drain_sink: None,
        w35_bounds_ctx,
        w35_qmitm_sector,
    };

    let mut completed = 0u64;
    let total_roots = code.root_reps.len() as u64;

    for (root_idx, &v) in code.root_reps.iter().enumerate() {
        state.reset(code);
        for site in code.anchor_site..=v {
            state.block_site(code, site);
        }
        let Some(root_w) = protocol.on_root_start(code, &mut state, root_idx, v, effective_w) else {
            completed += 1;
            completed_frontier_atomic.0.store(completed, Ordering::Relaxed);
            continue;
        };
        if root_w == 0 {
            completed += 1;
            completed_frontier_atomic.0.store(completed, Ordering::Relaxed);
            continue;
        }
        state.wdeg_min_depth = config.w6.effective_wdeg_min_depth(
            code,
            root_w,
            state.a1b_root_has_nontrivial_stab,
        );
        state.flip_add(code, v, config.use_coset_pruning);
        if config.w6.w29_lp_price_needed(code) && crate::protocols::w29_lp_price::supported(code) {
            state
                .w29_lp_price
                .get_or_insert_with(|| {
                    Box::new(crate::protocols::w29_lp_price::LpPriceState::new(
                        code.n, code.m,
                    ))
                })
                .clear();
        } else if let Some(ref mut lp) = state.w29_lp_price {
            lp.clear();
        }
        run_task_dispatched(&ctx, &mut state, root_w, 1, None, None, u32::MAX);
        state.flip_remove(code, v, config.use_coset_pruning);

        if state.found.is_some() || state.incomplete {
            break;
        }
        completed += 1;
        completed_frontier_atomic.0.store(completed, Ordering::Relaxed);
    }

    let status = if state.found.is_some() {
        SearchStatus::Witness
    } else if state.incomplete || completed < total_roots {
        SearchStatus::Incomplete
    } else {
        SearchStatus::Excluded
    };
    let progress_pct = if total_roots == 0 {
        100.0
    } else {
        (completed as f64) * 100.0 / (total_roots as f64)
    };

    if let (Some(ref dump_path), Some(res)) = (
        &config.dump_s18_survivors,
        state.s18_survivor_reservoir.take(),
    ) {
        let css_side = if config.css_side <= 1 { config.css_side } else { 0 };
        let fp = crate::prep_cache::CodeFingerprint::from_csr(code).0;
        let surv_file = crate::tier_controller::S18SurvivorReservoir::merge_and_finalize(
            vec![res],
            config.dump_s18_max,
            fp,
            css_side,
            code.n as u32,
            code.m as u32,
            code.g as u32,
        );
        crate::tier_controller::write_w35surv1_atomic(dump_path, &surv_file)?;
    }

    Ok(SearchResult {
        status,
        cutoff: config.cutoff,
        effective_cutoff: effective_w,
        kernel_even: code.parity.even,
        witness: state.found,
        stats: state.stats,
        wall_s: start.elapsed().as_secs_f64(),
        tasks_spawned: total_roots,
        tasks_completed: completed,
        isa_level,
        completed_frontier_tasks: completed,
        total_frontier_tasks: total_roots,
        checkpoint_remaining_tasks: None,
        stop_reason: (status == SearchStatus::Incomplete)
            .then(|| incomplete_reason(node_budget.as_ref(), false)),
        progress_pct,
        shard_index: config.shard_index,
        shard_total: config.shard_total,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_multi_thread<'a, P: SearchProtocol>(
    code: &'a CsrCode,
    config: &'a SolverConfig,
    protocol: &'a P,
    effective_w: usize,
    isa_level: IsaLevel,
    threads: usize,
    start: Instant,
    w35_bounds_ctx: Option<&'a crate::prep_cache::w35_bounds_bridge::W35BoundsContext>,
    w35_qmitm_sector: Option<&'a crate::prep_cache::w35_bounds_qmitm::QuotientSector<'a>>,
) -> Result<SearchResult, String> {
    let budget = NodeBudget::for_cap(config.node_cap);
    let node_budget = budget.as_ref();
    let injector: Injector<WorkTask> = Injector::new();
    let global_stop = CachePadded(AtomicBool::new(false));
    let any_incomplete = CachePadded(AtomicBool::new(false));
    let idle_workers = CachePadded(AtomicUsize::new(0));
    let parked_workers = CachePadded(AtomicUsize::new(0));
    let active_tasks = CachePadded(AtomicUsize::new(0));
    let tasks_spawned = CachePadded(AtomicU64::new(0));
    let tasks_completed = CachePadded(AtomicU64::new(0));
    let completed_frontier_tasks = CachePadded(AtomicU64::new(0));
    let next_heartbeat_sec = CachePadded(AtomicU64::new(config.heartbeat_secs));
    let total_nodes_approx = CachePadded(AtomicU64::new(0));
    let wake_pair = (Mutex::new(()), Condvar::new());
    let best_witness: Mutex<Option<Witness>> = Mutex::new(None);
    let merged_stats: Mutex<SolverStats> = Mutex::new(SolverStats::default());

    // === W35-ACCEL1 ===
    let frontier_ckpt_on = config.frontier_ckpt_secs > 0 && config.frontier_ckpt_out.is_some();
    let is_resuming_frontier =
        config.resume_frontier_loaded.is_some() || config.resume_frontier_path.is_some();

    let mut frontier_tasks: Vec<WorkTask>;
    let mut want_expand = false;
    let mut effective_target_min = 32usize;
    let mut seed_stats = SolverStats::default();
    let mut outgoing_chain: Vec<(usize, usize)> = Vec::new();

    if is_resuming_frontier {
        // Use the verified snapshot selected by the caller to avoid reopening the path.
        let loaded_arc: Arc<crate::frontier_split::FrontierCheckpointV2> =
            if let Some(ref pre) = config.resume_frontier_loaded {
                Arc::clone(pre)
            } else {
                Arc::new(crate::frontier_split::load_frontier_checkpoint_v2_verified(
                    config.resume_frontier_path.as_ref().unwrap(),
                )?)
            };
        let expected_binding = crate::frontier_split::FrontierRunBinding::from_run(
            code,
            &config.frontier_sector_key,
            &config.frontier_protocol_token,
            config.cutoff,
            effective_w,
            config.frontier_plan_sha256,
            &[],
        )?;
        loaded_arc.binding.verify_compatible(&expected_binding)?;
        crate::frontier_split::validate_frontier_tasks(&loaded_arc.remaining_tasks, code.n)?;

        let (si, st) = (
            config.shard_index.unwrap_or(0),
            config.shard_total.unwrap_or(1),
        );
        frontier_tasks =
            crate::frontier_split::slice_child_shard(loaded_arc.remaining_tasks.clone(), si, st);
        // Record the entire parent chain and current child slice if this child writes a new checkpoint.
        for &(psi, pst) in &loaded_arc.binding.shard_chain {
            outgoing_chain.push((psi as usize, pst as usize));
        }
        if config.shard_total.is_some() {
            outgoing_chain.push((si, st));
        }
    } else {
        // Resumed campaigns may specify nested shard slices for subsequent sectors.
        // A single `--shard` selection is the one-level case.
        let active_chain: Vec<(usize, usize)> = if !config.shard_chain.is_empty() {
            config.shard_chain.clone()
        } else if let (Some(si), Some(st)) = (config.shard_index, config.shard_total) {
            vec![(si, st)]
        } else {
            Vec::new()
        };
        outgoing_chain = active_chain.clone();
        let level0_shard_total: Option<usize> = active_chain
            .first()
            .map(|&(_, st)| st)
            .or(config.shard_total);

        // Seed initial root orbit tasks into deterministic frontier list.
        let mut seed_state = SearchState::new(code, effective_w.min(code.n));
        frontier_tasks = Vec::with_capacity(code.root_reps.len().max(32));
        for (root_idx, &v) in code.root_reps.iter().enumerate() {
            seed_state.reset(code);
            for site in code.anchor_site..=v {
                seed_state.block_site(code, site);
            }
            let Some(root_w) =
                protocol.on_root_start(code, &mut seed_state, root_idx, v, effective_w)
            else {
                continue;
            };
            if root_w == 0 {
                continue;
            }
            let blocked = seed_state.block_trail.clone();
            frontier_tasks.push(WorkTask {
                selected: vec![v as u32],
                blocked,
                pending_options: None,
                sibling_scan_start: 0,
                root_effective_w: root_w,
                frame_budget: None,
                frontier_id: u32::MAX,
                lp_price_ckpt: None,
                escalation_tier: config.tier.resolved_tier.as_u8(),
            });
        }

        // Wave 20 Addendum 9 + Wave 21 `W21-CPU-3` + Wave 25B `G11-2` + Addendum 17b `-t` resume invariance:
        let default_target_min = if config.w6.w25b_cpu {
            (threads * 4).max(64)
        } else if config.w6.w21_clean_cpu {
            (threads * 2).max(32)
        } else {
            32usize
        };
        let saved_unsharded_target: Option<usize> = if level0_shard_total.is_none() {
            config.checkpoint.as_ref().and_then(|ckpt| {
                ckpt.db
                    .lock()
                    .ok()
                    .and_then(|db| db.saved_target(&ckpt.sector_key))
                    .map(|t| t as usize)
            })
        } else {
            None
        };
        let base_target_min = saved_unsharded_target.unwrap_or(default_target_min);
        want_expand = level0_shard_total.is_some()
            || (config.w6.w20_cpu_opt
                && config.cutoff >= 16
                && frontier_tasks.len() < base_target_min
                && !(!P::ENABLE_W6 && P::HOOK_ON_SIBLING_ADVANCE));
        // Use the parent shard count so resumed children and their parent’s unsplit
        // siblings use the same initial frontier.
        effective_target_min = level0_shard_total
            .map(|st| {
                if config.w6.w25b_cpu {
                    st.saturating_mul(16).max(64)
                } else {
                    st.saturating_mul(4).max(32)
                }
            })
            .unwrap_or(base_target_min);
        if want_expand && !frontier_tasks.is_empty() {
            let initial_roots = frontier_tasks.len() as u64;
            let mut seed_witness: Option<Witness> = None;
            let mut seed_incomplete = false;
            crate::protocols::p0::expand_frontier_tasks::<P>(
                code,
                config,
                protocol,
                isa_level,
                start,
                &global_stop.0,
                node_budget,
                level0_shard_total.is_some(),
                &mut frontier_tasks,
                &mut seed_stats,
                &mut seed_witness,
                &mut seed_incomplete,
                effective_target_min,
            );
            {
                let mut g = merged_stats.lock().unwrap();
                g.merge(&seed_stats);
            }
            if let Some(w) = seed_witness {
                return Ok(SearchResult {
                    status: SearchStatus::Witness,
                    cutoff: config.cutoff,
                    effective_cutoff: effective_w,
                    kernel_even: code.parity.even,
                    witness: Some(w),
                    stats: merged_stats.into_inner().unwrap(),
                    wall_s: start.elapsed().as_secs_f64(),
                    tasks_spawned: initial_roots,
                    tasks_completed: 0,
                    isa_level,
                    completed_frontier_tasks: 0,
                    total_frontier_tasks: initial_roots,
                    checkpoint_remaining_tasks: None,
                    stop_reason: None,
                    progress_pct: 0.0,
                    shard_index: config.shard_index,
                    shard_total: config.shard_total,
                });
            }
            if seed_incomplete {
                return Ok(SearchResult {
                    status: SearchStatus::Incomplete,
                    cutoff: config.cutoff,
                    effective_cutoff: effective_w,
                    kernel_even: code.parity.even,
                    witness: None,
                    stats: merged_stats.into_inner().unwrap(),
                    wall_s: start.elapsed().as_secs_f64(),
                    tasks_spawned: initial_roots,
                    tasks_completed: 0,
                    isa_level,
                    completed_frontier_tasks: 0,
                    total_frontier_tasks: initial_roots,
                    checkpoint_remaining_tasks: None,
                    stop_reason: Some(incomplete_reason(
                        node_budget,
                        config.checkpoint.is_some() && crate::checkpoint::eviction::requested(),
                    )),
                    progress_pct: 0.0,
                    shard_index: config.shard_index,
                    shard_total: config.shard_total,
                });
            }
        }

        // Apply the slices in order so unsplit parents and re-sharded children
        // cover disjoint parts of the frontier.
        if !active_chain.is_empty() {
            frontier_tasks =
                crate::frontier_split::slice_shard_chain(frontier_tasks, &active_chain);
        }
    }

    let frontier_binding = if frontier_ckpt_on {
        Some(crate::frontier_split::FrontierRunBinding::from_run(
            code,
            &config.frontier_sector_key,
            &config.frontier_protocol_token,
            config.cutoff,
            effective_w,
            config.frontier_plan_sha256,
            &outgoing_chain,
        )?)
    } else {
        None
    };

    let total_frontier_tasks = frontier_tasks.len() as u64;

    // Addendum 17b (`Theorem W27-Ckpt.1`): attach canonical BindKey & restore completed frontier IDs!
    let mut restored_done: std::collections::BTreeMap<u32, SolverStats> =
        std::collections::BTreeMap::new();
    if let Some(ref ckpt) = config.checkpoint {
        let total_u32 = u32::try_from(frontier_tasks.len())
            .ok()
            .filter(|&n| n < u32::MAX)
            .ok_or_else(|| "frontier task count exceeds u32 checkpoint limit".to_string())?;
        let matrices = crate::checkpoint::encode_csr_matrices(code);
        let frontier_bytes = crate::checkpoint::encode_frontier_tasks(&frontier_tasks);
        let shard_pair = match (config.shard_index, config.shard_total) {
            (Some(i), Some(m)) => Some((i as u64, m as u64)),
            _ => None,
        };
        let mut policy = serde_json::json!({
            "schema": "w4-ckpt-v2",
            "use_coset_pruning": config.use_coset_pruning,
            "use_parity_cutoff": config.use_parity_cutoff,
            "proposed_additions": config.proposed_additions,
            "fractional_mode": config.fractional_mode,
            "repair_depth": config.repair_depth,
            "even_repair_cap": config.even_repair_cap,
            "cleanstrip_sector": config.cleanstrip_sector.as_str(),
            "w35_orbit_parity": config.w6.w35_orbit_parity,
            "frontier_plan_sha256": config.frontier_plan_sha256.as_slice(),
            "auto_orb_bank_ids": config.auto_orbit_parity_bank_ids.map(|(v, h)| (v.to_vec(), h.to_vec())),
            "want_expand": want_expand,
            "seed_stats": seed_stats,
        });
        if config.w6.w30_auto {
            if let Some(o) = policy.as_object_mut() {
                o.insert(
                    "w6_resolved".to_string(),
                    serde_json::json!(format!("{:?}", config.w6)),
                );
            }
        }
        if config.tier.straggler.enabled
            || config.tier.resolved_tier != crate::tier_controller::TierLevel::Tier0
        {
            if let Some(o) = policy.as_object_mut() {
                o.insert(
                    "w35_tier".to_string(),
                    serde_json::json!({
                        "resolved_tier": config.tier.resolved_tier.as_u8(),
                        "straggler": config.tier.straggler,
                    }),
                );
            }
        }
        let bind_key = crate::checkpoint::bind(
            code.n as u64,
            code.m as u64,
            &matrices,
            &ckpt.sector_key,
            &ckpt.protocol_token,
            config.cutoff as i64,
            effective_w as u64,
            shard_pair,
            effective_target_min as u64,
            total_u32,
            &frontier_bytes,
            &policy,
        )
        .map_err(|e| format!("checkpoint bind failed: {e}"))?;
        let mut db = ckpt
            .db
            .lock()
            .map_err(|_| "checkpoint mutex poisoned".to_string())?;
        restored_done = db
            .attach(&bind_key, crate::checkpoint::decode_solver_stats)
            .map_err(|e| format!("checkpoint attach failed: {e}"))?;
        db.flush(true)
            .map_err(|e| format!("checkpoint initial sector flush failed: {e}"))?;
    }

    let ckpt_active = config.checkpoint.is_some();
    let straggler_on = config.tier.straggler.enabled && config.tier.straggler.max_tier > 0;
    let straggler_max_tier = if straggler_on {
        config.tier.straggler.max_tier.min(2)
    } else {
        0u8
    };
    let straggler_cfgs: Option<[SolverConfig; 3]> = if straggler_on {
        Some([
            config.clone(),
            crate::tier_controller::build_straggler_config_for_code(config, code, 1),
            crate::tier_controller::build_straggler_config_for_code(config, code, 2),
        ])
    } else {
        None
    };
    let frontier_tier: Vec<CachePadded<AtomicU8>> = if straggler_on {
        (0..frontier_tasks.len())
            .map(|_| CachePadded(AtomicU8::new(0)))
            .collect()
    } else {
        Vec::new()
    };
    let straggler_peels = CachePadded(AtomicU64::new(0));
    let frontier_inflight: Vec<CachePadded<AtomicUsize>> = if ckpt_active {
        Vec::new()
    } else {
        (0..frontier_tasks.len())
            .map(|_| CachePadded(AtomicUsize::new(1)))
            .collect()
    };
    let frontier_roots: Vec<CachePadded<crate::checkpoint::Root<SolverStats>>> = if ckpt_active {
        (0..frontier_tasks.len())
            .map(|fid| {
                CachePadded(crate::checkpoint::Root::new(
                    !restored_done.contains_key(&(fid as u32)),
                ))
            })
            .collect()
    } else {
        Vec::new()
    };

    if ckpt_active {
        let mut g = merged_stats.lock().unwrap();
        for st in restored_done.values() {
            g.merge(st);
        }
        completed_frontier_tasks
            .0
            .store(restored_done.len() as u64, Ordering::Release);
    }

    for (fid, mut task) in frontier_tasks.into_iter().enumerate() {
        let fid_u32 = fid as u32;
        if ckpt_active && restored_done.contains_key(&fid_u32) {
            continue;
        }
        task.frontier_id = fid_u32;
        tasks_spawned.0.fetch_add(1, Ordering::Relaxed);
        active_tasks.0.fetch_add(1, Ordering::AcqRel);
        injector.push(task);
    }

    if active_tasks.0.load(Ordering::Acquire) == 0 {
        let comp_f = completed_frontier_tasks.0.load(Ordering::Acquire);
        return Ok(SearchResult {
            status: SearchStatus::Excluded,
            cutoff: config.cutoff,
            effective_cutoff: effective_w,
            kernel_even: code.parity.even,
            witness: None,
            stats: merged_stats.into_inner().unwrap(),
            wall_s: start.elapsed().as_secs_f64(),
            tasks_spawned: 0,
            tasks_completed: 0,
            isa_level,
            completed_frontier_tasks: comp_f,
            total_frontier_tasks,
            checkpoint_remaining_tasks: None,
            stop_reason: None,
            progress_pct: 100.0,
            shard_index: config.shard_index,
            shard_total: config.shard_total,
        });
    }

    let ckpt_err: Mutex<Option<String>> = Mutex::new(None);
    let ckpt_interrupted = CachePadded(AtomicBool::new(false));
    let frontier_ckpt_stop = CachePadded(AtomicBool::new(false));
    let drain_sink: Mutex<Vec<WorkTask>> = Mutex::new(Vec::new());
    let merged_reservoirs: Mutex<Vec<crate::tier_controller::S18SurvivorReservoir>> =
        Mutex::new(Vec::new());
    let dump_s18_active = config.dump_s18_survivors.is_some() && config.dump_s18_max > 0;

    std::thread::scope(|scope| {
        let (ckpt_tx, serve_handle) = if let Some(ref ckpt) = config.checkpoint {
            let (tx, rx) = std::sync::mpsc::channel::<crate::checkpoint::Completion>();
            let db_arc = std::sync::Arc::clone(&ckpt.db);
            let global_stop = &global_stop.0;
            let any_incomplete = &any_incomplete.0;
            let wake_pair = &wake_pair;
            let completed_frontier_tasks = &completed_frontier_tasks.0;
            let ckpt_err = &ckpt_err;
            let ckpt_interrupted = &ckpt_interrupted.0;
            let h = scope.spawn(move || {
                let mut db_guard = match db_arc.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        *ckpt_err.lock().unwrap() = Some("checkpoint mutex poisoned".into());
                        any_incomplete.store(true, Ordering::Release);
                        global_stop.store(true, Ordering::Release);
                        let (lock, cv) = wake_pair;
                        let _g = lock.lock().unwrap();
                        cv.notify_all();
                        return;
                    }
                };
                let res = crate::checkpoint::serve(
                    &mut db_guard,
                    rx,
                    crate::checkpoint::eviction::requested,
                    || {
                        any_incomplete.store(true, Ordering::Release);
                        global_stop.store(true, Ordering::Release);
                        let (lock, cv) = wake_pair;
                        let _g = lock.lock().unwrap();
                        cv.notify_all();
                    },
                    |_sector| {
                        completed_frontier_tasks.fetch_add(1, Ordering::Release);
                    },
                );
                match res {
                    Ok(was_interrupted) => {
                        if was_interrupted {
                            ckpt_interrupted.store(true, Ordering::Release);
                        }
                    }
                    Err(e) => {
                        *ckpt_err.lock().unwrap() = Some(format!("checkpoint I/O error: {e}"));
                        any_incomplete.store(true, Ordering::Release);
                        global_stop.store(true, Ordering::Release);
                        let (lock, cv) = wake_pair;
                        let _g = lock.lock().unwrap();
                        cv.notify_all();
                    }
                }
            });
            (Some(tx), Some(h))
        } else {
            (None, None)
        };

        for tid in 0..threads {
            let injector = &injector;
            let global_stop = &global_stop.0;
            let any_incomplete = &any_incomplete.0;
            let idle_workers = &idle_workers.0;
            let parked_workers = &parked_workers.0;
            let active_tasks = &active_tasks.0;
            let tasks_spawned = &tasks_spawned.0;
            let tasks_completed = &tasks_completed.0;
            let completed_frontier_tasks = &completed_frontier_tasks.0;
            let frontier_inflight = &frontier_inflight;
            let frontier_roots = &frontier_roots;
            let frontier_tier = &frontier_tier;
            let straggler_cfgs = &straggler_cfgs;
            let straggler_peels = &straggler_peels.0;
            let next_heartbeat_sec = &next_heartbeat_sec.0;
            let total_nodes_approx = &total_nodes_approx.0;
            let wake_pair = &wake_pair;
            let best_witness = &best_witness;
            let merged_stats = &merged_stats;
            let ckpt_err = &ckpt_err;
            let frontier_ckpt_stop = &frontier_ckpt_stop.0;
            let drain_sink = &drain_sink;
            let merged_reservoirs = &merged_reservoirs;
            let worker_tx = ckpt_tx.clone();
            let sector_key = config
                .checkpoint
                .as_ref()
                .map(|c| c.sector_key.clone());

            std::thread::Builder::new()
                .stack_size(32 * 1024 * 1024)
                .spawn_scoped(scope, move || {
                let lazy_worker_state = config.w6.w26_sym_canon
                    || config.w6.w26_r3a_s87_5bin
                    || config.w6.w27_p1_tjoin
                    || config.w6.w28_sym_fast;
                let make_worker_state = || {
                    let mut st = SearchState::new(code, effective_w.min(code.n));
                    if dump_s18_active {
                        st.s18_survivor_reservoir = Some(
                            crate::tier_controller::S18SurvivorReservoir::new(
                                config.dump_s18_max,
                                tid,
                            ),
                        );
                    }
                    st
                };
                let mut state_opt = if lazy_worker_state {
                    None
                } else {
                    Some(make_worker_state())
                };
                let mut ctx = DfsContext {
                    code,
                    config,
                    protocol,
                    isa_level,
                    start,
                    global_stop,
                    node_budget,
                    idle_workers: Some(idle_workers),
                    parked_workers: Some(parked_workers),
                    injector: Some(injector),
                    spawned_counter: Some(tasks_spawned),
                    active_tasks: Some(active_tasks),
                    wake_pair: Some(wake_pair),
                    frontier_inflight: if ckpt_active {
                        None
                    } else {
                        Some(frontier_inflight.as_slice())
                    },
                    frontier_roots: if ckpt_active {
                        Some(frontier_roots.as_slice())
                    } else {
                        None
                    },
                    completed_frontier_tasks: Some(completed_frontier_tasks),
                    total_frontier_tasks,
                    next_heartbeat_sec: if config.heartbeat_secs > 0 {
                        Some(next_heartbeat_sec)
                    } else {
                        None
                    },
                    total_nodes_approx: Some(total_nodes_approx),
                    escalation_tier: 0,
                    straggler_max_tier,
                    straggler_node_threshold: 0,
                    straggler_min_budget: config.tier.straggler.min_budget,
                    frontier_tier: if straggler_on {
                        Some(frontier_tier.as_slice())
                    } else {
                        None
                    },
                    straggler_peels: if straggler_on {
                        Some(straggler_peels)
                    } else {
                        None
                    },
                    frontier_ckpt_stop: if frontier_ckpt_on {
                        Some(frontier_ckpt_stop)
                    } else {
                        None
                    },
                    drain_sink: if frontier_ckpt_on {
                        Some(drain_sink)
                    } else {
                        None
                    },
                    w35_bounds_ctx,
                    w35_qmitm_sector,
                };

                let mut is_idle = false;
                let mut spin_count = 0u32;

                loop {
                    if global_stop.load(Ordering::Acquire) {
                        break;
                    }
                    if frontier_ckpt_on {
                        if frontier_ckpt_stop.load(Ordering::Acquire) {
                            break;
                        }
                        if start.elapsed().as_secs() >= config.frontier_ckpt_secs {
                            frontier_ckpt_stop.store(true, Ordering::Release);
                            let (lock, cv) = wake_pair;
                            let _g = lock.lock().unwrap();
                            cv.notify_all();
                            break;
                        }
                    }

                    let task = loop {
                        match injector.steal() {
                            Steal::Success(t) => break Some(t),
                            Steal::Empty => break None,
                            Steal::Retry => std::hint::spin_loop(),
                        }
                    };

                    if let Some(task) = task {
                        if is_idle {
                            idle_workers.fetch_sub(1, Ordering::AcqRel);
                            is_idle = false;
                        }
                        spin_count = 0;

                        let state = state_opt.get_or_insert_with(make_worker_state);

                        if straggler_on {
                            // Strictly per-subtree escalation tier (never bleeds to unrelated siblings).
                            let task_tier = task.escalation_tier.min(straggler_max_tier);
                            ctx.escalation_tier = task_tier;
                            ctx.straggler_node_threshold =
                                config.tier.straggler.threshold_for_tier(task_tier);
                            if let Some(ref cfgs) = straggler_cfgs {
                                ctx.config = &cfgs[task_tier as usize];
                            }
                        }

                        if ckpt_active {
                            state.stats = SolverStats::default();
                        }
                        state.reset(code);
                        for &b in &task.blocked {
                            state.block_site(code, b as usize);
                        }
                        for &s in &task.selected {
                            state.flip_add(code, s as usize, config.use_coset_pruning);
                        }
                        if let Some(&root_v) = task.selected.first() {
                            protocol.on_task_start(code, state, root_v as usize);
                        }
                        let depth = task.selected.len();
                        state.wdeg_min_depth = config.w6.effective_wdeg_min_depth(
                            code,
                            task.root_effective_w,
                            state.a1b_root_has_nontrivial_stab,
                        );
                        if config.w6.w29_lp_price_needed(code)
                            && crate::protocols::w29_lp_price::supported(code)
                        {
                            let lp = state.w29_lp_price.get_or_insert_with(|| {
                                Box::new(crate::protocols::w29_lp_price::LpPriceState::new(
                                    code.n, code.m,
                                ))
                            });
                            if let Some(ref ckpt) = task.lp_price_ckpt {
                                lp.restore_from_checkpoint(
                                    code,
                                    ckpt,
                                    &state.selected_list,
                                    &state.block_trail,
                                    &state.free_mask,
                                    &state.syndrome,
                                );
                            } else {
                                lp.clear();
                            }
                        } else if let Some(ref mut lp) = state.w29_lp_price {
                            lp.clear();
                        }
                        state.parent_blk_mark = task.sibling_scan_start;
                        run_task_dispatched(
                            &ctx,
                            state,
                            task.root_effective_w,
                            depth,
                            task.frame_budget,
                            task.pending_options.as_deref(),
                            task.frontier_id,
                        );

                        if let Some(w) = state.found.take() {
                            if ckpt_active {
                                let part = std::mem::take(&mut state.stats);
                                {
                                    let mut g = merged_stats.lock().unwrap();
                                    g.merge(&part);
                                }
                                if task.frontier_id != u32::MAX {
                                    let _ = frontier_roots[task.frontier_id as usize].0.release(
                                        part,
                                        false,
                                        |acc, p| acc.merge(&p),
                                    );
                                }
                            }
                            let mut guard = best_witness.lock().unwrap();
                            let replace = match &*guard {
                                None => true,
                                Some(prev) => w.weight < prev.weight,
                            };
                            if replace {
                                *guard = Some(w);
                            }
                            global_stop.store(true, Ordering::Release);
                            active_tasks.fetch_sub(1, Ordering::AcqRel);
                            let (lock, cv) = wake_pair;
                            let _g = lock.lock().unwrap();
                            cv.notify_all();
                            break;
                        }
                        if state.incomplete {
                            if ckpt_active && task.frontier_id != u32::MAX {
                                let part = std::mem::take(&mut state.stats);
                                merged_stats.lock().unwrap().merge(&part);
                                let _ = frontier_roots[task.frontier_id as usize].0.release(
                                    part,
                                    false,
                                    |acc, p| acc.merge(&p),
                                );
                            }
                            any_incomplete.store(true, Ordering::Release);
                            global_stop.store(true, Ordering::Release);
                            active_tasks.fetch_sub(1, Ordering::AcqRel);
                            let (lock, cv) = wake_pair;
                            let _g = lock.lock().unwrap();
                            cv.notify_all();
                            break;
                        }
                        if frontier_ckpt_on && frontier_ckpt_stop.load(Ordering::Acquire) {
                            active_tasks.fetch_sub(1, Ordering::AcqRel);
                            let (lock, cv) = wake_pair;
                            let _g = lock.lock().unwrap();
                            cv.notify_all();
                            break;
                        }
                        if ckpt_active {
                            let part = std::mem::take(&mut state.stats);
                            // Report work spent, including partial roots. Persist only exhausted roots.
                            merged_stats.lock().unwrap().merge(&part);
                            let exhausted = !global_stop.load(Ordering::Acquire)
                                && !crate::checkpoint::eviction::requested();
                            if task.frontier_id != u32::MAX {
                                let fid = task.frontier_id;
                                if let Some(root_total) = frontier_roots[fid as usize].0.release(
                                    part,
                                    exhausted,
                                    |acc, p| acc.merge(&p),
                                ) {
                                    let val_res = serde_json::to_value(&root_total);
                                    match (val_res, &worker_tx, &sector_key) {
                                        (Ok(val), Some(tx), Some(sk)) => {
                                            if tx.send((sk.clone(), fid, val)).is_err() {
                                                *ckpt_err.lock().unwrap() =
                                                    Some("checkpoint channel disconnected".into());
                                                any_incomplete.store(true, Ordering::Release);
                                                global_stop.store(true, Ordering::Release);
                                            }
                                        }
                                        (Err(e), _, _) => {
                                            *ckpt_err.lock().unwrap() = Some(format!(
                                                "checkpoint stats encode failed: {e}"
                                            ));
                                            any_incomplete.store(true, Ordering::Release);
                                            global_stop.store(true, Ordering::Release);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            if exhausted {
                                tasks_completed.fetch_add(1, Ordering::Release);
                            }
                        } else if !global_stop.load(Ordering::Acquire) {
                            tasks_completed.fetch_add(1, Ordering::Release);
                            if task.frontier_id != u32::MAX {
                                let fid = task.frontier_id as usize;
                                if frontier_inflight[fid].0.fetch_sub(1, Ordering::AcqRel) == 1 {
                                    completed_frontier_tasks.fetch_add(1, Ordering::Release);
                                }
                            }
                        }
                        if active_tasks.fetch_sub(1, Ordering::AcqRel) == 1 {
                            let (lock, cv) = wake_pair;
                            let _g = lock.lock().unwrap();
                            cv.notify_all();
                        }
                    } else {
                        if !is_idle {
                            idle_workers.fetch_add(1, Ordering::AcqRel);
                            is_idle = true;
                        }
                        if active_tasks.load(Ordering::Acquire) == 0
                            || global_stop.load(Ordering::Acquire)
                            || (frontier_ckpt_on && frontier_ckpt_stop.load(Ordering::Acquire))
                        {
                            break;
                        }
                        spin_count += 1;
                        if spin_count < 64 {
                            std::hint::spin_loop();
                        } else if spin_count < 128 {
                            std::thread::yield_now();
                        } else {
                            // Park cleanly on Condvar with `SeqCst` Dekker wakeup guard (`Cond W7-HW-5`).
                            let (lock, cv) = wake_pair;
                            let guard = lock.lock().unwrap();
                            parked_workers.fetch_add(1, Ordering::SeqCst);
                            if active_tasks.load(Ordering::SeqCst) == 0
                                || global_stop.load(Ordering::SeqCst)
                                || (frontier_ckpt_on && frontier_ckpt_stop.load(Ordering::SeqCst))
                                || !injector.is_empty()
                            {
                                parked_workers.fetch_sub(1, Ordering::Release);
                                drop(guard);
                                continue;
                            }
                            let wait_ms = if config.w6.w21_clean_cpu { 15 } else { 1 };
                            let _ = cv
                                .wait_timeout(guard, Duration::from_millis(wait_ms))
                                .unwrap();
                            parked_workers.fetch_sub(1, Ordering::Release);
                        }
                    }
                }

                if is_idle {
                    idle_workers.fetch_sub(1, Ordering::AcqRel);
                }
                if let Some(mut state) = state_opt {
                    if let Some(res) = state.s18_survivor_reservoir.take() {
                        merged_reservoirs.lock().unwrap().push(res);
                    }
                    if !ckpt_active {
                        let mut guard = merged_stats.lock().unwrap();
                        guard.merge(&state.stats);
                    }
                }
            }).expect("spawn worker thread");
        }

        // Drop main sender so `checkpoint::serve` disconnects and flushes once all workers exit.
        drop(ckpt_tx);
        if let Some(h) = serve_handle {
            let _ = h.join();
        }
    });

    if let Some(err) = ckpt_err.into_inner().unwrap() {
        return Err(err);
    }

    if let Some(ref dump_path) = config.dump_s18_survivors {
        let reservoirs = merged_reservoirs.into_inner().unwrap();
        let css_side = if config.css_side <= 1 { config.css_side } else { 0 };
        let fp = crate::prep_cache::CodeFingerprint::from_csr(code).0;
        let surv_file = crate::tier_controller::S18SurvivorReservoir::merge_and_finalize(
            reservoirs,
            config.dump_s18_max,
            fp,
            css_side,
            code.n as u32,
            code.m as u32,
            code.g as u32,
        );
        crate::tier_controller::write_w35surv1_atomic(dump_path, &surv_file)?;
    }

    let witness = best_witness.into_inner().unwrap();
    let mut stats = merged_stats.into_inner().unwrap();
    let spawned = tasks_spawned.0.load(Ordering::Acquire);
    let completed = tasks_completed.0.load(Ordering::Acquire);
    let interrupted = ckpt_interrupted.0.load(Ordering::Acquire)
        || (ckpt_active && crate::checkpoint::eviction::requested());
    let incomplete = any_incomplete.0.load(Ordering::Acquire) || interrupted;
    let comp_frontier = completed_frontier_tasks.0.load(Ordering::Acquire);

    // === W35-ACCEL1 ===
    // Parent OSG shard cooperative drain -> expand to >= 64 tasks -> atomic `QDFRNT02` publish!
    if frontier_ckpt_on
        && frontier_ckpt_stop.0.load(Ordering::Acquire)
        && witness.is_none()
        && !incomplete
    {
        let mut drained = drain_sink.into_inner().unwrap();
        loop {
            match injector.steal() {
                Steal::Success(t) => drained.push(t),
                Steal::Empty => break,
                Steal::Retry => std::hint::spin_loop(),
            }
        }
        if !drained.is_empty() {
            // Wave-10 (`#207`/`#208`): split multi-option frames up to 256 (0 prepare_node cost)
            // before canonical LPT sorting + snake stride so shallow heavy tasks spread across children!
            crate::frontier_split::split_pending_options_to_target(&mut drained, 256);
            if drained.len() < 64 {
                let exp_stop = AtomicBool::new(false);
                let mut exp_stats = SolverStats::default();
                let mut exp_witness: Option<Witness> = None;
                let mut exp_incomplete = false;
                crate::protocols::p0::expand_frontier_tasks::<P>(
                    code,
                    config,
                    protocol,
                    isa_level,
                    start,
                    &exp_stop,
                    node_budget,
                    !outgoing_chain.is_empty(),
                    &mut drained,
                    &mut exp_stats,
                    &mut exp_witness,
                    &mut exp_incomplete,
                    64,
                );
                stats.merge(&exp_stats);
                if let Some(w) = exp_witness {
                    return Ok(SearchResult {
                        status: SearchStatus::Witness,
                        cutoff: config.cutoff,
                        effective_cutoff: effective_w,
                        kernel_even: code.parity.even,
                        witness: Some(w),
                        stats,
                        wall_s: start.elapsed().as_secs_f64(),
                        tasks_spawned: spawned,
                        tasks_completed: completed,
                        isa_level,
                        completed_frontier_tasks: comp_frontier,
                        total_frontier_tasks,
                        checkpoint_remaining_tasks: None,
                        stop_reason: None,
                        progress_pct: 100.0,
                        shard_index: config.shard_index,
                        shard_total: config.shard_total,
                    });
                }
                if exp_incomplete {
                    return Ok(SearchResult {
                        status: SearchStatus::Incomplete,
                        cutoff: config.cutoff,
                        effective_cutoff: effective_w,
                        kernel_even: code.parity.even,
                        witness: None,
                        stats,
                        wall_s: start.elapsed().as_secs_f64(),
                        tasks_spawned: spawned,
                        tasks_completed: completed,
                        isa_level,
                        completed_frontier_tasks: comp_frontier,
                        total_frontier_tasks,
                        checkpoint_remaining_tasks: None,
                        stop_reason: Some(incomplete_reason(
                            node_budget,
                            config.checkpoint.is_some() && crate::checkpoint::eviction::requested(),
                        )),
                        progress_pct: if total_frontier_tasks == 0 {
                            0.0
                        } else {
                            (comp_frontier as f64) * 100.0 / (total_frontier_tasks as f64)
                        },
                        shard_index: config.shard_index,
                        shard_total: config.shard_total,
                    });
                }
            }
        }
        if drained.is_empty() {
            return Ok(SearchResult {
                status: SearchStatus::Excluded,
                cutoff: config.cutoff,
                effective_cutoff: effective_w,
                kernel_even: code.parity.even,
                witness: None,
                stats,
                wall_s: start.elapsed().as_secs_f64(),
                tasks_spawned: spawned,
                tasks_completed: completed,
                isa_level,
                completed_frontier_tasks: total_frontier_tasks,
                total_frontier_tasks,
                checkpoint_remaining_tasks: None,
                stop_reason: None,
                progress_pct: 100.0,
                shard_index: config.shard_index,
                shard_total: config.shard_total,
            });
        }
        crate::frontier_split::canonicalize_tasks(&mut drained);
        let out_path = config.frontier_ckpt_out.as_ref().unwrap();
        let _sha_hex = crate::frontier_split::write_frontier_checkpoint_v2(
            out_path,
            frontier_binding.as_ref().unwrap(),
            stats.nodes,
            &stats,
            &drained,
        )?;
        let rem_cnt = drained.len() as u64;
        let progress_pct = if total_frontier_tasks == 0 {
            0.0
        } else {
            (comp_frontier as f64) * 100.0 / (total_frontier_tasks as f64)
        };
        return Ok(SearchResult {
            status: SearchStatus::Checkpointed,
            cutoff: config.cutoff,
            effective_cutoff: effective_w,
            kernel_even: code.parity.even,
            witness: None,
            stats,
            wall_s: start.elapsed().as_secs_f64(),
            tasks_spawned: spawned,
            tasks_completed: completed,
            isa_level,
            completed_frontier_tasks: comp_frontier,
            total_frontier_tasks,
            checkpoint_remaining_tasks: Some(rem_cnt),
            stop_reason: None,
            progress_pct,
            shard_index: config.shard_index,
            shard_total: config.shard_total,
        });
    }

    let status = if witness.is_some() {
        SearchStatus::Witness
    } else if incomplete
        || completed < spawned
        || (ckpt_active && comp_frontier < total_frontier_tasks)
    {
        SearchStatus::Incomplete
    } else {
        SearchStatus::Excluded
    };

    let progress_pct = if total_frontier_tasks == 0 {
        100.0
    } else {
        (comp_frontier as f64) * 100.0 / (total_frontier_tasks as f64)
    };

    Ok(SearchResult {
        status,
        cutoff: config.cutoff,
        effective_cutoff: effective_w,
        kernel_even: code.parity.even,
        witness,
        stats,
        wall_s: start.elapsed().as_secs_f64(),
        tasks_spawned: spawned,
        tasks_completed: completed,
        isa_level,
        completed_frontier_tasks: comp_frontier,
        total_frontier_tasks,
        checkpoint_remaining_tasks: None,
        stop_reason: (status == SearchStatus::Incomplete)
            .then(|| incomplete_reason(node_budget, interrupted)),
        progress_pct,
        shard_index: config.shard_index,
        shard_total: config.shard_total,
    })
}

#[cfg(test)]
mod w6_seal0_parallel_tests {
    use super::*;
    use crate::frontier_split::{
        write_frontier_checkpoint_v2, FrontierRunBinding,
    };
    use crate::P0Protocol;
    use crate::prep_cache::w35_bounds_bridge::W35BoundsContext;
    use crate::prep_cache::w35_bounds_cleanstrip::{
        probe_cleanstrip_q12, test_catalog_4site_disconnected_h, CleanStripNode,
        CleanStripOutcome, CleanStripScratch, PureH12, CLEANSTRIP_SECTOR_H,
    };
    use crate::protocols::w6::W6Protocol;
    use crate::state::CleanStripSector;
    use crate::W6Flags;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn timed_checkpoint_counts_roots_and_serialized_subtrees_separately() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../examples/catalogue/paper/QGPU-8-7.json");
        let css = qedist_core::code::CSSCode::load_json_file(&path).unwrap();
        let prob = SectorProblem::whole(&css, Sector::X, true);
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let snapshot = std::env::temp_dir()
            .join(format!("qedist-timed-counts-{}.bin", std::process::id()));
        let cfg = SolverConfig {
            cutoff: 6,
            threads: 1,
            frontier_ckpt_secs: 1,
            frontier_ckpt_out: Some(snapshot.clone()),
            frontier_sector_key: "0:X".into(),
            frontier_protocol_token: "P0".into(),
            ..Default::default()
        };
        // Advance the clock to the checkpoint boundary without waiting on wall time.
        let result = solve_multi_thread(
            &code,
            &cfg,
            &P0Protocol,
            6,
            crate::detect_isa_level(),
            1,
            Instant::now() - Duration::from_secs(2),
            None,
            None,
        )
        .unwrap();
        assert_eq!(result.status, SearchStatus::Checkpointed);
        let saved = crate::frontier_split::load_frontier_checkpoint_v2_verified(&snapshot).unwrap();
        std::fs::remove_file(snapshot).unwrap();
        assert_eq!(result.total_frontier_tasks, code.root_reps.len() as u64);
        assert_eq!(result.checkpoint_remaining_tasks, Some(saved.remaining_tasks.len() as u64));
        assert_ne!(result.checkpoint_remaining_tasks, Some(result.total_frontier_tasks));
        assert_eq!(
            result.progress_pct,
            100.0 * result.completed_frontier_tasks as f64 / result.total_frontier_tasks as f64
        );
    }

    #[test]
    fn w6_seal0_solve_problem_rejects_mismatched_qdfrnt02_on_parity_zero_and_root_empty() {
        // 1. Parity-zero task: n=2, H=[11], cutoff=1 -> effective_w=0!
        let prob_even = SectorProblem {
            label: "Z".to_string(),
            sector: Sector::Z,
            n: 2,
            checks: vec![BitVec::from_support(2, &[0, 1]).unwrap()],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let code_even = CsrCode::from_sector_problem(&prob_even).unwrap();
        assert!(code_even.parity.even);

        // Build a donor checkpoint with a different plan digest.
        let pid = std::process::id();
        let ckpt_path = std::env::temp_dir().join(format!("qedist_w6_s0_pzero_{pid}.bin"));
        let donor_binding = FrontierRunBinding::from_run(
            &code_even,
            "1:Z",
            "P0",
            1,
            0,
            [0x11u8; 32],
            &[],
        )
        .unwrap();
        write_frontier_checkpoint_v2(&ckpt_path, &donor_binding, 0, &SolverStats::default(), &[])
            .unwrap();

        let mut cfg_bad = SolverConfig::default();
        cfg_bad.cutoff = 1;
        cfg_bad.use_parity_cutoff = true;
        cfg_bad.resume_frontier_path = Some(ckpt_path.clone());
        cfg_bad.frontier_sector_key = "1:Z".into();
        cfg_bad.frontier_protocol_token = "P0".into();
        cfg_bad.frontier_plan_sha256 = [0x22u8; 32]; // mismatch!
        assert!(
            solve_problem(&code_even, &cfg_bad, P0Protocol).is_err(),
            "mismatched QDFRNT02 MUST be rejected even when effective_w == 0"
        );

        // Matching binding succeeds cleanly.
        let mut cfg_ok = cfg_bad.clone();
        cfg_ok.frontier_plan_sha256 = [0x11u8; 32];
        let res_ok = solve_problem(&code_even, &cfg_ok, P0Protocol).unwrap();
        assert_eq!(res_ok.status, SearchStatus::Excluded);

        // 2. Root-empty task (`anchor_site == n`): mismatched QDFRNT02 MUST also be rejected!
        let mut prob_empty = prob_even.clone();
        prob_empty.anchor_site = 2;
        let code_empty = CsrCode::from_sector_problem(&prob_empty).unwrap();
        assert!(code_empty.root_reps.is_empty());
        assert!(
            solve_problem(&code_empty, &cfg_bad, P0Protocol).is_err(),
            "mismatched QDFRNT02 MUST be rejected even when root_reps is empty"
        );

        let _ = std::fs::remove_file(&ckpt_path);
    }

    #[test]
    fn w6_seal0_isolated_h_1111_production_engine_on_certified_catalog() {
        // Isolated horizontal sector: H_X = [1100, 0011], H_Z is empty, V0 = [1010], H0 = [0010].
        // Closed components `1100` (wt 2, V=1) and `0011` (wt 2, V=1) are V-charged; their union
        // `1111` (wt 4, V=0, H=1) is the unique H witness!
        let prob = SectorProblem {
            label: "isolated_h_1111".to_string(),
            sector: Sector::Z,
            n: 4,
            checks: vec![
                BitVec::from_support(4, &[0, 1]).unwrap(),
                BitVec::from_support(4, &[2, 3]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let cat = test_catalog_4site_disconnected_h();

        // 1. Direct CleanStrip H-probe check on prefixes of `1111`:
        //    - selected={0} (wt 1, budget 3 -> W=4): MUST NOT prune!
        //    - selected={0,2} (wt 2, budget 2 -> W=4): MUST NOT prune!
        let mut cs_sc = CleanStripScratch::for_catalog(&cat);
        let zero_load = [0u8; 4];
        assert_eq!(
            probe_cleanstrip_q12(
                &cat,
                CLEANSTRIP_SECTOR_H,
                CleanStripNode {
                    selected: &[0usize],
                    free: &[0b1110u64],
                    budget: 3,
                },
                PureH12 {
                    load: &zero_load,
                    rhs: 0,
                },
                &mut cs_sc,
            ),
            CleanStripOutcome::NoChange,
            "CleanStrip SubproblemH must NEVER prune prefix {{0}} of unique H witness 1111 at W=4"
        );
        assert_eq!(
            probe_cleanstrip_q12(
                &cat,
                CLEANSTRIP_SECTOR_H,
                CleanStripNode {
                    selected: &[0usize, 2usize],
                    free: &[0b1010u64],
                    budget: 2,
                },
                PureH12 {
                    load: &zero_load,
                    rhs: 0,
                },
                &mut cs_sc,
            ),
            CleanStripOutcome::NoChange,
            "CleanStrip SubproblemH must NEVER prune prefix {{0,2}} of unique H witness 1111 at W=4"
        );

        // 2. Real production `solve_single_thread` with `W35BoundsContext` carrying the certified
        //    catalog in `SubproblemH` at W=4 MUST find a verified physical witness (NEVER Excluded!).
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 4;
        cfg.threads = 1;
        cfg.w6 = W6Flags::from_protocol_token("w28-base+w35cleanstrip").unwrap();
        cfg.cleanstrip_sector = CleanStripSector::SubproblemH;
        let (wc, proto) = W6Protocol::build(&code, &cfg);
        let wc_arc = Arc::new(wc);
        let mut bctx = W35BoundsContext::from_arc_for_sector(Arc::clone(&wc_arc), 0, None);
        bctx.set_cleanstrip_for_test(cat);
        let res = solve_single_thread(
            wc_arc.as_ref(),
            &cfg,
            &proto,
            4,
            IsaLevel::Scalar,
            Instant::now(),
            Some(&bctx),
            None,
        )
        .expect("production SubproblemH solve");
        assert_eq!(
            res.status,
            SearchStatus::Witness,
            "production isolated-H child on certified 4-site catalog MUST NOT falsely exclude W=4"
        );
        let wit = res.witness.expect("witness");
        assert!(wit.weight >= 2 && wit.weight <= 4);
    }
}
