use std::path::Path;

use qedist_core::code::{CSSCode, Sector};
use qedist_core::lp::{lp_sector_problems, SectorProblem};
use qedist_engine::{
    detect_isa_level, run_protocol_by_name, CsrCode, SearchStatus, SolverConfig,
};

#[test]
fn steane_exact_exclusion_and_witness() {
    let hx = vec![
        vec![0, 2, 4, 6],
        vec![1, 2, 5, 6],
        vec![3, 4, 5, 6],
    ];
    let hz = hx.clone();
    let code = CSSCode::from_sparse(
        Some("steane".into()),
        7,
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
    let prob = SectorProblem::whole(&code, Sector::Z, true);
    let csr = CsrCode::from_sector_problem(&prob).unwrap();

    // W = 2 must be excluded.
    let cfg2 = SolverConfig {
        cutoff: 2,
        threads: 1,
        ..Default::default()
    };
    let r2 = run_protocol_by_name("P0", &csr, &cfg2).unwrap();
    assert_eq!(r2.status, SearchStatus::Excluded);
    assert!(r2.witness.is_none());

    // W = 3 must find a verified weight-3 witness on both 1 and 2 threads.
    for threads in [1, 2] {
        let cfg3 = SolverConfig {
            cutoff: 3,
            threads,
            ..Default::default()
        };
        let r3 = run_protocol_by_name("P0", &csr, &cfg3).unwrap();
        assert_eq!(r3.status, SearchStatus::Witness);
        let w = r3.witness.unwrap();
        assert_eq!(w.weight, 3);
        assert!(code.verify_witness_support(&w.support, Sector::Z));
    }
}

#[test]
fn even_kernel_code_4_2_2_trivial_w1_and_witness_w2() {
    let hx = vec![vec![0, 1, 2, 3]];
    let hz = vec![vec![0, 1, 2, 3]];
    let code = CSSCode::from_sparse(None, 4, &hx, &hz, 1, vec![], None, &[], &[], None).unwrap();
    let prob = SectorProblem::whole(&code, Sector::Z, true);
    let csr = CsrCode::from_sector_problem(&prob).unwrap();

    // W=1 excluded with 0 nodes by kernel-parity reduction!
    let r1 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r1.status, SearchStatus::Excluded);
    assert_eq!(r1.effective_cutoff, 0);
    assert_eq!(r1.stats.nodes, 0);

    // W=2 finds weight-2 witness.
    let r2 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r2.status, SearchStatus::Witness);
    let w = r2.witness.unwrap();
    assert_eq!(w.weight, 2);
    assert!(code.verify_witness_support(&w.support, Sector::Z));
}

#[test]
fn multithread_matches_singlethread_node_count_on_exclusion() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/catalogue/paper/QGPU-8-7.json");
    assert!(path.exists(), "missing bundled fixture {}", path.display());
    let code = CSSCode::load_json_file(&path).unwrap();
    let prob = SectorProblem::whole(&code, Sector::Z, true);
    let csr = CsrCode::from_sector_problem(&prob).unwrap();

    let r1 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 6,
            threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let r2 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 6,
            threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r1.status, SearchStatus::Excluded);
    assert_eq!(r2.status, SearchStatus::Excluded);
    assert_eq!(r1.stats.nodes, r2.stats.nodes);
    assert_eq!(r1.stats.total_prunes(), r2.stats.total_prunes());

    // W=7 finds weight-7 witness.
    let r7 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 7,
            threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r7.status, SearchStatus::Witness);
    let w = r7.witness.unwrap();
    assert_eq!(w.weight, 7);
    assert!(code.verify_witness_support(&w.support, Sector::Z));
    let _ = detect_isa_level();
}

#[test]
fn dfs_node_cap_is_shared_across_workers_and_frontier_expansion() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/catalogue/paper/QGPU-8-7.json");
    let code = CSSCode::load_json_file(&path).unwrap();
    for symmetry in [false, true] {
        let prob = SectorProblem::whole(&code, Sector::X, symmetry);
        let csr = CsrCode::from_sector_problem(&prob).unwrap();
        let config = SolverConfig {
            cutoff: 6,
            // With symmetry, the shard forces preparation of a larger frontier.
            shard_index: symmetry.then_some(0),
            shard_total: symmetry.then_some(2),
            ..Default::default()
        };
        let baseline = run_protocol_by_name("P0", &csr, &config).unwrap();
        assert_eq!(baseline.status, SearchStatus::Excluded);
        assert!(baseline.stats.nodes > 2);
        for threads in [1, 4, 8] {
            for cap in [0, 1, baseline.stats.nodes / 2, baseline.stats.nodes] {
                let capped = SolverConfig { threads, node_cap: cap, ..config.clone() };
                let result = run_protocol_by_name("P0", &csr, &capped).unwrap();
                assert_eq!(result.stats.nodes, cap, "symmetry={symmetry}, threads={threads}");
                if cap == baseline.stats.nodes {
                    assert_eq!(result.status, SearchStatus::Excluded);
                    assert_eq!(result.stop_reason, None);
                } else {
                    assert_eq!(result.status, SearchStatus::Incomplete);
                    assert_eq!(result.stop_reason, Some("node_cap"));
                    assert!(result.completed_frontier_tasks < result.total_frontier_tasks);
                    assert!(result.certified_exclusion_floor().is_none());
                }
            }
        }
        let expired = SolverConfig { time_limit_secs: 0.0, ..config };
        let timed = run_protocol_by_name("P0", &csr, &expired).unwrap();
        assert_eq!(timed.status, SearchStatus::Incomplete);
        assert_eq!(timed.stop_reason, Some("timeout"));
    }
}

#[test]
fn node_capped_checkpoint_reports_partial_work_and_resumes_exactly() {
    use std::sync::{Arc, Mutex};
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/catalogue/paper/QGPU-8-7.json");
    let code = CSSCode::load_json_file(&path).unwrap();
    let prob = SectorProblem::whole(&code, Sector::X, false);
    let csr = CsrCode::from_sector_problem(&prob).unwrap();
    let config = SolverConfig { cutoff: 6, threads: 4, ..Default::default() };
    let baseline = run_protocol_by_name("P0", &csr, &config).unwrap();
    let path = std::env::temp_dir()
        .join(format!("qedist-budget-roots-{}.json", std::process::id()));
    let run = |node_cap, resume| {
        let db = qedist_engine::Checkpoint::open(&path, resume).unwrap();
        let checkpoint = qedist_engine::CheckpointHandle {
            db: Arc::new(Mutex::new(db)),
            sector_key: "0:X".into(),
            protocol_token: "P0".into(),
        };
        let cfg = SolverConfig {
            checkpoint: Some(checkpoint),
            node_cap,
            ..config.clone()
        };
        run_protocol_by_name("P0", &csr, &cfg).unwrap()
    };
    let partial = run(500, false);
    assert_eq!(partial.status, SearchStatus::Incomplete);
    assert_eq!(partial.stats.nodes, 500);
    assert_eq!(partial.stop_reason, Some("node_cap"));
    let resumed = run(u64::MAX, true);
    std::fs::remove_file(path).unwrap();
    assert_eq!(resumed.status, SearchStatus::Excluded);
    assert_eq!(resumed.stats.nodes, baseline.stats.nodes);
    assert_eq!(resumed.completed_frontier_tasks, resumed.total_frontier_tasks);
}

#[test]
fn inherited_shard_replays_direct_frontier_with_root_stabilizers() {
    // S6 permutes six Steane blocks. Fixing one site still permutes five other blocks.
    let mut h = Vec::new();
    for block in 0..6 {
        for row in [[0, 2, 4, 6], [1, 2, 5, 6], [3, 4, 5, 6]] {
            h.push(row.map(|q| 7 * block + q).to_vec());
        }
    }
    let rotate = (0..42).map(|q| (q + 7) % 42).collect();
    let swap = (0..42).map(|q| match q / 7 {
        0 => q + 7,
        1 => q - 7,
        _ => q,
    }).collect();
    let code = CSSCode::from_sparse(None, 42, &h, &h, 1, vec![rotate, swap], None, &[], &[], None).unwrap();
    let prob = SectorProblem::whole(&code, Sector::X, true);
    let csr = CsrCode::from_sector_problem(&prob).unwrap();
    assert!(qedist_engine::protocols::a1::A1bProtocol::build(&csr).has_large_stabilizer(4));
    for index in 0..2 {
        let direct = SolverConfig {
            cutoff: 2,
            shard_index: Some(index),
            shard_total: Some(2),
            ..Default::default()
        };
        let inherited = SolverConfig {
            shard_index: None,
            shard_total: None,
            shard_chain: vec![(index, 2)],
            ..direct.clone()
        };
        let run = |cfg| qedist_engine::protocols::run_sector_problem_by_name("w25b-cpu", &prob, cfg).unwrap();
        let a = run(&direct);
        let b = run(&inherited);
        assert_eq!((a.status, b.status), (SearchStatus::Excluded, SearchStatus::Excluded));
        assert_eq!(a.total_frontier_tasks, b.total_frontier_tasks);
        assert_eq!(a.stats.nodes, b.stats.nodes);
        assert!(a.total_frontier_tasks > 0);
    }
}

#[test]
fn isa_tiers_produce_bit_identical_nodes_and_prunes() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/catalogue/paper/QGPU-8-7.json");
    assert!(path.exists(), "missing bundled fixture {}", path.display());
    let code = CSSCode::load_json_file(&path).unwrap();
    let prob = SectorProblem::whole(&code, Sector::Z, true);
    let csr = CsrCode::from_sector_problem(&prob).unwrap();
    let max_isa = detect_isa_level();

    let tiers = [
        qedist_engine::IsaLevel::Scalar,
        qedist_engine::IsaLevel::Popcnt,
        qedist_engine::IsaLevel::PopcntBmi2,
        qedist_engine::IsaLevel::Avx2,
        qedist_engine::IsaLevel::Avx512Vpopcntdq,
    ];
    let mut reference: Option<(u64, u64, u64, u64, u64, u64)> = None;
    for isa in tiers {
        if isa > max_isa {
            continue;
        }
        let res = run_protocol_by_name(
            "P0",
            &csr,
            &SolverConfig {
                cutoff: 6,
                threads: 1,
                force_isa: Some(isa),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.status, SearchStatus::Excluded);
        let sig = (
            res.stats.nodes,
            res.stats.coset_prunes,
            res.stats.packing_prunes,
            res.stats.fractional_prunes,
            res.stats.even_prunes,
            res.stats.proposed_prunes,
        );
        if let Some(ref_sig) = reference {
            assert_eq!(sig, ref_sig, "ISA tier {:?} diverged from Scalar", isa);
        } else {
            reference = Some(sig);
        }
    }
}

#[test]
fn wide_check_row_over_64_bits_works() {
    // n = 70, single weight-70 check row (exercises multi-word check path `SINGLE == false`).
    let hx = vec![(0..70).collect::<Vec<usize>>()];
    let hz = vec![vec![0, 1], vec![2, 3]];
    let code = CSSCode::from_sparse(None, 70, &hx, &hz, 1, vec![], None, &[], &[], None).unwrap();
    let prob = SectorProblem::whole(&code, Sector::Z, true);
    let csr = CsrCode::from_sector_problem(&prob).unwrap();
    assert!(!csr.single_word_checks);
    // W=1 excluded by even-kernel parity (0 nodes).
    let r1 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r1.status, SearchStatus::Excluded);
    // W=2 finds a weight-2 logical witness (e.g. [0, 2]).
    let r2 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r2.status, SearchStatus::Witness);
    let w = r2.witness.unwrap();
    assert_eq!(w.weight, 2);
    assert!(code.verify_witness_support(&w.support, Sector::Z));
}

#[test]
fn top_of_stack_work_stealing_zero_drift_on_4_threads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/catalogue/paper/QGPU-8-7.json");
    assert!(path.exists(), "missing bundled fixture {}", path.display());
    let code = CSSCode::load_json_file(&path).unwrap();
    let prob = SectorProblem::whole(&code, Sector::Z, true);
    let csr = CsrCode::from_sector_problem(&prob).unwrap();

    let r1 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 6,
            threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let r4 = run_protocol_by_name(
        "P0",
        &csr,
        &SolverConfig {
            cutoff: 6,
            threads: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r1.status, SearchStatus::Excluded);
    assert_eq!(r4.status, SearchStatus::Excluded);
    assert!(r1.stats.nodes > 0);
    assert_eq!(r4.stats.nodes, r1.stats.nodes);
    assert_eq!(r4.stats.total_prunes(), r1.stats.total_prunes());
    assert_eq!(r4.tasks_spawned, r4.tasks_completed);
}

#[test]
fn a6_bz_exact_on_steane_and_k_gt_64_signature() {
    use qedist_engine::{try_solve_bz, DEFAULT_BZ_MAX_EVALS};

    // 1. Steane [[7,1,3]]: W=2 excluded, W=3 verified weight-3 witness.
    let hx = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
    let hz = hx.clone();
    let steane =
        CSSCode::from_sparse(None, 7, &hx, &hz, 1, vec![], None, &[], &[], None).unwrap();
    let prob = SectorProblem::whole(&steane, Sector::Z, true);
    let r2 = try_solve_bz(&prob, 2, true, 1, DEFAULT_BZ_MAX_EVALS)
        .unwrap()
        .expect("Steane must dispatch to A6");
    assert_eq!(r2.status, SearchStatus::Excluded);
    let r3 = try_solve_bz(&prob, 3, true, 2, DEFAULT_BZ_MAX_EVALS)
        .unwrap()
        .expect("Steane must dispatch to A6");
    assert_eq!(r3.status, SearchStatus::Witness);
    let w = r3.witness.unwrap();
    assert_eq!(w.weight, 3);
    assert!(steane.verify_witness_support(&w.support, Sector::Z));

    // 2. Cond A6-1 test: k = 66 (> 64!) code (n = 68, 1 X-check [0,1], 1 Z-check [0,1]).
    // Has 66 isolated qubits 2..68 (weight-1 logicals!) and one [[2,0]] pair {0,1}.
    // Ensures multi-word logical signature never truncates bits >= 64!
    let c66 = CSSCode::from_sparse(
        None,
        68,
        &[vec![0, 1]],
        &[vec![0, 1]],
        1,
        vec![],
        None,
        &[],
        &[],
        None,
    )
    .unwrap();
    assert_eq!(c66.k, 66);
    let p66 = SectorProblem::whole(&c66, Sector::Z, true);
    let res = try_solve_bz(&p66, 1, true, 2, DEFAULT_BZ_MAX_EVALS)
        .unwrap()
        .expect("k=66 W=1 must dispatch to A6");
    assert_eq!(res.status, SearchStatus::Witness);
    let w66 = res.witness.unwrap();
    assert_eq!(w66.weight, 1);
    assert!(c66.verify_witness_support(&w66.support, Sector::Z));
}

#[test]
fn lp_profile_matches_css_profile_on_lp04_175() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/catalogue/paper/LP04-175.json");
    assert!(path.exists(), "missing bundled fixture {}", path.display());
    let code = CSSCode::load_json_file(&path).unwrap();
    let probs = lp_sector_problems(&code, Sector::Z, true).unwrap();
    // Cutoff 4 should be excluded in both LP subproblems.
    for p in &probs {
        let csr = CsrCode::from_sector_problem(p).unwrap();
        let r = run_protocol_by_name(
            "P0",
            &csr,
            &SolverConfig {
                cutoff: 4,
                threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r.status, SearchStatus::Excluded);
    }
}
