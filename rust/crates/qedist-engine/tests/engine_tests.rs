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
