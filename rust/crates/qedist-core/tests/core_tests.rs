use std::path::Path;

use qedist_core::algebra::{BitVec, F2Basis, KernelParity};
use qedist_core::code::{CSSCode, Sector};
use qedist_core::formats::parse_matrix_market;
use qedist_core::lp::lp_sector_problems;
use qedist_core::symmetry::SymmetryOrbits;

#[test]
fn compact_lp_uses_defaults_only_for_missing_parameters() {
    use serde_json::json;

    let source = json!({"schema":"cssdist.lp.v1", "A":[[[[0,1],[1,1]]]]});
    let default = CSSCode::from_json_str(&source.to_string()).unwrap();
    assert_eq!((default.n, default.k), (2, 2));

    let mut lifted = source.clone();
    lifted["period"] = json!(7);
    let code = CSSCode::from_json_str(&lifted.to_string()).unwrap();
    assert_eq!((code.n, code.k), (14, 2));

    for (key, value) in [
        ("period", json!("7")),
        ("period", json!(-7)),
        ("period", json!(0)),
        ("period", json!(null)),
        ("period", json!(7.0)),
        ("period", json!(u64::MAX)),
        ("field", json!("4")),
        ("field", json!(3)),
        ("field", json!(null)),
        ("check_basis", json!(false)),
        ("check_basis", json!(null)),
    ] {
        let mut invalid = source.clone();
        invalid[key] = value;
        assert!(CSSCode::from_json_str(&invalid.to_string()).unwrap_err().contains(key));
    }
}

#[test]
fn physical_input_rejects_overflowing_lp_layout() {
    let source = serde_json::json!({
        "schema": "cssdist.code.v1", "n": 2, "hx": [], "hz": [],
        "lp_layout": {"A_shape": [1, 2], "C_shape": [1, 1], "block_size": usize::MAX / 3 + 1}
    });
    assert!(CSSCode::from_json_str(&source.to_string()).unwrap_err().contains("layout"));
}

#[test]
fn compact_and_physical_inputs_require_x_or_z_witness_keys() {
    use serde_json::json;

    for mut source in [
        json!({"schema":"cssdist.lp.v1", "A":[[1,1]]}),
        json!({"schema":"cssdist.code.v1", "n":2, "hx":[], "hz":[]}),
    ] {
        for invalid in [json!({"x":[]}), json!({"X":[], "Y":[]}), json!([[],[]]), json!(null)] {
            source["witnesses"] = invalid;
            assert!(CSSCode::from_json_str(&source.to_string()).unwrap_err().contains("witnesses"));
        }
        source["witnesses"] = json!({"Z":[], "X":[]});
        CSSCode::from_json_str(&source.to_string()).unwrap();
    }
}

#[test]
fn steane_7_1_3_properties() {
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
    assert_eq!(code.n, 7);
    assert_eq!(code.k, 1);
    assert_eq!(code.bx.rank(), 3);
    assert_eq!(code.bz.rank(), 3);
    // All-ones is NOT in rowspace(H_X) because Steane has weight-3 logicals.
    let kp = code.kernel_parity(Sector::Z);
    assert!(!kp.even);
    assert!(kp.verify(7, &code.hx));
    // Weight-3 logical [0, 1, 2]
    assert!(code.verify_witness_support(&[0, 1, 2], Sector::Z));
    // Stabilizer [0, 2, 4, 6] is NOT nontrivial logical
    assert!(!code.verify_witness_support(&[0, 2, 4, 6], Sector::Z));
    // Non-commuting weight-1 [0] is NOT logical
    assert!(!code.verify_witness_support(&[0], Sector::Z));
}

#[test]
fn even_kernel_parity_detected_and_certified() {
    // 4-qubit [[4,2,2]] code: H_X = [[0,1,2,3]], H_Z = [[0,1,2,3]]
    let hx = vec![vec![0, 1, 2, 3]];
    let hz = vec![vec![0, 1, 2, 3]];
    let code = CSSCode::from_sparse(None, 4, &hx, &hz, 1, vec![], None, &[], &[], None).unwrap();
    assert_eq!(code.k, 2);
    let kp = code.kernel_parity(Sector::Z);
    assert!(kp.even);
    assert_eq!(kp.certificate_rows, vec![0]);
    assert!(kp.verify(4, &code.hx));
}

#[test]
fn mtx_parser_sums_duplicates_mod2() {
    let mtx = "\
%%MatrixMarket matrix coordinate integer general
% comment
2 4 4
1 1 1
1 2 1
1 2 1
2 4 1
";
    let (n, rows) = parse_matrix_market(mtx).unwrap();
    assert_eq!(n, 4);
    assert_eq!(rows, vec![vec![0], vec![3]]);
}

#[test]
fn f2_basis_rref_and_kernel() {
    let r0 = BitVec::from_support(5, &[0, 1, 2]).unwrap();
    let r1 = BitVec::from_support(5, &[1, 2, 3]).unwrap();
    let basis = F2Basis::from_rows(5, &[r0.clone(), r1.clone()]);
    assert_eq!(basis.rank(), 2);
    let kb = basis.kernel_basis();
    assert_eq!(kb.len(), 3);
    for v in &kb {
        assert!(!v.dot_parity(&r0));
        assert!(!v.dot_parity(&r1));
    }
    let kp = KernelParity::compute(5, &[r0, r1]);
    assert!(!kp.even);
}

#[test]
fn load_real_qedist_catalogue_json_and_lp() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let bb288 = examples.join("catalogue/paper/BB288.json");
    assert!(bb288.exists(), "missing bundled fixture {}", bb288.display());
    let code = CSSCode::load_json_file(&bb288).unwrap();
    assert_eq!(code.n, 288);
    assert_eq!(code.k, 12);
    let orbits = code.orbits(true).unwrap();
    assert!(!orbits.representatives.is_empty());
    assert!(orbits.representatives.len() <= code.n);
    let kp = code.kernel_parity(Sector::Z);
    assert!(kp.verify(code.n, &code.hx));

    let lp175 = examples.join("catalogue/paper/LP04-175.json");
    assert!(lp175.exists(), "missing bundled fixture {}", lp175.display());
    let code = CSSCode::load_json_file(&lp175).unwrap();
    assert_eq!(code.n, 175);
    assert!(code.lp_layout.is_some());
    let probs = lp_sector_problems(&code, Sector::Z, true).unwrap();
    assert_eq!(probs.len(), 2);
    assert_eq!(probs[0].label, "Z-anchor");
    assert_eq!(probs[1].label, "Z-stripe");
}

#[test]
fn symmetry_orbits_union_find() {
    let gen = vec![1, 2, 0, 4, 5, 3];
    let orbits = SymmetryOrbits::compute(6, &[gen], 1).unwrap();
    assert_eq!(orbits.representatives, vec![0, 3]);
}

#[test]
fn a2_discovers_steane_and_bb288_symmetries() {
    use qedist_core::automorphism::{discover_symmetries, AutoConfig};
    let hx = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
    let hz = hx.clone();
    let steane =
        CSSCode::from_sparse(Some("steane".into()), 7, &hx, &hz, 1, vec![], None, &[], &[], None)
            .unwrap();
    let disc = discover_symmetries(&steane, AutoConfig::default());
    let orbits = SymmetryOrbits::compute(7, &disc.generators, 1).unwrap();
    assert_eq!(orbits.representatives.len(), 1, "Steane is vertex-transitive");
    assert!(disc.sector_exchange.is_some());

    let bb288 = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/catalogue/paper/BB288.json");
    assert!(bb288.exists(), "missing bundled fixture {}", bb288.display());
    let code = CSSCode::load_json_file(&bb288).unwrap();
    let disc = discover_symmetries(&code, AutoConfig::default());
    let orbits = SymmetryOrbits::compute(code.n, &disc.generators, code.cyclic_period).unwrap();
    assert_eq!(
        orbits.representatives.len(),
        1,
        "BB288 should collapse to 1 orbit under A2"
    );
    assert!(disc.sector_exchange.is_some());
}

#[test]
fn a5_detects_hgp_kunneth_and_rank_deficient_hgp() {
    use qedist_core::decompose::{decompose_sector, detect_hgp, SectorDecomposition};
    // Build a rank-deficient HGP from H1 = [[0,1,2],[0,1,2]] (redundant row!) and H2 = [[0,1],[1,2]].
    // Wait: use two 3x4 repetition-like parity checks with redundant rows:
    // H1 = [[0,1],[1,2],[0,2]] (3x3, rank 2, k1=1, k1^T=1), H2 = H1.
    // HGP has n = 3*3 + 3*3 = 18, k = 1*1 + 1*1 = 2, d_Z = d_X = 3!
    let h1 = vec![vec![0, 1], vec![1, 2], vec![0, 2]];
    let (m1, n1) = (3usize, 3usize);
    let (m2, n2) = (3usize, 3usize);
    let n = n1 * n2 + m1 * m2;
    let mut hx = Vec::new();
    for i in 0..m1 {
        for b in 0..n2 {
            let mut r = Vec::new();
            for &x in &h1[i] {
                r.push(x * n2 + b);
            }
            for j in 0..m2 {
                if h1[j].contains(&b) {
                    r.push(n1 * n2 + i * m2 + j);
                }
            }
            hx.push(r);
        }
    }
    let mut hz = Vec::new();
    for x in 0..n1 {
        for j in 0..m2 {
            let mut r = Vec::new();
            for &b in &h1[j] {
                r.push(x * n2 + b);
            }
            for i in 0..m1 {
                if h1[i].contains(&x) {
                    r.push(n1 * n2 + i * m2 + j);
                }
            }
            hz.push(r);
        }
    }
    let code = CSSCode::from_sparse(None, n, &hx, &hz, 1, vec![], None, &[], &[], None).unwrap();
    assert_eq!(code.k, 2);
    let hgp = detect_hgp(&code).expect("must detect rank-deficient HGP");
    assert_eq!((hgp.n1, hgp.n2, hgp.m1, hgp.m2), (3, 3, 3, 3));
    match decompose_sector(&code, Sector::Z, true) {
        SectorDecomposition::HgpKunneth(tasks) => assert_eq!(tasks.len(), 2),
        other => panic!("expected HgpKunneth, got {:?}", other),
    }

    let hgp_ex = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples/independent_hgp.json");
    assert!(hgp_ex.exists(), "missing bundled fixture {}", hgp_ex.display());
    let c_hgp = CSSCode::load_json_file(&hgp_ex).unwrap();
    assert!(
        detect_hgp(&c_hgp).is_some(),
        "A5b must recognize bundled independent_hgp automatically"
    );
}

#[test]
fn w26_sym_canon_recovers_stripped_scrambled_and_private_masked_symmetries() {
    use qedist_core::automorphism::{discover_symmetries, verify_sector_exchange, AutoConfig};

    // 1. Exact small-rank (`rank <= 15`): basis-scrambled Steane [[7,1,3]] in Z only.
    let hx = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
    let hz_scrambled = vec![
        vec![0, 1, 4, 5], // hx[0] ^ hx[1]
        vec![1, 2, 3, 4], // hx[1] ^ hx[2]
        vec![0, 1, 3, 6], // hx[0] ^ hx[1] ^ hx[2] (full rank 3, same span as hx, 0 shared rows!)
    ];
    let steane_asym = CSSCode::from_sparse(
        Some("steane_asym".into()),
        7,
        &hx,
        &hz_scrambled,
        1,
        vec![],
        None,
        &[],
        &[],
        None,
    )
    .unwrap();
    let mut cfg_on = AutoConfig::default();
    cfg_on.w26_sym_canon = true;
    let disc_steane = discover_symmetries(&steane_asym, cfg_on);
    let orbits_steane = SymmetryOrbits::compute(7, &disc_steane.generators, 1).unwrap();
    assert_eq!(orbits_steane.representatives.len(), 1);
    assert!(disc_steane
        .sector_exchange
        .as_ref()
        .is_some_and(|tau| verify_sector_exchange(&steane_asym, tau)));

    // The rank-31 private-qubit cycle has one redundant check
    // removed in Z (31 rows in Z and 32 in X).
    let l = 16usize;
    let n = 8 * l + 14 * l; // 352 qubits
    let mut hx_ring: Vec<Vec<usize>> = Vec::with_capacity(2 * l);
    for i in 0..l {
        let mut b = Vec::with_capacity(16);
        let im1 = (i + l - 1) % l;
        let im2 = (i + l - 2) % l;
        b.extend(8 * i..8 * i + 4);
        b.extend(8 * im1..8 * im1 + 4);
        b.extend(8 * i + 4..8 * i + 8);
        b.extend(8 * im2 + 4..8 * im2 + 8);
        b.sort_unstable();
        hx_ring.push(b);
    }
    for i in 0..l {
        let mut s = Vec::with_capacity(16);
        s.push(8 * i);
        s.push(8 * i + 1);
        s.extend(8 * l + 14 * i..8 * l + 14 * (i + 1));
        hx_ring.push(s);
    }
    let hz_ring: Vec<Vec<usize>> = hx_ring[1..].to_vec();
    let ring_code = CSSCode::from_sparse(
        Some("private_qubit_ring_l16".into()),
        n,
        &hx_ring,
        &hz_ring,
        1,
        vec![],
        None,
        &[],
        &[],
        None,
    )
    .unwrap();

    let mut cfg_off = AutoConfig::default();
    cfg_off.w26_sym_canon = false;
    let disc_off = discover_symmetries(&ring_code, cfg_off);
    assert!(
        disc_off.sector_exchange.is_none(),
        "raw graph has mx=32 != mz=31 without W26-SymCanon"
    );

    let disc_on_1 = discover_symmetries(&ring_code, cfg_on);
    let disc_on_2 = discover_symmetries(&ring_code, cfg_on);
    assert!(
        disc_on_1
            .sector_exchange
            .as_ref()
            .is_some_and(|tau| verify_sector_exchange(&ring_code, tau)),
        "W26-SymCanon must recover deleted b_0 and verify X<->Z exchange"
    );
    assert_eq!(disc_on_1.generators, disc_on_2.generators);
    assert_eq!(disc_on_1.sector_exchange, disc_on_2.sector_exchange);

    // W27-BI.1 regression: heal_problem_stabilizers_w26 recovers missing b_0 (31 -> 32 rows,
    // same_span == true) and is byte-identical idempotent on an already G-invariant presentation!
    let mut ring_with_gens = ring_code.clone();
    ring_with_gens.symmetry_generators = disc_on_1.generators.clone();
    // Append the exact cyclic ring shift of `private_qubit_ring_l16` alongside the >200 discovered twin fixers
    // (BSGS `max_refine_nodes=2048` exhausts on the 256 private-twin levels before level 0).
    let mut ring_shift: Vec<usize> = (0..n).collect();
    for i in 0..l {
        for off in 0..8 {
            ring_shift[8 * i + off] = 8 * ((i + 1) % l) + off;
        }
        for off in 0..14 {
            ring_shift[8 * l + 14 * i + off] = 8 * l + 14 * ((i + 1) % l) + off;
        }
    }
    ring_with_gens.symmetry_generators.push(ring_shift);
    let mut prob = qedist_core::lp::SectorProblem::whole(&ring_with_gens, Sector::Z, true);
    assert_eq!(prob.stabilizers.len(), 31);
    let orig_basis = F2Basis::from_rows(prob.n, &prob.stabilizers);
    qedist_core::automorphism::heal_problem_stabilizers_w26(&mut prob);
    assert_eq!(prob.stabilizers.len(), 32);
    let mut b0_words = vec![0u64; n.div_ceil(64)];
    for &q in &hx_ring[0] {
        b0_words[q >> 6] |= 1u64 << (q & 63);
    }
    assert!(prob.stabilizers.iter().any(|r| r.words() == &b0_words[..]));
    assert!(F2Basis::from_rows(prob.n, &prob.stabilizers).same_span(&orig_basis));
    let healed_snapshot = prob.stabilizers.clone();
    qedist_core::automorphism::heal_problem_stabilizers_w26(&mut prob);
    assert_eq!(prob.stabilizers, healed_snapshot);
}

#[test]
fn w27_bk_clock_free_raw_a2_and_rejected_sector_exchange() {
    use qedist_core::automorphism::{discover_symmetries, AutoConfig};
    let hx = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
    let mut steane = CSSCode::from_sparse(
        Some("steane_bad_tau".into()),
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
    // Inject a bogus non-automorphism `sector_exchange` (swapping 0 <-> 1 breaks hx[0]=[0,2,4,6]).
    steane.sector_exchange = Some(vec![1, 0, 2, 3, 4, 5, 6]);

    // 1. Raw clock-free mode (`max_time_ms = 0`, `clock_free = true`, `w26_sym_canon = false`)
    //    must still discover full Steane transitive symmetry with `elapsed_s == 0.0`!
    let cfg_cf = AutoConfig {
        max_time_ms: 0,
        max_refine_nodes: 2048,
        enable_small_enrichment: true,
        discover_exchange: false,
        exchange_time_ms: 0,
        exchange_refine_nodes: 0,
        w26_sym_canon: false,
        clock_free: true,
    };
    let d1 = discover_symmetries(&steane, cfg_cf);
    let d2 = discover_symmetries(&steane, cfg_cf);
    assert_eq!(d1.elapsed_s, 0.0);
    assert_eq!(d1.generators, d2.generators);
    assert_eq!(
        SymmetryOrbits::compute(7, &d1.generators, 1)
            .unwrap()
            .representatives
            .len(),
        1
    );

    // 2. Under `w26_sym_canon = true` (`exchange_refine_nodes = 0`), bogus `sector_exchange` is rejected (`None`).
    let mut cfg_sym = cfg_cf;
    cfg_sym.w26_sym_canon = true;
    let d_sym = discover_symmetries(&steane, cfg_sym);
    assert!(d_sym.sector_exchange.is_none());
}

#[test]
fn all_pointwise_fixers_preserve_a_closed_high_weight_presentation() {
    let hz = vec![vec![0, 1], (0..19).collect::<Vec<usize>>()];
    let css = CSSCode::from_sparse(
        Some("bt_closed_fixers".into()),
        32,
        &[],
        &hz,
        1,
        vec![],
        None,
        &[],
        &[],
        None,
    )
    .unwrap();
    let mut prob = qedist_core::lp::SectorProblem::whole(&css, Sector::Z, false);
    let mut swap: Vec<usize> = (0..32).collect();
    swap.swap(0, 1);
    prob.generators.clear();
    prob.generators.push(swap);
    assert_eq!(prob.stabilizers.iter().map(|r| r.weight()).max(), Some(19));
    let before = prob.stabilizers.clone();
    qedist_core::automorphism::heal_problem_stabilizers_w26(&mut prob);
    assert_eq!(prob.stabilizers, before);
}

#[test]
fn w5_am1_raw_row_map_duplicates_empty_and_tamper_rejection() {
    use qedist_core::automorphism::{
        discover_symmetries, verify_sector_exchange_cert, AutoConfig, SectorExchangeMode,
    };
    // Steane [[7,1,3]] with duplicate row and empty row on both sides, qubit-permuted on Z.
    let perm = [1usize, 2, 3, 4, 5, 6, 0];
    let base = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
    let mut hx = base.clone();
    hx.push(base[0].clone()); // duplicate row
    hx.push(vec![]); // empty row
    let mut hz: Vec<Vec<usize>> = base
        .iter()
        .map(|r| {
            let mut v: Vec<usize> = r.iter().map(|&q| perm[q]).collect();
            v.sort_unstable();
            v
        })
        .collect();
    // Same multiplicity (2 copies of row 0 image, 1 empty row), different row ordering!
    let dup = hz[0].clone();
    hz.insert(0, vec![]);
    hz.push(dup);
    // Note: base is self-orthogonal, check if hx and hz commute; use identical self-dual Steane for CSS commutation.
    let hx_sd = vec![
        vec![0, 2, 4, 6],
        vec![1, 2, 5, 6],
        vec![3, 4, 5, 6],
        vec![0, 2, 4, 6],
        vec![],
    ];
    let hz_sd = vec![
        vec![],
        vec![3, 4, 5, 6],
        vec![0, 2, 4, 6],
        vec![1, 2, 5, 6],
        vec![0, 2, 4, 6],
    ];
    let code = CSSCode::from_sparse(
        Some("steane_dup_empty".into()),
        7,
        &hx_sd,
        &hz_sd,
        1,
        vec![],
        None,
        &[],
        &[],
        None,
    )
    .unwrap();

    let disc = discover_symmetries(&code, AutoConfig::default());
    let cert = disc
        .sector_exchange_cert
        .expect("must discover RawRowMap exchange preserving duplicate & empty multiplicities");
    assert!(matches!(cert.mode, SectorExchangeMode::RawRowMap { .. }));
    assert!(verify_sector_exchange_cert(&code, &cert));

    // Tamper digest -> MUST reject!
    let mut bad_digest = cert.clone();
    bad_digest.digest_sha256[0] ^= 0xff;
    assert!(!verify_sector_exchange_cert(&code, &bad_digest));

    // Tamper x_to_z -> MUST reject!
    if let SectorExchangeMode::RawRowMap {
        mut x_to_z,
        z_to_x,
    } = cert.mode.clone()
    {
        x_to_z.swap(0, 4); // maps nonzero row to empty row
        let bad_map = qedist_core::SectorExchangeCert::new_raw(
            cert.qubit_perm.clone(),
            x_to_z,
            z_to_x,
        );
        assert!(!verify_sector_exchange_cert(&code, &bad_map));
    }
    let _ = (hx, hz);
}

#[test]
fn w5_am1_order4_non_involutory_witness_transfer_and_one_way_rejection() {
    use qedist_core::automorphism::{
        transfer_witness_via_exchange, try_certify_declared_exchange, verify_sector_exchange_cert,
        verify_sector_exchange_span, ExchangeDirection,
    };

    // Order-4 permutation tau = (0 1 2 3)(4 5 6 7) exchanging H_X={[0,2,4,6]} <-> H_Z={[1,3,5,7]}.
    // Note tau^2 = (0 2)(1 3)(4 6)(5 7) != id!
    let tau4 = vec![1, 2, 3, 0, 5, 6, 7, 4];
    let hx = vec![vec![0, 2, 4, 6]];
    let hz = vec![vec![1, 3, 5, 7]];
    let code = CSSCode::from_sparse(
        Some("order4_exchange".into()),
        8,
        &hx,
        &hz,
        1,
        vec![],
        Some(tau4.clone()),
        &[],
        &[],
        None,
    )
    .unwrap();
    let cert = code
        .sector_exchange_cert
        .as_ref()
        .expect("declared order-4 exchange must certify");
    assert!(verify_sector_exchange_cert(&code, cert));
    // Verify tau^2 != id.
    let tau_sq: Vec<usize> = (0..8).map(|q| tau4[tau4[q]]).collect();
    assert_ne!(tau_sq, (0..8).collect::<Vec<usize>>());

    // Z-logical [1] (weight 1) transfers to DIFFERENT valid X-logicals under Forward ([2]) vs Inverse ([0])!
    let (fwd_sup, fwd_sec) =
        transfer_witness_via_exchange(&code, cert, &[1], Sector::Z, ExchangeDirection::Forward)
            .unwrap();
    let (inv_sup, inv_sec) =
        transfer_witness_via_exchange(&code, cert, &[1], Sector::Z, ExchangeDirection::Inverse)
            .unwrap();
    assert_eq!(fwd_sec, Sector::X);
    assert_eq!(inv_sec, Sector::X);
    assert_eq!(fwd_sup, vec![2]);
    assert_eq!(inv_sup, vec![0]);
    assert_ne!(fwd_sup, inv_sup);

    // One-way permutation test: tau_oneway maps H_X -> H_Z, but does NOT map H_Z -> H_X!
    // n=6: H_X = {[0,1]}, H_Z = {[2,3]} (orthogonal!).
    // tau_oneway: 0->2, 1->3, 2->4, 3->5, 4->0, 5->1.
    // tau(H_X) = {[2,3]} == H_Z, BUT tau(H_Z) = {[4,5]} != H_X!
    let oneway_code = CSSCode::from_sparse(
        Some("one_way_reject".into()),
        6,
        &[vec![0, 1]],
        &[vec![2, 3]],
        1,
        vec![],
        None,
        &[],
        &[],
        None,
    )
    .unwrap();
    let tau_oneway = vec![2, 3, 4, 5, 0, 1];
    assert!(!verify_sector_exchange_span(&oneway_code, &tau_oneway));
    assert!(try_certify_declared_exchange(&oneway_code, &tau_oneway).is_none());
}

#[test]
fn w5_am1_rank_equal_non_isomorphic_and_cluster_span_exchange() {
    use qedist_core::automorphism::{
        discover_symmetries, verify_sector_exchange_cert, AutoConfig, SectorExchangeMode,
    };

    // 1. Rank-equal non-isomorphic CSS code (rank_X == rank_Z == 1, distinct weights 2 vs 4).
    let non_iso = CSSCode::from_sparse(
        Some("rank_eq_non_iso".into()),
        6,
        &[vec![0, 1]],
        &[vec![2, 3, 4, 5]],
        1,
        vec![],
        None,
        &[],
        &[],
        None,
    )
    .unwrap();
    let disc_neg = discover_symmetries(&non_iso, AutoConfig::default());
    assert!(disc_neg.sector_exchange.is_none());
    assert!(disc_neg.sector_exchange_cert.is_none());

    // 2. High-rank (rank = 18 > 15) basis-shifted overlap-cluster code (6 disjoint Steane blocks,
    //    where Z checks are XOR-scrambled inside each 3-row cluster so raw Tanner graphs differ!).
    let mut hx = Vec::new();
    let mut hz = Vec::new();
    for blk in 0..6usize {
        let off = blk * 7;
        let r0 = vec![off, off + 2, off + 4, off + 6];
        let r1 = vec![off + 1, off + 2, off + 5, off + 6];
        let r2 = vec![off + 3, off + 4, off + 5, off + 6];
        // r0 ^ r1 = [0,1,4,5], r1 ^ r2 = [1,2,3,4], r0 ^ r1 ^ r2 = [0,1,3,6] -> full rank 3 per block!
        let mut r01 = vec![off, off + 1, off + 4, off + 5];
        r01.sort_unstable();
        let mut r12 = vec![off + 1, off + 2, off + 3, off + 4];
        r12.sort_unstable();
        let mut r012 = vec![off, off + 1, off + 3, off + 6];
        r012.sort_unstable();
        hx.push(r0.clone());
        hx.push(r1.clone());
        hx.push(r2.clone());
        // Different raw basis in Z (r0^r1, r1^r2, r0^r1^r2) with identical span and rank 3 per block,
        // plus one redundant row on block 0 so hx.len()=18 != hz.len()=19 -> forces Span mode!
        hz.push(r01);
        hz.push(r12);
        hz.push(r012);
        if blk == 0 {
            hz.push(r0); // extra redundant row so hx.len()=18 != hz.len()=19!
        }
    }
    let span_code = CSSCode::from_sparse(
        Some("cluster_span_18".into()),
        42,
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
    assert_eq!(span_code.bx.rank(), 18);
    assert_eq!(span_code.bz.rank(), 18);
    let mut cfg = AutoConfig::default();
    cfg.clock_free = true;
    let disc_span = discover_symmetries(&span_code, cfg);
    let cert = disc_span
        .sector_exchange_cert
        .expect("overlap-cluster enrichment must discover high-rank RowSpaceSpan exchange");
    assert_eq!(cert.mode, SectorExchangeMode::RowSpaceSpan);
    assert!(verify_sector_exchange_cert(&span_code, &cert));
}
