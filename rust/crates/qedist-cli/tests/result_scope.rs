use std::path::Path;
use std::process::Command;

#[test]
fn exact_distance_reports_requested_scope() {
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/repetition3.json");
    for (sector, scope, distance) in [
        ("x", "x", 3),
        ("z", "z", 1),
        ("auto", "code", 1),
        ("both", "code", 1),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_qedist-cli"))
            .arg("certify")
            .arg(&input)
            .args([
                "--protocol", "w30-auto", "--exact", "--sector", sector, "--json",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(result["distance_scope"], scope);
        assert_eq!(result["exact_distance"], distance);
        assert_eq!(result["witness_verified"], true);
    }
}

fn example_run(command: &str, input: &str, flags: &[&str]) -> std::process::Output {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples").join(input);
    Command::new(env!("CARGO_BIN_EXE_qedist-cli"))
        .arg(command)
        .arg(example)
        .args(flags)
        .arg("--json")
        .output()
        .unwrap()
}

fn result(input: &str, flags: &[&str], exit_code: i32) -> serde_json::Value {
    let output = example_run("certify", input, flags);
    assert_eq!(output.status.code(), Some(exit_code), "{}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn fixed_cutoff_witness_exit_depends_on_certified_distance() {
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/unequal_sectors3.json");
    let repetition = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/repetition3.json");
    for (input, sector, method, weight, exact, exit) in [
        ("steane.json", "both", "search", 3, None, 10),
        (fixture, "both", "direct_certificate", 2, None, 10),
        (repetition, "z", "search", 1, Some(1), 0),
        ("independent_hgp.json", "both", "direct_certificate", 2, Some(2), 0),
    ] {
        let report = result(input, &["--cutoff", "3", "--sector", sector, "--no-symmetry"], exit);
        assert_eq!(report["status"], "witness");
        assert_eq!(report["result_method"], method);
        assert_eq!(report["witness_verified"], true);
        assert_eq!(report["distance_upper_bound"], weight);
        assert_eq!(report["exact_distance"].as_u64(), exact);
    }
}

fn assert_witness(report: &serde_json::Value, sector: &str, support: &[usize], source: &str) {
    assert_eq!(report["witness_verified"], true);
    assert_eq!(report["witness_sector"], sector);
    assert_eq!(report["witness"], serde_json::json!(support));
    assert_eq!(report["witness_weight"], support.len());
    assert_eq!(report["distance_upper_bound"], support.len());
    assert_eq!(report["witness_source"], source);
}

#[test]
fn lp_exclusion_closes_only_with_full_coverage() {
    let input = "catalogue/lp-f2-20-4-3.json";
    let base = ["--profile", "lp", "--cutoff", "2", "--protocol", "p0", "--sector", "both"];
    let full = result(input, &base, 0);
    assert_eq!(full["status"], "excluded");
    assert_eq!(full["distance_lower_bound"], 3);
    assert_eq!(full["exact_distance"], 3);
    assert_eq!(full["sector_exchange_cert"]["verified"], true);
    assert_witness(&full, "Z", &[0, 12, 16], "supplied");

    let mut shard_flags = base.to_vec();
    shard_flags.extend(["--shard", "1/8"]);
    let shard = result(input, &shard_flags, 0);
    assert_eq!(shard["status"], "excluded");
    assert_eq!(shard["coverage_scope"], "shard");
    assert_eq!(shard["last_excluded_cutoff"], 2);
    assert!(shard["distance_lower_bound"].is_null());
    assert!(shard["exact_distance"].is_null());
    assert_witness(&shard, "Z", &[0, 12, 16], "supplied");

    let capped = result(input, &["--profile", "lp", "--exact", "--node-cap", "0"], 75);
    assert_eq!(capped["status"], "incomplete");
    assert_eq!(capped["stop_reason"], "node_cap");
    assert!(capped["exact_distance"].is_null());
    assert_witness(&capped, "Z", &[0, 12, 16], "supplied");
}

#[test]
fn shortest_witness_uses_requested_sectors_even_when_search_stops_in_x() {
    let input = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/supplied_unequal_sectors3.json");
    let base = ["--protocol", "p0", "--no-symmetry", "--cutoff", "2"];
    for (options, status, method) in [
        (vec!["--sector", "both"], "witness", "direct_certificate"),
        (vec!["--sector", "both", "--shard", "0/1"], "witness", "search"),
        (vec!["--sector", "auto", "--node-cap", "0"], "incomplete", "search"),
    ] {
        let mut flags = base.to_vec();
        flags.extend(options);
        let report = result(input, &flags, 0);
        assert_eq!(report["status"], status);
        assert_eq!(report["result_method"], method);
        assert_eq!(report["distance_lower_bound"], 1);
        assert_eq!(report["exact_distance"], 1);
        assert_witness(&report, "Z", &[2], "supplied");
        if method == "search" {
            assert_eq!(report["sectors_searched"], serde_json::json!(["X"]));
        }
    }

    let mut flags = base.to_vec();
    flags.extend(["--sector", "x"]);
    let x = result(input, &flags, 10);
    assert_witness(&x, "X", &[0, 2], "search");
    assert!(x["exact_distance"].is_null());
    flags.extend(["--node-cap", "0"]);
    let capped_x = result(input, &flags, 75);
    assert_witness(&capped_x, "X", &[0, 1, 2], "supplied");
    assert!(capped_x["exact_distance"].is_null());
}

#[test]
fn exclusion_retains_witnesses_generated_by_direct_certificates_or_planning() {
    let direct = result("independent_hgp.json", &["--cutoff", "1"], 0);
    assert_eq!(direct["status"], "excluded");
    assert_eq!(direct["result_method"], "direct_certificate");
    assert_eq!(direct["exact_distance"], 2);
    assert_witness(&direct, "Z", &[0, 3], "disjoint_dual");

    let planned = result("steane.json", &["--cutoff", "2", "--no-symmetry"], 0);
    assert_eq!(planned["status"], "excluded");
    assert_eq!(planned["exact_distance"], 3);
    assert_witness(&planned, "X", &[0, 1, 2], "upper_witness");
}

#[test]
fn checkpoint_with_pending_work_and_completed_resume_shard_have_distinct_exit_codes() {
    let input = "symmetry/pp512.json";
    let path = std::env::temp_dir().join(format!("qedist-exit-frontier-{}.bin", std::process::id()));
    let base = [
        "--protocol", "p0", "--sector", "x", "--cutoff", "18", "--threads", "1",
        "--no-symmetry", "--no-coset-pruning", "--timeout", "30",
    ];
    let mut flags = base.to_vec();
    flags.extend(["--frontier-ckpt-secs", "1", "--frontier-ckpt-out", path.to_str().unwrap()]);
    let snapshot = result(input, &flags, 75);
    assert_eq!(snapshot["status"], "checkpointed");
    assert_eq!(snapshot["frontier_ckpt_out"], path.to_str().unwrap());
    let pending = snapshot["frontier_ckpt_tasks"].as_u64().unwrap();
    assert!(pending > 0);
    assert!(snapshot["exact_distance"].is_null());

    // The last of pending + 1 shards has no assigned subtree to explore.
    let empty_shard = format!("{pending}/{}", pending + 1);
    let mut flags = base.to_vec();
    flags.extend(["--resume-frontier", path.to_str().unwrap(), "--shard", &empty_shard]);
    let completed = result(input, &flags, 0);
    std::fs::remove_file(path).unwrap();
    assert_eq!(completed["status"], "excluded");
    assert_eq!(completed["coverage_scope"], "shard");
    assert!(completed["distance_lower_bound"].is_null());
}

#[test]
fn pending_frontier_and_resume_can_already_have_exact_distance_one() {
    // The repetition summand has X distance 20. Its singleton Z logical settles
    // the whole-code minimum while the first X task still has a large frontier.
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let bytes = std::fs::read(examples.join("symmetry/pp512.json")).unwrap();
    let pp: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let n = pp["n"].as_u64().unwrap() as usize;
    let mut hz = pp["hz"].as_array().unwrap().clone();
    hz.extend((n..n + 19).map(|q| serde_json::json!([q, q + 1])));
    let model = serde_json::json!({
        "schema": "cssdist.code.v1", "n": n + 20, "hx": pp["hx"], "hz": hz,
        "witnesses": {"Z": [[n]]}
    });
    let input = std::env::temp_dir().join(format!("qedist-pp-repetition-{}.json", std::process::id()));
    let frontier = input.with_extension("bin");
    std::fs::write(&input, serde_json::to_vec(&model).unwrap()).unwrap();
    let base = [
        "--protocol", "p0", "--sector", "both", "--cutoff", "18", "--threads", "1",
        "--no-symmetry", "--no-coset-pruning",
    ];
    let mut flags = base.to_vec();
    flags.extend(["--frontier-ckpt-secs", "1", "--frontier-ckpt-out", frontier.to_str().unwrap()]);
    let snapshot = result(input.to_str().unwrap(), &flags, 0);
    assert_eq!(snapshot["status"], "checkpointed");
    assert!(snapshot["frontier_ckpt_tasks"].as_u64().unwrap() > 0);
    assert_eq!(snapshot["exact_distance"], 1);
    assert_witness(&snapshot, "Z", &[n], "supplied");

    let mut flags = base.to_vec();
    flags.extend(["--resume-frontier", frontier.to_str().unwrap(), "--timeout", "0"]);
    let resumed = result(input.to_str().unwrap(), &flags, 0);
    assert_eq!(resumed["status"], "timeout");
    assert_eq!(resumed["exact_distance"], 1);
    assert_witness(&resumed, "Z", &[n], "supplied");
    std::fs::remove_file(frontier).unwrap();
    std::fs::remove_file(input).unwrap();
}

#[test]
fn exact_ladders_report_only_completed_shard_coverage() {
    let base = ["--protocol", "p0", "--sector", "x", "--no-symmetry", "--threads", "1"];
    for exact in [false, true] {
        let mut flags = base.to_vec();
        if exact {
            flags.push("--exact");
        }
        flags.extend(["--shard", "1/8"]);
        let report = result("steane.json", &flags, 0);
        assert_eq!(report["coverage_scope"], "shard");
        assert_eq!(report["status"], "excluded");
        assert_eq!(report["cutoff"], 3);
        assert_eq!(report["effective_cutoff"], 3);
        assert_eq!(report["last_excluded_cutoff"], 3);
        assert!(report["exact_distance"].is_null());
        assert!(report["distance_lower_bound"].is_null());
    }
    let mut flags = base.to_vec();
    flags.extend(["--exact", "--shard", "0/1"]);
    let full = result("steane.json", &flags, 0);
    assert_eq!(full["coverage_scope"], "full");
    assert_eq!(full["exact_distance"], 3);
    assert_eq!(full["last_excluded_cutoff"], 2);
    assert_eq!(full["distance_lower_bound"], 3);
    assert_eq!(full["solver_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(full["matrix_sha256"], "8917eb25d511152b71fbf3348b2c4b6ed2c41ea8a0527c5d334a4510d44a1b71");
}

#[test]
fn cleanstrip_exclusion_stays_local_with_or_without_sharding() {
    let mut flags = vec!["--protocol", "w30-auto+a5", "--cutoff", "2", "--cleanstrip-sector", "v", "--sector", "x", "--threads", "1"];
    for scope in ["cleanstrip", "shard_cleanstrip"] {
        if scope == "shard_cleanstrip" {
            flags.extend(["--shard", "1/2"]);
        }
        let report = result("symmetry/bb144.json", &flags, 0);
        assert_eq!(report["coverage_scope"], scope);
        assert_eq!(report["status"], "excluded");
        assert_eq!(report["last_excluded_cutoff"], 2);
        assert!(report["distance_lower_bound"].is_null());
    }
}

#[test]
fn search_work_matches_the_stop_reason() {
    let flags = ["--protocol", "p0+a6", "--cutoff", "3", "--node-cap", "1", "--sector", "both", "--no-symmetry", "--threads", "1"];
    let capped = result("steane.json", &flags, 75);
    assert_eq!(capped["status"], "incomplete");
    assert_eq!(capped["stop_reason"], "node_cap");
    assert_eq!(capped["nodes"], 1);
    assert_eq!(capped["sectors_planned"], serde_json::json!(["X", "Z"]));
    assert_eq!(capped["sectors_searched"], serde_json::json!(["X"]));
    assert_eq!(capped["sectors_completed"], serde_json::json!([]));
    assert!(capped["distance_lower_bound"].is_null());

    let heuristic_capped = result("steane.json", &[
        "--protocol", "w30-auto+a5+w34primal", "--no-symmetry", "--cutoff", "3",
        "--node-cap", "0", "--threads", "1",
    ], 75);
    assert_eq!(heuristic_capped["stop_reason"], "node_cap");
    assert_eq!(heuristic_capped["nodes"], 0);

    let late = result("symmetry/bb144.json", &["--cutoff", "9", "--tier", "auto", "--probe-secs", "3", "--timeout", "0", "--node-cap", "2", "--no-symmetry"], 75);
    assert_eq!(late["status"], "timeout");
    assert_eq!(late["stop_reason"], "timeout");
    assert_eq!(late["tier_decision"]["reason"], "timeout");
    assert_eq!(late["tier_decision"]["probe_nodes"], 0);
    assert_eq!(late["sectors_searched"], serde_json::json!([]));

    let direct = result("independent_hgp.json", &["--exact"], 0);
    assert_eq!(direct["result_method"], "direct_certificate");
    assert_eq!(direct["sectors_searched"], serde_json::json!([]));
    assert_eq!(direct["exact_distance"], 2);
}

#[test]
fn invalid_options_fail_before_shortcut_certificates() {
    for (command, flags, message) in [
        ("certify", vec!["--profile", "unknown"], "unknown profile"),
        ("inspect", vec!["--profile", "unknown"], "unknown profile"),
        ("certify", vec!["--protocol", "unknown"], "protocol"),
        ("certify", vec!["--exact", "--cutoff", "2"], "--exact and --cutoff"),
        ("certify", vec!["--hx", "other.mtx"], "either a code JSON"),
    ] {
        let output = example_run(command, "independent_hgp.json", &flags);
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains(message));
        assert!(output.stdout.is_empty());
    }
}
