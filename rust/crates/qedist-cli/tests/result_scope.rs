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
