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
