# Verification example

The AJ58 lifted-product code has 1,972 physical qubits and 248 logical qubits. A completed exclusion through weight 19 and verified weight-20 logical operators establish distance 20. The example input records the published construction source.

```sh
qedist audit-bundle validation/AJ58-exact.tar.gz
qedist certify examples/aj58.json --profile lp --cutoff 19 --no-proposed-additions --out runs/aj58
qedist audit runs/aj58
```

The archive contains a completed QEDist 0.1 run using the `lp` engine, its physical witnesses, and the corresponding checker sources. The auditor checks the input, native sources, witnesses, and completion records.

The command above reproduces the archived search settings. Omitting `--no-proposed-additions` enables the release default. All four configurations below certify the same distance. To compare both engines, select `--profile css` or `--profile lp` and give each run a fresh output directory.

| Proposed-addition pruning | CSS nodes | LP nodes |
|---|---:|---:|
| Disabled (archive setting) | 4,710,327 | 1,278,318 |
| Enabled (current default) | 4,585,626 | 1,259,129 |

## Tests

Run `python -m unittest discover -s tests -v` from the source directory. Tests cover small-code distance oracles, input validation, CSS and LP coverage, fixed pruning settings, kernel parity, product-group actions, resumed and sharded searches, circuit models, portable archives and corrupted records. Symmetry tests include relabeled coordinates, fixed points, induced LP stripe actions and altered generator files or root lists. The CI workflow runs on Linux and macOS.

Run `cargo test --workspace --locked --manifest-path rust/Cargo.toml` from the repository root, or `cargo test --workspace --locked` from `rust/`, to test the Rust solver. CI also builds the release executable and verifies that its BB144 example returns code distance 12 with a checked physical witness.
