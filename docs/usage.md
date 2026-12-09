# Using QEDist

The `qedist` examples use the installed Python package and run from the source or companion directory. You can also invoke them with `python -m cssdist`. For the standalone Rust solver, see [Rust CLI](#rust-cli).
Use a fresh output directory for each independent campaign.

## Physical check matrices

```python
from cssdist import CSSCode
from cssdist.campaign import certify

code = CSSCode.from_sparse(n=4, hx=[[0, 1, 2, 3]], hz=[[0, 1, 2, 3]])
result = certify(code, 'runs/my-code', cutoff=1, seconds_per_shard=30)
print(result['exact_distance'])  # 2
```

`CSSCode.from_dense(hx, hz)` accepts rows of binary integers. Physical sparse
supports use zero-based qubit indices. Polynomial and F₄ conventions are given
in [input-format.md](input-format.md). `k=0` inputs have no nontrivial logical
distance and are rejected.

Import or export check matrices as plain-text sparse `.mtx` files.

```sh
qedist import-matrices hx.mtx hz.mtx --output runs/imported.json
qedist export-matrices runs/imported.json \
  --hx runs/hx-export.mtx --hz runs/hz-export.mtx
```

Supported files are `coordinate integer general` or `coordinate pattern general`,
with one-based indices and binary coefficients. Repeated entries sum modulo two.
Only add `--period P` when the matrices use consecutive length-P cyclic blocks;
the corresponding physical translation must preserve both stabilizer spaces.
Matrix import does not infer sector exchange.

## Run limits and resume

General stabilizer inputs use `certify-stabilizer` and `audit-stabilizer`. That interface supports verified qubit symmetries, `--shards`, `--workers` and `--resume`. Its `--seconds` and `--seconds-per-shard` flags are aliases for the per-shard wall budget. Omitted symmetry and pruning flags inherit the saved configuration on resume. [General stabilizer example, coverage proof and conventions](stabilizer-distance.md)

A shard is an independent partition of the search. For CSS inputs, `--shards` sets the number of partitions per sector or LP subproblem, and `--workers` limits how many run concurrently.

```sh
qedist certify examples/independent_qc.json --cutoff 3 \
  --shards 4 --workers 2 --seconds-per-shard 30 --out runs/resumable
qedist certify examples/independent_qc.json --cutoff 3 \
  --shards 4 --workers 2 --seconds-per-shard 60 --out runs/resumable --resume
```

Code, cutoff, shard partition, native profile and symmetry/pruning settings must
stay fixed. Time or node limits may increase. Completed shards are reused;
unfinished shards restart their assigned search, retaining records of prior
attempts. Changing the number of concurrent workers does not change the
partition. More shards can repeat work near the top of the search tree.

New CSS searches and calibration enable the proposed-addition test by default.
Use `--no-proposed-additions` to disable it for either command. On resume,
omitting this option and `--proposed-additions` inherits the campaign's saved
setting. Older campaigns without this field retain the disabled setting.
An explicit conflicting flag is rejected. In Python, `certify` uses
`proposed_additions=None` for this automatic choice. Pass `True` or `False`
to choose explicitly. `calibrate` defaults to `proposed_additions=True`.

New searches automatically select the fast engine when the input
and cutoff fit, and expanded storage otherwise. Use `--large-capacity` to force
expanded storage or `--no-large-capacity` to require the fast variant. The latter
rejects inputs and options exceeding its capabilities. A resumed campaign keeps
its recorded engine, and a conflicting flag is rejected. The Python argument
`large_capacity=None` makes the automatic choice, with `True` and `False` forcing
the corresponding variant. This option is available for `certify`, `calibrate`,
`certify-circuit` and `certify-stabilizer`. See [engine capacities](native-profiles.md#capacity-and-memory).

`--node-cap` bounds native nodes. Limits apply per shard; native checks are
periodic and the wrapper allows a small cleanup grace period. For `certify`, `--stop-on-witness`
stops launching additional shards after a physically verified witness is found;
already-running shards finish under their limits. No pending shard receives
lower-bound credit.

`--memory-mib 1024` optionally budgets one GiB of live native vector allocations
per worker. It is available for `certify`, `calibrate`, `certify-circuit` and `certify-stabilizer`,
or as `memory_mib=1024` in their Python calls. A memory budget automatically
selects expanded storage and cannot be combined with `--no-large-capacity`.
Omitting the budget allows allocations as memory permits. Input validation in
Python and other process overhead use
additional memory. Reaching the allocation budget records an incomplete
attempt, whose node count is unavailable. CSS, LP and general stabilizer campaigns can resume with a
larger budget or with the option omitted. Campaigns saved with fixed storage
retain that engine and accept time and node budgets.

For CSS inputs, `--no-symmetry` uses every physical qubit as a starting point (root) in both sectors. `--no-coset-pruning`
disables stabilizer-overlap pruning but does not produce a complete pool of
low-weight logical representatives. Distance certification and pool enumeration
have different completeness requirements.

## Results and exit status

| Exit code | Outcome |
|---|---|
| 0 | Exact distance or completed certified interval. |
| 10 | Witness found without a matching completed lower bound. |
| 75 | Incomplete required search. |
| 2 | Invalid input, incompatible records or execution failure. |

A weight-one witness is already exact for a code with `k>0`. A verified parity
certificate can also tighten the effective cutoff. The requested cutoff and
physical certificate remain in the records; the audit checks the reduction.

Each run preserves physical inputs, immutable configuration, native sources,
build identity, executable, transcripts, attempts and witnesses. Recompute the
bounds with `qedist audit RUN_DIRECTORY` for CSS or LP runs, with
`qedist audit-stabilizer RUN_DIRECTORY` for general stabilizer runs, and with
`qedist audit-circuit RUN_DIRECTORY` for circuit runs. Inspect
`distance_lower_bound`, `distance_upper_bound` and `exact_distance` in the output.
A circuit result can have `status: EXCLUDED` and a non-null `exact_distance`
when the exclusion and a checked witness give matching bounds. A
`WITNESS_FOUND` result returns exit code 10, including when reproduced by an
audit. Copy the complete directory when transferring a campaign.

A `.running.lock` prevents simultaneous writers. Remove a stale lock only after
confirming the original writer has stopped. Keep failed and timed-out attempts:
they are part of the execution history, not evidence of a completed exclusion.

## Cache and profiles

The compiler is selected through the configured C++ toolchain. Use
`qedist certify --help` for the current options, including `--cache` when you
want build files in a specified directory. Original campaigns must be resumed
with their recorded profile; they are never migrated to the current default.
See [native-profiles.md](native-profiles.md).

## Tests

From the release root, with the wheel installed or the source available:

```sh
python -m unittest discover -s tests -v
```

The suite compares small instances against direct support enumeration and
exercises symmetry checks, parity, degeneracy, sharding, resume, source
identity and tampered evidence. Passing tests does not certify a new input;
that requires a completed campaign and audit.

For a small functionality replay:

```sh
python -m tools.benchmark --cases polynomial_20 independent_qc \
  --out runs/functionality --summary runs/functionality-summary.json
```

This includes local startup and build effects. The [benchmark guide](benchmarking.md)
explains how to control the inputs, budgets and timing scope in a comparison.

For LP tensor blocks, including non-Abelian inputs, see [split search and per-shard budgets](lp-block-search.md). For detector/observable models, see [circuit search](CIRCUIT_DISTANCE.txt).

## Rust CLI

Build `qedist-cli` from the full repository checkout. The quickstart certifies BB144. To tune a binary for the machine on which it will run, prefix the build command with `RUSTFLAGS="-C target-cpu=native"`. [Build and quickstart](../README.md#rust-css-solver)

Run these commands from the repository root. The first inspects the code and looks for symmetries. The second searches for any nontrivial logical operator of weight at most 11.

```sh
./rust/target/release/qedist-cli inspect examples/symmetry/bb144.json --discover-symmetry
./rust/target/release/qedist-cli certify examples/symmetry/bb144.json \
  --protocol w30-auto --cutoff 11 --threads 4 --json
```

**Inputs.** Supply physical CSS checks in `cssdist.code.v1` JSON, cyclic LP constituents in `cssdist.lp.v1` JSON, or a pair of sparse check matrices with `--hx hx.mtx --hz hz.mtx` in place of the JSON filename. JSON supports use zero-based qubit indices. Sparse coordinate files use one-based row and column indices. For matrices laid out in cyclic blocks, `--period P` specifies the block length. The default profile is `css`. Use `--profile lp` for the tensor-block reduction when the input supplies a verifiable LP layout. [Four-qubit JSON example](../README.md#physical-css-checks)

**Protocol and symmetry.** The default protocol is `P0`. Select `--protocol w30-auto` for the search in the quickstart. The default symmetry setting uses declared symmetries. With `w30-auto`, the solver can also look for symmetries when none are declared. Use `--symmetry auto-discover` to request discovery, `--symmetry FILE` to supply permutations, or `--no-symmetry` to disable symmetry reductions. The solver verifies each symmetry against the physical stabilizer spaces before using it. With `--sector auto`, a verified exchange can transfer the result between the X and Z sectors.

**Bounds and results.** The JSON field `distance_scope` identifies the distance requested. For `--sector auto` (the default) or `both`, its value is `"code"` and `exact_distance` refers to the smaller of the X and Z distances. This also applies when the solver can infer one sector from a verified exchange. With `--sector x` or `z`, the scope is `"x"` or `"z"` and the value refers to that sector alone. For example, the three-qubit bit-flip code returns 3 for X, 1 for Z, and 1 for the whole code.

With an inclusive `--cutoff W`, an `excluded` result establishes a lower bound of `W + 1` for the requested scope once all its required work is complete. For a sharded run, this requires every shard. A verified logical witness gives an upper bound at its physical weight. Use `--exact` to continue until the two bounds meet. In a JSON result, a non-null `exact_distance` reports a certified value. `timeout` and `checkpointed` indicate incomplete work.

**Parallel runs and resume.** Use `--threads N` for workers within a process and `--shard i/M` for shard `i` of `M`, numbered from zero. Set a wall-time budget with `--timeout SEC`. For a fixed cutoff, save completed work with `--checkpoint FILE` and continue with `--resume FILE`.

To save the remaining search frontier after a time slice, instead add `--frontier-ckpt-out slice1.bin --frontier-ckpt-secs N` to the fixed-cutoff command. If work remains when the snapshot is written, the process exits successfully with status `checkpointed`. To finish, run the same search with `--resume-frontier slice1.bin`. To take a second slice, also supply `--frontier-ckpt-out slice2.bin --frontier-ckpt-secs N`. Each slice uses a new invocation and a different output path from its resume input. Select one checkpoint format per run.

**Version and timings.** Run `qedist-cli --version` using the path to the executable you built. `wall_s` measures elapsed time. `cpu_user_s`, `cpu_sys_s`, and `cpu_utilization_pct` are reported when Linux process counters are available. On platforms without these counters, including macOS, those JSON fields are `null`.

The Rust benchmark reports give per-code cutoffs, timings and outcomes. [50-code paired comparison](../rust/benchmarks/qedist_50code_paired.md) · [Four-core survey](../rust/benchmarks/bench_100_lt2k_osg4c_results.md) · [Sixteen-core runs](../rust/benchmarks/bench_100_lt2k_heavy16_results.md)
