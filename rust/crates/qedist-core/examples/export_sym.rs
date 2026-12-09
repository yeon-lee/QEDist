//! Fast standalone symmetry-generator JSON exporter for Addendum 18m (`#1400/#1401`).
//!
//! Depends ONLY on `qedist-core` + `serde_json` (`< 3s` compile on a compute node).
//!
//! Usage:
//!   cargo run --release -p qedist-core --example export_sym -- <in.json> <out.json>
//!   cargo run --release -p qedist-core --example export_sym -- --out-dir <dir> <in1.json> [<in2.json> ...]
//!   cargo run --release -p qedist-core --example export_sym -- --check-only <in1.json> [<in2.json> ...]
//!
//! Prints one JSON summary line per processed code to stdout.

use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use qedist_core::automorphism::{
    adaptive_auto_config, discover_symmetries, verify_sector_exchange,
};
use qedist_core::code::{CSSCode, CODE_SCHEMA};
use qedist_core::symmetry::validate_generators;
use serde_json::{json, Map, Value};

fn compose(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = vec![0usize; a.len()];
    for i in 0..a.len() {
        out[i] = a[b[i]];
    }
    out
}

/// Exact group order via bounded BFS on permutations (capped at `cap` to avoid blowup).
fn bounded_group_order(n: usize, gens: &[Vec<usize>], period: usize, cap: usize) -> (usize, bool) {
    let mut all_gens: Vec<Vec<usize>> = gens.to_vec();
    if period > 1 && n % period == 0 {
        let mut cyc = vec![0usize; n];
        for j in 0..n {
            cyc[j] = (j / period) * period + (j + 1) % period;
        }
        all_gens.push(cyc);
    }
    let id: Vec<usize> = (0..n).collect();
    if all_gens.is_empty() {
        return (1, true);
    }
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    let mut q: VecDeque<Vec<usize>> = VecDeque::new();
    seen.insert(id.clone());
    q.push_back(id);
    while let Some(cur) = q.pop_front() {
        for g in &all_gens {
            let nxt = compose(g, &cur);
            if seen.insert(nxt.clone()) {
                if seen.len() >= cap {
                    return (seen.len(), false);
                }
                q.push_back(nxt);
            }
        }
    }
    (seen.len(), true)
}

fn process_one(in_path: &Path, out_path: Option<&Path>) -> Result<(), String> {
    let mut code = CSSCode::load_json_file(in_path)
        .map_err(|e| format!("{}: load failed: {e}", in_path.display()))?;

    let mut cfg = adaptive_auto_config(&code, true);
    cfg.clock_free = true;
    cfg.w26_sym_canon = true;
    // Generous deterministic budget so both symmetric discovery and |Aut|==1 checks are thorough.
    cfg.max_time_ms = cfg.max_time_ms.max(5_000);
    cfg.max_refine_nodes = cfg.max_refine_nodes.max(16_384);
    cfg.exchange_time_ms = cfg.exchange_time_ms.max(5_000);
    cfg.exchange_refine_nodes = cfg.exchange_refine_nodes.max(16_384);

    let disc = discover_symmetries(&code, cfg);
    validate_generators(&disc.generators, code.n, &code.bx, &code.bz)
        .map_err(|e| format!("{}: discovered generator failed validation: {e}", in_path.display()))?;
    if let Some(ref tau) = disc.sector_exchange {
        if !verify_sector_exchange(&code, tau) {
            return Err(format!(
                "{}: discovered sector_exchange failed verification",
                in_path.display()
            ));
        }
    }

    code.symmetry_generators = disc.generators;
    code.sector_exchange = disc.sector_exchange;

    let orbits = code
        .orbits(true)
        .map_err(|e| format!("{}: orbits failed: {e}", in_path.display()))?;
    let max_wx = code.hx.iter().map(|r| r.weight()).max().unwrap_or(0);
    let max_wz = code.hz.iter().map(|r| r.weight()).max().unwrap_or(0);
    let w = max_wx.max(max_wz);
    let (group_order, group_order_exact) =
        bounded_group_order(code.n, &code.symmetry_generators, code.cyclic_period, 4096);

    if let Some(dst) = out_path {
        if let Some(parent) = dst.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: mkdir failed: {e}", parent.display()))?;
            }
        }
        let hx_sparse: Vec<Vec<usize>> = code.hx.iter().map(|r| r.support()).collect();
        let hz_sparse: Vec<Vec<usize>> = code.hz.iter().map(|r| r.support()).collect();
        let mut doc = Map::new();
        doc.insert("schema".to_string(), Value::String(CODE_SCHEMA.to_string()));
        if let Some(ref name) = code.name {
            doc.insert("name".to_string(), Value::String(name.clone()));
        }
        doc.insert("n".to_string(), json!(code.n));
        doc.insert("hx".to_string(), json!(hx_sparse));
        doc.insert("hz".to_string(), json!(hz_sparse));
        doc.insert("cyclic_period".to_string(), json!(code.cyclic_period));
        if !code.symmetry_generators.is_empty() {
            doc.insert(
                "symmetry_generators".to_string(),
                json!(code.symmetry_generators),
            );
        }
        if let Some(ref tau) = code.sector_exchange {
            doc.insert("sector_exchange".to_string(), json!(tau));
        }
        if !code.known_witnesses_x.is_empty() || !code.known_witnesses_z.is_empty() {
            let wx: Vec<Vec<usize>> = code.known_witnesses_x.iter().map(|v| v.support()).collect();
            let wz: Vec<Vec<usize>> = code.known_witnesses_z.iter().map(|v| v.support()).collect();
            doc.insert("witnesses".to_string(), json!({ "X": wx, "Z": wz }));
        }
        let encoded = serde_json::to_string(&Value::Object(doc))
            .map_err(|e| format!("{}: serialize failed: {e}", dst.display()))?;
        fs::write(dst, encoded)
            .map_err(|e| format!("{}: write failed: {e}", dst.display()))?;
    }

    let slug = in_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let summary = json!({
        "slug": slug,
        "input": in_path.display().to_string(),
        "output": out_path.map(|p| p.display().to_string()),
        "n": code.n,
        "k": code.k,
        "w": w,
        "cyclic_period": code.cyclic_period,
        "num_generators": code.symmetry_generators.len(),
        "new_generators": disc.new_generators,
        "group_order": group_order,
        "group_order_exact": group_order_exact,
        "num_orbits": orbits.representatives.len(),
        "has_sector_exchange": code.sector_exchange.is_some(),
        "discovered_exchange": disc.discovered_exchange,
        "elapsed_s": disc.elapsed_s,
    });
    println!("{summary}");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage:\n  export_sym <in.json> <out.json>\n  export_sym --out-dir <dir> <in1.json> ...\n  export_sym --check-only <in1.json> ..."
        );
        return ExitCode::from(2);
    }

    let res: Result<(), String> = if args[0] == "--check-only" {
        if args.len() < 2 {
            Err("--check-only requires at least one input JSON".to_string())
        } else {
            args[1..]
                .iter()
                .try_for_each(|p| process_one(Path::new(p), None))
        }
    } else if args[0] == "--out-dir" {
        if args.len() < 3 {
            Err("--out-dir requires <dir> and at least one input JSON".to_string())
        } else {
            let out_dir = PathBuf::from(&args[1]);
            args[2..].iter().try_for_each(|p| {
                let in_p = Path::new(p);
                let fname = in_p
                    .file_name()
                    .ok_or_else(|| format!("missing filename for {p}"))?;
                let out_p = out_dir.join(fname);
                process_one(in_p, Some(&out_p))
            })
        }
    } else if args.len() == 2 {
        process_one(Path::new(&args[0]), Some(Path::new(&args[1])))
    } else {
        Err("invalid arguments; use `<in.json> <out.json>`, `--out-dir <dir> <in...>`, or `--check-only <in...>`".to_string())
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
