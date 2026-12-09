//! Matrix Market (`.mtx`) and QEDist native `.mat` parsers.

use std::collections::BTreeSet;
use std::path::Path;

use crate::algebra::BitVec;
use crate::code::CSSCode;

/// Parse plain-text sparse Matrix Market coordinate integer/pattern general file over GF(2).
/// Duplicate coordinates sum modulo 2, matching `QEDist/cssdist/formats.py`.
pub fn parse_matrix_market(text: &str) -> Result<(usize, Vec<Vec<usize>>), String> {
    let mut lines = text.lines();
    let header_line = lines.next().ok_or("empty .mtx input")?;
    let header: Vec<String> = header_line
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if header.len() != 5
        || header[0] != "%%matrixmarket"
        || header[1] != "matrix"
        || header[2] != "coordinate"
        || (header[3] != "integer" && header[3] != "pattern")
        || header[4] != "general"
    {
        return Err("require .mtx coordinate integer/pattern general format".into());
    }
    let is_integer = header[3] == "integer";

    let mut records: Vec<(usize, Vec<&str>)> = Vec::new();
    for (idx, line) in lines.enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }
        records.push((idx + 2, trimmed.split_whitespace().collect()));
    }
    if records.is_empty() || records[0].1.len() != 3 {
        return Err("missing .mtx matrix dimensions".into());
    }
    let m: usize = records[0].1[0]
        .parse()
        .map_err(|_| "invalid .mtx row count")?;
    let n: usize = records[0].1[1]
        .parse()
        .map_err(|_| "invalid .mtx column count")?;
    let count: usize = records[0].1[2]
        .parse()
        .map_err(|_| "invalid .mtx entry count")?;
    if n == 0 {
        return Err("require positive column count in .mtx".into());
    }
    if records.len() - 1 != count {
        return Err(format!(
            ".mtx entry count ({}) differs from declared count ({count})",
            records.len() - 1
        ));
    }

    let mut rows: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); m];
    let expected_fields = if is_integer { 3 } else { 2 };
    for (line_no, fields) in &records[1..] {
        if fields.len() != expected_fields {
            return Err(format!("wrong number of fields on .mtx line {line_no}"));
        }
        let i: usize = fields[0]
            .parse()
            .map_err(|_| format!("non-integer row on .mtx line {line_no}"))?;
        let j: usize = fields[1]
            .parse()
            .map_err(|_| format!("non-integer col on .mtx line {line_no}"))?;
        let val: usize = if is_integer {
            fields[2]
                .parse()
                .map_err(|_| format!("non-integer value on .mtx line {line_no}"))?
        } else {
            1
        };
        if i == 0 || i > m || j == 0 || j > n || (val != 0 && val != 1) {
            return Err(format!("invalid binary coordinate on .mtx line {line_no}"));
        }
        if val == 1 {
            let row = &mut rows[i - 1];
            if !row.remove(&(j - 1)) {
                row.insert(j - 1);
            }
        }
    }

    Ok((n, rows.into_iter().map(|s| s.into_iter().collect()).collect()))
}

/// Load a CSSCode from a pair of Matrix Market `.mtx` files.
pub fn load_css_from_mtx(
    hx_path: &Path,
    hz_path: &Path,
    period: usize,
    name: Option<String>,
) -> Result<CSSCode, String> {
    let hx_text = std::fs::read_to_string(hx_path)
        .map_err(|e| format!("failed to read {}: {e}", hx_path.display()))?;
    let hz_text = std::fs::read_to_string(hz_path)
        .map_err(|e| format!("failed to read {}: {e}", hz_path.display()))?;
    let (nx, hx) = parse_matrix_market(&hx_text)?;
    let (nz, hz) = parse_matrix_market(&hz_text)?;
    if nx != nz {
        return Err(format!(
            "H_X column count ({nx}) differs from H_Z column count ({nz})"
        ));
    }
    CSSCode::from_sparse(name, nx, &hx, &hz, period, Vec::new(), None, &[], &[], None)
}

/// Parse QEDist native `.mat` single-sector file (`n m g\nlen idx...\n`).
pub fn parse_native_mat(text: &str) -> Result<(usize, Vec<BitVec>, Vec<BitVec>), String> {
    let mut tokens = text.split_whitespace();
    let n: usize = tokens
        .next()
        .ok_or("empty .mat input")?
        .parse()
        .map_err(|_| "invalid n in .mat")?;
    let m: usize = tokens
        .next()
        .ok_or("missing m in .mat")?
        .parse()
        .map_err(|_| "invalid m in .mat")?;
    let g: usize = tokens
        .next()
        .ok_or("missing g in .mat")?
        .parse()
        .map_err(|_| "invalid g in .mat")?;
    if n == 0 {
        return Err("n must be positive".into());
    }
    let mut read_row = || -> Result<BitVec, String> {
        let len: usize = tokens
            .next()
            .ok_or("unexpected EOF in .mat")?
            .parse()
            .map_err(|_| "invalid row length in .mat")?;
        let mut sup = Vec::with_capacity(len);
        for _ in 0..len {
            let idx: usize = tokens
                .next()
                .ok_or("truncated row in .mat")?
                .parse()
                .map_err(|_| "invalid coordinate in .mat")?;
            sup.push(idx);
        }
        BitVec::from_support(n, &sup)
    };
    let mut checks = Vec::with_capacity(m);
    for _ in 0..m {
        checks.push(read_row()?);
    }
    let mut stabs = Vec::with_capacity(g);
    for _ in 0..g {
        stabs.push(read_row()?);
    }
    if tokens.next().is_some() {
        return Err("trailing data in .mat".into());
    }
    Ok((n, checks, stabs))
}
