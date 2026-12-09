//! CSS quantum error-correcting code representation and exact verification.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

use crate::algebra::{BitVec, F2Basis, KernelParity};
use crate::automorphism::{try_certify_declared_exchange, SectorExchangeCert};
use crate::lp::{expand_cyclic_lp_value, LpLayout};
use crate::symmetry::{
    validate_cyclic_period, validate_generators, validate_permutation, SymmetryOrbits,
};

pub const CODE_SCHEMA: &str = "cssdist.code.v1";
pub const LP_SCHEMA: &str = "cssdist.lp.v1";

/// CSS Pauli logical sector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Sector {
    #[serde(rename = "Z")]
    Z,
    #[serde(rename = "X")]
    X,
}

impl Sector {
    pub fn as_str(&self) -> &'static str {
        match self {
            Sector::Z => "Z",
            Sector::X => "X",
        }
    }

    pub fn as_lower(&self) -> &'static str {
        match self {
            Sector::Z => "z",
            Sector::X => "x",
        }
    }

    pub fn from_str_loose(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "z" => Ok(Sector::Z),
            "x" => Ok(Sector::X),
            _ => Err(format!("unknown sector '{s}', expected 'z' or 'x'")),
        }
    }
}

/// Validated physical CSS code (`H_X H_Z^T = 0 mod 2`).
#[derive(Clone, Debug)]
pub struct CSSCode {
    pub name: Option<String>,
    pub n: usize,
    pub k: usize,
    pub hx: Vec<BitVec>,
    pub hz: Vec<BitVec>,
    pub bx: F2Basis,
    pub bz: F2Basis,
    pub cyclic_period: usize,
    pub symmetry_generators: Vec<Vec<usize>>,
    pub sector_exchange: Option<Vec<usize>>,
    pub sector_exchange_cert: Option<SectorExchangeCert>,
    pub known_witnesses_x: Vec<BitVec>,
    pub known_witnesses_z: Vec<BitVec>,
    pub lp_layout: Option<LpLayout>,
}

#[derive(Deserialize)]
struct CodeJsonDoc {
    #[allow(dead_code)]
    schema: Option<String>,
    name: Option<String>,
    n: usize,
    hx: Vec<Vec<usize>>,
    hz: Vec<Vec<usize>>,
    #[serde(default = "default_period")]
    cyclic_period: usize,
    #[serde(default)]
    symmetry_generators: Vec<Vec<usize>>,
    #[serde(default)]
    sector_exchange: Option<Vec<usize>>,
    #[serde(default)]
    lp_layout: Option<LpLayoutJson>,
    #[serde(default)]
    construction: Option<Value>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WitnessMap {
    #[serde(rename = "X", default)]
    pub(crate) x: Vec<Vec<usize>>,
    #[serde(rename = "Z", default)]
    pub(crate) z: Vec<Vec<usize>>,
}

impl WitnessMap {
    pub(crate) fn from_document(document: &Value) -> Result<Self, String> {
        match document.get("witnesses") {
            None => Ok(Self::default()),
            Some(value) if value.is_object() => {
                Self::deserialize(value).map_err(|err| format!("invalid witnesses: {err}"))
            }
            Some(_) => Err("witnesses must be an object with X or Z sector keys".into()),
        }
    }
}

#[derive(Deserialize)]
struct LpLayoutJson {
    #[serde(rename = "A_shape")]
    a_shape: [usize; 2],
    #[serde(rename = "C_shape")]
    c_shape: [usize; 2],
    block_size: usize,
}

fn default_period() -> usize {
    1
}

impl CSSCode {
    /// Construct and fully validate a CSS code from sparse supports.
    #[allow(clippy::too_many_arguments)]
    pub fn from_sparse(
        name: Option<String>,
        n: usize,
        hx_sparse: &[Vec<usize>],
        hz_sparse: &[Vec<usize>],
        cyclic_period: usize,
        symmetry_generators: Vec<Vec<usize>>,
        sector_exchange: Option<Vec<usize>>,
        witnesses_x: &[Vec<usize>],
        witnesses_z: &[Vec<usize>],
        lp_layout: Option<LpLayout>,
    ) -> Result<Self, String> {
        if n == 0 {
            return Err("n must be a positive integer".into());
        }
        let mut hx = Vec::with_capacity(hx_sparse.len());
        for (i, row) in hx_sparse.iter().enumerate() {
            hx.push(BitVec::from_support(n, row).map_err(|e| format!("hx[{i}]: {e}"))?);
        }
        let mut hz = Vec::with_capacity(hz_sparse.len());
        for (i, row) in hz_sparse.iter().enumerate() {
            hz.push(BitVec::from_support(n, row).map_err(|e| format!("hz[{i}]: {e}"))?);
        }
        // Verify CSS commutation H_X H_Z^T = 0 (mod 2) via exact O(|E_X| * cw_Z) sparse column
        // incidence (preserves duplicate-coordinate rejection above and exact smallest failing `(i, j)`
        // error while replacing O(mx * mz * n / 64): `34s -> ~0.2s` on `code22_ok28800`!).
        let mut hz_inc: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (j, row) in hz_sparse.iter().enumerate() {
            for &q in row {
                hz_inc[q].push(j);
            }
        }
        let mut par = vec![0u8; hz.len()];
        let mut touched: Vec<usize> = Vec::new();
        for (i, row) in hx_sparse.iter().enumerate() {
            for &q in row {
                for &j in &hz_inc[q] {
                    if par[j] == 0 {
                        touched.push(j);
                    }
                    par[j] ^= 1;
                }
            }
            let mut bad_j: Option<usize> = None;
            for &j in &touched {
                if par[j] != 0 {
                    par[j] = 0;
                    bad_j = Some(bad_j.map_or(j, |b| b.min(j)));
                }
            }
            touched.clear();
            if let Some(j) = bad_j {
                return Err(format!(
                    "CSS commutation failed: hx[{i}] and hz[{j}] anticommute"
                ));
            }
        }
        let bx = F2Basis::from_rows(n, &hx);
        let bz = F2Basis::from_rows(n, &hz);
        let k = n
            .checked_sub(bx.rank() + bz.rank())
            .ok_or("rank(H_X) + rank(H_Z) exceeds n")?;

        validate_cyclic_period(n, cyclic_period, &bx, &bz)?;
        validate_generators(&symmetry_generators, n, &bx, &bz)?;

        if let Some(ref lp) = lp_layout {
            if lp.physical_length() != Some(n) {
                return Err("LP layout dimensions disagree with physical n".into());
            }
        }

        let mut code = Self {
            name,
            n,
            k,
            hx,
            hz,
            bx,
            bz,
            cyclic_period,
            symmetry_generators,
            sector_exchange: None,
            sector_exchange_cert: None,
            known_witnesses_x: Vec::new(),
            known_witnesses_z: Vec::new(),
            lp_layout,
        };

        if let Some(ex) = sector_exchange {
            validate_permutation(&ex, n, "sector_exchange")?;
            let cert = try_certify_declared_exchange(&code, &ex).ok_or_else(|| {
                "declared sector_exchange does not exchange X and Z check row spaces".to_string()
            })?;
            code.sector_exchange = Some(ex);
            code.sector_exchange_cert = Some(cert);
        }

        for (i, w) in witnesses_x.iter().enumerate() {
            let bv = BitVec::from_support(n, w).map_err(|e| format!("witness X[{i}]: {e}"))?;
            if !code.is_logical(&bv, Sector::X) {
                return Err(format!("invalid X logical witness[{i}]"));
            }
            code.known_witnesses_x.push(bv);
        }
        for (i, w) in witnesses_z.iter().enumerate() {
            let bv = BitVec::from_support(n, w).map_err(|e| format!("witness Z[{i}]: {e}"))?;
            if !code.is_logical(&bv, Sector::Z) {
                return Err(format!("invalid Z logical witness[{i}]"));
            }
            code.known_witnesses_z.push(bv);
        }

        Ok(code)
    }

    /// Load either `cssdist.code.v1` or `cssdist.lp.v1` JSON from a file path.
    pub fn load_json_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let mut code = Self::from_json_str(&text)?;
        if code.name.is_none() {
            code.name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string());
        }
        Ok(code)
    }

    /// Parse either `cssdist.code.v1` or `cssdist.lp.v1` JSON string.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let val: Value =
            serde_json::from_str(text).map_err(|e| format!("invalid JSON input: {e}"))?;
        let schema = val
            .get("schema")
            .and_then(|s| s.as_str())
            .ok_or("missing 'schema' string in JSON input")?;
        if schema == LP_SCHEMA {
            return expand_cyclic_lp_value(&val);
        }
        if schema != CODE_SCHEMA {
            return Err(format!(
                "unsupported schema '{schema}', expected '{CODE_SCHEMA}' or '{LP_SCHEMA}'"
            ));
        }
        let witnesses = WitnessMap::from_document(&val)?;
        let doc: CodeJsonDoc =
            serde_json::from_value(val).map_err(|e| format!("malformed {CODE_SCHEMA}: {e}"))?;

        let mut lp_layout: Option<LpLayout> = None;
        if let Some(ref c) = doc.construction {
            if c.get("family").and_then(|v| v.as_str()) == Some("cyclic_lp") {
                lp_layout = Some(LpLayout::from_construction(c, doc.cyclic_period)?);
            }
        }
        if let Some(ref l) = doc.lp_layout {
            let declared = LpLayout {
                ra: l.a_shape[0],
                sa: l.a_shape[1],
                rc: l.c_shape[0],
                sc: l.c_shape[1],
                block_size: l.block_size,
            };
            if declared.ra == 0
                || declared.sa == 0
                || declared.rc == 0
                || declared.sc == 0
                || declared.block_size == 0
            {
                return Err("lp_layout dimensions must be positive".into());
            }
            if let Some(ref prev) = lp_layout {
                if prev != &declared {
                    return Err("lp_layout disagrees with cyclic_lp construction".into());
                }
            }
            lp_layout = Some(declared);
        }

        Self::from_sparse(
            doc.name,
            doc.n,
            &doc.hx,
            &doc.hz,
            doc.cyclic_period,
            doc.symmetry_generators,
            doc.sector_exchange,
            &witnesses.x,
            &witnesses.z,
            lp_layout,
        )
    }

    /// Return `(checks, stabilizers, stabilizer_basis)` for the requested sector.
    /// - `Sector::Z` => `(H_X, H_Z, B_Z)`
    /// - `Sector::X` => `(H_Z, H_X, B_X)`
    #[inline]
    pub fn sector_matrices(&self, sector: Sector) -> (&[BitVec], &[BitVec], &F2Basis) {
        match sector {
            Sector::Z => (&self.hx, &self.hz, &self.bz),
            Sector::X => (&self.hz, &self.hx, &self.bx),
        }
    }

    /// Exact verification that `word` is a nontrivial logical operator in `sector`:
    /// 1. `word != 0`
    /// 2. `checks * word = 0 (mod 2)`
    /// 3. `word not in rowspace(stabilizers)`
    pub fn is_logical(&self, word: &BitVec, sector: Sector) -> bool {
        if word.len() != self.n || word.is_zero() {
            return false;
        }
        let (checks, _, stab_basis) = self.sector_matrices(sector);
        checks.iter().all(|row| !row.dot_parity(word)) && stab_basis.is_nontrivial(word)
    }

    /// Convenience verification directly from a support index slice.
    pub fn verify_witness_support(&self, support: &[usize], sector: Sector) -> bool {
        match BitVec::from_support(self.n, support) {
            Ok(word) => self.is_logical(&word, sector),
            Err(_) => false,
        }
    }

    /// Exact verification of a physical logical witness support within declared weight cutoff `W`.
    pub fn verify_witness_support_within_cutoff(
        &self,
        support: &[usize],
        sector: Sector,
        cutoff: usize,
    ) -> bool {
        !support.is_empty()
            && support.len() <= cutoff
            && self.verify_witness_support(support, sector)
    }

    /// Compute the even-kernel parity certificate for `sector`.
    pub fn kernel_parity(&self, sector: Sector) -> KernelParity {
        let (checks, _, _) = self.sector_matrices(sector);
        KernelParity::compute(self.n, checks)
    }

    /// Compute verified orbit representatives under declared symmetries.
    pub fn orbits(&self, use_symmetry: bool) -> Result<SymmetryOrbits, String> {
        if use_symmetry {
            SymmetryOrbits::compute(self.n, &self.symmetry_generators, self.cyclic_period)
        } else {
            SymmetryOrbits::compute(self.n, &[], 1)
        }
    }

    /// Compute an upper-bound logical witness for `sector` (using known witnesses,
    /// kernel basis vectors, and sector exchange if available).
    pub fn upper_witness(&self, sector: Sector) -> Option<BitVec> {
        if self.k == 0 {
            return None;
        }
        let best_in = |s: Sector| -> Option<BitVec> {
            let (checks, _, stab_basis) = self.sector_matrices(s);
            let check_basis = match s {
                Sector::Z => &self.bx,
                Sector::X => &self.bz,
            };
            let mut candidates: Vec<BitVec> = match s {
                Sector::X => self.known_witnesses_x.clone(),
                Sector::Z => self.known_witnesses_z.clone(),
            };
            for v in check_basis.kernel_basis() {
                if stab_basis.is_nontrivial(&v) {
                    debug_assert!(checks.iter().all(|r| !r.dot_parity(&v)));
                    candidates.push(v);
                }
            }
            candidates.into_iter().min_by_key(|v| v.weight())
        };
        let mut best = best_in(sector)?;
        if let Some(ref ex) = self.sector_exchange {
            let other = match sector {
                Sector::Z => Sector::X,
                Sector::X => Sector::Z,
            };
            if let Some(other_w) = best_in(other) {
                let mapped = other_w.permute(ex);
                if self.is_logical(&mapped, sector) && mapped.weight() < best.weight() {
                    best = mapped;
                }
            }
        }
        Some(best)
    }
}
