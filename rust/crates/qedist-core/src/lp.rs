//! Cyclic lifted product (`cssdist.lp.v1`) constructor and LP tensor-block
//! decomposition mirroring `QEDist/cssdist/constructors.py` and `lp_blocks.py`.

use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

use crate::algebra::{same_span, BitVec, F2Basis};
use crate::code::{CSSCode, Sector, WitnessMap};
use crate::symmetry::{validate_generators_raw, SymmetryOrbits};

/// Physical block dimensions of a lifted-product code: `n = (ra*rc + sa*sc) * block_size`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LpLayout {
    pub ra: usize,
    pub sa: usize,
    pub rc: usize,
    pub sc: usize,
    pub block_size: usize,
}

impl LpLayout {
    pub fn from_construction(c: &Value, code_period: usize) -> Result<Self, String> {
        let a = c.get("A").ok_or("missing A in cyclic_lp construction")?;
        let c_mat = c.get("C").unwrap_or(a);
        let (ra, sa) = matrix_shape(a)?;
        let (rc, sc) = matrix_shape(c_mat)?;
        let field = c
            .get("field")
            .and_then(|v| v.as_u64())
            .ok_or("missing integer field in cyclic_lp construction")?;
        let period = c
            .get("period")
            .and_then(|v| v.as_u64())
            .and_then(|p| usize::try_from(p).ok())
            .ok_or("invalid integer period in cyclic_lp construction")?;
        if (field != 2 && field != 4) || period != code_period {
            return Err("LP field or period disagrees with physical layout".into());
        }
        let block_size = period
            .checked_mul(if field == 2 { 1 } else { 2 })
            .ok_or("LP period exceeds the supported coordinate range")?;
        Ok(Self {
            ra,
            sa,
            rc,
            sc,
            block_size,
        })
    }

    pub(crate) fn physical_length(&self) -> Option<usize> {
        let blocks = self.sa.checked_mul(self.sc)?
            .checked_add(self.ra.checked_mul(self.rc)?)?;
        blocks.checked_mul(self.block_size)
    }

    #[inline]
    pub fn first_sites(&self) -> usize {
        self.sa * self.sc * self.block_size
    }
}

fn matrix_shape(val: &Value) -> Result<(usize, usize), String> {
    let rows = val
        .as_array()
        .ok_or("LP constituent must be a 2D array")?;
    if rows.is_empty() {
        return Err("LP constituent cannot be empty".into());
    }
    let width = rows[0]
        .as_array()
        .ok_or("LP constituent row must be an array")?
        .len();
    if width == 0 {
        return Err("LP constituent width must be positive".into());
    }
    for row in rows {
        let r = row.as_array().ok_or("LP constituent row must be an array")?;
        if r.len() != width {
            return Err("ragged LP constituent matrix".into());
        }
    }
    Ok((rows.len(), width))
}

const RHO: [[[u8; 2]; 2]; 4] = [
    [[0, 0], [0, 0]],
    [[1, 0], [0, 1]],
    [[0, 1], [1, 1]],
    [[1, 1], [1, 0]],
];

type Poly = BTreeMap<usize, usize>;

fn parse_poly_matrix(val: &Value, field: usize, period: usize) -> Result<Vec<Vec<Poly>>, String> {
    let (_, width) = matrix_shape(val)?;
    let rows = val.as_array().unwrap();
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let mut converted = Vec::with_capacity(width);
        for entry in row.as_array().unwrap() {
            let mut poly: Poly = BTreeMap::new();
            if let Some(c) = entry.as_i64() {
                if c < 0 || (c as usize) >= field {
                    return Err("polynomial coefficient outside field".into());
                }
                if c != 0 {
                    poly.insert(0, c as usize);
                }
            } else if let Some(terms) = entry.as_array() {
                for term in terms {
                    let pair = term
                        .as_array()
                        .ok_or("polynomial term must be [exponent, coefficient]")?;
                    if pair.len() != 2 {
                        return Err("polynomial term must have length 2".into());
                    }
                    let exp = pair[0]
                        .as_i64()
                        .ok_or("polynomial exponent must be integer")?;
                    let coeff = pair[1]
                        .as_i64()
                        .ok_or("polynomial coefficient must be integer")?;
                    if coeff < 0 || (coeff as usize) >= field {
                        return Err("polynomial coefficient outside field".into());
                    }
                    let e = i128::from(exp).rem_euclid(period as i128) as usize;
                    let v = poly.get(&e).copied().unwrap_or(0) ^ (coeff as usize);
                    if v == 0 {
                        poly.remove(&e);
                    } else {
                        poly.insert(e, v);
                    }
                }
            } else {
                return Err("polynomial entry must be int or list of [exp, coeff]".into());
            }
            converted.push(poly);
        }
        out.push(converted);
    }
    Ok(out)
}

/// Expand a `cssdist.lp.v1` JSON document into a validated physical `CSSCode`.
pub fn expand_cyclic_lp_value(val: &Value) -> Result<CSSCode, String> {
    let a_val = val.get("A").ok_or("missing A in cssdist.lp.v1")?;
    let c_val = val.get("C").unwrap_or(a_val);
    let period = val
        .get("period")
        .map_or(Some(1), Value::as_u64)
        .and_then(|p| usize::try_from(p).ok())
        .filter(|&p| p > 0)
        .ok_or("period must be a positive integer")?;
    let field = match val.get("field").map_or(Some(2), Value::as_u64) {
        Some(2) => 2,
        Some(4) => 4,
        _ => return Err("field must be the integer 2 or 4".into()),
    };
    let check_basis = val
        .get("check_basis")
        .map_or(Some("raw"), Value::as_str)
        .ok_or("check_basis must be a string")?;
    if check_basis != "raw" && check_basis != "balanced" && check_basis != "redundant" {
        return Err("check_basis must be raw, balanced, or redundant".into());
    }
    if field == 2 && check_basis != "raw" {
        return Err("trace-basis balancing applies only to field 4".into());
    }

    let witnesses = WitnessMap::from_document(val)?;
    let a = parse_poly_matrix(a_val, field, period)?;
    let c = parse_poly_matrix(c_val, field, period)?;
    let (ra, sa) = (a.len(), a[0].len());
    let (rc, sc) = (c.len(), c[0].len());
    let components = if field == 2 { 1 } else { 2 };
    let lp_layout = LpLayout {
        ra,
        sa,
        rc,
        sc,
        block_size: period
            .checked_mul(components)
            .ok_or("LP period exceeds the supported coordinate range")?,
    };
    let n = lp_layout
        .physical_length()
        .ok_or("LP period and dimensions exceed the supported coordinate range")?;

    let bar = |poly: &Poly| -> Poly {
        let mut out = BTreeMap::new();
        for (&e, &coeff) in poly {
            let neg = (period - (e % period)) % period;
            out.insert(neg, coeff);
        }
        out
    };

    let expand = |entries: &[(usize, Poly)]| -> Vec<BitVec> {
        let mut rows = Vec::with_capacity(components * period);
        for alpha in 0..components {
            for t in 0..period {
                let mut word = BitVec::zeros(n);
                for (block, poly) in entries {
                    for (&exp, &coeff) in poly {
                        for beta in 0..components {
                            let bit_val = if field == 2 {
                                coeff as u8
                            } else {
                                RHO[coeff][alpha][beta]
                            };
                            if bit_val != 0 {
                                let shift = (t + period - (exp % period)) % period;
                                let site = (components * block + beta) * period + shift;
                                word.toggle(site);
                            }
                        }
                    }
                }
                rows.push(word);
            }
        }
        if field == 4 && check_basis == "redundant" {
            let mut extra = Vec::with_capacity(period);
            for t in 0..period {
                let mut sum = rows[t].clone();
                sum.xor_assign(&rows[period + t]);
                extra.push(sum);
            }
            rows.extend(extra);
        } else if field == 4 && check_basis == "balanced" {
            let mut chosen = Vec::with_capacity(2 * period);
            for t in 0..period {
                let u = rows[t].clone();
                let v = rows[period + t].clone();
                let mut uv = u.clone();
                uv.xor_assign(&v);
                let mut triple = [u, v, uv];
                triple.sort_by_key(|w| w.weight());
                chosen.push(triple[0].clone());
                chosen.push(triple[1].clone());
            }
            return chosen;
        }
        rows
    };

    let mut hx = Vec::new();
    for i in 0..ra {
        for b in 0..sc {
            let mut entries = Vec::with_capacity(sa + rc);
            for x in 0..sa {
                entries.push((x * sc + b, a[i][x].clone()));
            }
            for j in 0..rc {
                entries.push((sa * sc + i * rc + j, bar(&c[j][b])));
            }
            hx.extend(expand(&entries));
        }
    }

    let mut hz = Vec::new();
    for x in 0..sa {
        for j in 0..rc {
            let mut entries = Vec::with_capacity(sc + ra);
            for b in 0..sc {
                entries.push((x * sc + b, c[j][b].clone()));
            }
            for i in 0..ra {
                entries.push((sa * sc + i * rc + j, bar(&a[i][x])));
            }
            hz.extend(expand(&entries));
        }
    }

    let sector_exchange = if a == c {
        let mut perm = Vec::with_capacity(n);
        for q in 0..n {
            let physical_block = q / period;
            let t = q % period;
            let block = physical_block / components;
            let beta = physical_block % components;
            let target = if block < sa * sc {
                let x = block / sc;
                let b = block % sc;
                b * sa + x
            } else {
                let rem = block - sa * sc;
                let i = rem / rc;
                let j = rem % rc;
                sa * sc + j * ra + i
            };
            perm.push((components * target + beta) * period + t);
        }
        Some(perm)
    } else {
        None
    };

    let name = val.get("name").and_then(|v| v.as_str()).map(String::from);
    let symmetry_generators: Vec<Vec<usize>> = val
        .get("symmetry_generators")
        .map(|v| serde_json::from_value(v.clone()))
        .transpose()
        .map_err(|e| format!("invalid symmetry_generators: {e}"))?
        .unwrap_or_default();

    let hx_sp: Vec<Vec<usize>> = hx.iter().map(|v| v.support()).collect();
    let hz_sp: Vec<Vec<usize>> = hz.iter().map(|v| v.support()).collect();
    CSSCode::from_sparse(
        name,
        n,
        &hx_sp,
        &hz_sp,
        period,
        symmetry_generators,
        sector_exchange,
        &witnesses.x,
        &witnesses.z,
        Some(lp_layout),
    )
}

/// A concrete single-sector (or LP subproblem) search instance.
#[derive(Clone, Debug)]
pub struct SectorProblem {
    pub label: String,
    pub sector: Sector,
    pub n: usize,
    pub checks: Vec<BitVec>,
    pub stabilizers: Vec<BitVec>,
    pub anchor_site: usize,
    pub stripes: Vec<Vec<usize>>,
    pub fiber: usize,
    pub period: usize,
    pub generators: Vec<Vec<usize>>,
}

impl SectorProblem {
    /// Whole-code CSS search problem for a single sector.
    pub fn whole(code: &CSSCode, sector: Sector, use_symmetry: bool) -> Self {
        let (checks, stabilizers, _) = code.sector_matrices(sector);
        let period = if use_symmetry { code.cyclic_period } else { 1 };
        let generators = if use_symmetry {
            code.symmetry_generators.clone()
        } else {
            Vec::new()
        };
        Self {
            label: sector.as_str().to_string(),
            sector,
            n: code.n,
            checks: checks.to_vec(),
            stabilizers: stabilizers.to_vec(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period,
            generators,
        }
    }

    /// Root orbit representatives at or above `anchor_site`.
    pub fn root_representatives(&self) -> Result<Vec<usize>, String> {
        let orbits = SymmetryOrbits::compute(self.n, &self.generators, self.period)?;
        Ok(orbits.representatives_from(self.anchor_site))
    }

    /// Lift a witness found in this subproblem back to a verified physical witness on `code`.
    pub fn lift_witness(&self, code: &CSSCode, word: &BitVec) -> Result<BitVec, String> {
        if !self.stripes.is_empty() {
            for blocks in &self.stripes {
                let physical = embed_blocks(word, blocks, self.fiber, code.n);
                if code.is_logical(&physical, self.sector) {
                    return Ok(physical);
                }
            }
            return Err("constituent LP stripe witness has no nontrivial physical placement".into());
        }
        let has_anchor_bit = word.support().iter().any(|&s| s >= self.anchor_site);
        if !has_anchor_bit || !code.is_logical(word, self.sector) {
            return Err("engine witness is not a valid physical logical in this root set".into());
        }
        Ok(word.clone())
    }
}

fn restrict_blocks(word: &BitVec, blocks: &[usize], fiber: usize) -> BitVec {
    let mut out = BitVec::zeros(blocks.len() * fiber);
    for (i, &b) in blocks.iter().enumerate() {
        let src_base = b * fiber;
        let dst_base = i * fiber;
        for off in 0..fiber {
            if word.get(src_base + off) {
                out.set(dst_base + off);
            }
        }
    }
    out
}

fn embed_blocks(word: &BitVec, blocks: &[usize], fiber: usize, physical_n: usize) -> BitVec {
    let mut out = BitVec::zeros(physical_n);
    for (i, &b) in blocks.iter().enumerate() {
        let src_base = i * fiber;
        let dst_base = b * fiber;
        for off in 0..fiber {
            if word.get(src_base + off) {
                out.set(dst_base + off);
            }
        }
    }
    out
}

/// Representatives of linear combinations whose first component is zero.
fn zero_images(pairs: Vec<(BitVec, BitVec)>, rep_n: usize) -> Vec<BitVec> {
    let mut pivots: Vec<(usize, BitVec, BitVec)> = Vec::new();
    let mut kernel = Vec::new();
    for (mut image, mut rep) in pairs {
        for &(p, ref p_img, ref p_rep) in &pivots {
            if image.get(p) {
                image.xor_assign(p_img);
                rep.xor_assign(p_rep);
            }
        }
        if let Some(p) = image.first_one() {
            pivots.push((p, image, rep));
        } else if !rep.is_zero() {
            kernel.push(rep);
        }
    }
    F2Basis::from_rows(rep_n, &kernel).rows().to_vec()
}

fn common_stabilizers(
    n: usize,
    stabilizers: &[BitVec],
    stripes: &[Vec<usize>],
    fiber: usize,
) -> Vec<BitVec> {
    let independent = F2Basis::from_rows(n, stabilizers);
    let local_n = stripes[0].len() * fiber;
    let mut common: Option<Vec<BitVec>> = None;
    for blocks in stripes {
        let mut inside = vec![false; n];
        for &b in blocks {
            for off in 0..fiber {
                inside[b * fiber + off] = true;
            }
        }
        let pairs: Vec<(BitVec, BitVec)> = independent
            .rows()
            .iter()
            .map(|row| {
                let mut outside = row.clone();
                for (site, &is_in) in inside.iter().enumerate() {
                    if is_in {
                        outside.clear(site);
                    }
                }
                (outside, row.clone())
            })
            .collect();
        let supported = zero_images(pairs, n);
        let local: Vec<BitVec> = supported
            .iter()
            .map(|r| restrict_blocks(r, blocks, fiber))
            .collect();
        match common {
            None => common = Some(local),
            Some(prev) => {
                if local.is_empty() {
                    return Vec::new();
                }
                let mut pairs = Vec::with_capacity(local.len() + prev.len());
                for w in local {
                    pairs.push((w, BitVec::zeros(local_n)));
                }
                for w in prev {
                    pairs.push((w.clone(), w));
                }
                common = Some(zero_images(pairs, local_n));
            }
        }
        if common.as_ref().map_or(true, |c| c.is_empty()) {
            return Vec::new();
        }
    }
    common.unwrap_or_default()
}

/// Extract induced stripe-local generators ONLY from those global generators that map every
/// stripe onto a whole stripe with an identical local coordinate permutation (`A2-LP-Split`).
fn stripe_compatible_generators(
    generators: &[Vec<usize>],
    stripes: &[Vec<usize>],
    fiber: usize,
) -> Vec<Vec<usize>> {
    if generators.is_empty() {
        return Vec::new();
    }
    let sites: Vec<Vec<usize>> = stripes
        .iter()
        .map(|blocks| {
            blocks
                .iter()
                .flat_map(|&b| (0..fiber).map(move |off| b * fiber + off))
                .collect()
        })
        .collect();
    let mut coords: HashMap<usize, (usize, usize)> = HashMap::new();
    for (s_idx, row) in sites.iter().enumerate() {
        for (local, &site) in row.iter().enumerate() {
            coords.insert(site, (s_idx, local));
        }
    }
    let mut induced = Vec::new();
    for gen in generators {
        let mut common: Option<Vec<usize>> = None;
        let mut ok = true;
        for row in &sites {
            let mut target_stripe: Option<usize> = None;
            let mut local = Vec::with_capacity(row.len());
            for &site in row {
                let Some(&(st, loc)) = coords.get(&gen[site]) else {
                    ok = false;
                    break;
                };
                if let Some(ts) = target_stripe {
                    if ts != st {
                        ok = false;
                        break;
                    }
                } else {
                    target_stripe = Some(st);
                }
                local.push(loc);
            }
            if !ok {
                break;
            }
            if let Some(ref prev) = common {
                if prev != &local {
                    ok = false;
                    break;
                }
            } else {
                common = Some(local);
            }
        }
        if ok {
            if let Some(loc_gen) = common {
                induced.push(loc_gen);
            }
        }
    }
    induced
}

/// Decompose a sector into LP anchor + stripe subproblems, mirroring `lp_blocks.py::search_problems`.
pub fn lp_sector_problems(
    code: &CSSCode,
    sector: Sector,
    use_symmetry: bool,
) -> Result<Vec<SectorProblem>, String> {
    let lp = code
        .lp_layout
        .as_ref()
        .ok_or("lp profile requires a cyclic_lp input or lp_layout")?;
    let period = if use_symmetry { code.cyclic_period } else { 1 };
    if lp.block_size % period != 0 {
        return Err(
            "LP block_size must be divisible by the active cyclic period; use --symmetry none or --profile css"
                .into(),
        );
    }
    let first_sites = lp.first_sites();
    let generators = if use_symmetry {
        code.symmetry_generators.clone()
    } else {
        Vec::new()
    };
    for gen in &generators {
        for (site, &img) in gen.iter().enumerate() {
            if (site < first_sites) != (img < first_sites) {
                return Err(
                    "LP symmetry must preserve both tensor blocks; use --profile css".into(),
                );
            }
        }
    }
    let (checks, stabilizers, _) = code.sector_matrices(sector);
    let anchor = SectorProblem {
        label: format!("{}-anchor", sector.as_str()),
        sector,
        n: code.n,
        checks: checks.to_vec(),
        stabilizers: stabilizers.to_vec(),
        anchor_site: first_sites,
        stripes: Vec::new(),
        fiber: lp.block_size,
        period,
        generators: generators.clone(),
    };

    let stripes: Vec<Vec<usize>> = match sector {
        Sector::Z => (0..lp.sc)
            .map(|b| (0..lp.sa).map(|a| a * lp.sc + b).collect())
            .collect(),
        Sector::X => (0..lp.sa)
            .map(|a| (0..lp.sc).map(|b| a * lp.sc + b).collect())
            .collect(),
    };

    // Restrict physical checks to 0..first_sites.
    let restricted: Vec<BitVec> = checks
        .iter()
        .map(|row| {
            let mut r = BitVec::zeros(first_sites);
            for s in row.support() {
                if s < first_sites {
                    r.set(s);
                }
            }
            r
        })
        .collect();

    let local_n = stripes[0].len() * lp.block_size;
    let stripe_rows: Vec<Vec<BitVec>> = stripes
        .iter()
        .map(|blocks| {
            restricted
                .iter()
                .map(|r| restrict_blocks(r, blocks, lp.block_size))
                .filter(|v| !v.is_zero())
                .collect()
        })
        .collect();

    let first = &stripe_rows[0];
    for rows in &stripe_rows[1..] {
        if rows != first && !same_span(local_n, rows, first) {
            return Err("physical LP stripes have different check kernels".into());
        }
    }
    let total_stripe_rows: usize = stripe_rows.iter().map(|r| r.len()).sum();
    let nonzero_restricted = restricted.iter().filter(|r| !r.is_zero()).count();
    if total_stripe_rows != nonzero_restricted {
        let r_rank = F2Basis::from_rows(first_sites, &restricted).rank();
        let f_rank = F2Basis::from_rows(local_n, first).rank();
        if r_rank != stripes.len() * f_rank {
            return Err("physical checks couple LP stripes".into());
        }
    }

    let trivial = common_stabilizers(code.n, stabilizers, &stripes, lp.block_size);
    let local_gens = stripe_compatible_generators(&generators, &stripes, lp.block_size);
    validate_generators_raw(&local_gens, local_n, first, &trivial)?;

    let stripe_problem = SectorProblem {
        label: format!("{}-stripe", sector.as_str()),
        sector,
        n: local_n,
        checks: first.clone(),
        stabilizers: trivial,
        anchor_site: 0,
        stripes,
        fiber: lp.block_size,
        period,
        generators: local_gens,
    };

    Ok(vec![anchor, stripe_problem])
}
