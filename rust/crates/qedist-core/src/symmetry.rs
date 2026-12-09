//! Verified physical qubit symmetries and joint orbit decomposition.

use crate::algebra::{BitVec, F2Basis};

/// Verified symmetry group orbits over sites `0..n`.
#[derive(Clone, Debug)]
pub struct SymmetryOrbits {
    pub n: usize,
    pub period: usize,
    pub generator_count: usize,
    /// Sorted minimum site in each joint orbit.
    pub representatives: Vec<usize>,
    /// Mapping `site -> orbit representative`.
    pub site_rep: Vec<usize>,
}

/// Validate a single permutation of `0..n`.
pub fn validate_permutation(perm: &[usize], n: usize, label: &str) -> Result<(), String> {
    if perm.len() != n {
        return Err(format!("{label} length {} != n ({n})", perm.len()));
    }
    let mut seen = vec![false; n];
    for &img in perm {
        if img >= n || seen[img] {
            return Err(format!("{label} is not a permutation of 0..{n}"));
        }
        seen[img] = true;
    }
    Ok(())
}

/// Validate that all generators are valid permutations preserving both row spaces.
pub fn validate_generators(
    generators: &[Vec<usize>],
    n: usize,
    hx_basis: &F2Basis,
    hz_basis: &F2Basis,
) -> Result<(), String> {
    for (idx, gen) in generators.iter().enumerate() {
        validate_permutation(gen, n, &format!("symmetry generator {idx}"))?;
        for row in hx_basis.rows() {
            if hx_basis.is_nontrivial(&row.permute(gen)) {
                return Err(format!(
                    "symmetry generator {idx} does not preserve X check row space"
                ));
            }
        }
        for row in hz_basis.rows() {
            if hz_basis.is_nontrivial(&row.permute(gen)) {
                return Err(format!(
                    "symmetry generator {idx} does not preserve Z check row space"
                ));
            }
        }
    }
    Ok(())
}

/// Validate that block-cyclic translation by `period` preserves both row spaces.
pub fn validate_cyclic_period(
    n: usize,
    period: usize,
    hx_basis: &F2Basis,
    hz_basis: &F2Basis,
) -> Result<(), String> {
    if period == 0 || n % period != 0 {
        return Err(format!(
            "cyclic_period ({period}) must be a positive divisor of n ({n})"
        ));
    }
    if period == 1 {
        return Ok(());
    }
    let translation: Vec<usize> = (0..n)
        .map(|j| (j / period) * period + (j + 1) % period)
        .collect();
    for row in hx_basis.rows() {
        if hx_basis.is_nontrivial(&row.permute(&translation)) {
            return Err("declared cyclic action does not preserve X check row space".into());
        }
    }
    for row in hz_basis.rows() {
        if hz_basis.is_nontrivial(&row.permute(&translation)) {
            return Err("declared cyclic action does not preserve Z check row space".into());
        }
    }
    Ok(())
}

impl SymmetryOrbits {
    /// Compute minimum site in each joint orbit without enumerating group elements.
    /// Matches QEDist `symmetry.py::orbit_representatives` and `symmetry.hpp` exactly.
    pub fn compute(n: usize, generators: &[Vec<usize>], period: usize) -> Result<Self, String> {
        if period == 0 || n % period != 0 {
            return Err(format!(
                "cyclic_period ({period}) must be a positive divisor of n ({n})"
            ));
        }
        let mut parent: Vec<usize> = (0..n).map(|j| (j / period) * period).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while x != parent[x] {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for gen in generators {
            if gen.len() != n {
                return Err(format!("generator length {} != n ({n})", gen.len()));
            }
            for (site, &img) in gen.iter().enumerate() {
                let a = find(&mut parent, site);
                let b = find(&mut parent, img);
                let hi = a.max(b);
                let lo = a.min(b);
                parent[hi] = lo;
            }
        }
        let mut representatives = Vec::new();
        let mut site_rep = vec![0usize; n];
        for site in 0..n {
            let r = find(&mut parent, site);
            site_rep[site] = r;
            if r == site {
                representatives.push(site);
            }
        }
        Ok(Self {
            n,
            period,
            generator_count: generators.len(),
            representatives,
            site_rep,
        })
    }

    /// Orbit representatives with `site >= anchor_site`.
    pub fn representatives_from(&self, anchor_site: usize) -> Vec<usize> {
        self.representatives
            .iter()
            .copied()
            .filter(|&s| s >= anchor_site)
            .collect()
    }
}

/// Parse QEDist native `.symmetry` text file (`n generator_count\nperm_0...\n`).
pub fn parse_symmetry_text(text: &str, expected_n: usize) -> Result<Vec<Vec<usize>>, String> {
    let mut tokens = text.split_whitespace();
    let n: usize = tokens
        .next()
        .ok_or("empty symmetry file")?
        .parse()
        .map_err(|_| "invalid n in symmetry file")?;
    let count: usize = tokens
        .next()
        .ok_or("missing generator count in symmetry file")?
        .parse()
        .map_err(|_| "invalid generator count in symmetry file")?;
    if n != expected_n {
        return Err(format!(
            "symmetry file n ({n}) does not match code n ({expected_n})"
        ));
    }
    let mut gens = Vec::with_capacity(count);
    for idx in 0..count {
        let mut perm = Vec::with_capacity(n);
        for _ in 0..n {
            let v: usize = tokens
                .next()
                .ok_or_else(|| format!("truncated symmetry generator {idx}"))?
                .parse()
                .map_err(|_| format!("invalid integer in symmetry generator {idx}"))?;
            perm.push(v);
        }
        validate_permutation(&perm, n, &format!("symmetry file generator {idx}"))?;
        gens.push(perm);
    }
    if tokens.next().is_some() {
        return Err("unexpected trailing data in symmetry file".into());
    }
    Ok(gens)
}

/// Verify a set of generators against arbitrary check/stabilizer row lists.
pub fn validate_generators_raw(
    generators: &[Vec<usize>],
    n: usize,
    checks: &[BitVec],
    stabilizers: &[BitVec],
) -> Result<(), String> {
    let cb = F2Basis::from_rows(n, checks);
    let sb = F2Basis::from_rows(n, stabilizers);
    validate_generators(generators, n, &cb, &sb)
}
