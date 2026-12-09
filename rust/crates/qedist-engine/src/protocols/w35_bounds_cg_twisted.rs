#![forbid(unsafe_code)]

//! Wave 35 Wave-3 Addendum B:
//! - `cg_dual`: Capacity-certified 3–6 check half-weight CG/XOR 512-bit dual bank (`W35DB01`)
//!   + fractional forbidden-set separator + AVX-512/scalar `Bits512` ops.
//! - `twisted_aut`: Twisted `(g, s)` parity-union-find tie classifier & literal propagator
//!   + `asym18` Tanner 6-cycle 3-row miner + verified root stabilizer `PointGroup` frontier gate.
//! - `wire`: Explicit little-endian `W35DB01` & `AutCoset` zero-trust binary codecs.

pub mod cg_dual {
use std::collections::{BTreeMap, BTreeSet};

pub type Check = u16;
pub type Site = u16;
pub type Error = &'static str;
pub type Result<T> = std::result::Result<T, Error>;

pub fn increasing<T: Ord>(a: &[T]) -> bool {
    a.windows(2).all(|w| w[0] < w[1])
}

pub struct Matrix {
    rows: Vec<Vec<Site>>,
    cols: Vec<Vec<Check>>,
    adj: Vec<Vec<Check>>,
}

impl Matrix {
    pub fn new(n: usize, rows: Vec<Vec<Site>>) -> Result<Self> {
        if n > u16::MAX as usize || rows.len() > u16::MAX as usize {
            return Err("W35 dimensions");
        }
        let mut cols = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            if !increasing(row) {
                return Err("noncanonical sparse row");
            }
            for &v in row {
                cols.get_mut(v as usize).ok_or("site id")?.push(i as u16);
            }
        }
        let mut adj = vec![Vec::new(); rows.len()];
        for (i, row) in rows.iter().enumerate() {
            for &v in row {
                adj[i].extend(cols[v as usize].iter().copied().filter(|&j| j as usize != i));
            }
            adj[i].sort_unstable();
            adj[i].dedup();
        }
        Ok(Self { rows, cols, adj })
    }

    pub fn n(&self) -> usize { self.cols.len() }
    pub fn m(&self) -> usize { self.rows.len() }
    pub fn row(&self, i: Check) -> &[Site] { &self.rows[i as usize] }

    pub fn xor_rows(&self, ids: &[Check]) -> Result<Vec<Site>> {
        if !increasing(ids) {
            return Err("row witness order");
        }
        let mut odd = BTreeSet::new();
        for &i in ids {
            for &v in self.rows.get(i as usize).ok_or("row id")? {
                if !odd.remove(&v) {
                    odd.insert(v);
                }
            }
        }
        Ok(odd.into_iter().collect())
    }

    pub fn preserves_perm(&self, inv_perm: &[Site]) -> bool {
        if inv_perm.len() != self.cols.len() {
            return false;
        }
        let mut orig: Vec<Vec<Site>> = self.rows.clone();
        orig.sort_unstable();
        let mut mapped: Vec<Vec<Site>> = self
            .rows
            .iter()
            .map(|row| {
                let mut m: Vec<Site> = row.iter().map(|&v| inv_perm[v as usize]).collect();
                m.sort_unstable();
                m
            })
            .collect();
        mapped.sort_unstable();
        orig == mapped
    }

    fn connected(&self, ids: &[Check]) -> bool {
        if ids.is_empty() { return false; }
        let mut seen = 1u8;
        loop {
            let old = seen;
            for (i, &r) in ids.iter().enumerate() {
                if seen & (1 << i) == 0 { continue; }
                for (j, &s) in ids.iter().enumerate() {
                    if self.adj[r as usize].binary_search(&s).is_ok() {
                        seen |= 1 << j;
                    }
                }
            }
            if seen == old { return seen.count_ones() as usize == ids.len(); }
        }
    }
}

pub fn neighborhoods(h: &Matrix, max: usize, mut visit: impl FnMut(&[Check])) {
    assert!((3..=6).contains(&max));

    fn grow(h: &Matrix, s: &[Check], max: usize, visit: &mut impl FnMut(&[Check])) {
        if s.len() >= 3 { visit(s); }
        if s.len() == max { return; }

        let mut extensions = BTreeSet::new();
        for &r in s {
            for &v in &h.adj[r as usize] {
                if v > s[0] && s.binary_search(&v).is_err() {
                    extensions.insert(v);
                }
            }
        }
        for v in extensions {
            let mut child = s.to_vec();
            child.insert(child.binary_search(&v).unwrap_err(), v);
            let removable = (1..child.len()).rev().find(|&i| {
                let mut parent = child.clone();
                parent.remove(i);
                h.connected(&parent)
            }).expect("connected set has a nonroot removable vertex");
            if child[removable] == v {
                grow(h, &child, max, visit);
            }
        }
    }

    for i in 0..h.m() {
        grow(h, &[i as Check], max, &mut visit);
    }
}

pub struct Geometry {
    pub support: Vec<Site>,
    pub chordless: bool,
    pub six_cycle: bool,
}

// Precondition: ids are 3..=6 distinct in-range rows.
pub fn geometry(h: &Matrix, ids: &[Check]) -> Geometry {
    let mut incidence = BTreeMap::<Site, u8>::new();
    for (i, &r) in ids.iter().enumerate() {
        for &v in h.row(r) {
            *incidence.entry(v).or_default() |= 1 << i;
        }
    }
    let mut edges = [0u8; 6];
    let mut common = 0usize;
    let mut support = Vec::new();
    for (&v, &m) in &incidence {
        if m.count_ones() & 1 != 0 { support.push(v); }
        if m == 7 { common += 1; }
        if m.count_ones() == 2 {
            let a = m.trailing_zeros() as usize;
            let b = (m & (m - 1)).trailing_zeros() as usize;
            edges[a] |= 1 << b;
            edges[b] |= 1 << a;
        }
    }

    fn closes(edges: &[u8; 6], last: usize, remaining: u8) -> bool {
        if remaining == 0 { return edges[last] & 1 != 0; }
        let mut next = edges[last] & remaining;
        while next != 0 {
            let j = next.trailing_zeros() as usize;
            if closes(edges, j, remaining ^ (1 << j)) { return true; }
            next &= next - 1;
        }
        false
    }

    let all = (1u8 << ids.len()) - 1;
    let chordless = closes(&edges, 0, all ^ 1);
    // For three rows, pair-exclusive site sets are disjoint. Each missing
    // pair needs one distinct triple-hit site to complete a simple C6.
    let missing = [(0, 1), (1, 2), (2, 0)].iter()
        .filter(|&&(a, b)| edges[a] & (1 << b) == 0).count();
    Geometry {
        support,
        chordless,
        six_cycle: ids.len() == 3 && missing <= common,
    }
}

pub struct LpPoint<'a> {
    pub residual: &'a [bool],
    pub z: &'a [u32],
    pub den: u32,
}

pub fn nearest_forbidden(
    support: &[Site], t: bool, z: &[u32], den: u32,
) -> Result<(Vec<Site>, u64)> {
    if den == 0 || support.is_empty() { return Err("separator domain"); }
    let mut f = BTreeSet::new();
    let mut dist = 0u64;
    let mut flip = (u32::MAX, Site::MAX);
    for &v in support {
        let a = *z.get(v as usize).ok_or("LP site")?;
        let b = den.checked_sub(a).ok_or("LP coordinate outside [0,1]")?;
        dist += u64::from(a.min(b));
        if a > b { f.insert(v); }
        flip = flip.min((a.abs_diff(b), v));
    }
    if (f.len() % 2 == 1) == t {
        dist += u64::from(flip.0);
        if !f.remove(&flip.1) { f.insert(flip.1); }
    }
    Ok((f.into_iter().collect(), dist))
}

pub struct Candidate {
    pub rows: Vec<Check>,
    pub support: Vec<Site>,
    pub lp_hits: usize,
    pub chordless: bool,
}

pub fn mine(h: &Matrix, lp: &[LpPoint<'_>]) -> Result<Vec<Candidate>> {
    for p in lp {
        if p.den == 0 || p.z.len() != h.n() || p.residual.len() != h.m()
            || p.z.iter().any(|&v| v > p.den)
        {
            return Err("LP dimensions or coordinate");
        }
    }
    let mut unique = BTreeMap::<Vec<Site>, Candidate>::new();
    neighborhoods(h, 6, |ids| {
        let g = geometry(h, ids);
        if g.support.is_empty() { return; }
        let hits = lp.iter().filter(|p| {
            let t = ids.iter().fold(false, |acc, &i| acc ^ p.residual[i as usize]);
            let (_, dist) = nearest_forbidden(&g.support, t, p.z, p.den)
                .expect("validated LP point");
            dist < u64::from(p.den)
        }).count();

        let replace = unique.get(&g.support).map_or(true, |old| {
            (hits, g.chordless) > (old.lp_hits, old.chordless)
                || ((hits, g.chordless) == (old.lp_hits, old.chordless)
                    && ids < old.rows.as_slice())
        });
        if replace {
            unique.insert(g.support.clone(), Candidate {
                rows: ids.to_vec(), support: g.support,
                lp_hits: hits, chordless: g.chordless,
            });
        }
    });
    let mut out: Vec<_> = unique.into_values().collect();
    out.sort_by(|a, b| {
        b.lp_hits.cmp(&a.lp_hits)
            .then(b.chordless.cmp(&a.chordless))
            .then(a.support.len().cmp(&b.support.len()))
            .then(a.rows.cmp(&b.rows))
    });
    Ok(out)
}

#[derive(Clone)]
pub struct BankPlan {
    pub d: u16,
    pub weights: Vec<[u16; 8]>,       // [raw check][lane]
    pub cuts: [Vec<Vec<Check>>; 8],   // at most 64 witnesses per lane
}

pub fn pack(h: &Matrix, d: u16, weights: Vec<[u16; 8]>,
            candidates: &[Candidate]) -> Result<BankPlan> {
    if !matches!(d, 4 | 16) || weights.len() != h.m() { return Err("raw dual"); }
    let mut cuts: [Vec<Vec<Check>>; 8] = std::array::from_fn(|_| Vec::new());
    for lane in 0..8 {
        let mut load: Vec<u64> = h.cols.iter().map(|col| {
            col.iter().map(|&i| u64::from(weights[i as usize][lane])).sum()
        }).collect();
        if load.iter().any(|&v| v > u64::from(d)) { return Err("raw capacity"); }
        let half = u64::from(d / 2);
        for c in candidates {
            if c.support.iter().any(|&v| load[v as usize] + half > u64::from(d)) {
                continue;
            }
            for &v in &c.support { load[v as usize] += half; }
            cuts[lane].push(c.rows.clone());
            if cuts[lane].len() == 64 { break; }
        }
    }
    Ok(BankPlan { d, weights, cuts })
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bits512(pub [u64; 8]);

#[derive(Clone, Copy)]
pub(crate) struct Ops {
    pub(crate) xor: fn(&mut Bits512, &Bits512),
    pub(crate) hits: fn(&Bits512, &Bits512) -> [u64; 8],
}

impl Ops {
    pub(crate) const SCALAR: Self = Self {
        xor: |a, b| {
            for (x, y) in a.0.iter_mut().zip(&b.0) { *x ^= *y; }
        },
        hits: |a, b| std::array::from_fn(|i| u64::from((a.0[i] & b.0[i]).count_ones())),
    };

    pub(crate) fn select(avx2: Option<Self>, avx512: Option<Self>) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vpopcntdq")
            {
                if let Some(ops) = avx512 { return ops; }
            }
            if std::is_x86_feature_detected!("avx2") {
                if let Some(ops) = avx2 { return ops; }
            }
        }
        let _ = (avx2, avx512);
        Self::SCALAR
    }
}

pub struct Bank<'h> {
    h: &'h Matrix,
    plan: BankPlan,
    masks: Vec<Bits512>,
    valid: Bits512,
    ops: Ops,
}

pub struct BankState<'b, 'h> {
    bank: &'b Bank<'h>,
    residual: Vec<bool>,
    par: Bits512,
    base: [u64; 8],
}

impl<'h> Bank<'h> {
    pub(crate) fn certify(h: &'h Matrix, plan: BankPlan, ops: Ops) -> Result<Self> {
        if !matches!(plan.d, 4 | 16) || plan.weights.len() != h.m() {
            return Err("bank dimensions");
        }
        let mut masks = vec![Bits512::default(); h.n()];
        let mut valid = Bits512::default();
        for (l, cuts) in plan.cuts.iter().enumerate() {
            if cuts.len() > 64 { return Err("lane width"); }
            let mut seen = BTreeSet::new();
            for (j, ids) in cuts.iter().enumerate() {
                if !(3..=6).contains(&ids.len()) { return Err("cut size"); }
                let s = h.xor_rows(ids)?;
                if s.is_empty() || !h.connected(ids) || !seen.insert(s.clone()) {
                    return Err("empty, disconnected or duplicate lane cut");
                }
                valid.0[l] |= 1u64 << j;
                for v in s { masks[v as usize].0[l] |= 1u64 << j; }
            }
        }

        let d = u64::from(plan.d);
        for (v, col) in h.cols.iter().enumerate() {
            for lane in 0..8 {
                let raw: u64 = col.iter()
                    .map(|&i| u64::from(plan.weights[i as usize][lane])).sum();
                let extra = (d / 2) * u64::from(masks[v].0[lane].count_ones());
                if raw + extra > d { return Err("physical site over capacity"); }
            }
        }
        Ok(Self { h, plan, masks, valid, ops })
    }

    pub fn masks(&self) -> &[Bits512] { &self.masks }
    pub fn plan(&self) -> &BankPlan { &self.plan }

    pub fn seed(&self, residual: &[bool]) -> Result<BankState<'_, 'h>> {
        if residual.len() != self.h.m() { return Err("residual width"); }
        let mut base = [0u64; 8];
        for (i, &odd) in residual.iter().enumerate() {
            if odd {
                for (l, sum) in base.iter_mut().enumerate() {
                    *sum += u64::from(self.plan.weights[i][l]);
                }
            }
        }
        let mut par = Bits512::default();
        for (l, cuts) in self.plan.cuts.iter().enumerate() {
            for (j, ids) in cuts.iter().enumerate() {
                if ids.iter().fold(false, |acc, &i| acc ^ residual[i as usize]) {
                    par.0[l] |= 1u64 << j;
                }
            }
        }
        Ok(BankState { bank: self, residual: residual.to_vec(), par, base })
    }
}

impl BankState<'_, '_> {
    pub fn toggle_site(&mut self, v: Site) {
        let v = v as usize;
        (self.bank.ops.xor)(&mut self.par, &self.bank.masks[v]);
        for &i in &self.bank.h.cols[v] {
            let i = i as usize;
            for l in 0..8 {
                let w = u64::from(self.bank.plan.weights[i][l]);
                if self.residual[i] { self.base[l] -= w; } else { self.base[l] += w; }
            }
            self.residual[i] = !self.residual[i];
        }
    }

    pub fn exceeds(&self, remaining: u32) -> bool {
        let d = u64::from(self.bank.plan.d);
        let hits = (self.bank.ops.hits)(&self.par, &self.bank.valid);
        (0..8).any(|l| self.base[l] + (d / 2) * hits[l] > d * u64::from(remaining))
    }
}

#[cfg(test)]
mod dual_p0 {
    use super::*;

    #[test]
    fn cg_and_forbidden_sets() {
        for matrix in 0u32..4096 {
            let rows = [matrix & 15, (matrix >> 4) & 15, (matrix >> 8) & 15];
            for x in 0u32..16 {
                let r = rows.map(|h| (h & x).count_ones() & 1);
                let q: u32 = r.iter().sum();
                let mut lhs = 0;
                for v in 0..4 {
                    let degree: u32 = rows.iter().map(|h| (h >> v) & 1).sum();
                    lhs += ((degree + 1) / 2) * ((x >> v) & 1);
                }
                assert!(lhs >= (q + 1) / 2);
                for subset in 1u32..8 {
                    let mut h = 0;
                    let mut t = 0;
                    for i in 0..3 {
                        if subset & (1 << i) != 0 { h ^= rows[i]; t ^= r[i]; }
                    }
                    for f in 0u32..16 {
                        if f & !h == 0 && f.count_ones() % 2 != t {
                            assert!(((x & h) ^ f).count_ones() >= 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn separator_matches_all_forbidden_patterns() {
        for support in 1u32..16 {
            let sites: Vec<_> = (0..4).filter(|&i| support & (1 << i) != 0)
                .map(|i| i as Site).collect();
            for point in 0u32..625 {
                let mut p = point;
                let z: Vec<_> = (0..4).map(|_| { let a = p % 5; p /= 5; a }).collect();
                for t in [false, true] {
                    let brute = (0u32..16)
                        .filter(|&f| f & !support == 0 && (f.count_ones() % 2 == 1) != t)
                        .map(|f| sites.iter().map(|&i| {
                            let a = z[i as usize];
                            u64::from(if f & (1 << i) == 0 { a } else { 4 - a })
                        }).sum::<u64>()).min().unwrap();
                    let (f, dist) = nearest_forbidden(&sites, t, &z, 4).unwrap();
                    assert_ne!(f.len() % 2 == 1, t);
                    assert_eq!(dist, brute);
                }
            }
        }
    }

    #[test]
    fn triple_hit_and_dynamic_dual_ownership() {
        let h = Matrix::new(1, vec![vec![0]; 3]).unwrap();
        for d in [4u16, 16] {
            let mut cuts: [Vec<Vec<u16>>; 8] = std::array::from_fn(|_| vec![]);
            cuts[0].push(vec![0, 1, 2]);
            let mut plan = BankPlan { d, weights: vec![[0; 8]; 3], cuts };
            plan.weights[0][0] = d / 2;
            let bank = Bank::certify(&h, plan.clone(), Ops::SCALAR).unwrap();
            let mut st = bank.seed(&[true; 3]).unwrap();
            assert!(st.exceeds(0));
            assert!(!st.exceeds(1));
            st.toggle_site(0);
            assert!(!st.exceeds(0));
            st.toggle_site(0);
            assert_eq!(st.par.0[0], 1);
            assert!(!st.exceeds(1));

            plan.weights[0][0] += 1;
            assert!(Bank::certify(&h, plan.clone(), Ops::SCALAR).is_err());
            // A dynamic raw weight of D on row 0 is feasible by itself.
            // Handing that numerator the old half-XOR falsely rejects B=1.
            assert!(d + d / 2 > d);
            plan.weights[0][0] = d;
            plan.cuts[0].clear();
            assert!(!Bank::certify(&h, plan, Ops::SCALAR).unwrap()
                .seed(&[true; 3]).unwrap().exceeds(1));
        }
    }

    #[test]
    fn all_slots_and_sibling_undo() {
        let rows: Vec<_> = (0u16..64).flat_map(|v| [vec![v], vec![v], vec![v]]).collect();
        let h = Matrix::new(64, rows).unwrap();
        let cuts = std::array::from_fn(|_| (0u16..64)
            .map(|v| vec![3*v, 3*v+1, 3*v+2]).collect());
        let plan = BankPlan { d: 4, weights: vec![[0; 8]; 192], cuts };
        let b = Bank::certify(&h, plan, Ops::SCALAR).unwrap();
        let mut r = vec![false; 192];
        r[..3].fill(true);
        let mut st = b.seed(&r).unwrap();
        for v in [63u16, 63, 0, 1, 1, 0] {
            st.toggle_site(v);
            for &i in &h.cols[v as usize] { r[i as usize] = !r[i as usize]; }
            let fresh = b.seed(&r).unwrap();
            assert_eq!(st.par, fresh.par);
            assert_eq!(st.base, fresh.base);
            for budget in 0..=3 { assert_eq!(st.exceeds(budget), fresh.exceeds(budget)); }
        }
        assert_eq!(std::mem::align_of::<Bits512>(), 64);
        assert_eq!(std::mem::size_of::<Bits512>(), 64);
    }
}
}

pub mod twisted_aut {
use std::collections::{BTreeMap, BTreeSet};
use super::cg_dual::{
    geometry, increasing, neighborhoods, Check, Matrix, Result, Site,
};

pub fn asym18(own: &Matrix) -> BTreeMap<Vec<Site>, Vec<Check>> {
    let mut out = BTreeMap::new();
    neighborhoods(own, 3, |ids| {
        let g = geometry(own, ids);
        if g.six_cycle && g.support.len() == 18 {
            out.entry(g.support).or_insert_with(|| ids.to_vec());
        }
    });
    out
}

#[derive(Clone, Copy)]
struct Pair {
    perm: usize,
    output: usize,
    pull: usize,
}

#[derive(Clone, Copy)]
struct Overlap { a: u32, b: u32 }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Clause { Conflict, Open, Entailed }

pub struct AutCoset<'a> {
    pi: &'a [Site],
    inv: &'a [Vec<Site>],
    sets: Vec<Vec<Site>>,
    watching: Vec<Vec<usize>>,
    pairs: Vec<Pair>,
}

pub struct AutState<'p, 'a> {
    prep: &'p AutCoset<'a>,
    ones: Vec<u64>,
    zeros: Vec<u64>,
    count: Vec<Overlap>,
}

fn bit(p: &[u64], v: usize) -> bool { p[v / 64] & (1u64 << (v % 64)) != 0 }

fn permutation(p: &[Site], n: usize) -> bool {
    if p.len() != n { return false; }
    let mut seen = vec![false; n];
    for &x in p {
        let i = x as usize;
        if i >= n || seen[i] { return false; }
        seen[i] = true;
    }
    true
}

impl<'a> AutCoset<'a> {
    // The cache loader supplies row-XOR-verified output supports.
    pub(crate) fn build(
        pi: &'a [Site], inv: &'a [Vec<Site>],
        verified: impl IntoIterator<Item = (usize, Vec<Site>)>,
    ) -> Result<Self> {
        let n = pi.len();
        if n > u16::MAX as usize || !permutation(pi, n)
            || inv.is_empty() || inv.iter().any(|p| !permutation(p, n))
            || inv[0].iter().enumerate().any(|(i, &v)| i != v as usize)
        {
            return Err("invalid order or inverse table");
        }

        let mut dict = BTreeMap::<Vec<Site>, usize>::new();
        let mut records = BTreeSet::new();
        for (perm, s) in verified {
            let g = inv.get(perm).ok_or("permutation id")?;
            if !increasing(&s) || s.iter().any(|&v| v as usize >= n) {
                return Err("invalid output support");
            }
            let mut t: Vec<_> = s.iter().map(|&i| g[i as usize]).collect();
            t.sort_unstable();
            let next = dict.len();
            let output = *dict.entry(s).or_insert(next);
            let next = dict.len();
            let pull = *dict.entry(t).or_insert(next);
            records.insert((perm, output, pull));
        }
        let mut sets = vec![Vec::new(); dict.len()];
        let mut watching = vec![Vec::new(); n];
        for (s, id) in dict {
            for &v in &s { watching[v as usize].push(id); }
            sets[id] = s;
        }
        let pairs = records.into_iter()
            .map(|(perm, output, pull)| Pair { perm, output, pull }).collect();
        Ok(Self { pi, inv, sets, watching, pairs })
    }

    pub fn pair_count(&self) -> usize { self.pairs.len() }

    pub fn seed(&self, p: &[u64], f: &[u64]) -> Result<AutState<'_, 'a>> {
        let n = self.pi.len();
        let words = (n + 63) / 64;
        if p.len() != words || f.len() != words
            || p.iter().zip(f).any(|(x, y)| x & y != 0)
        {
            return Err("invalid cube");
        }
        if n % 64 != 0 && (p[words - 1] | f[words - 1]) >> (n % 64) != 0 {
            return Err("cube padding");
        }
        let count = self.sets.iter().map(|s| Overlap {
            a: s.iter().filter(|&&v| bit(p, v as usize)).count() as u32,
            b: s.iter().filter(|&&v| !bit(f, v as usize)).count() as u32,
        }).collect();
        Ok(AutState { prep: self, ones: p.to_vec(), zeros: f.to_vec(), count })
    }
}

impl AutState<'_, '_> {
    // Call only for a new trail entry. Repeated equal literals create no entry.
    pub fn push_free(&mut self, v: Site, one: bool) {
        let i = v as usize;
        assert!(!bit(&self.ones, i) && !bit(&self.zeros, i));
        let plane = if one { &mut self.ones } else { &mut self.zeros };
        plane[i / 64] |= 1u64 << (i % 64);
        for &id in &self.prep.watching[i] {
            if one { self.count[id].a += 1; } else { self.count[id].b -= 1; }
        }
    }

    pub fn pop(&mut self, v: Site, one: bool) {
        let i = v as usize;
        let plane = if one { &mut self.ones } else { &mut self.zeros };
        assert!(bit(plane, i));
        plane[i / 64] &= !(1u64 << (i % 64));
        for &id in &self.prep.watching[i] {
            if one { self.count[id].a -= 1; } else { self.count[id].b += 1; }
        }
    }
}

const FREE: u8 = 2;

pub struct AutCosetScratch {
    parent: Vec<u16>,
    tag: Vec<u8>,
}

impl AutCosetScratch {
    pub fn new(n: usize) -> Self {
        assert!(n <= u16::MAX as usize);
        Self { parent: vec![0; n], tag: vec![0; n] }
    }

    fn find(&self, mut i: usize) -> (usize, u8) {
        let mut d = 0;
        while self.parent[i] as usize != i {
            d ^= self.tag[i];
            i = self.parent[i] as usize;
        }
        (i, d)
    }

    // root[u] XOR root[v] must equal d.
    fn join(&mut self, mut u: usize, mut v: usize, d: u8) -> bool {
        if u == v { return d == 0; }
        if self.tag[u] >> 2 > self.tag[v] >> 2 {
            std::mem::swap(&mut u, &mut v);
        }
        let (a, b) = (self.tag[u] & 3, self.tag[v] & 3);
        if a != FREE && b != FREE && (a ^ b) != d { return false; }

        let same_rank = (self.tag[u] >> 2) == (self.tag[v] >> 2);
        let rank = (self.tag[v] >> 2) + u8::from(same_rank);
        let pin = if b != FREE { b } else if a != FREE { a ^ d } else { FREE };
        self.parent[u] = v as u16;
        self.tag[u] = d;
        self.tag[v] = (rank << 2) | pin;
        true
    }
}

impl AutState<'_, '_> {
    fn exists(&self, pair: Pair, pin: Option<(Site, bool)>, sat: bool,
              uf: &mut AutCosetScratch) -> bool {
        let prep = self.prep;
        let t = &prep.sets[pair.pull];
        let s = &prep.sets[pair.output];
        let mut c = self.count[pair.pull];

        if let Some((v, one)) = pin {
            if t.binary_search(&v).is_ok() {
                if one { c.a += 1; } else { c.b -= 1; }
            }
        }
        let k = t.len() as u32;
        let twice = 2 * if sat { c.a } else { c.b };
        if twice != k { return if sat { twice < k } else { twice > k }; }

        let n = prep.pi.len();
        assert_eq!(uf.parent.len(), n);
        for i in 0..n {
            let v = i as Site;
            uf.parent[i] = v;
            uf.tag[i] = if bit(&self.ones, i) {
                1
            } else if bit(&self.zeros, i) {
                0
            } else if let Some((_, one)) = pin.filter(|&(j, _)| j == v) {
                u8::from(one)
            } else if t.binary_search(&v).is_ok() {
                u8::from(!sat)
            } else {
                FREE
            };
        }

        for &v in prep.pi {
            let i = v as usize;
            let j = prep.inv[pair.perm][i] as usize;
            let flip = u8::from(s.binary_search(&v).is_ok());
            let (ri, di) = uf.find(i);
            let (rj, dj) = uf.find(j);

            // A favorable first difference for the requested query.
            let vi = di ^ u8::from(sat);
            let vj = dj ^ flip ^ u8::from(!sat);
            let (li, lj) = (uf.tag[ri] & 3, uf.tag[rj] & 3);
            if (li == FREE || li == vi) && (lj == FREE || lj == vj)
                && (ri != rj || vi == vj)
            {
                return true;
            }
            if !uf.join(ri, rj, di ^ dj ^ flip) { return false; }
        }
        sat // equality satisfies Q(x) <= Q(y)
    }

    pub fn classify(&self, id: usize, uf: &mut AutCosetScratch) -> Clause {
        let pair = self.prep.pairs[id];
        if !self.exists(pair, None, true, uf) { Clause::Conflict }
        else if self.exists(pair, None, false, uf) { Clause::Open }
        else { Clause::Entailed }
    }

    // Returns the state of the input cube and the initialized output prefix.
    pub fn propagate(&self, id: usize, uf: &mut AutCosetScratch,
                     out: &mut [(Site, bool)]) -> (Clause, usize) {
        let st = self.classify(id, uf);
        if st != Clause::Open { return (st, 0); }
        let pair = self.prep.pairs[id];
        let t = &self.prep.sets[pair.pull];
        let twice_a = 2 * self.count[pair.pull].a;
        let k = t.len() as u32;
        if twice_a + 2 < k { return (st, 0); }

        assert!(out.len() >= self.prep.pi.len());
        let mut len = 0;
        for i in 0..self.prep.pi.len() {
            if bit(&self.ones, i) || bit(&self.zeros, i) { continue; }
            let v = i as Site;
            if twice_a < k && t.binary_search(&v).is_err() { continue; }
            let forced = if !self.exists(pair, Some((v, false)), true, uf) {
                true
            } else if !self.exists(pair, Some((v, true)), true, uf) {
                false
            } else {
                continue;
            };
            out[len] = (v, forced);
            len += 1;
        }
        (st, len)
    }
}

pub trait PointGroup: Sized {
    fn moves_any_site(&self) -> bool;
    fn orbit_min(&self, site: Site, rank: &[usize]) -> Site;
    fn fix_point(&self, site: Site) -> Self;
    /// Domain-preservation hook (`#66`): defaults to `false` (opt-in only when the caller
    /// certifies the group preserves its unrestricted public domain at `site`).
    fn preserves_public_domain(&self, _site: Site) -> bool {
        false
    }
}

pub enum FrontierEvent<'a> {
    ExactSupport(&'a [Site]),
    DynamicCube { first_ones: &'a [Site], frozen_rank_end: usize },
}

pub fn frontier<G: PointGroup, E>(
    group: &G, pi: &[Site], cutoff: usize, depth: usize, mut credit: usize,
    mut emit: impl for<'a> FnMut(FrontierEvent<'a>) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    assert!(depth <= 4);
    let mut rank = vec![0; pi.len()];
    for (i, &v) in pi.iter().enumerate() { rank[v as usize] = i; }

    fn walk<G: PointGroup, E>(
        g: &G, pi: &[Site], rank: &[usize], cutoff: usize, depth: usize,
        end: usize, ones: &mut Vec<Site>, credit: &mut usize,
        emit: &mut impl for<'a> FnMut(FrontierEvent<'a>) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        if ones.len() == depth || *credit == 0
            || (!ones.is_empty() && !g.moves_any_site())
        {
            return emit(FrontierEvent::DynamicCube {
                first_ones: ones, frozen_rank_end: end,
            });
        }
        *credit -= 1;
        emit(FrontierEvent::ExactSupport(ones))?;
        if ones.len() == cutoff { return Ok(()); }
        for (q, &v) in pi.iter().enumerate().skip(end) {
            if g.preserves_public_domain(v) && g.orbit_min(v, rank) != v { continue; }
            let child = g.fix_point(v);
            ones.push(v);
            let result = walk(&child, pi, rank, cutoff, depth, q + 1, ones, credit, emit);
            ones.pop();
            result?;
        }
        Ok(())
    }

    walk(group, pi, &rank, cutoff, depth, 0, &mut Vec::with_capacity(4),
         &mut credit, &mut emit)
}

#[cfg(test)]
mod aut_p0 {
    use super::*;

    fn good(x: u64, inv: &[Site], s: u64, pi: &[Site]) -> bool {
        let y = inv.iter().enumerate()
            .fold(s, |acc, (i, &j)| acc ^ (((x >> j) & 1) << i));
        if x.count_ones() != y.count_ones() {
            return x.count_ones() < y.count_ones();
        }
        pi.iter().find(|&&i| ((x ^ y) >> i) & 1 != 0)
            .map_or(true, |&i| (x >> i) & 1 != 0)
    }

    fn perms(p: &mut [Site], k: usize, f: &mut impl FnMut(&[Site])) {
        if k == p.len() { f(p); return; }
        for j in k..p.len() {
            p.swap(j, k);
            perms(p, k + 1, f);
            p.swap(j, k);
        }
    }

    #[test]
    fn exhaustive_classifier_and_every_forced_literal() {
        for n in 1..=5 {
            let id: Vec<Site> = (0..n as Site).collect();
            let rev: Vec<_> = id.iter().rev().copied().collect();
            let full = (1u64 << n) - 1;
            let mut uf = AutCosetScratch::new(n);
            let mut out = vec![(0, false); n];
            perms(&mut id.clone(), 0, &mut |g| {
                let inv = [id.clone(), g.to_vec()];
                for pi in [&id, &rev] {
                    for s in 0..=full {
                        let sites = id.iter().copied().filter(|i| s & (1 << i) != 0).collect();
                        let prep = AutCoset::build(pi, &inv, [(1, sites)]).unwrap();
                        for p in 0..=full {
                            for f in 0..=full {
                                if p & f != 0 { continue; }
                                let (mut yes, mut no) = (false, false);
                                let (mut and, mut or) = (full, 0u64);
                                for x in 0..=full {
                                    if p & x != p || f & x != 0 { continue; }
                                    if good(x, g, s, pi) {
                                        yes = true; and &= x; or |= x;
                                    } else { no = true; }
                                }
                                let expected = if !yes { Clause::Conflict }
                                    else if no { Clause::Open } else { Clause::Entailed };
                                let st = prep.seed(&[p], &[f]).unwrap();
                                let (state, len) = st.propagate(0, &mut uf, &mut out);
                                assert_eq!(state, expected);
                                let mut got = (0u64, 0u64);
                                for &(v, val) in &out[..len] {
                                    if val { got.0 |= 1 << v; } else { got.1 |= 1 << v; }
                                }
                                let free = full & !(p | f);
                                assert_eq!(got, if yes { (free & and, free & !or) }
                                                else { (0, 0) });
                            }
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn twisted_six_and_simultaneous_inside_outside() {
        let pi = vec![0, 1, 2, 3, 4, 5];
        let inv = [pi.clone(), vec![1, 0, 2, 3, 4, 5]];
        let x = 0b011001u64; // {0,3,4}
        assert!(good(x, &inv[1], 0, &pi));
        assert!(good(x, &inv[0], 63, &pi));
        assert!(!good(x, &inv[1], 63, &pi));
        let prep = AutCoset::build(&pi, &inv, [(1, pi.clone())]).unwrap();
        assert_eq!(prep.seed(&[x], &[63 ^ x]).unwrap()
            .classify(0, &mut AutCosetScratch::new(6)), Clause::Conflict);

        let pi = vec![0, 1, 2];
        let inv = [pi.clone(), vec![1, 2, 0]];
        let prep = AutCoset::build(&pi, &inv, [(1, vec![0, 1])]).unwrap();
        let mut st = prep.seed(&[4], &[0]).unwrap();
        let mut uf = AutCosetScratch::new(3);
        let mut out = [(0, false); 3];
        let (state, n) = st.propagate(0, &mut uf, &mut out);
        assert_eq!(state, Clause::Open);
        assert_eq!(&out[..n], &[(0, true), (1, false)]);
        st.push_free(1, false);
        st.pop(1, false);
        assert_eq!(st.propagate(0, &mut uf, &mut out), (Clause::Open, 2));
    }

    struct Explicit(Vec<Vec<Site>>);
    impl PointGroup for Explicit {
        fn moves_any_site(&self) -> bool {
            self.0.iter().any(|g| g.iter().enumerate().any(|(i, &v)| i != v as usize))
        }
        fn orbit_min(&self, v: Site, rank: &[usize]) -> Site {
            self.0.iter().map(|g| g[v as usize]).min_by_key(|&i| rank[i as usize]).unwrap()
        }
        fn fix_point(&self, v: Site) -> Self {
            Self(self.0.iter().filter(|g| g[v as usize] == v).cloned().collect())
        }
        fn preserves_public_domain(&self, _site: Site) -> bool {
            true
        }
    }

    const H: [u32; 3] = [0b11001, 0b10010, 0b01100];
    fn closed(p: u32) -> bool { H.iter().all(|h| (h & p).count_ones() % 2 == 0) }

    fn leader(p: u32) -> bool {
        let id = [0,1,2,3,4];
        let g = [0,2,1,4,3];
        closed(p) && p != 0 && p != 30
            && good(p.into(), &g, 0, &id)
            && good(p.into(), &id, 30, &id)
            && good(p.into(), &g, 30, &id)
    }

    fn dynamic(p: u32, f: u32, w: u32) -> bool {
        if p.count_ones() > w { return false; }
        if leader(p) { return true; }
        if p.count_ones() == w { return false; }
        let free = 31 & !(p | f);
        if let Some(&h) = H.iter().find(|&&h| (h & p).count_ones() % 2 != 0) {
            let mut candidates = h & free;
            let mut blocked = f;
            while candidates != 0 {
                let v = 1 << candidates.trailing_zeros();
                if dynamic(p | v, blocked, w) { return true; }
                blocked |= v;
                candidates ^= v;
            }
            false
        } else if free != 0 {
            let v = 1 << free.trailing_zeros();
            dynamic(p | v, f, w) || dynamic(p, f | v, w)
        } else { false }
    }

    #[test]
    fn inherited_five_site_handoff() {
        let pi = [0,1,2,3,4];
        let group = Explicit(vec![pi.to_vec(), vec![0,2,1,4,3]]);
        assert_eq!((0..32).filter(|&x| closed(x)).collect::<Vec<_>>(), [0,13,19,30]);
        assert_eq!((0..32).filter(|&x| leader(x)).collect::<Vec<_>>(), [19]);
        for p in 0..32 {
            for f in 0..32 {
                if p & f != 0 { continue; }
                for w in 0..=5 {
                    let expected = p & 19 == p && f & 19 == 0 && w >= 3;
                    assert_eq!(dynamic(p, f, w), expected);
                    for depth in 0..=4 {
                        for credit in [0, 1, usize::MAX] {
                            let mut owners = 0;
                            frontier(&group, &pi, w as usize, depth, credit, |event| {
                                match event {
                                    FrontierEvent::ExactSupport(s) => {
                                        let x = s.iter().fold(0, |m, &v| m | (1 << v));
                                        if x & p == p && x & f == 0 && leader(x) { owners += 1; }
                                    }
                                    FrontierEvent::DynamicCube { first_ones, frozen_rank_end } => {
                                        let x = first_ones.iter().fold(0, |m, &v| m | (1 << v));
                                        let frozen = (1u32 << frozen_rank_end) - 1;
                                        let z = frozen & !x; // identity pi in this fixture
                                        if x & f == 0 && z & p == 0 && dynamic(p | x, f | z, w) {
                                            owners += 1;
                                        }
                                    }
                                }
                                Ok::<(), ()>(())
                            }).unwrap();
                            assert_eq!(owners, usize::from(expected));
                        }
                    }
                }
            }
        }
        assert!(!dynamic(1 | (1 << 3), 0, 3)); // naive representative 3 loses the leader
        assert!(dynamic(1 | (1 << 1), 0, 3));  // sorted prefix reaches site 4
    }

    #[test]
    fn cycle_sums_and_positive_small_triple_control() {
        let rows = vec![
            vec![0,1,2,3,4,5,18,20],
            vec![6,7,8,9,10,11,18,19],
            vec![12,13,14,15,16,17,19,20],
        ];
        let h = Matrix::new(21, rows).unwrap();
        let s: Vec<Site> = (0..18).collect();
        assert_eq!(asym18(&h).get(&s), Some(&vec![0,1,2]));
        let small = Matrix::new(4, vec![vec![0,1], vec![1,2], vec![2,3]]).unwrap();
        assert_eq!(small.xor_rows(&[0,1,2]).unwrap(), [0,3]);
        assert!(asym18(&small).is_empty());
    }
}
}

pub mod wire {
use std::ops::Range;
use super::cg_dual::{
    geometry, increasing, Bank, BankPlan, Check, Matrix, Ops, Result, Site,
};
use super::twisted_aut::AutCoset;

pub const OSG_LIMIT: usize = 50 * 1024 * 1024;
pub type Sha256 = fn(&[&[u8]]) -> [u8; 32];

pub struct Context<'a> {
    pub sector: u32,
    pub digest: [u8; 32],
    pub opposite: &'a Matrix,
    pub own: &'a Matrix,
    pub pi: &'a [Site],
    pub inv: &'a [Vec<Site>],
}

pub struct PreparedW35<'a> {
    pub banks: Vec<Bank<'a>>,
    pub aut: AutCoset<'a>,
}

struct Reader<'a> { bytes: &'a [u8], pos: usize }

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("offset overflow")?;
        let s = self.bytes.get(self.pos..end).ok_or("truncated W35")?;
        self.pos = end;
        Ok(s)
    }
    fn byte(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn zero(&mut self, n: usize) -> Result<()> {
        if self.take(n)?.iter().any(|&v| v != 0) { return Err("nonzero reserved byte"); }
        Ok(())
    }
    fn align(&mut self) -> Result<()> { self.zero((64 - self.pos % 64) % 64) }
    fn ids(&mut self, n: usize) -> Result<Vec<u16>> {
        let bytes = self.take(n.checked_mul(2).ok_or("array overflow")?)?;
        Ok(bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
    }
}

// `osg` is the entire serialized CompactOsg, including its directory and padding.
pub fn load_w35<'a>(
    osg: &[u8], section: Range<usize>, ctx: &Context<'a>, sha: Sha256,
) -> Result<PreparedW35<'a>> {
    load_with_ops(osg, section, ctx, sha, Ops::SCALAR)
}

pub(crate) fn load_with_ops<'a>(
    osg: &[u8], section: Range<usize>, c: &Context<'a>, sha: Sha256, ops: Ops,
) -> Result<PreparedW35<'a>> {
    if osg.len() > OSG_LIMIT { return Err("CompactOsg over 50 MiB"); }
    let p = osg.get(section).ok_or("parent section bounds")?;
    let mut r = Reader { bytes: p, pos: 0 };
    if r.take(8)? != b"W35AB02\0" || r.u16()? != 2 || r.u16()? != 128
        || r.u32()? != c.sector
    {
        return Err("W35 identity");
    }
    let n = r.u32()? as usize;
    if n != c.opposite.n() || n != c.own.n() || n != c.pi.len()
        || r.u32()? as usize != c.opposite.m() || r.u32()? as usize != c.own.m()
    {
        return Err("W35 dimensions");
    }
    let nb = r.u32()? as usize;
    let ns = r.u32()? as usize;
    let np = r.u32()? as usize;
    if r.u64()? != p.len() as u64 || r.take(32)? != c.digest.as_slice() {
        return Err("W35 context");
    }
    let digest = r.take(32)?;
    r.zero(16)?;
    if digest != sha(&[&p[..80], &[0; 32], &p[112..]]).as_slice() {
        return Err("W35 payload digest");
    }

    let mut banks = Vec::new();
    for _ in 0..nb {
        let d = r.u16()?;
        let counts: [u8; 8] = r.take(8)?.try_into().unwrap();
        if counts.iter().any(|&v| v > 64) { return Err("lane width"); }
        r.zero(54)?;
        let mut weights = Vec::new();
        for _ in 0..c.opposite.m() {
            let mut w = [0; 8];
            for x in &mut w { *x = r.u16()?; }
            weights.push(w);
        }
        r.align()?;
        let mut cuts: [Vec<Vec<Check>>; 8] = std::array::from_fn(|_| Vec::new());
        for (lane, &count) in counts.iter().enumerate() {
            for _ in 0..count {
                let k = r.byte()? as usize;
                if !(3..=6).contains(&k) { return Err("cut size"); }
                r.zero(1)?;
                let ids = r.ids(k)?;
                r.zero(2 * (6 - k) + 2)?;
                cuts[lane].push(ids);
            }
        }
        r.align()?;
        let mask_bytes = r.take(n.checked_mul(64).ok_or("mask length")?)?;
        let bank = Bank::certify(c.opposite, BankPlan { d, weights, cuts }, ops)?;
        let mut mask = Reader { bytes: mask_bytes, pos: 0 };
        for site in bank.masks() {
            for &word in &site.0 {
                if mask.u64()? != word { return Err("site-mask reconstruction"); }
            }
        }
        banks.push(bank);
    }

    let mut sets = Vec::<Vec<Site>>::new();
    let mut verified = Vec::new();
    for _ in 0..ns {
        let kind = r.byte()?;
        r.zero(1)?;
        let nr = r.u16()? as usize;
        let k = r.u16()? as usize;
        r.zero(2)?;
        let ids = r.ids(nr)?;
        let sites = r.ids(k)?;
        if c.own.xor_rows(&ids)? != sites
            || sets.last().is_some_and(|old| old.as_slice() >= sites.as_slice())
        {
            return Err("stabilizer witness or dictionary order");
        }
        match kind {
            0 => {}
            1 if nr == 3 && k == 18 && geometry(c.own, &ids).six_cycle => {
                verified.push((0, sites.clone()));
            }
            _ => return Err("invalid cycle record"),
        }
        sets.push(sites);
    }
    r.align()?;
    let mut prev = None;
    for _ in 0..np {
        let key = (r.u32()?, r.u32()?);
        if prev.is_some_and(|old| old >= key) { return Err("pair order"); }
        prev = Some(key);
        let s = sets.get(key.1 as usize).ok_or("output support id")?;
        if key.0 as usize >= c.inv.len() { return Err("permutation id"); }
        verified.push((key.0 as usize, s.clone()));
    }
    r.align()?;
    if r.pos != p.len() { return Err("trailing W35 bytes"); }
    // Certify every loaded permutation preserves BOTH `c.own` (H_Z) and `c.opposite` (H_X) (#61).
    for perm in c.inv {
        if !c.own.preserves_perm(perm) || !c.opposite.preserves_perm(perm) {
            return Err("permutation does not preserve H/G matrices");
        }
    }
    let aut = AutCoset::build(c.pi, c.inv, verified)?;
    Ok(PreparedW35 { banks, aut })
}

pub fn compact_osg_size(parent_with_new_directory: usize, section_bytes: usize,
                        final_padding: usize) -> Result<usize> {
    parent_with_new_directory.checked_add(section_bytes)
        .and_then(|n| n.checked_add(final_padding))
        .filter(|&n| n <= OSG_LIMIT)
        .ok_or("CompactOsg over 50 MiB")
}

#[cfg(test)]
mod wire_p0 {
    use super::*;

    #[test]
    fn rejects_non_automorphism_swap_on_matrix() {
        // #61 Blocker #5 counterexample: H = {{0}}, swap 0<->1 does NOT preserve H!
        let h = Matrix::new(2, vec![vec![0]]).unwrap();
        assert!(h.preserves_perm(&[0, 1]));
        assert!(!h.preserves_perm(&[1, 0]));
    }
}
}
