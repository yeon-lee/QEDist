#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::convert::TryFrom;
use std::mem::size_of;

pub const SECTION_TAG: [u8; 4] = *b"GTJ1";
pub const COMPACT_BYTES: usize = 14_784_921;
const NIL: usize = usize::MAX;
const INF: u32 = u32::MAX;
const DISCONNECTED: u16 = u16::MAX;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphError {
    InvalidInput,
    Capacity,
    Arithmetic,
    Certificate,
    Cache,
}
pub type PrepError = GraphError;
type R<T> = Result<T, GraphError>;

fn require(ok: bool, error: GraphError) -> R<()> {
    if ok { Ok(()) } else { Err(error) }
}

fn add(a: usize, b: usize) -> R<usize> {
    a.checked_add(b).ok_or(GraphError::Arithmetic)
}

fn mul(a: usize, b: usize) -> R<usize> {
    a.checked_mul(b).ok_or(GraphError::Arithmetic)
}

fn words(n: usize) -> usize {
    n / 64 + usize::from(n % 64 != 0)
}

fn bit(a: &[u64], i: usize) -> bool {
    a[i / 64] >> (i % 64) & 1 != 0
}

fn triangle(n: usize) -> R<usize> {
    if n & 1 == 0 {
        mul(n / 2, n.saturating_sub(1))
    } else {
        mul(n, n / 2)
    }
}

fn index(n: usize, a: usize, b: usize) -> usize {
    let (i, j) = if a < b { (a, b) } else { (b, a) };
    // The subtraction form also works when the undivided product exceeds usize.
    let k = n - i;
    let tail = if k & 1 == 0 { (k / 2) * (k - 1) } else { k * (k / 2) };
    let total = if n & 1 == 0 { (n / 2) * (n - 1) } else { n * (n / 2) };
    total - tail + (j - i - 1)
}

fn filled<T: Clone>(n: usize, value: T) -> R<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| GraphError::Capacity)?;
    v.resize(n, value);
    Ok(v)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum GraphMode {
    Dependency,
    Boundary,
    Split,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Edge {
    pub physical: u16,
    pub a: u16,
    pub b: u16,
    pub piece: u8,
    pub pieces: u8,
}

impl Edge {
    fn other(self, v: usize) -> usize {
        usize::from(self.a ^ self.b) ^ v
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitMetric {
    vertices: usize,
    triangle: Box<[u16]>,
}

impl UnitMetric {
    pub fn distance(&self, i: usize, j: usize) -> Option<u16> {
        if i >= self.vertices || j >= self.vertices {
            return None;
        }
        if i == j {
            return Some(0);
        }
        let d = self.triangle[index(self.vertices, i, j)];
        (d != DISCONNECTED).then_some(d)
    }
}

#[derive(Clone, Debug)]
pub struct GraphPrep {
    mode: GraphMode,
    rows: Box<[u16]>,
    edges: Box<[Edge]>,
    offsets: Box<[u32]>,
    incident: Box<[u16]>,
    unit_metric: UnitMetric,
    minimal: bool,
}

impl GraphPrep {
    pub fn rows(&self) -> &[u16] { &self.rows }
    pub fn edges(&self) -> &[Edge] { &self.edges }
    pub fn mode(&self) -> GraphMode { self.mode }
    pub fn minimal_dependency(&self) -> bool { self.minimal }
    pub fn vertices(&self) -> usize { self.offsets.len() - 1 }
    pub fn unit_metric(&self) -> &UnitMetric { &self.unit_metric }

    fn adjacency(&self, v: usize) -> &[u16] {
        &self.incident[self.offsets[v] as usize..self.offsets[v + 1] as usize]
    }
}

#[derive(Clone, Copy)]
pub struct OrderedSector<'a> {
    pub sector: u8,
    pub n_cols: usize,
    pub rows: &'a [Vec<u32>],
    /// Empty slices request the identity source ordering and block zero.
    pub source_rows: &'a [u32],
    pub source_columns: &'a [u32],
    pub column_blocks: &'a [u32],
}

#[derive(Clone, Debug)]
pub struct Permutation {
    pub rho: Vec<u16>,
    pub pi: Vec<u16>,
}

struct Matrix {
    sector: u8,
    rows: Vec<Vec<u16>>,
    cols: Vec<Vec<u16>>,
    digest: [u8; 32],
}

impl Matrix {
    fn new(s: OrderedSector<'_>) -> R<Self> {
        let n = s.n_cols;
        let m = s.rows.len();
        require(s.sector < 2 && n <= 65536 && m <= 65536, GraphError::InvalidInput)?;
        let mut hash = Sha256::new();
        hash.update(b"W35GTJ1 binding\0");
        hash.update(&[s.sector]);
        hash.word(n as u32);
        hash.word(m as u32);
        for (ids, size, block) in [
            (s.source_rows, m, false),
            (s.source_columns, n, false),
            (s.column_blocks, n, true),
        ] {
            require(ids.is_empty() || ids.len() == size, GraphError::InvalidInput)?;
            if !block && !ids.is_empty() {
                require(ids.iter().collect::<BTreeSet<_>>().len() == size, GraphError::InvalidInput)?;
            }
            for i in 0..size {
                hash.word(ids.get(i).copied().unwrap_or(if block { 0 } else { i as u32 }));
            }
        }
        let mut rows = Vec::with_capacity(m);
        let mut cols = vec![Vec::new(); n];
        for (r, raw) in s.rows.iter().enumerate() {
            let mut sorted = raw.clone();
            sorted.sort_unstable();
            let mut row = Vec::new();
            for v in sorted {
                require((v as usize) < n, GraphError::InvalidInput)?;
                if row.last() == Some(&(v as u16)) {
                    row.pop();
                } else {
                    row.push(v as u16);
                }
            }
            hash.word(row.len() as u32);
            for &v in &row {
                hash.word(u32::from(v));
                cols[v as usize].push(r as u16);
            }
            rows.push(row);
        }
        Ok(Self { sector: s.sector, rows, cols, digest: hash.finish() })
    }

    fn verify(&self, p: &Permutation) -> R<()> {
        fn bijection(p: &[u16], n: usize) -> bool {
            if p.len() != n { return false; }
            let mut seen = vec![false; n];
            for &v in p {
                if v as usize >= n || std::mem::replace(&mut seen[v as usize], true) {
                    return false;
                }
            }
            true
        }
        require(bijection(&p.rho, self.rows.len()) && bijection(&p.pi, self.cols.len()), GraphError::InvalidInput)?;
        let mut image = Vec::new();
        for (v, hits) in self.cols.iter().enumerate() {
            image.clear();
            image.extend(hits.iter().map(|&r| p.rho[r as usize]));
            image.sort_unstable();
            require(image == self.cols[p.pi[v] as usize], GraphError::InvalidInput)?;
        }
        Ok(())
    }

    fn dependencies(&self, order: &[u16]) -> Vec<Vec<u16>> {
        let mut basis: BTreeMap<usize, (Vec<u64>, Vec<u64>)> = BTreeMap::new();
        let mut deps = Vec::new();
        for (j, &r) in order.iter().enumerate() {
            let mut x = vec![0u64; words(self.cols.len())];
            for &v in &self.rows[r as usize] {
                x[v as usize / 64] |= 1u64 << (v % 64);
            }
            let mut y = vec![0; words(order.len())];
            y[j / 64] |= 1u64 << (j % 64);
            loop {
                let pivot = x.iter().position(|&w| w != 0)
                    .map(|i| 64 * i + x[i].trailing_zeros() as usize);
                if let Some(p) = pivot {
                    if let Some((a, b)) = basis.get(&p) {
                        for (u, v) in x.iter_mut().zip(a) { *u ^= v; }
                        for (u, v) in y.iter_mut().zip(b) { *u ^= v; }
                    } else {
                        basis.insert(p, (x, y));
                        break;
                    }
                } else {
                    let mut d: Vec<_> = order.iter().enumerate()
                        .filter_map(|(i, &id)| bit(&y, i).then_some(id)).collect();
                    d.sort_unstable();
                    deps.push(d);
                    break;
                }
            }
        }
        deps
    }

    fn greedy(&self, order: &[u16]) -> Vec<u16> {
        let mut hits = vec![0u8; self.cols.len()];
        let mut keep = Vec::new();
        for &r in order {
            let row = &self.rows[r as usize];
            if !row.is_empty() && row.iter().all(|&v| hits[v as usize] < 2) {
                keep.push(r);
                for &v in row { hits[v as usize] += 1; }
            }
        }
        keep.sort_unstable();
        keep
    }

    fn shape(&self, mode: GraphMode, rows: Vec<u16>, expected: Option<(usize, usize)>) -> R<GraphPrep> {
        require(!rows.is_empty() && rows.len() <= 65535 && rows.windows(2).all(|w| w[0] < w[1]), GraphError::InvalidInput)?;
        let mut local = vec![NIL; self.rows.len()];
        for (i, &r) in rows.iter().enumerate() {
            *local.get_mut(r as usize).ok_or(GraphError::InvalidInput)? = i;
        }
        let mut edges = Vec::new();
        let mut boundary = false;
        let mut hits = Vec::new();
        for (v, col) in self.cols.iter().enumerate() {
            hits.clear();
            hits.extend(col.iter().map(|&r| local[r as usize]).filter(|&i| i != NIL));
            if hits.is_empty() { continue; }
            require(match mode {
                GraphMode::Dependency => hits.len() == 2,
                GraphMode::Boundary => hits.len() <= 2,
                GraphMode::Split => true,
            }, GraphError::InvalidInput)?;
            if hits.len() & 1 != 0 {
                boundary = true;
                hits.push(rows.len());
            }
            let pieces = u8::try_from(hits.len() / 2).map_err(|_| GraphError::Capacity)?;
            require(edges.len() + pieces as usize <= 65536, GraphError::Capacity)?;
            for (i, pair) in hits.chunks_exact(2).enumerate() {
                edges.push(Edge {
                    physical: v as u16, a: pair[0] as u16, b: pair[1] as u16,
                    piece: i as u8, pieces,
                });
            }
        }
        let n = rows.len() + usize::from(boundary);
        require(n <= 65535, GraphError::Capacity)?;
        if let Some(dim) = expected {
            require(dim == (n, edges.len()), GraphError::Cache)?;
        }
        let mut offsets = vec![0u32; n + 1];
        for e in &edges {
            offsets[e.a as usize + 1] += 1;
            offsets[e.b as usize + 1] += 1;
        }
        for i in 0..n { offsets[i + 1] += offsets[i]; }
        let mut cursor = offsets.clone();
        let mut incident = vec![0; edges.len() * 2];
        for (i, e) in edges.iter().enumerate() {
            for v in [e.a, e.b] {
                let k = &mut cursor[v as usize];
                incident[*k as usize] = i as u16;
                *k += 1;
            }
        }
        let mut table = filled(triangle(n)?, DISCONNECTED)?;
        let mut dist = vec![DISCONNECTED; n];
        let mut queue = vec![0; n];
        for r in 0..n {
            dist.fill(DISCONNECTED);
            dist[r] = 0;
            queue[0] = r;
            let (mut head, mut end) = (0, 1);
            while head < end {
                let v = queue[head];
                head += 1;
                for &e in &incident[offsets[v] as usize..offsets[v + 1] as usize] {
                    let u = edges[e as usize].other(v);
                    if dist[u] == DISCONNECTED {
                        dist[u] = dist[v] + 1;
                        queue[end] = u;
                        end += 1;
                    }
                }
            }
            if r + 1 < n {
                let k = index(n, r, r + 1);
                table[k..k + n - r - 1].copy_from_slice(&dist[r + 1..]);
            }
        }
        let minimal = mode == GraphMode::Dependency && self.dependencies(&rows).len() == 1;
        Ok(GraphPrep {
            mode, rows: rows.into(), edges: edges.into(), offsets: offsets.into(),
            incident: incident.into(), unit_metric: UnitMetric { vertices: n, triangle: table.into() }, minimal,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrepProfile { CompactOsg, IccHighRam }

#[derive(Clone, Copy, Debug)]
struct Action { parent: u32, generator: u16 }

#[derive(Clone, Debug)]
pub struct Bundle {
    members: Vec<(u32, u32)>,
    coverage: Vec<u32>,
    maximum: u32,
}

impl Bundle {
    pub fn members(&self) -> &[(u32, u32)] { &self.members }
    pub fn coverage(&self) -> &[u32] { &self.coverage }
    pub fn max_coverage(&self) -> u32 { self.maximum }
}

#[derive(Clone, Debug)]
pub struct GraphCatalog {
    sector: u8,
    m: usize,
    n: usize,
    digest: [u8; 32],
    generators: Vec<Permutation>,
    actions: Vec<Action>,
    shapes: Vec<GraphPrep>,
    bundles: Vec<Bundle>,
}

#[derive(Clone, Copy)]
pub struct GraphInstance<'a> {
    catalog: &'a GraphCatalog,
    shape: &'a GraphPrep,
    action: usize,
}

impl GraphCatalog {
    pub fn digest(&self) -> [u8; 32] { self.digest }
    pub fn shapes(&self) -> &[GraphPrep] { &self.shapes }
    pub fn bundles(&self) -> &[Bundle] { &self.bundles }
    pub fn action_count(&self) -> usize { self.actions.len() }

    pub fn instance(&self, shape: usize, action: usize) -> R<GraphInstance<'_>> {
        require(action < self.actions.len(), GraphError::InvalidInput)?;
        Ok(GraphInstance {
            catalog: self, shape: self.shapes.get(shape).ok_or(GraphError::InvalidInput)?, action,
        })
    }

    fn word(&self, mut action: usize, path: &mut Vec<u16>) {
        path.clear();
        while action != 0 {
            let a = self.actions[action];
            path.push(a.generator);
            action = a.parent as usize;
        }
    }

    fn image(&self, mut v: u16, path: &[u16], row: bool) -> u16 {
        for &g in path.iter().rev() {
            let p = &self.generators[g as usize];
            v = if row { p.rho[v as usize] } else { p.pi[v as usize] };
        }
        v
    }

    fn bundle(&self, members: Vec<(u32, u32)>) -> R<Bundle> {
        let mut coverage = vec![0u32; self.n];
        let mut path = Vec::new();
        for &(s, a) in &members {
            let instance = self.instance(s as usize, a as usize)?;
            self.word(a as usize, &mut path);
            for e in instance.shape.edges.iter().filter(|e| e.piece == 0) {
                let h = &mut coverage[self.image(e.physical, &path, false) as usize];
                *h = h.checked_add(1).ok_or(GraphError::Arithmetic)?;
            }
        }
        Ok(Bundle { maximum: coverage.iter().copied().max().unwrap_or(0), members, coverage })
    }

    pub fn add_bundle(&mut self, members: Vec<(u32, u32)>) -> R<usize> {
        let b = self.bundle(members)?;
        self.bundles.push(b);
        Ok(self.bundles.len() - 1)
    }

    pub fn distinct_supports(&self, bundle: usize) -> R<usize> {
        let mut distinct = BTreeSet::new();
        let mut path = Vec::new();
        for &(s, a) in self.bundles.get(bundle).ok_or(GraphError::InvalidInput)?.members() {
            self.word(a as usize, &mut path);
            let mut rows: Vec<_> = self.shapes[s as usize].rows.iter()
                .map(|&r| self.image(r, &path, true)).collect();
            rows.sort_unstable();
            distinct.insert(rows);
        }
        Ok(distinct.len())
    }

    pub fn orbit_ranges(&self, bundle: usize) -> R<Vec<(u32, u32)>> {
        let h = self.bundles.get(bundle).ok_or(GraphError::InvalidInput)?.coverage();
        let mut done = vec![false; self.n];
        let mut answer = Vec::new();
        let mut stack = Vec::new();
        for i in 0..self.n {
            if done[i] { continue; }
            let (mut lo, mut hi) = (h[i], h[i]);
            stack.push(i);
            done[i] = true;
            while let Some(j) = stack.pop() {
                lo = lo.min(h[j]);
                hi = hi.max(h[j]);
                for g in &self.generators {
                    let k = g.pi[j] as usize;
                    if !done[k] { done[k] = true; stack.push(k); }
                }
            }
            answer.push((lo, hi));
        }
        Ok(answer)
    }

    fn base(h: &Matrix, generators: Vec<Permutation>, action_limit: usize) -> R<(Self, bool)> {
        require(action_limit > 0 && action_limit <= u32::MAX as usize && generators.len() <= 65536, GraphError::Capacity)?;
        for g in &generators { h.verify(g)?; }
        let (m, n) = (h.rows.len(), h.cols.len());
        let id: Vec<u16> = (0..m).chain(0..n).map(|i| i as u16).collect();
        let mut known = BTreeSet::from([id.clone()]);
        let mut maps = vec![id];
        let mut actions = vec![Action { parent: u32::MAX, generator: u16::MAX }];
        let mut i = 0;
        let mut complete = true;
        'closure: while i < maps.len() {
            for (j, g) in generators.iter().enumerate() {
                let image: Vec<_> = maps[i][..m].iter().map(|&r| g.rho[r as usize])
                    .chain(maps[i][m..].iter().map(|&v| g.pi[v as usize])).collect();
                if !known.contains(&image) {
                    if maps.len() == action_limit { complete = false; break 'closure; }
                    known.insert(image.clone());
                    maps.push(image);
                    actions.push(Action { parent: i as u32, generator: j as u16 });
                }
            }
            i += 1;
        }
        Ok((Self { sector: h.sector, n, m, digest: h.digest, generators, actions, shapes: Vec::new(), bundles: Vec::new() }, complete))
    }

    pub fn prepare(
        sector: OrderedSector<'_>, generators: Vec<Permutation>,
        specs: &[(GraphMode, Vec<u16>)], action_limit: usize,
    ) -> R<Self> {
        let h = Matrix::new(sector)?;
        let (mut c, complete) = Self::base(&h, generators, action_limit)?;
        for (mode, rows) in specs {
            let shape = h.shape(*mode, rows.clone(), None)?;
            c.push_shape(shape, complete)?;
        }
        Ok(c)
    }

    fn push_shape(&mut self, shape: GraphPrep, complete: bool) -> R<()> {
        let id = self.shapes.len();
        self.shapes.push(shape);
        let members = (0..self.actions.len()).map(|a| (id as u32, a as u32)).collect();
        let b = self.bundle(members)?;
        if complete {
            let mut visible = vec![false; self.n];
            for e in self.shapes[id].edges() { visible[e.physical as usize] = true; }
            let mut seen = vec![false; self.n];
            let mut orbit = Vec::new();
            for i in 0..self.n {
                if seen[i] { continue; }
                orbit.clear();
                orbit.push(i);
                seen[i] = true;
                let mut j = 0;
                while j < orbit.len() {
                    for g in &self.generators {
                        let k = g.pi[orbit[j]] as usize;
                        if !seen[k] { seen[k] = true; orbit.push(k); }
                    }
                    j += 1;
                }
                let total = self.actions.len() as u64 * orbit.iter().filter(|&&k| visible[k]).count() as u64;
                require(orbit.iter().all(|&k| u64::from(b.coverage[k]) * orbit.len() as u64 == total), GraphError::Certificate)?;
            }
        }
        self.bundles.push(b);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct MiningOptions {
    pub shapes: usize,
    pub actions: usize,
    pub rotations: usize,
    pub pair_xors: usize,
    pub fiber_size: Option<usize>,
    pub profile: PrepProfile,
}

impl Default for MiningOptions {
    fn default() -> Self {
        Self { shapes: 8, actions: 4096, rotations: 2, pair_xors: 128, fiber_size: None, profile: PrepProfile::CompactOsg }
    }
}

pub fn mine_graphs(sector: OrderedSector<'_>, generators: Vec<Permutation>, opt: &MiningOptions) -> R<GraphCatalog> {
    let h = Matrix::new(sector)?;
    let (mut c, complete) = GraphCatalog::base(&h, generators, opt.actions)?;
    let canonical: Vec<_> = (0..c.m).map(|i| i as u16).collect();
    let mut sets = BTreeSet::new();
    let original = h.dependencies(&canonical);
    for d in &original { sets.insert(d.clone()); }
    let mut count = 0;
    'pairs: for (i, a) in original.iter().enumerate() {
        let a: BTreeSet<_> = a.iter().copied().collect();
        for b in &original[..i] {
            if count >= opt.pair_xors { break 'pairs; }
            count += 1;
            let b = b.iter().copied().collect();
            sets.insert(a.symmetric_difference(&b).copied().collect());
        }
    }
    let mut order = canonical.clone();
    order.reverse();
    sets.extend(h.dependencies(&order));
    order.clone_from(&canonical);
    for _ in 0..opt.rotations.min(c.m.saturating_sub(1)) {
        order.rotate_left(1);
        sets.extend(h.dependencies(&order));
    }
    let mut candidates = BTreeMap::new();
    let mut consider = |rows: Vec<u16>, proposed: GraphMode| {
        if rows.is_empty() || rows.len() > 65535 { return; }
        let mut hits = vec![0u32; c.n];
        for &r in &rows {
            for &v in &h.rows[r as usize] { hits[v as usize] += 1; }
        }
        let mode = if hits.iter().any(|&d| d > 2) { GraphMode::Split } else { proposed };
        let boundary = hits.iter().any(|d| d & 1 != 0);
        let vertices = rows.len() + usize::from(boundary);
        if vertices > 65535 || hits.iter().any(|&d| d > 510)
            || hits.iter().map(|&d| u64::from((d + 1) / 2)).sum::<u64>() > 65536 { return; }
        let visible: Vec<_> = (0..c.n).filter(|&i| hits[i] != 0).collect();
        candidates.insert((mode, rows), (visible, vertices));
    };
    for d in sets { consider(d, GraphMode::Dependency); }
    consider(h.greedy(&canonical), GraphMode::Boundary);
    if let Some(f) = opt.fiber_size {
        require(f != 0 && c.m % f == 0, GraphError::InvalidInput)?;
        order.sort_by_key(|&r| (r as usize % f, r as usize / f));
        consider(h.greedy(&order), GraphMode::Boundary);
    }
    for (r, row) in h.rows.iter().enumerate() {
        if !row.is_empty() { consider(vec![r as u16], GraphMode::Boundary); break; }
    }
    let mut covered = vec![false; c.n];
    let mut path = Vec::new();
    let limit = if opt.profile == PrepProfile::CompactOsg { opt.shapes.min(8) } else { opt.shapes };
    while c.shapes.len() < limit {
        let key = candidates.iter().min_by_key(|((mode, rows), (vis, vertices))| {
            (*mode, usize::MAX - vis.len(), usize::MAX - vis.iter().filter(|&&v| !covered[v]).count(), *vertices, rows.as_slice())
        }).map(|(k, _)| k.clone());
        let Some((mode, rows)) = key else { break };
        candidates.remove(&(mode, rows.clone()));
        if opt.profile == PrepProfile::CompactOsg {
            // A triangle alone can rule out an oversized candidate before BFS.
            if triangle(rows.len())? > COMPACT_BYTES / 2 { continue; }
        }
        let shape = h.shape(mode, rows.clone(), None)?;
        c.push_shape(shape, complete)?;
        if opt.profile == PrepProfile::CompactOsg && encoded_size(&c)? + SECTION_TAG.len() > COMPACT_BYTES {
            c.shapes.pop();
            c.bundles.pop();
            continue;
        }
        for (v, &cov) in c.bundles.last().ok_or(GraphError::Certificate)?.coverage.iter().enumerate() {
            covered[v] |= cov != 0;
        }
        for a in 0..c.actions.len() {
            c.word(a, &mut path);
            let mut image: Vec<_> = rows.iter().map(|&r| c.image(r, &path, true)).collect();
            image.sort_unstable();
            candidates.remove(&(mode, image.clone()));
            if mode == GraphMode::Dependency { candidates.remove(&(GraphMode::Boundary, image)); }
        }
    }
    Ok(c)
}

/// Infer row images from column permutations, including matrices with duplicate rows.
pub fn from_csr(code: &crate::csr::CsrCode) -> R<GraphCatalog> {
    from_csr_for_sector(code, 0)
}

/// Sector-tagged `CsrCode` catalog builder (`css_side`: `0 = H_X`, `1 = H_Z`, `#75`).
pub fn from_csr_for_sector(code: &crate::csr::CsrCode, css_side: u8) -> R<GraphCatalog> {
    require(css_side < 2 && code.n <= 65536 && code.m <= 65536, GraphError::Capacity)?;
    let rows: Vec<_> = (0..code.m).map(|r| code.hr(r).to_vec()).collect();
    let sector = OrderedSector {
        sector: css_side, n_cols: code.n, rows: &rows, source_rows: &[], source_columns: &[], column_blocks: &[],
    };
    let h = Matrix::new(sector)?;
    let mut lookup = BTreeMap::<Vec<u16>, Vec<u16>>::new();
    for (r, row) in h.rows.iter().enumerate() {
        lookup.entry(row.clone()).or_default().push(r as u16);
    }
    let mut generators = Vec::new();
    let mut propose = |pi: Vec<u16>| {
        let mut buckets = lookup.clone();
        let mut rho = vec![0; code.m];
        for (r, row) in h.rows.iter().enumerate().rev() {
            let mut image: Vec<_> = row.iter().map(|&v| pi[v as usize]).collect();
            image.sort_unstable();
            let Some(id) = buckets.get_mut(&image).and_then(Vec::pop) else { return false };
            rho[r] = id;
        }
        let p = Permutation { rho, pi };
        if h.verify(&p).is_err() { return false; }
        if !generators.iter().any(|g: &Permutation| g.pi == p.pi && g.rho == p.rho) {
            generators.push(p);
        }
        true
    };
    for p in &code.generators {
        if p.len() == code.n && p.iter().all(|&v| v < code.n) {
            propose(p.iter().map(|&v| v as u16).collect());
        }
    }
    let mut opt = MiningOptions::default();
    // Test block-cyclic coordinate shifts, starting with the largest fiber.
    for f in (2..=code.m.min(code.n)).rev() {
        if code.m % f == 0 && code.n % f == 0 {
            let pi = (0..code.n).map(|i| (i / f * f + (i % f + 1) % f) as u16).collect();
            if propose(pi) {
                opt.fiber_size = Some(f);
                break;
            }
        }
    }
    mine_graphs(sector, generators, &opt)
}

pub struct Residual<'a> {
    pub odd_rows: &'a [u64],
    pub eligible: &'a [u64],
}

#[derive(Clone, Copy)]
pub enum ColumnPrice<'a> { Unit, Allocated(&'a [u16]) }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JoinResult { Exact(u64), Unreachable, AboveBudget { lower_bound: u64 } }

pub struct GapPrices<'a> {
    pub gap: u64,
    pub reduced_cost: &'a [u16],
}

enum Distances { Small(Vec<u16>), Wide(Vec<u32>) }

impl Distances {
    fn put(&mut self, i: usize, d: u32) -> R<()> {
        match self {
            Self::Small(a) => a[i] = u16::try_from(d).map_err(|_| GraphError::Capacity)?,
            Self::Wide(a) => a[i] = d,
        }
        Ok(())
    }

    fn get(&self, n: usize, a: usize, b: usize) -> u32 {
        let k = index(n, a, b);
        match self { Self::Small(v) => v[k] as u32, Self::Wide(v) => v[k] }
    }

    fn bytes(&self) -> usize {
        match self { Self::Small(v) => v.capacity() * 2, Self::Wide(v) => v.capacity() * 4 }
    }
}

#[derive(Clone, Copy, Default)]
struct Arc { a: usize, b: usize }

impl Arc {
    fn rev(self) -> Self { Self { a: self.b, b: self.a } }
}

#[derive(Clone, Copy)]
struct Flower {
    parent: usize,
    first: usize,
    base: usize,
    size: usize,
    next: usize,
    prev: usize,
    out: Arc,
    dual: i64,
    label: u8,
    entry: Arc,
}

impl Flower {
    fn empty() -> Self {
        Self {
            parent: NIL, first: NIL, base: NIL, size: 0, next: NIL, prev: NIL,
            out: Arc::default(), dual: 0, label: 0, entry: Arc { a: NIL, b: NIL },
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Frame {
    blossom: usize,
    start: usize,
    current: usize,
    forward: bool,
}

struct Matching {
    nodes: Vec<Flower>,
    top: Vec<usize>,
    mate: Vec<usize>,
    mark: Vec<bool>,
    frames: Vec<Frame>,
    n: usize,
    k: i64,
}

impl Matching {
    fn new(n: usize) -> R<Self> {
        Ok(Self {
            nodes: filled(2 * n, Flower::empty())?, top: filled(n, 0)?, mate: filled(n, NIL)?,
            mark: filled(2 * n, false)?, frames: filled(n, Frame::default())?, n: 0, k: 0,
        })
    }

    fn bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<Flower>() + (self.top.capacity() + self.mate.capacity()) * size_of::<usize>()
            + self.mark.capacity() * size_of::<bool>() + self.frames.capacity() * size_of::<Frame>()
    }

    fn slack(&self, d: &Distances, v: usize, w: usize) -> i64 {
        self.nodes[v].dual + self.nodes[w].dual - 2 * (self.k - i64::from(d.get(self.n, v, w)))
    }

    fn objective(&self) -> i128 {
        self.nodes[..2 * self.n].iter().enumerate().map(|(i, b)| {
            let coefficient = if i < self.n { 1 } else { b.size.saturating_sub(1) / 2 };
            coefficient as i128 * i128::from(b.dual)
        }).sum()
    }

    fn verify(&mut self, d: &Distances, perfect: bool) -> R<()> {
        let n = self.n;
        // Independently check the leaf multiplicity and odd cardinality used
        // as each dual coefficient. Parent chains must terminate.
        for i in 0..2 * n {
            let b = self.nodes[i];
            require(b.dual >= 0, GraphError::Certificate)?;
            if i < n { require(b.size == 1, GraphError::Certificate)?; }
            if i >= n && b.size != 0 {
                require(b.size >= 3 && b.size & 1 == 1 && b.first < 2 * n, GraphError::Certificate)?;
                let mut child = b.first;
                let (mut sum, mut count) = (0, 0);
                loop {
                    let x = self.nodes[child];
                    require(x.parent == i && x.size > 0 && x.size < b.size && x.next < 2 * n, GraphError::Certificate)?;
                    sum += x.size;
                    count += 1;
                    require(count <= n && self.nodes[x.next].prev == child, GraphError::Certificate)?;
                    child = x.next;
                    if child == b.first { break; }
                }
                require(count >= 3 && count & 1 == 1 && sum == b.size, GraphError::Certificate)?;
            }
            if b.size != 0 && b.parent != NIL {
                let p = self.nodes.get(b.parent).ok_or(GraphError::Certificate)?;
                require(p.size > b.size && p.size <= n, GraphError::Certificate)?;
            }
        }
        let mut profit2 = 0i128;
        for v in 0..n {
            self.mark[..2 * n].fill(false);
            let mut x = self.nodes[v].parent;
            while x != NIL {
                self.mark[x] = true;
                x = self.nodes[x].parent;
            }
            for w in v + 1..n {
                let mut s = self.slack(d, v, w);
                let mut y = self.nodes[w].parent;
                while y != NIL {
                    if self.mark[y] { s += self.nodes[y].dual; }
                    y = self.nodes[y].parent;
                }
                require(s >= 0, GraphError::Certificate)?;
            }
            if perfect {
                let w = self.mate[v];
                require(w < n && w != v && self.mate[w] == v, GraphError::Certificate)?;
                profit2 += i128::from(self.k - i64::from(d.get(n, v, w)));
            }
        }
        if perfect { require(profit2 == self.objective(), GraphError::Certificate)?; }
        Ok(())
    }

    fn root(&self, mut x: usize) -> usize {
        while self.nodes[x].parent != NIL { x = self.nodes[x].parent; }
        x
    }

    fn pred(&self, b: usize) -> usize {
        let v = self.nodes[b].entry.a;
        if v == NIL { NIL } else { self.top[v] }
    }

    fn ancestor(&mut self, mut b: usize, mut c: usize) -> usize {
        self.mark[..2 * self.n].fill(false);
        while b != NIL { self.mark[b] = true; b = self.pred(b); }
        while c != NIL && !self.mark[c] { c = self.pred(c); }
        c
    }

    fn link(&mut self, a: usize, b: usize, edge: Arc) {
        self.nodes[a].next = b;
        self.nodes[a].out = edge;
        self.nodes[b].prev = a;
    }

    fn contract(&mut self, base: usize, e: Arc) -> R<()> {
        let id = (self.n..2 * self.n).find(|&i| self.nodes[i].size == 0).ok_or(GraphError::Capacity)?;
        let (mut a, mut b) = (self.top[e.a], self.top[e.b]);
        self.link(a, b, e);
        while a != base {
            let p = self.pred(a);
            require(p != NIL, GraphError::Certificate)?;
            self.link(p, a, self.nodes[a].entry);
            a = p;
        }
        while b != base {
            let p = self.pred(b);
            require(p != NIL, GraphError::Certificate)?;
            self.link(b, p, self.nodes[b].entry.rev());
            b = p;
        }
        let mut flower = Flower::empty();
        flower.first = base;
        flower.base = self.nodes[base].base;
        flower.entry = self.nodes[base].entry;
        flower.label = 1;
        let mut c = base;
        loop {
            self.nodes[c].parent = id;
            flower.size += self.nodes[c].size;
            c = self.nodes[c].next;
            if c == base { break; }
        }
        self.nodes[id] = flower;
        for v in 0..self.n {
            if self.nodes[self.top[v]].parent == id { self.top[v] = id; }
        }
        Ok(())
    }

    fn direction(&self, b: usize, child: usize) -> bool {
        let mut c = self.nodes[b].first;
        let mut odd = false;
        while c != child { c = self.nodes[c].next; odd = !odd; }
        odd
    }

    fn step(&self, c: usize, forward: bool) -> (usize, Arc) {
        if forward { (self.nodes[c].next, self.nodes[c].out) } else {
            let p = self.nodes[c].prev;
            (p, self.nodes[p].out.rev())
        }
    }

    fn expand(&mut self, b: usize) {
        let entry = self.nodes[b].entry;
        let first = self.nodes[b].first;
        let mut c = first;
        loop {
            self.nodes[c].parent = NIL;
            self.nodes[c].label = 0;
            c = self.nodes[c].next;
            if c == first { break; }
        }
        for v in 0..self.n {
            if self.top[v] == b { self.top[v] = self.root(v); }
        }
        c = self.top[entry.b];
        let forward = self.direction(b, c);
        let mut edge = entry;
        loop {
            self.nodes[c].label = 2;
            self.nodes[c].entry = edge;
            if c == first { break; }
            let (s, matched) = self.step(c, forward);
            self.nodes[s].label = 1;
            self.nodes[s].entry = matched;
            (c, edge) = self.step(s, forward);
        }
        // Rescanning the clique rediscovers every tight entry into children
        // off this path, including entries formerly hidden inside the T set.
        self.nodes[b] = Flower::empty();
    }

    fn frame(&self, b: usize, v: usize) -> Frame {
        let mut child = v;
        while self.nodes[child].parent != b { child = self.nodes[child].parent; }
        Frame { blossom: b, start: child, current: child, forward: self.direction(b, child) }
    }

    fn rotate(&mut self, mut b: usize, mut v: usize) {
        // Descend into the entry child, then flip alternate links around the
        // odd cycle. Frames hold the suspended traversal of each ancestor.
        let mut depth = 0;
        loop {
            while b >= self.n {
                let f = self.frame(b, v);
                self.frames[depth] = f;
                depth += 1;
                b = f.start;
            }
            loop {
                if depth == 0 { return; }
                let f = self.frames[depth - 1];
                let base = self.nodes[f.blossom].first;
                if f.current == base {
                    self.nodes[f.blossom].first = f.start;
                    self.nodes[f.blossom].base = self.nodes[f.start].base;
                    depth -= 1;
                    continue;
                }
                let (first, _) = self.step(f.current, f.forward);
                let (second, join) = self.step(first, f.forward);
                self.frames[depth - 1].current = second;
                self.mate[join.a] = join.b;
                self.mate[join.b] = join.a;
                // Process the two child rotations independently. The second
                // frame can suspend while the first child is being rerooted.
                if second >= self.n {
                    let mut inner = second;
                    while inner >= self.n {
                        let g = self.frame(inner, join.b);
                        self.frames[depth] = g;
                        depth += 1;
                        inner = g.start;
                    }
                }
                b = first;
                v = join.a;
                break;
            }
        }
    }

    fn augment_side(&mut self, mut s: usize, mut j: usize) {
        loop {
            let b = self.top[s];
            self.rotate(b, s);
            self.mate[s] = j;
            let t = self.nodes[b].entry.a;
            if t == NIL { break; }
            let inner = self.top[t];
            let e = self.nodes[inner].entry;
            s = e.a;
            j = e.b;
            self.rotate(inner, j);
            self.mate[j] = s;
        }
    }

    fn cutoff(&mut self, d: &Distances, gap: Option<u64>) -> R<Option<JoinResult>> {
        if let Some(g) = gap {
            let lb2 = self.n as i128 * i128::from(self.k) - self.objective();
            if lb2 > 2 * i128::from(g) {
                self.verify(d, false)?;
                let lb = u64::try_from((lb2 + 1) / 2).map_err(|_| GraphError::Arithmetic)?;
                return Ok(Some(JoinResult::AboveBudget { lower_bound: lb }));
            }
        }
        Ok(None)
    }

    fn solve(&mut self, d: &Distances, n: usize, gap: Option<u64>) -> R<JoinResult> {
        require(n > 0 && n & 1 == 0 && n <= self.top.len(), GraphError::Capacity)?;
        self.n = n;
        let (mut lo, mut hi) = (INF, 0);
        for i in 0..n {
            for j in i + 1..n {
                let x = d.get(n, i, j);
                lo = lo.min(x);
                hi = hi.max(x);
            }
        }
        self.k = i64::from(hi) + 1;
        self.nodes[..2 * n].fill(Flower::empty());
        self.mate[..n].fill(NIL);
        for i in 0..n {
            self.top[i] = i;
            self.nodes[i].size = 1;
            self.nodes[i].base = i;
            self.nodes[i].dual = self.k - i64::from(lo);
        }
        if let Some(r) = self.cutoff(d, gap)? { return Ok(r); }
        for _ in 0..n / 2 {
            for b in &mut self.nodes[..2 * n] { b.label = 0; }
            for v in 0..n {
                if self.mate[v] == NIL {
                    let b = self.top[v];
                    self.nodes[b].label = 1;
                    self.nodes[b].entry = Arc { a: NIL, b: v };
                }
            }
            'forest: loop {
                let mut delta = i64::MAX;
                let mut expansion = NIL;
                for i in 0..2 * n {
                    let b = self.nodes[i];
                    if i < n { delta = delta.min(b.dual); }
                }
                for i in n..2 * n {
                    let b = self.nodes[i];
                    if b.parent == NIL && b.label == 2 && b.size > 0 {
                        require(b.dual % 2 == 0, GraphError::Certificate)?;
                        if b.dual / 2 <= delta { delta = b.dual / 2; expansion = i; }
                    }
                }
                for v in 0..n {
                    let a = self.top[v];
                    if self.nodes[a].label != 1 { continue; }
                    for w in 0..n {
                        let b = self.top[w];
                        if a == b || self.nodes[b].label == 2 { continue; }
                        let s = self.slack(d, v, w);
                        require(s >= 0, GraphError::Certificate)?;
                        let outer = self.nodes[b].label == 1;
                        if s != 0 {
                            if outer { require(s & 1 == 0, GraphError::Certificate)?; }
                            delta = delta.min(if outer { s / 2 } else { s });
                            continue;
                        }
                        let edge = Arc { a: v, b: w };
                        if outer {
                            let base = self.ancestor(a, b);
                            if base == NIL {
                                self.augment_side(v, w);
                                self.augment_side(w, v);
                                break 'forest;
                            }
                            self.contract(base, edge)?;
                        } else {
                            self.nodes[b].label = 2;
                            self.nodes[b].entry = edge;
                            let u = self.nodes[b].base;
                            let mate = self.mate[u];
                            require(mate < n, GraphError::Certificate)?;
                            let next = self.top[mate];
                            self.nodes[next].label = 1;
                            self.nodes[next].entry = Arc { a: u, b: mate };
                        }
                        continue 'forest;
                    }
                }
                if delta == 0 {
                    require(expansion != NIL && self.nodes[expansion].dual == 0, GraphError::Certificate)?;
                    self.expand(expansion);
                    continue;
                }
                require(delta > 0 && delta != i64::MAX, GraphError::Certificate)?;
                for i in 0..n {
                    match self.nodes[self.top[i]].label {
                        1 => self.nodes[i].dual -= delta,
                        2 => self.nodes[i].dual += delta,
                        _ => {}
                    }
                }
                for b in &mut self.nodes[n..2 * n] {
                    if b.size != 0 && b.parent == NIL {
                        match b.label {
                            1 => b.dual += 2 * delta,
                            2 => b.dual -= 2 * delta,
                            _ => {}
                        }
                    }
                }
                if let Some(r) = self.cutoff(d, gap)? { return Ok(r); }
            }
        }
        self.verify(d, true)?;
        let total = (0..n).filter(|&v| v < self.mate[v])
            .map(|v| u64::from(d.get(n, v, self.mate[v]))).sum();
        Ok(JoinResult::Exact(total))
    }
}

struct Heap {
    items: Vec<usize>,
    pos: Vec<usize>,
    len: usize,
}

impl Heap {
    fn reset(&mut self, n: usize) {
        self.len = 0;
        self.pos[..n].fill(NIL);
    }

    fn push(&mut self, v: usize, d: &[u32]) {
        let mut k = self.pos[v];
        if k == NIL { k = self.len; self.len += 1; }
        while k > 0 {
            let parent = (k - 1) / 2;
            let u = self.items[parent];
            if d[u] <= d[v] { break; }
            self.items[k] = u;
            self.pos[u] = k;
            k = parent;
        }
        self.items[k] = v;
        self.pos[v] = k;
    }

    fn pop(&mut self, d: &[u32]) -> usize {
        let v = self.items[0];
        self.len -= 1;
        let last = self.items[self.len];
        self.pos[v] = NIL;
        if self.len > 0 {
            let mut k = 0;
            while 2 * k + 1 < self.len {
                let mut j = 2 * k + 1;
                if j + 1 < self.len && d[self.items[j + 1]] < d[self.items[j]] { j += 1; }
                let u = self.items[j];
                if d[last] <= d[u] { break; }
                self.items[k] = u;
                self.pos[u] = k;
                k = j;
            }
            self.items[k] = last;
            self.pos[last] = k;
        }
        v
    }
}

pub struct GraphScratch {
    component: Vec<usize>,
    stack: Vec<usize>,
    terminals: Vec<usize>,
    ends: Vec<usize>,
    ordinal: Vec<usize>,
    dist: Vec<u32>,
    heap: Heap,
    costs: Vec<u32>,
    path: Vec<u16>,
    metric: Distances,
    dp: Vec<u64>,
    blossom: Matching,
    max_price: u16,
}

impl GraphScratch {
    pub fn new(c: &GraphCatalog, max_price: u16) -> R<Self> {
        let v = c.shapes.iter().map(GraphPrep::vertices).max().unwrap_or(0);
        let e = c.shapes.iter().map(|s| s.edges.len()).max().unwrap_or(0);
        let t = triangle(v)?;
        let metric = if v.saturating_sub(1) as u64 * u64::from(max_price) <= 65535 {
            Distances::Small(filled(t, 0)?)
        } else { Distances::Wide(filled(t, 0)?) };
        let mut path = filled(c.actions.len().saturating_sub(1), 0)?;
        path.clear();
        Ok(Self {
            component: filled(v, NIL)?, stack: filled(v, 0)?, terminals: filled(v, 0)?,
            ends: filled(v, 0)?, ordinal: filled(v, NIL)?, dist: filled(v, INF)?,
            heap: Heap { items: filled(v, 0)?, pos: filled(v, NIL)?, len: 0 },
            costs: filled(e, INF)?, path, metric, dp: filled(65536, 0)?,
            blossom: Matching::new(v)?, max_price,
        })
    }

    pub fn scratch_bytes(&self) -> usize {
        size_of::<Self>() + (self.component.capacity() + self.stack.capacity() + self.terminals.capacity()
            + self.ends.capacity() + self.ordinal.capacity() + self.heap.items.capacity() + self.heap.pos.capacity())
            * size_of::<usize>() + (self.dist.capacity() + self.costs.capacity()) * 4
            + self.path.capacity() * 2 + self.metric.bytes() + self.dp.capacity() * 8 + self.blossom.bytes()
    }
}

fn matching_dp(d: &Distances, n: usize, dp: &mut [u64]) -> u64 {
    dp[0] = 0;
    for mask in 1usize..1usize << n {
        if mask.count_ones() & 1 != 0 { continue; }
        let a = mask.trailing_zeros() as usize;
        let rest = mask & (mask - 1);
        let mut bits = rest;
        let mut best = u64::MAX;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            best = best.min(u64::from(d.get(n, a, b)) + dp[rest ^ (1 << b)]);
            bits &= bits - 1;
        }
        dp[mask] = best;
    }
    dp[(1 << n) - 1]
}

fn budget(value: u64, cutoff: Option<u64>) -> JoinResult {
    if cutoff.is_some_and(|g| value > g) {
        JoinResult::AboveBudget { lower_bound: value }
    } else { JoinResult::Exact(value) }
}

/// Outcome of `live_t_join_bounded`: distinguishes an exact result from a sound partial lower
/// bound when one or more oversized components (`|T| > max_terminals`) were skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundedJoinResult {
    Exact(JoinResult),
    PartialLowerBound(u64),
}

pub fn live_t_join(
    graph: GraphInstance<'_>, node: &Residual<'_>, price: ColumnPrice<'_>,
    cutoff: Option<u64>, work: &mut GraphScratch,
) -> R<JoinResult> {
    match live_t_join_bounded(graph, node, price, cutoff, usize::MAX, work)? {
        BoundedJoinResult::Exact(r) => Ok(r),
        BoundedJoinResult::PartialLowerBound(lb) => Ok(JoinResult::Exact(lb)),
    }
}

/// Exact `live_t_join` variant skipping any connected component with `|T| > max_terminals`
/// BEFORE running Dijkstra/Blossom (`#90`: strictly gate Blossom `|T| > 16` to top plies `wt <= 5`).
/// Returns `BoundedJoinResult::PartialLowerBound(lb)` whenever any component was skipped so
/// callers never misread a partial lower bound as an exact optimum.
pub fn live_t_join_bounded(
    graph: GraphInstance<'_>, node: &Residual<'_>, price: ColumnPrice<'_>,
    cutoff: Option<u64>, max_terminals: usize, work: &mut GraphScratch,
) -> R<BoundedJoinResult> {
    let c = graph.catalog;
    let shape = graph.shape;
    let n = shape.vertices();
    require(node.odd_rows.len() >= words(c.m) && node.eligible.len() >= words(c.n), GraphError::InvalidInput)?;
    if let ColumnPrice::Allocated(p) = price { require(p.len() == c.n, GraphError::InvalidInput)?; }
    let w = work;
    require(n <= w.component.len() && shape.edges.len() <= w.costs.len()
        && graph.action <= w.path.capacity(), GraphError::Capacity)?;
    c.word(graph.action, &mut w.path);
    let mut odd = 0;
    for (i, &r) in shape.rows.iter().enumerate() {
        let on = bit(node.odd_rows, c.image(r, &w.path, true) as usize);
        w.ordinal[i] = if on { 0 } else { NIL };
        odd += usize::from(on);
    }
    if n > shape.rows.len() { w.ordinal[n - 1] = if odd & 1 != 0 { 0 } else { NIL }; }
    let mut physical = 0;
    for (i, &e) in shape.edges.iter().enumerate() {
        if e.piece == 0 { physical = c.image(e.physical, &w.path, false) as usize; }
        w.costs[i] = if bit(node.eligible, physical) {
            let p = match price { ColumnPrice::Unit => 1, ColumnPrice::Allocated(prices) => prices[physical] };
            let k = u16::from(e.pieces);
            let cost = p / k + u16::from(u16::from(e.piece) < p % k);
            require(cost <= w.max_price, GraphError::Capacity)?;
            u32::from(cost)
        } else { INF };
    }
    w.component[..n].fill(NIL);
    let (mut count, mut groups) = (0, 0);
    for root in 0..n {
        if w.component[root] != NIL { continue; }
        let start = count;
        w.stack[0] = root;
        w.component[root] = root;
        let mut size = 1;
        while size != 0 {
            size -= 1;
            let v = w.stack[size];
            if w.ordinal[v] != NIL {
                w.ordinal[v] = count - start;
                w.terminals[count] = v;
                count += 1;
            }
            for &eid in shape.adjacency(v) {
                let i = eid as usize;
                if w.costs[i] == INF { continue; }
                let u = shape.edges[i].other(v);
                if w.component[u] == NIL {
                    w.component[u] = root;
                    w.stack[size] = u;
                    size += 1;
                }
            }
        }
        if (count - start) & 1 != 0 { return Ok(BoundedJoinResult::Exact(JoinResult::Unreachable)); }
        if count > start { w.ends[groups] = count; groups += 1; }
    }
    let mut sum = 0u64;
    let mut start = 0;
    let mut skipped_any = false;
    for group in 0..groups {
        let end = w.ends[group];
        let t = end - start;
        if t > max_terminals {
            skipped_any = true;
            start = end;
            continue;
        }
        for a in 0..t - 1 {
            let source = w.terminals[start + a];
            w.heap.reset(n);
            w.dist[..n].fill(INF);
            w.dist[source] = 0;
            w.heap.push(source, &w.dist);
            let mut left = t - a - 1;
            while left != 0 {
                require(w.heap.len != 0, GraphError::Certificate)?;
                let v = w.heap.pop(&w.dist);
                let b = w.ordinal[v];
                if b != NIL && b > a {
                    w.metric.put(index(t, a, b), w.dist[v])?;
                    left -= 1;
                    if left == 0 { break; }
                }
                for &eid in shape.adjacency(v) {
                    let i = eid as usize;
                    if w.costs[i] == INF { continue; }
                    let u = shape.edges[i].other(v);
                    let candidate = w.dist[v].checked_add(w.costs[i]).ok_or(GraphError::Arithmetic)?;
                    if candidate < w.dist[u] {
                        w.dist[u] = candidate;
                        w.heap.push(u, &w.dist);
                    }
                }
            }
        }
        let remaining = cutoff.map(|g| g - sum);
        let result = if t <= 16 {
            JoinResult::Exact(matching_dp(&w.metric, t, &mut w.dp))
        } else { w.blossom.solve(&w.metric, t, remaining)? };
        match result {
            JoinResult::Exact(b) => sum = sum.checked_add(b).ok_or(GraphError::Arithmetic)?,
            JoinResult::AboveBudget { lower_bound } => return Ok(BoundedJoinResult::Exact(JoinResult::AboveBudget {
                lower_bound: sum.checked_add(lower_bound).ok_or(GraphError::Arithmetic)?,
            })),
            JoinResult::Unreachable => return Err(GraphError::Certificate),
        }
        if cutoff.is_some_and(|g| sum > g) {
            return Ok(BoundedJoinResult::Exact(budget(sum, cutoff)));
        }
        start = end;
    }
    if skipped_any {
        Ok(BoundedJoinResult::PartialLowerBound(sum))
    } else {
        Ok(BoundedJoinResult::Exact(JoinResult::Exact(sum)))
    }
}

fn ceiling(value: u128, denominator: u32) -> R<u64> {
    if denominator == 0 { require(value == 0, GraphError::Certificate)?; return Ok(0); }
    let c = u128::from(denominator);
    u64::try_from(value / c + u128::from(value % c != 0)).map_err(|_| GraphError::Arithmetic)
}

pub fn bundle_t_join(
    catalog: &GraphCatalog, bundle: usize, node: &Residual<'_>, price: ColumnPrice<'_>,
    cutoff: Option<u64>, work: &mut GraphScratch,
) -> R<JoinResult> {
    let b = catalog.bundles.get(bundle).ok_or(GraphError::InvalidInput)?;
    let limit = cutoff.map(|g| u128::from(g) * u128::from(b.maximum));
    let mut raw = 0u128;
    for &(s, a) in &b.members {
        let cap = limit.and_then(|g| u64::try_from(g - raw).ok());
        let term = live_t_join(catalog.instance(s as usize, a as usize)?, node, price, cap, work)?;
        let value = match term {
            JoinResult::Unreachable => return Ok(term),
            JoinResult::AboveBudget { lower_bound } => lower_bound,
            JoinResult::Exact(value) => value,
        };
        raw = raw.checked_add(u128::from(value)).ok_or(GraphError::Arithmetic)?;
        if limit.is_some_and(|g| raw > g) {
            return Ok(JoinResult::AboveBudget { lower_bound: ceiling(raw, b.maximum)? });
        }
    }
    Ok(JoinResult::Exact(ceiling(raw, b.maximum)?))
}

#[derive(Clone, Debug)]
pub struct D16Prices {
    gap: u64,
    remaining: Vec<u16>,
}

impl D16Prices {
    pub fn new(q: u64, budget: u64, d: u64, prices: &[u16]) -> R<Option<Self>> {
        let total = u128::from(q) * u128::from(budget);
        if u128::from(d) > total { return Ok(None); }
        let gap = u64::try_from(total - u128::from(d)).map_err(|_| GraphError::Arithmetic)?;
        Ok(Some(Self { gap, remaining: prices.to_vec() }))
    }

    pub fn for_coker(&self) -> GapPrices<'_> {
        GapPrices { gap: self.gap, reduced_cost: &self.remaining }
    }

    fn check(&self, prices: &[u16], node: &Residual<'_>, n: usize) -> R<()> {
        require(n == prices.len() && n == self.remaining.len() && node.eligible.len() >= words(n), GraphError::InvalidInput)?;
        require(prices.iter().enumerate().all(|(i, &v)| !bit(node.eligible, i) || v <= self.remaining[i]), GraphError::InvalidInput)
    }

    fn commit(&mut self, result: JoinResult, c: &[u16], node: &Residual<'_>) -> JoinResult {
        if let JoinResult::Exact(value) = result {
            if value > self.gap { return JoinResult::AboveBudget { lower_bound: value }; }
            self.gap -= value;
            for (i, (d, p)) in self.remaining.iter_mut().zip(c).enumerate() {
                if bit(node.eligible, i) { *d -= p; }
            }
        }
        result
    }

    pub fn spend_graph(&mut self, graph: GraphInstance<'_>, node: &Residual<'_>, allocation: &[u16], w: &mut GraphScratch) -> R<JoinResult> {
        self.check(allocation, node, graph.catalog.n)?;
        let r = live_t_join(graph, node, ColumnPrice::Allocated(allocation), Some(self.gap), w)?;
        Ok(self.commit(r, allocation, node))
    }

    pub fn spend_bundle(&mut self, c: &GraphCatalog, id: usize, node: &Residual<'_>, allocation: &[u16], w: &mut GraphScratch) -> R<JoinResult> {
        self.check(allocation, node, c.n)?;
        let r = bundle_t_join(c, id, node, ColumnPrice::Allocated(allocation), Some(self.gap), w)?;
        Ok(self.commit(r, allocation, node))
    }
}

/// Ascending odd-row dual packing. The returned prices are physical column slacks.
pub fn d16_row_prices(s: OrderedSector<'_>, node: &Residual<'_>, requests: &[u16], q: u16) -> R<(u64, Vec<u16>)> {
    let h = Matrix::new(s)?;
    require(requests.len() == h.rows.len() && node.odd_rows.len() >= words(h.rows.len())
        && node.eligible.len() >= words(h.cols.len()), GraphError::InvalidInput)?;
    let mut prices: Vec<_> = (0..h.cols.len()).map(|v| if bit(node.eligible, v) { q } else { 0 }).collect();
    let mut d = 0;
    for (r, row) in h.rows.iter().enumerate() {
        if !bit(node.odd_rows, r) { continue; }
        let allowed = || row.iter().map(|&v| v as usize).filter(|&v| bit(node.eligible, v));
        let y = requests[r].min(allowed().map(|v| prices[v]).min().unwrap_or(0));
        for v in allowed() { prices[v] -= y; }
        d += u64::from(y);
    }
    Ok((d, prices))
}

struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    used: usize,
    length: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19],
            block: [0; 64], used: 0, length: 0,
        }
    }

    fn compress(&mut self) {
        const K: [u32; 64] = [
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for (i, bytes) in self.block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        for i in 16..64 {
            let a = w[i - 15];
            let b = w[i - 2];
            w[i] = w[i - 16].wrapping_add(a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3))
                .wrapping_add(w[i - 7]).wrapping_add(b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10));
        }
        let [mut a,mut b,mut c,mut d,mut e,mut f,mut g,mut h] = self.state;
        for i in 0..64 {
            let t = h.wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ (!e & g)).wrapping_add(K[i]).wrapping_add(w[i]);
            let u = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d.wrapping_add(t);
            d = c; c = b; b = a; a = t.wrapping_add(u);
        }
        for (word, v) in self.state.iter_mut().zip([a,b,c,d,e,f,g,h]) { *word = word.wrapping_add(v); }
    }

    fn update(&mut self, mut bytes: &[u8]) {
        self.length += bytes.len() as u64;
        while !bytes.is_empty() {
            let len = bytes.len().min(64 - self.used);
            self.block[self.used..self.used + len].copy_from_slice(&bytes[..len]);
            self.used += len;
            bytes = &bytes[len..];
            if self.used == 64 { self.compress(); self.used = 0; }
        }
    }

    fn word(&mut self, v: u32) { self.update(&v.to_le_bytes()); }

    fn finish(mut self) -> [u8; 32] {
        let bits = self.length * 8;
        self.update(&[128]);
        let pad = (56 + 64 - self.used) % 64;
        self.update(&[0; 64][..pad]);
        self.update(&bits.to_be_bytes());
        let mut digest = [0u8; 32];
        for (out, h) in digest.chunks_exact_mut(4).zip(self.state) { out.copy_from_slice(&h.to_be_bytes()); }
        digest
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut j = 0;
            while j < 8 {
                c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1));
                j += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    };
    !bytes.iter().fold(!0u32, |c, &b| (c >> 8) ^ TABLE[((c as u8) ^ b) as usize])
}

fn align(n: usize) -> R<usize> { Ok(add(n, 7)? & !7) }

fn encoded_size(c: &GraphCatalog) -> R<usize> {
    let entries = add(add(c.generators.len(), 1)?, add(mul(c.shapes.len(), 2)?, c.bundles.len())?)?;
    let mut len = add(96, mul(entries, 32)?)?;
    len = add(len, mul(c.generators.len(), align(mul(add(c.m, c.n)?, 2)?)?)?)?;
    len = add(len, mul(c.actions.len(), 8)?)?;
    for s in &c.shapes {
        len = add(len, align(16 + (c.m + 7) / 8)?)?;
        len = add(len, align(mul(s.unit_metric.triangle.len(), 2)?)?)?;
    }
    for b in &c.bundles {
        len = add(len, align(add(add(8, mul(b.members.len(), 8)?)?, mul(c.n, 4)?)?)?)?;
    }
    Ok(len)
}

fn as32(n: usize) -> R<u32> { n.try_into().map_err(|_| GraphError::Capacity) }
fn put16(out: &mut Vec<u8>, v: u16) { out.extend_from_slice(&v.to_le_bytes()); }
fn put32(out: &mut Vec<u8>, v: u32) { out.extend_from_slice(&v.to_le_bytes()); }

pub fn encode_graph_section(c: &GraphCatalog, out: &mut Vec<u8>) -> R<()> {
    let len = encoded_size(c)?;
    let directory = c.generators.len() + 1 + 2 * c.shapes.len() + c.bundles.len();
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).map_err(|_| GraphError::Capacity)?;
    bytes.extend_from_slice(b"W35GTJ1\0");
    put16(&mut bytes, 1);
    bytes.extend_from_slice(&[c.sector, 0]);
    for n in [c.n, c.m, c.shapes.len(), c.generators.len(), c.actions.len(), c.bundles.len(), directory] {
        put32(&mut bytes, as32(n)?);
    }
    bytes.extend_from_slice(&96u64.to_le_bytes());
    bytes.extend_from_slice(&(len as u64).to_le_bytes());
    bytes.extend_from_slice(&c.digest);
    bytes.resize(96 + 32 * directory, 0);
    let mut cursor = 96;
    let mut record = |kind: u16, id: usize, start: usize, count: usize, stride: u32, data: &mut Vec<u8>| -> R<()> {
        let end = data.len();
        let part = &mut data[cursor..cursor + 32];
        part[..2].copy_from_slice(&kind.to_le_bytes());
        part[2..4].copy_from_slice(&1u16.to_le_bytes());
        part[4..8].copy_from_slice(&as32(id)?.to_le_bytes());
        part[8..16].copy_from_slice(&(start as u64).to_le_bytes());
        part[16..24].copy_from_slice(&((end - start) as u64).to_le_bytes());
        part[24..28].copy_from_slice(&as32(count)?.to_le_bytes());
        part[28..].copy_from_slice(&stride.to_le_bytes());
        data.resize(align(end)?, 0);
        cursor += 32;
        Ok(())
    };
    for (id, g) in c.generators.iter().enumerate() {
        let start = bytes.len();
        for &v in g.rho.iter().chain(&g.pi) { put16(&mut bytes, v); }
        record(1, id, start, c.m + c.n, 2, &mut bytes)?;
    }
    let start = bytes.len();
    for a in &c.actions {
        put32(&mut bytes, a.parent); put16(&mut bytes, a.generator); put16(&mut bytes, 0);
    }
    record(2, 0, start, c.actions.len(), 8, &mut bytes)?;
    for (id, s) in c.shapes.iter().enumerate() {
        let start = bytes.len();
        bytes.extend_from_slice(&[s.mode as u8, 0, 0, 0]);
        put16(&mut bytes, s.rows.len() as u16);
        put16(&mut bytes, s.vertices() as u16);
        put32(&mut bytes, as32(s.edges.len())?);
        put32(&mut bytes, 0);
        bytes.resize(start + 16 + (c.m + 7) / 8, 0);
        for &r in &s.rows { bytes[start + 16 + r as usize / 8] |= 1 << (r % 8); }
        record(3, id, start, 1, 0, &mut bytes)?;
    }
    for (id, s) in c.shapes.iter().enumerate() {
        let start = bytes.len();
        for &d in &s.unit_metric.triangle { put16(&mut bytes, d); }
        record(4, id, start, s.unit_metric.triangle.len(), 2, &mut bytes)?;
    }
    for (id, b) in c.bundles.iter().enumerate() {
        let start = bytes.len();
        put32(&mut bytes, b.maximum);
        put32(&mut bytes, as32(b.members.len())?);
        for &(s, a) in &b.members { put32(&mut bytes, s); put32(&mut bytes, a); }
        for &h in &b.coverage { put32(&mut bytes, h); }
        record(5, id, start, b.members.len(), 0, &mut bytes)?;
    }
    require(bytes.len() == len, GraphError::Certificate)?;
    let crc = crc32(&bytes[96..]);
    bytes[88..92].copy_from_slice(&crc.to_le_bytes());
    out.try_reserve(len).map_err(|_| GraphError::Capacity)?;
    out.extend_from_slice(&bytes);
    Ok(())
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        require(n <= self.0.len(), GraphError::Cache)?;
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }

    fn u16(&mut self) -> R<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().map_err(|_| GraphError::Cache)?))
    }

    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| GraphError::Cache)?))
    }

    fn offset(&mut self) -> R<usize> {
        let v = u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| GraphError::Cache)?);
        v.try_into().map_err(|_| GraphError::Cache)
    }
}

#[derive(Clone, Copy)]
struct Entry<'a> {
    data: &'a [u8],
    count: usize,
    stride: usize,
}

impl Entry<'_> {
    fn layout(&self, count: usize, stride: usize, bytes: usize) -> R<()> {
        require((self.count, self.stride, self.data.len()) == (count, stride, bytes), GraphError::Cache)
    }
}

/// Supply the enclosing cache's actual framing and remaining multi-sector allowance.
pub fn decode_graph_section_framed(
    bytes: &[u8], sector: OrderedSector<'_>, profile: PrepProfile, framing_bytes: usize, remaining_bytes: usize,
) -> R<GraphCatalog> {
    let charged = add(bytes.len(), framing_bytes)?;
    require(charged <= remaining_bytes && (profile != PrepProfile::CompactOsg || charged <= COMPACT_BYTES), GraphError::Capacity)?;
    let mut r = Reader(bytes);
    require(r.take(8)? == b"W35GTJ1\0" && r.u16()? == 1 && r.take(2)? == [sector.sector, 0], GraphError::Cache)?;
    let n = r.u32()? as usize;
    let m = r.u32()? as usize;
    require(n == sector.n_cols && m == sector.rows.len() && n <= 65536 && m <= 65536, GraphError::Cache)?;
    let shapes = r.u32()? as usize;
    let gens = r.u32()? as usize;
    let actions = r.u32()? as usize;
    let bundles = r.u32()? as usize;
    let directory = r.u32()? as usize;
    require(actions != 0 && gens <= 65536 && (profile != PrepProfile::CompactOsg || shapes <= 8), GraphError::Cache)?;
    require(directory == add(add(gens, 1)?, add(mul(shapes, 2)?, bundles)?)?
        && r.offset()? == 96 && r.offset()? == bytes.len() && bytes.len() % 8 == 0, GraphError::Cache)?;
    let digest = r.take(32)?;
    let expected_crc = r.u32()?;
    require(r.u32()? == 0 && crc32(r.0) == expected_crc, GraphError::Cache)?;
    let dir_end = add(96, mul(directory, 32)?)?;
    require(dir_end <= bytes.len(), GraphError::Cache)?;
    let h = Matrix::new(sector)?;
    require(digest == h.digest, GraphError::Cache)?;
    let mut entries = Vec::with_capacity(directory);
    let mut intervals = Vec::with_capacity(directory);
    for (kind, length) in [(1, gens), (2, 1), (3, shapes), (4, shapes), (5, bundles)] {
        for id in 0..length {
            require(r.u16()? == kind && r.u16()? == 1 && r.u32()? as usize == id, GraphError::Cache)?;
            let start = r.offset()?;
            let len = r.offset()?;
            let end = add(start, len)?;
            require(start >= dir_end && start % 8 == 0 && end <= bytes.len(), GraphError::Cache)?;
            intervals.push((start, end));
            entries.push(Entry { data: &bytes[start..end], count: r.u32()? as usize, stride: r.u32()? as usize });
        }
    }
    intervals.sort_unstable();
    let mut prev = dir_end;
    for (start, end) in intervals {
        require(start >= prev && bytes[prev..start].iter().all(|&v| v == 0), GraphError::Cache)?;
        prev = end;
    }
    require(bytes[prev..].iter().all(|&v| v == 0), GraphError::Cache)?;
    let mut c = GraphCatalog {
        sector: sector.sector, m, n, digest: h.digest, generators: Vec::new(), actions: Vec::new(),
        shapes: Vec::new(), bundles: Vec::new(),
    };
    for e in &entries[..gens] {
        e.layout(m + n, 2, 2 * (m + n))?;
        let mut rec = Reader(e.data);
        let p = Permutation {
            rho: (0..m).map(|_| rec.u16()).collect::<R<_>>()?,
            pi: (0..n).map(|_| rec.u16()).collect::<R<_>>()?,
        };
        h.verify(&p)?;
        c.generators.push(p);
    }
    let e = entries[gens];
    e.layout(actions, 8, mul(actions, 8)?)?;
    let mut rec = Reader(e.data);
    for id in 0..actions {
        let a = Action { parent: rec.u32()?, generator: rec.u16()? };
        require(rec.u16()? == 0 && if id == 0 {
            a.parent == u32::MAX && a.generator == u16::MAX
        } else { (a.parent as usize) < id && (a.generator as usize) < gens }, GraphError::Cache)?;
        c.actions.push(a);
    }
    for id in 0..shapes {
        let e = entries[gens + 1 + id];
        e.layout(1, 0, 16 + (m + 7) / 8)?;
        let mut rec = Reader(e.data);
        let mode = match rec.take(1)?[0] {
            0 => GraphMode::Dependency, 1 => GraphMode::Boundary, 2 => GraphMode::Split,
            _ => return Err(GraphError::Cache),
        };
        require(rec.take(3)? == [0; 3], GraphError::Cache)?;
        let retained = rec.u16()? as usize;
        let vertices = rec.u16()? as usize;
        let edges = rec.u32()? as usize;
        require(rec.u32()? == 0 && edges <= 65536, GraphError::Cache)?;
        if m % 8 != 0 { require(rec.0[m / 8] >> (m % 8) == 0, GraphError::Cache)?; }
        let rows: Vec<_> = (0..m).filter(|&i| rec.0[i / 8] & (1 << (i % 8)) != 0).map(|i| i as u16).collect();
        require(rows.len() == retained, GraphError::Cache)?;
        let metric = entries[gens + 1 + shapes + id];
        let t = triangle(vertices)?;
        metric.layout(t, 2, mul(t, 2)?)?;
        let shape = h.shape(mode, rows, Some((vertices, edges)))?;
        require(shape.unit_metric.triangle.iter().zip(metric.data.chunks_exact(2))
            .all(|(&d, x)| d == u16::from_le_bytes([x[0], x[1]])), GraphError::Cache)?;
        c.shapes.push(shape);
    }
    for e in &entries[gens + 1 + 2 * shapes..] {
        e.layout(e.count, 0, add(8 + 4 * n, mul(8, e.count)?)?)?;
        let mut rec = Reader(e.data);
        let max = rec.u32()?;
        require(rec.u32()? as usize == e.count, GraphError::Cache)?;
        let members = (0..e.count).map(|_| Ok((rec.u32()?, rec.u32()?))).collect::<R<_>>()?;
        let b = c.bundle(members)?;
        require(b.maximum == max, GraphError::Cache)?;
        for &v in &b.coverage { require(rec.u32()? == v, GraphError::Cache)?; }
        c.bundles.push(b);
    }
    Ok(c)
}

pub fn decode_graph_section(bytes: &[u8], sector: OrderedSector<'_>, profile: PrepProfile) -> R<GraphCatalog> {
    decode_graph_section_framed(bytes, sector, profile, SECTION_TAG.len(), usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(m: usize, cols: &[u64]) -> Vec<Vec<u32>> {
        (0..m).map(|r| cols.iter().enumerate().filter_map(|(v, &mask)|
            (mask >> r & 1 != 0).then_some(v as u32)).collect()).collect()
    }

    fn sector(rows: &[Vec<u32>], n: usize) -> OrderedSector<'_> {
        OrderedSector { sector: 0, n_cols: n, rows, source_rows: &[], source_columns: &[], column_blocks: &[] }
    }

    fn prep(m: usize, cols: &[u64], specs: &[(GraphMode, u64)]) -> GraphCatalog {
        let h = rows(m, cols);
        let shapes: Vec<_> = specs.iter().map(|&(mode, mask)|
            (mode, (0..m).filter(|&r| mask >> r & 1 != 0).map(|r| r as u16).collect())).collect();
        GraphCatalog::prepare(sector(&h, cols.len()), vec![], &shapes, 1).unwrap()
    }

    fn join(c: &GraphCatalog, w: &mut GraphScratch, id: usize, odd: u64, eligible: u64, p: &[u16], g: Option<u64>) -> JoinResult {
        live_t_join(c.instance(id, 0).unwrap(), &Residual { odd_rows: &[odd], eligible: &[eligible] },
            if p.is_empty() { ColumnPrice::Unit } else { ColumnPrice::Allocated(p) }, g, w).unwrap()
    }

    use GraphMode::{Boundary, Dependency, Split};
    use JoinResult::{AboveBudget, Exact, Unreachable};

    #[test]
    fn shared_path() {
        let c = prep(4, &[3,6,12], &[(Boundary,3),(Boundary,12),(Dependency,15)]);
        let mut w = GraphScratch::new(&c, 16).unwrap();
        for (id, expected) in [2,2,3].into_iter().enumerate() {
            assert_eq!(join(&c, &mut w, id, 9, 7, &[], None), Exact(expected));
        }
        let node = Residual { odd_rows: &[9], eligible: &[7] };
        let mut d = D16Prices::new(16, 3, 0, &[16; 3]).unwrap().unwrap();
        for (id, price) in [[16,8,0], [0,8,16]].iter().enumerate() {
            assert_eq!(d.spend_graph(c.instance(id, 0).unwrap(), &node, price, &mut w).unwrap(), Exact(24));
        }
        assert_eq!(d.for_coker().gap, 0);
        assert_eq!(d.for_coker().reduced_cost, &[0; 3]);
    }

    #[test]
    fn greedy_pairing() {
        let c = prep(6, &[3,6,12,24,48], &[(Dependency,63)]);
        let mut w = GraphScratch::new(&c, 1).unwrap();
        let d = |a,b| c.shapes[0].unit_metric.distance(a,b).unwrap();
        assert_eq!(d(2,3) + d(0,5), 6);
        assert_eq!(join(&c,&mut w,0,45,31,&[],None), Exact(4));
        assert_eq!(d(0,4) + d(1,5), 8);
        assert_eq!(join(&c,&mut w,0,51,31,&[],None), Exact(2));
    }

    #[test]
    fn deletion_rollback_and_zero() {
        let c = prep(3, &[3,3,5,6], &[(Dependency,7)]);
        let mut w = GraphScratch::new(&c, 9).unwrap();
        for (f, result) in [(3,Exact(1)),(2,Exact(9)),(0,Unreachable),(12,Exact(0)),(3,Exact(1))] {
            assert_eq!(join(&c,&mut w,0,3,f,&[1,9,0,0],None), result);
        }
    }

    #[test]
    fn component_parity_before_cutoff() {
        let c = prep(6,&[3,12,48],&[(Dependency,63)]);
        let mut w = GraphScratch::new(&c, 1).unwrap();
        for (odd,g,expected) in [(23,0,Unreachable),(0,0,Exact(0)),(63,3,Exact(3)),(63,2,AboveBudget { lower_bound: 3 })] {
            assert_eq!(join(&c,&mut w,0,odd,7,&[],Some(g)),expected);
        }
    }

    #[test]
    fn half_depth() {
        let c = prep(2,&[3],&[(Dependency,3)]);
        let mut w = GraphScratch::new(&c, 1).unwrap();
        assert_eq!(c.shapes[0].unit_metric.distance(0,1),Some(1));
        assert_eq!(join(&c,&mut w,0,3,0,&[],Some(1)),Unreachable);
    }

    fn oracle<const N: usize>(items: &[(u64,u16)], f: u64) -> [u32; N] {
        let mut answer = [INF; N];
        let mut z = f;
        loop {
            let (mut s, mut cost, mut active) = (0,0,z);
            while active != 0 {
                let (hits,p) = items[active.trailing_zeros() as usize];
                s ^= hits;
                cost += u32::from(p);
                active &= active - 1;
            }
            answer[s as usize] = answer[s as usize].min(cost);
            if z == 0 { break; }
            z = (z - 1) & f;
        }
        answer
    }

    fn value(n: u32) -> JoinResult { if n == INF { Unreachable } else { Exact(u64::from(n)) } }

    #[test]
    fn split_and_boundary_oracles() {
        let cols = [15,3,12,1,4,7];
        let p = [5,9,0,4,2,3];
        let physical: Vec<_> = cols.iter().copied().zip(p).collect();
        let pieces = [(3,3),(12,2),(3,9),(12,0),(1,4),(4,2),(3,2),(4,1)];
        let owners = [0,0,1,2,3,4,5,5];
        let c = prep(4,&cols,&[(Split,15),(Boundary,5)]);
        let mut w = GraphScratch::new(&c, 9).unwrap();
        let (mut cheaper, mut extra) = (0,0);
        for f in 0..64 {
            let full = oracle::<16>(&physical,f);
            let pf = owners.iter().enumerate().fold(0, |mask,(i,&v)| mask | ((f >> v & 1) << i));
            let relax = oracle::<16>(&pieces,pf);
            for s in 0..16 {
                assert_eq!(join(&c,&mut w,0,s as u64,f,&p,None),value(relax[s]));
                assert!(relax[s] <= full[s]);
                cheaper += usize::from(relax[s] < full[s] && full[s] != INF);
                extra += usize::from(relax[s] != INF && full[s] == INF);
                let projected = (0..16).filter(|&j| j & 5 == s & 5).map(|j| full[j]).min().unwrap();
                assert_eq!(join(&c,&mut w,1,s as u64,f,&p,None),value(projected));
            }
        }
        assert_eq!((cheaper,extra),(216,48));
    }

    fn pointers(w: &GraphScratch) -> [usize; 18] {
        [
            w.component.as_ptr() as usize, w.stack.as_ptr() as usize, w.terminals.as_ptr() as usize,
            w.ends.as_ptr() as usize, w.ordinal.as_ptr() as usize, w.dist.as_ptr() as usize,
            w.heap.items.as_ptr() as usize,w.heap.pos.as_ptr() as usize,w.costs.as_ptr() as usize,
            w.path.as_ptr() as usize,w.dp.as_ptr() as usize,w.blossom.nodes.as_ptr() as usize,
            w.blossom.top.as_ptr() as usize,w.blossom.mate.as_ptr() as usize,w.blossom.mark.as_ptr() as usize,
            w.blossom.frames.as_ptr() as usize,match &w.metric {
                Distances::Small(v) => v.as_ptr() as usize, Distances::Wide(v) => v.as_ptr() as usize,
            },w.scratch_bytes(),
        ]
    }

    #[test]
    fn large_terminal_blossom() {
        let mut cols = Vec::new();
        for offset in [0,9] {
            for a in 0..9 {
                for b in a+1..9 { cols.push(((1 << a) | (1 << b)) << offset); }
            }
        }
        cols.push(513);
        let mut prices = vec![1; cols.len()];
        *prices.last_mut().unwrap() = 7;
        let c = prep(18,&cols,&[(Dependency,(1 << 18)-1)]);
        let mut w = GraphScratch::new(&c, 7).unwrap();
        let initial = pointers(&w);
        let node = Residual { odd_rows: &[(1<<18)-1], eligible: &[u64::MAX,u64::MAX] };
        for cutoff in [Some(14),None,Some(15)] {
            let result = live_t_join(c.instance(0,0).unwrap(), &node, ColumnPrice::Allocated(&prices),cutoff,&mut w).unwrap();
            assert_eq!(result, if cutoff == Some(14) { AboveBudget { lower_bound: 15 } } else { Exact(15) });
            assert_eq!(initial,pointers(&w));
        }
        assert_eq!(matching_dp(&w.metric,18,&mut vec![0;1<<18]),15);
        assert_eq!(w.blossom.k,10);
        assert_eq!(w.blossom.objective(),150);
        assert!(w.blossom.nodes[18..].iter().any(|b| b.size > 1 && b.parent != NIL));
        let mut nearest = 0;
        for i in 0..18 {
            nearest += (0..18).filter(|&j| j != i).map(|j| w.metric.get(18,i,j)).min().unwrap();
        }
        assert_eq!(nearest / 2,9);
        // Explicit independent dual on the two K9s in original vertex order.
        for (j, &original_j) in w.terminals[..18].iter().enumerate() {
            for (i, &original_i) in w.terminals[..j].iter().enumerate() {
                let lhs = 6 + if original_i / 9 == original_j / 9 { 12 } else { 0 };
                assert!(lhs >= 2 * (10 - w.metric.get(18,i,j)));
            }
        }
        assert_eq!(18*3 + 2*4*12,150);
        w.blossom.nodes[0].dual += 1;
        assert!(w.blossom.verify(&w.metric,true).is_err());
        w.blossom.nodes[0].dual = -1;
        assert!(w.blossom.verify(&w.metric,false).is_err());
        prices.fill(0);
        assert_eq!(live_t_join(c.instance(0,0).unwrap(),&node,ColumnPrice::Allocated(&prices),None,&mut w).unwrap(),Exact(0));
        let mut seed = 713u32;
        for n in [4,6,8,10,12] {
            for _ in 0..16 {
                for i in 0..triangle(n).unwrap() {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    w.metric.put(i,seed >> 27).unwrap();
                }
                assert_eq!(w.blossom.solve(&w.metric,n,None).unwrap(),Exact(matching_dp(&w.metric,n,&mut w.dp)));
            }
        }
    }

    fn cyclic(m: usize, shifts: &[usize]) -> Vec<u64> {
        (0..2*m).map(|v| shifts.iter().fold(0,|mask,&d| mask ^ (1 << ((v+d)%m)))).collect()
    }

    fn shift(m: usize) -> Permutation {
        Permutation {
            rho: (0..m).map(|i| ((i+1)%m) as u16).collect(),
            pi: (0..2*m).map(|i| (i/m*m + (i+1)%m) as u16).collect(),
        }
    }

    #[test]
    fn translation() {
        // Cyclic 7-site BB A=B=1+x+x^3: column v hits {v, v+1, v+3} mod 7.
        // Row mask 0b0011101 ({0,2,3,4}) has exact deg in {0,2} on all 14 cols, coverage 6.
        let cols = cyclic(7, &[0, 1, 3]);
        let h = rows(7,&cols);
        let mut c = GraphCatalog::prepare(sector(&h,14),vec![shift(7)],&[(Dependency,vec![0,2,3,4])],7).unwrap();
        assert_eq!(c.bundles[0].coverage(), &[6;14]);
        let mut w = GraphScratch::new(&c, 1).unwrap();
        let node = Residual { odd_rows: &[127],eligible: &[16383] };
        for a in 0..7 {
            assert_eq!(live_t_join(c.instance(0,a).unwrap(),&node,ColumnPrice::Unit,None,&mut w).unwrap(),Exact(2));
        }
        assert_eq!(bundle_t_join(&c,0,&node,ColumnPrice::Unit,None,&mut w).unwrap(),Exact(3));
        let id = c.add_bundle(vec![(0,0),(0,1),(0,0)]).unwrap();
        assert_eq!(c.bundles[id].coverage.iter().sum::<u32>(),36);
        assert_eq!(c.distinct_supports(id).unwrap(),2);
        assert_eq!(bundle_t_join(&c,id,&node,ColumnPrice::Unit,None,&mut w).unwrap(),Exact(2));
        let z = prep(4,&[15],&[(Split,15)]);
        assert_eq!(z.bundles[0].coverage(), &[1]);
    }

    #[test]
    fn six_site_unit_and_weighted() {
        let cols = cyclic(6,&[0,1,2]);
        let c = prep(6,&cols,&[(Dependency,27)]);
        let mut w = GraphScratch::new(&c, 12).unwrap();
        for prices in [[1;12],[0,4,1,9,2,5,3,0,7,1,12,4]] {
            let items: Vec<_> = cols.iter().copied().zip(prices).collect();
            let mut f = 0u64;
            for _ in 0..160 {
                let full = oracle::<64>(&items,f);
                let projected_items: Vec<_> = items.iter().map(|&(s,p)| (s & 27,p)).collect();
                let projected = oracle::<64>(&projected_items,f);
                for s in 0..64 {
                    let cost = projected[s & 27];
                    assert!(cost <= full[s]);
                    assert_eq!(join(&c,&mut w,0,s as u64,f,&prices,None),value(cost));
                }
                f = (f + 997) & 4095;
            }
        }
    }

    fn column_sum(mut z: usize, prices: &[u16]) -> u64 {
        let mut cost = 0;
        while z != 0 {
            cost += u64::from(prices[z.trailing_zeros() as usize]);
            z &= z - 1;
        }
        cost
    }

    fn span(cols: &[u64], f: u64, s: usize, prices: GapPrices<'_>) -> bool {
        let mut possible = 1u64;
        for (v,&hits) in cols.iter().enumerate() {
            if f >> v & 1 == 0 || u64::from(prices.reduced_cost[v]) > prices.gap { continue; }
            let mut image = possible;
            for (i,low) in [
                0x5555555555555555,0x3333333333333333,0x0f0f0f0f0f0f0f0f,
                0x00ff00ff00ff00ff,0x0000ffff0000ffff,0x00000000ffffffff,
            ].into_iter().enumerate() {
                let k = 1 << i;
                if hits & k != 0 { image = ((image & low) << k) | ((image >> k) & low); }
            }
            possible |= image;
        }
        possible >> s & 1 != 0
    }

    #[test]
    fn d16_graph_coker() {
        let cols = cyclic(6,&[0,1,2]);
        let h = rows(6,&cols);
        let c = prep(6,&cols,&[(Dependency,27),(Dependency,54)]);
        let mut w = GraphScratch::new(&c,16).unwrap();
        let mut synd = [0usize;4096];
        for z in 1usize..4096 {
            synd[z] = synd[z & (z-1)] ^ cols[z.trailing_zeros() as usize] as usize;
        }
        // Parallel columns have equal slacks, projected endpoints and prices.
        // Cache by occupied sites and syndrome, then enumerate every physical
        // (F,z) at its exact weight budget, including both copies of a site.
        #[derive(Clone, Copy, Default)]
        struct Record { d: u64, b: u64, p: [u16;6], min_budget: u32 }
        let mut table = [[Record::default();64];64];
        for f in 0usize..64 {
            let mut minimum = [u32::MAX;64];
            let mut z = f;
            loop {
                minimum[synd[z]] = minimum[synd[z]].min(z.count_ones());
                if z == 0 { break; }
                z = (z-1)&f;
            }
            for (s,&b) in minimum.iter().enumerate().filter(|(_,b)| **b != u32::MAX) {
                let mask = f as u64;
                let node = Residual { eligible: &[mask], odd_rows: &[s as u64] };
                let (d,prices) = d16_row_prices(sector(&h,12),&node,&[7,5,9,4,11,6],16).unwrap();
                let mut state = D16Prices::new(16,u64::from(b),d,&prices).unwrap().unwrap();
                for (id,rounding) in [1,2].into_iter().enumerate() {
                    let allocation: Vec<_> = prices.iter().map(|&p| (p+rounding)/3).collect();
                    assert!(matches!(state.spend_graph(c.instance(id,0).unwrap(),&node,&allocation,&mut w).unwrap(),Exact(_)));
                }
                let residual = state.for_coker();
                assert!(span(&cols,mask,s,state.for_coker()));
                table[f][s] = Record {
                    d,b:16*u64::from(b)-d-residual.gap,p:residual.reduced_cost[..6].try_into().unwrap(),min_budget:b,
                };
            }
        }
        let mut count = 0;
        for f in 0usize..4096 {
            let sites = (f | f >> 6) & 63;
            let mut z = f;
            loop {
                let entry = table[sites][synd[z]];
                let cost = column_sum(z & 63,&entry.p) + column_sum(z >> 6,&entry.p);
                let weight = z.count_ones();
                assert!(weight >= entry.min_budget);
                assert!(entry.d + entry.b + cost <= 16*u64::from(weight));
                count += 1;
                if z == 0 { break; }
                z = (z-1)&f;
            }
        }
        assert_eq!(count,531441);
    }

    #[test]
    fn smallest_false_prune() {
        let c = prep(2,&[3],&[(Dependency,3)]);
        let mut w = GraphScratch::new(&c,8).unwrap();
        let mut d = D16Prices::new(16,1,8,&[8]).unwrap().unwrap();
        let node = Residual { eligible:&[1],odd_rows:&[3] };
        assert_eq!(d.spend_bundle(&c,0,&node,&[8],&mut w).unwrap(),Exact(8));
        assert!(span(&[3],1,3,d.for_coker()));
        assert!(!span(&[3],1,3,GapPrices { gap:0,reduced_cost:&[8] }));
    }

    #[test]
    fn cache_and_scratch() {
        let mut sha = Sha256::new();
        sha.update(b"abc");
        assert_eq!(sha.finish(),[
            0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,0xb0,
            0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad,
        ]);
        assert_eq!(crc32(b"123456789"),0xcbf43926);
        let h = rows(6,&cyclic(6,&[0,1,2]));
        for side in 0..2 {
            let mut s = sector(&h,12);
            s.sector = side;
            let c = GraphCatalog::prepare(s,vec![shift(6)],&[(Dependency,vec![0,1,3,4])],6).unwrap();
            let mut bytes = Vec::new();
            encode_graph_section(&c,&mut bytes).unwrap();
            for profile in [PrepProfile::CompactOsg,PrepProfile::IccHighRam] {
                let decoded = decode_graph_section(&bytes,s,profile).unwrap();
                let mut out = Vec::new();
                encode_graph_section(&decoded,&mut out).unwrap();
                assert_eq!(bytes,out);
                let mut w = GraphScratch::new(&decoded,1).unwrap();
                let ptr = pointers(&w);
                for f in 0..32 {
                    let _ = join(&decoded,&mut w,0,27,f,&[],None);
                    assert_eq!(ptr,pointers(&w));
                }
            }
            let profile = PrepProfile::CompactOsg;
            let mut reordered = h.clone();
            reordered.swap(0,1);
            assert!(decode_graph_section(&bytes,OrderedSector { rows:&reordered,..s },profile).is_err());
            assert!(decode_graph_section(&bytes[..127],s,profile).is_err());
            let offset = |id: usize| {
                let at = 96+32*id+8;
                u64::from_le_bytes(bytes[at..at+8].try_into().unwrap()) as usize
            };
            for variant in 0..10 {
                let mut bad = bytes.clone();
                match variant {
                    0 => {
                        let k = offset(0);
                        bad.swap(k,k+2);
                    }
                    1 => bad[offset(4)+8+6*8] ^= 1,
                    2 => bad[offset(3)] ^= 1,
                    3 => bad[offset(2)] = 3,
                    4 => bad[136..144].copy_from_slice(&(offset(0) as u64).to_le_bytes()),
                    5 => bad[112..120].fill(255),
                    6 => bad[offset(1)+8..offset(1)+12].fill(255),
                    7 => bad[offset(2)+16] |= 128,
                    8 => bad[88] ^= 1,
                    _ => bad[56] ^= 1,
                }
                if variant < 8 {
                    let crc = crc32(&bad[96..]);
                    bad[88..92].copy_from_slice(&crc.to_le_bytes());
                }
                assert!(decode_graph_section(&bad,s,profile).is_err(),"variant {variant}");
            }
        }
    }
}
