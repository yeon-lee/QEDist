#![forbid(unsafe_code)]

//! Physical local tiles for binary parity-check matrices.
//!
//! Physical IDs index the solver's current matrix order. Stable order labels
//! participate in cache identity. Eligibility and odd-row bitsets use bit
//! `i % 64` of word `i / 64` for physical ID `i`.
//!
//! Both search tiers can share one immutable `Matrix` and `Catalog`. Each
//! search worker owns its syndrome indices and scratch storage. A residual
//! certificate is valid for the node and eligibility used to compute it.
//!
//! The production-fixture test accepts `W35_TILE_P0_DIR`. Each enabled sector
//! in that directory is a `<code-name>[.<sector>].matrix` file containing the
//! canonical matrix digest preimage. An optional adjacent `.tile` file tests
//! the production cache payload. Production matrices and Rust test timings
//! were unavailable for verification in the authoring environment.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_ROWS: usize = 13;
pub const MAX_COLS: usize = 60;
pub const MAX_TILES: usize = 4;
pub const MAX_STATES: usize = 1 << MAX_ROWS;
pub const MAX_LEFT: usize = MAX_ROWS * MAX_TILES;
pub const MAX_FANOUT: usize = 39;
pub const INF: u8 = 0xff;
pub const Q: u8 = 16;

pub type TileResult<T> = Result<T, &'static str>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Bound {
    Finite(u64),
    Infeasible,
}

impl Bound {
    pub fn prunes(self, remaining: u64) -> bool {
        match self {
            Self::Infeasible => true,
            Self::Finite(d) => d > remaining.saturating_mul(u64::from(Q)),
        }
    }

    fn strengthen(self, d: u64) -> Self {
        match self {
            Self::Finite(old) => Self::Finite(old.max(d)),
            Self::Infeasible => Self::Infeasible,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockCaps {
    pub left: u16,
    pub right: u16,
    pub total: u16,
}

fn words(n: usize) -> usize {
    (n + 63) / 64
}

fn bit(bits: &[u64], i: usize) -> bool {
    bits[i / 64] & (1u64 << (i % 64)) != 0
}

fn distinct<T: Ord + Copy>(values: &[T]) -> bool {
    values.iter().copied().collect::<BTreeSet<_>>().len() == values.len()
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Matrix {
    pub sector: u8,
    pub rows: Vec<Vec<u16>>,
    pub cols: Vec<Vec<u16>>,
    pub row_order: Vec<u32>,
    pub col_order: Vec<u32>,
    pub blocks: Option<Vec<u8>>,
}

impl Matrix {
    pub fn from_rows(
        sector: u8,
        ncols: usize,
        mut rows: Vec<Vec<u16>>,
        blocks: Option<Vec<u8>>,
    ) -> TileResult<Self> {
        if ncols > 65536 || rows.len() > 65536 {
            return Err("matrix IDs exceed u16");
        }
        let mut cols = vec![Vec::new(); ncols];
        for (r, row) in rows.iter_mut().enumerate() {
            row.sort_unstable();
            let mut write = 0;
            let mut i = 0;
            while i < row.len() {
                let v = row[i];
                if usize::from(v) >= ncols {
                    return Err("column ID out of range");
                }
                let start = i;
                while i < row.len() && row[i] == v {
                    i += 1;
                }
                if (i - start) % 2 == 1 {
                    row[write] = v;
                    write += 1;
                    cols[usize::from(v)].push(r as u16);
                }
            }
            row.truncate(write);
        }
        let m = Self {
            sector,
            row_order: (0..rows.len() as u32).collect(),
            col_order: (0..ncols as u32).collect(),
            rows,
            cols,
            blocks,
        };
        m.validate()?;
        Ok(m)
    }

    pub fn validate(&self) -> TileResult<()> {
        let (nr, nc) = (self.rows.len(), self.cols.len());
        if nr > 65536 || nc > 65536 || self.row_order.len() != nr
            || self.col_order.len() != nc || !distinct(&self.row_order)
            || !distinct(&self.col_order)
        {
            return Err("invalid matrix order");
        }
        if let Some(b) = &self.blocks {
            if b.len() != nc || b.iter().any(|&x| x > 1) {
                return Err("invalid physical partition");
            }
        }
        let mut positions = vec![0usize; nc];
        for (r, row) in self.rows.iter().enumerate() {
            if row.windows(2).any(|p| p[0] >= p[1]) {
                return Err("row incidences are not strictly increasing");
            }
            for &v in row {
                let v = usize::from(v);
                let col = self.cols.get(v).ok_or("invalid row incidence")?;
                if col.get(positions[v]) != Some(&(r as u16)) {
                    return Err("matrix transpose mismatch");
                }
                positions[v] += 1;
            }
        }
        if positions.iter().zip(&self.cols).any(|(&n, c)| n != c.len()) {
            return Err("extra transpose incidence");
        }
        Ok(())
    }

    pub fn ball(&self, center: u16) -> TileResult<Vec<u16>> {
        let mut neighbors = BTreeSet::new();
        for &v in self.rows.get(usize::from(center)).ok_or("bad center")? {
            neighbors.extend(self.cols[usize::from(v)].iter().copied());
        }
        neighbors.remove(&center);
        let mut rows = vec![center];
        rows.extend(neighbors);
        Ok(rows)
    }

    /// Each entry is (physical side, projected mask, physical ID).
    pub fn footprint(&self, rows: &[u16], profiles: bool) -> TileResult<Vec<(u8, u16, u16)>> {
        if rows.is_empty() || rows.len() > MAX_ROWS || !distinct(rows) {
            return Err("invalid ordered tile rows");
        }
        if profiles && self.blocks.is_none() {
            return Err("profiles require physical block labels");
        }
        let mut masks = BTreeMap::new();
        for (i, &r) in rows.iter().enumerate() {
            for &v in self.rows.get(usize::from(r)).ok_or("tile row out of range")? {
                *masks.entry(v).or_insert(0u16) |= 1u16 << i;
            }
        }
        if masks.len() > MAX_COLS {
            return Err("tile footprint exceeds 60 columns");
        }
        let mut entries: Vec<_> = masks.into_iter().map(|(v, mask)| {
            let side = if profiles { self.blocks.as_ref().unwrap()[usize::from(v)] } else { 0 };
            (side, mask, v)
        }).collect();
        entries.sort_unstable();
        Ok(entries)
    }

    fn small_rows(&self, center: u16, additions: usize) -> Option<Vec<u16>> {
        let root = &self.rows[usize::from(center)];
        if root.len() > MAX_COLS {
            return None;
        }
        let mut shared = BTreeMap::<u16, usize>::new();
        for &v in root {
            for &r in &self.cols[usize::from(v)] {
                if r != center {
                    *shared.entry(r).or_default() += 1;
                }
            }
        }
        let mut footprint: BTreeSet<_> = root.iter().copied().collect();
        let mut rows = vec![center];
        for _ in 0..additions {
            let next = shared.iter().filter_map(|(&r, &common)| {
                let extra = self.rows[usize::from(r)].iter()
                    .filter(|v| !footprint.contains(*v)).count();
                (footprint.len() + extra <= MAX_COLS).then_some((Reverse(common), extra, r))
            }).min();
            let Some((_, _, r)) = next else { break };
            rows.push(r);
            footprint.extend(self.rows[usize::from(r)].iter().copied());
            shared.remove(&r);
        }
        Some(rows)
    }
}

/// Standalone CSR input. When this file is an engine submodule, `from_csr`
/// resolves `crate::csr::CsrCode` to the engine's own type.
pub mod csr {
    #[derive(Clone, Debug)]
    pub struct CsrCode {
        pub n: usize,
        pub m: usize,
        pub rows: Vec<Vec<u32>>,
    }

    impl CsrCode {
        pub fn hr(&self, r: usize) -> &[u32] {
            &self.rows[r]
        }
    }
}

pub fn from_csr(code: &crate::csr::CsrCode) -> TileResult<Matrix> {
    if code.n > 65536 || code.m > 65536 {
        return Err("CSR IDs exceed wire widths");
    }
    let mut rows = Vec::with_capacity(code.m);
    for r in 0..code.m {
        let row = code.hr(r as _).iter().map(|&v| {
            u16::try_from(v).map_err(|_| "physical column exceeds u16")
        }).collect::<TileResult<Vec<_>>>()?;
        rows.push(row);
    }
    Matrix::from_rows(0, code.n, rows, None)
}

pub fn binary_rank(masks: &[u16]) -> usize {
    let mut basis = [0u16; 16];
    let mut rank = 0;
    for &mask in masks {
        let mut x = mask;
        while x != 0 {
            let i = x.trailing_zeros() as usize;
            if basis[i] == 0 {
                basis[i] = x;
                rank += 1;
                break;
            }
            x ^= basis[i];
        }
    }
    rank
}

fn bfs(masks: &[u16], dist: &mut [u8], queue: &mut [u16]) -> usize {
    dist.fill(INF);
    dist[0] = 0;
    queue[0] = 0;
    let mut head = 0;
    let mut tail = 1;
    while head < tail {
        let a = queue[head];
        head += 1;
        let d = dist[usize::from(a)] + 1;
        for &m in masks {
            let b = a ^ m;
            if dist[usize::from(b)] == INF {
                dist[usize::from(b)] = d;
                queue[tail] = b;
                tail += 1;
            }
        }
    }
    tail
}

fn profile_layers<'a>(
    left: &[u16],
    right: &[u16],
    rank: usize,
    mut prev: &'a mut [u8],
    mut next: &'a mut [u8],
    queue: &mut [u16],
    mut emit: impl FnMut(usize, &[u8]),
) {
    bfs(right, prev, queue);
    emit(0, prev);
    for h in 1..=rank {
        next.copy_from_slice(prev);
        for &mask in left {
            let m = usize::from(mask);
            for (a, out) in next.iter_mut().enumerate() {
                *out = (*out).min(prev[a ^ m]);
            }
        }
        std::mem::swap(&mut prev, &mut next);
        emit(h, prev);
    }
}

fn unique_masks(masks: &[u16]) -> Vec<u16> {
    let mut out = masks.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Shape {
    pub t: usize,
    pub rank: usize,
    pub nleft: usize,
    pub sig: Vec<u16>,
    pub dist: Vec<u8>,
    pub profile: Vec<u8>,
}

impl Shape {
    /// Signatures include multiplicities and are sorted within each block.
    pub fn new(t: usize, sig: &[u16], nleft: usize, profiles: bool) -> TileResult<Self> {
        if !(1..=MAX_ROWS).contains(&t) || sig.len() > MAX_COLS
            || nleft > sig.len() || (!profiles && nleft != 0)
            || sig.iter().any(|&m| m == 0 || usize::from(m) >= 1usize << t)
            || [&sig[..nleft], &sig[nleft..]].iter()
                .any(|side| side.windows(2).any(|p| p[0] > p[1]))
        {
            return Err("invalid shape signatures");
        }
        let states = 1usize << t;
        let all = unique_masks(sig);
        let rank = binary_rank(&all);
        let mut dist = vec![INF; states];
        let mut queue = vec![0; states];
        if bfs(&all, &mut dist, &mut queue) != 1usize << rank {
            return Err("rank and reachable state count differ");
        }
        let mut profile = Vec::new();
        if profiles {
            let stride = rank + 1;
            profile.resize(states * stride, INF);
            let left = unique_masks(&sig[..nleft]);
            let right = unique_masks(&sig[nleft..]);
            profile_layers(
                &left, &right, rank, &mut vec![0; states], &mut vec![0; states],
                &mut queue, |h, layer| {
                    for (row, &value) in profile.chunks_exact_mut(stride).zip(layer) {
                        row[h] = value;
                    }
                },
            );
            for (&d, p) in dist.iter().zip(profile.chunks_exact(stride)) {
                if d != p.iter().enumerate().map(|(h, &v)| v.saturating_add(h as u8))
                    .min().unwrap()
                {
                    return Err("scalar and Pareto distances disagree");
                }
            }
        }
        Ok(Self { t, rank, nleft, sig: sig.to_vec(), dist, profile })
    }

    pub fn target_profile(&self, target: u16) -> Option<&[u8]> {
        let stride = self.rank + 1;
        let start = usize::from(target) * stride;
        self.profile.get(start..start + stride)
    }

    pub fn right_cost(&self, target: u16, left_cap: usize) -> Option<u8> {
        self.target_profile(target).map(|p| p[left_cap.min(self.rank)])
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Tile {
    pub shape: usize,
    pub rows: Vec<u16>,
    pub cols: Vec<u16>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Catalog {
    pub shapes: Vec<Shape>,
    pub tiles: Vec<Tile>,
    pub offsets: Vec<u32>,
    pub reverse: Vec<(u16, u8)>,
    pub profiles: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Policy {
    BbRadiusTwo,
    Small { neighbors: usize },
}

impl Policy {
    pub fn for_name(name: &str) -> Option<Self> {
        match name {
            "bb_2304_w6" | "bb_2880_w6" => Some(Self::BbRadiusTwo),
            "994-142-40" | "996-166-36" => Some(Self::Small { neighbors: 3 }),
            "pk_b3_1270" | "684" | "ASYM 684" | "asym_684" => Some(Self::Small { neighbors: 2 }),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Translation {
    pub rows: Vec<u16>,
    pub cols: Vec<u16>,
}

impl Translation {
    pub fn verify(&self, m: &Matrix) -> TileResult<()> {
        fn permutation(p: &[u16], n: usize) -> bool {
            if p.len() != n {
                return false;
            }
            let mut seen = vec![false; n];
            for &x in p {
                let i = usize::from(x);
                if i >= n || std::mem::replace(&mut seen[i], true) {
                    return false;
                }
            }
            true
        }
        if !permutation(&self.rows, m.rows.len()) || !permutation(&self.cols, m.cols.len()) {
            return Err("translation is not a permutation");
        }
        let mut moved = Vec::new();
        for (v, col) in m.cols.iter().enumerate() {
            let w = usize::from(self.cols[v]);
            if let Some(b) = &m.blocks {
                if b[v] != b[w] {
                    return Err("translation changes physical side");
                }
            }
            moved.clear();
            moved.extend(col.iter().map(|&r| self.rows[usize::from(r)]));
            moved.sort_unstable();
            if moved != m.cols[w] {
                return Err("translation changes matrix incidence");
            }
        }
        Ok(())
    }

    /// Recognizes block-major rectangular BB order only after exact verification.
    /// Other layouts can supply their solver's generators directly.
    pub fn rectangular_bb(m: &Matrix) -> Vec<Self> {
        let n = m.rows.len();
        if n < 2 || m.cols.len() != 2 * n {
            return Vec::new();
        }
        for width in 2..=n {
            if n % width != 0 {
                continue;
            }
            let height = n / width;
            let mut gs = Vec::new();
            for axis in 0..if height == 1 { 1 } else { 2 } {
                let rows: Vec<u16> = (0..n).map(|q| {
                    let (x, y) = (q % width, q / width);
                    if axis == 0 {
                        (y * width + (x + 1) % width) as u16
                    } else {
                        (((y + 1) % height) * width + x) as u16
                    }
                }).collect();
                let cols = (0..2*n).map(|v| (v / n * n + usize::from(rows[v % n])) as u16)
                    .collect();
                gs.push(Self { rows, cols });
            }
            if gs.iter().all(|g| g.verify(m).is_ok()) {
                return gs;
            }
        }
        Vec::new()
    }
}

type Entry = (u8, u16, u16);

struct Builder<'a> {
    matrix: &'a Matrix,
    cat: Catalog,
    keys: BTreeMap<(usize, usize, Vec<u16>), usize>,
    fanout: Vec<u8>,
}

impl<'a> Builder<'a> {
    fn new(matrix: &'a Matrix, profiles: bool) -> TileResult<Self> {
        matrix.validate()?;
        if profiles && matrix.blocks.is_none() {
            return Err("missing physical partition");
        }
        Ok(Self {
            matrix,
            cat: Catalog {
                shapes: Vec::new(), tiles: Vec::new(), offsets: Vec::new(),
                reverse: Vec::new(), profiles,
            },
            keys: BTreeMap::new(),
            fanout: vec![0; matrix.cols.len()],
        })
    }

    fn admit(&mut self, family: Vec<(Vec<u16>, Vec<Entry>)>) -> TileResult<bool> {
        let mut delta = BTreeMap::<u16, usize>::new();
        for (_, footprint) in &family {
            for &(_, mask, v) in footprint {
                let d = delta.entry(v).or_default();
                *d += mask.count_ones() as usize;
                if usize::from(self.fanout[usize::from(v)]) + *d > MAX_FANOUT {
                    return Ok(false);
                }
            }
        }
        if self.cat.tiles.len() + family.len() > 65536 {
            return Err("tile IDs exceed u16");
        }
        for (rows, footprint) in family {
            let sig: Vec<_> = footprint.iter().map(|e| e.1).collect();
            let nleft = if self.cat.profiles {
                footprint.iter().take_while(|e| e.0 == 0).count()
            } else { 0 };
            let key = (rows.len(), nleft, sig);
            let shape = if let Some(&id) = self.keys.get(&key) {
                id
            } else {
                let id = self.cat.shapes.len();
                self.cat.shapes.push(Shape::new(key.0, &key.2, key.1, self.cat.profiles)?);
                self.keys.insert(key, id);
                id
            };
            let cols = footprint.into_iter().map(|e| e.2).collect();
            self.cat.tiles.push(Tile { shape, rows, cols });
        }
        for (v, d) in delta {
            self.fanout[usize::from(v)] += d as u8;
        }
        Ok(true)
    }

    fn finish(mut self) -> TileResult<Catalog> {
        (self.cat.offsets, self.cat.reverse) =
            build_reverse(self.matrix.rows.len(), &self.cat.tiles)?;
        Ok(self.cat)
    }
}

type ReverseIndex = (Vec<u32>, Vec<(u16, u8)>);

fn build_reverse(nrows: usize, tiles: &[Tile]) -> TileResult<ReverseIndex> {
    if tiles.len() > 65536 {
        return Err("too many tiles");
    }
    let mut lists = vec![Vec::new(); nrows];
    for (id, tile) in tiles.iter().enumerate() {
        for (b, &r) in tile.rows.iter().enumerate() {
            lists.get_mut(usize::from(r)).ok_or("bad reverse row")?
                .push((id as u16, u8::try_from(b).map_err(|_| "bad reverse bit")?));
        }
    }
    let mut offsets = vec![0];
    let mut entries = Vec::new();
    for list in lists {
        entries.extend(list);
        offsets.push(u32::try_from(entries.len()).map_err(|_| "reverse index overflow")?);
    }
    Ok((offsets, entries))
}

impl Catalog {
    pub fn from_tiles(m: &Matrix, groups: &[Vec<u16>], profiles: bool) -> TileResult<Self> {
        let mut b = Builder::new(m, profiles)?;
        for rows in groups {
            if !b.admit(vec![(rows.clone(), m.footprint(rows, profiles)?)])? {
                return Err("requested tiles exceed site fanout");
            }
        }
        b.finish()
    }

    pub fn build(
        m: &Matrix, policy: Policy, profiles: bool, generators: &[Translation],
    ) -> TileResult<Self> {
        let mut builder = Builder::new(m, profiles)?;
        if matches!(policy, Policy::Small { neighbors } if neighbors > 3) {
            return Err("small tile policy permits at most three neighbors");
        }
        for g in generators {
            g.verify(m)?;
        }
        let mut seen = vec![false; m.rows.len()];
        for center in 0..seen.len() {
            if seen[center] {
                continue;
            }
            let c = center as u16;
            let root = match policy {
                Policy::BbRadiusTwo => m.ball(c)?,
                Policy::Small { neighbors } => match m.small_rows(c, neighbors) {
                    Some(rows) => rows,
                    None => { seen[center] = true; continue; }
                },
            };
            let base = m.footprint(&root, profiles)?;
            if policy == Policy::BbRadiusTwo {
                if let Some(blocks) = &m.blocks {
                    let left = base.iter().filter(|e| blocks[usize::from(e.2)] == 0).count();
                    if left > 30 || base.len() - left > 30 {
                        return Err("BB footprint exceeds a block limit");
                    }
                }
            }
            let mut family = vec![(root, base)];
            seen[center] = true;
            let mut pos = 0;
            while pos < family.len() {
                for g in generators {
                    let (old_rows, old_cols) = &family[pos];
                    let dst = usize::from(g.rows[usize::from(old_rows[0])]);
                    if seen[dst] {
                        continue;
                    }
                    let rows: Vec<_> = old_rows.iter().map(|&r| g.rows[usize::from(r)]).collect();
                    let direct = m.footprint(&rows, profiles)?;
                    let mut moved: Vec<_> = old_cols.iter().map(|&(s, mask, v)| {
                        (s, mask, g.cols[usize::from(v)])
                    }).collect();
                    moved.sort_unstable();
                    if moved != direct {
                        return Err("transported footprint differs from matrix");
                    }
                    if policy == Policy::BbRadiusTwo {
                        let mut ball = m.ball(dst as u16)?;
                        let mut ordered = rows.clone();
                        ball.sort_unstable();
                        ordered.sort_unstable();
                        if ordered != ball {
                            return Err("transported rows differ from physical ball");
                        }
                    }
                    seen[dst] = true;
                    family.push((rows, direct));
                }
                pos += 1;
            }
            builder.admit(family)?;
        }
        builder.finish()
    }

    pub fn for_code(m: &Matrix, name: &str, generators: &[Translation]) -> TileResult<Self> {
        let policy = Policy::for_name(name).ok_or("unknown catalog policy")?;
        if policy == Policy::BbRadiusTwo && generators.is_empty() {
            m.validate()?;
            let gs = Translation::rectangular_bb(m);
            Self::build(m, policy, m.blocks.is_some(), &gs)
        } else {
            Self::build(m, policy, m.blocks.is_some(), generators)
        }
    }

    pub fn validate(&self, m: &Matrix) -> TileResult<()> {
        m.validate()?;
        if self.tiles.len() > 65536 || self.shapes.len() > self.tiles.len()
            || (self.profiles && m.blocks.is_none())
        {
            return Err("invalid catalog dimensions or partition");
        }
        for s in &self.shapes {
            if &Shape::new(s.t, &s.sig, s.nleft, self.profiles)? != s {
                return Err("invalid rank, scalar table, or Pareto table");
            }
        }
        let mut used = vec![false; self.shapes.len()];
        for tile in &self.tiles {
            let s = self.shapes.get(tile.shape).ok_or("unknown instance shape")?;
            used[tile.shape] = true;
            if tile.rows.len() != s.t || tile.cols.len() != s.sig.len() {
                return Err("instance dimensions disagree with shape");
            }
            let expected = m.footprint(&tile.rows, self.profiles)?;
            let mut actual: Vec<_> = tile.cols.iter().enumerate().map(|(i, &v)| {
                (u8::from(self.profiles && i >= s.nleft), s.sig[i], v)
            }).collect();
            actual.sort_unstable();
            if expected != actual {
                return Err("incomplete or incorrect physical footprint");
            }
        }
        if used.contains(&false) {
            return Err("unreferenced shape");
        }
        let (offsets, reverse) = build_reverse(m.rows.len(), &self.tiles)?;
        if offsets != self.offsets || reverse.len() != self.reverse.len() {
            return Err("invalid reverse offsets");
        }
        for pair in offsets.windows(2) {
            let range = pair[0] as usize..pair[1] as usize;
            let mut recorded = self.reverse[range.clone()].to_vec();
            recorded.sort_unstable();
            if recorded.as_slice() != &reverse[range] {
                return Err("reverse entries disagree with instances");
            }
        }
        if self.max_site_fanout(m) > MAX_FANOUT {
            return Err("physical site fanout exceeds 39");
        }
        Ok(())
    }

    pub fn max_site_fanout(&self, m: &Matrix) -> usize {
        m.cols.iter().map(|col| col.iter().map(|&r| {
            let r = usize::from(r);
            (self.offsets[r+1] - self.offsets[r]) as usize
        }).sum()).max().unwrap_or(0)
    }

    pub fn gather(&self, tile_id: usize, odd: &[u64]) -> u16 {
        self.tiles[tile_id].rows.iter().enumerate().fold(0, |s, (i, &r)| {
            s | (u16::from(bit(odd, usize::from(r))) << i)
        })
    }
}

#[derive(Clone, Debug)]
pub struct FootprintMarks {
    bits: Vec<u64>,
    ncols: usize,
}

impl FootprintMarks {
    pub fn new(ncols: usize) -> Self {
        Self { bits: vec![0; words(ncols)], ncols }
    }

    pub fn clear(&mut self) {
        self.bits.fill(0);
    }

    pub fn contains(&self, col: usize) -> bool {
        col < self.ncols && bit(&self.bits, col)
    }

    pub fn try_mark(&mut self, ids: &[u16]) -> bool {
        if ids.iter().any(|&v| usize::from(v) >= self.ncols || self.contains(usize::from(v))) {
            return false;
        }
        for &v in ids {
            let v = usize::from(v);
            self.bits[v / 64] |= 1u64 << (v % 64);
        }
        true
    }
}

/// Columns must already be filtered by eligibility. Sorting puts the cheapest
/// live representative first. Each XOR pair reads both old endpoints.
pub fn live_min_16(
    t: usize, target: u16, columns: &mut [(u16, u8)], work: &mut [u8; MAX_STATES],
) -> Option<u8> {
    assert!(t <= MAX_ROWS && usize::from(target) < 1usize << t);
    let states = 1usize << t;
    let dp = &mut work[..states];
    dp.fill(INF);
    dp[0] = 0;
    columns.sort_unstable();
    let mut previous = 0;
    for &(mask, cost) in columns.iter() {
        assert!(usize::from(mask) < states && cost <= Q);
        if mask == previous {
            continue;
        }
        previous = mask;
        let pivot = 1usize << mask.trailing_zeros();
        for start in (0..states).step_by(2 * pivot) {
            for a in start..start + pivot {
                let b = a ^ usize::from(mask);
                let (old_a, old_b) = (dp[a], dp[b]);
                dp[a] = old_a.min(old_b.saturating_add(cost));
                dp[b] = old_b.min(old_a.saturating_add(cost));
            }
        }
    }
    let d = dp[usize::from(target)];
    (d != INF).then_some(d)
}

#[derive(Clone, Copy, Debug)]
pub struct Witness<'a> {
    /// Either 4 or 16.
    pub scale: u8,
    /// Exact unrounded sum of the row prices, in the witness's own units.
    pub numerator: u64,
    pub prices: &'a [u8],
    /// Optional exact physical-column slack, in the witness's own units.
    pub slack: Option<&'a [u8]>,
}

impl Witness<'_> {
    fn normalized(self) -> Option<(u8, u64)> {
        let factor = match self.scale { 4 => 4, 16 => 1, _ => return None };
        Some((factor, self.numerator.checked_mul(u64::from(factor))?))
    }
}

#[derive(Clone, Debug)]
pub struct BoxCosts {
    pub costs: [u16; MAX_LEFT + 1],
    pub limit: usize,
    pub rank_sum: usize,
}

impl BoxCosts {
    pub fn fits(&self, caps: BlockCaps) -> bool {
        let end = usize::from(caps.left.min(caps.total)).min(self.rank_sum);
        assert!(end <= self.limit, "convolution was built with a smaller left cap");
        for h in 0..=end {
            let r = self.costs[h];
            if r != u16::MAX && r <= caps.right && u32::from(r) + h as u32 <= u32::from(caps.total) {
                return true;
            }
        }
        false
    }
}

pub fn convolve_profiles(profiles: &[&[u8]], caps: BlockCaps) -> TileResult<BoxCosts> {
    if profiles.len() > MAX_TILES || profiles.iter().any(|p| p.is_empty() || p.len() > MAX_ROWS+1) {
        return Err("invalid tile profile dimensions");
    }
    let rank_sum = profiles.iter().map(|p| p.len()-1).sum::<usize>();
    let limit = usize::from(caps.left.min(caps.total)).min(rank_sum);
    let mut prev = [0u16; MAX_LEFT+1];
    let mut next = [u16::MAX; MAX_LEFT+1];
    for &p in profiles {
        for h in 0..=limit {
            let mut best = u16::MAX;
            for u in 0..=h.min(p.len()-1) {
                if p[u] != INF && prev[h-u] != u16::MAX {
                    best = best.min(prev[h-u] + u16::from(p[u]));
                }
            }
            next[h] = best;
        }
        std::mem::swap(&mut prev, &mut next);
    }
    prev[limit+1..].fill(u16::MAX);
    Ok(BoxCosts { costs: prev, limit, rank_sum })
}

pub struct Worker<'a> {
    pub matrix: &'a Matrix,
    pub catalog: &'a Catalog,
    syndrome: Vec<u16>,
    odd: Vec<u64>,
    marks: FootprintMarks,
    candidates: Vec<(i32, Reverse<u32>, usize)>,
    dp: Box<[u8; MAX_STATES]>,
    layer: Vec<u8>,
    queue: Vec<u16>,
    pairs: [(u16, u8); MAX_COLS],
    prices: Vec<u8>,
    slack: Vec<u8>,
    residual: Vec<u8>,
    residual_base: Option<u64>,
}

impl<'a> Worker<'a> {
    /// `catalog` must have been built or validated against `matrix`.
    pub fn new(matrix: &'a Matrix, catalog: &'a Catalog, odd: &[u64]) -> Self {
        let mut w = Self {
            matrix, catalog,
            syndrome: vec![0; catalog.tiles.len()],
            odd: vec![0; words(matrix.rows.len())],
            marks: FootprintMarks::new(matrix.cols.len()),
            candidates: Vec::with_capacity(catalog.tiles.len()),
            dp: Box::new([INF; MAX_STATES]),
            layer: vec![INF; MAX_STATES],
            queue: vec![0; MAX_STATES],
            pairs: [(0, 0); MAX_COLS],
            prices: vec![0; matrix.rows.len()],
            slack: vec![0; matrix.cols.len()],
            residual: vec![0; matrix.cols.len()],
            residual_base: None,
        };
        w.reset(odd);
        w
    }

    pub fn reset(&mut self, odd: &[u64]) {
        let n = self.odd.len();
        self.odd.copy_from_slice(&odd[..n]);
        for (id, s) in self.syndrome.iter_mut().enumerate() {
            *s = self.catalog.gather(id, odd);
        }
        self.residual_base = None;
    }

    pub fn syndromes(&self) -> &[u16] {
        &self.syndrome
    }

    pub fn toggle_row(&mut self, row: u16) {
        let r = usize::from(row);
        self.odd[r / 64] ^= 1u64 << (r % 64);
        let offsets = &self.catalog.offsets;
        for &(id, b) in &self.catalog.reverse[offsets[r] as usize..offsets[r+1] as usize] {
            self.syndrome[usize::from(id)] ^= 1u16 << b;
        }
        self.residual_base = None;
    }

    /// Used for select, forced select, and undo. A prohibition only changes F.
    pub fn toggle_column(&mut self, v: u16) {
        let m = self.matrix;
        for &r in &m.cols[usize::from(v)] {
            self.toggle_row(r);
        }
    }

    pub fn remaining_cost(&self) -> Option<(u64, &[u8])> {
        self.residual_base.map(|base| (base, self.residual.as_slice()))
    }

    fn install(&mut self, w: Witness<'_>, eligible: &[u64]) -> Option<u64> {
        let (factor, d) = w.normalized()?;
        let m = self.matrix;
        if eligible.len() < words(m.cols.len()) || w.prices.len() != m.rows.len()
            || w.slack.is_some_and(|s| s.len() != m.cols.len())
        {
            return None;
        }
        let mut sum = 0u64;
        for (r, &price) in w.prices.iter().enumerate() {
            if price > w.scale || (price != 0 && !bit(&self.odd, r)) {
                return None;
            }
            self.prices[r] = price * factor;
            sum += u64::from(self.prices[r]);
        }
        if sum != d {
            return None;
        }
        for (v, col) in m.cols.iter().enumerate() {
            let mut slack = 0;
            if bit(eligible, v) {
                slack = Q;
                for &r in col {
                    slack = slack.checked_sub(self.prices[usize::from(r)])?;
                }
                if w.slack.is_some_and(|s| u16::from(s[v]) * u16::from(factor) != u16::from(slack)) {
                    return None;
                }
            }
            self.slack[v] = slack;
        }
        Some(d)
    }

    fn mark_ids(&mut self, ids: &[usize]) -> bool {
        self.marks.clear();
        if ids.len() > MAX_TILES {
            return false;
        }
        for (i, &id) in ids.iter().enumerate() {
            let Some(t) = self.catalog.tiles.get(id) else { return false };
            if ids[..i].contains(&id) || !self.marks.try_mark(&t.cols) {
                return false;
            }
        }
        true
    }

    fn solve_marked(&mut self, ids: &[usize], eligible: &[u64], d: u64, old: Bound) -> Bound {
        let mut refund = 0u64;
        let mut local = 0u64;
        for &id in ids {
            let tile = &self.catalog.tiles[id];
            let shape = &self.catalog.shapes[tile.shape];
            let mut y = [0; MAX_ROWS];
            for (b, &r) in tile.rows.iter().enumerate() {
                y[b] = self.prices[usize::from(r)];
                // Any shared row of footprint-disjoint tiles has degree zero.
                if self.matrix.rows[usize::from(r)].is_empty() {
                    if bit(&self.odd, usize::from(r)) {
                        return Bound::Infeasible;
                    }
                } else {
                    refund += u64::from(y[b]);
                }
            }
            let mut n = 0;
            for (&v, &signature) in tile.cols.iter().zip(&shape.sig) {
                let v = usize::from(v);
                if !bit(eligible, v) {
                    continue;
                }
                let mut mask = signature;
                let mut cost = self.slack[v];
                while mask != 0 {
                    cost += y[mask.trailing_zeros() as usize];
                    mask &= mask - 1;
                }
                self.pairs[n] = (signature, cost);
                n += 1;
            }
            let Some(price) = live_min_16(shape.t, self.syndrome[id], &mut self.pairs[..n], &mut self.dp)
            else { return Bound::Infeasible };
            local += u64::from(price);
        }
        let repaired = d - refund + local;
        debug_assert!(repaired >= d);
        for (v, out) in self.residual.iter_mut().enumerate() {
            *out = if self.marks.contains(v) { 0 } else { self.slack[v] };
        }
        self.residual_base = Some(repaired);
        old.strengthen(repaired)
    }

    /// Exact direct kernel, including nodes outside the scheduling gap.
    pub fn repair_selected(
        &mut self, ids: &[usize], eligible: &[u64], witness: Witness<'_>, incumbent: Bound,
    ) -> Bound {
        self.residual_base = None;
        if incumbent == Bound::Infeasible {
            return incumbent;
        }
        let Some(d) = self.install(witness, eligible) else { return incumbent };
        let old = incumbent.strengthen(d);
        if ids.is_empty() || !self.mark_ids(ids) {
            return old;
        }
        self.solve_marked(ids, eligible, d, old)
    }

    pub fn repair(
        &mut self, eligible: &[u64], remaining: u64, witnesses: &[Witness<'_>], incumbent: Bound,
    ) -> Bound {
        self.residual_base = None;
        if incumbent.prunes(remaining) {
            return incumbent;
        }
        let mut best = None;
        for &w in witnesses {
            if let Some((_, value)) = w.normalized() {
                if best.is_some_and(|(d, _)| d >= value) {
                    continue;
                }
                if let Some(d) = self.install(w, eligible) {
                    best = Some((d, w));
                }
            }
        }
        let Some((d, witness)) = best else { return incumbent };
        let old = incumbent.strengthen(d);
        if old.prunes(remaining) || remaining.saturating_mul(u64::from(Q)) - d > 24 {
            return old;
        }
        // A later, invalid witness may have partially written worker scratch.
        if witnesses.len() > 1 {
            self.install(witness, eligible).expect("previously validated witness");
        }
        if self.matrix.rows.iter().enumerate().any(|(r, row)| row.is_empty() && bit(&self.odd, r)) {
            return Bound::Infeasible;
        }
        self.candidates.clear();
        for (id, tile) in self.catalog.tiles.iter().enumerate() {
            let s = self.syndrome[id];
            if s == 0 {
                continue;
            }
            let dist = self.catalog.shapes[tile.shape].dist[usize::from(s)];
            if dist == INF {
                return Bound::Infeasible;
            }
            let inside: i32 = tile.rows.iter().map(|&r| i32::from(self.prices[usize::from(r)])).sum();
            self.candidates.push((inside - i32::from(Q) * i32::from(dist), Reverse(s.count_ones()), id));
        }
        self.candidates.sort_unstable();
        let mut ids = [0usize; MAX_TILES];
        for seed in 0..self.candidates.len() {
            self.marks.clear();
            ids[0] = self.candidates[seed].2;
            self.marks.try_mark(&self.catalog.tiles[ids[0]].cols);
            let mut count = 1;
            for &(_, _, id) in &self.candidates {
                if id != ids[0] && self.marks.try_mark(&self.catalog.tiles[id].cols) {
                    ids[count] = id;
                    count += 1;
                    if count == MAX_TILES {
                        break;
                    }
                }
            }
            if count >= 2 {
                return self.solve_marked(&ids[..count], eligible, d, old);
            }
        }
        old
    }

    /// `None` uses the static table. With eligibility, rebuild only after a deletion.
    pub fn tile_profile(
        &mut self, id: usize, eligible: Option<&[u64]>, out: &mut [u8; MAX_ROWS+1],
    ) -> TileResult<usize> {
        let t = self.catalog.tiles.get(id).ok_or("unknown tile")?;
        let s = &self.catalog.shapes[t.shape];
        if !self.catalog.profiles {
            return Err("catalog has no physical-side profiles");
        }
        if eligible.is_some_and(|f| f.len() < words(self.matrix.cols.len())) {
            return Err("short eligibility bitset");
        }
        let target = self.syndrome[id];
        if eligible.is_none() || t.cols.iter().all(|&v| bit(eligible.unwrap(), usize::from(v))) {
            out[..=s.rank].copy_from_slice(s.target_profile(target).unwrap());
        } else {
            let f = eligible.unwrap();
            let mut masks = [0u16; MAX_COLS];
            let mut n = 0;
            let mut split = 0;
            for (side, range) in [(0, 0..s.nleft), (1, s.nleft..s.sig.len())] {
                let mut previous = 0;
                for i in range {
                    let mask = s.sig[i];
                    if bit(f, usize::from(t.cols[i])) && mask != previous {
                        masks[n] = mask;
                        previous = mask;
                        n += 1;
                    }
                }
                if side == 0 {
                    split = n;
                }
            }
            let states = 1usize << s.t;
            profile_layers(&masks[..split], &masks[split..n], s.rank, &mut self.dp[..states],
                &mut self.layer[..states], &mut self.queue[..states],
                |h, layer| out[h] = layer[usize::from(target)]);
        }
        Ok(s.rank+1)
    }

    pub fn box_costs(
        &mut self, ids: &[usize], eligible: Option<&[u64]>, caps: BlockCaps,
    ) -> TileResult<BoxCosts> {
        if !self.mark_ids(ids) {
            return Err("box requires distinct physical footprints");
        }
        let mut p = [[INF; MAX_ROWS+1]; MAX_TILES];
        let mut sizes = [0; MAX_TILES];
        for (i, &id) in ids.iter().enumerate() {
            sizes[i] = self.tile_profile(id, eligible, &mut p[i])?;
        }
        let slices: [&[u8]; MAX_TILES] = std::array::from_fn(|i| &p[i][..sizes[i]]);
        convolve_profiles(&slices[..ids.len()], caps)
    }

    pub fn box_feasible(
        &mut self, ids: &[usize], eligible: Option<&[u64]>, caps: BlockCaps,
    ) -> TileResult<bool> {
        Ok(self.box_costs(ids, eligible, caps)?.fits(caps))
    }
}

pub fn repair_or_incumbent(
    worker: Option<&mut Worker<'_>>, eligible: &[u64], remaining: u64,
    witnesses: &[Witness<'_>], incumbent: Bound,
) -> Bound {
    worker.map_or(incumbent, |w| w.repair(eligible, remaining, witnesses, incumbent))
}

/// Cryptographically validated `(Matrix, Catalog)` binding so tile probes can NEVER
/// be invoked with a mismatched matrix/catalog pair of equal dimensions.
#[derive(Clone, Debug)]
pub struct VerifiedTilePair {
    matrix: Matrix,
    catalog: Catalog,
}

impl VerifiedTilePair {
    /// Validate `catalog` against `matrix` (`Catalog::validate`) and bind them immutably.
    pub fn new(matrix: Matrix, catalog: Catalog) -> TileResult<Self> {
        catalog.validate(&matrix)?;
        Ok(Self { matrix, catalog })
    }

    pub fn matrix(&self) -> &Matrix {
        &self.matrix
    }

    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }
}

/// Lifetime-free reusable scratch for zero-allocation sparse `Local-Tile` scalar checks and
/// Dynamic D16 Neighborhood Repair (`#90`/`#92`/`#95`). Touches ONLY tiles incident to live odd
/// rows via `Catalog::{offsets, reverse}` instead of scanning all 635–1440 tiles!
pub struct TileProbeScratch {
    syndrome: Vec<u16>,
    touched_epoch: Vec<u32>,
    touched_tiles: Vec<u32>,
    epoch: u32,
    marks: FootprintMarks,
    candidates: Vec<(i32, Reverse<u32>, usize)>,
    dp: Box<[u8; MAX_STATES]>,
    pairs: [(u16, u8); MAX_COLS],
    prices: Vec<u8>,
    slack: Vec<u8>,
    odd_rows_ranked: Vec<(u16, u32)>,
}

impl Default for TileProbeScratch {
    fn default() -> Self {
        Self {
            syndrome: Vec::new(),
            touched_epoch: Vec::new(),
            touched_tiles: Vec::new(),
            epoch: 0,
            marks: FootprintMarks::new(0),
            candidates: Vec::new(),
            dp: Box::new([INF; MAX_STATES]),
            pairs: [(0, 0); MAX_COLS],
            prices: Vec::new(),
            slack: Vec::new(),
            odd_rows_ranked: Vec::new(),
        }
    }
}

impl TileProbeScratch {
    fn ensure_sized(&mut self, n_cols: usize, n_rows: usize, n_tiles: usize) {
        if self.syndrome.len() < n_tiles {
            self.syndrome.resize(n_tiles, 0);
            self.touched_epoch.resize(n_tiles, 0);
        }
        if self.marks.ncols < n_cols {
            self.marks = FootprintMarks::new(n_cols);
        }
        if self.prices.len() < n_rows {
            self.prices.resize(n_rows, 0);
        }
        if self.slack.len() < n_cols {
            self.slack.resize(n_cols, 0);
        }
    }

    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.touched_epoch.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }

    /// Populate `touched_tiles` and `syndrome[tid]` ONLY for tiles hit by odd rows in `odd_words`.
    fn gather_touched(&mut self, catalog: &Catalog, n_rows: usize, odd_words: &[u64]) {
        let ep = self.next_epoch();
        self.touched_tiles.clear();
        for (wi, &word0) in odd_words.iter().enumerate() {
            let mut w = word0;
            let base = wi << 6;
            if base >= n_rows {
                break;
            }
            while w != 0 {
                let r = base + (w.trailing_zeros() as usize);
                w &= w - 1;
                if r >= n_rows {
                    break;
                }
                let lo = catalog.offsets[r] as usize;
                let hi = catalog.offsets[r + 1] as usize;
                for &(tid_u16, bit_pos) in &catalog.reverse[lo..hi] {
                    let tid = usize::from(tid_u16);
                    if self.touched_epoch[tid] != ep {
                        self.touched_epoch[tid] = ep;
                        self.syndrome[tid] = 0;
                        self.touched_tiles.push(u32::from(tid_u16));
                    }
                    self.syndrome[tid] |= 1u16 << bit_pos;
                }
            }
        }
    }

    /// Fast sparse scalar check (`eff_b <= 5`): inspects ONLY tiles touching an odd row!
    /// Accepts ONLY a pre-validated `VerifiedTilePair` so mismatched matrices are impossible.
    pub fn check_raw_dist_exceeds(
        &mut self,
        pair: &VerifiedTilePair,
        odd_words: &[u64],
        eff_b: usize,
    ) -> bool {
        let matrix = &pair.matrix;
        let catalog = &pair.catalog;
        let n_rows = matrix.rows.len();
        let n_tiles = catalog.tiles.len();
        if n_rows == 0
            || n_tiles == 0
            || catalog.offsets.len() != n_rows + 1
            || catalog.offsets[n_rows] as usize > catalog.reverse.len()
        {
            return false;
        }
        self.ensure_sized(matrix.cols.len(), n_rows, n_tiles);
        self.gather_touched(catalog, n_rows, odd_words);
        for &tid_u32 in &self.touched_tiles {
            let tid = tid_u32 as usize;
            let Some(tile) = catalog.tiles.get(tid) else {
                continue;
            };
            let Some(shape) = catalog.shapes.get(tile.shape) else {
                continue;
            };
            let s = self.syndrome[tid];
            if s == 0 {
                continue;
            }
            let Some(&dist) = shape.dist.get(usize::from(s)) else {
                continue;
            };
            if dist == INF || usize::from(dist) > eff_b {
                return true;
            }
        }
        false
    }

    /// Zero-allocation sparse Dynamic D16 Neighborhood Repair (`#55`/`#92`/`#95`):
    /// accepts ONLY a pre-validated `VerifiedTilePair`, builds a certified scale-16 odd-row packing
    /// directly in scratch, then upgrades up to `MAX_TILES` footprint-disjoint odd-bearing tiles
    /// via exact `live_min_16` DP ONLY when `16 * remaining - d <= 24`!
    pub fn repair_sparse_d16(
        &mut self,
        pair: &VerifiedTilePair,
        odd_words: &[u64],
        eligible: &[u64],
        remaining: u64,
    ) -> Bound {
        let matrix = &pair.matrix;
        let catalog = &pair.catalog;
        let n_cols = matrix.cols.len();
        let n_rows = matrix.rows.len();
        let n_tiles = catalog.tiles.len();
        if n_cols == 0
            || n_rows == 0
            || n_tiles == 0
            || eligible.len() < words(n_cols)
            || catalog.offsets.len() != n_rows + 1
            || catalog.offsets[n_rows] as usize > catalog.reverse.len()
        {
            return Bound::Finite(0);
        }
        self.ensure_sized(n_cols, n_rows, n_tiles);
        self.prices[..n_rows].fill(0);
        for v in 0..n_cols {
            self.slack[v] = if bit(eligible, v) { Q } else { 0 };
        }
        self.odd_rows_ranked.clear();
        for (wi, &word0) in odd_words.iter().enumerate() {
            let mut w = word0;
            let base = wi << 6;
            if base >= n_rows {
                break;
            }
            while w != 0 {
                let r = base + (w.trailing_zeros() as usize);
                w &= w - 1;
                if r < n_rows {
                    let mut deg = 0u16;
                    for &v in &matrix.rows[r] {
                        if bit(eligible, usize::from(v)) {
                            deg = deg.saturating_add(1);
                        }
                    }
                    if deg == 0 {
                        return Bound::Infeasible;
                    }
                    self.odd_rows_ranked.push((deg, r as u32));
                }
            }
        }
        if self.odd_rows_ranked.is_empty() {
            return Bound::Finite(0);
        }
        self.odd_rows_ranked.sort_unstable();
        let mut d = 0u64;
        for idx in 0..self.odd_rows_ranked.len() {
            let r = self.odd_rows_ranked[idx].1 as usize;
            let mut min_sl = Q;
            for &v in &matrix.rows[r] {
                let vi = usize::from(v);
                if bit(eligible, vi) && self.slack[vi] < min_sl {
                    min_sl = self.slack[vi];
                }
            }
            if min_sl > 0 {
                self.prices[r] = min_sl;
                for &v in &matrix.rows[r] {
                    let vi = usize::from(v);
                    if bit(eligible, vi) {
                        self.slack[vi] -= min_sl;
                    }
                }
                d += u64::from(min_sl);
            }
        }
        let budget16 = remaining.saturating_mul(u64::from(Q));
        if d > budget16 {
            return Bound::Finite(d);
        }
        if budget16 - d > 24 {
            return Bound::Finite(d);
        }

        self.gather_touched(catalog, n_rows, odd_words);
        self.candidates.clear();
        for &tid_u32 in &self.touched_tiles {
            let id = tid_u32 as usize;
            let s = self.syndrome[id];
            if s == 0 {
                continue;
            }
            let tile = &catalog.tiles[id];
            let dist = catalog.shapes[tile.shape].dist[usize::from(s)];
            if dist == INF {
                return Bound::Infeasible;
            }
            let inside: i32 = tile
                .rows
                .iter()
                .map(|&r| i32::from(self.prices[usize::from(r)]))
                .sum();
            self.candidates
                .push((inside - i32::from(Q) * i32::from(dist), Reverse(s.count_ones()), id));
        }
        self.candidates.sort_unstable();
        let mut ids = [0usize; MAX_TILES];
        let seed_cap = self.candidates.len().min(8);
        for seed in 0..seed_cap {
            self.marks.clear();
            ids[0] = self.candidates[seed].2;
            self.marks.try_mark(&catalog.tiles[ids[0]].cols);
            let mut count = 1usize;
            for &(_, _, id) in &self.candidates {
                if id != ids[0] && self.marks.try_mark(&catalog.tiles[id].cols) {
                    ids[count] = id;
                    count += 1;
                    if count == MAX_TILES {
                        break;
                    }
                }
            }
            if count >= 2 || (count == 1 && self.candidates[seed].0 < 0) {
                let mut refund = 0u64;
                let mut local = 0u64;
                for &id in &ids[..count] {
                    let tile = &catalog.tiles[id];
                    let shape = &catalog.shapes[tile.shape];
                    let mut y = [0u8; MAX_ROWS];
                    for (b, &r) in tile.rows.iter().enumerate() {
                        y[b] = self.prices[usize::from(r)];
                        if matrix.rows[usize::from(r)].is_empty() {
                            if bit(odd_words, usize::from(r)) {
                                return Bound::Infeasible;
                            }
                        } else {
                            refund += u64::from(y[b]);
                        }
                    }
                    let mut n_pairs = 0usize;
                    for (&v, &signature) in tile.cols.iter().zip(&shape.sig) {
                        let vi = usize::from(v);
                        if !bit(eligible, vi) {
                            continue;
                        }
                        let mut mask = signature;
                        let mut cost = self.slack[vi];
                        while mask != 0 {
                            cost += y[mask.trailing_zeros() as usize];
                            mask &= mask - 1;
                        }
                        self.pairs[n_pairs] = (signature, cost);
                        n_pairs += 1;
                    }
                    let Some(price) = live_min_16(
                        shape.t,
                        self.syndrome[id],
                        &mut self.pairs[..n_pairs],
                        &mut self.dp,
                    ) else {
                        return Bound::Infeasible;
                    };
                    local += u64::from(price);
                }
                let repaired = d - refund + local;
                return Bound::Finite(repaired.max(d));
            }
        }
        Bound::Finite(d)
    }
}

pub fn sha256(input: &[u8]) -> [u8; 32] {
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
    let mut state = [
        0x6a09e667u32,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19,
    ];
    let mut tail = [0u8; 128];
    let mut full = input.chunks_exact(64);
    let rem = full.remainder();
    let end = if rem.len() < 56 { 64 } else { 128 };
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    tail[end-8..end].copy_from_slice(&(input.len() as u64).wrapping_mul(8).to_be_bytes());
    for block in full.by_ref().chain(tail[..end].chunks_exact(64)) {
        let mut w = [0u32; 64];
        for (i, bytes) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        for i in 16..64 {
            let (x, y) = (w[i-15], w[i-2]);
            w[i] = w[i-16].wrapping_add(x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3))
                .wrapping_add(w[i-7]).wrapping_add(y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10));
        }
        let [mut a,mut b,mut c,mut d,mut e,mut f,mut g,mut h] = state;
        for i in 0..64 {
            let t = h.wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ (!e & g)).wrapping_add(K[i]).wrapping_add(w[i]);
            let u = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d.wrapping_add(t);
            d = c; c = b; b = a; a = t.wrapping_add(u);
        }
        for (s, v) in state.iter_mut().zip([a,b,c,d,e,f,g,h]) {
            *s = s.wrapping_add(v);
        }
    }
    let mut out = [0; 32];
    for (bytes, x) in out.chunks_exact_mut(4).zip(state) {
        bytes.copy_from_slice(&x.to_be_bytes());
    }
    out
}

/// Canonical bytes for an already validated matrix.
pub fn matrix_order_preimage(m: &Matrix) -> Vec<u8> {
    let mut bytes = b"W35TILE1".to_vec();
    bytes.push(m.sector);
    bytes.extend_from_slice(&(m.cols.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(m.rows.len() as u32).to_le_bytes());
    for &id in m.row_order.iter().chain(&m.col_order) {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    for (v, rows) in m.cols.iter().enumerate() {
        bytes.push(m.blocks.as_ref().map_or(0xff, |b| b[v]));
        bytes.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        for &r in rows {
            bytes.extend_from_slice(&u32::from(r).to_le_bytes());
        }
    }
    bytes
}

pub fn matrix_order_digest(m: &Matrix) -> [u8; 32] {
    sha256(&matrix_order_preimage(m))
}

const STRIDES: [usize; 9] = [16, 2, 16, 2, 2, 1, 1, 4, 4];

fn put_count(out: &mut Vec<u8>, n: usize) -> TileResult<()> {
    out.extend_from_slice(&u32::try_from(n).map_err(|_| "tile count exceeds u32")?.to_le_bytes());
    Ok(())
}

// Callers slice complete fixed-width records before reading their fields.
fn wire16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i+2].try_into().unwrap())
}
fn wire32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i+4].try_into().unwrap())
}
fn wire64(b: &[u8], i: usize) -> TileResult<usize> {
    usize::try_from(u64::from_le_bytes(b[i..i+8].try_into().unwrap()))
        .map_err(|_| "tile offset exceeds usize")
}
fn wire_words(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|x| wire16(x, 0)).collect()
}

pub fn encode_tile_section(m: &Matrix, c: &Catalog) -> TileResult<Vec<u8>> {
    c.validate(m)?;
    let mut a: [Vec<u8>; 9] = std::array::from_fn(|_| Vec::new());
    for s in &c.shapes {
        let starts = [a[1].len()/2, a[5].len(), if c.profiles { a[6].len() } else { u32::MAX as usize }];
        a[0].extend_from_slice(&[s.t as u8, s.rank as u8, s.sig.len() as u8, s.nleft as u8]);
        for n in starts { put_count(&mut a[0], n)?; }
        for v in &s.sig { a[1].extend_from_slice(&v.to_le_bytes()); }
        a[5].extend_from_slice(&s.dist);
        a[6].extend_from_slice(&s.profile);
    }
    for t in &c.tiles {
        let fields = [t.shape, a[3].len()/2, a[4].len()/2, usize::from(t.rows[0])];
        for n in fields { put_count(&mut a[2], n)?; }
        for r in &t.rows { a[3].extend_from_slice(&r.to_le_bytes()); }
        for v in &t.cols { a[4].extend_from_slice(&v.to_le_bytes()); }
    }
    for o in &c.offsets { a[7].extend_from_slice(&o.to_le_bytes()); }
    for &(id, b) in &c.reverse {
        a[8].extend_from_slice(&id.to_le_bytes());
        a[8].extend_from_slice(&[b, 0]);
    }
    let mut out = b"W35TILE\0".to_vec();
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&[m.sector, u8::from(c.profiles)]);
    for n in [m.cols.len(), m.rows.len(), 9] { put_count(&mut out, n)?; }
    out.extend_from_slice(&matrix_order_digest(m));
    out.extend_from_slice(&64u64.to_le_bytes());
    let mut offset = 64usize + 9*32;
    for (i, payload) in a.iter().enumerate() {
        out.extend_from_slice(&((i+1) as u16).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        put_count(&mut out, 0)?;
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        put_count(&mut out, payload.len()/STRIDES[i])?;
        put_count(&mut out, STRIDES[i])?;
        offset = offset.checked_add(payload.len()).ok_or("tile section overflow")?;
    }
    for bytes in a { out.extend_from_slice(&bytes); }
    Ok(out)
}

struct WireAreas<'a> {
    raw: [&'a [u8]; 9],
    copied: [usize; 9],
    spans: [Vec<(usize, usize)>; 9],
}

impl<'a> WireAreas<'a> {
    fn take(&mut self, k: usize, first: u32, count: usize) -> TileResult<&'a [u8]> {
        let start = (first as usize).checked_mul(STRIDES[k]).ok_or("tile index overflow")?;
        let len = count.checked_mul(STRIDES[k]).ok_or("tile size overflow")?;
        let end = start.checked_add(len).ok_or("tile span overflow")?;
        let slice = self.raw[k].get(start..end).ok_or("tile span outside array")?;
        if len > self.raw[k].len() - self.copied[k] {
            return Err("aliased tile payload");
        }
        self.copied[k] += len;
        if len != 0 { self.spans[k].push((start, end)); }
        Ok(slice)
    }
}

fn disjoint_extents(spans: &mut [(usize, usize)]) -> bool {
    spans.sort_unstable();
    spans.windows(2).all(|p| p[0].1 <= p[1].0)
}

pub fn decode_tile_section(m: &Matrix, bytes: &[u8]) -> TileResult<Catalog> {
    m.validate()?;
    if bytes.len() < 64 || &bytes[..8] != b"W35TILE\0" || wire16(bytes, 8) != 1
        || bytes[10] != m.sector || bytes[11] > 1
        || wire32(bytes, 12) as usize != m.cols.len() || wire32(bytes, 16) as usize != m.rows.len()
        || wire32(bytes, 20) != 9 || bytes[24..56] != matrix_order_digest(m)
    {
        return Err("stale or invalid tile header");
    }
    let profiles = bytes[11] != 0;
    if profiles && m.blocks.is_none() { return Err("missing profile partition"); }
    let dir = wire64(bytes, 56)?;
    let dir_end = dir.checked_add(9*32).ok_or("directory overflow")?;
    let directory = bytes.get(dir..dir_end).ok_or("truncated tile directory")?;
    let mut extents = vec![(0, 64), (dir, dir_end)];
    let mut a = WireAreas {
        raw: [&[]; 9], copied: [0; 9], spans: std::array::from_fn(|_| Vec::new()),
    };
    let mut seen = [false; 9];
    for e in directory.chunks_exact(32) {
        let kind = usize::from(wire16(e, 0));
        if !(1..=9).contains(&kind) || wire16(e, 2) != 1 || wire32(e, 4) != 0 {
            return Err("unknown tile array");
        }
        let k = kind-1;
        let start = wire64(e, 8)?;
        let len = wire64(e, 16)?;
        let count = wire32(e, 24) as usize;
        if seen[k] || wire32(e, 28) as usize != STRIDES[k] || count.checked_mul(STRIDES[k]) != Some(len) {
            return Err("invalid tile array descriptor");
        }
        seen[k] = true;
        let end = start.checked_add(len).ok_or("array extent overflow")?;
        a.raw[k] = bytes.get(start..end).ok_or("truncated tile array")?;
        if len != 0 { extents.push((start, end)); }
    }
    let tile_count = a.raw[2].len()/16;
    if !disjoint_extents(&mut extents) || tile_count > 65536
        || a.raw[7].len() != 4*(m.rows.len()+1) || a.raw[0].len()/16 > tile_count
        || a.raw[8].len()/4 != a.raw[3].len()/2 || a.raw[8].len()/4 > MAX_ROWS*tile_count
    {
        return Err("invalid tile section extents");
    }
    let mut shapes = Vec::new();
    let descriptors = a.raw[0];
    for b in descriptors.chunks_exact(16) {
        let (t, rank, k, nleft) = (usize::from(b[0]), usize::from(b[1]), usize::from(b[2]), usize::from(b[3]));
        if !(1..=MAX_ROWS).contains(&t) || rank > t || k > MAX_COLS || nleft > k {
            return Err("invalid tile shape");
        }
        let sig = wire_words(a.take(1, wire32(b, 4), k)?);
        let dist = a.take(5, wire32(b, 8), 1usize << t)?.to_vec();
        let profile = if profiles {
            a.take(6, wire32(b, 12), (1usize << t)*(rank+1))?.to_vec()
        } else if nleft == 0 && wire32(b, 12) == u32::MAX {
            Vec::new()
        } else {
            return Err("unexpected tile profile");
        };
        shapes.push(Shape { t, rank, nleft, sig, dist, profile });
    }
    let mut tiles = Vec::new();
    let descriptors = a.raw[2];
    for b in descriptors.chunks_exact(16) {
        let shape = wire32(b, 0) as usize;
        let s = shapes.get(shape).ok_or("unknown tile shape")?;
        let rows = wire_words(a.take(3, wire32(b, 4), s.t)?);
        let cols = wire_words(a.take(4, wire32(b, 8), s.sig.len())?);
        if wire32(b, 12) != u32::from(rows[0]) { return Err("invalid tile center"); }
        tiles.push(Tile { shape, rows, cols });
    }
    for k in [1, 3, 4, 5, 6] {
        if a.copied[k] != a.raw[k].len() || !disjoint_extents(&mut a.spans[k]) {
            return Err("overlapping or unclaimed tile data");
        }
    }
    let offsets = a.raw[7].chunks_exact(4).map(|b| wire32(b, 0)).collect();
    let mut reverse = Vec::new();
    for b in a.raw[8].chunks_exact(4) {
        if b[3] != 0 { return Err("nonzero reverse entry reserved byte"); }
        reverse.push((wire16(b, 0), b[2]));
    }
    let cat = Catalog { shapes, tiles, offsets, reverse, profiles };
    cat.validate(m)?;
    Ok(cat)
}

/// Wave-4 Design 3 (`#59` GO #1): Exact sparse lookup through weight 4 and Isolated-Root
/// Dynamic D16 Repair for high-ball PP/ASYM codes (`994`/`996`/`620`/`684`, `|S| <= 32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitProbe {
    Exact(u8),
    AtLeast(u8),
    Infeasible,
}

#[derive(Clone, Debug)]
pub struct SparseFour {
    pub singles: Box<[u32]>,
    pub pairs: Box<[u32]>,
    pub basis: [u32; 32],
}

impl SparseFour {
    /// Compile distinct nonzero `u32` column masks into a sorted single/pair XOR index
    /// and a 32-bit GF(2) echelon span basis.
    pub fn compile(raw_masks: &[u32]) -> Self {
        let mut singles: Vec<u32> = raw_masks.iter().copied().filter(|&m| m != 0).collect();
        singles.sort_unstable();
        singles.dedup();
        let mut basis = [0u32; 32];
        for &m in &singles {
            let mut x = m;
            while x != 0 {
                let b = 31 - x.leading_zeros() as usize;
                if basis[b] != 0 {
                    x ^= basis[b];
                } else {
                    basis[b] = x;
                    break;
                }
            }
        }
        let mut pairs = Vec::with_capacity(singles.len().saturating_mul(singles.len().saturating_sub(1)) / 2);
        for i in 0..singles.len() {
            for j in (i + 1)..singles.len() {
                let x = singles[i] ^ singles[j];
                if x != 0 {
                    pairs.push(x);
                }
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        Self {
            singles: singles.into_boxed_slice(),
            pairs: pairs.into_boxed_slice(),
            basis,
        }
    }

    pub fn in_span(&self, mut target: u32) -> bool {
        while target != 0 {
            let b = 31 - target.leading_zeros() as usize;
            if self.basis[b] == 0 {
                return false;
            }
            target ^= self.basis[b];
        }
        true
    }

    pub fn probe_through_three(&self, target: u32) -> UnitProbe {
        if target == 0 {
            return UnitProbe::Exact(0);
        }
        if !self.in_span(target) {
            return UnitProbe::Infeasible;
        }
        if self.singles.binary_search(&target).is_ok() {
            return UnitProbe::Exact(1);
        }
        if self.pairs.binary_search(&target).is_ok() {
            return UnitProbe::Exact(2);
        }
        for &a in self.singles.iter() {
            if self.pairs.binary_search(&(target ^ a)).is_ok() {
                return UnitProbe::Exact(3);
            }
        }
        UnitProbe::AtLeast(4)
    }

    pub fn probe_through_four(&self, target: u32) -> UnitProbe {
        match self.probe_through_three(target) {
            UnitProbe::AtLeast(4) => {
                for &p in self.pairs.iter() {
                    if self.pairs.binary_search(&(target ^ p)).is_ok() {
                        return UnitProbe::Exact(4);
                    }
                }
                UnitProbe::AtLeast(5)
            }
            other => other,
        }
    }
}

/// Verified isolated-root tile (`|S| <= 32`) caching exact root cost `f_S(e_r) in {3, 4}`
/// for fast ~2 ns bitmask gate `s|_S == e_r` on PP/ASYM codes (`994`/`996`/`620`/`684`).
#[derive(Clone, Debug)]
pub struct IsolatedRootTile {
    pub rows: Box<[u16]>,      // rows[0] = root r; len <= 32
    pub footprint: Box<[u16]>, // complete physical column IDs touching rows
    pub root_cost: u8,         // verified f_S(e_r)
}

impl IsolatedRootTile {
    /// Build and cryptographically verify `root_cost = f_S(e_r)` directly against `m`.
    pub fn build_verified(m: &Matrix, rows: Vec<u16>) -> TileResult<Self> {
        if rows.is_empty() || rows.len() > 32 || !distinct(&rows) {
            return Err("invalid isolated-root tile rows");
        }
        let mut pos = BTreeMap::new();
        let mut cols = BTreeSet::new();
        for (bit_idx, &r) in rows.iter().enumerate() {
            let row = m.rows.get(usize::from(r)).ok_or("isolated-root row out of range")?;
            pos.insert(r, bit_idx);
            cols.extend(row.iter().copied());
        }
        let footprint: Vec<u16> = cols.into_iter().collect();
        let mut masks = Vec::with_capacity(footprint.len());
        for &v in &footprint {
            let mut mask = 0u32;
            for &r in &m.cols[usize::from(v)] {
                if let Some(&b) = pos.get(&r) {
                    mask |= 1u32 << b;
                }
            }
            if mask != 0 {
                masks.push(mask);
            }
        }
        let sparse = SparseFour::compile(&masks);
        let root_cost = match sparse.probe_through_four(1u32) {
            UnitProbe::Exact(k) => k,
            UnitProbe::AtLeast(k) => k,
            UnitProbe::Infeasible => return Err("isolated-root syndrome infeasible"),
        };
        Ok(Self {
            rows: rows.into_boxed_slice(),
            footprint: footprint.into_boxed_slice(),
            root_cost,
        })
    }

    /// Fast ~2 ns live gate: returns `Some(root_cost)` iff `odd_rows|_S == e_r` (only root odd).
    #[inline]
    pub fn match_isolated_root(&self, odd_rows: &[u64]) -> Option<u8> {
        if !bit(odd_rows, usize::from(self.rows[0])) {
            return None;
        }
        for &r in &self.rows[1..] {
            if bit(odd_rows, usize::from(r)) {
                return None;
            }
        }
        Some(self.root_cost)
    }

    /// Sound weighted handoff for uniform or arbitrary column budget allocations `alloc[v]`:
    /// sums the `root_cost` smallest allocated costs on distinct live footprint qubits.
    pub fn weighted_lower_bound(&self, odd_rows: &[u64], eligible: &[u64], alloc: &[u8]) -> Option<u64> {
        let k = usize::from(self.match_isolated_root(odd_rows)?);
        let mut costs: Vec<u8> = self
            .footprint
            .iter()
            .copied()
            .filter(|&v| bit(eligible, usize::from(v)))
            .map(|v| alloc[usize::from(v)])
            .collect();
        if costs.len() < k {
            return None; // Fewer than k eligible qubits -> even stronger (infeasible), caller checks!
        }
        costs.select_nth_unstable(k - 1);
        Some(costs[..k].iter().map(|&c| u64::from(c)).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(nrows: usize, cols: &[u16], sides: Option<Vec<u8>>) -> Matrix {
        let mut rows = vec![Vec::new(); nrows];
        for (v, &mask) in cols.iter().enumerate() {
            for (r, row) in rows.iter_mut().enumerate() {
                if mask >> r & 1 != 0 { row.push(v as u16); }
            }
        }
        Matrix::from_rows(0, cols.len(), rows, sides).unwrap()
    }

    fn d16(prices: &[u8]) -> Witness<'_> {
        Witness {
            scale: 16, numerator: prices.iter().copied().map(u64::from).sum(),
            prices, slack: None,
        }
    }

    fn caps(left: u16, right: u16, total: u16) -> BlockCaps {
        BlockCaps { left, right, total }
    }

    #[test]
    fn bb_histogram_profile_and_identity() {
        let (w, h) = (13, 11);
        let n = w*h;
        let mut rows = vec![Vec::new(); n];
        for (side, shifts) in [[(0,0),(1,0),(0,1)], [(0,0),(2,0),(0,3)]].iter().enumerate() {
            for q in 0..n {
                for &(dx, dy) in shifts {
                    let r = (q % w + dx) % w + w*((q / w + dy) % h);
                    rows[r].push((side*n + q) as u16);
                }
            }
        }
        let m = Matrix::from_rows(0, 2*n, rows, Some((0..2*n).map(|v| (v/n) as u8).collect())).unwrap();
        let cat = Catalog::for_code(&m, "bb_2304_w6", &[]).unwrap();
        assert_eq!((cat.tiles.len(), cat.shapes.len(), cat.max_site_fanout(&m)), (143, 1, 39));
        let s = &cat.shapes[0];
        assert_eq!((s.t,s.rank,s.nleft,s.sig.len()-s.nleft,s.dist[1]), (13,13,28,29,3));
        assert_eq!((s.dist.len(), s.profile.len()), (8192, 114688));
        let mut hist = [0usize; 7];
        for (a, &d) in s.dist.iter().enumerate() {
            hist[usize::from(d)] += 1;
            let p = s.target_profile(a as u16).unwrap();
            assert_eq!(d, p.iter().enumerate().map(|(h,&r)| r.saturating_add(h as u8)).min().unwrap());
        }
        assert_eq!(hist, [1,27,305,1630,3474,2451,304]);
        cat.validate(&m).unwrap();
        let masks: Vec<_> = (0..13).map(|i| 1u16 << i).collect();
        let identity = Shape::new(13, &masks, 0, false).unwrap();
        assert_eq!(identity.dist[8191], 13);
        let mut pairs: Vec<_> = masks.iter().map(|&v| (v, Q)).collect();
        assert_eq!(live_min_16(13, 8191, &mut pairs, &mut [INF; MAX_STATES]), Some(208));
    }

    #[test]
    fn rank_deficiency_and_live_duplicates() {
        let s = Shape::new(3, &[3,3,3], 2, true).unwrap();
        assert_eq!((s.rank, s.dist.len(), s.profile.len()), (1,8,16));
        assert_eq!(s.target_profile(3), Some(&[1,0][..]));
        assert_eq!(s.target_profile(1), Some(&[INF,INF][..]));
        assert_eq!(s.dist[1], INF);
        assert_eq!(s.right_cost(3, 65535), Some(0));
        let mut dp = [INF; MAX_STATES];
        assert_eq!(live_min_16(3,0,&mut [],&mut dp), Some(0));
        assert_eq!(live_min_16(3,1,&mut [],&mut dp), None);
        assert_eq!(live_min_16(3,3,&mut [(3,16),(3,0)],&mut dp), Some(0));
        assert_eq!(live_min_16(3,3,&mut [(3,16)],&mut dp), Some(16));

        let m = matrix(2, &[1,3], None);
        let c = Catalog::from_tiles(&m, &[vec![0]], false).unwrap();
        let mut w = Worker::new(&m, &c, &[3]);
        let witness = d16(&[0,16]);
        assert_eq!(w.repair_selected(&[0], &[3], witness, Bound::Finite(16)), Bound::Finite(16));
        assert_eq!(w.repair_selected(&[0], &[1], witness, Bound::Finite(16)), Bound::Finite(32));
        assert_eq!(w.repair_selected(&[0], &[0], witness, Bound::Finite(16)), Bound::Infeasible);
    }

    #[test]
    fn physical_boundary_and_seed_retry() {
        let m = matrix(4, &[3,6,12], Some(vec![0,1,0]));
        let cat = Catalog::from_tiles(&m, &[vec![0,1],vec![2,3]], true).unwrap();
        let mut worker = Worker::new(&m, &cat, &[9]);
        for (t, &a) in cat.tiles.iter().zip(worker.syndromes()) {
            assert_eq!(cat.shapes[t.shape].dist[usize::from(a)], 2);
        }
        let global = Catalog::from_tiles(&m, &[vec![0,1,2,3]], false).unwrap();
        assert_eq!(global.shapes[0].dist[9], 3);
        let mut marks = FootprintMarks::new(3);
        assert!(marks.try_mark(&cat.tiles[0].cols));
        assert!(!marks.try_mark(&cat.tiles[1].cols));
        assert!(marks.contains(1));
        assert!(!marks.contains(2));
        assert!(worker.box_costs(&[0,1], None, caps(3,3,3)).is_err());
        assert_eq!(worker.repair_selected(&[0,1], &[7], d16(&[0;4]), Bound::Finite(0)), Bound::Finite(0));

        let m = matrix(2, &[1,2], None);
        let c = Catalog::from_tiles(&m, &[vec![0,1],vec![0],vec![1]], false).unwrap();
        let mut w = Worker::new(&m, &c, &[3]);
        assert_eq!(w.repair(&[3], 1, &[d16(&[0,0])], Bound::Finite(0)), Bound::Finite(32));
    }

    #[test]
    fn improvement_equality_trigger_and_coker() {
        let m = matrix(4, &[3,2,12,8], None);
        let cat = Catalog::from_tiles(&m, &[vec![0,1],vec![2,3]], false).unwrap();
        let mut w = Worker::new(&m, &cat, &[5]);
        let quarter = Witness { scale: 4, numerator: 8, prices: &[4,0,4,0], slack: Some(&[0,4,0,4]) };
        let old = Bound::Finite(32);
        let repaired = w.repair(&[15], 3, &[d16(&[0;4]),quarter], old);
        assert_eq!(repaired, Bound::Finite(64));
        assert!(repaired.prunes(3));
        assert_eq!(w.repair(&[15], 4, &[quarter], old), old);
        assert_eq!(w.remaining_cost(), None);
        let tight = w.repair_selected(&[0,1], &[15], quarter, old);
        assert_eq!(tight, Bound::Finite(64));
        assert!(!tight.prunes(4));
        assert_eq!(w.remaining_cost(), Some((64,&[0,0,0,0][..])));
        assert_eq!(w.repair(&[15], 1, &[quarter], old), old);
        assert_eq!(w.repair(&[15], 3, &[], old), old);
        assert_eq!(repair_or_incumbent(None, &[15], 3, &[quarter], old), old);

        let m = matrix(2, &[1,2], None);
        let c = Catalog::from_tiles(&m, &[vec![0],vec![1]], false).unwrap();
        let mut w = Worker::new(&m, &c, &[3]);
        assert_eq!(w.repair(&[3],2,&[d16(&[16,16])],old), old);

        let m = matrix(3, &[3,2,4], None);
        let c = Catalog::from_tiles(&m, &[vec![0,1],vec![2]], false).unwrap();
        let mut w = Worker::new(&m, &c, &[5]);
        let witness = Witness { scale: 16, numerator: 32, prices: &[16,0,16], slack: Some(&[0,16,0]) };
        let repaired = w.repair(&[7],3,&[witness],old);
        assert_eq!(repaired, Bound::Finite(48));
        assert!(!repaired.prunes(3));
        let (base, remaining) = w.remaining_cost().unwrap();
        assert_eq!(base + remaining.iter().copied().map(u64::from).sum::<u64>(), 48);
        assert_eq!(base + witness.slack.unwrap().iter().copied().map(u64::from).sum::<u64>(), 64);
        assert_eq!(w.repair_selected(&[0,1], &[7], witness, Bound::Finite(50)), Bound::Finite(50));
        assert_eq!(w.remaining_cost().unwrap().0, 48);
    }

    #[test]
    fn nonconvex_box_all_live_caps() {
        let masks = [4u16,5,2,3,32,40,16,24];
        let m = matrix(6, &masks, Some(vec![0,0,1,1,0,0,1,1]));
        let cat = Catalog::from_tiles(&m, &[vec![0,1,2],vec![3,4,5]], true).unwrap();
        let mut worker = Worker::new(&m, &cat, &[1]);
        assert_eq!(&cat.shapes[0].target_profile(1).unwrap()[..3], &[2,2,0]);
        assert!(!worker.box_feasible(&[0], None, caps(1,1,2)).unwrap());
        assert!(worker.box_feasible(&[0], None, caps(1,2,2)).unwrap());
        let mut profiles = [[[INF; 4]; 8]; 16];
        for (f, targets) in profiles.iter_mut().enumerate() {
            for (s, p) in targets.iter_mut().enumerate() {
                worker.reset(&[s as u64]);
                let mut out = [INF; MAX_ROWS+1];
                assert_eq!(worker.tile_profile(0,Some(&[f as u64]),&mut out).unwrap(), 4);
                p.copy_from_slice(&out[..4]);
            }
        }
        let mut syn = [0usize; 256];
        for u in 1usize..256 {
            syn[u] = syn[u & (u-1)] ^ usize::from(masks[u.trailing_zeros() as usize]);
        }
        let mut decisions = 0;
        for f in 0usize..256 {
            let mut best = [[INF; 25]; 64];
            let mut u = f;
            loop {
                let left = (u & 0x33).count_ones() as usize;
                let right = (u & 0xcc).count_ones() as usize;
                for l in left..=4 {
                    for r in right..=4 {
                        let slot = &mut best[syn[u]][5*l+r];
                        *slot = (*slot).min((left+right) as u8);
                    }
                }
                if u == 0 { break; }
                u = (u-1) & f;
            }
            for (s, answers) in best.iter().enumerate() {
                let max = caps(4,4,8);
                let p = convolve_profiles(&[&profiles[f&15][s&7], &profiles[f>>4][s>>3]], max).unwrap();
                if s == 9 {
                    worker.reset(&[s as u64]);
                    assert_eq!(worker.box_costs(&[0,1],Some(&[f as u64]),max).unwrap().costs,p.costs);
                }
                for l in 0..=4 {
                    for r in 0..=4 {
                        for total in 0..=8 {
                            assert_eq!(p.fits(caps(l,r,total)), u16::from(answers[usize::from(5*l+r)]) <= total);
                            decisions += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(decisions, 3_686_400);
    }

    #[test]
    fn exact_fanout_and_verified_orbits() {
        let m = Matrix::from_rows(3, 1, vec![vec![0];40], None).unwrap();
        let small = Catalog::for_code(&m, "684", &[]).unwrap();
        assert_eq!((small.tiles.len(),small.max_site_fanout(&m)), (13,39));
        small.validate(&m).unwrap();
        let cycle = Translation { rows: (0u16..40).map(|r| (r+1)%40).collect(), cols: vec![0] };
        let all = Catalog::build(&m,Policy::Small{neighbors:0},false,&[cycle]).unwrap();
        assert!(all.tiles.is_empty());

        let m = matrix(4, &[1,2,4,8], Some(vec![0,0,1,1]));
        let g = Translation { rows:vec![1,0,3,2], cols:vec![1,0,3,2] };
        let c = Catalog::build(&m,Policy::BbRadiusTwo,true,&[g]).unwrap();
        assert_eq!((c.tiles.len(),c.shapes.len()), (4,2));
        let bad = Translation { rows:vec![1,0,3,2],cols:vec![0,1,3,2] };
        assert!(Catalog::build(&m,Policy::BbRadiusTwo,true,&[bad]).is_err());
        let oversized = Matrix::from_rows(0,61,vec![(0u16..61).collect()],None).unwrap();
        assert!(Catalog::for_code(&oversized,"994-142-40",&[]).unwrap().tiles.is_empty());
        let cancelled = Matrix::from_rows(0,2,vec![vec![1,0,1]],None).unwrap();
        assert_eq!(cancelled.rows, vec![vec![0]]);
    }

    #[test]
    fn indexing_cache_and_corruption() {
        assert_eq!(sha256(b"abc"), [
            0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
            0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad,
        ]);
        let m = matrix(4,&[3,6,12],Some(vec![0,1,0]));
        for profiles in [false,true] {
            let cat = Catalog::from_tiles(&m,&[vec![0,1],vec![2,3]],profiles).unwrap();
            let bytes = encode_tile_section(&m,&cat).unwrap();
            let loaded = decode_tile_section(&m,&bytes).unwrap();
            assert_eq!(cat, loaded);
            for prep in [&cat,&loaded] {
                let mut odd = 9u64;
                let mut w = Worker::new(&m,prep,&[odd]);
                for (change,v) in [(true,0),(true,1),(false,2),(true,1),(true,0)] {
                    if change {
                        w.toggle_column(v);
                        for &r in &m.cols[usize::from(v)] { odd ^= 1u64 << r; }
                    } else if profiles {
                        let mut p = [INF;MAX_ROWS+1];
                        w.tile_profile(1,Some(&[3]),&mut p).unwrap();
                    }
                    for (id,&s) in w.syndromes().iter().enumerate() {
                        assert_eq!(s,prep.gather(id,&[odd]));
                    }
                }
                assert_eq!(odd,9);
            }
            let array = |kind: usize| wire64(&bytes,64+(kind-1)*32+8).unwrap();
            let mut changes = vec![array(6),array(1)+1,array(2),array(4),array(5),array(8),array(9)+2,
                                   array(9)+3,64,64+24,64+28,11,56];
            if profiles { changes.push(array(7)); }
            for at in changes {
                let mut corrupted = bytes.clone();
                corrupted[at] ^= 0x80;
                assert!(decode_tile_section(&m,&corrupted).is_err(), "accepted corruption at {at}");
            }
            let mut overlap = bytes.clone();
            overlap[64+32+8..64+32+16].copy_from_slice(&(array(1) as u64).to_le_bytes());
            assert!(decode_tile_section(&m,&overlap).is_err());
            assert!(decode_tile_section(&m,&bytes[..64+8*32]).is_err());
            assert!(decode_tile_section(&m,&bytes[..bytes.len()-1]).is_err());
            for mutation in 0..5 {
                let mut changed = m.clone();
                match mutation {
                    0 => changed.sector ^= 1,
                    1 => changed.row_order.swap(0,1),
                    2 => changed.col_order.swap(0,1),
                    3 => changed.blocks.as_mut().unwrap()[0] ^= 1,
                    _ => {
                        changed.rows[0].clear();
                        changed.cols[0].remove(0);
                    }
                }
                assert!(decode_tile_section(&changed,&bytes).is_err());
            }
        }
    }

    #[test]
    fn reproducible_six_row_oracle() {
        const MASKS: [u16;12] = [7,11,28,44,49,50,37,26,22,41,25,38];
        let mut rows = [0usize;6];
        for (v,&mask) in MASKS.iter().enumerate() {
            for (r,row) in rows.iter_mut().enumerate() {
                if mask >> r & 1 != 0 { *row |= 1 << v; }
            }
        }
        let mut doubled = MASKS.to_vec();
        doubled.extend(MASKS.iter().map(|&mask| mask << 6));
        let m = matrix(12,&doubled,None);
        let c = Catalog::from_tiles(&m,&[vec![0,1,2],vec![6,7,8]],false).unwrap();
        let mut worker = Worker::new(&m,&c,&[0]);
        let mut syn = [0usize;4096];
        let mut weight = [0u8;4096];
        for u in 1usize..4096 {
            let parent = u & (u-1);
            syn[u] = syn[parent] ^ usize::from(MASKS[u.trailing_zeros() as usize]);
            weight[u] = weight[parent]+1;
        }
        let mut work = [INF;MAX_STATES];
        let (mut feasible,mut strict,mut supports) = (0,0,0);
        for f in 0usize..4096 {
            let mut exact = [INF;64];
            let mut direct = [[INF;8];9];
            let mut pay = [0usize;9];
            let mut dp = [[INF;8];9];
            // Cases 0..8 enumerate every priced outside-row set. Case 8 is
            // the unit-cost overlapping tile on rows [2,3,4].
            for k in 0..9 {
                let shift = if k == 8 { 2 } else { 0 };
                let outside = (k & 7) << 3;
                let mut free = 0;
                for (r,&row) in rows.iter().enumerate() {
                    if outside >> r & 1 != 0 { free |= row; }
                }
                pay[k] = if k == 8 { f } else { f & !free };
                let mut pairs = [(0u16,0u8);12];
                let mut n = 0;
                for (v,&mask) in MASKS.iter().enumerate() {
                    let projected = (mask >> shift) & 7;
                    if f >> v & 1 != 0 && projected != 0 {
                        pairs[n] = (projected, Q * ((pay[k] >> v & 1) as u8));
                        n += 1;
                    }
                }
                let _ = live_min_16(3,7,&mut pairs[..n],&mut work);
                dp[k].copy_from_slice(&work[..8]);
            }
            let mut u = f;
            loop {
                supports += 1;
                let s = syn[u];
                exact[s] = exact[s].min(weight[u]);
                for k in 0..9 {
                    let a = if k == 8 { s >> 2 & 7 } else { s & 7 };
                    direct[k][a] = direct[k][a].min(Q * weight[u & pay[k]]);
                }
                if u == 0 { break; }
                u = (u-1) & f;
            }
            assert_eq!(dp,direct);
            let mut repaired = [0u8;64];
            let mut residual = [0usize;64];
            let mut pair_cache = [None;64];
            for s in 0usize..64 {
                if exact[s] == INF { continue; }
                feasible += 1;
                let (mut priced,mut loaded) = (0usize,0usize);
                for (r,&row) in rows.iter().enumerate() {
                    if s >> r & 1 != 0 && loaded & row & f == 0 {
                        priced |= 1 << r;
                        loaded |= row;
                    }
                }
                let d = Q * weight[priced];
                let result = Q * weight[priced & 56] + dp[priced >> 3][s & 7];
                assert!(d <= result && result <= Q * exact[s]);
                strict += usize::from(result > d);
                assert!(u16::from(dp[0][s&7]) + u16::from(dp[8][s>>2&7]) <= 32*u16::from(exact[s]));
                repaired[s] = result;
                residual[s] = f & !loaded & !(rows[0] | rows[1] | rows[2]);

                // For fixed F the first three greedy decisions depend only on
                // s&7. The key also specifies every outside price. Other odd
                // rows with price zero affect neither local target nor costs.
                let key = (priced >> 3)*8 + (s & 7);
                let observed = *pair_cache[key].get_or_insert_with(|| {
                    let prices: [u8;12] = std::array::from_fn(|r| Q*((priced >> (r%6) & 1) as u8));
                    worker.reset(&[(s | s << 6) as u64]);
                    let bound = worker.repair_selected(&[0,1], &[(f | f << 12) as u64],
                        d16(&prices),Bound::Finite(2*u64::from(d)));
                    let (base,rem) = worker.remaining_cost().unwrap();
                    assert_eq!(bound, Bound::Finite(base));
                    for (v,&cost) in rem.iter().enumerate() {
                        assert_eq!(cost,Q*((residual[s] >> (v%12) & 1) as u8));
                    }
                    bound
                });
                assert_eq!(observed,Bound::Finite(2*u64::from(result)));
            }
            let mut u = f;
            loop {
                let s = syn[u];
                assert!(u16::from(repaired[s]) + 16*u16::from(weight[u & residual[s]])
                    <= 16*u16::from(weight[u]));
                if u == 0 { break; }
                u = (u-1) & f;
            }
        }
        assert_eq!((feasible,strict,supports),(175609,17708,531441));
    }

    fn fixture_matrix(bytes: &[u8]) -> Matrix {
        struct Input<'a>(&'a [u8]);
        impl<'a> Input<'a> {
            fn take(&mut self, n: usize) -> &'a [u8] {
                let (a,b) = self.0.split_at(n);
                self.0 = b;
                a
            }
            fn word(&mut self) -> u32 { wire32(self.take(4),0) }
        }
        let mut input = Input(bytes);
        assert_eq!(input.take(8),b"W35TILE1");
        let sector = input.take(1)[0];
        let nc = input.word() as usize;
        let nr = input.word() as usize;
        assert!(nc <= 65536 && nr <= 65536);
        let row_order = (0..nr).map(|_| input.word()).collect();
        let col_order = (0..nc).map(|_| input.word()).collect();
        let mut rows = vec![Vec::new();nr];
        let mut blocks = Vec::new();
        for v in 0..nc {
            blocks.push(input.take(1)[0]);
            let degree = input.word() as usize;
            assert!(degree <= nr);
            for _ in 0..degree {
                rows[input.word() as usize].push(v as u16);
            }
        }
        assert!(input.0.is_empty());
        let partition = (!blocks.iter().all(|&b| b == 0xff)).then_some(blocks);
        let mut m = Matrix::from_rows(sector,nc,rows,partition).unwrap();
        m.row_order = row_order;
        m.col_order = col_order;
        m.validate().unwrap();
        assert_eq!(matrix_order_preimage(&m),bytes);
        m
    }

    #[test]
    fn production_sectors_when_enabled() {
        let Some(dir) = std::env::var_os("W35_TILE_P0_DIR") else { return };
        let mut count = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|x| x.to_str()) != Some("matrix") { continue; }
            let stem = path.file_stem().unwrap().to_str().unwrap();
            let name = stem.split('.').next().unwrap();
            let policy = Policy::for_name(name).expect("unrecognized production fixture");
            let m = fixture_matrix(&std::fs::read(&path).unwrap());
            let built = Catalog::for_code(&m,name,&[]).unwrap();
            let encoded = encode_tile_section(&m,&built).unwrap();
            let cache_path = path.with_extension("tile");
            let bytes = if cache_path.exists() { std::fs::read(cache_path).unwrap() } else { encoded };
            let c = decode_tile_section(&m,&bytes).unwrap();
            let fanout = c.max_site_fanout(&m);
            assert!(fanout <= MAX_FANOUT);
            let mut instances = vec![0usize;c.shapes.len()];
            let mut centers = BTreeSet::new();
            for t in &c.tiles {
                instances[t.shape] += 1;
                assert!(centers.insert(t.rows[0]));
                match policy {
                    Policy::BbRadiusTwo => {
                        let mut expected = m.ball(t.rows[0]).unwrap();
                        let mut actual = t.rows.clone();
                        expected.sort_unstable();
                        actual.sort_unstable();
                        assert_eq!(expected,actual);
                    }
                    Policy::Small { neighbors } => {
                        assert!(t.rows.len() <= neighbors+1);
                        let adjacent = m.ball(t.rows[0]).unwrap();
                        assert!(t.rows.iter().all(|r| adjacent.contains(r)));
                    }
                }
            }
            if policy == Policy::BbRadiusTwo { assert_eq!(centers.len(),m.rows.len()); }
            for (id,s) in c.shapes.iter().enumerate() {
                assert!(s.t <= MAX_ROWS && s.sig.len() <= MAX_COLS && s.rank <= s.t);
                assert!(s.dist.len() <= 8192 && s.profile.len() <= 114688);
                eprintln!("{stem} shape={id} instances={} t={} rank={} footprint={} nleft={} scalar_bytes={} profile_bytes={} max_site_fanout={} section_bytes={}",
                    instances[id],s.t,s.rank,s.sig.len(),s.nleft,s.dist.len(),s.profile.len(),fanout,bytes.len());
            }
            count += 1;
        }
        assert!(count > 0,"enabled production fixture directory contains no sectors");
    }

    #[test]
    fn sparse_four_chains_and_isolated_root_gate() {
        // #59 P0 hitting-set counterexamples & 4/5-column chains:
        // ra=0b11, ab=0b110, b=0b100 -> root e_0=0b001 requires 3 columns.
        let s3 = SparseFour::compile(&[0b011, 0b110, 0b100]);
        assert_eq!(s3.probe_through_three(0b001), UnitProbe::Exact(3));
        // rab=0b111, ab=0b110 -> root e_0=0b001 requires 2 columns.
        let s2 = SparseFour::compile(&[0b111, 0b110]);
        assert_eq!(s2.probe_through_three(0b001), UnitProbe::Exact(2));
        // 4-column chain: ra=0b0011, ab=0b0110, bc=0b1100, c=0b1000 -> depth 3 gives AtLeast(4), depth 4 gives Exact(4).
        let s4 = SparseFour::compile(&[0b0011, 0b0110, 0b1100, 0b1000]);
        assert_eq!(s4.probe_through_three(0b0001), UnitProbe::AtLeast(4));
        assert_eq!(s4.probe_through_four(0b0001), UnitProbe::Exact(4));
        // 5-column chain: depth 3 gives AtLeast(4), depth 4 gives AtLeast(5).
        let s5 = SparseFour::compile(&[0b00011, 0b00110, 0b01100, 0b11000, 0b10000]);
        assert_eq!(s5.probe_through_three(0b00001), UnitProbe::AtLeast(4));
        assert_eq!(s5.probe_through_four(0b00001), UnitProbe::AtLeast(5));
        // Out-of-span target is Infeasible.
        assert_eq!(s3.probe_through_four(0b1000), UnitProbe::Infeasible);

        // IsolatedRootTile verified build + ~2ns bitmask gate + weighted lower bound:
        let m = matrix(4, &[0b0011, 0b0110, 0b1100, 0b1000], None);
        let tile = IsolatedRootTile::build_verified(&m, vec![0, 1, 2, 3]).unwrap();
        assert_eq!(tile.root_cost, 4);
        assert_eq!(tile.match_isolated_root(&[0b0001]), Some(4));
        assert_eq!(tile.match_isolated_root(&[0b0011]), None);
        assert_eq!(tile.weighted_lower_bound(&[0b0001], &[0b1111], &[16, 16, 16, 16]), Some(64));
        assert_eq!(tile.weighted_lower_bound(&[0b0001], &[0b1111], &[4, 8, 12, 16]), Some(40));
    }
}
