#![forbid(unsafe_code)]

//! Canonical pruning for a single bound CSS sector.
//!
//! Construct `SectorRows` from the terminal verifier's original H and trivial
//! translation matrix G. A support contains distinct physical site IDs.
//! Repeated matrix rows, zero rows, and unsorted input supports are legal.
//!
//! A permutation maps an old site to its new site. Generator words are applied
//! from left to right. Negative letters denote inverses.
//!
//! Call `sorted_next_reps` only at an established next-selected-rank partition.
//! At an odd-check branch use the actual parent and earlier sibling options.
//! Decisions and deductions belong to the supplied cell and public domain.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S2 {
    n: u32,
    anchor: u32,
}

impl S2 {
    pub fn new(n: u32, anchor: u32) -> Option<Self> {
        if anchor < n || (n == 0 && anchor == 0) {
            Some(Self { n, anchor })
        } else {
            None
        }
    }

    pub fn len(self) -> usize {
        self.n as usize
    }

    pub fn is_empty(self) -> bool {
        self.n == 0
    }

    pub fn sites(self) -> impl Iterator<Item = u32> {
        (self.anchor..self.n).chain(0..self.anchor)
    }

    pub fn rank(self, site: u32) -> Option<u32> {
        if site >= self.n {
            None
        } else if site >= self.anchor {
            Some(site - self.anchor)
        } else {
            Some((self.n - self.anchor) + site)
        }
    }

    pub fn site(self, rank: u32) -> Option<u32> {
        let tail = self.n - self.anchor;
        if rank >= self.n {
            None
        } else if rank < tail {
            Some(self.anchor + rank)
        } else {
            Some(rank - tail)
        }
    }

    fn support_ranks(self, sites: &[u32]) -> Option<Vec<u32>> {
        let mut ranks = sites
            .iter()
            .map(|&site| self.rank(site))
            .collect::<Option<Vec<_>>>()?;
        ranks.sort_unstable();
        if ranks.windows(2).any(|w| w[0] == w[1]) {
            return None;
        }
        Some(ranks)
    }

    /// At equal weight the smaller sorted list of selected ranks wins.
    pub fn q_cmp(self, left: &[u32], right: &[u32]) -> Option<Ordering> {
        let a = self.support_ranks(left)?;
        let b = self.support_ranks(right)?;
        Some(a.len().cmp(&b.len()).then_with(|| a.cmp(&b)))
    }
}

pub fn site_to_s2_rank(n: u32, anchor: u32, site: u32) -> Option<u32> {
    S2::new(n, anchor)?.rank(site)
}

pub fn s2_rank_to_site(n: u32, anchor: u32, rank: u32) -> Option<u32> {
    S2::new(n, anchor)?.site(rank)
}

fn word_count(n: u32) -> usize {
    (n / 64) as usize + usize::from(n % 64 != 0)
}

fn pack(n: u32, sites: impl IntoIterator<Item = u32>) -> Vec<u64> {
    let mut words = vec![0; word_count(n)];
    for site in sites {
        words[(site / 64) as usize] |= 1_u64 << (site % 64);
    }
    words
}

fn normalize(n: u32, rows: &[Vec<u32>]) -> Option<Vec<Vec<u32>>> {
    if rows.len() > u32::MAX as usize {
        return None;
    }
    let mut result = rows.to_vec();
    for row in &mut result {
        row.sort_unstable();
        if row.last().is_some_and(|&v| v >= n)
            || row.windows(2).any(|w| w[0] == w[1])
        {
            return None;
        }
    }
    Some(result)
}

#[derive(Debug)]
struct Basis {
    pivots: BTreeMap<usize, Vec<u64>>,
}

impl Basis {
    fn from_rows(n: u32, rows: &[Vec<u32>]) -> Self {
        let mut basis = Self {
            pivots: BTreeMap::new(),
        };
        for row in rows {
            if let Some((pivot, remainder)) =
                basis.remainder(pack(n, row.iter().copied()))
            {
                basis.pivots.insert(pivot, remainder);
            }
        }
        basis
    }

    fn remainder(&self, mut row: Vec<u64>) -> Option<(usize, Vec<u64>)> {
        for i in 0..row.len() {
            while row[i] != 0 {
                let pivot = i * 64 + row[i].trailing_zeros() as usize;
                let Some(other) = self.pivots.get(&pivot) else {
                    return Some((pivot, row));
                };
                for (dst, &src) in row[i..].iter_mut().zip(&other[i..]) {
                    *dst ^= src;
                }
            }
        }
        None
    }

    fn preserves(&self, n: u32, rows: &[Vec<u32>], perm: &[u32]) -> bool {
        rows.iter().all(|row| {
            let image = pack(n, row.iter().map(|&v| perm[v as usize]));
            self.remainder(image).is_none()
        })
    }
}

#[derive(Debug)]
pub struct SectorRows {
    n: u32,
    h: Vec<Vec<u32>>,
    g: Vec<Vec<u32>>,
    h_space: Basis,
    g_space: Basis,
}

impl SectorRows {
    /// Checks support encoding and H G^T = 0. The caller supplies the
    /// sector's actual stabilizer rows, including any redundant rows.
    pub fn new(n: u32, h: &[Vec<u32>], g: &[Vec<u32>]) -> Option<Self> {
        let h = normalize(n, h)?;
        let g = normalize(n, g)?;
        let packed_h: Vec<_> = h.iter().map(|r| pack(n, r.iter().copied())).collect();
        for row in &g {
            let packed_g = pack(n, row.iter().copied());
            if packed_h.iter().any(|check| {
                check.iter().zip(&packed_g).fold(0, |parity, (a, b)| {
                    parity ^ ((a & b).count_ones() & 1)
                }) != 0
            }) {
                return None;
            }
        }

        Some(Self {
            n,
            h_space: Basis::from_rows(n, &h),
            g_space: Basis::from_rows(n, &g),
            h,
            g,
        })
    }
}

fn inverse_permutation(n: u32, image: &[u32]) -> Option<Vec<u32>> {
    if image.len() != n as usize {
        return None;
    }
    let mut inverse = vec![u32::MAX; image.len()];
    for (old, &new) in image.iter().enumerate() {
        let entry = inverse.get_mut(new as usize)?;
        if *entry != u32::MAX {
            return None;
        }
        *entry = old as u32;
    }
    Some(inverse)
}

#[derive(Clone, Debug)]
pub struct PhysicalPerm {
    forward: Vec<u32>,
    inverse: Vec<u32>,
}

impl PhysicalPerm {
    pub fn image(&self) -> &[u32] {
        &self.forward
    }

    pub fn inverse(&self) -> &[u32] {
        &self.inverse
    }
}

pub fn validate_physical_perm(rows: &SectorRows, image: &[u32]) -> Option<PhysicalPerm> {
    let inverse = inverse_permutation(rows.n, image)?;
    // Inclusion suffices because a bijective column map preserves dimension.
    if !rows.h_space.preserves(rows.n, &rows.h, image)
        || !rows.g_space.preserves(rows.n, &rows.g, image)
    {
        return None;
    }
    Some(PhysicalPerm {
        forward: image.to_vec(),
        inverse,
    })
}

/// Builds an ordered row action, or verifies an explicitly supplied one.
/// With repeated rows the builder pairs equal supports in original row order.
/// The result maps an old syndrome coordinate to its new coordinate.
pub fn verify_syndrome_row_action(
    rows: &SectorRows,
    image: &[u32],
    proposed: Option<&[u32]>,
) -> Option<Vec<u32>> {
    let perm = validate_physical_perm(rows, image)?;
    let q = if let Some(candidate) = proposed {
        inverse_permutation(rows.h.len() as u32, candidate)?;
        candidate.to_vec()
    } else {
        let mut destinations: BTreeMap<&[u32], Vec<u32>> = BTreeMap::new();
        for (i, row) in rows.h.iter().enumerate().rev() {
            destinations.entry(row.as_slice()).or_default().push(i as u32);
        }
        let mut action = Vec::with_capacity(rows.h.len());
        for row in &rows.h {
            let mut mapped: Vec<_> = row.iter().map(|&s| perm.forward[s as usize]).collect();
            mapped.sort_unstable();
            action.push(destinations.get_mut(mapped.as_slice())?.pop()?);
        }
        action
    };

    // H[p(column)] at coordinate q(r) must equal H[column] at r.
    for column in 0..rows.n {
        let mapped_column = perm.forward[column as usize];
        for (r, &mapped_row) in q.iter().enumerate() {
            let before = rows.h[r].binary_search(&column).is_ok();
            let after = rows.h[mapped_row as usize]
                .binary_search(&mapped_column)
                .is_ok();
            if before != after {
                return None;
            }
        }
    }
    Some(q)
}

pub trait PublicDomain {
    fn preserves_perm(&self, perm: &[u32]) -> bool;
    fn preserves_translation(&self, support: &[u32]) -> bool;
    fn accepts_witness(&self, physical: &[u32]) -> bool;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlySchedule {
    Cheap,
    Full,
}

impl PlySchedule {
    fn depth(self) -> usize {
        match self {
            Self::Cheap => 2,
            Self::Full => 4,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ChainLimits {
    /// Budget per chain construction or query. Units include Schreier edges,
    /// word letters, and applications of a letter to a permutation.
    pub steps: usize,
    pub max_word_len: usize,
}

impl Default for ChainLimits {
    fn default() -> Self {
        Self {
            steps: 1_000_000,
            max_word_len: 4096,
        }
    }
}

struct Fuel(ChainLimits);

impl Fuel {
    fn tick(&mut self) -> Option<()> {
        self.0.steps = self.0.steps.checked_sub(1)?;
        Some(())
    }

    fn append(
        &mut self,
        word: &mut Vec<i32>,
        letters: impl IntoIterator<Item = i32>,
    ) -> Option<()> {
        for letter in letters {
            self.tick()?;
            if word.last() == Some(&-letter) {
                word.pop();
            } else {
                if word.len() >= self.0.max_word_len {
                    return None;
                }
                word.push(letter);
            }
        }
        Some(())
    }
}

struct Generators {
    n: u32,
    perms: Vec<PhysicalPerm>,
}

impl Generators {
    fn map(&self, letter: i32) -> Option<&[u32]> {
        let id = (letter.checked_abs()? as usize).checked_sub(1)?;
        let gen = self.perms.get(id)?;
        Some(if letter > 0 { gen.image() } else { gen.inverse() })
    }

    fn apply(&self, image: &mut [u32], word: &[i32], fuel: &mut Fuel) -> Option<()> {
        for &letter in word {
            fuel.tick()?;
            let map = self.map(letter)?;
            for site in image.iter_mut() {
                *site = map[*site as usize];
            }
        }
        Some(())
    }

    fn replay(&self, word: &[i32], fuel: &mut Fuel) -> Option<Vec<u32>> {
        let mut image: Vec<_> = (0..self.n).collect();
        self.apply(&mut image, word, fuel)?;
        Some(image)
    }
}

struct Strong {
    // Index of the first moved base point. Identity is never inserted.
    depth: usize,
    image: Vec<u32>,
    word: Vec<i32>,
}

fn first_moved(base: &[u32], image: &[u32]) -> Option<usize> {
    base.iter().position(|&b| image[b as usize] != b)
}

// A Schreier tree stores generator indices instead of dense permutations
// at every orbit point. Indices are stable throughout a closure pass.
struct Orbit {
    root: u32,
    points: Vec<u32>,
    parent: BTreeMap<u32, (u32, usize)>,
}

impl Orbit {
    fn build(root: u32, depth: usize, strong: &[Strong], fuel: &mut Fuel) -> Option<Self> {
        let mut tree = Self {
            root,
            points: vec![root],
            parent: BTreeMap::new(),
        };
        let mut head = 0;
        while head < tree.points.len() {
            let point = tree.points[head];
            head += 1;
            for (id, generator) in strong.iter().enumerate().filter(|(_, s)| s.depth >= depth) {
                fuel.tick()?;
                let next = generator.image[point as usize];
                if next != root {
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        tree.parent.entry(next)
                    {
                        entry.insert((point, id));
                        tree.points.push(next);
                    }
                }
            }
        }
        Some(tree)
    }

    fn contains(&self, point: u32) -> bool {
        point == self.root || self.parent.contains_key(&point)
    }

    fn append_path(
        &self,
        mut point: u32,
        inverse: bool,
        strong: &[Strong],
        word: &mut Vec<i32>,
        fuel: &mut Fuel,
    ) -> Option<()> {
        let mut path = Vec::new();
        while point != self.root {
            fuel.tick()?;
            let &(previous, id) = self.parent.get(&point)?;
            path.push(id);
            point = previous;
        }
        if inverse {
            for id in path {
                fuel.append(word, strong[id].word.iter().rev().map(|&x| -x))?;
            }
        } else {
            for id in path.into_iter().rev() {
                fuel.append(word, strong[id].word.iter().copied())?;
            }
        }
        Some(())
    }

    fn verified_path(
        &self,
        point: u32,
        inverse: bool,
        prefix: &[u32],
        chain: &ChainData,
        raw: &Generators,
        fuel: &mut Fuel,
    ) -> Option<Vec<i32>> {
        let mut word = Vec::new();
        self.append_path(point, inverse, &chain.strong, &mut word, fuel)?;
        let image = raw.replay(&word, fuel)?;
        let (from, to) = if inverse { (point, self.root) } else { (self.root, point) };
        if image[from as usize] != to || prefix.iter().any(|&b| image[b as usize] != b) {
            return None;
        }
        Some(word)
    }
}

struct ChainData {
    base: Vec<u32>,
    strong: Vec<Strong>,
    levels: BTreeMap<usize, Orbit>,
}

impl ChainData {
    fn new(base: Vec<u32>, raw: &Generators) -> Self {
        let mut strong = Vec::new();
        for (i, perm) in raw.perms.iter().enumerate() {
            if let Some(depth) = first_moved(&base, perm.image()) {
                strong.push(Strong {
                    depth,
                    image: perm.forward.clone(),
                    word: vec![(i + 1) as i32],
                });
            }
        }
        Self {
            base,
            strong,
            levels: BTreeMap::new(),
        }
    }

    // Right-compose with inverse transversals. Return the first missing
    // orbit entry, or base.len() if the residue fixes the whole base.
    fn strip(
        &self,
        raw: &Generators,
        start: usize,
        image: &mut [u32],
        mut history: Option<&mut Vec<i32>>,
        fuel: &mut Fuel,
    ) -> Option<usize> {
        for (depth, &base_point) in self.base.iter().enumerate().skip(start) {
            let target = image[base_point as usize];
            if target == base_point {
                continue;
            }
            let Some(tree) = self.levels.get(&depth) else {
                return Some(depth);
            };
            if !tree.contains(target) {
                return Some(depth);
            }
            let mut correction = Vec::new();
            tree.append_path(target, true, &self.strong, &mut correction, fuel)?;
            raw.apply(image, &correction, fuel)?;
            if let Some(word) = history.as_deref_mut() {
                fuel.append(word, correction.iter().copied())?;
            }
        }
        Some(self.base.len())
    }

    fn close(&mut self, raw: &Generators, fuel: &mut Fuel) -> Option<()> {
        loop {
            // At all other levels every available strong generator fixes
            // the base point. Such a level has a singleton transversal.
            let depths: BTreeSet<_> = self.strong.iter().map(|s| s.depth).collect();
            self.levels.clear();
            for depth in depths {
                let orbit = Orbit::build(self.base[depth], depth, &self.strong, fuel)?;
                self.levels.insert(depth, orbit);
            }

            let mut addition = None;
            'levels: for (&depth, tree) in &self.levels {
                for &point in &tree.points {
                    for (id, generator) in self.strong.iter().enumerate() {
                        if generator.depth < depth {
                            continue;
                        }
                        fuel.tick()?;
                        let target = generator.image[point as usize];
                        if tree.parent.get(&target) == Some(&(point, id)) {
                            continue; // This tree edge gives the empty relation.
                        }
                        let mut word = Vec::new();
                        tree.append_path(point, false, &self.strong, &mut word, fuel)?;
                        fuel.append(&mut word, generator.word.iter().copied())?;
                        tree.append_path(target, true, &self.strong, &mut word, fuel)?;
                        if word.is_empty() {
                            continue;
                        }

                        let mut image = raw.replay(&word, fuel)?;
                        let stop = self.strip(
                            raw,
                            depth + 1,
                            &mut image,
                            Some(&mut word),
                            fuel,
                        )?;
                        if stop < self.base.len() {
                            if first_moved(&self.base, &image) != Some(stop)
                                || raw.replay(&word, fuel)? != image
                            {
                                return None;
                            }
                            addition = Some(Strong { depth: stop, image, word });
                            break 'levels;
                        }
                    }
                }
            }

            match addition {
                Some(residue) => self.strong.push(residue),
                None => return Some(()),
            }
        }
    }
}

fn sector_rows_tag(rows: &SectorRows) -> u64 {
    let mut h = (rows.n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (rows.h.len() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (rows.g.len() as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    let mix = |acc: u64, v: u64| -> u64 {
        let mut x = acc ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^ (x >> 27)
    };
    for row in &rows.h {
        h = mix(h, (row.len() as u64) | (1u64 << 63));
        for &v in row {
            h = mix(h, u64::from(v));
        }
    }
    for row in &rows.g {
        h = mix(h, (row.len() as u64) | (1u64 << 62));
        for &v in row {
            h = mix(h, u64::from(v));
        }
    }
    h
}

pub struct BsgsChain {
    order: S2,
    sector_tag: u64,
    raw: Generators,
    data: ChainData,
    schedule: PlySchedule,
    limits: ChainLimits,
    complete: bool,
}

impl BsgsChain {
    /// Invalid input returns None. Exhausting a closure budget returns a
    /// chain with complete() == false and individually certified words.
    pub fn build(
        rows: &SectorRows,
        order: S2,
        generators: &[Vec<u32>],
        schedule: PlySchedule,
        limits: ChainLimits,
    ) -> Option<Self> {
        if order.n != rows.n || generators.len() > i32::MAX as usize {
            return None;
        }
        let perms = generators
            .iter()
            .map(|p| validate_physical_perm(rows, p))
            .collect::<Option<Vec<_>>>()?;
        let raw = Generators { n: rows.n, perms };
        let mut data = ChainData::new(order.sites().collect(), &raw);
        let complete = data.close(&raw, &mut Fuel(limits)).is_some();
        let sector_tag = sector_rows_tag(rows);
        Some(Self { order, sector_tag, raw, data, schedule, limits, complete })
    }

    pub fn order(&self) -> S2 {
        self.order
    }

    pub fn complete(&self) -> bool {
        self.complete
    }

    pub fn base_sites(&self) -> &[u32] {
        &self.data.base
    }

    /// The depth is the number of initial S2 base points fixed before
    /// the generator first moves a point. Closure status is separate.
    pub fn strong_generators(&self) -> impl Iterator<Item = (usize, &[i32])> {
        self.data.strong.iter().map(|s| (s.depth, s.word.as_slice()))
    }

    pub fn replay_word(&self, word: &[i32]) -> Option<Vec<u32>> {
        if word.len() > self.limits.max_word_len {
            return None;
        }
        self.raw.replay(word, &mut Fuel(self.limits))
    }

    /// Membership in the generated physical subgroup. None is inconclusive.
    pub fn sift(&self, permutation: &[u32]) -> Option<bool> {
        if !self.complete {
            return None;
        }
        if inverse_permutation(self.order.n, permutation).is_none() {
            return Some(false);
        }
        let mut image = permutation.to_vec();
        let stop = self.data.strip(&self.raw, 0, &mut image, None, &mut Fuel(self.limits))?;
        Some(stop == self.data.base.len())
    }

    // The precomputed chain supplies every initial base stabilizer directly.
    // A selected prefix may skip base points. Rebase on the actual points
    // in that case, retaining S2 order on the complement.
    fn with_stabilizer<T>(
        &self,
        prefix: &[u32],
        f: impl FnOnce(&ChainData, &mut Fuel) -> Option<T>,
    ) -> Option<T> {
        if !self.complete || prefix.len() > self.schedule.depth() {
            return None;
        }
        let mut fuel = Fuel(self.limits);
        if self.data.base.starts_with(prefix) {
            return f(&self.data, &mut fuel);
        }

        let fixed: BTreeSet<_> = prefix.iter().copied().collect();
        if fixed.len() != prefix.len() || fixed.iter().any(|&b| b >= self.order.n) {
            return None;
        }
        let base = prefix.iter().copied()
            .chain(self.order.sites().filter(|b| !fixed.contains(b)))
            .collect();
        let mut rebased = ChainData::new(base, &self.raw);
        rebased.close(&self.raw, &mut fuel)?;
        f(&rebased, &mut fuel)
    }

    pub fn point_stabilizer_words(&self, prefix: &[u32]) -> Option<Vec<Vec<i32>>> {
        self.with_stabilizer(prefix, |data, _| {
            Some(data.strong.iter()
                .filter(|s| s.depth >= prefix.len())
                .map(|s| s.word.clone())
                .collect())
        })
    }

    pub fn point_orbit(&self, prefix: &[u32], point: u32) -> Option<Vec<u32>> {
        self.order.rank(point)?;
        self.with_stabilizer(prefix, |data, fuel| {
            let mut points = Orbit::build(point, prefix.len(), &data.strong, fuel)?.points;
            points.sort_unstable_by_key(|&v| self.order.rank(v));
            Some(points)
        })
    }

    pub fn transporter(&self, prefix: &[u32], from: u32, to: u32) -> Option<Vec<i32>> {
        self.order.rank(from)?;
        self.order.rank(to)?;
        self.with_stabilizer(prefix, |data, fuel| {
            let tree = Orbit::build(from, prefix.len(), &data.strong, fuel)?;
            tree.verified_path(to, false, prefix, data, &self.raw, fuel)
        })
    }
}

/// Retains the earliest eligible rank in each point-stabilizer orbit.
/// Output preserves caller order. A failed proof discards the entire
/// tentative reduction.
pub fn sorted_next_reps(
    chain: &BsgsChain,
    domain: &dyn PublicDomain,
    sorted_prefix: &[u32],
    eligible_next: &[u32],
) -> Vec<u32> {
    let original = || eligible_next.to_vec();
    if !chain.complete || sorted_prefix.len() > chain.schedule.depth()
        || chain.raw.perms.iter().any(|g| !domain.preserves_perm(g.image()))
    {
        return original();
    }

    let mut last = None;
    for &site in sorted_prefix {
        let Some(rank) = chain.order.rank(site) else { return original() };
        if last.is_some_and(|p| rank <= p) {
            return original();
        }
        last = Some(rank);
    }

    let mut candidates = BTreeMap::new();
    for &site in eligible_next {
        let Some(rank) = chain.order.rank(site) else { return original() };
        if last.is_some_and(|p| rank <= p) || candidates.insert(rank, site).is_some() {
            return original();
        }
    }
    let eligible: BTreeSet<_> = eligible_next.iter().copied().collect();
    chain.with_stabilizer(sorted_prefix, |data, fuel| {
        let mut removed = BTreeSet::new();
        for &representative in candidates.values() {
            if removed.contains(&representative) {
                continue;
            }
            let tree = Orbit::build(representative, sorted_prefix.len(), &data.strong, fuel)?;
            for &point in &tree.points {
                if point == representative || !eligible.contains(&point) {
                    continue;
                }
                if chain.order.rank(point)? <= chain.order.rank(representative)? {
                    return None;
                }
                tree.verified_path(point, true, sorted_prefix, data, &chain.raw, fuel)?;
                removed.insert(point);
            }
        }
        Some(eligible_next.iter().copied().filter(|v| !removed.contains(v)).collect())
    }).unwrap_or_else(original)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deps(pub u8);

impl Deps {
    fn canonical(self) -> Self {
        Self(self.0 | 1 | 4)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Deductions {
    pub ones: Vec<u32>,
    pub zeros: Vec<u32>,
    pub deps: Deps,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    Defer,
    Exclude(Deps),
    Apply(Deductions),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bit {
    Free,
    Zero,
    One,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    bits: Vec<Bit>,
    deps: Deps,
    order: Option<S2>,
}

impl Cell {
    /// `deps` includes the reasons for all inherited hard literals.
    pub fn new(n: u32, selected: &[u32], fixed_zero: &[u32], deps: Deps) -> Option<Self> {
        let mut bits = vec![Bit::Free; n as usize];
        for (&value, sites) in [(&Bit::One, selected), (&Bit::Zero, fixed_zero)] {
            for &site in sites {
                let entry = bits.get_mut(site as usize)?;
                if *entry != Bit::Free && *entry != value {
                    return None;
                }
                *entry = value;
            }
        }
        Some(Self { bits, deps, order: None })
    }

    /// Bind an explicit `S2` order to this cell ONCE so any `BsgsChain` or `TranslationBank`
    /// with a mismatched anchor/order is refused (`Decision::Defer`). Disallows rebinding (`#61`).
    pub fn with_order(mut self, order: S2) -> Option<Self> {
        if self.order.is_some() || order.len() != self.bits.len() {
            return None;
        }
        self.order = Some(order);
        Some(self)
    }

    /// Adapter for the kernel's LSB-first WordSet representation.
    pub fn from_words(n: u32, selected: &[u64], fixed_zero: &[u64], deps: Deps) -> Option<Self> {
        if selected.len() != word_count(n) || fixed_zero.len() != selected.len() {
            return None;
        }
        if selected.iter().zip(fixed_zero).any(|(s, z)| s & z != 0) {
            return None;
        }
        let used = n % 64;
        if used != 0 && (selected.last()? | fixed_zero.last()?) >> used != 0 {
            return None;
        }
        let bits = (0..n).map(|i| {
            let word = (i / 64) as usize;
            let mask = 1_u64 << (i % 64);
            if selected[word] & mask != 0 {
                Bit::One
            } else if fixed_zero[word] & mask != 0 {
                Bit::Zero
            } else {
                Bit::Free
            }
        }).collect();
        Some(Self { bits, deps, order: None })
    }

    /// Order-bound `WordSet` adapter enforcing one shared `S2` across all symmetry rules.
    pub fn from_words_ordered(
        order: S2,
        selected: &[u64],
        fixed_zero: &[u64],
        deps: Deps,
    ) -> Option<Self> {
        Self::from_words(order.n, selected, fixed_zero, deps)?.with_order(order)
    }

    pub fn ordered_child(&self, site: u32, earlier_siblings: &[u32]) -> Result<Self, Decision> {
        if site as usize >= self.bits.len()
            || earlier_siblings.iter().any(|&v| v as usize >= self.bits.len())
        {
            return Err(Decision::Defer);
        }
        let deps = self.deps.canonical();
        if self.bits[site as usize] == Bit::Zero
            || earlier_siblings.iter().any(|&v| v == site || self.bits[v as usize] == Bit::One)
        {
            return Err(Decision::Exclude(deps));
        }
        let mut child = self.clone();
        child.deps = deps;
        child.bits[site as usize] = Bit::One;
        for &v in earlier_siblings {
            child.bits[v as usize] = Bit::Zero;
        }
        Ok(child)
    }
}

// Each successful change fixes a free bit. The working copy never escapes;
// only deductions relative to the supplied literal cell are returned.
fn propagate(
    cell: &Cell,
    mut pass: impl FnMut(&mut [Bit]) -> Result<bool, ()>,
) -> Decision {
    let deps = cell.deps.canonical();
    let mut bits = cell.bits.clone();
    loop {
        match pass(&mut bits) {
            Err(()) => return Decision::Exclude(deps),
            Ok(true) => continue,
            Ok(false) => break,
        }
    }
    let mut ones = Vec::new();
    let mut zeros = Vec::new();
    for (site, (&old, &new)) in cell.bits.iter().zip(&bits).enumerate() {
        if old != new {
            match new {
                Bit::One => ones.push(site as u32),
                Bit::Zero => zeros.push(site as u32),
                Bit::Free => unreachable!("propagation only assigns free literals"),
            }
        }
    }
    if ones.is_empty() && zeros.is_empty() {
        Decision::Defer
    } else {
        Decision::Apply(Deductions { ones, zeros, deps })
    }
}

fn lex_pass(order: S2, inverse: &[u32], bits: &mut [Bit]) -> Result<bool, ()> {
    let mut changed = false;
    for site in order.sites() {
        let left = site as usize;
        let right = inverse[left] as usize;
        if left == right {
            continue;
        }
        match (bits[left], bits[right]) {
            (Bit::Zero, Bit::Zero) | (Bit::One, Bit::One) => {}
            (Bit::One, Bit::Zero) => break,
            (Bit::Zero, Bit::One) => return Err(()),
            (Bit::Free, Bit::One) => {
                bits[left] = Bit::One;
                changed = true;
            }
            (Bit::Zero, Bit::Free) => {
                bits[right] = Bit::Zero;
                changed = true;
            }
            // An unequal-variable pair can still decide the comparison.
            (Bit::Free, Bit::Free) | (Bit::One, Bit::Free) | (Bit::Free, Bit::Zero) => break,
        }
    }
    Ok(changed)
}

/// Reusable zero-allocation scratch for Wave-7 (`W7-B`) `check_child_cube_lex_with_scratch`.
#[derive(Default)]
pub struct ChildCubeLexScratch {
    parent: Vec<usize>,
    val: Vec<Option<bool>>,
}

/// Exact Wave-7 (`W7-B`, `#110`) full-child-cube strict-lex certificate.
///
/// Returns `true` iff for EVERY completion `x` in `child` (consistent with `Bit::One` / `Bit::Zero`
/// / `Bit::Free`), the image `g(x)` (where `(g x)_j = x_{g^{-1}(j)}`) is strictly earlier than `x`
/// in `order` (`1 < 0` at the first differing site in `order.sites()`).
///
/// Sound regardless of dynamic branching order, forced selections, or post-decision propagation!
pub fn strictly_improves_every_completion(perm: &[u32], child: &Cell, order: S2) -> bool {
    let n = order.len();
    if perm.len() != n || child.bits.len() != n || child.order.is_some_and(|o| o != order) {
        return false;
    }
    let mut inv = vec![u32::MAX; n];
    for (i, &img) in perm.iter().enumerate() {
        let idx = img as usize;
        if idx >= n || inv[idx] != u32::MAX {
            return false;
        }
        inv[idx] = i as u32;
    }
    let mut sc = ChildCubeLexScratch::default();
    strictly_improves_with_inverse(&inv, child, order, &mut sc)
}

fn strictly_improves_with_inverse(
    inv: &[u32],
    child: &Cell,
    order: S2,
    sc: &mut ChildCubeLexScratch,
) -> bool {
    let n = order.len();
    if sc.parent.len() < n {
        sc.parent.resize(n, 0);
        sc.val.resize(n, None);
    }
    for i in 0..n {
        sc.parent[i] = i;
        sc.val[i] = match child.bits[i] {
            Bit::One => Some(true),
            Bit::Zero => Some(false),
            Bit::Free => None,
        };
    }

    #[inline]
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for site in order.sites() {
        let j = site as usize;
        let src = inv[j] as usize;
        let rj = find(&mut sc.parent, j);
        let rs = find(&mut sc.parent, src);
        let vj = sc.val[rj];
        let vs = sc.val[rs];
        // In S2 lex (`1 < 0` at first differing site): `(gx)_j = x_src` is WORSE than `x_j` iff
        // `x_j == 1` AND `x_src == 0`. If current constraints allow that pair, return `false`!
        if rj != rs && vj != Some(false) && vs != Some(true) {
            return false;
        }
        // Otherwise impose equality `x_src == x_j`.
        if rj != rs {
            match (vj, vs) {
                (Some(false), Some(true)) => {
                    // Forced `x_j == 0` and `(gx)_j == 1` -> EVERY completion strictly improves!
                    return true;
                }
                (Some(true), Some(false)) => {
                    return false;
                }
                (Some(b), None) | (None, Some(b)) => {
                    sc.parent[rs] = rj;
                    sc.val[rj] = Some(b);
                }
                (None, None) => {
                    sc.parent[rs] = rj;
                }
                (Some(a), Some(b)) if a == b => {
                    sc.parent[rs] = rj;
                }
                _ => unreachable!(),
            }
        }
    }
    // Scan completed without contradiction -> a tied assignment (`gx == x`) exists!
    false
}

/// Wave-7 (`W7-B`, `#110`) zero-allocation certified child-cube automorphism pruning over all
/// domain-preserving generators (and their inverses) in `chain`. Never reconstructs a parent cell!
pub fn check_child_cube_lex_with_scratch(
    chain: &BsgsChain,
    domain: &dyn PublicDomain,
    child: &Cell,
    sc: &mut ChildCubeLexScratch,
) -> Decision {
    if child.bits.len() != chain.order.len()
        || child.order.is_some_and(|o| o != chain.order)
    {
        return Decision::Defer;
    }
    let deps = child.deps.canonical();
    for generator in &chain.raw.perms {
        if domain.preserves_perm(generator.image())
            && strictly_improves_with_inverse(generator.inverse(), child, chain.order, sc)
        {
            return Decision::Exclude(deps);
        }
        if generator.inverse() != generator.image()
            && domain.preserves_perm(generator.inverse())
            && strictly_improves_with_inverse(generator.image(), child, chain.order, sc)
        {
            return Decision::Exclude(deps);
        }
    }
    Decision::Defer
}

pub fn check_child_cube_lex(
    chain: &BsgsChain,
    domain: &dyn PublicDomain,
    child: &Cell,
) -> Decision {
    let mut sc = ChildCubeLexScratch::default();
    check_child_cube_lex_with_scratch(chain, domain, child, &mut sc)
}

pub fn check_ordered_child_lex(
    chain: &BsgsChain,
    domain: &dyn PublicDomain,
    parent: &Cell,
    site: u32,
    earlier_siblings: &[u32],
) -> Decision {
    if parent.bits.len() != chain.order.len()
        || parent.order.is_some_and(|o| o != chain.order)
    {
        return Decision::Defer;
    }
    let child = match parent.ordered_child(site, earlier_siblings) {
        Ok(child) => child,
        Err(decision) => return decision,
    };
    let mut inverses = Vec::new();
    for generator in &chain.raw.perms {
        if domain.preserves_perm(generator.image()) {
            inverses.push(generator.inverse());
        }
        if generator.inverse() != generator.image() && domain.preserves_perm(generator.inverse()) {
            inverses.push(generator.image());
        }
    }
    if inverses.is_empty() {
        return Decision::Defer;
    }
    propagate(&child, |bits| {
        let mut changed = false;
        for &inverse in &inverses {
            changed |= lex_pass(chain.order, inverse, bits)?;
        }
        Ok(changed)
    })
}

fn xor_support(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (mut i, mut j) = (0, 0);
    let mut result = Vec::new();
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => {
                result.push(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                result.push(b[j]);
                j += 1;
            }
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    result.extend_from_slice(&a[i..]);
    result.extend_from_slice(&b[j..]);
    result
}

struct Translation {
    sites: Vec<u32>,
    earliest: u32,
}

pub struct TranslationBank {
    order: S2,
    sector_tag: u64,
    translations: Vec<Translation>,
}

impl TranslationBank {
    pub fn new(rows: &SectorRows, order: S2) -> Option<Self> {
        if order.n != rows.n {
            return None;
        }
        let singles: BTreeSet<&[u32]> = rows.g.iter()
            .filter(|r| !r.is_empty())
            .map(Vec::as_slice)
            .collect();
        let singles: Vec<_> = singles.into_iter().collect();
        let mut supports = BTreeSet::new();
        for (i, &a) in singles.iter().enumerate() {
            supports.insert(a.to_vec());
            for &b in &singles[..i] {
                // Distinct normalized supports have nonempty XOR.
                supports.insert(xor_support(a, b));
            }
        }
        let mut translations = Vec::with_capacity(supports.len());
        for sites in supports {
            let earliest = *sites.iter().min_by_key(|&&v| order.rank(v))?;
            translations.push(Translation { sites, earliest });
        }
        let sector_tag = sector_rows_tag(rows);
        Some(Self { order, sector_tag, translations })
    }

    pub fn order(&self) -> S2 {
        self.order
    }

    pub fn supports(&self) -> impl Iterator<Item = &[u32]> {
        self.translations.iter().map(|r| r.sites.as_slice())
    }
}

/// Enforces one shared immutable `S2` order across `BsgsChain` and `TranslationBank`.
pub struct SharedOrderSymmetry {
    order: S2,
    chain: Option<BsgsChain>,
    bank: Option<TranslationBank>,
}

impl SharedOrderSymmetry {
    pub fn new(
        order: S2,
        chain: Option<BsgsChain>,
        bank: Option<TranslationBank>,
    ) -> Option<Self> {
        if chain.as_ref().is_some_and(|c| c.order != order) {
            return None;
        }
        if bank.as_ref().is_some_and(|b| b.order != order) {
            return None;
        }
        if let (Some(c), Some(b)) = (&chain, &bank) {
            if c.sector_tag != b.sector_tag {
                return None;
            }
        }
        Some(Self { order, chain, bank })
    }

    pub fn order(&self) -> S2 {
        self.order
    }

    pub fn chain(&self) -> Option<&BsgsChain> {
        self.chain.as_ref()
    }

    pub fn bank(&self) -> Option<&TranslationBank> {
        self.bank.as_ref()
    }

    pub fn sorted_next_reps(
        &self,
        domain: &dyn PublicDomain,
        sorted_prefix: &[u32],
        eligible_next: &[u32],
    ) -> Vec<u32> {
        if let Some(ref c) = self.chain {
            sorted_next_reps(c, domain, sorted_prefix, eligible_next)
        } else {
            eligible_next.to_vec()
        }
    }

    pub fn check_ordered_child_lex(
        &self,
        domain: &dyn PublicDomain,
        parent: &Cell,
        site: u32,
        earlier_siblings: &[u32],
    ) -> Decision {
        if parent.order.is_some_and(|o| o != self.order) {
            return Decision::Defer;
        }
        match &self.chain {
            Some(c) => check_ordered_child_lex(c, domain, parent, site, earlier_siblings),
            None => Decision::Defer,
        }
    }

    pub fn propagate_translations(
        &self,
        domain: &dyn PublicDomain,
        cell: &Cell,
    ) -> Decision {
        if cell.order.is_some_and(|o| o != self.order) {
            return Decision::Defer;
        }
        match &self.bank {
            Some(b) => propagate_translations(b, domain, cell),
            None => Decision::Defer,
        }
    }
}

/// `cell` may be a materialized ordered child. No group is required.
pub fn propagate_translations(
    bank: &TranslationBank,
    domain: &dyn PublicDomain,
    cell: &Cell,
) -> Decision {
    if bank.order.len() != cell.bits.len()
        || cell.order.is_some_and(|o| o != bank.order)
    {
        return Decision::Defer;
    }
    let active: Vec<_> = bank.translations.iter()
        .filter(|r| domain.preserves_translation(&r.sites))
        .collect();
    if active.is_empty() {
        return Decision::Defer;
    }
    propagate(cell, |bits| {
        let mut changed = false;
        for row in &active {
            let m = row.sites.len();
            let even = m % 2 == 0;
            let earliest = bits[row.earliest as usize];
            // A nonzero even weight is at least two.
            let cap = m / 2 - usize::from(even && earliest == Bit::Zero);
            let overlap = row.sites.iter().filter(|&&v| bits[v as usize] == Bit::One).count();
            if overlap > cap || (overlap == cap && even && earliest == Bit::Free) {
                return Err(());
            }
            if overlap == cap {
                for &v in &row.sites {
                    let bit = &mut bits[v as usize];
                    if *bit == Bit::Free {
                        *bit = Bit::Zero;
                        changed = true;
                    }
                }
            }
        }
        Ok(changed)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct All;
    impl PublicDomain for All {
        fn preserves_perm(&self, _: &[u32]) -> bool { true }
        fn preserves_translation(&self, _: &[u32]) -> bool { true }
        fn accepts_witness(&self, _: &[u32]) -> bool { true }
    }

    struct Pinned(u32);
    impl PublicDomain for Pinned {
        fn preserves_perm(&self, p: &[u32]) -> bool { p[self.0 as usize] == self.0 }
        fn preserves_translation(&self, r: &[u32]) -> bool { !r.contains(&self.0) }
        fn accepts_witness(&self, x: &[u32]) -> bool { x.contains(&self.0) }
    }

    #[test]
    fn w7_b_strictly_improves_every_completion_exhaustive_oracle() {
        // Exhaustively verify `strictly_improves_every_completion` against brute-force completion
        // enumeration across all permutations and ternary cubes for n = 1..=4 (all 3^n cubes * n!).
        for n in 1..=4usize {
            let order = S2::new(n as u32, 0).unwrap();
            let mut perms = Vec::new();
            let mut cur: Vec<u32> = (0..n as u32).collect();
            fn gen_perms(k: usize, a: &mut [u32], out: &mut Vec<Vec<u32>>) {
                if k == a.len() {
                    out.push(a.to_vec());
                    return;
                }
                for i in k..a.len() {
                    a.swap(k, i);
                    gen_perms(k + 1, a, out);
                    a.swap(k, i);
                }
            }
            gen_perms(0, &mut cur, &mut perms);

            let cubes = 3usize.pow(n as u32);
            for c_idx in 0..cubes {
                let mut x = c_idx;
                let mut bits = Vec::with_capacity(n);
                for _ in 0..n {
                    bits.push(match x % 3 {
                        0 => Bit::Zero,
                        1 => Bit::One,
                        _ => Bit::Free,
                    });
                    x /= 3;
                }
                let cell = Cell {
                    bits,
                    deps: Deps(0),
                    order: Some(order),
                };
                let mut completions = Vec::new();
                for mask in 0u32..(1u32 << n) {
                    let ok = (0..n).all(|i| match cell.bits[i] {
                        Bit::Zero => (mask >> i) & 1 == 0,
                        Bit::One => (mask >> i) & 1 == 1,
                        Bit::Free => true,
                    });
                    if ok {
                        completions.push(mask);
                    }
                }
                for perm in &perms {
                    let expected = completions.iter().all(|&m| {
                        let mut gm = 0u32;
                        for i in 0..n {
                            if (m >> i) & 1 != 0 {
                                gm |= 1u32 << perm[i];
                            }
                        }
                        for site in order.sites() {
                            let bit_x = (m >> site) & 1;
                            let bit_gx = (gm >> site) & 1;
                            if bit_gx != bit_x {
                                return bit_gx == 1 && bit_x == 0;
                            }
                        }
                        false
                    });
                    let got = strictly_improves_every_completion(perm, &cell, order);
                    assert_eq!(
                        got, expected,
                        "W7-B mismatch n={n} perm={perm:?} bits={:?}",
                        cell.bits
                    );
                }
            }
        }
    }

    fn rows(rs: &[&[u32]]) -> Vec<Vec<u32>> {
        rs.iter().map(|r| r.to_vec()).collect()
    }

    fn make_chain(sector: &SectorRows, order: S2, generators: &[Vec<u32>]) -> BsgsChain {
        let chain = BsgsChain::build(
            sector, order, generators, PlySchedule::Full, ChainLimits::default(),
        ).unwrap();
        assert!(chain.complete());
        chain
    }

    fn mask(sites: &[u32]) -> u32 {
        sites.iter().fold(0, |m, &v| m | (1 << v))
    }

    fn sites(n: u32, m: u32) -> Vec<u32> {
        (0..n).filter(|&v| m & (1 << v) != 0).collect()
    }

    fn span(rs: &[Vec<u32>]) -> BTreeSet<u32> {
        let mut words = BTreeSet::from([0]);
        for r in rs {
            let more: Vec<_> = words.iter().map(|&x| x ^ mask(r)).collect();
            words.extend(more);
        }
        words
    }

    fn mapped(p: &[u32], x: u32) -> u32 {
        p.iter().enumerate().fold(0, |out, (i, &j)| out | (((x >> i) & 1) << j))
    }

    fn cycle(h: &[Vec<u32>], x: u32) -> bool {
        h.iter().all(|r| (mask(r) & x).count_ones() % 2 == 0)
    }

    fn apply(ones: &[u32], zeros: &[u32], deps: u8) -> Decision {
        Decision::Apply(Deductions {
            ones: ones.to_vec(), zeros: zeros.to_vec(), deps: Deps(deps),
        })
    }

    #[test]
    fn ranks_comparison_and_bitboard_adapter() {
        for n in 1..10 {
            for a in 0..n {
                let order = S2::new(n, a).unwrap();
                for (rank, v) in order.sites().enumerate() {
                    assert_eq!(site_to_s2_rank(n, a, v), Some(rank as u32));
                    assert_eq!(s2_rank_to_site(n, a, rank as u32), Some(v));
                }
                assert_eq!(order.site(n), None);
                assert_eq!(order.rank(n), None);
            }
        }
        assert!(S2::new(0, 0).unwrap().is_empty());
        assert!(S2::new(3, 3).is_none());
        let order = S2::new(5, 3).unwrap();
        assert_eq!(order.q_cmp(&[1, 3], &[0, 4]), Some(Ordering::Less));
        assert_eq!(order.q_cmp(&[3, 4], &[1]), Some(Ordering::Greater));
        assert_eq!(order.q_cmp(&[1, 1], &[2]), None);
        assert_eq!(order.q_cmp(&[], &[5]), None);
        assert_eq!(
            Cell::from_words(65, &[1, 1], &[2, 0], Deps(2)),
            Cell::new(65, &[0, 64], &[1], Deps(2))
        );
        assert!(Cell::from_words(65, &[0, 2], &[0, 0], Deps(0)).is_none());
        assert!(Cell::from_words(65, &[0, 1], &[0, 1], Deps(0)).is_none());
        assert!(Cell::from_words(65, &[0], &[0], Deps(0)).is_none());
        assert!(Cell::from_words(0, &[], &[], Deps(0)).is_some());
        let end = S2::new(u32::MAX, u32::MAX - 1).unwrap();
        assert_eq!(end.rank(u32::MAX - 2), Some(u32::MAX - 1));
        assert_eq!(end.site(u32::MAX - 1), Some(u32::MAX - 2));
    }

    #[test]
    fn independent_spaces_and_ordered_row_actions() {
        let swap = [1, 0];
        for (h, g) in [(rows(&[&[0]]), vec![]), (vec![], rows(&[&[0]]))] {
            let sector = SectorRows::new(2, &h, &g).unwrap();
            assert!(validate_physical_perm(&sector, &swap).is_none());
        }
        let sector = SectorRows::new(2, &rows(&[&[0], &[0, 1]]), &[]).unwrap();
        assert!(validate_physical_perm(&sector, &swap).is_some());
        assert!(verify_syndrome_row_action(&sector, &swap, None).is_none());
        assert!(verify_syndrome_row_action(&sector, &swap, Some(&[1, 0])).is_none());
        for bad in [&[0, 0][..], &[1], &[0, 2]] {
            assert!(validate_physical_perm(&sector, bad).is_none());
        }
        assert!(SectorRows::new(2, &rows(&[&[0, 0]]), &[]).is_none());
        assert!(SectorRows::new(2, &[], &rows(&[&[2]])).is_none());
        assert!(SectorRows::new(2, &rows(&[&[0]]), &rows(&[&[0]])).is_none());

        let h = rows(&[&[0], &[1], &[2], &[0], &[1], &[2], &[]]);
        let sector = SectorRows::new(3, &h, &[]).unwrap();
        let p = [1, 2, 0];
        let q = vec![1, 2, 0, 4, 5, 3, 6];
        assert_eq!(verify_syndrome_row_action(&sector, &p, None), Some(q.clone()));
        assert_eq!(verify_syndrome_row_action(&sector, &p, Some(&q)), Some(q));
        assert!(verify_syndrome_row_action(&sector, &p, Some(&[2, 0, 1, 5, 3, 4, 6])).is_none());
        assert!(verify_syndrome_row_action(&sector, &p, Some(&[1, 1, 0, 4, 5, 3, 6])).is_none());
    }

    #[test]
    fn five_site_sibling_blocking() {
        let h = rows(&[&[0, 3, 4], &[0, 1, 2], &[1, 4], &[2, 3]]);
        let g = rows(&[&[1, 2, 3, 4]]);
        let p = vec![0, 2, 1, 4, 3];
        let sector = SectorRows::new(5, &h, &g).unwrap();
        let order = S2::new(5, 0).unwrap();
        let chain = make_chain(&sector, order, std::slice::from_ref(&p));
        let bank = TranslationBank::new(&sector, order).unwrap();
        let a = mask(&[0, 1, 4]);
        let b = mask(&[0, 2, 3]);
        let trivial = span(&g);
        let nontrivial: BTreeSet<_> = (0..32)
            .filter(|&x| cycle(&h, x) && !trivial.contains(&x)).collect();
        assert_eq!(nontrivial, BTreeSet::from([a, b]));
        assert_eq!(mapped(&p, a), b);
        assert_eq!(a ^ mask(&g[0]), b);
        assert_eq!(order.q_cmp(&sites(5, a), &sites(5, b)), Some(Ordering::Less));

        let parent = Cell::new(5, &[0], &[], Deps(2)).unwrap();
        let first = parent.ordered_child(3, &[]).unwrap();
        let second = parent.ordered_child(4, &[3]).unwrap();
        assert!(contains(&first, b) && !contains(&first, a));
        assert!(contains(&second, a) && !contains(&second, b));
        assert_eq!(check_ordered_child_lex(&chain, &All, &parent, 3, &[]), Decision::Defer);
        assert_eq!(check_ordered_child_lex(&chain, &All, &parent, 4, &[3]), Decision::Defer);
        let stolen = Cell::new(5, &[0], &[3], Deps(2)).unwrap();
        assert_eq!(stolen.ordered_child(4, &[]).unwrap(), second);
        assert_eq!(check_ordered_child_lex(&chain, &All, &stolen, 4, &[]), Decision::Defer);

        let complete_a = Cell::new(5, &sites(5, a), &sites(5, 31 ^ a), Deps(2)).unwrap();
        let complete_b = Cell::new(5, &sites(5, b), &sites(5, 31 ^ b), Deps(2)).unwrap();
        assert_eq!(propagate_translations(&bank, &All, &complete_a), Decision::Defer);
        assert_eq!(propagate_translations(&bank, &All, &complete_b), Decision::Exclude(Deps(7)));
        assert_eq!(check_ordered_child_lex(&chain, &All, &complete_a, 4, &[3]), Decision::Defer);
        assert_eq!(
            check_ordered_child_lex(&chain, &All, &complete_b, 3, &[]),
            Decision::Exclude(Deps(7))
        );

        let alternate = [0, 2, 1, 3, 4];
        let first_difference = alternate.into_iter()
            .find(|&v| (a ^ b) & (1 << v) != 0).unwrap();
        assert_eq!(first_difference, 2);
        assert_ne!(b & (1 << first_difference), 0);
        assert_eq!(a & (1 << first_difference), 0);
        assert_eq!(parent, Cell::new(5, &[0], &[], Deps(2)).unwrap());
    }

    #[test]
    fn asymmetric_eleven_site_two_row_improvement() {
        let h = rows(&[
            &[0, 2, 3, 5, 10], &[0, 2, 3, 5, 7, 8, 9], &[1, 4, 5, 6, 8],
            &[0, 1, 2, 3, 4, 5], &[0, 1, 2, 4, 7],
        ]);
        let g = rows(&[&[0, 1, 3, 4, 6, 7, 8], &[3, 4, 7, 8, 9, 10]]);
        let order = S2::new(11, 0).unwrap();
        let x = mask(&[0, 2, 6, 8, 9]);
        let gs = span(&g);
        assert!(cycle(&h, x) && !gs.contains(&x));
        let hs = span(&h);
        let mut nonzero: Vec<_> = gs.iter().copied().filter(|&w| w != 0).collect();
        nonzero.sort_unstable_by_key(|w| w.count_ones());
        assert_eq!(nonzero.iter().map(|w| w.count_ones()).collect::<Vec<_>>(), [5, 6, 7]);

        let mut colors = BTreeSet::new();
        for i in 0..11 {
            let bit = 1 << i;
            let mut color: Vec<_> = nonzero.iter().map(|&w| usize::from(w & bit != 0)).collect();
            for weight in 0..=11 {
                color.push(hs.iter().filter(|&&w| w & bit != 0 && w.count_ones() == weight).count());
            }
            colors.insert(color);
        }
        assert_eq!(colors.len(), 11);

        let cell = Cell::new(11, &sites(11, x), &sites(11, 2047 ^ x), Deps(0)).unwrap();
        for (r, (weight, overlap)) in g.iter().zip([(7, 3), (6, 2)]) {
            let word = mask(r);
            assert_eq!((word.count_ones(), (word & x).count_ones()), (weight, overlap));
            let single = SectorRows::new(11, &h, std::slice::from_ref(r)).unwrap();
            let bank = TranslationBank::new(&single, order).unwrap();
            assert_eq!(propagate_translations(&bank, &All, &cell), Decision::Defer);
        }

        let sector = SectorRows::new(11, &h, &g).unwrap();
        let identity = make_chain(&sector, order, &[]);
        assert_eq!(identity.point_orbit(&[], 0), Some(vec![0]));
        let bank = TranslationBank::new(&sector, order).unwrap();
        let sum = mask(&g[0]) ^ mask(&g[1]);
        assert_eq!((sum.count_ones(), (sum & x).count_ones()), (5, 3));
        assert_eq!(sites(11, x ^ sum), [1, 2, 8, 10]);
        assert!(cycle(&h, x ^ sum) && !gs.contains(&(x ^ sum)));
        assert_eq!(propagate_translations(&bank, &All, &cell), Decision::Exclude(Deps(5)));
    }

    #[test]
    fn translation_caps_and_deduplication() {
        let order = S2::new(4, 2).unwrap();
        let probe = |r: &[u32], s: &[u32], z: &[u32]| {
            let sector = SectorRows::new(4, &[], &[r.to_vec()]).unwrap();
            let bank = TranslationBank::new(&sector, order).unwrap();
            propagate_translations(&bank, &All, &Cell::new(4, s, z, Deps(2)).unwrap())
        };
        let even = &[0, 1, 2, 3];
        assert_eq!(probe(even, &[0, 2], &[]), apply(&[], &[1, 3], 7));
        assert_eq!(probe(even, &[0, 1], &[]), Decision::Exclude(Deps(7)));
        assert_eq!(probe(even, &[0, 1], &[2]), Decision::Exclude(Deps(7)));
        assert_eq!(probe(even, &[0], &[2]), apply(&[], &[1, 3], 7));
        assert_eq!(probe(even, &[], &[2]), Decision::Defer);
        assert_eq!(probe(&[0, 1, 2], &[0], &[]), apply(&[], &[1, 2], 7));
        assert_eq!(probe(&[0, 1, 2], &[0, 1], &[]), Decision::Exclude(Deps(7)));
        assert_eq!(probe(&[3], &[], &[]), apply(&[], &[3], 7));
        assert_eq!(probe(&[3], &[3], &[]), Decision::Exclude(Deps(7)));

        let g = rows(&[&[], &[1, 0], &[0, 1], &[1, 2], &[0, 2]]);
        let sector = SectorRows::new(4, &[], &g).unwrap();
        let bank = TranslationBank::new(&sector, order).unwrap();
        assert_eq!(bank.supports().map(mask).collect::<BTreeSet<_>>(), BTreeSet::from([3, 5, 6]));
        assert_eq!(bank.supports().count(), 3);
        let single = SectorRows::new(4, &[], &rows(&[&[3]])).unwrap();
        let bank = TranslationBank::new(&single, order).unwrap();
        let pinned = Cell::new(4, &[3], &[], Deps(0)).unwrap();
        assert_eq!(propagate_translations(&bank, &Pinned(3), &pinned), Decision::Defer);
    }

    #[test]
    fn first_unresolved_pair_and_scoped_literals() {
        let sector = SectorRows::new(5, &[], &[]).unwrap();
        let chain = make_chain(&sector, S2::new(5, 0).unwrap(), &[vec![1, 0, 3, 2, 4]]);
        let run = |s: &[u32], z: &[u32]| {
            check_ordered_child_lex(&chain, &All, &Cell::new(5, s, z, Deps(2)).unwrap(), 4, &[])
        };
        assert_eq!(run(&[3], &[2]), Decision::Defer);
        assert_eq!(run(&[0, 3], &[2]), Decision::Defer);
        assert_eq!(run(&[3], &[1, 2]), Decision::Defer);
        assert_eq!(run(&[1], &[]), apply(&[0], &[], 7));
        assert_eq!(run(&[], &[0]), apply(&[], &[1], 7));
        assert_eq!(run(&[1, 3], &[2]), Decision::Exclude(Deps(7)));
        assert_eq!(run(&[0, 3], &[1, 2]), Decision::Defer);
        let parent = Cell::new(5, &[1], &[], Deps(2)).unwrap();
        assert_eq!(
            check_ordered_child_lex(&chain, &Pinned(1), &parent, 4, &[]),
            Decision::Defer
        );
        assert_eq!(parent.ordered_child(4, &[1]), Err(Decision::Exclude(Deps(7))));
        assert_eq!(parent.ordered_child(5, &[]), Err(Decision::Defer));
        assert_eq!(parent.bits[0], Bit::Free);
    }

    fn contains(cell: &Cell, x: u32) -> bool {
        cell.bits.iter().enumerate().all(|(i, bit)| match bit {
            Bit::Free => true,
            Bit::One => x & (1 << i) != 0,
            Bit::Zero => x & (1 << i) == 0,
        })
    }

    fn survives(decision: &Decision, x: u32) -> bool {
        match decision {
            Decision::Defer => true,
            Decision::Exclude(_) => false,
            Decision::Apply(d) => mask(&d.ones) & !x == 0 && mask(&d.zeros) & x == 0,
        }
    }

    #[test]
    fn exhaustive_common_minimum_survives_both_sectors_and_all_literal_cells() {
        let a = rows(&[&[0, 3, 4], &[0, 1, 2], &[1, 4], &[2, 3]]);
        let b = rows(&[&[1, 2, 3, 4]]);
        let swap = vec![0, 2, 1, 4, 3];
        for (h, g) in [(&a, &b), (&b, &a)] {
            let sector = SectorRows::new(5, h, g).unwrap();
            let translations = span(g);
            for anchor in 0..5 {
                let order = S2::new(5, anchor).unwrap();
                let chain = make_chain(&sector, order, std::slice::from_ref(&swap));
                let bank = TranslationBank::new(&sector, order).unwrap();
                // All ambient orbits, including the nontrivial cycle orbits.
                let mut minima = BTreeSet::new();
                for x in 0..32 {
                    let best = [x, mapped(&swap, x)].iter()
                        .flat_map(|&y| translations.iter().map(move |&r| y ^ r))
                        .min_by(|&u, &v| order.q_cmp(&sites(5, u), &sites(5, v)).unwrap())
                        .unwrap();
                    assert!(best.count_ones() <= x.count_ones());
                    minima.insert(best);
                }
                for s in 0..32 {
                    for z in 0..32 {
                        if s & z != 0 { continue; }
                        let parent = Cell::new(5, &sites(5, s), &sites(5, z), Deps(2)).unwrap();
                        let td = propagate_translations(&bank, &All, &parent);
                        for &x in &minima {
                            if contains(&parent, x) { assert!(survives(&td, x)); }
                        }
                        let mut prior = Vec::new();
                        for q in order.sites().filter(|&v| (s | z) & (1 << v) == 0) {
                            let child = parent.ordered_child(q, &prior).unwrap();
                            let ld = check_ordered_child_lex(&chain, &All, &parent, q, &prior);
                            let cd = propagate_translations(&bank, &All, &child);
                            for &x in &minima {
                                if contains(&child, x) {
                                    assert!(survives(&ld, x) && survives(&cd, x));
                                }
                            }
                            prior.push(q);
                        }
                    }
                }
            }
        }
    }

    // Independent finite-group reference. Only tests enumerate group elements.
    fn enumerate(n: u32, gens: &[Vec<u32>]) -> BTreeSet<Vec<u32>> {
        let identity: Vec<_> = (0..n).collect();
        let mut group = BTreeSet::from([identity.clone()]);
        let mut queue = vec![identity];
        while let Some(p) = queue.pop() {
            for g in gens {
                let next: Vec<_> = p.iter().map(|&v| g[v as usize]).collect();
                if group.insert(next.clone()) { queue.push(next); }
            }
        }
        group
    }

    fn rotation(n: u32) -> Vec<u32> {
        (0..n).map(|v| (v + 1) % n).collect()
    }

    fn reflection(n: u32) -> Vec<u32> {
        (0..n).map(|v| (n - v) % n).collect()
    }

    fn compare_group(n: u32, gens: &[Vec<u32>], expected_order: usize) {
        let sector = SectorRows::new(n, &[], &[]).unwrap();
        let order = S2::new(n, 1).unwrap();
        let chain = make_chain(&sector, order, gens);
        let group = enumerate(n, gens);
        assert_eq!(group.len(), expected_order);
        for p in &group { assert_eq!(chain.sift(p), Some(true)); }
        let mut transposition: Vec<_> = (0..n).collect();
        transposition.swap(0, 1);
        assert_eq!(chain.sift(&transposition), Some(group.contains(&transposition)));

        let base: Vec<_> = order.sites().collect();
        for (depth, word) in chain.strong_generators() {
            let p = chain.replay_word(word).unwrap();
            assert!(group.contains(&p));
            assert_eq!(first_moved(&base, &p), Some(depth));
        }
        for depth in 0..=4 {
            for offset in 0..=usize::from(depth < base.len()) {
                let prefix = &base[offset..offset + depth];
                let explicit: BTreeSet<_> = group.iter()
                    .filter(|p| prefix.iter().all(|&b| p[b as usize] == b))
                    .cloned().collect();
                let words = chain.point_stabilizer_words(prefix).unwrap();
                let generators: Vec<_> = words.iter().map(|w| chain.replay_word(w).unwrap()).collect();
                assert_eq!(enumerate(n, &generators), explicit);
                for point in 0..n {
                    let expected: BTreeSet<_> = explicit.iter().map(|p| p[point as usize]).collect();
                    let actual: BTreeSet<_> = chain.point_orbit(prefix, point).unwrap()
                        .into_iter().collect();
                    assert_eq!(actual, expected);
                    for target in expected {
                        let word = chain.transporter(prefix, point, target).unwrap();
                        let p = chain.replay_word(&word).unwrap();
                        assert!(explicit.contains(&p));
                        assert_eq!(p[point as usize], target);
                    }
                }

                let eligible: Vec<_> = order.sites().rev_compatible_collect();
                let eligible: Vec<_> = eligible.into_iter().filter(|&v| {
                    prefix.last().is_none_or(|&b| order.rank(v) > order.rank(b))
                }).collect();
                let expected: Vec<_> = eligible.iter().copied().filter(|&v| {
                    explicit.iter().all(|p| {
                        let target = p[v as usize];
                        !eligible.contains(&target) || order.rank(target) >= order.rank(v)
                    })
                }).collect();
                assert_eq!(sorted_next_reps(&chain, &All, prefix, &eligible), expected);
            }
        }
    }

    // Exercise preservation of input order even when it reverses S2.
    trait ReverseCollect: Iterator<Item = u32> + Sized {
        fn rev_compatible_collect(self) -> Vec<u32> {
            let mut result: Vec<_> = self.collect();
            result.reverse();
            result
        }
    }
    impl<I: Iterator<Item = u32>> ReverseCollect for I {}

    #[test]
    fn schreier_sims_matches_small_groups() {
        compare_group(4, &[rotation(4), vec![1, 0, 2, 3]], 24);
        compare_group(4, &[rotation(4), reflection(4)], 8);
        compare_group(8, &[rotation(8), reflection(8)], 16);
        compare_group(6, &[rotation(6)], 6);
    }

    #[test]
    fn capped_schedule_domain_and_eligible_fallbacks() {
        let sector = SectorRows::new(6, &[], &[]).unwrap();
        let order = S2::new(6, 2).unwrap();
        let gens = [rotation(6)];
        let capped = BsgsChain::build(&sector, order, &gens, PlySchedule::Full, ChainLimits {
            steps: 0, max_word_len: 10,
        }).unwrap();
        assert!(!capped.complete());
        assert_eq!(capped.sift(&gens[0]), None);
        assert_eq!(capped.strong_generators().count(), 1);
        assert_eq!(sorted_next_reps(&capped, &All, &[], &[5, 3]), [5, 3]);
        let cheap = BsgsChain::build(
            &sector, order, &gens, PlySchedule::Cheap, ChainLimits::default(),
        ).unwrap();
        assert!(cheap.point_stabilizer_words(&[2, 3]).is_some());
        assert!(cheap.point_stabilizer_words(&[2, 3, 4]).is_none());
        assert_eq!(sorted_next_reps(&cheap, &All, &[2, 3, 4], &[0, 5]), [0, 5]);
        // Wrapped root 2 is absent. The least eligible image is 3.
        assert_eq!(sorted_next_reps(&cheap, &All, &[], &[5, 3]), [3]);
        assert_eq!(sorted_next_reps(&cheap, &All, &[], &[5]), [5]);
        assert_eq!(sorted_next_reps(&cheap, &Pinned(1), &[], &[5, 3]), [5, 3]);
        assert_eq!(sorted_next_reps(&cheap, &All, &[3, 2], &[5, 4]), [5, 4]);
        assert_eq!(sorted_next_reps(&cheap, &All, &[3], &[2, 4]), [2, 4]);
        assert_eq!(sorted_next_reps(&cheap, &All, &[], &[6]), [6]);
        assert_eq!(sorted_next_reps(&cheap, &All, &[], &[5, 5]), [5, 5]);
        assert!(cheap.replay_word(&[0]).is_none());
        assert!(cheap.replay_word(&[i32::MIN]).is_none());

        // Here the inverse has a decisive first pair and the forward
        // comparison begins with two free/undecided alternatives.
        let parent = Cell::new(6, &[3], &[2], Deps(2)).unwrap();
        assert_eq!(check_ordered_child_lex(&capped, &All, &parent, 0, &[]),
                   Decision::Exclude(Deps(7)));
    }

    // Small reference for the pricing part of acceptance row 6. A caller
    // can compare a dual-bank certificate with this scalar calculation.
    // Masks are physical support masks on this three-site fixture.
    fn price_reference(
        scale: i64,
        checks: &[u32],
        lanes: &[(u32, u32, i64, i64)], // selector, support, numerator, denominator
        selected: u32,
        live: u32,
    ) -> Option<i64> {
        if !matches!(scale, 4 | 16) { return None; }
        let mut loads = [0_i64; 3];
        let mut objective = 0_i64;
        for &(selector, claimed, numerator, denominator) in lanes {
            if selector >> checks.len() != 0 || numerator < 0 || denominator <= 0 {
                return None;
            }
            let mut actual = 0;
            for (i, &check) in checks.iter().enumerate() {
                if selector & (1 << i) != 0 { actual ^= check; }
            }
            if actual != claimed { return None; }
            let price = numerator.checked_mul(scale)?.checked_div(denominator)?;
            if (actual & selected).count_ones() % 2 != 0 {
                objective = objective.checked_add(price)?;
            }
            for (v, load) in loads.iter_mut().enumerate() {
                if actual & live & (1 << v) != 0 {
                    *load = load.checked_add(price)?;
                    if *load > scale { return None; }
                }
            }
        }
        Some(objective)
    }

    #[test]
    fn top_ply_price_contract_d4_and_d16() {
        let h = [0b011, 0b110];
        for scale in [4, 16] {
            let valid = [(1, 0b011, 1, 2), (2, 0b110, 1, 2), (3, 0b101, 1, 2)];
            assert_eq!(price_reference(scale, &h, &valid, 0, 7), Some(0));
            assert_eq!(price_reference(scale, &h, &valid, 1, 6), Some(scale));
            let local = [(1, 0b011, 1, 1), (2, 0b110, 1, 1)];
            assert_eq!(price_reference(scale, &h, &local, 2, 5), Some(2 * scale));
            assert_eq!(price_reference(scale, &h, &local, 0, 7), None);
            for v in 0..3 {
                let wrong = [(3, 0b101 ^ (1 << v), 1, 2)];
                assert_eq!(price_reference(scale, &h, &wrong, 0, 7), None);
            }
            assert_eq!(price_reference(scale, &h, &[(4, 0, 1, 1)], 0, 7), None);
            assert_eq!(price_reference(scale, &h, &[(1, 3, i64::MAX, 1)], 0, 7), None);
        }
    }

    #[test]
    fn shared_s2_order_rejects_mismatched_anchor_counterexample() {
        // #52 audit counterexample: H={{0,1,2}}, G={{1,2}}, swap 1<->2.
        // Different anchors on BsgsChain vs TranslationBank MUST be rejected.
        let rows = SectorRows::new(3, &[vec![0, 1, 2]], &[vec![1, 2]]).unwrap();
        let ord1 = S2::new(3, 1).unwrap();
        let ord2 = S2::new(3, 2).unwrap();
        let chain = BsgsChain::build(
            &rows,
            ord1,
            &[vec![0, 2, 1]],
            PlySchedule::Cheap,
            ChainLimits::default(),
        )
        .unwrap();
        let bank_mismatch = TranslationBank::new(&rows, ord2).unwrap();
        assert!(SharedOrderSymmetry::new(ord1, Some(chain), Some(bank_mismatch)).is_none());

        let chain2 = BsgsChain::build(
            &rows,
            ord1,
            &[vec![0, 2, 1]],
            PlySchedule::Cheap,
            ChainLimits::default(),
        )
        .unwrap();
        let cell_ord1 = Cell::new(3, &[2], &[1], Deps(0)).unwrap().with_order(ord1).unwrap();
        let bank_ord2 = TranslationBank::new(&rows, ord2).unwrap();
        assert_eq!(propagate_translations(&bank_ord2, &All, &cell_ord1), Decision::Defer);

        let bank_same = TranslationBank::new(&rows, ord1).unwrap();
        let shared = SharedOrderSymmetry::new(ord1, Some(chain2), Some(bank_same)).unwrap();
        assert_eq!(shared.order(), ord1);
    }
}
