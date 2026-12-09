#![forbid(unsafe_code)]

//! Syndrome-quotiented support indexes for one CSS sector.
//!
//! Permutations map old physical indices to new physical indices. Translation
//! `x * m + y` denotes `(x, y)` in `Z_l x Z_m`. Sparse public inputs are sets
//! of physical indices. Canonical representatives are returned sorted by
//! physical index. Lexicographic minimization uses the certified orbit charts.
//!
//! A loaded sector borrows its verified action. Only a complete build or a
//! successful authenticated load can produce a sector usable for pruning.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::convert::{TryFrom, TryInto};
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

pub type QResult<T> = Result<T, &'static str>;
pub type Canonical = (Vec<usize>, usize, Vec<usize>);

const MAGIC: [u8; 8] = *b"QEDT3MIT";
const VERSION: u16 = 1;
const HEADER_BYTES: usize = 128;
const SINGLE_TAG: u8 = 0x80;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: usize, b: usize) -> QResult<usize> {
    (a / gcd(a, b)).checked_mul(b).ok_or("permutation order overflow")
}

fn reserved<T>(n: usize) -> QResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| "allocation failed")?;
    Ok(v)
}

fn to_usize(n: u64) -> QResult<usize> {
    usize::try_from(n).map_err(|_| "length exceeds address space")
}

fn to_u64(n: u128) -> QResult<u64> {
    u64::try_from(n).map_err(|_| "integer exceeds u64")
}

fn checked_sum(a: u128, b: u128) -> QResult<u128> {
    a.checked_add(b).ok_or("count overflow")
}

fn binom(n: usize, k: usize) -> QResult<u128> {
    if k > n {
        return Ok(0);
    }
    let k = k.min(n - k);
    let mut c = 1u128;
    for i in 1..=k {
        // Cancel the denominator before multiplication.
        let a = n - k + i;
        let g = gcd(a, i);
        c = (c / (i / g) as u128)
            .checked_mul((a / g) as u128)
            .ok_or("binomial overflow")?;
    }
    Ok(c)
}

fn support_count(n: usize, w: usize) -> QResult<u128> {
    (0..=w.min(n)).try_fold(0, |s, j| checked_sum(s, binom(n, j)?))
}

/// Weight-prefixed colex rank of a strictly increasing physical support.
pub fn support_rank(n: usize, support: &[usize]) -> QResult<u64> {
    if support.len() > 4
        || support.last().is_some_and(|&q| q >= n)
        || support.windows(2).any(|v| v[0] >= v[1])
    {
        return Err("invalid support");
    }
    let mut rank = 0;
    for (i, &q) in support.iter().enumerate() {
        rank = checked_sum(rank, binom(n, i)?)?;
        rank = checked_sum(rank, binom(q, i + 1)?)?;
    }
    to_u64(rank)
}

/// Inverse of `support_rank`, rejecting ranks outside the specified index.
pub fn support_unrank(n: usize, rank: u64, max_weight: usize) -> QResult<Vec<usize>> {
    if max_weight > 4 {
        return Err("unsupported rank width");
    }
    let mut rem = u128::from(rank);
    for w in 0..=max_weight.min(n) {
        let count = binom(n, w)?;
        if rem >= count {
            rem -= count;
            continue;
        }
        let mut out = vec![0; w];
        let mut upper = n;
        for i in (1..=w).rev() {
            let mut lo = i - 1;
            let mut hi = upper;
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if binom(mid, i)? <= rem {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            rem -= binom(lo, i)?;
            out[i - 1] = lo;
            upper = lo;
        }
        return Ok(out);
    }
    Err("support rank out of range")
}

#[derive(Clone, Copy)]
struct Group {
    l: usize,
    m: usize,
    order: usize,
}

impl Group {
    fn new(l: usize, m: usize) -> QResult<Self> {
        let order = l.checked_mul(m).ok_or("group order overflow")?;
        if order == 0 || u32::try_from(order).is_err() {
            return Err("invalid sector group order");
        }
        Ok(Self { l, m, order })
    }

    fn plus_axis(a: usize, b: usize, d: usize) -> usize {
        if a >= d - b { a - (d - b) } else { a + b }
    }

    fn add(self, a: usize, b: usize) -> usize {
        let x = Self::plus_axis(a / self.m, b / self.m, self.l);
        let y = Self::plus_axis(a % self.m, b % self.m, self.m);
        x * self.m + y
    }

    fn neg(self, a: usize) -> usize {
        let x = (self.l - a / self.m) % self.l;
        let y = (self.m - a % self.m) % self.m;
        x * self.m + y
    }

    fn element_order(self, a: usize) -> usize {
        let x = self.l / gcd(self.l, a / self.m);
        let y = self.m / gcd(self.m, a % self.m);
        x / gcd(x, y) * y
    }
}

fn permutation_order(p: &[usize], n: usize) -> QResult<usize> {
    if p.len() != n {
        return Err("wrong permutation length");
    }
    let mut seen = vec![false; n];
    for &i in p {
        if i >= n || seen[i] {
            return Err("not a permutation");
        }
        seen[i] = true;
    }
    seen.fill(false);
    let mut order = 1;
    for i in 0..n {
        if !seen[i] {
            let mut j = i;
            let mut len = 0;
            while !seen[j] {
                seen[j] = true;
                j = p[j];
                len += 1;
            }
            order = lcm(order, len)?;
        }
    }
    Ok(order)
}

fn commute(a: &[usize], b: &[usize]) -> bool {
    (0..a.len()).all(|i| a[b[i]] == b[a[i]])
}

fn compose(a: &[usize], b: &[usize]) -> Vec<usize> {
    b.iter().map(|&i| a[i]).collect()
}

struct Orbit {
    first: usize,
    size: usize,
    // Translation -> slot of the translated origin. Fixed orbits use one entry.
    by_t: Vec<usize>,
    // Kernel of the orbit map. Only moving orbits need an explicit list.
    kernel: Vec<usize>,
}

struct Chart {
    physical: Vec<usize>,
    slot: Vec<usize>,
    block: Vec<usize>,
    coordinate: Vec<usize>,
    orbits: Vec<Orbit>,
}

impl Chart {
    // The caller has already verified bijections, commutation and axis periods.
    fn new(g: Group, p: &[Vec<usize>; 2]) -> Self {
        let n = p[0].len();
        let mut chart = Self {
            physical: Vec::with_capacity(n),
            slot: vec![usize::MAX; n],
            block: Vec::with_capacity(n),
            coordinate: Vec::with_capacity(n),
            orbits: Vec::new(),
        };
        for origin in 0..n {
            if chart.slot[origin] != usize::MAX {
                continue;
            }
            let block = chart.orbits.len();
            let first = chart.physical.len();
            let fixed = p[0][origin] == origin && p[1][origin] == origin;
            let mut by_t = Vec::with_capacity(if fixed { 1 } else { g.order });
            let mut kernel = Vec::new();
            let mut x_origin = origin;
            for x in 0..if fixed { 1 } else { g.l } {
                let mut point = x_origin;
                for y in 0..if fixed { 1 } else { g.m } {
                    let t = x * g.m + y;
                    if chart.slot[point] == usize::MAX {
                        chart.slot[point] = chart.physical.len();
                        chart.physical.push(point);
                        chart.coordinate.push(t);
                        chart.block.push(block);
                    }
                    by_t.push(chart.slot[point]);
                    if !fixed && point == origin {
                        kernel.push(t);
                    }
                    point = p[1][point];
                }
                x_origin = p[0][x_origin];
            }
            chart.orbits.push(Orbit {
                first,
                size: chart.physical.len() - first,
                by_t,
                kernel,
            });
        }
        chart
    }

    fn shift(&self, g: Group, slot: usize, t: usize) -> usize {
        let b = &self.orbits[self.block[slot]];
        if b.size == 1 {
            slot
        } else {
            b.by_t[g.add(self.coordinate[slot], t)]
        }
    }

    fn physical_shift(&self, g: Group, point: usize, t: usize) -> usize {
        self.physical[self.shift(g, self.slot[point], t)]
    }

    fn slots(&self, points: &[usize]) -> QResult<Vec<usize>> {
        let mut slots = reserved(points.len())?;
        for &p in points {
            slots.push(*self.slot.get(p).ok_or("point out of range")?);
        }
        slots.sort_unstable();
        if slots.windows(2).any(|v| v[0] == v[1]) {
            return Err("duplicate sparse point");
        }
        Ok(slots)
    }

    fn physical_list(&self, slots: &[usize]) -> Vec<usize> {
        let mut points: Vec<_> = slots.iter().map(|&s| self.physical[s]).collect();
        points.sort_unstable();
        points
    }

    fn anchor(&self, slots: &[usize]) -> Option<usize> {
        slots.iter().map(|&s| self.block[s]).find(|&b| self.orbits[b].size > 1)
    }

    // Enumerates precisely the shifts that put an occupied anchor at zero.
    fn anchors(
        &self,
        g: Group,
        slots: &[usize],
        block: usize,
        mut visit: impl FnMut(usize) -> bool,
    ) -> bool {
        for &s in slots.iter().filter(|&&s| self.block[s] == block) {
            let neg = g.neg(self.coordinate[s]);
            for &h in &self.orbits[block].kernel {
                if !visit(g.add(neg, h)) {
                    return false;
                }
            }
        }
        true
    }

    fn lex(&self, g: Group, slots: &[usize], lifts: bool) -> Canonical {
        let Some(block) = self.anchor(slots) else {
            let stab = if lifts { (0..g.order).collect() } else { Vec::new() };
            return (self.physical_list(slots), 0, stab);
        };
        let mut best = slots.to_vec();
        let mut tmp = Vec::with_capacity(slots.len());
        let mut transporter = 0;
        let mut ties = Vec::new();
        self.anchors(g, slots, block, |t| {
            tmp.clear();
            tmp.extend(slots.iter().map(|&s| self.shift(g, s, t)));
            tmp.sort_unstable();
            match tmp.cmp(&best) {
                Ordering::Less => {
                    best.copy_from_slice(&tmp);
                    transporter = t;
                    if lifts {
                        ties.clear();
                        ties.push(t);
                    }
                }
                Ordering::Equal if lifts => ties.push(t),
                _ => {}
            }
            true
        });
        for h in &mut ties {
            *h = g.add(*h, g.neg(transporter));
        }
        (self.physical_list(&best), transporter, ties)
    }

    fn is_least_support(&self, g: Group, slots: &[usize]) -> bool {
        let Some(block) = self.anchor(slots) else { return true };
        let mut buffer = [0usize; 4];
        self.anchors(g, slots, block, |t| {
            if t == 0 {
                return true;
            }
            let shifted = &mut buffer[..slots.len()];
            for (out, &s) in shifted.iter_mut().zip(slots) {
                *out = self.shift(g, s, t);
            }
            shifted.sort_unstable();
            &*shifted >= slots
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum KeyScheme {
    LexAnchor = 1,
    FieldPhase = 2,
}

impl KeyScheme {
    fn decode(i: u32) -> QResult<Self> {
        match i {
            1 => Ok(Self::LexAnchor),
            2 => Ok(Self::FieldPhase),
            _ => Err("unknown key scheme"),
        }
    }
}

fn prime(n: u64) -> bool {
    if n < 2 || n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3;
    while d <= n / d {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn pow_mod(mut a: u64, mut e: usize, p: u64) -> u64 {
    let mut z = 1;
    while e != 0 {
        if e & 1 != 0 {
            z = z * a % p;
        }
        a = a * a % p;
        e >>= 1;
    }
    z
}

struct PhaseAxis {
    d: usize,
    p: u64,
    root: u64,
    phase: Vec<u32>,
    contribution: Vec<u32>, // indexed by check slot
}

impl PhaseAxis {
    fn new(g: Group, checks: &Chart, axis: usize) -> QResult<Self> {
        let d = [g.l, g.m][axis];
        let mut p = d as u64 + 1;
        while p <= u64::from(u32::MAX) && !prime(p) {
            p += d as u64;
        }
        if p > u64::from(u32::MAX) {
            return Err("phase field exceeds supported size");
        }

        let mut factors = Vec::new();
        let mut rem = d;
        let mut f = 2;
        while f <= rem / f {
            if rem % f == 0 {
                factors.push(f);
                while rem % f == 0 {
                    rem /= f;
                }
            }
            f += 1;
        }
        if rem > 1 {
            factors.push(rem);
        }

        let root = if d == 1 {
            1
        } else {
            (2..p)
                .map(|a| pow_mod(a, (p as usize - 1) / d, p))
                .find(|&z| factors.iter().all(|&q| pow_mod(z, d / q, p) != 1))
                .ok_or("missing root of unity")?
        };
        let mut phase = reserved(p as usize)?;
        phase.resize(p as usize, u32::MAX);
        for rep in 1..p {
            if phase[rep as usize] == u32::MAX {
                let mut v = rep;
                for e in 0..d {
                    phase[v as usize] = e as u32;
                    v = v * root % p;
                }
            }
        }
        let mut contribution = vec![0; checks.slot.len()];
        for (s, c) in contribution.iter_mut().enumerate() {
            let b = checks.block[s];
            if d > 1 && checks.orbits[b].size == g.order {
                let t = checks.coordinate[s];
                let e = if axis == 0 { t / g.m } else { t % g.m };
                let coefficient = b as u64 % (p - 1) + 1;
                *c = (coefficient * pow_mod(root, e, p) % p) as u32;
            }
        }
        Ok(Self { d, p, root, phase, contribution })
    }

    fn update(&self, sum: u32, slot: usize, remove: bool) -> u32 {
        let v = u64::from(self.contribution[slot]);
        let delta = if remove { self.p - v } else { v };
        ((u64::from(sum) + delta) % self.p) as u32
    }

    fn frame(&self, sum: u32) -> Option<usize> {
        if self.d == 1 {
            Some(0)
        } else if sum == 0 {
            None
        } else {
            Some((self.d - self.phase[sum as usize] as usize) % self.d)
        }
    }
}

fn normalized_rows(n: usize, rows: &[Vec<u32>]) -> QResult<Vec<Vec<usize>>> {
    if u32::try_from(n).is_err() || u32::try_from(rows.len()).is_err() {
        return Err("matrix dimensions exceed sector format");
    }
    rows.iter()
        .map(|row| {
            let mut r: Vec<_> = row.iter().map(|&q| q as usize).collect();
            r.sort_unstable();
            if r.last().is_some_and(|&q| q >= n) || r.windows(2).any(|v| v[0] == v[1]) {
                return Err("invalid binary parity-check row");
            }
            Ok(r)
        })
        .collect()
}

pub struct VerifiedQuotientAction {
    g: Group,
    qubits: Chart,
    checks: Chart,
    rows: Vec<Vec<usize>>,
    columns: Vec<Vec<usize>>,
    phase: [PhaseAxis; 2],
}

impl VerifiedQuotientAction {
    /// Return the two verified physical generator permutations `(gx, gy)` of this abelian action.
    pub fn physical_generators(&self) -> (Vec<usize>, Vec<usize>) {
        let n = self.n();
        let tx = (1 % self.g.l) * self.g.m;
        let ty = 1 % self.g.m;
        let gx = (0..n)
            .map(|i| self.qubits.physical_shift(self.g, i, tx))
            .collect();
        let gy = (0..n)
            .map(|i| self.qubits.physical_shift(self.g, i, ty))
            .collect();
        (gx, gy)
    }

    /// Verifies explicitly supplied physical axis permutations. Use the identity
    /// for the second axis of a cyclic group.
    pub fn verify(
        n: usize,
        rows: &[Vec<u32>],
        dimensions: [usize; 2],
        p: [Vec<usize>; 2],
        r: [Vec<usize>; 2],
    ) -> QResult<Self> {
        Self::certify(n, normalized_rows(n, rows)?, dimensions, &p, &r)
    }

    fn certify(
        n: usize,
        rows: Vec<Vec<usize>>,
        dimensions: [usize; 2],
        p: &[Vec<usize>; 2],
        r: &[Vec<usize>; 2],
    ) -> QResult<Self> {
        let g = Group::new(dimensions[0], dimensions[1])?;
        let mut columns = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            for &q in row {
                columns[q].push(i);
            }
        }
        let mut image = Vec::new();
        for a in 0..2 {
            if permutation_order(&p[a], n)? != dimensions[a]
                || dimensions[a] % permutation_order(&r[a], rows.len())? != 0
            {
                return Err("incorrect axis period");
            }
            for q in 0..n {
                image.clear();
                image.extend(columns[q].iter().map(|&i| r[a][i]));
                image.sort_unstable();
                if image != columns[p[a][q]] {
                    return Err("generator violates matrix equivariance");
                }
            }
        }
        if !commute(&p[0], &p[1]) || !commute(&r[0], &r[1]) {
            return Err("noncommuting axes");
        }
        let qubits = Chart::new(g, p);
        for t in 1..g.order {
            if qubits.orbits.iter().all(|b| b.size == 1 || b.by_t[t] == b.first) {
                return Err("dependent qubit axes");
            }
        }
        let checks = Chart::new(g, r);
        let phase = [PhaseAxis::new(g, &checks, 0)?, PhaseAxis::new(g, &checks, 1)?];
        Ok(Self { g, qubits, checks, rows, columns, phase })
    }

    pub fn n(&self) -> usize {
        self.columns.len()
    }

    pub fn check_count(&self) -> usize {
        self.rows.len()
    }

    pub fn dimensions(&self) -> [usize; 2] {
        [self.g.l, self.g.m]
    }

    pub fn group_order(&self) -> usize {
        self.g.order
    }

    pub fn detect_from_generators(
        n: usize,
        rows: &[Vec<u32>],
        generators: &[Vec<usize>],
    ) -> QResult<Self> {
        detect_from_generators(n, rows, generators)
    }

    pub fn canonicalize_lex(&self, checks: &[usize]) -> QResult<Canonical> {
        Ok(self.checks.lex(self.g, &self.checks.slots(checks)?, true))
    }

    pub fn canonicalize_phase(&self, checks: &[usize]) -> QResult<Canonical> {
        self.canonical(KeyScheme::FieldPhase, checks, true)
    }

    /// Start at `[0, 0]` for the empty syndrome. `was_set` is the bit value
    /// immediately before this toggle.
    pub fn toggle_phase(
        &self,
        sums: &mut [u32; 2],
        check: usize,
        was_set: bool,
    ) -> QResult<()> {
        let s = *self.checks.slot.get(check).ok_or("check out of range")?;
        self.validate_sums(*sums)?;
        for (a, sum) in self.phase.iter().zip(sums.iter_mut()) {
            *sum = a.update(*sum, s, was_set);
        }
        Ok(())
    }

    fn validate_sums(&self, sums: [u32; 2]) -> QResult<()> {
        if (0..2).any(|i| u64::from(sums[i]) >= self.phase[i].p) {
            return Err("invalid phase residue");
        }
        Ok(())
    }

    /// Constant-time frame selection from incrementally maintained sums.
    /// `None` selects the translation-invariant lexicographic fallback.
    pub fn phase_transporter(&self, sums: [u32; 2]) -> QResult<Option<usize>> {
        self.validate_sums(sums)?;
        Ok(self.phase[0].frame(sums[0]).zip(self.phase[1].frame(sums[1]))
            .map(|(x, y)| x * self.g.m + y))
    }

    fn canonical(&self, scheme: KeyScheme, checks: &[usize], lifts: bool) -> QResult<Canonical> {
        let slots = self.checks.slots(checks)?;
        if scheme == KeyScheme::FieldPhase {
            let mut sums = [0; 2];
            for &s in &slots {
                for (i, a) in self.phase.iter().enumerate() {
                    sums[i] = a.update(sums[i], s, false);
                }
            }
            if let Some(t) = self.phase_transporter(sums)? {
                let mut out: Vec<_> = slots.iter().map(|&s| {
                    self.checks.physical[self.checks.shift(self.g, s, t)]
                }).collect();
                out.sort_unstable();
                return Ok((out, t, if lifts { vec![0] } else { Vec::new() }));
            }
        }
        Ok(self.checks.lex(self.g, &slots, lifts))
    }

    fn syndrome(&self, support: &[usize]) -> Vec<usize> {
        let mut bits = Vec::new();
        for &q in support {
            bits.extend_from_slice(&self.columns[q]);
        }
        bits.sort_unstable();
        let mut write = 0;
        let mut i = 0;
        while i < bits.len() {
            let point = bits[i];
            let start = i;
            while i < bits.len() && bits[i] == point {
                i += 1;
            }
            if (i - start) % 2 != 0 {
                bits[write] = point;
                write += 1;
            }
        }
        bits.truncate(write);
        bits
    }

    fn translated_support(&self, support: &[usize], t: usize) -> Vec<usize> {
        let mut out: Vec<_> = support.iter()
            .map(|&q| self.qubits.physical_shift(self.g, q, t)).collect();
        out.sort_unstable();
        out
    }
}

fn induced_rows(dict: &HashMap<Vec<usize>, Vec<usize>>, m: usize, p: &[usize])
    -> Option<Vec<usize>>
{
    let mut r = vec![0; m];
    for (row, src) in dict {
        let mut image: Vec<_> = row.iter().map(|&q| p[q]).collect();
        image.sort_unstable();
        let dst = dict.get(&image)?;
        if src.len() != dst.len() {
            return None;
        }
        // Occurrence number gives a consistent group action on repeated rows.
        for (&i, &j) in src.iter().zip(dst) {
            r[i] = j;
        }
    }
    Some(r)
}

/// Finds a largest cyclic or two-axis direct-product subgroup of the supplied
/// permutation group preserving the physical row multiset. The general fallback
/// enumerates the generated group and can be expensive for large ambient groups.
pub fn detect_from_generators(
    n: usize,
    rows: &[Vec<u32>],
    generators: &[Vec<usize>],
) -> QResult<VerifiedQuotientAction> {
    let rows = normalized_rows(n, rows)?;
    let mut dict: HashMap<Vec<usize>, Vec<usize>> = HashMap::new();
    for (i, row) in rows.iter().enumerate() {
        dict.entry(row.clone()).or_default().push(i);
    }
    let identity: Vec<_> = (0..n).collect();
    let mut gens = Vec::new();
    for p in generators {
        permutation_order(p, n)?;
        if p != &identity && !gens.contains(p) {
            gens.push(p.clone());
        }
    }

    let certify = |a: &[usize], b: &[usize]| -> QResult<VerifiedQuotientAction> {
        let p = [a.to_vec(), b.to_vec()];
        let r = [
            induced_rows(&dict, rows.len(), a).ok_or("not a matrix action")?,
            induced_rows(&dict, rows.len(), b).ok_or("not a matrix action")?,
        ];
        let dims = [permutation_order(a, n)?, permutation_order(b, n)?];
        VerifiedQuotientAction::certify(n, rows.clone(), dims, &p, &r)
    };
    if gens.len() <= 2 {
        let a = gens.first().unwrap_or(&identity);
        let b = gens.get(1).unwrap_or(&identity);
        if let Ok(action) = certify(a, b) {
            return Ok(action);
        }
    }

    const MAX_GROUP_CLOSURE: usize = 65_536;
    let mut elements = vec![identity.clone()];
    let mut ids = HashMap::from([(identity.clone(), 0usize)]);
    let mut cursor = 0;
    while cursor < elements.len() {
        for p in &gens {
            let v = compose(p, &elements[cursor]);
            if !ids.contains_key(&v) {
                if elements.len() >= MAX_GROUP_CLOSURE {
                    return Err("group closure exceeds build cap");
                }
                ids.insert(v.clone(), elements.len());
                elements.push(v);
            }
        }
        cursor += 1;
    }

    let valid: Vec<_> = elements.iter()
        .map(|v| induced_rows(&dict, rows.len(), v).is_some()).collect();
    let bound = valid.iter().filter(|&&v| v).count();
    let mut seen_generator = vec![false; elements.len()];
    let mut cyclic = Vec::new();
    for i in 0..elements.len() {
        if !valid[i] || seen_generator[i] {
            continue;
        }
        let mut powers = vec![0usize];
        let mut j = i;
        while j != 0 {
            powers.push(j);
            let next = compose(&elements[i], &elements[j]);
            j = *ids.get(&next).ok_or("incomplete permutation closure")?;
        }
        for (e, &v) in powers.iter().enumerate() {
            if gcd(e, powers.len()) == 1 {
                seen_generator[v] = true;
            }
        }
        if powers.len() == bound {
            return certify(&elements[i], &identity);
        }
        powers.sort_unstable();
        cyclic.push((i, powers));
    }
    cyclic.sort_by_key(|(i, c)| (std::cmp::Reverse(c.len()), *i));
    let mut best = (cyclic[0].1.len(), cyclic[0].0, 0usize);
    for (i, (a, ca)) in cyclic.iter().enumerate() {
        for (b, cb) in &cyclic[i + 1..] {
            if ca.len() > bound / cb.len() {
                continue;
            }
            let size = ca.len() * cb.len();
            if size <= best.0 {
                break;
            }
            if commute(&elements[*a], &elements[*b])
                && cb.iter().all(|&v| v == 0 || ca.binary_search(&v).is_err())
            {
                best = (size, *a, *b);
                if size == bound {
                    return certify(&elements[*a], &elements[*b]);
                }
            }
        }
    }
    certify(&elements[best.1], &elements[best.2])
}

pub fn from_csr(code: &crate::csr::CsrCode) -> QResult<VerifiedQuotientAction> {
    let rows: Vec<_> = (0..code.m).map(|r| code.hr(r).to_vec()).collect();
    detect_from_generators(code.n, &rows, &code.generators)
}

/// Exact cumulative number of support orbits through weight `w`.
pub fn burnside_support_orbit_cap(a: &VerifiedQuotientAction, w: usize) -> QResult<u64> {
    let w = w.min(a.n());
    let mut total = 0u128;
    if a.qubits.orbits.iter().all(|b| b.size == a.g.order) {
        let mut multiplicities = HashMap::<usize, usize>::new();
        for t in 0..a.g.order {
            *multiplicities.entry(a.g.element_order(t)).or_default() += 1;
        }
        for (d, count) in multiplicities {
            for k in 0..=w / d {
                let term = binom(a.n() / d, k)?.checked_mul(count as u128)
                    .ok_or("Burnside overflow")?;
                total = checked_sum(total, term)?;
            }
        }
    } else {
        let mut seen = vec![false; a.n()];
        let mut poly = vec![0u128; w + 1];
        for t in 0..a.g.order {
            seen.fill(false);
            poly.fill(0);
            poly[0] = 1;
            for start in 0..a.n() {
                if seen[start] {
                    continue;
                }
                let mut len = 0;
                let mut s = start;
                while !seen[s] {
                    seen[s] = true;
                    len += 1;
                    s = a.qubits.shift(a.g, s, t);
                }
                for j in (len..=w).rev() {
                    poly[j] = checked_sum(poly[j], poly[j - len])?;
                }
            }
            for &c in &poly {
                total = checked_sum(total, c)?;
            }
        }
    }
    let order = a.g.order as u128;
    if total % order != 0 {
        return Err("nonintegral orbit count");
    }
    to_u64(total / order)
}

fn blocks(cap: u64, bits: u32) -> QResult<u64> {
    to_u64((u128::from(cap) * u128::from(bits) + 511) / 512)
}

pub fn osg_filter_bytes(c3: u64) -> QResult<u64> {
    to_u64(128 + 64 * u128::from(blocks(c3, 16)?))
}

pub fn icc_full_bytes(c3: u64, c4: u64) -> QResult<u64> {
    to_u64(128 + 64 * u128::from(blocks(c4, 24)?)
        + 8 * u128::from(c3) + 12 * u128::from(c4))
}

/// Addendum A §1 power-of-two Bloom block planner with checked `u128` arithmetic.
/// Takes `next_power_of_two(ceil(bits_per_entry * cap / 512))` if it fits within
/// `max_section_bytes` after reserving the 128-byte header and `exact_bytes`, else
/// the largest power of two that fits; rejects if even 1 block cannot fit.
pub fn plan_pow2_bloom_blocks(
    cap: u64,
    bits_per_entry: u32,
    max_section_bytes: u64,
    exact_bytes: u64,
) -> QResult<(u64, u64)> {
    let fixed = 128u128
        .checked_add(u128::from(exact_bytes))
        .ok_or("section size overflow")?;
    let max_b = u128::from(max_section_bytes);
    if fixed.checked_add(64).ok_or("section size overflow")? > max_b {
        return Err("section exceeds budget before bloom allocation");
    }
    let avail_blocks = (max_b - fixed) / 64;
    let nominal = (u128::from(cap)
        .checked_mul(u128::from(bits_per_entry))
        .ok_or("bloom bit overflow")?
        .checked_add(511)
        .ok_or("bloom bit overflow")?)
        / 512;
    let nominal = nominal.max(1);
    let mut pow2 = 1u128;
    while pow2 < nominal {
        pow2 = pow2.checked_shl(1).ok_or("pow2 overflow")?;
    }
    let chosen = if pow2 <= avail_blocks {
        pow2
    } else {
        let mut p = 1u128;
        while p.checked_shl(1).is_some_and(|n| n <= avail_blocks) {
            p <<= 1;
        }
        p
    };
    let total = fixed
        .checked_add(chosen.checked_mul(64).ok_or("bloom bytes overflow")?)
        .ok_or("total bytes overflow")?;
    Ok((to_u64(chosen)?, to_u64(total)?))
}

/// Addendum A §1 OSG (`<= 10.5 MiB/sector`, 16 bits/entry) power-of-two section plan.
pub fn plan_osg_section_pow2(c3: u64) -> QResult<(u64, u64)> {
    const MAX_OSG_SECTOR: u64 = 10 * 1024 * 1024 + 512 * 1024;
    plan_pow2_bloom_blocks(c3, 16, MAX_OSG_SECTOR, 0)
}

/// Wave-7 `CompactExact3` (`<= 80 MiB/sector`, 16-bit Bloom3 + complete `Exact3`, `#110`).
pub fn plan_compact_exact3_pow2(c3: u64) -> QResult<(u64, u64)> {
    const MAX_COMPACT_EXACT3_SECTOR: u64 = 80 * 1024 * 1024;
    let exact3_bytes = 8u128
        .checked_mul(u128::from(c3))
        .ok_or("exact3 byte overflow")?;
    plan_pow2_bloom_blocks(c3, 16, MAX_COMPACT_EXACT3_SECTOR, to_u64(exact3_bytes)?)
}

/// Addendum A §1 ICC (`<= 28 GiB/sector`, 24 bits/entry + Exact3 + Exact4) power-of-two section plan.
pub fn plan_icc_section_pow2(c3: u64, c4: u64) -> QResult<(u64, u64)> {
    const MAX_ICC_SECTOR: u64 = 28 * 1024 * 1024 * 1024;
    let exact = 8u128
        .checked_mul(u128::from(c3))
        .and_then(|a| a.checked_add(12u128.checked_mul(u128::from(c4))?))
        .ok_or("exact table byte overflow")?;
    let exact_u64 = to_u64(exact)?;
    plan_pow2_bloom_blocks(c4, 24, MAX_ICC_SECTOR, exact_u64)
}

/// Addendum A §4 stable domain-separated SplitMix64 routing lane.
#[inline]
fn addendum_a_mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub fn addendum_a_lane(seed: u64, domain: u64, ids: &[u32]) -> u64 {
    let mut h = addendum_a_mix(seed ^ domain ^ ((ids.len() as u64) << 32));
    for &id in ids {
        h = addendum_a_mix(
            h.wrapping_add(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(u64::from(id)),
        );
    }
    addendum_a_mix(h ^ 0xd6e8_feb8_6659_fd93)
}

/// Addendum A §6 allocation-free exact-3 self-pair zero-residual join kernel.
/// Enumerates `(h in Stab(c), g in T)` and visits every disjoint union `P_g(u) U P_{g+h}(v)`.
pub fn visit_zero_pair<B>(
    u: &[u32],
    v: &[u32],
    order: u32,
    stable: impl Fn(u32) -> bool,
    add: impl Fn(u32, u32) -> u32,
    qubit_at: impl Fn(u32, u32) -> u32,
    mut step: impl FnMut() -> std::ops::ControlFlow<B>,
    mut visit: impl FnMut(&[u32]) -> std::ops::ControlFlow<B>,
) -> std::ops::ControlFlow<B> {
    debug_assert!(u.len() <= 3 && v.len() <= 3);
    let mut buf = [0u32; 6];
    for h in 0..order {
        step()?;
        if !stable(h) {
            continue;
        }
        for g in 0..order {
            step()?;
            let gh = add(g, h);
            for (i, &q) in u.iter().enumerate() {
                buf[i] = qubit_at(g, q);
            }
            let mut len = u.len();
            for &q in v {
                let x = qubit_at(gh, q);
                if buf[..len].contains(&x) {
                    break;
                }
                buf[len] = x;
                len += 1;
            }
            if len == u.len() + v.len() {
                buf[..len].sort_unstable();
                visit(&buf[..len])?;
            }
        }
    }
    std::ops::ControlFlow::Continue(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Profile {
    CompactOsg = 1,
    IccExact3 = 2,
    IccHighRam = 3,
    /// Wave-7 OSG/Tier-1 compact profile: 16-bit Bloom3 + complete Exact3 (`<= 80 MiB/sector`).
    CompactExact3 = 4,
}

impl Profile {
    fn decode(flags: u8) -> QResult<Self> {
        match flags & !SINGLE_TAG {
            1 => Ok(Self::CompactOsg),
            2 => Ok(Self::IccExact3),
            3 => Ok(Self::IccHighRam),
            4 => Ok(Self::CompactExact3),
            _ => Err("unknown profile flags"),
        }
    }

    fn bloom_depth(self) -> usize {
        if matches!(self, Self::CompactOsg | Self::CompactExact3) { 3 } else { 4 }
    }

    fn probes(self) -> u32 {
        if matches!(self, Self::CompactOsg | Self::CompactExact3) { 11 } else { 17 }
    }

    fn layout(self, a: &VerifiedQuotientAction) -> QResult<(u64, u64, u64)> {
        let c3 = burnside_support_orbit_cap(a, 3)?;
        if self == Self::CompactOsg {
            let (pow2_blocks, _bytes) = plan_osg_section_pow2(c3)?;
            return Ok((0, 0, pow2_blocks));
        }
        if support_count(a.n(), 3)? - 1 > u128::from(u32::MAX) {
            return Err("exact-three rank exceeds u32");
        }
        if self == Self::CompactExact3 {
            let (pow2_blocks, _bytes) = plan_compact_exact3_pow2(c3)?;
            return Ok((c3, 0, pow2_blocks));
        }
        let c4 = burnside_support_orbit_cap(a, 4)?;
        if self == Self::IccHighRam {
            if support_count(a.n(), 4)? - 1 > u128::from(u64::MAX) {
                return Err("exact-four rank exceeds u64");
            }
            let (pow2_blocks, _bytes) = plan_icc_section_pow2(c3, c4)?;
            Ok((c3, c4, pow2_blocks))
        } else {
            let exact3_bytes = 8u128
                .checked_mul(u128::from(c3))
                .ok_or("exact3 byte overflow")?;
            let (pow2_blocks, _bytes) = plan_pow2_bloom_blocks(
                c4,
                24,
                28 * 1024 * 1024 * 1024,
                to_u64(exact3_bytes)?,
            )?;
            Ok((c3, 0, pow2_blocks))
        }
    }
}

#[repr(C)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SectorHeader {
    pub magic: [u8; 8],
    pub version: u16,
    pub css_side: u8,
    pub flags: u8,
    pub n: u32,
    pub check_count: u32,
    pub group_order: u32,
    pub rows3: u64,
    pub rows4: u64,
    pub bloom_blocks: u64,
    pub hash_seed: u64,
    pub key_scheme: u32,
    pub probe_count: u32,
    pub matrix_action_digest: [u8; 32],
    pub artifact_digest: [u8; 32],
}

#[repr(C)]
#[derive(Default)]
struct BloomBlock {
    words: [AtomicU64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Exact3Row {
    pub tag: u32,
    pub support_rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Exact4Row {
    pub tag: u32,
    pub rank_lo: u32,
    pub rank_hi: u32,
}

impl Exact4Row {
    fn rank(self) -> u64 {
        u64::from(self.rank_lo) | (u64::from(self.rank_hi) << 32)
    }
}

const _: () = {
    assert!(std::mem::size_of::<SectorHeader>() == 128);
    assert!(std::mem::size_of::<BloomBlock>() == 64);
    assert!(std::mem::size_of::<Exact3Row>() == 8);
    assert!(std::mem::size_of::<Exact4Row>() == 12);
};

struct Reader<'a> {
    rest: &'a [u8],
}

impl Reader<'_> {
    fn array<const N: usize>(&mut self) -> QResult<[u8; N]> {
        let bytes = self.rest.get(..N).ok_or("truncated sector")?;
        let out = bytes.try_into().map_err(|_| "truncated field")?;
        self.rest = &self.rest[N..];
        Ok(out)
    }

    fn u32(&mut self) -> QResult<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> QResult<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
}

impl SectorHeader {
    fn encode(&self, zero_digest: bool) -> [u8; HEADER_BYTES] {
        let mut h = [0; HEADER_BYTES];
        h[..8].copy_from_slice(&self.magic);
        h[8..10].copy_from_slice(&self.version.to_le_bytes());
        h[10] = self.css_side;
        h[11] = self.flags;
        h[12..16].copy_from_slice(&self.n.to_le_bytes());
        h[16..20].copy_from_slice(&self.check_count.to_le_bytes());
        h[20..24].copy_from_slice(&self.group_order.to_le_bytes());
        h[24..32].copy_from_slice(&self.rows3.to_le_bytes());
        h[32..40].copy_from_slice(&self.rows4.to_le_bytes());
        h[40..48].copy_from_slice(&self.bloom_blocks.to_le_bytes());
        h[48..56].copy_from_slice(&self.hash_seed.to_le_bytes());
        h[56..60].copy_from_slice(&self.key_scheme.to_le_bytes());
        h[60..64].copy_from_slice(&self.probe_count.to_le_bytes());
        h[64..96].copy_from_slice(&self.matrix_action_digest);
        if !zero_digest {
            h[96..].copy_from_slice(&self.artifact_digest);
        }
        h
    }

    fn read(r: &mut Reader<'_>) -> QResult<Self> {
        Ok(Self {
            magic: r.array()?,
            version: u16::from_le_bytes(r.array()?),
            css_side: r.array::<1>()?[0],
            flags: r.array::<1>()?[0],
            n: r.u32()?,
            check_count: r.u32()?,
            group_order: r.u32()?,
            rows3: r.u64()?,
            rows4: r.u64()?,
            bloom_blocks: r.u64()?,
            hash_seed: r.u64()?,
            key_scheme: r.u32()?,
            probe_count: r.u32()?,
            matrix_action_digest: r.array()?,
            artifact_digest: r.array()?,
        })
    }

    fn length(&self) -> QResult<usize> {
        let bytes = 128 + 64 * u128::from(self.bloom_blocks)
            + 8 * u128::from(self.rows3) + 12 * u128::from(self.rows4);
        usize::try_from(bytes).map_err(|_| "sector length exceeds address space")
    }
}

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    used: usize,
    bytes: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0; 64],
            used: 0,
            bytes: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,
            0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
            0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,
            0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,
            0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
            0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,
            0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,
            0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
            0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.bytes = self.bytes.wrapping_add(data.len() as u64);
        if self.used != 0 {
            let n = (64 - self.used).min(data.len());
            self.buf[self.used..self.used + n].copy_from_slice(&data[..n]);
            self.used += n;
            data = &data[n..];
            if self.used < 64 {
                return;
            }
            let block = self.buf;
            self.compress(&block);
            self.used = 0;
        }
        while let Some(block) = data.get(..64) {
            let mut b = [0; 64];
            b.copy_from_slice(block);
            self.compress(&b);
            data = &data[64..];
        }
        self.buf[..data.len()].copy_from_slice(data);
        self.used = data.len();
    }

    fn number(&mut self, n: usize) {
        self.update(&(n as u64).to_le_bytes());
    }

    fn numbers(&mut self, v: &[usize]) {
        self.number(v.len());
        for &n in v {
            self.number(n);
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bits = self.bytes.wrapping_mul(8);
        let mut pad = [0; 64];
        pad[0] = 0x80;
        let n = if self.used < 56 { 56 - self.used } else { 120 - self.used };
        self.update(&pad[..n]);
        self.update(&bits.to_be_bytes());
        let mut out = [0; 32];
        for (chunk, word) in out.chunks_exact_mut(4).zip(self.state) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

impl Write for Sha256 {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.update(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Binds physical matrix ordering, both action generators, orbit charts and
/// the deterministic canonicalization parameters to one CSS side.
pub fn matrix_action_digest(
    a: &VerifiedQuotientAction,
    css_side: u8,
    scheme: KeyScheme,
) -> QResult<[u8; 32]> {
    if css_side > 1 {
        return Err("invalid CSS side");
    }
    let mut h = Sha256::new();
    h.update(b"qedist.t3.matrix-action.v2.addendum_a_route");
    h.update(&[css_side]);
    h.update(&(scheme as u32).to_le_bytes());
    h.number(a.n());
    h.number(a.check_count());
    h.numbers(&a.dimensions());
    for row in &a.rows {
        h.numbers(row);
    }
    for chart in [&a.qubits, &a.checks] {
        h.numbers(&chart.physical);
        h.numbers(&chart.block);
        h.numbers(&chart.coordinate);
        h.number(chart.orbits.len());
        for b in &chart.orbits {
            h.number(b.first);
            h.number(b.size);
            h.numbers(&b.by_t);
            h.numbers(&b.kernel);
        }
        for t in [(1 % a.g.l) * a.g.m, 1 % a.g.m] {
            for i in 0..chart.slot.len() {
                h.number(chart.physical_shift(a.g, i, t));
            }
        }
    }
    if scheme == KeyScheme::FieldPhase {
        for axis in &a.phase {
            h.number(axis.d);
            h.update(&axis.p.to_le_bytes());
            h.update(&axis.root.to_le_bytes());
            for v in [&axis.phase, &axis.contribution] {
                h.number(v.len());
                for word in v {
                    h.update(&word.to_le_bytes());
                }
            }
        }
    }
    Ok(h.finish())
}

#[inline]
fn addendum_a_lane_usize(seed: u64, domain: u64, ids: &[usize]) -> u64 {
    let mut h = addendum_a_mix(seed ^ domain ^ ((ids.len() as u64) << 32));
    for &id in ids {
        h = addendum_a_mix(
            h.wrapping_add(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(id as u64),
        );
    }
    addendum_a_mix(h ^ 0xd6e8_feb8_6659_fd93)
}

#[derive(Clone, Copy)]
struct Route {
    block: u64,
    probes: u64,
    tag: u32,
}

/// Unified production & persisted Addendum-A routing hash (`#61` Blocker #3).
/// Matches `addendum_a_lane` bit-for-bit (tag=lane0>>32, block=lane1, start=lane2&511, stride=(lane3|1)&511).
fn route(seed: u64, key: &[usize], single_tag: bool) -> Route {
    let tag = if single_tag {
        0
    } else {
        (addendum_a_lane_usize(seed, 0, key) >> 32) as u32
    };
    let block = addendum_a_lane_usize(seed, 1, key);
    let start = addendum_a_lane_usize(seed, 2, key) & 511;
    let step = (addendum_a_lane_usize(seed, 3, key) | 1) & 511;
    Route {
        block,
        probes: start | (step << 32),
        tag,
    }
}

impl BloomBlock {
    fn positions(hash: u64, count: u32) -> impl Iterator<Item = (usize, u64)> {
        let start = (hash & 511) as u32;
        let step = ((hash >> 32) as u32 & 511) | 1;
        (0..count).map(move |i| {
            let bit = (start + i * step) & 511;
            ((bit / 64) as usize, 1u64 << (bit % 64))
        })
    }

    fn insert(&self, hash: u64, count: u32) {
        for (word, bit) in Self::positions(hash, count) {
            self.words[word].fetch_or(bit, AtomicOrdering::Relaxed);
        }
    }

    fn contains(&self, hash: u64, count: u32) -> bool {
        Self::positions(hash, count).all(|(word, bit)| {
            self.words[word].load(AtomicOrdering::Relaxed) & bit != 0
        })
    }
}

pub struct QuotientSector<'a> {
    action: &'a VerifiedQuotientAction,
    header: SectorHeader,
    profile: Profile,
    scheme: KeyScheme,
    bloom: Vec<BloomBlock>,
    exact3: Vec<Exact3Row>,
    exact4: Vec<Exact4Row>,
}

impl<'a> QuotientSector<'a> {
    pub fn header(&self) -> &SectorHeader {
        &self.header
    }

    /// Returns `true` iff this sector's verified action matches `expected` (O(1) pointer fast path
    /// with full row-matrix equality fallback). Prevents cross-sector / stale-sector false prunes.
    pub fn belongs_to(&self, expected: &VerifiedQuotientAction) -> bool {
        std::ptr::eq(self.action, expected)
            || (self.action.n() == expected.n() && self.action.rows == expected.rows)
    }

    fn route(&self, key: &[usize]) -> Route {
        route(self.header.hash_seed, key, self.header.flags & SINGLE_TAG != 0)
    }

    fn block(&self, key: Route) -> &BloomBlock {
        &self.bloom[(key.block & (self.header.bloom_blocks - 1)) as usize]
    }

    fn write_payload(&self, w: &mut impl Write) -> io::Result<()> {
        let mut buf = [0; 64];
        for b in &self.bloom {
            for (chunk, word) in buf.chunks_exact_mut(8).zip(&b.words) {
                chunk.copy_from_slice(&word.load(AtomicOrdering::Relaxed).to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        for row in &self.exact3 {
            buf[..4].copy_from_slice(&row.tag.to_le_bytes());
            buf[4..8].copy_from_slice(&row.support_rank.to_le_bytes());
            w.write_all(&buf[..8])?;
        }
        for row in &self.exact4 {
            buf[..4].copy_from_slice(&row.tag.to_le_bytes());
            buf[4..8].copy_from_slice(&row.rank_lo.to_le_bytes());
            buf[8..12].copy_from_slice(&row.rank_hi.to_le_bytes());
            w.write_all(&buf[..12])?;
        }
        Ok(())
    }

    /// Use a buffered writer for large sectors to keep serialization memory bounded.
    pub fn write_to(&self, mut w: impl Write) -> io::Result<()> {
        w.write_all(&self.header.encode(false))?;
        self.write_payload(&mut w)
    }

    pub fn to_bytes(&self) -> QResult<Vec<u8>> {
        let mut out = reserved(self.header.length()?)?;
        self.write_to(&mut out).map_err(|_| "sector serialization failed")?;
        Ok(out)
    }

    /// `trusted_digest` is obtained from the producer or an authenticated
    /// manifest. A digest read from `bytes` does not authenticate those bytes.
    pub fn from_bytes(
        action: &'a VerifiedQuotientAction,
        css_side: u8,
        trusted_digest: &[u8; 32],
        bytes: &[u8],
    ) -> QResult<Self> {
        let mut r = Reader { rest: bytes };
        let h = SectorHeader::read(&mut r)?;
        if h.magic != MAGIC || h.version != VERSION || css_side > 1 || h.css_side != css_side {
            return Err("incompatible sector header");
        }
        if h.n as usize != action.n() || h.check_count as usize != action.check_count()
            || h.group_order as usize != action.group_order()
        {
            return Err("wrong sector dimensions");
        }
        let profile = Profile::decode(h.flags)?;
        let scheme = KeyScheme::decode(h.key_scheme)?;
        if !h.bloom_blocks.is_power_of_two()
            || h.length()? != bytes.len()
            || h.probe_count != profile.probes()
        {
            return Err("inconsistent sector layout");
        }
        if &h.artifact_digest != trusted_digest {
            return Err("untrusted artifact digest");
        }
        let mut sha = Sha256::new();
        sha.update(&h.encode(true));
        sha.update(r.rest);
        if sha.finish() != h.artifact_digest {
            return Err("artifact digest mismatch");
        }
        if h.matrix_action_digest != matrix_action_digest(action, css_side, scheme)? {
            return Err("matrix/action digest mismatch");
        }
        if (h.rows3, h.rows4, h.bloom_blocks) != profile.layout(action)? {
            return Err("incomplete sector");
        }

        let mut bloom = reserved(to_usize(h.bloom_blocks)?)?;
        for _ in 0..h.bloom_blocks {
            let block = BloomBlock::default();
            for word in &block.words {
                word.store(r.u64()?, AtomicOrdering::Relaxed);
            }
            bloom.push(block);
        }
        let mut exact3 = reserved(to_usize(h.rows3)?)?;
        let limit3 = support_count(action.n(), 3)?;
        for _ in 0..h.rows3 {
            let row = Exact3Row { tag: r.u32()?, support_rank: r.u32()? };
            if u128::from(row.support_rank) >= limit3 || exact3.last().is_some_and(|v| v > &row) {
                return Err("invalid exact-three index");
            }
            exact3.push(row);
        }
        let mut exact4 = reserved(to_usize(h.rows4)?)?;
        let limit4 = support_count(action.n(), 4)?;
        for _ in 0..h.rows4 {
            let row = Exact4Row { tag: r.u32()?, rank_lo: r.u32()?, rank_hi: r.u32()? };
            if u128::from(row.rank()) >= limit4 || exact4.last().is_some_and(|v| v > &row) {
                return Err("invalid exact-four index");
            }
            exact4.push(row);
        }
        if !r.rest.is_empty() {
            return Err("trailing sector data");
        }
        Ok(Self { action, header: h, profile, scheme, bloom, exact3, exact4 })
    }
}

pub struct QuotientMitmBuilder<'a> {
    action: &'a VerifiedQuotientAction,
    css_side: u8,
    scheme: KeyScheme,
    profile: Profile,
    seed: u64,
    single_tag: bool,
}

impl<'a> QuotientMitmBuilder<'a> {
    pub fn new(
        action: &'a VerifiedQuotientAction,
        css_side: u8,
        profile: Profile,
        scheme: KeyScheme,
        hash_seed: u64,
    ) -> Self {
        Self { action, css_side, profile, scheme, seed: hash_seed, single_tag: false }
    }

    pub fn build(self) -> QResult<QuotientSector<'a>> {
        let a = self.action;
        let digest = matrix_action_digest(a, self.css_side, self.scheme)?;
        let (rows3, rows4, bloom_blocks) = self.profile.layout(a)?;
        let header = SectorHeader {
            magic: MAGIC,
            version: VERSION,
            css_side: self.css_side,
            flags: self.profile as u8 | if self.single_tag { SINGLE_TAG } else { 0 },
            n: a.n() as u32,
            check_count: a.check_count() as u32,
            group_order: a.group_order() as u32,
            rows3,
            rows4,
            bloom_blocks,
            hash_seed: self.seed,
            key_scheme: self.scheme as u32,
            probe_count: self.profile.probes(),
            matrix_action_digest: digest,
            artifact_digest: [0; 32],
        };
        header.length()?;
        let nb = to_usize(bloom_blocks)?;
        let mut bloom = reserved(nb)?;
        bloom.resize_with(nb, BloomBlock::default);
        let mut sector = QuotientSector {
            action: a,
            header,
            profile: self.profile,
            scheme: self.scheme,
            bloom,
            exact3: reserved(to_usize(rows3)?)?,
            exact4: reserved(to_usize(rows4)?)?,
        };
        let depth = self.profile.bloom_depth();
        let mut emitted = 0u64;
        let mut emit = |slots: &[usize]| -> QResult<()> {
            let e = a.qubits.physical_list(slots);
            let (key, t, _) = a.canonical(self.scheme, &a.syndrome(&e), false)?;
            let hash = sector.route(&key);
            sector.block(hash).insert(hash.probes, sector.header.probe_count);
            if rows4 != 0 || (rows3 != 0 && e.len() <= 3) {
                let rank = support_rank(a.n(), &a.translated_support(&e, t))?;
                if e.len() <= 3 && rows3 != 0 {
                    sector.exact3.push(Exact3Row {
                        tag: hash.tag,
                        support_rank: u32::try_from(rank).map_err(|_| "rank exceeds u32")?,
                    });
                }
                if rows4 != 0 {
                    sector.exact4.push(Exact4Row {
                        tag: hash.tag, rank_lo: rank as u32, rank_hi: (rank >> 32) as u32,
                    });
                }
            }
            emitted = emitted.checked_add(1).ok_or("emission count overflow")?;
            Ok(())
        };
        emit(&[])?;
        let mut support = Vec::with_capacity(depth);
        for b in &a.qubits.orbits {
            support.push(b.first);
            enumerate_pinned(a, depth, &mut support, b.first + 1, &mut emit)?;
            support.pop();
        }
        if emitted != burnside_support_orbit_cap(a, depth)?
            || sector.exact3.len() as u64 != rows3 || sector.exact4.len() as u64 != rows4
        {
            return Err("support-orbit enumeration count mismatch");
        }
        sector.exact3.sort_unstable();
        sector.exact4.sort_unstable();
        let mut sha = Sha256::new();
        sha.update(&sector.header.encode(true));
        sector.write_payload(&mut sha).map_err(|_| "artifact hashing failed")?;
        sector.header.artifact_digest = sha.finish();
        Ok(sector)
    }
}

fn enumerate_pinned(
    a: &VerifiedQuotientAction,
    depth: usize,
    slots: &mut Vec<usize>,
    next: usize,
    emit: &mut impl FnMut(&[usize]) -> QResult<()>,
) -> QResult<()> {
    if a.qubits.is_least_support(a.g, slots) {
        emit(slots)?;
    }
    if slots.len() < depth {
        for s in next..a.n() {
            slots.push(s);
            enumerate_pinned(a, depth, slots, s + 1, emit)?;
            slots.pop();
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProbeResult {
    /// Newly added physical qubits, sorted.
    Found(Vec<usize>),
    /// Exhaustively excluded under the supplied constraints.
    Impossible,
    /// Resume complete solver search.
    Defer,
}

fn xor_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => { out.push(a[i]); i += 1; }
            Ordering::Greater => { out.push(b[j]); j += 1; }
            Ordering::Equal => { i += 1; j += 1; }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

struct Search<'s, 'a, F> {
    sector: &'s QuotientSector<'a>,
    eligible: Vec<bool>,
    prior: Vec<usize>,
    path: Vec<usize>,
    logical: F,
}

impl<F: FnMut(&[usize]) -> bool> Search<'_, '_, F> {
    fn accept(&mut self, tail: &[usize]) -> Option<ProbeResult> {
        if tail.iter().any(|&q| !self.eligible[q]) {
            return None;
        }
        let mut added = self.path.clone();
        added.extend_from_slice(tail);
        added.sort_unstable();
        let mut entire = self.prior.clone();
        entire.extend_from_slice(&added);
        entire.sort_unstable();
        (self.logical)(&entire).then_some(ProbeResult::Found(added))
    }

    fn try_rank(
        &mut self,
        rank: u64,
        width: usize,
        budget: usize,
        canonical: &Canonical,
    ) -> QResult<Option<ProbeResult>> {
        let a = self.sector.action;
        let u = support_unrank(a.n(), rank, width)?;
        if u.len() > budget || a.syndrome(&u) != canonical.0 {
            return Ok(None);
        }
        let back = a.g.neg(canonical.1);
        for &h in &canonical.2 {
            let lifted = a.translated_support(&u, a.g.add(back, h));
            if let Some(found) = self.accept(&lifted) {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    fn node(&mut self, residual: &[usize], budget: usize) -> QResult<ProbeResult> {
        let sector = self.sector;
        let a = sector.action;
        if residual.is_empty() {
            if let Some(found) = self.accept(&[]) {
                return Ok(found);
            }
        }
        if budget == 0 {
            return Ok(ProbeResult::Impossible);
        }

        if budget <= sector.profile.bloom_depth() {
            let width = if budget <= 3 && !sector.exact3.is_empty() {
                3
            } else if !sector.exact4.is_empty() {
                4
            } else {
                0
            };
            let canon = a.canonical(sector.scheme, residual, width != 0)?;
            let k = sector.route(&canon.0);
            if !sector.block(k).contains(k.probes, sector.header.probe_count) {
                return Ok(ProbeResult::Impossible);
            }
            if width == 3 {
                let rows = &sector.exact3;
                let lo = rows.partition_point(|r| r.tag < k.tag);
                for row in rows[lo..].iter().take_while(|r| r.tag == k.tag) {
                    if let Some(found) = self.try_rank(u64::from(row.support_rank), 3, budget, &canon)? {
                        return Ok(found);
                    }
                }
                return Ok(ProbeResult::Impossible);
            }
            if width == 4 {
                let rows = &sector.exact4;
                let lo = rows.partition_point(|r| r.tag < k.tag);
                for row in rows[lo..].iter().take_while(|r| r.tag == k.tag) {
                    if let Some(found) = self.try_rank(row.rank(), 4, budget, &canon)? {
                        return Ok(found);
                    }
                }
                return Ok(ProbeResult::Impossible);
            }
            if sector.profile == Profile::CompactOsg {
                return Ok(ProbeResult::Defer);
            }
        }

        let Some(&pivot) = residual.iter().min_by_key(|&&r| {
            a.rows[r].iter().filter(|&&q| self.eligible[q]).count()
        }) else {
            // Zero residual with `budget <= 6` and complete `exact3`: run bounded exact-3 self-pair join (#61).
            if budget <= 6 && !sector.exact3.is_empty() {
                const MAX_ZERO_JOIN_STEPS: usize = 65_536;
                let mut steps = 0usize;
                let rows = &sector.exact3;
                let mut i = 0usize;
                while i < rows.len() {
                    let tag = rows[i].tag;
                    let mut end = i + 1;
                    while end < rows.len() && rows[end].tag == tag {
                        end += 1;
                    }
                    let run = &rows[i..end];
                    for a_idx in 0..run.len() {
                        let u = support_unrank(a.n(), u64::from(run[a_idx].support_rank), 3)?;
                        if u.len() > budget {
                            continue;
                        }
                        let su = a.syndrome(&u);
                        let u32_u: Vec<u32> = u.iter().map(|&x| x as u32).collect();
                        let canon = a.canonical(sector.scheme, &su, true)?;
                        let stab = &canon.2;
                        for b_idx in a_idx..run.len() {
                            let v = support_unrank(a.n(), u64::from(run[b_idx].support_rank), 3)?;
                            if u.len() + v.len() > budget || a.syndrome(&v) != su {
                                continue;
                            }
                            let u32_v: Vec<u32> = v.iter().map(|&x| x as u32).collect();
                            let cf = visit_zero_pair(
                                &u32_u,
                                &u32_v,
                                a.g.order as u32,
                                |h| stab.contains(&(h as usize)),
                                |x, y| a.g.add(x as usize, y as usize) as u32,
                                |g, q| a.qubits.physical_shift(a.g, q as usize, g as usize) as u32,
                                || {
                                    steps += 1;
                                    if steps > MAX_ZERO_JOIN_STEPS {
                                        std::ops::ControlFlow::Break(None)
                                    } else {
                                        std::ops::ControlFlow::Continue(())
                                    }
                                },
                                |cand| {
                                    let tail: Vec<usize> = cand.iter().map(|&q| q as usize).collect();
                                    if let Some(found) = self.accept(&tail) {
                                        std::ops::ControlFlow::Break(Some(found))
                                    } else {
                                        std::ops::ControlFlow::Continue(())
                                    }
                                },
                            );
                            if let std::ops::ControlFlow::Break(outcome) = cf {
                                return Ok(match outcome {
                                    Some(found) => found,
                                    None => ProbeResult::Defer,
                                });
                            }
                        }
                    }
                    i = end;
                }
                return Ok(ProbeResult::Impossible);
            }
            return Ok(ProbeResult::Defer);
        };
        let mut result = ProbeResult::Impossible;
        for &q in &a.rows[pivot] {
            if !self.eligible[q] {
                continue;
            }
            self.eligible[q] = false;
            self.path.push(q);
            let child = self.node(&xor_sorted(residual, &a.columns[q]), budget - 1);
            self.path.pop();
            self.eligible[q] = true;
            match child? {
                found @ ProbeResult::Found(_) => return Ok(found),
                ProbeResult::Defer => result = ProbeResult::Defer,
                ProbeResult::Impossible => {}
            }
        }
        Ok(result)
    }
}

/// `budget` counts additional qubits. The predicate receives the sorted union
/// of `already_selected` and the proposed completion. It must implement a
/// consistent predicate across invocations. A `Defer` requires further search.
pub fn probe_quotient_mitm(
    sector: &QuotientSector<'_>,
    residual: &[usize],
    budget: usize,
    live: &[bool],
    forbidden: &[bool],
    already_selected: &[bool],
    logical: impl FnMut(&[usize]) -> bool,
) -> QResult<ProbeResult> {
    let a = sector.action;
    let n = a.n();
    if [live.len(), forbidden.len(), already_selected.len()] != [n; 3] {
        return Err("incorrect physical mask length");
    }
    let mut residual = residual.to_vec();
    residual.sort_unstable();
    if residual.last().is_some_and(|&r| r >= a.check_count())
        || residual.windows(2).any(|s| s[0] == s[1])
    {
        return Err("invalid residual");
    }
    if budget > 6 {
        return Ok(ProbeResult::Defer);
    }
    let prior = (0..n).filter(|&q| already_selected[q]).collect();
    let eligible = (0..n).map(|q| live[q] && !forbidden[q] && !already_selected[q]).collect();
    Search { sector, eligible, prior, path: Vec::with_capacity(6), logical }
        .node(&residual, budget)
}

// ============================================================================
// Wave-4 Fusion (#60 Priority #1): Theorem 2.3 + Prefix-Dom (#4) + Pack-k (#2)
// ============================================================================

/// Mandatory soundness guard for `#4 Prefix-Dom / Sub-Prefix-Dom` (`audit_fuse_neon_prefixdom_packk.md`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefixDomGuard {
    pub allow_coset: bool,
    pub s12_exact_wt: bool,
    pub unrestricted_public_domain: bool,
    pub common_physical_q_order: bool,
    pub requires_original_witness_trace: bool,
}

impl PrefixDomGuard {
    #[inline]
    pub fn is_enabled(self) -> bool {
        self.allow_coset
            && !self.s12_exact_wt
            && self.unrestricted_public_domain
            && self.common_physical_q_order
            && !self.requires_original_witness_trace
    }
}

/// Sector-bound certified global exclusion floor (`Theorem 2.3`, `#66` encapsulated).
/// Minted ONLY after a prior global inclusive proof for this exact sector completes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExclusionFloor {
    css_side: u8,
    certified_max_weight: usize,
    matrix_action_digest: [u8; 32],
}

impl ExclusionFloor {
    pub const NONE: Self = Self {
        css_side: u8::MAX,
        certified_max_weight: 0,
        matrix_action_digest: [0u8; 32],
    };

    /// Mint a sector-bound exclusion floor tied to `sector`'s authenticated CSS side and digest.
    pub fn mint_certified(sector: &QuotientSector<'_>, certified_max_weight: usize) -> Self {
        Self {
            css_side: sector.header.css_side,
            certified_max_weight,
            matrix_action_digest: sector.header.matrix_action_digest,
        }
    }

    pub fn css_side(self) -> u8 {
        self.css_side
    }

    pub fn certified_max_weight(self) -> usize {
        self.certified_max_weight
    }

    #[inline]
    pub fn valid_for(self, sector: &QuotientSector<'_>, remaining_h: usize) -> bool {
        self.certified_max_weight > 0
            && remaining_h <= self.certified_max_weight
            && self.css_side == sector.header.css_side
            && self.matrix_action_digest == sector.header.matrix_action_digest
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PrefixDomResult {
    Continue,
    /// Every descendant has a strictly Q-better representative in the same coset
    /// (`prefix_dep_events += 1`, `hom_dep_events += 1`; NEVER export to `w33_dagnogood`!).
    Dominated,
    /// Verified foreign logical witness `z = A XOR q` accepted by public verifier.
    Witness(Vec<usize>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FailureBasis {
    ResidualH,
    LogicalOrPrefix,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PackClose {
    /// Newly added physical completion sites (sorted).
    Witness(Vec<usize>),
    /// Exhaustively proved empty across ALL surviving tuples & lifts.
    Empty(FailureBasis),
    /// Incomplete table, work cap hit, or insufficient disjoint pack; resume DFS.
    Defer,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Visit<W> {
    Found(W),
    Exhausted,
    Incomplete,
}

/// Both slices contain distinct sites sorted by increasing physical `pi` rank.
/// Strict weight reduction OR equal weight with strictly smaller lex_{pi, 1<0}.
#[inline]
pub fn improves_subprefix(a_ranks: &[usize], q_ranks: &[usize]) -> bool {
    q_ranks.len() < a_ranks.len() || (q_ranks.len() == a_ranks.len() && q_ranks < a_ranks)
}

/// Strict `>` L1 syndrome-weight infeasibility screen (Theorem 2.2).
#[inline]
pub fn l1_impossible(sw: usize, max_column_weight: usize, remaining: usize) -> bool {
    sw > max_column_weight.saturating_mul(remaining)
}

impl QuotientSector<'_> {
    /// Complete physical-support visitor for all supports of weight `<= max_weight` matching
    /// `syndrome` (including ALL equal-tag collisions and ALL stabilizer lifts).
    pub fn visit_leq_physical<W>(
        &self,
        syndrome: &[usize],
        max_weight: usize,
        mut inspect: impl FnMut(&[usize]) -> Option<W>,
    ) -> QResult<Visit<W>> {
        let a = self.action;
        if syndrome.last().is_some_and(|&r| r >= a.check_count())
            || syndrome.windows(2).any(|s| s[0] >= s[1])
        {
            return Err("invalid sorted syndrome");
        }
        if max_weight == 0 {
            if syndrome.is_empty() {
                if let Some(w) = inspect(&[]) {
                    return Ok(Visit::Found(w));
                }
            }
            return Ok(Visit::Exhausted);
        }
        if max_weight > self.profile.bloom_depth() {
            return Ok(Visit::Incomplete);
        }
        let width = if max_weight <= 3 && !self.exact3.is_empty() {
            3
        } else if !self.exact4.is_empty() {
            4
        } else {
            0
        };
        let canon = a.canonical(self.scheme, syndrome, width != 0)?;
        let k = self.route(&canon.0);
        if !self.block(k).contains(k.probes, self.header.probe_count) {
            return Ok(Visit::Exhausted);
        }
        if width == 0 {
            return Ok(Visit::Incomplete);
        }
        let back = a.g.neg(canon.1);
        if width == 3 {
            let lo = self.exact3.partition_point(|r| r.tag < k.tag);
            for row in self.exact3[lo..].iter().take_while(|r| r.tag == k.tag) {
                let u = support_unrank(a.n(), u64::from(row.support_rank), 3)?;
                if u.len() > max_weight || a.syndrome(&u) != canon.0 {
                    continue;
                }
                for &h in &canon.2 {
                    let lifted = a.translated_support(&u, a.g.add(back, h));
                    if let Some(w) = inspect(&lifted) {
                        return Ok(Visit::Found(w));
                    }
                }
            }
            return Ok(Visit::Exhausted);
        }
        let lo = self.exact4.partition_point(|r| r.tag < k.tag);
        for row in self.exact4[lo..].iter().take_while(|r| r.tag == k.tag) {
            let u = support_unrank(a.n(), row.rank(), 4)?;
            if u.len() > max_weight || a.syndrome(&u) != canon.0 {
                continue;
            }
            for &h in &canon.2 {
                let lifted = a.translated_support(&u, a.g.add(back, h));
                if let Some(w) = inspect(&lifted) {
                    return Ok(Visit::Found(w));
                }
            }
        }
        Ok(Visit::Exhausted)
    }
}

/// Certified Wave-7 (`W7-A`, `#110`) strict-weight-only `Prefix-Dom` guard.
/// Sound on anchored (`Z-a5-anchor`), stripe-restricted (`Z-a5-stripe0`, with `domain_fixed_zero`
/// mask!), and complete shard-union runs (`--shard i/M`) because strict weight reduction
/// `|q| < |A|` with `A XOR q in row(G)`, `a not in A U q`, and `q cap F = empty` strictly
/// decreases total codeword weight while staying inside the certified domain!
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StrictPrefixDomGuard {
    pub allow_coset: bool,
    pub s12_exact_wt: bool,
    pub stop_after_prepare: bool,
    pub complete_union_verdict: bool,
}

impl StrictPrefixDomGuard {
    #[inline]
    pub fn is_enabled(self) -> bool {
        self.allow_coset
            && !self.s12_exact_wt
            && !self.stop_after_prepare
            && self.complete_union_verdict
    }
}

/// Reusable worker-local scratch for zero-allocation `check_prefix_dom_strict_with_scratch` (`#130`).
#[derive(Default)]
pub struct PrefixDomScratch {
    a_sorted: Vec<usize>,
    syn_a: Vec<usize>,
    z_buf: Vec<usize>,
}

/// Zero-allocation sorted symmetric difference into reusable `out` buffer.
#[inline]
fn xor_sorted_into(a: &[usize], b: &[usize], out: &mut Vec<usize>) {
    out.clear();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

/// Wave-8 (`#130`) zero-allocation strict-weight `Prefix-Dom` / `Sub-Prefix-Dom` probe using
/// caller-owned `PrefixDomScratch` (eliminates 32-thread musl allocator lock contention!).
#[allow(clippy::too_many_arguments)]
pub fn check_prefix_dom_strict_with_scratch(
    sector: &QuotientSector<'_>,
    guard: StrictPrefixDomGuard,
    a_sites: &[usize],
    domain_fixed_anchor: Option<usize>,
    domain_fixed_zero: &[u64],
    max_replacement_w: usize,
    sc: &mut PrefixDomScratch,
    mut is_in_stabilizer_rowspace: impl FnMut(&[usize]) -> bool,
    mut try_public_witness: impl FnMut(&[usize]) -> bool,
) -> QResult<PrefixDomResult> {
    if !guard.is_enabled() || a_sites.is_empty() || max_replacement_w == 0 {
        return Ok(PrefixDomResult::Continue);
    }
    let n = sector.action.n();
    sc.a_sorted.clear();
    for &v in a_sites {
        if domain_fixed_anchor != Some(v) {
            sc.a_sorted.push(v);
        }
    }
    sc.a_sorted.sort_unstable();
    sc.a_sorted.dedup();
    if sc.a_sorted.len() < 2 {
        return Ok(PrefixDomResult::Continue);
    }
    if sc.a_sorted.last().is_some_and(|&q| q >= n) {
        return Err("prefix site out of range");
    }
    let max_q_w = max_replacement_w.min(sc.a_sorted.len() - 1);
    if max_q_w == 0 {
        return Ok(PrefixDomResult::Continue);
    }
    // Compute sorted syndrome into reusable `sc.syn_a` (zero heap allocation!).
    sc.syn_a.clear();
    for &q in &sc.a_sorted {
        sc.syn_a.extend_from_slice(&sector.action.columns[q]);
    }
    sc.syn_a.sort_unstable();
    let mut write = 0usize;
    let mut read = 0usize;
    while read < sc.syn_a.len() {
        if read + 1 < sc.syn_a.len() && sc.syn_a[read] == sc.syn_a[read + 1] {
            read += 2;
        } else {
            sc.syn_a[write] = sc.syn_a[read];
            write += 1;
            read += 1;
        }
    }
    sc.syn_a.truncate(write);

    let a_slice = sc.a_sorted.as_slice();
    let syn_slice = sc.syn_a.as_slice();
    let z_buf = &mut sc.z_buf;
    match sector.visit_leq_physical(syn_slice, max_q_w, |q| {
        if q.len() >= a_slice.len() {
            return None;
        }
        if let Some(anchor) = domain_fixed_anchor {
            if q.contains(&anchor) {
                return None;
            }
        }
        for &v in q {
            if ((domain_fixed_zero.get(v >> 6).copied().unwrap_or(0) >> (v & 63)) & 1) != 0 {
                return None;
            }
        }
        xor_sorted_into(a_slice, q, z_buf);
        if z_buf.is_empty() {
            return None;
        }
        if is_in_stabilizer_rowspace(z_buf) {
            return Some(PrefixDomResult::Dominated);
        }
        if try_public_witness(z_buf) {
            return Some(PrefixDomResult::Witness(z_buf.clone()));
        }
        None
    })? {
        Visit::Found(res) => Ok(res),
        Visit::Exhausted | Visit::Incomplete => Ok(PrefixDomResult::Continue),
    }
}

/// Wave-7 (`W7-A`, `#110`) certified strict-weight-only `Prefix-Dom` / `Sub-Prefix-Dom` probe.
/// Checks whether `a_sites` (a verified subset `A` of current `selected`, excluding any fixed
/// anchor) admits a strictly lighter support `q` (`|q| < |A|`, `|q| <= max_replacement_w`)
/// disjoint from `domain_fixed_zero` and `domain_fixed_anchor` such that `H(A XOR q) == 0` and
/// `A XOR q in row(G)`. Equal-weight ties (`|q| == |A|`) are NEVER pruned here!
/// Callers MUST increment `hom_dep_events` and `prefix_dep_events` on `Dominated`!
#[allow(clippy::too_many_arguments)]
pub fn check_prefix_dom_strict(
    sector: &QuotientSector<'_>,
    guard: StrictPrefixDomGuard,
    a_sites: &[usize],
    domain_fixed_anchor: Option<usize>,
    domain_fixed_zero: &[u64],
    max_replacement_w: usize,
    is_in_stabilizer_rowspace: impl FnMut(&[usize]) -> bool,
    try_public_witness: impl FnMut(&[usize]) -> bool,
) -> QResult<PrefixDomResult> {
    let mut sc = PrefixDomScratch::default();
    check_prefix_dom_strict_with_scratch(
        sector,
        guard,
        a_sites,
        domain_fixed_anchor,
        domain_fixed_zero,
        max_replacement_w,
        &mut sc,
        is_in_stabilizer_rowspace,
        try_public_witness,
    )
}

/// `#4 Prefix-Dom / Sub-Prefix-Dom` using the existing `QuotientSector` table at ply 5..25.
/// Positive-only lookup: incomplete tables or misses always return `Continue`.
#[allow(clippy::too_many_arguments)]
pub fn check_prefix_dom(
    sector: &QuotientSector<'_>,
    guard: PrefixDomGuard,
    a_sites: &[usize],
    site_rank: &[usize],
    max_replacement_w: usize,
    mut is_in_stabilizer_rowspace: impl FnMut(&[usize]) -> bool,
    mut try_public_witness: impl FnMut(&[usize]) -> bool,
) -> QResult<PrefixDomResult> {
    if !guard.is_enabled() || a_sites.is_empty() {
        return Ok(PrefixDomResult::Continue);
    }
    let n = sector.action.n();
    if site_rank.len() != n {
        return Err("invalid site_rank length");
    }
    let mut a_sorted = a_sites.to_vec();
    a_sorted.sort_unstable();
    a_sorted.dedup();
    if a_sorted.last().is_some_and(|&q| q >= n) {
        return Err("prefix site out of range");
    }
    let mut a_ranks: Vec<usize> = a_sorted.iter().map(|&q| site_rank[q]).collect();
    a_ranks.sort_unstable();
    let max_q_w = max_replacement_w.min(a_sorted.len());
    let syn_a = sector.action.syndrome(&a_sorted);

    let mut q_ranks = Vec::with_capacity(max_q_w);
    match sector.visit_leq_physical(&syn_a, max_q_w, |q| {
        if q == a_sorted.as_slice() {
            return None;
        }
        let z = xor_sorted(&a_sorted, q);
        if z.is_empty() {
            return None;
        }
        if is_in_stabilizer_rowspace(&z) {
            q_ranks.clear();
            q_ranks.extend(q.iter().map(|&v| site_rank[v]));
            q_ranks.sort_unstable();
            if improves_subprefix(&a_ranks, &q_ranks) {
                return Some(PrefixDomResult::Dominated);
            }
        } else if try_public_witness(&z) {
            return Some(PrefixDomResult::Witness(z));
        }
        None
    })? {
        Visit::Found(res) => Ok(res),
        Visit::Exhausted | Visit::Incomplete => Ok(PrefixDomResult::Continue),
    }
}

/// `#2 Pack-k + L1-Filter` + `Theorem 2.3` Ladder-Exclusion Zero-Residual closure.
/// Closes qualifying `B <= 8` on ICC `Exact4` and `B <= 7` on OSG `Exact3` using zero extra RAM.
/// Returns `PackClose::Empty` ONLY when EVERY surviving tuple is exhaustively settled.
#[allow(clippy::too_many_arguments)]
pub fn close_pack_k_mitm(
    sector: &QuotientSector<'_>,
    residual: &[usize],
    budget: usize,
    pack: &[&[usize]],
    live: &[bool],
    forbidden: &[bool],
    already_selected: &[bool],
    floor: ExclusionFloor,
    max_post_l1_probes: usize,
    mut is_in_stabilizer_rowspace: impl FnMut(&[usize]) -> bool,
    mut accept_public_witness: impl FnMut(&[usize]) -> bool,
) -> QResult<PackClose> {
    let a = sector.action;
    let n = a.n();
    if [live.len(), forbidden.len(), already_selected.len()] != [n; 3] {
        return Err("incorrect physical mask length");
    }
    let mut res = residual.to_vec();
    res.sort_unstable();
    if res.last().is_some_and(|&r| r >= a.check_count())
        || res.windows(2).any(|s| s[0] == s[1])
    {
        return Err("invalid residual");
    }
    let max_exact_w = if !sector.exact4.is_empty() {
        4
    } else if !sector.exact3.is_empty() {
        3
    } else {
        0
    };
    if max_exact_w == 0 || budget <= max_exact_w {
        return Ok(PackClose::Defer);
    }
    let k = budget - max_exact_w;
    let h = max_exact_w;
    if k > 4 || pack.len() < k {
        return Ok(PackClose::Defer);
    }
    let eligible: Vec<bool> = (0..n)
        .map(|q| live[q] && !forbidden[q] && !already_selected[q])
        .collect();
    let prior: Vec<usize> = (0..n).filter(|&q| already_selected[q]).collect();

    // Validate `k` pairwise-disjoint live odd supports AND certify each pack entry equals
    // the exact eligible site set of a distinct odd residual check `r in res` (#66 CRITICAL!).
    let mut odd_live_sets: Vec<(usize, Vec<usize>)> = Vec::with_capacity(res.len());
    for &r in &res {
        let mut live_r: Vec<usize> = a.rows[r]
            .iter()
            .copied()
            .filter(|&q| eligible[q])
            .collect();
        live_r.sort_unstable();
        live_r.dedup();
        if live_r.is_empty() {
            return Ok(PackClose::Empty(FailureBasis::ResidualH));
        }
        odd_live_sets.push((r, live_r));
    }
    let mut matched_odd = vec![false; odd_live_sets.len()];
    let mut used_in_pack = vec![false; n];
    for &check_live in &pack[..k] {
        let mut sorted_cl = check_live.to_vec();
        sorted_cl.sort_unstable();
        if sorted_cl.windows(2).any(|w| w[0] == w[1]) {
            return Ok(PackClose::Defer);
        }
        if sorted_cl.is_empty() {
            return Ok(PackClose::Defer);
        }
        for &q in &sorted_cl {
            if q >= n || !eligible[q] || used_in_pack[q] {
                return Ok(PackClose::Defer);
            }
            used_in_pack[q] = true;
        }
        let Some(pos) = odd_live_sets
            .iter()
            .enumerate()
            .position(|(idx, (_, live_r))| !matched_odd[idx] && live_r.as_slice() == sorted_cl.as_slice())
        else {
            return Ok(PackClose::Defer);
        };
        matched_odd[pos] = true;
    }

    // Exact maximum column weight over live eligible sites (Theorem 2.2 safe bound).
    let max_col_wt = (0..n)
        .filter(|&q| eligible[q])
        .map(|q| a.columns[q].len())
        .max()
        .unwrap_or(0);

    let mut probes_done = 0usize;
    let mut unresolved = false;
    let mut used_logical_or_prefix = false;
    let mut tuple = [0usize; 4];

    #[allow(clippy::too_many_arguments)]
    fn recurse<FS, FW>(
        sector: &QuotientSector<'_>,
        pack: &[&[usize]],
        k: usize,
        depth: usize,
        cur_syn: &[usize],
        budget: usize,
        h: usize,
        max_col_wt: usize,
        eligible: &[bool],
        prior: &[usize],
        floor: ExclusionFloor,
        max_post_l1_probes: usize,
        tuple: &mut [usize; 4],
        probes_done: &mut usize,
        unresolved: &mut bool,
        used_logical_or_prefix: &mut bool,
        is_in_stab: &mut FS,
        accept_wit: &mut FW,
    ) -> QResult<Option<Vec<usize>>>
    where
        FS: FnMut(&[usize]) -> bool,
        FW: FnMut(&[usize]) -> bool,
    {
        let a = sector.action;
        if depth < k {
            for &q in pack[depth] {
                tuple[depth] = q;
                let next_syn = xor_sorted(cur_syn, &a.columns[q]);
                if l1_impossible(next_syn.len(), max_col_wt, budget - (depth + 1)) {
                    continue;
                }
                if let Some(w) = recurse(
                    sector,
                    pack,
                    k,
                    depth + 1,
                    &next_syn,
                    budget,
                    h,
                    max_col_wt,
                    eligible,
                    prior,
                    floor,
                    max_post_l1_probes,
                    tuple,
                    probes_done,
                    unresolved,
                    used_logical_or_prefix,
                    is_in_stab,
                    accept_wit,
                )? {
                    return Ok(Some(w));
                }
            }
            return Ok(None);
        }

        // Leaf depth == k: check probe cap BEFORE querying (cap hit -> Defer, never false Empty).
        if *probes_done >= max_post_l1_probes {
            *unresolved = true;
            return Ok(None);
        }
        *probes_done += 1;

        let chosen = &tuple[..k];
        if cur_syn.is_empty() {
            let mut full = prior.to_vec();
            full.extend_from_slice(chosen);
            full.sort_unstable();
            if accept_wit(&full) {
                let mut added = chosen.to_vec();
                added.sort_unstable();
                return Ok(Some(added));
            }
            *used_logical_or_prefix = true;
            // Theorem 2.3: ONLY close if `full in R` AND `floor` certifies global exclusion >= h!
            if floor.valid_for(sector, h) && is_in_stab(&full) {
                return Ok(None);
            }
        }

        let visit = sector.visit_leq_physical(cur_syn, h, |cand| {
            if cand.iter().any(|&q| !eligible[q] || chosen.contains(&q)) {
                *used_logical_or_prefix = true;
                return None;
            }
            let mut added = chosen.to_vec();
            added.extend_from_slice(cand);
            added.sort_unstable();
            let mut full = prior.to_vec();
            full.extend_from_slice(&added);
            full.sort_unstable();
            *used_logical_or_prefix = true;
            accept_wit(&full).then_some(added)
        })?;
        match visit {
            Visit::Found(added) => Ok(Some(added)),
            Visit::Exhausted => Ok(None),
            Visit::Incomplete => {
                *unresolved = true;
                Ok(None)
            }
        }
    }

    if let Some(added) = recurse(
        sector,
        pack,
        k,
        0,
        &res,
        budget,
        h,
        max_col_wt,
        &eligible,
        &prior,
        floor,
        max_post_l1_probes,
        &mut tuple,
        &mut probes_done,
        &mut unresolved,
        &mut used_logical_or_prefix,
        &mut is_in_stabilizer_rowspace,
        &mut accept_public_witness,
    )? {
        return Ok(PackClose::Witness(added));
    }
    if unresolved {
        Ok(PackClose::Defer)
    } else if used_logical_or_prefix {
        Ok(PackClose::Empty(FailureBasis::LogicalOrPrefix))
    } else {
        Ok(PackClose::Empty(FailureBasis::ResidualH))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn set(mask: usize, n: usize) -> Vec<usize> {
        (0..n).filter(|&i| mask & (1 << i) != 0).collect()
    }

    fn mask(s: &[usize]) -> usize {
        s.iter().fold(0, |v, &i| v | (1 << i))
    }

    fn axes(n: usize, l: usize, m: usize) -> [Vec<usize>; 2] {
        let block = l * m;
        assert_eq!(n % block, 0);
        std::array::from_fn(|axis| (0..n).map(|i| {
            let base = i / block * block;
            let x = (i % block) / m;
            let y = i % m;
            if axis == 0 {
                base + ((x + 1) % l) * m + y
            } else {
                base + x * m + (y + 1) % m
            }
        }).collect())
    }

    fn mixed(l: usize, m: usize) -> VerifiedQuotientAction {
        let n = l * m;
        let mut rows = vec![(0..n as u32).collect::<Vec<_>>()];
        // Short orbits occur before the regular orbit used by the phase sums.
        for axis in 0..2 {
            let d = if axis == 0 { l } else { m };
            for j in 0..d {
                let row: Vec<_> = (0..n).filter(|&i| {
                    (if axis == 0 { i / m } else { i % m }) == j
                }).map(|i| i as u32).collect();
                if row.len() > 1 && !rows.contains(&row) {
                    rows.push(row);
                }
            }
        }
        if l % 2 == 0 && m == 1 && l > 2 {
            rows.push((0..l as u32).step_by(2).collect());
            rows.push((1..l as u32).step_by(2).collect());
        }
        if (l, m) == (2, 2) {
            rows.extend([vec![0, 3], vec![1, 2]]);
        }
        rows.extend((0..n as u32).rev().map(|q| vec![q]));
        let p = axes(n, l, m);
        detect_from_generators(n, &rows, &p).unwrap()
    }

    fn shift_checks(a: &VerifiedQuotientAction, s: &[usize], t: usize) -> Vec<usize> {
        let mut out: Vec<_> = s.iter().map(|&r| a.checks.physical_shift(a.g, r, t)).collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn lex_phase_and_all_stabilizers() {
        for (l, m) in [(4, 1), (2, 2), (3, 2)] {
            let a = mixed(l, m);
            let mut lex_to_phase = HashMap::new();
            let mut phase_to_lex = HashMap::new();
            let mut fallback = false;
            let mut framed = false;
            for bits in 0..1usize << a.check_count() {
                let s = set(bits, a.check_count());
                let exhaustive = (0..a.group_order())
                    .map(|t| a.checks.slots(&shift_checks(&a, &s, t)).unwrap()).min().unwrap();
                let lex = a.canonicalize_lex(&s).unwrap();
                let phase = a.canonicalize_phase(&s).unwrap();
                assert_eq!(a.checks.slots(&lex.0).unwrap(), exhaustive);
                for c in [&lex, &phase] {
                    assert_eq!(shift_checks(&a, &s, c.1), c.0);
                    let mut got = c.2.clone();
                    got.sort_unstable();
                    let expected: Vec<_> = (0..a.group_order())
                        .filter(|&h| shift_checks(&a, &c.0, h) == c.0).collect();
                    assert_eq!(got, expected);
                }
                assert_eq!(lex_to_phase.entry(lex.0.clone()).or_insert_with(|| phase.0.clone()), &phase.0);
                assert_eq!(phase_to_lex.entry(phase.0.clone()).or_insert_with(|| lex.0.clone()), &lex.0);
                let mut sums = [0; 2];
                for &r in &s {
                    a.toggle_phase(&mut sums, r, false).unwrap();
                }
                if let Some(t) = a.phase_transporter(sums).unwrap() {
                    framed = true;
                    assert_eq!(t, phase.1);
                    assert_eq!(phase.2, vec![0]);
                } else {
                    fallback |= !s.is_empty();
                    assert_eq!(phase, lex);
                }
                for &r in s.iter().rev() {
                    a.toggle_phase(&mut sums, r, true).unwrap();
                }
                assert_eq!(sums, [0, 0]);
            }
            assert!(fallback && framed);
        }
    }

    #[test]
    fn detector_products_dependent_axes_and_bad_certificates() {
        let a = detect_from_generators(3, &[vec![0]], &[vec![1, 2, 0], vec![1, 0, 2]]).unwrap();
        assert_eq!(a.group_order(), 2);
        let p = axes(6, 6, 1);
        let square = compose(&p[0], &p[0]);
        let a = detect_from_generators(6, &[], &[square, p[0].clone()]).unwrap();
        assert_eq!(a.group_order(), 6);

        let three = [vec![1, 2, 0], vec![0, 1, 2]];
        let rows = [vec![0], vec![1], vec![2]];
        assert!(VerifiedQuotientAction::verify(
            3, &rows, [3, 1], three.clone(), [vec![0, 1, 2], vec![0, 1, 2]]
        ).is_err());
        assert!(VerifiedQuotientAction::verify(
            3, &[], [3, 3], [three[0].clone(), three[0].clone()], [vec![], vec![]]
        ).is_err());
        assert!(detect_from_generators(3, &rows, &[vec![1, 1, 0]]).is_err());

        // The two supplied generators of S3 do not commute. The largest
        // rank-at-most-two abelian subgroup on the identity matrix has order 3.
        assert_eq!(detect_from_generators(
            3, &rows, &[vec![1, 2, 0], vec![1, 0, 2]]
        ).unwrap().group_order(), 3);
        let repeated = [vec![0], vec![1], vec![0], vec![1], vec![], vec![]];
        assert_eq!(detect_from_generators(2, &repeated, &[vec![1, 0]]).unwrap().group_order(), 2);
    }

    #[test]
    fn burnside_and_direct_enumeration() {
        let short = detect_from_generators(7, &[], &[vec![1, 2, 3, 0, 5, 4, 6]]).unwrap();
        let fixed = detect_from_generators(4, &[], &[]).unwrap();
        for a in [mixed(4, 1), mixed(2, 2), short, fixed] {
            for w in 0..=4 {
                let mut orbits = HashSet::new();
                for bits in 0..1usize << a.n() {
                    let e = set(bits, a.n());
                    if e.len() <= w {
                        let least = (0..a.group_order())
                            .map(|t| a.qubits.slots(&a.translated_support(&e, t)).unwrap())
                            .min().unwrap();
                        orbits.insert(least);
                    }
                }
                assert_eq!(burnside_support_orbit_cap(&a, w).unwrap(), orbits.len() as u64);
                let mut direct = HashSet::from([Vec::<usize>::new()]);
                if w > 0 {
                    for b in &a.qubits.orbits {
                        enumerate_pinned(&a, w, &mut vec![b.first], b.first + 1, &mut |e| {
                            assert!(direct.insert(e.to_vec()));
                            Ok(())
                        }).unwrap();
                    }
                }
                assert_eq!(direct, orbits);
            }
        }
    }

    #[test]
    fn tournament_capacities_and_bytes() {
        let cases = [
            (2880, 24, 60, 2_764_811, 1_989_278_415, 5_529_792, 29_861_294_860),
            (2880, 12, 60, 5_529_621, 3_978_556_829, 11_059_392, 59_722_589_572),
            (2304, 24, 48, 1_769_483, 1_018_334_991, 3_539_136, 15_289_180_876),
            (994, 71, 1, 2_305_430, 571_749_886, 4_611_008, 8_594_691_864),
            (1270, 127, 1, 2_688_176, 852_154_661, 5_376_512, 12_803_825_468),
        ];
        for (n, l, m, c3, c4, osg, icc) in cases {
            let a = detect_from_generators(n, &[], &axes(n, l, m)).unwrap();
            assert_eq!(a.group_order(), l * m);
            assert_eq!(burnside_support_orbit_cap(&a, 3).unwrap(), c3);
            assert_eq!(burnside_support_orbit_cap(&a, 4).unwrap(), c4);
            assert_eq!(osg_filter_bytes(c3).unwrap(), osg);
            assert_eq!(icc_full_bytes(c3, c4).unwrap(), icc);
        }
    }

    #[test]
    fn combinadic_boundaries() {
        for n in 0..=9 {
            for bits in 0..1usize << n {
                let s = set(bits, n);
                if s.len() <= 4 {
                    let rank = support_rank(n, &s).unwrap();
                    assert_eq!(support_unrank(n, rank, s.len()).unwrap(), s);
                }
            }
        }
        assert_eq!(support_count(2880, 3).unwrap(), 3_981_314_401);
        for w in 0..=4 {
            let end = support_count(2880, w).unwrap() as u64 - 1;
            let max: Vec<_> = (2880 - w..2880).collect();
            assert_eq!(support_rank(2880, &max).unwrap(), end);
            assert_eq!(support_unrank(2880, end, w).unwrap(), max);
            assert!(support_unrank(2880, end + 1, w).is_err());
        }
        assert!(support_rank(3, &[2, 1]).is_err());
        assert!(support_rank(3, &[1, 1]).is_err());
        assert!(support_rank(3, &[3]).is_err());
        assert!(osg_filter_bytes(u64::MAX).is_err());
    }

    #[test]
    fn concurrent_bloom_word() {
        let block = BloomBlock::default();
        std::thread::scope(|scope| {
            for thread in 0..8u64 {
                let b = &block;
                scope.spawn(move || {
                    for i in 0..8 {
                        b.insert(thread * 8 + i, 1);
                    }
                });
            }
        });
        assert_eq!(block.words[0].load(AtomicOrdering::Relaxed), u64::MAX);
        for i in 0..64 {
            assert!(block.contains(i, 1));
        }
    }

    fn build<'a>(a: &'a VerifiedQuotientAction, p: Profile, k: KeyScheme) -> QuotientSector<'a> {
        let mut b = QuotientMitmBuilder::new(a, 0, p, k, 0xd3a5_9bc7);
        b.single_tag = true;
        b.build().unwrap()
    }

    fn reload<'a>(s: &QuotientSector<'a>) -> QuotientSector<'a> {
        let bytes = s.to_bytes().unwrap();
        let out = QuotientSector::from_bytes(
            s.action, s.header.css_side, &s.header.artifact_digest, &bytes
        ).unwrap();
        assert_eq!(out.to_bytes().unwrap(), bytes);
        out
    }

    #[test]
    fn closure_oracle_after_reload() {
        let n = 4;
        let rows = [vec![0, 1], vec![1, 2], vec![2, 3], vec![0, 3]];
        let a = detect_from_generators(n, &rows, &axes(n, 4, 1)).unwrap();
        let syndromes: Vec<_> = (0..16).map(|s| mask(&a.syndrome(&set(s, n)))).collect();
        for scheme in [KeyScheme::LexAnchor, KeyScheme::FieldPhase] {
            for profile in [Profile::CompactOsg, Profile::IccExact3, Profile::IccHighRam] {
                let s = reload(&build(&a, profile, scheme));
                for forbid in 0usize..16 {
                    let selected = (forbid.rotate_left(1u32) & 15usize) & !forbid & 2;
                    let dead = (forbid >> 1) & 4;
                    let forbidden: Vec<_> = (0..n).map(|i| forbid & (1 << i) != 0).collect();
                    let live: Vec<_> = (0..n).map(|i| dead & (1 << i) == 0).collect();
                    let already: Vec<_> = (0..n).map(|i| selected & (1 << i) != 0).collect();
                    for residual in 0..16usize {
                        for budget in 0..=6 {
                            for parity in 0..2 {
                                let logical = |v: usize| (v & 0b1011).count_ones() % 2 == parity;
                                let valid = |e: usize| {
                                    syndromes[e] == residual && e.count_ones() as usize <= budget
                                        && e & (selected | dead | forbid) == 0 && logical(e | selected)
                                };
                                let feasible = (0..16).any(valid);
                                let got = probe_quotient_mitm(
                                    &s, &set(residual, n), budget, &live, &forbidden, &already,
                                    |physical| logical(mask(physical))
                                ).unwrap();
                                match got {
                                    ProbeResult::Impossible => assert!(!feasible),
                                    ProbeResult::Found(e) => assert!(valid(mask(&e))),
                                    ProbeResult::Defer => {
                                        assert!(budget > 0);
                                        assert!(profile == Profile::CompactOsg
                                            || budget > if profile == Profile::IccHighRam { 4 } else { 3 });
                                    }
                                }
                            }
                        }
                    }
                }
                // Select each physical witness individually, including
                // different supports in the same syndrome and routing bucket.
                if profile != Profile::CompactOsg {
                    let width = if profile == Profile::IccHighRam { 4 } else { 3 };
                    for e in 0..16usize {
                        let support = set(e, n);
                        if support.len() <= width {
                            let got = probe_quotient_mitm(
                                &s, &a.syndrome(&support), width, &[true; 4], &[false; 4],
                                &[false; 4], |x| mask(x) == e
                            ).unwrap();
                            assert_eq!(got, ProbeResult::Found(support));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn depths_four_five_six_and_bloom_misses() {
        let rows: Vec<_> = (0..6).map(|i| vec![i]).collect();
        let a = detect_from_generators(6, &rows, &axes(6, 6, 1)).unwrap();
        for p in [Profile::IccExact3, Profile::IccHighRam] {
            let s = reload(&build(&a, p, KeyScheme::FieldPhase));
            for residual in 0..64 {
                let want = set(residual, 6);
                for b in 0..=6 {
                    let got = probe_quotient_mitm(
                        &s, &want, b, &[true; 6], &[false; 6], &[false; 6], |_| true
                    ).unwrap();
                    let expected = if want.len() <= b {
                        ProbeResult::Found(want.clone())
                    } else {
                        ProbeResult::Impossible
                    };
                    assert_eq!(got, expected);
                }
            }
        }
        let s = reload(&build(&a, Profile::CompactOsg, KeyScheme::FieldPhase));
        let mut misses = 0;
        for bits in 1..64 {
            let r = set(bits, 6);
            let got = probe_quotient_mitm(
                &s, &r, 3, &[true; 6], &[false; 6], &[false; 6], |_| true
            ).unwrap();
            if r.len() <= 3 {
                assert_eq!(got, ProbeResult::Defer);
            } else if got == ProbeResult::Impossible {
                misses += 1;
            }
        }
        assert!(misses > 0);
    }

    #[test]
    fn later_row_and_later_stabilizer_lift() {
        let a = detect_from_generators(
            6, &[vec![0, 1, 2, 3, 4, 5]], &[vec![1, 2, 0, 4, 5, 3]]
        ).unwrap();
        for k in [KeyScheme::LexAnchor, KeyScheme::FieldPhase] {
            let s = reload(&build(&a, Profile::IccHighRam, k));
            assert_eq!(probe_quotient_mitm(
                &s, &[0], 1, &[true; 6], &[true, true, true, true, true, false],
                &[false; 6], |x| x == [5]
            ).unwrap(), ProbeResult::Found(vec![5]));
            assert_eq!(probe_quotient_mitm(
                &s, &[], 6, &[true; 6], &[false; 6], &[false; 6], |x| x.len() == 6
            ).unwrap(), ProbeResult::Found(vec![0, 1, 2, 3, 4, 5]));
            assert_eq!(probe_quotient_mitm(
                &s, &[], 2, &[true; 6], &[false; 6], &[false; 6], |x| x == [3, 5]
            ).unwrap(), ProbeResult::Found(vec![3, 5]));
        }
    }

    #[test]
    fn dense_residual_and_production_routing() {
        let rows = vec![vec![0]; 1025];
        let a = detect_from_generators(1, &rows, &[]).unwrap();
        let s = QuotientMitmBuilder::new(
            &a, 1, Profile::IccHighRam, KeyScheme::FieldPhase, 7
        ).build().unwrap();
        let s = reload(&s);
        let residual: Vec<_> = (0..1025).rev().collect();
        assert_eq!(probe_quotient_mitm(
            &s, &residual, 1, &[true], &[false], &[false], |_| true
        ).unwrap(), ProbeResult::Found(vec![0]));
        assert!(probe_quotient_mitm(
            &s, &[0, 0], 1, &[true], &[false], &[false], |_| true
        ).is_err());
    }

    #[test]
    fn sha_known_answers_and_chunk_boundaries() {
        for (input, expected) in [
            (&b""[..], "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (&b"abc"[..], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (&b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[..],
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
        ] {
            for size in [1, 3, 8, 55, 64] {
                let mut h = Sha256::new();
                for part in input.chunks(size) {
                    h.update(part);
                }
                let got: String = h.finish().iter().map(|x| format!("{x:02x}")).collect();
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn serialization_rejects_corruption_reordering_and_incompatible_prep() {
        let rows = [vec![0, 1], vec![1, 2], vec![0, 2]];
        let p = axes(3, 3, 1);
        let a = detect_from_generators(3, &rows, &p).unwrap();
        let s = build(&a, Profile::IccHighRam, KeyScheme::FieldPhase);
        let bytes = s.to_bytes().unwrap();
        let pin = s.header().artifact_digest;
        let load = |b: &[u8]| QuotientSector::from_bytes(&a, 0, &pin, b).is_ok();
        assert!(load(&bytes));
        for i in [0, 8, 10, 11, 12, 16, 20, 24, 32, 40, 48, 56, 60, 64, 96, 128, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[i] ^= 1;
            assert!(!load(&bad));
        }
        for i in 0..bytes.len() {
            assert!(!load(&bytes[..i]));
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(!load(&extra));
        assert!(QuotientSector::from_bytes(&a, 1, &pin, &bytes).is_err());
        let mut reordered = rows.clone();
        reordered.swap(0, 1);
        let other = detect_from_generators(3, &reordered, &p).unwrap();
        assert!(QuotientSector::from_bytes(&other, 0, &pin, &bytes).is_err());
        let reverse = [vec![2, 0, 1]];
        let other = detect_from_generators(3, &rows, &reverse).unwrap();
        assert!(QuotientSector::from_bytes(&other, 0, &pin, &bytes).is_err());

        let mut forged = bytes.clone();
        forged[128..192].fill(0);
        forged[96..128].fill(0);
        let mut h = Sha256::new();
        h.update(&forged);
        forged[96..128].copy_from_slice(&h.finish());
        assert!(!load(&forged));

        // Exercise structural validation independently of digest rejection.
        let mut malformed = bytes;
        malformed[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        malformed[96..128].fill(0);
        let mut h = Sha256::new();
        h.update(&malformed);
        let pin = h.finish();
        malformed[96..128].copy_from_slice(&pin);
        assert!(QuotientSector::from_bytes(&a, 0, &pin, &malformed).is_err());
    }

    #[test]
    fn addendum_a_pow2_sizing_and_720_reject() {
        // bb_2880_w6 @ 1440 (Z_48 x Z_30): fits both OSG (16 MiB) and ICC (26.25 GiB).
        let a1440 = detect_from_generators(2880, &[], &axes(2880, 48, 30)).unwrap();
        let c3_1440 = burnside_support_orbit_cap(&a1440, 3).unwrap();
        let c4_1440 = burnside_support_orbit_cap(&a1440, 4).unwrap();
        let (osg_b, osg_bytes) = plan_osg_section_pow2(c3_1440).unwrap();
        assert_eq!(osg_b, 131_072);
        assert_eq!(osg_bytes, 128 + 64 * 131_072);
        let (icc_b, icc_bytes) = plan_icc_section_pow2(c3_1440, c4_1440).unwrap();
        assert_eq!(icc_b, 67_108_864);
        assert!(icc_bytes <= 28 * 1024 * 1024 * 1024);

        // bb_2880_w6 @ 720 (Z_24 x Z_30): OSG fits, ICC MUST reject before enumeration!
        let a720 = detect_from_generators(2880, &[], &axes(2880, 24, 30)).unwrap();
        let c3_720 = burnside_support_orbit_cap(&a720, 3).unwrap();
        let c4_720 = burnside_support_orbit_cap(&a720, 4).unwrap();
        let (osg_b720, _) = plan_osg_section_pow2(c3_720).unwrap();
        assert_eq!(osg_b720, 131_072);
        assert!(plan_icc_section_pow2(c3_720, c4_720).is_err());

        // bb_2304_w6 @ 1152: 65,536 OSG blocks & 67,108,864 ICC blocks.
        let a2304 = detect_from_generators(2304, &[], &axes(2304, 24, 48)).unwrap();
        let c3_2304 = burnside_support_orbit_cap(&a2304, 3).unwrap();
        let c4_2304 = burnside_support_orbit_cap(&a2304, 4).unwrap();
        assert_eq!(plan_osg_section_pow2(c3_2304).unwrap().0, 65_536);
        assert_eq!(plan_icc_section_pow2(c3_2304, c4_2304).unwrap().0, 67_108_864);
    }

    #[test]
    fn persisted_route_vector() {
        let ids = [1u32, 4, 9];
        assert_eq!(addendum_a_lane(0, 0, &ids) >> 32, 0x6b9c_09af);
        assert_eq!(addendum_a_lane(0, 1, &ids) & 127, 61);
        assert_eq!(addendum_a_lane(0, 2, &ids) & 511, 385);
        assert_eq!((addendum_a_lane(0, 3, &ids) | 1) & 511, 461);
        // Verify production `route()` matches Addendum-A persisted vector bit-for-bit (#61 Blocker #3)!
        let r = route(0, &[1, 4, 9], false);
        assert_eq!(r.tag, 0x6b9c_09af);
        assert_eq!(r.block & 127, 61);
        assert_eq!(r.probes & 511, 385);
        assert_eq!((r.probes >> 32) & 511, 461);
    }

    #[test]
    fn zero_join_same_row_needs_relative_and_common_translation() {
        // C4 rotates four qubits. One fixed check contains all four.
        // Both legs decode to {0}. Only physical support {1,2} is legal.
        let mut found = false;
        let result = visit_zero_pair::<()>(
            &[0],
            &[0],
            4,
            |_| true,
            |a, b| (a + b) % 4,
            |a, q| (a + q) % 4,
            || std::ops::ControlFlow::Continue(()),
            |r| {
                if r == [1, 2] {
                    found = true;
                }
                std::ops::ControlFlow::Continue(())
            },
        );
        assert_eq!(result, std::ops::ControlFlow::Continue(()));
        assert!(found);
    }

    #[test]
    fn prefix_dom_guards_exact_wt_and_anchor_counterexamples() {
        // Exact-weight counterexample: H=(110), R=<110>, L=(001). Prefix A={0,1} reduces to q={}
        // (z={0,1} in R) -> Dominated ONLY when s12_exact_wt == false!
        let a = detect_from_generators(3, &[vec![0, 1]], &[]).unwrap();
        let s = build(&a, Profile::IccHighRam, KeyScheme::LexAnchor);
        let ranks = [0, 1, 2];
        let in_r = |z: &[usize]| z == [0, 1];
        let ok_guard = PrefixDomGuard {
            allow_coset: true,
            s12_exact_wt: false,
            unrestricted_public_domain: true,
            common_physical_q_order: true,
            requires_original_witness_trace: false,
        };
        assert_eq!(
            check_prefix_dom(&s, ok_guard, &[0, 1], &ranks, 3, in_r, |_| false).unwrap(),
            PrefixDomResult::Dominated
        );
        // Under s12_exact_wt == true: MUST return Continue (never drop unique wt-3 logical 111!).
        let exact_guard = PrefixDomGuard { s12_exact_wt: true, ..ok_guard };
        assert_eq!(
            check_prefix_dom(&s, exact_guard, &[0, 1], &ranks, 3, in_r, |_| false).unwrap(),
            PrefixDomResult::Continue
        );
        // Under anchored/restricted public domain (H=(111), R=<110>, A={1} -> q={0}): MUST return Continue!
        let a2 = detect_from_generators(3, &[vec![0, 1, 2]], &[]).unwrap();
        let s2 = build(&a2, Profile::IccHighRam, KeyScheme::LexAnchor);
        let anchored_guard = PrefixDomGuard { unrestricted_public_domain: false, ..ok_guard };
        assert_eq!(
            check_prefix_dom(&s2, anchored_guard, &[1], &ranks, 3, in_r, |_| false).unwrap(),
            PrefixDomResult::Continue
        );
        assert_eq!(
            check_prefix_dom(&s2, ok_guard, &[1], &ranks, 3, in_r, |_| false).unwrap(),
            PrefixDomResult::Dominated
        );
    }

    #[test]
    fn pack_k_b8_triple_intersection_and_cap_defer() {
        // Concrete B=8 failure fixture from audit_fuse_neon_prefixdom_packk.md §2:
        // 12 sites, packed rows {0,1,2,3}, {4,5}, {6,7}, {8,9}, plus adjacent pairs (i, i+1).
        // Unique admissible residual R = {1,2,3,5,7,9,10,11} (triple intersection on row 0!).
        let mut rows: Vec<Vec<u32>> = vec![
            vec![0, 1, 2, 3],
            vec![4, 5],
            vec![6, 7],
            vec![8, 9],
        ];
        for i in 0..11u32 {
            rows.push(vec![i, i + 1]);
        }
        let a = detect_from_generators(12, &rows, &[]).unwrap();
        let s = build(&a, Profile::IccHighRam, KeyScheme::LexAnchor);
        let r_target = vec![1, 2, 3, 5, 7, 9, 10, 11];
        let residual = a.syndrome(&r_target);
        let p0 = [0, 1, 2, 3];
        let p1 = [4, 5];
        let p2 = [6, 7];
        let p3 = [8, 9];
        let pack: [&[usize]; 4] = [&p0, &p1, &p2, &p3];

        // Full scan MUST find R (triple intersection on p0 leaves {2,3} in residual!).
        let got = close_pack_k_mitm(
            &s,
            &residual,
            8,
            &pack,
            &[true; 12],
            &[false; 12],
            &[false; 12],
            ExclusionFloor::NONE,
            1024,
            |_| false,
            |full| full.contains(&1),
        )
        .unwrap();
        assert_eq!(got, PackClose::Witness(r_target.clone()));

        // Capped scan (probe cap 1 < 32 tuples): MUST return Defer (NEVER false Empty!).
        let capped = close_pack_k_mitm(
            &s,
            &residual,
            8,
            &pack,
            &[true; 12],
            &[false; 12],
            &[false; 12],
            ExclusionFloor::NONE,
            1,
            |_| false,
            |full| full.contains(&1),
        )
        .unwrap();
        assert_eq!(capped, PackClose::Defer);

        // Strict `>` L1 filter: equality sw == c_max * rem is NOT impossible.
        assert!(!l1_impossible(12, 3, 4));
        assert!(l1_impossible(13, 3, 4));
    }

    #[test]
    fn theorem_2_3_zero_residual_exact_wt_and_certified_floor() {
        // Audit §3 counterexample: n=3, H=[], R=<{2}>, ker H=<{2}, {0,1}>, u={0,1}, h=1.
        // Under exact-weight 3, u={0,1} fails weight 3, yet {0,1,2} is valid!
        // Because u not in R, Theorem 2.3 MUST NOT prune u!
        let a = detect_from_generators(3, &[vec![0, 1]], &[]).unwrap();
        // Make row 0 = {0,1} so syndrome({0,1}) = {}, and let site 2 be free with empty col.
        let s = build(&a, Profile::IccExact3, KeyScheme::LexAnchor);
        let floor = ExclusionFloor::mint_certified(&s, 3);
        assert!(floor.valid_for(&s, 3));
        // Wrong sector side MUST invalidate floor!
        let s_other_side = QuotientMitmBuilder::new(&a, 1, Profile::IccExact3, KeyScheme::LexAnchor, 0xd3a5_9bc7)
            .build()
            .unwrap();
        assert!(!floor.valid_for(&s_other_side, 1));

        // Pack-1 at B=4 with Exact3 (k=1, h=3): row 0 = {0,1} odd, prior={0}, pick 1 -> syn=0!
        // Full u={0,1} is NOT in R=<{2}>, and exact-weight 3 requires {0,1,2}:
        // Theorem 2.3 must NOT prune, so visit_leq_physical finds cand={2} -> Witness {1,2}!
        let p0 = [1usize];
        let pack: [&[usize]; 1] = [&p0];
        let got = close_pack_k_mitm(
            &s,
            &[0],
            4,
            &pack,
            &[true; 3],
            &[false; 3],
            &[true, false, false],
            floor,
            64,
            |u| u == [2], // R = <{2}>
            |full| full.len() == 3 && full.contains(&0) && full.contains(&1),
        )
        .unwrap();
        assert_eq!(got, PackClose::Witness(vec![1, 2]));
    }

    #[test]
    fn pack_k_rejects_non_odd_check_pack_counterexample() {
        // #66 CRITICAL counterexample: H=[{0,2}, {1}, {3}, {4}], prior={2} -> residual={0}
        // (live support {0}), but caller passes pack=[{1}] (NOT an odd residual check!).
        // MUST return Defer (NEVER false Empty!).
        let a = detect_from_generators(
            5,
            &[vec![0, 2], vec![1], vec![3], vec![4]],
            &[],
        )
        .unwrap();
        let s = build(&a, Profile::IccExact3, KeyScheme::LexAnchor);
        let p_bad = [1usize];
        let pack: [&[usize]; 1] = [&p_bad];
        let got = close_pack_k_mitm(
            &s,
            &[0],
            4,
            &pack,
            &[true; 5],
            &[false; 5],
            &[false, false, true, false, false],
            ExclusionFloor::NONE,
            64,
            |_| false,
            |full| full == [0, 2],
        )
        .unwrap();
        assert_eq!(got, PackClose::Defer);
    }
}
