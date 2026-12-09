//! Wave 29 BB-Track #3 (`+bbc3`: `BB-FibQuot64.1`) + BB-Track #5 (`+bbbr`: `BB-Fib64Branch.1`):
//! Zero-trust `u64` coupled `K <= 64` fiber-quotient deficit, Dial-bucket `T-Join`,
//! singleton-fiber locks, and child-probe strong-branching pre/post-`D2` pruner & `u_br` locking.
//!
//! 100% pure scalar Rust: zero `#[target_feature]`, zero forbidden ISA, zero closures on hot
//! child-probe paths (`s14.rs` SIMD hygiene), zero per-node heap allocations, `100%` node-stateless.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use super::w29_pp_moat::View;

#[derive(Clone)]
pub(crate) struct Action {
    site: Vec<u16>,
    pub(crate) check: Vec<u16>,
}

pub(crate) struct Part {
    pub(crate) site: Vec<u16>,
    pub(crate) check: Vec<u16>,
    pub(crate) k: usize,
    pub(crate) j: usize,
}

pub(crate) struct Geometry {
    pub(crate) actions: Vec<Action>,
    pub(crate) parts: Vec<Part>,
}

fn row_index(n: usize, rows: &[Vec<u16>]) -> Option<BTreeMap<Vec<u16>, u16>> {
    if rows.is_empty() || rows.len() >= u16::MAX as usize {
        return None;
    }
    let mut index = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        if r.is_empty() || r.len() > 10 || r.iter().any(|&q| q as usize >= n) {
            return None;
        }
        let mut key = r.clone();
        key.sort_unstable();
        if key.windows(2).any(|w| w[0] == w[1]) || index.insert(key, i as u16).is_some() {
            return None;
        }
    }
    Some(index)
}

fn row_action(
    rows: &[Vec<u16>],
    index: &BTreeMap<Vec<u16>, u16>,
    perm: &[u16],
) -> Option<Vec<u16>> {
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        let mut key = [0u16; 10];
        for (i, &q) in r.iter().enumerate() {
            key[i] = perm[q as usize];
        }
        key[..r.len()].sort_unstable();
        out.push(*index.get(&key[..r.len()])?);
    }
    Some(out)
}

fn css_commutes(n: usize, x: &[Vec<u16>], z: &[Vec<u16>]) -> bool {
    let mut incident = vec![Vec::<usize>::new(); n];
    for (i, r) in z.iter().enumerate() {
        for &q in r {
            incident[q as usize].push(i);
        }
    }
    let mut odd = vec![false; z.len()];
    for r in x {
        let mut count = 0usize;
        for &q in r {
            for &i in &incident[q as usize] {
                odd[i] = !odd[i];
                if odd[i] {
                    count += 1;
                } else {
                    count -= 1;
                }
            }
        }
        if count != 0 {
            return false;
        }
    }
    true
}

fn cycles(p: &[u16]) -> Vec<Vec<u16>> {
    let mut seen = vec![false; p.len()];
    let mut out = Vec::new();
    for i in 0..p.len() {
        if seen[i] {
            continue;
        }
        let mut c = Vec::new();
        let mut q = i;
        while !seen[q] {
            seen[q] = true;
            c.push(q as u16);
            q = p[q] as usize;
        }
        out.push(c);
    }
    out
}

// For a cycle of length l, the orbits of g^e are the index classes
// modulo gcd(l,e). Enumerate simultaneous gcd profiles without forming an LCM.
fn power_orbits(g: &Action) -> Vec<Action> {
    let mut cs = cycles(&g.site);
    let split = cs.len();
    cs.extend(cycles(&g.check));
    let mut primes = BTreeSet::new();
    for c in &cs {
        let mut v = c.len();
        let mut p = 2;
        while p * p <= v {
            if v % p == 0 {
                primes.insert(p);
                while v % p == 0 {
                    v /= p;
                }
            }
            p += 1;
        }
        if v > 1 {
            primes.insert(v);
        }
    }
    let mut profiles = vec![vec![1usize; cs.len()]];
    for p in primes {
        let depths: Vec<_> = cs
            .iter()
            .map(|c| {
                let (mut v, mut e) = (c.len(), 0usize);
                while v % p == 0 {
                    v /= p;
                    e += 1;
                }
                e
            })
            .collect();
        let max = depths.iter().copied().max().unwrap_or(0);
        let old = profiles.len();
        for i in 0..old {
            let mut steps = profiles[i].clone();
            for e in 1..=max {
                for (s, &v) in steps.iter_mut().zip(&depths) {
                    if v >= e {
                        *s *= p;
                    }
                }
                profiles.push(steps.clone());
            }
        }
    }
    profiles
        .into_iter()
        .map(|steps| {
            let mut out = Action {
                site: vec![0; g.site.len()],
                check: vec![0; g.check.len()],
            };
            for (i, c) in cs.iter().enumerate() {
                let dst = if i < split {
                    &mut out.site
                } else {
                    &mut out.check
                };
                for (j, &q) in c.iter().enumerate() {
                    dst[q as usize] = c[j % steps[i]];
                }
            }
            out
        })
        .collect()
}

fn root(parent: &mut [u16], i: usize) -> usize {
    let mut q = i;
    while parent[q] as usize != q {
        let p = parent[q] as usize;
        parent[q] = parent[p];
        q = parent[q] as usize;
    }
    q
}

// Inputs map each point to a representative in its orbit.
fn joined(a: &[u16], b: Option<&[u16]>) -> (Vec<u16>, usize) {
    let mut parent: Vec<u16> = (0..a.len() as u16).collect();
    for p in std::iter::once(a).chain(b) {
        for (i, &q) in p.iter().enumerate() {
            let x = root(&mut parent, i);
            let y = root(&mut parent, q as usize);
            parent[x] = y as u16;
        }
    }
    let mut ids = vec![u16::MAX; a.len()];
    let mut out = Vec::with_capacity(a.len());
    let mut n = 0;
    for i in 0..a.len() {
        let r = root(&mut parent, i);
        if ids[r] == u16::MAX {
            ids[r] = n as u16;
            n += 1;
        }
        out.push(ids[r]);
    }
    (out, n)
}

pub(crate) fn geometry(
    n: usize,
    x: &[Vec<u16>],
    z: &[Vec<u16>],
    generators: &[Vec<usize>],
) -> Option<Geometry> {
    if generators.is_empty() || x.is_empty() || x.len() > 2048 || n == 0 || n >= u16::MAX as usize {
        return None;
    }
    let ix = row_index(n, x)?;
    let iz = row_index(n, z)?;
    if !css_commutes(n, x, z) {
        return None;
    }
    let mut actions = Vec::new();
    for p in generators {
        if p.len() != n {
            continue;
        }
        let mut seen = vec![false; n];
        if p.iter()
            .any(|&q| q >= n || std::mem::replace(&mut seen[q], true))
        {
            continue;
        }
        if p.iter().enumerate().all(|(i, &q)| i == q) {
            continue;
        }
        let site: Vec<u16> = p.iter().map(|&q| q as u16).collect();
        if actions.iter().any(|a: &Action| a.site == site) {
            continue;
        }
        let Some(check) = row_action(x, &ix, &site) else {
            continue;
        };
        if row_action(z, &iz, &site).is_some() {
            actions.push(Action { site, check });
        }
    }
    if actions.is_empty() {
        return None;
    }

    let powers: Vec<_> = actions.iter().map(power_orbits).collect();
    let mut parts = Vec::new();
    let mut seen = BTreeSet::new();
    let mut offer = |a: &Action, b: Option<&Action>| {
        let (site, k) = joined(&a.site, b.map(|v| v.site.as_slice()));
        let (check, j) = joined(&a.check, b.map(|v| v.check.as_slice()));
        if k > 64 {
            let mut mass = vec![0usize; j];
            for (r, &c) in x.iter().zip(&check) {
                mass[c as usize] += r.len();
            }
            if mass.iter().all(|&m| 2 * m < n) {
                return;
            }
        }
        if seen.insert((site.clone(), check.clone())) {
            parts.push(Part { site, check, k, j });
        }
    };
    for (i, v) in powers.iter().enumerate() {
        for a in v {
            offer(a, None);
            for other in &powers[..i] {
                for b in other {
                    offer(a, Some(b));
                }
            }
        }
    }
    Some(Geometry { actions, parts })
}

#[inline(always)]
fn bit(i: usize) -> u64 {
    1u64 << i
}

#[inline(always)]
fn low(x: u64) -> usize {
    x.trailing_zeros() as usize
}

#[inline(always)]
fn odd(x: u64) -> bool {
    x.count_ones() & 1 != 0
}

#[derive(Clone)]
struct Basis {
    row: [u64; 64],
    piv: u64,
    rhs: u64,
}

impl Basis {
    #[inline]
    fn new() -> Self {
        Self {
            row: [0; 64],
            piv: 0,
            rhs: 0,
        }
    }

    // Returns the residual equation. A stored pivot row returns (0,false).
    // mask gives the columns on which this basis is allowed to pivot.
    #[inline]
    fn put(&mut self, mut a: u64, mut t: bool, mask: u64) -> (u64, bool) {
        while a & mask != 0 {
            let p = low(a & mask);
            if self.row[p] == 0 {
                self.row[p] = a;
                self.piv |= bit(p);
                if t {
                    self.rhs |= bit(p);
                }
                return (0, false);
            }
            a ^= self.row[p];
            t ^= self.rhs & bit(p) != 0;
        }
        (a, t)
    }

    #[inline]
    fn lift(&self, mut v: u64, affine: bool) -> u64 {
        let mut rem = self.piv;
        while rem != 0 {
            let p = 63 - rem.leading_zeros() as usize;
            let b = bit(p);
            rem ^= b;
            if odd(self.row[p] & v) ^ (affine && self.rhs & b != 0) {
                v ^= b;
            }
        }
        v
    }
}

fn support(words: &[u64]) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, &w) in words.iter().enumerate() {
        let mut v = w;
        while v != 0 {
            out.push(64 * i + low(v));
            v &= v - 1;
        }
    }
    out
}

// Factor H once, lazily, across every partition that needs the full intersection.
fn factor(n: usize, rows: &[Vec<u16>]) -> Vec<(usize, Vec<usize>)> {
    let nw = n.div_ceil(64);
    let mut piv = vec![Vec::<u64>::new(); n];
    for r in rows {
        let mut a = vec![0u64; nw];
        for &q in r {
            let q = q as usize;
            a[q / 64] ^= bit(q % 64);
        }
        let mut w = 0;
        while w < nw {
            if a[w] == 0 {
                w += 1;
                continue;
            }
            let p = 64 * w + low(a[w]);
            if piv[p].is_empty() {
                piv[p] = a;
                break;
            }
            for j in w..nw {
                a[j] ^= piv[p][j];
            }
        }
    }
    let mut out = Vec::new();
    for (p, row) in piv.into_iter().enumerate() {
        if !row.is_empty() {
            let mut tail = support(&row);
            debug_assert_eq!(tail[0], p);
            tail.remove(0);
            out.push((p, tail));
        }
    }
    out
}

fn independent(span: &mut Basis, v: u64, chosen: &mut Vec<u64>) {
    let before = span.piv;
    span.put(v, false, u64::MAX);
    if span.piv != before {
        chosen.push(v);
    }
}

fn exact_rows(
    x: &[Vec<u16>],
    z: &[Vec<u16>],
    p: &Part,
    cache: &mut Option<Vec<(usize, Vec<usize>)>>,
) -> Vec<u64> {
    let n = p.site.len();
    let all = u64::MAX >> (64 - p.k);
    let mut reps = vec![0u64; n];
    let mut seen = 0;
    for (q, &g) in p.site.iter().enumerate() {
        let b = bit(g as usize);
        if seen & b == 0 {
            seen |= b;
            reps[q] = b;
        }
    }
    let mut sums = vec![0u64; p.j];
    for (r, &c) in x.iter().zip(&p.check) {
        for &q in r {
            sums[c as usize] ^= reps[q as usize];
        }
    }
    sums.sort_unstable_by_key(|&v| (v.count_ones(), v));
    let mut span = Basis::new();
    let mut chosen = Vec::new();
    for v in sums {
        independent(&mut span, v, &mut chosen);
    }

    let mut ann = Basis::new();
    for r in z {
        let mut v = 0;
        for &q in r {
            v ^= bit(p.site[q as usize] as usize);
        }
        ann.put(v, false, u64::MAX);
    }
    if chosen.len() + ann.piv.count_ones() as usize == p.k {
        return chosen;
    }

    let echelon = cache.get_or_insert_with(|| factor(n, x));
    let mut rem: Vec<_> = p.site.iter().map(|&g| bit(g as usize)).collect();
    for (s, tail) in echelon.iter() {
        let v = std::mem::take(&mut rem[*s]);
        for &q in tail {
            rem[q] ^= v;
        }
    }
    ann = Basis::new();
    for v in rem {
        ann.put(v, false, u64::MAX);
    }
    let mut free = all & !ann.piv;
    while free != 0 {
        independent(&mut span, ann.lift(bit(low(free)), false), &mut chosen);
        free &= free - 1;
    }
    debug_assert_eq!(chosen.len(), p.k - ann.piv.count_ones() as usize);
    chosen
}

#[derive(Clone, Debug)]
pub(crate) struct Fib {
    pub(crate) of: Vec<u8>,
    pub(crate) coeff: [u64; 32],
    pub(crate) rank: usize,
    pub(crate) k: usize,
    pub(crate) off: [usize; 65],
    pub(crate) words: Vec<(u16, u64)>,
}

pub(crate) fn build_fib_quot64(
    x: &[Vec<u16>],
    z: &[Vec<u16>],
    geo: &Geometry,
    lo: usize,
    hi: usize,
) -> Option<Fib> {
    let mut cache = None;
    let mut best = None;
    let mut best_score = None;
    for p in &geo.parts {
        if p.k < lo.max(2) || p.k > hi.min(64) {
            continue;
        }
        let rows = exact_rows(x, z, p, &mut cache);
        if rows.is_empty() || rows.len() > 32 {
            continue;
        }
        let weight: u32 = rows.iter().map(|r| r.count_ones()).sum();
        let score = (rows.len(), Reverse(weight), p.k);
        if best_score.is_some_and(|s| s >= score) {
            continue;
        }
        best_score = Some(score);
        best = Some((p, rows));
    }
    let (p, rows) = best?;
    let mut coeff = [0; 32];
    coeff[..rows.len()].copy_from_slice(&rows);
    let of: Vec<u8> = p.site.iter().map(|&g| g as u8).collect();
    let mut by = vec![Vec::<(u16, u64)>::new(); p.k];
    for (q, &g) in of.iter().enumerate() {
        let v = &mut by[g as usize];
        let w = (q / 64) as u16;
        if v.last().map(|t| t.0) != Some(w) {
            v.push((w, 0));
        }
        v.last_mut().unwrap().1 |= bit(q % 64);
    }
    let mut off = [0; 65];
    let mut words = Vec::new();
    for (g, v) in by.into_iter().enumerate() {
        words.extend(v);
        off[g + 1] = words.len();
    }
    Some(Fib {
        of,
        coeff,
        rank: rows.len(),
        k: p.k,
        off,
        words,
    })
}

struct Domain {
    live: u64,
    layer: [u64; 4], // layer[i] means price >= i+1
    singleton: u64,
    site: [u16; 64],
}

impl Default for Domain {
    #[inline]
    fn default() -> Self {
        Self {
            live: 0,
            layer: [0; 4],
            singleton: 0,
            site: [0; 64],
        }
    }
}

fn domain(f: &Fib, v: &View<'_>, d: u8) -> Domain {
    let mut out = Domain::default();
    for g in 0..f.k {
        let mut count = 0u32;
        let mut max_load = 0u8;
        for &(wi, mask) in &f.words[f.off[g]..f.off[g + 1]] {
            let w = wi as usize;
            let mut a = mask & v.free[w];
            if let Some(alive) = v.alive {
                a &= alive[w];
            }
            if a == 0 {
                continue;
            }
            if count == 0 {
                out.site[g] = (64 * w + low(a)) as u16;
            }
            count += a.count_ones();
            let lo = v.lo[w];
            let hi = v.hi[w];
            let level = if d == 4 && a & v.top[w] != 0 {
                4
            } else if d == 4 && a & lo & hi != 0 {
                3
            } else if a & hi != 0 {
                2
            } else {
                u8::from(a & lo != 0)
            };
            max_load = max_load.max(level);
            if count >= 2 && max_load == d {
                break;
            }
        }
        if count == 0 {
            continue;
        }
        let b = bit(g);
        out.live |= b;
        if count == 1 {
            out.singleton |= b;
        }
        for t in 0..(d - max_load) as usize {
            out.layer[t] |= b;
        }
    }
    out
}

const INF: u16 = 1024; // All finite full-quotient optima are <= 4*64.
const MAX_TIGHT_HULL_DEPTH: usize = 8;

#[inline(always)]
fn cost(y: u64, layer: &[u64; 4]) -> u16 {
    let mut c = 0u16;
    for &m in layer {
        c += (m & y).count_ones() as u16;
    }
    c
}

#[inline(always)]
fn cheapest(m: u64, layer: &[u64; 4]) -> u16 {
    if m == 0 {
        return INF;
    }
    for (i, &v) in layer.iter().enumerate() {
        if m & !v != 0 {
            return i as u16;
        }
    }
    4
}

struct Hull {
    any: bool,
    union: u64,
    intersection: u64,
}

impl Hull {
    #[inline]
    fn empty() -> Self {
        Self {
            any: false,
            union: 0,
            intersection: u64::MAX,
        }
    }

    #[inline]
    fn accept(&mut self, union: u64, intersection: u64) {
        self.any = true;
        self.union |= union;
        self.intersection &= intersection;
    }
}

// suffix[i] is the union of all directions still available.
// Catch #1 (`handoff_bb3 §2`): cap branching at `MAX_TIGHT_HULL_DEPTH = 8` (`<= 256` calls)
// via sound interval hull `(v | varies, v & !varies)` preserving 100% of positive-deficit locks!
fn tight_hull(v: u64, i: usize, dirs: &[u64], suffix: &[u64], b: u32, out: &mut Hull) {
    let varies = suffix[i];
    if (v & !varies).count_ones() > b {
        return;
    }
    if (v | varies).count_ones() <= b || i == MAX_TIGHT_HULL_DEPTH {
        out.accept(v | varies, v & !varies);
        return;
    }
    tight_hull(v, i + 1, dirs, suffix, b, out);
    tight_hull(v ^ dirs[i], i + 1, dirs, suffix, b, out);
}

#[derive(Debug)]
struct Proof {
    lb: u16,
    zero: u64,
    one: u64,
}

fn small(z: &Basis, p: &Basis, dom: &Domain, gap: i64, b: u32) -> Option<Proof> {
    let pos = dom.layer[0];
    let mut fp = pos & !p.piv;
    let mut fz = dom.live & !pos & !z.piv;
    let mut pd = [0u64; 10];
    let mut zd = [0u64; 64];
    let (mut np, mut nz) = (0, 0);
    while fp != 0 {
        pd[np] = z.lift(p.lift(bit(low(fp)), false), false);
        fp &= fp - 1;
        np += 1;
    }
    while fz != 0 {
        zd[nz] = z.lift(bit(low(fz)), false);
        fz &= fz - 1;
        nz += 1;
    }
    let mut suffix = [0u64; 65];
    for i in (0..nz).rev() {
        suffix[i] = suffix[i + 1] | zd[i];
    }
    let mut h = Hull::empty();
    let mut lb = INF;
    let mut v = z.lift(p.lift(0, true), true);
    for i in 0..(1usize << np) {
        if i != 0 {
            v ^= pd[i.trailing_zeros() as usize];
        }
        let c = cost(v, &dom.layer);
        lb = lb.min(c);
        if i64::from(c) <= gap {
            tight_hull(v, 0, &zd[..nz], &suffix[..=nz], b, &mut h);
        }
    }
    if h.any {
        Some(Proof {
            lb,
            zero: dom.live & !h.union,
            one: h.intersection,
        })
    } else {
        None
    }
}

#[derive(Clone, Copy, Default)]
struct Eqn {
    a: u64,
    t: bool,
}

fn sort_eqns(rows: &mut [Eqn]) {
    for i in 1..rows.len() {
        let x = rows[i];
        let key = (x.a.count_ones(), !x.t, x.a);
        let mut j = i;
        while j != 0 {
            let prev = rows[j - 1];
            if (prev.a.count_ones(), !prev.t, prev.a) <= key {
                break;
            }
            rows[j] = prev;
            j -= 1;
        }
        rows[j] = x;
    }
}

// Dial shortest paths for weights 1..4. Seventeen vertices give a
// simple shortest path of length at most 16*4.
fn distances(adj: &[[u32; 5]; 17], source: usize) -> [u16; 17] {
    let mut result = [INF; 17];
    let mut buckets = [0u32; 69];
    let mut seen = 0u32;
    buckets[0] = 1 << source;
    for d in 0..=64 {
        let mut todo = buckets[d] & !seen;
        seen |= todo;
        while todo != 0 {
            let u = todo.trailing_zeros() as usize;
            todo &= todo - 1;
            result[u] = d as u16;
            for w in 1..=4 {
                buckets[d + w] |= adj[u][w] & !seen;
            }
        }
    }
    result
}

fn graph_bound(rows: &[Eqn], layer: &[u64; 4]) -> u16 {
    const BOUNDARY: usize = 16;
    let mut users = [0u16; 64];
    let (mut once, mut twice) = (0u64, 0u64);
    let (mut n, mut nt) = (0usize, 0usize);
    let mut terms = [0usize; 8];

    // Up to 16 equations. Limit the number of terminals to keep matching
    // scratch at 256 entries. Skipping a whole equation is a relaxation.
    for &Eqn { a, t } in rows {
        if n == 16 {
            break;
        }
        if a & twice != 0 || (t && nt == 8) {
            continue;
        }
        twice |= once & a;
        once |= a;
        let mut v = a;
        while v != 0 {
            users[low(v)] |= 1u16 << n;
            v &= v - 1;
        }
        if t {
            terms[nt] = n;
            nt += 1;
        }
        n += 1;
    }
    if nt == 0 {
        return 0;
    }
    if nt % 2 != 0 {
        terms[nt] = BOUNDARY;
        nt += 1;
    }

    let mut adj = [[0u32; 5]; 17];
    while once != 0 {
        let g = low(once);
        once &= once - 1;
        let mask = users[g];
        let u = mask.trailing_zeros() as usize;
        let other = mask & (mask - 1);
        let v = if other == 0 {
            BOUNDARY
        } else {
            other.trailing_zeros() as usize
        };
        let w = cheapest(bit(g), layer) as usize;
        adj[u][w] |= 1 << v;
        adj[v][w] |= 1 << u;
    }
    let mut dist = [[INF; 8]; 8];
    for i in 0..nt {
        let d = distances(&adj, terms[i]);
        for j in 0..nt {
            dist[i][j] = d[terms[j]];
        }
    }
    let mut dp = [INF; 256];
    dp[0] = 0;
    let end = 1usize << nt;
    for s in 1..end {
        if s.count_ones() % 2 != 0 {
            continue;
        }
        let i = s.trailing_zeros() as usize;
        let rem = s & (s - 1);
        let mut js = rem;
        while js != 0 {
            let j = js.trailing_zeros() as usize;
            js &= js - 1;
            dp[s] = dp[s].min(dist[i][j] + dp[rem ^ (1 << j)]);
        }
    }
    dp[end - 1]
}

fn large(p: &Basis, dom: &Domain, gap: i64) -> Option<Proof> {
    let mut rows = [Eqn::default(); 64];
    let (mut n, mut piv) = (0, p.piv);
    while piv != 0 {
        let i = low(piv);
        piv &= piv - 1;
        rows[n] = Eqn {
            a: p.row[i],
            t: p.rhs & bit(i) != 0,
        };
        n += 1;
    }
    let rows = &mut rows[..n];
    sort_eqns(rows);
    let mut lb = 0;
    for (i, x) in rows.iter().enumerate() {
        if x.t {
            lb = lb.max(cheapest(x.a, &dom.layer));
        }
        // A fixed-width window keeps the number of pair tests linear in n.
        for y in &rows[i + 1..(i + 5).min(n)] {
            let t = usize::from(x.t) + 2 * usize::from(y.t);
            if t == 0 {
                continue;
            }
            let c = [
                0,
                cheapest(x.a & !y.a, &dom.layer),
                cheapest(y.a & !x.a, &dom.layer),
                cheapest(x.a & y.a, &dom.layer),
            ];
            let a = if t == 1 { 2 } else { 1 };
            lb = lb.max(c[t].min(c[a] + c[a ^ t]));
        }
        if lb == INF || i64::from(lb) > gap {
            return None;
        }
    }
    lb = lb.max(graph_bound(rows, &dom.layer));
    if lb == INF || i64::from(lb) > gap {
        return None;
    }
    let zero = if gap < 4 {
        dom.layer[gap as usize]
    } else {
        0
    };
    Some(Proof { lb, zero, one: 0 })
}

#[inline(always)]
fn bb_insert(z: &mut Basis, p: &mut Basis, a: u64, t: bool, tight: u64) -> bool {
    let (v, rhs) = z.put(a, t, tight);
    !p.put(v, rhs, u64::MAX).1
}

fn analyze(
    coeff: &[u64],
    prefix: u64,
    dom: &Domain,
    d: u8,
    total: u32,
    mut b: u32,
    parity: Option<bool>,
) -> Option<Proof> {
    if let Some(t) = parity {
        if (b & 1 != 0) != t {
            b = b.checked_sub(1)?;
        }
    }
    let gap = i64::from(d) * i64::from(b) - i64::from(total);
    if gap < 0 {
        return None;
    }
    let tight = dom.live & !dom.layer[0];
    let mut z = Basis::new();
    let mut p = Basis::new();
    for &a in coeff {
        if !bb_insert(&mut z, &mut p, a & dom.live, odd(a & prefix), tight) {
            return None;
        }
    }
    if let Some(t) = parity {
        if !bb_insert(&mut z, &mut p, dom.live, t, tight) {
            return None;
        }
    }
    if (dom.layer[0] & !p.piv).count_ones() <= 10 {
        small(&z, &p, dom, gap, b)
    } else {
        large(&p, dom, gap)
    }
}

pub(crate) struct Locks {
    pub(crate) sites: [u16; 64],
    pub(crate) len: usize,
    pub(crate) required_fibers: u64,
    pub(crate) deficit_lb: u16,
}

// None means a certified prune. Call only with a valid packing snapshot.
pub(crate) fn eval_fib_quot64(
    f: &Fib,
    prefix: u64,
    v: &View<'_>,
    d: u8,
    parity: Option<bool>,
) -> Option<Locks> {
    assert!(d == 2 || d == 4);
    let dom = domain(f, v, d);
    let result = analyze(&f.coeff[..f.rank], prefix, &dom, d, v.total, v.eff_b, parity)?;
    let mut out = Locks {
        sites: [0; 64],
        len: 0,
        required_fibers: result.one & dom.singleton,
        deficit_lb: result.lb,
    };
    let mut m = result.zero & dom.singleton;
    while m != 0 {
        out.sites[out.len] = dom.site[low(m)];
        out.len += 1;
        m &= m - 1;
    }
    out.sites[..out.len].sort_unstable();
    Some(out)
}

// --- Wave 29 BB-Track #5 (`+bbbr`: `BB-Fib64Branch.1`) — 100% closure-free child-probe hooks ---

#[inline]
fn bb_cap(wt: usize, b: usize, even: bool) -> Option<usize> {
    if even && ((wt ^ b) & 1) != 0 {
        b.checked_sub(1)
    } else {
        Some(b)
    }
}

#[inline]
fn bb_live(f: &Fib, free: &[u64]) -> u64 {
    let mut live = 0;
    for g in 0..f.k {
        for &(wi, mask) in &f.words[f.off[g]..f.off[g + 1]] {
            if free[wi as usize] & mask != 0 {
                live |= 1u64 << g;
                break;
            }
        }
    }
    live
}

#[inline]
fn bb_equation(f: &Fib, i: usize, live: u64, prefix: u64, wt: usize) -> (u64, bool) {
    if i == f.rank {
        (live, wt & 1 != 0)
    } else {
        let a = f.coeff[i];
        (a & live, (a & prefix).count_ones() & 1 != 0)
    }
}

#[inline]
pub(crate) fn fib64_probe_pre_d2(
    f: &Fib,
    prefix_syn: u64,
    free: &[u64],
    wt: usize,
    budget: &mut usize,
    even_code: bool,
) -> bool {
    let Some(b) = bb_cap(wt, *budget, even_code) else {
        return false;
    };
    let live = bb_live(f, free);
    let n = f.rank + usize::from(even_code);
    let mut used = 0u64;
    let mut need = 0usize;

    for i in 0..n {
        let (a, rhs) = bb_equation(f, i, live, prefix_syn, wt);
        if rhs && a == 0 {
            return false;
        }
        if rhs && a & used == 0 {
            used |= a;
            need += 1;
            if need > b {
                return false;
            }
        }
    }

    if b <= 12 || live.count_ones() < f.k as u32 {
        let mut z = Basis::new();
        for i in 0..n {
            let (a, rhs) = bb_equation(f, i, live, prefix_syn, wt);
            if z.put(a, rhs, u64::MAX).1 {
                return false;
            }
        }

        let dirs = live & !z.piv;
        if dirs.count_ones() <= 4 {
            let mut s = dirs;
            loop {
                if z.lift(s, true).count_ones() as usize <= b {
                    break;
                }
                if s == 0 {
                    return false;
                }
                s = (s - 1) & dirs;
            }
        }
    }

    *budget = b;
    true
}

// Only live, singleton and layer are consumed on this path.
#[inline]
fn bb_d2_domain(f: &Fib, free: &[u64], ge1: &[u64], ge2: &[u64]) -> Domain {
    let mut dom = Domain::default();
    for g in 0..f.k {
        let mut seen = false;
        let mut many = false;
        let mut max_load = 0;
        for &(wi, mask) in &f.words[f.off[g]..f.off[g + 1]] {
            let w = wi as usize;
            let a = free[w] & mask;
            if a == 0 {
                continue;
            }
            many |= seen || (a & (a - 1)) != 0;
            seen = true;
            if a & ge2[w] != 0 {
                max_load = 2;
            } else if max_load == 0 && a & ge1[w] != 0 {
                max_load = 1;
            }
            if many && max_load == 2 {
                break;
            }
        }
        if seen {
            let b = 1u64 << g;
            dom.live |= b;
            if !many {
                dom.singleton |= b;
            }
            if max_load < 2 {
                dom.layer[0] |= b;
            }
            if max_load == 0 {
                dom.layer[1] |= b;
            }
        }
    }
    dom
}

// Requires raw >= 0. card is a quotient-cardinality limit.
fn bb_d2_proof<const FULL: bool>(
    f: &Fib,
    prefix: u64,
    dom: &Domain,
    raw: i64,
    card: u32,
    wt: usize,
    even: bool,
) -> Option<Proof> {
    let tight = dom.live & !dom.layer[0];
    let mut z = Basis::new();
    let mut p = Basis::new();
    for i in 0..f.rank + usize::from(even) {
        let (a, rhs) = bb_equation(f, i, dom.live, prefix, wt);
        if !bb_insert(&mut z, &mut p, a, rhs, tight) {
            return None;
        }
    }

    let np = (dom.layer[0] & !p.piv).count_ones();
    let nz = (tight & !z.piv).count_ones();
    if np + nz <= 4 || (FULL && np <= 10) {
        return small(&z, &p, dom, raw, card);
    }
    if FULL {
        return large(&p, dom, raw);
    }

    // Each disjoint odd equation needs a different odd fiber.
    let mut used = 0u64;
    let mut packed = 0u16;
    let mut largest = 0u16;
    let mut need = 0u32;
    let mut piv = p.piv & p.rhs;
    while piv != 0 {
        let i = piv.trailing_zeros() as usize;
        piv &= piv - 1;
        let a = p.row[i];
        let price = if a & !dom.layer[0] != 0 {
            0
        } else if a & !dom.layer[1] != 0 {
            1
        } else {
            2
        };
        largest = largest.max(price);
        if used & a == 0 {
            used |= a;
            packed += price;
            need += 1;
        }
    }
    let lb = largest.max(packed);
    if need > card || i64::from(lb) > raw {
        return None;
    }
    let zero = if raw < 2 {
        dom.layer[raw as usize]
    } else {
        0
    };
    Some(Proof { lb, zero, one: 0 })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FibChild {
    pub(crate) cap: usize,
    pub(crate) g2: i64,
    pub(crate) zero_fibers: u64, // Every free physical site is excluded.
}

#[inline]
pub(crate) fn fib64_clear_zero(f: &Fib, mut zero: u64, u: &mut [u64]) {
    while zero != 0 {
        let g = zero.trailing_zeros() as usize;
        zero &= zero - 1;
        for &(wi, mask) in &f.words[f.off[g]..f.off[g + 1]] {
            u[wi as usize] &= !mask;
        }
    }
}

// Call with a current D2 packing and a site budget for this code.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fib64_child_d2(
    f: &Fib,
    prefix_syn: u64,
    free: &[u64],
    load_ge1: &[u64],
    load_ge2: &[u64],
    d2_total: i64,
    wt: usize,
    budget: usize,
    even_code: bool,
    u_br_lock: Option<&mut [u64]>,
) -> Option<FibChild> {
    let b = bb_cap(wt, budget, even_code)?;
    let raw = 2 * (b as i64) - d2_total;
    if raw < 0 {
        return None;
    }

    let dom = bb_d2_domain(f, free, load_ge1, load_ge2);
    let proof = bb_d2_proof::<false>(f, prefix_syn, &dom, raw, b.min(64) as u32, wt, even_code)?;
    let h = proof.one.count_ones() as usize;
    let g2 = raw - i64::from(proof.lb);
    if h > b || g2 < 0 {
        return None;
    }

    let mut zero = proof.zero & dom.singleton;
    if raw < 2 {
        zero |= dom.layer[raw as usize];
    }
    if b - h < 2 {
        zero |= proof.zero;
    }
    if g2 < 4 {
        // 2 * min_deficit_in_fiber > g2.
        zero |= proof.zero & dom.layer[(g2 / 2) as usize];
    }
    if let Some(u) = u_br_lock {
        fib64_clear_zero(f, zero, u);
    }
    Some(FibChild {
        cap: b,
        g2,
        zero_fibers: zero,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::w29_pp_moat::build_pp_disjoint_fams_w29;

    type Rows = Vec<Vec<u16>>;

    // Hx = [A A], Hz = [A^T A^T], with translations on both site blocks.
    fn bicycle(
        nx: usize,
        ny: usize,
        offsets: &[usize],
        order: &[usize],
    ) -> (Rows, Rows, Vec<Vec<usize>>) {
        let m = nx * ny;
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for &s in order {
            let (x, y) = (s % nx, s / nx);
            let mut a = Vec::new();
            let mut z = Vec::new();
            for block in 0..2 {
                for &dx in offsets {
                    a.push((block * m + nx * y + (x + dx) % nx) as u16);
                    z.push((block * m + nx * y + (x + nx - dx % nx) % nx) as u16);
                }
            }
            hx.push(a);
            hz.push(z);
        }
        let mut gs = Vec::new();
        for (dx, dy) in [(1, 0), (0, 1)] {
            let p = (0..2 * m)
                .map(|q| {
                    let i = q % m;
                    q / m * m + ((i / nx + dy) % ny) * nx + (i % nx + dx) % nx
                })
                .collect();
            gs.push(p);
        }
        (hx, hz, gs)
    }

    fn word(xs: &[usize]) -> u64 {
        xs.iter().fold(0u64, |v, &q| v | bit(q))
    }

    fn parity_of(f: &Fib, sites: &[usize]) -> u64 {
        sites
            .iter()
            .fold(0u64, |v, &q| v ^ bit(f.of[q] as usize))
    }

    #[test]
    fn circulant_deficit_and_every_minimum_witness() {
        let order: Vec<_> = (0..28).collect();
        let offsets = [0, 1, 3, 5];
        let (hx, hz, gen) = bicycle(7, 4, &offsets, &order);
        let geo = geometry(56, &hx, &hz, &gen).unwrap();
        let f = build_fib_quot64(&hx, &hz, &geo, 14, 14).unwrap();
        assert_eq!(f.rank, 6);

        let mut span = Basis::new();
        for &a in &f.coeff[..f.rank] {
            span.put(a, false, u64::MAX);
        }
        for shift in 0..7 {
            let mut a = 0;
            for block in 0..2 {
                for dx in offsets {
                    let q = 28 * block + (shift + dx) % 7;
                    a ^= bit(f.of[q] as usize);
                }
            }
            let before = span.piv;
            span.put(a, false, u64::MAX);
            assert_eq!(span.piv, before);
        }

        let prefix = [0, 1, 10, 17];
        let free_sites = [28, 29, 38, 45];
        let free = [word(&free_sites)];
        let zero = [0u64];
        let top = [hx[10].iter().fold(0, |a, &q| a | bit(q as usize))];
        assert!(odd(top[0] & word(&prefix)));
        let v = View {
            free: &free,
            alive: None,
            terminals: &[],
            lo: &zero,
            hi: &zero,
            top: &top,
            total: 4,
            eff_b: 2,
        };
        let syn = parity_of(&f, &prefix);
        let dom = domain(&f, &v, 4);
        let y = parity_of(&f, &[28, 29]);
        assert_eq!(y.count_ones(), 2);
        assert_eq!(cost(y, &dom.layer), 8);
        for &a in &f.coeff[..f.rank] {
            assert!(!odd(a & (syn ^ y)));
            if odd(a & syn) {
                assert!(cheapest(a & dom.live, &dom.layer) <= 4);
            }
        }
        assert!(eval_fib_quot64(&f, syn, &v, 4, None).is_none());

        let mut columns = [0u64; 56];
        for (r, row) in hx.iter().enumerate() {
            for &q in row {
                columns[q as usize] |= bit(r);
            }
        }
        assert!(columns.iter().all(|&c| c != 0));
        let mut count = 0;
        for a in 0..56 {
            for b in a + 1..56 {
                if columns[a] != columns[b] {
                    continue;
                }
                assert_eq!(b, a + 28);
                count += 1;
                for (selected, remaining) in [(a, b), (b, a)] {
                    let free = [bit(remaining)];
                    for d in [2, 4] {
                        let view = View {
                            free: &free,
                            alive: None,
                            terminals: &[],
                            lo: &zero,
                            hi: &zero,
                            top: &zero,
                            total: 0,
                            eff_b: 1,
                        };
                        let locks = eval_fib_quot64(
                            &f,
                            parity_of(&f, &[selected]),
                            &view,
                            d,
                            Some(true),
                        )
                        .unwrap();
                        assert!(!locks.sites[..locks.len].contains(&(remaining as u16)));
                    }
                }
            }
        }
        assert_eq!(count, 28);
    }

    #[test]
    fn gray_lifts_equal_site_oracle_for_the_fiber_relaxation() {
        let group = [0usize, 0, 1, 2, 3, 3, 4];
        let prices = [2u16, 0, 1, 4, 3, 0, 2];
        let rows = [0b10101, 0b01110, 0b11000];
        let mut dom = Domain::default();
        for g in 0..5 {
            dom.live |= bit(g);
            let price = (0..7)
                .filter(|&q| group[q] == g)
                .map(|q| prices[q])
                .min()
                .unwrap();
            for t in 0..price {
                dom.layer[t as usize] |= bit(g);
            }
        }
        for prefix in 0..32 {
            for b in 0..=4u32 {
                for total in 0..=4 * b {
                    for parity in [None, Some(false), Some(true)] {
                        let cap = if parity.is_some_and(|p| p != (b & 1 != 0)) {
                            b.checked_sub(1)
                        } else {
                            Some(b)
                        };
                        let mut h = Hull::empty();
                        for x in 0..128u64 {
                            let w = x.count_ones();
                            if cap.map_or(true, |c| w > c)
                                || parity.is_some_and(|p| p != (w & 1 != 0))
                            {
                                continue;
                            }
                            let mut y = 0;
                            let mut price = 0u32;
                            for q in 0..7 {
                                if x & bit(q) != 0 {
                                    y ^= bit(group[q]);
                                    price += u32::from(prices[q]);
                                }
                            }
                            if rows.iter().all(|&a| !odd(a & (y ^ prefix)))
                                && total + price <= 4 * cap.unwrap()
                            {
                                h.accept(y, y);
                            }
                        }
                        let proof = analyze(&rows, prefix, &dom, 4, total, b, parity);
                        assert_eq!(proof.is_some(), h.any);
                        if let Some(p) = proof {
                            assert_eq!(p.zero, dom.live & !h.union);
                            assert_eq!(p.one, h.intersection);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn eliminated_tight_singleton_and_bit_63() {
        let mut dom = Domain::default();
        dom.live = bit(63) | 1;
        dom.layer[0] = 1;
        let p = analyze(&[bit(63)], bit(63), &dom, 2, 0, 1, None).unwrap();
        assert_eq!(p.one, bit(63));
        assert_eq!(p.zero, 1);
        assert!(analyze(&[bit(63)], bit(63), &dom, 2, 0, 0, None).is_none());

        dom.live = 1;
        assert!(analyze(&[bit(63)], bit(63), &dom, 2, 0, 1, None).is_none());
    }

    #[test]
    fn tight_hull_depth_cap_is_fast_and_sound_at_nz_24() {
        // Adversarial `nz = 24` tight nullity + 2 positive-deficit fibers (`bit 24, 25`)
        // verifies Catch #1 (`MAX_TIGHT_HULL_DEPTH = 8`) finishes immediately and preserves positive locks!
        let mut dom = Domain::default();
        dom.live = (1u64 << 26) - 1;
        dom.layer[0] = (1u64 << 24) | (1u64 << 25);
        dom.layer[1] = (1u64 << 24) | (1u64 << 25);
        // Zero equations, b = 12 < 24, gap = 1 -> positive-deficit fibers (cost 2) MUST be locked zero!
        let p = analyze(&[], 0, &dom, 4, 47, 12, None).unwrap();
        assert_eq!(p.zero & dom.layer[0], dom.layer[0]);
        assert_eq!(p.one, 0);
    }

    #[test]
    fn graph_and_rank_two_never_overprice_a_real_assignment() {
        let rows = [
            Eqn { a: 0b001011, t: true },
            Eqn { a: 0b010101, t: false },
            Eqn { a: 0b101010, t: true },
            Eqn { a: 0b110001, t: false },
        ];
        let layer = [0b111111, 0b110101, 0b100100, 0b000100];
        for rhs in 0..16 {
            let mut a = rows;
            let mut basis = Basis::new();
            let mut consistent = true;
            for (i, r) in a.iter_mut().enumerate() {
                r.t = rhs & (1 << i) != 0;
                consistent &= !basis.put(r.a, r.t, u64::MAX).1;
            }
            let optimum = (0..64u64)
                .filter(|&y| a.iter().all(|r| odd(r.a & y) == r.t))
                .map(|y| cost(y, &layer))
                .min();
            if let Some(opt) = optimum {
                assert!(consistent);
                assert!(graph_bound(&a, &layer) <= opt);
                let mut dom = Domain::default();
                dom.live = 63;
                dom.layer = layer;
                assert!(large(&basis, &dom, i64::from(opt)).unwrap().lb <= opt);
            }
        }
    }

    #[test]
    fn single_orbit_recovers_four_perfect_families() {
        let order: Vec<_> = (0..9)
            .flat_map(|r| (0..4).map(move |j| r + 9 * j))
            .collect();
        let (hx, hz, mut gen) = bicycle(36, 1, &[0, 1, 30, 31], &order);
        gen.truncate(1);
        let geo = geometry(72, &hx, &hz, &gen).unwrap();
        let mut adj = vec![[0u64; 32]; 36];
        let opted_in = build_pp_disjoint_fams_w29(72, &hx, &geo, 6, &mut adj, None).unwrap();
        assert!(opted_in.bbc3_group_count() >= 4);
        assert_eq!(opted_in.num_pairs(), 6);
    }
}

#[cfg(test)]
mod bb5_fib_tests {
    use super::*;

    fn toy(k: usize, groups: &[u8], rows: &[u64]) -> Fib {
        assert!(groups.len() <= 64);
        let mut coeff = [0; 32];
        coeff[..rows.len()].copy_from_slice(rows);
        let mut off = [0; 65];
        let mut words = Vec::new();
        for g in 0..k {
            let mut m = 0;
            for i in 0..groups.len() {
                if groups[i] as usize == g {
                    m |= 1u64 << i;
                }
            }
            if m != 0 {
                words.push((0u16, m));
            }
            off[g + 1] = words.len();
        }
        Fib {
            of: groups.to_vec(),
            coeff,
            rank: rows.len(),
            k,
            off,
            words,
        }
    }

    fn parity_word(f: &Fib, mut x: u64) -> u64 {
        let mut p = 0;
        while x != 0 {
            let i = x.trailing_zeros() as usize;
            x &= x - 1;
            p ^= 1u64 << f.of[i];
        }
        p
    }

    fn next(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn small_zero_allows_a_pair_and_excludes_a_singleton() {
        let f = toy(2, &[0, 0, 1], &[1]);
        let mut u = [7];
        let r = fib64_child_d2(&f, 0, &[7], &[0], &[0], 0, 0, 2, true, Some(&mut u)).unwrap();
        assert_eq!(r.cap, 2);
        assert_eq!(u[0], 0b011);
    }

    #[test]
    fn a_zero_residual_score_still_allows_a_load_one_site() {
        let f = toy(1, &[0, 0], &[1]);
        let mut u = [2];
        let r = fib64_child_d2(&f, 1, &[2], &[2], &[0], 1, 1, 1, true, Some(&mut u)).unwrap();
        assert_eq!(r.g2, 0);
        assert_eq!(u[0], 2);
    }

    #[test]
    fn large_domain_layer_excludes_both_sites_of_a_fiber() {
        let f = toy(13, &[0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], &[]);
        let free = (1u64 << 14) - 1;
        let hi = 1u64 << 13;
        let lo = hi | (1u64 << 12);
        for (d, ge2) in [(3, hi), (4, lo)] {
            let mut u = [free];
            let r =
                fib64_child_d2(&f, 0, &[free], &[lo], &[ge2], d, 0, 2, false, Some(&mut u)).unwrap();
            assert_ne!(r.zero_fibers & 1, 0);
            assert_eq!(u[0], lo);
        }
    }

    #[test]
    fn restricted_rows_can_contradict_without_becoming_empty() {
        let f = toy(3, &[0, 1, 2], &[0b011, 0b101]);
        let mut b = 4;
        assert!(!fib64_probe_pre_d2(&f, 0b010, &[1], 1, &mut b, false));
        let mut zero = 0;
        assert!(!fib64_probe_pre_d2(&f, 0b010, &[1], 1, &mut zero, true));
    }

    #[test]
    fn every_oracle_completion_survives_both_probes_and_locking() {
        let f = toy(4, &[0, 0, 1, 2, 2, 3], &[0b0101, 0b1110]);
        let mut rng = 0xe277_83da_1155_1901;
        let mut witnesses = 0usize;
        for _ in 0..4096 {
            let selected = next(&mut rng) & 63;
            let free = next(&mut rng) & 63 & !selected;
            let ge1 = next(&mut rng) & free;
            let ge2 = next(&mut rng) & ge1;
            let wt = selected.count_ones() as usize;
            let prefix = parity_word(&f, selected);
            let b = (next(&mut rng) % 7) as usize;
            let d = (next(&mut rng) % (2 * b as u64 + 3)) as i64;
            let even = next(&mut rng) & 1 != 0;

            let mut cap = b;
            let pre = fib64_probe_pre_d2(&f, prefix, &[free], wt, &mut cap, even);
            let mut u = [free];
            let post = fib64_child_d2(
                &f,
                prefix,
                &[free],
                &[ge1],
                &[ge2],
                d,
                wt,
                b,
                even,
                Some(&mut u),
            );

            let mut x = free;
            loop {
                let n = x.count_ones() as usize;
                let y = parity_word(&f, x);
                let mut eqs = true;
                for &a in &f.coeff[..f.rank] {
                    eqs &= ((prefix ^ y) & a).count_ones() & 1 == 0;
                }
                let covered = (x & ge1).count_ones() + (x & ge2).count_ones();
                if eqs && n <= b && (!even || (wt + n) & 1 == 0) && i64::from(covered) >= d {
                    witnesses += 1;
                    assert!(pre && cap >= n);
                    let r = post.unwrap();
                    assert!(r.cap >= n);
                    assert!(r.g2 >= 2 * ((r.cap - n) as i64));
                    assert_eq!(x & !u[0], 0);
                }
                if x == 0 {
                    break;
                }
                x = (x - 1) & free;
            }
        }
        assert!(witnesses > 0);
    }
}

// ============================================================================
// Wave 29 BB-Track #6 (`+bbschur`, `+bbs76fb`, `+bbs76full` — `BB-FibSchur.1`)
// Certified `48`-row `FibQuot64 + Pure-Half` site-level `B_2` Schur bank
// (`O(sw)` `by_check` RHS) & `w = 6` `S76` dispatch policy (`Bb76`).
// ============================================================================

const BB_WORDS: usize = 48;
const MAX_BB_GLOBALS: usize = 48;
type BbBits = [u64; BB_WORDS];

#[derive(Debug)]
pub(crate) struct BbCut {
    pub(crate) support: BbBits,
    pub(crate) ids: Box<[u16]>,
    wt: u32,
}

#[derive(Default, Debug)]
pub(crate) struct BbBank {
    pub(crate) cuts: Vec<BbCut>,
    /// Bit `i` is set iff original check `r` occurs in `cuts[i].ids`.
    pub(crate) by_check: Vec<u64>,
}

#[inline(always)]
fn bb_bit_set(v: &BbBits, q: usize) -> bool {
    v[q >> 6] & (1u64 << (q & 63)) != 0
}

#[inline(always)]
fn bb_toggle(v: &mut BbBits, q: usize) {
    v[q >> 6] ^= 1u64 << (q & 63);
}

#[inline(always)]
fn bb_add(dst: &mut BbBits, src: &BbBits, first: usize, end: usize) {
    for w in first..end {
        dst[w] ^= src[w];
    }
}

#[inline(always)]
fn bb_xor_weight(a: &BbBits, b: &BbBits, nw: usize) -> u32 {
    let mut wt = 0u32;
    for w in 0..nw {
        wt += (a[w] ^ b[w]).count_ones();
    }
    wt
}

#[inline(always)]
fn bb_site_index(q: usize, n: usize, swap: bool) -> usize {
    if !swap {
        q
    } else if q < n / 2 {
        q + n / 2
    } else {
        q - n / 2
    }
}

struct BbPivot {
    row: BbBits,
    parents: BbBits,
    id: u16,
}

struct BbFactor {
    at: Vec<usize>,
    piv: Vec<BbPivot>,
    nw: usize,
}

impl BbFactor {
    fn reduce(&self, row: &mut BbBits, used: &mut BbBits) -> Option<usize> {
        for w in 0..self.nw {
            while row[w] != 0 {
                let q = 64 * w + row[w].trailing_zeros() as usize;
                let j = self.at[q];
                if j == usize::MAX {
                    return Some(q);
                }
                bb_toggle(used, j);
                bb_add(row, &self.piv[j].row, w, self.nw);
            }
        }
        None
    }

    fn build(n: usize, x: &[Vec<u16>], swap: bool) -> Self {
        let mut f = Self {
            at: vec![usize::MAX; n],
            piv: Vec::with_capacity(n.min(x.len())),
            nw: n.div_ceil(64),
        };
        for (id, check) in x.iter().enumerate() {
            let mut row = [0u64; BB_WORDS];
            for &q in check {
                bb_toggle(&mut row, bb_site_index(usize::from(q), n, swap));
            }
            let mut parents = [0u64; BB_WORDS];
            if let Some(q) = f.reduce(&mut row, &mut parents) {
                f.at[q] = f.piv.len();
                f.piv.push(BbPivot {
                    row,
                    parents,
                    id: id as u16,
                });
            }
        }
        f
    }

    fn originals(&self, mut used: BbBits) -> BbBits {
        for j in (0..self.piv.len()).rev() {
            if bb_bit_set(&used, j) {
                bb_add(&mut used, &self.piv[j].parents, 0, j.div_ceil(64));
            }
        }
        used
    }

    fn ids(&self, original: &BbBits) -> Box<[u16]> {
        let mut ids = Vec::new();
        for (j, p) in self.piv.iter().enumerate() {
            if bb_bit_set(original, j) {
                ids.push(p.id);
            }
        }
        ids.into_boxed_slice()
    }

    fn pure_trailing(&self, swap: bool, out: &mut Vec<BbCut>) {
        let n = self.at.len();
        let g = n / 2;
        let rw = self.piv.len().div_ceil(64);
        let mut basis = Vec::<(usize, BbBits, BbBits)>::new();

        for q in g..n {
            let j = self.at[q];
            if j != usize::MAX {
                let mut tag = [0u64; BB_WORDS];
                bb_toggle(&mut tag, j);
                basis.push((q, self.piv[j].row, tag));
            }
        }

        for i in (0..basis.len()).rev() {
            let (q, row, tag) = basis[i];
            for (_, earlier, earlier_tag) in &mut basis[..i] {
                if bb_bit_set(earlier, q) {
                    bb_add(earlier, &row, q >> 6, self.nw);
                    bb_add(earlier_tag, &tag, 0, rw);
                }
            }
        }

        for (_, row, tag) in basis {
            let mut support = row;
            if swap {
                support = [0u64; BB_WORDS];
                for q in g..n {
                    if bb_bit_set(&row, q) {
                        bb_toggle(&mut support, q - g);
                    }
                }
            }
            out.push(BbCut {
                wt: bb_xor_weight(&support, &[0u64; BB_WORDS], self.nw),
                support,
                ids: self.ids(&self.originals(tag)),
            });
        }
    }
}

fn bb_take_independent(span: &mut [u64; 64], mut a: u64) -> bool {
    while a != 0 {
        let p = a.trailing_zeros() as usize;
        if span[p] == 0 {
            span[p] = a;
            return true;
        }
        a ^= span[p];
    }
    false
}

struct BbLift {
    a: u64,
    support: BbBits,
    original: BbBits,
    wt: u32,
}

fn bb_fiber_cuts(f: &BbFactor, of: &[u8], coeff: &[u64], out: &mut Vec<BbCut>) -> Option<()> {
    if of.len() != f.at.len() || coeff.len() > 32 {
        return None;
    }
    let mut represented = 0u64;
    for &g in of {
        if g >= 64 {
            return None;
        }
        represented |= 1u64 << g;
    }

    let mut lifts = vec![BbLift {
        a: 0,
        support: [0u64; BB_WORDS],
        original: [0u64; BB_WORDS],
        wt: 0,
    }];
    for &a in coeff {
        if a & !represented != 0 {
            return None;
        }
        let mut support = [0u64; BB_WORDS];
        for (q, &g) in of.iter().enumerate() {
            if a & (1u64 << g) != 0 {
                bb_toggle(&mut support, q);
            }
        }
        let mut rem = support;
        let mut used = [0u64; BB_WORDS];
        if f.reduce(&mut rem, &mut used).is_some() {
            return None;
        }
        lifts.push(BbLift {
            a,
            support,
            original: f.originals(used),
            wt: bb_xor_weight(&support, &[0u64; BB_WORDS], f.nw),
        });
    }

    let rw = f.piv.len().div_ceil(64);
    let mut picks = Vec::new();
    for i in 1..lifts.len() {
        for j in 0..i {
            let u = &lifts[i];
            let v = &lifts[j];
            let wt = bb_xor_weight(&u.support, &v.support, f.nw);
            if wt == 0 || (j != 0 && wt >= u.wt.max(v.wt)) {
                continue;
            }
            let ni = bb_xor_weight(&u.original, &v.original, rw);
            picks.push((wt, ni, u.a ^ v.a, i, j));
        }
    }
    picks.sort_unstable();

    let mut span = [0u64; 64];
    for (wt, _, a, i, j) in picks {
        if !bb_take_independent(&mut span, a) {
            continue;
        }
        let mut support = lifts[i].support;
        let mut original = lifts[i].original;
        bb_add(&mut support, &lifts[j].support, 0, f.nw);
        bb_add(&mut original, &lifts[j].original, 0, rw);
        out.push(BbCut {
            support,
            ids: f.ids(&original),
            wt,
        });
    }
    Some(())
}

fn bb_cut_order(a: &BbCut, b: &BbCut) -> std::cmp::Ordering {
    (a.wt, a.ids.len(), &a.support, a.ids.as_ref())
        .cmp(&(b.wt, b.ids.len(), &b.support, b.ids.as_ref()))
}

fn bb_verified(n: usize, x: &[Vec<u16>], c: &BbCut) -> bool {
    let mut replay = [0u64; BB_WORDS];
    let mut previous = None;
    for &id in c.ids.iter() {
        if previous >= Some(id) {
            return false;
        }
        previous = Some(id);
        let Some(row) = x.get(usize::from(id)) else {
            return false;
        };
        for &q in row {
            let q = usize::from(q);
            if q >= n {
                return false;
            }
            bb_toggle(&mut replay, q);
        }
    }
    replay == c.support
        && c.wt != 0
        && c.wt == bb_xor_weight(&replay, &[0u64; BB_WORDS], BB_WORDS)
}

pub(crate) fn build_bb_bank(
    n: usize,
    x: &[Vec<u16>],
    fib: Option<(&[u8], &[u64])>,
) -> Option<BbBank> {
    if n == 0 || n > 64 * BB_WORDS || x.len() > usize::from(u16::MAX) + 1 {
        return None;
    }
    for row in x {
        for &q in row {
            if usize::from(q) >= n {
                return None;
            }
        }
    }

    let f = BbFactor::build(n, x, false);
    let mut candidates = Vec::new();
    if let Some((of, coeff)) = fib {
        bb_fiber_cuts(&f, of, coeff, &mut candidates)?;
    }
    let mut halves = Vec::new();
    if n % 2 == 0 {
        f.pure_trailing(false, &mut halves);
        drop(f);
        BbFactor::build(n, x, true).pure_trailing(true, &mut halves);
        halves.sort_unstable_by(bb_cut_order);
        halves.truncate(16);
    }
    candidates.extend(halves);
    candidates.sort_unstable_by(bb_cut_order);

    let mut bank = BbBank {
        cuts: Vec::new(),
        by_check: vec![0u64; x.len()],
    };
    for c in candidates {
        let mut dup = false;
        for old in &bank.cuts {
            if old.support == c.support {
                dup = true;
                break;
            }
        }
        if dup {
            continue;
        }
        // Catch #1 (`handoff_astra_bb6 §2`): verify every accepted cut, and `break` at `MAX_BB_GLOBALS`
        // (preserving the `48` shortest verified cuts instead of discarding the bank!).
        if !bb_verified(n, x, &c) {
            return None;
        }
        if bank.cuts.len() == MAX_BB_GLOBALS {
            break;
        }
        let bit = 1u64 << bank.cuts.len();
        for &id in c.ids.iter() {
            bank.by_check[usize::from(id)] |= bit;
        }
        bank.cuts.push(c);
    }
    Some(bank)
}

#[inline(always)]
pub(crate) fn bb_rhs_bits(by_check: &[u64], syndrome: &[u64]) -> Option<u64> {
    let m = by_check.len();
    let mw = m.div_ceil(64);
    if syndrome.len() < mw {
        return None;
    }
    let mut rhs = 0u64;
    for wi in 0..mw {
        let mut bits = syndrome[wi];
        if wi + 1 == mw && m % 64 != 0 {
            bits &= (1u64 << (m % 64)) - 1;
        }
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            rhs ^= by_check[64 * wi + b];
        }
    }
    Some(rhs)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Bb76 {
    pub(crate) force_s76: bool,
    pub(crate) full: bool,
}

impl Bb76 {
    #[inline(always)]
    pub(crate) fn new(low: bool, n: usize, fallback: bool, full_flag: bool) -> Self {
        let full = full_flag && low && n >= 1024;
        Self {
            force_s76: (fallback && low) || full,
            full,
        }
    }

    #[inline(always)]
    pub(crate) fn run_s23(self, legacy: bool) -> bool {
        legacy && !self.full
    }

    #[inline(always)]
    pub(crate) fn use_s76(self, legacy: bool) -> bool {
        legacy || self.force_s76
    }

    #[inline(always)]
    pub(crate) fn gap_floor(self, s23_enabled: bool, adaptive: bool, low: bool) -> i64 {
        if s23_enabled && (!adaptive || low) && !self.full {
            15
        } else {
            12
        }
    }
}

#[inline(always)]
pub(crate) fn blocked_at_s70_gap(all_gap: bool, b: usize, gap: i64, floor: i64) -> bool {
    !(all_gap && b >= 10) && gap <= floor
}

#[cfg(test)]
mod bb6_tests {
    use super::*;

    fn parity(x: u64) -> bool {
        x.count_ones() & 1 != 0
    }

    #[test]
    fn one_tight_site_dilutes_a_fiber_but_schur_excludes_budget_one() {
        let x = vec![vec![0, 1, 2], vec![0, 3], vec![0, 2]];
        let bank = build_bb_bank(4, &x, Some((&[0, 0, 0, 1], &[1]))).unwrap();
        let i = bank.cuts.iter().position(|c| c.support[0] == 0b0111).unwrap();
        assert!(bb_verified(4, &x, &bank.cuts[i]));

        let selected = 0b0100u64;
        let free = 0b1011u64;
        let m = bank.cuts[i].support[0];
        let p = 0b1001u64;
        let c = 0b0101u64;
        let checks = [m, p, c];

        let mut syndrome = 0u64;
        for (r, &h) in checks.iter().enumerate() {
            syndrome |= u64::from(parity(h & selected)) << r;
        }
        assert_eq!(syndrome, 0b101);
        let rhs = bb_rhs_bits(&bank.by_check, &[syndrome]).unwrap();
        assert_ne!(rhs & (1u64 << i), 0);

        assert_eq!(c & free, 1);
        assert!(parity(c & selected));
        let load = [4i64, 0, 0, 0];
        let fiber_price = 4 - load[0].max(load[1]);
        assert_eq!(fiber_price, 0);

        let reduced = (m ^ p) & free;
        let odd = ((rhs >> i) & 1 != 0) ^ parity(p & selected);
        assert!(odd);
        assert_eq!(reduced, 0b1010);
        let delta = (4 - load[1]).min(4 - load[3]);
        let target = 4;
        assert_eq!(4 + fiber_price, target);
        assert!(4 + delta > target);

        let mut feasible = Vec::new();
        for completion in 0u64..16 {
            if completion & !free != 0 {
                continue;
            }
            if checks.iter().all(|&h| !parity(h & (selected ^ completion))) {
                assert!(completion.count_ones() >= 2);
                feasible.push(completion);
            }
        }
        assert_eq!(feasible, vec![0b1001]);

        assert_eq!(reduced & 0b0001, 0);
        assert!(odd);

        let affine_rhs = bb_rhs_bits(&bank.by_check, &[0]).unwrap();
        assert_eq!(affine_rhs & (1u64 << i), 0);
        assert!(parity(m & selected));
    }

    #[test]
    fn pure_half_rref_replays_original_ids_across_bit_64() {
        let x = vec![vec![0, 65], vec![64, 65], vec![0, 129], vec![0, 65]];
        let bank = build_bb_bank(130, &x, None).unwrap();
        assert_eq!(bank.cuts.len(), 2);
        let mut left = [0u64; BB_WORDS];
        let mut right = [0u64; BB_WORDS];
        bb_toggle(&mut left, 0);
        bb_toggle(&mut left, 64);
        bb_toggle(&mut right, 65);
        bb_toggle(&mut right, 129);

        for c in &bank.cuts {
            assert!(bb_verified(130, &x, c));
            if c.support == left {
                assert_eq!(c.ids.as_ref(), &[0, 1]);
                for q in 65..130 {
                    assert!(!bb_bit_set(&c.support, q));
                }
            } else {
                assert_eq!(c.support, right);
                assert_eq!(c.ids.as_ref(), &[0, 2]);
                for q in 0..65 {
                    assert!(!bb_bit_set(&c.support, q));
                }
            }
        }
        assert_ne!(bank.cuts[0].support, bank.cuts[1].support);
    }

    #[test]
    fn discovery_rejects_a_fiber_lift_outside_the_active_rowspace() {
        let x = vec![vec![0, 1]];
        assert!(build_bb_bank(2, &x, Some((&[0, 1], &[1]))).is_none());
    }

    #[test]
    fn s76_scope_and_inclusive_gap_boundaries() {
        let off = Bb76::new(true, 2880, false, false);
        let fb = Bb76::new(true, 2880, true, false);
        let full = Bb76::new(true, 1024, false, true);
        let small = Bb76::new(true, 1023, false, true);
        let high = Bb76::new(false, 2880, true, true);

        for old in [false, true] {
            assert_eq!(off.run_s23(old), old);
            assert_eq!(off.use_s76(old), old);
            assert_eq!(fb.run_s23(old), old);
            assert!(fb.use_s76(old));
            assert!(!full.run_s23(old));
            assert!(full.use_s76(old));
            assert_eq!(small.use_s76(old), old);
            assert_eq!(small.run_s23(old), old);
            assert_eq!(high.run_s23(old), old);
            assert_eq!(high.use_s76(old), old);
        }

        let fb_floor = fb.gap_floor(true, true, true);
        let full_floor = full.gap_floor(true, true, true);
        assert_eq!((fb_floor, full_floor), (15, 12));
        assert_eq!(fb.gap_floor(false, true, true), 12);

        for b in 6..=9 {
            assert!(blocked_at_s70_gap(true, b, 15, fb_floor));
            assert!(!blocked_at_s70_gap(true, b, 16, fb_floor));
            assert!(blocked_at_s70_gap(true, b, 12, full_floor));
            assert!(!blocked_at_s70_gap(true, b, 13, full_floor));
        }
        assert!(!blocked_at_s70_gap(true, 10, 0, fb_floor));
        assert!(blocked_at_s70_gap(false, 10, 15, fb_floor));

        let both_small = Bb76::new(true, 1023, true, true);
        assert!(both_small.run_s23(true));
        assert!(both_small.use_s76(false));
    }
}
